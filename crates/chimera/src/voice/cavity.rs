//! Pure-Rust 100% Causal Streaming WOLA Dynamic Acoustic Cavity Processor (`CHCV0001`).
//!
//! Runs inside `SpokenPropagation` (active ONLY when `set_spoken_english(true)` and cavity weights
//! are loaded). Strictly causal (`hop = 8 ms`, `win = 32 ms = 4 * hop`, 75% sine-window overlap-add
//! with exact COLA = 1.0), 100% linear zero-phase frequency-domain filtering of Chimera's own
//! waveguide waveform, zero heap allocation during rendering, 100% block-size invariant, and
//! deterministic across native and wasm32 (`crate::math` only).

use crate::analysis::fft::Fft;
use crate::math::{PI, cos, exp, js_round, ln, log2, log10, pow, sin, sqrt, tanh};
use std::sync::Arc;

pub const CAVITY_MAGIC: &[u8; 8] = b"CHCV0001";
const HOP_MS: f64 = 8.0;
const EMA_TAU_S: f64 = 0.60;
const BAND_F_LO: f64 = 75.0;
const BAND_F_HI: f64 = 7400.0;
const RMS_KEEP_EXP: f64 = 0.25;

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0) as f64;
    (1.0 / (1.0 + exp(-xc))) as f32
}

#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    tanh(x.clamp(-20.0, 20.0) as f64) as f32
}

#[derive(Clone, Debug)]
struct Linear {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        let x = &x[..cols];
        for (r, o) in out.iter_mut().enumerate().take(self.rows) {
            let wr = &self.w[r * cols..(r + 1) * cols];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut c = 0usize;
            while c + 4 <= cols {
                s0 += wr[c] * x[c];
                s1 += wr[c + 1] * x[c + 1];
                s2 += wr[c + 2] * x[c + 2];
                s3 += wr[c + 3] * x[c + 3];
                c += 4;
            }
            let mut acc = self.b[r] + (s0 + s1) + (s2 + s3);
            while c < cols {
                acc += wr[c] * x[c];
                c += 1;
            }
            *o = acc;
        }
    }
}

#[derive(Clone, Debug)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len();
        let inv_n = 1.0 / (n as f32);
        let mut mean = 0.0f32;
        for &v in x {
            mean += v;
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = (1.0 / sqrt((var * inv_n) as f64 + 1e-5)) as f32;
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
    }
}

#[derive(Clone, Debug)]
struct CausalDwBlock {
    dil: usize,
    k_size: usize,
    dw_w: Vec<f32>, // [d * k_size]
    dw_b: Vec<f32>, // [d]
    ln: LayerNorm,
    pw1: Linear, // d -> 2*d
    pw2: Linear, // d -> d
}

#[derive(Clone, Debug)]
struct GruWeights {
    w_ih: Linear, // d -> 3*d (includes b_ih)
    w_hh: Linear, // d -> 3*d (includes b_hh)
}

/// Immutable, shareable quantized weights for `CausalWolaCavity` (`CHCV0001`).
#[derive(Clone, Debug)]
pub struct CavityWeights {
    pub in_ch: usize,
    pub d: usize,
    pub n_bands: usize,
    pub max_db: f32,
    pub smooth_tau_s: f32,
    inp: Linear,
    blocks: Vec<CausalDwBlock>,
    gru: GruWeights,
    out_ln: LayerNorm,
    out: Linear,
    raw_bytes: Vec<u8>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("CHCV0001 truncated at {} (need {})", self.pos, n));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(ch.try_into().unwrap()));
        }
        Ok(out)
    }
    fn qmat(&mut self, exp_rows: usize, exp_cols: usize) -> Result<Vec<f32>, String> {
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        if rows != exp_rows || cols != exp_cols {
            return Err(format!("CHCV0001 mat shape mismatch: got ({rows},{cols}), want ({exp_rows},{exp_cols})"));
        }
        let scales = self.f32_vec(rows)?;
        let q = self.take(rows * cols)?;
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sc = scales[r];
            let base = r * cols;
            for c in 0..cols {
                w[base + c] = (q[base + c] as i8) as f32 * sc;
            }
        }
        Ok(w)
    }
    fn linear(&mut self, out_dim: usize, in_dim: usize) -> Result<Linear, String> {
        let w = self.qmat(out_dim, in_dim)?;
        let b = self.f32_vec(out_dim)?;
        Ok(Linear { rows: out_dim, cols: in_dim, w, b })
    }
    fn layer_norm(&mut self, d: usize) -> Result<LayerNorm, String> {
        let w = self.f32_vec(d)?;
        let b = self.f32_vec(d)?;
        Ok(LayerNorm { w, b })
    }
}

impl CavityWeights {
    /// Parse a `CHCV0001` binary blob (either standalone or embedded in `CHCF0002` `flags & 8`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != CAVITY_MAGIC {
            return Err("Invalid CHCV0001 header".into());
        }
        let in_ch = r.u16()? as usize;
        let d = r.u16()? as usize;
        let n_bands = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let max_db = r.f32()?;
        let smooth_tau_s = r.f32()?;
        let k_size = r.u16()? as usize;
        let mut dils = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            dils.push(r.u16()? as usize);
        }
        if in_ch != 2 * n_bands + 6 || n_bands == 0 || d == 0 || k_size == 0 {
            return Err(format!("CHCV0001 invalid dimensions: in_ch={in_ch} d={d} nb={n_bands} k={k_size}"));
        }

        let inp = r.linear(d, in_ch)?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for &dil in &dils {
            let dw_w = r.f32_vec(d * k_size)?;
            let dw_b = r.f32_vec(d)?;
            let ln = r.layer_norm(d)?;
            let pw1 = r.linear(2 * d, d)?;
            let pw2 = r.linear(d, d)?;
            blocks.push(CausalDwBlock { dil, k_size, dw_w, dw_b, ln, pw1, pw2 });
        }
        let w_ih = r.linear(3 * d, d)?;
        let w_hh = r.linear(3 * d, d)?;
        let gru = GruWeights { w_ih, w_hh };
        let out_ln = r.layer_norm(d)?;
        let out = r.linear(n_bands, d)?;

        Ok(Arc::new(Self {
            in_ch,
            d,
            n_bands,
            max_db,
            smooth_tau_s,
            inp,
            blocks,
            gru,
            out_ln,
            out,
            raw_bytes: bytes[..r.pos].to_vec(),
        }))
    }

    /// Raw `CHCV0001` bytes (useful for sending weights from main thread to WASM AudioWorklet).
    pub fn as_bytes(&self) -> &[u8] {
        &self.raw_bytes
    }

    /// Construct zero-initialized identity weights for unit testing (outputs exact 0 dB gain).
    pub fn identity_for_test() -> Arc<Self> {
        let d = 16;
        let nb = 24;
        let in_ch = 2 * nb + 6;
        let zlin = |r: usize, c: usize| Linear { rows: r, cols: c, w: vec![0.0; r * c], b: vec![0.0; r] };
        let zln = |n: usize| LayerNorm { w: vec![1.0; n], b: vec![0.0; n] };
        Arc::new(Self {
            in_ch,
            d,
            n_bands: nb,
            max_db: 11.0,
            smooth_tau_s: 0.006,
            inp: zlin(d, in_ch),
            blocks: vec![CausalDwBlock {
                dil: 1,
                k_size: 5,
                dw_w: vec![0.0; d * 5],
                dw_b: vec![0.0; d],
                ln: zln(d),
                pw1: zlin(2 * d, d),
                pw2: zlin(d, d),
            }],
            gru: GruWeights { w_ih: zlin(3 * d, d), w_hh: zlin(3 * d, d) },
            out_ln: zln(d),
            out: zlin(nb, d),
            raw_bytes: Vec::new(),
        })
    }
}

/// Per-block strictly causal ring buffer storing past `((k_size - 1) * dil + 1)` frames of width `d`.
#[derive(Clone, Debug)]
struct CausalDwState {
    hist: Vec<f32>, // [slots * d]
    slots: usize,
    pos: usize,
}

impl CausalDwState {
    fn new(k_size: usize, dil: usize, d: usize) -> Self {
        let slots = (k_size - 1) * dil + 1;
        Self { hist: vec![0.0; slots * d], slots, pos: 0 }
    }
    fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
    }
}

/// Strictly causal streaming WOLA acoustic cavity processor (zero allocation during `step`).
#[derive(Clone, Debug)]
pub struct CausalWolaCavity {
    hop: usize,
    win: usize,
    n_fft: usize,
    n_bins: usize,
    n_bins_8k: usize,
    fft: Fft,
    window: Vec<f64>,   // [win] sine window
    w_syn: Vec<f64>,    // [n_bands * n_bins]
    w_ana: Vec<f64>,    // [n_bands * n_bins]
    ema_a: f64,
    smooth_a: f32,
    weights: Arc<CavityWeights>,

    // Voice conditioning
    is_female: f32,
    f0_log_norm: f32,

    // Streaming WOLA ring buffers
    in_ring: Vec<f64>,  // [win]
    in_pos: usize,
    out_ring: Vec<f64>, // [win]
    out_pos: usize,
    hop_count: usize,

    // Scratch buffers (allocated once in new(), zero alloc in step()!)
    fft_re: Vec<f64>,   // [n_fft]
    fft_im: Vec<f64>,   // [n_fft]
    gain_buf: Vec<f64>, // [n_bins]
    band_pwr: Vec<f64>, // [n_bands]
    prev_rel: Vec<f32>, // [n_bands]
    prev_rel_tot: f32,
    run_tot: f64,
    frame_started: bool,
    feat: Vec<f32>,     // [in_ch]
    h_cur: Vec<f32>,    // [d]
    h_dw: Vec<f32>,     // [d]
    h_ln: Vec<f32>,     // [d]
    h_pw1: Vec<f32>,    // [2*d]
    h_pw2: Vec<f32>,    // [d]
    dw_states: Vec<CausalDwState>,
    gru_h: Vec<f32>,    // [d]
    gru_gi: Vec<f32>,   // [3*d]
    gru_gh: Vec<f32>,   // [3*d]
    db_raw: Vec<f32>,   // [n_bands]
    db_sm: Vec<f32>,    // [n_bands]
}

fn build_basis(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize) -> (Vec<f64>, Vec<f64>) {
    let mut centers = vec![0.0f64; n_bands];
    let log_lo = ln(BAND_F_LO);
    let log_hi = ln(BAND_F_HI);
    for b in 0..n_bands {
        let frac = (b as f64) / ((n_bands - 1).max(1) as f64);
        centers[b] = exp(log_lo + frac * (log_hi - log_lo));
    }
    let log_c: Vec<f64> = centers.iter().map(|&c| ln(c)).collect();

    let mut w_syn = vec![0.0f64; n_bands * n_bins];
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        if f <= centers[0] {
            w_syn[fi] = 1.0;
        } else if f >= centers[n_bands - 1] {
            let v = if f <= 8500.0 {
                1.0
            } else if f < 14000.0 {
                0.5 * (1.0 + cos(PI * (f - 8500.0) / 5500.0))
            } else {
                0.0
            };
            w_syn[(n_bands - 1) * n_bins + fi] = v;
        } else {
            let lf = ln(f.max(1.0));
            let mut idx = 0usize;
            while idx + 1 < n_bands - 1 && log_c[idx + 1] < lf {
                idx += 1;
            }
            let t = (lf - log_c[idx]) / (log_c[idx + 1] - log_c[idx]);
            w_syn[idx * n_bins + fi] = 1.0 - t;
            w_syn[(idx + 1) * n_bins + fi] = t;
        }
    }

    let mut w_ana = w_syn.clone();
    for b in 0..n_bands {
        let row = &mut w_ana[b * n_bins..(b + 1) * n_bins];
        let mut s = 0.0;
        for fi in 0..n_bins {
            let f = (fi as f64) * fs_out / (n_fft as f64);
            if f > 7800.0 {
                row[fi] = 0.0;
            } else {
                s += row[fi];
            }
        }
        if s > 1e-8 {
            let inv = 1.0 / s;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    (w_syn, w_ana)
}

impl CausalWolaCavity {
    pub fn new(fs_out: f64, weights: Arc<CavityWeights>, is_female: bool, f0_hz: f64) -> Self {
        let hop = (js_round((HOP_MS * 1e-3) * fs_out) as usize).max(1);
        let win = 4 * hop;
        let mut n_fft = 1usize;
        while n_fft < win + hop {
            n_fft <<= 1;
        }
        let n_bins = n_fft / 2 + 1;
        let mut n_bins_8k = 0usize;
        for fi in 0..n_bins {
            let f = (fi as f64) * fs_out / (n_fft as f64);
            if f <= 7800.0 {
                n_bins_8k = fi + 1;
            }
        }
        let fft = Fft::new(n_fft);
        let mut window = vec![0.0f64; win];
        for n in 0..win {
            window[n] = sin(PI * (n as f64 + 0.5) / (win as f64));
        }
        let nb = weights.n_bands;
        let d = weights.d;
        let (w_syn, w_ana) = build_basis(nb, n_bins, fs_out, n_fft);
        let ema_a = exp(-(HOP_MS * 1e-3) / EMA_TAU_S);
        let smooth_a = exp(-(HOP_MS * 1e-3) / (weights.smooth_tau_s.max(1e-4) as f64)) as f32;
        let dw_states = weights.blocks.iter().map(|b| CausalDwState::new(b.k_size, b.dil, d)).collect();

        Self {
            hop,
            win,
            n_fft,
            n_bins,
            n_bins_8k,
            fft,
            window,
            w_syn,
            w_ana,
            ema_a,
            smooth_a,
            in_ring: vec![0.0; win],
            in_pos: 0,
            out_ring: vec![0.0; win],
            out_pos: 0,
            hop_count: 0,
            fft_re: vec![0.0; n_fft],
            fft_im: vec![0.0; n_fft],
            gain_buf: vec![1.0; n_bins],
            band_pwr: vec![0.0; nb],
            prev_rel: vec![0.0; nb],
            prev_rel_tot: 0.0,
            run_tot: 0.0,
            frame_started: false,
            feat: vec![0.0; weights.in_ch],
            h_cur: vec![0.0; d],
            h_dw: vec![0.0; d],
            h_ln: vec![0.0; d],
            h_pw1: vec![0.0; 2 * d],
            h_pw2: vec![0.0; d],
            dw_states,
            gru_h: vec![0.0; d],
            gru_gi: vec![0.0; 3 * d],
            gru_gh: vec![0.0; 3 * d],
            db_raw: vec![0.0; nb],
            db_sm: vec![0.0; nb],
            is_female: if is_female { 1.0 } else { -1.0 },
            f0_log_norm: log2(f0_hz.max(50.0) / 120.0) as f32,
            weights,
        }
    }

    pub fn set_voice_cond(&mut self, is_female: bool, f0_hz: f64) {
        self.is_female = if is_female { 1.0 } else { -1.0 };
        self.f0_log_norm = log2(f0_hz.max(50.0) / 120.0) as f32;
    }

    pub fn latency_samples(&self) -> usize {
        self.win - 1
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.in_pos = 0;
        self.out_ring.fill(0.0);
        self.out_pos = 0;
        self.hop_count = 0;
        self.prev_rel.fill(0.0);
        self.prev_rel_tot = 0.0;
        self.run_tot = 0.0;
        self.frame_started = false;
        for st in &mut self.dw_states {
            st.reset();
        }
        self.gru_h.fill(0.0);
        self.db_sm.fill(0.0);
    }

    #[inline]
    pub fn step(&mut self, x: f64) -> f64 {
        // Write current sample into causal input ring
        self.in_ring[self.in_pos] = x;
        self.in_pos += 1;
        if self.in_pos == self.win {
            self.in_pos = 0;
        }
        self.hop_count += 1;
        if self.hop_count == self.hop {
            self.hop_count = 0;
            self.process_frame();
        }
        // Pop delayed overlap-added sample from output ring
        let y = self.out_ring[self.out_pos];
        self.out_ring[self.out_pos] = 0.0;
        self.out_pos += 1;
        if self.out_pos == self.win {
            self.out_pos = 0;
        }
        y
    }

    fn process_frame(&mut self) {
        let win = self.win;
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let nb = self.weights.n_bands;

        // 1. Copy strictly causal last `win` samples (oldest is at `in_pos`), apply sine window, zero-pad to n_fft
        for i in 0..win {
            let idx = (self.in_pos + i) % win;
            self.fft_re[i] = self.in_ring[idx] * self.window[i];
        }
        for i in win..n_fft {
            self.fft_re[i] = 0.0;
        }
        self.fft_im.fill(0.0);

        // 2. Forward FFT
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);

        // 3. Extract 100% causal band-energy features (identical to extract_causal_features_np!)
        let mut tot_p = 0.0;
        for b in 0..nb {
            let row = &self.w_ana[b * n_bins..(b + 1) * n_bins];
            let mut acc = 0.0;
            for fi in 0..n_bins {
                let w = row[fi];
                if w > 0.0 {
                    let re = self.fft_re[fi];
                    let im = self.fft_im[fi];
                    acc += w * (re * re + im * im);
                }
            }
            self.band_pwr[b] = acc;
            tot_p += acc;
        }
        let tot_e = 10.0 * log10((tot_p / (nb as f64)).max(1e-8));
        if !self.frame_started {
            self.run_tot = tot_e;
        } else {
            self.run_tot = self.ema_a * self.run_tot + (1.0 - self.ema_a) * tot_e;
        }

        let rel_tot = (((tot_e - self.run_tot) / 15.0) as f32).clamp(-2.5, 1.5);
        let delta_tot = if self.frame_started {
            (rel_tot - self.prev_rel_tot).clamp(-2.5, 2.5)
        } else {
            0.0
        };
        self.prev_rel_tot = rel_tot;

        for b in 0..nb {
            let log_e = 10.0 * log10(self.band_pwr[b].max(1e-8));
            let rel = (((log_e - self.run_tot) / 15.0) as f32).clamp(-3.0, 1.8);
            let delta = if self.frame_started {
                (rel - self.prev_rel[b]).clamp(-2.5, 2.5)
            } else {
                0.0
            };
            self.feat[b] = rel;
            self.feat[nb + b] = delta;
            self.prev_rel[b] = rel;
        }

        // tilt = mean(rel[16..]) - mean(rel[..8]), voic = mean(rel[2..10]) - mean(rel[17..])
        let mut s_hi = 0.0f32;
        for b in 16..nb {
            s_hi += self.feat[b];
        }
        let mut s_lo = 0.0f32;
        for b in 0..8.min(nb) {
            s_lo += self.feat[b];
        }
        let tilt = s_hi / ((nb.saturating_sub(16)).max(1) as f32) - s_lo / (8.min(nb) as f32);

        let mut s_mid = 0.0f32;
        for b in 2..10.min(nb) {
            s_mid += self.feat[b];
        }
        let mut s_vh = 0.0f32;
        for b in 17..nb {
            s_vh += self.feat[b];
        }
        let voic = s_mid / (8.0f32) - s_vh / ((nb.saturating_sub(17)).max(1) as f32);

        self.feat[2 * nb] = rel_tot;
        self.feat[2 * nb + 1] = delta_tot;
        self.feat[2 * nb + 2] = tilt;
        self.feat[2 * nb + 3] = voic;
        self.feat[2 * nb + 4] = self.is_female;
        self.feat[2 * nb + 5] = self.f0_log_norm;

        // 4. Strictly causal single-frame neural forward pass
        let w = &self.weights;
        let d = w.d;
        w.inp.apply(&self.feat, &mut self.h_cur);
        for v in self.h_cur.iter_mut() {
            *v = silu_f32(*v);
        }

        for (bi, blk) in w.blocks.iter().enumerate() {
            let st = &mut self.dw_states[bi];
            let slots = st.slots;
            let cur_slot = st.pos;
            st.hist[cur_slot * d..(cur_slot + 1) * d].copy_from_slice(&self.h_cur);

            let k_size = blk.k_size;
            let dil = blk.dil;
            for c in 0..d {
                let mut acc = blk.dw_b[c];
                let kw = &blk.dw_w[c * k_size..(c + 1) * k_size];
                for ki in 0..k_size {
                    let lag = (k_size - 1 - ki) * dil;
                    let slot = (cur_slot + slots - lag) % slots;
                    acc += kw[ki] * st.hist[slot * d + c];
                }
                self.h_dw[c] = acc;
            }
            st.pos = (cur_slot + 1) % slots;

            blk.ln.apply(&self.h_dw, &mut self.h_ln);
            blk.pw1.apply(&self.h_ln, &mut self.h_pw1);
            for c in 0..d {
                self.h_dw[c] = self.h_pw1[c] * sigmoid_f32(self.h_pw1[d + c]);
            }
            blk.pw2.apply(&self.h_dw, &mut self.h_pw2);
            for c in 0..d {
                self.h_cur[c] += self.h_pw2[c];
            }
        }

        // 1-layer unidirectional causal GRU step
        w.gru.w_ih.apply(&self.h_cur, &mut self.gru_gi);
        w.gru.w_hh.apply(&self.gru_h, &mut self.gru_gh);
        for c in 0..d {
            let r = sigmoid_f32(self.gru_gi[c] + self.gru_gh[c]);
            let z = sigmoid_f32(self.gru_gi[d + c] + self.gru_gh[d + c]);
            let n = tanh_f32(self.gru_gi[2 * d + c] + r * self.gru_gh[2 * d + c]);
            let h_new = (1.0 - z) * n + z * self.gru_h[c];
            self.gru_h[c] = h_new;
            self.h_cur[c] += h_new;
        }

        w.out_ln.apply(&self.h_cur, &mut self.h_ln);
        for v in self.h_ln.iter_mut() {
            *v = silu_f32(*v);
        }
        w.out.apply(&self.h_ln, &mut self.db_raw);

        let max_db = w.max_db;
        let inv_max = 1.0 / max_db.max(0.1);
        let a = self.smooth_a;
        let b_sm = 1.0 - a;
        for bi in 0..nb {
            let db = max_db * tanh_f32(self.db_raw[bi] * inv_max);
            if !self.frame_started {
                self.db_sm[bi] = db;
            } else {
                self.db_sm[bi] = a * self.db_sm[bi] + b_sm * db;
            }
        }
        self.frame_started = true;

        // 5. Compute smooth gain G(f) = 10^(db(f)/20) with 8 kHz-matched causal frame-RMS preservation
        let mut p0 = 1e-10f64;
        let mut p1 = 1e-10f64;
        for fi in 0..n_bins {
            let mut db_f = 0.0f64;
            for bi in 0..nb {
                let wt = self.w_syn[bi * n_bins + fi];
                if wt != 0.0 {
                    db_f += wt * (self.db_sm[bi] as f64);
                }
            }
            let g = pow(10.0, db_f * 0.05);
            self.gain_buf[fi] = g;
            if fi < self.n_bins_8k {
                let re = self.fft_re[fi];
                let im = self.fft_im[fi];
                let pw = re * re + im * im;
                p0 += pw;
                p1 += pw * g * g;
            }
        }
        let adj = pow((p0 / p1).clamp(0.1, 10.0), RMS_KEEP_EXP);
        for fi in 0..n_bins {
            let g = self.gain_buf[fi] * adj;
            let re = self.fft_re[fi] * g;
            let im = self.fft_im[fi] * g;
            // Conjugate for IFFT via forward FFT: ifft(X) = Re(fft(conj(X))) / N
            self.fft_re[fi] = re;
            self.fft_im[fi] = -im;
            if fi > 0 && fi < n_bins - 1 {
                let m = n_fft - fi;
                self.fft_re[m] = re;
                self.fft_im[m] = im;
            }
        }

        // 6. Inverse FFT + synthesis window (0.5 * sin_win) + overlap-add into out_ring
        self.fft.transform(&mut self.fft_re, &mut self.fft_im);
        let inv_n = 0.5 / (n_fft as f64);
        for i in 0..win {
            let idx = (self.out_pos + i) % win;
            self.out_ring[idx] += self.fft_re[i] * inv_n * self.window[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_wola_reconstructs_exact_cola_at_all_sample_rates() {
        let w = CavityWeights::identity_for_test();
        for &sr in &[16000.0, 44100.0, 48000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), false, 84.5);
            let lat = cav.latency_samples();
            let n = (sr as usize) / 4;
            let input: Vec<f64> = (0..n)
                .map(|i| 0.3 * sin(2.0 * PI * 220.0 * (i as f64) / sr) + 0.15 * sin(2.0 * PI * 1450.0 * (i as f64) / sr))
                .collect();
            let mut out = Vec::with_capacity(n + lat);
            for &x in &input {
                out.push(cav.step(x));
            }
            for _ in 0..lat {
                out.push(cav.step(0.0));
            }
            let mut max_err = 0.0f64;
            let delay = cav.latency_samples();
            for i in 0..n {
                let err = (out[i + delay] - input[i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(max_err < 1e-11, "COLA error at {sr} Hz too large: {max_err}");
        }
    }

    #[test]
    fn cavity_is_block_size_invariant_and_finite_at_16khz() {
        let w = CavityWeights::identity_for_test();
        let sr = 16000.0;
        let input: Vec<f64> = (0..4000).map(|i| 0.4 * sin(2.0 * PI * 310.0 * (i as f64) / sr)).collect();

        let mut c1 = CausalWolaCavity::new(sr, Arc::clone(&w), true, 220.0);
        let y1: Vec<f64> = input.iter().map(|&x| c1.step(x)).collect();

        let mut c2 = CausalWolaCavity::new(sr, Arc::clone(&w), true, 220.0);
        let mut y2 = Vec::with_capacity(input.len());
        for chunk in input.chunks(137) {
            for &x in chunk {
                y2.push(c2.step(x));
            }
        }
        assert_eq!(y1, y2, "Output must be bit-identical across chunk sizes");
        assert!(y1.iter().all(|v| v.is_finite()), "16 kHz output must stay finite");
    }
}
