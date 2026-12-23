//! Pure-Rust 100% Causal Streaming WOLA Dynamic Acoustic Cavity Processor (`CHCV0002`).
//!
//! Runs inside `SpokenPropagation` (active ONLY when `set_spoken_english(true)` and cavity weights
//! are loaded). Strictly causal (`hop = 8 ms`, `win = 32 ms = 4 * hop`, 75% sine-window overlap-add
//! with exact COLA = 1.0), 100% linear zero-phase frequency-domain filtering of Chimera's own
//! waveguide waveform, zero heap allocation during rendering, 100% block-size invariant, and
//! deterministic across native and wasm32 (`crate::math` only).
//!
//! `CHCV0002` is a hybrid audio + voice + emotion + text causal WOLA cavity
//! (`in_ch = 2*n_bands + 4 + n_voice + n_emo + n_text`, default 32-band `65..7600 Hz` filterbank).
//! `CHCV0003` adds streaming lookahead and full-band minimum-phase transfer. `CHCV0004` shortens
//! the hop (`hop_ms`, default still 8 ms for V2/V3) and adds a pitch-synchronous glottal breath
//! noise path plus smooth all-pass high-frequency phase dispersion. V2 and V3 blobs never touch
//! that path.

use crate::analysis::fft::Fft;
use crate::math::{PI, cos, exp, js_round, ln, log2, log10, pow, sin, sqrt, tanh, Rng};
use std::sync::Arc;

#[path = "cavity_v5.rs"]
mod cavity_v5;
pub use cavity_v5::{CAVITY_MAGIC_V5, CAVITY_MAGIC_V6, CAVITY_MAGIC_V7};
use cavity_v5::{Chcv5State, Chcv5Weights};

#[path = "cavity_v8.rs"]
mod cavity_v8;
pub use cavity_v8::{ChclWeights, Chcv8GpuSession, CAVITY_MAGIC_V8, CHCL_MAGIC};
use cavity_v8::Chcv8Weights;

pub const CAVITY_MAGIC: &[u8; 8] = b"CHCV0002";
pub const CAVITY_MAGIC_V3: &[u8; 8] = b"CHCV0003";
pub const CAVITY_MAGIC_V4: &[u8; 8] = b"CHCV0004";
const HOP_MS: f64 = 8.0;
/// Mulberry32 seed for the `CHCV0004` breath-noise and phase-dispersion draws (`crate::math::Rng`).
const DUAL_RNG_SEED: u32 = 0xC41C_0004;
const EMA_TAU_S: f64 = 0.60;
const DEFAULT_BAND_F_LO: f32 = 65.0;
const DEFAULT_BAND_F_HI: f32 = 7600.0;
const RMS_KEEP_EXP: f64 = 0.25;

/// Physical voice summary passed into `CausalWolaCavity` before it is packed into the feature vector.
///
/// Defaults are the adult-male spoken rest (`f0 = 84.5 Hz`, unit tract scales, epilarynx `0.76`,
/// breathiness `0.08`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityVoiceCond {
    pub is_female: bool,
    pub f0_hz: f64,
    pub pharynx_scale: f64,
    pub oral_scale: f64,
    pub epilarynx: f64,
    pub breathiness: f64,
}

impl Default for CavityVoiceCond {
    fn default() -> Self {
        Self { is_female: false, f0_hz: 84.5, pharynx_scale: 1.0, oral_scale: 1.0, epilarynx: 0.76, breathiness: 0.08 }
    }
}

impl CavityVoiceCond {
    /// Pack into the six voice-conditioning channels `CHCV0002` reads.
    pub fn encode(self) -> [f32; 6] {
        [
            if self.is_female { 1.0 } else { -1.0 },
            log2(self.f0_hz.max(50.0) / 120.0) as f32,
            (((self.pharynx_scale - 1.0) * 4.0) as f32).clamp(-1.5, 1.5),
            (((self.oral_scale - 1.0) * 4.0) as f32).clamp(-1.5, 1.5),
            (((self.epilarynx - 0.76) * 3.0) as f32).clamp(-1.5, 1.5),
            (((self.breathiness - 0.08) * 5.0) as f32).clamp(-1.5, 1.5),
        ]
    }
}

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

/// Immutable, shareable quantized weights for `CausalWolaCavity` (`CHCV0002`).
#[derive(Clone, Debug)]
pub struct CavityWeights {
    pub in_ch: usize,
    pub d: usize,
    pub n_bands: usize,
    pub max_db: f32,
    pub smooth_tau_s: f32,
    /// Analysis-band lower edge (Hz).
    pub band_f_lo: f32,
    /// Analysis-band upper edge (Hz).
    pub band_f_hi: f32,
    /// Voice-conditioning channels packed after the four spectral summaries.
    pub n_voice_ch: usize,
    /// One-hot emotion channels.
    pub n_emo_ch: usize,
    /// Text-span channels.
    pub n_text_ch: usize,
    /// Streaming lookahead in WOLA hops (`0` for `CHCV0002`, e.g. `4` = 32 ms for `CHCV0003`).
    pub lookahead_hops: usize,
    /// Analysis hop in milliseconds. `8.0` for `CHCV0002` / `CHCV0003` (bit-identical hop).
    /// `CHCV0004` stores the value and clamps it to `2.0..=16.0`.
    pub hop_ms: f32,
    /// Breath-noise synthesis bands (`0` unless `CHCV0004`).
    pub n_noise_bands: usize,
    /// High-frequency phase-dispersion bands (`0` unless `CHCV0004`).
    pub n_phase_bands: usize,
    inp: Linear,
    blocks: Vec<CausalDwBlock>,
    gru: GruWeights,
    out_ln: LayerNorm,
    out: Linear,
    /// `CHCV0004` dual head: `Linear(n_noise_bands + n_phase_bands, d)`. `None` for V2/V3 and for
    /// V4 blobs that declare no noise or phase bands.
    out_dual: Option<Linear>,
    /// Optional `CHCV0005` causal streaming Vocos-24k post-stage (`None` for V2/V3/V4/V8).
    v5: Option<Box<Chcv5Weights>>,
    /// Optional `CHCV0008` full non-causal whole-phrase stage (`None` for V2..V7).
    v8: Option<Box<Chcv8Weights>>,
    raw_magic: [u8; 8],
    raw_len: usize,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("CHCV0002 truncated at {} (need {})", self.pos, n));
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
            return Err(format!("CHCV0002 mat shape mismatch: got ({rows},{cols}), want ({exp_rows},{exp_cols})"));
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
    /// True if this `CHCV0008` Japanese cavity expects the 15-ch JA phoneme `plan.cavity_spans`
    /// (`FLAG_JA_PHON_SPANS`, bit 7) instead of legacy coarse English text spans.
    pub fn has_ja_phon_spans(&self) -> bool {
        self.v8.as_ref().is_some_and(|v| v.has_ja_phon_spans())
    }

    /// Parse a `CHCV0002`..`CHCV0006` binary blob (standalone or embedded in `CHCF0002` `flags & 8`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic == CAVITY_MAGIC_V8 {
            let v4_len = r.u32()? as usize;
            let v4_slice = r.take(v4_len)?;
            let v4 = Self::from_bytes(v4_slice)?;
            if v4.v5.is_some() || v4.v8.is_some() {
                return Err("CHCV0008 cannot nest another CHCV0005..CHCV0008".into());
            }
            let v8 = Chcv8Weights::parse_after_v4(&mut r)?;
            let mut inner = (*v4).clone();
            inner.v8 = Some(Box::new(v8));
            inner.raw_magic = *CAVITY_MAGIC_V8;
            inner.raw_len = r.pos;
            return Ok(Arc::new(inner));
        }
        if magic == CAVITY_MAGIC_V5 || magic == CAVITY_MAGIC_V6 || magic == CAVITY_MAGIC_V7 {
            let direct_48k = magic == CAVITY_MAGIC_V6 || magic == CAVITY_MAGIC_V7;
            let is_v7 = magic == CAVITY_MAGIC_V7;
            let v4_len = r.u32()? as usize;
            let v4_slice = r.take(v4_len)?;
            let v4 = Self::from_bytes(v4_slice)?;
            if v4.v5.is_some() || v4.v8.is_some() {
                return Err("CHCV0005..CHCV0007 cannot nest another CHCV0005..CHCV0008".into());
            }
            let v5 = Chcv5Weights::parse_after_v4(&mut r, direct_48k, is_v7)?;
            let mut inner = (*v4).clone();
            inner.v5 = Some(Box::new(v5));
            inner.raw_magic = magic.try_into().unwrap();
            inner.raw_len = r.pos;
            return Ok(Arc::new(inner));
        }
        let version = if magic == CAVITY_MAGIC {
            2u8
        } else if magic == CAVITY_MAGIC_V3 {
            3
        } else if magic == CAVITY_MAGIC_V4 {
            4
        } else {
            return Err("Invalid CHCV0002..CHCV0006 header".into());
        };
        let in_ch = r.u16()? as usize;
        let d = r.u16()? as usize;
        let n_bands = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let max_db = r.f32()?;
        let smooth_tau_s = r.f32()?;
        let k_size = r.u16()? as usize;
        let band_f_lo = r.f32()?;
        let band_f_hi = r.f32()?;
        let n_voice_ch = r.u16()? as usize;
        let n_emo_ch = r.u16()? as usize;
        let n_text_ch = r.u16()? as usize;
        // V3 keeps the historical `.min(32)` clamp so existing blobs stay bit-identical.
        // V4 extends the streaming lookahead budget to 48 hops.
        let lookahead_hops = if version == 4 {
            (r.u16()? as usize).min(48)
        } else if version == 3 {
            (r.u16()? as usize).min(32)
        } else {
            0
        };
        let hop_ms = if version == 4 { r.f32()?.clamp(2.0, 16.0) } else { HOP_MS as f32 };
        let n_noise_bands = if version == 4 { r.u16()? as usize } else { 0 };
        let n_phase_bands = if version == 4 { r.u16()? as usize } else { 0 };
        let mut dils = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            dils.push(r.u16()? as usize);
        }
        let expected_in_ch = 2 * n_bands + 4 + n_voice_ch + n_emo_ch + n_text_ch;
        if in_ch != expected_in_ch || n_bands == 0 || d == 0 || k_size == 0 {
            return Err(format!("CHCV0002 invalid dimensions: in_ch={in_ch} (want {expected_in_ch}) d={d} nb={n_bands} k={k_size}"));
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
        let n_dual = n_noise_bands + n_phase_bands;
        let out_dual = if version == 4 && n_dual > 0 { Some(r.linear(n_dual, d)?) } else { None };

        Ok(Arc::new(Self {
            in_ch,
            d,
            n_bands,
            max_db,
            smooth_tau_s,
            band_f_lo,
            band_f_hi,
            n_voice_ch,
            n_emo_ch,
            n_text_ch,
            lookahead_hops,
            hop_ms,
            n_noise_bands,
            n_phase_bands,
            inp,
            blocks,
            gru,
            out_ln,
            out,
            out_dual,
            v5: None,
            v8: None,
            raw_magic: magic.try_into().unwrap(),
            raw_len: r.pos,
        }))
    }

    /// Parse `CHCV0008` in DSP-only mode (embedded `CHCV0004` fallback + ~207 KB `CHCV0008` DSP
    /// tables and `S1FstemW`, skipping the ~165 MB CPU neural matrices when WebGPU runs Stage 1/RFM/Vocos).
    /// Non-`CHCV0008` blobs delegate directly to [`Self::from_bytes`].
    pub fn from_bytes_dsp_only(bytes: &[u8]) -> Result<Arc<Self>, String> {
        if bytes.len() >= 8 && &bytes[0..8] == CAVITY_MAGIC_V8 {
            let mut r = Reader { buf: bytes, pos: 8 };
            let v4_len = r.u32()? as usize;
            let v4_slice = r.take(v4_len)?;
            let v4 = Self::from_bytes(v4_slice)?;
            if v4.v5.is_some() || v4.v8.is_some() {
                return Err("CHCV0008 cannot nest another CHCV0005..CHCV0008".into());
            }
            let v8 = Chcv8Weights::parse_dsp_only_after_v4(&mut r)?;
            let mut inner = (*v4).clone();
            inner.v8 = Some(Box::new(v8));
            inner.raw_magic = *CAVITY_MAGIC_V8;
            inner.raw_len = bytes.len();
            return Ok(Arc::new(inner));
        }
        Self::from_bytes(bytes)
    }

    /// 8-byte format header magic (`CAVITY_MAGIC`..`CAVITY_MAGIC_V8`).
    pub fn raw_magic(&self) -> &[u8; 8] {
        &self.raw_magic
    }

    /// Original encoded byte length of the parsed blob (without retaining the raw bytes in RAM).
    pub fn raw_len(&self) -> usize {
        self.raw_len
    }

    /// Construct zero-initialized `CHCV0002` identity weights for unit testing (outputs exact 0 dB gain).
    pub fn identity_for_test() -> Arc<Self> {
        Self::identity_bands(32, 6, 5, 16, DEFAULT_BAND_F_LO, DEFAULT_BAND_F_HI)
    }

    /// Zero-gain identity weights with an explicit band count and conditioning width.
    pub fn identity_bands(n_bands: usize, n_voice_ch: usize, n_emo_ch: usize, n_text_ch: usize, band_f_lo: f32, band_f_hi: f32) -> Arc<Self> {
        let d = 16;
        let in_ch = 2 * n_bands + 4 + n_voice_ch + n_emo_ch + n_text_ch;
        let zlin = |r: usize, c: usize| Linear { rows: r, cols: c, w: vec![0.0; r * c], b: vec![0.0; r] };
        let zln = |n: usize| LayerNorm { w: vec![1.0; n], b: vec![0.0; n] };
        Arc::new(Self {
            in_ch,
            d,
            n_bands,
            max_db: 11.0,
            smooth_tau_s: 0.006,
            band_f_lo,
            band_f_hi,
            n_voice_ch,
            n_emo_ch,
            n_text_ch,
            lookahead_hops: 0,
            hop_ms: HOP_MS as f32,
            n_noise_bands: 0,
            n_phase_bands: 0,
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
            out: zlin(n_bands, d),
            out_dual: None,
            v5: None,
            v8: None,
            raw_magic: *CAVITY_MAGIC,
            raw_len: 0,
        })
    }

    /// Zero-gain `CHCV0004` identity weights (`hop_ms = 4`, lookahead 12 hops, 8 noise + 8 phase bands).
    ///
    /// `out_dual.b = -30` so `sigmoid(-30)` is a numerical zero: identity rendering adds no breath
    /// noise and no phase dispersion. A bias of `0` yields `sigmoid(0) = 0.5` and an audible dual path.
    pub fn identity_v4_for_test() -> Arc<Self> {
        let n_bands = 64usize;
        let n_voice_ch = 6usize;
        let n_emo_ch = 5usize;
        let n_text_ch = 16usize;
        let n_noise = 8usize;
        let n_phase = 8usize;
        let n_dual = n_noise + n_phase;
        let d = 16usize;
        let in_ch = 2 * n_bands + 4 + n_voice_ch + n_emo_ch + n_text_ch;
        let zlin = |r: usize, c: usize| Linear { rows: r, cols: c, w: vec![0.0; r * c], b: vec![0.0; r] };
        let zln = |n: usize| LayerNorm { w: vec![1.0; n], b: vec![0.0; n] };
        let mut out_dual = zlin(n_dual, d);
        out_dual.b.fill(-30.0);
        Arc::new(Self {
            in_ch,
            d,
            n_bands,
            max_db: 24.0,
            smooth_tau_s: 0.005,
            band_f_lo: 65.0,
            band_f_hi: 18000.0,
            n_voice_ch,
            n_emo_ch,
            n_text_ch,
            lookahead_hops: 12,
            hop_ms: 4.0,
            n_noise_bands: n_noise,
            n_phase_bands: n_phase,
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
            out: zlin(n_bands, d),
            out_dual: Some(out_dual),
            v5: None,
            v8: None,
            raw_magic: *CAVITY_MAGIC_V4,
            raw_len: 0,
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
    fs_out: f64,
    sample_count: u64,

    // Voice / emotion / text conditioning. `voice_cond_vec` is the packed feature channels.
    voice_cond_vec: [f32; 6],
    emo_id: u8,
    emo_intensity: f32,
    cavity_lang: u8,
    cjk_lora: Option<Arc<ChclWeights>>,
    zh_cavity: Option<Arc<CavityWeights>>,
    ja_cavity: Option<Arc<CavityWeights>>,
    text_spans: Vec<[f64; 17]>,
    span_cursor: usize,

    // Streaming WOLA ring buffers
    in_ring: Vec<f64>,  // [win]
    in_pos: usize,
    out_ring: Vec<f64>, // [win]
    out_pos: usize,
    hop_count: usize,
    // Optional CHCV0003 streaming lookahead complex spectrum ring (`(L+1) * n_bins`)
    lookahead_hops: usize,
    delay_slots: usize,
    delay_pos: usize,
    spec_delay_re: Vec<f64>,
    spec_delay_im: Vec<f64>,

    // Scratch buffers (allocated once in new(), zero alloc in step()!)
    fft_re: Vec<f64>,   // [n_fft]
    fft_im: Vec<f64>,   // [n_fft]
    mp_re: Vec<f64>,    // [n_fft] minimum-phase cepstral scratch (used when full_band)
    mp_im: Vec<f64>,    // [n_fft]
    full_band: bool,    // true when band_f_hi > 8000 Hz (enables full-band + causal min-phase WOLA)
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

    // CHCV0004 dual path. Empty / inert unless `weights.out_dual` is present.
    // `crate::math::Rng` is the Mulberry32 generator (`next` ∈ [0, 1), `bipolar` ∈ [-1, 1)).
    has_dual: bool,
    noise_ring: Vec<f64>,
    noise_fft_re: Vec<f64>,
    noise_fft_im: Vec<f64>,
    noise_delay_re: Vec<f64>,
    noise_delay_im: Vec<f64>,
    x_lp: f64,
    rms2: f64,
    lp_a: f64,
    rms_a: f64,
    rng: Rng,
    w_noise_syn: Vec<f64>,
    w_phase_syn: Vec<f64>,
    dual_raw: Vec<f32>,
    dual_sm: Vec<f32>,
    prev_phi: Vec<f64>,
    phi_tmp: Vec<f64>,
    mag_buf: Vec<f64>,
    env_buf: Vec<f64>,
    /// Optional `CHCV0005` streaming Vocos-24k state (active at 48 kHz when `weights.v5` is present).
    v5_state: Option<Box<Chcv5State>>,
}

/// Band edges used by tilt / voicing summaries across `n_bands` log-spaced bands.
fn spectral_split(nb: usize) -> (usize, usize, usize, usize, usize) {
    let i_lo = (nb / 3).max(1).min(nb);
    let i_hi = ((2 * nb) / 3).min(nb.saturating_sub(1));
    let i_m0 = nb / 12;
    let i_m1 = (i_m0 + (nb / 3).max(1)).min(nb);
    let i_vh = ((17 * nb + 12) / 24).min(nb.saturating_sub(1));
    (i_lo, i_hi, i_m0, i_m1, i_vh)
}

fn build_basis(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, band_f_lo: f64, band_f_hi: f64) -> (Vec<f64>, Vec<f64>) {
    let mut centers = vec![0.0f64; n_bands];
    let log_lo = ln(band_f_lo.max(1.0));
    let log_hi = ln(band_f_hi.max(band_f_lo.max(1.0) + 1.0));
    for b in 0..n_bands {
        let frac = (b as f64) / ((n_bands - 1).max(1) as f64);
        centers[b] = exp(log_lo + frac * (log_hi - log_lo));
    }
    let log_c: Vec<f64> = centers.iter().map(|&c| ln(c)).collect();

    let full_band = band_f_hi > 8000.0;
    let mut w_syn = vec![0.0f64; n_bands * n_bins];
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        if f <= centers[0] {
            w_syn[fi] = 1.0;
        } else if f >= centers[n_bands - 1] {
            let v = if full_band {
                let hi_taper_end = (band_f_hi + 3000.0).min(fs_out * 0.49);
                if hi_taper_end > band_f_hi + 10.0 && f < hi_taper_end {
                    0.5 * (1.0 + cos(PI * (f - band_f_hi) / (hi_taper_end - band_f_hi)))
                } else {
                    0.0
                }
            } else if f <= 8500.0 {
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

    let ana_max_f = if full_band { (band_f_hi + 400.0).min(fs_out * 0.49) } else { 7800.0 };
    let mut w_ana = w_syn.clone();
    for b in 0..n_bands {
        let row = &mut w_ana[b * n_bins..(b + 1) * n_bins];
        let mut s = 0.0;
        for fi in 0..n_bins {
            let f = (fi as f64) * fs_out / (n_fft as f64);
            if f > ana_max_f {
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

/// Log-spaced triangular synthesis weights. Interior bins partition unity between adjacent
/// centers. The first and last bands taper to zero across `[f_cut_lo, f_lo]` and `[f_hi, f_cut_hi]`.
/// Bins outside `[f_cut_lo, f_cut_hi]` stay zero.
fn build_log_tri_basis(n_bands: usize, n_bins: usize, fs_out: f64, n_fft: usize, f_lo: f64, f_hi: f64, f_cut_lo: f64, f_cut_hi: f64) -> Vec<f64> {
    let mut w = vec![0.0f64; n_bands * n_bins];
    if n_bands == 0 || n_bins == 0 {
        return w;
    }
    let log_lo = ln(f_lo.max(1.0));
    let log_hi = ln(f_hi.max(f_lo.max(1.0) + 1.0));
    let mut log_c = vec![0.0f64; n_bands];
    for b in 0..n_bands {
        let frac = (b as f64) / ((n_bands - 1).max(1) as f64);
        log_c[b] = log_lo + frac * (log_hi - log_lo);
    }
    let log_cut_lo = ln(f_cut_lo.max(1.0));
    let log_cut_hi = ln(f_cut_hi.max(f_cut_lo.max(1.0) + 1.0));
    for fi in 0..n_bins {
        let f = (fi as f64) * fs_out / (n_fft as f64);
        if f < f_cut_lo || f > f_cut_hi {
            continue;
        }
        let lf = ln(f.max(1.0));
        if n_bands == 1 {
            let lc = log_c[0];
            let t = if lf <= lc {
                if lc > log_cut_lo { (lf - log_cut_lo) / (lc - log_cut_lo) } else { 1.0 }
            } else if log_cut_hi > lc {
                (log_cut_hi - lf) / (log_cut_hi - lc)
            } else {
                1.0
            };
            w[fi] = t.clamp(0.0, 1.0);
        } else if lf <= log_c[0] {
            let den = log_c[0] - log_cut_lo;
            let t = if den > 1e-12 { (lf - log_cut_lo) / den } else { 1.0 };
            w[fi] = t.clamp(0.0, 1.0);
        } else if lf >= log_c[n_bands - 1] {
            let den = log_cut_hi - log_c[n_bands - 1];
            let t = if den > 1e-12 { (log_cut_hi - lf) / den } else { 1.0 };
            w[(n_bands - 1) * n_bins + fi] = t.clamp(0.0, 1.0);
        } else {
            let mut idx = 0usize;
            while idx + 1 < n_bands - 1 && log_c[idx + 1] < lf {
                idx += 1;
            }
            let t = (lf - log_c[idx]) / (log_c[idx + 1] - log_c[idx]);
            w[idx * n_bins + fi] = 1.0 - t;
            w[(idx + 1) * n_bins + fi] = t;
        }
    }
    w
}

impl CausalWolaCavity {
    pub fn new(fs_out: f64, weights: Arc<CavityWeights>, is_female: bool, f0_hz: f64) -> Self {
        // V2/V3 store `hop_ms == 8.0` exactly, so hop / win / n_fft match the old `HOP_MS` literal.
        let hop_ms = weights.hop_ms as f64;
        let hop = (js_round((hop_ms * 1e-3) * fs_out) as usize).max(1);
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
        let (w_syn, w_ana) = build_basis(nb, n_bins, fs_out, n_fft, weights.band_f_lo as f64, weights.band_f_hi as f64);
        let ema_a = exp(-(hop_ms * 1e-3) / EMA_TAU_S);
        let smooth_a = exp(-(hop_ms * 1e-3) / (weights.smooth_tau_s.max(1e-4) as f64)) as f32;
        let dw_states = weights.blocks.iter().map(|b| CausalDwState::new(b.k_size, b.dil, d)).collect();
        let mut voice_cond_vec = [0.0f32; 6];
        voice_cond_vec[0] = if is_female { 1.0 } else { -1.0 };
        voice_cond_vec[1] = log2(f0_hz.max(50.0) / 120.0) as f32;
        let lookahead_hops = weights.lookahead_hops;
        let delay_slots = if lookahead_hops > 0 { lookahead_hops + 1 } else { 0 };
        let has_dual = weights.out_dual.is_some();
        let n_noise = weights.n_noise_bands;
        let n_phase = weights.n_phase_bands;
        let n_dual = n_noise + n_phase;
        let (noise_ring, noise_fft_re, noise_fft_im, noise_delay_re, noise_delay_im, w_noise_syn, w_phase_syn, dual_raw, dual_sm, prev_phi, phi_tmp, mag_buf, env_buf, lp_a, rms_a) =
            if has_dual {
                (
                    vec![0.0; win],
                    vec![0.0; n_fft],
                    vec![0.0; n_fft],
                    vec![0.0; delay_slots * n_bins],
                    vec![0.0; delay_slots * n_bins],
                    build_log_tri_basis(n_noise, n_bins, fs_out, n_fft, 600.0, 10500.0, 450.0, 12000.0),
                    build_log_tri_basis(n_phase, n_bins, fs_out, n_fft, 1200.0, 14000.0, 900.0, 16000.0),
                    vec![0.0; n_dual],
                    vec![0.0; n_dual],
                    vec![0.0; n_bins],
                    vec![0.0; n_bins],
                    vec![0.0; n_bins],
                    vec![0.0; n_bins],
                    exp(-2.0 * PI * 750.0 / fs_out),
                    exp(-1.0 / (0.035 * fs_out)),
                )
            } else {
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    0.0,
                    0.0,
                )
            };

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
            lookahead_hops,
            delay_slots,
            delay_pos: 0,
            spec_delay_re: vec![0.0; delay_slots * n_bins],
            spec_delay_im: vec![0.0; delay_slots * n_bins],
            fft_re: vec![0.0; n_fft],
            fft_im: vec![0.0; n_fft],
            mp_re: vec![0.0; n_fft],
            mp_im: vec![0.0; n_fft],
            full_band: weights.band_f_hi > 8000.0,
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
            has_dual,
            noise_ring,
            noise_fft_re,
            noise_fft_im,
            noise_delay_re,
            noise_delay_im,
            x_lp: 0.0,
            rms2: 0.0,
            lp_a,
            rms_a,
            rng: Rng::new(DUAL_RNG_SEED),
            w_noise_syn,
            w_phase_syn,
            dual_raw,
            dual_sm,
            prev_phi,
            phi_tmp,
            mag_buf,
            env_buf,
            fs_out,
            sample_count: 0,
            voice_cond_vec,
            emo_id: 0,
            emo_intensity: 0.0,
            cavity_lang: 0,
            cjk_lora: None,
            zh_cavity: None,
            ja_cavity: None,
            text_spans: Vec::new(),
            span_cursor: 0,
            v5_state: if (fs_out - 48_000.0).abs() <= 1.0 {
                weights.v5.as_ref().map(|w5| Box::new(Chcv5State::new(w5)))
            } else {
                None
            },
            weights,
        }
    }

    /// Update sex and f0 only. Tract, epilarynx and breathiness channels stay as last set.
    pub fn set_voice_cond(&mut self, is_female: bool, f0_hz: f64) {
        self.voice_cond_vec[0] = if is_female { 1.0 } else { -1.0 };
        self.voice_cond_vec[1] = log2(f0_hz.max(50.0) / 120.0) as f32;
    }

    /// Pack the full voice summary into the six conditioning channels.
    pub fn set_voice_cond_full(&mut self, vc: CavityVoiceCond) {
        self.voice_cond_vec = vc.encode();
    }

    /// Emotion one-hot index. Clamped to the five spoken emotions (`0..=4`).
    /// Sets intensity to `0.0` for Neutral and `1.0` for non-neutral emotions unless later overridden.
    pub fn set_emotion_id(&mut self, emo_id: u8) {
        self.emo_id = emo_id.min(4);
        self.emo_intensity = if self.emo_id == 0 { 0.0 } else { 1.0 };
    }

    /// Set continuous emotion intensity (`0.0` = Neutral/bit-identical, `1.0` = nominal, up to `1.5`).
    pub fn set_emotion_intensity(&mut self, intensity: f32) {
        self.emo_intensity = if self.emo_id == 0 || !intensity.is_finite() {
            0.0
        } else {
            intensity.clamp(0.0, 1.5)
        };
    }

    /// Select active language bank (`0` = English bit-identical, `1` = Mandarin, `2` = Japanese).
    pub fn set_cavity_lang(&mut self, lang: u8) {
        self.cavity_lang = lang.min(2);
    }

    pub fn cavity_lang(&self) -> u8 {
        self.cavity_lang
    }

    /// Attach or clear optional `CHCL0003` CJK LoRA cavity adapter weights.
    pub fn set_cjk_lora_weights(&mut self, lora: Option<Arc<ChclWeights>>) {
        self.cjk_lora = lora;
    }

    /// Attach or clear optional dedicated native Mandarin `CHCV0008` cavity weights (`cavity_lang == 1`).
    /// Never consulted for English (`0`) or Japanese (`2`).
    pub fn set_zh_cavity_weights(&mut self, zh: Option<Arc<CavityWeights>>) {
        self.zh_cavity = zh;
    }

    /// Attach or clear optional dedicated native Japanese `CHCV0008` cavity weights (`cavity_lang == 2`).
    /// Never consulted for English (`0`) or Mandarin (`1`).
    pub fn set_ja_cavity_weights(&mut self, ja: Option<Arc<CavityWeights>>) {
        self.ja_cavity = ja;
    }

    /// Replace the text spans and rewind the span cursor. Does not reset `sample_count`, so a
    /// continuous streaming clock stays aligned with audio that is already in flight.
    pub fn set_text_spans(&mut self, spans: &[[f64; 17]]) {
        self.text_spans.clear();
        self.text_spans.extend_from_slice(spans);
        self.span_cursor = 0;
        if let Some(ref mut v5) = self.v5_state {
            v5.reset_span_cursor();
        }
    }

    pub fn clear_text_spans(&mut self) {
        self.text_spans.clear();
        self.span_cursor = 0;
        if let Some(ref mut v5) = self.v5_state {
            v5.reset_span_cursor();
        }
    }

    pub fn latency_samples(&self) -> usize {
        let base = self.win - 1 + self.lookahead_hops * self.hop;
        if let Some(ref v5) = self.v5_state {
            if self.weights.v5.as_ref().is_some_and(|w5| w5.direct_48k) {
                return v5.latency_samples_48k();
            }
            base + v5.latency_samples_48k()
        } else {
            base
        }
    }

    /// True when the `CHCV0005`/`CHCV0006` 48 kHz causal Vocos stage is actively running (not delegated to `CHCV0004`).
    pub fn is_v5_active(&self) -> bool {
        self.v5_state.is_some()
    }

    /// True when single-stage `CHCV0006` is bypassing the embedded `CHCV0004` WOLA at 48 kHz.
    pub fn is_direct_48k(&self) -> bool {
        self.v5_state.is_some() && self.weights.v5.as_ref().is_some_and(|w5| w5.direct_48k)
    }

    /// True when `CHCV0008` whole-phrase non-causal cavity is loaded and active at 48 kHz.
    /// Non-48 kHz output rates (e.g. 16 kHz Bluetooth) delegate cleanly to embedded `CHCV0004`.
    pub fn is_noncausal_active(&self) -> bool {
        (self.fs_out - 48_000.0).abs() <= 1.0 && self.weights.v8.is_some()
    }

    /// Run `CHCV0008` whole-phrase non-causal processing on raw 48 kHz FDTD audio (`sample-0` aligned).
    /// Returns `None` if `CHCV0008` is inactive (non-48 kHz, V2..V7 weights, `dsp_only` weights,
    /// or `cavity_lang > 0` without loaded native Mandarin or `CHCL0003` CJK LoRA weights).
    pub fn process_phrase_noncausal(&self, x48: &[f32], t0_sec: f64, seed: u32) -> Option<Vec<f32>> {
        if !self.is_noncausal_active() {
            return None;
        }
        if self.cavity_lang == 1 {
            if let Some(zh_w8) = self.zh_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                if zh_w8.has_cpu_weights() {
                    return Some(zh_w8.process_phrase_48k_lang(
                        x48, t0_sec, &self.voice_cond_vec, 0, 0.0, &self.text_spans, seed,
                        0, None,
                    ));
                }
            }
        }
        if self.cavity_lang == 2 {
            if let Some(ja_w8) = self.ja_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                if ja_w8.has_cpu_weights() {
                    return Some(ja_w8.process_phrase_48k_lang(
                        x48, t0_sec, &self.voice_cond_vec, 0, 0.0, &self.text_spans, seed,
                        0, None,
                    ));
                }
            }
        }
        if self.cavity_lang > 0 && self.cjk_lora.is_none() {
            return None;
        }
        let w8 = self.weights.v8.as_ref()?;
        if !w8.has_cpu_weights() {
            return None;
        }
        Some(w8.process_phrase_48k_lang(
            x48, t0_sec, &self.voice_cond_vec, self.emo_id, self.emo_intensity, &self.text_spans, seed,
            self.cavity_lang, self.cjk_lora.as_deref(),
        ))
    }

    /// Stage 1 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage1(
        &self,
        x48: &[f32],
        t0_sec: f64,
        seed: u32,
        skip_s1: bool,
    ) -> Option<Chcv8GpuSession> {
        if !self.is_noncausal_active() {
            return None;
        }
        if self.cavity_lang == 1 {
            if let Some(zh_w8) = self.zh_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return zh_w8.gpu_stage1_prep(
                    x48, t0_sec, &self.voice_cond_vec, 0, 0.0, &self.text_spans, seed,
                    skip_s1, 0, None,
                );
            }
        }
        if self.cavity_lang == 2 {
            if let Some(ja_w8) = self.ja_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return ja_w8.gpu_stage1_prep(
                    x48, t0_sec, &self.voice_cond_vec, 0, 0.0, &self.text_spans, seed,
                    skip_s1, 0, None,
                );
            }
        }
        if self.cavity_lang > 0 && !skip_s1 && self.cjk_lora.is_none() {
            return None;
        }
        let w8 = self.weights.v8.as_ref()?;
        w8.gpu_stage1_prep(
            x48, t0_sec, &self.voice_cond_vec, self.emo_id, self.emo_intensity, &self.text_spans, seed,
            skip_s1, self.cavity_lang, self.cjk_lora.as_deref(),
        )
    }

    /// Stage 2 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage2(
        &self,
        sess: &mut Chcv8GpuSession,
        draft_raw_head: &[f32],
    ) -> Result<(), String> {
        if self.cavity_lang == 1 {
            if let Some(zh_w8) = self.zh_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return zh_w8.gpu_stage2_from_draft_head(sess, draft_raw_head);
            }
        }
        if self.cavity_lang == 2 {
            if let Some(ja_w8) = self.ja_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return ja_w8.gpu_stage2_from_draft_head(sess, draft_raw_head);
            }
        }
        let w8 = self.weights.v8.as_ref().ok_or_else(|| "CHCV0008 inactive".to_string())?;
        w8.gpu_stage2_from_draft_head(sess, draft_raw_head)
    }

    /// Stage 3 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage3(
        &self,
        sess: &Chcv8GpuSession,
        final_raw_head: &[f32],
    ) -> Result<Vec<f32>, String> {
        if self.cavity_lang == 1 {
            if let Some(zh_w8) = self.zh_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return zh_w8.gpu_stage3_finish(sess, final_raw_head);
            }
        }
        if self.cavity_lang == 2 {
            if let Some(ja_w8) = self.ja_cavity.as_ref().and_then(|w| w.v8.as_ref()) {
                return ja_w8.gpu_stage3_finish(sess, final_raw_head);
            }
        }
        let w8 = self.weights.v8.as_ref().ok_or_else(|| "CHCV0008 inactive".to_string())?;
        w8.gpu_stage3_finish(sess, final_raw_head)
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.in_pos = 0;
        self.out_ring.fill(0.0);
        self.out_pos = 0;
        self.hop_count = 0;
        self.spec_delay_re.fill(0.0);
        self.spec_delay_im.fill(0.0);
        self.delay_pos = 0;
        self.prev_rel.fill(0.0);
        self.prev_rel_tot = 0.0;
        self.run_tot = 0.0;
        self.frame_started = false;
        for st in &mut self.dw_states {
            st.reset();
        }
        self.gru_h.fill(0.0);
        self.db_sm.fill(0.0);
        self.sample_count = 0;
        self.span_cursor = 0;
        self.noise_ring.fill(0.0);
        self.noise_delay_re.fill(0.0);
        self.noise_delay_im.fill(0.0);
        self.x_lp = 0.0;
        self.rms2 = 0.0;
        self.dual_sm.fill(0.0);
        self.prev_phi.fill(0.0);
        self.rng = Rng::new(DUAL_RNG_SEED);
        if let Some(ref mut v5) = self.v5_state {
            v5.reset();
        }
    }

    #[inline]
    pub fn step(&mut self, x: f64) -> f64 {
        let t = ((self.sample_count + 1) as f64) / self.fs_out;
        self.step_at(x, t)
    }

    /// Strictly causal single-sample step using an explicit voice timeline clock `t_sec`
    /// so `CHCV0002` text spans stay aligned with `HumanVoice::clock` even if cavity weights
    /// are loaded late or `spoken_english` is toggled during a long session.
    #[inline]
    pub fn step_at(&mut self, x: f64, t_sec: f64) -> f64 {
        // Single-stage `CHCV0006` at 48 kHz bypasses embedded `CHCV0004` WOLA completely,
        // feeding raw FDTD audio straight into DirectCausalMelV6 -> CausalVocosS2_V8.
        if let Some(ref mut v5) = self.v5_state {
            if let Some(ref w5) = self.weights.v5 {
                if w5.direct_48k {
                    self.sample_count += 1;
                    return v5.step_48k(
                        w5,
                        x,
                        t_sec,
                        &self.voice_cond_vec,
                        self.emo_id,
                        self.emo_intensity,
                        &self.text_spans,
                    );
                }
            }
        }
        // Write current sample into causal input ring
        let write_idx = self.in_pos;
        self.in_ring[write_idx] = x;
        if self.has_dual {
            // Pitch-synchronous glottal envelope: 750 Hz one-pole on the waveform, 35 ms RMS.
            self.x_lp = self.lp_a * self.x_lp + (1.0 - self.lp_a) * x;
            self.rms2 = self.rms_a * self.rms2 + (1.0 - self.rms_a) * self.x_lp * self.x_lp;
            let glottal_mod = (self.x_lp.max(0.0) / sqrt(self.rms2 + 1e-10)).min(2.5);
            // Sum of 4 Mulberry32 uniforms, centered, scaled to unit variance (`sqrt(3)`).
            let u = (self.rng.next() + self.rng.next() + self.rng.next() + self.rng.next() - 2.0) * 1.7320508075688772;
            self.noise_ring[write_idx] = u * (0.35 + 0.65 * glottal_mod);
        }
        self.in_pos += 1;
        if self.in_pos == self.win {
            self.in_pos = 0;
        }
        self.hop_count += 1;
        self.sample_count += 1;
        if self.hop_count == self.hop {
            self.hop_count = 0;
            self.process_frame(t_sec);
        }
        // Pop delayed overlap-added sample from output ring
        let y = self.out_ring[self.out_pos];
        self.out_ring[self.out_pos] = 0.0;
        self.out_pos += 1;
        if self.out_pos == self.win {
            self.out_pos = 0;
        }
        if let Some(ref mut v5) = self.v5_state {
            if let Some(ref w5) = self.weights.v5 {
                let v4_lat_s = ((self.win.saturating_sub(1) + self.lookahead_hops * self.hop) as f64) / self.fs_out;
                return v5.step_48k(
                    w5,
                    y,
                    (t_sec - v4_lat_s).max(0.0),
                    &self.voice_cond_vec,
                    self.emo_id,
                    self.emo_intensity,
                    &self.text_spans,
                );
            }
        }
        y
    }

    /// Window `noise_ring` and forward-FFT it into `noise_fft_*`. Same alignment as the signal frame.
    fn analyze_noise(&mut self) {
        let win = self.win;
        let n_fft = self.n_fft;
        for i in 0..win {
            let idx = (self.in_pos + i) % win;
            self.noise_fft_re[i] = self.noise_ring[idx] * self.window[i];
        }
        for i in win..n_fft {
            self.noise_fft_re[i] = 0.0;
        }
        self.noise_fft_im.fill(0.0);
        self.fft.transform(&mut self.noise_fft_re, &mut self.noise_fft_im);
    }

    /// All-pass phase dispersion, then envelope-shaped pitch-synchronous breath noise.
    /// `fft_re/im[0..n_bins]` hold the positive spectrum (not yet conjugated).
    fn apply_dual_spectrum(&mut self) {
        let n_bins = self.n_bins;
        let n_noise = self.weights.n_noise_bands;
        let n_phase = self.weights.n_phase_bands;
        let last = (n_bins - 1) as i32;

        for fi in 0..n_bins {
            let u = self.rng.bipolar();
            self.phi_tmp[fi] = u;
        }
        for fi in 0..n_bins {
            let mut acc = 0.0;
            let fi_i = fi as i32;
            for k in -4i32..=4 {
                let j = (fi_i + k).clamp(0, last) as usize;
                acc += self.phi_tmp[j];
            }
            let sm = acc / 9.0;
            let leak = 0.50 * self.prev_phi[fi] + 0.50 * (sm * 1.8);
            self.prev_phi[fi] = leak;
            let mut phase_rad = 0.0;
            for b in 0..n_phase {
                let wt = self.w_phase_syn[b * n_bins + fi];
                if wt != 0.0 {
                    phase_rad += wt * (self.dual_sm[n_noise + b] as f64);
                }
            }
            let phi = leak * phase_rad;
            let c = cos(phi);
            let s = sin(phi);
            let re = self.fft_re[fi];
            let im = self.fft_im[fi];
            let re2 = re * c - im * s;
            let im2 = re * s + im * c;
            self.fft_re[fi] = re2;
            self.fft_im[fi] = im2;
            self.mag_buf[fi] = sqrt(re2 * re2 + im2 * im2);
        }
        for fi in 0..n_bins {
            let mut acc = 0.0;
            let fi_i = fi as i32;
            for k in -5i32..=5 {
                let j = (fi_i + k).clamp(0, last) as usize;
                acc += self.mag_buf[j];
            }
            self.env_buf[fi] = acc / 11.0;
        }
        let mut energy = 0.0;
        for fi in 0..n_bins {
            let re = self.noise_fft_re[fi];
            let im = self.noise_fft_im[fi];
            energy += re * re + im * im;
        }
        let n_rms = sqrt(energy / (n_bins as f64));
        let inv_rms = 1.0 / n_rms.max(1e-8);
        for fi in 0..n_bins {
            let mut noise_mix = 0.0;
            for b in 0..n_noise {
                let wt = self.w_noise_syn[b * n_bins + fi];
                if wt != 0.0 {
                    noise_mix += wt * (self.dual_sm[b] as f64);
                }
            }
            let scale = noise_mix * self.env_buf[fi] * inv_rms;
            self.fft_re[fi] += scale * self.noise_fft_re[fi];
            self.fft_im[fi] += scale * self.noise_fft_im[fi];
        }
    }

    /// Conjugate-symmetric packing for the forward-FFT inverse: `(re, -im)` and mirror `(re, +im)`.
    fn write_hermitian(&mut self) {
        let n_bins = self.n_bins;
        let n_fft = self.n_fft;
        for fi in 0..n_bins {
            let re = self.fft_re[fi];
            let im = self.fft_im[fi];
            self.fft_im[fi] = -im;
            if fi > 0 && fi < n_bins - 1 {
                let m = n_fft - fi;
                self.fft_re[m] = re;
                self.fft_im[m] = im;
            }
        }
    }

    fn process_frame(&mut self, t_sec: f64) {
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
        if self.has_dual {
            self.analyze_noise();
        }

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

        // tilt = mean(rel[i_hi..]) - mean(rel[..i_lo]), voic = mean(rel[i_m0..i_m1]) - mean(rel[i_vh..]).
        let (i_lo, i_hi, i_m0, i_m1, i_vh) = spectral_split(nb);
        let mut s_hi = 0.0f32;
        for b in i_hi..nb {
            s_hi += self.feat[b];
        }
        let mut s_lo = 0.0f32;
        for b in 0..i_lo {
            s_lo += self.feat[b];
        }
        let tilt = s_hi / ((nb.saturating_sub(i_hi)).max(1) as f32) - s_lo / (i_lo.max(1) as f32);

        let mut s_mid = 0.0f32;
        for b in i_m0..i_m1 {
            s_mid += self.feat[b];
        }
        let mut s_vh = 0.0f32;
        for b in i_vh..nb {
            s_vh += self.feat[b];
        }
        let n_mid = i_m1.saturating_sub(i_m0).max(1) as f32;
        let voic = s_mid / n_mid - s_vh / ((nb.saturating_sub(i_vh)).max(1) as f32);

        self.feat[2 * nb] = rel_tot;
        self.feat[2 * nb + 1] = delta_tot;
        self.feat[2 * nb + 2] = tilt;
        self.feat[2 * nb + 3] = voic;

        let n_voice = self.weights.n_voice_ch;
        let n_emo = self.weights.n_emo_ch;
        let n_text = self.weights.n_text_ch;
        let mut off = 2 * nb + 4;
        let n_copy = n_voice.min(6);
        if n_copy > 0 {
            self.feat[off..off + n_copy].copy_from_slice(&self.voice_cond_vec[..n_copy]);
        }
        if n_voice > n_copy {
            self.feat[off + n_copy..off + n_voice].fill(0.0);
        }
        off += n_voice;
        if n_emo > 0 {
            self.feat[off..off + n_emo].fill(0.0);
            let id = self.emo_id as usize;
            if id < n_emo {
                self.feat[off + id] = 1.0;
            }
            off += n_emo;
        }
        if n_text > 0 {
            self.feat[off..off + n_text].fill(0.0);
            let t = t_sec;
            while self.span_cursor < self.text_spans.len() && self.text_spans[self.span_cursor][1] <= t {
                self.span_cursor += 1;
            }
            if self.span_cursor < self.text_spans.len() {
                let sp = self.text_spans[self.span_cursor];
                if t >= sp[0] && t <= sp[1] {
                    let n_static = n_text.saturating_sub(1).min(15);
                    for i in 0..n_static {
                        self.feat[off + i] = sp[2 + i] as f32;
                    }
                    if n_text >= 16 {
                        let prog = ((t - sp[0]) / (sp[1] - sp[0]).max(0.01)) as f32;
                        self.feat[off + 15] = prog.clamp(0.0, 1.0);
                    }
                }
            }
        }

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
        if let Some(dual) = w.out_dual.as_ref() {
            dual.apply(&self.h_ln, &mut self.dual_raw);
        }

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
        if self.has_dual {
            // `sigmoid(0) = 0.5` is not an identity dual path. Identity weights set `b = -30`
            // so `sigmoid(-30)` is ~0 and both breath noise and phase dispersion stay off.
            // `b = 0` opens the path at half scale (`0.21` noise mix, `0.625` rad).
            let n_noise = self.weights.n_noise_bands;
            let n_dual = self.dual_raw.len();
            for i in 0..n_dual {
                let v = self.dual_raw[i];
                let mapped = if i < n_noise { 0.42 * sigmoid_f32(v) } else { 1.25 * sigmoid_f32(v) };
                if !self.frame_started {
                    self.dual_sm[i] = mapped;
                } else {
                    self.dual_sm[i] = a * self.dual_sm[i] + b_sm * mapped;
                }
            }
        }
        self.frame_started = true;

        // Streaming lookahead spectrum ring (CHCV0003): push current X[t], pop X[t - L]
        // so db_sm[t] (having seen L hops = L * 8 ms of future acoustic + text context) filters X[t - L].
        if self.lookahead_hops > 0 {
            let write_off = self.delay_pos * n_bins;
            let read_slot = (self.delay_pos + 1) % self.delay_slots;
            let read_off = read_slot * n_bins;
            self.spec_delay_re[write_off..write_off + n_bins].copy_from_slice(&self.fft_re[..n_bins]);
            self.spec_delay_im[write_off..write_off + n_bins].copy_from_slice(&self.fft_im[..n_bins]);
            self.fft_re[..n_bins].copy_from_slice(&self.spec_delay_re[read_off..read_off + n_bins]);
            self.fft_im[..n_bins].copy_from_slice(&self.spec_delay_im[read_off..read_off + n_bins]);
            if self.has_dual {
                self.noise_delay_re[write_off..write_off + n_bins].copy_from_slice(&self.noise_fft_re[..n_bins]);
                self.noise_delay_im[write_off..write_off + n_bins].copy_from_slice(&self.noise_fft_im[..n_bins]);
                self.noise_fft_re[..n_bins].copy_from_slice(&self.noise_delay_re[read_off..read_off + n_bins]);
                self.noise_fft_im[..n_bins].copy_from_slice(&self.noise_delay_im[read_off..read_off + n_bins]);
            }
            self.delay_pos = read_slot;
        }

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
        // Legacy 32-band CHCV0002 keeps 8 kHz-matched RMS preservation bit-identical;
        // 64-band full-band CHCV0003/0004 applies pure linear minimum-phase 3D acoustic transfer.
        let adj = if self.full_band {
            1.0
        } else {
            pow((p0 / p1).clamp(0.1, 10.0), RMS_KEEP_EXP)
        };
        if self.full_band {
            // Causal minimum-phase complex transfer H(f) = exp(ln(G(f)) + j * Hilbert(ln(G(f))))
            // using pre-allocated cepstral buffers (zero heap allocation, exact physical causality).
            for fi in 0..n_bins {
                let lg = ln((self.gain_buf[fi] * adj).max(1e-6));
                self.mp_re[fi] = lg;
                self.mp_im[fi] = 0.0;
                if fi > 0 && fi < n_bins - 1 {
                    let m = n_fft - fi;
                    self.mp_re[m] = lg;
                    self.mp_im[m] = 0.0;
                }
            }
            self.fft.transform(&mut self.mp_re, &mut self.mp_im);
            let inv_nf = 1.0 / (n_fft as f64);
            let half = n_fft / 2;
            self.mp_re[0] *= inv_nf;
            self.mp_im[0] = 0.0;
            for q in 1..half {
                self.mp_re[q] *= 2.0 * inv_nf;
                self.mp_im[q] = 0.0;
            }
            self.mp_re[half] *= inv_nf;
            self.mp_im[half] = 0.0;
            for q in (half + 1)..n_fft {
                self.mp_re[q] = 0.0;
                self.mp_im[q] = 0.0;
            }
            self.fft.transform(&mut self.mp_re, &mut self.mp_im);
            if self.has_dual {
                // Positive spectrum only. Phase dispersion and breath noise run before the
                // conjugate that the inverse FFT consumes.
                for fi in 0..n_bins {
                    let mag = exp(self.mp_re[fi]);
                    let phi = self.mp_im[fi];
                    let hr = mag * cos(phi);
                    let hi = mag * sin(phi);
                    let xr = self.fft_re[fi];
                    let xi = self.fft_im[fi];
                    self.fft_re[fi] = xr * hr - xi * hi;
                    self.fft_im[fi] = xr * hi + xi * hr;
                }
                self.apply_dual_spectrum();
                self.write_hermitian();
            } else {
                for fi in 0..n_bins {
                    let mag = exp(self.mp_re[fi]);
                    let phi = self.mp_im[fi];
                    let hr = mag * cos(phi);
                    let hi = mag * sin(phi);
                    let xr = self.fft_re[fi];
                    let xi = self.fft_im[fi];
                    let re = xr * hr - xi * hi;
                    let im = xr * hi + xi * hr;
                    self.fft_re[fi] = re;
                    self.fft_im[fi] = -im;
                    if fi > 0 && fi < n_bins - 1 {
                        let m = n_fft - fi;
                        self.fft_re[m] = re;
                        self.fft_im[m] = im;
                    }
                }
            }
        } else if self.has_dual {
            for fi in 0..n_bins {
                let g = self.gain_buf[fi] * adj;
                self.fft_re[fi] *= g;
                self.fft_im[fi] *= g;
            }
            self.apply_dual_spectrum();
            self.write_hermitian();
        } else {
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

    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_linear(buf: &mut Vec<u8>, rows: usize, cols: usize) {
        push_linear_bias(buf, rows, cols, 0.0);
    }
    fn push_linear_bias(buf: &mut Vec<u8>, rows: usize, cols: usize, bias: f32) {
        push_u32(buf, rows as u32);
        push_u32(buf, cols as u32);
        for _ in 0..rows {
            push_f32(buf, 0.0);
        }
        buf.extend(std::iter::repeat_n(0u8, rows * cols));
        for _ in 0..rows {
            push_f32(buf, bias);
        }
    }
    fn push_ln(buf: &mut Vec<u8>, d: usize) {
        for _ in 0..d {
            push_f32(buf, 1.0);
        }
        for _ in 0..d {
            push_f32(buf, 0.0);
        }
    }

    /// Zero-weight `CHCV0002` blob with explicit band edges and conditioning widths.
    fn zero_blob(nb: usize, nv: usize, ne: usize, nt: usize, lo: f32, hi: f32) -> Vec<u8> {
        let d = 4usize;
        let k = 3usize;
        let in_ch = 2 * nb + 4 + nv + ne + nt;
        let mut buf = Vec::new();
        buf.extend_from_slice(CAVITY_MAGIC);
        push_u16(&mut buf, in_ch as u16);
        push_u16(&mut buf, d as u16);
        push_u16(&mut buf, nb as u16);
        push_u16(&mut buf, 1);
        push_f32(&mut buf, 11.0);
        push_f32(&mut buf, 0.006);
        push_u16(&mut buf, k as u16);
        push_f32(&mut buf, lo);
        push_f32(&mut buf, hi);
        push_u16(&mut buf, nv as u16);
        push_u16(&mut buf, ne as u16);
        push_u16(&mut buf, nt as u16);
        push_u16(&mut buf, 1);
        push_linear(&mut buf, d, in_ch);
        for _ in 0..(d * k) {
            push_f32(&mut buf, 0.0);
        }
        for _ in 0..d {
            push_f32(&mut buf, 0.0);
        }
        push_ln(&mut buf, d);
        push_linear(&mut buf, 2 * d, d);
        push_linear(&mut buf, d, d);
        push_linear(&mut buf, 3 * d, d);
        push_linear(&mut buf, 3 * d, d);
        push_ln(&mut buf, d);
        push_linear(&mut buf, nb, d);
        buf
    }

    fn cola_max_err(cav: &mut CausalWolaCavity, sr: f64) -> f64 {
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
        for i in 0..n {
            max_err = max_err.max((out[i + lat] - input[i]).abs());
        }
        max_err
    }

    #[test]
    fn chcv0002_binary_roundtrip_keeps_band_edges_and_channel_counts() {
        let blob = zero_blob(32, 6, 5, 16, 65.0, 7600.0);
        let w = CavityWeights::from_bytes(&blob).unwrap();
        assert_eq!(w.raw_magic(), CAVITY_MAGIC);
        assert_eq!(w.raw_len(), blob.len());
        assert_eq!(w.n_bands, 32);
        assert_eq!(w.in_ch, 2 * 32 + 4 + 6 + 5 + 16);
        assert_eq!(w.band_f_lo, 65.0);
        assert_eq!(w.band_f_hi, 7600.0);
        assert_eq!(w.n_voice_ch, 6);
        assert_eq!(w.n_emo_ch, 5);
        assert_eq!(w.n_text_ch, 16);
        assert!(CavityWeights::from_bytes(b"not-a-cavity-blob").is_err());
        assert!(CavityWeights::from_bytes(b"CHCV0001\x00\x00\x00\x00").is_err());
    }

    #[test]
    fn voice_cond_full_encodes_centered_tract_channels_and_preserves_partial_update() {
        let w = CavityWeights::identity_for_test();
        let mut cav = CausalWolaCavity::new(16_000.0, w, false, 84.5);
        let d = CavityVoiceCond::default();
        assert!(!d.is_female && d.f0_hz == 84.5 && d.pharynx_scale == 1.0 && d.oral_scale == 1.0);
        assert_eq!(d.epilarynx, 0.76);
        assert_eq!(d.breathiness, 0.08);
        cav.set_voice_cond(true, 240.0);
        assert_eq!(cav.voice_cond_vec[0], 1.0);
        assert!((cav.voice_cond_vec[1] - (log2(240.0 / 120.0) as f32)).abs() < 1e-6);
        assert_eq!(&cav.voice_cond_vec[2..], &[0.0; 4]);
        cav.set_voice_cond_full(CavityVoiceCond {
            is_female: false,
            f0_hz: 84.5,
            pharynx_scale: 1.1,
            oral_scale: 0.9,
            epilarynx: 0.86,
            breathiness: 0.12,
        });
        assert_eq!(cav.voice_cond_vec[0], -1.0);
        assert!((cav.voice_cond_vec[2] - 0.4).abs() < 1e-6);
        assert!((cav.voice_cond_vec[3] - (-0.4)).abs() < 1e-6);
        assert!((cav.voice_cond_vec[4] - ((0.86 - 0.76) * 3.0) as f32).abs() < 1e-5);
        assert!((cav.voice_cond_vec[5] - 0.2).abs() < 1e-6);
        cav.set_voice_cond(false, 100.0);
        assert_eq!(cav.voice_cond_vec[0], -1.0);
        assert!((cav.voice_cond_vec[2] - 0.4).abs() < 1e-6, "partial update must leave tract channels");
    }

    #[test]
    fn identity_wola_reconstructs_exact_cola_at_all_sample_rates() {
        let w = CavityWeights::identity_for_test();
        for &sr in &[16000.0, 44100.0, 48000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), false, 84.5);
            let err = cola_max_err(&mut cav, sr);
            assert!(err < 1e-11, "COLA error at {sr} Hz too large: {err}");
        }
    }

    #[test]
    fn chcv0002_32band_identity_cola_holds_at_16_44_and_48_khz() {
        let w = CavityWeights::identity_bands(32, 6, 5, 16, 75.0, 7400.0);
        let span = [0.01, 0.12, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -0.5, 0.25, 1.0, 0.3];
        for &sr in &[16000.0, 44100.0, 48000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), true, 168.0);
            cav.set_voice_cond_full(CavityVoiceCond { is_female: true, f0_hz: 168.0, pharynx_scale: 1.05, oral_scale: 0.96, epilarynx: 0.69, breathiness: 0.1 });
            cav.set_emotion_id(3);
            cav.set_text_spans(&[span]);
            let err = cola_max_err(&mut cav, sr);
            assert!(err < 1e-11, "32-band COLA error at {sr} Hz too large: {err}");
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

    #[test]
    fn chcv0002_block_size_invariant_with_text_spans() {
        let w = CavityWeights::identity_bands(32, 6, 5, 16, 60.0, 8000.0);
        let sr = 16000.0;
        let input: Vec<f64> = (0..4000).map(|i| 0.25 * sin(2.0 * PI * 180.0 * (i as f64) / sr)).collect();
        let spans = [
            [0.005, 0.04, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.0],
            [0.04, 0.11, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.4, 0.0, 0.0],
            [0.11, 0.20, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 1.0, 1.0, 1.0],
        ];
        let prep = |c: &mut CausalWolaCavity| {
            c.set_voice_cond_full(CavityVoiceCond { is_female: false, f0_hz: 90.0, pharynx_scale: 0.92, oral_scale: 1.08, epilarynx: 0.84, breathiness: 0.06 });
            c.set_emotion_id(9);
            c.set_text_spans(&spans);
        };
        let mut c1 = CausalWolaCavity::new(sr, Arc::clone(&w), false, 90.0);
        prep(&mut c1);
        let y1: Vec<f64> = input.iter().map(|&x| c1.step(x)).collect();

        let mut c2 = CausalWolaCavity::new(sr, w, false, 90.0);
        prep(&mut c2);
        let mut y2 = Vec::with_capacity(input.len());
        for chunk in input.chunks(137) {
            for &x in chunk {
                y2.push(c2.step(x));
            }
        }
        assert_eq!(y1, y2, "CHCV0002 output must be bit-identical across chunk sizes with text spans");
        assert!(y1.iter().all(|v| v.is_finite()));
        assert_eq!(c1.emo_id, 4, "emotion id clamps to Surprise");
    }

    #[test]
    fn chcv0003_64band_18khz_minphase_holds_cola_and_block_invariance() {
        let w = CavityWeights::identity_bands(64, 6, 5, 16, 65.0, 18000.0);
        for sr in [16000.0, 44100.0, 48000.0, 96000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), true, 175.0);
            assert!(cav.full_band, "band_f_hi > 8000 Hz must enable full_band min-phase mode");
            let err = cola_max_err(&mut cav, sr);
            assert!(err < 1e-10, "64-band 18 kHz min-phase COLA error at {sr} Hz too large: {err}");
        }
        let sr = 48000.0;
        let input: Vec<f64> = (0..4800).map(|i| 0.3 * sin(2.0 * PI * 240.0 * (i as f64) / sr)).collect();
        let mut c1 = CausalWolaCavity::new(sr, Arc::clone(&w), true, 175.0);
        let y1: Vec<f64> = input.iter().map(|&x| c1.step(x)).collect();
        let mut c2 = CausalWolaCavity::new(sr, w, true, 175.0);
        let mut y2 = Vec::with_capacity(input.len());
        for chunk in input.chunks(191) {
            for &x in chunk {
                y2.push(c2.step(x));
            }
        }
        assert_eq!(y1, y2, "64-band min-phase output must be bit-identical across chunk sizes");
        assert!(y1.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn chcv0003_lookahead4_holds_cola_and_block_invariance() {
        let nb = 64usize;
        let nv = 6usize;
        let ne = 5usize;
        let nt = 16usize;
        let d = 4usize;
        let k = 3usize;
        let in_ch = 2 * nb + 4 + nv + ne + nt;
        let mut buf = Vec::new();
        buf.extend_from_slice(CAVITY_MAGIC_V3);
        push_u16(&mut buf, in_ch as u16);
        push_u16(&mut buf, d as u16);
        push_u16(&mut buf, nb as u16);
        push_u16(&mut buf, 1);
        push_f32(&mut buf, 18.0);
        push_f32(&mut buf, 0.008);
        push_u16(&mut buf, k as u16);
        push_f32(&mut buf, 65.0);
        push_f32(&mut buf, 18000.0);
        push_u16(&mut buf, nv as u16);
        push_u16(&mut buf, ne as u16);
        push_u16(&mut buf, nt as u16);
        push_u16(&mut buf, 4); // lookahead_hops = 4 (32 ms)
        push_u16(&mut buf, 1); // dil[0]
        push_linear(&mut buf, d, in_ch);
        for _ in 0..(d * k) { push_f32(&mut buf, 0.0); }
        for _ in 0..d { push_f32(&mut buf, 0.0); }
        push_ln(&mut buf, d);
        push_linear(&mut buf, 2 * d, d);
        push_linear(&mut buf, d, d);
        push_linear(&mut buf, 3 * d, d);
        push_linear(&mut buf, 3 * d, d);
        push_ln(&mut buf, d);
        push_linear(&mut buf, nb, d);

        let w = CavityWeights::from_bytes(&buf).unwrap();
        assert_eq!(w.lookahead_hops, 4);
        assert_eq!(w.raw_magic(), CAVITY_MAGIC_V3);
        assert_eq!(w.raw_len(), buf.len());
        for sr in [16000.0, 44100.0, 48000.0, 96000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), true, 175.0);
            assert!(cav.full_band);
            let err = cola_max_err(&mut cav, sr);
            assert!(err < 1e-10, "CHCV0003 lookahead=4 COLA error at {sr} Hz too large: {err}");
        }
        let sr = 48000.0;
        let input: Vec<f64> = (0..6400).map(|i| 0.3 * sin(2.0 * PI * 240.0 * (i as f64) / sr)).collect();
        let mut c1 = CausalWolaCavity::new(sr, Arc::clone(&w), true, 175.0);
        let y1: Vec<f64> = input.iter().map(|&x| c1.step(x)).collect();
        let mut c2 = CausalWolaCavity::new(sr, w, true, 175.0);
        let mut y2 = Vec::with_capacity(input.len());
        for chunk in input.chunks(191) {
            for &x in chunk {
                y2.push(c2.step(x));
            }
        }
        assert_eq!(y1, y2, "CHCV0003 lookahead=4 output must be bit-identical across chunk sizes");
        assert!(y1.iter().all(|v| v.is_finite()));
    }

    /// Real `CHCV0004` blob: 4 ms hop, 12-hop lookahead, 8 noise bands, 8 phase bands.
    /// `dual_bias = -30` is the identity dual head (`sigmoid(-30) ≈ 0`). `0` opens the path.
    fn v4_blob(dual_bias: f32) -> Vec<u8> {
        let nb = 64usize;
        let nv = 6usize;
        let ne = 5usize;
        let nt = 16usize;
        let d = 4usize;
        let k = 3usize;
        let in_ch = 2 * nb + 4 + nv + ne + nt;
        let n_noise = 8u16;
        let n_phase = 8u16;
        let mut buf = Vec::new();
        buf.extend_from_slice(CAVITY_MAGIC_V4);
        push_u16(&mut buf, in_ch as u16);
        push_u16(&mut buf, d as u16);
        push_u16(&mut buf, nb as u16);
        push_u16(&mut buf, 1);
        push_f32(&mut buf, 24.0);
        push_f32(&mut buf, 0.005);
        push_u16(&mut buf, k as u16);
        push_f32(&mut buf, 65.0);
        push_f32(&mut buf, 18000.0);
        push_u16(&mut buf, nv as u16);
        push_u16(&mut buf, ne as u16);
        push_u16(&mut buf, nt as u16);
        push_u16(&mut buf, 12);
        push_f32(&mut buf, 4.0);
        push_u16(&mut buf, n_noise);
        push_u16(&mut buf, n_phase);
        push_u16(&mut buf, 1);
        push_linear(&mut buf, d, in_ch);
        for _ in 0..(d * k) {
            push_f32(&mut buf, 0.0);
        }
        for _ in 0..d {
            push_f32(&mut buf, 0.0);
        }
        push_ln(&mut buf, d);
        push_linear(&mut buf, 2 * d, d);
        push_linear(&mut buf, d, d);
        push_linear(&mut buf, 3 * d, d);
        push_linear(&mut buf, 3 * d, d);
        push_ln(&mut buf, d);
        push_linear(&mut buf, nb, d);
        push_linear_bias(&mut buf, (n_noise + n_phase) as usize, d, dual_bias);
        buf
    }

    #[test]
    fn chcv0004_roundtrip_cola_and_block_invariance_at_all_rates() {
        let blob = v4_blob(-30.0);
        let w = CavityWeights::from_bytes(&blob).unwrap();
        assert_eq!(w.raw_magic(), CAVITY_MAGIC_V4);
        assert_eq!(w.raw_len(), blob.len());
        assert_eq!(w.hop_ms, 4.0);
        assert_eq!(w.lookahead_hops, 12);
        assert_eq!(w.n_noise_bands, 8);
        assert_eq!(w.n_phase_bands, 8);
        assert_eq!(w.out_dual.as_ref().unwrap().b, vec![-30.0f32; 16]);
        let id = CavityWeights::identity_v4_for_test();
        assert!(id.out_dual.as_ref().unwrap().b.iter().all(|&b| b == -30.0));

        // V2 still uses the 8 ms hop. Identity COLA does not catch a hop-length regression.
        let v2 = CausalWolaCavity::new(48000.0, CavityWeights::identity_for_test(), false, 84.5);
        assert_eq!(v2.hop, js_round(0.008 * 48000.0) as usize);
        assert_eq!(v2.weights.hop_ms, 8.0);
        assert!(!v2.has_dual);
        assert_eq!(v2.weights.n_noise_bands, 0);
        assert_eq!(v2.weights.n_phase_bands, 0);

        for &sr in &[16000.0, 44100.0, 48000.0, 96000.0] {
            let mut cav = CausalWolaCavity::new(sr, Arc::clone(&w), true, 175.0);
            let expect_hop = (js_round(0.004 * sr) as usize).max(1);
            assert_eq!(cav.hop, expect_hop, "CHCV0004 hop must follow hop_ms at {sr} Hz");
            assert_eq!(cav.win, 4 * expect_hop);
            assert!(cav.full_band);
            assert!(cav.has_dual);
            let err = cola_max_err(&mut cav, sr);
            assert!(err < 1e-10, "CHCV0004 identity COLA error at {sr} Hz too large: {err}");
            assert!(err.is_finite());
        }

        let hot = CavityWeights::from_bytes(&v4_blob(0.0)).unwrap();
        assert!(hot.out_dual.as_ref().unwrap().b.iter().all(|&b| b == 0.0));
        let sr = 48000.0;
        let input: Vec<f64> = (0..9600).map(|i| 0.3 * sin(2.0 * PI * 240.0 * (i as f64) / sr)).collect();
        let render = |weights: &Arc<CavityWeights>, chunk: usize| -> Vec<f64> {
            let mut c = CausalWolaCavity::new(sr, Arc::clone(weights), true, 175.0);
            let mut y = Vec::with_capacity(input.len());
            for ch in input.chunks(chunk) {
                for &x in ch {
                    y.push(c.step(x));
                }
            }
            y
        };
        let y1 = render(&hot, 1);
        let y37 = render(&hot, 37);
        let y128 = render(&hot, 128);
        let y512 = render(&hot, 512);
        assert_eq!(y1, y37, "CHCV0004 dual path must match across 1- and 37-sample blocks");
        assert_eq!(y1, y128, "CHCV0004 dual path must match across 1- and 128-sample blocks");
        assert_eq!(y1, y512, "CHCV0004 dual path must match across 1- and 512-sample blocks");
        assert!(y1.iter().all(|v| v.is_finite()), "CHCV0004 dual path must stay finite");
        let y_id = render(&w, 1);
        assert_ne!(y1, y_id, "out_dual.b = 0 must differ from the identity dual head");

        let mut again = CausalWolaCavity::new(sr, Arc::clone(&hot), true, 175.0);
        let first: Vec<f64> = input.iter().map(|&x| again.step(x)).collect();
        again.reset();
        let second: Vec<f64> = input.iter().map(|&x| again.step(x)).collect();
        assert_eq!(first, second, "reset must restore the CHCV0004 dual-path sequence");
        assert_eq!(first, y1);

        for &sr in &[16000.0, 44100.0, 96000.0] {
            let mut c = CausalWolaCavity::new(sr, Arc::clone(&hot), true, 175.0);
            let n = (sr as usize) / 5;
            let mut finite = true;
            for i in 0..n {
                let x = 0.25 * sin(2.0 * PI * 180.0 * (i as f64) / sr);
                if !c.step(x).is_finite() {
                    finite = false;
                    break;
                }
            }
            assert!(finite, "CHCV0004 dual path must stay finite at {sr} Hz");
        }
    }

    fn build_tiny_chcv0005_blob() -> Vec<u8> {
        let mut v4_buf = Vec::new();
        let d4 = 8usize;
        let nb = 64usize;
        let in_ch = 2 * nb + 4 + 6 + 5 + 16;
        v4_buf.extend_from_slice(CAVITY_MAGIC_V4);
        v4_buf.extend_from_slice(&(in_ch as u16).to_le_bytes());
        v4_buf.extend_from_slice(&(d4 as u16).to_le_bytes());
        v4_buf.extend_from_slice(&(nb as u16).to_le_bytes());
        v4_buf.extend_from_slice(&1u16.to_le_bytes());
        v4_buf.extend_from_slice(&24.0f32.to_le_bytes());
        v4_buf.extend_from_slice(&0.005f32.to_le_bytes());
        v4_buf.extend_from_slice(&5u16.to_le_bytes());
        v4_buf.extend_from_slice(&65.0f32.to_le_bytes());
        v4_buf.extend_from_slice(&18000.0f32.to_le_bytes());
        v4_buf.extend_from_slice(&6u16.to_le_bytes());
        v4_buf.extend_from_slice(&5u16.to_le_bytes());
        v4_buf.extend_from_slice(&16u16.to_le_bytes());
        v4_buf.extend_from_slice(&1u16.to_le_bytes());
        v4_buf.extend_from_slice(&8.0f32.to_le_bytes());
        v4_buf.extend_from_slice(&8u16.to_le_bytes());
        v4_buf.extend_from_slice(&8u16.to_le_bytes());
        v4_buf.extend_from_slice(&1u16.to_le_bytes());
        let push_qlin = |b: &mut Vec<u8>, rows: usize, cols: usize, bias: f32| {
            b.extend_from_slice(&(rows as u32).to_le_bytes());
            b.extend_from_slice(&(cols as u32).to_le_bytes());
            for _ in 0..rows {
                b.extend_from_slice(&0.01f32.to_le_bytes());
            }
            for _ in 0..(rows * cols) {
                b.push(0u8);
            }
            for _ in 0..rows {
                b.extend_from_slice(&bias.to_le_bytes());
            }
        };
        let push_ln = |b: &mut Vec<u8>, n: usize| {
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            for _ in 0..n {
                b.extend_from_slice(&0.0f32.to_le_bytes());
            }
        };
        push_qlin(&mut v4_buf, d4, in_ch, 0.0);
        for _ in 0..(d4 * 5 + d4) {
            v4_buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        push_ln(&mut v4_buf, d4);
        push_qlin(&mut v4_buf, 2 * d4, d4, 0.0);
        push_qlin(&mut v4_buf, d4, d4, 0.0);
        push_qlin(&mut v4_buf, 3 * d4, d4, 0.0);
        push_qlin(&mut v4_buf, 3 * d4, d4, 0.0);
        push_ln(&mut v4_buf, d4);
        push_qlin(&mut v4_buf, nb, d4, 0.0);
        push_qlin(&mut v4_buf, 16, d4, -30.0);

        let mut buf = Vec::new();
        buf.extend_from_slice(CAVITY_MAGIC_V5);
        buf.extend_from_slice(&(v4_buf.len() as u32).to_le_bytes());
        buf.extend_from_slice(&v4_buf);
        // 49-tap delta LP (1.0 at center tap 24)
        buf.extend_from_slice(&49u16.to_le_bytes());
        for i in 0..49 {
            buf.extend_from_slice(&(if i == 24 { 1.0f32 } else { 0.0f32 }).to_le_bytes());
        }
        buf.extend_from_slice(&100u16.to_le_bytes());
        buf.extend_from_slice(&513u16.to_le_bytes());
        for m in 0..100 {
            for k in 0..513 {
                let v = if k == (m * 5).min(512) { 1.0f32 } else { 0.0f32 };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Compact Stage 1 (d1=8, h1=16, 2 blocks: dil=1,ftap=0 and dil=1,ftap=1, la_s1=3)
        let (d1, h1) = (8usize, 16usize);
        buf.extend_from_slice(&(d1 as u16).to_le_bytes());
        buf.extend_from_slice(&(h1 as u16).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&27u16.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&(-12.5f32).to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        for _ in 0..(12 * 5 + 12 + 2 * 12 * 5 + 2) {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        push_qlin(&mut buf, d1, 5 * 327, 0.0);
        push_ln(&mut buf, d1);
        push_qlin(&mut buf, 3 * d1, d1, 0.0);
        push_qlin(&mut buf, 3 * d1, d1, 0.0);
        push_qlin(&mut buf, 3 * d1, d1, 0.0);
        push_qlin(&mut buf, 3 * d1, d1, 0.0);
        for _ in 0..2 {
            for _ in 0..(d1 * 7 + d1) {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            push_ln(&mut buf, d1);
            push_qlin(&mut buf, h1, d1, 0.0);
            push_qlin(&mut buf, d1, h1, 0.0);
            for _ in 0..d1 {
                buf.extend_from_slice(&0.1f32.to_le_bytes());
            }
        }
        push_ln(&mut buf, d1);
        push_qlin(&mut buf, 100, d1, 0.0);

        // Compact Stage 2 (d2=8, h2=16, 2 blocks: ftap=0 and ftap=1, la_s2=1)
        let (d2, h2) = (8usize, 16usize);
        buf.extend_from_slice(&(d2 as u16).to_le_bytes());
        buf.extend_from_slice(&(h2 as u16).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        push_qlin(&mut buf, d2, 7 * 100, 0.0);
        push_ln(&mut buf, d2);
        for _ in 0..2 {
            for _ in 0..(d2 * 7 + d2) {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            push_ln(&mut buf, d2);
            push_qlin(&mut buf, h2, d2, 0.0);
            push_qlin(&mut buf, d2, h2, 0.0);
            for _ in 0..d2 {
                buf.extend_from_slice(&0.1f32.to_le_bytes());
            }
        }
        push_ln(&mut buf, d2);
        push_qlin(&mut buf, 1026, d2, -3.0);
        buf
    }

    #[test]
    fn chcv0005_roundtrip_streaming_block_invariance_reset_and_sample_rates() {
        let buf = build_tiny_chcv0005_blob();
        let w = CavityWeights::from_bytes(&buf).expect("parse CHCV0005");
        assert_eq!(w.raw_magic(), CAVITY_MAGIC_V5);
        assert_eq!(w.raw_len(), buf.len());
        assert!(w.v5.is_some());

        let sr = 48_000.0;
        let input: Vec<f64> = (0..12000).map(|i| 0.25 * sin(2.0 * PI * 220.0 * (i as f64) / sr)).collect();
        let render = |chunk: usize| -> Vec<f64> {
            let mut c = CausalWolaCavity::new(sr, Arc::clone(&w), true, 220.0);
            let mut y = Vec::with_capacity(input.len());
            for ch in input.chunks(chunk) {
                for &x in ch {
                    y.push(c.step(x));
                }
            }
            y
        };
        let y1 = render(1);
        let y37 = render(37);
        let y256 = render(256);
        assert_eq!(y1, y37, "CHCV0005 must be block-size invariant (1 vs 37)");
        assert_eq!(y1, y256, "CHCV0005 must be block-size invariant (1 vs 256)");
        assert!(y1.iter().all(|v| v.is_finite()), "CHCV0005 output must stay finite");

        let mut c = CausalWolaCavity::new(sr, Arc::clone(&w), true, 220.0);
        let first: Vec<f64> = input.iter().map(|&x| c.step(x)).collect();
        c.reset();
        let second: Vec<f64> = input.iter().map(|&x| c.step(x)).collect();
        assert_eq!(first, second, "CHCV0005 reset must be bit-deterministic");

        for &sr_alt in &[16_000.0, 24_000.0, 44_100.0, 96_000.0] {
            let mut ca = CausalWolaCavity::new(sr_alt, Arc::clone(&w), true, 180.0);
            assert!(!ca.is_v5_active(), "non-48 kHz {sr_alt} Hz must delegate to CHCV0004");
            for i in 0..((sr_alt as usize) / 5) {
                let y = ca.step(0.2 * sin(2.0 * PI * 180.0 * (i as f64) / sr_alt));
                assert!(y.is_finite(), "CHCV0005 must stay finite at {sr_alt} Hz");
            }
        }

        // Regression: emotion output gain preserves Happy > Neutral > Sad loudness without OOD collapse.
        let rms_emo = |eid: u8| -> f64 {
            let mut ce = CausalWolaCavity::new(sr, Arc::clone(&w), true, 220.0);
            ce.set_emotion_id(eid);
            let mut sum2 = 0.0;
            for &x in &input {
                let y = ce.step(x);
                sum2 += y * y;
            }
            sqrt(sum2 / (input.len() as f64))
        };
        let r_neut = rms_emo(0);
        let r_happy = rms_emo(1);
        let r_sad = rms_emo(3);
        let r_surp = rms_emo(4);
        assert!(r_happy > r_neut * 1.25 && r_surp > r_happy && r_sad < r_neut * 0.85,
            "CHCV0005 emotion loudness hierarchy broken: neut={r_neut} happy={r_happy} sad={r_sad} surp={r_surp}");

        // Regression: CHCV0005 at 48 kHz switches spoken female to matched p9 glottis regardless
        // of call order, while 16 kHz fallback / clearing restores Plan A Velvet Glottis.
        use crate::anatomy::human::{BODY_FEMALE, BODY_MALE};
        use crate::voice::human_voice::HumanVoice;
        let mut vf_a = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
        vf_a.set_spoken_english(true);
        assert!((vf_a.glottis.params.open_skew - 1.34).abs() < 1e-12);
        assert!((vf_a.glottis.params.posterior_gap - 0.050).abs() < 1e-12);
        vf_a.set_cavity_weights(Some(Arc::clone(&w)));
        assert!((vf_a.glottis.params.open_skew - 1.50).abs() < 1e-12);
        assert!((vf_a.glottis.params.posterior_gap - 0.025).abs() < 1e-12);
        assert!((vf_a.glottis.params.zipper_wedge - 0.22).abs() < 1e-12);

        let mut vf_b = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
        vf_b.set_cavity_weights(Some(Arc::clone(&w)));
        vf_b.set_spoken_english(true);
        assert!((vf_b.glottis.params.open_skew - 1.50).abs() < 1e-12);
        assert!((vf_b.glottis.params.posterior_gap - 0.025).abs() < 1e-12);
        vf_b.set_cavity_weights(None);
        assert!((vf_b.glottis.params.open_skew - 1.34).abs() < 1e-12);
        assert!((vf_b.glottis.params.posterior_gap - 0.050).abs() < 1e-12);

        let mut vf_16 = HumanVoice::new(16_000.0, BODY_FEMALE, 4);
        vf_16.set_spoken_english(true);
        vf_16.set_cavity_weights(Some(Arc::clone(&w)));
        assert!((vf_16.glottis.params.open_skew - 1.34).abs() < 1e-12, "16 kHz CHCV0004 fallback keeps Velvet Glottis");

        let mut vm = HumanVoice::new(48_000.0, BODY_MALE, 2);
        vm.set_spoken_english(true);
        vm.set_cavity_weights(Some(Arc::clone(&w)));
        assert!((vm.glottis.params.open_skew - 1.50).abs() < 1e-12);
        assert_eq!(vm.glottis.params.posterior_gap, 0.0);
    }

    #[test]
    fn chcv0006_single_stage_direct_48k_and_fallback_work() {
        let mut blob_v6 = build_tiny_chcv0005_blob();
        blob_v6[0..8].copy_from_slice(CAVITY_MAGIC_V6);
        // Set a 3-tap halfband LP `[0.25, 0.5, 0.25]` at taps 23..25 so the 14.5 kHz air path is nonzero.
        let v4_len = u32::from_le_bytes(blob_v6[8..12].try_into().unwrap()) as usize;
        let lp_off = 12 + v4_len + 2;
        blob_v6[lp_off + 23 * 4..lp_off + 24 * 4].copy_from_slice(&0.25f32.to_le_bytes());
        blob_v6[lp_off + 24 * 4..lp_off + 25 * 4].copy_from_slice(&0.50f32.to_le_bytes());
        blob_v6[lp_off + 25 * 4..lp_off + 26 * 4].copy_from_slice(&0.25f32.to_le_bytes());
        let w5 = CavityWeights::from_bytes(&build_tiny_chcv0005_blob()).expect("parse CHCV0005");
        let w6 = CavityWeights::from_bytes(&blob_v6).expect("parse CHCV0006");

        let sr = 48_000.0;
        let c5 = CausalWolaCavity::new(sr, Arc::clone(&w5), true, 180.0);
        let mut c6 = CausalWolaCavity::new(sr, Arc::clone(&w6), true, 180.0);
        assert!(c5.is_v5_active() && !c5.is_direct_48k());
        assert!(c6.is_v5_active() && c6.is_direct_48k());
        assert!(
            c6.latency_samples() < c5.latency_samples(),
            "CHCV0006 bypass must drop embedded CHCV0004 WOLA latency: v6={} v5={}",
            c6.latency_samples(),
            c5.latency_samples()
        );

        let n = 16_000usize;
        let input: Vec<f64> = (0..n)
            .map(|i| 0.25 * sin(2.0 * PI * 180.0 * (i as f64) / sr) + 0.04 * sin(2.0 * PI * 14_500.0 * (i as f64) / sr))
            .collect();
        let mut out_a = Vec::with_capacity(n);
        for &x in &input {
            let y = c6.step(x);
            assert!(y.is_finite(), "CHCV0006 output must be finite");
            out_a.push(y);
        }
        let max_abs = out_a[c6.latency_samples()..].iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        assert!(max_abs > 1e-6, "CHCV0006 must emit audio (max_abs={max_abs}, lat={})", c6.latency_samples());
        assert!(c6.in_ring.iter().all(|&v| v == 0.0), "CHCV0006 at 48 kHz must bypass embedded CHCV0004 WOLA");

        // Block-size & reset determinism
        c6.reset();
        let mut out_b = Vec::with_capacity(n);
        for chunk in input.chunks(128) {
            for &x in chunk {
                out_b.push(c6.step(x));
            }
        }
        assert_eq!(out_a, out_b, "CHCV0006 reset + chunked rendering must be bit-identical");

        // Non-48 kHz sample rates delegate cleanly to embedded CHCV0004
        for &sr_alt in &[16_000.0, 24_000.0, 44_100.0, 96_000.0] {
            let mut ca = CausalWolaCavity::new(sr_alt, Arc::clone(&w6), false, 115.0);
            assert!(!ca.is_v5_active() && !ca.is_direct_48k(), "non-48 kHz {sr_alt} must delegate to CHCV0004");
            for i in 0..((sr_alt as usize) / 5) {
                let y = ca.step(0.2 * sin(2.0 * PI * 115.0 * (i as f64) / sr_alt));
                assert!(y.is_finite(), "CHCV0006 fallback must stay finite at {sr_alt} Hz");
            }
        }
    }

    #[test]
    fn chcv0007_symmetric_ft3_and_dct_sharp_roundtrip_and_determinism() {
        // Transform tiny CHCV0005 blob into CHCV0007 (magic, ft_embed=3, ft_block=3, la_s2=6, DCT/dt trailer).
        let base = build_tiny_chcv0005_blob();
        // Locate S2 header: tiny V5 has 1 S2 block with ftaps2=[1], la_s2=1 -> scan from end of S1.
        // Instead parse tiny V5 layout cleanly:
        let mut r = Reader { buf: &base, pos: 8 };
        let v4_len = r.u32().unwrap() as usize;
        r.pos += v4_len;
        let _k = r.u16().unwrap();
        r.pos += 49 * 4;
        let _nm = r.u16().unwrap();
        let _nb = r.u16().unwrap();
        r.pos += 100 * 513 * 4;
        let d1 = r.u16().unwrap() as usize;
        let h1 = r.u16().unwrap() as usize;
        let n_b1 = r.u16().unwrap() as usize;
        let n_cond = r.u16().unwrap() as usize;
        let _la1 = r.u16().unwrap();
        let _mmin = r.f32().unwrap();
        r.pos += (n_b1 * 2) * 2;
        r.pos += (12 * 5 + 12 + 2 * 12 * 5 + 2) * 4;
        let skip_ql = |r: &mut Reader<'_>| {
            let rows = r.u32().unwrap() as usize;
            let cols = r.u32().unwrap() as usize;
            r.pos += rows * 4 + rows * cols + rows * 4;
        };
        skip_ql(&mut r); // s1_in_conv
        r.pos += d1 * 8; // s1_in_ln
        for _ in 0..4 {
            skip_ql(&mut r); // gru0/1 ih/hh
        }
        for _ in 0..n_b1 {
            r.pos += (d1 * 7 + d1) * 4 + d1 * 8;
            skip_ql(&mut r);
            skip_ql(&mut r);
            r.pos += d1 * 4;
        }
        r.pos += d1 * 8; // s1_out_ln
        skip_ql(&mut r); // s1_out_proj
        let s2_off = r.pos;
        let d2 = r.u16().unwrap();
        let h2 = r.u16().unwrap();
        let n_b2 = r.u16().unwrap();
        let _old_la2 = r.u16().unwrap();
        r.pos += (n_b2 as usize) * 2;
        let s2_weights_off = r.pos;
        let _ = (h1, n_cond);

        let mut blob_v7 = Vec::with_capacity(base.len() + 14);
        blob_v7.extend_from_slice(CAVITY_MAGIC_V7);
        blob_v7.extend_from_slice(&base[8..s2_off]);
        // Set a 3-tap halfband LP `[0.25, 0.5, 0.25]` at taps 23..25 so the 14.5 kHz air path is nonzero.
        let lp_off = 12 + v4_len + 2;
        blob_v7[lp_off + 23 * 4..lp_off + 24 * 4].copy_from_slice(&0.25f32.to_le_bytes());
        blob_v7[lp_off + 24 * 4..lp_off + 25 * 4].copy_from_slice(&0.50f32.to_le_bytes());
        blob_v7[lp_off + 25 * 4..lp_off + 26 * 4].copy_from_slice(&0.25f32.to_le_bytes());
        let ft_embed: u16 = 3;
        let ft_blk: u16 = 3;
        let la_s2: u16 = ft_embed + n_b2 * ft_blk;
        blob_v7.extend_from_slice(&d2.to_le_bytes());
        blob_v7.extend_from_slice(&h2.to_le_bytes());
        blob_v7.extend_from_slice(&n_b2.to_le_bytes());
        blob_v7.extend_from_slice(&la_s2.to_le_bytes());
        blob_v7.extend_from_slice(&ft_embed.to_le_bytes());
        for _ in 0..n_b2 {
            blob_v7.extend_from_slice(&ft_blk.to_le_bytes());
        }
        blob_v7.extend_from_slice(&base[s2_weights_off..]);
        blob_v7.extend_from_slice(&1.14f32.to_le_bytes());
        blob_v7.extend_from_slice(&1.20f32.to_le_bytes());
        blob_v7.extend_from_slice(&0.08f32.to_le_bytes());

        let w7 = CavityWeights::from_bytes(&blob_v7).expect("parse CHCV0007");
        let sr = 48_000.0;
        let mut c7 = CausalWolaCavity::new(sr, Arc::clone(&w7), true, 190.0);
        assert!(c7.is_v5_active() && c7.is_direct_48k());
        let n = 24_000usize;
        let input: Vec<f64> = (0..n)
            .map(|i| 0.25 * sin(2.0 * PI * 190.0 * (i as f64) / sr) + 0.04 * sin(2.0 * PI * 14_500.0 * (i as f64) / sr))
            .collect();
        let mut out_a = Vec::with_capacity(n);
        for &x in &input {
            let y = c7.step(x);
            assert!(y.is_finite(), "CHCV0007 output must be finite");
            out_a.push(y);
        }
        let max_abs = out_a[c7.latency_samples()..].iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        assert!(max_abs > 1e-6, "CHCV0007 must emit audio (max_abs={max_abs}, lat={})", c7.latency_samples());
        c7.reset();
        let mut out_b = Vec::with_capacity(n);
        for chunk in input.chunks(128) {
            for &x in chunk {
                out_b.push(c7.step(x));
            }
        }
        assert_eq!(out_a, out_b, "CHCV0007 reset + chunked rendering must be bit-identical");
    }
}
