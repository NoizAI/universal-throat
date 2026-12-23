//! Pure-Rust Full Non-Causal Whole-Phrase `CHCV0008` Neural Acoustic Cavity.
//!
//! Designed for asynchronous Web Worker / CLI whole-phrase rendering at 48 kHz (zero 42 ms causal
//! ceiling, zero 2.67 ms AudioWorklet deadline):
//!   1. Calibrated per-gender gain normalization (`1.756 F / 1.311 M`) + 49-tap Kaiser 48<->24 kHz split.
//!   2. Centered 1024/256 periodic-Hann STFT + exact 100-bin `Vocos-24k` log-Mel extractor.
//!   3. Stage 1 (`WarmNonCausalS1Max`): warm-started `DirectCausalMelV6` + 2-layer backward GRU
//!      + symmetric dilated ConvNeXt refinement blocks across the full phrase.
//!   4. DCT spectral sharpening (`M_dct`) + gentle `dt_sharp`.
//!   5. Optional Stage 1B (`RFMV3Max`, `flags & 1`): pure-Rust Viterbi-DP FFT-YIN (`0.0%` octave err)
//!      -> 3-scale alias-free Gaussian harmonic guide + `DCT[0..12]` raised-cosine envelope + clean
//!      high band (`n_lo..100`) -> full bidirectional Flow Matching (Heun/RK2 ODE + optional CFG)
//!      reconstructing organic low-frequency harmonics (`0..3.2 kHz`, `n_lo = 60`).
//!   6. Stage 2 (`SymVocosNC` unpruned `d=512, h=1536, 8 blk`, or optional `VocosNSF24k` when
//!      `flags & 2` with F0 + harmonic-comb + micro-jitter + breath-noise source adapter) ->
//!      centered 1024/256 periodic-Hann iSTFT (`OLA / 1.5`) -> 49-tap Kaiser 24->48 kHz merge
//!      with calibrated `12-24 kHz` air (`1.35 F / 0.52 M`).
//!
//! Supports lossless `F32`, virtually lossless IEEE-754 `F16` (decoded once at load time), and
//! compact row-wise `Q8Row` matrices. Transcendental math strictly uses `crate::math`.

use super::{LayerNorm, Reader, sigmoid_f32, silu_f32, tanh_f32};
use crate::analysis::fft::Fft;
use crate::math::{PI, Rng, TAU, cos, exp, ln, log2, pow, sin, sqrt, tanh};

#[path = "cavity_cjk.rs"]
mod cavity_cjk;
pub use cavity_cjk::{ChclWeights, CHCL_MAGIC};
use cavity_cjk::{LoRaPair, RfmCjkLoRaW, S1CjkLoRaW, S2CjkLoRaW};

pub const CAVITY_MAGIC_V8: &[u8; 8] = b"CHCV0008";

const N_FFT_24: usize = 1024;
const HOP_24: usize = 256;
const N_BINS_24: usize = 513;
const N_MELS: usize = 100;
const KAISER_TAPS: usize = 49;
const KAISER_HALF: usize = 24;
const SR_24: f64 = 24_000.0;
const MEL_MIN: f32 = -12.5;

const V6_IN_GAIN_FEMALE: f64 = 1.756;
const V6_IN_GAIN_MALE: f64 = 1.311;
const V6_AIR_GAIN_FEMALE: f64 = 1.35;
const V6_AIR_GAIN_MALE: f64 = 0.52;
const V8_EMO_OUT_GAIN: [f64; 5] = [1.0, 1.12, 1.16, 0.84, 1.14];
const V8_EMO_AIR_MUL: [f64; 5] = [1.0, 1.08, 1.12, 0.86, 1.08];
const V8_EMO_NOM_F0_ST: [f64; 5] = [0.0, 2.9, 0.45, -0.65, 2.6];

/// Emotional post-Vocos STFT spectral-tilt filter.
/// Strictly `None` for Neutral (0% overhead, 100% bit-identical Neutral).
#[derive(Clone, Debug)]
struct EmoPostStft {
    eq_gain: Vec<f32>,    // [N_BINS_24]
    frame_gain: Vec<f32>, // [t_len]
    breath_mix: f32,
    seed: u32,
}

#[inline]
fn emo_active(emo_id: u8, emo_intensity: f32) -> bool {
    emo_id != 0 && emo_intensity.is_finite() && emo_intensity > 1e-4
}

fn emo_s1_voice_cond(voice_cond: &[f32; 6], emo_id: u8, emo_intensity: f32) -> [f32; 6] {
    if !emo_active(emo_id, emo_intensity) {
        return *voice_cond;
    }
    let mut vc = *voice_cond;
    let fem = vc[0] > 0.0;
    vc[1] = if fem {
        vc[1].clamp(0.38, 1.04)
    } else {
        vc[1].clamp(-0.55, 0.20)
    };
    vc
}

fn emo_dt_sharp(base_dt: f32, emo_id: u8, emo_intensity: f32) -> f32 {
    if !emo_active(emo_id, emo_intensity) {
        return base_dt;
    }
    let k = emo_intensity.clamp(0.0, 1.5);
    match emo_id {
        1 => (base_dt + 0.015 * k).clamp(0.0, 0.22),
        2 => (base_dt + 0.025 * k).clamp(0.0, 0.22),
        3 => (base_dt * (1.0 - 0.50 * k.min(1.2))).max(0.0),
        4 => (base_dt + 0.020 * k).clamp(0.0, 0.22),
        _ => base_dt,
    }
}

/// Fuse raw FDTD pitch (`x24`) with `y_draft` pitch so `RFM` preserves 100% of emotional pitch
/// shifts and dynamic contour excursion without `S1` pulling pitch back toward Neutral.
fn fuse_emo_f0(
    x24: &[f32],
    f0_draft: &[f32],
    vo_draft: &[f32],
    voice_cond: &[f32; 6],
    emo_id: u8,
    emo_intensity: f32,
) -> (Vec<f32>, Vec<f32>) {
    let t_len = f0_draft.len();
    let (f0_raw, vo_raw) = viterbi_yin_24k(x24, t_len);
    let fem = voice_cond[0] > 0.0;
    let k = (emo_intensity as f64).clamp(0.0, 1.5);
    let post_f0 = 120.0 * pow(2.0, voice_cond[1] as f64);
    let nom_st = V8_EMO_NOM_F0_ST[(emo_id as usize).min(4)];
    let neutral_f0 = (post_f0 / pow(2.0, (nom_st * k) / 12.0)).clamp(55.0, 320.0);
    let reg_st = if fem {
        (12.0 * log2(193.0 / neutral_f0)).clamp(0.0, 2.6)
    } else {
        (12.0 * log2(106.5 / neutral_f0)).clamp(0.0, 3.4)
    };
    let reg_mul = pow(2.0, reg_st / 12.0);
    let w_base = match emo_id {
        1 => 0.85,
        2 => 0.80,
        3 => 0.20,
        4 => 0.85,
        _ => 0.0,
    };
    let w = w_base * k.min(1.0);
    // Soft-knee F0 ceiling keeps RFM inside its clean trained harmonic range (fixes high-soprano
    // FC ~241 Hz warble while preserving full expressive pitch contours across all 8 speakers!).
    let (knee_hi, cap_hi) = if fem { (280.0, 318.0) } else { (202.0, 236.0) };
    let soft_hi = |hz: f64| -> f64 {
        if hz <= knee_hi {
            hz
        } else {
            knee_hi + (cap_hi - knee_hi) * tanh((hz - knee_hi) / (cap_hi - knee_hi))
        }
    };
    let mut f0_out = f0_draft.to_vec();
    let mut vo_out = vo_draft.to_vec();
    for t in 0..t_len {
        let fr = f0_raw[t] as f64;
        if fr > 40.0 {
            let f_tgt = soft_hi(fr * reg_mul).max(58.0);
            let fd = f0_draft[t] as f64;
            let f_use = if fd > 40.0 {
                // Clamp deviation from S1's draft F0 to +/- 3.8 st so RFM stays seam-locked with S1!
                let d_oct = (log2(f_tgt) - log2(fd)).clamp(-0.317, 0.317);
                soft_hi(pow(2.0, log2(fd) + w * d_oct)).max(58.0)
            } else {
                f_tgt
            };
            f0_out[t] = f_use as f32;
            vo_out[t] = vo_draft[t].max(vo_raw[t] * 0.85);
        }
    }
    (f0_out, vo_out)
}

fn build_emo_stft_post(
    emo_id: u8,
    emo_intensity: f32,
    x24: &[f32],
    y_draft: &[f32],
    t_len: usize,
    seed: u32,
) -> Option<EmoPostStft> {
    if !emo_active(emo_id, emo_intensity) || t_len == 0 {
        return None;
    }
    let k = (emo_intensity as f64).clamp(0.0, 1.5);
    let ln10_20 = ln(10.0) / 20.0;

    // 1. Smooth spectral-tilt / vocal-effort EQ curve over 513 STFT bins (0..12 kHz)
    let mut eq_gain = vec![1.0f32; N_BINS_24];
    for b in 0..N_BINS_24 {
        let f = (b as f64) * (SR_24 / (N_FFT_24 as f64));
        let db = match emo_id {
            // Static (time-invariant) spectral-tilt polish: 0.004 qMOS cost, zero OLA artifact!
            1 => {
                let log_d = log2((f.max(80.0)) / 2700.0);
                1.10 * exp(-0.5 * (log_d / 0.90) * (log_d / 0.90)) * k
            }
            2 => {
                let lo = -0.80 * (1.0 / (1.0 + pow(f / 210.0, 2.0)));
                let log_m = log2((f.max(80.0)) / 2100.0);
                let bell = 1.65 * exp(-0.5 * (log_m / 0.90) * (log_m / 0.90));
                (lo + bell) * k
            }
            3 => {
                let hi_roll = -1.75 / (1.0 + pow(1900.0 / f.max(80.0), 1.8));
                hi_roll * k
            }
            4 => {
                let log_d = log2((f.max(80.0)) / 2800.0);
                1.05 * exp(-0.5 * (log_d / 0.90) * (log_d / 0.90)) * k
            }
            _ => 0.0,
        };
        eq_gain[b] = exp(db * ln10_20) as f32;
    }

    // Do NOT modulate Vocos-24k ISTFT frame gains (ablation proved STFT-frame multiplication
    // breaks OLA phase continuity and costs -0.18 qMOS; keep frame_gain = 1.0!).
    let _ = (x24, y_draft);
    let frame_gain = vec![1.0f32; t_len];

    // Never randomly jitter Vocos STFT phase (phase incoherence degrades studio qMOS/clarity).
    let breath_mix = 0.0f32;
    Some(EmoPostStft { eq_gain, frame_gain, breath_mix, seed })
}

#[inline]
fn soft_limit_emo(v: f32) -> f32 {
    let a = v.abs();
    if a <= 0.92 {
        v
    } else {
        let s = if v >= 0.0 { 1.0f64 } else { -1.0f64 };
        (s * (0.92 + 0.075 * tanh(((a as f64) - 0.92) / 0.075))) as f32
    }
}

const FLAG_HAS_RFM: u16 = 1 << 0;
const FLAG_HAS_NSF_S2: u16 = 1 << 1;
const FLAG_HAS_CFG_NULL: u16 = 1 << 2;
const FLAG_SKIP_NC_S1: u16 = 1 << 3;
const FLAG_HAS_EMO_FILM: u16 = 1 << 4;
const FLAG_USE_X24_F0: u16 = 1 << 5;
const FLAG_SMOOTH_F0: u16 = 1 << 6;
const FLAG_JA_PHON_SPANS: u16 = 1 << 7;
const FLAG_RFM_TRANSIENT_PRESERVE: u16 = 1 << 8;
const FLAG_SOFT_AIR: u16 = 1 << 9;
const FLAG_NO_DEFOG: u16 = 1 << 11;
const EMOF_MAGIC: &[u8; 8] = b"EMOF0001";

/// Frequency-selective per-frame transient preservation weights `[w_lo, w_hi]` for `CHCV0008`
/// models that set `FLAG_RFM_TRANSIENT_PRESERVE` (bit 8). Blends RFM low-band `lo` back toward
/// Stage-1 `m_s1_sh` on voiceless/stop closures (low bins `0..16`, weight `0.28`) and consonant
/// transitions/bursts (mid-high bins `16..n_lo`, ramp `16..28`, weight `0.60`), preserving voiced
/// vowel warmth while recovering stop/affricate/geminate articulation. Strictly skipped when the
/// flag is unset (100% bit-identical EN Neutral / EMOF0001 / ZH).
fn compute_rfm_transient_blend(
    cond_tc: &[f32],
    n_cond: usize,
    mel_raw: &[f32],
    vo_vy: &[f32],
    t_len: usize,
    ja_phon_spans: bool,
) -> Vec<f32> {
    if t_len == 0 {
        return Vec::new();
    }
    const B_LO: f32 = 0.28;
    const B_HI: f32 = 0.60;
    let mut raw_lo = vec![0.0f32; t_len];
    let mut raw_hi = vec![0.0f32; t_len];
    let mut flux = vec![0.0f32; t_len];
    for t in 1..t_len {
        let cur = &mel_raw[t * N_MELS..(t + 1) * N_MELS];
        let prev = &mel_raw[(t - 1) * N_MELS..t * N_MELS];
        let mut s = 0.0f32;
        for m in 0..N_MELS {
            s += (cur[m].max(MEL_MIN) - prev[m].max(MEL_MIN)).abs();
        }
        flux[t] = s / (N_MELS as f32);
    }
    if t_len > 1 {
        flux[0] = flux[1];
    }
    for t in 0..t_len {
        let vo = vo_vy.get(t).copied().unwrap_or(0.0);
        let uv = ((0.45 - vo) / 0.30).clamp(0.0, 1.0);
        let uv_strict = ((0.30 - vo) / 0.25).clamp(0.0, 1.0);
        let fw = ((flux[t] - 0.55) / 0.45).clamp(0.0, 1.0);
        let mut cons_sp = 0.0f32;
        let mut vl_stop_sp = 0.0f32;
        if n_cond >= 19 && (t + 1) * n_cond <= cond_tc.len() {
            let c = &cond_tc[t * n_cond..(t + 1) * n_cond];
            if ja_phon_spans {
                // `JA_CAV_PHONES` layout: c[17] = role (+1 onset, 0 vowel, -1 coda/nasal),
                // c[18] = voicing (+1 voiced, -0.5 devoiced, -1 voiceless obstruent).
                if c[17].abs() > 0.5 {
                    cons_sp = 1.0;
                }
                if c[18] < -0.5 {
                    vl_stop_sp = 1.0;
                }
            } else {
                for ch in 12..19 {
                    if c[ch] > 0.5 {
                        cons_sp = 1.0;
                        break;
                    }
                }
                for ch in 13..16 {
                    if c[ch] > 0.5 {
                        vl_stop_sp = 1.0;
                        break;
                    }
                }
            }
        }
        raw_hi[t] = (0.85 * cons_sp).max(uv).max(0.85 * fw);
        raw_lo[t] = uv_strict.max(vl_stop_sp);
    }
    let mut out = vec![0.0f32; t_len * 2];
    for t in 0..t_len {
        let tm = t.saturating_sub(1);
        let tp = (t + 1).min(t_len - 1);
        let sm_lo = (raw_lo[tm] + raw_lo[t] + raw_lo[tp]) * (1.0 / 3.0);
        let sm_hi = (raw_hi[tm] + raw_hi[t] + raw_hi[tp]) * (1.0 / 3.0);
        out[2 * t] = (B_LO * sm_lo).clamp(0.0, 1.0);
        out[2 * t + 1] = (B_HI * sm_hi).clamp(0.0, 1.0);
    }
    out
}

/// Pure 3-tap voiced median filter (`med3`, zero Gaussian blur).
/// Kills single-frame FDTD/YIN octave/boundary glitches while preserving 100% of
/// Mandarin Tone 2/3/4 pitch agility when `FLAG_SMOOTH_F0` is set
/// (never runs on EN/JA where `flags & FLAG_SMOOTH_F0 == 0`).
fn smooth_f0_voiced_in_place(f0: &mut [f32], vo: &[f32]) {
    let n = f0.len().min(vo.len());
    if n < 3 {
        return;
    }
    let mut vm = vec![false; n];
    let mut n_voiced = 0usize;
    for i in 0..n {
        if vo[i] > 0.35 && f0[i] > 40.0 {
            vm[i] = true;
            n_voiced += 1;
        }
    }
    if n_voiced < 3 {
        return;
    }
    let mut out = f0[..n].to_vec();
    let mut buf = [0.0f32; 3];
    for i in 0..n {
        if !vm[i] {
            continue;
        }
        let lo = i.saturating_sub(1);
        let hi = (i + 2).min(n);
        let mut cnt = 0usize;
        for j in lo..hi {
            if vm[j] {
                buf[cnt] = f0[j];
                cnt += 1;
            }
        }
        buf[..cnt].sort_by(|a, b| a.total_cmp(b));
        out[i] = buf[cnt / 2];
    }
    f0[..n].copy_from_slice(&out);
}

/// Compact FP16 Zero-Init Emotion FiLM Adapter (`EMOF0001`, 8 banks = 4 emotions x 2 genders,
/// ~330 KB FP16). Every modulation is `y * (1 + k * gamma) + k * beta`; strictly skipped when
/// `emo_id == 0` or `k <= 1e-4` (100% bit-identical Neutral!).
#[derive(Clone, Debug)]
struct EmoFilmW {
    n_banks: usize,
    d_s1: usize,
    n_s1_base: usize,
    n_s1_sym: usize,
    d_rfm: usize,
    n_rfm_c: usize,
    n_rfm_v: usize,
    s1_base: Vec<f32>,      // [8, n_s1_base, 2, d_s1]
    s1_sym: Vec<f32>,       // [8, n_s1_sym, 2, d_s1]
    s1_out: Vec<f32>,       // [8, 2, d_s1]
    s1_sym_out: Vec<f32>,   // [8, 2, d_s1]
    s1_mel_bias: Vec<f32>,  // [8, N_MELS]
    rfm_cond: Vec<f32>,     // [8, n_rfm_c, 2, d_rfm]
    rfm_vel: Vec<f32>,      // [8, n_rfm_v, 2, d_rfm]
    rfm_cond_out: Vec<f32>, // [8, 2, d_rfm]
    rfm_vel_out: Vec<f32>,  // [8, 2, d_rfm]
}

impl EmoFilmW {
    fn parse(r: &mut Reader<'_>) -> Result<Self, String> {
        let magic = r.take(8)?;
        if magic != EMOF_MAGIC {
            return Err(format!("EMOF0001 bad magic: {magic:?}"));
        }
        let n_banks = r.u16()? as usize;
        let d_s1 = r.u16()? as usize;
        let n_s1_base = r.u16()? as usize;
        let n_s1_sym = r.u16()? as usize;
        let d_rfm = r.u16()? as usize;
        let n_rfm_c = r.u16()? as usize;
        let n_rfm_v = r.u16()? as usize;
        if n_banks != 8 {
            return Err(format!("EMOF0001 expected 8 banks, got {n_banks}"));
        }
        let read_f16 = |rd: &mut Reader<'_>, n: usize| -> Result<Vec<f32>, String> {
            let raw = rd.take(n * 2)?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                out.push(f16_to_f32(bits));
            }
            Ok(out)
        };
        let s1_base = read_f16(r, n_banks * n_s1_base * 2 * d_s1)?;
        let s1_sym = read_f16(r, n_banks * n_s1_sym * 2 * d_s1)?;
        let s1_out = read_f16(r, n_banks * 2 * d_s1)?;
        let s1_sym_out = read_f16(r, n_banks * 2 * d_s1)?;
        let s1_mel_bias = read_f16(r, n_banks * N_MELS)?;
        let rfm_cond = read_f16(r, n_banks * n_rfm_c * 2 * d_rfm)?;
        let rfm_vel = read_f16(r, n_banks * n_rfm_v * 2 * d_rfm)?;
        let rfm_cond_out = read_f16(r, n_banks * 2 * d_rfm)?;
        let rfm_vel_out = read_f16(r, n_banks * 2 * d_rfm)?;
        Ok(Self {
            n_banks,
            d_s1,
            n_s1_base,
            n_s1_sym,
            d_rfm,
            n_rfm_c,
            n_rfm_v,
            s1_base,
            s1_sym,
            s1_out,
            s1_sym_out,
            s1_mel_bias,
            rfm_cond,
            rfm_vel,
            rfm_cond_out,
            rfm_vel_out,
        })
    }

    #[inline]
    fn bank_for(&self, emo_id: u8, fem: bool) -> Option<usize> {
        if emo_id == 0 || emo_id > 4 {
            return None;
        }
        let b = ((emo_id - 1) as usize) * 2 + if fem { 1 } else { 0 };
        (b < self.n_banks).then_some(b)
    }

    #[inline]
    fn s1_base_slice(&self, bank: usize, blk: usize) -> Option<&[f32]> {
        if blk >= self.n_s1_base { return None; }
        let stride = 2 * self.d_s1;
        let off = (bank * self.n_s1_base + blk) * stride;
        Some(&self.s1_base[off..off + stride])
    }

    #[inline]
    fn s1_sym_slice(&self, bank: usize, blk: usize) -> Option<&[f32]> {
        if blk >= self.n_s1_sym { return None; }
        let stride = 2 * self.d_s1;
        let off = (bank * self.n_s1_sym + blk) * stride;
        Some(&self.s1_sym[off..off + stride])
    }

    #[inline]
    fn s1_out_slice(&self, bank: usize) -> &[f32] {
        let stride = 2 * self.d_s1;
        let off = bank * stride;
        &self.s1_out[off..off + stride]
    }

    #[inline]
    fn s1_sym_out_slice(&self, bank: usize) -> &[f32] {
        let stride = 2 * self.d_s1;
        let off = bank * stride;
        &self.s1_sym_out[off..off + stride]
    }

    #[inline]
    fn s1_mel_bias_slice(&self, bank: usize) -> &[f32] {
        let off = bank * N_MELS;
        &self.s1_mel_bias[off..off + N_MELS]
    }

    #[inline]
    fn rfm_cond_slice(&self, bank: usize, blk: usize) -> Option<&[f32]> {
        if blk >= self.n_rfm_c { return None; }
        let stride = 2 * self.d_rfm;
        let off = (bank * self.n_rfm_c + blk) * stride;
        Some(&self.rfm_cond[off..off + stride])
    }

    #[inline]
    fn rfm_vel_slice(&self, bank: usize, blk: usize) -> Option<&[f32]> {
        if blk >= self.n_rfm_v { return None; }
        let stride = 2 * self.d_rfm;
        let off = (bank * self.n_rfm_v + blk) * stride;
        Some(&self.rfm_vel[off..off + stride])
    }

    #[inline]
    fn rfm_cond_out_slice(&self, bank: usize) -> &[f32] {
        let stride = 2 * self.d_rfm;
        let off = bank * stride;
        &self.rfm_cond_out[off..off + stride]
    }

    #[inline]
    fn rfm_vel_out_slice(&self, bank: usize) -> &[f32] {
        let stride = 2 * self.d_rfm;
        let off = bank * stride;
        &self.rfm_vel_out[off..off + stride]
    }
}

#[inline]
fn apply_film_vec(dst: &mut [f32], gb: &[f32], k: f32) {
    let d = dst.len();
    for c in 0..d {
        dst[c] = dst[c] * (1.0 + k * gb[c]) + k * gb[d + c];
    }
}

#[inline(always)]
fn gelu_tanh_f32(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.797_884_560_802_865_4_f64 * (x as f64 + 0.044_715_f64 * x3 as f64);
    (0.5 * (x as f64) * (1.0 + tanh(inner.clamp(-20.0, 20.0)))) as f32
}

#[inline(always)]
fn norm_mel_val(m: f32) -> f32 {
    (m + 4.5) * 0.25
}

/// Convert IEEE-754 binary16 bits to `f32` without `std` intrinsics (portable across wasm32/native).
#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize mantissa
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn layer_norm_eps6(ln_w: &LayerNorm, x: &[f32], out: &mut [f32]) {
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
    let inv_std = (1.0 / sqrt((var * inv_n) as f64 + 1e-6)) as f32;
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * ln_w.w[i] + ln_w.b[i];
    }
}

fn layer_norm_eps5(ln_w: &LayerNorm, x: &[f32], out: &mut [f32]) {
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
        out[i] = (x[i] - mean) * inv_std * ln_w.w[i] + ln_w.b[i];
    }
}

fn read_tensor_f32(r: &mut Reader<'_>, expected_len: usize) -> Result<Vec<f32>, String> {
    let dtype = r.take(1)?[0];
    match dtype {
        0 => r.f32_vec(expected_len),
        1 => {
            let raw = r.take(expected_len * 2)?;
            let mut out = Vec::with_capacity(expected_len);
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        2 => {
            let sc = r.f32()?;
            let raw = r.take(expected_len)?;
            let mut out = Vec::with_capacity(expected_len);
            for &b in raw {
                out.push((b as i8) as f32 * sc);
            }
            Ok(out)
        }
        other => Err(format!("CHCV0008 unknown tensor dtype {other}")),
    }
}

fn parse_ln(r: &mut Reader<'_>, dim: usize) -> Result<LayerNorm, String> {
    let w = read_tensor_f32(r, dim)?;
    let b = read_tensor_f32(r, dim)?;
    Ok(LayerNorm { w, b })
}

/// Dense matrix layer `[rows, cols] + bias[rows]`, decoded once to `f32` at parse time
/// from `F32` (0), IEEE-754 `F16` (1), or row-wise `Q8Row` (2).
#[derive(Clone, Debug)]
struct DenseW {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl DenseW {
    fn parse(r: &mut Reader<'_>, exp_rows: usize, exp_cols: usize) -> Result<Self, String> {
        let dtype = r.take(1)?[0];
        let rows = r.u32()? as usize;
        let cols = r.u32()? as usize;
        if rows != exp_rows || cols != exp_cols {
            return Err(format!("CHCV0008 mat shape mismatch: got ({rows},{cols}), want ({exp_rows},{exp_cols})"));
        }
        let n = rows * cols;
        let w = match dtype {
            0 => r.f32_vec(n)?,
            1 => {
                let raw = r.take(n * 2)?;
                let mut out = Vec::with_capacity(n);
                for ch in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                out
            }
            2 => {
                let scales = r.f32_vec(rows)?;
                let raw = r.take(n)?;
                let mut out = vec![0.0f32; n];
                for rr in 0..rows {
                    let sc = scales[rr];
                    let base = rr * cols;
                    for c in 0..cols {
                        out[base + c] = (raw[base + c] as i8) as f32 * sc;
                    }
                }
                out
            }
            other => return Err(format!("CHCV0008 unknown mat dtype {other}")),
        };
        let b = r.f32_vec(rows)?;
        Ok(Self { rows, cols, w, b })
    }

    #[inline]
    fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
        let cols = x.len();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            unsafe {
                let mut acc = _mm_setzero_ps();
                let mut c = 0usize;
                let pw = w.as_ptr();
                let px = x.as_ptr();
                while c + 4 <= cols {
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(pw.add(c)), _mm_loadu_ps(px.add(c))));
                    c += 4;
                }
                let mut buf = [0.0f32; 4];
                _mm_storeu_ps(buf.as_mut_ptr(), acc);
                let mut s = (buf[0] + buf[1]) + (buf[2] + buf[3]);
                while c < cols { s += w[c] * x[c]; c += 1; }
                return s;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let mut acc = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= cols {
                let vw = unsafe { v128_load(w.as_ptr().add(c) as *const v128) };
                let vx = unsafe { v128_load(x.as_ptr().add(c) as *const v128) };
                acc = f32x4_add(acc, f32x4_mul(vw, vx));
                c += 4;
            }
            let mut s = (f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc))
                + (f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc));
            while c < cols { s += w[c] * x[c]; c += 1; }
            return s;
        }
        #[allow(unreachable_code)]
        {
            let mut s0 = 0.0f32; let mut s1 = 0.0f32; let mut s2 = 0.0f32; let mut s3 = 0.0f32;
            let mut c = 0usize;
            while c + 4 <= cols {
                s0 += w[c] * x[c]; s1 += w[c + 1] * x[c + 1];
                s2 += w[c + 2] * x[c + 2]; s3 += w[c + 3] * x[c + 3];
                c += 4;
            }
            let mut s = (s0 + s1) + (s2 + s3);
            while c < cols { s += w[c] * x[c]; c += 1; }
            s
        }
    }

    /// 4-frame weight-reusing SIMD GEMM tile: loads each weight row ONCE across 4 frames.
    #[inline]
    fn apply_4frames(&self, x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32], o0: &mut [f32], o1: &mut [f32], o2: &mut [f32], o3: &mut [f32]) {
        let cols = self.cols;
        for r in 0..self.rows {
            let wr = &self.w[r * cols..(r + 1) * cols];
            let br = self.b[r];
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::*;
                unsafe {
                    let mut a0 = _mm_setzero_ps();
                    let mut a1 = _mm_setzero_ps();
                    let mut a2 = _mm_setzero_ps();
                    let mut a3 = _mm_setzero_ps();
                    let pw = wr.as_ptr();
                    let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
                    let mut c = 0usize;
                    while c + 4 <= cols {
                        let wv = _mm_loadu_ps(pw.add(c));
                        a0 = _mm_add_ps(a0, _mm_mul_ps(wv, _mm_loadu_ps(p0.add(c))));
                        a1 = _mm_add_ps(a1, _mm_mul_ps(wv, _mm_loadu_ps(p1.add(c))));
                        a2 = _mm_add_ps(a2, _mm_mul_ps(wv, _mm_loadu_ps(p2.add(c))));
                        a3 = _mm_add_ps(a3, _mm_mul_ps(wv, _mm_loadu_ps(p3.add(c))));
                        c += 4;
                    }
                    let mut b = [0.0f32; 4];
                    _mm_storeu_ps(b.as_mut_ptr(), a0); let mut s0 = br + (b[0] + b[1]) + (b[2] + b[3]);
                    _mm_storeu_ps(b.as_mut_ptr(), a1); let mut s1 = br + (b[0] + b[1]) + (b[2] + b[3]);
                    _mm_storeu_ps(b.as_mut_ptr(), a2); let mut s2 = br + (b[0] + b[1]) + (b[2] + b[3]);
                    _mm_storeu_ps(b.as_mut_ptr(), a3); let mut s3 = br + (b[0] + b[1]) + (b[2] + b[3]);
                    while c < cols {
                        let wv = wr[c];
                        s0 += wv * x0[c]; s1 += wv * x1[c]; s2 += wv * x2[c]; s3 += wv * x3[c];
                        c += 1;
                    }
                    o0[r] = s0; o1[r] = s1; o2[r] = s2; o3[r] = s3;
                    continue;
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                let mut a0 = f32x4_splat(0.0);
                let mut a1 = f32x4_splat(0.0);
                let mut a2 = f32x4_splat(0.0);
                let mut a3 = f32x4_splat(0.0);
                let mut c = 0usize;
                while c + 4 <= cols {
                    unsafe {
                        let wv = v128_load(wr.as_ptr().add(c) as *const v128);
                        a0 = f32x4_add(a0, f32x4_mul(wv, v128_load(x0.as_ptr().add(c) as *const v128)));
                        a1 = f32x4_add(a1, f32x4_mul(wv, v128_load(x1.as_ptr().add(c) as *const v128)));
                        a2 = f32x4_add(a2, f32x4_mul(wv, v128_load(x2.as_ptr().add(c) as *const v128)));
                        a3 = f32x4_add(a3, f32x4_mul(wv, v128_load(x3.as_ptr().add(c) as *const v128)));
                    }
                    c += 4;
                }
                let mut s0 = br + (f32x4_extract_lane::<0>(a0) + f32x4_extract_lane::<1>(a0)) + (f32x4_extract_lane::<2>(a0) + f32x4_extract_lane::<3>(a0));
                let mut s1 = br + (f32x4_extract_lane::<0>(a1) + f32x4_extract_lane::<1>(a1)) + (f32x4_extract_lane::<2>(a1) + f32x4_extract_lane::<3>(a1));
                let mut s2 = br + (f32x4_extract_lane::<0>(a2) + f32x4_extract_lane::<1>(a2)) + (f32x4_extract_lane::<2>(a2) + f32x4_extract_lane::<3>(a2));
                let mut s3 = br + (f32x4_extract_lane::<0>(a3) + f32x4_extract_lane::<1>(a3)) + (f32x4_extract_lane::<2>(a3) + f32x4_extract_lane::<3>(a3));
                while c < cols {
                    let wv = wr[c];
                    s0 += wv * x0[c]; s1 += wv * x1[c]; s2 += wv * x2[c]; s3 += wv * x3[c];
                    c += 1;
                }
                o0[r] = s0; o1[r] = s1; o2[r] = s2; o3[r] = s3;
                continue;
            }
            #[allow(unreachable_code)]
            {
                let (mut s0, mut s1, mut s2, mut s3) = (br, br, br, br);
                for c in 0..cols {
                    let wv = wr[c];
                    s0 += wv * x0[c]; s1 += wv * x1[c]; s2 += wv * x2[c]; s3 += wv * x3[c];
                }
                o0[r] = s0; o1[r] = s1; o2[r] = s2; o3[r] = s3;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_4frames_avx2_fma(
        &self,
        x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32],
        o0: &mut [f32], o1: &mut [f32], o2: &mut [f32], o3: &mut [f32],
    ) {
        use core::arch::x86_64::*;
        unsafe {
            let cols = self.cols;
            let (p0, p1, p2, p3) = (x0.as_ptr(), x1.as_ptr(), x2.as_ptr(), x3.as_ptr());
            #[inline(always)]
            unsafe fn hsum256(v: __m256) -> f32 {
                unsafe {
                    let hi = _mm256_extractf128_ps(v, 1);
                    let lo = _mm256_castps256_ps128(v);
                    let s = _mm_add_ps(lo, hi);
                    let shuf = _mm_movehdup_ps(s);
                    let sums = _mm_add_ps(s, shuf);
                    let shuf2 = _mm_movehl_ps(shuf, sums);
                    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
                }
            }
            for r in 0..self.rows {
                let wr = &self.w[r * cols..(r + 1) * cols];
                let br = self.b[r];
                let pw = wr.as_ptr();
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let wv = _mm256_loadu_ps(pw.add(c));
                    a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p0.add(c)), a0);
                    a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p1.add(c)), a1);
                    a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p2.add(c)), a2);
                    a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p3.add(c)), a3);
                    c += 8;
                }
                let mut s0 = br + hsum256(a0);
                let mut s1 = br + hsum256(a1);
                let mut s2 = br + hsum256(a2);
                let mut s3 = br + hsum256(a3);
                while c < cols {
                    let wv = *pw.add(c);
                    s0 += wv * *p0.add(c);
                    s1 += wv * *p1.add(c);
                    s2 += wv * *p2.add(c);
                    s3 += wv * *p3.add(c);
                    c += 1;
                }
                o0[r] = s0;
                o1[r] = s1;
                o2[r] = s2;
                o3[r] = s3;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_avx2_fma(&self, x: &[f32], out: &mut [f32]) {
        use core::arch::x86_64::*;
        unsafe {
            let cols = self.cols;
            let px = x.as_ptr();
            #[inline(always)]
            unsafe fn hsum256(v: __m256) -> f32 {
                unsafe {
                    let hi = _mm256_extractf128_ps(v, 1);
                    let lo = _mm256_castps256_ps128(v);
                    let s = _mm_add_ps(lo, hi);
                    let shuf = _mm_movehdup_ps(s);
                    let sums = _mm_add_ps(s, shuf);
                    let shuf2 = _mm_movehl_ps(shuf, sums);
                    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
                }
            }
            let mut r = 0usize;
            while r + 4 <= self.rows {
                let pw0 = self.w.as_ptr().add(r * cols);
                let pw1 = self.w.as_ptr().add((r + 1) * cols);
                let pw2 = self.w.as_ptr().add((r + 2) * cols);
                let pw3 = self.w.as_ptr().add((r + 3) * cols);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let xv = _mm256_loadu_ps(px.add(c));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pw0.add(c)), xv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pw1.add(c)), xv, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(pw2.add(c)), xv, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(pw3.add(c)), xv, a3);
                    c += 8;
                }
                let mut s0 = self.b[r] + hsum256(a0);
                let mut s1 = self.b[r + 1] + hsum256(a1);
                let mut s2 = self.b[r + 2] + hsum256(a2);
                let mut s3 = self.b[r + 3] + hsum256(a3);
                while c < cols {
                    let xv = *px.add(c);
                    s0 += *pw0.add(c) * xv;
                    s1 += *pw1.add(c) * xv;
                    s2 += *pw2.add(c) * xv;
                    s3 += *pw3.add(c) * xv;
                    c += 1;
                }
                out[r] = s0;
                out[r + 1] = s1;
                out[r + 2] = s2;
                out[r + 3] = s3;
                r += 4;
            }
            while r < self.rows {
                let pw = self.w.as_ptr().add(r * cols);
                let mut a0 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pw.add(c)), _mm256_loadu_ps(px.add(c)), a0);
                    c += 8;
                }
                let mut s = self.b[r] + hsum256(a0);
                while c < cols {
                    s += *pw.add(c) * *px.add(c);
                    c += 1;
                }
                out[r] = s;
                r += 1;
            }
        }
    }

    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        let x = &x[..cols];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { self.apply_avx2_fma(x, out); }
            return;
        }
        for r in 0..self.rows {
            out[r] = self.b[r] + Self::dot_f32(&self.w[r * cols..(r + 1) * cols], x);
        }
    }

    fn apply_seq(&self, x_tc: &[f32], t_len: usize, out_tr: &mut [f32]) {
        let cols = self.cols;
        let rows = self.rows;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        let mut t = 0usize;
        while t + 4 <= t_len {
            let (xs, _) = x_tc[t * cols..(t + 4) * cols].split_at(4 * cols);
            let (x0, rest) = xs.split_at(cols);
            let (x1, rest) = rest.split_at(cols);
            let (x2, x3) = rest.split_at(cols);
            let (os, _) = out_tr[t * rows..(t + 4) * rows].split_at_mut(4 * rows);
            let (o0, rest) = os.split_at_mut(rows);
            let (o1, rest) = rest.split_at_mut(rows);
            let (o2, o3) = rest.split_at_mut(rows);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { self.apply_4frames_avx2_fma(x0, x1, x2, x3, o0, o1, o2, o3); }
                t += 4;
                continue;
            }
            self.apply_4frames(x0, x1, x2, x3, o0, o1, o2, o3);
            t += 4;
        }
        while t < t_len {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { self.apply_avx2_fma(&x_tc[t * cols..(t + 1) * cols], &mut out_tr[t * rows..(t + 1) * rows]); }
                t += 1;
                continue;
            }
            self.apply(&x_tc[t * cols..(t + 1) * cols], &mut out_tr[t * rows..(t + 1) * rows]);
            t += 1;
        }
    }
}

/// 1D Conv storing weights permuted as `[out_ch, k * in_ch]` for fast dense dot products.
#[derive(Clone, Debug)]
struct Conv1dW {
    in_ch: usize,
    out_ch: usize,
    k: usize,
    pad_l: usize,
    pad_r: usize,
    mat: DenseW,
}

impl Conv1dW {
    fn parse(r: &mut Reader<'_>, in_ch: usize, out_ch: usize, k: usize, pad_l: usize, pad_r: usize) -> Result<Self, String> {
        let mat = DenseW::parse(r, out_ch, k * in_ch)?;
        Ok(Self { in_ch, out_ch, k, pad_l, pad_r, mat })
    }

    fn apply_seq(&self, x_tc: &[f32], t_in: usize, out_tr: &mut [f32]) -> usize {
        self.apply_seq_lora(x_tc, t_in, out_tr, None)
    }

    fn apply_seq_lora(
        &self,
        x_tc: &[f32],
        t_in: usize,
        out_tr: &mut [f32],
        lora: Option<(&LoRaPair, usize)>,
    ) -> usize {
        let total = t_in + self.pad_l + self.pad_r;
        let t_out = total - self.k + 1;
        debug_assert_eq!(out_tr.len(), t_out * self.out_ch);
        let col_dim = self.k * self.in_ch;
        let mut cols4 = vec![0.0f32; 4 * col_dim];
        let mut o = 0usize;
        while o < t_out {
            let batch = (t_out - o).min(4);
            for b in 0..batch {
                let oo = o + b;
                let col = &mut cols4[b * col_dim..(b + 1) * col_dim];
                for ki in 0..self.k {
                    let src_t = oo as isize + ki as isize - self.pad_l as isize;
                    let dst = &mut col[ki * self.in_ch..(ki + 1) * self.in_ch];
                    if src_t >= 0 && (src_t as usize) < t_in {
                        let st = src_t as usize;
                        dst.copy_from_slice(&x_tc[st * self.in_ch..(st + 1) * self.in_ch]);
                    } else {
                        dst.fill(0.0);
                    }
                }
            }
            let out_slice = &mut out_tr[o * self.out_ch..(o + batch) * self.out_ch];
            self.mat.apply_seq(&cols4[..batch * col_dim], batch, out_slice);
            if let Some((lo, lang)) = lora {
                lo.add_delta_seq(lang, &cols4[..batch * col_dim], batch, out_slice);
            }
            o += batch;
        }
        t_out
    }
}

/// Depthwise Conv1d with bias `[ch, k]`.
#[derive(Clone, Debug)]
struct DwConv1dW {
    ch: usize,
    k: usize,
    dil: usize,
    pad_l: usize,
    pad_r: usize,
    w: Vec<f32>, // [ch * k]
    b: Vec<f32>, // [ch]
}

impl DwConv1dW {
    fn parse(r: &mut Reader<'_>, ch: usize, k: usize, dil: usize, pad_l: usize, pad_r: usize) -> Result<Self, String> {
        let w = read_tensor_f32(r, ch * k)?;
        let b = r.f32_vec(ch)?;
        Ok(Self { ch, k, dil, pad_l, pad_r, w, b })
    }

    fn apply_seq(&self, x_tc: &[f32], t_in: usize, out_tc: &mut [f32]) {
        let ch = self.ch;
        let k = self.k;
        let dil = self.dil as isize;
        let pad_l = self.pad_l as isize;
        let t_out = (t_in + self.pad_l + self.pad_r - (k - 1) * self.dil - 1) + 1;
        debug_assert_eq!(out_tc.len(), t_out * ch);
        for o in 0..t_out {
            let ob = &mut out_tc[o * ch..(o + 1) * ch];
            ob.copy_from_slice(&self.b);
            for ki in 0..k {
                let st = o as isize + (ki as isize) * dil - pad_l;
                if st >= 0 && (st as usize) < t_in {
                    let xb = &x_tc[(st as usize) * ch..((st as usize) + 1) * ch];
                    for c in 0..ch {
                        ob[c] += self.w[c * k + ki] * xb[c];
                    }
                }
            }
        }
    }
}

/// 2D Conv `[out_ch, in_ch, kh, kw]` with zero padding on `[in_ch, H, T]`.
#[derive(Clone, Debug)]
struct Conv2dW {
    in_ch: usize,
    out_ch: usize,
    kh: usize,
    kw: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Conv2dW {
    fn parse(r: &mut Reader<'_>, in_ch: usize, out_ch: usize, kh: usize, kw: usize) -> Result<Self, String> {
        let w = read_tensor_f32(r, out_ch * in_ch * kh * kw)?;
        let b = r.f32_vec(out_ch)?;
        Ok(Self { in_ch, out_ch, kh, kw, w, b })
    }

    fn apply_cft(&self, x: &[f32], h_dim: usize, t_len: usize, out: &mut [f32]) {
        let ph = (self.kh / 2) as isize;
        let pw = (self.kw / 2) as isize;
        let plane = h_dim * t_len;
        for oc in 0..self.out_ch {
            let bias = self.b[oc];
            let ob = &mut out[oc * plane..(oc + 1) * plane];
            ob.fill(bias);
            for ic in 0..self.in_ch {
                let xb = &x[ic * plane..(ic + 1) * plane];
                let w_ic = (oc * self.in_ch + ic) * self.kh * self.kw;
                for dh in 0..self.kh {
                    let h_off = dh as isize - ph;
                    for dw in 0..self.kw {
                        let wv = self.w[w_ic + dh * self.kw + dw];
                        let w_off = dw as isize - pw;
                        for f in 0..h_dim {
                            let sf = f as isize + h_off;
                            if sf < 0 || (sf as usize) >= h_dim {
                                continue;
                            }
                            let sf_u = sf as usize;
                            let o_row = &mut ob[f * t_len..(f + 1) * t_len];
                            let x_row = &xb[sf_u * t_len..(sf_u + 1) * t_len];
                            let t_start = (-w_off).max(0) as usize;
                            let t_end = ((t_len as isize) - w_off).min(t_len as isize).max(0) as usize;
                            for t in t_start..t_end {
                                o_row[t] += wv * x_row[(t as isize + w_off) as usize];
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct GruLayerW {
    in_dim: usize,
    hid_dim: usize,
    w_ih: DenseW, // [3*hid, in_dim]
    w_hh: DenseW, // [3*hid, hid]
}

impl GruLayerW {
    fn parse(r: &mut Reader<'_>, in_dim: usize, hid_dim: usize) -> Result<Self, String> {
        let w_ih = DenseW::parse(r, 3 * hid_dim, in_dim)?;
        let w_hh = DenseW::parse(r, 3 * hid_dim, hid_dim)?;
        Ok(Self { in_dim, hid_dim, w_ih, w_hh })
    }

    fn apply_seq(&self, x_tc: &[f32], t_len: usize, reverse: bool, out_th: &mut [f32]) {
        self.apply_seq_lora(x_tc, t_len, reverse, out_th, None)
    }

    fn apply_seq_lora(
        &self,
        x_tc: &[f32],
        t_len: usize,
        reverse: bool,
        out_th: &mut [f32],
        lora: Option<(&LoRaPair, &LoRaPair, usize)>,
    ) {
        let h = self.hid_dim;
        let mut state = vec![0.0f32; h];
        let mut gi = vec![0.0f32; 3 * h];
        let mut gh = vec![0.0f32; 3 * h];
        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let xt = &x_tc[t * self.in_dim..(t + 1) * self.in_dim];
            self.w_ih.apply(xt, &mut gi);
            self.w_hh.apply(&state, &mut gh);
            if let Some((l_ih, l_hh, lang)) = lora {
                l_ih.add_delta(lang, xt, &mut gi);
                l_hh.add_delta(lang, &state, &mut gh);
            }
            for i in 0..h {
                let rr = sigmoid_f32(gi[i] + gh[i]);
                let zz = sigmoid_f32(gi[h + i] + gh[h + i]);
                let nn = tanh_f32(gi[2 * h + i] + rr * gh[2 * h + i]);
                state[i] = (1.0 - zz) * nn + zz * state[i];
            }
            out_th[t * h..(t + 1) * h].copy_from_slice(&state);
        }
    }
}

/// 2-layer Bidirectional GRU matching PyTorch `nn.GRU(dim, dim/2, num_layers=2, bidirectional=True)`.
#[derive(Clone, Debug)]
struct BiGru2W {
    dim: usize,
    l0_f: GruLayerW,
    l0_b: GruLayerW,
    l1_f: GruLayerW,
    l1_b: GruLayerW,
}

impl BiGru2W {
    fn parse(r: &mut Reader<'_>, dim: usize) -> Result<Self, String> {
        let h = dim / 2;
        let l0_f = GruLayerW::parse(r, dim, h)?;
        let l0_b = GruLayerW::parse(r, dim, h)?;
        let l1_f = GruLayerW::parse(r, dim, h)?;
        let l1_b = GruLayerW::parse(r, dim, h)?;
        Ok(Self { dim, l0_f, l0_b, l1_f, l1_b })
    }

    fn apply_seq(&self, x_tc: &[f32], t_len: usize) -> Vec<f32> {
        let h = self.dim / 2;
        let mut f0 = vec![0.0f32; t_len * h];
        let mut b0 = vec![0.0f32; t_len * h];
        self.l0_f.apply_seq(x_tc, t_len, false, &mut f0);
        self.l0_b.apply_seq(x_tc, t_len, true, &mut b0);
        let mut mid = vec![0.0f32; t_len * self.dim];
        for t in 0..t_len {
            mid[t * self.dim..t * self.dim + h].copy_from_slice(&f0[t * h..(t + 1) * h]);
            mid[t * self.dim + h..(t + 1) * self.dim].copy_from_slice(&b0[t * h..(t + 1) * h]);
        }
        let mut f1 = vec![0.0f32; t_len * h];
        let mut b1 = vec![0.0f32; t_len * h];
        self.l1_f.apply_seq(&mid, t_len, false, &mut f1);
        self.l1_b.apply_seq(&mid, t_len, true, &mut b1);
        for t in 0..t_len {
            mid[t * self.dim..t * self.dim + h].copy_from_slice(&f1[t * h..(t + 1) * h]);
            mid[t * self.dim + h..(t + 1) * self.dim].copy_from_slice(&b1[t * h..(t + 1) * h]);
        }
        mid
    }
}

#[derive(Clone, Debug)]
struct ConvNeXtBlkW {
    dim: usize,
    hidden: usize,
    dw: DwConv1dW,
    ln: LayerNorm,
    t_proj: Option<DenseW>, // [2*dim, 128]
    pw1: DenseW,            // [hidden, dim]
    pw2: DenseW,            // [dim, hidden]
    gamma: Vec<f32>,        // [dim]
}

impl ConvNeXtBlkW {
    fn parse(r: &mut Reader<'_>, dim: usize, hidden: usize, k: usize, dil: usize, pad_l: usize, pad_r: usize, cond_time: bool) -> Result<Self, String> {
        let dw = DwConv1dW::parse(r, dim, k, dil, pad_l, pad_r)?;
        let ln = parse_ln(r, dim)?;
        let t_proj = if cond_time { Some(DenseW::parse(r, 2 * dim, 128)?) } else { None };
        let pw1 = DenseW::parse(r, hidden, dim)?;
        let pw2 = DenseW::parse(r, dim, hidden)?;
        let gamma = read_tensor_f32(r, dim)?;
        Ok(Self { dim, hidden, dw, ln, t_proj, pw1, pw2, gamma })
    }

    fn apply_seq(&self, x_tc: &mut [f32], t_len: usize, t_emb: Option<&[f32]>, film: Option<(&[f32], f32)>) {
        self.apply_seq_lora(x_tc, t_len, t_emb, film, None)
    }

    fn apply_seq_lora(
        &self,
        x_tc: &mut [f32],
        t_len: usize,
        t_emb: Option<&[f32]>,
        film: Option<(&[f32], f32)>,
        lora: Option<(&LoRaPair, &LoRaPair, usize)>,
    ) {
        let d = self.dim;
        let mut dw_out = vec![0.0f32; t_len * d];
        self.dw.apply_seq(x_tc, t_len, &mut dw_out);
        let mut t_mod = if let (Some(tp), Some(te)) = (&self.t_proj, t_emb) {
            let mut silu_te = [0.0f32; 128];
            for i in 0..128 {
                silu_te[i] = silu_f32(te[i]);
            }
            let mut m = vec![0.0f32; 2 * d];
            tp.apply(&silu_te, &mut m);
            Some(m)
        } else {
            None
        };
        let mut h_seq = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let dst = &mut h_seq[t * d..(t + 1) * d];
            layer_norm_eps6(&self.ln, &dw_out[t * d..(t + 1) * d], dst);
            if let Some(ref mut tm) = t_mod {
                for c in 0..d {
                    dst[c] = dst[c] * (1.0 + tm[c]) + tm[d + c];
                }
            }
            if let Some((gb, k)) = film {
                apply_film_vec(dst, gb, k);
            }
        }
        let mut hid_seq = vec![0.0f32; t_len * self.hidden];
        self.pw1.apply_seq(&h_seq, t_len, &mut hid_seq);
        if let Some((l1, _, lang)) = lora {
            l1.add_delta_seq(lang, &h_seq, t_len, &mut hid_seq);
        }
        for v in hid_seq.iter_mut() { *v = gelu_tanh_f32(*v); }
        let mut proj_seq = vec![0.0f32; t_len * d];
        self.pw2.apply_seq(&hid_seq, t_len, &mut proj_seq);
        if let Some((_, l2, lang)) = lora {
            l2.add_delta_seq(lang, &hid_seq, t_len, &mut proj_seq);
        }
        for t in 0..t_len {
            let dst = &mut x_tc[t * d..(t + 1) * d];
            let pr = &proj_seq[t * d..(t + 1) * d];
            for c in 0..d {
                dst[c] += pr[c] * self.gamma[c];
            }
        }
    }
}

#[derive(Clone, Debug)]
struct NcS1ExtW {
    bwd_ln: LayerNorm,
    bwd_gru0: GruLayerW,
    bwd_gru1: GruLayerW,
    bwd_gamma: Vec<f32>,
    sym_blocks: Vec<ConvNeXtBlkW>,
    sym_out_ln: LayerNorm,
    sym_out_proj: DenseW,
}

/// Tiny front-end spectral stem (`~1 KB`) of `WarmS1MaxW`, also parsed in `dsp_only` mode so
/// WASM can prepare `u_padded` for WebGPU without allocating the ~165 MB CPU neural matrices.
#[derive(Clone, Debug)]
struct S1FstemW {
    n_cond: usize,
    fstem_c1_w: Vec<f32>, // [12 * 5]
    fstem_c1_b: Vec<f32>, // [12]
    fstem_c2_w: Vec<f32>, // [2 * 12 * 5]
    fstem_c2_b: Vec<f32>, // [2]
}

impl S1FstemW {
    fn build_u_padded(&self, mel_tm: &[f32], cond_tc: &[f32], t_len: usize) -> Vec<f32> {
        let u_dim = 300 + self.n_cond;
        let t_pad = t_len + 6; // F.pad(..., (2, 4))
        let mut u_padded = vec![0.0f32; t_pad * u_dim];
        let mut h1 = [0.0f32; 12 * N_MELS];
        let mut m_n = [0.0f32; N_MELS];
        for t in 0..t_len {
            for f in 0..N_MELS {
                m_n[f] = norm_mel_val(mel_tm[t * N_MELS + f].max(MEL_MIN));
            }
            for c in 0..12 {
                let kw = &self.fstem_c1_w[c * 5..(c + 1) * 5];
                let bias = self.fstem_c1_b[c];
                for f in 0..N_MELS {
                    let mut acc = bias;
                    for k in 0..5 {
                        let fi = f as isize + k as isize - 2;
                        if fi >= 0 && (fi as usize) < N_MELS {
                            acc += kw[k] * m_n[fi as usize];
                        }
                    }
                    h1[c * N_MELS + f] = silu_f32(acc);
                }
            }
            let dst = &mut u_padded[(t + 2) * u_dim..(t + 3) * u_dim];
            for oc in 0..2 {
                let bias = self.fstem_c2_b[oc];
                for f in 0..N_MELS {
                    let mut acc = bias;
                    for ic in 0..12 {
                        let kw = &self.fstem_c2_w[(oc * 12 + ic) * 5..(oc * 12 + ic + 1) * 5];
                        for k in 0..5 {
                            let fi = f as isize + k as isize - 2;
                            if fi >= 0 && (fi as usize) < N_MELS {
                                acc += kw[k] * h1[ic * N_MELS + fi as usize];
                            }
                        }
                    }
                    dst[oc * N_MELS + f] = acc;
                }
            }
            dst[200..300].copy_from_slice(&m_n);
            dst[300..u_dim].copy_from_slice(&cond_tc[t * self.n_cond..(t + 1) * self.n_cond]);
        }
        u_padded
    }
}

struct S1HeaderAndFstem {
    d: usize,
    h: usize,
    n_b_base: usize,
    n_b_sym: usize,
    h_sym: usize,
    dils_b: Vec<usize>,
    ftaps_b: Vec<usize>,
    dils_s: Vec<usize>,
    fstem: S1FstemW,
}

fn parse_s1_header_and_fstem(r: &mut Reader<'_>) -> Result<S1HeaderAndFstem, String> {
    let d = r.u16()? as usize;
    let h = r.u16()? as usize;
    let n_b_base = r.u16()? as usize;
    let n_b_sym = r.u16()? as usize;
    let n_cond = r.u16()? as usize;
    let h_sym = r.u16()? as usize;
    let mut dils_b = Vec::with_capacity(n_b_base);
    for _ in 0..n_b_base { dils_b.push(r.u16()? as usize); }
    let mut ftaps_b = Vec::with_capacity(n_b_base);
    for _ in 0..n_b_base { ftaps_b.push(r.u16()? as usize); }
    let mut dils_s = Vec::with_capacity(n_b_sym);
    for _ in 0..n_b_sym { dils_s.push(r.u16()? as usize); }

    let fstem_c1_w = read_tensor_f32(r, 12 * 5)?;
    let fstem_c1_b = r.f32_vec(12)?;
    let fstem_c2_w = read_tensor_f32(r, 2 * 12 * 5)?;
    let fstem_c2_b = r.f32_vec(2)?;
    Ok(S1HeaderAndFstem {
        d, h, n_b_base, n_b_sym, h_sym, dils_b, ftaps_b, dils_s,
        fstem: S1FstemW { n_cond, fstem_c1_w, fstem_c1_b, fstem_c2_w, fstem_c2_b },
    })
}

/// Stage 1 (`DirectCausalMelV6` `S1-V9`, or `WarmNonCausalS1Max` with `ext = Some(...)`).
#[derive(Clone, Debug)]
struct WarmS1MaxW {
    d: usize,
    _h: usize,
    in_conv: Conv1dW,     // (300 + n_cond) -> d, k=5
    in_ln: LayerNorm,
    fwd_gru0: GruLayerW,
    fwd_gru1: GruLayerW,
    base_blocks: Vec<ConvNeXtBlkW>,
    out_ln: LayerNorm,
    out_proj: DenseW,     // d -> 100
    ext: Option<NcS1ExtW>,
}

impl WarmS1MaxW {
    fn parse_after_fstem(r: &mut Reader<'_>, hdr: &S1HeaderAndFstem, skip_nc_s1: bool) -> Result<Self, String> {
        let d = hdr.d;
        let h = hdr.h;
        let in_conv = Conv1dW::parse(r, 300 + hdr.fstem.n_cond, d, 5, 0, 0)?;
        let in_ln = parse_ln(r, d)?;
        let fwd_gru0 = GruLayerW::parse(r, d, d)?;
        let fwd_gru1 = GruLayerW::parse(r, d, d)?;
        let mut base_blocks = Vec::with_capacity(hdr.n_b_base);
        for i in 0..hdr.n_b_base {
            let dil = hdr.dils_b[i];
            let ft = hdr.ftaps_b[i];
            let past = 6 - ft;
            base_blocks.push(ConvNeXtBlkW::parse(r, d, h, 7, dil, past * dil, ft * dil, false)?);
        }
        let out_ln = parse_ln(r, d)?;
        let out_proj = DenseW::parse(r, N_MELS, d)?;

        let ext = if skip_nc_s1 {
            None
        } else {
            let bwd_ln = parse_ln(r, d)?;
            let bwd_gru0 = GruLayerW::parse(r, d, d)?;
            let bwd_gru1 = GruLayerW::parse(r, d, d)?;
            let bwd_gamma = read_tensor_f32(r, d)?;
            let mut sym_blocks = Vec::with_capacity(hdr.n_b_sym);
            for i in 0..hdr.n_b_sym {
                let dil = hdr.dils_s[i];
                let pad = 3 * dil;
                sym_blocks.push(ConvNeXtBlkW::parse(r, d, hdr.h_sym, 7, dil, pad, pad, false)?);
            }
            let sym_out_ln = parse_ln(r, d)?;
            let sym_out_proj = DenseW::parse(r, N_MELS, d)?;
            Some(NcS1ExtW { bwd_ln, bwd_gru0, bwd_gru1, bwd_gamma, sym_blocks, sym_out_ln, sym_out_proj })
        };
        Ok(Self {
            d, _h: h, in_conv, in_ln, fwd_gru0, fwd_gru1, base_blocks, out_ln, out_proj, ext,
        })
    }

    fn forward(
        &self,
        fstem: &S1FstemW,
        mel_tm: &[f32],
        cond_tc: &[f32],
        t_len: usize,
        emo_film: Option<(&EmoFilmW, usize, f32)>,
        cjk_s1: Option<(&S1CjkLoRaW, usize, usize)>,
    ) -> Vec<f32> {
        let d = self.d;
        let t_pad = t_len + 6; // F.pad(..., (2, 4))
        let u_padded = fstem.build_u_padded(mel_tm, cond_tc, t_len);

        let t_h = t_pad - 4; // == t_len + 2
        let mut h0_raw = vec![0.0f32; t_h * d];
        self.in_conv.apply_seq_lora(
            &u_padded,
            t_pad,
            &mut h0_raw,
            cjk_s1.map(|(c, l, _)| (&c.in_conv, l)),
        );
        let mut h0 = vec![0.0f32; t_h * d];
        for t in 0..t_h {
            let dst = &mut h0[t * d..(t + 1) * d];
            layer_norm_eps5(&self.in_ln, &h0_raw[t * d..(t + 1) * d], dst);
            if let Some((c, _, b)) = cjk_s1 {
                apply_film_vec(dst, c.in_film_slice(b), 1.0);
            }
        }

        // Forward 2-layer GRU over t_h
        let mut gf0 = vec![0.0f32; t_h * d];
        let mut gf1 = vec![0.0f32; t_h * d];
        self.fwd_gru0.apply_seq_lora(&h0, t_h, false, &mut gf0, cjk_s1.map(|(c, l, _)| (&c.fwd0_ih, &c.fwd0_hh, l)));
        self.fwd_gru1.apply_seq_lora(&gf0, t_h, false, &mut gf1, cjk_s1.map(|(c, l, _)| (&c.fwd1_ih, &c.fwd1_hh, l)));

        let mut h = vec![0.0f32; t_h * d];
        if let Some(ref ext) = self.ext {
            let mut hb_in = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                layer_norm_eps6(&ext.bwd_ln, &h0[t * d..(t + 1) * d], &mut hb_in[t * d..(t + 1) * d]);
            }
            let mut gb0 = vec![0.0f32; t_len * d];
            let mut gb1 = vec![0.0f32; t_len * d];
            ext.bwd_gru0.apply_seq_lora(&hb_in, t_len, true, &mut gb0, cjk_s1.map(|(c, l, _)| (&c.bwd0_ih, &c.bwd0_hh, l)));
            ext.bwd_gru1.apply_seq_lora(&gb0, t_len, true, &mut gb1, cjk_s1.map(|(c, l, _)| (&c.bwd1_ih, &c.bwd1_hh, l)));
            for t in 0..t_h {
                let t_src = t.min(t_len - 1); // replicate pad right by 2 frames
                for c in 0..d {
                    h[t * d + c] = h0[t * d + c] + gf1[t * d + c] + gb1[t_src * d + c] * ext.bwd_gamma[c];
                }
            }
        } else {
            for i in 0..h.len() { h[i] = h0[i] + gf1[i]; }
        }
        if let Some((c, _, b)) = cjk_s1 {
            let hf = c.h_film_slice(b);
            for t in 0..t_h {
                apply_film_vec(&mut h[t * d..(t + 1) * d], hf, 1.0);
            }
        }
        for (bi, blk) in self.base_blocks.iter().enumerate() {
            let bf = if let Some((c, _, b)) = cjk_s1 {
                (bi < c.n_base).then(|| (c.base_film_slice(b, bi), 1.0))
            } else {
                emo_film.and_then(|(ef, b, k)| ef.s1_base_slice(b, bi).map(|s| (s, k)))
            };
            let blo = cjk_s1.and_then(|(c, l, _)| (bi < c.n_base).then(|| (&c.base_pw1[bi], &c.base_pw2[bi], l)));
            blk.apply_seq_lora(&mut h, t_h, None, bf, blo);
        }
        let mut out_mel = vec![0.0f32; t_len * N_MELS];
        let mut ln_tmp = vec![0.0f32; d];
        let mut d_base = [0.0f32; N_MELS];
        let mut d_sym = [0.0f32; N_MELS];
        let mut hs = h;
        let mut base_deltas = vec![0.0f32; t_len * N_MELS];
        for t in 0..t_len {
            layer_norm_eps6(&self.out_ln, &hs[t * d..(t + 1) * d], &mut ln_tmp);
            if let Some((c, _, b)) = cjk_s1 {
                apply_film_vec(&mut ln_tmp, c.out_film_slice(b), 1.0);
            } else if let Some((ef, b, k)) = emo_film {
                apply_film_vec(&mut ln_tmp, ef.s1_out_slice(b), k);
            }
            self.out_proj.apply(&ln_tmp, &mut d_base);
            if let Some((c, l, _)) = cjk_s1 {
                c.out_proj.add_delta(l, &ln_tmp, &mut d_base);
            }
            base_deltas[t * N_MELS..(t + 1) * N_MELS].copy_from_slice(&d_base);
        }
        if let Some(ref ext) = self.ext {
            for (bi, sb) in ext.sym_blocks.iter().enumerate() {
                let sf = if let Some((c, _, b)) = cjk_s1 {
                    (bi < c.n_sym).then(|| (c.sym_film_slice(b, bi), 1.0))
                } else {
                    emo_film.and_then(|(ef, b, k)| ef.s1_sym_slice(b, bi).map(|s| (s, k)))
                };
                let slo = cjk_s1.and_then(|(c, l, _)| (bi < c.n_sym).then(|| (&c.sym_pw1[bi], &c.sym_pw2[bi], l)));
                sb.apply_seq_lora(&mut hs, t_h, None, sf, slo);
            }
            for t in 0..t_len {
                layer_norm_eps6(&ext.sym_out_ln, &hs[t * d..(t + 1) * d], &mut ln_tmp);
                if let Some((c, _, b)) = cjk_s1 {
                    apply_film_vec(&mut ln_tmp, c.sym_out_film_slice(b), 1.0);
                } else if let Some((ef, b, k)) = emo_film {
                    apply_film_vec(&mut ln_tmp, ef.s1_sym_out_slice(b), k);
                }
                ext.sym_out_proj.apply(&ln_tmp, &mut d_sym);
                if let Some((c, l, _)) = cjk_s1 {
                    c.sym_out_proj.add_delta(l, &ln_tmp, &mut d_sym);
                }
                for m in 0..N_MELS {
                    let mc = mel_tm[t * N_MELS + m].max(MEL_MIN);
                    let mb = if let Some((c, _, b)) = cjk_s1 {
                        c.mel_bias_slice(b)[m]
                    } else {
                        emo_film.map_or(0.0f32, |(ef, b, k)| k * ef.s1_mel_bias_slice(b)[m])
                    };
                    out_mel[t * N_MELS + m] = (mc + 4.0 * base_deltas[t * N_MELS + m] + 4.0 * d_sym[m] + mb).clamp(MEL_MIN, 5.0);
                }
            }
        } else {
            for t in 0..t_len {
                for m in 0..N_MELS {
                    let mc = mel_tm[t * N_MELS + m].max(MEL_MIN);
                    let mb = if let Some((c, _, b)) = cjk_s1 {
                        c.mel_bias_slice(b)[m]
                    } else {
                        emo_film.map_or(0.0f32, |(ef, b, k)| k * ef.s1_mel_bias_slice(b)[m])
                    };
                    out_mel[t * N_MELS + m] = (mc + 4.0 * base_deltas[t * N_MELS + m] + mb).clamp(MEL_MIN, 5.0);
                }
            }
        }
        out_mel
    }
}

/// Stage 1B (`RFMV3Max`): Non-causal 0..3.2 kHz Flow Matching Source Reconstructor with CFG + Heun ODE.
#[derive(Clone, Debug)]
struct RfmV3MaxW {
    n_lo: usize,
    n_hi: usize,
    dim: usize,
    cond_in: Conv1dW,
    cond_ln: LayerNorm,
    cond_bigru: BiGru2W,
    cond_blocks: Vec<ConvNeXtBlkW>,
    cond_out_ln: LayerNorm,
    null_cond: Vec<f32>, // [dim]
    t_fc1: DenseW,       // 128 -> 256
    t_fc2: DenseW,       // 256 -> 128
    stem2d_c0: Conv2dW,  // 3 -> 32, 5x5
    stem2d_c1: Conv2dW,  // 32 -> 32, 5x5
    stem2d_c2: Conv2dW,  // 32 -> 4, 3x3
    vel_in: Conv1dW,     // 5*n_lo + dim -> dim, k=3
    vel_in_ln: LayerNorm,
    vel_t_inp: DenseW,   // 128 -> 2*dim
    vel_bigru: BiGru2W,
    vel_blocks: Vec<ConvNeXtBlkW>,
    vel_out_ln: LayerNorm,
    vel_out: DenseW,     // dim -> n_lo
}

impl RfmV3MaxW {
    fn parse(r: &mut Reader<'_>, n_lo: usize, n_hi: usize) -> Result<Self, String> {
        let dim = r.u16()? as usize;
        let hidden = r.u16()? as usize;
        let n_cb = r.u16()? as usize;
        let n_vb = r.u16()? as usize;
        let mut c_dils = Vec::with_capacity(n_cb);
        for _ in 0..n_cb { c_dils.push(r.u16()? as usize); }
        let mut v_dils = Vec::with_capacity(n_vb);
        for _ in 0..n_vb { v_dils.push(r.u16()? as usize); }

        let cond_in = Conv1dW::parse(r, N_MELS + n_hi + 4 + 3 * n_lo, dim, 5, 2, 2)?;
        let cond_ln = parse_ln(r, dim)?;
        let cond_bigru = BiGru2W::parse(r, dim)?;
        let mut cond_blocks = Vec::with_capacity(n_cb);
        for dil in c_dils {
            cond_blocks.push(ConvNeXtBlkW::parse(r, dim, hidden, 7, dil, 3 * dil, 3 * dil, false)?);
        }
        let cond_out_ln = parse_ln(r, dim)?;
        let null_cond = read_tensor_f32(r, dim)?;
        let t_fc1 = DenseW::parse(r, 256, 128)?;
        let t_fc2 = DenseW::parse(r, 128, 256)?;
        let stem2d_c0 = Conv2dW::parse(r, 3, 32, 5, 5)?;
        let stem2d_c1 = Conv2dW::parse(r, 32, 32, 5, 5)?;
        let stem2d_c2 = Conv2dW::parse(r, 32, 4, 3, 3)?;
        let vel_in = Conv1dW::parse(r, 5 * n_lo + dim, dim, 3, 1, 1)?;
        let vel_in_ln = parse_ln(r, dim)?;
        let vel_t_inp = DenseW::parse(r, 2 * dim, 128)?;
        let vel_bigru = BiGru2W::parse(r, dim)?;
        let mut vel_blocks = Vec::with_capacity(n_vb);
        for dil in v_dils {
            vel_blocks.push(ConvNeXtBlkW::parse(r, dim, hidden, 7, dil, 3 * dil, 3 * dil, true)?);
        }
        let vel_out_ln = parse_ln(r, dim)?;
        let vel_out = DenseW::parse(r, n_lo, dim)?;
        Ok(Self {
            n_lo, n_hi, dim, cond_in, cond_ln, cond_bigru, cond_blocks, cond_out_ln, null_cond,
            t_fc1, t_fc2, stem2d_c0, stem2d_c1, stem2d_c2,
            vel_in, vel_in_ln, vel_t_inp, vel_bigru, vel_blocks, vel_out_ln, vel_out,
        })
    }

    fn time_emb(&self, t_val: f32) -> [f32; 128] {
        let mut s = [0.0f32; 128];
        let log_10k = ln(10_000.0);
        for i in 0..64 {
            let freq = exp(-log_10k * (i as f64) / 64.0);
            let ang = (t_val as f64) * freq;
            s[i] = sin(ang) as f32;
            s[64 + i] = cos(ang) as f32;
        }
        let mut h = [0.0f32; 256];
        self.t_fc1.apply(&s, &mut h);
        for v in h.iter_mut() { *v = silu_f32(*v); }
        let mut out = [0.0f32; 128];
        self.t_fc2.apply(&h, &mut out);
        out
    }

    fn encode_cond(
        &self,
        env_n: &[f32],
        hi_n: &[f32],
        f0_vec: &[f32],
        harm3: &[f32],
        t_len: usize,
        emo_film: Option<(&EmoFilmW, usize, f32)>,
        cjk_rfm: Option<(&RfmCjkLoRaW, usize, usize)>,
    ) -> Vec<f32> {
        let n_lo = self.n_lo;
        let c_in = N_MELS + self.n_hi + 4 + 3 * n_lo;
        let mut x = vec![0.0f32; t_len * c_in];
        for t in 0..t_len {
            let d = &mut x[t * c_in..(t + 1) * c_in];
            d[..N_MELS].copy_from_slice(&env_n[t * N_MELS..(t + 1) * N_MELS]);
            let o1 = N_MELS;
            d[o1..o1 + self.n_hi].copy_from_slice(&hi_n[t * self.n_hi..(t + 1) * self.n_hi]);
            let o2 = o1 + self.n_hi;
            d[o2..o2 + 4].copy_from_slice(&f0_vec[t * 4..(t + 1) * 4]);
            let o3 = o2 + 4;
            d[o3..o3 + 3 * n_lo].copy_from_slice(&harm3[t * 3 * n_lo..(t + 1) * 3 * n_lo]);
        }
        let dim = self.dim;
        let mut h_raw = vec![0.0f32; t_len * dim];
        self.cond_in.apply_seq(&x, t_len, &mut h_raw);
        let mut h = vec![0.0f32; t_len * dim];
        for t in 0..t_len {
            layer_norm_eps6(&self.cond_ln, &h_raw[t * dim..(t + 1) * dim], &mut h[t * dim..(t + 1) * dim]);
        }
        let g = self.cond_bigru.apply_seq(&h, t_len);
        for i in 0..h.len() { h[i] += g[i]; }
        for (bi, blk) in self.cond_blocks.iter().enumerate() {
            let cf = if let Some((c, _, b)) = cjk_rfm {
                (bi < c.n_cond).then(|| (c.cond_film_slice(b, bi), 1.0))
            } else {
                emo_film.and_then(|(ef, b, k)| ef.rfm_cond_slice(b, bi).map(|s| (s, k)))
            };
            let clo = cjk_rfm.and_then(|(c, l, _)| (bi < c.n_cond).then(|| (&c.cond_pw1[bi], &c.cond_pw2[bi], l)));
            blk.apply_seq_lora(&mut h, t_len, None, cf, clo);
        }
        let mut out = vec![0.0f32; t_len * dim];
        for t in 0..t_len {
            let dst = &mut out[t * dim..(t + 1) * dim];
            layer_norm_eps6(&self.cond_out_ln, &h[t * dim..(t + 1) * dim], dst);
            if let Some((c, _, b)) = cjk_rfm {
                apply_film_vec(dst, c.cond_out_film_slice(b), 1.0);
            } else if let Some((ef, b, k)) = emo_film {
                apply_film_vec(dst, ef.rfm_cond_out_slice(b), k);
            }
        }
        out
    }

    fn pred_vel(
        &self,
        r_t: &[f32],
        t_val: f32,
        h_cond: &[f32],
        harm3: &[f32],
        t_len: usize,
        emo_film: Option<(&EmoFilmW, usize, f32)>,
        cjk_rfm: Option<(&RfmCjkLoRaW, usize, usize)>,
    ) -> Vec<f32> {
        let n_lo = self.n_lo;
        let dim = self.dim;
        let te = self.time_emb(t_val);
        // Build [3, n_lo, t_len] input for 2D stem: [r_t, h_sharp, h_mid]
        let plane = n_lo * t_len;
        let mut s_in = vec![0.0f32; 3 * plane];
        for t in 0..t_len {
            for f in 0..n_lo {
                s_in[f * t_len + t] = r_t[t * n_lo + f];
                s_in[plane + f * t_len + t] = harm3[t * 3 * n_lo + f];
                s_in[2 * plane + f * t_len + t] = harm3[t * 3 * n_lo + n_lo + f];
            }
        }
        let mut s0 = vec![0.0f32; 32 * plane];
        self.stem2d_c0.apply_cft(&s_in, n_lo, t_len, &mut s0);
        for v in s0.iter_mut() { *v = silu_f32(*v); }
        let mut s1 = vec![0.0f32; 32 * plane];
        self.stem2d_c1.apply_cft(&s0, n_lo, t_len, &mut s1);
        for v in s1.iter_mut() { *v = silu_f32(*v); }
        let mut s2 = vec![0.0f32; 4 * plane];
        self.stem2d_c2.apply_cft(&s1, n_lo, t_len, &mut s2);

        let v_cin = 5 * n_lo + dim;
        let mut vin = vec![0.0f32; t_len * v_cin];
        for t in 0..t_len {
            let d = &mut vin[t * v_cin..(t + 1) * v_cin];
            for c in 0..4 {
                for f in 0..n_lo {
                    d[c * n_lo + f] = s2[c * plane + f * t_len + t];
                }
            }
            d[4 * n_lo..5 * n_lo].copy_from_slice(&r_t[t * n_lo..(t + 1) * n_lo]);
            d[5 * n_lo..].copy_from_slice(&h_cond[t * dim..(t + 1) * dim]);
        }
        let mut h_raw = vec![0.0f32; t_len * dim];
        self.vel_in.apply_seq(&vin, t_len, &mut h_raw);
        let mut silu_te = [0.0f32; 128];
        for i in 0..128 { silu_te[i] = silu_f32(te[i]); }
        let mut tmod = vec![0.0f32; 2 * dim];
        self.vel_t_inp.apply(&silu_te, &mut tmod);
        let mut h = vec![0.0f32; t_len * dim];
        for t in 0..t_len {
            layer_norm_eps6(&self.vel_in_ln, &h_raw[t * dim..(t + 1) * dim], &mut h[t * dim..(t + 1) * dim]);
            for c in 0..dim {
                h[t * dim + c] = h[t * dim + c] * (1.0 + tmod[c]) + tmod[dim + c];
            }
        }
        let g = self.vel_bigru.apply_seq(&h, t_len);
        for i in 0..h.len() { h[i] += g[i]; }
        for (bi, blk) in self.vel_blocks.iter().enumerate() {
            let vf = if let Some((c, _, b)) = cjk_rfm {
                (bi < c.n_vel).then(|| (c.vel_film_slice(b, bi), 1.0))
            } else {
                emo_film.and_then(|(ef, b, k)| ef.rfm_vel_slice(b, bi).map(|s| (s, k)))
            };
            let vlo = cjk_rfm.and_then(|(c, l, _)| (bi < c.n_vel).then(|| (&c.vel_pw1[bi], &c.vel_pw2[bi], l)));
            blk.apply_seq_lora(&mut h, t_len, Some(&te), vf, vlo);
        }
        let mut out = vec![0.0f32; t_len * n_lo];
        let mut ln_tmp = vec![0.0f32; dim];
        for t in 0..t_len {
            layer_norm_eps6(&self.vel_out_ln, &h[t * dim..(t + 1) * dim], &mut ln_tmp);
            if let Some((c, _, b)) = cjk_rfm {
                apply_film_vec(&mut ln_tmp, c.vel_out_film_slice(b), 1.0);
            } else if let Some((ef, b, k)) = emo_film {
                apply_film_vec(&mut ln_tmp, ef.rfm_vel_out_slice(b), k);
            }
            let out_t = &mut out[t * n_lo..(t + 1) * n_lo];
            self.vel_out.apply(&ln_tmp, out_t);
            if let Some((c, l, _)) = cjk_rfm {
                c.vel_out.add_delta(l, &ln_tmp, out_t);
            }
        }
        out
    }

    fn sample_low(
        &self,
        env_mel: &[f32],
        hi_mel: &[f32],
        f0_vec: &[f32],
        harm3: &[f32],
        t_len: usize,
        n_steps: usize,
        temp: f32,
        cfg: f32,
        seed: u32,
        emo_film: Option<(&EmoFilmW, usize, f32)>,
        cjk_rfm: Option<(&RfmCjkLoRaW, usize, usize)>,
    ) -> Vec<f32> {
        let mut env_n = vec![0.0f32; t_len * N_MELS];
        let mut hi_n = vec![0.0f32; t_len * self.n_hi];
        for i in 0..env_n.len() { env_n[i] = norm_mel_val(env_mel[i]); }
        for i in 0..hi_n.len() { hi_n[i] = norm_mel_val(hi_mel[i]); }
        let h_cond = self.encode_cond(&env_n, &hi_n, f0_vec, harm3, t_len, emo_film, cjk_rfm);
        let use_cfg = (cfg - 1.0).abs() >= 1e-3;
        let (h_null, harm_null) = if use_cfg {
            let mut hn = vec![0.0f32; t_len * self.dim];
            for t in 0..t_len {
                hn[t * self.dim..(t + 1) * self.dim].copy_from_slice(&self.null_cond);
            }
            (hn, vec![0.0f32; t_len * 3 * self.n_lo])
        } else {
            (Vec::new(), Vec::new())
        };

        // Deterministic Box-Muller Gaussian initialization via crate::math::Rng
        let mut rng = Rng::new(seed);
        let n_el = t_len * self.n_lo;
        let mut r = vec![0.0f32; n_el];
        let mut i = 0usize;
        while i < n_el {
            let u1 = rng.next().max(1e-12);
            let u2 = rng.next();
            let mag = sqrt(-2.0 * ln(u1));
            let ang = TAU * u2;
            r[i] = (mag * cos(ang)) as f32 * temp;
            if i + 1 < n_el {
                r[i + 1] = (mag * sin(ang)) as f32 * temp;
            }
            i += 2;
        }

        let vel = |x: &[f32], tv: f32| -> Vec<f32> {
            let vc = self.pred_vel(x, tv, &h_cond, harm3, t_len, emo_film, cjk_rfm);
            if !use_cfg {
                return vc;
            }
            let vu = self.pred_vel(x, tv, &h_null, &harm_null, t_len, emo_film, cjk_rfm);
            vu.iter().zip(vc.iter()).map(|(&u, &c)| u + cfg * (c - u)).collect()
        };

        let dt = 1.0 / (n_steps.max(1) as f32);
        for s in 0..n_steps.max(1) {
            let t0 = (s as f32) * dt;
            let v0 = vel(&r, t0);
            if n_steps >= 2 {
                let t1 = ((s + 1) as f32 * dt).min(1.0);
                let r1: Vec<f32> = r.iter().zip(v0.iter()).map(|(&ri, &vi)| ri + dt * vi).collect();
                let v1 = vel(&r1, t1);
                for k in 0..n_el {
                    r[k] += 0.5 * dt * (v0[k] + v1[k]);
                }
            } else {
                for k in 0..n_el {
                    r[k] += dt * v0[k];
                }
            }
        }
        let mut out = vec![0.0f32; n_el];
        for t in 0..t_len {
            for f in 0..self.n_lo {
                out[t * self.n_lo + f] = (env_mel[t * N_MELS + f].max(MEL_MIN) + r[t * self.n_lo + f]).clamp(MEL_MIN, 5.0);
            }
        }
        out
    }
}

/// Optional F0 + Harmonic + Micro-Jitter + Breath-Noise Source Adapter (`VocosNSF24k`).
#[derive(Clone, Debug)]
struct VocosNsfAdapterW {
    exc_c0: Conv1dW,      // (517) -> 192, k=5
    exc_c1: Conv1dW,      // 192 -> 192, k=5
    exc_c2: Conv1dW,      // 192 -> 512, k=3
    exc_gamma0: Vec<f32>, // [512]
    exc_gamma4: Vec<f32>, // [512]
    pl_fc1: DenseW,       // 518 -> 128
    pl_fc2: DenseW,       // 128 -> 513
    pl_gamma: f32,        // raw logit -> sigmoid(pl_gamma)
    res_head: DenseW,     // 516 -> 1026
}

impl VocosNsfAdapterW {
    fn parse(r: &mut Reader<'_>, d2: usize) -> Result<Self, String> {
        let exc_c0 = Conv1dW::parse(r, N_BINS_24 + 4, 192, 5, 2, 2)?;
        let exc_c1 = Conv1dW::parse(r, 192, 192, 5, 2, 2)?;
        let exc_c2 = Conv1dW::parse(r, 192, d2, 3, 1, 1)?;
        let exc_gamma0 = read_tensor_f32(r, d2)?;
        let exc_gamma4 = read_tensor_f32(r, d2)?;
        let pl_fc1 = DenseW::parse(r, 128, d2 + 6)?;
        let pl_fc2 = DenseW::parse(r, N_BINS_24, 128)?;
        let pl_gamma = r.f32()?;
        let res_head = DenseW::parse(r, N_BINS_24 * 2, d2 + 4)?;
        Ok(Self { exc_c0, exc_c1, exc_c2, exc_gamma0, exc_gamma4, pl_fc1, pl_fc2, pl_gamma, res_head })
    }
}

#[derive(Clone, Debug)]
struct SymVocosW {
    d: usize,
    _h: usize,
    embed: Conv1dW,
    norm_in: LayerNorm,
    blocks: Vec<ConvNeXtBlkW>,
    norm_out: LayerNorm,
    head: DenseW, // d -> 2 * 513
    nsf: Option<VocosNsfAdapterW>,
}

impl SymVocosW {
    fn parse(r: &mut Reader<'_>, has_nsf: bool) -> Result<Self, String> {
        let d = r.u16()? as usize;
        let h = r.u16()? as usize;
        let n_b = r.u16()? as usize;
        let embed = Conv1dW::parse(r, N_MELS, d, 7, 3, 3)?;
        let norm_in = parse_ln(r, d)?;
        let mut blocks = Vec::with_capacity(n_b);
        for _ in 0..n_b {
            blocks.push(ConvNeXtBlkW::parse(r, d, h, 7, 1, 3, 3, false)?);
        }
        let norm_out = parse_ln(r, d)?;
        let head = DenseW::parse(r, N_BINS_24 * 2, d)?;
        let nsf = if has_nsf { Some(VocosNsfAdapterW::parse(r, d)?) } else { None };
        Ok(Self { d, _h: h, embed, norm_in, blocks, norm_out, head, nsf })
    }

    fn decode(
        &self,
        mel_tm: &[f32],
        t_len: usize,
        out_len: usize,
        f0_vo: Option<(&[f32], &[f32], u32)>,
        emo_post: Option<&EmoPostStft>,
        cjk_s2: Option<(&S2CjkLoRaW, usize, usize)>,
    ) -> Vec<f32> {
        let d = self.d;
        let mut h_raw = vec![0.0f32; t_len * d];
        self.embed.apply_seq_lora(mel_tm, t_len, &mut h_raw, cjk_s2.map(|(c, l, _)| (&c.embed, l)));
        let mut h = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let dst = &mut h[t * d..(t + 1) * d];
            layer_norm_eps6(&self.norm_in, &h_raw[t * d..(t + 1) * d], dst);
            if let Some((c, _, b)) = cjk_s2 {
                apply_film_vec(dst, c.norm_in_film_slice(b), 1.0);
            }
        }

        // Optional VocosNSF24k excitation features
        let exc_ctx = if let (Some(nsf), Some((f0_hz, vo, seed))) = (&self.nsf, f0_vo) {
            let (exc, f0_vec) = synth_harmonic_noise_exc(f0_hz, vo, t_len, out_len, 0.0025, seed);
            let (e_mag, e_cos, e_sin) = stft_24k_polar(&exc, t_len);
            let c_in = N_BINS_24 + 4;
            let mut ex_in = vec![0.0f32; t_len * c_in];
            for t in 0..t_len {
                for b in 0..N_BINS_24 {
                    ex_in[t * c_in + b] = (ln((e_mag[t * N_BINS_24 + b].max(1e-5)) as f64) as f32 + 5.0) * 0.2;
                }
                ex_in[t * c_in + N_BINS_24..(t + 1) * c_in].copy_from_slice(&f0_vec[t * 4..(t + 1) * 4]);
            }
            let mut c0 = vec![0.0f32; t_len * 192];
            nsf.exc_c0.apply_seq(&ex_in, t_len, &mut c0);
            for v in c0.iter_mut() { *v = silu_f32(*v); }
            let mut c1 = vec![0.0f32; t_len * 192];
            nsf.exc_c1.apply_seq(&c0, t_len, &mut c1);
            for v in c1.iter_mut() { *v = silu_f32(*v); }
            let mut e_feat = vec![0.0f32; t_len * d];
            nsf.exc_c2.apply_seq(&c1, t_len, &mut e_feat);
            for t in 0..t_len {
                for c in 0..d {
                    h[t * d + c] += e_feat[t * d + c] * nsf.exc_gamma0[c];
                }
            }
            Some((nsf, e_feat, f0_vec, e_mag, e_cos, e_sin))
        } else {
            None
        };

        for (i, blk) in self.blocks.iter().enumerate() {
            let bf = cjk_s2.and_then(|(c, _, b)| (i < c.n_blk).then(|| (c.blk_film_slice(b, i), 1.0)));
            let blo = cjk_s2.and_then(|(c, l, _)| (i < c.n_blk).then(|| (&c.blk_pw1[i], &c.blk_pw2[i], l)));
            blk.apply_seq_lora(&mut h, t_len, None, bf, blo);
            if i == 3 {
                if let Some((nsf, ref e_feat, ..)) = exc_ctx {
                    for t in 0..t_len {
                        for c in 0..d {
                            h[t * d + c] += e_feat[t * d + c] * nsf.exc_gamma4[c];
                        }
                    }
                }
            }
        }

        let mut stft_re = vec![0.0f32; t_len * N_BINS_24];
        let mut stft_im = vec![0.0f32; t_len * N_BINS_24];
        let mut h_out = vec![0.0f32; d];
        let mut raw = vec![0.0f32; 2 * N_BINS_24];
        let mut d_raw = vec![0.0f32; 2 * N_BINS_24];
        let mut pl_in = vec![0.0f32; d + 6];
        let mut pl_h = [0.0f32; 128];
        let mut pl_l = vec![0.0f32; N_BINS_24];
        let mut res_in = vec![0.0f32; d + 4];
        let mut rng_br = emo_post.map(|ep| Rng::new(ep.seed ^ 0x5AD1_B4E7));
        for t in 0..t_len {
            layer_norm_eps6(&self.norm_out, &h[t * d..(t + 1) * d], &mut h_out);
            if let Some((c, _, b)) = cjk_s2 {
                apply_film_vec(&mut h_out, c.norm_out_film_slice(b), 1.0);
            }
            self.head.apply(&h_out, &mut raw);
            if let Some((c, l, _)) = cjk_s2 {
                c.head.add_delta(l, &h_out, &mut raw);
            }
            let fg = emo_post.map_or(1.0f32, |ep| ep.frame_gain[t]);
            if let Some((nsf, _, ref f0_vec, ref e_mag, ref e_cos, ref e_sin)) = exc_ctx {
                res_in[..d].copy_from_slice(&h_out);
                res_in[d..].copy_from_slice(&f0_vec[t * 4..(t + 1) * 4]);
                nsf.res_head.apply(&res_in, &mut d_raw);
                for k in 0..2 * N_BINS_24 { raw[k] += d_raw[k]; }
                let em = &e_mag[t * N_BINS_24..(t + 1) * N_BINS_24];
                let mut e_sum = 0.0f32;
                let mut e_pk = 0.0f32;
                for &v in em { e_sum += v; if v > e_pk { e_pk = v; } }
                pl_in[..d].copy_from_slice(&h_out);
                pl_in[d..d + 4].copy_from_slice(&f0_vec[t * 4..(t + 1) * 4]);
                pl_in[d + 4] = e_sum / (N_BINS_24 as f32);
                pl_in[d + 5] = e_pk;
                nsf.pl_fc1.apply(&pl_in, &mut pl_h);
                for v in pl_h.iter_mut() { *v = silu_f32(*v); }
                nsf.pl_fc2.apply(&pl_h, &mut pl_l);
                let g_sig = sigmoid_f32(nsf.pl_gamma) * f0_vec[t * 4 + 2];
                for b in 0..N_BINS_24 {
                    let mut mag = (exp(raw[b].clamp(-14.0, 4.60517) as f64) as f32).min(100.0);
                    if let Some(ep) = emo_post {
                        mag *= ep.eq_gain[b] * fg;
                    }
                    let p = raw[N_BINS_24 + b] as f64;
                    let cv = cos(p) as f32;
                    let sv = sin(p) as f32;
                    let wl = sigmoid_f32(pl_l[b]) * g_sig;
                    let re_d = (1.0 - wl) * cv + wl * e_cos[t * N_BINS_24 + b];
                    let im_d = (1.0 - wl) * sv + wl * e_sin[t * N_BINS_24 + b];
                    let nrm = sqrt((re_d * re_d + im_d * im_d + 1e-8) as f64) as f32;
                    stft_re[t * N_BINS_24 + b] = mag * (re_d / nrm);
                    stft_im[t * N_BINS_24 + b] = if b == 0 || b == N_BINS_24 - 1 { 0.0 } else { mag * (im_d / nrm) };
                }
            } else {
                for b in 0..N_BINS_24 {
                    let mut mag = (exp(raw[b].clamp(-14.0, 4.60517) as f64) as f32).min(100.0);
                    let mut p = raw[N_BINS_24 + b] as f64;
                    if let Some(ep) = emo_post {
                        mag *= ep.eq_gain[b] * fg;
                        if ep.breath_mix > 0.0 && b >= 76 && b < N_BINS_24 - 1 {
                            if let Some(ref mut rng) = rng_br {
                                let w_hi = ((b - 76) as f64 / 80.0).min(1.0);
                                let jitter = (rng.next() * 2.0 - 1.0) * PI * (ep.breath_mix as f64) * w_hi;
                                p += jitter;
                            }
                        }
                    }
                    stft_re[t * N_BINS_24 + b] = mag * (cos(p) as f32);
                    stft_im[t * N_BINS_24 + b] = if b == 0 || b == N_BINS_24 - 1 { 0.0 } else { mag * (sin(p) as f32) };
                }
            }
        }
        istft_24k_ola(&stft_re, &stft_im, t_len, out_len)
    }
}

/// Immutable, shareable `CHCV0008` whole-phrase non-causal acoustic cavity weights.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Chcv8Weights {
    pub flags: u16,
    pub n_lo: usize,
    pub n_hi: usize,
    pub n_steps_default: usize,
    pub temp_default: f32,
    pub cfg_default: f32,
    pub dct_bf: f32,
    pub dct_bh: f32,
    pub dt_sharp: f32,
    pub env_c0: usize,
    pub env_c1: usize,
    kaiser_lp: Vec<f32>,
    mel_fb: Vec<f32>,
    mel_ranges: Vec<(usize, usize)>,
    mel_hz_lo: Vec<f32>,
    df_hz_lo: Vec<f32>,
    l_env: Vec<f32>, // [100 * 100]
    m_dct: Vec<f32>, // [100 * 100]
    has_rfm: bool,
    has_nsf: bool,
    fstem: S1FstemW,
    s1: Option<WarmS1MaxW>,
    rfm: Option<RfmV3MaxW>,
    s2: Option<SymVocosW>,
    emo_film: Option<EmoFilmW>,
}

impl Chcv8Weights {
    /// Parse `CHCV0008` payload AFTER the 8-byte magic and embedded `CHCV0004` blob.
    pub(crate) fn parse_after_v4(r: &mut Reader<'_>) -> Result<Self, String> {
        Self::parse_after_v4_inner(r, false)
    }

    /// Parse only the ~207 KB DSP tables and 1 KB spectral stem (`S1FstemW`), skipping the
    /// ~165 MB CPU neural matrices when WebGPU executes `S1 + RFM + SymVocosW`.
    pub(crate) fn parse_dsp_only_after_v4(r: &mut Reader<'_>) -> Result<Self, String> {
        Self::parse_after_v4_inner(r, true)
    }

    fn parse_after_v4_inner(r: &mut Reader<'_>, dsp_only: bool) -> Result<Self, String> {
        let flags = r.u16()?;
        let n_lo = r.u16()? as usize;
        let n_hi = r.u16()? as usize;
        let n_steps_default = r.u16()? as usize;
        let temp_default = r.f32()?;
        let cfg_default = r.f32()?;
        let dct_bf = r.f32()?;
        let dct_bh = r.f32()?;
        let dt_sharp = r.f32()?;
        let env_c0 = r.u16()? as usize;
        let env_c1 = r.u16()? as usize;
        if n_lo + n_hi != N_MELS || n_lo < 4 {
            return Err(format!("CHCV0008 bad band split n_lo={n_lo}, n_hi={n_hi}"));
        }
        let kt = r.u16()? as usize;
        if kt != KAISER_TAPS {
            return Err(format!("CHCV0008 expected kaiser taps={KAISER_TAPS}, got {kt}"));
        }
        let kaiser_lp = r.f32_vec(KAISER_TAPS)?;
        let nm = r.u16()? as usize;
        let nb = r.u16()? as usize;
        if nm != N_MELS || nb != N_BINS_24 {
            return Err(format!("CHCV0008 bad mel_fb ({nm}, {nb})"));
        }
        let mel_fb = r.f32_vec(N_MELS * N_BINS_24)?;
        let mut mel_ranges = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let row = &mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut lo = N_BINS_24;
            let mut hi = 0usize;
            for (b, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    if lo == N_BINS_24 { lo = b; }
                    hi = b + 1;
                }
            }
            mel_ranges.push((lo.min(hi), hi));
        }
        let mel_hz_lo = r.f32_vec(n_lo)?;
        let df_hz_lo = r.f32_vec(n_lo)?;
        let l_env = make_env_filter_mat(env_c0, env_c1, N_MELS);
        let m_dct = make_rust_dct_mat(dct_bf, dct_bh, N_MELS);
        let has_rfm = (flags & FLAG_HAS_RFM) != 0;
        let has_nsf = (flags & FLAG_HAS_NSF_S2) != 0;
        let s1_hdr = parse_s1_header_and_fstem(r)?;
        let (s1, rfm, s2, emo_film) = if dsp_only {
            (None, None, None, None)
        } else {
            let s1 = WarmS1MaxW::parse_after_fstem(r, &s1_hdr, (flags & FLAG_SKIP_NC_S1) != 0)?;
            let rfm = if has_rfm {
                Some(RfmV3MaxW::parse(r, n_lo, n_hi)?)
            } else {
                None
            };
            let s2 = SymVocosW::parse(r, has_nsf)?;
            let has_ef = (flags & FLAG_HAS_EMO_FILM) != 0
                || (r.pos + 8 <= r.buf.len() && &r.buf[r.pos..r.pos + 8] == EMOF_MAGIC);
            let emo_film = if has_ef { Some(EmoFilmW::parse(r)?) } else { None };
            (Some(s1), rfm, Some(s2), emo_film)
        };
        let _ = flags & FLAG_HAS_CFG_NULL;
        Ok(Self {
            flags, n_lo, n_hi, n_steps_default, temp_default, cfg_default,
            dct_bf, dct_bh, dt_sharp, env_c0, env_c1,
            kaiser_lp, mel_fb, mel_ranges, mel_hz_lo, df_hz_lo, l_env, m_dct,
            has_rfm, has_nsf, fstem: s1_hdr.fstem, s1, rfm, s2, emo_film,
        })
    }

    pub fn has_cpu_weights(&self) -> bool { self.s1.is_some() && self.s2.is_some() }
    #[allow(dead_code)]
    pub fn has_rfm(&self) -> bool { self.has_rfm }
    #[allow(dead_code)]
    pub fn has_nsf(&self) -> bool { self.has_nsf }
    pub fn has_ja_phon_spans(&self) -> bool { (self.flags & FLAG_JA_PHON_SPANS) != 0 }

    /// Full non-causal 48 kHz phrase synthesis (`sample-0` aligned, zero 384 ms lead-in!).
    pub fn process_phrase_48k(
        &self,
        x48: &[f32],
        t0_sec: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        emo_intensity: f32,
        text_spans: &[[f64; 17]],
        seed: u32,
    ) -> Vec<f32> {
        self.process_phrase_48k_lang(x48, t0_sec, voice_cond, emo_id, emo_intensity, text_spans, seed, 0, None)
    }

    /// Full non-causal 48 kHz phrase synthesis with optional per-language `CHCL0003` CJK LoRA
    /// (`cavity_lang`: `0` = English bit-identical, `1` = Mandarin, `2` = Japanese).
    #[allow(clippy::too_many_arguments)]
    pub fn process_phrase_48k_lang(
        &self,
        x48: &[f32],
        t0_sec: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        emo_intensity: f32,
        text_spans: &[[f64; 17]],
        seed: u32,
        cavity_lang: u8,
        cjk_lora: Option<&ChclWeights>,
    ) -> Vec<f32> {
        if x48.is_empty() {
            return Vec::new();
        }
        let (Some(s1), Some(s2)) = (&self.s1, &self.s2) else {
            return x48.to_vec();
        };
        // Exact match with cavity_v5.rs: voice_cond[0] > 0.0 encodes female / >=155 Hz!
        let fem = voice_cond[0] > 0.0;
        let cjk_ctx = if cavity_lang > 0 {
            match cjk_lora.and_then(|c| c.lang_bank(cavity_lang, fem).map(|(l, b)| (c, l, b))) {
                Some(ctx) => Some(ctx),
                None => return x48.to_vec(),
            }
        } else {
            None
        };
        let soft_air = (self.flags & FLAG_SOFT_AIR) != 0;
        let (in_gain, air_gain) = if fem {
            (V6_IN_GAIN_FEMALE, V6_AIR_GAIN_FEMALE)
        } else {
            (V6_IN_GAIN_MALE, if soft_air { 0.08 } else { V6_AIR_GAIN_MALE })
        };
        let emo_on = cjk_ctx.is_none() && emo_active(emo_id, emo_intensity);
        // Keep x_hi on nominal `in_gain` so Sad low RMS never amplifies 12-24 kHz noise floor.
        let (x24, x_hi) = kaiser_split_48(x48, in_gain as f32, &self.kaiser_lp);
        let (mel_raw, t_len) = mel_24k_vocos(&x24, &self.mel_fb, &self.mel_ranges);
        if t_len == 0 {
            return x48.to_vec();
        }
        let vc_s1 = if cjk_ctx.is_some() { *voice_cond } else { emo_s1_voice_cond(voice_cond, emo_id, emo_intensity) };
        let spans_eff: &[[f64; 17]] = if cjk_ctx.is_some() { &[] } else { text_spans };
        let cond_tc = pack_cond_frames(t_len, t0_sec, &vc_s1, spans_eff, self.fstem.n_cond);
        let k_film = emo_intensity.clamp(0.0, 1.5);
        let emo_film_ctx = if emo_on {
            self.emo_film
                .as_ref()
                .and_then(|ef| ef.bank_for(emo_id, fem).map(|b| (ef, b, k_film)))
        } else {
            None
        };
        let cjk_s1 = cjk_ctx.and_then(|(c, l, b)| c.s1.as_ref().map(|s| (s, l, b)));
        let cjk_rfm = cjk_ctx.and_then(|(c, l, b)| c.rfm.as_ref().map(|r| (r, l, b)));
        let cjk_s2 = cjk_ctx.and_then(|(c, l, b)| c.s2.as_ref().map(|s| (s, l, b)));

        let m_s1 = s1.forward(&self.fstem, &mel_raw, &cond_tc, t_len, emo_film_ctx, cjk_s1);
        let dt_sharp_eff = if let Some((c, _, _)) = cjk_ctx {
            c.dt_sharp
        } else {
            emo_dt_sharp(self.dt_sharp, emo_id, emo_intensity)
        };
        let m_s1_sh = apply_dct_sharp(&m_s1, t_len, &self.m_dct, dt_sharp_eff);

        let use_x24_f0 = (self.flags & FLAG_USE_X24_F0) != 0;
        let smooth_f0 = (self.flags & FLAG_SMOOTH_F0) != 0;
        let (m_final, f0_vo_opt, emo_post) = if let Some(ref rfm) = self.rfm {
            let (mut f0_vy, vo_vy, emo_post) = if cjk_ctx.is_some() || use_x24_f0 {
                // CJK / use_x24_f0 extracts pitch directly from x24 (skips draft Vocos!)
                let (f0_x, vo_x) = viterbi_yin_24k(&x24, t_len);
                (f0_x, vo_x, None)
            } else {
                let y_draft = s2.decode(&m_s1_sh, t_len, x24.len(), None, None, None);
                let (f0_d, vo_d) = viterbi_yin_24k(&y_draft, t_len);
                let (f0_vy, vo_vy) = if emo_on {
                    fuse_emo_f0(&x24, &f0_d, &vo_d, voice_cond, emo_id, emo_intensity)
                } else {
                    (f0_d, vo_d)
                };
                // When learned EMOF0001 FiLM is present, S1 already carries Happy/Sad/Surprise timbre
                // in-distribution; keep only the zero-cost (0.004 qMOS) static vocal-effort EQ on Angry.
                let emo_post = if emo_film_ctx.is_some() {
                    if emo_id == 2 {
                        build_emo_stft_post(emo_id, emo_intensity, &x24, &y_draft, t_len, seed)
                    } else {
                        None
                    }
                } else {
                    build_emo_stft_post(emo_id, emo_intensity, &x24, &y_draft, t_len, seed)
                };
                (f0_vy, vo_vy, emo_post)
            };
            if smooth_f0 {
                smooth_f0_voiced_in_place(&mut f0_vy, &vo_vy);
            }
            let (f0_vec, harm3) = build_multiscale_harm_guide(&f0_vy, &vo_vy, &self.mel_hz_lo, &self.df_hz_lo);
            let env = mat_apply_frames(&self.l_env, &m_s1, t_len, true);
            let mut hi_in = vec![0.0f32; t_len * self.n_hi];
            for t in 0..t_len {
                hi_in[t * self.n_hi..(t + 1) * self.n_hi].copy_from_slice(&m_s1[t * N_MELS + self.n_lo..(t + 1) * N_MELS]);
            }
            let (n_steps, temp, cfg) = if let Some((c, _, _)) = cjk_ctx {
                (c.rfm_steps, c.rfm_temp, c.rfm_cfg)
            } else {
                (self.n_steps_default, self.temp_default, self.cfg_default)
            };
            let mut lo = rfm.sample_low(
                &env, &hi_in, &f0_vec, &harm3, t_len,
                n_steps, temp, cfg, seed, emo_film_ctx, cjk_rfm,
            );
            // Apply matching causal temporal transient sharpening to RFM lowband [0..n_lo]
            if dt_sharp_eff > 0.0 && t_len > 1 {
                let mut prev = lo[0..self.n_lo].to_vec();
                for t in 1..t_len {
                    let row = &mut lo[t * self.n_lo..(t + 1) * self.n_lo];
                    for f in 0..self.n_lo {
                        let cur = row[f];
                        row[f] = (cur + dt_sharp_eff * (cur - prev[f])).clamp(MEL_MIN, 5.0);
                        prev[f] = cur;
                    }
                }
            }
            if (self.flags & FLAG_RFM_TRANSIENT_PRESERVE) != 0 {
                let tp = compute_rfm_transient_blend(
                    &cond_tc,
                    self.fstem.n_cond,
                    &mel_raw,
                    &vo_vy,
                    t_len,
                    (self.flags & FLAG_JA_PHON_SPANS) != 0,
                );
                for t in 0..t_len {
                    let w_lo = tp[2 * t];
                    let w_hi = tp[2 * t + 1];
                    let lo_row = &mut lo[t * self.n_lo..(t + 1) * self.n_lo];
                    let s1_row = &m_s1_sh[t * N_MELS..(t + 1) * N_MELS];
                    for f in 0..self.n_lo {
                        let rf = (((f as f32) - 16.0) / 12.0).clamp(0.0, 1.0);
                        let a = ((1.0 - rf) * w_lo + rf * w_hi).clamp(0.0, 1.0);
                        lo_row[f] += a * (s1_row[f] - lo_row[f]);
                    }
                }
            }
            let mut merged = m_s1_sh.clone();
            for t in 0..t_len {
                for f in 0..self.n_lo {
                    merged[t * N_MELS + f] = lo[t * self.n_lo + f];
                }
                // 4-bin linear crossfade seam (0.75 -> 0.25) matching step4_eval_rfm_v3_max.py
                for k in 0..4 {
                    let f = self.n_lo - 4 + k;
                    let alpha = 0.75 - 0.5 * (k as f32) / 3.0;
                    merged[t * N_MELS + f] = alpha * lo[t * self.n_lo + f] + (1.0 - alpha) * m_s1_sh[t * N_MELS + f];
                }
            }
            if (self.flags & FLAG_NO_DEFOG) == 0 && cjk_ctx.map_or(true, |(c, _, _)| c.apply_defog()) {
                apply_mel_defog(&mut merged, t_len);
            }
            (merged, Some((f0_vy, vo_vy)), emo_post)
        } else if s2.nsf.is_some() {
            let y_draft = s2.decode(&m_s1_sh, t_len, x24.len(), None, None, cjk_s2);
            let (f0_d, vo_d) = viterbi_yin_24k(&y_draft, t_len);
            let (f0_vy, vo_vy) = if emo_on {
                fuse_emo_f0(&x24, &f0_d, &vo_d, voice_cond, emo_id, emo_intensity)
            } else {
                (f0_d, vo_d)
            };
            let emo_post = build_emo_stft_post(emo_id, emo_intensity, &x24, &y_draft, t_len, seed);
            (m_s1_sh, Some((f0_vy, vo_vy)), emo_post)
        } else {
            let emo_post = if emo_on {
                let y_draft = s2.decode(&m_s1_sh, t_len, x24.len(), None, None, cjk_s2);
                build_emo_stft_post(emo_id, emo_intensity, &x24, &y_draft, t_len, seed)
            } else {
                None
            };
            (m_s1_sh, None, emo_post)
        };

        let y24 = if s2.nsf.is_some() {
            if let Some((ref f0_vy, ref vo_vy)) = f0_vo_opt {
                s2.decode(&m_final, t_len, x24.len(), Some((f0_vy, vo_vy, seed)), emo_post.as_ref(), cjk_s2)
            } else {
                s2.decode(&m_final, t_len, x24.len(), None, emo_post.as_ref(), cjk_s2)
            }
        } else {
            s2.decode(&m_final, t_len, x24.len(), None, emo_post.as_ref(), cjk_s2)
        };

        let air_gain_eff = if emo_on {
            air_gain * pow(V8_EMO_AIR_MUL[(emo_id as usize).min(4)], (emo_intensity as f64).clamp(0.0, 1.5))
        } else {
            air_gain
        };
        let mut y48 = kaiser_merge_48(&y24, &x_hi, air_gain_eff as f32, &self.kaiser_lp);
        let emo_gain = if emo_on {
            pow(V8_EMO_OUT_GAIN[(emo_id as usize).min(4)], (emo_intensity as f64).clamp(0.0, 1.5))
        } else {
            1.0
        };
        let scale = (emo_gain / in_gain) as f32;
        if emo_on {
            for v in y48.iter_mut() { *v = soft_limit_emo(*v * scale); }
        } else {
            for v in y48.iter_mut() { *v *= scale; }
        }
        y48.truncate(x48.len());
        y48
    }

    /// Stage 1 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline:
    /// runs exact Kaiser split, 100-bin Mel extraction, `S1-V9` forward (unless `skip_s1`),
    /// DCT sharpening, `L_env` envelope, and deterministic `Rng::new(seed)` Box-Muller noise `r0`.
    /// Returns `None` when `x48` is empty, `t_len == 0`, NSF is active, or `!skip_s1` on `dsp_only` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_stage1_prep(
        &self,
        x48: &[f32],
        t0_sec: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        emo_intensity: f32,
        text_spans: &[[f64; 17]],
        seed: u32,
        skip_s1: bool,
        cavity_lang: u8,
        cjk_lora: Option<&ChclWeights>,
    ) -> Option<Chcv8GpuSession> {
        if x48.is_empty() || self.has_nsf {
            return None;
        }
        let fem = voice_cond[0] > 0.0;
        let cjk_ctx = if cavity_lang > 0 {
            if let Some(c) = cjk_lora {
                Some((c, c.lang_bank(cavity_lang, fem)?))
            } else if skip_s1 {
                // WebGPU holds folded CJK weights directly when WASM runs in dsp_only mode!
                None
            } else {
                return None;
            }
        } else {
            None
        };
        let is_cjk = cavity_lang > 0;
        let soft_air = (self.flags & FLAG_SOFT_AIR) != 0;
        let (in_gain, air_gain) = if fem {
            (V6_IN_GAIN_FEMALE, V6_AIR_GAIN_FEMALE)
        } else {
            (V6_IN_GAIN_MALE, if soft_air { 0.08 } else { V6_AIR_GAIN_MALE })
        };
        let emo_on = !is_cjk && emo_active(emo_id, emo_intensity);
        let (x24, x_hi) = kaiser_split_48(x48, in_gain as f32, &self.kaiser_lp);
        let (mel_raw, t_len) = mel_24k_vocos(&x24, &self.mel_fb, &self.mel_ranges);
        if t_len == 0 {
            return None;
        }
        let vc_s1 = if is_cjk { *voice_cond } else { emo_s1_voice_cond(voice_cond, emo_id, emo_intensity) };
        let spans_eff: &[[f64; 17]] = if is_cjk { &[] } else { text_spans };
        let cond_tc = pack_cond_frames(t_len, t0_sec, &vc_s1, spans_eff, self.fstem.n_cond);
        let k_film = emo_intensity.clamp(0.0, 1.5);
        let emo_film_ctx = if emo_on {
            self.emo_film
                .as_ref()
                .and_then(|ef| ef.bank_for(emo_id, fem).map(|b| (ef, b, k_film)))
        } else {
            None
        };
        let has_rfm = self.has_rfm;
        let r0_temp = cjk_ctx.map_or(self.temp_default, |(c, _)| c.rfm_temp);
        let r0 = if has_rfm {
            let mut rng = Rng::new(seed);
            let n_el = t_len * self.n_lo;
            let mut r = vec![0.0f32; n_el];
            let mut i = 0usize;
            while i < n_el {
                let u1 = rng.next().max(1e-12);
                let u2 = rng.next();
                let mag = sqrt(-2.0 * ln(u1));
                let ang = TAU * u2;
                r[i] = (mag * cos(ang)) as f32 * r0_temp;
                if i + 1 < n_el {
                    r[i + 1] = (mag * sin(ang)) as f32 * r0_temp;
                }
                i += 2;
            }
            r
        } else {
            Vec::new()
        };

        let dt_sharp_eff = if let Some((c, _)) = cjk_ctx {
            c.dt_sharp
        } else {
            emo_dt_sharp(self.dt_sharp, emo_id, emo_intensity)
        };
        let (u_padded, m_s1_sh, env_mel, hi_in) = if skip_s1 {
            let u_pad = self.fstem.build_u_padded(&mel_raw, &cond_tc, t_len);
            (u_pad, Vec::new(), Vec::new(), Vec::new())
        } else {
            let s1 = self.s1.as_ref()?;
            let cjk_s1 = cjk_ctx.and_then(|(c, (l, b))| c.s1.as_ref().map(|s| (s, l, b)));
            let m_s1 = s1.forward(&self.fstem, &mel_raw, &cond_tc, t_len, emo_film_ctx, cjk_s1);
            let m_s1_sh = apply_dct_sharp(&m_s1, t_len, &self.m_dct, dt_sharp_eff);
            let (env, hi) = if has_rfm {
                let env = mat_apply_frames(&self.l_env, &m_s1, t_len, true);
                let mut hi = vec![0.0f32; t_len * self.n_hi];
                for t in 0..t_len {
                    hi[t * self.n_hi..(t + 1) * self.n_hi]
                        .copy_from_slice(&m_s1[t * N_MELS + self.n_lo..(t + 1) * N_MELS]);
                }
                (env, hi)
            } else {
                (Vec::new(), Vec::new())
            };
            (Vec::new(), m_s1_sh, env, hi)
        };
        // For CJK or `FLAG_USE_X24_F0` (bit 5), precompute exact x24 pitch guide right in Stage 1 so WebGPU skips draft Vocos!
        let use_x24_f0 = (self.flags & FLAG_USE_X24_F0) != 0;
        let smooth_f0 = (self.flags & FLAG_SMOOTH_F0) != 0;
        let (cond_in, f0_vec, harm3) = if (is_cjk || use_x24_f0) && has_rfm {
            let (mut f0_vy, vo_vy) = viterbi_yin_24k(&x24, t_len);
            if smooth_f0 {
                smooth_f0_voiced_in_place(&mut f0_vy, &vo_vy);
            }
            let (f0_v, h3) = build_multiscale_harm_guide(&f0_vy, &vo_vy, &self.mel_hz_lo, &self.df_hz_lo);
            let cin = if !skip_s1 {
                let n_lo = self.n_lo;
                let n_hi = self.n_hi;
                let c_in = N_MELS + n_hi + 4 + 3 * n_lo;
                let mut buf = vec![0.0f32; t_len * c_in];
                for t in 0..t_len {
                    let d = &mut buf[t * c_in..(t + 1) * c_in];
                    for m in 0..N_MELS { d[m] = norm_mel_val(env_mel[t * N_MELS + m]); }
                    let o1 = N_MELS;
                    for h in 0..n_hi { d[o1 + h] = norm_mel_val(hi_in[t * n_hi + h]); }
                    let o2 = o1 + n_hi;
                    d[o2..o2 + 4].copy_from_slice(&f0_v[t * 4..(t + 1) * 4]);
                    let o3 = o2 + 4;
                    d[o3..o3 + 3 * n_lo].copy_from_slice(&h3[t * 3 * n_lo..(t + 1) * 3 * n_lo]);
                }
                buf
            } else {
                Vec::new()
            };
            (cin, f0_v, h3)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let air_gain_eff = if emo_on {
            air_gain * pow(V8_EMO_AIR_MUL[(emo_id as usize).min(4)], (emo_intensity as f64).clamp(0.0, 1.5))
        } else {
            air_gain
        };
        let emo_gain = if emo_on {
            pow(V8_EMO_OUT_GAIN[(emo_id as usize).min(4)], (emo_intensity as f64).clamp(0.0, 1.5))
        } else {
            1.0
        };
        Some(Chcv8GpuSession {
            orig_len: x48.len(),
            x24_len: x24.len(),
            t_len,
            has_rfm,
            skip_s1,
            emo_id: if emo_on { emo_id } else { 0 },
            emo_intensity: if emo_on { emo_intensity } else { 0.0 },
            voice_cond: *voice_cond,
            seed,
            air_gain: air_gain_eff as f32,
            scale: (emo_gain / in_gain) as f32,
            x24_raw: if emo_on { x24 } else { Vec::new() },
            x_hi,
            mel_raw,
            u_padded,
            m_s1_sh,
            env_mel,
            hi_in,
            r0,
            cond_in,
            f0_vec,
            harm3,
            emo_post: None,
        })
    }

    /// Stage 2: consume WebGPU draft Vocos head `[t_len, 1026]`, run exact Rust `istft_24k_ola`,
    /// `viterbi_yin_24k`, `build_multiscale_harm_guide`, and pack `cond_in` (when `!skip_s1`) or
    /// `f0_vec` + `harm3` (when `skip_s1`, so WebGPU packs `cond_in` from GPU-resident `env_mel` + `m_s1`).
    pub fn gpu_stage2_from_draft_head(
        &self,
        sess: &mut Chcv8GpuSession,
        draft_raw_head: &[f32],
    ) -> Result<(), String> {
        let need = sess.t_len * 2 * N_BINS_24;
        if draft_raw_head.len() != need {
            return Err(format!("CHCV0008 draft_raw_head len {} != expected {need}", draft_raw_head.len()));
        }
        let y_draft = raw_head_to_pcm24(draft_raw_head, sess.t_len, sess.x24_len, None);
        let (f0_d, vo_d) = viterbi_yin_24k(&y_draft, sess.t_len);
        let emo_on = emo_active(sess.emo_id, sess.emo_intensity);
        let (mut f0_vy, vo_vy) = if emo_on {
            fuse_emo_f0(&sess.x24_raw, &f0_d, &vo_d, &sess.voice_cond, sess.emo_id, sess.emo_intensity)
        } else {
            (f0_d, vo_d)
        };
        if (self.flags & FLAG_SMOOTH_F0) != 0 {
            smooth_f0_voiced_in_place(&mut f0_vy, &vo_vy);
        }
        sess.emo_post = if emo_on && ((self.flags & FLAG_HAS_EMO_FILM) == 0 || sess.emo_id == 2) {
            build_emo_stft_post(sess.emo_id, sess.emo_intensity, &sess.x24_raw, &y_draft, sess.t_len, sess.seed)
        } else {
            None
        };
        let (f0_vec, harm3) = build_multiscale_harm_guide(&f0_vy, &vo_vy, &self.mel_hz_lo, &self.df_hz_lo);
        if !sess.skip_s1 {
            let t_len = sess.t_len;
            let n_lo = self.n_lo;
            let n_hi = self.n_hi;
            let c_in = N_MELS + n_hi + 4 + 3 * n_lo;
            let mut cond_in = vec![0.0f32; t_len * c_in];
            for t in 0..t_len {
                let d = &mut cond_in[t * c_in..(t + 1) * c_in];
                for m in 0..N_MELS {
                    d[m] = norm_mel_val(sess.env_mel[t * N_MELS + m]);
                }
                let o1 = N_MELS;
                for h in 0..n_hi {
                    d[o1 + h] = norm_mel_val(sess.hi_in[t * n_hi + h]);
                }
                let o2 = o1 + n_hi;
                d[o2..o2 + 4].copy_from_slice(&f0_vec[t * 4..(t + 1) * 4]);
                let o3 = o2 + 4;
                d[o3..o3 + 3 * n_lo].copy_from_slice(&harm3[t * 3 * n_lo..(t + 1) * 3 * n_lo]);
            }
            sess.cond_in = cond_in;
        }
        sess.f0_vec = f0_vec;
        sess.harm3 = harm3;
        Ok(())
    }

    /// Stage 3: consume WebGPU final Vocos head `[t_len, 1026]`, run exact Rust `istft_24k_ola`,
    /// 49-tap Kaiser 24->48 kHz merge with calibrated air, and emotion/loudness scaling.
    pub fn gpu_stage3_finish(
        &self,
        sess: &Chcv8GpuSession,
        final_raw_head: &[f32],
    ) -> Result<Vec<f32>, String> {
        let need = sess.t_len * 2 * N_BINS_24;
        if final_raw_head.len() != need {
            return Err(format!("CHCV0008 final_raw_head len {} != expected {need}", final_raw_head.len()));
        }
        let y24 = raw_head_to_pcm24(final_raw_head, sess.t_len, sess.x24_len, sess.emo_post.as_ref());
        let mut y48 = kaiser_merge_48(&y24, &sess.x_hi, sess.air_gain, &self.kaiser_lp);
        if emo_active(sess.emo_id, sess.emo_intensity) {
            for v in y48.iter_mut() {
                *v = soft_limit_emo(*v * sess.scale);
            }
        } else {
            for v in y48.iter_mut() {
                *v *= sess.scale;
            }
        }
        y48.truncate(sess.orig_len);
        Ok(y48)
    }
}

/// Session state bridging WASM exact DSP/S1 and WebGPU RFM + Vocos compute shaders.
#[derive(Clone, Debug)]
pub struct Chcv8GpuSession {
    orig_len: usize,
    x24_len: usize,
    t_len: usize,
    has_rfm: bool,
    skip_s1: bool,
    emo_id: u8,
    emo_intensity: f32,
    voice_cond: [f32; 6],
    seed: u32,
    air_gain: f32,
    scale: f32,
    x24_raw: Vec<f32>,
    x_hi: Vec<f32>,
    mel_raw: Vec<f32>,
    u_padded: Vec<f32>,
    m_s1_sh: Vec<f32>,
    env_mel: Vec<f32>,
    hi_in: Vec<f32>,
    r0: Vec<f32>,
    cond_in: Vec<f32>,
    f0_vec: Vec<f32>,
    harm3: Vec<f32>,
    emo_post: Option<EmoPostStft>,
}

impl Chcv8GpuSession {
    pub fn t_len(&self) -> usize { self.t_len }
    pub fn has_rfm(&self) -> bool { self.has_rfm }
    pub fn m_s1_sh(&self) -> &[f32] { &self.m_s1_sh }
    pub fn env_mel(&self) -> &[f32] { &self.env_mel }
    pub fn r0(&self) -> &[f32] { &self.r0 }
    pub fn cond_in(&self) -> &[f32] { &self.cond_in }
    pub fn harm3(&self) -> &[f32] { &self.harm3 }
    pub fn u_padded(&self) -> &[f32] { &self.u_padded }
    pub fn mel_raw(&self) -> &[f32] { &self.mel_raw }
    pub fn f0_vec(&self) -> &[f32] { &self.f0_vec }
}

fn raw_head_to_pcm24(
    raw_head: &[f32],
    t_len: usize,
    out_len: usize,
    emo_post: Option<&EmoPostStft>,
) -> Vec<f32> {
    let stride = 2 * N_BINS_24;
    let mut stft_re = vec![0.0f32; t_len * N_BINS_24];
    let mut stft_im = vec![0.0f32; t_len * N_BINS_24];
    let mut rng_br = emo_post.map(|ep| Rng::new(ep.seed ^ 0x5AD1_B4E7));
    for t in 0..t_len {
        let raw = &raw_head[t * stride..(t + 1) * stride];
        let fg = emo_post.map_or(1.0f32, |ep| ep.frame_gain[t]);
        for b in 0..N_BINS_24 {
            let mut mag = (exp(raw[b].clamp(-14.0, 4.60517) as f64) as f32).min(100.0);
            let mut p = raw[N_BINS_24 + b] as f64;
            if let Some(ep) = emo_post {
                mag *= ep.eq_gain[b] * fg;
                if ep.breath_mix > 0.0 && b >= 76 && b < N_BINS_24 - 1 {
                    if let Some(ref mut rng) = rng_br {
                        let w_hi = ((b - 76) as f64 / 80.0).min(1.0);
                        let jitter = (rng.next() * 2.0 - 1.0) * PI * (ep.breath_mix as f64) * w_hi;
                        p += jitter;
                    }
                }
            }
            stft_re[t * N_BINS_24 + b] = mag * (cos(p) as f32);
            stft_im[t * N_BINS_24 + b] = if b == 0 || b == N_BINS_24 - 1 { 0.0 } else { mag * (sin(p) as f32) };
        }
    }
    istft_24k_ola(&stft_re, &stft_im, t_len, out_len)
}

/// Pure-math DCT-II orthonormal basis `[n, n]`.
pub(crate) fn make_dct_basis(n: usize) -> Vec<f32> {
    let mut d = vec![0.0f32; n * n];
    let s0 = sqrt(1.0 / (n as f64));
    let s1 = sqrt(2.0 / (n as f64));
    for k in 0..n {
        let sc = if k == 0 { s0 } else { s1 };
        for j in 0..n {
            d[k * n + j] = (sc * cos(PI * (k as f64) * ((j as f64) + 0.5) / (n as f64))) as f32;
        }
    }
    d
}

pub(crate) fn make_env_filter_mat(k_flat: usize, k_zero: usize, n: usize) -> Vec<f32> {
    let d = make_dct_basis(n);
    let mut g = vec![0.0f32; n];
    for k in 0..k_flat.min(n) { g[k] = 1.0; }
    if k_zero > k_flat {
        let span = (k_zero - k_flat) as f64;
        for k in k_flat..k_zero.min(n) {
            let t = (k - k_flat) as f64 + 0.5;
            g[k] = (0.5 * (1.0 + cos(PI * t / span))) as f32;
        }
    }
    // (D^T * g) @ D
    let mut out = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f32;
            for k in 0..n {
                acc += d[k * n + i] * g[k] * d[k * n + j];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

pub(crate) fn make_rust_dct_mat(bf: f32, bh: f32, n: usize) -> Vec<f32> {
    let d = make_dct_basis(n);
    let mut g = vec![1.0f32; n];
    for k in 14..28.min(n) { g[k] = bf; }
    for k in 28..n { g[k] = bh; }
    let mut out = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f32;
            for k in 0..n {
                acc += d[k * n + i] * g[k] * d[k * n + j];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn mat_apply_frames(mat: &[f32], mel_tm: &[f32], t_len: usize, clamp_mel: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * N_MELS];
    for t in 0..t_len {
        let x = &mel_tm[t * N_MELS..(t + 1) * N_MELS];
        let y = &mut out[t * N_MELS..(t + 1) * N_MELS];
        for i in 0..N_MELS {
            let row = &mat[i * N_MELS..(i + 1) * N_MELS];
            let mut s = 0.0f32;
            for j in 0..N_MELS { s += row[j] * x[j]; }
            y[i] = if clamp_mel { s.clamp(MEL_MIN, 5.0) } else { s };
        }
    }
    out
}

fn apply_dct_sharp(mel_tm: &[f32], t_len: usize, m_dct: &[f32], dt_sharp: f32) -> Vec<f32> {
    let mut y = mat_apply_frames(m_dct, mel_tm, t_len, false);
    if dt_sharp > 0.0 {
        let prev_all = y.clone();
        for t in 0..t_len {
            let pt = t.saturating_sub(1);
            for m in 0..N_MELS {
                let v = y[t * N_MELS + m];
                y[t * N_MELS + m] = (v + dt_sharp * (v - prev_all[pt * N_MELS + m])).clamp(MEL_MIN, 5.0);
            }
        }
    } else {
        for v in y.iter_mut() { *v = v.clamp(MEL_MIN, 5.0); }
    }
    y
}

fn pack_cond_frames(t_len: usize, t0_sec: f64, voice_cond: &[f32; 6], text_spans: &[[f64; 17]], n_cond: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * n_cond];
    let mut cur = 0usize;
    for t in 0..t_len {
        let t_frame = t0_sec + ((t * HOP_24) as f64) / SR_24;
        let d = &mut out[t * n_cond..(t + 1) * n_cond];
        d[0..6].copy_from_slice(voice_cond);
        d[6] = 1.0; // neutral trained emotion slot
        while cur < text_spans.len() && text_spans[cur][1] <= t_frame {
            cur += 1;
        }
        if cur < text_spans.len() {
            let sp = text_spans[cur];
            if t_frame >= sp[0] && t_frame <= sp[1] {
                for i in 0..15 { d[11 + i] = sp[2 + i] as f32; }
                let prog = ((t_frame - sp[0]) / (sp[1] - sp[0]).max(0.01)) as f32;
                d[26] = prog.clamp(0.0, 1.0);
            }
        }
    }
    out
}

fn periodic_hann(win: usize) -> Vec<f64> {
    (0..win).map(|i| 0.5 - 0.5 * cos(TAU * (i as f64) / (win as f64))).collect()
}

/// Zero-phase 49-tap Kaiser 48 kHz -> (24 kHz lowband `x24`, 48 kHz complementary highband `x_hi`).
pub(crate) fn kaiser_split_48(x48: &[f32], in_gain: f32, lp: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = x48.len();
    let mut lp_full = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for (k, &h) in lp.iter().enumerate() {
            let idx = i as isize + k as isize - KAISER_HALF as isize;
            if idx >= 0 && (idx as usize) < n {
                acc += h * x48[idx as usize] * in_gain;
            }
        }
        lp_full[i] = acc;
    }
    let mut x_hi = vec![0.0f32; n];
    for i in 0..n { x_hi[i] = x48[i] * in_gain - lp_full[i]; }
    let x24: Vec<f32> = lp_full.iter().step_by(2).copied().collect();
    (x24, x_hi)
}

pub(crate) fn kaiser_merge_48(y24: &[f32], x_hi: &[f32], air_gain: f32, lp: &[f32]) -> Vec<f32> {
    let n = x_hi.len();
    let mut up = vec![0.0f32; n];
    for (i, &v) in y24.iter().enumerate() {
        let dst = i * 2;
        if dst < n { up[dst] = 2.0 * v; }
    }
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for (k, &h) in lp.iter().enumerate() {
            let idx = i as isize + k as isize - KAISER_HALF as isize;
            if idx >= 0 && (idx as usize) < n {
                acc += h * up[idx as usize];
            }
        }
        out[i] = acc + x_hi[i] * air_gain;
    }
    out
}

fn reflect_pad_24(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0.0f32; n + 2 * pad];
    for i in 0..pad {
        let si = (pad - i).min(n.saturating_sub(1));
        out[i] = x[si];
    }
    out[pad..pad + n].copy_from_slice(x);
    for i in 0..pad {
        let si = n.saturating_sub(2 + i);
        out[pad + n + i] = x[si];
    }
    out
}

fn mel_24k_vocos(x24: &[f32], mel_fb: &[f32], mel_ranges: &[(usize, usize)]) -> (Vec<f32>, usize) {
    let half = N_FFT_24 / 2;
    let xp = reflect_pad_24(x24, half);
    let t_len = x24.len() / HOP_24 + 1;
    let hann = periodic_hann(N_FFT_24);
    let fft = Fft::new(N_FFT_24);
    let mut re = vec![0.0f64; N_FFT_24];
    let mut im = vec![0.0f64; N_FFT_24];
    let mut mag = vec![0.0f32; N_BINS_24];
    let mut out = vec![0.0f32; t_len * N_MELS];
    for t in 0..t_len {
        let s0 = t * HOP_24;
        for i in 0..N_FFT_24 { re[i] = (xp[s0 + i] as f64) * hann[i]; }
        im.fill(0.0);
        fft.transform(&mut re, &mut im);
        for b in 0..N_BINS_24 { mag[b] = sqrt(re[b] * re[b] + im[b] * im[b]) as f32; }
        for m in 0..N_MELS {
            let (lo, hi) = mel_ranges[m];
            let row = &mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut acc = 0.0f32;
            for b in lo..hi { acc += row[b] * mag[b]; }
            out[t * N_MELS + m] = (ln((acc as f64).max(1e-7)) as f32).max(MEL_MIN);
        }
    }
    (out, t_len)
}

fn stft_24k_polar(x24: &[f32], t_len: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let half = N_FFT_24 / 2;
    let xp = reflect_pad_24(x24, half);
    let hann = periodic_hann(N_FFT_24);
    let fft = Fft::new(N_FFT_24);
    let mut re = vec![0.0f64; N_FFT_24];
    let mut im = vec![0.0f64; N_FFT_24];
    let mut mag = vec![0.0f32; t_len * N_BINS_24];
    let mut c = vec![0.0f32; t_len * N_BINS_24];
    let mut s = vec![0.0f32; t_len * N_BINS_24];
    for t in 0..t_len {
        let s0 = t * HOP_24;
        for i in 0..N_FFT_24 {
            let v = if s0 + i < xp.len() { xp[s0 + i] as f64 } else { 0.0 };
            re[i] = v * hann[i];
        }
        im.fill(0.0);
        fft.transform(&mut re, &mut im);
        for b in 0..N_BINS_24 {
            let m = sqrt(re[b] * re[b] + im[b] * im[b]).max(1e-5);
            mag[t * N_BINS_24 + b] = m as f32;
            c[t * N_BINS_24 + b] = (re[b] / m) as f32;
            s[t * N_BINS_24 + b] = (im[b] / m) as f32;
        }
    }
    (mag, c, s)
}

fn ifft(fft: &Fft, re: &mut [f64], im: &mut [f64]) {
    let inv_n = 1.0 / (re.len() as f64);
    for v in im.iter_mut() { *v = -*v; }
    fft.transform(re, im);
    for i in 0..re.len() {
        re[i] *= inv_n;
        im[i] *= -inv_n;
    }
}

fn istft_24k_ola(stft_re: &[f32], stft_im: &[f32], t_len: usize, out_len: usize) -> Vec<f32> {
    let half = N_FFT_24 / 2;
    let full = (t_len.saturating_sub(1)) * HOP_24 + N_FFT_24;
    let mut acc = vec![0.0f64; full];
    let mut wsum = vec![0.0f64; full];
    let hann = periodic_hann(N_FFT_24);
    let fft = Fft::new(N_FFT_24);
    let mut re = vec![0.0f64; N_FFT_24];
    let mut im = vec![0.0f64; N_FFT_24];
    for t in 0..t_len {
        for b in 0..N_BINS_24 {
            re[b] = stft_re[t * N_BINS_24 + b] as f64;
            im[b] = stft_im[t * N_BINS_24 + b] as f64;
        }
        for b in 1..N_BINS_24 - 1 {
            re[N_FFT_24 - b] = re[b];
            im[N_FFT_24 - b] = -im[b];
        }
        ifft(&fft, &mut re, &mut im);
        let s0 = t * HOP_24;
        for i in 0..N_FFT_24 {
            let w = hann[i];
            acc[s0 + i] += re[i] * w;
            wsum[s0 + i] += w * w;
        }
    }
    let mut out = vec![0.0f32; out_len];
    for i in 0..out_len {
        let j = i + half;
        if j < full && wsum[j] > 1e-8 {
            out[i] = (acc[j] / wsum[j]) as f32;
        }
    }
    out
}

/// Pure-Rust Viterbi-DP FFT-YIN pitch tracker (exact mirror of `step4_eval_max_2seed.py`:
/// `0.0%` octave errors across 84–241 Hz).
pub(crate) fn viterbi_yin_24k(w24: &[f32], n_frames: usize) -> (Vec<f32>, Vec<f32>) {
    if n_frames == 0 {
        return (Vec::new(), Vec::new());
    }
    const WIN: usize = 1024;
    const HALF: usize = WIN / 2;
    const FMIN: f64 = 55.0;
    const FMAX: f64 = 380.0;
    const K: usize = 6;
    const S: usize = K + 1;

    let tau_min = ((SR_24 / FMAX) as usize).max(2);
    let tau_max = ((SR_24 / FMIN) as usize).min(WIN / 2);
    let w_eff = WIN - tau_max;
    let mut xp = vec![0.0f32; w24.len() + 2 * HALF];
    xp[HALF..HALF + w24.len()].copy_from_slice(w24);

    let mut frm_rms = vec![0.0f32; n_frames];
    let mut peak_rms = 1e-5f32;
    for k in 0..n_frames {
        let s0 = k * HOP_24;
        let mut e = 0.0f64;
        for i in 0..WIN {
            if s0 + i < xp.len() {
                let v = xp[s0 + i] as f64;
                e += v * v;
            }
        }
        let r = sqrt(e / (WIN as f64) + 1e-12) as f32;
        frm_rms[k] = r;
        if r > peak_rms { peak_rms = r; }
    }

    let fft = Fft::new(WIN);
    let mut a_re = vec![0.0f64; WIN];
    let mut a_im = vec![0.0f64; WIN];
    let mut b_re = vec![0.0f64; WIN];
    let mut b_im = vec![0.0f64; WIN];
    let mut p_re = vec![0.0f64; WIN];
    let mut p_im = vec![0.0f64; WIN];
    let mut cs = vec![0.0f64; WIN + 1];
    let mut cm = vec![1.0f64; tau_max + 1];

    let mut cand_f0 = vec![0.0f32; n_frames * S];
    let mut cand_cost = vec![10.0f32; n_frames * S];
    let mut cand_cm = vec![1.0f32; n_frames * S];

    for k in 0..n_frames {
        if frm_rms[k] < peak_rms * 0.04 {
            cand_cost[k * S] = 0.0;
            continue;
        }
        let s0 = k * HOP_24;
        cs[0] = 0.0;
        for i in 0..WIN {
            let v = if s0 + i < xp.len() { xp[s0 + i] as f64 } else { 0.0 };
            b_re[i] = v;
            a_re[i] = if i < w_eff { v } else { 0.0 };
            cs[i + 1] = cs[i] + v * v;
        }
        a_im.fill(0.0);
        b_im.fill(0.0);
        fft.transform(&mut a_re, &mut a_im);
        fft.transform(&mut b_re, &mut b_im);
        for i in 0..WIN {
            // Fb * conj(Fa)
            p_re[i] = b_re[i] * a_re[i] + b_im[i] * a_im[i];
            p_im[i] = b_im[i] * a_re[i] - b_re[i] * a_im[i];
        }
        ifft(&fft, &mut p_re, &mut p_im);
        let e0 = cs[w_eff] - cs[0];
        let mut run = 0.0f64;
        cm[0] = 1.0;
        for tau in 1..=tau_max {
            let et = cs[w_eff + tau] - cs[tau];
            let d = (e0 + et - 2.0 * p_re[tau]).max(0.0);
            run += d;
            cm[tau] = if run > 1e-12 { d * (tau as f64) / run } else { 1.0 };
        }
        let mut mins: Vec<(f64, f64)> = Vec::new();
        for tau in (tau_min + 1)..tau_max {
            if cm[tau] <= cm[tau - 1] && cm[tau] <= cm[tau + 1] && cm[tau] < 0.55 {
                let (y0, y1, y2) = (cm[tau - 1], cm[tau], cm[tau + 1]);
                let den = y0 - 2.0 * y1 + y2;
                let shift = if den.abs() > 1e-12 { (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5) } else { 0.0 };
                mins.push((cm[tau], SR_24 / ((tau as f64) + shift)));
            }
        }
        if mins.is_empty() {
            let mut bt = tau_min;
            for tau in tau_min..=tau_max {
                if cm[tau] < cm[bt] { bt = tau; }
            }
            if cm[bt] < 0.50 {
                mins.push((cm[bt], SR_24 / (bt as f64)));
            }
        }
        mins.sort_by(|a, b| a.0.total_cmp(&b.0));
        cand_cost[k * S] = 0.36;
        for (j, &(cm_v, f0_v)) in mins.iter().take(K).enumerate() {
            let col = j + 1;
            cand_f0[k * S + col] = f0_v as f32;
            cand_cm[k * S + col] = cm_v as f32;
            cand_cost[k * S + col] = (cm_v + 0.025 * ((SR_24 / f0_v) / (tau_max as f64))) as f32;
        }
    }

    let mut dp = vec![1e9f64; n_frames * S];
    let mut bp = vec![0usize; n_frames * S];
    for s in 0..S { dp[s] = cand_cost[s] as f64; }
    for k in 1..n_frames {
        for s in 0..S {
            if cand_cost[k * S + s] >= 9.0 { continue; }
            let f_cur = cand_f0[k * S + s] as f64;
            let mut best_v = 1e18f64;
            let mut best_p = 0usize;
            for p in 0..S {
                let prev = dp[(k - 1) * S + p];
                if prev >= 1e8 { continue; }
                let tr = if s == 0 && p == 0 {
                    0.0
                } else if (s == 0) != (p == 0) {
                    0.14
                } else {
                    let f_prv = cand_f0[(k - 1) * S + p] as f64;
                    let d_oct = log2(f_cur / f_prv).abs();
                    2.2 * d_oct + 3.5 * (d_oct - 0.25).max(0.0)
                };
                let val = prev + tr + (cand_cost[k * S + s] as f64);
                if val < best_v { best_v = val; best_p = p; }
            }
            dp[k * S + s] = best_v;
            bp[k * S + s] = best_p;
        }
    }
    let mut path = vec![0usize; n_frames];
    let mut best_s = 0usize;
    for s in 1..S {
        if dp[(n_frames - 1) * S + s] < dp[(n_frames - 1) * S + best_s] { best_s = s; }
    }
    path[n_frames - 1] = best_s;
    for k in (0..n_frames - 1).rev() {
        path[k] = bp[(k + 1) * S + path[k + 1]];
    }
    let mut f0 = vec![0.0f32; n_frames];
    let mut vo = vec![0.0f32; n_frames];
    for k in 0..n_frames {
        let s = path[k];
        f0[k] = cand_f0[k * S + s];
        vo[k] = if s == 0 { 0.0 } else { (1.0 - cand_cm[k * S + s] * 1.35).clamp(0.15, 1.0) };
    }
    // 3-tap median smoothing on contiguous voiced frames
    let mut f0_s = f0.clone();
    for k in 1..n_frames.saturating_sub(1) {
        if f0[k - 1] > 0.0 && f0[k] > 0.0 && f0[k + 1] > 0.0 {
            let mut tri = [f0[k - 1], f0[k], f0[k + 1]];
            tri.sort_by(|a, b| a.total_cmp(b));
            f0_s[k] = tri[1];
        }
    }
    (f0_s, vo)
}

fn build_f0_vec(f0_hz: &[f32], vo: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let t_len = f0_hz.len();
    let mut v_idx = Vec::new();
    let mut v_lf = Vec::new();
    for (t, &f) in f0_hz.iter().enumerate() {
        if f > 40.0 {
            v_idx.push(t);
            v_lf.push(log2((f as f64).clamp(50.0, 400.0) / 120.0) as f32);
        }
    }
    let mut log_cont = vec![0.0f32; t_len];
    let mut utt_med = 0.0f32;
    if v_idx.len() >= 2 {
        let mut sorted = v_lf.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        utt_med = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2]
        } else {
            0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
        };
        let mut p = 0usize;
        for t in 0..t_len {
            if t <= v_idx[0] {
                log_cont[t] = v_lf[0];
            } else if t >= *v_idx.last().unwrap() {
                log_cont[t] = *v_lf.last().unwrap();
            } else {
                while p + 1 < v_idx.len() && v_idx[p + 1] < t { p += 1; }
                let alpha = (t - v_idx[p]) as f32 / (v_idx[p + 1] - v_idx[p]) as f32;
                log_cont[t] = v_lf[p] + alpha * (v_lf[p + 1] - v_lf[p]);
            }
        }
    } else if v_idx.len() == 1 {
        log_cont.fill(v_lf[0]);
        utt_med = v_lf[0];
    }
    let mut f0_vec = vec![0.0f32; t_len * 4];
    for t in 0..t_len {
        let df = if t == 0 { 0.0 } else { (log_cont[t] - log_cont[t - 1]) * 10.0 };
        let v_soft = if f0_hz[t] > 40.0 { vo[t].clamp(0.0, 1.0) } else { 0.0 };
        f0_vec[t * 4] = log_cont[t];
        f0_vec[t * 4 + 1] = df.clamp(-3.0, 3.0);
        f0_vec[t * 4 + 2] = v_soft;
        f0_vec[t * 4 + 3] = utt_med;
    }
    (f0_vec, log_cont)
}

/// 3-scale alias-free Gaussian harmonic guide `[T, 3 * n_lo]` matching `RFMV3Max`.
pub(crate) fn build_multiscale_harm_guide(f0_hz: &[f32], vo: &[f32], mel_hz_lo: &[f32], df_hz_lo: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let t_len = f0_hz.len();
    let n_lo = mel_hz_lo.len();
    let (f0_vec, log_cont) = build_f0_vec(f0_hz, vo);
    let mut harm3 = vec![0.0f32; t_len * 3 * n_lo];
    for t in 0..t_len {
        let f0_c = (120.0 * pow(2.0, log_cont[t] as f64)).clamp(50.0, 400.0);
        let v_soft = f0_vec[t * 4 + 2] as f64;
        for f in 0..n_lo {
            let ratio = (mel_hz_lo[f] as f64) / f0_c;
            let d_frac = (ratio - ratio.round()).abs();
            let bph = f0_c / (df_hz_lo[f] as f64).max(10.0);
            let rw = if ratio >= 0.45 {
                (1.0 / (1.0 + exp(-(bph - 1.55) * 2.8))) * v_soft
            } else {
                0.0
            };
            harm3[t * 3 * n_lo + f] = (exp(-24.0 * d_frac * d_frac) * rw) as f32;
            harm3[t * 3 * n_lo + n_lo + f] = (exp(-8.0 * d_frac * d_frac) * rw) as f32;
            harm3[t * 3 * n_lo + 2 * n_lo + f] = rw as f32;
        }
    }
    (f0_vec, harm3)
}

/// Deterministic band-limited harmonic + AR(1) micro-jitter + breath excitation matching `VocosNSF24k`.
fn synth_harmonic_noise_exc(
    f0_hz: &[f32],
    vo: &[f32],
    t_len: usize,
    length: usize,
    jitter_std: f32,
    seed: u32,
) -> (Vec<f32>, Vec<f32>) {
    let (f0_vec, log_cont) = build_f0_vec(f0_hz, vo);
    let mut rng = Rng::new(seed.wrapping_add(0x9E37_79B9));
    let next_gauss = |r: &mut Rng| -> f64 {
        let u1 = r.next().max(1e-12);
        let u2 = r.next();
        sqrt(-2.0 * ln(u1)) * cos(TAU * u2)
    };
    let n_j = (t_len / 3).max(2);
    let mut jn = vec![0.0f64; n_j];
    for v in jn.iter_mut() { *v = next_gauss(&mut rng) * (jitter_std as f64); }
    let phi0 = rng.next() * TAU;

    let mut exc = vec![0.0f32; length];
    let mut phase = phi0;
    let den_s = (length.saturating_sub(1)).max(1) as f64;
    let t_max = t_len.saturating_sub(1) as f64;
    let j_max = (n_j - 1) as f64;
    for n in 0..length {
        let u = (n as f64) / den_s;
        let tf = u * t_max;
        let ti = (tf as usize).min(t_len.saturating_sub(1));
        let ti1 = (ti + 1).min(t_len.saturating_sub(1));
        let ta = tf - (ti as f64);
        let lf = (log_cont[ti] as f64) * (1.0 - ta) + (log_cont[ti1] as f64) * ta;
        let v_s = (f0_vec[ti * 4 + 2] as f64) * (1.0 - ta) + (f0_vec[ti1 * 4 + 2] as f64) * ta;

        let jf = u * j_max;
        let ji = (jf as usize).min(n_j - 1);
        let ji1 = (ji + 1).min(n_j - 1);
        let ja = jf - (ji as f64);
        let jit = jn[ji] * (1.0 - ja) + jn[ji1] * ja;
        let f0_s = (120.0 * pow(2.0, lf)).clamp(50.0, 400.0) * (1.0 + jit).clamp(0.95, 1.05);
        phase += TAU * f0_s / SR_24;
        let mut hsum = 0.0f64;
        for h in 1..=32usize {
            let hf = (h as f64) * f0_s;
            if hf > 12_000.0 { break; }
            let nyq_w = 1.0 / (1.0 + exp(-(9600.0 - hf) / 700.0));
            let amp = pow(h as f64, -0.70) * nyq_w;
            hsum += amp * sin((h as f64) * phase);
        }
        hsum *= 0.22;
        let noise = next_gauss(&mut rng) * 0.10;
        exc[n] = (v_s * (hsum + 0.35 * noise) + (1.0 - v_s) * noise) as f32;
    }
    (exc, f0_vec)
}

/// Acoustic post-RFM Mel conditioning (anti-plastic Pareto point: zero frequency smoothing so
/// glottal micro-texture stays intact, gentle temporal modulation contrast `1.03x`, mild spectral
/// valley clearing `1.10x` below `fmax - 0.95`, soft silence/stop-closure gate, and light
/// deep-valley fog subtraction).
///
/// Uses only `crate::math::exp` and stack buffers (zero heap allocation); mirrored verbatim in
/// `src/webgpu/chcv8Shaders.ts` (`defog_frame_max`, `defog_bin_mean`, `defog_mel_apply`).
fn apply_mel_defog(mel_tm: &mut [f32], t_len: usize) {
    if t_len == 0 || mel_tm.len() < t_len * N_MELS {
        return;
    }
    const TC: f32 = 1.03;
    const VAL: f32 = 1.10;
    const REF_DELTA: f32 = 0.95;
    const ACT_TH: f32 = -6.5;
    const SIL_G: f32 = 2.8;
    const SIL_TH: f32 = -2.6;
    const SIL_K: f32 = 1.5;
    const FL_SUB: f32 = 0.9;
    const FL_TH: f32 = -3.5;
    const FL_K: f32 = 1.2;

    #[inline]
    fn sig_f32(x: f32) -> f32 {
        let xc = (x as f64).clamp(-30.0, 30.0);
        (1.0 / (1.0 + exp(-xc))) as f32
    }

    let mut mu = [0.0f32; N_MELS];
    let mut act_cnt = 0u32;
    for t in 0..t_len {
        let row = &mel_tm[t * N_MELS..(t + 1) * N_MELS];
        let mut fmax = row[0];
        for &v in &row[1..] {
            if v > fmax { fmax = v; }
        }
        if fmax > ACT_TH {
            act_cnt += 1;
            for f in 0..N_MELS {
                mu[f] += row[f];
            }
        }
    }
    if act_cnt > 0 {
        let inv = 1.0 / (act_cnt as f32);
        for m in &mut mu { *m *= inv; }
    } else {
        for t in 0..t_len {
            let row = &mel_tm[t * N_MELS..(t + 1) * N_MELS];
            for f in 0..N_MELS { mu[f] += row[f]; }
        }
        let inv = 1.0 / (t_len as f32);
        for m in &mut mu { *m *= inv; }
    }

    let mut tmp = [0.0f32; N_MELS];
    for t in 0..t_len {
        let row = &mut mel_tm[t * N_MELS..(t + 1) * N_MELS];
        let mut fmax0 = f32::NEG_INFINITY;
        for f in 0..N_MELS {
            let v = mu[f] + TC * (row[f] - mu[f]);
            tmp[f] = v;
            if v > fmax0 { fmax0 = v; }
        }
        let ref_v = fmax0 - REF_DELTA;
        let mut fmax1 = f32::NEG_INFINITY;
        for f in 0..N_MELS {
            let x = tmp[f];
            let v = if x < ref_v { ref_v + VAL * (x - ref_v) } else { x };
            tmp[f] = v;
            if v > fmax1 { fmax1 = v; }
        }
        let sil = SIL_G * sig_f32((SIL_TH - fmax1) * SIL_K);
        for f in 0..N_MELS {
            let x = tmp[f];
            let fl = FL_SUB * sig_f32((FL_TH - x) * FL_K);
            row[f] = (x - sil - fl).clamp(MEL_MIN, 5.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decode_exact_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x4200) - 3.0).abs() < 1e-6);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12); // smallest subnormal
    }

    #[test]
    fn viterbi_yin_tracks_83hz_and_205hz_without_octave_errors() {
        for target_f0 in [83.0f64, 145.0, 205.0] {
            let len = 12_000usize;
            let mut w = vec![0.0f32; len];
            for i in 0..len {
                let t = (i as f64) / SR_24;
                let s = 0.6 * sin(TAU * target_f0 * t)
                    + 0.4 * sin(TAU * 2.0 * target_f0 * t)
                    + 0.25 * sin(TAU * 3.0 * target_f0 * t)
                    + 0.15 * sin(TAU * 4.0 * target_f0 * t);
                w[i] = (s * 0.2) as f32;
            }
            let n_fr = len / HOP_24 + 1;
            let (f0, vo) = viterbi_yin_24k(&w, n_fr);
            let mut good = 0usize;
            let mut total = 0usize;
            for k in 5..n_fr - 5 {
                total += 1;
                if vo[k] > 0.5 && (f0[k] as f64 - target_f0).abs() / target_f0 < 0.03 {
                    good += 1;
                }
            }
            assert!(good * 100 >= total * 95, "f0={target_f0}: only {good}/{total} within 3%");
        }
    }

    #[test]
    fn dct_env_and_sharpen_preserve_dc() {
        let l_env = make_env_filter_mat(8, 12, N_MELS);
        let m_dct = make_rust_dct_mat(1.16, 1.22, N_MELS);
        let mut flat = vec![-3.2f32; N_MELS];
        let env = mat_apply_frames(&l_env, &flat, 1, false);
        let sh = apply_dct_sharp(&flat, 1, &m_dct, 0.08);
        for m in 0..N_MELS {
            assert!((env[m] - (-3.2)).abs() < 1e-3);
            assert!((sh[m] - (-3.2)).abs() < 1e-3);
        }
        // High-frequency alternating ripple must be strongly attenuated by DCT[0..12] envelope
        for m in 0..N_MELS { flat[m] = if m % 2 == 0 { -2.0 } else { -5.0 }; }
        let env_r = mat_apply_frames(&l_env, &flat, 1, false);
        let mut max_dev = 0.0f32;
        for &v in &env_r { max_dev = max_dev.max((v - (-3.5)).abs()); }
        assert!(max_dev < 0.25, "DCT[0..12] failed to kill Nyquist ripple: dev={max_dev}");
    }

    #[test]
    fn multiscale_harm_guide_gates_deep_male_aliasing() {
        let f0 = vec![83.0f32; 8];
        let vo = vec![1.0f32; 8];
        let mel_hz_lo = vec![50.0, 166.0, 500.0, 2000.0];
        let df_hz_lo = vec![25.0, 35.0, 80.0, 180.0]; // high bin fails >=1.55 bins/harm at 83 Hz!
        let (f0_vec, harm3) = build_multiscale_harm_guide(&f0, &vo, &mel_hz_lo, &df_hz_lo);
        assert_eq!(f0_vec.len(), 32);
        assert_eq!(harm3.len(), 8 * 12);
        assert!(harm3[1] > 0.7, "resolved 166 Hz harmonic peak must stay strong");
        assert!(harm3[3] < 0.06, "unresolved 2000 Hz bin at 83 Hz must gate out to avoid aliasing: got {}", harm3[3]);
    }

    fn push_f32_tensor(buf: &mut Vec<u8>, data: &[f32]) {
        buf.push(0); // dtype F32
        for &v in data { buf.extend_from_slice(&v.to_le_bytes()); }
    }
    fn push_f16_mat(buf: &mut Vec<u8>, rows: usize, cols: usize, val: f32) {
        buf.push(1); // dtype F16
        buf.extend_from_slice(&(rows as u32).to_le_bytes());
        buf.extend_from_slice(&(cols as u32).to_le_bytes());
        // encode 0.0 or 0.001f16 safely via 0x0000 / 0x1400
        let bits: u16 = if val == 0.0 { 0x0000 } else { 0x1400 };
        for _ in 0..rows * cols { buf.extend_from_slice(&bits.to_le_bytes()); }
        for _ in 0..rows { buf.extend_from_slice(&0.0f32.to_le_bytes()); }
    }
    fn push_ln(buf: &mut Vec<u8>, dim: usize) {
        push_f32_tensor(buf, &vec![1.0f32; dim]);
        push_f32_tensor(buf, &vec![0.0f32; dim]);
    }
    fn push_dw(buf: &mut Vec<u8>, ch: usize, k: usize) {
        push_f32_tensor(buf, &vec![0.0f32; ch * k]);
        for _ in 0..ch { buf.extend_from_slice(&0.0f32.to_le_bytes()); }
    }
    fn push_gru(buf: &mut Vec<u8>, in_d: usize, hid: usize) {
        push_f16_mat(buf, 3 * hid, in_d, 0.0);
        push_f16_mat(buf, 3 * hid, hid, 0.0);
    }
    fn push_blk(buf: &mut Vec<u8>, d: usize, h: usize, cond_time: bool) {
        push_dw(buf, d, 7);
        push_ln(buf, d);
        if cond_time { push_f16_mat(buf, 2 * d, 128, 0.0); }
        push_f16_mat(buf, h, d, 0.0);
        push_f16_mat(buf, d, h, 0.0);
        push_f32_tensor(buf, &vec![0.0f32; d]);
    }

    #[test]
    fn parse_and_render_tiny_chcv0008_with_rfm_and_nsf() {
        let mut buf = Vec::new();
        let flags = FLAG_HAS_RFM | FLAG_HAS_NSF_S2 | FLAG_HAS_CFG_NULL;
        let (n_lo, n_hi, d1, h1, hs1, dr, hr, d2, h2) = (8usize, 92usize, 8usize, 16usize, 16usize, 16usize, 16usize, 8usize, 16usize);
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(n_lo as u16).to_le_bytes());
        buf.extend_from_slice(&(n_hi as u16).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes()); // n_steps=2 (Heun!)
        for v in [0.2f32, 1.2f32, 1.16f32, 1.22f32, 0.08f32] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&12u16.to_le_bytes());
        buf.extend_from_slice(&(KAISER_TAPS as u16).to_le_bytes());
        for k in 0..KAISER_TAPS {
            let v = if k == KAISER_HALF { 1.0f32 } else { 0.0 };
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(N_MELS as u16).to_le_bytes());
        buf.extend_from_slice(&(N_BINS_24 as u16).to_le_bytes());
        for _ in 0..N_MELS * N_BINS_24 { buf.extend_from_slice(&0.001f32.to_le_bytes()); }
        for f in 0..n_lo { buf.extend_from_slice(&((100 + f * 120) as f32).to_le_bytes()); }
        for _ in 0..n_lo { buf.extend_from_slice(&50.0f32.to_le_bytes()); }

        // S1
        for x in [d1, h1, 1, 1, 27, hs1] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        push_f32_tensor(&mut buf, &vec![0.0f32; 12 * 5]);
        buf.extend(std::iter::repeat_n(0u8, 12 * 4));
        push_f32_tensor(&mut buf, &vec![0.0f32; 2 * 12 * 5]);
        buf.extend(std::iter::repeat_n(0u8, 2 * 4));
        push_f16_mat(&mut buf, d1, 5 * 327, 0.0);
        push_ln(&mut buf, d1);
        push_gru(&mut buf, d1, d1);
        push_gru(&mut buf, d1, d1);
        push_blk(&mut buf, d1, h1, false);
        push_ln(&mut buf, d1);
        push_f16_mat(&mut buf, N_MELS, d1, 0.0);
        push_ln(&mut buf, d1);
        push_gru(&mut buf, d1, d1);
        push_gru(&mut buf, d1, d1);
        push_f32_tensor(&mut buf, &vec![0.0f32; d1]);
        push_blk(&mut buf, d1, hs1, false);
        push_ln(&mut buf, d1);
        push_f16_mat(&mut buf, N_MELS, d1, 0.0);

        // RFM
        for x in [dr, hr, 1, 1] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        push_f16_mat(&mut buf, dr, 5 * (N_MELS + n_hi + 4 + 3 * n_lo), 0.0);
        push_ln(&mut buf, dr);
        for _ in 0..2 { push_gru(&mut buf, dr, dr / 2); push_gru(&mut buf, dr, dr / 2); }
        push_blk(&mut buf, dr, hr, false);
        push_ln(&mut buf, dr);
        push_f32_tensor(&mut buf, &vec![0.0f32; dr]);
        push_f16_mat(&mut buf, 256, 128, 0.0);
        push_f16_mat(&mut buf, 128, 256, 0.0);
        push_f32_tensor(&mut buf, &vec![0.0f32; 32 * 3 * 25]);
        buf.extend(std::iter::repeat_n(0u8, 32 * 4));
        push_f32_tensor(&mut buf, &vec![0.0f32; 32 * 32 * 25]);
        buf.extend(std::iter::repeat_n(0u8, 32 * 4));
        push_f32_tensor(&mut buf, &vec![0.0f32; 4 * 32 * 9]);
        buf.extend(std::iter::repeat_n(0u8, 4 * 4));
        push_f16_mat(&mut buf, dr, 3 * (5 * n_lo + dr), 0.0);
        push_ln(&mut buf, dr);
        push_f16_mat(&mut buf, 2 * dr, 128, 0.0);
        for _ in 0..2 { push_gru(&mut buf, dr, dr / 2); push_gru(&mut buf, dr, dr / 2); }
        push_blk(&mut buf, dr, hr, true);
        push_ln(&mut buf, dr);
        push_f16_mat(&mut buf, n_lo, dr, 0.0);

        // S2 + NSF
        for x in [d2, h2, 4] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        push_f16_mat(&mut buf, d2, 7 * N_MELS, 0.0);
        push_ln(&mut buf, d2);
        for _ in 0..4 { push_blk(&mut buf, d2, h2, false); }
        push_ln(&mut buf, d2);
        push_f16_mat(&mut buf, N_BINS_24 * 2, d2, 0.0);
        push_f16_mat(&mut buf, 192, 5 * (N_BINS_24 + 4), 0.0);
        push_f16_mat(&mut buf, 192, 5 * 192, 0.0);
        push_f16_mat(&mut buf, d2, 3 * 192, 0.0);
        push_f32_tensor(&mut buf, &vec![0.0f32; d2]);
        push_f32_tensor(&mut buf, &vec![0.0f32; d2]);
        push_f16_mat(&mut buf, 128, d2 + 6, 0.0);
        push_f16_mat(&mut buf, N_BINS_24, 128, 0.0);
        buf.extend_from_slice(&(-4.0f32).to_le_bytes());
        push_f16_mat(&mut buf, N_BINS_24 * 2, d2 + 4, 0.0);

        let mut r = Reader { buf: &buf, pos: 0 };
        let w8 = Chcv8Weights::parse_after_v4(&mut r).expect("parse CHCV0008");
        assert_eq!(r.pos, buf.len(), "trailing unconsumed bytes");
        assert!(w8.has_rfm() && w8.has_nsf());

        let x48: Vec<f32> = (0..4096).map(|i| (sin(TAU * 180.0 * (i as f64) / 48_000.0) * 0.05) as f32).collect();
        let vc = [1.0f32, 0.6, 0.0, 0.0, 0.0, 0.0];
        let y1 = w8.process_phrase_48k(&x48, 0.0, &vc, 0, 0.0, &[], 1234);
        let y2 = w8.process_phrase_48k(&x48, 0.0, &vc, 0, 0.0, &[], 1234);
        assert_eq!(y1.len(), x48.len());
        assert_eq!(y1, y2, "deterministic seed must be bit-identical");
        assert!(y1.iter().all(|v| v.is_finite()), "no NaN/Inf allowed");
    }

    #[test]
    fn chcv8_gpu_staged_pipeline_matches_full_cpu_bit_for_bit() {
        // Build a synthetic non-NSF CHCV0008 (flags = RFM | CFG_NULL | SKIP_NC_S1)
        let n_lo = 12usize;
        let n_hi = N_MELS - n_lo;
        let d1 = 8usize;
        let h1 = 16usize;
        let dr = 8usize;
        let hr = 16usize;
        let d2 = 8usize;
        let h2 = 16usize;
        let n_cond = 27usize;
        let mut buf = Vec::new();
        let flags: u16 = FLAG_HAS_RFM | FLAG_HAS_CFG_NULL | FLAG_SKIP_NC_S1;
        buf.extend_from_slice(&flags.to_le_bytes());
        for x in [n_lo, n_hi, 2] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        for f in [0.55f32, 1.25, 1.16, 1.22, 0.08] { buf.extend_from_slice(&f.to_le_bytes()); }
        for x in [12u16, 20u16, KAISER_TAPS as u16] { buf.extend_from_slice(&x.to_le_bytes()); }
        let mut klp = vec![0.0f32; KAISER_TAPS];
        klp[KAISER_HALF] = 0.5;
        for f in &klp { buf.extend_from_slice(&f.to_le_bytes()); }
        buf.extend_from_slice(&(N_MELS as u16).to_le_bytes());
        buf.extend_from_slice(&(N_BINS_24 as u16).to_le_bytes());
        let mut fb = vec![0.0f32; N_MELS * N_BINS_24];
        for m in 0..N_MELS { fb[m * N_BINS_24 + (m + 2).min(N_BINS_24 - 1)] = 1.0; }
        for f in &fb { buf.extend_from_slice(&f.to_le_bytes()); }
        for i in 0..n_lo { buf.extend_from_slice(&(80.0f32 + i as f32 * 45.0).to_le_bytes()); }
        for _ in 0..n_lo { buf.extend_from_slice(&45.0f32.to_le_bytes()); }

        // S1 (skip_nc_s1=true)
        for x in [d1, h1, 1, 0, n_cond, 0] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        push_f32_tensor(&mut buf, &vec![0.01f32; 12 * 5]);
        buf.extend(std::iter::repeat_n(0u8, 12 * 4));
        push_f32_tensor(&mut buf, &vec![0.01f32; 2 * 12 * 5]);
        buf.extend(std::iter::repeat_n(0u8, 2 * 4));
        push_f16_mat(&mut buf, d1, 5 * (300 + n_cond), 0.005);
        push_ln(&mut buf, d1);
        push_gru(&mut buf, d1, d1);
        push_gru(&mut buf, d1, d1);
        push_blk(&mut buf, d1, h1, false);
        push_ln(&mut buf, d1);
        push_f16_mat(&mut buf, N_MELS, d1, 0.01);

        // RFM
        for x in [dr, hr, 1, 1] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        push_f16_mat(&mut buf, dr, 5 * (N_MELS + n_hi + 4 + 3 * n_lo), 0.004);
        push_ln(&mut buf, dr);
        for _ in 0..2 { push_gru(&mut buf, dr, dr / 2); push_gru(&mut buf, dr, dr / 2); }
        push_blk(&mut buf, dr, hr, false);
        push_ln(&mut buf, dr);
        push_f32_tensor(&mut buf, &vec![0.02f32; dr]);
        push_f16_mat(&mut buf, 256, 128, 0.005);
        push_f16_mat(&mut buf, 128, 256, 0.005);
        push_f32_tensor(&mut buf, &vec![0.005f32; 32 * 3 * 25]);
        buf.extend(std::iter::repeat_n(0u8, 32 * 4));
        push_f32_tensor(&mut buf, &vec![0.003f32; 32 * 32 * 25]);
        buf.extend(std::iter::repeat_n(0u8, 32 * 4));
        push_f32_tensor(&mut buf, &vec![0.005f32; 4 * 32 * 9]);
        buf.extend(std::iter::repeat_n(0u8, 4 * 4));
        push_f16_mat(&mut buf, dr, 3 * (5 * n_lo + dr), 0.004);
        push_ln(&mut buf, dr);
        push_f16_mat(&mut buf, 2 * dr, 128, 0.005);
        for _ in 0..2 { push_gru(&mut buf, dr, dr / 2); push_gru(&mut buf, dr, dr / 2); }
        push_blk(&mut buf, dr, hr, true);
        push_ln(&mut buf, dr);
        push_f16_mat(&mut buf, n_lo, dr, 0.01);

        // S2 (no NSF)
        for x in [d2, h2, 2] { buf.extend_from_slice(&(x as u16).to_le_bytes()); }
        push_f16_mat(&mut buf, d2, 7 * N_MELS, 0.005);
        push_ln(&mut buf, d2);
        for _ in 0..2 { push_blk(&mut buf, d2, h2, false); }
        push_ln(&mut buf, d2);
        push_f16_mat(&mut buf, N_BINS_24 * 2, d2, 0.01);

        let mut r = Reader { buf: &buf, pos: 0 };
        let w8 = Chcv8Weights::parse_after_v4(&mut r).expect("parse CHCV0008");
        assert_eq!(r.pos, buf.len());

        let x48: Vec<f32> = (0..4096).map(|i| (sin(TAU * 140.0 * (i as f64) / 48_000.0) * 0.08) as f32).collect();
        let vc = [-1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let y_ref = w8.process_phrase_48k(&x48, 0.0, &vc, 0, 0.0, &[], 1234);

        // Emulate the exact 3-stage GPU handshake using CPU SymVocosW & RFM
        let decode_head = |s2: &SymVocosW, mel: &[f32], t_len: usize| -> Vec<f32> {
            let d = s2.d;
            let mut h_raw = vec![0.0f32; t_len * d];
            s2.embed.apply_seq(mel, t_len, &mut h_raw);
            let mut h = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                layer_norm_eps6(&s2.norm_in, &h_raw[t * d..(t + 1) * d], &mut h[t * d..(t + 1) * d]);
            }
            for blk in &s2.blocks { blk.apply_seq(&mut h, t_len, None, None); }
            let mut out = vec![0.0f32; t_len * 2 * N_BINS_24];
            let mut h_out = vec![0.0f32; d];
            for t in 0..t_len {
                layer_norm_eps6(&s2.norm_out, &h[t * d..(t + 1) * d], &mut h_out);
                s2.head.apply(&h_out, &mut out[t * 2 * N_BINS_24..(t + 1) * 2 * N_BINS_24]);
            }
            out
        };
        let s2 = w8.s2.as_ref().unwrap();
        let mut sess = w8.gpu_stage1_prep(&x48, 0.0, &vc, 0, 0.0, &[], 1234, false, 0, None).expect("stage1");
        let t_len = sess.t_len();
        let draft_head = decode_head(s2, sess.m_s1_sh(), t_len);
        w8.gpu_stage2_from_draft_head(&mut sess, &draft_head).expect("stage2");
        let rfm = w8.rfm.as_ref().unwrap();
        let lo = rfm.sample_low(
            sess.env_mel(),
            &sess.hi_in,
            &{
                let mut fv = vec![0.0f32; t_len * 4];
                let c_in = N_MELS + w8.n_hi + 4 + 3 * w8.n_lo;
                for t in 0..t_len {
                    fv[t * 4..(t + 1) * 4].copy_from_slice(&sess.cond_in()[t * c_in + N_MELS + w8.n_hi..t * c_in + N_MELS + w8.n_hi + 4]);
                }
                fv
            },
            sess.harm3(),
            t_len,
            w8.n_steps_default,
            w8.temp_default,
            w8.cfg_default,
            1234,
            None,
            None,
        );
        let mut merged = sess.m_s1_sh().to_vec();
        for t in 0..t_len {
            for f in 0..w8.n_lo { merged[t * N_MELS + f] = lo[t * w8.n_lo + f]; }
            for k in 0..4 {
                let f = w8.n_lo - 4 + k;
                let alpha = 0.75 - 0.5 * (k as f32) / 3.0;
                merged[t * N_MELS + f] = alpha * lo[t * w8.n_lo + f] + (1.0 - alpha) * sess.m_s1_sh()[t * N_MELS + f];
            }
        }
        apply_mel_defog(&mut merged, t_len);
        let final_head = decode_head(s2, &merged, t_len);
        let y_staged = w8.gpu_stage3_finish(&sess, &final_head).expect("stage3");
        assert_eq!(y_ref, y_staged, "staged GPU pipeline must match full CPU bit-for-bit");

        // Verify `parse_dsp_only_after_v4` produces bit-identical stage1(skip_s1=true)/stage2/stage3
        // without allocating S1/RFM/S2 neural matrices.
        let mut r_dsp = Reader { buf: &buf, pos: 0 };
        let w8_dsp = Chcv8Weights::parse_dsp_only_after_v4(&mut r_dsp).expect("parse dsp_only");
        assert!(!w8_dsp.has_cpu_weights());
        assert_eq!(w8_dsp.has_rfm(), w8.has_rfm());
        assert_eq!(w8_dsp.has_nsf(), w8.has_nsf());
        assert!(w8_dsp.gpu_stage1_prep(&x48, 0.0, &vc, 0, 0.0, &[], 1234, false, 0, None).is_none());
        let sess_full_skip = w8.gpu_stage1_prep(&x48, 0.0, &vc, 0, 0.0, &[], 1234, true, 0, None).expect("full skip_s1");
        let mut sess_dsp = w8_dsp.gpu_stage1_prep(&x48, 0.0, &vc, 0, 0.0, &[], 1234, true, 0, None).expect("dsp skip_s1");
        assert_eq!(sess_dsp.u_padded(), sess_full_skip.u_padded());
        assert_eq!(sess_dsp.mel_raw(), sess_full_skip.mel_raw());
        assert_eq!(sess_dsp.r0(), sess_full_skip.r0());
        w8_dsp.gpu_stage2_from_draft_head(&mut sess_dsp, &draft_head).expect("dsp stage2");
        assert_eq!(sess_dsp.harm3(), sess.harm3());
        let y_dsp = w8_dsp.gpu_stage3_finish(&sess_dsp, &final_head).expect("dsp stage3");
        assert_eq!(y_ref, y_dsp, "dsp_only GPU pipeline must match full CPU bit-for-bit");

        // Zero-regression & emotion parity:
        // 1) emo_intensity == 0.0 must be bit-identical to Neutral (emo_id=0) for all emo_ids.
        for emo_id in 1u8..=4u8 {
            let y_zero = w8.process_phrase_48k(&x48, 0.0, &vc, emo_id, 0.0, &[], 1234);
            assert_eq!(y_ref, y_zero, "emo_id={emo_id} at intensity=0.0 must match Neutral bit-for-bit");
        }
        // 2) For every active emotion (1..=4), staged GPU handshake must match CPU bit-for-bit,
        //    stay finite/bounded, and scale continuously with intensity.
        for emo_id in 1u8..=4u8 {
            let y_cpu = w8.process_phrase_48k(&x48, 0.0, &vc, emo_id, 1.0, &[], 1234);
            assert!(y_cpu.iter().all(|s| s.is_finite() && s.abs() <= 1.0), "emo_id={emo_id} finite & bounded");
            assert_ne!(y_cpu, y_ref, "emo_id={emo_id} at intensity=1.0 should alter acoustic output");
            let y_half = w8.process_phrase_48k(&x48, 0.0, &vc, emo_id, 0.5, &[], 1234);
            assert_ne!(y_half, y_cpu, "emo_id={emo_id} intensity=0.5 should differ from 1.0");

            let mut se = w8.gpu_stage1_prep(&x48, 0.0, &vc, emo_id, 1.0, &[], 1234, false, 0, None).expect("emo stage1");
            let dh = decode_head(s2, se.m_s1_sh(), t_len);
            w8.gpu_stage2_from_draft_head(&mut se, &dh).expect("emo stage2");
            let lo_e = rfm.sample_low(
                se.env_mel(),
                &se.hi_in,
                &{
                    let mut fv = vec![0.0f32; t_len * 4];
                    let c_in = N_MELS + w8.n_hi + 4 + 3 * w8.n_lo;
                    for t in 0..t_len {
                        fv[t * 4..(t + 1) * 4].copy_from_slice(&se.cond_in()[t * c_in + N_MELS + w8.n_hi..t * c_in + N_MELS + w8.n_hi + 4]);
                    }
                    fv
                },
                se.harm3(),
                t_len,
                w8.n_steps_default,
                w8.temp_default,
                w8.cfg_default,
                1234,
                None,
                None,
            );
            let mut merged_e = se.m_s1_sh().to_vec();
            let dt_e = emo_dt_sharp(w8.dt_sharp, emo_id, 1.0);
            let mut lo_sh = lo_e;
            if dt_e > 0.0 && t_len > 1 {
                let mut prev = lo_sh[0..w8.n_lo].to_vec();
                for t in 1..t_len {
                    for f in 0..w8.n_lo {
                        let v = lo_sh[t * w8.n_lo + f];
                        let s_val = (v + dt_e * (v - prev[f])).clamp(MEL_MIN, 5.0);
                        prev[f] = v;
                        lo_sh[t * w8.n_lo + f] = s_val;
                    }
                }
            }
            for t in 0..t_len {
                for f in 0..w8.n_lo { merged_e[t * N_MELS + f] = lo_sh[t * w8.n_lo + f]; }
                for k in 0..4 {
                    let f = w8.n_lo - 4 + k;
                    let alpha = 0.75 - 0.5 * (k as f32) / 3.0;
                    merged_e[t * N_MELS + f] = alpha * lo_sh[t * w8.n_lo + f] + (1.0 - alpha) * se.m_s1_sh()[t * N_MELS + f];
                }
            }
            apply_mel_defog(&mut merged_e, t_len);
            let fh = decode_head(s2, &merged_e, t_len);
            let y_gpu = w8.gpu_stage3_finish(&se, &fh).expect("emo stage3");
            assert_eq!(y_cpu, y_gpu, "emo_id={emo_id} staged GPU pipeline must match full CPU bit-for-bit");
        }

        // Verify optional trailing EMOF0001 block parses cleanly, preserves Neutral bit-identically,
        // and modulates active non-neutral emotions continuously with intensity.
        let mut buf_ef = buf.clone();
        let flags_with_ef = (FLAG_HAS_RFM | FLAG_SKIP_NC_S1 | FLAG_HAS_EMO_FILM).to_le_bytes();
        buf_ef[0] = flags_with_ef[0];
        buf_ef[1] = flags_with_ef[1];
        buf_ef.extend_from_slice(EMOF_MAGIC);
        for x in [8u16, d1 as u16, 1, 0, dr as u16, 0, 0] {
            buf_ef.extend_from_slice(&x.to_le_bytes());
        }
        let n_ef_floats = 8 * (1 * 2 * d1 + 0 + 2 * d1 + 2 * d1 + N_MELS + 2 * dr + 2 * dr);
        // Encode constant FP16 +0.05 (0x2666) across all EMOF0001 slots to verify active modulation.
        for _ in 0..n_ef_floats {
            buf_ef.extend_from_slice(&0x2666u16.to_le_bytes());
        }
        let mut r_ef = Reader { buf: &buf_ef, pos: 0 };
        let w8_ef = Chcv8Weights::parse_after_v4(&mut r_ef).expect("parse CHCV0008+EMOF0001");
        assert_eq!(r_ef.pos, buf_ef.len());
        assert!(w8_ef.emo_film.is_some());
        let y_ef_neut = w8_ef.process_phrase_48k(&x48, 0.0, &vc, 0, 0.0, &[], 1234);
        assert_eq!(y_ref, y_ef_neut, "EMOF0001 must leave Neutral 100% bit-identical");
        let y_ef_zero = w8_ef.process_phrase_48k(&x48, 0.0, &vc, 1, 0.0, &[], 1234);
        assert_eq!(y_ref, y_ef_zero, "EMOF0001 at intensity=0.0 must match Neutral bit-for-bit");
        let y_ef_h1 = w8_ef.process_phrase_48k(&x48, 0.0, &vc, 1, 1.0, &[], 1234);
        let y_no_h1 = w8.process_phrase_48k(&x48, 0.0, &vc, 1, 1.0, &[], 1234);
        assert!(y_ef_h1.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert_ne!(y_ef_h1, y_no_h1, "non-zero EMOF0001 must modulate active emotion");

        // Verify CHCL0003 CJK LoRA leaves English Neutral & all 4 EMOF0001 emotions 100% bit-identical
        // when cavity_lang == 0, falls back cleanly when cjk_lora is None, and modulates ZH/JA when active.
        let mut chcl_s1 = Vec::new();
        chcl_s1.extend_from_slice(b"CHCL0002");
        let u_dim = 300 + 27usize;
        for v in [3u16, 2, 4, 2, d1 as u16, u_dim as u16, h1 as u16, 1, h1 as u16, 0] {
            chcl_s1.extend_from_slice(&v.to_le_bytes());
        }
        chcl_s1.extend_from_slice(&0.08f32.to_le_bytes());
        let n_s1_film = 4 * (2 * d1 + 2 * d1 + 1 * 2 * d1 + 0 + 2 * d1 + 2 * d1 + N_MELS);
        for _ in 0..n_s1_film { chcl_s1.extend_from_slice(&0x2666u16.to_le_bytes()); } // +0.05
        let push_lora = |out: &mut Vec<u8>, in_d: usize, out_d: usize| {
            for _ in 0..(2 * 2 * in_d) { out.extend_from_slice(&0x2666u16.to_le_bytes()); }
            for _ in 0..(2 * out_d * 2) { out.extend_from_slice(&0x2666u16.to_le_bytes()); }
        };
        push_lora(&mut chcl_s1, u_dim * 5, d1);
        for _ in 0..8 { push_lora(&mut chcl_s1, d1, 3 * d1); }
        push_lora(&mut chcl_s1, d1, h1);
        push_lora(&mut chcl_s1, h1, d1);
        push_lora(&mut chcl_s1, d1, N_MELS);
        push_lora(&mut chcl_s1, d1, N_MELS);

        let mut chcl_buf = Vec::new();
        chcl_buf.extend_from_slice(CHCL_MAGIC);
        chcl_buf.extend_from_slice(&(1u32 | 8u32).to_le_bytes()); // has_s1 | apply_defog
        for v in [2u16, 4, 2, 300, 1350, 80] { chcl_buf.extend_from_slice(&v.to_le_bytes()); }
        chcl_buf.extend_from_slice(&(chcl_s1.len() as u32).to_le_bytes());
        chcl_buf.extend_from_slice(&chcl_s1);

        let cjk_w = ChclWeights::from_bytes(&chcl_buf).expect("parse synthetic CHCL0003");
        // English Neutral & EMOF0001 MUST be 100.000% bit-identical even with cjk_w attached!
        let y_en_with_cjk = w8_ef.process_phrase_48k_lang(&x48, 0.0, &vc, 0, 0.0, &[], 1234, 0, Some(&cjk_w));
        assert_eq!(y_ref, y_en_with_cjk, "CHCL0003 must leave English Neutral 100% bit-identical");
        let y_en_h1_with_cjk = w8_ef.process_phrase_48k_lang(&x48, 0.0, &vc, 1, 1.0, &[], 1234, 0, Some(&cjk_w));
        assert_eq!(y_ef_h1, y_en_h1_with_cjk, "CHCL0003 must leave English EMOF0001 100% bit-identical");
        // CJK with None must cleanly return raw input unchanged
        let y_zh_none = w8_ef.process_phrase_48k_lang(&x48, 0.0, &vc, 0, 0.0, &[], 1234, 1, None);
        assert_eq!(x48, y_zh_none, "CJK without CHCL0003 must fall back to raw FDTD");
        // Active ZH & JA must stay finite and modulate output
        for lang in [1u8, 2u8] {
            let y_cjk = w8_ef.process_phrase_48k_lang(&x48, 0.0, &vc, 0, 0.0, &[], 1234, lang, Some(&cjk_w));
            assert_eq!(y_cjk.len(), x48.len());
            assert!(y_cjk.iter().all(|s| s.is_finite()), "CJK lang={lang} must be finite");
            assert_ne!(y_cjk, x48, "CJK lang={lang} with CHCL0003 must transform raw FDTD");
        }
    }
}
