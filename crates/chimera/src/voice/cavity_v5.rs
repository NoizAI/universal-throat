//! Pure-Rust 100% Causal Streaming `CHCV0005` Vocos-24k Cavity Stage.
//!
//! Runs after the embedded `CHCV0004` front-end inside `CausalWolaCavity` at 48 kHz:
//!   1. Operating-point gain normalization (`1.756x` -> `0.0708` RMS) into lossless `-86.6 dB`
//!      49-tap Kaiser 48 kHz -> (24 kHz lowband `x24`, 48 kHz highband `x_hi`).
//!   2. Centered 1024/256 periodic-Hann STFT + exact 100-bin `Vocos-24k` Mel extractor.
//!   3. Stage 1 (`CausalMelV5`, `d=208, h=480`, 2-layer causal GRU + 6 ConvNeXt blocks, `LA_S1=3` = 32 ms).
//!   4. Stage 2 (`ColdStartCausalVocosS2`, `d=320, h=960`, 6 ConvNeXt blocks, `LA_S2=3` = 32 ms).
//!   5. 1024/256 periodic-Hann iSTFT (`OLA / 1.5`) -> 49-tap Kaiser 24->48 kHz upsample + delay-matched `x_hi`
//!      -> inverse gain (`1 / 1.756`).
//!
//! Uses compact cache-resident `QLinearI8` (`i8 x i8 -> i32` 4-row blocked dot products, ~6.4 MB RAM)
//! for 4x lower memory and fast auto-vectorized execution on native and wasm32.
//!
//! Strict engine contract (`AGENTS.md`):
//! - Transcendental math ONLY via `crate::math`.
//! - Zero heap allocation while rendering (all buffers pre-allocated in `Chcv5State::new`).
//! - 100% block-size invariant and reset-deterministic.

use super::{LayerNorm, Reader, sigmoid_f32, silu_f32, tanh_f32};
use crate::analysis::fft::Fft;
use crate::math::{PI, cos, exp, js_round, ln, pow, sin, sqrt};

pub const CAVITY_MAGIC_V5: &[u8; 8] = b"CHCV0005";
pub const CAVITY_MAGIC_V6: &[u8; 8] = b"CHCV0006";
pub const CAVITY_MAGIC_V7: &[u8; 8] = b"CHCV0007";

const N_FFT_24: usize = 1024;
const OUT24_RING: usize = 2048;
const HOP_24: usize = 256;
const N_BINS_24: usize = 513;
const N_MELS: usize = 100;
const KAISER_TAPS: usize = 49;
const KAISER_HALF: usize = 24;

/// `CHCV0004` outputs ~`0.0403` RMS on female and ~`0.0516` RMS on male, while `CausalMelV5`
/// was trained on `0.0708` RMS (`p9`). Per-gender input gain avoids +2.2 dB overdrive on male
/// while keeping female bit-identical to the calibrated `1.756` operating point.
const V5_IN_GAIN_FEMALE: f64 = 1.756;
const V5_IN_GAIN_MALE: f64 = 1.371;
/// Single-stage `CHCV0006` (`raw FDTD -> DirectCausalMelV6 -> CausalVocosS2_V8`, bypassing
/// `CHCV0004` at 48 kHz): raw FDTD RMS is ~`0.0403` female / ~`0.0540` male -> `0.0708` target,
/// and calibrated `12–24 kHz` air gains match `CHCV0004`'s studio air balance (female crispness,
/// male HF hiss taming).
const V6_IN_GAIN_FEMALE: f64 = 1.756;
const V6_IN_GAIN_MALE: f64 = 1.311;
const V6_AIR_GAIN_FEMALE: f64 = 1.35;
const V6_AIR_GAIN_MALE: f64 = 0.52;
/// Restore natural emotional loudness contrast that neutral-normalized `CausalMelV5` levels out:
/// `[Neutral, Happy, Angry, Sad, Surprise]` (`Neutral = 1.0` keeps neutral speech bit-identical).
const V5_EMO_OUT_GAIN: [f64; 5] = [1.0, 1.32, 1.24, 0.78, 1.40];

#[inline(always)]
fn gelu_tanh_f32(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.7978845608028654_f64 * (x as f64 + 0.044715_f64 * x3 as f64);
    (0.5 * (x as f64) * (1.0 + crate::math::tanh(inner.clamp(-20.0, 20.0)))) as f32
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

/// Cache-resident row-wise int8 linear layer with symmetric dynamic int8 activation quantization.
#[derive(Clone, Debug)]
struct QLinearI8 {
    rows: usize,
    cols: usize,
    scales: Vec<f32>, // [rows]
    q: Vec<i8>,       // [rows * cols]
    b: Vec<f32>,      // [rows]
}

impl QLinearI8 {
    fn parse(r: &mut Reader<'_>, exp_rows: usize, exp_cols: usize) -> Result<Self, String> {
        let rows = r.u32()? as usize;
        let cols = r.u32()? as usize;
        if rows != exp_rows || cols != exp_cols {
            return Err(format!("CHCV0005 mat shape mismatch: got ({rows},{cols}), want ({exp_rows},{exp_cols})"));
        }
        let scales = r.f32_vec(rows)?;
        let raw_q = r.take(rows * cols)?;
        let mut q = Vec::with_capacity(rows * cols);
        for &byte in raw_q {
            q.push(byte as i8);
        }
        let b = r.f32_vec(rows)?;
        Ok(Self { rows, cols, scales, q, b })
    }

    /// Quantize `x[..cols]` once into `x_q[..cols]` (`i16` in `[-127, 127]`) and return its dequantization scale.
    #[inline]
    fn quantize_input(x: &[f32], x_q: &mut [i16]) -> f32 {
        let mut max_abs = 0.0f32;
        for &v in x {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-12 {
            x_q[..x.len()].fill(0);
            return 0.0;
        }
        let sc = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (dst, &v) in x_q.iter_mut().zip(x.iter()) {
            let qv = js_round((v * inv) as f64).clamp(-127.0, 127.0) as i32;
            *dst = qv as i16;
        }
        sc
    }

    #[inline]
    fn dot4_i8_i16(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], xq: &[i16]) -> [i32; 4] {
        let cols = xq.len();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            // Baseline SSE2 is mandatory on all x86_64 targets; exact i32 sum (bit-identical to scalar).
            unsafe {
                let zero = _mm_setzero_si128();
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut c = 0usize;
                let p0 = w0.as_ptr();
                let p1 = w1.as_ptr();
                let p2 = w2.as_ptr();
                let p3 = w3.as_ptr();
                let px = xq.as_ptr();
                while c + 16 <= cols {
                    let xlo = _mm_loadu_si128(px.add(c) as *const __m128i);
                    let xhi = _mm_loadu_si128(px.add(c + 8) as *const __m128i);

                    let v0 = _mm_loadu_si128(p0.add(c) as *const __m128i);
                    a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v0), 8), xlo));
                    a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v0), 8), xhi));

                    let v1 = _mm_loadu_si128(p1.add(c) as *const __m128i);
                    a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v1), 8), xlo));
                    a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v1), 8), xhi));

                    let v2 = _mm_loadu_si128(p2.add(c) as *const __m128i);
                    a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v2), 8), xlo));
                    a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v2), 8), xhi));

                    let v3 = _mm_loadu_si128(p3.add(c) as *const __m128i);
                    a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(zero, v3), 8), xlo));
                    a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(zero, v3), 8), xhi));

                    c += 16;
                }
                #[inline(always)]
                unsafe fn hsum(v: __m128i) -> i32 {
                    unsafe {
                        let t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
                        let t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0b10_11_00_01));
                        _mm_cvtsi128_si32(t)
                    }
                }
                let mut s0 = hsum(a0);
                let mut s1 = hsum(a1);
                let mut s2 = hsum(a2);
                let mut s3 = hsum(a3);
                while c < cols {
                    let xv = *px.add(c) as i32;
                    s0 += (*p0.add(c) as i32) * xv;
                    s1 += (*p1.add(c) as i32) * xv;
                    s2 += (*p2.add(c) as i32) * xv;
                    s3 += (*p3.add(c) as i32) * xv;
                    c += 1;
                }
                return [s0, s1, s2, s3];
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            unsafe {
                let mut a0 = i32x4_splat(0);
                let mut a1 = i32x4_splat(0);
                let mut a2 = i32x4_splat(0);
                let mut a3 = i32x4_splat(0);
                let mut c = 0usize;
                let p0 = w0.as_ptr();
                let p1 = w1.as_ptr();
                let p2 = w2.as_ptr();
                let p3 = w3.as_ptr();
                let px = xq.as_ptr();
                while c + 16 <= cols {
                    let xlo = v128_load(px.add(c) as *const v128);
                    let xhi = v128_load(px.add(c + 8) as *const v128);

                    let v0 = v128_load(p0.add(c) as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v0), xlo));
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v0), xhi));

                    let v1 = v128_load(p1.add(c) as *const v128);
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v1), xlo));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v1), xhi));

                    let v2 = v128_load(p2.add(c) as *const v128);
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v2), xlo));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v2), xhi));

                    let v3 = v128_load(p3.add(c) as *const v128);
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_low_i8x16(v3), xlo));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(v3), xhi));

                    c += 16;
                }
                #[inline(always)]
                fn hsum(v: v128) -> i32 {
                    i32x4_extract_lane::<0>(v)
                        + i32x4_extract_lane::<1>(v)
                        + i32x4_extract_lane::<2>(v)
                        + i32x4_extract_lane::<3>(v)
                }
                let mut s0 = hsum(a0);
                let mut s1 = hsum(a1);
                let mut s2 = hsum(a2);
                let mut s3 = hsum(a3);
                while c < cols {
                    let xv = *px.add(c) as i32;
                    s0 += (*p0.add(c) as i32) * xv;
                    s1 += (*p1.add(c) as i32) * xv;
                    s2 += (*p2.add(c) as i32) * xv;
                    s3 += (*p3.add(c) as i32) * xv;
                    c += 1;
                }
                return [s0, s1, s2, s3];
            }
        }
        #[allow(unreachable_code)]
        {
            let mut a0 = 0i32;
            let mut a1 = 0i32;
            let mut a2 = 0i32;
            let mut a3 = 0i32;
            for c in 0..cols {
                let xv = xq[c] as i32;
                a0 += (w0[c] as i32) * xv;
                a1 += (w1[c] as i32) * xv;
                a2 += (w2[c] as i32) * xv;
                a3 += (w3[c] as i32) * xv;
            }
            [a0, a1, a2, a3]
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_avx2(&self, xq: &[i16], x_sc: f32, out: &mut [f32]) {
        use core::arch::x86_64::*;
        unsafe {
            let cols = self.cols;
            let px = xq.as_ptr();
            let mut r = 0usize;
            #[inline(always)]
            unsafe fn hsum256(v: __m256i) -> i32 {
                unsafe {
                    let lo = _mm256_castsi256_si128(v);
                    let hi = _mm256_extracti128_si256(v, 1);
                    let s = _mm_add_epi32(lo, hi);
                    let t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
                    let t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0b10_11_00_01));
                    _mm_cvtsi128_si32(t)
                }
            }
            while r + 4 <= self.rows {
                let p0 = self.q.as_ptr().add(r * cols);
                let p1 = self.q.as_ptr().add((r + 1) * cols);
                let p2 = self.q.as_ptr().add((r + 2) * cols);
                let p3 = self.q.as_ptr().add((r + 3) * cols);
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                let mut a2 = _mm256_setzero_si256();
                let mut a3 = _mm256_setzero_si256();
                let mut c = 0usize;
                while c + 16 <= cols {
                    let xv = _mm256_loadu_si256(px.add(c) as *const __m256i);
                    let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(c) as *const __m128i));
                    let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(c) as *const __m128i));
                    let w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(c) as *const __m128i));
                    let w3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(c) as *const __m128i));
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(w0, xv));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(w1, xv));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(w2, xv));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(w3, xv));
                    c += 16;
                }
                let mut s0 = hsum256(a0);
                let mut s1 = hsum256(a1);
                let mut s2 = hsum256(a2);
                let mut s3 = hsum256(a3);
                while c < cols {
                    let xv = *px.add(c) as i32;
                    s0 += (*p0.add(c) as i32) * xv;
                    s1 += (*p1.add(c) as i32) * xv;
                    s2 += (*p2.add(c) as i32) * xv;
                    s3 += (*p3.add(c) as i32) * xv;
                    c += 1;
                }
                out[r] = self.b[r] + (s0 as f32) * (self.scales[r] * x_sc);
                out[r + 1] = self.b[r + 1] + (s1 as f32) * (self.scales[r + 1] * x_sc);
                out[r + 2] = self.b[r + 2] + (s2 as f32) * (self.scales[r + 2] * x_sc);
                out[r + 3] = self.b[r + 3] + (s3 as f32) * (self.scales[r + 3] * x_sc);
                r += 4;
            }
            while r < self.rows {
                let wr = &self.q[r * cols..(r + 1) * cols];
                let mut a = 0i32;
                for c in 0..cols {
                    a += (wr[c] as i32) * (xq[c] as i32);
                }
                out[r] = self.b[r] + (a as f32) * (self.scales[r] * x_sc);
                r += 1;
            }
        }
    }

    #[inline]
    fn apply(&self, x: &[f32], x_q: &mut [i16], out: &mut [f32]) {
        let cols = self.cols;
        let x_sc = Self::quantize_input(&x[..cols], &mut x_q[..cols]);
        if x_sc == 0.0 {
            out[..self.rows].copy_from_slice(&self.b);
            return;
        }
        let xq = &x_q[..cols];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                self.apply_avx2(xq, x_sc, out);
            }
            return;
        }
        let mut r = 0usize;
        while r + 4 <= self.rows {
            let w0 = &self.q[r * cols..(r + 1) * cols];
            let w1 = &self.q[(r + 1) * cols..(r + 2) * cols];
            let w2 = &self.q[(r + 2) * cols..(r + 3) * cols];
            let w3 = &self.q[(r + 3) * cols..(r + 4) * cols];
            let [a0, a1, a2, a3] = Self::dot4_i8_i16(w0, w1, w2, w3, xq);
            out[r] = self.b[r] + (a0 as f32) * (self.scales[r] * x_sc);
            out[r + 1] = self.b[r + 1] + (a1 as f32) * (self.scales[r + 1] * x_sc);
            out[r + 2] = self.b[r + 2] + (a2 as f32) * (self.scales[r + 2] * x_sc);
            out[r + 3] = self.b[r + 3] + (a3 as f32) * (self.scales[r + 3] * x_sc);
            r += 4;
        }
        while r < self.rows {
            let wr = &self.q[r * cols..(r + 1) * cols];
            let mut a = 0i32;
            for c in 0..cols {
                a += (wr[c] as i32) * (xq[c] as i32);
            }
            out[r] = self.b[r] + (a as f32) * (self.scales[r] * x_sc);
            r += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct GruWeightsI8 {
    w_ih: QLinearI8,
    w_hh: QLinearI8,
}

#[inline]
fn gru_step_i8(
    w: &GruWeightsI8,
    x: &[f32],
    h: &mut [f32],
    x_q: &mut [i16],
    gi: &mut [f32],
    gh: &mut [f32],
) {
    let d = h.len();
    w.w_ih.apply(x, x_q, gi);
    w.w_hh.apply(h, x_q, gh);
    for c in 0..d {
        let r = sigmoid_f32(gi[c] + gh[c]);
        let z = sigmoid_f32(gi[d + c] + gh[d + c]);
        let n = tanh_f32(gi[2 * d + c] + r * gh[2 * d + c]);
        h[c] = (1.0 - z) * n + z * h[c];
    }
}

#[derive(Clone, Debug)]
struct ConvNeXtBlockWeights {
    dil: usize,
    future_tap: usize,
    dw_w: Vec<f32>, // [d * 7]
    dw_b: Vec<f32>, // [d]
    ln: LayerNorm,
    pw1: QLinearI8, // d -> h
    pw2: QLinearI8, // h -> d
    gamma: Vec<f32>, // [d]
}

#[derive(Clone, Debug)]
pub(crate) struct Chcv5Weights {
    /// True for `CHCV0006`: bypasses embedded `CHCV0004` WOLA at 48 kHz (`raw FDTD -> S1 -> S2`),
    /// keeping embedded `CHCV0004` strictly as the non-48 kHz (`16..96 kHz`) fallback.
    pub(crate) direct_48k: bool,
    pub(crate) kaiser_lp: [f32; KAISER_TAPS],
    mel_fb: Vec<f32>, // [100 * 513]
    mel_ranges: [(usize, usize); N_MELS],

    // Stage 1: CausalMelV5
    pub(crate) d1: usize,
    pub(crate) h1: usize,
    pub(crate) n_cond: usize,
    pub(crate) la_s1: usize,
    pub(crate) mel_min: f32,
    fstem1_c1_w: Vec<f32>, // [12 * 5]
    fstem1_c1_b: Vec<f32>, // [12]
    fstem1_c2_w: Vec<f32>, // [2 * 12 * 5]
    fstem1_c2_b: Vec<f32>, // [2]
    s1_in_conv: QLinearI8, // d1 x (5 * 327)
    s1_in_ln: LayerNorm,
    s1_gru0: GruWeightsI8,
    s1_gru1: GruWeightsI8,
    s1_blocks: Vec<ConvNeXtBlockWeights>,
    s1_out_ln: LayerNorm,
    s1_out_proj: QLinearI8, // 100 x d1

    // Stage 2: ColdStartCausalVocosS2 / StreamingSymVocosS2
    pub(crate) d2: usize,
    pub(crate) h2: usize,
    pub(crate) la_s2: usize,
    pub(crate) ft_embed: usize,
    s2_embed: QLinearI8, // d2 x (7 * 100)
    s2_norm_in: LayerNorm,
    s2_blocks: Vec<ConvNeXtBlockWeights>,
    s2_norm_out: LayerNorm,
    s2_head: QLinearI8, // 1026 x d2

    // Optional CHCV0007 causal Mel DCT formant/harmonic & 1-frame dt sharpening
    mel_sharp_enabled: bool,
    dct_mat: Vec<f32>, // [100 * 100] when enabled, empty otherwise
    dt_sharp: f32,
}

fn build_dct_boost_matrix(bf: f32, bh: f32) -> Vec<f32> {
    let n = N_MELS;
    let s0 = sqrt(1.0 / (n as f64));
    let sk = sqrt(2.0 / (n as f64));
    let mut d = vec![0.0f64; n * n];
    for k in 0..n {
        let sc = if k == 0 { s0 } else { sk };
        for i in 0..n {
            d[k * n + i] = sc * cos(PI * (k as f64) * ((i as f64) + 0.5) / (n as f64));
        }
    }
    let mut g = [1.0f64; N_MELS];
    for v in &mut g[14..28] {
        *v = bf as f64;
    }
    for v in &mut g[28..] {
        *v = bh as f64;
    }
    // M = D^T * diag(g) * D
    let mut m = vec![0.0f32; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += d[k * n + r] * g[k] * d[k * n + c];
            }
            m[r * n + c] = acc as f32;
        }
    }
    m
}

impl Chcv5Weights {
    pub(crate) fn parse_after_v4(
        r: &mut Reader<'_>,
        direct_48k: bool,
        is_v7: bool,
    ) -> Result<Self, String> {
        let k_len = r.u16()? as usize;
        if k_len != KAISER_TAPS {
            return Err(format!("CHCV0005 unsupported kaiser_len={k_len} (want {KAISER_TAPS})"));
        }
        let k_vec = r.f32_vec(KAISER_TAPS)?;
        let mut kaiser_lp = [0.0f32; KAISER_TAPS];
        kaiser_lp.copy_from_slice(&k_vec);

        let n_mels = r.u16()? as usize;
        let n_bins = r.u16()? as usize;
        if n_mels != N_MELS || n_bins != N_BINS_24 {
            return Err(format!("CHCV0005 unsupported mel shape ({n_mels},{n_bins})"));
        }
        let mel_fb = r.f32_vec(N_MELS * N_BINS_24)?;
        let mut mel_ranges = [(0usize, 0usize); N_MELS];
        for m in 0..N_MELS {
            let row = &mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut lo = N_BINS_24;
            let mut hi = 0usize;
            for (b, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    if lo == N_BINS_24 {
                        lo = b;
                    }
                    hi = b + 1;
                }
            }
            if lo < hi {
                mel_ranges[m] = (lo, hi);
            }
        }

        // Stage 1
        let d1 = r.u16()? as usize;
        let h1 = r.u16()? as usize;
        let n_b1 = r.u16()? as usize;
        let n_cond = r.u16()? as usize;
        let la_s1 = r.u16()? as usize;
        let mel_min = r.f32()?;
        let mut dils1 = Vec::with_capacity(n_b1);
        for _ in 0..n_b1 {
            dils1.push(r.u16()? as usize);
        }
        let mut ftaps1 = Vec::with_capacity(n_b1);
        for _ in 0..n_b1 {
            ftaps1.push(r.u16()? as usize);
        }
        if d1 == 0 || h1 == 0 || n_cond != 27 {
            return Err(format!("CHCV0005 invalid S1 dims d1={d1} h1={h1} n_cond={n_cond}"));
        }

        let fstem1_c1_w = r.f32_vec(12 * 5)?;
        let fstem1_c1_b = r.f32_vec(12)?;
        let fstem1_c2_w = r.f32_vec(2 * 12 * 5)?;
        let fstem1_c2_b = r.f32_vec(2)?;

        let s1_in_conv = QLinearI8::parse(r, d1, 5 * (300 + n_cond))?;
        let s1_in_ln = r.layer_norm(d1)?;
        let s1_gru0 = GruWeightsI8 {
            w_ih: QLinearI8::parse(r, 3 * d1, d1)?,
            w_hh: QLinearI8::parse(r, 3 * d1, d1)?,
        };
        let s1_gru1 = GruWeightsI8 {
            w_ih: QLinearI8::parse(r, 3 * d1, d1)?,
            w_hh: QLinearI8::parse(r, 3 * d1, d1)?,
        };

        let mut s1_blocks = Vec::with_capacity(n_b1);
        for bi in 0..n_b1 {
            let dw_w = r.f32_vec(d1 * 7)?;
            let dw_b = r.f32_vec(d1)?;
            let ln = r.layer_norm(d1)?;
            let pw1 = QLinearI8::parse(r, h1, d1)?;
            let pw2 = QLinearI8::parse(r, d1, h1)?;
            let gamma = r.f32_vec(d1)?;
            s1_blocks.push(ConvNeXtBlockWeights {
                dil: dils1[bi],
                future_tap: ftaps1[bi],
                dw_w,
                dw_b,
                ln,
                pw1,
                pw2,
                gamma,
            });
        }
        let s1_out_ln = r.layer_norm(d1)?;
        let s1_out_proj = QLinearI8::parse(r, N_MELS, d1)?;

        // Stage 2
        let d2 = r.u16()? as usize;
        let h2 = r.u16()? as usize;
        let n_b2 = r.u16()? as usize;
        let la_s2 = r.u16()? as usize;
        let ft_embed = if is_v7 { r.u16()? as usize } else { 0 };
        let mut ftaps2 = Vec::with_capacity(n_b2);
        for _ in 0..n_b2 {
            ftaps2.push(r.u16()? as usize);
        }
        if d2 == 0 || h2 == 0 || ft_embed > 3 {
            return Err(format!("CHCV0005 invalid S2 dims d2={d2} h2={h2} ft_embed={ft_embed}"));
        }
        let s2_embed = QLinearI8::parse(r, d2, 7 * N_MELS)?;
        let s2_norm_in = r.layer_norm(d2)?;
        let mut s2_blocks = Vec::with_capacity(n_b2);
        for bi in 0..n_b2 {
            let dw_w = r.f32_vec(d2 * 7)?;
            let dw_b = r.f32_vec(d2)?;
            let ln = r.layer_norm(d2)?;
            let pw1 = QLinearI8::parse(r, h2, d2)?;
            let pw2 = QLinearI8::parse(r, d2, h2)?;
            let gamma = r.f32_vec(d2)?;
            s2_blocks.push(ConvNeXtBlockWeights {
                dil: 1,
                future_tap: ftaps2[bi],
                dw_w,
                dw_b,
                ln,
                pw1,
                pw2,
                gamma,
            });
        }
        let s2_norm_out = r.layer_norm(d2)?;
        let s2_head = QLinearI8::parse(r, N_BINS_24 * 2, d2)?;

        let (mel_sharp_enabled, dct_mat, dt_sharp) = if is_v7 {
            let bf = r.f32()?;
            let bh = r.f32()?;
            let dt = r.f32()?;
            let on = (bf - 1.0).abs() > 1e-4 || (bh - 1.0).abs() > 1e-4 || dt.abs() > 1e-4;
            let mat = if on { build_dct_boost_matrix(bf, bh) } else { Vec::new() };
            (on, mat, dt)
        } else {
            (false, Vec::new(), 0.0)
        };

        Ok(Self {
            direct_48k,
            kaiser_lp,
            mel_fb,
            mel_ranges,
            d1,
            h1,
            n_cond,
            la_s1,
            mel_min,
            fstem1_c1_w,
            fstem1_c1_b,
            fstem1_c2_w,
            fstem1_c2_b,
            s1_in_conv,
            s1_in_ln,
            s1_gru0,
            s1_gru1,
            s1_blocks,
            s1_out_ln,
            s1_out_proj,
            d2,
            h2,
            la_s2,
            ft_embed,
            s2_embed,
            s2_norm_in,
            s2_blocks,
            s2_norm_out,
            s2_head,
            mel_sharp_enabled,
            dct_mat,
            dt_sharp,
        })
    }
}

#[derive(Clone, Debug)]
struct ConvNeXtBlockState {
    hist: Vec<f32>, // [slots * d]
    slots: usize,
    pos: usize,
    seen: usize,
}

impl ConvNeXtBlockState {
    fn new(d: usize, dil: usize) -> Self {
        let slots = 6 * dil + 1;
        Self { hist: vec![0.0; slots * d], slots, pos: 0, seen: 0 }
    }

    fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
        self.seen = 0;
    }

    fn step(
        &mut self,
        blk: &ConvNeXtBlockWeights,
        x: &mut [f32],
        x_q: &mut [i16],
        dw_out: &mut [f32],
        ln_out: &mut [f32],
        pw_buf: &mut [f32],
        pw2_out: &mut [f32],
    ) -> bool {
        let d = x.len();
        let slots = self.slots;
        let cur_slot = self.pos;
        self.hist[cur_slot * d..(cur_slot + 1) * d].copy_from_slice(x);
        self.pos = (cur_slot + 1) % slots;
        self.seen += 1;

        let ft = blk.future_tap;
        if ft > 0 && self.seen <= ft {
            return false;
        }

        let dil = blk.dil;
        for c in 0..d {
            let mut acc = blk.dw_b[c];
            let kw = &blk.dw_w[c * 7..(c + 1) * 7];
            for ki in 0..7 {
                let lag = (6 - ki) * dil;
                let slot = (cur_slot + slots - lag) % slots;
                acc += kw[ki] * self.hist[slot * d + c];
            }
            dw_out[c] = acc;
        }
        layer_norm_eps6(&blk.ln, dw_out, ln_out);
        blk.pw1.apply(ln_out, x_q, pw_buf);
        for v in pw_buf.iter_mut() {
            *v = gelu_tanh_f32(*v);
        }
        blk.pw2.apply(pw_buf, x_q, pw2_out);

        if ft > 0 {
            let prev_slot = (cur_slot + slots - ft) % slots;
            let res = &self.hist[prev_slot * d..(prev_slot + 1) * d];
            for c in 0..d {
                x[c] = res[c] + pw2_out[c] * blk.gamma[c];
            }
        } else {
            for c in 0..d {
                x[c] += pw2_out[c] * blk.gamma[c];
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Chcv5State {
    // 48 kHz halfband Kaiser split & upsample
    lp_in_ring: [f64; KAISER_TAPS],
    lp_in_pos: usize,
    up_ring: [f64; KAISER_TAPS],
    up_pos: usize,
    hi_delay_ring: Vec<f64>,
    hi_delay_pos: usize,
    sample_48: u64,
    last_y24: f64,

    // 24 kHz STFT / iSTFT
    fft24: Fft,
    hann24: Vec<f64>,
    in24_ring: Vec<f64>,
    in24_pos: usize,
    out24_ring: Vec<f64>,
    out24_pos: usize,
    hop24_count: usize,
    fft24_re: Vec<f64>,
    fft24_im: Vec<f64>,
    mag24: Vec<f32>,
    mel_in: Vec<f32>,
    cond_27: Vec<f32>,
    span_cursor_24: usize,

    // Shared int8 activation quantization scratch (max col width across S1/S2)
    q_scratch: Vec<i16>,

    // Stage 1 state & scratch
    s1_fstem_h1: Vec<f32>,  // [12 * 100]
    s1_u_ring: Vec<f32>,    // [5 * 327]
    s1_u_pos: usize,
    s1_u_seen: usize,
    s1_in_flat: Vec<f32>,   // [5 * 327]
    s1_mel_delay: Vec<f32>, // [(la_s1 + 1) * 100]
    s1_mel_dpos: usize,
    s1_md_cur: usize,
    s1_h0: Vec<f32>,
    s1_h: Vec<f32>,
    s1_gru_h0: Vec<f32>,
    s1_gru_h1: Vec<f32>,
    s1_gru_gi: Vec<f32>,
    s1_gru_gh: Vec<f32>,
    s1_dw_out: Vec<f32>,
    s1_ln_out: Vec<f32>,
    s1_pw_buf: Vec<f32>,
    s1_pw2_out: Vec<f32>,
    s1_blocks: Vec<ConvNeXtBlockState>,
    s1_delta: Vec<f32>,
    s1_mc: Vec<f32>,
    s1_mc_sharp: Vec<f32>,
    s1_mc_prev: Vec<f32>,
    s1_mc_has_prev: bool,

    // Stage 2 state & scratch
    s2_emb_ring: Vec<f32>, // [7 * 100]
    s2_emb_pos: usize,
    s2_emb_seen: usize,
    s2_emb_flat: Vec<f32>, // [7 * 100]
    s2_h: Vec<f32>,
    s2_dw_out: Vec<f32>,
    s2_ln_out: Vec<f32>,
    s2_pw_buf: Vec<f32>,
    s2_pw2_out: Vec<f32>,
    s2_blocks: Vec<ConvNeXtBlockState>,
    s2_head_out: Vec<f32>,
    /// True when Stage 1 emitted a frame at `hop24_count == 0` waiting for Stage 2's spread quanta.
    pending_s2: bool,
}

impl Chcv5State {
    pub(crate) fn new(w: &Chcv5Weights) -> Self {
        let mut hann24 = vec![0.0f64; N_FFT_24];
        for (i, v) in hann24.iter_mut().enumerate() {
            *v = 0.5 * (1.0 - cos((2.0 * PI * i as f64) / (N_FFT_24 as f64)));
        }

        let la_tot = w.la_s1 + w.la_s2;
        // +HOP_24 matches the 1-hop (4-quantum) pipeline spread across AudioWorklet 128-sample blocks.
        let d_24 = 511 + la_tot * HOP_24 + 512 + HOP_24;
        let d_hi_48 = 2 * d_24 + KAISER_HALF;

        let s1_blocks = w.s1_blocks.iter().map(|b| ConvNeXtBlockState::new(w.d1, b.dil)).collect();
        let s2_blocks = w.s2_blocks.iter().map(|b| ConvNeXtBlockState::new(w.d2, b.dil)).collect();
        let max_cols = (5 * (300 + w.n_cond)).max(w.h1).max(w.h2).max(7 * N_MELS).max(w.d1).max(w.d2);

        Self {
            lp_in_ring: [0.0; KAISER_TAPS],
            lp_in_pos: 0,
            up_ring: [0.0; KAISER_TAPS],
            up_pos: 0,
            hi_delay_ring: vec![0.0; d_hi_48],
            hi_delay_pos: 0,
            sample_48: 0,
            last_y24: 0.0,

            fft24: Fft::new(N_FFT_24),
            hann24,
            in24_ring: vec![0.0; N_FFT_24],
            in24_pos: 0,
            out24_ring: vec![0.0; OUT24_RING],
            out24_pos: 0,
            hop24_count: 0,
            fft24_re: vec![0.0; N_FFT_24],
            fft24_im: vec![0.0; N_FFT_24],
            mag24: vec![0.0; N_BINS_24],
            mel_in: vec![0.0; N_MELS],
            cond_27: vec![0.0; 27],
            span_cursor_24: 0,

            q_scratch: vec![0i16; max_cols],

            s1_fstem_h1: vec![0.0; 12 * N_MELS],
            s1_u_ring: vec![0.0; 5 * (300 + w.n_cond)],
            s1_u_pos: 0,
            s1_u_seen: 0,
            s1_in_flat: vec![0.0; 5 * (300 + w.n_cond)],
            s1_mel_delay: vec![0.0; (w.la_s1 + 1) * N_MELS],
            s1_mel_dpos: 0,
            s1_md_cur: 0,
            s1_h0: vec![0.0; w.d1],
            s1_h: vec![0.0; w.d1],
            s1_gru_h0: vec![0.0; w.d1],
            s1_gru_h1: vec![0.0; w.d1],
            s1_gru_gi: vec![0.0; 3 * w.d1],
            s1_gru_gh: vec![0.0; 3 * w.d1],
            s1_dw_out: vec![0.0; w.d1],
            s1_ln_out: vec![0.0; w.d1],
            s1_pw_buf: vec![0.0; w.h1],
            s1_pw2_out: vec![0.0; w.d1],
            s1_blocks,
            s1_delta: vec![0.0; N_MELS],
            s1_mc: vec![0.0; N_MELS],
            s1_mc_sharp: vec![0.0; N_MELS],
            s1_mc_prev: vec![0.0; N_MELS],
            s1_mc_has_prev: false,

            s2_emb_ring: vec![0.0; 7 * N_MELS],
            s2_emb_pos: 0,
            s2_emb_seen: 0,
            s2_emb_flat: vec![0.0; 7 * N_MELS],
            s2_h: vec![0.0; w.d2],
            s2_dw_out: vec![0.0; w.d2],
            s2_ln_out: vec![0.0; w.d2],
            s2_pw_buf: vec![0.0; w.h2],
            s2_pw2_out: vec![0.0; w.d2],
            s2_blocks,
            s2_head_out: vec![0.0; N_BINS_24 * 2],
            pending_s2: false,
        }
    }

    pub(crate) fn latency_samples_48k(&self) -> usize {
        KAISER_HALF + self.hi_delay_ring.len()
    }

    pub(crate) fn reset(&mut self) {
        self.lp_in_ring.fill(0.0);
        self.lp_in_pos = 0;
        self.up_ring.fill(0.0);
        self.up_pos = 0;
        self.hi_delay_ring.fill(0.0);
        self.hi_delay_pos = 0;
        self.sample_48 = 0;
        self.last_y24 = 0.0;

        self.in24_ring.fill(0.0);
        self.in24_pos = 0;
        self.out24_ring.fill(0.0);
        self.out24_pos = 0;
        self.hop24_count = 0;
        self.span_cursor_24 = 0;

        self.s1_u_ring.fill(0.0);
        self.s1_u_pos = 0;
        self.s1_u_seen = 0;
        self.s1_mel_delay.fill(0.0);
        self.s1_mel_dpos = 0;
        self.s1_md_cur = 0;
        self.s1_gru_h0.fill(0.0);
        self.s1_gru_h1.fill(0.0);
        for b in &mut self.s1_blocks {
            b.reset();
        }

        self.s1_mc_sharp.fill(0.0);
        self.s1_mc_prev.fill(0.0);
        self.s1_mc_has_prev = false;

        self.s2_emb_ring.fill(0.0);
        self.s2_emb_pos = 0;
        self.s2_emb_seen = 0;
        for b in &mut self.s2_blocks {
            b.reset();
        }
        self.pending_s2 = false;
    }

    pub(crate) fn reset_span_cursor(&mut self) {
        self.span_cursor_24 = 0;
    }

    #[inline]
    pub(crate) fn step_48k(
        &mut self,
        w: &Chcv5Weights,
        y_v4: f64,
        t_v4_sec: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        emo_intensity: f32,
        text_spans: &[[f64; 17]],
    ) -> f64 {
        let is_fem = voice_cond[0] > 0.0;
        let (in_gain, air_gain) = if w.direct_48k {
            if is_fem { (V6_IN_GAIN_FEMALE, V6_AIR_GAIN_FEMALE) } else { (V6_IN_GAIN_MALE, V6_AIR_GAIN_MALE) }
        } else if is_fem {
            (V5_IN_GAIN_FEMALE, 1.0)
        } else {
            (V5_IN_GAIN_MALE, 1.0)
        };
        let x_in = y_v4 * in_gain;

        // 1. 49-tap Kaiser halfband lowpass + exact complementary highpass
        let lp_pos = self.lp_in_pos;
        self.lp_in_ring[lp_pos] = x_in;
        let mut x_lp = 0.0f64;
        for j in 0..KAISER_TAPS {
            let idx = (lp_pos + KAISER_TAPS - j) % KAISER_TAPS;
            x_lp += (w.kaiser_lp[j] as f64) * self.lp_in_ring[idx];
        }
        let center_idx = (lp_pos + KAISER_TAPS - KAISER_HALF) % KAISER_TAPS;
        let x_hi = self.lp_in_ring[center_idx] - x_lp;
        self.lp_in_pos = (lp_pos + 1) % KAISER_TAPS;

        // Push `x_hi` into delay-matched ring, pop aligned `x_hi_del`
        let x_hi_del = self.hi_delay_ring[self.hi_delay_pos];
        self.hi_delay_ring[self.hi_delay_pos] = x_hi;
        self.hi_delay_pos += 1;
        if self.hi_delay_pos == self.hi_delay_ring.len() {
            self.hi_delay_pos = 0;
        }

        // 2. Decimate 2:1 -> 24 kHz Vocos pipeline on even samples; zero-stuff 2:1 upsample
        let is_even = (self.sample_48 & 1) == 0;
        self.sample_48 += 1;
        let up_in = if is_even {
            let y24 = self.step_24k(
                w,
                x_lp,
                t_v4_sec - (KAISER_HALF as f64) / 48_000.0,
                voice_cond,
                emo_id,
                text_spans,
            );
            self.last_y24 = y24;
            2.0 * y24
        } else {
            0.0
        };

        // 3. 49-tap Kaiser 24->48 kHz reconstruction lowpass
        let up_pos = self.up_pos;
        self.up_ring[up_pos] = up_in;
        let mut y_lp = 0.0f64;
        for j in 0..KAISER_TAPS {
            let idx = (up_pos + KAISER_TAPS - j) % KAISER_TAPS;
            y_lp += (w.kaiser_lp[j] as f64) * self.up_ring[idx];
        }
        self.up_pos = (up_pos + 1) % KAISER_TAPS;

        let emo_gain = if emo_id == 0 || emo_intensity <= 1e-4 {
            1.0
        } else {
            pow(
                V5_EMO_OUT_GAIN[(emo_id as usize).min(4)],
                (emo_intensity as f64).clamp(0.0, 1.5),
            )
        };
        (y_lp + x_hi_del * air_gain) * (emo_gain / in_gain)
    }

    fn step_24k(
        &mut self,
        w: &Chcv5Weights,
        x24: f64,
        t_x24_sec: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        text_spans: &[[f64; 17]],
    ) -> f64 {
        self.in24_ring[self.in24_pos] = x24;
        self.in24_pos = (self.in24_pos + 1) % N_FFT_24;
        self.hop24_count += 1;
        // Spread the full Stage 1 + Stage 2 hop evenly across all 4 WebAudio 128-sample
        // (64 @ 24 kHz) quanta so every single quantum stays well below the 2.667 ms deadline:
        //   hop=256->0: FFT + Mel + FStem + s1_in_conv + 2*GRU + s1_blocks[0..s1_mid]
        //   hop=64:     s1_blocks[s1_mid..] + s1_out_proj + DCT + s2_embed + s2_blocks[0..s1_end]
        //   hop=128:    s2_blocks[s1_end..s2_end]
        //   hop=192:    s2_blocks[s2_end..] + s2_head + iSTFT + OLA
        let s1_mid = w.s1_blocks.len() / 2;
        if self.hop24_count == HOP_24 {
            self.hop24_count = 0;
            let t_frame = (t_x24_sec - 511.0 / 24_000.0).max(0.0);
            self.pending_s2 = self.run_stage1_part1(w, t_frame, voice_cond, emo_id, text_spans, s1_mid);
        } else if self.pending_s2 {
            let n_blk = w.s2_blocks.len();
            let (s1_end, s2_end) = if w.d2 >= 448 && n_blk == 8 {
                (1, 5)
            } else {
                (n_blk / 3, (2 * n_blk) / 3)
            };
            if self.hop24_count == 64 {
                self.pending_s2 = self.run_stage1_part2(w, s1_mid) && self.run_stage2_part1(w, s1_end);
            } else if self.hop24_count == 128 {
                self.pending_s2 = self.run_stage2_blocks(w, s1_end, s2_end);
            } else if self.hop24_count == 192 {
                self.run_stage2_finish_and_ola(w, s2_end);
                self.pending_s2 = false;
            }
        }
        let y = self.out24_ring[self.out24_pos];
        self.out24_ring[self.out24_pos] = 0.0;
        self.out24_pos = (self.out24_pos + 1) % OUT24_RING;
        y
    }

    fn run_stage1_part1(
        &mut self,
        w: &Chcv5Weights,
        t_frame: f64,
        voice_cond: &[f32; 6],
        emo_id: u8,
        text_spans: &[[f64; 17]],
        s1_mid: usize,
    ) -> bool {
        // 1. Centered 1024-pt periodic-Hann FFT + magnitude
        for i in 0..N_FFT_24 {
            let idx = (self.in24_pos + i) % N_FFT_24;
            self.fft24_re[i] = self.in24_ring[idx] * self.hann24[i];
        }
        self.fft24_im.fill(0.0);
        self.fft24.transform(&mut self.fft24_re, &mut self.fft24_im);
        for b in 0..N_BINS_24 {
            let re = self.fft24_re[b];
            let im = self.fft24_im[b];
            self.mag24[b] = sqrt(re * re + im * im) as f32;
        }

        // 2. Exact Vocos-24k 100-bin safe_log Mel (clamped at 1e-7)
        for m in 0..N_MELS {
            let (lo, hi) = w.mel_ranges[m];
            let row = &w.mel_fb[m * N_BINS_24..(m + 1) * N_BINS_24];
            let mut acc = 0.0f32;
            for b in lo..hi {
                acc += row[b] * self.mag24[b];
            }
            let val = ln((acc as f64).max(1e-7)) as f32;
            self.mel_in[m] = if val < w.mel_min { w.mel_min } else { val };
        }

        // 3. Pack 27-ch conditioning (`voice[6] + emo[5] + span[16]`).
        // `CausalMelV5` was trained strictly on neutral-conditioned clips (`cond_27[6] = 1.0`);
        // lighting up untrained emotion slots `cond_27[7..10]` hits OOD weights and crushes
        // Happy/Surprise loudness by 6-7 dB. Keep `CausalMelV5` on its trained neutral slot
        // while `HumanVoice` + `CHCV0004` carry the full physical emotional F0, effort, and timbre.
        let _ = emo_id;
        self.cond_27.fill(0.0);
        self.cond_27[0..6].copy_from_slice(voice_cond);
        self.cond_27[6] = 1.0;
        while self.span_cursor_24 < text_spans.len() && text_spans[self.span_cursor_24][1] <= t_frame {
            self.span_cursor_24 += 1;
        }
        if self.span_cursor_24 < text_spans.len() {
            let sp = text_spans[self.span_cursor_24];
            if t_frame >= sp[0] && t_frame <= sp[1] {
                for i in 0..15 {
                    self.cond_27[11 + i] = sp[2 + i] as f32;
                }
                let prog = ((t_frame - sp[0]) / (sp[1] - sp[0]).max(0.01)) as f32;
                self.cond_27[26] = prog.clamp(0.0, 1.0);
            }
        }

        // 4. Stage 1 (`CausalMelV5`)
        let u_dim = 300 + w.n_cond;
        let u_slot = self.s1_u_pos;
        let u_base = u_slot * u_dim;

        for f in 0..N_MELS {
            self.s1_u_ring[u_base + 200 + f] = (self.mel_in[f] + 4.5) * 0.25;
        }
        for c in 0..12 {
            let kw = &w.fstem1_c1_w[c * 5..(c + 1) * 5];
            let bias = w.fstem1_c1_b[c];
            for f in 0..N_MELS {
                let mut acc = bias;
                for k in 0..5 {
                    let fi = f as isize + k as isize - 2;
                    if fi >= 0 && (fi as usize) < N_MELS {
                        acc += kw[k] * self.s1_u_ring[u_base + 200 + fi as usize];
                    }
                }
                self.s1_fstem_h1[c * N_MELS + f] = silu_f32(acc);
            }
        }
        for oc in 0..2 {
            let bias = w.fstem1_c2_b[oc];
            for f in 0..N_MELS {
                let mut acc = bias;
                for ic in 0..12 {
                    let kw = &w.fstem1_c2_w[(oc * 12 + ic) * 5..(oc * 12 + ic + 1) * 5];
                    for k in 0..5 {
                        let fi = f as isize + k as isize - 2;
                        if fi >= 0 && (fi as usize) < N_MELS {
                            acc += kw[k] * self.s1_fstem_h1[ic * N_MELS + fi as usize];
                        }
                    }
                }
                self.s1_u_ring[u_base + oc * N_MELS + f] = acc;
            }
        }
        self.s1_u_ring[u_base + 300..u_base + u_dim].copy_from_slice(&self.cond_27);

        let md_slots = w.la_s1 + 1;
        let md_cur = self.s1_mel_dpos;
        self.s1_mel_delay[md_cur * N_MELS..(md_cur + 1) * N_MELS].copy_from_slice(&self.mel_in);
        self.s1_mel_dpos = (md_cur + 1) % md_slots;
        self.s1_md_cur = md_cur;

        self.s1_u_pos = (u_slot + 1) % 5;
        self.s1_u_seen += 1;
        if self.s1_u_seen < 3 {
            return false;
        }

        for t in 0..5 {
            let slot = (u_slot + 1 + t) % 5;
            let src = &self.s1_u_ring[slot * u_dim..(slot + 1) * u_dim];
            self.s1_in_flat[t * u_dim..(t + 1) * u_dim].copy_from_slice(src);
        }
        w.s1_in_conv.apply(&self.s1_in_flat, &mut self.q_scratch, &mut self.s1_dw_out);
        layer_norm_eps6(&w.s1_in_ln, &self.s1_dw_out, &mut self.s1_h0);

        gru_step_i8(
            &w.s1_gru0,
            &self.s1_h0,
            &mut self.s1_gru_h0,
            &mut self.q_scratch,
            &mut self.s1_gru_gi,
            &mut self.s1_gru_gh,
        );
        gru_step_i8(
            &w.s1_gru1,
            &self.s1_gru_h0,
            &mut self.s1_gru_h1,
            &mut self.q_scratch,
            &mut self.s1_gru_gi,
            &mut self.s1_gru_gh,
        );
        for c in 0..w.d1 {
            self.s1_h[c] = self.s1_h0[c] + self.s1_gru_h1[c];
        }

        for bi in 0..s1_mid {
            let blk = &w.s1_blocks[bi];
            if !self.s1_blocks[bi].step(
                blk,
                &mut self.s1_h,
                &mut self.q_scratch,
                &mut self.s1_dw_out,
                &mut self.s1_ln_out,
                &mut self.s1_pw_buf,
                &mut self.s1_pw2_out,
            ) {
                return false;
            }
        }
        true
    }

    fn run_stage1_part2(&mut self, w: &Chcv5Weights, s1_mid: usize) -> bool {
        for bi in s1_mid..w.s1_blocks.len() {
            let blk = &w.s1_blocks[bi];
            if !self.s1_blocks[bi].step(
                blk,
                &mut self.s1_h,
                &mut self.q_scratch,
                &mut self.s1_dw_out,
                &mut self.s1_ln_out,
                &mut self.s1_pw_buf,
                &mut self.s1_pw2_out,
            ) {
                return false;
            }
        }

        layer_norm_eps6(&w.s1_out_ln, &self.s1_h, &mut self.s1_ln_out);
        w.s1_out_proj.apply(&self.s1_ln_out, &mut self.q_scratch, &mut self.s1_delta);
        let md_slots = w.la_s1 + 1;
        let md_old = (self.s1_md_cur + md_slots - w.la_s1) % md_slots;
        let mc_base = &self.s1_mel_delay[md_old * N_MELS..(md_old + 1) * N_MELS];
        for m in 0..N_MELS {
            self.s1_mc[m] = (mc_base[m] + self.s1_delta[m] * 4.0).clamp(w.mel_min, 5.0);
        }
        if w.mel_sharp_enabled {
            for r in 0..N_MELS {
                let row = &w.dct_mat[r * N_MELS..(r + 1) * N_MELS];
                let mut acc = 0.0f32;
                for c in 0..N_MELS {
                    acc += row[c] * self.s1_mc[c];
                }
                self.s1_mc_sharp[r] = acc;
            }
            let dt_a = w.dt_sharp;
            if self.s1_mc_has_prev {
                for m in 0..N_MELS {
                    let y = self.s1_mc_sharp[m];
                    let out = y + dt_a * (y - self.s1_mc_prev[m]);
                    self.s1_mc_prev[m] = y;
                    self.s1_mc[m] = out.clamp(w.mel_min, 4.8);
                }
            } else {
                for m in 0..N_MELS {
                    let y = self.s1_mc_sharp[m];
                    self.s1_mc_prev[m] = y;
                    self.s1_mc[m] = y.clamp(w.mel_min, 4.8);
                }
                self.s1_mc_has_prev = true;
            }
        }
        true
    }

    fn run_stage2_part1(&mut self, w: &Chcv5Weights, blk_end: usize) -> bool {
        let e_slot = self.s2_emb_pos;
        self.s2_emb_ring[e_slot * N_MELS..(e_slot + 1) * N_MELS].copy_from_slice(&self.s1_mc);
        self.s2_emb_pos = (e_slot + 1) % 7;
        self.s2_emb_seen += 1;
        if w.ft_embed > 0 && self.s2_emb_seen <= w.ft_embed {
            return false;
        }
        for t in 0..7 {
            let slot = (e_slot + 1 + t) % 7;
            let src = &self.s2_emb_ring[slot * N_MELS..(slot + 1) * N_MELS];
            self.s2_emb_flat[t * N_MELS..(t + 1) * N_MELS].copy_from_slice(src);
        }
        w.s2_embed.apply(&self.s2_emb_flat, &mut self.q_scratch, &mut self.s2_dw_out);
        layer_norm_eps6(&w.s2_norm_in, &self.s2_dw_out, &mut self.s2_h);
        self.run_stage2_blocks(w, 0, blk_end)
    }

    fn run_stage2_blocks(&mut self, w: &Chcv5Weights, start: usize, end: usize) -> bool {
        for bi in start..end {
            let blk = &w.s2_blocks[bi];
            if !self.s2_blocks[bi].step(
                blk,
                &mut self.s2_h,
                &mut self.q_scratch,
                &mut self.s2_dw_out,
                &mut self.s2_ln_out,
                &mut self.s2_pw_buf,
                &mut self.s2_pw2_out,
            ) {
                return false;
            }
        }
        true
    }

    fn run_stage2_finish_and_ola(&mut self, w: &Chcv5Weights, start: usize) {
        if !self.run_stage2_blocks(w, start, w.s2_blocks.len()) {
            return;
        }
        layer_norm_eps6(&w.s2_norm_out, &self.s2_h, &mut self.s2_ln_out);
        w.s2_head.apply(&self.s2_ln_out, &mut self.q_scratch, &mut self.s2_head_out);

        // Complex STFT -> 1024-pt inverse FFT -> periodic-Hann OLA (/ 1.5),
        // written at +64 samples (start of next hop = exact +HOP_24 pipeline latency).
        for b in 0..N_BINS_24 {
            let m_raw = self.s2_head_out[b].clamp(-14.0, 4.60517) as f64;
            let p_raw = self.s2_head_out[N_BINS_24 + b] as f64;
            let mag = exp(m_raw).min(100.0);
            self.fft24_re[b] = mag * cos(p_raw);
            self.fft24_im[b] = if b == 0 || b == N_BINS_24 - 1 { 0.0 } else { -(mag * sin(p_raw)) };
        }
        for b in N_BINS_24..N_FFT_24 {
            let mirror = N_FFT_24 - b;
            self.fft24_re[b] = self.fft24_re[mirror];
            self.fft24_im[b] = -self.fft24_im[mirror];
        }
        self.fft24.transform(&mut self.fft24_re, &mut self.fft24_im);
        let scale = 1.0 / ((N_FFT_24 as f64) * 1.5);
        let write_base = (self.out24_pos + (HOP_24 - 192)) % OUT24_RING;
        for i in 0..N_FFT_24 {
            let idx = (write_base + i) % OUT24_RING;
            self.out24_ring[idx] += self.fft24_re[i] * self.hann24[i] * scale;
        }
    }
}
