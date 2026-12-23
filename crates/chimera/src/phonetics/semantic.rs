//! Pure-Rust INT8 Factorized-Embedding Distilled Semantic Encoder (`CHSM0001`).
//!
//! Replaces the 8-dim hand-crafted POS semantic vector with a 64-dim word-level contextual
//! semantic representation distilled from `DeBERTa-v3-large` (~8.2M params, ~6.5 MB gzipped):
//!   - Case- & punctuation-preserving 8,192 BPE tokenizer (`▁` word-start, exact word spans)
//!   - 6-dim orthographic cues (`is_all_caps, is_title, is_w_start, is_w_end, is_punct, w_len`)
//!   - Factorized INT8 embedding (`V x E` -> `Linear(E+6 -> H)` -> `RMSNorm`)
//!   - 6-layer Pre-Norm Bidirectional Transformer (`RoPE` + `SwiGLU` + row-wise INT8 `QLinearI8`)
//!   - Word-level attention pooling -> `out_proj(H -> 64)` -> `LayerNorm(64)`
//!
//! Runs strictly off the audio thread at utterance plan time. Uses ONLY `crate::math` for
//! transcendentals and `sqrt`, deterministic across native and `wasm32` SIMD128.

use crate::math::{cos, exp, js_round, pow, sin, sqrt};
use crate::phonetics::english::Phrase;
use crate::phonetics::{Intonation, Plan};
use std::collections::HashMap;

pub const CHSM_MAGIC: &[u8; 8] = b"CHSM0001";
const WORD_START: char = '\u{2581}';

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
fn sqrt_f32(x: f32) -> f32 {
    sqrt(x.max(0.0) as f64) as f32
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("CHSM0001 unexpected EOF at {} (need {n})", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
    fn qrow(&mut self, rows: usize, cols: usize) -> Result<QMatI8, String> {
        let scales = self.f32_vec(rows)?;
        let raw_q = self.take(rows * cols)?;
        let mut q = Vec::with_capacity(rows * cols);
        for &b in raw_q {
            q.push(b as i8);
        }
        Ok(QMatI8 { rows, cols, scales, q })
    }
    fn qlinear(&mut self, rows: usize, cols: usize) -> Result<QLinearI8, String> {
        let w = self.qrow(rows, cols)?;
        let b = self.f32_vec(rows)?;
        Ok(QLinearI8 { w, b })
    }
    fn flinear(&mut self, rows: usize, cols: usize) -> Result<FLinear, String> {
        let w = self.f32_vec(rows * cols)?;
        let b = self.f32_vec(rows)?;
        Ok(FLinear { rows, cols, w, b })
    }
}

#[derive(Clone)]
struct QMatI8 {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    q: Vec<i8>,
}

#[derive(Clone)]
struct QLinearI8 {
    w: QMatI8,
    b: Vec<f32>,
}

impl QLinearI8 {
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
            *dst = js_round((v * inv) as f64).clamp(-127.0, 127.0) as i16;
        }
        sc
    }

    #[inline]
    fn dot4_i8_i16(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], xq: &[i16]) -> [i32; 4] {
        let cols = xq.len();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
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
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            let mut s3 = 0i32;
            for c in 0..cols {
                let xv = xq[c] as i32;
                s0 += (w0[c] as i32) * xv;
                s1 += (w1[c] as i32) * xv;
                s2 += (w2[c] as i32) * xv;
                s3 += (w3[c] as i32) * xv;
            }
            [s0, s1, s2, s3]
        }
    }

    fn apply(&self, x: &[f32], xq_buf: &mut [i16], out: &mut [f32]) {
        let rows = self.w.rows;
        let cols = self.w.cols;
        let x_sc = Self::quantize_input(&x[..cols], &mut xq_buf[..cols]);
        if x_sc == 0.0 {
            out[..rows].copy_from_slice(&self.b[..rows]);
            return;
        }
        let xq = &xq_buf[..cols];
        let mut r = 0usize;
        while r + 4 <= rows {
            let w0 = &self.w.q[r * cols..(r + 1) * cols];
            let w1 = &self.w.q[(r + 1) * cols..(r + 2) * cols];
            let w2 = &self.w.q[(r + 2) * cols..(r + 3) * cols];
            let w3 = &self.w.q[(r + 3) * cols..(r + 4) * cols];
            let [s0, s1, s2, s3] = Self::dot4_i8_i16(w0, w1, w2, w3, xq);
            out[r] = self.b[r] + (s0 as f32) * (self.w.scales[r] * x_sc);
            out[r + 1] = self.b[r + 1] + (s1 as f32) * (self.w.scales[r + 1] * x_sc);
            out[r + 2] = self.b[r + 2] + (s2 as f32) * (self.w.scales[r + 2] * x_sc);
            out[r + 3] = self.b[r + 3] + (s3 as f32) * (self.w.scales[r + 3] * x_sc);
            r += 4;
        }
        while r < rows {
            let wr = &self.w.q[r * cols..(r + 1) * cols];
            let mut s = 0i32;
            for c in 0..cols {
                s += (wr[c] as i32) * (xq[c] as i32);
            }
            out[r] = self.b[r] + (s as f32) * (self.w.scales[r] * x_sc);
            r += 1;
        }
    }
}

#[derive(Clone)]
struct FLinear {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl FLinear {
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        for r in 0..self.rows {
            let wr = &self.w[r * cols..(r + 1) * cols];
            let mut acc = self.b[r];
            for c in 0..cols {
                acc += wr[c] * x[c];
            }
            out[r] = acc;
        }
    }
}

#[inline]
fn rms_norm_into(w: &[f32], x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / sqrt_f32(ss / (n as f32) + 1e-5);
    for i in 0..n {
        out[i] = x[i] * inv_rms * w[i];
    }
}

#[inline]
fn layer_norm_into(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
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
    let inv_std = 1.0 / sqrt_f32(var * inv_n + 1e-5);
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[derive(Clone)]
struct ChsmBlock {
    attn_norm: Vec<f32>,
    qkv: QLinearI8,
    o_proj: QLinearI8,
    ffn_norm: Vec<f32>,
    gate_up: QLinearI8,
    down: QLinearI8,
}

#[derive(Clone)]
pub struct SemanticModel {
    pub vocab_size: usize,
    pub e_dim: usize,
    pub h_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub out_dim: usize,
    tok2id: HashMap<String, u16>,
    merge_rank: HashMap<(u16, u16), (u32, u16)>,
    unk_id: u16,
    bos_id: u16,
    eos_id: u16,
    tok_emb: QMatI8,
    emb_proj: FLinear,
    emb_norm: Vec<f32>,
    blocks: Vec<ChsmBlock>,
    final_norm: Vec<f32>,
    pool_score: FLinear,
    out_proj: FLinear,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
    inv_freq: Vec<f64>,
}

fn ortho_features(token: &str, is_word: bool, sub_idx: usize, n_sub: usize) -> [f32; 6] {
    let mut n_alpha = 0usize;
    let mut all_upper = true;
    let mut first_upper = false;
    for c in token.chars() {
        if c.is_alphabetic() {
            if n_alpha == 0 {
                first_upper = c.is_uppercase();
            }
            if !c.is_uppercase() {
                all_upper = false;
            }
            n_alpha += 1;
        }
    }
    let is_all_caps = if n_alpha >= 2 && all_upper { 1.0 } else { 0.0 };
    let is_title = if n_alpha >= 1 && first_upper && is_all_caps == 0.0 { 1.0 } else { 0.0 };
    let is_start = if sub_idx == 0 { 1.0 } else { 0.0 };
    let is_end = if sub_idx + 1 == n_sub { 1.0 } else { 0.0 };
    let is_punct = if is_word { 0.0 } else { 1.0 };
    let w_len = ((token.chars().count() as f32) / 10.0).min(1.0);
    [is_all_caps, is_title, is_start, is_end, is_punct, w_len]
}

impl SemanticModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[0..8] != CHSM_MAGIC {
            return Err("Invalid CHSM0001 magic".into());
        }
        let mut rd = Reader::new(&bytes[8..]);
        let vocab_size = rd.u32()? as usize;
        let e_dim = rd.u32()? as usize;
        let h_dim = rd.u32()? as usize;
        let n_layers = rd.u32()? as usize;
        let n_heads = rd.u32()? as usize;
        let ffn_dim = rd.u32()? as usize;
        let out_dim = rd.u32()? as usize;
        let n_merges = rd.u32()? as usize;
        if n_heads == 0 || h_dim % n_heads != 0 || (h_dim / n_heads) % 2 != 0 {
            return Err(format!("CHSM0001 invalid head shape: h={h_dim}, heads={n_heads}"));
        }
        if out_dim != 64 {
            return Err(format!("CHSM0001 expected out_dim=64, got {out_dim}"));
        }

        let mut tok2id = HashMap::with_capacity(vocab_size);
        for idx in 0..vocab_size {
            let slen = rd.u8()? as usize;
            let raw_s = rd.take(slen)?;
            let s = std::str::from_utf8(raw_s)
                .map_err(|e| format!("CHSM0001 invalid utf8 vocab[{idx}]: {e}"))?
                .to_string();
            tok2id.insert(s, idx as u16);
        }
        let mut merge_rank = HashMap::with_capacity(n_merges);
        for rank in 0..n_merges {
            let a = rd.u16()?;
            let b = rd.u16()?;
            let nid = rd.u16()?;
            merge_rank.insert((a, b), (rank as u32, nid));
        }

        let unk_id = *tok2id.get("<unk>").unwrap_or(&0);
        let bos_id = *tok2id.get("<bos>").unwrap_or(&1);
        let eos_id = *tok2id.get("<eos>").unwrap_or(&2);

        let tok_emb = rd.qrow(vocab_size, e_dim)?;
        let emb_proj = rd.flinear(h_dim, e_dim + 6)?;
        let emb_norm = rd.f32_vec(h_dim)?;
        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let attn_norm = rd.f32_vec(h_dim)?;
            let qkv = rd.qlinear(3 * h_dim, h_dim)?;
            let o_proj = rd.qlinear(h_dim, h_dim)?;
            let ffn_norm = rd.f32_vec(h_dim)?;
            let gate_up = rd.qlinear(2 * ffn_dim, h_dim)?;
            let down = rd.qlinear(h_dim, ffn_dim)?;
            blocks.push(ChsmBlock { attn_norm, qkv, o_proj, ffn_norm, gate_up, down });
        }
        let final_norm = rd.f32_vec(h_dim)?;
        let pool_score = rd.flinear(1, h_dim)?;
        let out_proj = rd.flinear(out_dim, h_dim)?;
        let out_ln_w = rd.f32_vec(out_dim)?;
        let out_ln_b = rd.f32_vec(out_dim)?;

        let hd = h_dim / n_heads;
        let mut inv_freq = Vec::with_capacity(hd / 2);
        for k in 0..(hd / 2) {
            inv_freq.push(1.0 / pow(10000.0, (2 * k) as f64 / (hd as f64)));
        }

        Ok(Self {
            vocab_size,
            e_dim,
            h_dim,
            n_layers,
            n_heads,
            ffn_dim,
            out_dim,
            tok2id,
            merge_rank,
            unk_id,
            bos_id,
            eos_id,
            tok_emb,
            emb_proj,
            emb_norm,
            blocks,
            final_norm,
            pool_score,
            out_proj,
            out_ln_w,
            out_ln_b,
            inv_freq,
        })
    }

    pub fn encode_piece(&self, piece: &str) -> Vec<u16> {
        let mut ids: Vec<u16> = Vec::with_capacity(piece.len() + 2);
        let mut ch_buf = [0u8; 4];
        for ch in std::iter::once(WORD_START).chain(piece.chars()) {
            let s = ch.encode_utf8(&mut ch_buf);
            if let Some(&id) = self.tok2id.get(s) {
                ids.push(id);
            } else {
                for &byte in s.as_bytes() {
                    let key = format!("<0x{byte:02X}>");
                    ids.push(*self.tok2id.get(&key).unwrap_or(&self.unk_id));
                }
            }
        }
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_nid = 0u16;
            for i in 0..(ids.len() - 1) {
                if let Some(&(rank, nid)) = self.merge_rank.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_nid = nid;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_nid;
            ids.remove(best_pos + 1);
        }
        ids
    }

    /// Encode a sequence of `(token, is_word)` pieces into one `[f32; 64]` vector per `is_word` item.
    pub fn encode_items(&self, items: &[(&str, bool)]) -> Vec<[f32; 64]> {
        let mut tok_ids: Vec<u16> = Vec::with_capacity(items.len() * 2 + 2);
        let mut orthos: Vec<[f32; 6]> = Vec::with_capacity(items.len() * 2 + 2);
        let mut word_spans: Vec<(usize, usize)> = Vec::with_capacity(items.len());

        tok_ids.push(self.bos_id);
        orthos.push([0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
        for &(piece, is_w) in items {
            let sub = self.encode_piece(piece);
            let t0 = tok_ids.len();
            let n_sub = sub.len();
            for (si, tid) in sub.into_iter().enumerate() {
                tok_ids.push(tid);
                orthos.push(ortho_features(piece, is_w, si, n_sub));
            }
            let t1 = tok_ids.len();
            if is_w {
                word_spans.push((t0, t1));
            }
        }
        tok_ids.push(self.eos_id);
        orthos.push([0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);

        let t_len = tok_ids.len();
        if word_spans.is_empty() {
            return Vec::new();
        }

        let h = self.h_dim;
        let e = self.e_dim;
        let hd = h / self.n_heads;
        let half_hd = hd / 2;
        let inv_sqrt_hd = 1.0 / sqrt_f32(hd as f32);

        // Precompute RoPE cos/sin table [t_len][half_hd]
        let mut rope_cos = vec![0.0f32; t_len * half_hd];
        let mut rope_sin = vec![0.0f32; t_len * half_hd];
        for t in 0..t_len {
            let tf = t as f64;
            for k in 0..half_hd {
                let ang = tf * self.inv_freq[k];
                rope_cos[t * half_hd + k] = cos(ang) as f32;
                rope_sin[t * half_hd + k] = sin(ang) as f32;
            }
        }

        // Factorized embedding + orthographic features -> emb_proj -> RMSNorm
        let mut x = vec![vec![0.0f32; h]; t_len];
        let mut emb_in = vec![0.0f32; e + 6];
        let mut proj_buf = vec![0.0f32; h];
        for t in 0..t_len {
            let tid = (tok_ids[t] as usize).min(self.vocab_size - 1);
            let sc = self.tok_emb.scales[tid];
            let qrow = &self.tok_emb.q[tid * e..(tid + 1) * e];
            for j in 0..e {
                emb_in[j] = (qrow[j] as f32) * sc;
            }
            emb_in[e..e + 6].copy_from_slice(&orthos[t]);
            self.emb_proj.apply(&emb_in, &mut proj_buf);
            rms_norm_into(&self.emb_norm, &proj_buf, &mut x[t]);
        }

        // Transformer blocks
        let mut norm_buf = vec![0.0f32; h];
        let mut qkv = vec![vec![0.0f32; 3 * h]; t_len];
        let mut attn_cat = vec![vec![0.0f32; h]; t_len];
        let mut scores = vec![0.0f32; t_len];
        let mut gate_up_buf = vec![0.0f32; 2 * self.ffn_dim];
        let mut ffn_mid = vec![0.0f32; self.ffn_dim];
        let mut out_buf = vec![0.0f32; h];
        let mut xq_buf = vec![0i16; h.max(self.ffn_dim)];

        for blk in &self.blocks {
            // 1. Attention
            for t in 0..t_len {
                rms_norm_into(&blk.attn_norm, &x[t], &mut norm_buf);
                blk.qkv.apply(&norm_buf, &mut xq_buf, &mut qkv[t]);
                // Apply RoPE in-place to Q and K
                let rc = &rope_cos[t * half_hd..(t + 1) * half_hd];
                let rs = &rope_sin[t * half_hd..(t + 1) * half_hd];
                for head in 0..self.n_heads {
                    let q_off = head * hd;
                    let k_off = h + head * hd;
                    for k in 0..half_hd {
                        let c = rc[k];
                        let s = rs[k];
                        let q0 = qkv[t][q_off + 2 * k];
                        let q1 = qkv[t][q_off + 2 * k + 1];
                        qkv[t][q_off + 2 * k] = q0 * c - q1 * s;
                        qkv[t][q_off + 2 * k + 1] = q0 * s + q1 * c;

                        let k0 = qkv[t][k_off + 2 * k];
                        let k1 = qkv[t][k_off + 2 * k + 1];
                        qkv[t][k_off + 2 * k] = k0 * c - k1 * s;
                        qkv[t][k_off + 2 * k + 1] = k0 * s + k1 * c;
                    }
                }
                attn_cat[t].fill(0.0);
            }

            for head in 0..self.n_heads {
                let off = head * hd;
                for t in 0..t_len {
                    let q = &qkv[t][off..off + hd];
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..t_len {
                        let k = &qkv[s][h + off..h + off + hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q[j] * k[j];
                        }
                        let sc = dot * inv_sqrt_hd;
                        scores[s] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in 0..t_len {
                        let w = exp(((scores[s] - mx).clamp(-60.0, 0.0)) as f64) as f32;
                        scores[s] = w;
                        sum += w;
                    }
                    let inv_sum = 1.0 / sum;
                    let dst = &mut attn_cat[t][off..off + hd];
                    for s in 0..t_len {
                        let w = scores[s] * inv_sum;
                        let v = &qkv[s][2 * h + off..2 * h + off + hd];
                        for j in 0..hd {
                            dst[j] += w * v[j];
                        }
                    }
                }
            }
            for t in 0..t_len {
                blk.o_proj.apply(&attn_cat[t], &mut xq_buf, &mut out_buf);
                for c in 0..h {
                    x[t][c] += out_buf[c];
                }
            }

            // 2. SwiGLU FFN
            for t in 0..t_len {
                rms_norm_into(&blk.ffn_norm, &x[t], &mut norm_buf);
                blk.gate_up.apply(&norm_buf, &mut xq_buf, &mut gate_up_buf);
                for j in 0..self.ffn_dim {
                    ffn_mid[j] = silu_f32(gate_up_buf[j]) * gate_up_buf[self.ffn_dim + j];
                }
                blk.down.apply(&ffn_mid, &mut xq_buf, &mut out_buf);
                for c in 0..h {
                    x[t][c] += out_buf[c];
                }
            }
        }

        // Final RMSNorm + per-token pooling logit
        let mut pool_logits = vec![0.0f32; t_len];
        let mut s1 = [0.0f32; 1];
        for t in 0..t_len {
            rms_norm_into(&self.final_norm, &x[t], &mut norm_buf);
            x[t].copy_from_slice(&norm_buf);
            self.pool_score.apply(&x[t], &mut s1);
            pool_logits[t] = s1[0];
        }

        // Word-level attention pooling -> out_proj -> LayerNorm(64)
        let mut word_h = vec![0.0f32; h];
        let mut proj64 = [0.0f32; 64];
        let mut out_vecs = Vec::with_capacity(word_spans.len());
        for &(t0, t1) in &word_spans {
            if t1 <= t0 {
                out_vecs.push([0.0f32; 64]);
                continue;
            }
            if t1 - t0 == 1 {
                word_h.copy_from_slice(&x[t0]);
            } else {
                let mut mx = f32::NEG_INFINITY;
                for t in t0..t1 {
                    if pool_logits[t] > mx {
                        mx = pool_logits[t];
                    }
                }
                let mut sum = 0.0f32;
                word_h.fill(0.0);
                for t in t0..t1 {
                    let w = exp(((pool_logits[t] - mx).clamp(-60.0, 0.0)) as f64) as f32;
                    sum += w;
                    for c in 0..h {
                        word_h[c] += w * x[t][c];
                    }
                }
                let inv_s = 1.0 / sum.max(1e-12);
                for c in 0..h {
                    word_h[c] *= inv_s;
                }
            }
            self.out_proj.apply(&word_h, &mut proj64);
            let mut normed = [0.0f32; 64];
            layer_norm_into(&self.out_ln_w, &self.out_ln_b, &proj64, &mut normed);
            out_vecs.push(normed);
        }
        out_vecs
    }

    /// Encode all phrases of an English utterance in one global bidirectional pass and broadcast
    /// each word's 64-dim semantic embedding to its corresponding flat segments.
    /// Encode raw punctuation-only `phrases` (before `plan_utterance`, e.g. for `rephrase_english_raw`)
    /// into one 64-dim semantic vector per segment in `phrases`.
    pub fn encode_english_phrases_raw(&self, phrases: &[Phrase]) -> Vec<[f32; 64]> {
        let mut items: Vec<(&str, bool)> = Vec::new();
        let mut phrase_word_counts: Vec<usize> = Vec::with_capacity(phrases.len());
        for (pi, ph) in phrases.iter().enumerate() {
            let mut n_w = 0usize;
            for w in &ph.words {
                let wt = w.trim();
                if !wt.is_empty() {
                    items.push((wt, true));
                    n_w += 1;
                }
            }
            phrase_word_counts.push(n_w);
            let is_last = pi + 1 == phrases.len();
            match ph.intonation {
                Intonation::Continuation => items.push((",", false)),
                Intonation::Question | Intonation::Alternative => items.push(("?", false)),
                Intonation::Exclamation => items.push(("!", false)),
                Intonation::Statement => {
                    if is_last || ph.pause >= 0.18 {
                        items.push((".", false));
                    }
                }
                Intonation::Flat => {}
            }
        }
        let word_embs = self.encode_items(&items);
        let mut out: Vec<[f32; 64]> = Vec::new();
        let mut w_off = 0usize;
        for (pi, ph) in phrases.iter().enumerate() {
            let n_w = phrase_word_counts[pi];
            let mut wi = 0usize;
            for s in &ph.segments {
                let global_w = w_off + wi.min(n_w.saturating_sub(1));
                let vec64 = if n_w > 0 && global_w < word_embs.len() {
                    word_embs[global_w]
                } else {
                    [0.0f32; 64]
                };
                out.push(vec64);
                if s.word_end.unwrap_or(false) {
                    wi += 1;
                }
            }
            w_off += n_w;
        }
        out
    }

    pub fn encode_english_phrases(&self, phrases: &[Phrase], plan: &Plan) -> Vec<[f32; 64]> {
        let mut items: Vec<(&str, bool)> = Vec::new();
        let mut phrase_word_counts: Vec<usize> = Vec::with_capacity(phrases.len());
        for (pi, ph) in phrases.iter().enumerate() {
            let mut n_w = 0usize;
            for w in &ph.words {
                let wt = w.trim();
                if !wt.is_empty() {
                    items.push((wt, true));
                    n_w += 1;
                }
            }
            phrase_word_counts.push(n_w);
            let is_last = pi + 1 == phrases.len();
            match ph.intonation {
                Intonation::Continuation => items.push((",", false)),
                Intonation::Question | Intonation::Alternative => items.push(("?", false)),
                Intonation::Exclamation => items.push(("!", false)),
                Intonation::Statement => {
                    if is_last || ph.pause >= 0.18 {
                        items.push((".", false));
                    }
                }
                Intonation::Flat => {}
            }
        }
        let word_embs = self.encode_items(&items);

        let mut out: Vec<[f32; 64]> = Vec::new();
        let mut w_off = 0usize;
        let mut si = 0usize;
        let segs_c = &plan.segments;
        for (pi, ph) in phrases.iter().enumerate() {
            let n_w = phrase_word_counts[pi];
            let mut wi = 0usize;
            for s in &ph.segments {
                if si >= segs_c.len() {
                    break;
                }
                let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
                let global_w = w_off + wi.min(n_w.saturating_sub(1));
                let vec64 = if n_w > 0 && global_w < word_embs.len() {
                    word_embs[global_w]
                } else {
                    [0.0f32; 64]
                };
                out.push(vec64);
                if s.word_end.unwrap_or(false) {
                    wi += 1;
                }
                si += if diph { 2 } else { 1 };
            }
            w_off += n_w;
        }
        out
    }
}

fn is_diph_ipa(ipa: &str) -> bool {
    matches!(ipa, "eɪ" | "aɪ" | "ɔɪ" | "oʊ" | "aʊ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_features_capture_case_and_boundaries() {
        let caps = ortho_features("NEVER", true, 0, 1);
        assert_eq!(caps[0], 1.0); // all caps
        assert_eq!(caps[1], 0.0); // not title
        assert_eq!(caps[4], 0.0); // word
        let title = ortho_features("Boston", true, 0, 2);
        assert_eq!(title[0], 0.0);
        assert_eq!(title[1], 1.0);
        assert_eq!(title[2], 1.0); // start
        assert_eq!(title[3], 0.0); // not end
        let punct = ortho_features("?", false, 0, 1);
        assert_eq!(punct[4], 1.0);
    }

    #[test]
    fn chsm_rejects_bad_magic() {
        assert!(SemanticModel::from_bytes(b"BADMAGIC1234").is_err());
    }

    #[test]
    fn chsm_python_parity_and_latency_when_env_set() {
        let Ok(dir) = std::env::var("CHSM_PARITY_DIR") else {
            return;
        };
        let raw_path = format!("{dir}/sem-en.chsm");
        let raw = std::fs::read(&raw_path).unwrap_or_else(|e| panic!("read {raw_path}: {e}"));
        let model = SemanticModel::from_bytes(&raw).expect("parse CHSM0001");
        let ref_txt = std::fs::read_to_string(format!("{dir}/parity_ref.json")).expect("read parity_ref");
        let ref_v: serde_json::Value = serde_json::from_str(&ref_txt).expect("parse parity_ref");
        let items_owned: Vec<(String, bool)> = ref_v["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_str().unwrap().to_string(), e[1].as_bool().unwrap()))
            .collect();
        let items: Vec<(&str, bool)> = items_owned.iter().map(|(s, b)| (s.as_str(), *b)).collect();
        let t0 = std::time::Instant::now();
        let mut out = Vec::new();
        for _ in 0..10 {
            out = model.encode_items(&items);
        }
        let ms = t0.elapsed().as_secs_f64() * 100.0; // avg ms over 10 runs
        let ref_w = ref_v["w64"].as_array().unwrap();
        assert_eq!(out.len(), ref_w.len(), "word count mismatch");
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut max_err = 0.0f64;
        for (wi, row) in out.iter().enumerate() {
            let rrow = ref_w[wi].as_array().unwrap();
            for j in 0..64 {
                let a = row[j] as f64;
                let b = rrow[j].as_f64().unwrap();
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
                let e = (a - b).abs();
                if e > max_err {
                    max_err = e;
                }
            }
        }
        let cos_sim = dot / (n1.sqrt() * n2.sqrt());
        eprintln!(
            "CHSM0001 Rust<->Py parity: words={}, cos={cos_sim:.6}, max_err={max_err:.5}, avg_latency={ms:.2} ms",
            out.len()
        );
        assert!(cos_sim > 0.998, "Python<->Rust parity too low: {cos_sim}");
    }
}

