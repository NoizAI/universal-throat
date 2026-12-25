//! Pure-Rust int8 Conformer + BiGRU prosody & coarticulation controller (`CHCF0001`).
//! Matches `LargeJointConformerNet` (`d_model`, `n_blocks`, 8-head MHA, kernel-7 GLU-Conv,
//! 2-layer BiGRU, 4 MLP heads). Runs strictly off the audio thread at utterance plan time,
//! uses only `crate::math::{exp, tanh}` for transcendentals, deterministic across native & wasm32.
//! `CHCF0005` (`flags & 32`) adds [`ProsodyBrainV5`], which refines only F0, duration, and breath.

use crate::control::score::{ControlKey, Gesture, GestureScore, Targets};
use crate::math::{exp, ln, pow, tanh, Rng as Mulberry32};
use crate::phonetics::english::Phrase;
use crate::phonetics::pos_tagger;
use crate::phonetics::semantic::SemanticModel;
use crate::phonetics::{Intonation, Plan};
use crate::voice::cavity::CavityWeights;
use crate::voice::profile::Emotion;
use std::sync::Arc;

const BASES: [&str; 48] = [
    "<unk>", "i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "ɚ", "ɝ",
    "aɪ", "aʊ", "ɔɪ", "ɐ", "p", "b", "t", "d", "k", "g", "ɡ", "tʃ", "dʒ", "f", "v",
    "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɫ", "ɹ", "w", "j", "ɾ", "ʔ", "_",
];

fn tone_id(t: Intonation) -> usize {
    match t {
        Intonation::Statement => 1,
        Intonation::Continuation => 2,
        Intonation::Flat => 3,
        Intonation::Question => 4,
        Intonation::Alternative => 5,
        Intonation::Exclamation => 6,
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

#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Mat {
    #[inline]
    fn row(&self, r: usize) -> &[f32] {
        let off = r * self.cols;
        &self.data[off..off + self.cols]
    }
}

#[derive(Clone)]
struct Linear {
    w: Mat,
    b: Vec<f32>,
}

impl Linear {
    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.w.cols;
        let x = &x[..cols];
        for (r, o) in out.iter_mut().enumerate().take(self.w.rows) {
            let wr = &self.w.data[r * cols..(r + 1) * cols];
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

#[derive(Clone)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn apply_into(&self, x: &[f32], out: &mut [f32]) {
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
        let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
    }
}

#[derive(Clone)]
struct ConformerBlock {
    ff1_ln: LayerNorm,
    ff1_l1: Linear,
    ff1_l2: Linear,
    attn_ln: LayerNorm,
    attn_in: Linear,  // (3D, D)
    attn_out: Linear, // (D, D)
    conv_ln: LayerNorm,
    conv_pw1: Linear, // (2D, D)
    conv_dw_w: Mat,   // (D, K)
    conv_dw_b: Vec<f32>,
    conv_gn_w: Vec<f32>,
    conv_gn_b: Vec<f32>,
    conv_pw2: Linear, // (D, D)
    ff2_ln: LayerNorm,
    ff2_l1: Linear,
    ff2_l2: Linear,
    out_ln: LayerNorm,
}

#[derive(Clone)]
struct GruDir {
    w_ih: Mat,
    w_hh: Mat,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

#[derive(Clone)]
struct MlpHead {
    l1: Linear,
    l2: Linear,
}

#[derive(Clone)]
struct PauseHead {
    l1: Linear,
    l2: Linear,
    l3: Linear,
}

/// Optional Zero-Init Gated `CHSM0001` semantic injection (`CHCF0002`, `flags & 64`):
/// `hs[t] += tanh(gate_raw) * proj(sem64[t])`. `scope == 1` applies only to `HeadPause`;
/// `scope == 0` applies to all heads via `encode_hidden_with_sem`.
#[derive(Clone)]
struct SemGate {
    scope: u32,
    proj: Linear,
    gate_raw: f32,
}

/// Residual semantic/syntactic conditioner + 8-dim conditional style sample (`CHCF0005`).
/// Supports both legacy `sem_dim=8` and `CHSM0001`-augmented `sem_dim=72` (`8 + 64`).
/// Touches only `[f0_on, f0_mid, f0_off]`, `log_dur`, and breath. The shared encoder and the
/// articulator / source / pause heads stay on `hs`.
struct ProsodyBrainV5 {
    sem_dim: usize,
    sem_proj: Linear,
    sem_ln: LayerNorm,
    prior_l1: Linear,
    prior_l2: Linear,
    z_proj: Linear,
    gru_f: GruDir,
    gru_r: GruDir,
    pros_ln: LayerNorm,
    head_f0: MlpHead,
    head_dur: MlpHead,
    head_br: MlpHead,
}

pub struct ConformerModel {
    pub d_model: usize,
    pub n_blocks: usize,
    pub n_heads: usize,
    pub kernel: usize,
    e_base: Mat,
    e_man: Mat,
    e_tone: Mat,
    e_stress: Mat,
    e_pr: Mat,
    e_pos: Mat,
    in_l: Linear,
    in_ln: LayerNorm,
    blocks: Vec<ConformerBlock>,
    gru_l0_f: GruDir,
    gru_l0_r: GruDir,
    gru_l1_f: GruDir,
    gru_l1_r: GruDir,
    post_ln: LayerNorm,
    head_f0: MlpHead,
    head_dur: MlpHead,
    head_br: MlpHead,
    head_art: MlpHead,
    head_art4_extra: Option<MlpHead>,
    head_pause: Option<PauseHead>,
    head_src: Option<MlpHead>,
    cavity: Option<Arc<CavityWeights>>,
    cavity_offset: usize,
    cavity_len: usize,
    has_full_prosody: bool,
    prosody_v5: Option<ProsodyBrainV5>,
    sem_gate: Option<SemGate>,
    semantic: Option<Arc<SemanticModel>>,
}

/// Result of probing a prefix of a `CHCF0001`/`CHCF0002` blob for an embedded `CHCV*` cavity block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CavitySpanProbe {
    /// Prefix ended before the cavity header was reached; supply more leading bytes.
    NeedMore,
    /// Valid header with no embedded cavity (`CHCF0001` or `CHCF0002` without `flags & 8`).
    NoCavity,
    /// Embedded cavity block starts at `offset` (relative to file start) and spans `len` bytes.
    Cavity { offset: usize, len: usize },
    /// Malformed header.
    Invalid(String),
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
            return Err("EOF reading slice".into());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("EOF reading u32".into());
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("EOF reading f32".into());
        }
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.pos + 4 * n > self.buf.len() {
            return Err("EOF reading f32_vec".into());
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn qmat(&mut self, rows: usize, cols: usize) -> Result<Mat, String> {
        let scales = self.f32_vec(rows)?;
        if self.pos + rows * cols > self.buf.len() {
            return Err("EOF reading qmat".into());
        }
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = scales[r];
            let slice = &self.buf[self.pos..self.pos + cols];
            for &b in slice {
                data.push((b as i8) as f32 * sc);
            }
            self.pos += cols;
        }
        Ok(Mat { rows, cols, data })
    }
    fn fmat(&mut self, rows: usize, cols: usize) -> Result<Mat, String> {
        let data = self.f32_vec(rows * cols)?;
        Ok(Mat { rows, cols, data })
    }
    fn linear(&mut self, out_dim: usize, in_dim: usize) -> Result<Linear, String> {
        let w = self.qmat(out_dim, in_dim)?;
        let b = self.f32_vec(out_dim)?;
        Ok(Linear { w, b })
    }
    fn ln(&mut self, dim: usize) -> Result<LayerNorm, String> {
        let w = self.f32_vec(dim)?;
        let b = self.f32_vec(dim)?;
        Ok(LayerNorm { w, b })
    }
    fn gru_dir(&mut self, in_dim: usize, hid: usize) -> Result<GruDir, String> {
        let w_ih = self.qmat(3 * hid, in_dim)?;
        let w_hh = self.qmat(3 * hid, hid)?;
        let b_ih = self.f32_vec(3 * hid)?;
        let b_hh = self.f32_vec(3 * hid)?;
        Ok(GruDir { w_ih, w_hh, b_ih, b_hh })
    }
}

impl ConformerModel {
    /// Inspect the leading bytes of a `CHCF0001`/`CHCF0002` blob to locate the embedded cavity
    /// block `(offset, len)` without decoding or allocating any weight matrices.
    pub fn probe_cavity_span(prefix: &[u8]) -> CavitySpanProbe {
        if prefix.len() < 8 {
            return CavitySpanProbe::NeedMore;
        }
        match &prefix[0..8] {
            b"CHCF0001" => return CavitySpanProbe::NoCavity,
            b"CHCF0002" => {}
            _ => return CavitySpanProbe::Invalid("Invalid CHCF0001/CHCF0002 header".into()),
        }
        let body = &prefix[8..];
        let mut pos = 0usize;
        let read_u32 = |pos: &mut usize| -> Option<u32> {
            let end = pos.checked_add(4)?;
            if end > body.len() {
                return None;
            }
            let v = u32::from_le_bytes(body[*pos..end].try_into().unwrap());
            *pos = end;
            Some(v)
        };
        let skip = |pos: &mut usize, n: usize| -> Option<()> {
            let end = pos.checked_add(n)?;
            if end > body.len() {
                return None;
            }
            *pos = end;
            Some(())
        };
        let skip_fmat = |pos: &mut usize, r: usize, c: usize| -> Option<()> {
            skip(pos, r.checked_mul(c)?.checked_mul(4)?)
        };
        let skip_qmat = |pos: &mut usize, r: usize, c: usize| -> Option<()> {
            let scales = r.checked_mul(4)?;
            let data = r.checked_mul(c)?;
            skip(pos, scales.checked_add(data)?)
        };
        let skip_linear = |pos: &mut usize, out_d: usize, in_d: usize| -> Option<()> {
            skip_qmat(pos, out_d, in_d)?;
            skip(pos, out_d.checked_mul(4)?)
        };
        let skip_ln = |pos: &mut usize, d: usize| -> Option<()> {
            skip(pos, d.checked_mul(8)?)
        };
        let skip_gru = |pos: &mut usize, in_d: usize, hid: usize| -> Option<()> {
            let h3 = hid.checked_mul(3)?;
            skip_qmat(pos, h3, in_d)?;
            skip_qmat(pos, h3, hid)?;
            skip(pos, h3.checked_mul(8)?)
        };
        let probe = (|| -> Option<CavitySpanProbe> {
            let d_model = read_u32(&mut pos)? as usize;
            let n_blocks = read_u32(&mut pos)? as usize;
            let _n_heads = read_u32(&mut pos)? as usize;
            let kernel = read_u32(&mut pos)? as usize;
            let n_base = read_u32(&mut pos)? as usize;
            let n_man = read_u32(&mut pos)? as usize;
            let n_tone = read_u32(&mut pos)? as usize;
            let n_stress = read_u32(&mut pos)? as usize;
            let n_pr = read_u32(&mut pos)? as usize;
            let n_pos = read_u32(&mut pos)? as usize;

            skip_fmat(&mut pos, n_base, 32)?;
            skip_fmat(&mut pos, n_man, 12)?;
            skip_fmat(&mut pos, n_tone, 12)?;
            skip_fmat(&mut pos, n_stress, 8)?;
            skip_fmat(&mut pos, n_pr, 12)?;
            skip_fmat(&mut pos, n_pos, 20)?;
            let in_dim = 32 + 12 + 12 + 8 + 12 + 20 + 24;
            skip_linear(&mut pos, d_model, in_dim)?;
            skip_ln(&mut pos, d_model)?;

            for _ in 0..n_blocks {
                skip_ln(&mut pos, d_model)?;
                skip_linear(&mut pos, d_model.checked_mul(2)?, d_model)?;
                skip_linear(&mut pos, d_model, d_model.checked_mul(2)?)?;
                skip_ln(&mut pos, d_model)?;
                skip_linear(&mut pos, d_model.checked_mul(3)?, d_model)?;
                skip_linear(&mut pos, d_model, d_model)?;
                skip_ln(&mut pos, d_model)?;
                skip_linear(&mut pos, d_model.checked_mul(2)?, d_model)?;
                skip_fmat(&mut pos, d_model, kernel)?;
                skip(&mut pos, d_model.checked_mul(12)?)?; // conv_dw_b + conv_gn_w + conv_gn_b
                skip_linear(&mut pos, d_model, d_model)?;
                skip_ln(&mut pos, d_model)?;
                skip_linear(&mut pos, d_model.checked_mul(2)?, d_model)?;
                skip_linear(&mut pos, d_model, d_model.checked_mul(2)?)?;
                skip_ln(&mut pos, d_model)?;
            }

            let hid = d_model / 2;
            for _ in 0..4 {
                skip_gru(&mut pos, d_model, hid)?;
            }
            skip_ln(&mut pos, d_model)?;

            skip_linear(&mut pos, 128, d_model)?;
            skip_linear(&mut pos, 3, 128)?;
            skip_linear(&mut pos, 128, d_model)?;
            skip_linear(&mut pos, 1, 128)?;
            skip_linear(&mut pos, 64, d_model)?;
            skip_linear(&mut pos, 1, 64)?;
            skip_linear(&mut pos, 128, d_model)?;
            skip_linear(&mut pos, 12, 128)?;

            let flags = read_u32(&mut pos)?;
            if (flags & 1) != 0 {
                skip_linear(&mut pos, 128, d_model)?;
                skip_linear(&mut pos, 12, 128)?;
            }
            if (flags & 2) != 0 {
                skip_linear(&mut pos, 160, d_model)?;
                skip_linear(&mut pos, 80, 160)?;
                skip_linear(&mut pos, 2, 80)?;
            }
            if (flags & 4) != 0 {
                skip_linear(&mut pos, 64, d_model)?;
                skip_linear(&mut pos, 3, 64)?;
            }
            if (flags & 8) != 0 {
                let n_bytes = read_u32(&mut pos)? as usize;
                let offset = 8 + pos;
                Some(CavitySpanProbe::Cavity { offset, len: n_bytes })
            } else {
                Some(CavitySpanProbe::NoCavity)
            }
        })();
        probe.unwrap_or(CavitySpanProbe::NeedMore)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes_inner(bytes, None, true)
    }

    /// Parse `CHCF0001`/`CHCF0002` prosody weights (including trailing `ProsodyBrainV5`) without
    /// parsing the embedded `CHCV*` cavity block, recording only `(cavity_offset, cavity_len)`.
    pub fn from_bytes_without_cavity(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes_inner(bytes, None, false)
    }

    /// Parse `CHCF0002` from disjoint `head` (`bytes[..cavity_offset]`) and `tail`
    /// (`bytes[cavity_offset + cav_len..]`) slices so the caller never has to copy the large
    /// embedded `CHCV*` cavity payload into the planner's address space.
    pub fn from_bytes_split(head: &[u8], cav_len: usize, tail: &[u8]) -> Result<Self, String> {
        Self::from_bytes_inner(head, Some((cav_len, tail)), false)
    }

    fn from_bytes_inner(
        bytes: &[u8],
        split_tail: Option<(usize, &[u8])>,
        parse_cavity: bool,
    ) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("Invalid CHCF header".into());
        }
        let is_v2 = match &bytes[0..8] {
            b"CHCF0001" => false,
            b"CHCF0002" => true,
            _ => return Err("Invalid CHCF0001/CHCF0002 header".into()),
        };
        let mut rd = Reader::new(&bytes[8..]);
        let d_model = rd.u32()? as usize;
        let n_blocks = rd.u32()? as usize;
        let n_heads = rd.u32()? as usize;
        let kernel = rd.u32()? as usize;
        let n_base = rd.u32()? as usize;
        let n_man = rd.u32()? as usize;
        let n_tone = rd.u32()? as usize;
        let n_stress = rd.u32()? as usize;
        let n_pr = rd.u32()? as usize;
        let n_pos = rd.u32()? as usize;

        let e_base = rd.fmat(n_base, 32)?;
        let e_man = rd.fmat(n_man, 12)?;
        let e_tone = rd.fmat(n_tone, 12)?;
        let e_stress = rd.fmat(n_stress, 8)?;
        let e_pr = rd.fmat(n_pr, 12)?;
        let e_pos = rd.fmat(n_pos, 20)?;
        let in_dim = 32 + 12 + 12 + 8 + 12 + 20 + 24;
        let in_l = rd.linear(d_model, in_dim)?;
        let in_ln = rd.ln(d_model)?;

        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let ff1_ln = rd.ln(d_model)?;
            let ff1_l1 = rd.linear(d_model * 2, d_model)?;
            let ff1_l2 = rd.linear(d_model, d_model * 2)?;
            let attn_ln = rd.ln(d_model)?;
            let attn_in = rd.linear(d_model * 3, d_model)?;
            let attn_out = rd.linear(d_model, d_model)?;
            let conv_ln = rd.ln(d_model)?;
            let conv_pw1 = rd.linear(d_model * 2, d_model)?;
            let conv_dw_w = rd.fmat(d_model, kernel)?;
            let conv_dw_b = rd.f32_vec(d_model)?;
            let conv_gn_w = rd.f32_vec(d_model)?;
            let conv_gn_b = rd.f32_vec(d_model)?;
            let conv_pw2 = rd.linear(d_model, d_model)?;
            let ff2_ln = rd.ln(d_model)?;
            let ff2_l1 = rd.linear(d_model * 2, d_model)?;
            let ff2_l2 = rd.linear(d_model, d_model * 2)?;
            let out_ln = rd.ln(d_model)?;
            blocks.push(ConformerBlock {
                ff1_ln, ff1_l1, ff1_l2, attn_ln, attn_in, attn_out,
                conv_ln, conv_pw1, conv_dw_w, conv_dw_b, conv_gn_w, conv_gn_b, conv_pw2,
                ff2_ln, ff2_l1, ff2_l2, out_ln,
            });
        }

        let hid = d_model / 2;
        let gru_l0_f = rd.gru_dir(d_model, hid)?;
        let gru_l0_r = rd.gru_dir(d_model, hid)?;
        let gru_l1_f = rd.gru_dir(d_model, hid)?;
        let gru_l1_r = rd.gru_dir(d_model, hid)?;
        let post_ln = rd.ln(d_model)?;

        let head_f0 = MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(3, 128)? };
        let head_dur = MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(1, 128)? };
        let head_br = MlpHead { l1: rd.linear(64, d_model)?, l2: rd.linear(1, 64)? };
        let head_art = MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(12, 128)? };

        let (head_art4_extra, head_pause, head_src, cavity, cavity_offset, cavity_len, has_full_prosody, prosody_v5, sem_gate) = if is_v2 {
            let flags = rd.u32()?;
            let ex = if (flags & 1) != 0 {
                Some(MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(12, 128)? })
            } else {
                None
            };
            let hp = if (flags & 2) != 0 {
                Some(PauseHead {
                    l1: rd.linear(160, d_model)?,
                    l2: rd.linear(80, 160)?,
                    l3: rd.linear(2, 80)?,
                })
            } else {
                None
            };
            let hs = if (flags & 4) != 0 {
                Some(MlpHead { l1: rd.linear(64, d_model)?, l2: rd.linear(3, 64)? })
            } else {
                None
            };
            let (cav, cav_off, cav_len) = if (flags & 8) != 0 {
                let n_bytes = rd.u32()? as usize;
                let off = 8 + rd.pos;
                if let Some((expected_len, tail)) = split_tail {
                    if n_bytes != expected_len {
                        return Err(format!("CHCF0002 split cavity length mismatch: header={n_bytes}, arg={expected_len}"));
                    }
                    if rd.pos != rd.buf.len() {
                        return Err(format!("CHCF0002 split head length mismatch: pos={}, buf={}", rd.pos, rd.buf.len()));
                    }
                    rd = Reader::new(tail);
                    (None, off, n_bytes)
                } else {
                    let slice = rd.take(n_bytes)?;
                    let cav = if parse_cavity {
                        Some(CavityWeights::from_bytes(slice)?)
                    } else {
                        if slice.len() < 8 {
                            return Err("CHCF0002 truncated cavity header".into());
                        }
                        None
                    };
                    (cav, off, n_bytes)
                }
            } else {
                (None, 0, 0)
            };
            // `flags & 16` is CHCF0004 full prosody: no extra payload.
            let full_pros = (flags & 16) != 0;
            // `flags & 32` is CHCF0005, read immediately after the cavity block.
            let v5 = if (flags & 32) != 0 {
                let sem_dim = rd.u32()? as usize;
                let z_dim = rd.u32()? as usize;
                if (sem_dim != 8 && sem_dim != 72) || z_dim != 8 {
                    return Err(format!(
                        "CHCF0005 ProsodyBrainV5 requires sem_dim in {{8, 72}} and z_dim=8, got {sem_dim} and {z_dim}"
                    ));
                }
                Some(ProsodyBrainV5 {
                    sem_dim,
                    sem_proj: rd.linear(d_model, d_model + sem_dim)?,
                    sem_ln: rd.ln(d_model)?,
                    prior_l1: rd.linear(64, d_model)?,
                    prior_l2: rd.linear(2 * z_dim, 64)?,
                    z_proj: rd.linear(d_model, z_dim)?,
                    gru_f: rd.gru_dir(d_model, d_model / 2)?,
                    gru_r: rd.gru_dir(d_model, d_model / 2)?,
                    pros_ln: rd.ln(d_model)?,
                    head_f0: MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(3, 128)? },
                    head_dur: MlpHead { l1: rd.linear(128, d_model)?, l2: rd.linear(1, 128)? },
                    head_br: MlpHead { l1: rd.linear(64, d_model)?, l2: rd.linear(1, 64)? },
                })
            } else {
                None
            };
            // `flags & 64` is optional Zero-Init Gated `CHSM0001` semantic injection (`SemGate`),
            // read immediately after `ProsodyBrainV5`.
            let sg = if (flags & 64) != 0 {
                let sg_dim = rd.u32()? as usize;
                let sg_scope = rd.u32()?;
                if sg_dim != 64 {
                    return Err(format!("CHCF0002 flags&64 SemGate requires dim=64, got {sg_dim}"));
                }
                let proj = rd.linear(d_model, 64)?;
                let gate_raw = rd.f32()?;
                Some(SemGate { scope: sg_scope, proj, gate_raw })
            } else {
                None
            };
            (ex, hp, hs, cav, cav_off, cav_len, full_pros, v5, sg)
        } else {
            (None, None, None, None, 0, 0, false, None, None)
        };

        Ok(Self {
            d_model, n_blocks, n_heads, kernel,
            e_base, e_man, e_tone, e_stress, e_pr, e_pos,
            in_l, in_ln, blocks,
            gru_l0_f, gru_l0_r, gru_l1_f, gru_l1_r, post_ln,
            head_f0, head_dur, head_br, head_art,
            head_art4_extra, head_pause, head_src, cavity, cavity_offset, cavity_len, has_full_prosody,
            prosody_v5,
            sem_gate,
            semantic: None,
        })
    }

    pub fn has_7ch(&self) -> bool {
        self.head_art4_extra.is_some()
    }

    pub fn has_pause(&self) -> bool {
        self.head_pause.is_some()
    }

    pub fn has_src(&self) -> bool {
        self.head_src.is_some()
    }

    pub fn has_cavity(&self) -> bool {
        self.cavity.is_some()
    }
    pub fn cavity_offset(&self) -> usize {
        self.cavity_offset
    }
    pub fn cavity_len(&self) -> usize {
        self.cavity_len
    }
    pub fn has_full_prosody(&self) -> bool {
        self.has_full_prosody
    }

    pub fn has_prosody_v5(&self) -> bool {
        self.prosody_v5.is_some()
    }

    pub fn has_sem_gate(&self) -> bool {
        self.sem_gate.is_some()
    }

    pub fn cavity(&self) -> Option<Arc<CavityWeights>> {
        self.cavity.clone()
    }

    fn run_gru_dir(g: &GruDir, seq: &[Vec<f32>], reverse: bool) -> Vec<Vec<f32>> {
        let t_len = seq.len();
        let hid = g.b_ih.len() / 3;
        let mut out = vec![vec![0.0f32; hid]; t_len];
        let mut h = vec![0.0f32; hid];
        let mut gi = vec![0.0f32; 3 * hid];
        let mut gh = vec![0.0f32; 3 * hid];
        let cols_in = g.w_ih.cols;
        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let x = &seq[t];
            for r in 0..3 * hid {
                let wr = &g.w_ih.data[r * cols_in..(r + 1) * cols_in];
                let mut acc = g.b_ih[r];
                for c in 0..cols_in {
                    acc += wr[c] * x[c];
                }
                gi[r] = acc;
            }
            for r in 0..3 * hid {
                let wr = &g.w_hh.data[r * hid..(r + 1) * hid];
                let mut acc = g.b_hh[r];
                for c in 0..hid {
                    acc += wr[c] * h[c];
                }
                gh[r] = acc;
            }
            for j in 0..hid {
                let r_g = sigmoid_f32(gi[j] + gh[j]);
                let z_g = sigmoid_f32(gi[hid + j] + gh[hid + j]);
                let n_g = tanh_f32(gi[2 * hid + j] + r_g * gh[2 * hid + j]);
                h[j] = (1.0 - z_g) * n_g + z_g * h[j];
            }
            out[t].copy_from_slice(&h);
        }
        out
    }

    fn run_block(&self, blk: &ConformerBlock, x: &mut [Vec<f32>]) {
        let t_len = x.len();
        let d = self.d_model;
        let mut ln_buf = vec![0.0f32; d];
        let mut mid2 = vec![0.0f32; d * 2];
        let mut out_buf = vec![0.0f32; d];

        // 1. 0.5 * ff1
        for xt in x.iter_mut() {
            blk.ff1_ln.apply_into(xt, &mut ln_buf);
            blk.ff1_l1.apply(&ln_buf, &mut mid2);
            for v in mid2.iter_mut() {
                *v = silu_f32(*v);
            }
            blk.ff1_l2.apply(&mid2, &mut out_buf);
            for c in 0..d {
                xt[c] += 0.5 * out_buf[c];
            }
        }

        // 2. Multihead Self-Attention
        let mut qkv = vec![vec![0.0f32; d * 3]; t_len];
        for t in 0..t_len {
            blk.attn_ln.apply_into(&x[t], &mut ln_buf);
            blk.attn_in.apply(&ln_buf, &mut qkv[t]);
        }
        let hd = d / self.n_heads;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let mut attn_cat = vec![vec![0.0f32; d]; t_len];
        let mut scores = vec![0.0f32; t_len];
        for h_idx in 0..self.n_heads {
            let off = h_idx * hd;
            for t in 0..t_len {
                let q = &qkv[t][off..off + hd];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..t_len {
                    let k = &qkv[s][d + off..d + off + hd];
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
                    let v = &qkv[s][2 * d + off..2 * d + off + hd];
                    for j in 0..hd {
                        dst[j] += w * v[j];
                    }
                }
            }
        }
        for t in 0..t_len {
            blk.attn_out.apply(&attn_cat[t], &mut out_buf);
            for c in 0..d {
                x[t][c] += out_buf[c];
            }
        }

        // 3. Convolution module: LN -> pw1 -> GLU -> dw_conv1d -> GroupNorm(8) -> SiLU -> pw2
        let mut glu = vec![vec![0.0f32; d]; t_len];
        for t in 0..t_len {
            blk.conv_ln.apply_into(&x[t], &mut ln_buf);
            blk.conv_pw1.apply(&ln_buf, &mut mid2);
            for c in 0..d {
                glu[t][c] = mid2[c] * sigmoid_f32(mid2[d + c]);
            }
        }
        let pad = (self.kernel / 2) as isize;
        let mut dw = vec![vec![0.0f32; d]; t_len];
        for c in 0..d {
            let wc = blk.conv_dw_w.row(c);
            let bc = blk.conv_dw_b[c];
            for t in 0..t_len {
                let mut acc = bc;
                for ki in 0..self.kernel {
                    let s = t as isize + ki as isize - pad;
                    if s >= 0 && (s as usize) < t_len {
                        acc += wc[ki] * glu[s as usize][c];
                    }
                }
                dw[t][c] = acc;
            }
        }
        // PyTorch GroupNorm(8, D) over (C_group, T)
        let n_grp = 8usize;
        let c_per_g = d / n_grp;
        let inv_cnt = 1.0 / ((c_per_g * t_len) as f32);
        for g_idx in 0..n_grp {
            let c0 = g_idx * c_per_g;
            let c1 = c0 + c_per_g;
            let mut mean = 0.0f32;
            for t in 0..t_len {
                for c in c0..c1 {
                    mean += dw[t][c];
                }
            }
            mean *= inv_cnt;
            let mut var = 0.0f32;
            for t in 0..t_len {
                for c in c0..c1 {
                    let diff = dw[t][c] - mean;
                    var += diff * diff;
                }
            }
            let inv_std = 1.0 / (var * inv_cnt + 1e-5).sqrt();
            for t in 0..t_len {
                for c in c0..c1 {
                    let norm_v = (dw[t][c] - mean) * inv_std * blk.conv_gn_w[c] + blk.conv_gn_b[c];
                    dw[t][c] = silu_f32(norm_v);
                }
            }
        }
        for t in 0..t_len {
            blk.conv_pw2.apply(&dw[t], &mut out_buf);
            for c in 0..d {
                x[t][c] += out_buf[c];
            }
        }

        // 4. 0.5 * ff2 + out_ln
        for xt in x.iter_mut() {
            blk.ff2_ln.apply_into(xt, &mut ln_buf);
            blk.ff2_l1.apply(&ln_buf, &mut mid2);
            for v in mid2.iter_mut() {
                *v = silu_f32(*v);
            }
            blk.ff2_l2.apply(&mid2, &mut out_buf);
            for c in 0..d {
                xt[c] += 0.5 * out_buf[c];
            }
            blk.out_ln.apply_into(xt, &mut ln_buf);
            xt.copy_from_slice(&ln_buf);
        }
    }

    fn encode_hidden_with_sem(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
        sem64: Option<&[[f32; 64]]>,
        for_pause: bool,
    ) -> Vec<Vec<f32>> {
        let t_len = cat.len();
        if t_len == 0 {
            return Vec::new();
        }
        let d = self.d_model;
        let mut x = vec![vec![0.0f32; d]; t_len];
        let mut raw = vec![0.0f32; 120];
        let mut lin_out = vec![0.0f32; d];
        for t in 0..t_len {
            let mut off = 0usize;
            for (mat, idx) in [
                (&self.e_base, cat[t][0]),
                (&self.e_man, cat[t][1]),
                (&self.e_tone, cat[t][2]),
                (&self.e_stress, cat[t][3]),
                (&self.e_pr, cat[t][4]),
                (&self.e_pos, cat[t][5]),
            ] {
                let row = mat.row(idx.min(mat.rows - 1));
                raw[off..off + row.len()].copy_from_slice(row);
                off += row.len();
            }
            raw[off..off + 24].copy_from_slice(&cont[t]);
            self.in_l.apply(&raw, &mut lin_out);
            self.in_ln.apply_into(&lin_out, &mut x[t]);
            for v in x[t].iter_mut() {
                *v = silu_f32(*v);
            }
        }

        for blk in &self.blocks {
            self.run_block(blk, &mut x);
        }

        // 2-layer BiGRU + residual post_ln
        let f0 = Self::run_gru_dir(&self.gru_l0_f, &x, false);
        let r0 = Self::run_gru_dir(&self.gru_l0_r, &x, true);
        let mut l0 = vec![vec![0.0f32; d]; t_len];
        let hid = d / 2;
        for t in 0..t_len {
            l0[t][0..hid].copy_from_slice(&f0[t]);
            l0[t][hid..d].copy_from_slice(&r0[t]);
        }
        let f1 = Self::run_gru_dir(&self.gru_l1_f, &l0, false);
        let r1 = Self::run_gru_dir(&self.gru_l1_r, &l0, true);

        let mut h = vec![0.0f32; d];
        let mut hs = vec![vec![0.0f32; d]; t_len];
        for t in 0..t_len {
            for j in 0..hid {
                h[j] = x[t][j] + f1[t][j];
                h[hid + j] = x[t][hid + j] + r1[t][j];
            }
            self.post_ln.apply_into(&h, &mut hs[t]);
        }
        if let (Some(sg), Some(s64)) = (&self.sem_gate, sem64) {
            let apply_here = sg.scope == 0 || (sg.scope == 1 && for_pause);
            let k = tanh_f32(sg.gate_raw);
            if apply_here && k.abs() > 1e-7 {
                let mut delta = vec![0.0f32; d];
                for t in 0..t_len {
                    if let Some(row) = s64.get(t) {
                        sg.proj.apply(row, &mut delta);
                        for c in 0..d {
                            hs[t][c] += k * delta[c];
                        }
                    }
                }
            }
        }
        hs
    }

    /// Forward pass from pre-encoded categorical `[6]` and continuous `[24]` features per segment.
    /// Returns `[f32; 17]` per segment plus optional `[f32; 12]` 4-ch extra vowel splines (`flags & 1`)
    /// and optional `[f32; 3]` per-syllable glottal source dynamics (`flags & 4`: `[d_oq, d_asym, d_asp]`).
    /// Delegates to [`Self::predict_encoded_all_v5`] with no semantic features, so callers that
    /// predate `CHCF0005` keep the same signature. A model without `ProsodyBrainV5` is unchanged.
    pub fn predict_encoded_all(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
    ) -> (Vec<[f32; 17]>, Option<Vec<[f32; 12]>>, Option<Vec<[f32; 3]>>) {
        self.predict_encoded_all_v5(cat, cont, None)
    }

    /// [`Self::predict_encoded_all`] plus optional 8-dim semantic features for `CHCF0005`.
    /// `sem` aligns 1-to-1 with `cat`. Missing rows are zeros. When `prosody_v5` is absent the
    /// numeric path is the legacy head stack.
    pub fn predict_encoded_all_v5(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
        sem: Option<&[[f32; 8]]>,
    ) -> (Vec<[f32; 17]>, Option<Vec<[f32; 12]>>, Option<Vec<[f32; 3]>>) {
        self.predict_encoded_all_v5_ext(cat, cont, sem, None)
    }

    /// Attach or detach an optional `CHSM0001` neural semantic encoder (`sem_dim=64` appended to `sem8`).
    pub fn set_semantic_model(&mut self, sem: Option<Arc<SemanticModel>>) {
        self.semantic = sem;
    }

    pub fn has_semantic_model(&self) -> bool {
        self.semantic.is_some()
    }

    pub fn prosody_sem_dim(&self) -> usize {
        self.prosody_v5.as_ref().map_or(0, |v| v.sem_dim)
    }

    /// [`Self::predict_encoded_all_v5`] with optional 64-dim neural semantic embeddings from `CHSM0001`.
    pub fn predict_encoded_all_v5_ext(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
        sem: Option<&[[f32; 8]]>,
        sem64: Option<&[[f32; 64]]>,
    ) -> (Vec<[f32; 17]>, Option<Vec<[f32; 12]>>, Option<Vec<[f32; 3]>>) {
        let hs = self.encode_hidden_with_sem(cat, cont, sem64, false);
        let t_len = hs.len();
        if t_len == 0 {
            return (Vec::new(), None, None);
        }
        let mut m128 = vec![0.0f32; 128];
        let mut m64 = vec![0.0f32; 64];
        let mut out_f0 = [0.0f32; 3];
        let mut out_dur = [0.0f32; 1];
        let mut out_br = [0.0f32; 1];
        let mut out_art = [0.0f32; 12];
        let mut out_ex = [0.0f32; 12];
        let mut out_src = [0.0f32; 3];
        let mut preds = Vec::with_capacity(t_len);
        let mut extras = self.head_art4_extra.as_ref().map(|_| Vec::with_capacity(t_len));
        let mut srcs = self.head_src.as_ref().map(|_| Vec::with_capacity(t_len));

        for h_ln in &hs {
            self.head_f0.l1.apply(h_ln, &mut m128);
            for v in m128.iter_mut() { *v = silu_f32(*v); }
            self.head_f0.l2.apply(&m128, &mut out_f0);

            self.head_dur.l1.apply(h_ln, &mut m128);
            for v in m128.iter_mut() { *v = silu_f32(*v); }
            self.head_dur.l2.apply(&m128, &mut out_dur);

            self.head_br.l1.apply(h_ln, &mut m64);
            for v in m64.iter_mut() { *v = silu_f32(*v); }
            self.head_br.l2.apply(&m64, &mut out_br);

            self.head_art.l1.apply(h_ln, &mut m128);
            for v in m128.iter_mut() { *v = silu_f32(*v); }
            self.head_art.l2.apply(&m128, &mut out_art);

            let mut row = [0.0f32; 17];
            row[0..3].copy_from_slice(&out_f0);
            row[3] = out_dur[0];
            row[4] = 0.20 * tanh_f32(out_br[0]);
            for k in 0..12 {
                row[5 + k] = 0.38 * tanh_f32(out_art[k]);
            }
            preds.push(row);

            if let (Some(hx), Some(ex_vec)) = (&self.head_art4_extra, &mut extras) {
                hx.l1.apply(h_ln, &mut m128);
                for v in m128.iter_mut() { *v = silu_f32(*v); }
                hx.l2.apply(&m128, &mut out_ex);
                let mut ex_row = [0.0f32; 12];
                for k in 0..12 {
                    ex_row[k] = 0.35 * tanh_f32(out_ex[k]);
                }
                ex_vec.push(ex_row);
            }

            if let (Some(hs_head), Some(src_vec)) = (&self.head_src, &mut srcs) {
                hs_head.l1.apply(h_ln, &mut m64);
                for v in m64.iter_mut() { *v = silu_f32(*v); }
                hs_head.l2.apply(&m64, &mut out_src);
                src_vec.push([
                    0.15 * tanh_f32(out_src[0]),
                    0.35 * tanh_f32(out_src[1]),
                    0.055 * tanh_f32(out_src[2]),
                ]);
            }
        }
        if let Some(v5) = &self.prosody_v5 {
            Self::refine_prosody_v5(v5, self.d_model, cat, &hs, sem, sem64, &mut preds);
        }
        (preds, extras, srcs)
    }

    /// Replace `row[0..5]` with the `CHCF0005` prosody brain. `row[5..17]` is left as `head_art` wrote it.
    fn refine_prosody_v5(
        v5: &ProsodyBrainV5,
        d: usize,
        cat: &[[usize; 6]],
        hs: &[Vec<f32>],
        sem: Option<&[[f32; 8]]>,
        sem64: Option<&[[f32; 64]]>,
        preds: &mut [[f32; 17]],
    ) {
        let t_len = hs.len();
        if t_len == 0 || preds.len() != t_len || d == 0 {
            return;
        }
        let mut sem_rows = vec![[0.0f32; 8]; t_len];
        if let Some(src) = sem {
            for (dst, row) in sem_rows.iter_mut().zip(src.iter()) {
                *dst = *row;
            }
        }

        let sem_dim = v5.sem_dim;
        let mut concat = vec![0.0f32; d + sem_dim];
        let mut proj = vec![0.0f32; d];
        let mut ln_buf = vec![0.0f32; d];
        let mut h_sem = Vec::with_capacity(t_len);
        for t in 0..t_len {
            concat[..d].copy_from_slice(&hs[t]);
            concat[d..d + 8].copy_from_slice(&sem_rows[t]);
            if sem_dim == 72 {
                if let Some(src64) = sem64.and_then(|s| s.get(t)) {
                    concat[d + 8..d + 72].copy_from_slice(src64);
                } else {
                    concat[d + 8..d + 72].fill(0.0);
                }
            }
            v5.sem_proj.apply(&concat, &mut proj);
            v5.sem_ln.apply_into(&proj, &mut ln_buf);
            for v in ln_buf.iter_mut() {
                *v = silu_f32(*v);
            }
            h_sem.push(ln_buf.clone());
        }

        let mut h_pool = vec![0.0f32; d];
        for row in &h_sem {
            for c in 0..d {
                h_pool[c] += row[c];
            }
        }
        let inv_t = 1.0 / (t_len as f32);
        for c in 0..d {
            h_pool[c] *= inv_t;
        }

        let mut prior_h = vec![0.0f32; 64];
        v5.prior_l1.apply(&h_pool, &mut prior_h);
        for v in prior_h.iter_mut() {
            *v = silu_f32(*v);
        }
        let mut prior_out = vec![0.0f32; 16];
        v5.prior_l2.apply(&prior_h, &mut prior_out);

        let seed = prosody_v5_style_seed(cat, &sem_rows);
        let mut rng = Mulberry32::new(seed);
        let mut z = [0.0f32; 8];
        for k in 0..8 {
            let r0 = rng.next();
            let r1 = rng.next();
            let r2 = rng.next();
            let r3 = rng.next();
            let u = ((r0 + r1 + r2 + r3 - 2.0) * 1.7320508075688772).clamp(-1.5, 1.5);
            let std_k = exp(f64::from(prior_out[8 + k].clamp(-4.0, 0.5))) as f32;
            z[k] = prior_out[k] + 0.90 * std_k * (u as f32);
        }

        let mut z_emb = vec![0.0f32; d];
        v5.z_proj.apply(&z, &mut z_emb);
        for row in &mut h_sem {
            for c in 0..d {
                row[c] += z_emb[c];
            }
        }

        let fwd = Self::run_gru_dir(&v5.gru_f, &h_sem, false);
        let rev = Self::run_gru_dir(&v5.gru_r, &h_sem, true);
        let hid = d / 2;
        let mut mixed = vec![0.0f32; d];
        let mut h_pros = vec![0.0f32; d];
        let mut m128 = vec![0.0f32; 128];
        let mut m64 = vec![0.0f32; 64];
        let mut out_f0 = [0.0f32; 3];
        let mut out_dur = [0.0f32; 1];
        let mut out_br = [0.0f32; 1];
        for t in 0..t_len {
            mixed[..hid].copy_from_slice(&fwd[t]);
            mixed[hid..].copy_from_slice(&rev[t]);
            for c in 0..d {
                mixed[c] += h_sem[t][c];
            }
            v5.pros_ln.apply_into(&mixed, &mut h_pros);

            v5.head_f0.l1.apply(&h_pros, &mut m128);
            for v in m128.iter_mut() { *v = silu_f32(*v); }
            v5.head_f0.l2.apply(&m128, &mut out_f0);

            v5.head_dur.l1.apply(&h_pros, &mut m128);
            for v in m128.iter_mut() { *v = silu_f32(*v); }
            v5.head_dur.l2.apply(&m128, &mut out_dur);

            v5.head_br.l1.apply(&h_pros, &mut m64);
            for v in m64.iter_mut() { *v = silu_f32(*v); }
            v5.head_br.l2.apply(&m64, &mut out_br);

            preds[t][0..3].copy_from_slice(&out_f0);
            preds[t][3] = out_dur[0];
            preds[t][4] = 0.20 * tanh_f32(out_br[0]);
        }
    }

    /// Forward pass from pre-encoded categorical `[6]` and continuous `[24]` features per segment.
    /// Returns `[f32; 17]` per segment plus optional `[f32; 12]` 4-ch extra vowel splines (`CHCF0002`).
    pub fn predict_encoded_full(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
    ) -> (Vec<[f32; 17]>, Option<Vec<[f32; 12]>>) {
        let (p, e, _) = self.predict_encoded_all(cat, cont);
        (p, e)
    }

    /// Forward pass from pre-encoded categorical `[6]` and continuous `[24]` features per segment.
    /// Returns `[f32; 17]` per segment: `[f0_on, f0_mid, f0_off, log_dur, breath, artic_3pt(12)]`.
    pub fn predict_encoded(&self, cat: &[[usize; 6]], cont: &[[f32; 24]]) -> Vec<[f32; 17]> {
        self.predict_encoded_full(cat, cont).0
    }

    /// Predict per-segment `(pause_prob, expected_pause_dur_s)` using the `CHCF0002` `HeadPause`.
    pub fn predict_pause_encoded(&self, cat: &[[usize; 6]], cont: &[[f32; 24]]) -> Option<Vec<(f32, f32)>> {
        self.predict_pause_encoded_with_sem(cat, cont, None)
    }

    /// Predict per-segment `(pause_prob, expected_pause_dur_s)` with optional `CHSM0001` `sem64` features.
    pub fn predict_pause_encoded_with_sem(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
        sem64: Option<&[[f32; 64]]>,
    ) -> Option<Vec<(f32, f32)>> {
        let hp = self.head_pause.as_ref()?;
        let hs = self.encode_hidden_with_sem(cat, cont, sem64, true);
        let mut m160 = vec![0.0f32; 160];
        let mut m80 = vec![0.0f32; 80];
        let mut out2 = [0.0f32; 2];
        let mut res = Vec::with_capacity(hs.len());
        for h_ln in &hs {
            hp.l1.apply(h_ln, &mut m160);
            for v in m160.iter_mut() { *v = silu_f32(*v); }
            hp.l2.apply(&m160, &mut m80);
            for v in m80.iter_mut() { *v = silu_f32(*v); }
            hp.l3.apply(&m80, &mut out2);
            let prob = sigmoid_f32(out2[0]);
            let dur = 0.45 * sigmoid_f32(out2[1]);
            res.push((prob, prob * dur));
        }
        Some(res)
    }

    /// Zero-auto-cut neural phrasing in pure Rust (`CHCF0002` `HeadPause` v3.5):
    /// Takes punctuation-only phrases (from `EnglishG2P::to_phrases_raw`), preserves explicit
    /// punctuation pauses and guards questions/alternatives/exclamations, emits Tier-1 audible
    /// `Continuation` pauses at high-confidence breaks (`p >= 0.58 && d >= 0.065`) and Tier-2
    /// balanced neural `Flat` prosodic junctures (`0.04s` if `p >= 0.25` else `0.0s`) on clauses
    /// `>= 7` words (recursively splitting `>= 10`-word unpunctuated chunks while never isolating
    /// a 1-word tail).
    pub fn rephrase_english_raw(&self, phrases: &[Phrase], is_female: bool) -> Vec<Phrase> {
        if phrases.is_empty() || self.head_pause.is_none() {
            return phrases.to_vec();
        }
        let dummy_plan = Plan::default();
        let (cat, cont, flat) = encode_english_phrases(phrases, &dummy_plan, is_female);
        let sem64 = if self.sem_gate.is_some() {
            self.semantic.as_ref().map(|sm| sm.encode_english_phrases_raw(phrases))
        } else {
            None
        };
        let Some(pauses) = self.predict_pause_encoded_with_sem(&cat, &cont, sem64.as_deref()) else {
            return phrases.to_vec();
        };
        if pauses.len() != flat.len() || flat.is_empty() {
            return phrases.to_vec();
        }

        let p_thr = 0.58f32;
        let d_thr = 0.065f32;
        let p_flat = 0.020f32;
        let p_light = 0.25f32;
        let mut out: Vec<Phrase> = Vec::with_capacity(phrases.len() + 2);
        let mut offset = 0usize;

        for ph in phrases {
            let n_seg = ph.segments.len();
            let mut word_spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut ws = 0usize;
            for (i, s) in ph.segments.iter().enumerate() {
                if s.word_end == Some(true) || i + 1 == n_seg {
                    word_spans.push((ws, i + 1, offset + i));
                    ws = i + 1;
                }
            }
            let n_w = word_spans.len();

            if n_w < 7
                || matches!(
                    ph.intonation,
                    Intonation::Question | Intonation::Alternative | Intonation::Exclamation
                )
            {
                out.push(ph.clone());
                offset += n_seg;
                continue;
            }

            // Tier-1: high-confidence audible pauses (min 3 words on each side)
            let mut cands_t1: Vec<(f32, usize, f64)> = Vec::new();
            for wi in 2..(n_w - 3) {
                let sfl_i = word_spans[wi].2;
                if sfl_i < pauses.len() {
                    let (pp, pd) = pauses[sfl_i];
                    if pp >= p_thr && pd >= d_thr {
                        cands_t1.push((pp * pd, wi + 1, (pd as f64).clamp(0.06, 0.24)));
                    }
                }
            }
            cands_t1.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut splits: Vec<(usize, Intonation, f64)> = Vec::new();
            for &(_, w_cut, b_pause) in &cands_t1 {
                if splits.iter().all(|&(cw, _, _)| cw.abs_diff(w_cut) >= 3) {
                    splits.push((w_cut, Intonation::Continuation, b_pause));
                }
            }

            // Tier-2: balance-weighted neural Flat prosodic junctures (recurse on >= 10-word chunks)
            fn split_chunk(
                w0: usize,
                w1: usize,
                depth: usize,
                word_spans: &[(usize, usize, usize)],
                pauses: &[(f32, f32)],
                p_flat: f32,
                p_light: f32,
                splits: &mut Vec<(usize, Intonation, f64)>,
            ) {
                let cw = w1.saturating_sub(w0);
                let min_chunk = if depth > 0 { 10 } else { 7 };
                if cw < min_chunk {
                    return;
                }
                let min_l = 3usize;
                let min_r = if cw >= 10 { 3 } else { 2 };
                if cw <= min_l + min_r - 1 {
                    return;
                }
                let mut best: Option<(f32, usize, f32)> = None;
                for wi in (w0 + min_l - 1)..(w1 - min_r) {
                    let sfl_i = word_spans[wi].2;
                    if sfl_i < pauses.len() {
                        let pp = pauses[sfl_i].0;
                        if pp >= p_flat {
                            let frac = ((wi + 1) - w0) as f32 / cw as f32;
                            let score = pp * (1.0 - 0.35 * (frac - 0.5).abs());
                            if best.is_none_or(|b| score > b.0) {
                                best = Some((score, wi + 1, pp));
                            }
                        }
                    }
                }
                if best.is_none() && cw >= 10 {
                    for wi in (w0 + min_l - 1)..(w1 - min_r) {
                        let sfl_i = word_spans[wi].2;
                        let pp = if sfl_i < pauses.len() { pauses[sfl_i].0 } else { 0.0 };
                        let frac = ((wi + 1) - w0) as f32 / cw as f32;
                        let score = (pp + 1e-4) * (1.0 - 0.50 * (frac - 0.5).abs());
                        if best.is_none_or(|b| score > b.0) {
                            best = Some((score, wi + 1, pp));
                        }
                    }
                }
                if let Some((_, cut, pp)) = best {
                    let bp = if pp >= p_light { 0.04 } else { 0.0 };
                    splits.push((cut, Intonation::Flat, bp));
                    split_chunk(w0, cut, depth + 1, word_spans, pauses, p_flat, p_light, splits);
                    split_chunk(cut, w1, depth + 1, word_spans, pauses, p_flat, p_light, splits);
                }
            }

            splits.sort_by_key(|x| x.0);
            let mut bounds = Vec::with_capacity(splits.len() + 2);
            bounds.push(0usize);
            for &(cw, _, _) in &splits {
                bounds.push(cw);
            }
            bounds.push(n_w);
            for bi in 0..(bounds.len() - 1) {
                split_chunk(bounds[bi], bounds[bi + 1], 0, &word_spans, &pauses, p_flat, p_light, &mut splits);
            }
            splits.sort_by_key(|x| x.0);

            if splits.is_empty() {
                out.push(ph.clone());
            } else {
                let mut prev_w = 0usize;
                for &(sp_w, sp_tone, sp_dur) in &splits {
                    let s0 = word_spans[prev_w].0;
                    let s1 = word_spans[sp_w - 1].1;
                    let w_slice = if ph.words.len() == n_w {
                        ph.words[prev_w..sp_w].to_vec()
                    } else {
                        Vec::new()
                    };
                    out.push(Phrase {
                        segments: ph.segments[s0..s1].to_vec(),
                        intonation: sp_tone,
                        pause: sp_dur,
                        words: w_slice,
                    });
                    prev_w = sp_w;
                }
                let s0 = word_spans[prev_w].0;
                let s1 = word_spans[n_w - 1].1;
                let w_slice = if ph.words.len() == n_w {
                    ph.words[prev_w..n_w].to_vec()
                } else {
                    Vec::new()
                };
                out.push(Phrase {
                    segments: ph.segments[s0..s1].to_vec(),
                    intonation: ph.intonation,
                    pause: ph.pause,
                    words: w_slice,
                });
            }
            offset += n_seg;
        }
        out
    }

    /// End-to-end pure-Rust feature encoding + Conformer F0 prosody application on a planned English utterance.
    /// Matches `featurizer.py` + `eval_plbert_stage1.py` (slope-vs-accent detrend, log-F0 blend,
    /// post-blend AC variance restoration, and strict `?`-question / short-utterance guards).
    pub fn apply_english_prosody(
        &self,
        phrases: &[Phrase],
        plan: &mut Plan,
        is_female: bool,
        base_f0: f64,
        _text_has_q: bool,
        cfg: &ProsodyConfig,
    ) -> bool {
        let (cat, cont, flat) = encode_english_phrases(phrases, plan, is_female);
        let has_sem64 =
            self.prosody_v5.as_ref().is_some_and(|v| v.sem_dim == 72) && self.semantic.is_some();
        Self::apply_with_predictions(phrases, plan, base_f0, cfg, flat, has_sem64, |plan| {
            let sem = self.prosody_v5.as_ref().map(|_| encode_english_semantic_features(phrases, plan));
            let sem64 = if has_sem64 {
                self.semantic.as_ref().map(|sm| sm.encode_english_phrases(phrases, plan))
            } else {
                None
            };
            let (preds, extras, srcs) =
                self.predict_encoded_all_v5_ext(&cat, &cont, sem.as_deref(), sem64.as_deref());
            EnglishPredictions { preds, extras, srcs, sem, has_full_prosody: self.has_full_prosody }
        })
    }

    // Defer prediction until after the line guards. Timing, contour and gesture edits can
    // then be exercised with deterministic predictions independently of the model file.
    fn apply_with_predictions(
        phrases: &[Phrase],
        plan: &mut Plan,
        base_f0: f64,
        cfg: &ProsodyConfig,
        mut flat: Vec<FlatSegMeta>,
        has_sem64: bool,
        predict: impl FnOnce(&Plan) -> EnglishPredictions,
    ) -> bool {
        if flat.is_empty() {
            return false;
        }
        let n_words = flat.iter().filter(|s| s.word_end).count();
        let has_q = !cfg.v6_phrase_q && cfg.q_guard && phrases.iter().any(|p| p.intonation.is_question());
        let end_is_q = if cfg.v6_phrase_q {
            phrases.last().is_some_and(|p| p.intonation.is_question())
        } else {
            has_q
        };
        let allow_q_non_f0 = cfg.q_art_unlock || has_sem64;
        let allow_short = cfg.v6_short_chcf && n_words >= 1 && flat.len() >= 2;
        if (n_words <= 3 && !allow_short) || (has_q && !allow_q_non_f0) {
            return false;
        }
        let short_scale = if cfg.v6_short_chcf && n_words <= 3 {
            (n_words as f64 / 4.0).clamp(0.35, 1.0)
        } else {
            1.0
        };
        let scaled = |gain: f64| if short_scale < 1.0 { gain * short_scale } else { gain };
        let EnglishPredictions { preds, extras, srcs, sem, has_full_prosody } = predict(plan);
        let has_v5 = sem.is_some();

        // Optional duration-weighted vowel (+ full all-segment when `flags & 16` CHCF0004) timing contrast.
        let predict_dur = cfg.a_dur_zm > 0.0 || has_full_prosody;
        if (predict_dur || cfg.v6_event_plan) && !plan.segments.is_empty() {
            let mut v_idx = Vec::new();
            for (i, s) in flat.iter().enumerate() {
                if s.is_vowel {
                    v_idx.push(i);
                }
            }
            let warp_dur = predict_dur && (v_idx.len() >= 3 || (cfg.v6_short_chcf && !v_idx.is_empty()));
            if warp_dur || cfg.v6_event_plan {
                let eff_a_dur = scaled(if has_full_prosody { 0.90 } else { cfg.a_dur_zm });
                let a_dur_son = scaled(cfg.a_dur_son);
                let mut w_sum = 0.0f64;
                let mut wl_sum = 0.0f64;
                for &i in &v_idx {
                    let bd = (flat[i].t1 - flat[i].t0).max(0.02);
                    let dl = eff_a_dur * (preds[i][3] as f64);
                    w_sum += bd;
                    wl_sum += bd * dl;
                }
                let mean_log = if v_idx.len() == 1 { 0.0 } else { wl_sum / w_sum.max(1e-6) };
                let mut seg_muls = vec![1.0f64; plan.segments.len()];
                let mut si = 0usize;
                let d_lo = if has_full_prosody { 0.55 } else { cfg.dur_lo.clamp(0.62, 0.95) };
                let d_hi = if has_full_prosody { 1.85 } else { cfg.dur_hi.clamp(1.05, 1.55) };
                let mut son_mu = 0.0f64;
                let mut son_n = 0usize;
                if a_dur_son > 1e-4 {
                    for (i, s) in flat.iter().enumerate() {
                        if s.is_sonorant && !s.is_vowel {
                            son_mu += preds[i][3] as f64;
                            son_n += 1;
                        }
                    }
                    if son_n > 0 {
                        son_mu /= son_n as f64;
                    }
                }
                for (i, s) in flat.iter().enumerate() {
                    let n_sub = if s.is_diph { 2 } else { 1 };
                    if warp_dur && s.is_vowel {
                        let bd = (s.t1 - s.t0).max(0.015);
                        let dl = if has_full_prosody {
                            (eff_a_dur * (preds[i][3] as f64) - 0.35 * mean_log).clamp(-0.55, 0.62)
                        } else {
                            (eff_a_dur * (preds[i][3] as f64) - mean_log).clamp(-0.28, 0.34)
                        };
                        let mut sc = crate::math::exp(dl);
                        if let Some(ref sem_rows) = sem {
                            if let Some(sr) = sem_rows.get(i) {
                                if sr[6] > 0.5 && s.stress > 0 {
                                    // Phrase-final stressed nuclear vowel unfolding (boy /ɔɪ/, dry /aɪ/, field)
                                    // without over-stretching unstressed final schwa (e.g. "lonesome").
                                    sc *= 1.10;
                                } else if sr[2] > 0.5 {
                                    // Pre-boundary lengthening at syntactic clause pivots (rug|onto, book|informs, water|in)
                                    sc *= 1.08;
                                }
                            }
                        }
                        let fl = if has_full_prosody {
                            if s.is_diph { 0.085 } else if s.stress > 0 { 0.065 } else { 0.042 }
                        } else if s.is_diph {
                            0.095
                        } else if s.stress > 0 {
                            0.075
                        } else {
                            0.045
                        };
                        let hi_cap = if has_full_prosody { 0.320 } else { 0.250 };
                        sc = sc.clamp(fl / bd, hi_cap / bd).clamp(d_lo, d_hi);
                        if v_idx.len() < 3 {
                            sc = sc.clamp(0.80, 1.25);
                        }
                        for k in 0..n_sub {
                            if si + k < seg_muls.len() {
                                seg_muls[si + k] = sc;
                            }
                        }
                    } else if warp_dur && has_full_prosody {
                        let bd = (s.t1 - s.t0).max(0.015);
                        let dl = (scaled(0.76) * (preds[i][3] as f64)).clamp(-0.42, 0.55);
                        let fl = match s.manner_id {
                            5 => 0.072,
                            4 if s.is_sibilant => if s.is_voiceless { 0.058 } else { 0.048 },
                            4 => if s.is_voiceless { 0.046 } else { 0.038 },
                            2 => if s.is_voiceless { 0.048 } else { 0.040 },
                            3 => 0.040,
                            8 | 10 => 0.022,
                            _ => 0.034,
                        };
                        let mut sc = crate::math::exp(dl);
                        if s.is_sonorant {
                            if let Some(ref sem_rows) = sem {
                                if let Some(sr) = sem_rows.get(i) {
                                    if sr[6] > 0.5 {
                                        // Phrase-final sonorant coda unfolding (/ɫ, m, n, ŋ, ɹ/ decay)
                                        sc *= 1.16;
                                    }
                                }
                            }
                        }
                        let sc = sc.clamp(fl / bd, 0.220 / bd).clamp(0.58, 1.75);
                        if si < seg_muls.len() {
                            seg_muls[si] = sc;
                        }
                    } else if warp_dur && a_dur_son > 1e-4 && s.is_sonorant && son_n >= 2 {
                        let dl = (a_dur_son * ((preds[i][3] as f64) - son_mu)).clamp(-0.24, 0.26);
                        let sc = crate::math::exp(dl).clamp(0.78, 1.28);
                        if si < seg_muls.len() {
                            seg_muls[si] = sc;
                        }
                    }
                    // Apply floors after either duration head, before the single time warp.
                    // Affricates (5) already have a separate, longer hold in the full head.
                    if cfg.v6_event_plan && si < seg_muls.len() {
                        let floor = match s.manner_id {
                            2 => if s.is_voiceless { 0.052 } else { 0.042 },
                            3 if s.phrase_end => 0.065,
                            _ => 0.0,
                        };
                        if floor > 0.0 {
                            let bd = (s.t1 - s.t0).max(1e-6);
                            seg_muls[si] = seg_muls[si].max(floor / bd).min(2.0);
                        }
                    }
                    si += n_sub;
                }
                apply_plan_time_warp(plan, &seg_muls);
                // Refresh flat segment bounds from warped plan
                let mut si = 0usize;
                for s in flat.iter_mut() {
                    let n_sub = if s.is_diph { 2 } else { 1 };
                    if si < plan.segments.len() {
                        s.t0 = plan.segments[si].t0;
                        let end_i = (si + n_sub - 1).min(plan.segments.len() - 1);
                        s.t1 = plan.segments[end_i].t1;
                    }
                    si += n_sub;
                }
            }
        }

        // A question-only line can still use duration, source, articulation and breath.
        let eligible = |s: &FlatSegMeta| s.is_sonorant && !(cfg.v6_phrase_q && s.intonation.is_question());
        if !has_q && (!cfg.v6_phrase_q || flat.iter().any(eligible)) {
        let q_spans = question_windows(&flat, cfg.v6_phrase_q);
        // Sample baseline F0 on the 10 ms grid (identical to dumped `f0Frames`)
        let mut base_score = GestureScore::new();
        base_score.add_all(&plan.gestures);
        let n_frames = ((plan.end + 0.3) / 0.01).floor().max(1.0) as usize + 1;
        let mut f0_base = Vec::with_capacity(n_frames);
        let mut voiced_f0 = Vec::with_capacity(n_frames);
        for k in 0..n_frames {
            let t = k as f64 * 0.01;
            let b = base_score.blend(ControlKey::F0, t);
            let hz = if b.weight > 0.0 { b.value } else { base_f0 };
            f0_base.push(hz);
            if hz > 40.0 {
                voiced_f0.push(hz);
            }
        }
        if cfg.v6_phrase_q && flat.iter().filter(|s| eligible(s)).take(2).count() == 2 {
            voiced_f0.clear();
            for s in flat.iter().filter(|s| eligible(s)) {
                let b = base_score.blend(ControlKey::F0, 0.5 * (s.t0 + s.t1));
                voiced_f0.push(if b.weight > 0.0 { b.value } else { base_f0 });
            }
        }
        let med_f0 = if !voiced_f0.is_empty() {
            voiced_f0.sort_by(|a, b| a.total_cmp(b));
            let m = voiced_f0.len();
            if m % 2 == 1 {
                voiced_f0[m / 2]
            } else {
                0.5 * (voiced_f0[m / 2 - 1] + voiced_f0[m / 2])
            }
        } else {
            base_f0
        };

        // Linear slope-vs-accent detrend across voiced sonorants
        let mut son_ts = Vec::new();
        let mut son_ys = Vec::new();
        for (i, s) in flat.iter().enumerate() {
            if eligible(s) {
                son_ts.push(0.5 * (s.t0 + s.t1));
                son_ys.push(preds[i][1] as f64);
            }
        }
        let eff_slope_gain = if has_full_prosody { 1.0 } else { cfg.slope_gain };
        let eff_f0_gain = if has_full_prosody { 1.0 } else { cfg.f0_gain };
        let use_detrend = son_ts.len() >= 3 && (eff_slope_gain - eff_f0_gain).abs() > 1e-4;
        let (t_mu, b_sl, a_ic) = if use_detrend {
            let n = son_ts.len() as f64;
            let tm = son_ts.iter().sum::<f64>() / n;
            let ym = son_ys.iter().sum::<f64>() / n;
            let mut num = 0.0;
            let mut den = 1e-6;
            for (&tk, &yk) in son_ts.iter().zip(son_ys.iter()) {
                let dt = tk - tm;
                num += dt * (yk - ym);
                den += dt * dt;
            }
            (tm, num / den, ym)
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut t_anc = Vec::new();
        let mut hz_anc = Vec::new();
        let mut w_anc = Vec::new();
        for (i, s) in flat.iter().enumerate() {
            if !s.is_sonorant {
                continue;
            }
            let mut eff_a = if has_full_prosody { 0.98 } else { cfg.a_f0 };
            if !has_full_prosody {
                if let Some(a_str) = cfg.a_f0_str {
                    if s.is_vowel && s.stress == 1 {
                        eff_a = a_str;
                    }
                }
            }
            eff_a = scaled(eff_a);
            if (cfg.v6_phrase_q && s.intonation.is_question())
                || (cfg.q_guard && (s.intonation.is_question() || matches!(s.pitch_role, 1 | 5 | 6 | 7 | 8)))
            {
                eff_a = 0.0;
            }
            let dur = (s.t1 - s.t0).max(0.012);
            for (frac, col) in [(0.15, 0usize), (0.50, 1usize), (0.85, 2usize)] {
                let tk = s.t0 + frac * dur;
                let raw_st = preds[i][col] as f64;
                let st_val = if use_detrend {
                    let trend = a_ic + b_sl * (tk - t_mu);
                    eff_slope_gain * trend + eff_f0_gain * (raw_st - trend)
                } else {
                    eff_f0_gain * raw_st
                };
                let nn_hz = med_f0 * pow(2.0, st_val.clamp(-8.5, 10.0) / 12.0);
                t_anc.push(tk);
                hz_anc.push(nn_hz);
                w_anc.push(eff_a);
            }
        }
        if t_anc.len() < 2 {
            return false;
        }

        // Build 10 ms spline grid
        let mut grid_t = Vec::new();
        let mut tg = 0.05;
        let f0_dt = cfg.f0_dt.max(1e-4);
        let t_limit = plan.end + 0.01;
        while tg < t_limit - 1e-9 {
            grid_t.push(tg);
            tg += f0_dt;
        }
        if grid_t.len() < 2 {
            return false;
        }

        let nn_curve: Vec<f64> = grid_t.iter().map(|&t| interp_1d(&t_anc, &hz_anc, t)).collect();
        let mut alpha_curve: Vec<f64> = grid_t.iter().map(|&t| interp_1d(&t_anc, &w_anc, t)).collect();
        if !q_spans.is_empty() {
            for (k, &t) in grid_t.iter().enumerate() {
                if question_distance(&q_spans, t, t) <= 0.0 {
                    alpha_curve[k] = 0.0;
                }
            }
        }

        // [0.2, 0.6, 0.2] edge-padded smoothing
        let m = nn_curve.len();
        let mut nn_sm = vec![0.0; m];
        for k in 0..m {
            let l = nn_curve[k.saturating_sub(1)];
            let c = nn_curve[k];
            let r = nn_curve[(k + 1).min(m - 1)];
            nn_sm[k] = 0.2 * l + 0.6 * c + 0.2 * r;
        }

        let mut log_nn = vec![0.0; m];
        let mut log_bs = vec![0.0; m];
        for k in 0..m {
            let tk = grid_t[k];
            let idx = ((tk / 0.01 + 0.5) as usize).min(f0_base.len() - 1);
            log_bs[k] = ln(f0_base[idx].max(40.0));
            log_nn[k] = ln(nn_sm[k].max(40.0));
        }

        let mut log_blend = vec![0.0; m];
        let eff_a_macro = if has_full_prosody { None } else { cfg.a_macro.map(scaled) };
        if let Some(a_mac) = eff_a_macro {
            // Frequency-split Macro/Local F0 blending:
            // High neural weight on slow phrase-level macro declination (curing Q1 spike + Q3 bulge)
            // while keeping stress-adaptive moderate weight on local word pitch accents (zero WER cost!).
            let sig = (cfg.macro_sigma_s / cfg.f0_dt.max(1e-4)).max(1.0);
            let rad = (2.5 * sig + 0.5) as usize;
            let mut gker = Vec::with_capacity(2 * rad + 1);
            let mut gsum = 0.0;
            for d in -(rad as isize)..=(rad as isize) {
                let df = d as f64 / sig;
                let w = exp(-0.5 * df * df);
                gker.push(w);
                gsum += w;
            }
            for w in gker.iter_mut() {
                *w /= gsum;
            }
            let gauss = |arr: &[f64]| -> Vec<f64> {
                let mut out = vec![0.0; m];
                for k in 0..m {
                    let mut acc = 0.0;
                    for (j, &w) in gker.iter().enumerate() {
                        let ii = (k as isize + j as isize - rad as isize).clamp(0, m as isize - 1) as usize;
                        acc += w * arr[ii];
                    }
                    out[k] = acc;
                }
                out
            };
            let lp_nn = gauss(&log_nn);
            let lp_bs = gauss(&log_bs);
            for k in 0..m {
                let ak = alpha_curve[k];
                let am = if ak > 0.01 { a_mac } else { 0.0 };
                let mac = am * lp_nn[k] + (1.0 - am) * lp_bs[k];
                let loc = ak * (log_nn[k] - lp_nn[k]) + (1.0 - ak) * (log_bs[k] - lp_bs[k]);
                log_blend[k] = mac + loc;
            }
        } else {
            for k in 0..m {
                let ak = alpha_curve[k];
                log_blend[k] = ak * log_nn[k] + (1.0 - ak) * log_bs[k];
            }
        }

        // Post-blend AC variance restoration (linear phrase slope untouched)
        let eff_post_ac = if has_full_prosody { 1.0 } else { cfg.post_ac_gain };
        if (eff_post_ac - 1.0).abs() > 1e-4 && m >= 4 {
            let mf = m as f64;
            let t_mu_g = grid_t.iter().sum::<f64>() / mf;
            let y_mu_g = log_blend.iter().sum::<f64>() / mf;
            let mut num = 0.0;
            let mut den = 1e-6;
            for k in 0..m {
                let dt = grid_t[k] - t_mu_g;
                num += dt * (log_blend[k] - y_mu_g);
                den += dt * dt;
            }
            let b_g = num / den;
            for k in 0..m {
                let trend_g = y_mu_g + b_g * (grid_t[k] - t_mu_g);
                let eff_g = if alpha_curve[k] > 0.01 { eff_post_ac } else { 1.0 };
                log_blend[k] = trend_g + eff_g * (log_blend[k] - trend_g);
            }
        }

        // Fade the complete residual, including the macro and AC terms, on the
        // statement side of a boundary. The protected side keeps its original gestures.
        if !q_spans.is_empty() {
            for (k, &t) in grid_t.iter().enumerate() {
                let distance = question_distance(&q_spans, t, t);
                if distance <= 0.0 {
                    log_blend[k] = log_bs[k];
                } else if distance < 0.03 {
                    let gain = crate::math::smoothstep(0.0, 0.03, distance);
                    log_blend[k] = log_bs[k] + gain * (log_blend[k] - log_bs[k]);
                }
            }
        }
        let lo_hz = med_f0 * 0.64;
        let hi_hz = med_f0 * 1.78;
        let mut knots: Vec<[f64; 2]> = grid_t
            .iter()
            .zip(log_blend.iter())
            .map(|(&tk, &lb)| [tk, exp(lb).clamp(lo_hz, hi_hz)])
            .collect();
        if has_v5 {
            // Hold the final F0 cleanly past breath ramp-out + cavity lookahead flush so
            // score.blend(F0) never expires early and snaps pitch back up to base_f0!
            if let Some(&[_, last_hz]) = knots.last() {
                knots.push([plan.end + 0.35, last_hz]);
            }
        }

        if q_spans.is_empty() {
            plan.gestures.retain(|g| !g.targets.has(ControlKey::F0));
            push_f0_spline_knots(&mut plan.gestures, &knots, cfg.f0_strength);
        } else {
            // Keep every original pitch gesture contributing to a protected interval.
            // A spline knot's ramps must also stay outside it, even off the 10 ms grid.
            let distance = |g: &Gesture| question_distance(&q_spans, g.t0 - g.ramp_in, g.t1 + g.ramp_out);
            plan.gestures.retain(|g| !g.targets.has(ControlKey::F0) || distance(g) <= 0.03);
            let mut spline = Vec::with_capacity(knots.len());
            push_f0_spline_knots(&mut spline, &knots, cfg.f0_strength);
            plan.gestures.extend(spline.into_iter().filter(|g| distance(g) > 0.0));
        }
        }

        // Neural per-vowel breath / loudness modulation from CHCF0002's UTMOST-trained `head_br` (preds[i][4]).
        // Applied multiplicatively on top of English's phrase declination & `stress-breath` curve
        // (zero-mean centered around 1.0 with a Babble-safe floor `cfg.br_floor`).
        if cfg.a_br > 1e-4 {
            let mut v_br: Vec<(usize, f64)> = Vec::new();
            let mut sum_b = 0.0f64;
            for (i, s) in flat.iter().enumerate() {
                if s.is_vowel {
                    let b = preds[i][4] as f64;
                    v_br.push((i, b));
                    sum_b += b;
                }
            }
            if v_br.len() >= 2 {
                let mu = sum_b / v_br.len() as f64;
                let mut bmuls: Vec<[f64; 3]> = Vec::with_capacity(v_br.len());
                let eff_a_br = scaled(if has_full_prosody { 2.35 } else { cfg.a_br });
                let floor_v = if has_full_prosody { 0.60 } else { cfg.br_floor.clamp(0.50, 0.98) };
                let hi_v = if has_full_prosody { 1.65 } else { cfg.br_hi.clamp(1.15, 1.55) };
                let mu_scale = if has_full_prosody { 0.45 } else { 1.0 };
                let last_v_idx = v_br.last().map(|&(idx, _)| idx);
                for (i, b) in v_br {
                    let s = &flat[i];
                    if s.t1 > s.t0 + 0.010 {
                        let mut mul = (1.0 + eff_a_br * (b - mu_scale * mu)).clamp(floor_v, hi_v);
                        if has_v5 && !end_is_q && Some(i) == last_v_idx {
                            // Gently support ONLY the utterance-final vowel on its own span [s.t0, s.t1]
                            // (never extend t1 past the vowel, or breath would bleed into silent pauses/stops).
                            mul = mul.clamp(0.95, 1.38);
                        }
                        bmuls.push([s.t0, s.t1, mul]);
                    }
                }
                if !bmuls.is_empty() {
                    apply_external_override(
                        plan,
                        &ExternalProsodyOverride { breath_mul_spans: Some(bmuls), ..Default::default() },
                    );
                }
            }
        }

        // Neural per-syllable glottal source dynamics from `head_src` (`flags & 4`: `[d_oq, d_asym, d_asp]`).
        // Zero-mean centered on `d_oq` and `d_asym` across vowels so global speaker timbre/HNR stays anchored.
        let a_src = scaled(cfg.a_src);
        if a_src > 1e-4 {
            if let Some(ref src_preds) = srcs {
                let mut v_src: Vec<(usize, [f64; 3])> = Vec::new();
                let mut sum_oq = 0.0f64;
                let mut sum_asym = 0.0f64;
                for (i, s) in flat.iter().enumerate() {
                    let take = if cfg.src_all_sonorants { s.is_sonorant } else { s.is_vowel };
                    if take && i < src_preds.len() {
                        let sp = [src_preds[i][0] as f64, src_preds[i][1] as f64, src_preds[i][2] as f64];
                        sum_oq += sp[0];
                        sum_asym += sp[1];
                        v_src.push((i, sp));
                    }
                }
                if v_src.len() >= 2 {
                    let n_v = v_src.len() as f64;
                    let keep_c = 1.0 - cfg.src_uncenter.clamp(0.0, 1.0);
                    let mu_oq = (sum_oq / n_v) * keep_c;
                    let mu_asym = (sum_asym / n_v) * keep_c;
                    let mut sspans: Vec<[f64; 5]> = Vec::with_capacity(v_src.len() + 2);
                    let t_deph = (plan.end - 0.210).max(0.20);
                    let mut covered_tail = false;
                    for (i, sp) in v_src {
                        let s = &flat[i];
                        if s.t1 > s.t0 + 0.010 {
                            let mut d_oq = (a_src * (sp[0] - mu_oq)).clamp(-0.22, 0.26);
                            let mut d_asym = (a_src * (sp[1] - mu_asym)).clamp(-0.45, 0.45);
                            let mut d_asp = (a_src * sp[2]).clamp(0.0, 0.080);
                            if has_v5 && !end_is_q && s.t1 > t_deph {
                                let tm = 0.5 * (s.t0 + s.t1);
                                let u = ((tm - t_deph) / (plan.end - t_deph).max(0.06)).clamp(0.0, 1.0);
                                let sc_t = if s.stress == 0 { 0.35 } else { 1.0 };
                                d_oq = (d_oq + 0.045 * sc_t * u).clamp(-0.22, 0.26);
                                d_asym = (d_asym + 0.065 * sc_t * u).clamp(-0.45, 0.46);
                                d_asp = (d_asp + 0.022 * sc_t * u).clamp(0.0, 0.082);
                                if s.t1 >= plan.end - 0.09 {
                                    covered_tail = true;
                                }
                            }
                            sspans.push([s.t0, s.t1, d_oq, d_asym, d_asp]);
                        }
                    }
                    // Also extend physiological glottal relaxation across phrase-final sonorant codas (/ɫ, m, n, ɹ/),
                    // scaled gently so it does not double-count with tail_oq and choke nasal codas ("lonesome").
                    if has_v5 && !end_is_q && !covered_tail {
                        for s in flat.iter().rev().take(3) {
                            if s.is_sonorant && !s.is_vowel && s.t1 > t_deph && s.t1 > s.t0 + 0.012 {
                                sspans.push([s.t0, s.t1, 0.075 * 0.35, 0.090 * 0.35, 0.030 * 0.35]);
                                break;
                            }
                        }
                        sspans.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    }
                    if !sspans.is_empty() {
                        plan.src_spans = sspans;
                    }
                }
            }
        }

        // 3-pt physically-clamped neural vowel (+ optional sonorant) splines ([TbX, TbY, Jaw] + CHCF0002 [LipAp, LipWidth, Root, Epilarynx])
        let eff_a_son_art = scaled(if cfg.v6_event_plan && cfg.a_son_art == 0.0 { 0.30 } else { cfg.a_son_art });
        let a_art = scaled(cfg.a_art);
        if a_art > 0.0 || eff_a_son_art > 0.0 {
            let mut ssplines: Vec<ExternalSegSpline> = Vec::new();
            let mut si = 0usize;
            for (i, s) in flat.iter().enumerate() {
                let is_son_c = s.is_sonorant && !s.is_vowel;
                if (s.is_vowel && a_art > 0.0) || (is_son_c && eff_a_son_art > 0.0) {
                    let prom_art = if s.is_vowel {
                        if let Some(sr) = sem.as_ref().and_then(|rows| rows.get(i)) {
                            if sr[0] > 0.5 && s.stress == 1 { 1.06 } else if sr[0] < 0.5 && s.stress == 0 { 0.84 } else { 1.0 }
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    let ga = (if s.is_vowel { a_art } else { eff_a_son_art }) * prom_art;
                    let ge = (if s.is_vowel { scaled(cfg.g_ex) } else { eff_a_son_art * 0.65 }) * prom_art;
                    let dk = if s.is_vowel { cfg.dc_keep } else { 0.30 };
                    let de = if s.is_vowel { cfg.dc_ex } else { 0.25 };
                    let mut v0 = [0.0f64; 8];
                    let mut v1 = [0.0f64; 8];
                    let mut v2 = [0.0f64; 8];
                    for j in 0..3 {
                        let p0 = preds[i][5 + j] as f64;
                        let p1 = preds[i][9 + j] as f64;
                        let p2 = preds[i][13 + j] as f64;
                        let dc = 0.25 * p0 + 0.50 * p1 + 0.25 * p2;
                        v0[j] = ga * ((p0 - dc) + dk * dc);
                        v1[j] = ga * ((p1 - dc) + dk * dc);
                        v2[j] = ga * ((p2 - dc) + dk * dc);
                    }
                    if let (Some(ex12), true) = (&extras, ge > 0.0) {
                        for j in 0..4 {
                            let e0 = ex12[i][j] as f64;
                            let e1 = ex12[i][4 + j] as f64;
                            let e2 = ex12[i][8 + j] as f64;
                            let edc = 0.25 * e0 + 0.50 * e1 + 0.25 * e2;
                            v0[3 + j] = ge * ((e0 - edc) + de * edc);
                            v1[3 + j] = ge * ((e1 - edc) + de * edc);
                            v2[3 + j] = ge * ((e2 - edc) + de * edc);
                        }
                    }
                    if s.is_diph {
                        let mut m0 = [0.0f64; 8];
                        let mut m1 = [0.0f64; 8];
                        for j in 0..8 {
                            m0[j] = 0.5 * (v0[j] + v1[j]);
                            m1[j] = 0.5 * (v1[j] + v2[j]);
                        }
                        ssplines.push(ExternalSegSpline { seg_idx: si, d_on: v0, d_mid: m0, d_off: v1, ..Default::default() });
                        ssplines.push(ExternalSegSpline { seg_idx: si + 1, d_on: v1, d_mid: m1, d_off: v2, ..Default::default() });
                    } else {
                        ssplines.push(ExternalSegSpline {
                            seg_idx: si,
                            d_on: v0,
                            d_mid: v1,
                            d_off: v2,
                            allow_consonant: is_son_c,
                            ..Default::default()
                        });
                    }
                }
                si += if s.is_diph { 2 } else { 1 };
            }
            if !ssplines.is_empty() {
                apply_external_override(
                    plan,
                    &ExternalProsodyOverride {
                        seg_splines: Some(ssplines),
                        epilarynx_base: cfg.epilarynx_base,
                        skip_epilarynx_spline: cfg.skip_epilarynx_spline,
                        ..Default::default()
                    },
                );
            }
        }
        // Phrase-final breath support: smoothly counter English's steep final-quarter plateau drop
        // (`bin 3`) over the last 260 ms so volume doesn't cliff-drop mid-word, while leaving
        // legacy CHCF0002/0004 untouched and keeping pauses/stop closures 100% silent.
        let eff_end_br = if cfg.v6_event_plan && (cfg.end_br - 0.72).abs() < 1e-4 {
            0.94
        } else if has_v5 && !end_is_q && (cfg.end_br - 0.72).abs() < 1e-4 {
            1.18
        } else if has_full_prosody && (cfg.end_br - 0.72).abs() < 1e-4 {
            0.90
        } else {
            cfg.end_br
        };
        apply_statement_end_breath_taper(plan, eff_end_br, end_is_q);
        true
    }
}

/// Protected windows on the warped timeline, including the lead/tail when applicable.
fn question_windows(flat: &[FlatSegMeta], enabled: bool) -> Vec<(f64, f64)> {
    let mut spans = Vec::new();
    if enabled {
        let mut start = None;
        for (i, s) in flat.iter().enumerate() {
            if s.intonation.is_question() {
                start.get_or_insert(if i == 0 { f64::NEG_INFINITY } else { s.t0 });
            } else if let Some(t0) = start.take() {
                spans.push((t0, flat[i - 1].t1));
            }
        }
        if let Some(t0) = start {
            spans.push((t0, f64::INFINITY));
        }
    }
    spans
}

/// Signed separation of a point or a gesture's full support from the nearest window.
fn question_distance(spans: &[(f64, f64)], t0: f64, t1: f64) -> f64 {
    let i = spans.partition_point(|&(_, end)| end < t0);
    let before = if i == 0 { f64::INFINITY } else { t0 - spans[i - 1].1 };
    let after = spans.get(i).map_or(f64::INFINITY, |&(start, _)| start - t1);
    before.min(after)
}

/// Apply a smooth cosine statement-final breath taper over the last 220 ms (or 260 ms when
/// supporting tail energy with `end_br > 1.0`) of `plan`.
/// Splits phrase-long carrier `BREATH` gestures (> 120 ms) into an untouched prefix plus smooth 25 ms
/// partition-of-unity knots across `[t_start .. g.t1]`, avoiding the midpoint bug where phrase-long
/// carriers were missed completely. Leaves `burst-breath` and `v-support` untouched.
fn apply_statement_end_breath_taper(plan: &mut Plan, end_br: f64, has_q: bool) {
    if (end_br - 1.0).abs() <= 1e-4 || has_q || plan.end <= 0.45 {
        return;
    }
    let win_s = if end_br > 1.0 { 0.260 } else { 0.220 };
    let t_start = (plan.end - win_s).max(0.20);
    let span = (plan.end - t_start).max(0.05);
    let eval_mul = |t: f64| -> f64 {
        if t <= t_start {
            1.0
        } else {
            let u = ((t - t_start) / span).clamp(0.0, 1.0);
            let s = 0.5 - 0.5 * crate::math::cos(std::f64::consts::PI * u);
            (1.0 + (end_br - 1.0) * s).clamp(0.42, 1.35)
        }
    };

    let mut extra: Vec<Gesture> = Vec::new();
    let mut drop_idx: Vec<bool> = vec![false; plan.gestures.len()];
    for (gi, g) in plan.gestures.iter_mut().enumerate() {
        let lb = g.label_str();
        if lb == "burst-breath" || lb == "v-support" {
            continue;
        }
        let Some(bv) = g.targets.get(ControlKey::BREATH) else { continue };
        let dur = g.t1 - g.t0;
        if dur > 0.12 && g.t1 > t_start {
            let dt = 0.025f64;
            let split_a = t_start.max(g.t0);
            let tail_dur = (g.t1 - split_a).max(1e-4);
            let n_steps = ((tail_dur / dt).round() as usize).max(2);
            let step = tail_dur / n_steps as f64;
            if split_a > g.t0 + 1e-4 {
                let mut pre = g.clone();
                pre.t1 = split_a;
                pre.ramp_out = step;
                extra.push(pre);
            }
            for k in 0..=n_steps {
                let tk = split_a + step * k as f64;
                let r_in = if k == 0 {
                    if split_a > g.t0 + 1e-4 { step } else { g.ramp_in }
                } else {
                    step
                };
                let r_out = if k == n_steps { g.ramp_out } else { step };
                let mut gk = g.clone();
                gk.t0 = tk;
                gk.t1 = tk;
                gk.ramp_in = r_in;
                gk.ramp_out = r_out;
                gk.targets.set(ControlKey::BREATH, bv * eval_mul(tk));
                extra.push(gk);
            }
            drop_idx[gi] = true;
        } else {
            let tm = 0.5 * (g.t0 + g.t1);
            if tm > t_start {
                g.targets.set(ControlKey::BREATH, bv * eval_mul(tm));
            }
        }
    }
    if !extra.is_empty() {
        let mut kept = Vec::with_capacity(plan.gestures.len() + extra.len());
        for (gi, g) in plan.gestures.drain(..).enumerate() {
            if !drop_idx[gi] {
                kept.push(g);
            }
        }
        kept.extend(extra);
        plan.gestures = kept;
    }
}


#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ProsodyConfig {
    pub v6_short_chcf: bool,
    pub v6_phrase_q: bool,
    pub v6_event_plan: bool,
    pub a_f0: f64,
    pub a_f0_str: Option<f64>,
    pub a_macro: Option<f64>,
    pub macro_sigma_s: f64,
    pub slope_gain: f64,
    pub f0_gain: f64,
    pub post_ac_gain: f64,
    pub f0_strength: f64,
    pub f0_dt: f64,
    pub q_guard: bool,
    pub end_br: f64,
    pub a_art: f64,
    pub dc_keep: f64,
    pub g_ex: f64,
    pub dc_ex: f64,
    pub a_dur_zm: f64,
    pub a_dur_son: f64,
    pub dur_lo: f64,
    pub dur_hi: f64,
    pub a_br: f64,
    pub br_floor: f64,
    pub br_hi: f64,
    pub a_src: f64,
    pub a_son_art: f64,
    pub src_all_sonorants: bool,
    pub src_uncenter: f64,
    pub q_art_unlock: bool,
    pub epilarynx_base: Option<f64>,
    pub skip_epilarynx_spline: bool,
}

impl Default for ProsodyConfig {
    fn default() -> Self {
        Self {
            v6_short_chcf: false,
            v6_phrase_q: false,
            v6_event_plan: false,
            a_f0: 0.89824,
            a_f0_str: Some(0.72),
            a_macro: Some(0.94064),
            macro_sigma_s: 0.26,
            slope_gain: 0.58021,
            f0_gain: 1.35461,
            post_ac_gain: 1.1418,
            f0_strength: 4.0,
            f0_dt: 0.010,
            q_guard: true,
            end_br: 0.72,
            a_art: 0.72,
            dc_keep: 0.20,
            g_ex: 0.32,
            dc_ex: 0.16,
            a_dur_zm: 0.48,
            a_dur_son: 0.0,
            dur_lo: 0.72,
            dur_hi: 1.36,
            a_br: 1.05,
            br_floor: 0.74,
            br_hi: 1.48,
            a_src: 1.45,
            a_son_art: 0.0,
            src_all_sonorants: false,
            src_uncenter: 0.20,
            q_art_unlock: false,
            epilarynx_base: None,
            skip_epilarynx_spline: false,
        }
    }
}

/// Prosodic contour & word-level breath-punch sculpting for expressive emotions and exclamations.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EmotionProsodyConfig {
    /// Additional F0 shift in semitones on primary-stressed nuclei (`-6..+8`).
    pub stress_f0_st: f64,
    /// Additional F0 valley shift in semitones on unstressed nuclei (`-4..+2`, adds bouncy lilt / contrast).
    pub weak_f0_st: f64,
    /// Utterance onset-to-tail F0 tilt in semitones (`+` = rising tail / surprise, `-` = falling tail / angry).
    pub tail_f0_st: f64,
    /// Concave late-phrase F0 rise/drop in semitones concentrated on the last 35% of the utterance.
    pub late_rise_st: f64,
    /// Extra F0 lift in semitones on the single focal/salient nucleus (e.g., Surprise peak or Angry onset).
    pub focus_f0_st: f64,
    /// Focal vowel duration multiplier (`0.8..1.45`; >1 lengthens the surprised/emphatic peak).
    pub focus_dur_mul: f64,
    /// Phrase-final vowel duration multiplier (`0.8..1.45`; >1 adds Sad sigh or Surprise drawl).
    pub tail_dur_mul: f64,
    /// Word-level stressed-vowel breath punch (`-0.25..+0.45`; adds punch to stressed syllables).
    pub stress_breath_punch: f64,
    /// Unstressed / inter-word breath dip (`0.0..0.35`; creates staccato energy contrast for Angry).
    pub weak_breath_dip: f64,
    /// Whole-utterance breath-energy arc (`+` sustains/builds energy to the end for Angry/Happy/Surprise; `-` sighs away for Sad).
    pub breath_arc: f64,
    /// Scale on existing F0 excursion around phrase median (`0.5..1.8`).
    pub f0_excursion_scale: f64,
    /// Where to place the focal peak: `0` = first stressed word, `1` = nuclear (last stressed), `2` = salient early-mid content word.
    pub focus_mode: u8,
}

impl Default for EmotionProsodyConfig {
    fn default() -> Self {
        Self {
            stress_f0_st: 0.0,
            weak_f0_st: 0.0,
            tail_f0_st: 0.0,
            late_rise_st: 0.0,
            focus_f0_st: 0.0,
            focus_dur_mul: 1.0,
            tail_dur_mul: 1.0,
            stress_breath_punch: 0.0,
            weak_breath_dip: 0.0,
            breath_arc: 0.0,
            f0_excursion_scale: 1.0,
            focus_mode: 1,
        }
    }
}

impl EmotionProsodyConfig {
    pub fn for_emotion(emotion: Emotion) -> Option<Self> {
        Self::for_emotion_with_intensity(emotion, 1.0)
    }

    pub fn for_emotion_with_intensity(emotion: Emotion, intensity: f64) -> Option<Self> {
        if !intensity.is_finite() || intensity <= 1e-4 {
            return None;
        }
        let k = intensity.clamp(0.0, 1.5);
        let base = match emotion {
            Emotion::Neutral => return None,
            Emotion::Angry => Self {
                // Fierce percussive stressed thrusts across EVERY content word + hard peak-then-slam
                // on the final stressed word (`to-MOR-row!`) + building breath intensity to the end.
                stress_f0_st: 3.2,
                weak_f0_st: -1.5,
                tail_f0_st: -1.0,
                late_rise_st: -4.4,
                focus_f0_st: 2.6,
                focus_dur_mul: 1.10,
                tail_dur_mul: 0.94,
                stress_breath_punch: 0.44,
                weak_breath_dip: 0.30,
                breath_arc: 0.28,
                f0_excursion_scale: 1.02,
                focus_mode: 1,
            },
            Emotion::Surprise => Self {
                // Startled energetic leap on the early content word + wide buoyant arch + unmistakable
                // astonished final rise with clean headroom.
                stress_f0_st: 2.7,
                weak_f0_st: -1.0,
                tail_f0_st: 4.2,
                late_rise_st: 5.4,
                focus_f0_st: 3.2,
                focus_dur_mul: 1.15,
                tail_dur_mul: 1.16,
                stress_breath_punch: 0.30,
                weak_breath_dip: 0.10,
                breath_arc: 0.18,
                f0_excursion_scale: 1.24,
                focus_mode: 2,
            },
            Emotion::Happy => Self {
                // Wide, joyful, evenly distributed musical bounce across EVERY stressed word all the
                // way to a warm lifted (non-question) ending!
                stress_f0_st: 3.8,
                weak_f0_st: -1.6,
                tail_f0_st: 2.0,
                late_rise_st: -0.2,
                focus_f0_st: 2.2,
                focus_dur_mul: 1.08,
                tail_dur_mul: 1.07,
                stress_breath_punch: 0.24,
                weak_breath_dip: 0.08,
                breath_arc: 0.18,
                f0_excursion_scale: 1.26,
                focus_mode: 1,
            },
            Emotion::Sad => Self {
                // Soft vulnerable onset, gentle heavy-hearted droop, progressive phrase-final
                // rubato deceleration & tender sighing fade.
                stress_f0_st: -0.4,
                weak_f0_st: 0.0,
                tail_f0_st: -1.8,
                late_rise_st: -1.0,
                focus_f0_st: -0.4,
                focus_dur_mul: 1.08,
                tail_dur_mul: 1.26,
                stress_breath_punch: -0.14,
                weak_breath_dip: 0.12,
                breath_arc: -0.28,
                f0_excursion_scale: 0.64,
                focus_mode: 1,
            },
        };
        Some(base.scaled(k))
    }

    /// Scale all prosodic deviations smoothly around neutral identity (`0.0` = no-op, `1.0` = nominal).
    pub fn scaled(self, intensity: f64) -> Self {
        let k = intensity.clamp(0.0, 1.5);
        Self {
            stress_f0_st: self.stress_f0_st * k,
            weak_f0_st: self.weak_f0_st * k,
            tail_f0_st: self.tail_f0_st * k,
            late_rise_st: self.late_rise_st * k,
            focus_f0_st: self.focus_f0_st * k,
            focus_dur_mul: (1.0 + (self.focus_dur_mul - 1.0) * k).clamp(0.75, 1.50),
            tail_dur_mul: (1.0 + (self.tail_dur_mul - 1.0) * k).clamp(0.75, 1.50),
            stress_breath_punch: (self.stress_breath_punch * k).clamp(-0.30, 0.45),
            weak_breath_dip: (self.weak_breath_dip * k).clamp(0.0, 0.35),
            breath_arc: (self.breath_arc * k).clamp(-0.35, 0.35),
            f0_excursion_scale: (1.0 + (self.f0_excursion_scale - 1.0) * k).clamp(0.50, 1.85),
            focus_mode: self.focus_mode,
        }
    }

    /// Neutral exclamation (`!`) prosodic lift when no explicit emotion is selected.
    pub fn for_neutral_exclamation() -> Self {
        Self {
            stress_f0_st: 1.1,
            weak_f0_st: 0.0,
            tail_f0_st: -0.6,
            late_rise_st: 0.0,
            focus_f0_st: 2.0,
            focus_dur_mul: 1.06,
            tail_dur_mul: 1.0,
            stress_breath_punch: 0.16,
            weak_breath_dip: 0.05,
            breath_arc: 0.0,
            f0_excursion_scale: 1.12,
            focus_mode: 0,
        }
    }

    /// Resolve prosodic overlay for `(emotion, phrases)`: explicit emotions win, and
    /// `Emotion::Neutral` exclamations (`!`) get a gentle lively breath/pitch lift.
    pub fn for_utterance(emotion: Emotion, phrases: &[Phrase]) -> Option<Self> {
        if let Some(cfg) = Self::for_emotion(emotion) {
            return Some(cfg);
        }
        if emotion == Emotion::Neutral
            && phrases.iter().any(|p| matches!(p.intonation, Intonation::Exclamation))
        {
            return Some(Self::for_neutral_exclamation());
        }
        None
    }
}

/// Apply pure-physical word-level breath punch and prosodic F0/duration sculpting to a planned utterance.
/// Works identically on top of rule-based or Conformer/G384 plans, off the audio thread.
pub fn apply_emotion_prosody(
    plan: &mut Plan,
    phrases: &[Phrase],
    base_f0: f64,
    cfg: &EmotionProsodyConfig,
) {
    let (_, _, mut flat) = encode_english_phrases(phrases, plan, base_f0 > 145.0);
    if flat.is_empty() || plan.segments.is_empty() {
        return;
    }
    // Locate stressed, unstressed, and focal vowel indices
    let mut stressed_v: Vec<usize> = Vec::new();
    let mut weak_v: Vec<usize> = Vec::new();
    let mut all_v: Vec<usize> = Vec::new();
    for (i, s) in flat.iter().enumerate() {
        if s.is_vowel {
            all_v.push(i);
            if s.stress >= 1 {
                stressed_v.push(i);
            } else {
                weak_v.push(i);
            }
        }
    }
    if all_v.is_empty() {
        return;
    }
    let focus_i = if !stressed_v.is_empty() {
        match cfg.focus_mode {
            0 => stressed_v[0],
            2 => {
                // Salient early-mid content nucleus: skip ultra-short first stressed syllable when a fuller second exists.
                if stressed_v.len() >= 2 && (flat[stressed_v[0]].t1 - flat[stressed_v[0]].t0) < 0.065 {
                    stressed_v[1]
                } else {
                    stressed_v[0]
                }
            }
            _ => *stressed_v.last().unwrap(),
        }
    } else {
        all_v[0]
    };
    let tail_v_i = *stressed_v.last().unwrap_or(all_v.last().unwrap());

    // 1. Optional focal & progressive phrase-final rubato vowel duration sculpting
    if (cfg.focus_dur_mul - 1.0).abs() > 1e-3 || (cfg.tail_dur_mul - 1.0).abs() > 1e-3 {
        let mut seg_muls = vec![1.0f64; plan.segments.len()];
        let n_all_v = all_v.len();
        let mut si = 0usize;
        for (i, s) in flat.iter().enumerate() {
            let n_sub = if s.is_diph { 2 } else { 1 };
            let mut m = 1.0f64;
            if i == focus_i {
                m *= cfg.focus_dur_mul.clamp(0.75, 1.50);
            }
            if cfg.tail_dur_mul > 1.15 && n_all_v >= 3 {
                // Progressive melancholic/expressive rubato across the final 3 vowels
                if i == all_v[n_all_v - 1] {
                    m = m.max(cfg.tail_dur_mul.clamp(0.75, 1.50));
                } else if i == all_v[n_all_v - 2] {
                    m *= 1.0 + 0.50 * (cfg.tail_dur_mul - 1.0);
                } else if i == all_v[n_all_v - 3] {
                    m *= 1.0 + 0.25 * (cfg.tail_dur_mul - 1.0);
                }
            } else if i == tail_v_i && tail_v_i != focus_i {
                m *= cfg.tail_dur_mul.clamp(0.75, 1.50);
            } else if i == tail_v_i && (cfg.tail_dur_mul - 1.0).abs() > (cfg.focus_dur_mul - 1.0).abs() {
                m = cfg.tail_dur_mul.clamp(0.75, 1.50);
            }
            if (m - 1.0).abs() > 1e-3 {
                let mc = m.clamp(0.75, 1.55);
                for k in 0..n_sub {
                    if si + k < seg_muls.len() {
                        seg_muls[si + k] = mc;
                    }
                }
            }
            si += n_sub;
        }
        apply_plan_time_warp(plan, &seg_muls);
        let mut si = 0usize;
        for s in flat.iter_mut() {
            let n_sub = if s.is_diph { 2 } else { 1 };
            if si < plan.segments.len() {
                s.t0 = plan.segments[si].t0;
                let end_i = (si + n_sub - 1).min(plan.segments.len() - 1);
                s.t1 = plan.segments[end_i].t1;
            }
            si += n_sub;
        }
    }

    // 2. Sculpt F0 contour on a 10 ms grid (preserving base/Conformer micro-contour while adding
    //    emotion-specific onset/stress/valley/focus/tail/late-rise contour shape!)
    let has_f0_edit = cfg.stress_f0_st.abs() > 1e-3
        || cfg.weak_f0_st.abs() > 1e-3
        || cfg.tail_f0_st.abs() > 1e-3
        || cfg.late_rise_st.abs() > 1e-3
        || cfg.focus_f0_st.abs() > 1e-3
        || (cfg.f0_excursion_scale - 1.0).abs() > 1e-3;
    if has_f0_edit {
        let f0_frames = sample_plan_f0_frames(plan, base_f0);
        let t_start = flat.first().map_or(0.05, |s| s.t0);
        let t_end = flat.last().map_or(plan.end, |s| s.t1).max(t_start + 0.10);
        let span = (t_end - t_start).max(0.10);
        let mut voiced_log: Vec<f64> = f0_frames.iter().filter(|&&h| h > 40.0).map(|&h| ln(h)).collect();
        voiced_log.sort_by(|a, b| a.total_cmp(b));
        let med_log = if !voiced_log.is_empty() { voiced_log[voiced_log.len() / 2] } else { ln(base_f0.max(40.0)) };

        // Precompute Gaussian bumps for stressed nuclei, unstressed valleys, and focal peak.
        // For fierce negative-tail anger (`late_rise_st < -2.0`), bias stressed peaks slightly
        // earlier (`0.35` into vowel) for a percussive attack-then-thrust command contour.
        let early_attack = cfg.late_rise_st < -2.0;
        let foc_t = if early_attack {
            flat[focus_i].t0 + 0.35 * (flat[focus_i].t1 - flat[focus_i].t0)
        } else {
            0.5 * (flat[focus_i].t0 + flat[focus_i].t1)
        };
        let foc_sig = ((flat[focus_i].t1 - flat[focus_i].t0) * 1.15).clamp(0.055, 0.16);
        let mut stress_bumps: Vec<(f64, f64)> = Vec::with_capacity(stressed_v.len());
        for &vi in &stressed_v {
            let tm = if early_attack {
                flat[vi].t0 + 0.35 * (flat[vi].t1 - flat[vi].t0)
            } else {
                0.5 * (flat[vi].t0 + flat[vi].t1)
            };
            let sg = ((flat[vi].t1 - flat[vi].t0) * 0.85).clamp(0.04, 0.11);
            stress_bumps.push((tm, sg));
        }
        let mut weak_bumps: Vec<(f64, f64)> = Vec::with_capacity(weak_v.len());
        for &vi in &weak_v {
            let tm = 0.5 * (flat[vi].t0 + flat[vi].t1);
            let sg = ((flat[vi].t1 - flat[vi].t0) * 0.75).clamp(0.03, 0.09);
            weak_bumps.push((tm, sg));
        }

        let has_q = phrases
            .iter()
            .any(|p| matches!(p.intonation, Intonation::Question | Intonation::Alternative));
        let eff_tail_st = if has_q && cfg.tail_f0_st > 0.0 {
            0.15 * cfg.tail_f0_st
        } else {
            cfg.tail_f0_st
        };
        let eff_late_st = if has_q && cfg.late_rise_st > 0.0 {
            0.25 * cfg.late_rise_st
        } else {
            cfg.late_rise_st
        };
        let mut knots: Vec<[f64; 2]> = Vec::new();
        let mut tk = 0.05;
        let lo_hz = (base_f0 * 0.56).max(56.0);
        let hi_hz = if base_f0 > 145.0 {
            (base_f0 * 1.62).min(340.0)
        } else {
            (base_f0 * 1.90).min(275.0)
        };
        // Scale upward emotional F0 excursions smoothly on high-soprano voices (e.g. FC > 220 Hz)
        // so high-register presets stay crisp and natural without riding the upper ceiling.
        let hi_reg_scale = if base_f0 > 205.0 {
            ((340.0 - base_f0) / (340.0 - 205.0)).clamp(0.55, 1.0)
        } else {
            1.0
        };
        let soft_cap = |hz: f64| -> f64 {
            let knee = hi_hz * 0.88;
            let hz_hi = if hz > knee {
                knee + (hi_hz - knee) * tanh((hz - knee) / (hi_hz - knee).max(1.0))
            } else {
                hz
            };
            hz_hi.max(lo_hz)
        };
        while tk < plan.end + 0.01 {
            let idx = ((tk / 0.01 + 0.5) as usize).min(f0_frames.len().saturating_sub(1));
            let base_l = ln(f0_frames[idx].max(40.0));
            // Soft-compress extreme base-planner onset peaks (> +3.2 st above median) before
            // applying emotional sculpting so the first stressed word never towers robotically
            // over the rest of the utterance.
            let raw_dev = base_l - med_log;
            let knee_st = if cfg.f0_excursion_scale < 0.80 { 1.8 } else { 3.2 };
            let knee_dev = knee_st * (ln(2.0) / 12.0);
            let comp_dev = if raw_dev > knee_dev {
                knee_dev + 0.35 * (raw_dev - knee_dev)
            } else {
                raw_dev
            };
            let mut l = med_log + cfg.f0_excursion_scale * comp_dev;
            let prog = ((tk - t_start) / span).clamp(0.0, 1.0);
            // Smooth tilt across utterance centered at midpoint 0.50 (preserves median register!)
            let mut add_st = eff_tail_st * (prog - 0.50);
            // Concave late-phrase rise/fall: fierce negative slam concentrates on the final 22%
            // so the final stressed syllable hits hard and slams down; positive surprise rise
            // sweeps smoothly across the final 38%.
            let late_start = if eff_late_st < -2.0 { 0.78 } else { 0.62 };
            if eff_late_st.abs() > 1e-3 && prog > late_start {
                let u = (prog - late_start) / (1.0 - late_start);
                add_st += eff_late_st * u * u;
            }
            // Focal Gaussian peak
            if cfg.focus_f0_st.abs() > 1e-3 {
                let d = (tk - foc_t) / foc_sig;
                add_st += cfg.focus_f0_st * exp(-0.5 * d * d);
            }
            // Stressed-nucleus pitch waves (every stressed content word carries the emotion;
            // slightly progressive boost on later stressed words counters natural declination fade!)
            if cfg.stress_f0_st.abs() > 1e-3 {
                let mut best_b = 0.0f64;
                for &(tm, sg) in &stress_bumps {
                    let d = (tk - tm) / sg;
                    let w = exp(-0.5 * d * d);
                    if w > best_b {
                        best_b = w;
                    }
                }
                let sustain = 0.85 + 0.30 * prog;
                add_st += cfg.stress_f0_st * sustain * best_b;
            }
            // Unstressed valley dips (creates cheerful bouncy lilt / emphatic contrast)
            if cfg.weak_f0_st.abs() > 1e-3 {
                let mut best_w = 0.0f64;
                for &(tm, sg) in &weak_bumps {
                    let d = (tk - tm) / sg;
                    let w = exp(-0.5 * d * d);
                    if w > best_w {
                        best_w = w;
                    }
                }
                add_st += cfg.weak_f0_st * best_w;
            }
            if add_st > 0.0 {
                add_st *= hi_reg_scale;
            }
            l += add_st * (ln(2.0) / 12.0);
            knots.push([tk, soft_cap(exp(l))]);
            tk += 0.010;
        }
        if knots.len() >= 2 {
            plan.gestures.retain(|g| !g.targets.has(ControlKey::F0));
            push_f0_spline_knots(&mut plan.gestures, &knots, 4.0);
        }
    }

    // 3. Word-level stressed-vowel breath punch, unstressed dip, and whole-utterance breath arc!
    if cfg.stress_breath_punch.abs() > 1e-3 || cfg.weak_breath_dip.abs() > 1e-3 || cfg.breath_arc.abs() > 1e-3 {
        let t_start = flat.first().map_or(0.05, |s| s.t0);
        let t_end = flat.last().map_or(plan.end, |s| s.t1).max(t_start + 0.10);
        let span = (t_end - t_start).max(0.10);
        let mut bspans: Vec<[f64; 3]> = Vec::new();
        for &i in &all_v {
            let s = &flat[i];
            if s.t1 <= s.t0 + 0.010 {
                continue;
            }
            let prog = ((0.5 * (s.t0 + s.t1) - t_start) / span).clamp(0.0, 1.0);
            let arc = cfg.breath_arc * (prog - 0.35);
            let base = if i == focus_i {
                1.0 + 1.15 * cfg.stress_breath_punch
            } else if i == tail_v_i && cfg.breath_arc > 0.0 {
                1.0 + 1.15 * cfg.stress_breath_punch
            } else if s.stress == 1 {
                1.0 + cfg.stress_breath_punch
            } else if s.stress == 0 {
                1.0 - cfg.weak_breath_dip
            } else {
                1.0 + 0.45 * cfg.stress_breath_punch
            };
            let val = (base + arc).clamp(0.60, 1.50);
            bspans.push([s.t0, s.t1, val]);
        }
        if !bspans.is_empty() {
            apply_external_override(
                plan,
                &ExternalProsodyOverride { breath_spans: Some(bspans), ..Default::default() },
            );
        }
    }
}

struct EnglishPredictions {
    preds: Vec<[f32; 17]>,
    extras: Option<Vec<[f32; 12]>>,
    srcs: Option<Vec<[f32; 3]>>,
    sem: Option<Vec<[f32; 8]>>,
    has_full_prosody: bool,
}

pub struct FlatSegMeta {
    pub t0: f64,
    pub t1: f64,
    pub is_vowel: bool,
    pub is_diph: bool,
    pub stress: u8,
    pub is_sonorant: bool,
    pub manner_id: usize,
    pub is_sibilant: bool,
    pub is_voiceless: bool,
    pub word_end: bool,
    pub phrase_end: bool,
    pub intonation: Intonation,
    pub pitch_role: u8,
}

fn strip_diacritics(ipa: &str) -> String {
    ipa.chars()
        .filter(|&c| !matches!(c, '\u{0318}' | '\u{0319}' | '\u{031d}' | '\u{031e}' | '\u{031f}' | '\u{0320}'))
        .collect()
}

fn is_vowel_base(base: &str) -> bool {
    base.chars().next().is_some_and(|c| {
        matches!(
            c,
            'i' | 'ɪ' | 'e' | 'ɛ' | 'æ' | 'a' | 'ɑ' | 'ɒ' | 'ɔ' | 'o' | 'ʊ' | 'u' | 'ʌ' | 'ə' | 'ɚ' | 'ɝ' | 'ɨ' | 'ɐ'
        )
    })
}

fn infer_manner_id(base: &str) -> usize {
    if is_vowel_base(base) {
        1
    } else if matches!(base, "p" | "b" | "t" | "d" | "k" | "g" | "ɡ") {
        2
    } else if matches!(base, "m" | "n" | "ŋ") {
        3
    } else if matches!(base, "f" | "v" | "θ" | "ð" | "s" | "z" | "ʃ" | "ʒ" | "h") {
        4
    } else if matches!(base, "tʃ" | "dʒ") {
        5
    } else if matches!(base, "ɹ" | "w" | "j") {
        6
    } else if matches!(base, "l" | "ɫ") {
        7
    } else if base == "ɾ" {
        8
    } else if base == "ʔ" {
        10
    } else {
        0
    }
}

fn base_to_id(base: &str) -> usize {
    let norm = if base == "ɡ" { "g" } else { base };
    BASES.iter().position(|&b| b == norm).unwrap_or(0)
}

fn is_diph_ipa(ipa: &str) -> bool {
    let mut chars = ipa.chars();
    let Some(c0) = chars.next() else { return false };
    let Some(c1) = chars.next() else { return false };
    matches!((c0, c1), ('a', 'ɪ') | ('a', 'ʊ') | ('ɔ', 'ɪ') | ('e', 'ɪ') | ('o', 'ʊ'))
}

fn phone_flag(on: bool) -> f64 {
    if on { 1.0 } else { 0.0 }
}

fn is_voiced_cons(base: &str) -> bool {
    matches!(base, "b" | "d" | "g" | "ɡ" | "dʒ" | "v" | "ð" | "z" | "ʒ" | "m" | "n" | "ŋ" | "l" | "ɫ" | "ɹ" | "w" | "j" | "ɾ")
}

fn is_voiceless_obstr(base: &str) -> bool {
    matches!(base, "p" | "t" | "k" | "tʃ" | "f" | "θ" | "s" | "ʃ" | "h" | "ʔ")
}

fn is_sibilant(base: &str) -> bool {
    matches!(base, "s" | "z" | "ʃ" | "ʒ" | "tʃ" | "dʒ")
}

fn is_stop_or_affr(base: &str) -> bool {
    matches!(base, "p" | "b" | "t" | "d" | "k" | "g" | "ɡ" | "tʃ" | "dʒ" | "ɾ" | "ʔ")
}

fn is_nasal(base: &str) -> bool {
    matches!(base, "m" | "n" | "ŋ")
}

fn is_liquid_rhotic(base: &str) -> bool {
    matches!(base, "ɹ" | "l" | "ɫ" | "ɚ" | "ɝ")
}

fn vowel_frontness(base: &str) -> f64 {
    if matches!(base, "i" | "ɪ" | "eɪ" | "ɛ" | "æ") {
        1.0
    } else if matches!(base, "u" | "ʊ" | "oʊ" | "ɔ" | "ɑ" | "ɔɪ") {
        -1.0
    } else {
        0.0
    }
}

fn vowel_openness(base: &str) -> f64 {
    if matches!(base, "æ" | "ɑ" | "aɪ" | "aʊ") {
        1.0
    } else if matches!(base, "i" | "ɪ" | "u" | "ʊ") {
        -1.0
    } else {
        0.0
    }
}

fn vowel_rounded(base: &str) -> f64 {
    if matches!(base, "u" | "ʊ" | "oʊ" | "ɔ" | "ɔɪ") { 1.0 } else { 0.0 }
}

fn intonation_signal(tone: Intonation) -> f64 {
    match tone {
        Intonation::Question | Intonation::Alternative => 1.0,
        Intonation::Exclamation => -1.0,
        Intonation::Continuation => 0.3,
        Intonation::Statement | Intonation::Flat => 0.0,
    }
}

/// Per-segment text features for `CHCV0002`: `[t0, t1, f0..f14]`.
///
/// Walks `phrases` against `plan.segments` with the same diphthong pairing as
/// [`encode_english_phrases`]. Segments shorter than 4 ms are skipped. Call this after
/// prosody and emotion time-warps so the spans sit on the final clock. It is intentionally
/// not filled inside [`ConformerModel::apply_english_prosody`], whose short-line and question
/// guards must stay bit-identical.
pub fn build_cavity_text_spans(phrases: &[Phrase], plan: &Plan) -> Vec<[f64; 17]> {
    let segs_c = &plan.segments;
    struct Raw {
        base: String,
        stress: u8,
        pitch_role: u8,
        word_end: bool,
        t0: f64,
        t1: f64,
        is_v: bool,
        intonation: Intonation,
    }
    let mut groups: Vec<Vec<Raw>> = Vec::with_capacity(phrases.len());
    let mut si = 0usize;
    for ph in phrases {
        let mut raw = Vec::new();
        for s in &ph.segments {
            if si >= segs_c.len() {
                break;
            }
            let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
            let t0 = segs_c[si].t0;
            let t1 = if diph { segs_c[si + 1].t1 } else { segs_c[si].t1 };
            let base = strip_diacritics(&s.ipa);
            raw.push(Raw {
                is_v: is_vowel_base(&base),
                base,
                stress: s.stress.unwrap_or(0),
                pitch_role: s.pitch_role,
                word_end: s.word_end.unwrap_or(false),
                t0,
                t1,
                intonation: ph.intonation,
            });
            si += if diph { 2 } else { 1 };
        }
        groups.push(raw);
    }

    let mut out = Vec::new();
    for raw in &groups {
        let n_ph = raw.len();
        if n_ph == 0 {
            continue;
        }
        let mut nuclear: Option<usize> = None;
        let mut final_start = 0usize;
        for (j, r) in raw.iter().enumerate() {
            if r.is_v && r.stress == 1 && r.pitch_role != 4 {
                nuclear = Some(j);
            }
            if j > 0 && raw[j - 1].word_end {
                final_start = j;
            }
        }
        let denom = (n_ph.saturating_sub(1)).max(1) as f64;
        for (j, r) in raw.iter().enumerate() {
            if !(r.t1 > r.t0 + 0.004) {
                continue;
            }
            let word_start = j == 0 || raw[j - 1].word_end;
            let stress_level = if r.is_v {
                match r.stress {
                    1 => 1.0,
                    2 => 0.4,
                    0 => -0.3,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            let word_boundary = if r.word_end {
                1.0
            } else if word_start {
                -0.5
            } else {
                0.0
            };
            let nuclear_or_final = if (r.is_v && nuclear == Some(j)) || j + 1 == n_ph {
                1.0
            } else if j >= final_start {
                0.5
            } else {
                0.0
            };
            let b = r.base.as_str();
            out.push([
                r.t0,
                r.t1,
                phone_flag(r.is_v),
                phone_flag(is_voiced_cons(b)),
                phone_flag(is_voiceless_obstr(b)),
                phone_flag(is_sibilant(b)),
                phone_flag(is_stop_or_affr(b)),
                phone_flag(is_nasal(b)),
                phone_flag(is_liquid_rhotic(b)),
                vowel_frontness(b),
                vowel_openness(b),
                vowel_rounded(b),
                stress_level,
                word_boundary,
                (j as f64) / denom,
                nuclear_or_final,
                intonation_signal(r.intonation),
            ]);
        }
    }
    out
}

fn prosody_v5_style_seed(cat: &[[usize; 6]], sem: &[[f32; 8]]) -> u32 {
    // FNV-1a 32. Width is fixed (not `usize`) so native and wasm32 hash the same bytes.
    let mut h: u32 = 2166136261;
    let feed = |h: &mut u32, b: u8| {
        *h ^= u32::from(b);
        *h = h.wrapping_mul(16777619);
    };
    let t_len = sem.len();
    for b in (t_len as u32).to_le_bytes() {
        feed(&mut h, b);
    }
    for row in cat.iter().take(t_len) {
        for &id in row {
            for b in (id as u32).to_le_bytes() {
                feed(&mut h, b);
            }
        }
    }
    for row in sem {
        for &v in row {
            let q = (v.clamp(0.0, 1.0) * 255.0) as u32;
            feed(&mut h, q.min(255) as u8);
        }
    }
    if h == 0 { 1 } else { h }
}

fn is_lexical_verb(p: pos_tagger::Pos) -> bool {
    matches!(
        p,
        pos_tagger::Pos::VerbBase | pos_tagger::Pos::VerbPast | pos_tagger::Pos::Verb3sg | pos_tagger::Pos::VerbIng
    )
}

fn is_content_pos(p: pos_tagger::Pos) -> bool {
    matches!(p, pos_tagger::Pos::Noun | pos_tagger::Pos::Adj | pos_tagger::Pos::Adv | pos_tagger::Pos::Num)
        || is_lexical_verb(p)
}

fn is_noun_or_pronoun(p: pos_tagger::Pos) -> bool {
    matches!(p, pos_tagger::Pos::Noun | pos_tagger::Pos::Pron)
}

/// 8-dim semantic/syntactic/salience features, one row per encoded segment.
///
/// The walk matches [`encode_english_phrases`]: the same diphthong pairing against
/// `plan.segments`, so row `t` lines up with `cat[t]` and `cont[t]`.
/// `Proper` and `Interj` are not tags in [`pos_tagger::Pos`]; content is
/// Noun / lexical Verb / Adj / Adv / Num. Clause pivots are content words before
/// Adp, Conj, or Aux, plus an NP→VP boundary (Noun or Pronoun before a lexical verb).
/// The nuclear accent is the phrase's last content-word primary vowel that is not
/// deaccented (`pitch_role != 4`). `content_words_left` counts content words at or
/// after the current word.
pub fn encode_english_semantic_features(phrases: &[Phrase], plan: &Plan) -> Vec<[f32; 8]> {
    let segs_c = &plan.segments;
    struct Seg {
        wi: usize,
        is_v: bool,
        stress: u8,
        pitch_role: u8,
    }

    let mut out = Vec::new();
    let mut si = 0usize;
    for ph in phrases {
        let lower_words: Vec<String> = ph.words.iter().map(|w| w.to_lowercase()).collect();
        let word_refs: Vec<&str> = lower_words.iter().map(|s| s.as_str()).collect();
        let ptags: Vec<pos_tagger::Pos> = if word_refs.is_empty() {
            Vec::new()
        } else {
            pos_tagger::tag_sentence(&word_refs)
        };

        let mut segs: Vec<Seg> = Vec::new();
        let mut wi = 0usize;
        for s in &ph.segments {
            if si >= segs_c.len() {
                break;
            }
            let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
            let base = strip_diacritics(&s.ipa);
            segs.push(Seg {
                wi,
                is_v: is_vowel_base(&base),
                stress: s.stress.unwrap_or(0),
                pitch_role: s.pitch_role,
            });
            if s.word_end.unwrap_or(false) {
                wi += 1;
            }
            si += if diph { 2 } else { 1 };
        }
        let n_words = segs.last().map(|s| s.wi + 1).unwrap_or(0);
        if n_words == 0 {
            continue;
        }

        let mut content = vec![false; n_words];
        for w in 0..n_words {
            if let Some(&tag) = ptags.get(w) {
                content[w] = is_content_pos(tag);
            }
        }
        let mut remaining = vec![0u32; n_words];
        let mut acc = 0u32;
        for w in (0..n_words).rev() {
            if content[w] {
                acc += 1;
            }
            remaining[w] = acc;
        }
        let mut pivot = vec![false; n_words];
        let mut modifier = vec![0.0f32; n_words];
        for w in 0..n_words {
            let Some(&curr) = ptags.get(w) else { continue };
            let next = if w + 1 < n_words { ptags.get(w + 1).copied() } else { None };
            let prev = if w > 0 { ptags.get(w - 1).copied() } else { None };
            if let Some(nxt) = next {
                let function_starter = matches!(nxt, pos_tagger::Pos::Adp | pos_tagger::Pos::Conj | pos_tagger::Pos::Aux);
                let np_vp = is_noun_or_pronoun(curr) && is_lexical_verb(nxt);
                pivot[w] = (content[w] && function_starter) || np_vp;
            }
            let followed_by_head = next.is_some_and(|nxt| {
                matches!(nxt, pos_tagger::Pos::Noun | pos_tagger::Pos::Adj) || is_lexical_verb(nxt)
            });
            if matches!(curr, pos_tagger::Pos::Adj | pos_tagger::Pos::Adv) && followed_by_head {
                modifier[w] = 1.0;
            } else if (curr == pos_tagger::Pos::Noun || is_lexical_verb(curr))
                && prev.is_some_and(|p| matches!(p, pos_tagger::Pos::Adj | pos_tagger::Pos::Adv))
            {
                modifier[w] = 0.5;
            }
        }

        let mut nuclear: Option<usize> = None;
        for (j, seg) in segs.iter().enumerate() {
            let word_content = content.get(seg.wi).copied().unwrap_or(false);
            if word_content && seg.is_v && seg.stress == 1 && seg.pitch_role != 4 {
                nuclear = Some(j);
            }
        }

        let denom = (n_words - 1).max(1) as f32;
        for (j, seg) in segs.iter().enumerate() {
            let w = seg.wi.min(n_words - 1);
            let tag_content = content[w];
            let w_txt = lower_words.get(w).map(String::as_str).unwrap_or("");
            let mut srow = [0.0f32; 8];
            srow[0] = if tag_content { 1.0 } else { 0.0 };
            srow[1] = if tag_content {
                ((w_txt.len() as f32 - 3.0).clamp(0.0, 8.0)) / 8.0
            } else {
                0.0
            };
            srow[2] = if pivot[w] { 1.0 } else { 0.0 };
            srow[3] = if nuclear.is_some_and(|n| j > n) { 1.0 } else { 0.0 };
            srow[4] = ((remaining[w] as f32) / 6.0).min(1.0);
            srow[5] = (w as f32) / denom;
            srow[6] = if w + 1 == n_words { 1.0 } else { 0.0 };
            srow[7] = modifier[w];
            out.push(srow);
        }
    }
    out
}

pub fn encode_english_phrases(
    phrases: &[Phrase],
    plan: &Plan,
    is_female: bool,
) -> (Vec<[usize; 6]>, Vec<[f32; 24]>, Vec<FlatSegMeta>) {
    let segs_c = &plan.segments;
    struct RawSeg {
        base: String,
        manner_id: usize,
        stress: u8,
        pitch_role: u8,
        word_end: bool,
        wi: usize,
        pi: usize,
        t0: f64,
        t1: f64,
        base_dur: f64,
        is_v: bool,
        is_diph: bool,
        intonation: Intonation,
    }

    let mut raw: Vec<RawSeg> = Vec::new();
    let mut ph_pos: Vec<Vec<usize>> = Vec::with_capacity(phrases.len());
    let mut si = 0usize;

    for (pi_idx, ph) in phrases.iter().enumerate() {
        let lower_words: Vec<String> = ph.words.iter().map(|w| w.to_lowercase()).collect();
        let word_refs: Vec<&str> = lower_words.iter().map(|s| s.as_str()).collect();
        let ptags: Vec<usize> = if word_refs.is_empty() {
            Vec::new()
        } else {
            pos_tagger::tag_sentence(&word_refs)
                .into_iter()
                .map(|p| p as usize + 1)
                .collect()
        };
        ph_pos.push(ptags);

        let mut wi = 0usize;
        for s in &ph.segments {
            let base = strip_diacritics(&s.ipa);
            let is_v = is_vowel_base(&base);
            let (diph, t0, t1, bd) = if segs_c.is_empty() {
                let d_est = if is_v { 0.085 } else { 0.060 };
                (is_diph_ipa(&s.ipa), 0.0, d_est, d_est)
            } else {
                if si >= segs_c.len() {
                    break;
                }
                let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
                let t0 = segs_c[si].t0;
                let t1 = if diph { segs_c[si + 1].t1 } else { segs_c[si].t1 };
                (diph, t0, t1, (t1 - t0).max(0.012))
            };
            let manner_id = infer_manner_id(&base);
            raw.push(RawSeg {
                base,
                manner_id,
                stress: s.stress.unwrap_or(0).min(3),
                pitch_role: s.pitch_role.min(9),
                word_end: s.word_end.unwrap_or(false),
                wi,
                pi: pi_idx,
                t0,
                t1,
                base_dur: bd,
                is_v,
                is_diph: diph,
                intonation: ph.intonation,
            });
            if s.word_end.unwrap_or(false) {
                wi += 1;
            }
            si += if diph { 2 } else { 1 };
        }
    }

    let n = raw.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Word groups
    let mut word_groups: Vec<Vec<usize>> = Vec::new();
    let mut cur_w = Vec::new();
    let mut ph_indices: Vec<Vec<usize>> = vec![Vec::new(); phrases.len()];
    for (i, r) in raw.iter().enumerate() {
        ph_indices[r.pi].push(i);
        cur_w.push(i);
        if r.word_end {
            word_groups.push(std::mem::take(&mut cur_w));
        }
    }
    if !cur_w.is_empty() {
        word_groups.push(cur_w);
    }

    let mut word_info = vec![(0usize, 1usize, false, 0usize, 1usize); n];
    for wg in &word_groups {
        let has_s1 = wg.iter().any(|&j| raw[j].stress == 1);
        let n_vw = wg.iter().filter(|&&j| raw[j].is_v).count().max(1);
        let wl = wg.len();
        let mut v_ord = 0usize;
        for (pos_w, &j) in wg.iter().enumerate() {
            let is_vj = raw[j].is_v;
            word_info[j] = (pos_w, wl, has_s1, if is_vj { v_ord } else { 0 }, n_vw);
            if is_vj {
                v_ord += 1;
            }
        }
    }

    let mut is_ph_end = vec![false; n];
    let mut ph_pos_info = vec![(0usize, 1usize, false, false, 0usize, 0usize, 0usize); n];
    for idxs in &ph_indices {
        if let Some(&last) = idxs.last() {
            is_ph_end[last] = true;
        }
        let n_ph = idxs.len();
        let mut first_s1: Option<usize> = None;
        let mut last_s1: Option<usize> = None;
        let mut tot_s1 = 0usize;
        for &j in idxs {
            if raw[j].is_v && raw[j].stress == 1 && raw[j].pitch_role != 4 {
                if first_s1.is_none() {
                    first_s1 = Some(j);
                }
                last_s1 = Some(j);
                tot_s1 += 1;
            }
        }
        let mut rem_v = 0usize;
        let mut rem_s1 = 0usize;
        for pos_ph in (0..n_ph).rev() {
            let j = idxs[pos_ph];
            ph_pos_info[j] = (pos_ph, n_ph, last_s1 == Some(j), first_s1 == Some(j), rem_v, rem_s1, tot_s1);
            if raw[j].is_v {
                rem_v += 1;
                if raw[j].stress == 1 {
                    rem_s1 += 1;
                }
            }
        }
    }

    let mut cat = Vec::with_capacity(n);
    let mut cont = Vec::with_capacity(n);
    let mut meta = Vec::with_capacity(n);
    let n_denom = (n.saturating_sub(1)).max(1) as f32;

    for i in 0..n {
        let r = &raw[i];
        let pos_id = ph_pos
            .get(r.pi)
            .and_then(|v| v.get(r.wi))
            .copied()
            .unwrap_or(0);
        cat.push([
            base_to_id(&r.base),
            r.manner_id,
            tone_id(r.intonation),
            r.stress as usize,
            r.pitch_role as usize,
            pos_id,
        ]);

        let (pos_w, w_len, w_s1, v_ord, n_vw) = word_info[i];
        let (pos_ph, n_ph, is_nuc, is_first_s1, rem_v, rem_s1, _tot_s1) = ph_pos_info[i];
        let prev = if i > 0 { Some(&raw[i - 1]) } else { None };
        let next = if i + 1 < n { Some(&raw[i + 1]) } else { None };

        let mut c = [0.0f32; 24];
        c[0] = if r.is_v { 1.0 } else { 0.0 };
        c[1] = if r.word_end { 1.0 } else { 0.0 };
        c[2] = if is_ph_end[i] { 1.0 } else { 0.0 };
        c[3] = if is_female { 1.0 } else { 0.0 };
        c[4] = ((ln(r.base_dur) + 2.5) / 0.7) as f32;
        c[5] = i as f32 / n_denom;
        c[6] = pos_ph as f32 / (n_ph.saturating_sub(1).max(1) as f32);
        c[7] = (pos_ph as f32 / 20.0).min(1.0);
        c[8] = ((n_ph - 1 - pos_ph) as f32 / 20.0).min(1.0);
        c[9] = pos_w as f32 / (w_len.saturating_sub(1).max(1) as f32);
        c[10] = (w_len as f32 / 10.0).min(1.0);
        c[11] = (n_ph as f32 / 40.0).min(1.0);
        c[12] = (n as f32 / 120.0).min(1.0);
        c[13] = if w_s1 { 1.0 } else { 0.0 };
        c[14] = if prev.is_some_and(|p| p.is_v) { 1.0 } else { 0.0 };
        c[15] = if next.is_some_and(|nx| nx.is_v) { 1.0 } else { 0.0 };
        c[16] = if prev.is_some_and(|p| p.stress >= 1) { 1.0 } else { 0.0 };
        c[17] = if next.is_some_and(|nx| nx.stress >= 1) { 1.0 } else { 0.0 };
        c[18] = if is_nuc { 1.0 } else { 0.0 };
        c[19] = (rem_v as f32 / 8.0).min(1.0);
        c[20] = if is_first_s1 { 1.0 } else { 0.0 };
        c[21] = (rem_s1 as f32 / 6.0).min(1.0);
        c[22] = if n_vw > 1 { v_ord as f32 / ((n_vw - 1) as f32) } else { 0.0 };
        c[23] = (n_vw as f32 / 5.0).min(1.0);
        cont.push(c);

        let is_sonorant = r.is_v
            || matches!(r.base.as_str(), "m" | "n" | "ŋ" | "l" | "ɫ" | "ɹ" | "w" | "j");
        meta.push(FlatSegMeta {
            t0: r.t0,
            t1: r.t1,
            is_vowel: r.is_v,
            is_diph: r.is_diph,
            stress: r.stress,
            is_sonorant,
            manner_id: r.manner_id,
            is_sibilant: is_sibilant(&r.base),
            is_voiceless: is_voiceless_obstr(&r.base),
            word_end: r.word_end,
            phrase_end: is_ph_end[i],
            intonation: r.intonation,
            pitch_role: r.pitch_role,
        });
    }
    (cat, cont, meta)
}

fn interp_1d(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let mut lo = 0usize;
    let mut hi = last;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dt = (xs[hi] - xs[lo]).max(1e-9);
    let frac = (x - xs[lo]) / dt;
    ys[lo] + frac * (ys[hi] - ys[lo])
}

fn push_f0_spline_knots(gestures: &mut Vec<Gesture>, knots: &[[f64; 2]], strength: f64) {
    if knots.len() < 2 {
        return;
    }
    let n = knots.len();
    for i in 0..n {
        let t = knots[i][0];
        let v = knots[i][1];
        let r_in = if i == 0 {
            0.005
        } else {
            (t - knots[i - 1][0]).max(0.005)
        };
        let r_out = if i + 1 == n {
            0.05
        } else {
            (knots[i + 1][0] - t).max(0.005)
        };
        let mut tg = Targets::default();
        tg.set(ControlKey::F0, v);
        gestures.push(Gesture::new(t, t, r_in, r_out, strength, tg).label("ctrl-f0"));
    }
}

/// 3-point physically-clamped segment spline for external neural prosody (e.g. G384 7-ch vowels,
/// Prosody-ZH 12-ch vowel+consonant splines). Optional `*_ext` (`[LipProt, TtX, TtY, TtCurl]`) and
/// `allow_consonant` default to None/false so existing English G384 payloads stay bit-identical.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalSegSpline {
    pub seg_idx: usize,
    pub d_on: [f64; 8],
    pub d_mid: [f64; 8],
    pub d_off: [f64; 8],
    #[serde(default)]
    pub d_on_ext: Option<[f64; 4]>,
    #[serde(default)]
    pub d_mid_ext: Option<[f64; 4]>,
    #[serde(default)]
    pub d_off_ext: Option<[f64; 4]>,
    #[serde(default)]
    pub allow_consonant: bool,
}

/// External neural prosody payload (e.g. from local GPU G384 server) applied directly to a [`Plan`].
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalProsodyOverride {
    #[serde(default)]
    pub seg_dur_muls: Option<Vec<f64>>,
    #[serde(default)]
    pub f0_knots: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub f0_strength: Option<f64>,
    #[serde(default)]
    pub seg_splines: Option<Vec<ExternalSegSpline>>,
    #[serde(default)]
    pub end_br: Option<f64>,
    #[serde(default)]
    pub has_q: bool,
    /// Optional scale for unaspirated stop/affricate glottal abduction gestures (e.g. Mandarin tenuis b/d/g).
    /// Defaults to None so English stays bit-identical.
    #[serde(default)]
    pub unaspirated_abd_scale: Option<f64>,
    /// Optional scale for voiceless fricative/affricate glottal abduction (e.g. calming Mandarin 3.5-8 kHz hiss).
    /// Defaults to None so English stays bit-identical.
    #[serde(default)]
    pub fric_abd_scale: Option<f64>,
    /// Optional per-syllable breath modulation spans `[t0, t1, target_breath]` replacing uniform `stress-breath`.
    /// Defaults to None so English stays bit-identical.
    #[serde(default)]
    pub breath_spans: Option<Vec<[f64; 3]>>,
    /// Optional non-destructive multiplicative breath spans `[t0, t1, mul]` applied on top of
    /// English's existing phrase declination & `stress-breath` curve (1.0 = exact identity).
    #[serde(default)]
    pub breath_mul_spans: Option<Vec<[f64; 3]>>,
    /// Optional per-syllable glottal source dynamics spans `[t0, t1, d_oq, d_asym, d_asp]`.
    /// Defaults to None so English stays bit-identical.
    #[serde(default)]
    pub src_spans: Option<Vec<[f64; 5]>>,
    /// Speaker resting Epilarynx baseline used when a target omits Epilarynx (None = NEUTRAL 0.0).
    #[serde(default)]
    pub epilarynx_base: Option<f64>,
    /// Skip applying neural Epilarynx residual deltas on segment splines.
    #[serde(default)]
    pub skip_epilarynx_spline: bool,
}

/// Monotonic continuous piecewise-linear time warp of a [`Plan`] from per-segment duration multipliers.
/// Keeps slopes at `1.0` outside scaled segments (preserving exact initial breath lead, pauses,
/// consonant closures/releases, and trailing fade) while smoothly scaling vowels and shifting
/// downstream segments and gestures rigidly.
pub fn apply_plan_time_warp(plan: &mut Plan, seg_muls: &[f64]) {
    let n = plan.segments.len();
    if n == 0 || seg_muls.is_empty() {
        return;
    }
    if !seg_muls.iter().take(n).any(|&m| (m - 1.0).abs() > 1e-6) {
        return;
    }
    // Build strictly monotonic piecewise-linear knot map (t_old -> t_new)
    let mut old_t: Vec<f64> = Vec::with_capacity(2 * n + 2);
    let mut new_t: Vec<f64> = Vec::with_capacity(2 * n + 2);
    let mut cur_old = 0.0f64;
    let mut cur_new = 0.0f64;
    old_t.push(0.0);
    new_t.push(0.0);
    for (i, seg) in plan.segments.iter().enumerate() {
        let m = seg_muls.get(i).copied().unwrap_or(1.0).clamp(0.5, 2.0);
        let t0 = seg.t0.max(cur_old);
        if t0 > cur_old + 1e-9 {
            cur_new += t0 - cur_old;
            cur_old = t0;
            old_t.push(cur_old);
            new_t.push(cur_new);
        }
        let t1 = seg.t1.max(t0);
        if t1 > cur_old + 1e-9 {
            cur_new += (t1 - cur_old) * m;
            cur_old = t1;
            old_t.push(cur_old);
            new_t.push(cur_new);
        }
    }
    let warp = |t: f64| -> f64 {
        if t <= 0.0 {
            return t;
        }
        let last_i = old_t.len() - 1;
        if t >= old_t[last_i] {
            return new_t[last_i] + (t - old_t[last_i]);
        }
        let idx = old_t.partition_point(|&x| x <= t);
        let j = idx.saturating_sub(1);
        let x0 = old_t[j];
        let x1 = old_t[j + 1];
        let span = (x1 - x0).max(1e-12);
        let frac = ((t - x0) / span).clamp(0.0, 1.0);
        new_t[j] + frac * (new_t[j + 1] - new_t[j])
    };

    for seg in plan.segments.iter_mut() {
        seg.t0 = warp(seg.t0);
        seg.t1 = warp(seg.t1).max(seg.t0);
    }
    for g in plan.gestures.iter_mut() {
        let wt0 = warp(g.t0);
        let wt1 = warp(g.t1).max(wt0);
        if g.ramp_in > 0.0 {
            g.ramp_in = (wt0 - warp((g.t0 - g.ramp_in).max(0.0))).max(1e-4);
        }
        if g.ramp_out > 0.0 {
            g.ramp_out = (warp(g.t1 + g.ramp_out) - wt1).max(1e-4);
        }
        g.t0 = wt0;
        g.t1 = wt1;
    }
    for sp in plan.src_spans.iter_mut() {
        sp[0] = warp(sp[0]);
        sp[1] = warp(sp[1]).max(sp[0]);
    }
    for sp in plan.cavity_spans.iter_mut() {
        sp[0] = warp(sp[0]);
        sp[1] = warp(sp[1]).max(sp[0]);
    }
    plan.end = warp(plan.end);
}

/// Sample a plan's baseline F0 curve on the 10 ms grid (`t = 0.00, 0.01, ...`).
pub fn sample_plan_f0_frames(plan: &Plan, base_f0: f64) -> Vec<f64> {
    let mut score = GestureScore::new();
    score.add_all(&plan.gestures);
    let n_frames = ((plan.end + 0.3) / 0.01).floor().max(1.0) as usize + 1;
    let mut out = Vec::with_capacity(n_frames);
    for k in 0..n_frames {
        let t = k as f64 * 0.01;
        let b = score.blend(ControlKey::F0, t);
        out.push(if b.weight > 0.0 { b.value } else { base_f0 });
    }
    out
}

/// Apply an external neural prosody override (optional time warp + F0 spline + physically-clamped
/// 7-ch vowel splines + statement-final breath taper) directly onto a planned utterance.
pub fn apply_external_override(plan: &mut Plan, ov: &ExternalProsodyOverride) {
    use crate::anatomy::human::{ArticKey, NEUTRAL};
    if let Some(ref muls) = ov.seg_dur_muls {
        apply_plan_time_warp(plan, muls);
    }
    if let Some(ref f0k) = ov.f0_knots {
        if f0k.len() >= 2 {
            plan.gestures.retain(|g| !g.targets.has(ControlKey::F0));
            push_f0_spline_knots(&mut plan.gestures, f0k, ov.f0_strength.unwrap_or(4.0));
        }
    }
    if let Some(ref ssplines) = ov.seg_splines {
        let skeys = [
            (ArticKey::TbX, 1.2, 4.6),
            (ArticKey::TbY, 5.0, 8.8),
            (ArticKey::Jaw, 0.05, 2.3),
            (ArticKey::LipAp, 0.12, 2.0),
            (ArticKey::LipWidth, 0.0, 1.0),
            (ArticKey::Root, -0.9, 0.9),
            (ArticKey::Epilarynx, 0.0, 1.0),
            (ArticKey::Velum, 0.0, 0.45),
        ];
        let ext_keys = [
            (ArticKey::LipProt, 0.0, 1.4),
            (ArticKey::TtX, 4.5, 7.2),
            (ArticKey::TtY, 5.0, 10.2),
            (ArticKey::TtCurl, 0.0, 1.0),
        ];
        let mut used = vec![false; plan.gestures.len()];
        let mut new_gs: Vec<Gesture> = Vec::new();
        for sp in ssplines {
            if sp.seg_idx >= plan.segments.len() {
                continue;
            }
            let seg = &plan.segments[sp.seg_idx];
            let st0 = seg.t0;
            let st1 = seg.t1;
            let sipa = seg.ipa.as_str();
            let gi = plan.gestures.iter().enumerate().position(|(k, g)| {
                !used[k]
                    && (sp.allow_consonant || g.strength <= 3.0)
                    && g.label_str() == sipa
                    && (g.t1 - st1).abs() < 0.04
                    && (g.t0 - st0).abs() < 0.08
                    && (g.targets.has(ControlKey::Artic(ArticKey::TbX))
                        || g.targets.has(ControlKey::Artic(ArticKey::Jaw))
                        || g.targets.has(ControlKey::Artic(ArticKey::LipAp))
                        || g.targets.has(ControlKey::Artic(ArticKey::TtY)))
            });
            let Some(gi) = gi else { continue };
            used[gi] = true;
            let g = plan.gestures[gi].clone();
            let a0 = g.t0;
            let t_end = g.t1.max(a0 + 0.012);
            let dur = t_end - a0;
            let build_tgt = |ds: [f64; 8], ext: Option<[f64; 4]>| {
                let mut tg = g.targets;
                for (j, &(ak, lo, hi)) in skeys.iter().enumerate() {
                    if ak == ArticKey::Epilarynx && ov.skip_epilarynx_spline {
                        continue;
                    }
                    if ds[j].abs() > 1e-6 {
                        let base_v = tg.get(ak).unwrap_or_else(|| {
                            if ak == ArticKey::Epilarynx {
                                ov.epilarynx_base.unwrap_or_else(|| NEUTRAL.get(ak))
                            } else {
                                NEUTRAL.get(ak)
                            }
                        });
                        if !sp.allow_consonant && ak == ArticKey::Velum && base_v >= 0.25 {
                            continue;
                        }
                        tg.set(ak, (base_v + ds[j]).clamp(lo, hi));
                    }
                }
                if let Some(ex) = ext {
                    for (j, &(ak, lo, hi)) in ext_keys.iter().enumerate() {
                        if ex[j].abs() > 1e-6 {
                            let base_v = tg.get(ak).unwrap_or_else(|| NEUTRAL.get(ak));
                            tg.set(ak, (base_v + ex[j]).clamp(lo, hi));
                        }
                    }
                }
                tg
            };
            let t_on1 = a0 + 0.10 * dur;
            let t_mid = a0 + 0.50 * dur;
            let t_off0 = a0 + 0.90 * dur;
            let r_mid = 0.40 * dur;
            let mut g1 = Gesture::new(a0, t_on1, g.ramp_in, r_mid, g.strength, build_tgt(sp.d_on, sp.d_on_ext)).label(g.label_str());
            let mut g2 = Gesture::new(t_mid, t_mid, r_mid, r_mid, g.strength, build_tgt(sp.d_mid, sp.d_mid_ext)).label(g.label_str());
            let mut g3 = Gesture::new(t_off0, t_end, r_mid, g.ramp_out, g.strength, build_tgt(sp.d_off, sp.d_off_ext)).label(g.label_str());
            if let Some(spd) = g.speed {
                g1 = g1.speed(spd);
                g2 = g2.speed(spd);
                g3 = g3.speed(spd);
            }
            new_gs.push(g1);
            new_gs.push(g2);
            new_gs.push(g3);
        }
        if !new_gs.is_empty() {
            let mut kept = Vec::with_capacity(plan.gestures.len() + new_gs.len());
            for (k, g) in plan.gestures.drain(..).enumerate() {
                if !used[k] {
                    kept.push(g);
                }
            }
            kept.extend(new_gs);
            plan.gestures = kept;
        }
    }
    if let Some(abd_sc) = ov.unaspirated_abd_scale {
        let sc = abd_sc.clamp(0.15, 1.2);
        // Only attenuate unaspirated STOPS (p/t/k), leaving affricates (ts/tʂ/tɕ) their full frication airflow!
        let stop_spans: Vec<(f64, f64)> = plan
            .segments
            .iter()
            .filter(|s| matches!(s.ipa.as_str(), "p" | "t" | "k"))
            .map(|s| (s.t0, s.t1))
            .collect();
        for g in plan.gestures.iter_mut() {
            if g.label_str() == "aspiration" {
                let is_stop = stop_spans.iter().any(|&(s0, s1)| g.t0 >= s0 - 0.015 && g.t0 <= s1 + 0.015);
                if is_stop {
                    if let Some(v) = g.targets.get(ControlKey::ABDUCTION) {
                        if v <= 0.23 {
                            g.targets.set(ControlKey::ABDUCTION, v * sc);
                            g.ramp_out = (g.ramp_out * (0.5 + 0.5 * sc)).max(0.008);
                        }
                    }
                }
            }
        }
    }
    if let Some(f_sc) = ov.fric_abd_scale {
        let sc = f_sc.clamp(0.55, 1.25);
        let fric_spans: Vec<(f64, f64)> = plan
            .segments
            .iter()
            .filter(|s| matches!(s.ipa.as_str(), "ʂ" | "ɕ" | "s" | "f" | "x" | "h" | "tʂ" | "tɕ" | "ts"))
            .map(|s| (s.t0, s.t1))
            .collect();
        for g in plan.gestures.iter_mut() {
            if let Some(v) = g.targets.get(ControlKey::ABDUCTION) {
                let is_fric = fric_spans.iter().any(|&(s0, s1)| g.t0 >= s0 - 0.025 && g.t0 <= s1 + 0.015);
                if is_fric && v >= 0.24 {
                    g.targets.set(ControlKey::ABDUCTION, (v * sc).clamp(0.18, 0.50));
                }
            }
        }
    }
    if let Some(ref bspans) = ov.breath_spans {
        if !bspans.is_empty() {
            plan.gestures.retain(|g| g.label_str() != "stress-breath");
            for &[t0, t1, val] in bspans {
                if t1 > t0 + 0.008 && val.is_finite() {
                    let dur = t1 - t0;
                    let r = (0.35 * dur).clamp(0.015, 0.040);
                    let mut tg = Targets::default();
                    tg.set(ControlKey::BREATH, val.clamp(0.58, 1.45));
                    plan.gestures.push(Gesture::new(t0, t1, r, r, 1.6, tg).label("stress-breath"));
                }
            }
        }
    }
    if let Some(ref bmuls) = ov.breath_mul_spans {
        if !bmuls.is_empty() {
            let mut base_score = GestureScore::new();
            base_score.add_all(&plan.gestures);
            let w_n = 1.4f64;
            for &[t0, t1, mul] in bmuls {
                if t1 > t0 + 0.008 && mul.is_finite() && (mul - 1.0).abs() > 1e-4 {
                    let tm = 0.5 * (t0 + t1);
                    let b = base_score.blend(ControlKey::BREATH, tm);
                    let base_val = if b.weight > 0.0 { b.value } else { 1.0 };
                    let base_w = if b.weight > 0.0 { b.weight } else { 1.0 };
                    let m_clamped = mul.clamp(0.50, 1.52);
                    let target = (base_val + (1.0 + base_w / w_n) * base_val * (m_clamped - 1.0)).clamp(0.42, 1.65);
                    let dur = t1 - t0;
                    let r = (0.35 * dur).clamp(0.015, 0.040);
                    let mut tg = Targets::default();
                    tg.set(ControlKey::BREATH, target);
                    plan.gestures.push(Gesture::new(t0, t1, r, r, w_n, tg).label("neural-breath"));
                }
            }
        }
    }
    if let Some(ref sspans) = ov.src_spans {
        plan.src_spans = sspans.clone();
    }
    if let Some(end_br) = ov.end_br {
        apply_statement_end_breath_taper(plan, end_br, ov.has_q);
    }
}

fn strip_ipa_base(ipa: &str) -> String {
    ipa.chars()
        .filter(|&c| !matches!(c, 'ˈ' | 'ˌ' | 'ː' | '\u{0300}'..='\u{036F}'))
        .collect()
}

fn is_stop_or_affricate_ipa(ipa: &str) -> bool {
    matches!(
        strip_ipa_base(ipa).as_str(),
        "p" | "b" | "t" | "d" | "k" | "g" | "ɡ" | "tʃ" | "dʒ" | "ɾ" | "ʔ"
    )
}

fn is_obstruent_or_h_ipa(ipa: &str) -> bool {
    matches!(
        strip_ipa_base(ipa).as_str(),
        "p" | "b" | "t" | "d" | "k" | "g" | "ɡ" | "tʃ" | "dʒ" | "ɾ" | "ʔ"
            | "f" | "v" | "θ" | "ð" | "s" | "z" | "ʃ" | "ʒ" | "h"
    )
}

fn phrase_word_count(p: &Phrase) -> usize {
    if !p.words.is_empty() {
        p.words.len()
    } else {
        p.segments.iter().filter(|s| s.word_end == Some(true)).count().max(1)
    }
}

/// Refine syntactic English phrases for connected neural prosody (`CHCF0002` + `ProsodyBrainV5`).
///
/// Merges short-clause (`<= 10` total words) `Intonation::Flat` internal cuts into a single
/// fluid phrase whenever the cut does NOT separate a final stop/affricate from an initial
/// obstruent or `/h/`. Keeping `stop/affricate + obstruent/h` flat cuts preserves the 40 ms
/// articulatory onset lead that prevents cross-word devoicing (`/dʒ | t/`, `/d | h/`, `/p | k/`),
/// while removing unnatural mid-clause pauses (`"canoe | slid"`, `"window | paints"`) and keeping
/// heavy-subject `Continuation` breaks (`"The water in this well | is..."`) untouched.
pub fn refine_english_phrases_for_neural(phrases: &[Phrase]) -> Vec<Phrase> {
    let mut out: Vec<Phrase> = Vec::with_capacity(phrases.len());
    for p in phrases {
        if let Some(prev) = out.last_mut() {
            if matches!(prev.intonation, Intonation::Flat) {
                let tot_words = phrase_word_count(prev) + phrase_word_count(p);
                let l_ipa = prev.segments.last().map(|s| s.ipa.as_str()).unwrap_or("");
                let r_ipa = p.segments.first().map(|s| s.ipa.as_str()).unwrap_or("");
                if tot_words <= 10 && !(is_stop_or_affricate_ipa(l_ipa) && is_obstruent_or_h_ipa(r_ipa)) {
                    prev.segments.extend(p.segments.iter().cloned());
                    prev.words.extend(p.words.iter().cloned());
                    prev.intonation = p.intonation;
                    prev.pause = p.pause;
                    continue;
                }
            }
        }
        out.push(p.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anatomy::human::ArticKey;
    use crate::phonetics::{PlannedSegment, Segment};

    fn fixture(parts: &[(Intonation, &[&str])]) -> (Vec<Phrase>, Plan) {
        let mut phrases = Vec::new();
        let mut plan = Plan::default();
        let mut t = 0.053;
        for &(intonation, phones) in parts {
            let mut segments = Vec::new();
            for (i, &ipa) in phones.iter().enumerate() {
                let vowel = is_vowel_base(ipa);
                let t1 = t + if vowel { 0.15 } else { 0.035 };
                let mut seg = Segment::new(ipa);
                seg.word_end = Some(i + 1 == phones.len() || (vowel && is_vowel_base(phones[i + 1])));
                segments.push(seg);
                plan.segments.push(PlannedSegment {
                    ipa: ipa.into(), t0: t, t1, stress: None,
                    kind: (if vowel { "vowel" } else { "consonant" }).into(),
                });
                let hz = if intonation.is_question() { 140.0 + 20.0 * i as f64 } else { 100.0 };
                plan.gestures.push(Gesture::new(t, t1, 0.03, 0.03, 1.0,
                    Targets::default().with(ControlKey::F0, hz)).label("pitch"));
                t = t1;
            }
            phrases.push(Phrase { segments, intonation, pause: 0.0, words: Vec::new() });
        }
        plan.end = t;
        plan.gestures.push(Gesture::new(0.05, t, 0.02, 0.03, 1.0,
            Targets::default().with(ControlKey::BREATH, 1.0)).label("breath"));
        (phrases, plan)
    }

    fn apply_fixture(phrases: &[Phrase], plan: &mut Plan, cfg: &ProsodyConfig, full: bool) -> bool {
        let (_, _, flat) = encode_english_phrases(phrases, plan, false);
        let mut preds = vec![[0.0; 17]; flat.len()];
        for (i, (s, row)) in flat.iter().zip(&mut preds).enumerate() {
            row[..3].fill(3.0);
            row[3] = if s.is_vowel && i % 2 == 0 { 0.5 } else { -0.5 };
        }
        ConformerModel::apply_with_predictions(phrases, plan, 100.0, cfg, flat, false, |_| {
            EnglishPredictions { preds, extras: None, srcs: None, sem: None, has_full_prosody: full }
        })
    }

    fn score(plan: &Plan) -> GestureScore {
        let mut score = GestureScore::new();
        score.add_all(&plan.gestures);
        score
    }

    #[test]
    fn short_chcf_unlocks_two_and_three_words_and_preserves_single_vowel_contrast() {
        for phones in [&["ɑ", "i"][..], &["ɑ", "i", "ɛ"][..], &["ɑ", "n"][..]] {
            let (phrases, mut plan) = fixture(&[(Intonation::Statement, phones)]);
            let mut cfg = ProsodyConfig::default();
            assert!(!apply_fixture(&phrases, &mut plan, &cfg, false));
            let old_end = plan.segments[0].t1;
            cfg.v6_short_chcf = true;
            assert!(apply_fixture(&phrases, &mut plan, &cfg, false));
            assert!(plan.gestures.iter().any(|g| g.label_str() == "ctrl-f0"));
            assert!(plan.segments[0].t1 > old_end);
            if phones.len() == 2 {
                assert!(plan.segments[0].t1 - plan.segments[0].t0 <= 0.15 * 1.25 + 1e-12);
            }
        }
    }

    #[test]
    fn phrase_q_preserves_exact_rule_pitch_and_only_guards_a_final_question_taper() {
        use Intonation::{Alternative, Question, Statement};
        for (first, last) in [(Statement, Question), (Alternative, Statement)] {
            let (phrases, mut plan) = fixture(&[(first, &["ɑ", "i"]), (last, &["ɑ", "i"])]);
            let mut cfg = ProsodyConfig { a_dur_zm: 0.0, a_br: 0.0, ..Default::default() };
            assert!(!apply_fixture(&phrases, &mut plan, &cfg, false));
            let before = score(&plan);
            cfg.v6_phrase_q = true;
            assert!(apply_fixture(&phrases, &mut plan, &cfg, false));
            let after = score(&plan);
            let q = if first.is_question() { 0 } else { 2 };
            for k in 0..=100 {
                let t = plan.segments[q].t0 + 0.003 * k as f64;
                assert_eq!(before.blend(ControlKey::F0, t), after.blend(ControlKey::F0, t));
            }
            let t = plan.segments[2 - q].t0 + 0.12;
            assert!(after.blend(ControlKey::F0, t).value > 101.0);
            let expected = if last.is_question() { 1.0 } else { cfg.end_br };
            assert!((after.blend(ControlKey::BREATH, plan.end).value - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn event_plan_preserves_closures_final_nasals_and_warped_source_spans() {
        for (full, end_br, expected) in [(false, 0.72, 0.94), (true, 0.72, 0.94), (true, 0.82, 0.82)] {
            let (phrases, mut plan) = fixture(&[
                (Intonation::Statement, &["ɑ", "i", "p", "ɑ", "n"]),
                (Intonation::Statement, &["g", "ɑ", "i", "ɑ", "ŋ"]),
            ]);
            let cfg = ProsodyConfig { v6_event_plan: true, end_br, a_br: 0.0, ..Default::default() };
            let nasal = &plan.segments[4];
            plan.src_spans.push([nasal.t0, nasal.t1, 0.01, 0.02, 0.0]);
            assert!(apply_fixture(&phrases, &mut plan, &cfg, full));
            for (i, floor) in [(2, 0.052), (4, 0.065), (5, 0.042), (9, 0.065)] {
                let seg = &plan.segments[i];
                assert!(seg.t1 - seg.t0 >= floor - 1e-10, "{}", seg.ipa);
            }
            assert_eq!(plan.src_spans[0][0], plan.segments[4].t0);
            assert_eq!(plan.src_spans[0][1], plan.segments[4].t1);
            assert!((score(&plan).blend(ControlKey::BREATH, plan.end).value - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn epilarynx_fix_preserves_speaker_baseline() {
        let mk_plan = || {
            let mut tg = Targets::default();
            tg.set(ArticKey::TbX, 2.8);
            let g = Gesture::new(0.10, 0.25, 0.02, 0.02, 1.0, tg).label("ɑ");
            Plan {
                gestures: vec![g],
                segments: vec![PlannedSegment { ipa: "ɑ".into(), t0: 0.10, t1: 0.25, stress: Some(1), kind: "vowel".into() }],
                end: 0.30,
                src_spans: Vec::new(),
                cavity_spans: Vec::new(),
            }
        };
        let sp = ExternalSegSpline {
            seg_idx: 0,
            d_on: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.10, 0.0],
            d_mid: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.10, 0.0],
            d_off: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.10, 0.0],
            ..Default::default()
        };
        let mut p1 = mk_plan();
        apply_external_override(
            &mut p1,
            &ExternalProsodyOverride {
                seg_splines: Some(vec![sp.clone()]),
                epilarynx_base: Some(0.85),
                ..Default::default()
            },
        );
        let e1 = p1.gestures[0].targets.get(ArticKey::Epilarynx).unwrap();
        assert!((e1 - 0.75).abs() < 1e-6, "expected 0.75, got {e1}");

        let mut p2 = mk_plan();
        apply_external_override(
            &mut p2,
            &ExternalProsodyOverride {
                seg_splines: Some(vec![sp]),
                skip_epilarynx_spline: true,
                ..Default::default()
            },
        );
        assert!(p2.gestures[0].targets.get(ArticKey::Epilarynx).is_none());
    }
}
