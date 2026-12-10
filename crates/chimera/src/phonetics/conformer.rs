//! Pure-Rust int8 Conformer + BiGRU prosody & coarticulation controller (`CHCF0001`).
//! Matches `LargeJointConformerNet` (`d_model`, `n_blocks`, 8-head MHA, kernel-7 GLU-Conv,
//! 2-layer BiGRU, 4 MLP heads). Runs strictly off the audio thread at utterance plan time,
//! uses only `crate::math::{exp, tanh}` for transcendentals, deterministic across native & wasm32.

use crate::control::score::{ControlKey, Gesture, GestureScore, Targets};
use crate::math::{exp, ln, pow, tanh};
use crate::phonetics::english::Phrase;
use crate::phonetics::pos_tagger;
use crate::phonetics::{Intonation, Plan};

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
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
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
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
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

        let (head_art4_extra, head_pause) = if is_v2 {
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
            (ex, hp)
        } else {
            (None, None)
        };

        Ok(Self {
            d_model, n_blocks, n_heads, kernel,
            e_base, e_man, e_tone, e_stress, e_pr, e_pos,
            in_l, in_ln, blocks,
            gru_l0_f, gru_l0_r, gru_l1_f, gru_l1_r, post_ln,
            head_f0, head_dur, head_br, head_art,
            head_art4_extra, head_pause,
        })
    }

    pub fn has_7ch(&self) -> bool {
        self.head_art4_extra.is_some()
    }

    pub fn has_pause(&self) -> bool {
        self.head_pause.is_some()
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

    fn encode_hidden(&self, cat: &[[usize; 6]], cont: &[[f32; 24]]) -> Vec<Vec<f32>> {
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
        hs
    }

    /// Forward pass from pre-encoded categorical `[6]` and continuous `[24]` features per segment.
    /// Returns `[f32; 17]` per segment plus optional `[f32; 12]` 4-ch extra vowel splines (`CHCF0002`).
    pub fn predict_encoded_full(
        &self,
        cat: &[[usize; 6]],
        cont: &[[f32; 24]],
    ) -> (Vec<[f32; 17]>, Option<Vec<[f32; 12]>>) {
        let hs = self.encode_hidden(cat, cont);
        let t_len = hs.len();
        if t_len == 0 {
            return (Vec::new(), None);
        }
        let mut m128 = vec![0.0f32; 128];
        let mut m64 = vec![0.0f32; 64];
        let mut out_f0 = [0.0f32; 3];
        let mut out_dur = [0.0f32; 1];
        let mut out_br = [0.0f32; 1];
        let mut out_art = [0.0f32; 12];
        let mut out_ex = [0.0f32; 12];
        let mut preds = Vec::with_capacity(t_len);
        let mut extras = self.head_art4_extra.as_ref().map(|_| Vec::with_capacity(t_len));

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
        }
        (preds, extras)
    }

    /// Forward pass from pre-encoded categorical `[6]` and continuous `[24]` features per segment.
    /// Returns `[f32; 17]` per segment: `[f0_on, f0_mid, f0_off, log_dur, breath, artic_3pt(12)]`.
    pub fn predict_encoded(&self, cat: &[[usize; 6]], cont: &[[f32; 24]]) -> Vec<[f32; 17]> {
        self.predict_encoded_full(cat, cont).0
    }

    /// Predict per-segment `(pause_prob, expected_pause_dur_s)` using the `CHCF0002` `HeadPause`.
    pub fn predict_pause_encoded(&self, cat: &[[usize; 6]], cont: &[[f32; 24]]) -> Option<Vec<(f32, f32)>> {
        let hp = self.head_pause.as_ref()?;
        let hs = self.encode_hidden(cat, cont);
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
        let Some(pauses) = self.predict_pause_encoded(&cat, &cont) else {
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
        text_has_q: bool,
        cfg: &ProsodyConfig,
    ) -> bool {
        let (cat, cont, mut flat) = encode_english_phrases(phrases, plan, is_female);
        if flat.is_empty() {
            return false;
        }
        let n_words = flat.iter().filter(|s| s.word_end).count();
        let has_q = text_has_q
            || phrases.iter().any(|p| {
                matches!(
                    p.intonation,
                    Intonation::Question | Intonation::Alternative | Intonation::Exclamation
                )
            });
        if n_words <= 3 || (cfg.q_guard && has_q) {
            return false;
        }

        let (preds, extras) = self.predict_encoded_full(&cat, &cont);

        // Optional duration-weighted zero-mean vowel timing contrast (preserves ~1.000x total
        // utterance duration and exact 1.000x consonant durations; refreshes flat t0/t1 before F0/splines).
        if cfg.a_dur_zm > 0.0 && !plan.segments.is_empty() {
            let mut v_idx = Vec::new();
            for (i, s) in flat.iter().enumerate() {
                if s.is_vowel {
                    v_idx.push(i);
                }
            }
            if v_idx.len() >= 3 {
                let mut w_sum = 0.0f64;
                let mut wl_sum = 0.0f64;
                for &i in &v_idx {
                    let bd = (flat[i].t1 - flat[i].t0).max(0.02);
                    let dl = cfg.a_dur_zm * (preds[i][3] as f64);
                    w_sum += bd;
                    wl_sum += bd * dl;
                }
                let mean_log = wl_sum / w_sum.max(1e-6);
                let mut seg_muls = vec![1.0f64; plan.segments.len()];
                let mut si = 0usize;
                for (i, s) in flat.iter().enumerate() {
                    let n_sub = if s.is_diph { 2 } else { 1 };
                    if s.is_vowel {
                        let bd = (s.t1 - s.t0).max(0.015);
                        let dl = (cfg.a_dur_zm * (preds[i][3] as f64) - mean_log).clamp(-0.18, 0.22);
                        let mut sc = crate::math::exp(dl);
                        let fl = if s.is_diph {
                            0.095
                        } else if s.stress > 0 {
                            0.075
                        } else {
                            0.045
                        };
                        sc = sc.clamp(fl / bd, 0.230 / bd).clamp(0.78, 1.28);
                        for k in 0..n_sub {
                            if si + k < seg_muls.len() {
                                seg_muls[si + k] = sc;
                            }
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
            if s.is_sonorant {
                son_ts.push(0.5 * (s.t0 + s.t1));
                son_ys.push(preds[i][1] as f64);
            }
        }
        let use_detrend = son_ts.len() >= 3 && (cfg.slope_gain - cfg.f0_gain).abs() > 1e-4;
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
            let mut eff_a = cfg.a_f0;
            if let Some(a_str) = cfg.a_f0_str {
                if s.is_vowel && s.stress == 1 {
                    eff_a = a_str;
                }
            }
            if cfg.q_guard
                && (matches!(
                    s.intonation,
                    Intonation::Question | Intonation::Alternative | Intonation::Exclamation
                ) || matches!(s.pitch_role, 1 | 5 | 6 | 7 | 8))
            {
                eff_a = 0.0;
            }
            let dur = (s.t1 - s.t0).max(0.012);
            for (frac, col) in [(0.15, 0usize), (0.50, 1usize), (0.85, 2usize)] {
                let tk = s.t0 + frac * dur;
                let raw_st = preds[i][col] as f64;
                let st_val = if use_detrend {
                    let trend = a_ic + b_sl * (tk - t_mu);
                    cfg.slope_gain * trend + cfg.f0_gain * (raw_st - trend)
                } else {
                    cfg.f0_gain * raw_st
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
        let t_limit = plan.end + 0.01;
        while tg < t_limit - 1e-9 {
            grid_t.push(tg);
            tg += cfg.f0_dt;
        }
        if grid_t.len() < 2 {
            return false;
        }

        let nn_curve: Vec<f64> = grid_t.iter().map(|&t| interp_1d(&t_anc, &hz_anc, t)).collect();
        let alpha_curve: Vec<f64> = grid_t.iter().map(|&t| interp_1d(&t_anc, &w_anc, t)).collect();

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
        if let Some(a_mac) = cfg.a_macro {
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
        if (cfg.post_ac_gain - 1.0).abs() > 1e-4 && m >= 4 {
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
                let eff_g = if alpha_curve[k] > 0.01 { cfg.post_ac_gain } else { 1.0 };
                log_blend[k] = trend_g + eff_g * (log_blend[k] - trend_g);
            }
        }

        let lo_hz = med_f0 * 0.64;
        let hi_hz = med_f0 * 1.78;
        let knots: Vec<[f64; 2]> = grid_t
            .iter()
            .zip(log_blend.iter())
            .map(|(&tk, &lb)| [tk, exp(lb).clamp(lo_hz, hi_hz)])
            .collect();

        plan.gestures.retain(|g| !g.targets.has(ControlKey::F0));
        push_f0_spline_knots(&mut plan.gestures, &knots, cfg.f0_strength);

        // 3-pt physically-clamped neural vowel splines ([TbX, TbY, Jaw] + CHCF0002 [LipAp, LipWidth, Root, Epilarynx])
        if cfg.a_art > 0.0 {
            let mut ssplines: Vec<ExternalSegSpline> = Vec::new();
            let mut si = 0usize;
            for (i, s) in flat.iter().enumerate() {
                if s.is_vowel {
                    let mut v0 = [0.0f64; 8];
                    let mut v1 = [0.0f64; 8];
                    let mut v2 = [0.0f64; 8];
                    for j in 0..3 {
                        let p0 = preds[i][5 + j] as f64;
                        let p1 = preds[i][9 + j] as f64;
                        let p2 = preds[i][13 + j] as f64;
                        let dc = 0.25 * p0 + 0.50 * p1 + 0.25 * p2;
                        v0[j] = cfg.a_art * ((p0 - dc) + cfg.dc_keep * dc);
                        v1[j] = cfg.a_art * ((p1 - dc) + cfg.dc_keep * dc);
                        v2[j] = cfg.a_art * ((p2 - dc) + cfg.dc_keep * dc);
                    }
                    if let (Some(ex12), true) = (&extras, cfg.g_ex > 0.0) {
                        for j in 0..4 {
                            let e0 = ex12[i][j] as f64;
                            let e1 = ex12[i][4 + j] as f64;
                            let e2 = ex12[i][8 + j] as f64;
                            let edc = 0.25 * e0 + 0.50 * e1 + 0.25 * e2;
                            v0[3 + j] = cfg.g_ex * ((e0 - edc) + cfg.dc_ex * edc);
                            v1[3 + j] = cfg.g_ex * ((e1 - edc) + cfg.dc_ex * edc);
                            v2[3 + j] = cfg.g_ex * ((e2 - edc) + cfg.dc_ex * edc);
                        }
                    }
                    if s.is_diph {
                        let mut m0 = [0.0f64; 8];
                        let mut m1 = [0.0f64; 8];
                        for j in 0..8 {
                            m0[j] = 0.5 * (v0[j] + v1[j]);
                            m1[j] = 0.5 * (v1[j] + v2[j]);
                        }
                        ssplines.push(ExternalSegSpline { seg_idx: si, d_on: v0, d_mid: m0, d_off: v1 });
                        ssplines.push(ExternalSegSpline { seg_idx: si + 1, d_on: v1, d_mid: m1, d_off: v2 });
                    } else {
                        ssplines.push(ExternalSegSpline { seg_idx: si, d_on: v0, d_mid: v1, d_off: v2 });
                    }
                }
                si += if s.is_diph { 2 } else { 1 };
            }
            if !ssplines.is_empty() {
                apply_external_override(
                    plan,
                    &ExternalProsodyOverride { seg_splines: Some(ssplines), ..Default::default() },
                );
            }
        }
        // Gentle statement-final breath taper (splits phrase-long carrier "breath" over the final 220 ms
        // so Birkholz-Titze zipper glottis natural tail creak actually engages without touching earlier speech)
        apply_statement_end_breath_taper(plan, cfg.end_br, has_q);
        true
    }
}

/// Apply a smooth cosine statement-final breath taper over the last 220 ms of `plan`.
/// Splits phrase-long carrier `BREATH` gestures (> 120 ms) into an untouched prefix plus smooth 25 ms
/// partition-of-unity knots across `[t_start .. g.t1]`, avoiding the midpoint bug where phrase-long
/// carriers were missed completely. Leaves `burst-breath` and `v-support` untouched.
fn apply_statement_end_breath_taper(plan: &mut Plan, end_br: f64, has_q: bool) {
    if (end_br - 1.0).abs() <= 1e-4 || has_q || plan.end <= 0.45 {
        return;
    }
    let t_start = (plan.end - 0.220).max(0.20);
    let span = (plan.end - t_start).max(0.05);
    let eval_mul = |t: f64| -> f64 {
        if t <= t_start {
            1.0
        } else {
            let u = ((t - t_start) / span).clamp(0.0, 1.0);
            let s = 0.5 - 0.5 * crate::math::cos(std::f64::consts::PI * u);
            (1.0 + (end_br - 1.0) * s).clamp(0.62, 1.35)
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


#[derive(Clone, Debug)]
pub struct ProsodyConfig {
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
}

impl Default for ProsodyConfig {
    fn default() -> Self {
        Self {
            a_f0: 0.54,
            a_f0_str: Some(0.34),
            a_macro: Some(0.78),
            macro_sigma_s: 0.26,
            slope_gain: 0.66,
            f0_gain: 1.12,
            post_ac_gain: 1.06,
            f0_strength: 4.0,
            f0_dt: 0.010,
            q_guard: true,
            end_br: 0.84,
            a_art: 0.22,
            dc_keep: 0.15,
            g_ex: 0.14,
            dc_ex: 0.12,
            a_dur_zm: 0.35,
        }
    }
}

pub struct FlatSegMeta {
    pub t0: f64,
    pub t1: f64,
    pub is_vowel: bool,
    pub is_diph: bool,
    pub stress: u8,
    pub is_sonorant: bool,
    pub word_end: bool,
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
            if si >= segs_c.len() {
                break;
            }
            let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
            let t0 = segs_c[si].t0;
            let t1 = if diph { segs_c[si + 1].t1 } else { segs_c[si].t1 };
            let bd = (t1 - t0).max(0.012);
            let base = strip_diacritics(&s.ipa);
            let is_v = is_vowel_base(&base);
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
            word_end: r.word_end,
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

/// 3-point physically-clamped segment spline for external neural prosody (e.g. G384 7-ch vowels).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalSegSpline {
    pub seg_idx: usize,
    pub d_on: [f64; 8],
    pub d_mid: [f64; 8],
    pub d_off: [f64; 8],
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
                    && g.strength <= 3.0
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
            let build_tgt = |ds: [f64; 8]| {
                let mut tg = g.targets;
                for (j, &(ak, lo, hi)) in skeys.iter().enumerate() {
                    if ds[j].abs() > 1e-6 {
                        let base_v = tg.get(ak).unwrap_or_else(|| NEUTRAL.get(ak));
                        if ak == ArticKey::Velum && base_v >= 0.25 {
                            continue;
                        }
                        tg.set(ak, (base_v + ds[j]).clamp(lo, hi));
                    }
                }
                tg
            };
            let t_on1 = a0 + 0.10 * dur;
            let t_mid = a0 + 0.50 * dur;
            let t_off0 = a0 + 0.90 * dur;
            let r_mid = 0.40 * dur;
            let mut g1 = Gesture::new(a0, t_on1, g.ramp_in, r_mid, g.strength, build_tgt(sp.d_on)).label(g.label_str());
            let mut g2 = Gesture::new(t_mid, t_mid, r_mid, r_mid, g.strength, build_tgt(sp.d_mid)).label(g.label_str());
            let mut g3 = Gesture::new(t_off0, t_end, r_mid, g.ramp_out, g.strength, build_tgt(sp.d_off)).label(g.label_str());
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
    if let Some(end_br) = ov.end_br {
        apply_statement_end_breath_taper(plan, end_br, ov.has_q);
    }
}
