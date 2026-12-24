//! Pure-Rust/WASM Mandarin (`CHCZ0001`) and Japanese (`CHCJ0001` + `JLEX0001`) neural prosody,
//! phrasing, pitch-accent, and 12-channel articulation controllers.
//!
//! Runs 100% off the audio thread at utterance plan time with zero Python servers, zero external
//! C++ libraries, and zero impact on English (`prosody-en.chcf.gz` is untouched). Uses only
//! `crate::math::{exp, pow, tanh}` for transcendentals so native & wasm32 stay deterministic.

use crate::anatomy::human::BodyMix;
use crate::math::{exp, pow, tanh};
use crate::phonetics::conformer::{
    apply_external_override, ExternalProsodyOverride, ExternalSegSpline,
};
use crate::phonetics::english::Phrase;
use crate::phonetics::mandarin::{is_han, MandarinLexicon};
use crate::phonetics::planner::{plan_phrases, PhraseInput, PlanOptions};
use crate::phonetics::{Intonation, Plan, Segment};
use crate::voice::profile::VoiceProfile;
use serde::{Deserialize, Serialize};

/// Return payload of pure-Rust Mandarin / Japanese neural planning.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CjkPlannedSpeech {
    pub phrases: Vec<Phrase>,
    pub plan: Plan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_patch: Option<VoiceProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_mix: Option<BodyMix>,
    pub model: String,
}

// =========================================================================
// Shared quantized Conformer + 2-layer BiGRU runtime
// =========================================================================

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

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp_h = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp_h == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp_h == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp_h + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("unexpected EOF at {} + {} > {}", self.pos, n, self.data.len()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.read_bytes(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
    fn f16_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.read_bytes(n * 2)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(2) {
            out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
        Ok(out)
    }
    fn i8_vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        let b = self.read_bytes(n)?;
        Ok(b.iter().map(|&x| x as i8).collect())
    }
}

#[derive(Clone)]
struct Embed {
    vocab: usize,
    dim: usize,
    data: Vec<f32>,
}

impl Embed {
    fn parse(r: &mut BinReader) -> Result<Self, String> {
        let vocab = r.u16()? as usize;
        let dim = r.u16()? as usize;
        let data = r.f16_vec(vocab * dim)?;
        Ok(Self { vocab, dim, data })
    }
    #[inline]
    fn row(&self, idx: usize) -> &[f32] {
        let i = idx.min(self.vocab.saturating_sub(1));
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

/// Row-wise symmetric INT8 linear layer (`scales[rows]`, `q[rows * cols]`, `b[rows]`).
#[derive(Clone)]
struct QLinear {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    q: Vec<i8>,
    b: Vec<f32>,
}

impl QLinear {
    fn parse(r: &mut BinReader) -> Result<Self, String> {
        let rows = r.u16()? as usize;
        let cols = r.u16()? as usize;
        let scales = r.f32_vec(rows)?;
        let q = r.i8_vec(rows * cols)?;
        let b = r.f32_vec(rows)?;
        Ok(Self { rows, cols, scales, q, b })
    }

    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        let x = &x[..cols];
        for r in 0..self.rows {
            let qr = &self.q[r * cols..(r + 1) * cols];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut c = 0usize;
            while c + 4 <= cols {
                s0 += (qr[c] as f32) * x[c];
                s1 += (qr[c + 1] as f32) * x[c + 1];
                s2 += (qr[c + 2] as f32) * x[c + 2];
                s3 += (qr[c + 3] as f32) * x[c + 3];
                c += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while c < cols {
                acc += (qr[c] as f32) * x[c];
                c += 1;
            }
            out[r] = self.b[r] + acc * self.scales[r];
        }
    }
}

#[derive(Clone)]
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn parse(r: &mut BinReader, dim: usize) -> Result<Self, String> {
        let w = r.f32_vec(dim)?;
        let b = r.f32_vec(dim)?;
        Ok(Self { w, b })
    }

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
struct GroupNorm {
    groups: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl GroupNorm {
    fn parse(r: &mut BinReader, dim: usize, groups: usize) -> Result<Self, String> {
        let w = r.f32_vec(dim)?;
        let b = r.f32_vec(dim)?;
        Ok(Self { groups, w, b })
    }

    /// PyTorch `GroupNorm(G, C)` over `(C, L)` layout (stored here as `[L, C]`):
    /// normalizes each group across BOTH `(C/G)` channels AND all `L` timesteps!
    fn apply_seq_silu(&self, x: &mut [f32], seq_len: usize, d: usize) {
        let g_ch = d / self.groups;
        let n_el = (g_ch * seq_len).max(1) as f32;
        for g in 0..self.groups {
            let c0 = g * g_ch;
            let c1 = c0 + g_ch;
            let mut mean = 0.0f32;
            for t in 0..seq_len {
                let row = &x[t * d..t * d + d];
                for c in c0..c1 {
                    mean += row[c];
                }
            }
            mean /= n_el;
            let mut var = 0.0f32;
            for t in 0..seq_len {
                let row = &x[t * d..t * d + d];
                for c in c0..c1 {
                    let dv = row[c] - mean;
                    var += dv * dv;
                }
            }
            let inv_std = 1.0 / (var / n_el + 1e-5).sqrt();
            for t in 0..seq_len {
                let row = &mut x[t * d..t * d + d];
                for c in c0..c1 {
                    let v = (row[c] - mean) * inv_std * self.w[c] + self.b[c];
                    row[c] = silu_f32(v);
                }
            }
        }
    }
}

#[derive(Clone)]
struct ConformerBlock {
    d: usize,
    n_heads: usize,
    kernel: usize,
    ff1_ln: LayerNorm,
    ff1_1: QLinear,
    ff1_2: QLinear,
    attn_ln: LayerNorm,
    attn_qkv: QLinear,
    attn_out: QLinear,
    conv_ln: LayerNorm,
    conv_pw1: QLinear,
    conv_dw_w: Vec<f32>, // [d, kernel]
    conv_dw_b: Vec<f32>, // [d]
    conv_gn: GroupNorm,
    conv_pw2: QLinear,
    ff2_ln: LayerNorm,
    ff2_1: QLinear,
    ff2_2: QLinear,
    out_ln: LayerNorm,
}

impl ConformerBlock {
    fn parse(r: &mut BinReader, d: usize, n_heads: usize, kernel: usize) -> Result<Self, String> {
        let ff1_ln = LayerNorm::parse(r, d)?;
        let ff1_1 = QLinear::parse(r)?;
        let ff1_2 = QLinear::parse(r)?;
        let attn_ln = LayerNorm::parse(r, d)?;
        let attn_qkv = QLinear::parse(r)?;
        let attn_out = QLinear::parse(r)?;
        let conv_ln = LayerNorm::parse(r, d)?;
        let conv_pw1 = QLinear::parse(r)?;
        let conv_dw_w = r.f32_vec(d * kernel)?;
        let conv_dw_b = r.f32_vec(d)?;
        let conv_gn = GroupNorm::parse(r, d, 8)?;
        let conv_pw2 = QLinear::parse(r)?;
        let ff2_ln = LayerNorm::parse(r, d)?;
        let ff2_1 = QLinear::parse(r)?;
        let ff2_2 = QLinear::parse(r)?;
        let out_ln = LayerNorm::parse(r, d)?;
        Ok(Self {
            d,
            n_heads,
            kernel,
            ff1_ln,
            ff1_1,
            ff1_2,
            attn_ln,
            attn_qkv,
            attn_out,
            conv_ln,
            conv_pw1,
            conv_dw_w,
            conv_dw_b,
            conv_gn,
            conv_pw2,
            ff2_ln,
            ff2_1,
            ff2_2,
            out_ln,
        })
    }

    fn forward_inplace(&self, x: &mut [f32], seq_len: usize) {
        let d = self.d;
        let mut ln_buf = vec![0.0f32; d];
        let mut hid2 = vec![0.0f32; 2 * d];
        let mut tmp_d = vec![0.0f32; d];

        // 1. FF1 (0.5 residual)
        for t in 0..seq_len {
            let row = &mut x[t * d..(t + 1) * d];
            self.ff1_ln.apply_into(row, &mut ln_buf);
            self.ff1_1.apply(&ln_buf, &mut hid2);
            for v in hid2.iter_mut() {
                *v = silu_f32(*v);
            }
            self.ff1_2.apply(&hid2, &mut tmp_d);
            for c in 0..d {
                row[c] += 0.5 * tmp_d[c];
            }
        }

        // 2. Multi-Head Self-Attention
        let mut qkv = vec![0.0f32; seq_len * 3 * d];
        for t in 0..seq_len {
            self.attn_ln.apply_into(&x[t * d..(t + 1) * d], &mut ln_buf);
            self.attn_qkv.apply(&ln_buf, &mut qkv[t * 3 * d..(t + 1) * 3 * d]);
        }
        let hd = d / self.n_heads;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let mut attn_cat = vec![0.0f32; seq_len * d];
        let mut scores = vec![0.0f32; seq_len];
        for h in 0..self.n_heads {
            let h_off = h * hd;
            for tq in 0..seq_len {
                let q = &qkv[tq * 3 * d + h_off..tq * 3 * d + h_off + hd];
                let mut mx = f32::NEG_INFINITY;
                for tk in 0..seq_len {
                    let k = &qkv[tk * 3 * d + d + h_off..tk * 3 * d + d + h_off + hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += q[i] * k[i];
                    }
                    let s = dot * inv_sqrt_hd;
                    scores[tk] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for tk in 0..seq_len {
                    let w = exp(((scores[tk] - mx) as f64).clamp(-40.0, 0.0)) as f32;
                    scores[tk] = w;
                    sum += w;
                }
                let inv_sum = 1.0 / sum.max(1e-12);
                let dst = &mut attn_cat[tq * d + h_off..tq * d + h_off + hd];
                for tk in 0..seq_len {
                    let w = scores[tk] * inv_sum;
                    let v = &qkv[tk * 3 * d + 2 * d + h_off..tk * 3 * d + 2 * d + h_off + hd];
                    for i in 0..hd {
                        dst[i] += w * v[i];
                    }
                }
            }
        }
        for t in 0..seq_len {
            self.attn_out.apply(&attn_cat[t * d..(t + 1) * d], &mut tmp_d);
            let row = &mut x[t * d..(t + 1) * d];
            for c in 0..d {
                row[c] += tmp_d[c];
            }
        }

        // 3. Convolution module: LN -> PW1 -> GLU -> DWConv -> GroupNorm -> SiLU -> PW2
        let mut glu = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            self.conv_ln.apply_into(&x[t * d..(t + 1) * d], &mut ln_buf);
            self.conv_pw1.apply(&ln_buf, &mut hid2);
            let dst = &mut glu[t * d..(t + 1) * d];
            for c in 0..d {
                dst[c] = hid2[c] * sigmoid_f32(hid2[d + c]);
            }
        }
        let pad = self.kernel / 2;
        let mut dw = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let dst = &mut dw[t * d..(t + 1) * d];
            for c in 0..d {
                let mut acc = self.conv_dw_b[c];
                let w_row = &self.conv_dw_w[c * self.kernel..(c + 1) * self.kernel];
                for ki in 0..self.kernel {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < seq_len {
                        acc += w_row[ki] * glu[(ti as usize) * d + c];
                    }
                }
                dst[c] = acc;
            }
        }
        self.conv_gn.apply_seq_silu(&mut dw, seq_len, d);
        for t in 0..seq_len {
            self.conv_pw2.apply(&dw[t * d..(t + 1) * d], &mut tmp_d);
            let row = &mut x[t * d..(t + 1) * d];
            for c in 0..d {
                row[c] += tmp_d[c];
            }
        }

        // 4. FF2 (0.5 residual) + out_ln
        for t in 0..seq_len {
            let row = &mut x[t * d..(t + 1) * d];
            self.ff2_ln.apply_into(row, &mut ln_buf);
            self.ff2_1.apply(&ln_buf, &mut hid2);
            for v in hid2.iter_mut() {
                *v = silu_f32(*v);
            }
            self.ff2_2.apply(&hid2, &mut tmp_d);
            for c in 0..d {
                row[c] += 0.5 * tmp_d[c];
            }
            self.out_ln.apply_into(row, &mut ln_buf);
            row.copy_from_slice(&ln_buf);
        }
    }
}

#[derive(Clone)]
struct GruDir {
    hid: usize,
    w_ih: QLinear,
    w_hh: QLinear,
}

impl GruDir {
    fn parse(r: &mut BinReader) -> Result<Self, String> {
        let w_ih = QLinear::parse(r)?;
        let w_hh = QLinear::parse(r)?;
        let hid = w_hh.cols;
        Ok(Self { hid, w_ih, w_hh })
    }

    fn run_seq(&self, x: &[f32], in_dim: usize, seq_len: usize, reverse: bool, out: &mut [f32], out_stride: usize, out_off: usize) {
        let h = self.hid;
        let mut st = vec![0.0f32; h];
        let mut gi = vec![0.0f32; 3 * h];
        let mut gh = vec![0.0f32; 3 * h];
        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            self.w_ih.apply(&x[t * in_dim..(t + 1) * in_dim], &mut gi);
            self.w_hh.apply(&st, &mut gh);
            for i in 0..h {
                let r_g = sigmoid_f32(gi[i] + gh[i]);
                let z_g = sigmoid_f32(gi[h + i] + gh[h + i]);
                let n_g = tanh_f32(gi[2 * h + i] + r_g * gh[2 * h + i]);
                st[i] = (1.0 - z_g) * n_g + z_g * st[i];
            }
            out[t * out_stride + out_off..t * out_stride + out_off + h].copy_from_slice(&st);
        }
    }
}

#[derive(Clone)]
struct ConformerBackbone {
    d: usize,
    in_proj: QLinear,
    in_ln: LayerNorm,
    blocks: Vec<ConformerBlock>,
    gru_l0_f: GruDir,
    gru_l0_b: GruDir,
    gru_l1_f: GruDir,
    gru_l1_b: GruDir,
    post_ln: LayerNorm,
}

impl ConformerBackbone {
    fn parse(r: &mut BinReader, d: usize, n_blocks: usize, n_heads: usize, kernel: usize) -> Result<Self, String> {
        let in_proj = QLinear::parse(r)?;
        let in_ln = LayerNorm::parse(r, d)?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            blocks.push(ConformerBlock::parse(r, d, n_heads, kernel)?);
        }
        let gru_l0_f = GruDir::parse(r)?;
        let gru_l0_b = GruDir::parse(r)?;
        let gru_l1_f = GruDir::parse(r)?;
        let gru_l1_b = GruDir::parse(r)?;
        let post_ln = LayerNorm::parse(r, d)?;
        Ok(Self {
            d,
            in_proj,
            in_ln,
            blocks,
            gru_l0_f,
            gru_l0_b,
            gru_l1_f,
            gru_l1_b,
            post_ln,
        })
    }

    fn forward(&self, emb: &[f32], in_dim: usize, seq_len: usize) -> Vec<f32> {
        let d = self.d;
        let mut x = vec![0.0f32; seq_len * d];
        let mut tmp = vec![0.0f32; d];
        for t in 0..seq_len {
            self.in_proj.apply(&emb[t * in_dim..(t + 1) * in_dim], &mut tmp);
            self.in_ln.apply_into(&tmp, &mut x[t * d..(t + 1) * d]);
        }
        for blk in &self.blocks {
            blk.forward_inplace(&mut x, seq_len);
        }
        let half = d / 2;
        let mut g0 = vec![0.0f32; seq_len * d];
        self.gru_l0_f.run_seq(&x, d, seq_len, false, &mut g0, d, 0);
        self.gru_l0_b.run_seq(&x, d, seq_len, true, &mut g0, d, half);
        let mut g1 = vec![0.0f32; seq_len * d];
        self.gru_l1_f.run_seq(&g0, d, seq_len, false, &mut g1, d, 0);
        self.gru_l1_b.run_seq(&g0, d, seq_len, true, &mut g1, d, half);
        for t in 0..seq_len {
            for c in 0..d {
                tmp[c] = x[t * d + c] + g1[t * d + c];
            }
            self.post_ln.apply_into(&tmp, &mut x[t * d..(t + 1) * d]);
        }
        x
    }
}

#[derive(Clone)]
struct Mlp2 {
    l0: QLinear,
    l1: QLinear,
}

impl Mlp2 {
    fn parse(r: &mut BinReader) -> Result<Self, String> {
        let l0 = QLinear::parse(r)?;
        let l1 = QLinear::parse(r)?;
        Ok(Self { l0, l1 })
    }
    #[inline]
    fn apply(&self, x: &[f32], hid: &mut [f32], out: &mut [f32]) {
        self.l0.apply(x, hid);
        for v in hid.iter_mut().take(self.l0.rows) {
            *v = silu_f32(*v);
        }
        self.l1.apply(&hid[..self.l0.rows], out);
    }
}

// =========================================================================
// Pure-Rust Mandarin Neural Prosody (`CHCZ0001`)
// =========================================================================

const ZH_ONSET_VOCAB: &[&str] = &[
    "<none>", "ʔ", "p˭", "pʰ", "m", "f", "t˭", "tʰ", "n", "l",
    "k˭", "kʰ", "x", "tɕ˭", "tɕʰ", "ɕ", "tʂ˭", "tʂʰ", "ʂ", "ɻ",
    "ts˭", "tsʰ", "s", "j", "w", "ɥ", "<unk>",
];
const ZH_NUC_VOCAB: &[&str] = &[
    "<unk>", "a", "ɑ", "ɔ", "ɤ", "ə", "ɛ", "i", "u̠", "ʊ̠", "y", "ɿ", "ʅ", "ɝ",
    "aɪ", "eɪ", "aʊ̠", "əʊ̠", "ia", "iɛ", "iɑ", "iʊ̠", "u̠a", "u̠ɔ", "u̠ɑ", "u̠ə", "yɛ",
    "əɝ", "aɝ", "iaʊ̠", "iəʊ̠", "u̠aɪ", "u̠eɪ", "aʊ", "oʊ", "əʊ", "u", "ʊ", "ɪ", "e", "o",
];
const ZH_CODA_VOCAB: &[&str] = &["<none>", "n", "ŋ", "ɻ", "<unk>"];

fn zh_exp_len(ipa: &str) -> usize {
    match ipa {
        "u̠aɪ" | "u̠eɪ" | "iaʊ̠" | "iəʊ̠" | "iaʊ" | "iəʊ" | "uaɪ" | "ueɪ" => 3,
        "aɪ" | "aʊ" | "ɔɪ" | "eɪ" | "oʊ" | "ia" | "iɛ" | "iɑ" | "iʊ" | "ua" | "uo" | "uɑ"
        | "uə" | "yɛ" | "əɝ" | "aɝ" | "uɔ" | "u̠a" | "u̠ɔ" | "u̠ɑ" | "u̠ə" | "iʊ̠" | "aʊ̠"
        | "əʊ̠" | "əʊ" => 2,
        _ => 1,
    }
}

fn zh_lookup_idx(vocab: &[&str], key: &str, fallback: usize) -> usize {
    vocab.iter().position(|&v| v == key).unwrap_or(fallback)
}

fn zh_initial_map(ini: &str) -> Option<(&'static str, Option<bool>)> {
    Some(match ini {
        "b" => ("p", Some(false)), "p" => ("p", Some(true)), "m" => ("m", None), "f" => ("f", None),
        "d" => ("t", Some(false)), "t" => ("t", Some(true)), "n" => ("n", None), "l" => ("l", None),
        "g" => ("k", Some(false)), "k" => ("k", Some(true)), "h" => ("x", None),
        "j" => ("tɕ", Some(false)), "q" => ("tɕ", Some(true)), "x" => ("ɕ", None),
        "zh" => ("tʂ", Some(false)), "ch" => ("tʂ", Some(true)), "sh" => ("ʂ", None), "r" => ("ɻ", None),
        "z" => ("ts", Some(false)), "c" => ("ts", Some(true)), "s" => ("s", None),
        _ => return None,
    })
}

fn zh_final_map(fin: &str) -> Option<(Option<&'static str>, &'static str, Option<&'static str>)> {
    Some(match fin {
        "a" => (None, "a", None), "o" => (Some("w"), "ɔ", None), "e" => (None, "ɤ", None),
        "i" => (None, "i", None), "u" => (None, "u̠", None), "v" => (None, "y", None),
        "er" => (None, "ɝ", None), "ai" => (None, "aɪ", None), "ei" => (None, "eɪ", None),
        "ao" => (None, "aʊ̠", None), "ou" => (None, "əʊ̠", None), "an" => (None, "a", Some("n")),
        "en" => (None, "ə", Some("n")), "ang" => (None, "ɑ", Some("ŋ")),
        "eng" => (None, "ɤ", Some("ŋ")), "ong" => (None, "ʊ̠", Some("ŋ")),
        "ia" => (Some("j"), "a", None), "io" => (Some("j"), "ɔ", None),
        "ie" => (Some("j"), "ɛ", None), "iao" => (Some("j"), "aʊ̠", None),
        "iu" | "iou" => (Some("j"), "əʊ̠", None), "ian" => (Some("j"), "ɛ", Some("n")),
        "in" => (None, "i", Some("n")), "iang" => (Some("j"), "ɑ", Some("ŋ")),
        "ing" => (None, "i", Some("ŋ")), "iong" => (Some("j"), "ʊ̠", Some("ŋ")),
        "ua" => (Some("w"), "a", None), "uo" => (Some("w"), "ɔ", None),
        "uai" => (Some("w"), "aɪ", None), "ui" | "uei" => (Some("w"), "eɪ", None),
        "uan" => (Some("w"), "a", Some("n")), "un" | "uen" => (Some("w"), "ə", Some("n")),
        "uang" => (Some("w"), "ɑ", Some("ŋ")), "ueng" => (Some("w"), "ə", Some("ŋ")),
        "ve" | "ue" => (Some("ɥ"), "ɛ", None), "van" => (Some("ɥ"), "ɛ", Some("n")),
        "vn" => (None, "y", Some("n")), "n" | "ng" | "m" => (None, "ə", Some("n")),
        _ => return None,
    })
}

fn zh_rising_map(g: &str, nuc: &str) -> Option<&'static str> {
    Some(match (g, nuc) {
        ("j", "a") => "ia", ("j", "ɛ") => "iɛ", ("j", "ɑ") => "iɑ", ("j", "ʊ̠") => "iʊ̠",
        ("w", "a") => "u̠a", ("w", "ɔ") => "u̠ɔ", ("w", "ɑ") => "u̠ɑ", ("w", "ə") => "u̠ə",
        ("ɥ", "ɛ") => "yɛ", ("j", "aʊ̠") => "iaʊ̠", ("j", "əʊ̠") => "iəʊ̠",
        ("w", "aɪ") => "u̠aɪ", ("w", "eɪ") => "u̠eɪ",
        _ => return None,
    })
}

fn zh_unfold_y(ipa: &str) -> Option<(&'static str, &'static str)> {
    Some(match ipa {
        "ia" => ("j", "a"), "iɛ" => ("j", "ɛ"), "iɑ" => ("j", "ɑ"),
        "iaʊ̠" => ("j", "aʊ̠"), "iəʊ̠" => ("j", "əʊ̠"),
        _ => return None,
    })
}

fn zh_unfold_w(ipa: &str) -> Option<(&'static str, &'static str)> {
    Some(match ipa {
        "u̠a" => ("w", "a"), "u̠ɔ" => ("w", "ɔ"), "u̠ɑ" => ("w", "ɑ"),
        "u̠ə" => ("w", "ə"), "u̠aɪ" => ("w", "aɪ"), "u̠eɪ" => ("w", "eɪ"),
        _ => return None,
    })
}

fn zh_tone_of(py: &str) -> u8 {
    py.as_bytes()
        .last()
        .filter(|b| b.is_ascii_digit())
        .map_or(5, |b| b - b'0')
}

fn zh_set_tone(py: &mut String, t: u8) {
    if py.as_bytes().last().is_some_and(|b| b.is_ascii_digit()) {
        py.pop();
        py.push((b'0' + t) as char);
    }
}

fn zh_tone_st_curve(t: u8, is_final: bool, prev_t: u8, next_t: u8) -> [f64; 3] {
    match t {
        1 => [2.8, 3.0, 2.7],
        2 => [-1.2, -0.3, 3.0],
        3 => if is_final { [-2.0, -4.4, -1.2] } else { [-1.8, -4.2, -3.4] },
        4 => [3.8, 0.8, if next_t == 4 { -2.4 } else { -3.9 }],
        _ => match prev_t {
            1 => [-0.5, -1.5, -2.0],
            2 => [0.8, -0.5, -1.2],
            3 => [1.2, 1.4, 0.8],
            4 => [-2.5, -3.5, -3.8],
            _ => [-0.5, -1.0, -1.5],
        },
    }
}

#[derive(Clone)]
struct ZhOnsetSeg {
    ipa: String,
    aspirated: Option<bool>,
    vot: Option<f64>,
}

#[derive(Clone)]
struct ZhSyl {
    text: String,
    onset: Vec<ZhOnsetSeg>,
    nuc: String,
    coda: Option<String>,
    tone: u8,
    word_end: bool,
    phrase_end: bool,
}

fn zh_py_to_segs(py: &str, tone: u8) -> Option<(Vec<ZhOnsetSeg>, String, Option<String>)> {
    let body = py.trim_end_matches(|c: char| c.is_ascii_digit()).replace('ü', "v");
    if body.is_empty() {
        return None;
    }
    let mut ini = "";
    for cand in ["zh", "ch", "sh"] {
        if body.starts_with(cand) && body.len() > cand.len() {
            ini = cand;
            break;
        }
    }
    if ini.is_empty() && body.len() > 1 {
        let b0 = &body[..1];
        if zh_initial_map(b0).is_some() || b0 == "y" || b0 == "w" {
            ini = b0;
        }
    }
    let mut fin = body[ini.len()..].to_string();
    if ini == "y" {
        if matches!(fin.as_str(), "i" | "in" | "ing") {
            // keep
        } else if let Some(rest) = fin.strip_prefix('u') {
            fin = format!("v{rest}");
        } else if !fin.starts_with('i') {
            fin = format!("i{fin}");
        }
        ini = "";
    } else if ini == "w" {
        if fin == "u" {
            // keep
        } else if fin == "o" {
            fin = "uo".to_string();
        } else {
            fin = format!("u{fin}");
        }
        ini = "";
    } else if matches!(ini, "j" | "q" | "x") && fin.starts_with('u') {
        fin = format!("v{}", &fin[1..]);
    }

    let apical = matches!(ini, "z" | "c" | "s" | "zh" | "ch" | "sh" | "r") && fin == "i";
    let (mut glide, mut nuc, coda) = if apical {
        let n = if matches!(ini, "z" | "c" | "s") { "ɿ" } else { "ʅ" };
        (None, n, None)
    } else {
        zh_final_map(&fin)?
    };
    if fin == "er" {
        nuc = if tone == 4 { "aɝ" } else { "əɝ" };
    }
    if tone == 5 && nuc == "ɤ" {
        nuc = "ə";
    }
    if let Some(g) = glide {
        if let Some(merged) = zh_rising_map(g, nuc) {
            nuc = merged;
            glide = None;
        }
    }
    let mut onset = Vec::new();
    if let Some((ipa, asp)) = zh_initial_map(ini) {
        onset.push(ZhOnsetSeg {
            ipa: ipa.to_string(),
            aspirated: asp,
            vot: if asp == Some(true) { Some(0.072) } else { None },
        });
    }
    if let Some(g) = glide {
        onset.push(ZhOnsetSeg { ipa: g.to_string(), aspirated: None, vot: None });
    }
    Some((onset, nuc.to_string(), coda.map(str::to_string)))
}

fn zh_text_to_syllables(lex: &MandarinLexicon, text: &str) -> Vec<ZhSyl> {
    const DEGREE_WORDS: &[&str] = &[
        "很", "太", "真", "挺", "好", "多", "更", "最", "极", "蛮", "超", "够", "越",
        "那么", "这么", "多么", "非常", "特别", "比较", "有点", "这样", "那样",
    ];
    const REDUPL_VERBS: &str = "散看听试走想聊洗帮笑玩坐歇说写读跑游唱跳问等找查数摸闻尝算画";
    const ERHUA_AFTER: &str = "哪这那";
    const ER_SYLLABLE_AFTER: &str = "女婴孤幼男健宠胎孙侄托";
    const ER_PREFIX_FOLLOW: &str = "童女子歌科媳孙戏话";
    const PUNCT_BREAK: &str = "，。！？；：、,.!?;:—…\n";

    let chars: Vec<char> = text.chars().collect();
    let n_txt = chars.len();
    let mut syls: Vec<ZhSyl> = Vec::new();
    let mut i = 0usize;
    let longest = lex.longest_phrase().max(1);

    while i < n_txt {
        if is_han(chars[i]) {
            let mut j = i;
            while j < n_txt && is_han(chars[j]) {
                j += 1;
            }
            let run = &chars[i..j];
            let rlen = run.len();
            let mut pys: Vec<String> = Vec::with_capacity(rlen);
            let mut from_ph: Vec<bool> = Vec::with_capacity(rlen);
            let mut w_ends: Vec<bool> = Vec::with_capacity(rlen);
            let mut k = 0usize;
            while k < rlen {
                let mut took = false;
                for l in (2..=longest.min(rlen - k)).rev() {
                    let w: String = run[k..k + l].iter().collect();
                    if let Some(p) = lex.lookup_phrase(&w) {
                        pys.extend(p.iter().cloned());
                        from_ph.extend(std::iter::repeat_n(true, l));
                        w_ends.extend(std::iter::repeat_n(false, l - 1));
                        w_ends.push(true);
                        k += l;
                        took = true;
                        break;
                    }
                }
                if !took {
                    pys.push(lex.lookup_char(run[k]).unwrap_or("").to_string());
                    from_ph.push(false);
                    w_ends.push(true);
                    k += 1;
                }
            }
            for k in 1..rlen {
                if run[k] == '长' && !from_ph[k] {
                    let before: String = run[k.saturating_sub(2)..k].iter().collect();
                    if DEGREE_WORDS.iter().any(|dw| before.ends_with(dw)) {
                        pys[k] = "chang2".to_string();
                    }
                }
            }
            for k in 0..rlen {
                let nxt = if k + 1 < rlen { Some(zh_tone_of(&pys[k + 1])) } else { None };
                if run[k] == '不' && nxt == Some(4) {
                    zh_set_tone(&mut pys[k], 2);
                } else if run[k] == '一' && nxt == Some(4) {
                    zh_set_tone(&mut pys[k], 2);
                } else if run[k] == '一' && matches!(nxt, Some(1..=3)) {
                    zh_set_tone(&mut pys[k], 4);
                }
            }
            let mut k = 0usize;
            while k < rlen {
                let mut m = k;
                while m < rlen && !pys[m].is_empty() && zh_tone_of(&pys[m]) == 3 {
                    m += 1;
                }
                for ti in k..m.saturating_sub(1) {
                    zh_set_tone(&mut pys[ti], 2);
                }
                k = m.max(k + 1);
            }
            for k in 1..rlen {
                if run[k] == run[k - 1] && REDUPL_VERBS.contains(run[k]) && !pys[k].is_empty() {
                    zh_set_tone(&mut pys[k], 5);
                }
            }
            for k in 0..rlen {
                let ch = run[k];
                let py = &pys[k];
                if py.is_empty() {
                    continue;
                }
                let prev_ch = if k > 0 { Some(run[k - 1]) } else { None };
                let next_ch = if k + 1 < rlen { Some(run[k + 1]) } else { None };
                let erhua = ch == '儿'
                    && prev_ch.is_some()
                    && next_ch.is_none_or(|nc| !ER_PREFIX_FOLLOW.contains(nc))
                    && prev_ch.is_some_and(|pc| {
                        ERHUA_AFTER.contains(pc)
                            || (!ER_SYLLABLE_AFTER.contains(pc) && (py == "er5" || !from_ph[k]))
                    });
                if erhua {
                    if let Some(last) = syls.last_mut() {
                        last.coda = Some("ɻ".to_string());
                        last.text.push('儿');
                        if w_ends[k] {
                            last.word_end = true;
                        }
                    }
                    continue;
                }
                let t = zh_tone_of(py);
                if let Some((onset, nuc, coda)) = zh_py_to_segs(py, t) {
                    syls.push(ZhSyl {
                        text: ch.to_string(),
                        onset,
                        nuc,
                        coda,
                        tone: t,
                        word_end: w_ends[k],
                        phrase_end: false,
                    });
                }
            }
            i = j;
        } else {
            if PUNCT_BREAK.contains(chars[i]) {
                if let Some(last) = syls.last_mut() {
                    last.phrase_end = true;
                }
            }
            i += 1;
        }
    }
    if let Some(last) = syls.last_mut() {
        last.phrase_end = true;
    }
    syls
}

/// Phase-4 32D physical recalibration profile patch for Mandarin (mirrors `zh_server.py`).
pub fn zh_p4_profile_patch(female: bool) -> VoiceProfile {
    if female {
        VoiceProfile {
            oral_scale: Some(0.9676),
            pharynx_scale: Some(0.9692),
            larynx_offset: Some(-0.3408),
            epilarynx: Some(0.6613),
            oq_delta: Some(-0.1250),
            sheen_scale: Some(0.42),
            constriction_noise_scale: Some(0.86),
            brightness: Some(0.22),
            wall_mass_scale: Some(0.713),
            trachea_area_scale: Some(1.2929),
            sibilant_band_scale: Some(1.1854),
            oral_mucosa: Some(0.8101),
            pharynx_wall_r: Some(0.6452),
            lip_radiation: Some(1.5135),
            zipper_wedge_ms: Some(0.2428),
            return_fillet_ms: Some(0.0773),
            skew2: Some(0.5764),
            open_skew: Some(1.4451),
            tail_oq: Some(-0.1846),
            oq_dyn: Some(1.6677),
            thermal_loss_scale: Some(1.0415),
            nasal_coupling: Some(1.08),
            open_asp_low: Some(0.08),
            open_aspiration: Some(0.11),
            posterior_gap: Some(0.036),
            directivity_db: Some(0.3544),
            chest_tilt: Some(-0.099),
            lip_baffle: Some(0.3654),
            subglottal_couple: Some(0.274),
            mucosa_r: Some(0.8599),
            pharynx_area_scale: Some(0.7756),
            oral_area_taper: Some(0.1486),
            ..Default::default()
        }
    } else {
        VoiceProfile {
            oral_scale: Some(1.001),
            pharynx_scale: Some(1.0358),
            larynx_offset: Some(-0.1494),
            epilarynx: Some(0.8227),
            oq_delta: Some(-0.1307),
            sheen_scale: Some(0.5556),
            constriction_noise_scale: Some(0.84),
            brightness: Some(0.2515),
            wall_mass_scale: Some(1.017),
            trachea_area_scale: Some(1.3069),
            sibilant_band_scale: Some(1.0814),
            oral_mucosa: Some(0.4585),
            pharynx_wall_r: Some(0.6968),
            lip_radiation: Some(1.4468),
            zipper_wedge_ms: Some(0.3321),
            return_fillet_ms: Some(0.123),
            skew2: Some(0.6463),
            open_skew: Some(1.4549),
            tail_oq: Some(-0.0753),
            oq_dyn: Some(1.4625),
            thermal_loss_scale: Some(0.7718),
            nasal_coupling: Some(1.06),
            open_asp_low: Some(0.1625),
            open_aspiration: Some(0.1065),
            posterior_gap: Some(0.0248),
            directivity_db: Some(0.6839),
            chest_tilt: Some(-0.2219),
            lip_baffle: Some(0.6791),
            subglottal_couple: Some(0.6348),
            mucosa_r: Some(0.7161),
            pharynx_area_scale: Some(0.7758),
            oral_area_taper: Some(0.0351),
            ..Default::default()
        }
    }
}

/// Pure-Rust Mandarin neural prosody model (`CHCZ0001` legacy, `CHCZ0002` continuous,
/// `CHCZ0003` Hanzi-embedding + PLBERT-distilled word-structure continuous prosody).
#[derive(Clone)]
pub struct ZhProsodyModel {
    version: u8,
    e_onset: Embed,
    e_nuc: Embed,
    e_coda: Embed,
    e_tone: Embed,
    e_ptone: Embed,
    e_ntone: Embed,
    char_vocab: Vec<u32>,
    e_char: Option<Embed>,
    backbone: ConformerBackbone,
    head_f0: Mlp2,
    head_dur: Mlp2,
    head_pause: Mlp2,
    head_breath: Mlp2,
    head_art12: Mlp2,
    head_onset12: Mlp2,
    head_coda8: Mlp2,
    art12_max: [f32; 12],
    onset12_max: [f32; 12],
    coda8_max: [f32; 8],
}

/// Optional Mandarin runtime tuning overrides for controlled prosody/rhythm experiments.
/// Default (`1.0` multipliers) is 100% bit-identical to `plan_text`.
#[derive(Clone, Copy, Debug)]
pub struct ZhPlanTuning {
    pub nuc_mul: f64,
    pub coda_mul: f64,
}

impl Default for ZhPlanTuning {
    fn default() -> Self {
        Self { nuc_mul: 1.0, coda_mul: 1.0 }
    }
}

impl ZhProsodyModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = BinReader::new(bytes);
        let magic = r.read_bytes(8)?;
        let version = match magic {
            b"CHCZ0001" => 1u8,
            b"CHCZ0002" => 2u8,
            b"CHCZ0003" => 3u8,
            _ => return Err("invalid CHCZ0001/CHCZ0002/CHCZ0003 magic".to_string()),
        };
        let d_model = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let n_heads = r.u16()? as usize;
        let kernel = r.u16()? as usize;
        let e_onset = Embed::parse(&mut r)?;
        let e_nuc = Embed::parse(&mut r)?;
        let e_coda = Embed::parse(&mut r)?;
        let e_tone = Embed::parse(&mut r)?;
        let e_ptone = Embed::parse(&mut r)?;
        let e_ntone = Embed::parse(&mut r)?;
        let (char_vocab, e_char) = if version >= 3 {
            let n_cv = r.u16()? as usize;
            let mut cv = Vec::with_capacity(n_cv);
            for _ in 0..n_cv {
                cv.push(r.u32()?);
            }
            let ec = Embed::parse(&mut r)?;
            (cv, Some(ec))
        } else {
            (Vec::new(), None)
        };
        let backbone = ConformerBackbone::parse(&mut r, d_model, n_blocks, n_heads, kernel)?;
        let head_f0 = Mlp2::parse(&mut r)?;
        let head_dur = Mlp2::parse(&mut r)?;
        let head_pause = Mlp2::parse(&mut r)?;
        let head_breath = Mlp2::parse(&mut r)?;
        let head_art12 = Mlp2::parse(&mut r)?;
        let head_onset12 = Mlp2::parse(&mut r)?;
        let head_coda8 = Mlp2::parse(&mut r)?;
        let a12 = r.f32_vec(12)?;
        let o12 = r.f32_vec(12)?;
        let c8 = r.f32_vec(8)?;
        let mut art12_max = [0.0f32; 12];
        let mut onset12_max = [0.0f32; 12];
        let mut coda8_max = [0.0f32; 8];
        art12_max.copy_from_slice(&a12);
        onset12_max.copy_from_slice(&o12);
        coda8_max.copy_from_slice(&c8);
        Ok(Self {
            version,
            e_onset,
            e_nuc,
            e_coda,
            e_tone,
            e_ptone,
            e_ntone,
            char_vocab,
            e_char,
            backbone,
            head_f0,
            head_dur,
            head_pause,
            head_breath,
            head_art12,
            head_onset12,
            head_coda8,
            art12_max,
            onset12_max,
            coda8_max,
        })
    }

    /// Plan Mandarin text completely in pure Rust (`rephrase + base plan + override`).
    pub fn plan_text(
        &self,
        lex: &MandarinLexicon,
        text: &str,
        options: &PlanOptions,
        include_profile_patch: bool,
    ) -> Option<CjkPlannedSpeech> {
        self.plan_text_tuned(lex, text, options, include_profile_patch, &ZhPlanTuning::default())
    }

    /// Plan Mandarin text with optional runtime nucleus/coda duration multipliers.
    pub fn plan_text_tuned(
        &self,
        lex: &MandarinLexicon,
        text: &str,
        options: &PlanOptions,
        include_profile_patch: bool,
        tuning: &ZhPlanTuning,
    ) -> Option<CjkPlannedSpeech> {
        let syls = zh_text_to_syllables(lex, text);
        if syls.is_empty() {
            return None;
        }
        let l_len = syls.len();
        let is_v2 = self.version >= 2;
        let female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
        let is_q = text.contains('?') || text.contains('？') || text.contains('吗');
        let default_f0 = if is_v2 {
            if female { 206.0 } else { 106.0 }
        } else if female {
            168.0
        } else {
            84.5
        };
        let f0_req = options.f0.unwrap_or(default_f0);
        let f0_base = if f0_req > 40.0 {
            f0_req
        } else {
            default_f0
        };

        // Phrase spans for encoding
        let mut ph_starts = vec![0usize];
        let mut ph_id = vec![0usize; l_len];
        let mut p_cur = 0usize;
        for (i, s) in syls.iter().enumerate() {
            ph_id[i] = p_cur;
            if s.phrase_end {
                p_cur += 1;
                if i + 1 < l_len {
                    ph_starts.push(i + 1);
                }
            }
        }
        let mut ph_spans = Vec::with_capacity(ph_starts.len());
        for (k, &st) in ph_starts.iter().enumerate() {
            let en = if k + 1 < ph_starts.len() { ph_starts[k + 1] } else { l_len };
            ph_spans.push((st, en));
        }

        let is_v3 = self.version >= 3;
        let is_excl = text.contains('！') || text.contains('!');
        const ZH_FUNC_CHARS: &str = "的得地了着过吗呢吧啊呀啦嘛和与跟在把被就也都还很真不没这那我你他她们";
        // Precompute word spans for `CHCZ0003` (`word_len`, `pos_in_word`)
        let mut w_len_arr = vec![1usize; l_len];
        let mut w_pos_arr = vec![0usize; l_len];
        {
            let mut ws = 0usize;
            for i in 0..l_len {
                if syls[i].word_end || i + 1 == l_len {
                    let wl = i - ws + 1;
                    for j in ws..=i {
                        w_len_arr[j] = wl;
                        w_pos_arr[j] = j - ws;
                    }
                    ws = i + 1;
                }
            }
        }
        let in_dim = self.e_onset.dim
            + self.e_nuc.dim
            + self.e_coda.dim
            + self.e_tone.dim
            + self.e_ptone.dim
            + self.e_ntone.dim
            + self.e_char.as_ref().map_or(0, |e| e.dim)
            + if is_v3 { 22 } else { 16 };
        let mut emb = Vec::with_capacity(l_len * in_dim);
        for i in 0..l_len {
            let s = &syls[i];
            let ok = if let Some(o0) = s.onset.first() {
                match o0.aspirated {
                    Some(true) => format!("{}ʰ", o0.ipa),
                    Some(false) => format!("{}˭", o0.ipa),
                    None => o0.ipa.clone(),
                }
            } else {
                "<none>".to_string()
            };
            let ck = s.coda.as_deref().unwrap_or("<none>");
            let t = s.tone.min(5) as usize;
            let pt = if i > 0 { syls[i - 1].tone.min(5) as usize } else { 0 };
            let nt = if i + 1 < l_len { syls[i + 1].tone.min(5) as usize } else { 0 };

            emb.extend_from_slice(self.e_onset.row(zh_lookup_idx(ZH_ONSET_VOCAB, &ok, ZH_ONSET_VOCAB.len() - 1)));
            emb.extend_from_slice(self.e_nuc.row(zh_lookup_idx(ZH_NUC_VOCAB, &s.nuc, 0)));
            emb.extend_from_slice(self.e_coda.row(zh_lookup_idx(ZH_CODA_VOCAB, ck, ZH_CODA_VOCAB.len() - 1)));
            emb.extend_from_slice(self.e_tone.row(t));
            emb.extend_from_slice(self.e_ptone.row(pt));
            emb.extend_from_slice(self.e_ntone.row(nt));
            if let Some(ref ec) = self.e_char {
                let cp = s.text.chars().next().map_or(0u32, |c| c as u32);
                let cid = if self.char_vocab.len() > 1 {
                    self.char_vocab[1..].binary_search(&cp).map(|k| k + 1).unwrap_or(0)
                } else {
                    0
                };
                emb.extend_from_slice(ec.row(cid));
            }

            let (st, en) = ph_spans[ph_id[i]];
            let plen = (en - st).max(1) as f32;
            let pos_p = (i - st) as f32;
            let rem_p = ((en - 1) - i) as f32;
            let el = zh_exp_len(&s.nuc);
            let cont: [f32; 16] = [
                if female { 1.0 } else { 0.0 },
                if s.word_end { 1.0 } else { 0.0 },
                if i == en - 1 { 1.0 } else { 0.0 },
                if is_q { 1.0 } else { 0.0 },
                if el == 2 { 1.0 } else { 0.0 },
                if el == 3 { 1.0 } else { 0.0 },
                if s.coda.is_some() { 1.0 } else { 0.0 },
                if t == 5 { 1.0 } else { 0.0 },
                (i as f32) / ((l_len as f32 - 1.0).max(1.0)),
                pos_p / (plen - 1.0).max(1.0),
                (pos_p / 12.0).min(1.0),
                (rem_p / 12.0).min(1.0),
                (plen / 20.0).min(1.0),
                ((l_len as f32) / 30.0).min(1.0),
                if i > 0 && syls[i - 1].word_end { 1.0 } else { 0.0 },
                if i + 1 < l_len && i + 1 == en - 1 { 1.0 } else { 0.0 },
            ];
            emb.extend_from_slice(&cont);
            if is_v3 {
                let wl = w_len_arr[i] as f32;
                let wp = w_pos_arr[i] as f32;
                let c0 = s.text.chars().next().unwrap_or(' ');
                let extra: [f32; 6] = [
                    (wl / 4.0).min(1.0),
                    if wl > 1.0 { wp / (wl - 1.0) } else { 0.0 },
                    if s.phrase_end && i + 1 < l_len { 1.0 } else { 0.0 },
                    if i + 1 == l_len { 1.0 } else { 0.0 },
                    if is_excl { 1.0 } else { 0.0 },
                    if ZH_FUNC_CHARS.contains(c0) { 1.0 } else { 0.0 },
                ];
                emb.extend_from_slice(&extra);
            }
        }

        let d = self.backbone.d;
        let h = self.backbone.forward(&emb, in_dim, l_len);
        let mut hid = vec![0.0f32; d];
        let mut f0_p = vec![[0.0f32; 5]; l_len];
        let mut dur_p = vec![[0.0f32; 3]; l_len];
        let mut p_probs = vec![[0.0f32; 3]; l_len];
        let mut p_dur = vec![0.0f32; l_len];
        let mut br_p = vec![[0.0f32; 2]; l_len];
        let mut art12_p = vec![[[0.0f32; 12]; 3]; l_len];
        let mut on12_p = vec![[0.0f32; 12]; l_len];
        let mut co8_p = vec![[0.0f32; 8]; l_len];

        let mut o5 = [0.0f32; 5];
        let mut o4 = [0.0f32; 4];
        let mut o3 = [0.0f32; 3];
        let mut o2 = [0.0f32; 2];
        let mut o36 = [0.0f32; 36];
        let mut o12 = [0.0f32; 12];
        let mut o8 = [0.0f32; 8];

        for i in 0..l_len {
            let hi = &h[i * d..(i + 1) * d];
            if is_v2 {
                self.head_f0.apply(hi, &mut hid, &mut o5);
                f0_p[i] = o5;
                self.head_dur.apply(hi, &mut hid, &mut o3);
                dur_p[i] = o3;
            } else {
                self.head_f0.apply(hi, &mut hid, &mut o4);
                f0_p[i] = [o4[0], o4[1], o4[2], o4[3], 0.0];
                self.head_dur.apply(hi, &mut hid, &mut o3);
                for k in 0..3 {
                    dur_p[i][k] = 0.60 * tanh_f32(o3[k]);
                }
            }
            self.head_pause.apply(hi, &mut hid, &mut o4);
            let mx = o4[0].max(o4[1]).max(o4[2]);
            let e0 = exp((o4[0] - mx) as f64) as f32;
            let e1 = exp((o4[1] - mx) as f64) as f32;
            let e2 = exp((o4[2] - mx) as f64) as f32;
            let es = (e0 + e1 + e2).max(1e-12);
            p_probs[i] = [e0 / es, e1 / es, e2 / es];
            p_dur[i] = (if is_v2 { 0.42 } else { 0.40 }) * sigmoid_f32(o4[3]);

            self.head_breath.apply(hi, &mut hid, &mut o2);
            br_p[i] = o2;

            self.head_art12.apply(hi, &mut hid, &mut o36);
            for pt in 0..3 {
                for c in 0..12 {
                    art12_p[i][pt][c] = tanh_f32(o36[pt * 12 + c]) * self.art12_max[c];
                }
            }
            self.head_onset12.apply(hi, &mut hid, &mut o12);
            for c in 0..12 {
                on12_p[i][c] = tanh_f32(o12[c]) * self.onset12_max[c];
            }
            self.head_coda8.apply(hi, &mut hid, &mut o8);
            for c in 0..8 {
                co8_p[i][c] = tanh_f32(o8[c]) * self.coda8_max[c];
            }
        }

        // Breaks & phrasing
        const SUFFIX_NO_SPLIT_BEFORE: &str = "站里上下中内外前后时的地得了着过们子儿吧吗呢啊呀馆店院园校场房楼门路街面";
        let p_lo = if is_v2 { 0.14f64 } else { 0.08f64 };
        let p_hi = if is_v2 { 0.28f64 } else { 0.13f64 };
        let min_cut = if is_v2 { 13usize } else { 10usize };
        let mut breaks: Vec<Option<f64>> = vec![None; l_len];
        for (i, s) in syls.iter().enumerate() {
            if s.phrase_end {
                breaks[i] = Some(if is_v2 {
                    (p_dur[i] as f64).clamp(p_lo, p_hi)
                } else {
                    (p_lo + 0.12 * (p_dur[i] as f64)).clamp(p_lo, p_hi)
                });
            }
        }
        let mut start = 0usize;
        while start < l_len {
            let mut end = start;
            while end < l_len && breaks[end].is_none() {
                end += 1;
            }
            let span_end = end.min(l_len - 1);
            let span_len = span_end - start + 1;
            if span_len >= min_cut {
                let mut best_i = None;
                let mut best_sc = 0.0f64;
                let pb_thr = if is_v2 { 0.68 } else { 0.45 };
                for i in (start + 3)..span_end.saturating_sub(2) {
                    if is_v2 {
                        // Never split inside a lexical word or right before a 1-char head/suffix (e.g. 火车|站)!
                        if !syls[i].word_end {
                            continue;
                        }
                        if i + 1 < l_len
                            && syls[i + 1].word_end
                            && SUFFIX_NO_SPLIT_BEFORE.contains(syls[i + 1].text.as_str())
                        {
                            continue;
                        }
                    }
                    let mut pb = (p_probs[i][2] + 0.45 * p_probs[i][1]) as f64;
                    if syls[i].word_end {
                        pb *= 1.35;
                    }
                    let frac = (i - start + 1) as f64 / (span_len as f64);
                    let sc = pb * (1.0 - 0.35 * (frac - 0.5).abs());
                    if sc > best_sc && pb >= pb_thr {
                        best_sc = sc;
                        best_i = Some(i);
                    }
                }
                if let Some(bi) = best_i {
                    breaks[bi] = Some(if is_v2 {
                        (0.030 + 0.08 * (p_dur[bi] as f64)).clamp(0.030, 0.055)
                    } else {
                        (0.03 + 0.14 * (p_dur[bi] as f64)).clamp(0.03, 0.07)
                    });
                }
            }
            start = span_end + 1;
        }

        let a_macro = if female { 0.36 } else { 0.28 };
        let a_local = 0.24f64;
        let a_dur_f = 0.24f64;
        let a_dur_i = 0.26f64;
        let tone_sc = 0.90f64;
        let br_hi = 1.18f64;
        let br_lo = 0.86f64;
        let nuc_sc = if female { 1.42 } else { 1.40 };

        let mean_d1: f64 = dur_p.iter().map(|d| d[1] as f64).sum::<f64>() / (l_len as f64);
        let mean_d0: f64 = dur_p.iter().map(|d| d[0] as f64).sum::<f64>() / (l_len as f64);
        let mean_m0: f64 = f0_p.iter().map(|f| f[0] as f64).sum::<f64>() / (l_len as f64);

        let mut ph_ranges = Vec::new();
        let mut ps0 = 0usize;
        for i in 0..l_len {
            if breaks[i].is_some() || i == l_len - 1 {
                ph_ranges.push((ps0, i + 1, breaks[i].unwrap_or(0.14)));
                ps0 = i + 1;
            }
        }

        enum ZhMeta {
            Onset(Option<[f32; 12]>),
            Nuc { st: [f64; 5], art12: [[f32; 12]; 3], breath: f64, ph_idx: usize },
            Coda([f32; 8]),
        }

        let mut phrases: Vec<Phrase> = Vec::with_capacity(ph_ranges.len());
        let mut syl_meta: Vec<ZhMeta> = Vec::new();
        // Per-segment `(syl_idx, role [+1 onset, 0 nuc, -1 coda], is_last_in_phrase, mid_f0_st)` for Mandarin v2 cavity_spans!
        let mut cav_seg_info: Vec<(usize, i8, bool, f64)> = Vec::new();
        const MODAL_PARTICLES: &str = "吧吗呢啊呀啦嘛哟哦罢";
        const Q_MODAL_PARTICLES: &str = "吗呢吧啊";

        for (pi_idx, &(st, en, pause_s)) in ph_ranges.iter().enumerate() {
            let n_g = en - st;
            let ph_is_q = is_q && pi_idx == ph_ranges.len() - 1;
            let mut segs: Vec<Segment> = Vec::new();
            let mut words: Vec<String> = Vec::new();
            for (k, i) in (st..en).enumerate() {
                let s = &syls[i];
                let t = s.tone;
                let prev_t = if k > 0 { syls[i - 1].tone } else { 0 };
                let next_t = if k + 1 < n_g { syls[i + 1].tone } else { 0 };
                let last = k + 1 == n_g;
                let lengthen = s.word_end && !last;
                let pred_syl_v2 = if is_v2 {
                    let base_s = exp((dur_p[i][0] as f64).clamp(-2.8, -0.75)) * 1.12;
                    let t5_sc = if t == 5 { 0.90 } else { 1.0 };
                    (base_s * t5_sc).clamp(0.092, 0.36)
                } else {
                    0.20
                };
                let on_mul = if is_v2 {
                    let t5_on = if t == 5 { 0.78 } else { 1.0 };
                    exp((0.20 * (0.60 * tanh_f32(dur_p[i][1]) as f64)).clamp(-0.18, 0.18)) * t5_on
                } else {
                    exp((a_dur_i * (dur_p[i][0] as f64 - mean_d0)).clamp(-0.22, 0.24))
                };
                let mut on_total = 0.0f64;
                let rounded_nuc = s.nuc.starts_with('u') || s.nuc.starts_with('ɔ') || s.nuc.starts_with('ʊ');
                let on_start_idx = segs.len();

                for o in &s.onset {
                    let (ipa, d0) = if o.ipa == "x" {
                        ("h", if is_v2 { 0.066 } else { 0.068 })
                    } else {
                        let d = match (o.ipa.as_str(), o.aspirated) {
                            ("p", Some(false)) if is_v2 && rounded_nuc => 0.056,
                            ("p" | "t" | "k", Some(false)) => if is_v2 { 0.054 } else { 0.050 },
                            ("p" | "t" | "k", Some(true)) => if is_v2 { 0.072 } else { 0.062 },
                            ("tɕ" | "tʂ" | "ts", Some(false)) => if is_v2 { 0.072 } else { 0.088 },
                            ("tɕ" | "tʂ" | "ts", Some(true)) => if is_v2 { 0.088 } else { 0.088 },
                            ("f", _) => if is_v2 { 0.090 } else { 0.104 },
                            ("ʂ" | "ɕ" | "s", _) => if is_v2 { 0.076 } else { 0.078 },
                            ("m" | "n", _) => if is_v2 { 0.064 } else { 0.092 },
                            ("ɻ", _) => if is_v2 { 0.060 } else { 0.072 },
                            ("l", _) => if is_v2 { 0.048 } else { 0.052 },
                            _ => if is_v2 { 0.054 } else { 0.060 },
                        };
                        (o.ipa.as_str(), d)
                    };
                    let mut seg = Segment::new(ipa);
                    if matches!(ipa, "tɕ" | "tʂ" | "ts") && o.aspirated == Some(false) {
                        // Omit aspirated so planner uses crisp affricate_folds
                    } else if let Some(asp) = o.aspirated {
                        seg.aspirated = Some(asp);
                    }
                    if o.vot.is_some() {
                        seg.vot = Some(if matches!(ipa, "tɕ" | "tʂ" | "ts") {
                            if is_v2 { 0.044 } else { 0.046 }
                        } else if is_v2 {
                            0.042
                        } else {
                            0.072
                        });
                    }
                    let od = (d0 * on_mul).clamp(0.030, if is_v2 { 0.115 } else { 0.135 });
                    on_total += od;
                    seg.dur = Some(od);
                    segs.push(seg);
                    syl_meta.push(ZhMeta::Onset(Some(on12_p[i])));
                    cav_seg_info.push((i, 1, last, 0.0));
                }

                let mut rem_ipa = s.nuc.as_str();
                let mut glide_sub = 0.0f64;
                if s.onset.is_empty() {
                    if let Some((g_ipa, r_ipa)) = zh_unfold_y(rem_ipa) {
                        let mut gs = Segment::new(g_ipa);
                        let gd = if is_v2 { 0.028 } else { 0.042 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                        rem_ipa = r_ipa;
                        glide_sub = 0.030;
                    } else if let Some((g_ipa, r_ipa)) = zh_unfold_w(rem_ipa) {
                        let mut gs = Segment::new(g_ipa);
                        let gd = if is_v2 { 0.030 } else { 0.046 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                        rem_ipa = r_ipa;
                        glide_sub = 0.032;
                    } else if rem_ipa == "i" && k > 0 {
                        let mut gs = Segment::new("j");
                        let gd = if is_v2 { 0.024 } else { 0.036 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                        glide_sub = 0.018;
                    } else if rem_ipa == "u̠" && k > 0 {
                        let mut gs = Segment::new("w");
                        let gd = if is_v2 { 0.026 } else { 0.042 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                        glide_sub = 0.020;
                    } else if matches!(rem_ipa, "y" | "yɛ") && k > 0 {
                        let mut gs = Segment::new("ɥ");
                        let gd = if is_v2 { 0.022 } else { 0.032 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                        glide_sub = 0.016;
                    } else if matches!(rem_ipa, "əɝ" | "aɝ" | "ɤ" | "a" | "ɑ" | "aɪ" | "aʊ̠" | "əʊ̠" | "ə")
                        && (!is_v2 || k == 0 || syls[i - 1].word_end || syls[i - 1].coda.is_some())
                    {
                        let mut gs = Segment::new("ʔ");
                        let gd = if is_v2 { 0.022 } else { 0.014 };
                        gs.dur = Some(gd);
                        on_total += gd;
                        segs.push(gs);
                        syl_meta.push(ZhMeta::Onset(None));
                        cav_seg_info.push((i, 1, last, 0.0));
                    }
                }

                let is_diph = zh_exp_len(rem_ipa) > 1;
                let is_final_modal = last && t == 5 && MODAL_PARTICLES.contains(s.text.as_str());
                let coda_mul = tuning.coda_mul.clamp(0.45, 1.50);
                let mut coda_d_opt = s.coda.as_ref().map(|c_ipa| {
                    if is_v2 {
                        let t5_cd = if t == 5 { 0.78 } else { 1.0 };
                        let base_c = if c_ipa == "n" {
                            if last && ph_is_q { 0.048 } else { 0.056 }
                        } else {
                            0.072
                        };
                        let cm = exp((0.20 * (0.60 * tanh_f32(dur_p[i][2]) as f64)).clamp(-0.18, 0.20));
                        (base_c * cm * t5_cd * coda_mul).clamp(0.040, 0.098)
                    } else {
                        (if c_ipa == "n" { 0.062 } else { 0.072 }) * coda_mul
                    }
                });
                let nuc_mul = tuning.nuc_mul.clamp(0.45, 1.50);
                let nuc_d = if is_v2 {
                    // Balanced syllable duration budgeting (~230 ms/字 matching Kokoro while preserving full crisp articulation!)
                    let n_min = (if t == 5 { 0.046 } else if is_diph { 0.104 } else { 0.078 }) * nuc_mul.min(1.0);
                    let cd_raw = coda_d_opt.unwrap_or(0.0);
                    let cons_budget = (pred_syl_v2 - n_min).max(0.040);
                    if on_total + cd_raw > cons_budget && (on_total + cd_raw) > 1e-4 {
                        let sc = (cons_budget / (on_total + cd_raw)).clamp(0.72, 1.0);
                        on_total = 0.0;
                        for os in &mut segs[on_start_idx..] {
                            if let Some(d) = os.dur {
                                let nd = (d * sc).max(0.028);
                                os.dur = Some(nd);
                                on_total += nd;
                            }
                        }
                        if let Some(ref mut cd) = coda_d_opt {
                            *cd = (*cd * sc).max(0.038);
                        }
                    }
                    let cd = coda_d_opt.unwrap_or(0.0);
                    let raw_nuc = pred_syl_v2 - 0.72 * on_total - 0.75 * cd;
                    let n_max = if t == 5 {
                        0.128
                    } else if is_diph {
                        0.242
                    } else if t == 4 && !last {
                        0.155
                    } else {
                        0.195
                    };
                    (raw_nuc * nuc_mul).clamp(n_min, n_max)
                } else {
                    let base_d = if t == 5 {
                        (if is_diph { 0.104 } else { 0.080 }) * nuc_sc - glide_sub
                    } else {
                        (if is_diph { 0.154 } else { 0.138 }) * nuc_sc - glide_sub
                    };
                    let mut stretch = if lengthen { 1.09 } else if last { 1.16 } else { 1.0 };
                    let rhy_mul = exp((a_dur_f * (dur_p[i][1] as f64 - mean_d1)).clamp(-0.22, 0.26));
                    if is_final_modal {
                        stretch *= 0.86;
                    }
                    let nuc_min = (if t == 5 { 0.056 } else { 0.090 }) * nuc_mul.min(1.0);
                    (base_d * stretch * rhy_mul * nuc_mul).clamp(nuc_min, 0.30)
                };
                let mut nseg = Segment::new(rem_ipa);
                nseg.dur = Some(nuc_d);
                nseg.stress = Some(if t == 5 { 0 } else { 1 });
                segs.push(nseg);

                let is_q_modal = ph_is_q && last && t == 5 && Q_MODAL_PARTICLES.contains(s.text.as_str());
                let pos_frac = if n_g > 1 { (k as f64) / ((n_g - 1) as f64) } else { 0.0 };
                let st_pts: [f64; 5] = if is_v2 {
                    // Direct continuous 5-pt semitone F0 learned from real human BZNSYP+AISHELL-3+ESD!
                    let raw_lex = zh_tone_st_curve(t, last, prev_t, next_t);
                    let lex5 = [
                        raw_lex[0],
                        0.5 * (raw_lex[0] + raw_lex[1]),
                        raw_lex[1],
                        0.5 * (raw_lex[1] + raw_lex[2]),
                        raw_lex[2],
                    ];
                    let decl_st = 0.78 - 2.05 * pos_frac;
                    let nn_mean: f64 = (0..5).map(|r| f0_p[i][r] as f64).sum::<f64>() * 0.2;
                    let mut out5 = [0.0f64; 5];
                    for r in 0..5 {
                        if is_v3 {
                            // CHCZ0003 PLBERT-distilled Hanzi continuous 5-pt F0 with gentle intra-syllable
                            // tone-slope reinforcement (1.14x) + 16% canonical lexical tone anchor so Tone 2/4
                            // stay crisp through smooth-F0 cavity rendering.
                            let nn_raw = f0_p[i][r] as f64;
                            let nn = nn_mean + 1.14 * (nn_raw - nn_mean);
                            let lx = lex5[r] * 1.00 + decl_st;
                            out5[r] = (0.84 * nn + 0.16 * lx).clamp(-8.5, 9.5);
                        } else {
                            // CHCZ0002 continuous neural 5-pt F0 (86%) + light lexical tone anchor (14%)
                            let nn = (f0_p[i][r] as f64) * if female { 1.08 } else { 0.96 };
                            let lx = lex5[r] * 1.00 + decl_st;
                            out5[r] = (0.86 * nn + 0.14 * lx).clamp(-7.8, 9.2);
                        }
                    }
                    if is_q_modal {
                        out5[2] = out5[2].max(0.8);
                        out5[3] = out5[3].max(2.0);
                        out5[4] = out5[4].max(3.6);
                    } else if ph_is_q && last {
                        out5[3] += 0.8;
                        out5[4] += 2.2;
                    }
                    out5
                } else {
                    let mut st3 = if is_q_modal {
                        [0.2, 1.5, 3.6]
                    } else {
                        let raw = zh_tone_st_curve(t, last, prev_t, next_t);
                        let mut scaled = [raw[0] * tone_sc, raw[1] * tone_sc, raw[2] * tone_sc];
                        if ph_is_q && last {
                            scaled[1] += 1.0;
                            scaled[2] += 3.0;
                        }
                        scaled
                    };
                    let decl_st = 0.85 - 2.2 * pos_frac;
                    let m_off = (a_macro * (f0_p[i][0] as f64 - mean_m0)).clamp(-2.2, 2.6);
                    for r in 0..3 {
                        let loc = (a_local * (f0_p[i][1 + r] as f64)).clamp(-1.2, 1.2);
                        st3[r] = (st3[r] + decl_st + m_off + loc).clamp(-4.6, 7.5);
                    }
                    [st3[0], 0.5 * (st3[0] + st3[1]), st3[1], 0.5 * (st3[1] + st3[2]), st3[2]]
                };

                let br_arch = br_hi - (br_hi - br_lo) * pos_frac;
                let br_val = if is_v2 {
                    let e_norm = (br_p[i][0] as f64).clamp(-2.0, 1.5);
                    let mut br_t = 1.00 + 0.18 * e_norm + 0.25 * (br_arch - 1.02);
                    if is_final_modal {
                        br_t *= 0.68;
                    } else if t == 5 {
                        br_t *= 0.72;
                    }
                    br_t.clamp(0.55, 1.32)
                } else {
                    let mut br_t = 1.04 + 0.22 * (br_p[i][0] as f64) + 0.35 * (br_arch - 1.02);
                    if is_final_modal {
                        br_t *= 0.78;
                    } else if t == 5 {
                        br_t *= 0.86;
                    }
                    br_t.clamp(0.62, 1.38)
                };
                // Protect cardinal high vowels /i y u̠/ from art12 centralization (fixes 底/递→的, 书/湖→忽/后!)
                let mut a12_cur = art12_p[i];
                if is_v2 && matches!(rem_ipa, "i" | "y" | "u̠" | "ʅ" | "ɿ") {
                    for pt in 0..3 {
                        for c in 0..12 {
                            a12_cur[pt][c] *= 0.35;
                        }
                    }
                }
                syl_meta.push(ZhMeta::Nuc { st: st_pts, art12: a12_cur, breath: br_val, ph_idx: pi_idx });
                cav_seg_info.push((i, 0, last, st_pts[2]));

                if let (Some(c_ipa), Some(cd)) = (&s.coda, coda_d_opt) {
                    let mut cseg = Segment::new(c_ipa);
                    cseg.dur = Some(cd);
                    segs.push(cseg);
                    syl_meta.push(ZhMeta::Coda(co8_p[i]));
                    cav_seg_info.push((i, -1, last, st_pts[4]));
                }
                if !is_v2 || s.word_end {
                    if let Some(last_s) = segs.last_mut() {
                        last_s.word_end = Some(true);
                    }
                }
                words.push(s.text.clone());
            }
            phrases.push(Phrase {
                segments: segs,
                intonation: if ph_is_q { Intonation::Question } else { Intonation::Statement },
                pause: pause_s,
                words,
            });
        }

        // Base plan + ExternalProsodyOverride
        let mut zh_opts = options.clone();
        zh_opts.english_speech = false;
        zh_opts.f0 = Some(f0_base);
        let p_in: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput {
                segments: p.segments.clone(),
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect();
        let mut plan = plan_phrases(&p_in, &zh_opts);

        let flat_segs: Vec<&Segment> = phrases.iter().flat_map(|p| p.segments.iter()).collect();
        let mut spans: Vec<(f64, f64)> = Vec::with_capacity(flat_segs.len());
        let mut seg_p_indices: Vec<Vec<usize>> = Vec::with_capacity(flat_segs.len());
        let mut pi = 0usize;
        for seg in &flat_segs {
            let el = zh_exp_len(&seg.ipa);
            if pi < plan.segments.len() {
                let t_s = plan.segments[pi].t0;
                let last_pi = (plan.segments.len() - 1).min(pi + el - 1);
                let t_e = plan.segments[last_pi].t1;
                spans.push((t_s, t_e));
                seg_p_indices.push((pi..plan.segments.len().min(pi + el)).collect());
                pi += el;
            } else {
                spans.push((0.0, 0.0));
                seg_p_indices.push(Vec::new());
            }
        }

        let mut raw_knots: Vec<(f64, f64, usize)> = Vec::new();
        let mut ssplines: Vec<ExternalSegSpline> = Vec::new();
        let mut bspans: Vec<[f64; 3]> = Vec::new();

        for (idx, meta) in syl_meta.iter().enumerate() {
            match meta {
                ZhMeta::Onset(Some(on12)) => {
                    let p_idxs = &seg_p_indices[idx];
                    if !p_idxs.is_empty() && on12.iter().map(|x| x.abs()).fold(0.0f32, f32::max) > 0.04 {
                        let mut d8 = [0.0f64; 8];
                        let mut d4 = [0.0f64; 4];
                        for j in 0..8 {
                            if on12[j].abs() > 0.03 {
                                d8[j] = on12[j] as f64;
                            }
                        }
                        for j in 0..4 {
                            if on12[8 + j].abs() > 0.03 {
                                d4[j] = on12[8 + j] as f64;
                            }
                        }
                        ssplines.push(ExternalSegSpline {
                            seg_idx: p_idxs[0],
                            d_on: d8,
                            d_mid: d8,
                            d_off: d8,
                            d_on_ext: Some(d4),
                            d_mid_ext: Some(d4),
                            d_off_ext: Some(d4),
                            allow_consonant: true,
                        });
                    }
                }
                ZhMeta::Onset(None) => {}
                ZhMeta::Coda(c8) => {
                    let p_idxs = &seg_p_indices[idx];
                    if !p_idxs.is_empty() && c8.iter().map(|x| x.abs()).fold(0.0f32, f32::max) > 0.04 {
                        let mut d8 = [0.0f64; 8];
                        for j in 0..8 {
                            if c8[j].abs() > 0.03 {
                                d8[j] = c8[j] as f64;
                            }
                        }
                        ssplines.push(ExternalSegSpline {
                            seg_idx: p_idxs[0],
                            d_on: d8,
                            d_mid: d8,
                            d_off: d8,
                            d_on_ext: None,
                            d_mid_ext: None,
                            d_off_ext: None,
                            allow_consonant: true,
                        });
                    }
                }
                ZhMeta::Nuc { st, art12, breath, ph_idx } => {
                    let (t0_s, mut t1_s) = spans[idx];
                    if idx + 1 < syl_meta.len() && matches!(syl_meta[idx + 1], ZhMeta::Coda(_)) {
                        t1_s += 0.55 * (spans[idx + 1].1 - t1_s).max(0.0);
                    }
                    let dur = t1_s - t0_s;
                    if dur > 0.008 {
                        let [s0, s1, s2, s3, s4] = *st;
                        let fracs: [(f64, f64); 5] = if is_v2 {
                            [(0.10, s0), (0.30, s1), (0.50, s2), (0.70, s3), (0.90, s4)]
                        } else {
                            [(0.10, s0), (0.30, s1), (0.52, s2), (0.72, s3), (0.90, s4)]
                        };
                        for &(fr, st_v) in &fracs {
                            raw_knots.push((t0_s + fr * dur, st_v, *ph_idx));
                        }
                        bspans.push([t0_s, t1_s, *breath]);
                    }
                    let p_idxs = &seg_p_indices[idx];
                    let mut sp8 = [[0.0f64; 8]; 3];
                    let mut sp4 = [[0.0f64; 4]; 3];
                    let mut mx = 0.0f64;
                    for r in 0..3 {
                        for c in 0..8 {
                            let v = art12[r][c] as f64;
                            if v.abs() >= 0.025 {
                                sp8[r][c] = v;
                                mx = mx.max(v.abs());
                            }
                        }
                        for c in 0..4 {
                            let v = art12[r][8 + c] as f64;
                            if v.abs() >= 0.025 {
                                sp4[r][c] = v;
                                mx = mx.max(v.abs());
                            }
                        }
                    }
                    if mx > 1e-4 && !p_idxs.is_empty() {
                        let mid8 = |a: [f64; 8], b: [f64; 8]| -> [f64; 8] {
                            std::array::from_fn(|j| 0.5 * (a[j] + b[j]))
                        };
                        let mid4 = |a: [f64; 4], b: [f64; 4]| -> [f64; 4] {
                            std::array::from_fn(|j| 0.5 * (a[j] + b[j]))
                        };
                        let push_sp = |out: &mut Vec<ExternalSegSpline>,
                                       si: usize,
                                       a0: [f64; 8],
                                       a1: [f64; 8],
                                       a2: [f64; 8],
                                       e0: [f64; 4],
                                       e1: [f64; 4],
                                       e2: [f64; 4]| {
                            out.push(ExternalSegSpline {
                                seg_idx: si,
                                d_on: a0,
                                d_mid: a1,
                                d_off: a2,
                                d_on_ext: Some(e0),
                                d_mid_ext: Some(e1),
                                d_off_ext: Some(e2),
                                allow_consonant: false,
                            });
                        };
                        match p_idxs.len() {
                            1 => push_sp(&mut ssplines, p_idxs[0], sp8[0], sp8[1], sp8[2], sp4[0], sp4[1], sp4[2]),
                            2 => {
                                push_sp(&mut ssplines, p_idxs[0], sp8[0], mid8(sp8[0], sp8[1]), sp8[1], sp4[0], mid4(sp4[0], sp4[1]), sp4[1]);
                                push_sp(&mut ssplines, p_idxs[1], sp8[1], mid8(sp8[1], sp8[2]), sp8[2], sp4[1], mid4(sp4[1], sp4[2]), sp4[2]);
                            }
                            _ => {
                                let m01_8 = mid8(sp8[0], sp8[1]);
                                let m12_8 = mid8(sp8[1], sp8[2]);
                                let m01_4 = mid4(sp4[0], sp4[1]);
                                let m12_4 = mid4(sp4[1], sp4[2]);
                                push_sp(&mut ssplines, p_idxs[0], sp8[0], sp8[0], m01_8, sp4[0], sp4[0], m01_4);
                                push_sp(&mut ssplines, p_idxs[1], m01_8, sp8[1], m12_8, m01_4, sp4[1], m12_4);
                                push_sp(&mut ssplines, p_idxs[2], m12_8, sp8[2], sp8[2], m12_4, sp4[2], sp4[2]);
                            }
                        }
                    }
                }
            }
        }

        let sm_w = if is_v2 { 0.020f64 } else { 0.12f64 };
        let mut f0_knots: Vec<[f64; 2]> = Vec::with_capacity(raw_knots.len() + 1);
        for (i, &(t_i, st_i, ph_i)) in raw_knots.iter().enumerate() {
            let w_c = 1.0 - 2.0 * sm_w;
            let mut w_s = w_c;
            let mut v_s = w_c * st_i;
            if sm_w > 0.0 && i > 0 && raw_knots[i - 1].2 == ph_i {
                w_s += sm_w;
                v_s += sm_w * raw_knots[i - 1].1;
            }
            if sm_w > 0.0 && i + 1 < raw_knots.len() && raw_knots[i + 1].2 == ph_i {
                w_s += sm_w;
                v_s += sm_w * raw_knots[i + 1].1;
            }
            let kf = f0_base * pow(2.0, (v_s / w_s) / 12.0);
            if f0_knots.last().is_none_or(|prev| t_i > prev[0] + 0.008) {
                f0_knots.push([t_i, kf]);
            }
        }
        if is_v2 {
            // Hold final F0 cleanly past utterance release so score.blend(F0) never snaps back to f0_base!
            if let Some(&[_, last_hz]) = f0_knots.last() {
                f0_knots.push([plan.end + 0.35, last_hz]);
            }
        }

        let ov = ExternalProsodyOverride {
            f0_knots: if f0_knots.len() >= 2 { Some(f0_knots) } else { None },
            f0_strength: Some(if is_v2 { 11.0 } else { 4.2 }),
            seg_splines: if ssplines.is_empty() { None } else { Some(ssplines) },
            end_br: Some(if is_v2 { 0.62 } else { 0.76 }),
            has_q: is_q,
            unaspirated_abd_scale: Some(0.46),
            fric_abd_scale: Some(0.90),
            breath_spans: if bspans.is_empty() { None } else { Some(bspans) },
            ..Default::default()
        };
        apply_external_override(&mut plan, &ov);

        // Anticipatory Mandarin velar nasalization on vowels before -n / -ŋ (prevents 上→沙 / 长→茶 / 看→卡!)
        if is_v2 {
            use crate::anatomy::human::ArticKey;
            use crate::control::score::{Gesture, Targets};
            let n_p = plan.segments.len();
            for si in 0..n_p.saturating_sub(1) {
                let nxt = plan.segments[si + 1].ipa.as_str();
                if matches!(nxt, "n" | "ŋ") && !matches!(plan.segments[si].ipa.as_str(), "n" | "ŋ" | "m" | "p" | "t" | "k" | "f" | "s" | "ʂ" | "ɕ" | "h" | "tɕ" | "tʂ" | "ts") {
                    let t0_v = plan.segments[si].t0;
                    let t1_v = plan.segments[si].t1;
                    let dur_v = (t1_v - t0_v).max(0.02);
                    let a0 = t0_v + 0.38 * dur_v;
                    let a1 = (t1_v - 0.008).max(a0);
                    let amp = if nxt == "ŋ" { 0.22 } else { 0.17 };
                    plan.gestures.push(
                        Gesture::new(
                            a0,
                            a1,
                            0.42 * dur_v,
                            0.012,
                            2.2,
                            Targets::default().with(ArticKey::Velum, amp),
                        )
                        .label("zh-velum-ant"),
                    );
                }
            }

            // Populate exact 15-ch Mandarin phoneme + coda + tone + boundary + F0 `plan.cavity_spans`
            // (`[t0, t1, ch0..ch14]` -> `cond_tc[11..26]`, zero in silence, 100% shared across CLI/WASM/WebGPU!).
            let mut zh_spans: Vec<[f64; 17]> = Vec::with_capacity(cav_seg_info.len());
            for (idx, &(syl_i, role, is_ph_last, mid_f0_st)) in cav_seg_info.iter().enumerate() {
                if idx >= spans.len() {
                    break;
                }
                let (t0_s, t1_s) = spans[idx];
                if t1_s <= t0_s + 1e-4 {
                    continue;
                }
                let s = &syls[syl_i];
                let ok = if let Some(o0) = s.onset.first() {
                    match o0.aspirated {
                        Some(true) => format!("{}ʰ", o0.ipa),
                        Some(false) => format!("{}˭", o0.ipa),
                        None => o0.ipa.clone(),
                    }
                } else {
                    "<none>".to_string()
                };
                let on_id = zh_lookup_idx(ZH_ONSET_VOCAB, &ok, ZH_ONSET_VOCAB.len() - 1);
                let nuc_id = zh_lookup_idx(ZH_NUC_VOCAB, &s.nuc, 0);
                let coda_v = match s.coda.as_deref() {
                    Some("n") => 1.0,
                    Some("ŋ") => -1.0,
                    Some("ɻ") => 0.5,
                    _ => 0.0,
                };
                // 6-bit bipolar orthogonal code (2^6 = 64 unique zero-collision phoneme IDs!)
                let code_id = if role > 0 {
                    on_id
                } else if role == 0 {
                    nuc_id
                } else {
                    match s.coda.as_deref() {
                        Some("n") => 1,
                        Some("ŋ") => 2,
                        Some("ɻ") => 3,
                        _ => 0,
                    }
                };
                let mut sp = [0.0f64; 17];
                sp[0] = t0_s;
                sp[1] = t1_s;
                sp[2] = role as f64;
                for b in 0..6 {
                    sp[3 + b] = if ((code_id >> b) & 1) != 0 { 1.0 } else { -1.0 };
                }
                sp[9] = coda_v;
                match s.tone {
                    1 => { sp[10] = 1.0; }
                    2 => { sp[11] = 1.0; }
                    3 => { sp[12] = 1.0; }
                    4 => { sp[13] = 1.0; }
                    _ => { sp[10] = -0.5; sp[11] = -0.5; sp[12] = -0.5; sp[13] = -0.5; }
                }
                sp[14] = if s.word_end { 1.0 } else { 0.0 };
                sp[15] = if is_ph_last { 1.0 } else if syl_i == 0 { -1.0 } else { 0.0 };
                sp[16] = (mid_f0_st / 6.0).clamp(-1.5, 1.5);
                zh_spans.push(sp);
            }
            plan.cavity_spans = zh_spans;
        }

        Some(CjkPlannedSpeech {
            phrases,
            plan,
            profile_patch: Some(zh_p4_profile_patch(female)),
            body_mix: if include_profile_patch && female {
                Some(BodyMix::new(1.0, 0.06))
            } else {
                None
            },
            model: if is_v2 { "prosody-zh.chcz:v2".to_string() } else { "prosody-zh.chcz:v1".to_string() },
        })
    }
}

// =========================================================================
// Pure-Rust Japanese MeCab-lite Lexicon (`JLEX0001`) + Accent + Prosody (`CHCJ0001`)
// =========================================================================

#[derive(Clone, Copy)]
struct JaSurfRec {
    surf_off: u32,
    tok_start: u32,
    surf_len: u8,
    tok_cnt: u8,
}

#[derive(Clone, Copy)]
struct JaTokRec {
    lc: u16,
    rc: u16,
    wcost: i16,
    pos_id: u8,
    posg1_id: u8,
    acc: u8,
    mora_sz: u8,
    chain: u8,
    pron_len: u8,
    pron_off: u32,
}

/// Compact pure-Rust MeCab-lite NAIST-jdic lexicon (`JLEX0001`): kanji → reading, POS, Tokyo pitch accent.
#[derive(Clone)]
pub struct JaLexicon {
    n_rc: usize,
    n_lc: usize,
    mat_scale: i32,
    max_surf_b: usize,
    bos_rc: u16,
    eos_lc: u16,
    matrix: Vec<i8>,
    surf_pool: Vec<u8>,
    surfs: Vec<JaSurfRec>,
    pron_pool: Vec<u8>,
    toks: Vec<JaTokRec>,
}

#[derive(Clone, Debug)]
struct JaWordTok {
    surface: String,
    pron: String,
    pos_id: u8,
    posg1_id: u8,
    acc: u8,
    mora_sz: u8,
    chain: u8,
}

impl JaLexicon {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = BinReader::new(bytes);
        if r.read_bytes(8)? != b"JLEX0001" {
            return Err("invalid JLEX0001 magic".to_string());
        }
        let n_surfs = r.u32()? as usize;
        let n_toks = r.u32()? as usize;
        let n_rc = r.u16()? as usize;
        let n_lc = r.u16()? as usize;
        let mat_scale = r.u16()? as i32;
        let max_surf_b = r.u16()? as usize;
        let bos_rc = r.u16()?;
        let eos_lc = r.u16()?;
        let matrix = r.i8_vec(n_rc * n_lc)?;
        let sp_len = r.u32()? as usize;
        let surf_pool = r.read_bytes(sp_len)?.to_vec();
        let mut surfs = Vec::with_capacity(n_surfs);
        for _ in 0..n_surfs {
            let surf_off = r.u32()?;
            let tok_start = r.u32()?;
            let surf_len = r.u8()?;
            let tok_cnt = r.u8()?;
            surfs.push(JaSurfRec { surf_off, tok_start, surf_len, tok_cnt });
        }
        let pp_len = r.u32()? as usize;
        let pron_pool = r.read_bytes(pp_len)?.to_vec();
        let mut toks = Vec::with_capacity(n_toks);
        for _ in 0..n_toks {
            let lc = r.u16()?;
            let rc = r.u16()?;
            let wcost = r.u16()? as i16;
            let pos_id = r.u8()?;
            let posg1_id = r.u8()?;
            let acc = r.u8()?;
            let mora_sz = r.u8()?;
            let chain = r.u8()?;
            let pron_len = r.u8()?;
            let pron_off = r.u32()?;
            toks.push(JaTokRec { lc, rc, wcost, pos_id, posg1_id, acc, mora_sz, chain, pron_len, pron_off });
        }
        Ok(Self {
            n_rc,
            n_lc,
            mat_scale,
            max_surf_b,
            bos_rc,
            eos_lc,
            matrix,
            surf_pool,
            surfs,
            pron_pool,
            toks,
        })
    }

    #[inline]
    fn trans_cost(&self, rc: u16, lc: u16) -> i64 {
        let r = (rc as usize).min(self.n_rc.saturating_sub(1));
        let l = (lc as usize).min(self.n_lc.saturating_sub(1));
        (self.matrix[r * self.n_lc + l] as i64) * (self.mat_scale as i64)
    }

    fn lookup(&self, key: &[u8]) -> Option<&[JaTokRec]> {
        let idx = self
            .surfs
            .binary_search_by(|rec| {
                let s = &self.surf_pool[rec.surf_off as usize..rec.surf_off as usize + rec.surf_len as usize];
                s.cmp(key)
            })
            .ok()?;
        let rec = self.surfs[idx];
        let st = rec.tok_start as usize;
        let en = (st + rec.tok_cnt as usize).min(self.toks.len());
        Some(&self.toks[st..en])
    }

    fn pron_str(&self, t: &JaTokRec) -> &str {
        let st = t.pron_off as usize;
        let en = (st + t.pron_len as usize).min(self.pron_pool.len());
        std::str::from_utf8(&self.pron_pool[st..en]).unwrap_or("")
    }

    fn tokenize(&self, text: &str) -> Vec<JaWordTok> {
        let chars: Vec<char> = text.trim().chars().collect();
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }
        // Byte offsets of each char boundary
        let trimmed = text.trim();
        let mut b_offs: Vec<usize> = trimmed.char_indices().map(|(bi, _)| bi).collect();
        b_offs.push(trimmed.len());

        #[derive(Clone)]
        struct VNode {
            cost: i64,
            prev_end: usize,
            prev_idx: usize,
            rc: u16,
            surf_start: usize,
            surf_end: usize,
            tok: Option<JaTokRec>,
        }

        let mut ends: Vec<Vec<VNode>> = vec![Vec::new(); n + 1];
        ends[0].push(VNode {
            cost: 0,
            prev_end: 0,
            prev_idx: 0,
            rc: self.bos_rc,
            surf_start: 0,
            surf_end: 0,
            tok: None,
        });

        for i in 0..n {
            if ends[i].is_empty() {
                continue;
            }
            let mut matched = false;
            let b0 = b_offs[i];
            for j in (i + 1)..=n {
                let b1 = b_offs[j];
                if b1 - b0 > self.max_surf_b {
                    break;
                }
                if let Some(toks) = self.lookup(&trimmed.as_bytes()[b0..b1]) {
                    matched = true;
                    for &tok in toks {
                        let mut best_c = i64::MAX / 4;
                        let mut best_pi = 0usize;
                        for (pi, pn) in ends[i].iter().enumerate() {
                            let c = pn.cost + self.trans_cost(pn.rc, tok.lc) + (tok.wcost as i64);
                            if c < best_c {
                                best_c = c;
                                best_pi = pi;
                            }
                        }
                        ends[j].push(VNode {
                            cost: best_c,
                            prev_end: i,
                            prev_idx: best_pi,
                            rc: tok.rc,
                            surf_start: b0,
                            surf_end: b1,
                            tok: Some(tok),
                        });
                    }
                }
            }
            if !matched {
                let (best_pi, best_pc) = ends[i]
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, pn)| pn.cost)
                    .map(|(pi, pn)| (pi, pn.cost))
                    .unwrap_or((0, 0));
                ends[i + 1].push(VNode {
                    cost: best_pc + 12_000,
                    prev_end: i,
                    prev_idx: best_pi,
                    rc: self.bos_rc,
                    surf_start: b0,
                    surf_end: b_offs[i + 1],
                    tok: None,
                });
            }
        }

        let mut best_c = i64::MAX / 4;
        let mut best_pi = 0usize;
        for (pi, pn) in ends[n].iter().enumerate() {
            let c = pn.cost + self.trans_cost(pn.rc, self.eos_lc);
            if c < best_c {
                best_c = c;
                best_pi = pi;
            }
        }

        let mut rev: Vec<JaWordTok> = Vec::new();
        let mut cur_end = n;
        let mut cur_idx = best_pi;
        while cur_end > 0 {
            let node = &ends[cur_end][cur_idx];
            let surf = trimmed[node.surf_start..node.surf_end].to_string();
            if let Some(t) = node.tok {
                rev.push(JaWordTok {
                    surface: surf,
                    pron: self.pron_str(&t).to_string(),
                    pos_id: t.pos_id,
                    posg1_id: t.posg1_id,
                    acc: t.acc,
                    mora_sz: t.mora_sz,
                    chain: t.chain,
                });
            } else {
                let pron: String = surf
                    .chars()
                    .map(|c| {
                        let cp = c as u32;
                        if (0x3041..=0x3096).contains(&cp) {
                            char::from_u32(cp + 0x60).unwrap_or(c)
                        } else {
                            c
                        }
                    })
                    .collect();
                let is_punct = surf.chars().all(|c| "、，,：:；;・。.!！?？\n ".contains(c));
                rev.push(JaWordTok {
                    surface: surf,
                    pron,
                    pos_id: if is_punct { 11 } else { 1 },
                    posg1_id: 1,
                    acc: 0,
                    mora_sz: if is_punct { 0 } else { 1 },
                    chain: 0,
                });
            }
            cur_end = node.prev_end;
            cur_idx = node.prev_idx;
        }
        rev.reverse();
        rev
    }
}

const JA_ONSET_VOCAB: &[&str] = &[
    "<none>", "p", "t", "k", "b", "d", "g", "s", "ɕ", "z", "dz", "dʑ", "ts", "tɕ",
    "h", "ç", "ɸ", "m", "n", "ɲ", "ɾ", "j", "w", "v",
    "pj", "bj", "kj", "gj", "mj", "ɾj", "hj", "kw", "gw", "ɸj", "dj", "tj", "<unk>",
];
const JA_VOWEL_VOCAB: &[&str] = &["<none>", "a", "i", "ɯ", "e", "o", "<unk>"];

fn ja_kata_base(c: char) -> Option<(&'static [&'static str], &'static str)> {
    Some(match c {
        'ア' => (&[], "a"), 'イ' => (&[], "i"), 'ウ' => (&[], "ɯ"), 'エ' => (&[], "e"),
        'オ' | 'ヲ' => (&[], "o"), 'ヰ' => (&[], "i"), 'ヱ' => (&[], "e"),
        'カ' | 'ヵ' => (&["k"], "a"), 'キ' => (&["k"], "i"), 'ク' => (&["k"], "ɯ"),
        'ケ' | 'ヶ' => (&["k"], "e"), 'コ' => (&["k"], "o"),
        'ガ' => (&["g"], "a"), 'ギ' => (&["g"], "i"), 'グ' => (&["g"], "ɯ"),
        'ゲ' => (&["g"], "e"), 'ゴ' => (&["g"], "o"),
        'サ' => (&["s"], "a"), 'シ' => (&["ɕ"], "i"), 'ス' => (&["s"], "ɯ"),
        'セ' => (&["s"], "e"), 'ソ' => (&["s"], "o"),
        'ザ' => (&["z"], "a"), 'ジ' | 'ヂ' => (&["dʑ"], "i"), 'ズ' | 'ヅ' => (&["z"], "ɯ"),
        'ゼ' => (&["z"], "e"), 'ゾ' => (&["z"], "o"),
        'タ' => (&["t"], "a"), 'チ' => (&["tɕ"], "i"), 'ツ' => (&["ts"], "ɯ"),
        'テ' => (&["t"], "e"), 'ト' => (&["t"], "o"),
        'ダ' => (&["d"], "a"), 'デ' => (&["d"], "e"), 'ド' => (&["d"], "o"),
        'ナ' => (&["n"], "a"), 'ニ' => (&["ɲ"], "i"), 'ヌ' => (&["n"], "ɯ"),
        'ネ' => (&["n"], "e"), 'ノ' => (&["n"], "o"),
        'ハ' => (&["h"], "a"), 'ヒ' => (&["ç"], "i"), 'フ' => (&["ɸ"], "ɯ"),
        'ヘ' => (&["h"], "e"), 'ホ' => (&["h"], "o"),
        'バ' => (&["b"], "a"), 'ビ' => (&["b"], "i"), 'ブ' => (&["b"], "ɯ"),
        'ベ' => (&["b"], "e"), 'ボ' => (&["b"], "o"),
        'パ' => (&["p"], "a"), 'ピ' => (&["p"], "i"), 'プ' => (&["p"], "ɯ"),
        'ペ' => (&["p"], "e"), 'ポ' => (&["p"], "o"),
        'マ' => (&["m"], "a"), 'ミ' => (&["m"], "i"), 'ム' => (&["m"], "ɯ"),
        'メ' => (&["m"], "e"), 'モ' => (&["m"], "o"),
        'ヤ' => (&["j"], "a"), 'ユ' => (&["j"], "ɯ"), 'ヨ' => (&["j"], "o"),
        'ラ' => (&["ɾ"], "a"), 'リ' => (&["ɾ"], "i"), 'ル' => (&["ɾ"], "ɯ"),
        'レ' => (&["ɾ"], "e"), 'ロ' => (&["ɾ"], "o"),
        'ワ' => (&["w"], "a"), 'ヴ' => (&["v"], "ɯ"),
        _ => return None,
    })
}

fn ja_small_v(c: char) -> Option<&'static str> {
    Some(match c { 'ァ' => "a", 'ィ' => "i", 'ゥ' => "ɯ", 'ェ' => "e", 'ォ' => "o", _ => return None })
}

fn ja_small_y(c: char) -> Option<&'static str> {
    Some(match c { 'ャ' => "a", 'ュ' => "ɯ", 'ョ' => "o", _ => return None })
}

fn ja_parse_pron_moras(pron: &str) -> Vec<(String, bool)> {
    let cs: Vec<char> = pron.chars().collect();
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut i = 0usize;
    while i < cs.len() {
        let ch = cs[i];
        if ch == '’' || ch == '\'' {
            if let Some(last) = out.last_mut() {
                last.1 = true;
            }
            i += 1;
        } else if matches!(ch, '、' | '。' | ' ' | '\u{3000}') {
            i += 1;
        } else if matches!(ch, 'ー' | 'ッ' | 'ン') {
            out.push((ch.to_string(), false));
            i += 1;
        } else if ja_small_y(ch).is_some() || ja_small_v(ch).is_some() {
            if let Some(last) = out.last_mut() {
                if !matches!(last.0.as_str(), "ー" | "ッ" | "ン") {
                    last.0.push(ch);
                    i += 1;
                    continue;
                }
            }
            let full = match ch {
                'ァ' => 'ア', 'ィ' => 'イ', 'ゥ' => 'ウ', 'ェ' => 'エ', 'ォ' => 'オ',
                'ャ' => 'ヤ', 'ュ' => 'ユ', 'ョ' => 'ヨ',
                _ => ch,
            };
            out.push((full.to_string(), false));
            i += 1;
        } else if ja_kata_base(ch).is_some() {
            let mut m = ch.to_string();
            if i + 1 < cs.len() && (ja_small_y(cs[i + 1]).is_some() || ja_small_v(cs[i + 1]).is_some()) {
                m.push(cs[i + 1]);
                i += 2;
            } else {
                i += 1;
            }
            out.push((m, false));
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JaKind {
    Cv = 0,
    Long = 1,
    Sokuon = 2,
    Nasal = 3,
}

fn ja_mora_to_chimera(mk: &str, word_initial: bool, after_nasal: bool) -> (JaKind, Vec<&'static str>, &'static str, bool) {
    if mk == "ー" {
        return (JaKind::Long, Vec::new(), "", false);
    }
    if mk == "ッ" {
        return (JaKind::Sokuon, Vec::new(), "", false);
    }
    if mk == "ン" {
        return (JaKind::Nasal, Vec::new(), "", false);
    }
    let mut chars = mk.chars();
    let c0 = chars.next().unwrap_or('ア');
    let (cons, mut vow) = ja_kata_base(c0).unwrap_or((&[], "a"));
    let mut onset: Vec<&'static str> = cons.to_vec();
    let mut pal = false;
    if let Some(c1) = chars.next() {
        if let Some(yv) = ja_small_y(c1) {
            vow = yv;
            if onset.is_empty() {
                onset.push("j");
            } else if onset[0] == "ç" {
                onset = vec!["h", "j"];
                pal = true;
            } else if matches!(onset[0], "ɕ" | "tɕ" | "dʑ" | "ɲ" | "ç" | "j") {
                // already palatal
            } else {
                if onset[0] != "g" {
                    pal = true;
                }
                onset.push("j");
            }
        } else if let Some(sv) = ja_small_v(c1) {
            vow = sv;
            if c0 == 'ウ' && vow != "ɯ" {
                onset = vec!["w"];
            } else if c0 == 'イ' && vow == "e" {
                onset = vec!["j"];
            } else if matches!(c0, 'ク' | 'グ') {
                onset.push("w");
            } else if c0 == 'ト' && vow == "ɯ" {
                onset = vec!["t"];
            } else if c0 == 'ド' && vow == "ɯ" {
                onset = vec!["d"];
            } else if c0 == 'テ' && vow == "i" {
                onset = vec!["t"];
            } else if c0 == 'デ' && vow == "i" {
                onset = vec!["d"];
            }
        }
    }
    if onset.first() == Some(&"z") && (word_initial || after_nasal) {
        onset[0] = "dz";
    }
    (JaKind::Cv, onset, vow, pal)
}

#[derive(Clone)]
struct JaMora {
    kata: String,
    kind: JaKind,
    onset: Vec<&'static str>,
    vowel: &'static str,
    pal: bool,
    devoiced: bool,
    ap_pos: usize,
    ap_len: usize,
    acc: usize,
    hl: usize,
    downstep: usize,
    pos_id: usize,
    is_func: bool,
    word_end: bool,
    ap_end: bool,
    phrase_end: bool,
    punct: usize,
    nasal_ipa: &'static str,
}

fn ja_nasal_place(next: Option<&JaMora>) -> &'static str {
    let Some(nm) = next else { return "ŋ" };
    if nm.kind != JaKind::Cv {
        return "ŋ";
    }
    match nm.onset.first().copied() {
        Some("p" | "b" | "m") => "m",
        Some("t" | "d" | "n" | "ts" | "dz" | "z" | "ɾ" | "tɕ" | "dʑ" | "ɲ") => "n",
        _ => "ŋ",
    }
}

/// Exact 31-entry Japanese phoneme vocabulary for `CHCV0008` `FLAG_JA_PHON_SPANS` conditioning.
/// Encoded as a 6-bit bipolar (`±1.0`) code in `sp[2..8]` -> `cond_tc[11..17]`, giving zero-collision
/// separation across `g/d/b`, `ɾ/b`, `m/n/ŋ`, `tɕ/ts/dʑ/ɕ/ɸ/ç`, and all five vowels `a/i/ɯ/e/o`.
pub const JA_CAV_PHONES: &[&str] = &[
    "<none>",
    "a", "i", "ɯ", "e", "o",
    "p", "t", "k", "b", "d", "g",
    "s", "ɕ", "z", "dz", "dʑ", "ts", "tɕ",
    "h", "ç", "ɸ",
    "m", "n", "ɲ", "ŋ",
    "ɾ", "j", "w", "v", "ʔ",
];

/// Shared JA-only articulatory polish (used by BOTH `JaProsodyModel::plan_text` and
/// forced-alignment `lang == "ja"` pair generation so training & inference stay bit-exact).
pub fn apply_ja_articulatory_polish(plan: &mut Plan) {
    use crate::anatomy::human::ArticKey;
    let is_front_v = |ipa: &str| matches!(ipa, "i" | "e");
    let n_seg = plan.segments.len();
    for si in 0..n_seg {
        let ipa = plan.segments[si].ipa.as_str();
        let s0 = plan.segments[si].t0;
        let s1 = plan.segments[si].t1;
        if matches!(ipa, "k" | "g") {
            let adj_front = (si > 0 && is_front_v(plan.segments[si - 1].ipa.as_str()))
                || (si + 1 < n_seg && is_front_v(plan.segments[si + 1].ipa.as_str()));
            let tby = if adj_front { 8.65 } else { 8.48 };
            for g in plan.gestures.iter_mut() {
                if g.label_str() == ipa && g.t0 >= s0 - 0.025 && g.t0 <= s1 + 0.015 {
                    if g.targets.get(ArticKey::TbY).is_some() {
                        g.targets.set(ArticKey::TbY, tby);
                    }
                }
            }
        } else if ipa == "d" {
            // Firm voiced alveolar stop closure so /d/ separates cleanly from brief tap /ɾ/ (窓辺/街角/出た方が).
            for g in plan.gestures.iter_mut() {
                if g.label_str() == "d" && g.t0 >= s0 - 0.020 && g.t0 <= s1 + 0.020 {
                    if g.targets.get(ArticKey::TtY).is_some() {
                        g.targets.set(ArticKey::TtY, 9.76);
                    }
                }
            }
        } else if ipa == "ɾ" {
            // Keep /ɾ/ a light brief single flap (+0.02 cm -> ~9.40, speed 4.6) so it never
            // over-seals into [d/t] before /o/ (廊下→どうか, 音色→ネイト, 空の色→空の糸).
            for g in plan.gestures.iter_mut() {
                if g.label_str() == "ɾ" && g.t0 >= s0 - 0.020 && g.t0 <= s1 + 0.020 {
                    if let Some(v) = g.targets.get(ArticKey::TtY) {
                        g.targets.set(ArticKey::TtY, (v + 0.02).min(9.42));
                    }
                    g.speed = Some(4.6);
                }
            }
        } else if ipa == "ɸ" {
            for g in plan.gestures.iter_mut() {
                if g.label_str() == "ɸ" && g.t0 >= s0 - 0.020 && g.t0 <= s1 + 0.020 {
                    if g.targets.get(ArticKey::LipAp).is_some() {
                        g.targets.set(ArticKey::LipAp, 0.06);
                    }
                    g.targets.set(ArticKey::LipProt, 0.25);
                }
            }
        }
    }
}

/// Build bit-exact 15-ch Japanese phoneme conditioning spans `[t0, t1, ch0..ch14]` purely
/// from the finalized `Plan` (`plan.segments` + F0 gestures), guaranteeing 100% parity between
/// Python pair generation, CLI, WASM, and WebGPU when `CHCV0008` sets `FLAG_JA_PHON_SPANS`.
pub fn build_ja_cavity_spans_from_plan(plan: &Plan, base_f0_hz: f64) -> Vec<[f64; 17]> {
    use crate::control::score::{ControlKey, GestureScore};
    let n = plan.segments.len();
    if n == 0 {
        return Vec::new();
    }
    let f0_ref = if base_f0_hz > 40.0 { base_f0_hz } else { 150.0 };
    let mut score = GestureScore::new();
    score.add_all(&plan.gestures);

    let is_ja_vowel = |s: &str| matches!(s, "a" | "i" | "ɯ" | "e" | "o");
    let is_vl_obst = |s: &str| {
        matches!(s, "p" | "t" | "k" | "s" | "ɕ" | "tɕ" | "ts" | "h" | "ç" | "ɸ" | "ʔ")
    };
    let is_voiced_c = |s: &str| {
        matches!(s, "b" | "d" | "g" | "z" | "dz" | "dʑ" | "m" | "n" | "ɲ" | "ŋ" | "ɾ" | "j" | "w" | "v")
    };

    let mut rel_st = vec![0.0f64; n];
    for (i, seg) in plan.segments.iter().enumerate() {
        let tm = 0.5 * (seg.t0 + seg.t1);
        let b = score.blend(ControlKey::F0, tm);
        if b.weight > 0.0 && b.value > 40.0 {
            let ratio = (b.value / f0_ref).max(0.25);
            rel_st[i] = (12.0 * crate::math::log2(ratio)).clamp(-9.0, 9.0);
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut prev_v_st: Option<f64> = None;
    for (i, seg) in plan.segments.iter().enumerate() {
        let t0 = seg.t0;
        let t1 = seg.t1;
        if t1 <= t0 + 0.002 {
            continue;
        }
        let ipa = seg.ipa.as_str();
        let phone_id = JA_CAV_PHONES.iter().position(|&p| p == ipa).unwrap_or(0);
        let is_v = is_ja_vowel(ipa);
        let is_mora_n = matches!(ipa, "ŋ" | "ɲ") || (ipa == "m" && i > 0 && is_ja_vowel(plan.segments[i - 1].ipa.as_str()) && i + 1 < n && matches!(plan.segments[i + 1].ipa.as_str(), "p" | "b" | "m"));
        let dur = t1 - t0;
        let is_gem_aff_stop = ipa == "t" && i + 1 < n && matches!(plan.segments[i + 1].ipa.as_str(), "tɕ" | "ts") && plan.segments[i + 1].t0 <= t1 + 0.01;
        let is_gem = !is_v && (dur >= 0.125 || is_gem_aff_stop);
        let is_devoiced = is_v
            && matches!(ipa, "i" | "ɯ")
            && seg.stress == Some(0)
            && i > 0
            && is_vl_obst(plan.segments[i - 1].ipa.as_str())
            && (i + 1 >= n || is_vl_obst(plan.segments[i + 1].ipa.as_str()) || plan.segments[i + 1].t0 > t1 + 0.03);

        let role = if is_v {
            0.0
        } else if ipa == "ʔ" || is_mora_n {
            -1.0
        } else {
            1.0
        };
        let voicing = if is_devoiced {
            -0.5
        } else if is_v || is_voiced_c(ipa) {
            1.0
        } else {
            -1.0
        };
        let pitch_dir = if is_v {
            let d = prev_v_st.map_or(0.0, |pv| ((rel_st[i] - pv) / 3.0).clamp(-1.0, 1.0));
            prev_v_st = Some(rel_st[i]);
            d
        } else {
            0.0
        };
        let pos_frac = if n > 1 { (i as f64) / ((n - 1) as f64) } else { 0.0 };
        let gap_before = i == 0 || (t0 - plan.segments[i - 1].t1) >= 0.030;
        let gap_after = i + 1 == n || (plan.segments[i + 1].t0 - t1) >= 0.030;
        let ph_bound = if gap_after { 1.0 } else if gap_before { -1.0 } else { 0.0 };

        let mut sp = [0.0f64; 17];
        sp[0] = t0;
        sp[1] = t1;
        for b in 0..6 {
            sp[2 + b] = if ((phone_id >> b) & 1) != 0 { 1.0 } else { -1.0 };
        }
        sp[8] = role;
        sp[9] = voicing;
        sp[10] = if is_gem { 1.0 } else { 0.0 };
        sp[11] = if is_devoiced { 1.0 } else { 0.0 };
        sp[12] = pitch_dir;
        sp[13] = pos_frac;
        sp[14] = if gap_after { 1.0 } else if seg.stress == Some(1) { 0.5 } else { 0.0 };
        sp[15] = ph_bound;
        sp[16] = (rel_st[i] / 6.0).clamp(-1.5, 1.5);
        out.push(sp);
    }
    out
}

/// Apply OpenJTalk-style accent-phrase chaining & long-vowel coalescing (`オ段 + ウ -> ー`)
/// on MeCab-lite `JaWordTok` output to produce exact `JaMora` sequence.
fn ja_tokens_to_moras(mut toks: Vec<JaWordTok>, is_q: bool) -> Vec<JaMora> {
    // OpenJTalk njd_set_long_vowel: auxiliary う ("ウ") right after an o-row kana merges as long vowel "ー"
    for i in 1..toks.len() {
        if toks[i].surface == "う" && toks[i].pos_id == 6 && toks[i].pron == "ウ" {
            let prev_last = toks[i - 1].pron.chars().last();
            if matches!(prev_last, Some('オ' | 'コ' | 'ゴ' | 'ソ' | 'ゾ' | 'ト' | 'ド' | 'ノ' | 'ホ' | 'ボ' | 'ポ' | 'モ' | 'ヨ' | 'ロ' | 'ヲ' | 'ョ')) {
                toks[i].pron = "ー".to_string();
            }
        }
    }

    // Repair common JLEX0001 quantized-matrix Viterbi splits where the correct compound entry
    // exists in NAIST-jdic (`一口` -> ヒトクチ, `九時` -> クジ).
    let mut fixed_toks: Vec<JaWordTok> = Vec::with_capacity(toks.len());
    let mut ti = 0usize;
    while ti < toks.len() {
        if ti + 1 < toks.len()
            && toks[ti].surface == "一"
            && toks[ti].pron == "イチ"
            && toks[ti + 1].surface == "口"
            && toks[ti + 1].pron == "クチ"
            && !toks.get(ti + 2).is_some_and(|nx| nx.surface.starts_with('坂'))
        {
            fixed_toks.push(JaWordTok {
                surface: "一口".to_string(),
                pron: "ヒトクチ".to_string(),
                pos_id: 1,
                posg1_id: 1,
                acc: 2,
                mora_sz: 4,
                chain: 1,
            });
            ti += 2;
            continue;
        }
        if ti + 1 < toks.len()
            && toks[ti].surface == "九"
            && toks[ti].pron == "キュー"
            && toks[ti + 1].surface == "時"
            && toks[ti + 1].pron == "ジ"
        {
            fixed_toks.push(JaWordTok {
                surface: "九時".to_string(),
                pron: "クジ".to_string(),
                pos_id: 1,
                posg1_id: 1,
                acc: 1,
                mora_sz: 2,
                chain: 1,
            });
            ti += 2;
            continue;
        }
        fixed_toks.push(toks[ti].clone());
        ti += 1;
    }
    let toks = fixed_toks;

    let mut moras: Vec<JaMora> = Vec::new();
    let mut cur_ap: Vec<usize> = Vec::new();
    let mut ap_acc: usize = 0;
    let mut downstep: usize = 0;
    let mut prev_was_nasal = false;
    let mut prev_pos: u8 = 0;
    let mut prev_posg1: u8 = 0;

    let finalize_ap = |moras: &mut Vec<JaMora>, cur_ap: &mut Vec<usize>, ap_acc: usize, downstep: &mut usize| {
        if cur_ap.is_empty() {
            return;
        }
        let ap_len = cur_ap.len();
        let acc = if ap_acc > 0 { ap_acc.min(ap_len) } else { 0 };
        for (pos_in_ap, &mi) in cur_ap.iter().enumerate() {
            let m = &mut moras[mi];
            m.ap_pos = pos_in_ap;
            m.ap_len = ap_len;
            m.acc = acc;
            m.downstep = (*downstep).min(3);
            m.hl = if acc == 0 {
                if ap_len == 1 { 4 } else if pos_in_ap == 0 { 0 } else { 1 }
            } else if acc == 1 {
                if pos_in_ap == 0 { 2 } else { 3 }
            } else if pos_in_ap == 0 {
                0
            } else if pos_in_ap < acc - 1 {
                1
            } else if pos_in_ap == acc - 1 {
                2
            } else {
                3
            };
        }
        if let Some(&last_mi) = cur_ap.last() {
            moras[last_mi].ap_end = true;
        }
        if acc > 0 {
            *downstep += 1;
        }
        cur_ap.clear();
    };

    const COMMA_PUNCT: &str = "、，,：:；;・";
    const END_PUNCT: &str = "。.!！?？\n";

    for w in &toks {
        if w.pos_id == 11 || w.mora_sz == 0 {
            if w.surface.chars().any(|c| COMMA_PUNCT.contains(c)) && !moras.is_empty() {
                finalize_ap(&mut moras, &mut cur_ap, ap_acc, &mut downstep);
                if let Some(last) = moras.last_mut() {
                    last.phrase_end = true;
                    last.punct = 1;
                }
                downstep = 0;
                prev_was_nasal = false;
                prev_pos = 0;
                prev_posg1 = 0;
            } else if w.surface.chars().any(|c| END_PUNCT.contains(c)) && !moras.is_empty() {
                finalize_ap(&mut moras, &mut cur_ap, ap_acc, &mut downstep);
                if let Some(last) = moras.last_mut() {
                    last.phrase_end = true;
                    last.punct = if w.surface.contains('?') || w.surface.contains('？') {
                        3
                    } else if w.surface.contains('!') || w.surface.contains('！') {
                        4
                    } else {
                        2
                    };
                }
                downstep = 0;
                prev_was_nasal = false;
                prev_pos = 0;
                prev_posg1 = 0;
            }
            continue;
        }

        let ms = ja_parse_pron_moras(&w.pron);
        if ms.is_empty() {
            continue;
        }

        // OpenJTalk njd_set_accent_phrase chaining rules:
        // pos_id: 1=名詞, 2=動詞, 3=形容詞, 4=副詞, 5=助詞, 6=助動詞, 7=連体詞, 8=接続詞, 9=接頭詞, 10=感動詞
        // posg1_id: 4=非自立, 5=接尾, 6=数
        let mut chain = false;
        if !cur_ap.is_empty() {
            if ms[0].0 == "ー"
                || w.pos_id == 5 // 助詞
                || w.pos_id == 6 // 助動詞
                || (w.pos_id == 1 && (w.posg1_id == 5 || w.posg1_id == 4)) // 名詞-接尾 / 非自立
                || (w.pos_id == 2 && w.posg1_id == 4) // 動詞-非自立 (いる/くる/しまう)
                || (w.pos_id == 3 && w.posg1_id == 4) // 形容詞-非自立
                || (prev_pos == 9) // after 接頭詞
                || (prev_pos == 1 && prev_posg1 == 6 && w.pos_id == 1 && (w.posg1_id == 5 || w.posg1_id == 6)) // 数+助数詞
            {
                chain = true;
            }
        }

        if !chain {
            finalize_ap(&mut moras, &mut cur_ap, ap_acc, &mut downstep);
            ap_acc = w.acc as usize;
        } else {
            // Compound accent sandhi (OpenJTalk njd_set_accent_type F1..F6 / C1..C5)
            let prev_len = cur_ap.len();
            match w.chain {
                // F2: if prev is heiban (0), accent shifts to prev_len + w.acc (e.g. 聞こえ(0) + ます(1) -> 4)
                7 => {
                    if ap_acc == 0 && w.acc > 0 {
                        ap_acc = prev_len + (w.acc as usize);
                    }
                }
                // F3: if prev is accented, keep; if heiban, accent on prev_len
                8 => {
                    if ap_acc == 0 {
                        ap_acc = prev_len;
                    }
                }
                // F4: unconditionally shifts accent to prev_len + w.acc
                9 => {
                    if w.acc > 0 {
                        ap_acc = prev_len + (w.acc as usize);
                    }
                }
                // F5: flattens to 0
                10 => {
                    ap_acc = 0;
                }
                // C1: compound accent at prev_len + w.acc
                1 => {
                    if w.acc > 0 {
                        ap_acc = prev_len + (w.acc as usize);
                    }
                }
                // C2: compound accent at prev_len + 1
                2 => {
                    ap_acc = prev_len + 1;
                }
                // C3: compound accent at prev_len
                3 => {
                    ap_acc = prev_len;
                }
                // C4: heiban
                4 => {
                    ap_acc = 0;
                }
                _ => {
                    // Default for 助動詞 (ます/です) when ap_acc == 0
                    if w.pos_id == 6 && ap_acc == 0 && w.acc > 0 {
                        ap_acc = prev_len + (w.acc as usize);
                    }
                }
            }
        }

        let pos_id = (w.pos_id as usize).min(10);
        let is_func = matches!(w.pos_id, 5 | 6 | 8 | 9);
        for (km, (mk, dev_flag)) in ms.iter().enumerate() {
            let is_ap_start = cur_ap.is_empty();
            let (kind, onset, mut vow, pal) = ja_mora_to_chimera(mk, is_ap_start, prev_was_nasal);
            let devoiced = *dev_flag
                && kind == JaKind::Cv
                && matches!(vow, "i" | "ɯ")
                && onset.first().is_some_and(|&c| {
                    matches!(c, "p" | "t" | "k" | "s" | "ɕ" | "tɕ" | "ts" | "h" | "ç" | "ɸ")
                });
            if kind == JaKind::Long {
                for pm in moras.iter().rev() {
                    if !pm.vowel.is_empty() {
                        vow = pm.vowel;
                        break;
                    }
                }
            }
            cur_ap.push(moras.len());
            moras.push(JaMora {
                kata: mk.clone(),
                kind,
                onset,
                vowel: vow,
                pal,
                devoiced,
                ap_pos: 0,
                ap_len: 1,
                acc: 0,
                hl: 1,
                downstep: 0,
                pos_id,
                is_func,
                word_end: km + 1 == ms.len(),
                ap_end: false,
                phrase_end: false,
                punct: 0,
                nasal_ipa: "ŋ",
            });
            prev_was_nasal = kind == JaKind::Nasal;
        }
        prev_pos = w.pos_id;
        prev_posg1 = w.posg1_id;
    }

    finalize_ap(&mut moras, &mut cur_ap, ap_acc, &mut downstep);
    if let Some(last) = moras.last_mut() {
        last.phrase_end = true;
        if last.punct == 0 {
            last.punct = if is_q { 3 } else { 2 };
        }
    }
    let mlen = moras.len();
    // Conservative contextual Japanese high-vowel devoicing (medial C_vl + {i, ɯ} + C_vl,
    // preserving the articulatory vowel segment and duration, never deleting it from JLEX).
    // Handles unannotated cases like 美術館 (ビジュツカン) -> tsɯ̥k while avoiding consecutive
    // devoicing and accented single/short nuclei.
    let is_vl_obst = |m: &JaMora| {
        m.kind == JaKind::Cv
            && m.onset.first().is_some_and(|&c| {
                matches!(c, "p" | "t" | "k" | "s" | "ɕ" | "tɕ" | "ts" | "h" | "ç" | "ɸ")
            })
    };
    for i in 0..mlen {
        if !moras[i].devoiced
            && !moras[i].phrase_end
            && moras[i].kind == JaKind::Cv
            && matches!(moras[i].vowel, "i" | "ɯ")
            && is_vl_obst(&moras[i])
            && moras[i].hl != 1
            && moras[i].hl != 2
            && i + 1 < mlen
            && is_vl_obst(&moras[i + 1])
            && (i == 0 || !moras[i - 1].devoiced)
            && !matches!(moras[i + 1].kind, JaKind::Long)
        {
            // Also skip if immediately followed by a long vowel marker
            moras[i].devoiced = true;
        }
    }
    for i in 0..mlen {
        if moras[i].kind == JaKind::Nasal {
            let nxt = if i + 1 < mlen && !moras[i].phrase_end {
                Some(&moras[i + 1])
            } else {
                None
            };
            moras[i].nasal_ipa = ja_nasal_place(nxt);
        }
    }
    moras
}

fn ja_kana_fallback_moras(text: &str, is_q: bool) -> Vec<JaMora> {
    let kata: String = text
        .chars()
        .map(|c| {
            let cp = c as u32;
            if (0x3041..=0x3096).contains(&cp) {
                char::from_u32(cp + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect();
    let ms = ja_parse_pron_moras(&kata);
    let n = ms.len();
    let mut out = Vec::with_capacity(n);
    for (i, (mk, _)) in ms.iter().enumerate() {
        let after_nasal = i > 0 && out.last().is_some_and(|m: &JaMora| m.kind == JaKind::Nasal);
        let (kind, onset, mut vow, pal) = ja_mora_to_chimera(mk, i == 0, after_nasal);
        if kind == JaKind::Long {
            if let Some(prev) = out.last() {
                vow = prev.vowel;
            }
        }
        out.push(JaMora {
            kata: mk.clone(),
            kind,
            onset,
            vowel: vow,
            pal,
            devoiced: false,
            ap_pos: i,
            ap_len: n.max(1),
            acc: 0,
            hl: if i == 0 && n > 1 { 0 } else { 1 },
            downstep: 0,
            pos_id: 0,
            is_func: false,
            word_end: i + 1 == n,
            ap_end: i + 1 == n,
            phrase_end: i + 1 == n,
            punct: if i + 1 == n { if is_q { 3 } else { 2 } } else { 0 },
            nasal_ipa: "ŋ",
        });
    }
    for i in 0..out.len() {
        if out[i].kind == JaKind::Nasal {
            let nxt = out.get(i + 1);
            out[i].nasal_ipa = ja_nasal_place(nxt);
        }
    }
    out
}

fn tokyo_hl_st(m: &JaMora, is_phrase_final: bool, is_q_phrase: bool, prev_m: Option<&JaMora>, female: bool) -> [f64; 3] {
    // Match the exact `CHCJ0002` Irodori-distilled residual scaffold (`ds_step=0.68, hl_scale=0.92`)
    // instead of over-driving the rule-based step function (which sounded robotic/mechanical).
    let ds_step = if female { 0.72 } else { 0.78 };
    let hl_scale = if female { 0.96 } else { 1.04 };
    let ds_off = -ds_step * (m.downstep as f64);
    let base = match m.hl {
        0 => [-1.7, -1.1, 0.2],
        1 => {
            let slope = -0.15 * (m.ap_pos.saturating_sub(1) as f64);
            [1.9 + slope, 1.9 + slope, 1.8 + slope]
        }
        2 => if m.ap_pos == 0 { [2.6, 2.4, 0.7] } else { [2.2, 2.4, 0.6] },
        3 => {
            let drop = -0.16 * (m.ap_pos.saturating_sub(m.acc) as f64);
            if prev_m.is_some_and(|pm| pm.hl == 2) {
                [-0.5 + drop, -1.8 + drop, -2.1 + drop]
            } else {
                [-1.9 + drop, -2.1 + drop, -2.2 + drop]
            }
        }
        _ => [0.5, 0.3, 0.0],
    };
    let mut pts = [
        base[0] * hl_scale + ds_off,
        base[1] * hl_scale + ds_off,
        base[2] * hl_scale + ds_off,
    ];
    if is_phrase_final {
        if is_q_phrase {
            pts[0] += 0.5;
            pts[1] += 2.2;
            pts[2] += 4.4;
        } else if m.kata == "ネ" {
            pts[1] += 0.8;
            pts[2] += 1.8;
        } else if m.kata == "ヨ" {
            pts[0] += 0.3;
            pts[1] += 0.6;
            pts[2] += 0.2;
        }
    }
    pts
}

/// Pure-Rust Japanese neural prosody model (`CHCJ0001`).
#[derive(Clone)]
pub struct JaProsodyModel {
    e_onset: Embed,
    e_vowel: Embed,
    e_kind: Embed,
    e_hl: Embed,
    e_phl: Embed,
    e_nhl: Embed,
    e_pos: Embed,
    e_punct: Embed,
    backbone: ConformerBackbone,
    head_f0: Mlp2,
    head_dur: Mlp2,
    head_pause: Mlp2,
    head_energy: Mlp2,
    head_art12: Mlp2,
    head_onset4: Mlp2,
    art12_max: [f32; 12],
    onset4_max: [f32; 4],
}

impl JaProsodyModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = BinReader::new(bytes);
        if r.read_bytes(8)? != b"CHCJ0001" {
            return Err("invalid CHCJ0001 magic".to_string());
        }
        let d_model = r.u16()? as usize;
        let n_blocks = r.u16()? as usize;
        let n_heads = r.u16()? as usize;
        let kernel = r.u16()? as usize;
        let e_onset = Embed::parse(&mut r)?;
        let e_vowel = Embed::parse(&mut r)?;
        let e_kind = Embed::parse(&mut r)?;
        let e_hl = Embed::parse(&mut r)?;
        let e_phl = Embed::parse(&mut r)?;
        let e_nhl = Embed::parse(&mut r)?;
        let e_pos = Embed::parse(&mut r)?;
        let e_punct = Embed::parse(&mut r)?;
        let backbone = ConformerBackbone::parse(&mut r, d_model, n_blocks, n_heads, kernel)?;
        let head_f0 = Mlp2::parse(&mut r)?;
        let head_dur = Mlp2::parse(&mut r)?;
        let head_pause = Mlp2::parse(&mut r)?;
        let head_energy = Mlp2::parse(&mut r)?;
        let head_art12 = Mlp2::parse(&mut r)?;
        let head_onset4 = Mlp2::parse(&mut r)?;
        let a12 = r.f32_vec(12)?;
        let o4 = r.f32_vec(4)?;
        let mut art12_max = [0.0f32; 12];
        let mut onset4_max = [0.0f32; 4];
        art12_max.copy_from_slice(&a12);
        onset4_max.copy_from_slice(&o4);
        Ok(Self {
            e_onset,
            e_vowel,
            e_kind,
            e_hl,
            e_phl,
            e_nhl,
            e_pos,
            e_punct,
            backbone,
            head_f0,
            head_dur,
            head_pause,
            head_energy,
            head_art12,
            head_onset4,
            art12_max,
            onset4_max,
        })
    }

    /// Plan Japanese text completely in pure Rust (`JLEX0001` kanji/accent + `CHCJ0001` neural prosody).
    pub fn plan_text(
        &self,
        lex: Option<&JaLexicon>,
        text: &str,
        options: &PlanOptions,
    ) -> Option<CjkPlannedSpeech> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let is_q = trimmed.contains('?')
            || trimmed.contains('？')
            || trimmed.trim_end_matches(&['。', '！', '？', '!', '?', ' '][..]).ends_with('か');
        let moras = if let Some(lx) = lex {
            ja_tokens_to_moras(lx.tokenize(trimmed), is_q)
        } else {
            ja_kana_fallback_moras(trimmed, is_q)
        };
        if moras.is_empty() {
            return None;
        }

        let l_len = moras.len();
        let female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
        let default_f0 = if female { 195.0 } else { 115.0 };
        let f0_req = options.f0.unwrap_or(default_f0);
        let f0_base = if f0_req > 40.0 { f0_req } else { default_f0 };
        let req_rate = options.rate.unwrap_or(1.0).clamp(0.5, 2.0);
        // Apply tempo scaling ONCE to explicit segment durations (`ja_opts.rate = Some(1.0)`).
        // Slightly crisper intra-phrase articulation (`0.92x`) balances natural Japanese phrasing pauses
        // so total speaking tempo stays ~163 ms/ch while phrase-internal and punctuation pauses breathe.
        let dur_scale = 0.97 / req_rate;
        let pause_scale = 1.0 / req_rate;

        // Phrase spans
        let mut ph_starts = vec![0usize];
        let mut ph_id = vec![0usize; l_len];
        let mut p_cur = 0usize;
        for (i, m) in moras.iter().enumerate() {
            ph_id[i] = p_cur;
            if m.phrase_end {
                p_cur += 1;
                if i + 1 < l_len {
                    ph_starts.push(i + 1);
                }
            }
        }
        let mut ph_spans = Vec::with_capacity(ph_starts.len());
        for (k, &st) in ph_starts.iter().enumerate() {
            let en = if k + 1 < ph_starts.len() { ph_starts[k + 1] } else { l_len };
            ph_spans.push((st, en));
        }

        let in_dim = self.e_onset.dim
            + self.e_vowel.dim
            + self.e_kind.dim
            + self.e_hl.dim
            + self.e_phl.dim
            + self.e_nhl.dim
            + self.e_pos.dim
            + self.e_punct.dim
            + 18;
        let mut emb = Vec::with_capacity(l_len * in_dim);
        for i in 0..l_len {
            let m = &moras[i];
            let ok = if m.onset.is_empty() {
                "<none>".to_string()
            } else {
                m.onset.concat()
            };
            let vk = if m.vowel.is_empty() { "<none>" } else { m.vowel };
            let hl = m.hl.min(4);
            let phl = if i > 0 { moras[i - 1].hl.min(4) } else { 5 };
            let nhl = if i + 1 < l_len { moras[i + 1].hl.min(4) } else { 5 };

            emb.extend_from_slice(self.e_onset.row(zh_lookup_idx(JA_ONSET_VOCAB, &ok, JA_ONSET_VOCAB.len() - 1)));
            emb.extend_from_slice(self.e_vowel.row(zh_lookup_idx(JA_VOWEL_VOCAB, vk, JA_VOWEL_VOCAB.len() - 1)));
            emb.extend_from_slice(self.e_kind.row(m.kind as usize));
            emb.extend_from_slice(self.e_hl.row(hl));
            emb.extend_from_slice(self.e_phl.row(phl));
            emb.extend_from_slice(self.e_nhl.row(nhl));
            emb.extend_from_slice(self.e_pos.row(m.pos_id.min(10)));
            emb.extend_from_slice(self.e_punct.row(m.punct.min(4)));

            let (st, en) = ph_spans[ph_id[i]];
            let plen = (en - st).max(1) as f32;
            let pos_p = (i - st) as f32;
            let rem_p = ((en - 1) - i) as f32;
            let ap_len = m.ap_len.max(1) as f32;
            let dist_acc = if m.acc > 0 {
                ((m.ap_pos as f32 - (m.acc as f32 - 1.0)) / 6.0).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let nxt_special = if i + 1 < l_len && moras[i + 1].kind != JaKind::Cv { 1.0 } else { 0.0 };
            let cont: [f32; 18] = [
                if female { 1.0 } else { 0.0 },
                if is_q { 1.0 } else { 0.0 },
                if m.devoiced { 1.0 } else { 0.0 },
                if m.is_func { 1.0 } else { 0.0 },
                if m.word_end { 1.0 } else { 0.0 },
                if m.ap_end { 1.0 } else { 0.0 },
                if i == en - 1 { 1.0 } else { 0.0 },
                if m.acc == 0 { 1.0 } else { 0.0 },
                ((m.acc as f32) / ap_len).min(1.0),
                (m.ap_pos as f32) / (ap_len - 1.0).max(1.0),
                (ap_len / 12.0).min(1.0),
                dist_acc,
                ((m.downstep as f32) / 3.0).min(1.0),
                (i as f32) / ((l_len as f32 - 1.0).max(1.0)),
                pos_p / (plen - 1.0).max(1.0),
                (rem_p / 20.0).min(1.0),
                (plen / 30.0).min(1.0),
                nxt_special,
            ];
            emb.extend_from_slice(&cont);
        }

        let d = self.backbone.d;
        let h = self.backbone.forward(&emb, in_dim, l_len);
        let mut hid = vec![0.0f32; d];
        let mut f0_p = vec![[0.0f32; 4]; l_len];
        let mut dur_p = vec![[0.0f32; 2]; l_len];
        let mut p_probs = vec![[0.0f32; 3]; l_len];
        let mut p_dur = vec![0.0f32; l_len];
        let mut en_p = vec![0.0f32; l_len];
        let mut art12_p = vec![[[0.0f32; 12]; 3]; l_len];
        let mut on4_p = vec![[0.0f32; 4]; l_len];

        let mut o4 = [0.0f32; 4];
        let mut o2 = [0.0f32; 2];
        let mut o1 = [0.0f32; 1];
        let mut o36 = [0.0f32; 36];

        for i in 0..l_len {
            let hi = &h[i * d..(i + 1) * d];
            self.head_f0.apply(hi, &mut hid, &mut f0_p[i]);
            self.head_dur.apply(hi, &mut hid, &mut o2);
            dur_p[i] = [0.60 * tanh_f32(o2[0]), 0.60 * tanh_f32(o2[1])];
            self.head_pause.apply(hi, &mut hid, &mut o4);
            let mx = o4[0].max(o4[1]).max(o4[2]);
            let e0 = exp((o4[0] - mx) as f64) as f32;
            let e1 = exp((o4[1] - mx) as f64) as f32;
            let e2 = exp((o4[2] - mx) as f64) as f32;
            let es = (e0 + e1 + e2).max(1e-12);
            p_probs[i] = [e0 / es, e1 / es, e2 / es];
            p_dur[i] = 0.40 * sigmoid_f32(o4[3]);

            self.head_energy.apply(hi, &mut hid, &mut o1);
            en_p[i] = o1[0];

            self.head_art12.apply(hi, &mut hid, &mut o36);
            for pt in 0..3 {
                for c in 0..12 {
                    art12_p[i][pt][c] = tanh_f32(o36[pt * 12 + c]) * self.art12_max[c];
                }
            }
            self.head_onset4.apply(hi, &mut hid, &mut o4);
            for c in 0..4 {
                on4_p[i][c] = tanh_f32(o4[c]) * self.onset4_max[c];
            }
        }

        // Breaks: calibrated to natural Japanese phrasing (~240–340 ms comma, ~400–500 ms
        // mid-utterance sentence period, and a subtle ~110–150 ms breath catch after a
        // major topic/setting particle (`は/が/に`) ONLY inside long unpunctuated spans (>= 22 moras),
        // without artificial phrase-final vowel stretching on the particle).
        let mut breaks: Vec<Option<f64>> = vec![None; l_len];
        let mut internal_break: Vec<bool> = vec![false; l_len];
        for (i, m) in moras.iter().enumerate() {
            if m.phrase_end {
                if m.punct == 1 {
                    breaks[i] = Some((0.17 + 0.28 * (p_dur[i] as f64)).clamp(0.17, 0.26));
                } else if i + 1 < l_len {
                    breaks[i] = Some((0.34 + 0.36 * (p_dur[i] as f64)).clamp(0.35, 0.46));
                } else {
                    breaks[i] = Some(0.15);
                }
            }
        }
        let mut start = 0usize;
        while start < l_len {
            let mut end = start;
            while end < l_len && breaks[end].is_none() {
                end += 1;
            }
            let span_end = end.min(l_len - 1);
            let span_len = span_end - start + 1;
            if span_len >= 22 {
                let mut best_i = None;
                let mut best_sc = 0.0f64;
                for i in (start + 2)..span_end.saturating_sub(6) {
                    if !moras[i].ap_end {
                        continue;
                    }
                    let pb = (p_probs[i][2] + 0.50 * p_probs[i][1] + 2.5 * p_dur[i]) as f64;
                    let is_topic = moras[i].is_func && matches!(moras[i].kata.as_str(), "ハ" | "ガ" | "ニ");
                    if !is_topic && pb < 0.65 {
                        continue;
                    }
                    let topic_bonus = if is_topic {
                        match moras[i].kata.as_str() {
                            "ハ" => 0.45,
                            "ガ" | "ニ" => 0.25,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let eff = pb + topic_bonus;
                    let frac = (i - start + 1) as f64 / (span_len as f64);
                    // Prefer early-to-mid topic/setting boundary (10%..55% into the long clause)
                    let sc = eff * (1.0 - 0.35 * (frac - 0.35).abs());
                    if sc > best_sc && eff >= 0.45 {
                        best_sc = sc;
                        best_i = Some(i);
                    }
                }
                if let Some(bi) = best_i {
                    breaks[bi] = Some((0.08 + 0.16 * (p_dur[bi] as f64)).clamp(0.09, 0.14));
                    internal_break[bi] = true;
                }
            }
            start = span_end + 1;
        }

        let mut ph_ranges = Vec::new();
        let mut p0 = 0usize;
        for i in 0..l_len {
            if breaks[i].is_some() || i == l_len - 1 {
                ph_ranges.push((p0, i + 1, breaks[i].unwrap_or(0.15), moras[i].punct == 3, internal_break[i]));
                p0 = i + 1;
            }
        }

        let mean_m0: f64 = f0_p.iter().map(|f| f[0] as f64).sum::<f64>() / (l_len as f64);
        let mean_df: f64 = dur_p.iter().map(|d| d[1] as f64).sum::<f64>() / (l_len as f64);
        let mean_di: f64 = dur_p.iter().map(|d| d[0] as f64).sum::<f64>() / (l_len as f64);
        let mean_en: f64 = en_p.iter().map(|&e| e as f64).sum::<f64>() / (l_len as f64);

        let a_macro = if female { 1.12 } else { 1.24 };
        let a_local = if female { 1.10 } else { 1.22 };
        let a_dur_f = 0.28f64;
        let a_dur_i = 0.22f64;
        let a_en = 0.16f64;

        let mut all_raw_st: Vec<[f64; 3]> = Vec::with_capacity(l_len);
        for (pi_idx, &(st, en, _, ph_q_punct, _)) in ph_ranges.iter().enumerate() {
            let ph_is_q = ph_q_punct || (is_q && pi_idx == ph_ranges.len() - 1);
            for k in 0..(en - st) {
                let ig = st + k;
                let prev_m = if k > 0 { Some(&moras[ig - 1]) } else { None };
                let base_st = tokyo_hl_st(&moras[ig], k + 1 == en - st, ph_is_q, prev_m, female);
                let m_off = (a_macro * (f0_p[ig][0] as f64 - mean_m0)).clamp(-6.0, 6.4);
                let mut row = [0.0f64; 3];
                for r in 0..3 {
                    let loc = (a_local * (f0_p[ig][1 + r] as f64)).clamp(-3.5, 3.5);
                    row[r] = base_st[r] + m_off + loc;
                }
                all_raw_st.push(row);
            }
        }
        let mean_st: f64 = all_raw_st.iter().flat_map(|r| r.iter()).sum::<f64>() / ((l_len * 3) as f64);

        enum JaMeta {
            None,
            Onset([f32; 4]),
            VoicedMora { st_list: Vec<[f64; 3]>, ph_idx: usize, breath: f64 },
            Nuc { st_list: Vec<[f64; 3]>, ph_idx: usize, breath: f64, art12: [[f32; 12]; 3] },
        }

        let (st_lo, st_hi) = if female { (-7.5, 8.5) } else { (-8.5, 9.5) };
        let get_st = |idx: usize| -> [f64; 3] {
            let r = all_raw_st[idx];
            [
                (r[0] - mean_st).clamp(st_lo, st_hi),
                (r[1] - mean_st).clamp(st_lo, st_hi),
                (r[2] - mean_st).clamp(st_lo, st_hi),
            ]
        };

        let mut phrases: Vec<Phrase> = Vec::with_capacity(ph_ranges.len());
        let mut seg_meta: Vec<JaMeta> = Vec::new();
        let mut m_global = 0usize;

        for (pi_idx, &(st, en, pause_s, ph_q_punct, is_int_brk)) in ph_ranges.iter().enumerate() {
            let n_m = en - st;
            let ph_is_q = ph_q_punct || (is_q && pi_idx == ph_ranges.len() - 1);
            let mut segs: Vec<Segment> = Vec::new();
            let mut words: Vec<String> = Vec::new();
            let mut k = 0usize;
            let mut pending_gem = false;

            while k < n_m {
                let m = &moras[st + k];
                let nxt_m = if k + 1 < n_m { Some(&moras[st + k + 1]) } else { None };
                let pos_frac = if n_m > 1 { (k as f64) / ((n_m - 1) as f64) } else { 0.0 };
                let br_arch = 1.22 - (1.22 - 0.78) * pos_frac;
                let br_en = 1.0 + (a_en * (en_p[m_global] as f64 - mean_en)).clamp(-0.24, 0.26);
                let br_val = if m.hl == 2 {
                    (br_arch * br_en * 1.12).min(1.42)
                } else if m.hl == 3 || m.is_func {
                    (br_arch * br_en * 0.86).max(0.58)
                } else {
                    (br_arch * br_en).clamp(0.58, 1.42)
                };

                if m.kind == JaKind::Sokuon {
                    if nxt_m.is_some_and(|nm| {
                        nm.kind == JaKind::Cv
                            && nm.onset.first().is_some_and(|&c| !matches!(c, "j" | "w" | "ɾ"))
                    }) {
                        pending_gem = true;
                    } else {
                        let mut gs = Segment::new("ʔ");
                        gs.dur = Some(0.065);
                        segs.push(gs);
                        seg_meta.push(JaMeta::None);
                    }
                    k += 1;
                    m_global += 1;
                    continue;
                }

                if m.kind == JaKind::Long {
                    let v_ipa = if m.vowel.is_empty() { "a" } else { m.vowel };
                    let mut vs = Segment::new(v_ipa);
                    vs.dur = Some(0.094);
                    vs.stress = Some(1);
                    segs.push(vs);
                    seg_meta.push(JaMeta::Nuc {
                        st_list: vec![get_st(m_global)],
                        ph_idx: pi_idx,
                        breath: br_val,
                        art12: art12_p[m_global],
                    });
                    k += 1;
                    m_global += 1;
                    continue;
                }

                if m.kind == JaKind::Nasal {
                    let rhy_n = exp((a_dur_f * (dur_p[m_global][1] as f64 - mean_df)).clamp(-0.18, 0.22));
                    let dur_n = (0.082 * rhy_n * if k + 1 == n_m { 1.12 } else { 1.0 }).clamp(0.060, 0.125);
                    let mut ns = Segment::new(m.nasal_ipa);
                    ns.dur = Some(dur_n);
                    if m.word_end {
                        ns.word_end = Some(true);
                    }
                    segs.push(ns);
                    seg_meta.push(JaMeta::VoicedMora {
                        st_list: vec![get_st(m_global)],
                        ph_idx: pi_idx,
                        breath: br_val * 0.92,
                    });
                    k += 1;
                    m_global += 1;
                    continue;
                }

                let mut kk = k + 1;
                while kk < n_m && moras[st + kk].kind == JaKind::Long {
                    kk += 1;
                }
                let n_long = kk - (k + 1);
                let v_ipa = if m.vowel.is_empty() { "a" } else { m.vowel };
                let on_mul = exp((a_dur_i * (dur_p[m_global][0] as f64 - mean_di)).clamp(-0.20, 0.22));

                for (oi, &raw_c) in m.onset.iter().enumerate() {
                    let is_first_c = oi == 0;
                    let is_yoon_j = oi == 1 && raw_c == "j";
                    let (c_ipa, force_pal) = if raw_c == "ɲ" { ("n", true) } else { (raw_c, false) };

                    if is_first_c && pending_gem {
                        if matches!(c_ipa, "tɕ" | "ts") {
                            let mut ts = Segment::new("t");
                            ts.dur = Some(0.088);
                            ts.aspirated = Some(false);
                            segs.push(ts);
                            seg_meta.push(JaMeta::None);
                            let mut af = Segment::new(c_ipa);
                            af.dur = Some(0.084);
                            segs.push(af);
                            seg_meta.push(JaMeta::None);
                        } else if matches!(c_ipa, "p" | "t" | "k") {
                            let mut gs = Segment::new(c_ipa);
                            gs.dur = Some(0.142);
                            gs.aspirated = Some(true);
                            gs.short_ramp = Some(true);
                            gs.vot = Some(match c_ipa {
                                "p" => 0.015,
                                "t" => 0.018,
                                _ => 0.025,
                            });
                            if m.pal {
                                gs.palatalized = Some(true);
                            }
                            segs.push(gs);
                            seg_meta.push(JaMeta::None);
                        } else if matches!(c_ipa, "s" | "ɕ" | "h" | "ç" | "ɸ") {
                            let mut gs = Segment::new(c_ipa);
                            gs.dur = Some(0.150);
                            segs.push(gs);
                            seg_meta.push(JaMeta::None);
                        } else {
                            let mut gs = Segment::new(c_ipa);
                            gs.dur = Some(0.142);
                            segs.push(gs);
                            seg_meta.push(JaMeta::None);
                        }
                        pending_gem = false;
                        continue;
                    }

                    let mut seg = Segment::new(c_ipa);
                    let d0 = if is_yoon_j {
                        0.048
                    } else {
                        match c_ipa {
                            "p" | "t" | "k" => {
                                seg.aspirated = Some(true);
                                seg.short_ramp = Some(true);
                                seg.vot = Some(match c_ipa {
                                    "p" => 0.015,
                                    "t" => 0.018,
                                    _ => 0.025,
                                });
                                0.058
                            }
                            "b" | "g" => 0.068,
                            "d" => 0.074,
                            "tɕ" | "ts" => 0.088,
                            "dʑ" | "dz" => 0.072,
                            "s" => 0.074,
                            "ɕ" => 0.078,
                            "h" | "ç" => 0.062,
                            "ɸ" => 0.074,
                            "z" | "v" => 0.064,
                            "m" | "n" | "ɲ" => 0.058,
                            "ɾ" => 0.025,
                            _ => 0.040,
                        }
                    };
                    if is_first_c && (m.pal || force_pal || (c_ipa == "ɾ" && v_ipa == "i")) {
                        seg.palatalized = Some(true);
                    }
                    seg.dur = Some(if c_ipa == "ɾ" {
                        (d0 * on_mul).clamp(0.022, 0.031)
                    } else {
                        (d0 * on_mul).clamp(0.028, 0.115)
                    });
                    segs.push(seg);
                    seg_meta.push(if is_first_c { JaMeta::Onset(on4_p[m_global]) } else { JaMeta::None });
                }

                let last_idx = kk - 1;
                let is_last = last_idx == n_m - 1;
                let is_ap_end = moras[st + last_idx].ap_end;
                let next_is_sokuon = kk < n_m && moras[st + kk].kind == JaKind::Sokuon;
                let rhy_mul = exp((a_dur_f * (dur_p[m_global][1] as f64 - mean_df)).clamp(-0.20, 0.24));

                let v_dur = if n_long > 0 {
                    let mut vd = (0.092 + 0.094 * (n_long as f64)) * (0.5 + 0.5 * rhy_mul);
                    if is_last {
                        vd *= 1.10;
                    }
                    vd.clamp(0.160, 0.30)
                } else if m.devoiced {
                    (0.044 * rhy_mul).clamp(0.034, 0.062)
                } else {
                    let mut vd = 0.096 * rhy_mul;
                    if next_is_sokuon {
                        if !m.onset.is_empty() {
                            vd *= 0.80;
                        }
                    } else if is_last && !is_int_brk {
                        vd *= if pi_idx + 1 < ph_ranges.len() { 1.09 } else { 1.14 };
                    } else if is_last || is_ap_end {
                        vd *= 1.04;
                    }
                    if m.onset.is_empty() {
                        vd = vd.max(if next_is_sokuon { 0.088 } else { 0.082 });
                    }
                    vd.clamp(0.066, 0.160)
                };

                let mut vseg = Segment::new(v_ipa);
                vseg.dur = Some(v_dur);
                vseg.stress = Some(if m.devoiced || m.hl == 0 || m.hl == 3 { 0 } else { 1 });
                if moras[st + last_idx].word_end || is_last {
                    vseg.word_end = Some(true);
                }
                segs.push(vseg);

                let st_list: Vec<[f64; 3]> = (0..=n_long).map(|li| get_st(m_global + li)).collect();
                seg_meta.push(JaMeta::Nuc {
                    st_list,
                    ph_idx: pi_idx,
                    breath: br_val * if m.devoiced { 0.86 } else { 1.0 },
                    art12: art12_p[m_global],
                });

                let mut w_str = m.kata.clone();
                for li in 0..n_long {
                    w_str.push_str(&moras[st + k + 1 + li].kata);
                }
                words.push(w_str);
                m_global += 1 + n_long;
                k = kk;
            }
            for seg in &mut segs {
                if let Some(d) = seg.dur {
                    seg.dur = Some((d * dur_scale).max(0.022));
                }
            }
            phrases.push(Phrase {
                segments: segs,
                intonation: if ph_is_q { Intonation::Question } else { Intonation::Statement },
                pause: (pause_s * pause_scale).max(0.04),
                words,
            });
        }

        let mut ja_opts = options.clone();
        ja_opts.english_speech = false;
        ja_opts.f0 = Some(f0_base);
        // CRITICAL: `seg.dur` already carries `dur_scale = 1.0 / req_rate`; pass `1.0` here so
        // `planner.rs` never divides Japanese segment durations a second time!
        ja_opts.rate = Some(1.0);
        let p_in: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput {
                segments: p.segments.clone(),
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect();
        let mut plan = plan_phrases(&p_in, &ja_opts);

        let mut raw_knots: Vec<(f64, f64, usize)> = Vec::new();
        let mut bspans: Vec<[f64; 3]> = Vec::new();
        let mut ssplines: Vec<ExternalSegSpline> = Vec::new();
        let n_p = plan.segments.len().min(seg_meta.len());

        for i in 0..n_p {
            match &seg_meta[i] {
                JaMeta::None => {}
                JaMeta::Onset(on4) => {
                    if on4.iter().map(|x| x.abs()).fold(0.0f32, f32::max) > 0.03 {
                        let mut d4 = [0.0f64; 4];
                        for j in 0..4 {
                            if on4[j].abs() > 0.025 {
                                d4[j] = on4[j] as f64;
                            }
                        }
                        ssplines.push(ExternalSegSpline {
                            seg_idx: i,
                            d_on: [0.0; 8],
                            d_mid: [0.0; 8],
                            d_off: [0.0; 8],
                            d_on_ext: Some(d4),
                            d_mid_ext: Some(d4),
                            d_off_ext: Some(d4),
                            allow_consonant: true,
                        });
                    }
                }
                JaMeta::VoicedMora { st_list, ph_idx, breath } => {
                    let t0_s = plan.segments[i].t0;
                    let t1_s = plan.segments[i].t1;
                    let dur = t1_s - t0_s;
                    if dur > 0.008 {
                        let nm = st_list.len().max(1) as f64;
                        for (mi, &[st0, st1, st2]) in st_list.iter().enumerate() {
                            let sub_t0 = t0_s + (mi as f64 / nm) * dur;
                            let sub_d = dur / nm;
                            for &(fr, st_v) in &[
                                (0.12, st0),
                                (0.32, 0.5 * (st0 + st1)),
                                (0.52, st1),
                                (0.72, 0.5 * (st1 + st2)),
                                (0.90, st2),
                            ] {
                                raw_knots.push((sub_t0 + fr * sub_d, st_v, *ph_idx));
                            }
                        }
                        bspans.push([t0_s, t1_s, *breath]);
                    }
                }
                JaMeta::Nuc { st_list, ph_idx, breath, art12 } => {
                    let t0_s = plan.segments[i].t0;
                    let t1_s = plan.segments[i].t1;
                    let dur = t1_s - t0_s;
                    if dur > 0.008 {
                        let nm = st_list.len().max(1) as f64;
                        for (mi, &[st0, st1, st2]) in st_list.iter().enumerate() {
                            let sub_t0 = t0_s + (mi as f64 / nm) * dur;
                            let sub_d = dur / nm;
                            for &(fr, st_v) in &[
                                (0.12, st0),
                                (0.32, 0.5 * (st0 + st1)),
                                (0.52, st1),
                                (0.72, 0.5 * (st1 + st2)),
                                (0.90, st2),
                            ] {
                                raw_knots.push((sub_t0 + fr * sub_d, st_v, *ph_idx));
                            }
                        }
                        bspans.push([t0_s, t1_s, *breath]);

                        let mut sp8 = [[0.0f64; 8]; 3];
                        let mut sp4 = [[0.0f64; 4]; 3];
                        let mut mx = 0.0f64;
                        for r in 0..3 {
                            for c in 0..8 {
                                let v = art12[r][c] as f64;
                                if v.abs() >= 0.025 {
                                    sp8[r][c] = v;
                                    mx = mx.max(v.abs());
                                }
                            }
                            for c in 0..4 {
                                let v = art12[r][8 + c] as f64;
                                if v.abs() >= 0.025 {
                                    sp4[r][c] = v;
                                    mx = mx.max(v.abs());
                                }
                            }
                        }
                        if mx > 1e-4 {
                            ssplines.push(ExternalSegSpline {
                                seg_idx: i,
                                d_on: sp8[0],
                                d_mid: sp8[1],
                                d_off: sp8[2],
                                d_on_ext: Some(sp4[0]),
                                d_mid_ext: Some(sp4[1]),
                                d_off_ext: Some(sp4[2]),
                                allow_consonant: false,
                            });
                        }
                    }
                }
            }
        }

        let sm_w = 0.08f64;
        let mut f0_knots: Vec<[f64; 2]> = Vec::with_capacity(raw_knots.len() + 1);
        for (i, &(t_i, st_i, ph_i)) in raw_knots.iter().enumerate() {
            let w_c = 1.0 - 2.0 * sm_w;
            let mut w_s = w_c;
            let mut v_s = w_c * st_i;
            if i > 0 && raw_knots[i - 1].2 == ph_i {
                w_s += sm_w;
                v_s += sm_w * raw_knots[i - 1].1;
            }
            if i + 1 < raw_knots.len() && raw_knots[i + 1].2 == ph_i {
                w_s += sm_w;
                v_s += sm_w * raw_knots[i + 1].1;
            }
            let kf = f0_base * pow(2.0, (v_s / w_s) / 12.0);
            if f0_knots.last().is_none_or(|prev| t_i > prev[0] + 0.008) {
                f0_knots.push([t_i, kf]);
            }
        }
        // Hold final pitch past release so score.blend(F0) never snaps back to f0_base,
        // with a gentle declarative tail relaxation on non-questions for a natural Japanese ending.
        if let Some(&[_, last_hz]) = f0_knots.last() {
            let tail_hz = if is_q { last_hz } else { last_hz * pow(2.0, -0.65 / 12.0) };
            f0_knots.push([plan.end + 0.35, tail_hz]);
        }

        let ov = ExternalProsodyOverride {
            f0_knots: if f0_knots.len() >= 2 { Some(f0_knots) } else { None },
            f0_strength: Some(7.5),
            seg_splines: if ssplines.is_empty() { None } else { Some(ssplines) },
            end_br: Some(0.48),
            has_q: is_q,
            breath_spans: if bspans.is_empty() { None } else { Some(bspans) },
            ..Default::default()
        };
        apply_external_override(&mut plan, &ov);
        apply_ja_articulatory_polish(&mut plan);
        plan.cavity_spans = build_ja_cavity_spans_from_plan(&plan, f0_base);

        Some(CjkPlannedSpeech {
            phrases,
            plan,
            profile_patch: None,
            body_mix: None,
            model: "prosody-ja.chcj:v2".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gunzip(path: &str) -> Option<Vec<u8>> {
        let gz = std::fs::read(path).ok()?;
        let mut dec = flate2::read::GzDecoder::new(&gz[..]);
        let mut out = Vec::new();
        std::io::Read::read_to_end(&mut dec, &mut out).ok()?;
        Some(out)
    }

    #[test]
    fn pure_rust_zh_and_ja_neural_prosody_plan_real_assets() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zh_bytes = gunzip(&root.join("web/public/data/prosody-zh.chcz.gz").to_string_lossy());
        let zh_dict = gunzip(&root.join("web/public/data/mandarin.txt.gz").to_string_lossy());
        if let (Some(zb), Some(zd)) = (zh_bytes, zh_dict) {
            let mut lex = MandarinLexicon::new();
            lex.load(&String::from_utf8_lossy(&zd));
            let model = ZhProsodyModel::from_bytes(&zb).expect("parse CHCZ0001");
            let opts = PlanOptions {
                body: BodyMix::new(1.0, 0.0),
                f0: Some(168.0),
                rate: Some(1.0),
                english_speech: false,
                ..Default::default()
            };
            let res = model.plan_text(&lex, "你好，听得见吗？", &opts, true).expect("plan ZH");
            assert_eq!(res.phrases.len(), 2);
            assert!(res.plan.end > 1.0 && res.plan.end < 4.0, "end={}", res.plan.end);
            assert!(res.profile_patch.is_some());
            assert!(res.body_mix.is_some());
            // Verify final question particle 吗 rises cleanly above baseline instead of sagging < 150 Hz
            let f0_gs: Vec<f64> = res
                .plan
                .gestures
                .iter()
                .filter_map(|g| g.targets.get(crate::control::score::ControlKey::F0))
                .collect();
            assert!(f0_gs.len() >= 10);
            let tail_f0 = *f0_gs.last().unwrap();
            assert!(tail_f0 > 180.0, "expected bright question rise on 吗？, got {tail_f0:.1} Hz");
        }

        let ja_bytes = gunzip(&root.join("web/public/data/prosody-ja.chcj.gz").to_string_lossy());
        let ja_lex_b = gunzip(&root.join("web/public/data/ja-lexicon.bin.gz").to_string_lossy());
        if let (Some(jb), Some(jlb)) = (ja_bytes, ja_lex_b) {
            let jlex = JaLexicon::from_bytes(&jlb).expect("parse JLEX0001");
            let jmod = JaProsodyModel::from_bytes(&jb).expect("parse CHCJ0001");
            let opts = PlanOptions {
                body: BodyMix::new(1.0, 0.0),
                f0: Some(168.0),
                rate: Some(1.0),
                english_speech: false,
                ..Default::default()
            };
            for sent in ["こんにちは、聞こえますか？", "今日はいい天気ですね。", "海辺で貝殻を売っています。"] {
                let res = jmod.plan_text(Some(&jlex), sent, &opts).expect("plan JA");
                assert!(!res.phrases.is_empty());
                assert!(res.plan.end > 0.8 && res.plan.end < 5.0, "{sent}: end={}", res.plan.end);
            }

            // Round 2 regression checks: 一口/九時 splits, contextual devoicing, no rate
            // double-division, crisp short-ramp VOT, velar seal, tap contact, and tail F0 hold.
            let m_bite = ja_tokens_to_moras(jlex.tokenize("一口食べるだけで笑顔になります。"), false);
            assert!(
                m_bite.iter().take(4).map(|m| m.kata.as_str()).collect::<Vec<_>>() == ["ヒ", "ト", "ク", "チ"],
                "一口 should read ヒトクチ"
            );
            let m_hill = ja_tokens_to_moras(
                vec![
                    JaWordTok { surface: "一".into(), pron: "イチ".into(), pos_id: 1, posg1_id: 6, acc: 2, mora_sz: 2, chain: 3 },
                    JaWordTok { surface: "口".into(), pron: "クチ".into(), pos_id: 1, posg1_id: 5, acc: 0, mora_sz: 2, chain: 3 },
                    JaWordTok { surface: "坂".into(), pron: "サカ".into(), pos_id: 1, posg1_id: 1, acc: 2, mora_sz: 2, chain: 0 },
                ],
                false,
            );
            assert!(
                m_hill.iter().take(2).map(|m| m.kata.as_str()).collect::<Vec<_>>() == ["イ", "チ"],
                "一+口+坂 must not trigger ヒトクチ rewrite"
            );
            let m_nine = ja_tokens_to_moras(jlex.tokenize("九時まで家にいます。"), false);
            assert!(
                m_nine.iter().take(2).map(|m| m.kata.as_str()).collect::<Vec<_>>() == ["ク", "ジ"],
                "九時 should read クジ"
            );
            let m_mus = ja_tokens_to_moras(jlex.tokenize("週末に美術館へ一緒に行きませんか？"), true);
            let tsu = m_mus
                .windows(2)
                .find(|w| w[0].kata == "ツ" && w[1].kata == "カ")
                .map(|w| &w[0])
                .expect("ツ before カ in 美術館");
            assert!(tsu.devoiced && tsu.vowel == "ɯ", "ツ in 美術館 should keep ɯ and mark devoiced");

            let r_art = jmod.plan_text(Some(&jlex), "春になると、川沿いの桜が一斉に咲き始めます。", &opts).expect("plan ja04");
            let tap_seg = r_art.plan.segments.iter().find(|s| s.ipa == "ɾ").expect("ɾ segment");
            assert!((tap_seg.t1 - tap_seg.t0) >= 0.023, "ɾ double-divided: {}", tap_seg.t1 - tap_seg.t0);
            let k_seg = r_art.plan.segments.iter().find(|s| s.ipa == "k").expect("k segment");
            assert!((k_seg.t1 - k_seg.t0) >= 0.050, "k double-divided: {}", k_seg.t1 - k_seg.t0);
            let orig_k = r_art.phrases.iter().flat_map(|p| &p.segments).find(|s| s.ipa == "k").expect("phrase k");
            assert_eq!(orig_k.short_ramp, Some(true));
            assert!(orig_k.vot.unwrap_or(1.0) <= 0.026);
            let tap_g = r_art.plan.gestures.iter().find(|g| g.label_str() == "ɾ").expect("ɾ gesture");
            let tap_tby = tap_g.targets.get(crate::anatomy::human::ArticKey::TtY).unwrap_or(0.0);
            assert!((9.36..=9.44).contains(&tap_tby), "tap TtY={tap_tby}");
            let k_g = r_art.plan.gestures.iter().find(|g| g.label_str() == "k").expect("k gesture");
            assert!(k_g.targets.get(crate::anatomy::human::ArticKey::TbY).unwrap_or(0.0) >= 8.45);
            // Verify 15-ch JA phoneme spans give unique zero-collision codes for g/d/ɾ/b/m/n/ɕ/ts/tɕ/dʑ/ɸ/ɯ
            let ja_sp = build_ja_cavity_spans_from_plan(&r_art.plan, 168.0);
            assert_eq!(ja_sp.len(), r_art.plan.segments.len());
            let code_of = |p: &str| {
                let id = JA_CAV_PHONES.iter().position(|&x| x == p).expect(p);
                (0..6).map(|b| if ((id >> b) & 1) != 0 { 1i8 } else { -1i8 }).collect::<Vec<_>>()
            };
            let distinct = ["g", "d", "ɾ", "b", "m", "n", "ɕ", "ts", "tɕ", "dʑ", "ɸ", "ɯ"];
            let mut seen = std::collections::HashSet::new();
            for p in distinct {
                assert!(seen.insert(code_of(p)), "collision on JA phone {p}");
            }
            let max_f0_t = r_art
                .plan
                .gestures
                .iter()
                .filter(|g| g.targets.get(crate::control::score::ControlKey::F0).is_some())
                .map(|g| g.t1)
                .fold(0.0f64, f64::max);
            assert!(max_f0_t > r_art.plan.end + 0.25, "expected JA tail F0 hold past plan.end");
        }
    }
}
