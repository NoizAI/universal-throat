//! Pure-Rust Neural English G2P (`CHGP0001`): compact 2-layer BiGRU encoder +
//! dot-attention GRU decoder trained purely on CMUdict (`public/data/cmudict.txt.gz`).
//! Runs off the audio thread only on OOV words missing from the dictionary and
//! regular morphological rules (~0.1 ms/word, ~450 KB int8 gzipped).

use crate::math::{exp, sqrt, tanh};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp((-x) as f64) as f32)
}

#[inline]
fn tanh_f32(x: f32) -> f32 {
    tanh(x as f64) as f32
}

#[derive(Debug)]
struct QMat {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl QMat {
    fn row(&self, r: usize) -> Vec<f32> {
        let s = self.scales[r];
        let base = r * self.cols;
        self.data[base..base + self.cols].iter().map(|&v| v as f32 * s).collect()
    }

    fn matvec_add(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for r in 0..self.rows {
            let base = r * self.cols;
            let row = &self.data[base..base + self.cols];
            let mut acc = 0.0f32;
            for c in 0..self.cols {
                acc += row[c] as f32 * x[c];
            }
            let b = bias.map_or(0.0, |bv| bv[r]);
            out[r] = acc * self.scales[r] + b;
        }
    }
}

#[derive(Debug)]
struct GruWeights {
    hid: usize,
    w_ih: QMat,
    w_hh: QMat,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

impl GruWeights {
    fn step(&self, x: &[f32], h: &mut [f32], gi: &mut [f32], gh: &mut [f32]) {
        let hid = self.hid;
        self.w_ih.matvec_add(x, Some(&self.b_ih), gi);
        self.w_hh.matvec_add(h, Some(&self.b_hh), gh);
        for k in 0..hid {
            let r = sigmoid_f32(gi[k] + gh[k]);
            let z = sigmoid_f32(gi[hid + k] + gh[hid + k]);
            let n = tanh_f32(gi[2 * hid + k] + r * gh[2 * hid + k]);
            h[k] = (1.0 - z) * n + z * h[k];
        }
    }
}

#[derive(Debug)]
pub struct NeuralG2P {
    n_chars: usize,
    n_phones: usize,
    emb_dim: usize,
    enc_hid: usize,
    dec_hid: usize,
    phones: Vec<String>,
    char_emb: QMat,
    ph_emb: QMat,
    enc1_fwd: GruWeights,
    enc1_rev: GruWeights,
    enc2_fwd: GruWeights,
    enc2_rev: GruWeights,
    enc_ln_w: Vec<f32>,
    enc_ln_b: Vec<f32>,
    enc_proj_k_w: QMat,
    enc_proj_k_b: Vec<f32>,
    dec_cell: GruWeights,
    dec_q_w: QMat,
    out_proj_w: QMat,
    out_proj_b: Vec<f32>,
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
            return Err(format!("CHGP truncated at {} (need {n}, len {})", self.pos, self.buf.len()));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn fvec(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn qmat(&mut self) -> Result<QMat, String> {
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        let sb = self.take(rows * 4)?;
        let mut scales = Vec::with_capacity(rows);
        for chunk in sb.chunks_exact(4) {
            scales.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let db = self.take(rows * cols)?;
        let data: Vec<i8> = db.iter().map(|&u| u as i8).collect();
        Ok(QMat { rows, cols, scales, data })
    }

    fn gru(&mut self, hid: usize) -> Result<GruWeights, String> {
        let w_ih = self.qmat()?;
        let w_hh = self.qmat()?;
        let b_ih = self.fvec()?;
        let b_hh = self.fvec()?;
        Ok(GruWeights { hid, w_ih, w_hh, b_ih, b_hh })
    }
}

fn char_id(b: u8) -> Option<usize> {
    match b {
        b'a'..=b'z' => Some(3 + (b - b'a') as usize),
        b'\'' => Some(29),
        b'-' => Some(30),
        _ => None,
    }
}

impl NeuralG2P {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let magic = r.take(8)?;
        if magic != b"CHGP0001" {
            return Err(format!("bad CHGP magic: {:?}", magic));
        }
        let n_chars = r.u32()? as usize;
        let n_phones = r.u32()? as usize;
        let emb_dim = r.u32()? as usize;
        let enc_hid = r.u32()? as usize;
        let dec_hid = r.u32()? as usize;
        let vocab_len = r.u32()? as usize;
        let vocab_bytes = r.take(vocab_len)?;
        let vocab_str = std::str::from_utf8(vocab_bytes).map_err(|e| format!("CHGP vocab utf8: {e}"))?;
        let phones: Vec<String> = vocab_str.split('\n').map(String::from).collect();
        if phones.len() != n_phones {
            return Err(format!("CHGP vocab len mismatch: {} != {n_phones}", phones.len()));
        }
        let char_emb = r.qmat()?;
        let ph_emb = r.qmat()?;
        let enc1_fwd = r.gru(enc_hid)?;
        let enc1_rev = r.gru(enc_hid)?;
        let enc2_fwd = r.gru(enc_hid)?;
        let enc2_rev = r.gru(enc_hid)?;
        let enc_ln_w = r.fvec()?;
        let enc_ln_b = r.fvec()?;
        let enc_proj_k_w = r.qmat()?;
        let enc_proj_k_b = r.fvec()?;
        let dec_cell = r.gru(dec_hid)?;
        let dec_q_w = r.qmat()?;
        let out_proj_w = r.qmat()?;
        let out_proj_b = r.fvec()?;
        Ok(Self {
            n_chars,
            n_phones,
            emb_dim,
            enc_hid,
            dec_hid,
            phones,
            char_emb,
            ph_emb,
            enc1_fwd,
            enc1_rev,
            enc2_fwd,
            enc2_rev,
            enc_ln_w,
            enc_ln_b,
            enc_proj_k_w,
            enc_proj_k_b,
            dec_cell,
            dec_q_w,
            out_proj_w,
            out_proj_b,
        })
    }

    /// Predict an ARPAbet phoneme string (e.g. `"K AH0 L IY1 JH IY0 AH0 M"`) for a lowercase
    /// ASCII word, returning `None` if the word contains unsupported characters or decodes empty.
    pub fn predict_arpabet(&self, word: &str) -> Option<String> {
        let len = word.len();
        if len == 0 || len > 32 {
            return None;
        }
        let mut ids = Vec::with_capacity(len);
        for b in word.bytes() {
            let id = char_id(b)?;
            if id >= self.n_chars {
                return None;
            }
            ids.push(id);
        }
        let h_dim = self.enc_hid;
        let bi_dim = 2 * h_dim;
        let d_dim = self.dec_hid;

        // 1. Char embeddings
        let embs: Vec<Vec<f32>> = ids.iter().map(|&id| self.char_emb.row(id)).collect();

        // 2. Encoder BiGRU layer 1
        let mut h1 = vec![vec![0.0f32; bi_dim]; len];
        let mut hf = vec![0.0f32; h_dim];
        let mut hr = vec![0.0f32; h_dim];
        let mut gi = vec![0.0f32; 3 * h_dim];
        let mut gh = vec![0.0f32; 3 * h_dim];
        for t in 0..len {
            self.enc1_fwd.step(&embs[t], &mut hf, &mut gi, &mut gh);
            h1[t][..h_dim].copy_from_slice(&hf);
        }
        for t in (0..len).rev() {
            self.enc1_rev.step(&embs[t], &mut hr, &mut gi, &mut gh);
            h1[t][h_dim..].copy_from_slice(&hr);
        }

        // 3. Encoder BiGRU layer 2
        let mut enc = vec![vec![0.0f32; bi_dim]; len];
        hf.fill(0.0);
        hr.fill(0.0);
        for t in 0..len {
            self.enc2_fwd.step(&h1[t], &mut hf, &mut gi, &mut gh);
            enc[t][..h_dim].copy_from_slice(&hf);
        }
        for t in (0..len).rev() {
            self.enc2_rev.step(&h1[t], &mut hr, &mut gi, &mut gh);
            enc[t][h_dim..].copy_from_slice(&hr);
        }

        // Initial decoder hidden state = concat(last fwd, last rev)
        let mut dec_h = vec![0.0f32; d_dim];
        dec_h[..h_dim].copy_from_slice(&hf);
        dec_h[h_dim..bi_dim].copy_from_slice(&hr);

        // Residual + LayerNorm + Key projection
        let mut keys = vec![vec![0.0f32; d_dim]; len];
        for t in 0..len {
            let mut mean = 0.0f32;
            for k in 0..bi_dim {
                enc[t][k] += h1[t][k];
                mean += enc[t][k];
            }
            mean /= bi_dim as f32;
            let mut var = 0.0f32;
            for k in 0..bi_dim {
                let d = enc[t][k] - mean;
                var += d * d;
            }
            let inv_std = 1.0 / sqrt((var / bi_dim as f32 + 1e-5) as f64) as f32;
            for k in 0..bi_dim {
                enc[t][k] = (enc[t][k] - mean) * inv_std * self.enc_ln_w[k] + self.enc_ln_b[k];
            }
            self.enc_proj_k_w.matvec_add(&enc[t], Some(&self.enc_proj_k_b), &mut keys[t]);
        }

        // 4. Autoregressive greedy decoding with dot-product attention
        let scale = 1.0 / sqrt(d_dim as f64) as f32;
        let mut cur_id = 1usize; // <bos>
        let mut q = vec![0.0f32; d_dim];
        let mut scores = vec![0.0f32; len];
        let mut ctx = vec![0.0f32; bi_dim];
        let mut dec_in = vec![0.0f32; self.emb_dim + bi_dim];
        let mut d_gi = vec![0.0f32; 3 * d_dim];
        let mut d_gh = vec![0.0f32; 3 * d_dim];
        let mut out_in = vec![0.0f32; d_dim + bi_dim];
        let mut logits = vec![0.0f32; self.n_phones];
        let max_len = (len * 2 + 4).min(36);
        let mut result: Vec<&str> = Vec::with_capacity(max_len);

        for _ in 0..max_len {
            self.dec_q_w.matvec_add(&dec_h, None, &mut q);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..len {
                let mut dot = 0.0f32;
                let kt = &keys[t];
                for k in 0..d_dim {
                    dot += q[k] * kt[k];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for t in 0..len {
                let e = exp((scores[t] - max_s) as f64) as f32;
                scores[t] = e;
                sum_e += e;
            }
            ctx.fill(0.0);
            let inv_sum = 1.0 / sum_e.max(1e-12);
            for t in 0..len {
                let w = scores[t] * inv_sum;
                let et = &enc[t];
                for k in 0..bi_dim {
                    ctx[k] += w * et[k];
                }
            }
            let p_emb = self.ph_emb.row(cur_id);
            dec_in[..self.emb_dim].copy_from_slice(&p_emb);
            dec_in[self.emb_dim..].copy_from_slice(&ctx);
            self.dec_cell.step(&dec_in, &mut dec_h, &mut d_gi, &mut d_gh);

            out_in[..d_dim].copy_from_slice(&dec_h);
            out_in[d_dim..].copy_from_slice(&ctx);
            self.out_proj_w.matvec_add(&out_in, Some(&self.out_proj_b), &mut logits);

            let mut best_id = 2usize;
            let mut best_v = f32::NEG_INFINITY;
            for (k, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = k;
                }
            }
            if best_id == 2 {
                break; // <eos>
            }
            if best_id >= 3 {
                result.push(self.phones[best_id].as_str());
            }
            cur_id = best_id;
        }

        if result.is_empty() {
            None
        } else {
            Some(result.join(" "))
        }
    }
}
