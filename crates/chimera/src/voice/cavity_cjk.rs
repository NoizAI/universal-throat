//! Per-Language Low-Rank Acoustic Cavity Adapter (`CHCL0003`) for Mandarin (`lang=1`) and
//! Japanese (`lang=2`) over the frozen `CHCV0008` backbone (`S1 + RFM + SymVocos`).
//!
//! When `cavity_lang == 0` (English Neutral, all 5 `EMOF0001` emotions, Singing), `ChclWeights` is
//! never consulted — English output remains 100.000% bit-identical.

use super::{f16_to_f32, Reader};
use super::N_MELS;

pub const CHCL_MAGIC: &[u8; 8] = b"CHCL0003";
const CHCL2_MAGIC: &[u8; 8] = b"CHCL0002";
const CHRF_MAGIC: &[u8; 8] = b"CHRF0001";
const CHVS_MAGIC: &[u8; 8] = b"CHVS0001";

const FLAG_HAS_S1: u32 = 1 << 0;
const FLAG_HAS_RFM: u32 = 1 << 1;
const FLAG_HAS_S2: u32 = 1 << 2;
const FLAG_APPLY_DEFOG: u32 = 1 << 3;

const N_BINS_24: usize = 513;

fn read_f16_vec(r: &mut Reader<'_>, n: usize) -> Result<Vec<f32>, String> {
    let raw = r.take(n * 2)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        out.push(f16_to_f32(bits));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub(crate) struct LoRaPair {
    pub(crate) n_langs: usize,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) rank: usize,
    /// `[n_langs, rank, in_dim]`
    pub(crate) a: Vec<f32>,
    /// `[n_langs, out_dim, rank]`
    pub(crate) b: Vec<f32>,
}

impl LoRaPair {
    fn parse(r: &mut Reader<'_>, n_langs: usize, in_dim: usize, out_dim: usize, rank: usize) -> Result<Self, String> {
        let a = read_f16_vec(r, n_langs * rank * in_dim)?;
        let b = read_f16_vec(r, n_langs * out_dim * rank)?;
        Ok(Self { n_langs, in_dim, out_dim, rank, a, b })
    }

    /// Permute `A`'s input axis from PyTorch `Conv1d` `[in_ch, k]` to Rust `Conv1dW` `[k, in_ch]`.
    fn permute_conv1d_in(&mut self, in_ch: usize, k: usize) {
        debug_assert_eq!(in_ch * k, self.in_dim);
        let mut out = vec![0.0f32; self.a.len()];
        for l in 0..self.n_langs {
            for r in 0..self.rank {
                let base = (l * self.rank + r) * self.in_dim;
                for ic in 0..in_ch {
                    for ki in 0..k {
                        out[base + ki * in_ch + ic] = self.a[base + ic * k + ki];
                    }
                }
            }
        }
        self.a = out;
    }

    /// Add `B[lang] @ (A[lang] @ x)` into `out` (`len == out_dim`).
    #[inline]
    pub(crate) fn add_delta(&self, lang: usize, x: &[f32], out: &mut [f32]) {
        if lang >= self.n_langs {
            return;
        }
        let rank = self.rank;
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let a_l = &self.a[lang * rank * in_dim..(lang + 1) * rank * in_dim];
        let b_l = &self.b[lang * out_dim * rank..(lang + 1) * out_dim * rank];
        let mut z = [0.0f32; 64];
        debug_assert!(rank <= 64);
        for r in 0..rank {
            let ar = &a_l[r * in_dim..(r + 1) * in_dim];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut c = 0usize;
            while c + 4 <= in_dim {
                s0 += ar[c] * x[c];
                s1 += ar[c + 1] * x[c + 1];
                s2 += ar[c + 2] * x[c + 2];
                s3 += ar[c + 3] * x[c + 3];
                c += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while c < in_dim {
                acc += ar[c] * x[c];
                c += 1;
            }
            z[r] = acc;
        }
        for o in 0..out_dim {
            let bo = &b_l[o * rank..(o + 1) * rank];
            let mut s = 0.0f32;
            for r in 0..rank {
                s += bo[r] * z[r];
            }
            out[o] += s;
        }
    }

    /// Add `B[lang] @ (A[lang] @ x_tc[t])` across `t_len` frames into `out_tr`.
    pub(crate) fn add_delta_seq(&self, lang: usize, x_tc: &[f32], t_len: usize, out_tr: &mut [f32]) {
        if lang >= self.n_langs {
            return;
        }
        for t in 0..t_len {
            self.add_delta(
                lang,
                &x_tc[t * self.in_dim..(t + 1) * self.in_dim],
                &mut out_tr[t * self.out_dim..(t + 1) * self.out_dim],
            );
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct S1CjkLoRaW {
    pub(crate) n_langs: usize,
    pub(crate) n_banks: usize,
    pub(crate) d_s1: usize,
    pub(crate) n_base: usize,
    pub(crate) n_sym: usize,
    pub(crate) in_film: Vec<f32>,
    pub(crate) h_film: Vec<f32>,
    pub(crate) base_film: Vec<f32>,
    pub(crate) sym_film: Vec<f32>,
    pub(crate) out_film: Vec<f32>,
    pub(crate) sym_out_film: Vec<f32>,
    pub(crate) mel_bias: Vec<f32>,
    pub(crate) in_conv: LoRaPair,
    pub(crate) fwd0_ih: LoRaPair,
    pub(crate) fwd0_hh: LoRaPair,
    pub(crate) fwd1_ih: LoRaPair,
    pub(crate) fwd1_hh: LoRaPair,
    pub(crate) bwd0_ih: LoRaPair,
    pub(crate) bwd0_hh: LoRaPair,
    pub(crate) bwd1_ih: LoRaPair,
    pub(crate) bwd1_hh: LoRaPair,
    pub(crate) base_pw1: Vec<LoRaPair>,
    pub(crate) base_pw2: Vec<LoRaPair>,
    pub(crate) sym_pw1: Vec<LoRaPair>,
    pub(crate) sym_pw2: Vec<LoRaPair>,
    pub(crate) out_proj: LoRaPair,
    pub(crate) sym_out_proj: LoRaPair,
}

impl S1CjkLoRaW {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != CHCL2_MAGIC {
            return Err(format!("CHCL0002 bad magic: {magic:?}"));
        }
        let _flags = r.u16()?;
        let n_langs = r.u16()? as usize;
        let n_banks = r.u16()? as usize;
        let rank = r.u16()? as usize;
        let d_s1 = r.u16()? as usize;
        let u_dim = r.u16()? as usize;
        let h_base = r.u16()? as usize;
        let n_base = r.u16()? as usize;
        let h_sym = r.u16()? as usize;
        let n_sym = r.u16()? as usize;
        let _dt_sharp = r.f32()?;
        if rank == 0 || rank > 64 {
            return Err(format!("CHCL0002 unsupported rank={rank}"));
        }
        let in_film = read_f16_vec(&mut r, n_banks * 2 * d_s1)?;
        let h_film = read_f16_vec(&mut r, n_banks * 2 * d_s1)?;
        let base_film = read_f16_vec(&mut r, n_banks * n_base * 2 * d_s1)?;
        let sym_film = read_f16_vec(&mut r, n_banks * n_sym * 2 * d_s1)?;
        let out_film = read_f16_vec(&mut r, n_banks * 2 * d_s1)?;
        let sym_out_film = read_f16_vec(&mut r, n_banks * 2 * d_s1)?;
        let mel_bias = read_f16_vec(&mut r, n_banks * N_MELS)?;

        let mut in_conv = LoRaPair::parse(&mut r, n_langs, u_dim * 5, d_s1, rank)?;
        in_conv.permute_conv1d_in(u_dim, 5);
        let fwd0_ih = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let fwd0_hh = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let fwd1_ih = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let fwd1_hh = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let bwd0_ih = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let bwd0_hh = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let bwd1_ih = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let bwd1_hh = LoRaPair::parse(&mut r, n_langs, d_s1, 3 * d_s1, rank)?;
        let mut base_pw1 = Vec::with_capacity(n_base);
        let mut base_pw2 = Vec::with_capacity(n_base);
        for _ in 0..n_base {
            base_pw1.push(LoRaPair::parse(&mut r, n_langs, d_s1, h_base, rank)?);
            base_pw2.push(LoRaPair::parse(&mut r, n_langs, h_base, d_s1, rank)?);
        }
        let mut sym_pw1 = Vec::with_capacity(n_sym);
        let mut sym_pw2 = Vec::with_capacity(n_sym);
        for _ in 0..n_sym {
            sym_pw1.push(LoRaPair::parse(&mut r, n_langs, d_s1, h_sym, rank)?);
            sym_pw2.push(LoRaPair::parse(&mut r, n_langs, h_sym, d_s1, rank)?);
        }
        let out_proj = LoRaPair::parse(&mut r, n_langs, d_s1, N_MELS, rank)?;
        let sym_out_proj = LoRaPair::parse(&mut r, n_langs, d_s1, N_MELS, rank)?;
        if r.pos != bytes.len() {
            return Err(format!("CHCL0002 trailing bytes: {} != {}", r.pos, bytes.len()));
        }
        Ok(Self {
            n_langs, n_banks, d_s1, n_base, n_sym,
            in_film, h_film, base_film, sym_film, out_film, sym_out_film, mel_bias,
            in_conv, fwd0_ih, fwd0_hh, fwd1_ih, fwd1_hh, bwd0_ih, bwd0_hh, bwd1_ih, bwd1_hh,
            base_pw1, base_pw2, sym_pw1, sym_pw2, out_proj, sym_out_proj,
        })
    }

    #[inline]
    pub(crate) fn in_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        &self.in_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn h_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        &self.h_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn base_film_slice(&self, bank: usize, blk: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        let off = (bank * self.n_base + blk) * s;
        &self.base_film[off..off + s]
    }
    #[inline]
    pub(crate) fn sym_film_slice(&self, bank: usize, blk: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        let off = (bank * self.n_sym + blk) * s;
        &self.sym_film[off..off + s]
    }
    #[inline]
    pub(crate) fn out_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        &self.out_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn sym_out_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d_s1;
        &self.sym_out_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn mel_bias_slice(&self, bank: usize) -> &[f32] {
        &self.mel_bias[bank * N_MELS..(bank + 1) * N_MELS]
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct RfmCjkLoRaW {
    pub(crate) n_langs: usize,
    pub(crate) n_banks: usize,
    pub(crate) dim: usize,
    pub(crate) n_cond: usize,
    pub(crate) n_vel: usize,
    pub(crate) cond_film: Vec<f32>,
    pub(crate) cond_out_film: Vec<f32>,
    pub(crate) vel_film: Vec<f32>,
    pub(crate) vel_out_film: Vec<f32>,
    pub(crate) cond_pw1: Vec<LoRaPair>,
    pub(crate) cond_pw2: Vec<LoRaPair>,
    pub(crate) vel_pw1: Vec<LoRaPair>,
    pub(crate) vel_pw2: Vec<LoRaPair>,
    pub(crate) vel_out: LoRaPair,
}

impl RfmCjkLoRaW {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != CHRF_MAGIC {
            return Err(format!("CHRF0001 bad magic: {magic:?}"));
        }
        let n_langs = r.u16()? as usize;
        let n_banks = r.u16()? as usize;
        let rank = r.u16()? as usize;
        let dim = r.u16()? as usize;
        let hidden = r.u16()? as usize;
        let n_cond = r.u16()? as usize;
        let n_vel = r.u16()? as usize;
        let n_lo = r.u16()? as usize;
        if rank == 0 || rank > 64 {
            return Err(format!("CHRF0001 unsupported rank={rank}"));
        }
        let cond_film = read_f16_vec(&mut r, n_banks * n_cond * 2 * dim)?;
        let cond_out_film = read_f16_vec(&mut r, n_banks * 2 * dim)?;
        let vel_film = read_f16_vec(&mut r, n_banks * n_vel * 2 * dim)?;
        let vel_out_film = read_f16_vec(&mut r, n_banks * 2 * dim)?;
        let mut cond_pw1 = Vec::with_capacity(n_cond);
        let mut cond_pw2 = Vec::with_capacity(n_cond);
        for _ in 0..n_cond {
            cond_pw1.push(LoRaPair::parse(&mut r, n_langs, dim, hidden, rank)?);
            cond_pw2.push(LoRaPair::parse(&mut r, n_langs, hidden, dim, rank)?);
        }
        let mut vel_pw1 = Vec::with_capacity(n_vel);
        let mut vel_pw2 = Vec::with_capacity(n_vel);
        for _ in 0..n_vel {
            vel_pw1.push(LoRaPair::parse(&mut r, n_langs, dim, hidden, rank)?);
            vel_pw2.push(LoRaPair::parse(&mut r, n_langs, hidden, dim, rank)?);
        }
        let vel_out = LoRaPair::parse(&mut r, n_langs, dim, n_lo, rank)?;
        if r.pos != bytes.len() {
            return Err(format!("CHRF0001 trailing bytes: {} != {}", r.pos, bytes.len()));
        }
        Ok(Self {
            n_langs, n_banks, dim, n_cond, n_vel,
            cond_film, cond_out_film, vel_film, vel_out_film,
            cond_pw1, cond_pw2, vel_pw1, vel_pw2, vel_out,
        })
    }

    #[inline]
    pub(crate) fn cond_film_slice(&self, bank: usize, blk: usize) -> &[f32] {
        let s = 2 * self.dim;
        let off = (bank * self.n_cond + blk) * s;
        &self.cond_film[off..off + s]
    }
    #[inline]
    pub(crate) fn cond_out_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.dim;
        &self.cond_out_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn vel_film_slice(&self, bank: usize, blk: usize) -> &[f32] {
        let s = 2 * self.dim;
        let off = (bank * self.n_vel + blk) * s;
        &self.vel_film[off..off + s]
    }
    #[inline]
    pub(crate) fn vel_out_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.dim;
        &self.vel_out_film[bank * s..(bank + 1) * s]
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct S2CjkLoRaW {
    pub(crate) n_langs: usize,
    pub(crate) n_banks: usize,
    pub(crate) d: usize,
    pub(crate) n_blk: usize,
    pub(crate) norm_in_film: Vec<f32>,
    pub(crate) blk_film: Vec<f32>,
    pub(crate) norm_out_film: Vec<f32>,
    pub(crate) embed: LoRaPair,
    pub(crate) blk_pw1: Vec<LoRaPair>,
    pub(crate) blk_pw2: Vec<LoRaPair>,
    pub(crate) head: LoRaPair,
}

impl S2CjkLoRaW {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != CHVS_MAGIC {
            return Err(format!("CHVS0001 bad magic: {magic:?}"));
        }
        let n_langs = r.u16()? as usize;
        let n_banks = r.u16()? as usize;
        let rank = r.u16()? as usize;
        let d = r.u16()? as usize;
        let h = r.u16()? as usize;
        let n_blk = r.u16()? as usize;
        if rank == 0 || rank > 64 {
            return Err(format!("CHVS0001 unsupported rank={rank}"));
        }
        let norm_in_film = read_f16_vec(&mut r, n_banks * 2 * d)?;
        let blk_film = read_f16_vec(&mut r, n_banks * n_blk * 2 * d)?;
        let norm_out_film = read_f16_vec(&mut r, n_banks * 2 * d)?;
        let mut embed = LoRaPair::parse(&mut r, n_langs, N_MELS * 7, d, rank)?;
        embed.permute_conv1d_in(N_MELS, 7);
        let mut blk_pw1 = Vec::with_capacity(n_blk);
        let mut blk_pw2 = Vec::with_capacity(n_blk);
        for _ in 0..n_blk {
            blk_pw1.push(LoRaPair::parse(&mut r, n_langs, d, h, rank)?);
            blk_pw2.push(LoRaPair::parse(&mut r, n_langs, h, d, rank)?);
        }
        let head = LoRaPair::parse(&mut r, n_langs, d, 2 * N_BINS_24, rank)?;
        if r.pos != bytes.len() {
            return Err(format!("CHVS0001 trailing bytes: {} != {}", r.pos, bytes.len()));
        }
        Ok(Self {
            n_langs, n_banks, d, n_blk,
            norm_in_film, blk_film, norm_out_film,
            embed, blk_pw1, blk_pw2, head,
        })
    }

    #[inline]
    pub(crate) fn norm_in_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d;
        &self.norm_in_film[bank * s..(bank + 1) * s]
    }
    #[inline]
    pub(crate) fn blk_film_slice(&self, bank: usize, blk: usize) -> &[f32] {
        let s = 2 * self.d;
        let off = (bank * self.n_blk + blk) * s;
        &self.blk_film[off..off + s]
    }
    #[inline]
    pub(crate) fn norm_out_film_slice(&self, bank: usize) -> &[f32] {
        let s = 2 * self.d;
        &self.norm_out_film[bank * s..(bank + 1) * s]
    }
}

/// Unified `CHCL0003` CJK Acoustic Cavity LoRA Bundle (optional standalone file
/// `public/data/cavity-cjk-lora.chcl.gz`).
#[derive(Clone, Debug)]
pub struct ChclWeights {
    pub(crate) flags: u32,
    pub(crate) n_langs: usize,
    pub(crate) n_banks: usize,
    pub(crate) rfm_steps: usize,
    pub(crate) rfm_temp: f32,
    pub(crate) rfm_cfg: f32,
    pub(crate) dt_sharp: f32,
    pub(crate) s1: Option<S1CjkLoRaW>,
    pub(crate) rfm: Option<RfmCjkLoRaW>,
    pub(crate) s2: Option<S2CjkLoRaW>,
}

impl ChclWeights {
    /// Parse raw (already gunzipped) `CHCL0003` bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic = r.take(8)?;
        if magic != CHCL_MAGIC {
            return Err(format!("CHCL0003 bad magic: {magic:?}"));
        }
        let flags = r.u32()?;
        let n_langs = r.u16()? as usize;
        let n_banks = r.u16()? as usize;
        let rfm_steps = (r.u16()? as usize).max(1);
        let rfm_temp = (r.u16()? as f32) * 0.001;
        let rfm_cfg = (r.u16()? as f32) * 0.001;
        let dt_sharp = (r.u16()? as f32) * 0.001;

        let s1 = if (flags & FLAG_HAS_S1) != 0 {
            let len = r.u32()? as usize;
            Some(S1CjkLoRaW::parse(r.take(len)?)?)
        } else {
            None
        };
        let rfm = if (flags & FLAG_HAS_RFM) != 0 {
            let len = r.u32()? as usize;
            Some(RfmCjkLoRaW::parse(r.take(len)?)?)
        } else {
            None
        };
        let s2 = if (flags & FLAG_HAS_S2) != 0 {
            let len = r.u32()? as usize;
            Some(S2CjkLoRaW::parse(r.take(len)?)?)
        } else {
            None
        };
        Ok(Self { flags, n_langs, n_banks, rfm_steps, rfm_temp, rfm_cfg, dt_sharp, s1, rfm, s2 })
    }

    #[inline]
    pub(crate) fn apply_defog(&self) -> bool {
        (self.flags & FLAG_APPLY_DEFOG) != 0
    }

    #[inline]
    pub(crate) fn lang_bank(&self, cavity_lang: u8, fem: bool) -> Option<(usize, usize)> {
        if cavity_lang == 0 {
            return None;
        }
        let lang = (cavity_lang - 1) as usize;
        let bank = lang * 2 + usize::from(fem);
        if lang < self.n_langs && bank < self.n_banks {
            Some((lang, bank))
        } else {
            None
        }
    }
}
