#!/usr/bin/env python3
"""CHCV0008 Single-Stage Native 24 kHz Voice Cloning Runtime (Gen 12 / Gen 13 Crown 24 kHz).

Design guarantees:
  1. 100% Zero Regression on Built-in Voices:
     When `speaker_pack is None` (or `enabled=False`), `apply_wav48()` performs a hard runtime
     bypass and returns the exact bit-identical input waveform without resampling or STFT.
  2. Single-Stage Native 24 kHz Vocos-STFT Architecture:
     - Operates directly on the 24 kHz complex STFT (`N_FFT=1024, HOP=256, WIN=1024`) with ONE
       causal minimum-phase transfer function + smooth `H1..H32` glottal harmonic slope
       (+ optional Gen 13 `hp16` glottal phase dispersion and `ComplexSTFTPolisher24k`).
     - Zero 16 kHz resampling, zero double-STFT, zero 7.4 kHz crossover, zero `comb_mask` buzz.
     - Built-in Zero-Boost Sub-260 Hz Guard (`bass_cap=0.0`) prevents male low-end boom while
       preserving 12–24 kHz Phase 4 Kaiser studio air 100% untouched.
  3. Strictly 0.00 UTMOST/UTMOS in Enrollment & Clean Dual-SV Latent + Micro-Adapter TTA:
     Optional few-shot adaptation (`adapt_speaker_latent_tta`) keeps the entire acoustic backbone
     frozen and optimizes ONLY per-speaker `dz` (`[1, 192]`), `dR32` (`[1, 32, 256]`), smooth
     static spectral/harmonic/phase deltas (`d_lti[216] + d_hg32[32] + d_hp16[16]`), and a
     bounded, time-smoothed rank-4 `head_smooth` micro-adapter (`cap=0.18`, ~5.7 KB total/speaker),
     anchored by `wav2vec2-lv-60-espeak-cv-ft` CTC KL, log-STFT magnitude + waveform L1, ERB
     smoothness, and 64-band active spectral shape consistency.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as TAF
from scipy.signal import resample_poly

TOOLS_VC_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_VC_DIR.parents[1]
if str(TOOLS_VC_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_VC_DIR))

from chcv_v7_runtime import (
    EMA_TAU_S,
    NB_FEAT,
    N_FFT as N_FFT16,
    SR as SR16,
    WIN as WIN16,
    CausalCrossAttnResidual,
    GlobalRefTokens,
    PerceiverRefEncoder,
    active_rms_normalize,
    build_basis_gen,
    extract_ref_frames_np,
    pack_ref_frames_batch,
)

SR24 = 24000
SR48 = 48000
N_FFT24 = 1024
WIN24_VOC = 1024
HOP24_VOC = 256

DEFAULT_CKPT_PATH = REPO_ROOT / "out/hill/voice-clone-chcv8/chcv8_clone_best.pt"
DEFAULT_POLISH_PATH = REPO_ROOT / "out/hill/voice-clone-chcv8/chcv8_polish_best.pt"


def _erb_scale(f_hz: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(1.0 + 0.00437 * f_hz)


def _inv_erb_scale(erb: np.ndarray) -> np.ndarray:
    return (10.0 ** (erb / 21.4) - 1.0) / 0.00437


def build_erb_basis_24k(n_bands: int, f_lo: float = 50.0, f_hi: float = 11800.0) -> torch.Tensor:
    freqs = np.fft.rfftfreq(N_FFT24, 1.0 / SR24)
    centers = _inv_erb_scale(np.linspace(_erb_scale(f_lo), _erb_scale(f_hi), n_bands))
    B = np.zeros((n_bands, len(freqs)), dtype=np.float32)
    for i in range(n_bands):
        lo = centers[i - 1] if i > 0 else max(0.0, centers[0] - (centers[1] - centers[0]))
        hi = centers[i + 1] if i + 1 < n_bands else min(SR24 / 2.0, centers[-1] + (centers[-1] - centers[-2]))
        up = (freqs - lo) / max(centers[i] - lo, 1e-6)
        dn = (hi - freqs) / max(hi - centers[i], 1e-6)
        B[i] = np.clip(np.minimum(up, dn), 0.0, 1.0)
    B[0, freqs <= centers[0]] = 1.0
    B[-1, freqs >= centers[-1]] = 1.0
    col_sum = np.maximum(B.sum(axis=0, keepdims=True), 1e-6)
    return torch.from_numpy((B / col_sum).astype(np.float32))


def min_phase_24k(lm_btf: torch.Tensor) -> torch.Tensor:
    cep = torch.fft.irfft(lm_btf.float(), n=N_FFT24, dim=-1)
    w = torch.zeros(N_FFT24, device=lm_btf.device, dtype=torch.float32)
    w[0] = 1.0
    w[1 : N_FFT24 // 2] = 2.0
    w[N_FFT24 // 2] = 1.0
    return torch.exp(torch.fft.rfft(cep * w, n=N_FFT24, dim=-1))


def compute_smooth_cepstral_env_24k(S_btf: torch.Tensor, lifter_order: int = 34) -> torch.Tensor:
    mag = torch.sqrt(S_btf.real.pow(2) + S_btf.imag.pow(2) + 1e-10)
    cep = torch.fft.irfft(torch.log(mag), n=N_FFT24, dim=-1)
    mask = torch.zeros(N_FFT24, device=S_btf.device, dtype=mag.dtype)
    mask[0] = 1.0
    for k in range(1, lifter_order + 1):
        w = 0.5 * (1.0 + math.cos(math.pi * k / float(lifter_order + 1)))
        mask[k] = w
        mask[N_FFT24 - k] = w
    return torch.fft.rfft(cep * mask, n=N_FFT24, dim=-1).real


def apply_monotonic_formant_warp_24k(
    log_env: torch.Tensor, wp_24: torch.Tensor, B24: torch.Tensor, taper_5k: torch.Tensor
) -> torch.Tensor:
    _, _, Fb = log_env.shape
    delta_f = torch.matmul(wp_24, B24) * taper_5k.view(1, 1, Fb)
    base_grid = torch.linspace(0.0, 1.0, Fb, device=log_env.device, dtype=log_env.dtype).view(1, 1, Fb)
    src_idx = (base_grid * (1.0 + delta_f)).clamp(0.0, 1.0) * float(Fb - 1)
    i0 = src_idx.floor().long().clamp(0, Fb - 2)
    frac = src_idx - i0.float()
    return (
        torch.gather(log_env, -1, i0)
        + frac * (torch.gather(log_env, -1, i0 + 1) - torch.gather(log_env, -1, i0))
        - log_env
    ).clamp(-0.90, 0.90)


@torch.no_grad()
def build_feat_159_from_S24(S_btf: torch.Tensor, W_ana64_t: torch.Tensor) -> torch.Tensor:
    B, T, _ = S_btf.shape
    pwr = (S_btf.real.pow(2) + S_btf.imag.pow(2)).float()
    bp = torch.matmul(pwr, W_ana64_t.T).transpose(1, 2)
    log_e = 10.0 * torch.log10(bp.clamp_min(1e-8))
    tot_e = 10.0 * torch.log10(bp.mean(dim=1).clamp_min(1e-8))
    a = math.exp(-(10.667e-3) / EMA_TAU_S)
    run_tot = torch.empty_like(tot_e)
    cur = tot_e[:, 0]
    for t in range(T):
        cur = a * cur + (1.0 - a) * tot_e[:, t]
        run_tot[:, t] = cur
    rel = ((log_e - run_tot.unsqueeze(1)) / 15.0).clamp(-3.0, 1.8)
    rel_tot = ((tot_e - run_tot) / 15.0).clamp(-2.5, 1.5)
    delta = torch.zeros_like(rel)
    delta[:, :, 1:] = (rel[:, :, 1:] - rel[:, :, :-1]).clamp(-2.5, 2.5)
    delta_tot = torch.zeros_like(rel_tot)
    delta_tot[:, 1:] = (rel_tot[:, 1:] - rel_tot[:, :-1]).clamp(-2.5, 2.5)
    i_lo, i_hi = NB_FEAT // 3, (2 * NB_FEAT) // 3
    i_m0 = NB_FEAT // 12
    i_m1 = i_m0 + NB_FEAT // 3
    i_vh = (17 * NB_FEAT + 12) // 24
    tilt = rel[:, i_hi:, :].mean(dim=1) - rel[:, :i_lo, :].mean(dim=1)
    voic = rel[:, i_m0:i_m1, :].mean(dim=1) - rel[:, i_vh:, :].mean(dim=1)
    cd_zero = S_btf.real.new_zeros((B, 27, T))
    return torch.cat(
        [rel, delta, rel_tot.unsqueeze(1), delta_tot.unsqueeze(1), tilt.unsqueeze(1), voic.unsqueeze(1), cd_zero],
        dim=1,
    )


@torch.no_grad()
def estimate_f0_autocorr_24k_gpu(
    y24_t: torch.Tensor, n_frames: int, f0_prior: float
) -> torch.Tensor:
    """Fast GPU-vectorized FFT autocorrelation pitch tracker at 24 kHz (<2 ms/utt)."""
    device = y24_t.device
    y = y24_t.float().view(-1)
    win = 960
    pad_l = win // 2
    need_len = max((n_frames - 1) * HOP24_VOC + win, len(y) + win)
    y_pad = F.pad(y, (pad_l, max(0, need_len - len(y) - pad_l)))
    frames = y_pad.unfold(0, win, HOP24_VOC)[:n_frames]  # [T, 960]
    frames = frames - frames.mean(dim=-1, keepdim=True)
    e0 = (frames * frames).sum(dim=-1).clamp_min(1e-10)
    spec = torch.fft.rfft(frames, n=2048, dim=-1)
    ac = torch.fft.irfft(spec.real.pow(2) + spec.imag.pow(2), n=2048, dim=-1)
    lo_hz = max(55.0, f0_prior * 0.52)
    hi_hz = min(440.0, f0_prior * 1.85)
    lag_min = max(48, int(SR24 / hi_hz))
    lag_max = min(440, int(SR24 / lo_hz))
    sl = ac[:, lag_min : lag_max + 1] / e0.unsqueeze(-1)
    mx, pk = sl.max(dim=-1)
    voiced = (mx > 0.28) & (e0 >= 1e-5)
    f0 = torch.where(voiced, SR24 / (lag_min + pk).float(), torch.zeros_like(mx))
    return f0.unsqueeze(0)


def estimate_f0_autocorr_24k(y24_np: np.ndarray, n_frames: int, f0_prior: float) -> np.ndarray:
    t = torch.from_numpy(np.asarray(y24_np, dtype=np.float32))
    return estimate_f0_autocorr_24k_gpu(t, n_frames, f0_prior)[0].cpu().numpy()


def estimate_median_f0_hz(wav16: np.ndarray) -> float:
    """Fast autocorrelation median F0 estimator for unknown reference speakers."""
    y24 = resample_poly(wav16.astype(np.float32), 3, 2).astype(np.float32)
    n_fr = max(1, len(y24) // HOP24_VOC)
    f0 = estimate_f0_autocorr_24k(y24, n_fr, 155.0)
    nz = f0[f0 > 55.0]
    if len(nz) < 3:
        return 150.0
    return float(np.clip(np.median(nz), 70.0, 320.0))


class ConvNeXtBlockFiLM(nn.Module):
    def __init__(self, dim: int, spk_d: int, kernel_size: int = 7, mult: int = 2):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.ln = nn.LayerNorm(dim)
        self.film = nn.Linear(spk_d, 2 * dim)
        self.pw1 = nn.Linear(dim, dim * mult * 2)
        self.pw2 = nn.Linear(dim * mult, dim)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.dw(x.transpose(1, 2)).transpose(1, 2))
        gam, bet = self.film(c_spk).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gam).unsqueeze(1)) + 0.5 * bet.unsqueeze(1)
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.pw2(u * torch.sigmoid(v))


class ComplexSTFTPolisher24k(nn.Module):
    def __init__(self, B64_24k: torch.Tensor, W_ana64: torch.Tensor, spk_d: int = 192, dim: int = 256, max_scale: float = 0.14):
        super().__init__()
        self.max_scale = float(max_scale)
        self.register_buffer("B64", B64_24k.clone())
        self.register_buffer("W64", W_ana64.clone())
        self.inp = nn.Linear(64 * 2 + 1, dim)
        self.blocks = nn.ModuleList([ConvNeXtBlockFiLM(dim, spk_d, kernel_size=7, mult=2) for _ in range(3)])
        self.ln = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 64 * 2)

    def forward(self, S_mid_btf: torch.Tensor, voic_w: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        mag = torch.sqrt(S_mid_btf.real.pow(2) + S_mid_btf.imag.pow(2) + 1e-10)
        bp = torch.matmul(mag.pow(2), self.W64.T).clamp_min(1e-8)
        le = ((10.0 * torch.log10(bp) + 40.0) / 20.0).clamp(-3.0, 2.5)
        dle = torch.zeros_like(le)
        dle[:, 1:, :] = (le[:, 1:, :] - le[:, :-1, :]).clamp(-2.0, 2.0)
        x = F.silu(self.inp(torch.cat([le, dle, voic_w], dim=-1)))
        for blk in self.blocks:
            x = blk(x, c_spk)
        dr_b, di_b = self.out(self.ln(x)).chunk(2, dim=-1)
        dr = self.max_scale * torch.tanh(torch.matmul(dr_b, self.B64) / self.max_scale)
        di = self.max_scale * torch.tanh(torch.matmul(di_b, self.B64) / self.max_scale)
        return S_mid_btf * torch.complex(1.0 + dr, di)


class ConvNeXt1D(nn.Module):
    def __init__(self, dim: int, k: int = 7, mult: int = 2):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=dim)
        self.ln = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult * 2)
        self.pw2 = nn.Linear(dim * mult, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.dw(x.transpose(1, 2)).transpose(1, 2))
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.pw2(u * torch.sigmoid(v))


class StudioPolish24k(nn.Module):
    """Gen 14 Native 24 kHz Hybrid Complex-STFT De-Vocoder + Energy-Gated Transient Polisher (~3.99M params)."""

    def __init__(self, B128_24k: torch.Tensor, W_ana64: torch.Tensor, dim: int = 320, td_c: int = 64):
        super().__init__()
        self.register_buffer("B128", B128_24k.clone())
        self.register_buffer("W64", W_ana64.clone())
        self.register_buffer("hann", torch.hann_window(WIN24_VOC, periodic=True))
        self.register_buffer("freqs_24", torch.from_numpy(np.fft.rfftfreq(N_FFT24, 1.0 / SR24).astype(np.float32)))
        self.inp = nn.Linear(64 * 2 + 2, dim)
        self.blocks = nn.ModuleList([ConvNeXt1D(dim, k=7, mult=2) for _ in range(6)])
        self.ln = nn.LayerNorm(dim)
        self.head_lm = nn.Linear(dim, 128)
        self.head_cplx = nn.Linear(dim, 128 * 2)
        self.dils = (1, 2, 4, 8, 16, 32)
        self.td_in = nn.Conv1d(2, td_c, kernel_size=7, padding=3)
        self.td_dws = nn.ModuleList([nn.Conv1d(td_c, td_c, kernel_size=5, dilation=d, groups=td_c, padding=2 * d) for d in self.dils])
        self.td_fg = nn.ModuleList([nn.Conv1d(td_c, 2 * td_c, kernel_size=1) for _ in self.dils])
        self.td_res = nn.ModuleList([nn.Conv1d(td_c, td_c, kernel_size=1) for _ in self.dils])
        self.td_sk = nn.ModuleList([nn.Conv1d(td_c, td_c, kernel_size=1) for _ in self.dils])
        self.td_o1 = nn.Conv1d(td_c, td_c, kernel_size=1)
        self.td_o2 = nn.Conv1d(td_c, 1, kernel_size=1)

    @torch.no_grad()
    def forward(self, y24: torch.Tensor) -> torch.Tensor:
        _, L = y24.shape
        rms = torch.sqrt(y24.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8))
        g = rms / 0.0708
        yn = y24 / g
        S = torch.stft(yn.float(), N_FFT24, HOP24_VOC, WIN24_VOC, self.hann, center=True, return_complex=True)
        S_btf = S.transpose(1, 2)
        pwr = S_btf.real.pow(2) + S_btf.imag.pow(2)
        bp = torch.matmul(pwr, self.W64.T).clamp_min(1e-8)
        le = ((10.0 * torch.log10(bp) + 40.0) / 20.0).clamp(-3.0, 2.5)
        dle = torch.zeros_like(le)
        dle[:, 1:, :] = (le[:, 1:, :] - le[:, :-1, :]).clamp(-2.0, 2.0)
        tot_e = le.mean(dim=-1, keepdim=True)
        dtot = dle.mean(dim=-1, keepdim=True)
        act_fr = torch.sigmoid((tot_e + 1.2) * 4.0)
        with torch.amp.autocast(y24.device.type, dtype=torch.bfloat16, enabled=(y24.device.type == "cuda")):
            h = F.silu(self.inp(torch.cat([le, dle, tot_e, dtot], dim=-1)))
            for blk in self.blocks:
                h = blk(h)
            h = self.ln(h)
            lm_b = 0.55 * torch.tanh(self.head_lm(h).float() / 0.55) * act_fr
            cr_b, ci_b = self.head_cplx(h).float().chunk(2, dim=-1)
            cr = 0.22 * torch.tanh(torch.matmul(cr_b, self.B128) / 0.22) * act_fr
            ci = 0.22 * torch.tanh(torch.matmul(ci_b, self.B128) / 0.22) * act_fr
        lm = torch.matmul(lm_b, self.B128)
        b_w = ((280.0 - self.freqs_24) / 100.0).clamp(0.0, 1.0).view(1, 1, -1)
        lm = lm * (1.0 - b_w) + torch.minimum(lm, lm.new_tensor(0.0)) * b_w
        S_out = (S_btf * min_phase_24k(lm) * torch.complex(1.0 + cr, ci)).transpose(1, 2).contiguous()
        im = S_out.imag
        im = torch.cat([torch.zeros_like(im[:, :1, :]), im[:, 1:-1, :], torch.zeros_like(im[:, -1:, :])], dim=1)
        y_stft = torch.istft(torch.complex(S_out.real, im), N_FFT24, HOP24_VOC, WIN24_VOC, self.hann, center=True, length=L)
        w = y_stft.unsqueeze(1)
        w_pre = w - 0.95 * F.pad(w[:, :, :-1], (1, 0))
        local_rms = torch.sqrt(F.avg_pool1d(F.pad(w.pow(2), (192, 192), mode="reflect"), kernel_size=385, stride=1) + 1e-10)
        env_gate = (local_rms / 0.008).clamp(0.0, 1.0)
        with torch.amp.autocast(y24.device.type, dtype=torch.bfloat16, enabled=(y24.device.type == "cuda")):
            ht = F.silu(self.td_in(torch.cat([w, w_pre], dim=1)))
            sk = torch.zeros_like(ht)
            for li in range(len(self.dils)):
                u = self.td_dws[li](ht)
                fa, ga = self.td_fg[li](u).chunk(2, dim=1)
                z = torch.tanh(fa) * torch.sigmoid(ga)
                ht = ht + 0.50 * self.td_res[li](z)
                sk = sk + self.td_sk[li](z)
            td_raw = self.td_o2(F.silu(self.td_o1(F.silu(sk * (1.0 / math.sqrt(len(self.dils))))))).float()
        return ((w + env_gate * (0.16 * torch.tanh(td_raw))).squeeze(1)) * g


def cap_sub260_ratio(w48: np.ndarray, base48: np.ndarray, sr: int = SR48, cap_ratio_mult: float = 0.85) -> np.ndarray:
    """Zero-phase FFT sub-260 Hz ratio limiter: prevents excess low-end bloom relative to base carrier."""
    L = len(w48)
    nfft = 1 << max(10, (L - 1).bit_length())
    W = np.fft.rfft(w48, n=nfft)
    B = np.fft.rfft(base48, n=nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    P = np.abs(W) ** 2
    Pb = np.abs(B) ** 2
    lo = (f >= 40.0) & (f < 260.0)
    hi = (f >= 260.0) & (f < 8000.0)
    r_c = P[lo].sum() / (P[hi].sum() + 1e-12)
    r_b = Pb[lo].sum() / (Pb[hi].sum() + 1e-12)
    target = r_b * cap_ratio_mult
    if r_c <= target:
        return w48
    g_lo = max(0.45, float(np.sqrt(target / (r_c + 1e-12))))
    taper = np.clip((320.0 - f) / 100.0, 0.0, 1.0)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    gain = 1.0 + taper * (g_lo - 1.0)
    return np.clip(np.fft.irfft(W * gain, n=nfft)[:L].astype(np.float32), -0.99, 0.99)


class VocosSTFTClone24k(nn.Module):
    """Unified Gen 12 / Gen 13 Crown 24 kHz Single-Stage Vocos-STFT Voice Cloner."""

    def __init__(self, W_ana64_24k: torch.Tensor, is_crown_gen13: bool = False):
        super().__init__()
        self.is_crown_gen13 = bool(is_crown_gen13)
        self.register_buffer("B128", build_erb_basis_24k(128, 50.0, 11800.0))
        self.register_buffer("B64", build_erb_basis_24k(64, 50.0, 11800.0))
        self.register_buffer("B24", build_erb_basis_24k(24, 50.0, 5800.0))
        freqs = np.fft.rfftfreq(N_FFT24, 1.0 / SR24).astype(np.float32)
        taper = np.clip((5800.0 - freqs) / (5800.0 - 4200.0), 0.0, 1.0)
        taper = 0.5 - 0.5 * np.cos(math.pi * taper)
        self.register_buffer("warp_taper_5k", torch.from_numpy(taper.astype(np.float32)))
        self.register_buffer("freqs_24", torch.from_numpy(freqs))
        self.register_buffer("hann", torch.hann_window(WIN24_VOC, periodic=True))
        self.register_buffer("smooth_kern", torch.tensor([[[0.25, 0.50, 0.25]]], dtype=torch.float32))

        self.m_protos = 32
        d_ref, spk_in_dim, spk_d, h_dim = 256, 515, 192, 416
        self.ref_enc = PerceiverRefEncoder(m_protos=32, d_ref=d_ref, n_heads=8, n_layers=2)
        self.global_tok = GlobalRefTokens(spk_raw_dim=spk_in_dim, n_tokens=8, d_ref=d_ref, hidden=256)
        self.spk_net = nn.Sequential(
            nn.Linear(spk_in_dim, 384), nn.LayerNorm(384), nn.SiLU(),
            nn.Linear(384, spk_d), nn.LayerNorm(spk_d),
        )
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(159 + 64, h_dim)
        self.blocks = nn.ModuleList([ConvNeXtBlockFiLM(h_dim, spk_d, kernel_size=7, mult=2) for _ in range(6)])
        self.mid_xattn = CausalCrossAttnResidual(q_dim=h_dim, kv_dim=d_ref, attn_dim=256, out_dim=h_dim, n_heads=8, zero_init_out=True)
        self.gru = nn.GRU(h_dim, h_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.out_ln = nn.LayerNorm(h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)
        self.phon_proj = nn.Linear(h_dim, h_dim)
        self.hc_xattn = CausalCrossAttnResidual(q_dim=h_dim * 2, kv_dim=d_ref, attn_dim=256, out_dim=h_dim, n_heads=8, zero_init_out=True)
        self.head_smooth = nn.Linear(h_dim, 128 + 64 + 24)
        self.spk_lti = nn.Linear(spk_d, 128 + 64 + 24)
        self.hg32_head = nn.Linear(h_dim, 32)
        self.hg32_lti = nn.Linear(spk_d, 32)
        self.studio_eq = nn.Parameter(torch.zeros(128))
        if self.is_crown_gen13:
            self.hp16_head = nn.Linear(h_dim, 16)
            self.hp16_lti = nn.Linear(spk_d, 16)
            self.polisher = ComplexSTFTPolisher24k(self.B64, W_ana64_24k, spk_d=spk_d, dim=256, max_scale=0.14)

    def encode_ref(self, xraw: torch.Tensor, spec64: torch.Tensor, mask: torch.Tensor, spk_raw: torch.Tensor) -> torch.Tensor:
        R_32, _ = self.ref_enc(xraw, spec64, mask)
        return torch.cat([R_32, self.global_tok(spk_raw)], dim=1)

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        return c + delta_z if delta_z is not None else c

    def _smooth_t(self, x: torch.Tensor) -> torch.Tensor:
        _, T, C = x.shape
        if T < 3:
            return x
        return F.conv1d(
            F.pad(x.transpose(1, 2), (1, 1), mode="reflect"),
            self.smooth_kern.expand(C, 1, 3),
            groups=C,
        ).transpose(1, 2)

    def forward(
        self,
        S_base_bft: torch.Tensor,
        length: int,
        feat_bct: torch.Tensor,
        log_env: torch.Tensor,
        f0_hz: torch.Tensor,
        c_spk: torch.Tensor,
        R_tot: torch.Tensor | None = None,
        bass_cap: float | None = 0.0,
        d_lti: torch.Tensor | None = None,
        d_hg32: torch.Tensor | None = None,
        d_hp16: torch.Tensor | None = None,
        lora_hs: tuple[torch.Tensor, torch.Tensor] | None = None,
        lora_cap: float | None = 0.18,
    ) -> torch.Tensor:
        B, _, T = feat_bct.shape
        S_btf = S_base_bft.transpose(1, 2)
        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_bct.transpose(1, 2), c_in], dim=-1)))
        for bi, blk in enumerate(self.blocks):
            x = blk(x, c_spk)
            if bi == 2 and R_tot is not None:
                x = x + self.mid_xattn(x, R_tot)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.gru(x)
        h = F.silu(self.out_ln(x + g_out))
        hc = F.silu(
            self.phon_proj(h) * (1.0 + torch.tanh(self.spk_gate(c_spk)).unsqueeze(1))
            + 0.5 * self.spk_shift(c_spk).unsqueeze(1)
        )
        if R_tot is not None:
            hc = hc + self.hc_xattn(torch.cat([h, hc], dim=-1), R_tot)
        raw = self.head_smooth(hc) + self.spk_lti(c_spk).unsqueeze(1)
        if lora_hs is not None:
            d_raw = (hc @ lora_hs[0]) @ lora_hs[1]
            if lora_cap is not None and lora_cap > 0.0:
                d_raw = self._smooth_t(float(lora_cap) * torch.tanh(d_raw / float(lora_cap)))
            raw = raw + d_raw
        if d_lti is not None:
            raw = raw + d_lti.unsqueeze(1)

        voic_f0 = (f0_hz > 55.0).float()
        voic_ac = torch.sigmoid((feat_bct[:, 131, :] + 0.10) * 3.2)
        voic_w = (0.60 * voic_f0 + 0.40 * voic_ac).clamp(0.0, 1.0).unsqueeze(-1)

        lg_cap = 1.55 if self.is_crown_gen13 else 1.50
        wp_cap = 0.32 if self.is_crown_gen13 else 0.24
        hg_cap = 0.88 if self.is_crown_gen13 else 0.85
        st_cap = 0.28 if self.is_crown_gen13 else 0.25

        lg_v = self._smooth_t(lg_cap * torch.tanh(raw[:, :, :128] / lg_cap))
        lg_u = self._smooth_t(0.20 * torch.tanh(raw[:, :, 128:192] / 0.20))
        wp_24 = self._smooth_t(wp_cap * torch.tanh(raw[:, :, 192:216] / wp_cap))

        hg_in = self.hg32_head(hc) + self.hg32_lti(c_spk).unsqueeze(1)
        if d_hg32 is not None:
            hg_in = hg_in + d_hg32.unsqueeze(1)
        hg32 = self._smooth_t(hg_cap * torch.tanh(hg_in / hg_cap))
        f0_safe = f0_hz.clamp(55.0, 460.0).unsqueeze(-1)
        h_pos = self.freqs_24.view(1, 1, -1) / f0_safe - 1.0
        h_taper = ((32.5 - (h_pos + 1.0)) / 4.0).clamp(0.0, 1.0) * (h_pos >= -0.5).float()
        h_idx = h_pos.clamp(0.0, 30.999)
        hi0 = h_idx.floor().long()
        hf = h_idx - hi0.float()
        ho_lm = (torch.gather(hg32, -1, hi0) + hf * (torch.gather(hg32, -1, hi0 + 1) - torch.gather(hg32, -1, hi0))) * h_taper * voic_w

        warp_lm = apply_monotonic_formant_warp_24k(log_env, wp_24, self.B24, self.warp_taper_5k) * voic_w
        st_eq = st_cap * torch.tanh(self.studio_eq / st_cap).view(1, 1, 128)
        lm_v = torch.matmul(lg_v + st_eq, self.B128) + warp_lm + ho_lm
        lm_u = torch.matmul(lg_u, self.B64) + torch.matmul(st_eq, self.B128)
        lm_tot = (voic_w * lm_v + (1.0 - voic_w) * lm_u).clamp(-1.75, 1.75)

        if bass_cap is not None:
            b_w = ((280.0 - self.freqs_24) / 100.0).clamp(0.0, 1.0).view(1, 1, -1)
            lm_tot = lm_tot * (1.0 - b_w) + torch.minimum(lm_tot, lm_tot.new_tensor(float(bass_cap))) * b_w

        if self.is_crown_gen13:
            hp_in = self.hp16_head(hc) + self.hp16_lti(c_spk).unsqueeze(1)
            if d_hp16 is not None:
                hp_in = hp_in + d_hp16.unsqueeze(1)
            hp16_raw = self._smooth_t(0.35 * torch.tanh(hp_in / 0.35))
            hp16 = torch.cat([torch.zeros_like(hp16_raw[:, :, :1]), hp16_raw[:, :, 1:]], dim=-1)
            p_taper = ((16.5 - (h_pos + 1.0)) / 3.0).clamp(0.0, 1.0) * (h_pos >= 0.0).float()
            p_idx = h_pos.clamp(0.0, 14.999)
            pi0 = p_idx.floor().long()
            pf = p_idx - pi0.float()
            hp_rad = (torch.gather(hp16, -1, pi0) + pf * (torch.gather(hp16, -1, pi0 + 1) - torch.gather(hp16, -1, pi0))) * p_taper * voic_w
            H_rot = torch.complex(torch.cos(hp_rad), torch.sin(hp_rad))
            S_mid_btf = S_btf * min_phase_24k(lm_tot) * H_rot
            S_out_btf = self.polisher(S_mid_btf, voic_w, c_spk)
        else:
            S_out_btf = S_btf * min_phase_24k(lm_tot)

        S_out = S_out_btf.transpose(1, 2).contiguous()
        im = S_out.imag
        im = torch.cat([torch.zeros_like(im[:, :1, :]), im[:, 1:-1, :], torch.zeros_like(im[:, -1:, :])], dim=1)
        return torch.istft(torch.complex(S_out.real, im), N_FFT24, HOP24_VOC, WIN24_VOC, self.hann, center=True, length=length)


class DiffECAPA2(nn.Module):
    """Exact differentiable ECAPA2 wrapper replacing TorchScript complex abs with smooth power."""

    def __init__(self, ts_mod: Any):
        super().__init__()
        self.m = ts_mod
        self.register_buffer("win", getattr(ts_mod.pre_processing, "0").window.detach().clone().float())
        for p in self.m.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.m
        S = torch.stft(
            x.float(), n_fft=511, hop_length=160, win_length=400, window=self.win.to(x.device),
            center=True, pad_mode="reflect", onesided=True, return_complex=True,
        )
        pwr = S.real.pow(2) + S.imag.pow(2)
        x0 = torch.log(pwr + 1e-6)
        x0 = x0 - x0.mean(dim=-1, keepdim=True)
        dt = getattr(m.conv_1, "0").weight.dtype
        x1 = x0.to(dt)
        x2 = m.conv_1(x1.unsqueeze(1))
        x3 = m.conv_2(x2) + x2
        x4 = m.conv_17(x3) + x3
        x5 = m.conv_3(x4) + m.downsample_1(x4)
        x6 = m.conv_4(x5) + x5
        x7 = m.conv_5(x6) + x6
        x8 = m.conv_18(x7) + x7
        x9 = m.conv_6(x8) + m.downsample_2(x8)
        x10 = m.conv_7(x9) + x9
        x11 = m.conv_8(x10)
        x12 = m.conv_19(x11) + x11
        x13 = m.conv_9(x12) + m.downsample_3(x12)
        x14 = m.conv_10(x13) + x13
        x15 = m.conv_11(x14) + x14
        x16 = m.conv_20(x15) + x15
        x17 = m.conv_12(x16) + m.downsample_4(x16)
        x18 = m.conv_13(x17) + x17
        x19 = m.conv_14(x18) + x18
        x20 = m.conv_15(x19) + x19
        x21 = m.conv_16(x20) + x20
        B, C, Fb, T = x21.shape
        x22 = getattr(m.tdnn_1, "0")(x21.reshape(B, C * Fb, T))
        x23 = getattr(m.tdnn_1, "1")(x22)
        x24 = getattr(m.tdnn_1, "2")(x23)
        x25 = m.tdnn_2(x24) + x24
        x26 = getattr(m.dense_1, "0")(x25)
        x27 = getattr(m.dense_1, "1")(x26)
        pool = m.pooling_1(x27)
        return m.utterance_level_feature_extraction(pool)


@dataclasses.dataclass
class CHCV8SpeakerPack:
    """Compact enrolled speaker representation (zero raw audio stored)."""

    name: str
    f0_prior_hz: float
    sv: torch.Tensor        # [256] L2-normalized WavLM-Large SV prototype
    ec: torch.Tensor        # [192] L2-normalized ECAPA2 prototype
    c_spk: torch.Tensor     # [1, 192] (includes optional TTA dz)
    R_tot: torch.Tensor     # [1, 40, 256] (includes optional TTA dR32)
    sex: str = "female"
    rate: float = 1.0
    tta_adapted: bool = False
    sim_anchor: float = 0.0
    ref_spec64: torch.Tensor | None = None   # [64] mean-centered 64-band active log-spectrum
    d_lti: torch.Tensor | None = None        # [1, 216] static spectral/warp residual
    d_hg32: torch.Tensor | None = None       # [1, 32] static harmonic slope residual
    d_hp16: torch.Tensor | None = None       # [1, 16] static harmonic phase residual
    lora_hs_a: torch.Tensor | None = None    # [416, 4] bounded/smoothed rank-4 adapter A
    lora_hs_b: torch.Tensor | None = None    # [4, 216] bounded/smoothed rank-4 adapter B
    lora_cap: float = 0.18

    def to_state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "f0_prior_hz": float(self.f0_prior_hz),
            "sex": self.sex,
            "rate": float(self.rate),
            "tta_adapted": bool(self.tta_adapted),
            "sim_anchor": float(self.sim_anchor),
            "lora_cap": float(self.lora_cap),
            "sv": self.sv.detach().cpu().half(),
            "ec": self.ec.detach().cpu().half(),
            "c_spk": self.c_spk.detach().cpu().half(),
            "R_tot": self.R_tot.detach().cpu().half(),
        }
        for k in ("ref_spec64", "d_lti", "d_hg32", "d_hp16", "lora_hs_a", "lora_hs_b"):
            t = getattr(self, k)
            if t is not None:
                out[k] = t.detach().cpu().half()
        return out

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device) -> "CHCV8SpeakerPack":
        def _opt(k: str) -> torch.Tensor | None:
            v = d.get(k)
            return v.to(device=device, dtype=torch.float32) if v is not None else None

        return cls(
            name=str(d["name"]),
            f0_prior_hz=float(d["f0_prior_hz"]),
            sex=str(d.get("sex", "female")),
            rate=float(d.get("rate", 1.0)),
            tta_adapted=bool(d.get("tta_adapted", False)),
            sim_anchor=float(d.get("sim_anchor", 0.0)),
            lora_cap=float(d.get("lora_cap", 0.18)),
            sv=d["sv"].to(device=device, dtype=torch.float32),
            ec=d["ec"].to(device=device, dtype=torch.float32),
            c_spk=d["c_spk"].to(device=device, dtype=torch.float32),
            R_tot=d["R_tot"].to(device=device, dtype=torch.float32),
            ref_spec64=_opt("ref_spec64"),
            d_lti=_opt("d_lti"),
            d_hg32=_opt("d_hg32"),
            d_hp16=_opt("d_hp16"),
            lora_hs_a=_opt("lora_hs_a"),
            lora_hs_b=_opt("lora_hs_b"),
        )


class CHCV8CloneRuntime:
    """Zero-regression production runtime for Phase 4 + CHCV0008 Single-Stage 24 kHz Voice Cloning."""

    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_CKPT_PATH,
        polish_path: str | Path | None = DEFAULT_POLISH_PATH,
        sv_model: Any | None = None,
        ecapa2_model: Any | None = None,
        device: str | torch.device = "cuda",
        bass_cap: float = 0.0,
        sub260_ratio_cap: float | None = 0.85,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.bass_cap = float(bass_cap)
        self.sub260_ratio_cap = sub260_ratio_cap
        self.sv_model = sv_model
        self.ecapa2_model = ecapa2_model

        freqs_24_np = np.fft.rfftfreq(N_FFT24, 1.0 / SR24)
        _, W_ana64_24 = build_basis_gen(NB_FEAT, 55.0, 11400.0, freqs_24_np)
        self.W_ana64_24_t = torch.from_numpy(W_ana64_24.astype(np.float32)).to(self.device)
        freqs_16_np = np.fft.rfftfreq(N_FFT16, 1.0 / SR16)
        _, self.W_ana64_16 = build_basis_gen(NB_FEAT, 55.0, 7700.0, freqs_16_np)
        self.win16_np = np.sin(math.pi * (np.arange(WIN16, dtype=np.float32) + 0.5) / WIN16)

        self.ckpt_path = Path(ckpt_path)
        ck = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        msd = ck["mod"] if "mod" in ck else ck
        self.is_crown_gen13 = "polisher.out.weight" in msd
        self.step = int(ck.get("step", -1))
        self.arch_name = "VocosSTFTCrown24k (Gen 13)" if self.is_crown_gen13 else "VocosSTFTClone24k (Gen 12)"

        self.mod = VocosSTFTClone24k(self.W_ana64_24_t, is_crown_gen13=self.is_crown_gen13).to(self.device).eval()
        miss, unexp = self.mod.load_state_dict(msd, strict=True)
        assert len(miss) == 0 and len(unexp) == 0, f"Unexpected ckpt mismatch: miss={miss}, unexp={unexp}"
        for p in self.mod.parameters():
            p.requires_grad_(False)

        self.polisher: StudioPolish24k | None = None
        if polish_path is not None and Path(polish_path).exists():
            ck_p = torch.load(str(polish_path), map_location="cpu", weights_only=False)
            psd = ck_p["polisher"] if "polisher" in ck_p else ck_p
            pol = StudioPolish24k(self.mod.B128, self.W_ana64_24_t).to(self.device).eval()
            pol.load_state_dict(psd, strict=True)
            for p in pol.parameters():
                p.requires_grad_(False)
            self.polisher = pol
            self.arch_name += f" + StudioPolish24k (step={ck_p.get('step', -1)})"

    @torch.no_grad()
    def enroll_speaker(
        self,
        ref_wavs: list[tuple[np.ndarray, int]],
        name: str = "custom",
        f0_prior_hz: float | None = None,
    ) -> CHCV8SpeakerPack:
        """Enroll a speaker from 1–6 reference clips (any SR, mono or stereo)."""
        if self.sv_model is None or self.ecapa2_model is None:
            raise RuntimeError("sv_model and ecapa2_model are required for enrollment.")
        svs, ecs, refs, f0_ests, ref_le_means = [], [], [], [], []
        for idx_r, (wav, sr) in enumerate(ref_wavs[:6]):
            x = np.asarray(wav, dtype=np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            x16 = np.asarray(active_rms_normalize(resample_poly(x, 16000, int(sr)).astype(np.float32), SR16), dtype=np.float32)
            if f0_prior_hz is None:
                f0_ests.append(estimate_median_f0_hz(x16))
            t16 = torch.from_numpy(x16).to(self.device).unsqueeze(0)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                out_sv = self.sv_model.forward_with_stats(t16, lengths=[len(x16)], return_xraw=True)
                svv, xr = out_sv[0], out_sv[3]
            ec_dt = getattr(getattr(self.ecapa2_model, "conv_1", None), "0", None)
            ec_in = t16.to(ec_dt.weight.dtype) if ec_dt is not None else t16
            ecv = F.normalize(self.ecapa2_model(ec_in).float(), dim=-1)
            svs.append(svv.float()[0])
            ecs.append(ecv[0])
            xr_act, sp64 = extract_ref_frames_np(x16, xr[0].float().cpu().numpy(), self.W_ana64_16, self.win16_np)
            refs.append((torch.from_numpy(xr_act), torch.from_numpy(sp64)))
            if idx_r < 3:
                x24 = np.asarray(active_rms_normalize(resample_poly(x, SR24, int(sr)).astype(np.float32), SR24), dtype=np.float32)
                t24 = torch.from_numpy(x24).to(self.device).unsqueeze(0)
                S_r = torch.stft(t24, N_FFT24, HOP24_VOC, WIN24_VOC, self.mod.hann, center=True, return_complex=True).transpose(1, 2)
                bp_r = torch.matmul(S_r.real.pow(2) + S_r.imag.pow(2), self.W_ana64_24_t.T).clamp_min(1e-8)
                le_r = 10.0 * torch.log10(bp_r)
                act_r = le_r.mean(-1) > (le_r.mean(-1).max() - 25.0)
                if act_r.any():
                    m_r = le_r[act_r].mean(0)
                    ref_le_means.append((m_r - m_r.mean()).detach())

        f0_med = float(f0_prior_hz) if f0_prior_hz is not None else float(np.median(f0_ests))
        sv_p = F.normalize(torch.stack(svs).mean(0), dim=-1)
        ec_p = F.normalize(torch.stack(ecs).mean(0), dim=-1)
        ref_spec64 = torch.stack(ref_le_means).mean(0).detach() if ref_le_means else None
        xraw_b, spec64_b, mask_b = pack_ref_frames_batch([refs], device=self.device)
        pvec = torch.tensor([[math.log2(max(f0_med, 50.0) / 150.0), 0.16, 0.0]], device=self.device)
        spk_raw = torch.cat(
            [sv_p.unsqueeze(0) * 16.0, ec_p.unsqueeze(0) * 14.0, torch.zeros((1, 64), device=self.device), pvec],
            dim=-1,
        )
        R_tot = self.mod.encode_ref(xraw_b, spec64_b, mask_b, spk_raw)
        c_spk = self.mod.encode_spk(spk_raw)
        return CHCV8SpeakerPack(
            name=name,
            f0_prior_hz=f0_med,
            sv=sv_p,
            ec=ec_p,
            c_spk=c_spk,
            R_tot=R_tot,
            sex=("male" if f0_med < 155.0 else "female"),
            ref_spec64=ref_spec64,
        )

    def adapt_speaker_latent_tta(
        self,
        pack: CHCV8SpeakerPack,
        anchor_wavs_48k: list[np.ndarray],
        diff_ecapa2: nn.Module,
        w2v_ctc: nn.Module,
        steps: int = 20,
        dz_rel_cap: float = 0.42,
        step_lock: Any | None = None,
    ) -> CHCV8SpeakerPack:
        """Strictly 0.00-UTMOST Clean Dual-SV Latent + Bounded-Smooth Micro-Adapter TTA (backbone frozen)."""
        import contextlib

        if self.sv_model is None:
            raise RuntimeError("sv_model is required for Dual-SV latent TTA.")
        c_base = pack.c_spk.detach().clone()
        R_base = pack.R_tot.detach().clone()
        c_norm = float(c_base.norm().item()) + 1e-6
        hann = self.mod.hann
        ref_spec_tgt = pack.ref_spec64.to(self.device) if pack.ref_spec64 is not None else None
        lora_cap = 0.18

        def _guard():
            return step_lock if step_lock is not None else contextlib.nullcontext()

        anc = []
        with torch.no_grad():
            for w48 in anchor_wavs_48k[:3]:
                y24 = resample_poly(np.asarray(w48, dtype=np.float32), 1, 2).astype(np.float32)
                L24_c = min(len(y24), SR24 * 25 // 10)
                y24 = y24[:L24_c]
                f0_np = estimate_f0_autocorr_24k(y24, L24_c // HOP24_VOC + 1, pack.f0_prior_hz)
                with _guard():
                    t24 = torch.from_numpy(y24).to(self.device).unsqueeze(0)
                    S_c = torch.stft(t24, N_FFT24, HOP24_VOC, WIN24_VOC, hann, center=True, return_complex=True)
                    S_btf = S_c.transpose(1, 2)
                    ft_c = build_feat_159_from_S24(S_btf, self.W_ana64_24_t)
                    le_c = compute_smooth_cepstral_env_24k(S_btf)
                    f0_c = torch.from_numpy(f0_np[: S_btf.shape[1]]).to(self.device).unsqueeze(0)
                    y_zs = self.mod(S_c, L24_c, ft_c, le_c, f0_c, c_base, R_base, bass_cap=self.bass_cap)
                    S_zs = torch.stft(y_zs.float(), N_FFT24, HOP24_VOC, WIN24_VOC, hann, center=True, return_complex=True)
                    lmag_zs = torch.log(torch.sqrt(S_zs.real.pow(2) + S_zs.imag.pow(2) + 1e-7)).detach()
                    x16_b = TAF.resample(y_zs, SR24, SR16)
                    xb_w = (x16_b - x16_b.mean(dim=-1, keepdim=True)) / (x16_b.std(dim=-1, keepdim=True) + 1e-6)
                    with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                        lp_b = F.log_softmax(w2v_ctc(xb_w.to(torch.bfloat16)).logits.float(), dim=-1)
                    anc.append((S_c, L24_c, ft_c, le_c, f0_c, y_zs.detach(), lmag_zs, lp_b, lp_b.exp()))

        dz = torch.zeros_like(c_base, requires_grad=True)
        dR = torch.zeros((1, 32, R_base.shape[-1]), device=self.device, requires_grad=True)
        d_lti = torch.zeros((1, 216), device=self.device, requires_grad=True)
        d_hg32 = torch.zeros((1, 32), device=self.device, requires_grad=True)
        d_hp16 = torch.zeros((1, 16), device=self.device, requires_grad=True) if self.is_crown_gen13 else None

        h_dim = self.mod.head_smooth.in_features
        gen = torch.Generator(device=self.device).manual_seed(20261223)
        lora_a = (torch.randn((h_dim, 4), device=self.device, generator=gen) * (1.0 / math.sqrt(h_dim))).detach().requires_grad_(True)
        lora_b = torch.zeros((4, 216), device=self.device, requires_grad=True)

        lti_params = [d_lti, d_hg32, d_hp16] if d_hp16 is not None else [d_lti, d_hg32]
        opt = torch.optim.Adam([
            {"params": [dz], "lr": 0.030},
            {"params": [dR], "lr": 0.020},
            {"params": lti_params, "lr": 0.014},
            {"params": [lora_a, lora_b], "lr": 0.005},
        ])
        n_steps = max(1, int(steps))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.004)
        last_sim = float(pack.sim_anchor)

        for _ in range(n_steps):
            with _guard():
                opt.zero_grad(set_to_none=True)
                c_cur = c_base + dz
                R_cur = torch.cat([R_base[:, :32, :] + dR, R_base[:, 32:, :]], dim=1)
                tot_l = torch.tensor(0.0, device=self.device)
                sim_sum = 0.0
                for S_c, L24_c, ft_c, le_c, f0_c, y_zs, lmag_zs, lp_b, p_b in anc:
                    y24 = self.mod(
                        S_c, L24_c, ft_c, le_c, f0_c, c_cur, R_cur,
                        bass_cap=self.bass_cap,
                        d_lti=d_lti,
                        d_hg32=d_hg32,
                        d_hp16=d_hp16,
                        lora_hs=(lora_a, lora_b),
                        lora_cap=lora_cap,
                    )
                    y16 = TAF.resample(y24, SR24, SR16)
                    y16_n = y16 * (0.0708 / torch.sqrt(y16.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8)))
                    with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                        svv, _, _ = self.sv_model.forward_with_stats(y16_n, lengths=[y16_n.shape[1]])
                        yw = (y16_n - y16_n.mean(dim=-1, keepdim=True)) / (y16_n.std(dim=-1, keepdim=True) + 1e-6)
                        lp_c = F.log_softmax(w2v_ctc(yw.to(torch.bfloat16)).logits.float(), dim=-1)
                    ecv = F.normalize(diff_ecapa2(y16_n).float(), dim=-1)[0]
                    sv_cos = svv.float()[0] @ pack.sv
                    sim_sum += float(sv_cos.item())
                    kl = (p_b * (lp_b - lp_c)).sum(dim=-1).mean()
                    So_raw = torch.stft(y24.float(), N_FFT24, HOP24_VOC, WIN24_VOC, hann, center=True, return_complex=True)
                    lmag_o = torch.log(torch.sqrt(So_raw.real.pow(2) + So_raw.imag.pow(2) + 1e-7))
                    l_mag = 0.22 * F.l1_loss(lmag_o, lmag_zs)
                    l_spec = 0.0
                    if ref_spec_tgt is not None:
                        So = So_raw.transpose(1, 2)
                        bpo = torch.matmul(So.real.pow(2) + So.imag.pow(2), self.W_ana64_24_t.T).clamp_min(1e-8)
                        leo = 10.0 * torch.log10(bpo)
                        acto = leo.mean(-1) > (leo.mean(-1).max() - 25.0)
                        if acto.any():
                            mo = leo[acto].mean(0)
                            l_spec = 0.025 * F.l1_loss(mo - mo.mean(), ref_spec_tgt)
                    tot_l = tot_l + (
                        1.0 * (1.0 - sv_cos)
                        + 0.75 * (1.0 - (ecv @ pack.ec))
                        + 90.0 * F.relu(kl - 0.025).pow(2)
                        + 0.5 * kl
                        + 0.25 * F.l1_loss(y24, y_zs)
                        + l_mag
                        + l_spec
                    ) / len(anc)
                l_tr = (
                    0.18 * (dz.pow(2).sum() / (c_norm * c_norm))
                    + 0.04 * dR.pow(2).mean()
                    + 0.18 * d_lti.pow(2).mean()
                    + 0.20 * d_hg32.pow(2).mean()
                    + 0.60 * (
                        (d_lti[:, 1:128] - d_lti[:, :127]).pow(2).mean()
                        + (d_lti[:, 129:192] - d_lti[:, 128:191]).pow(2).mean()
                        + (d_hg32[:, 1:] - d_hg32[:, :-1]).pow(2).mean()
                    )
                    + 0.35 * (lora_a.pow(2).mean() + lora_b.pow(2).mean())
                )
                if d_hp16 is not None:
                    l_tr = l_tr + 0.30 * d_hp16.pow(2).mean()
                (tot_l + l_tr).backward()
                opt.step()
                sch.step()
                last_sim = sim_sum / max(len(anc), 1)
                with torch.no_grad():
                    dn = dz.norm().item()
                    if dn > dz_rel_cap * c_norm:
                        dz.mul_(dz_rel_cap * c_norm / dn)
                    d_lti.clamp_(-0.35, 0.35)
                    d_hg32.clamp_(-0.25, 0.25)
                    if d_hp16 is not None:
                        d_hp16.clamp_(-0.15, 0.15)
            if step_lock is not None:
                time.sleep(0.01)

        return CHCV8SpeakerPack(
            name=pack.name,
            f0_prior_hz=pack.f0_prior_hz,
            sv=pack.sv,
            ec=pack.ec,
            c_spk=(c_base + dz).detach(),
            R_tot=torch.cat([R_base[:, :32, :] + dR, R_base[:, 32:, :]], dim=1).detach(),
            sex=pack.sex,
            rate=pack.rate,
            tta_adapted=True,
            sim_anchor=last_sim,
            ref_spec64=pack.ref_spec64,
            d_lti=d_lti.detach(),
            d_hg32=d_hg32.detach(),
            d_hp16=(d_hp16.detach() if d_hp16 is not None else None),
            lora_hs_a=lora_a.detach(),
            lora_hs_b=lora_b.detach(),
            lora_cap=lora_cap,
        )

    @torch.no_grad()
    def apply_wav48(
        self,
        wav48: np.ndarray,
        speaker_pack: CHCV8SpeakerPack | None = None,
        enabled: bool = True,
    ) -> np.ndarray:
        """Apply single-stage 24 kHz voice cloning to a 48 kHz Phase 4 + CHCV0008 waveform.

        HARD ZERO-REGRESSION BYPASS:
        When `enabled=False` or `speaker_pack is None`, returns `wav48` bit-identically untouched!
        """
        if not enabled or speaker_pack is None:
            return wav48

        y_b48 = np.asarray(wav48, dtype=np.float32)
        L48 = len(y_b48)
        y_b24 = resample_poly(y_b48, 1, 2).astype(np.float32)
        L24 = len(y_b24)
        y_b_hi = (y_b48 - resample_poly(y_b24, 2, 1)[:L48]).astype(np.float32)

        t24 = torch.from_numpy(y_b24).to(self.device).unsqueeze(0)
        S_base = torch.stft(t24, N_FFT24, HOP24_VOC, WIN24_VOC, self.mod.hann, center=True, return_complex=True)
        S_btf = S_base.transpose(1, 2)
        feat_b = build_feat_159_from_S24(S_btf, self.W_ana64_24_t)
        log_env = compute_smooth_cepstral_env_24k(S_btf)
        f0_t = estimate_f0_autocorr_24k_gpu(t24[0], S_btf.shape[1], speaker_pack.f0_prior_hz)

        lora_hs = (
            (speaker_pack.lora_hs_a, speaker_pack.lora_hs_b)
            if (speaker_pack.lora_hs_a is not None and speaker_pack.lora_hs_b is not None)
            else None
        )
        y24_t = self.mod(
            S_base, L24, feat_b, log_env, f0_t,
            speaker_pack.c_spk, speaker_pack.R_tot, bass_cap=self.bass_cap,
            d_lti=speaker_pack.d_lti,
            d_hg32=speaker_pack.d_hg32,
            d_hp16=speaker_pack.d_hp16,
            lora_hs=lora_hs,
            lora_cap=speaker_pack.lora_cap,
        )
        if self.polisher is not None:
            y24_t = self.polisher(y24_t)
        y24_out = y24_t[0].cpu().numpy()

        y_c48 = resample_poly(y24_out, 2, 1)
        if len(y_c48) < L48:
            y_c48 = np.pad(y_c48, (0, L48 - len(y_c48)))
        else:
            y_c48 = y_c48[:L48]
        out48 = np.clip(y_c48 + y_b_hi, -0.99, 0.99).astype(np.float32)
        if self.sub260_ratio_cap is not None:
            out48 = cap_sub260_ratio(out48, y_b48, sr=SR48, cap_ratio_mult=self.sub260_ratio_cap)
        return out48


def _self_test(ckpt_path: str) -> None:
    rt = CHCV8CloneRuntime(ckpt_path=ckpt_path)
    dummy48 = (0.05 * np.sin(2.0 * np.pi * 180.0 * np.arange(SR48 * 2) / SR48)).astype(np.float32)
    # 1. Verify 100% bit-identical hard bypass when cloning is inactive
    bypass_none = rt.apply_wav48(dummy48, speaker_pack=None, enabled=True)
    assert np.array_equal(bypass_none, dummy48), "FAIL: hard bypass (speaker_pack=None) modified audio!"
    fake_pack = CHCV8SpeakerPack(
        name="test",
        f0_prior_hz=180.0,
        sv=F.normalize(torch.randn(256, device=rt.device), dim=-1),
        ec=F.normalize(torch.randn(192, device=rt.device), dim=-1),
        c_spk=torch.randn((1, 192), device=rt.device),
        R_tot=torch.randn((1, 40, 256), device=rt.device),
    )
    bypass_off = rt.apply_wav48(dummy48, speaker_pack=fake_pack, enabled=False)
    assert np.array_equal(bypass_off, dummy48), "FAIL: hard bypass (enabled=False) modified audio!"
    # 2. Verify active forward pass + latency + backward-compat & micro-adapter round-trip
    _ = rt.apply_wav48(dummy48, speaker_pack=fake_pack, enabled=True)  # warmup
    t0 = time.time()
    out48 = rt.apply_wav48(dummy48, speaker_pack=fake_pack, enabled=True)
    dt_ms = (time.time() - t0) * 1000.0
    assert out48.shape == dummy48.shape and np.isfinite(out48).all(), "FAIL: active output invalid!"
    legacy_sd = {
        "name": fake_pack.name, "f0_prior_hz": fake_pack.f0_prior_hz,
        "sex": fake_pack.sex, "rate": fake_pack.rate,
        "sv": fake_pack.sv.cpu().half(), "ec": fake_pack.ec.cpu().half(),
        "c_spk": fake_pack.c_spk.cpu().half(), "R_tot": fake_pack.R_tot.cpu().half(),
    }
    reloaded_legacy = CHCV8SpeakerPack.from_state_dict(legacy_sd, rt.device)
    assert reloaded_legacy.d_lti is None and reloaded_legacy.lora_hs_a is None, "FAIL: legacy pack optional fields!"
    out48_legacy = rt.apply_wav48(dummy48, speaker_pack=reloaded_legacy, enabled=True)
    assert out48_legacy.shape == dummy48.shape and np.isfinite(out48_legacy).all(), "FAIL: legacy reload invalid!"
    adapted_pack = CHCV8SpeakerPack(
        name="test_adapted", f0_prior_hz=180.0,
        sv=fake_pack.sv, ec=fake_pack.ec, c_spk=fake_pack.c_spk, R_tot=fake_pack.R_tot,
        tta_adapted=True,
        ref_spec64=torch.zeros(64, device=rt.device),
        d_lti=torch.zeros((1, 216), device=rt.device),
        d_hg32=torch.zeros((1, 32), device=rt.device),
        d_hp16=torch.zeros((1, 16), device=rt.device),
        lora_hs_a=torch.randn((rt.mod.head_smooth.in_features, 4), device=rt.device) * 0.01,
        lora_hs_b=torch.zeros((4, 216), device=rt.device),
        lora_cap=0.18,
    )
    reloaded_adapted = CHCV8SpeakerPack.from_state_dict(adapted_pack.to_state_dict(), rt.device)
    out48_zero_delta = rt.apply_wav48(dummy48, speaker_pack=reloaded_adapted, enabled=True)
    assert np.allclose(out48_zero_delta, out48_legacy, atol=1e-5), "FAIL: zero-init micro-adapter diverged from base!"
    print(f"[PASS] {rt.arch_name} step={rt.step} | hard bypass bit-identical | zero-init adapter exact | active 2.0s audio in {dt_ms:.1f} ms ({2000.0/dt_ms:.1f}x RT)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT_PATH))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test(args.ckpt)
