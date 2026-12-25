#!/usr/bin/env python3
"""CHCV0008 Single-Stage Native 24 kHz Voice Cloning Runtime (Gen 12 / Gen 13 Crown / Gen 15 Apex / Gen 16 ApexV2 H+N 24 kHz).

Design guarantees:
  1. 100% Zero Regression on Built-in Voices:
     When `speaker_pack is None` (or `enabled=False`), `apply_wav48()` performs a hard runtime
     bypass and returns the exact bit-identical input waveform without resampling or STFT.
  2. Single-Stage Native 24 kHz Vocos-STFT Architecture:
     - Operates directly on the 24 kHz complex STFT (`N_FFT=1024, HOP=256, WIN=1024`) with ONE
       causal minimum-phase transfer function + smooth glottal harmonic slope
       (`H1..H32` in Gen 12/13; `H1..H48` + diffeomorphic warp + multi-layer WavLM Perceiver +
       2D minimum-phase `ComplexBandRefiner24k` in Gen 15 Apex; + physical H+N glottal aspiration
       head `HNAspirationHead24k` in Gen 16 ApexV2).
     - Zero 16 kHz resampling, zero double-STFT, zero 7.4 kHz crossover, zero `comb_mask` buzz.
     - Built-in Zero-Boost Sub-260 Hz Guard (`bass_cap=0.0`) prevents male low-end boom while
       preserving 12–24 kHz Phase 4 Kaiser studio air 100% untouched.
  3. Strictly 0.00 UTMOST/UTMOSv2 in Enrollment & Clean Dual-SV Latent + Micro-Adapter TTA:
     Optional few-shot adaptation (`adapt_speaker_latent_tta`) keeps the entire acoustic backbone
     frozen and optimizes ONLY compact per-speaker latents (`dz`, `dR`), smooth static spectral /
     harmonic / H+N aspiration deltas, and a bounded, time-smoothed rank-4 `head_smooth` micro-adapter
     using per-anchor gradient accumulation, anchored by `wav2vec2-lv-60-espeak-cv-ft` CTC KL,
     log-STFT magnitude + waveform L1, ERB smoothness, and 64-band active spectral shape consistency.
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
    HOP as HOP16,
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

MAX_REF_FR_V15 = 48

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


def estimate_ref_prosody_2pass(ref_wavs: list[tuple[np.ndarray, int]]) -> dict[str, float]:
    """Two-pass octave-safe F0 median and F0 IQR -> f0Gain calibration from reference clips."""
    all_f0: list[np.ndarray] = []
    sub260_ratios: list[float] = []
    syl_rates: list[float] = []
    for wav, sr in ref_wavs:
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x24 = resample_poly(x, SR24, int(sr)).astype(np.float32)
        x24 = active_rms_normalize(x24, SR24)
        n_fr = max(1, len(x24) // HOP24_VOC)
        f0_lo = estimate_f0_autocorr_24k(x24, n_fr, 110.0)
        f0_hi = estimate_f0_autocorr_24k(x24, n_fr, 220.0)
        nz_lo = f0_lo[f0_lo > 55.0]
        nz_hi = f0_hi[f0_hi > 55.0]
        win = 960
        y_pad = np.pad(x24, (win // 2, win))
        frames = np.lib.stride_tricks.sliding_window_view(y_pad, win)[::HOP24_VOC][:n_fr].copy()
        frames -= frames.mean(axis=-1, keepdims=True)
        e0 = np.maximum((frames * frames).sum(axis=-1), 1e-10)
        spec = np.fft.rfft(frames, n=2048, axis=-1)
        ac = np.fft.irfft(spec.real**2 + spec.imag**2, n=2048, axis=-1)
        lag_min, lag_max = int(SR24 / 380.0), int(SR24 / 55.0)
        sl = ac[:, lag_min : lag_max + 1] / e0[:, None]
        pk = sl.argmax(axis=-1)
        mx = sl[np.arange(n_fr), pk]
        f0_wide = np.where((mx > 0.32) & (e0 >= 1e-5), SR24 / (lag_min + pk), 0.0)
        nz = f0_wide[f0_wide > 55.0]
        if len(nz) >= 5:
            prior = float(np.median(nz))
            f0_2 = estimate_f0_autocorr_24k(x24, n_fr, prior)
            nz2 = f0_2[f0_2 > 55.0]
            all_f0.append(nz2 if len(nz2) >= 5 else nz)
        elif len(nz_lo) >= 3:
            all_f0.append(nz_lo)
        elif len(nz_hi) >= 3:
            all_f0.append(nz_hi)

        nfft = 1 << max(10, (len(x24) - 1).bit_length())
        W = np.abs(np.fft.rfft(x24, n=nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1.0 / SR24)
        r260 = float(W[(f >= 40.0) & (f < 260.0)].sum() / (W[(f >= 260.0) & (f < 8000.0)].sum() + 1e-12))
        sub260_ratios.append(r260)

        env = np.sqrt(np.maximum(e0, 1e-10))
        act = env > (np.percentile(env, 85) * 0.22)
        act_dur = max(0.3, float(act.sum()) * (HOP24_VOC / SR24))
        k = np.hanning(9)
        k /= k.sum()
        es = np.convolve(env, k, mode="same")
        peaks = (
            (es[1:-1] > es[:-2])
            & (es[1:-1] >= es[2:])
            & act[1:-1]
            & (es[1:-1] > np.percentile(es[act], 35) if act.any() else False)
        )
        syl_rates.append(float(peaks.sum()) / act_dur)

    if all_f0:
        cat = np.concatenate(all_f0)
        f0_med = float(np.clip(np.median(cat), 65.0, 320.0))
        q25, q75 = np.percentile(cat, [25, 75])
        iqr_st = float(12.0 * math.log2(max(q75, 1.0) / max(q25, 1.0)))
    else:
        f0_med, iqr_st = 150.0, 2.5
    f0_gain = float(np.clip(0.95 + 0.12 * (iqr_st - 2.4), 0.78, 1.22))
    med_syl = float(np.median(syl_rates)) if syl_rates else 4.0
    rate = float(np.clip(1.0 + 0.08 * (med_syl - 4.0), 0.90, 1.12))
    return {
        "f0_med": f0_med,
        "iqr_st": iqr_st,
        "f0_gain": f0_gain,
        "rate": rate,
        "sub260_ratio": float(np.median(sub260_ratios)) if sub260_ratios else 0.25,
    }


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


def apply_diffeo_formant_warp_24k(
    log_env: torch.Tensor,
    wp_32: torch.Tensor,
    B32: torch.Tensor,
    taper_7k5: torch.Tensor,
    max_log_slope: float = 0.55,
) -> torch.Tensor:
    """Strictly monotonic diffeomorphic formant warp: exact identity at wp_32=0, zero folding."""
    _, _, Fb = log_env.shape
    log_s = max_log_slope * torch.tanh(torch.matmul(wp_32, B32) / max_log_slope) * taper_7k5.view(1, 1, Fb)
    step = torch.exp(log_s)
    cdf = torch.cumsum(step, dim=-1)
    cdf0 = cdf[:, :, :1]
    cdf_span = (cdf[:, :, -1:] - cdf0).clamp_min(1e-6)
    src_idx = ((cdf - cdf0) / cdf_span) * float(Fb - 1)
    i0 = src_idx.floor().long().clamp(0, Fb - 2)
    frac = src_idx - i0.float()
    v0 = torch.gather(log_env, -1, i0)
    v1 = torch.gather(log_env, -1, i0 + 1)
    return (v0 + frac * (v1 - v0) - log_env).clamp(-1.35, 1.35)


@torch.no_grad()
def build_feat_132_from_S24(S_btf: torch.Tensor, W_ana64_t: torch.Tensor) -> torch.Tensor:
    """Exact train/test matched 132-dim acoustic feature tensor for Gen 15 Apex."""
    _, T, _ = S_btf.shape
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
    return torch.cat(
        [rel, delta, rel_tot.unsqueeze(1), delta_tot.unsqueeze(1), tilt.unsqueeze(1), voic.unsqueeze(1)],
        dim=1,
    )


def compute_ltas64_16k_np(x16: np.ndarray, W_ana64_16: np.ndarray, win16: np.ndarray) -> tuple[np.ndarray, float, float]:
    x16 = active_rms_normalize(x16.astype(np.float32), SR16).astype(np.float32)
    if len(x16) < WIN16:
        x16 = np.pad(x16, (0, WIN16 - len(x16)))
    fr = np.lib.stride_tricks.sliding_window_view(x16, WIN16)[::HOP16]
    P = np.abs(np.fft.rfft(fr * win16[None, :], n=N_FFT16, axis=1)) ** 2
    bp = np.maximum(P @ W_ana64_16.T, 1e-8)
    le = 10.0 * np.log10(bp)
    fe = le.mean(axis=1)
    act = fe > (fe.max() - 25.0)
    if not act.any():
        act = np.ones(len(fe), dtype=bool)
    m = le[act].mean(axis=0)
    m_c = ((m - m.mean()) / 10.0).astype(np.float32)
    P_act = P[act].mean(axis=0)
    freqs = np.fft.rfftfreq(N_FFT16, 1.0 / SR16)
    r260 = float(P_act[(freqs >= 40.0) & (freqs < 260.0)].sum() / (P_act[(freqs >= 260.0) & (freqs < 7500.0)].sum() + 1e-12))
    tilt = float(m_c[40:].mean() - m_c[:20].mean())
    return m_c, r260, tilt


def select_active_frames_16k(
    x16: np.ndarray, T_w: int, W_ana64_16: np.ndarray, win16: np.ndarray, max_frames: int = MAX_REF_FR_V15
) -> tuple[np.ndarray, np.ndarray]:
    x_pad = np.pad(x16.astype(np.float32), (WIN16 - HOP16, WIN16))
    n_f = (len(x_pad) - WIN16) // HOP16 + 1
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN16), strides=(x_pad.strides[0] * HOP16, x_pad.strides[0])
    )
    pwr = (np.abs(np.fft.rfft(frames * win16[None, :], n=N_FFT16, axis=1)) ** 2).T
    bp = W_ana64_16 @ pwr
    log_b = 10.0 * np.log10(np.maximum(bp, 1e-8))
    fr_mean = log_b.mean(axis=0)
    idx_f = np.clip(np.round(np.linspace(0, max(0, n_f - 1), T_w)).astype(np.int64), 0, max(0, n_f - 1))
    log_b_w = log_b[:, idx_f]
    en_w = fr_mean[idx_f]
    pk_db = float(np.percentile(en_w, 92))
    act_idx = np.flatnonzero(en_w >= pk_db - 26.0)
    if len(act_idx) < min(12, T_w):
        act_idx = np.flatnonzero(en_w >= np.percentile(en_w, 35))
    if len(act_idx) == 0:
        act_idx = np.arange(T_w)
    if len(act_idx) > max_frames:
        sel = np.round(np.linspace(0, len(act_idx) - 1, max_frames)).astype(np.int64)
        act_idx = act_idx[sel]
    utt_mean_db = float(en_w[act_idx].mean())
    spec64_utt = np.clip((log_b_w[:, act_idx] - utt_mean_db) / 10.0, -4.0, 3.0).T.astype(np.float32)
    return act_idx, spec64_utt


def _norm_frame_slice(arr_ct: np.ndarray, act_idx: np.ndarray) -> torch.Tensor:
    mu = arr_ct.mean(axis=1, keepdims=True)
    sd = np.sqrt(arr_ct.var(axis=1, keepdims=True) + 1e-5)
    return torch.from_numpy(np.clip((arr_ct - mu) / sd, -8.0, 8.0)[:, act_idx].T.astype(np.float32))


@torch.no_grad()
def wavlm_enroll_v15(sv_model: Any, t16: torch.Tensor, length: int):
    device = t16.device
    lens_t = torch.tensor([length], device=device, dtype=torch.long)
    attn_mask = torch.ones((1, length), device=device, dtype=torch.bool)
    xm = t16
    mu = xm.mean(1, keepdim=True)
    var = ((xm - mu) ** 2).mean(1, keepdim=True)
    x_norm = (xm - mu) / torch.sqrt(var + 1e-7)
    feat_lens = sv_model.wavlm._get_feat_extract_output_lengths(lens_t)
    use_bf16 = device.type == "cuda"
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        w_in = x_norm.to(torch.bfloat16) if use_bf16 else x_norm.float()
        out_w = sv_model.wavlm(w_in, attention_mask=attn_mask, output_hidden_states=True)
        hs = torch.stack(out_w.hidden_states, dim=0)
        w_sv = F.softmax(sv_model.feature_weight, dim=0).view(25, 1, 1, 1)
        x_raw = (hs * w_sv).sum(0).transpose(1, 2) + 1e-6
        x_early = (0.5 * (hs[4] + hs[8])).transpose(1, 2)
        x_mid = (0.5 * (hs[12] + hs[16])).transpose(1, 2)
        mu_x = x_raw.mean(2, keepdim=True)
        std_x = torch.sqrt(((x_raw - mu_x) ** 2).mean(2, keepdim=True) + 1e-5)
        xn = (x_raw - mu_x) / std_x
        o1 = sv_model.layer1(xn)
        o2 = sv_model.layer2(o1)
        o3 = sv_model.layer3(o2)
        o4 = sv_model.layer4(o3)
        feat = F.relu(sv_model.conv(torch.cat([o2, o3, o4], dim=1)))
        pool = sv_model.bn(sv_model.pooling(feat))
        sv_emb = F.normalize(sv_model.linear(pool), dim=-1)
        lstats = []
        for li in (8, 12, 16, 20, 24):
            hl = hs[li].float()
            lm = hl.mean(dim=1)
            ls = torch.sqrt(hl.var(dim=1, unbiased=False) + 1e-5)
            lstats.append(F.normalize(torch.cat([lm, ls], dim=-1), dim=-1)[0])
    return (
        sv_emb.float()[0],
        x_raw.float()[0].cpu().numpy(),
        x_early.float()[0].cpu().numpy(),
        x_mid.float()[0].cpu().numpy(),
        int(feat_lens[0].item()),
        F.normalize(pool.float()[0], dim=-1),
        torch.stack(lstats, dim=0),
    )


def wavlm_sv_pool_layers_diff(sv_model: Any, y16_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched WavLM-Large forward returning (sv [B,256], pool [B,3072], lstats [B,5,2048])."""
    mu = y16_n.mean(1, keepdim=True)
    var = ((y16_n - mu) ** 2).mean(1, keepdim=True)
    x_norm = (y16_n - mu) / torch.sqrt(var + 1e-7)
    use_bf16 = y16_n.device.type == "cuda"
    w_in = x_norm.to(torch.bfloat16) if use_bf16 else x_norm.float()
    out_w = sv_model.wavlm(w_in, output_hidden_states=True)
    hs = torch.stack(out_w.hidden_states, dim=0)
    w_sv = F.softmax(sv_model.feature_weight, dim=0).view(25, 1, 1, 1)
    x_raw = (hs * w_sv).sum(0).transpose(1, 2) + 1e-6
    mu_x = x_raw.mean(2, keepdim=True)
    std_x = torch.sqrt(((x_raw - mu_x) ** 2).mean(2, keepdim=True) + 1e-5)
    xn = (x_raw - mu_x) / std_x
    o1 = sv_model.layer1(xn)
    o2 = sv_model.layer2(o1)
    o3 = sv_model.layer3(o2)
    o4 = sv_model.layer4(o3)
    feat = F.relu(sv_model.conv(torch.cat([o2, o3, o4], dim=1)))
    pool = sv_model.bn(sv_model.pooling(feat))
    sv_emb = F.normalize(sv_model.linear(pool), dim=-1)
    lstats = []
    for li in (8, 12, 16, 20, 24):
        hl = hs[li].float()
        lm = hl.mean(dim=1)
        ls = torch.sqrt(hl.var(dim=1, unbiased=False) + 1e-5)
        lstats.append(F.normalize(torch.cat([lm, ls], dim=-1), dim=-1))
    return sv_emb.float(), F.normalize(pool.float(), dim=-1), torch.stack(lstats, dim=1)


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, d_model: int, n_heads: int = 8, ffn_mult: int = 2, drop: float = 0.06, attn_drop: float = 0.08):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_drop = float(attn_drop)
        self.q_ln = nn.LayerNorm(q_dim)
        self.kv_ln = nn.LayerNorm(kv_dim)
        self.q_proj = nn.Linear(q_dim, d_model)
        self.k_proj = nn.Linear(kv_dim, d_model)
        self.v_proj = nn.Linear(kv_dim, d_model)
        self.out_proj = nn.Linear(d_model, q_dim)
        self.drop = nn.Dropout(drop)
        self.ffn_ln = nn.LayerNorm(q_dim)
        self.ffn1 = nn.Linear(q_dim, q_dim * ffn_mult)
        self.ffn2 = nn.Linear(q_dim * ffn_mult, q_dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        Lkv = kv_in.shape[1]
        qn = self.q_ln(q_in)
        kvn = self.kv_ln(kv_in)
        q = self.q_proj(qn).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(B, Lkv, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(B, Lkv, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = kv_mask.view(B, 1, 1, Lkv).expand(B, self.n_heads, Lq, Lkv) if kv_mask is not None else None
        dp = self.attn_drop if (self.training and attn_mask is None) else 0.0
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        ctx = ctx.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        x = q_in + self.drop(self.out_proj(ctx))
        return x + self.drop(self.ffn2(F.silu(self.ffn1(self.ffn_ln(x)))))


class PerceiverRefEncoderV15(nn.Module):
    """Multi-Layer WavLM (SV + Early L4+L8 + Mid L12+L16) + 64-ERB Spectrum Perceiver Encoder."""

    def __init__(self, m_protos: int = 48, d_ref: int = 320, n_heads: int = 8, n_layers: int = 3):
        super().__init__()
        self.m_protos = m_protos
        self.d_ref = d_ref
        self.xsv_drop = nn.Dropout(0.18)
        self.xem_drop = nn.Dropout(0.20)
        self.xsv_stem = nn.Sequential(nn.Linear(1024, 128, bias=False), nn.LayerNorm(128), nn.SiLU())
        self.xea_stem = nn.Sequential(nn.Linear(1024, 96, bias=False), nn.LayerNorm(96), nn.SiLU())
        self.xmd_stem = nn.Sequential(nn.Linear(1024, 96, bias=False), nn.LayerNorm(96), nn.SiLU())
        self.spec_stem = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU())
        self.fuse_stem = nn.Sequential(nn.Linear(448, d_ref), nn.LayerNorm(d_ref), nn.SiLU(), nn.Dropout(0.10))
        self.latents = nn.Parameter(torch.randn(1, m_protos, d_ref) * 0.02)
        self.cross_layers = nn.ModuleList([
            MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=n_heads, ffn_mult=2, drop=0.06, attn_drop=0.08)
            for _ in range(n_layers)
        ])
        self.self_layers = nn.ModuleList([
            MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=n_heads, ffn_mult=2, drop=0.06, attn_drop=0.08)
            for _ in range(n_layers)
        ])
        self.out_ln = nn.LayerNorm(d_ref)

    def forward(
        self,
        xsv_b: torch.Tensor,
        xem_b: torch.Tensor,
        spec64_b: torch.Tensor,
        mask_b: torch.Tensor,
    ) -> torch.Tensor:
        B = xsv_b.shape[0]
        rel64 = spec64_b - spec64_b.mean(dim=-1, keepdim=True)
        xea, xmd = xem_b.chunk(2, dim=-1)
        f_sv = self.xsv_stem(self.xsv_drop(xsv_b))
        f_ea = self.xea_stem(self.xem_drop(xea))
        f_md = self.xmd_stem(self.xem_drop(xmd))
        f_sp = self.spec_stem(torch.cat([spec64_b, rel64], dim=-1))
        fr_emb = self.fuse_stem(torch.cat([f_sv, f_ea, f_md, f_sp], dim=-1))
        lat = self.latents.expand(B, -1, -1)
        for ca, sa in zip(self.cross_layers, self.self_layers):
            lat = ca(lat, fr_emb, kv_mask=mask_b)
            lat = sa(lat, lat, kv_mask=None)
        return self.out_ln(lat)


class GlobalRefTokensV15(nn.Module):
    def __init__(self, spk_raw_dim: int = 515, n_tokens: int = 12, d_ref: int = 320, hidden: int = 320):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_ref = d_ref
        self.in_drop = nn.Dropout(0.14)
        self.trunk = nn.Sequential(nn.Linear(spk_raw_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.12))
        self.tok_out = nn.Linear(hidden, n_tokens * d_ref)

    def forward(self, spk_raw: torch.Tensor) -> torch.Tensor:
        x = torch.cat([
            spk_raw[:, :256] / 16.0,
            spk_raw[:, 256:448] / 14.0,
            spk_raw[:, 448:512] / 2.5,
            spk_raw[:, 512:515],
        ], dim=-1)
        return self.tok_out(self.trunk(self.in_drop(x))).view(spk_raw.shape[0], self.n_tokens, self.d_ref)


class CrossAttnRes(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int = 320, attn_dim: int = 320, out_dim: int | None = None, n_heads: int = 8, zero_init_out: bool = True):
        super().__init__()
        self.attn_dim = attn_dim
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.q_ln = nn.LayerNorm(q_dim)
        self.kv_ln = nn.LayerNorm(kv_dim)
        self.q_proj = nn.Linear(q_dim, attn_dim)
        self.k_proj = nn.Linear(kv_dim, attn_dim)
        self.v_proj = nn.Linear(kv_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, out_dim or q_dim)
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, T, _ = q_in.shape
        M = kv_in.shape[1]
        qn = self.q_ln(q_in)
        kvn = self.kv_ln(kv_in)
        q = self.q_proj(qn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=(0.08 if self.training else 0.0))
        return self.out_proj(ctx.transpose(1, 2).contiguous().view(B, T, self.attn_dim))


class Res2DBlockFiLM(nn.Module):
    def __init__(self, ch: int, spk_d: int):
        super().__init__()
        self.gn1 = nn.GroupNorm(min(8, ch), ch)
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(min(8, ch), ch)
        self.film = nn.Linear(spk_d, 2 * ch)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.gn1(x)))
        h = self.gn2(h)
        gam, bet = self.film(c_spk).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gam)[:, :, None, None]) + 0.5 * bet[:, :, None, None]
        return x + self.c2(F.silu(h))


class ComplexBandRefiner24k(nn.Module):
    """2D Frequency-Aware Harmonic/Formant STFT Refiner on `S_mid` (`[B, T, 513]`)."""

    def __init__(self, spk_d: int = 256, d_ref: int = 320, base_ch: int = 24, freqs_24: torch.Tensor | None = None, rot_mode: str = "zero"):
        super().__init__()
        self.rot_mode = str(rot_mode)
        if freqs_24 is None:
            freqs_24 = torch.from_numpy(np.fft.rfftfreq(N_FFT24, 1.0 / SR24).astype(np.float32))
        self.register_buffer("freqs_24", freqs_24.clone())
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        self.stem = nn.Conv2d(7, c1, kernel_size=3, padding=1)
        self.enc1 = Res2DBlockFiLM(c1, spk_d)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.enc2 = Res2DBlockFiLM(c2, spk_d)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.enc3 = Res2DBlockFiLM(c3, spk_d)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1))
        self.mid1 = Res2DBlockFiLM(c4, spk_d)
        self.mid_xattn = CrossAttnRes(q_dim=c4, kv_dim=d_ref, attn_dim=256, out_dim=c4, n_heads=8, zero_init_out=True)
        self.mid2 = Res2DBlockFiLM(c4, spk_d)

        self.dec3 = nn.Sequential(nn.Conv2d(c4 + c3, c3, kernel_size=3, padding=1))
        self.dblk3 = Res2DBlockFiLM(c3, spk_d)
        self.dec2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1))
        self.dblk2 = Res2DBlockFiLM(c2, spk_d)
        self.dec1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1))
        self.dblk1 = Res2DBlockFiLM(c1, spk_d)
        self.out_gn = nn.GroupNorm(min(8, c1), c1)
        self.out_conv = nn.Conv2d(c1, 5, kernel_size=3, padding=1)

    def forward(
        self,
        S_mid_btf: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        c_spk: torch.Tensor,
        R_tot: torch.Tensor | None = None,
        bass_cap: float | None = 0.0,
        lm_base_btf: torch.Tensor | None = None,
        phase_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, Fb = S_mid_btf.shape
        mag = torch.sqrt(S_mid_btf.real.pow(2) + S_mid_btf.imag.pow(2) + 1e-10)
        lm = torch.log(mag)
        lm_n = ((lm + 4.5) / 2.5).clamp(-3.5, 3.0)
        dt_lm = torch.zeros_like(lm_n)
        dt_lm[:, 1:, :] = (lm_n[:, 1:, :] - lm_n[:, :-1, :]).clamp(-2.5, 2.5)
        df_lm = torch.zeros_like(lm_n)
        df_lm[:, :, 1:] = (lm_n[:, :, 1:] - lm_n[:, :, :-1]).clamp(-2.5, 2.5)

        u_re = S_mid_btf.real / mag
        u_im = S_mid_btf.imag / mag
        d_cos = torch.zeros_like(u_re)
        d_sin = torch.zeros_like(u_im)
        d_cos[:, 1:, :] = u_re[:, 1:, :] * u_re[:, :-1, :] + u_im[:, 1:, :] * u_im[:, :-1, :]
        d_sin[:, 1:, :] = u_im[:, 1:, :] * u_re[:, :-1, :] - u_re[:, 1:, :] * u_im[:, :-1, :]

        f0_safe = f0_hz.clamp(55.0, 460.0).unsqueeze(-1)
        h_cos = torch.cos(2.0 * math.pi * self.freqs_24.view(1, 1, Fb) / f0_safe) * voic_w
        vw_b = voic_w.expand(B, T, Fb)

        fr_rms = torch.sqrt(mag.pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        env_gate = (fr_rms / 0.015).clamp(0.0, 1.0)
        is_unit_phase = (self.rot_mode == "unit_phase") and (phase_gate is not None)
        add_scale = env_gate * fr_rms * (0.16 if is_unit_phase else 0.14)

        x_in = torch.stack([lm_n, dt_lm, df_lm, d_cos, d_sin, h_cos, vw_b], dim=1)
        with torch.amp.autocast(S_mid_btf.device.type, dtype=torch.bfloat16, enabled=(S_mid_btf.device.type == "cuda")):
            e1 = self.enc1(F.silu(self.stem(x_in)), c_spk)
            e2 = self.enc2(F.silu(self.down1(e1)), c_spk)
            e3 = self.enc3(F.silu(self.down2(e2)), c_spk)
            m = self.mid1(F.silu(self.down3(e3)), c_spk)
            if R_tot is not None:
                m_q = m.mean(dim=-1).transpose(1, 2)
                m_ctx = self.mid_xattn(m_q, R_tot).transpose(1, 2).unsqueeze(-1)
                m = m + m_ctx
            m = self.mid2(m, c_spk)

            u3 = F.interpolate(m, size=e3.shape[-2:], mode="bilinear", align_corners=False)
            d3 = self.dblk3(F.silu(self.dec3(torch.cat([u3, e3], dim=1))), c_spk)
            u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dblk2(F.silu(self.dec2(torch.cat([u2, e2], dim=1))), c_spk)
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dblk1(F.silu(self.dec1(torch.cat([u1, e1], dim=1))), c_spk)
            raw = self.out_conv(F.silu(self.out_gn(d1))).float()

        dlm_cap = 0.55 if is_unit_phase else 0.45
        d_lm = dlm_cap * torch.tanh(raw[:, 0] / dlm_cap) * env_gate
        bw = ((280.0 - self.freqs_24) / 100.0).clamp(0.0, 1.0).view(1, 1, Fb)
        if bass_cap is not None:
            if lm_base_btf is not None:
                avail = (float(bass_cap) - lm_base_btf).clamp_min(0.0)
                d_lm = d_lm * (1.0 - bw) + torch.minimum(d_lm, avail) * bw
            else:
                d_lm = d_lm * (1.0 - bw) + torch.minimum(d_lm, d_lm.new_tensor(0.0)) * bw

        a_re = torch.tanh(raw[:, 3]) * add_scale
        a_im = torch.tanh(raw[:, 4]) * add_scale
        if bass_cap is not None:
            ab_w = ((self.freqs_24 - 160.0) / 120.0).clamp(0.0, 1.0).view(1, 1, Fb)
            a_re = a_re * ab_w
            a_im = a_im * ab_w

        if self.rot_mode == "zero":
            return S_mid_btf * min_phase_24k(d_lm) + torch.complex(a_re, a_im)
        if is_unit_phase:
            p_scale = 1.25 * torch.tanh(phase_gate)
            phi_2d = p_scale * torch.tanh(raw[:, 2]) * env_gate * voic_w
            rot_fac = torch.complex(torch.cos(phi_2d), torch.sin(phi_2d))
            return S_mid_btf * min_phase_24k(d_lm) * rot_fac + torch.complex(a_re, a_im)
        if self.rot_mode == "pure_phase":
            phi = 0.25 * torch.tanh(raw[:, 2] / 0.25) * env_gate
            rot_fac = torch.complex(torch.cos(phi), torch.sin(phi))
        else:
            d_re = 0.30 * torch.tanh(raw[:, 1] / 0.30) * env_gate
            d_im = 0.30 * torch.tanh(raw[:, 2] / 0.30) * env_gate
            if self.rot_mode == "bass_cap" and bass_cap is not None:
                d_re = d_re * (1.0 - bw) + d_re.clamp_max(0.0) * bw
            rot_fac = torch.complex(1.0 + d_re, d_im)
        return S_mid_btf * min_phase_24k(d_lm) * rot_fac + torch.complex(a_re, a_im)


class HNAspirationHead24k(nn.Module):
    """Gen 16 physical Harmonic-vs-Noise (H+N) glottal aspiration & inter-harmonic valley head at 24 kHz."""

    def __init__(
        self,
        h_dim: int = 512,
        spk_d: int = 256,
        B64: torch.Tensor | None = None,
        freqs_24: torch.Tensor | None = None,
    ):
        super().__init__()
        if B64 is None:
            B64 = build_erb_basis_24k(64, 50.0, 11800.0)
        if freqs_24 is None:
            freqs_24 = torch.from_numpy(np.fft.rfftfreq(N_FFT24, 1.0 / SR24).astype(np.float32))
        self.register_buffer("B64", B64.clone())
        self.register_buffer("freqs_24", freqs_24.clone())
        hp = ((freqs_24 - 320.0) / 330.0).clamp(0.0, 1.0)
        hp = 0.5 - 0.5 * torch.cos(math.pi * hp)
        self.register_buffer("asp_hp", hp)

        self.fc_h = nn.Linear(h_dim, 128)
        self.fc_s = nn.Linear(spk_d, 128)
        nn.init.zeros_(self.fc_h.weight)
        nn.init.zeros_(self.fc_h.bias)
        nn.init.zeros_(self.fc_s.weight)
        nn.init.zeros_(self.fc_s.bias)

    def forward(
        self,
        S_in_btf: torch.Tensor,
        hc: torch.Tensor,
        c_spk: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        d_hn: torch.Tensor | None = None,
        det_seed: int | None = 20261224,
    ) -> torch.Tensor:
        B, T, Fb = S_in_btf.shape
        mag = torch.sqrt(S_in_btf.real.pow(2) + S_in_btf.imag.pow(2) + 1e-10)
        fr_rms = torch.sqrt(mag.pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        env_gate = (fr_rms / 0.015).clamp(0.0, 1.0)

        raw = self.fc_h(hc) + self.fc_s(c_spk).unsqueeze(1)
        if d_hn is not None:
            raw = raw + d_hn.unsqueeze(1)

        asp_b = 0.28 * torch.tanh(raw[:, :, :64] / 0.28) * env_gate
        damp_b = 0.35 * torch.tanh(raw[:, :, 64:] / 0.35) * env_gate

        asp_f = torch.matmul(asp_b, self.B64) * self.asp_hp.view(1, 1, Fb)
        damp_f = torch.matmul(damp_b, self.B64) * self.asp_hp.view(1, 1, Fb)

        f0_safe = f0_hz.clamp(55.0, 460.0).unsqueeze(-1)
        h_cos = torch.cos(2.0 * math.pi * self.freqs_24.view(1, 1, Fb) / f0_safe)
        m_harm = torch.sigmoid(5.5 * (h_cos - 0.30))
        valley_w = (1.0 - 0.70 * m_harm) * voic_w + 0.35 * (1.0 - voic_w)

        env_smooth = F.avg_pool1d(
            F.pad(mag.reshape(B * T, 1, Fb), (4, 4), mode="reflect"), kernel_size=9, stride=1
        ).reshape(B, T, Fb)

        if (not self.training) and (det_seed is not None):
            gen = torch.Generator(device=S_in_btf.device).manual_seed(det_seed)
            phi = torch.rand((B, T, Fb), device=S_in_btf.device, generator=gen) * (2.0 * math.pi)
        else:
            phi = torch.rand((B, T, Fb), device=S_in_btf.device) * (2.0 * math.pi)

        S_damped = S_in_btf * (1.0 - damp_f * (1.0 - m_harm) * voic_w)
        asp_mag = env_smooth * asp_f * valley_w
        S_asp = torch.complex(asp_mag * torch.cos(phi), asp_mag * torch.sin(phi))
        return S_damped + S_asp


class SpkWaveGlottalHead24k(nn.Module):
    """Gen 20 Speaker-Conditioned Time-Domain Glottal & Studio Waveform Refiner at 24 kHz."""

    def __init__(self, spk_d: int = 256, td_c: int = 80):
        super().__init__()
        self.dils = (1, 2, 4, 8, 16, 32)
        self.td_in = nn.Conv1d(2, td_c, kernel_size=7, padding=3)
        self.td_dws = nn.ModuleList([
            nn.Conv1d(td_c, td_c, kernel_size=5, dilation=d, groups=td_c, padding=2 * d)
            for d in self.dils
        ])
        self.td_films = nn.ModuleList([nn.Linear(spk_d, 2 * td_c) for _ in self.dils])
        self.td_fg = nn.ModuleList([nn.Conv1d(td_c, 2 * td_c, kernel_size=1) for _ in self.dils])
        self.td_res = nn.ModuleList([nn.Conv1d(td_c, td_c, kernel_size=1) for _ in self.dils])
        self.td_sk = nn.ModuleList([nn.Conv1d(td_c, td_c, kernel_size=1) for _ in self.dils])
        self.td_o1 = nn.Conv1d(td_c, td_c, kernel_size=1)
        self.td_o2 = nn.Conv1d(td_c, 1, kernel_size=1)
        nn.init.zeros_(self.td_o2.weight)
        nn.init.zeros_(self.td_o2.bias)
        for fl in self.td_films:
            nn.init.zeros_(fl.weight)
            nn.init.zeros_(fl.bias)

    def forward(
        self,
        y_stft: torch.Tensor,
        c_spk: torch.Tensor,
        d_wfilm: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        w = y_stft.unsqueeze(1)
        w_pre = w - 0.95 * F.pad(w[:, :, :-1], (1, 0))
        local_rms = torch.sqrt(
            F.avg_pool1d(F.pad(w.pow(2), (192, 192), mode="reflect"), kernel_size=385, stride=1) + 1e-10
        )
        env_gate = (local_rms / 0.008).clamp(0.0, 1.0)
        with torch.amp.autocast(y_stft.device.type, dtype=torch.bfloat16, enabled=(y_stft.device.type == "cuda")):
            ht = F.silu(self.td_in(torch.cat([w, w_pre], dim=1)))
            sk = torch.zeros_like(ht)
            for li in range(len(self.dils)):
                u = self.td_dws[li](ht)
                fl_out = self.td_films[li](c_spk)
                if d_wfilm is not None:
                    fl_out = fl_out + d_wfilm[li].to(fl_out.dtype)
                gam, bet = fl_out.chunk(2, dim=-1)
                u = u * (1.0 + 0.5 * torch.tanh(gam).unsqueeze(-1)) + 0.5 * bet.unsqueeze(-1)
                fa, ga = self.td_fg[li](u).chunk(2, dim=1)
                z = torch.tanh(fa) * torch.sigmoid(ga)
                ht = ht + 0.50 * self.td_res[li](z)
                sk = sk + self.td_sk[li](z)
            td_raw = self.td_o2(F.silu(self.td_o1(F.silu(sk * (1.0 / math.sqrt(len(self.dils))))))).float()
        delta = env_gate * (0.22 * torch.tanh(td_raw / 0.22))
        return (w + delta).squeeze(1)


class VocosSTFTApex24k(nn.Module):
    """Gen 15 Apex / Gen 16 ApexV2 (H+N) / Gen 20 ApexV3 (Unit-2D-Phase + SpkWaveGlottalHead24k) Single-Stage 24 kHz Voice Cloner."""

    def __init__(
        self,
        W_ana64_24k: torch.Tensor,
        use_refiner2d: bool = True,
        rot_mode: str = "zero",
        use_hn_head: bool = False,
        use_v3_gen20: bool = False,
    ):
        super().__init__()
        self.use_refiner2d = bool(use_refiner2d)
        self.use_v3_gen20 = bool(use_v3_gen20)
        self.rot_mode = "unit_phase" if self.use_v3_gen20 else str(rot_mode)
        self.use_hn_head = bool(use_hn_head or self.use_v3_gen20)
        self.register_buffer("B128", build_erb_basis_24k(128, 50.0, 11800.0))
        self.register_buffer("B64", build_erb_basis_24k(64, 50.0, 11800.0))
        self.register_buffer("B32", build_erb_basis_24k(32, 50.0, 7500.0))
        self.register_buffer("W64", W_ana64_24k.clone())
        freqs = np.fft.rfftfreq(N_FFT24, 1.0 / SR24).astype(np.float32)
        taper = np.clip((7500.0 - freqs) / (7500.0 - 5200.0), 0.0, 1.0)
        taper = 0.5 - 0.5 * np.cos(math.pi * taper)
        self.register_buffer("warp_taper_7k5", torch.from_numpy(taper.astype(np.float32)))
        self.register_buffer("freqs_24", torch.from_numpy(freqs))
        self.register_buffer("hann", torch.hann_window(WIN24_VOC, periodic=True))
        self.register_buffer("smooth_kern", torch.tensor([[[0.25, 0.50, 0.25]]], dtype=torch.float32))

        d_ref, spk_in_dim, spk_d, h_dim = 320, 515, 256, 512
        self.ref_enc = PerceiverRefEncoderV15(m_protos=48, d_ref=d_ref, n_heads=8, n_layers=3)
        self.global_tok = GlobalRefTokensV15(spk_raw_dim=spk_in_dim, n_tokens=12, d_ref=d_ref, hidden=320)
        self.spk_net = nn.Sequential(
            nn.Linear(spk_in_dim, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, spk_d), nn.LayerNorm(spk_d),
        )
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(132 + 64 + 2, h_dim)
        self.blocks = nn.ModuleList([ConvNeXtBlockFiLM(h_dim, spk_d, kernel_size=7, mult=2) for _ in range(8)])
        self.xattn_b2 = CrossAttnRes(q_dim=h_dim, kv_dim=d_ref, attn_dim=320, out_dim=h_dim, n_heads=8, zero_init_out=True)
        self.xattn_b5 = CrossAttnRes(q_dim=h_dim, kv_dim=d_ref, attn_dim=320, out_dim=h_dim, n_heads=8, zero_init_out=True)
        self.gru = nn.GRU(h_dim, h_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.out_ln = nn.LayerNorm(h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)
        self.phon_proj = nn.Linear(h_dim, h_dim)
        self.hc_xattn = CrossAttnRes(q_dim=h_dim * 2, kv_dim=d_ref, attn_dim=320, out_dim=h_dim, n_heads=8, zero_init_out=True)

        self.head_smooth = nn.Linear(h_dim, 224)
        self.spk_lti = nn.Linear(spk_d, 224)
        self.hg48_head = nn.Linear(h_dim, 48)
        self.hg48_lti = nn.Linear(spk_d, 48)
        self.hp24_head = nn.Linear(h_dim, 24)
        self.hp24_lti = nn.Linear(spk_d, 24)
        self.studio_eq = nn.Parameter(torch.zeros(128))
        if self.use_refiner2d:
            self.refiner2d = ComplexBandRefiner24k(
                spk_d=spk_d, d_ref=d_ref, base_ch=24, freqs_24=self.freqs_24, rot_mode=self.rot_mode
            )
        else:
            self.refiner2d = None
        if self.use_hn_head:
            self.hn_head: HNAspirationHead24k | None = HNAspirationHead24k(
                h_dim=h_dim, spk_d=spk_d, B64=self.B64, freqs_24=self.freqs_24
            )
        else:
            self.hn_head = None
        if self.use_v3_gen20:
            self.phase_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1))
            self.wave_head: SpkWaveGlottalHead24k | None = SpkWaveGlottalHead24k(spk_d=spk_d, td_c=80)
        else:
            self.phase_gate = None
            self.wave_head = None

    def encode_ref(
        self,
        xsv_b: torch.Tensor,
        xem_b: torch.Tensor,
        spec64_b: torch.Tensor,
        mask_b: torch.Tensor,
        spk_raw: torch.Tensor,
    ) -> torch.Tensor:
        R_48 = self.ref_enc(xsv_b, xem_b, spec64_b, mask_b)
        return torch.cat([R_48, self.global_tok(spk_raw)], dim=1)

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        return c + delta_z if delta_z is not None else c

    def _smooth_t(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] < 3:
            return x
        C = x.shape[2]
        return F.conv1d(
            F.pad(x.transpose(1, 2), (1, 1), mode="reflect"),
            self.smooth_kern.expand(C, 1, 3),
            groups=C,
        ).transpose(1, 2)

    def forward(
        self,
        S_base_bft: torch.Tensor,
        length: int,
        feat_132: torch.Tensor,
        log_env: torch.Tensor,
        f0_hz: torch.Tensor,
        c_spk: torch.Tensor,
        R_tot: torch.Tensor | None = None,
        bass_cap: float | None = 0.0,
        d_lti: torch.Tensor | None = None,
        d_hg48: torch.Tensor | None = None,
        d_hp24: torch.Tensor | None = None,
        d_hn: torch.Tensor | None = None,
        d_wfilm: list[torch.Tensor] | None = None,
        lora_hs: tuple[torch.Tensor, torch.Tensor] | None = None,
        lora_cap: float | None = 0.15,
    ) -> torch.Tensor:
        B, _, T = feat_132.shape
        S_btf = S_base_bft.transpose(1, 2)

        voic_f0 = (f0_hz > 55.0).float()
        voic_ac = torch.sigmoid((feat_132[:, 131, :] + 0.10) * 3.2)
        voic_w = (0.60 * voic_f0 + 0.40 * voic_ac).clamp(0.0, 1.0).unsqueeze(-1)
        log_f0 = torch.where(f0_hz > 55.0, torch.log2(f0_hz.clamp_min(55.0) / 150.0), torch.zeros_like(f0_hz)).unsqueeze(-1)

        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_132.transpose(1, 2), c_in, log_f0, voic_w], dim=-1)))
        for bi, blk in enumerate(self.blocks):
            x = blk(x, c_spk)
            if bi == 2 and R_tot is not None:
                x = x + self.xattn_b2(x, R_tot)
            if bi == 5 and R_tot is not None:
                x = x + self.xattn_b5(x, R_tot)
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
            dr = (hc @ lora_hs[0]) @ lora_hs[1]
            if lora_cap is not None and lora_cap > 0.0:
                dr = self._smooth_t(float(lora_cap) * torch.tanh(dr / float(lora_cap)))
            raw = raw + dr
        if d_lti is not None:
            raw = raw + d_lti.unsqueeze(1)

        lgv_cap = 2.20 if self.use_v3_gen20 else 2.10
        lgu_cap = 0.70 if self.use_v3_gen20 else 0.65
        hg_cap = 1.25 if self.use_v3_gen20 else 1.15
        hp_cap_m = 0.75 if self.use_v3_gen20 else 0.55
        wp_slope = 0.62 if self.use_v3_gen20 else 0.55
        lm_lim = 2.40 if self.use_v3_gen20 else 2.30

        lg_v = self._smooth_t(lgv_cap * torch.tanh(raw[:, :, :128] / lgv_cap))
        lg_u = self._smooth_t(lgu_cap * torch.tanh(raw[:, :, 128:192] / lgu_cap))
        wp_32 = self._smooth_t(raw[:, :, 192:224])

        hg_in = self.hg48_head(hc) + self.hg48_lti(c_spk).unsqueeze(1)
        if d_hg48 is not None:
            hg_in = hg_in + d_hg48.unsqueeze(1)
        hg48 = self._smooth_t(hg_cap * torch.tanh(hg_in / hg_cap))

        f0_safe = f0_hz.clamp(55.0, 460.0).unsqueeze(-1)
        h_pos = self.freqs_24.view(1, 1, -1) / f0_safe - 1.0
        h_taper = ((48.5 - (h_pos + 1.0)) / 5.0).clamp(0.0, 1.0) * (h_pos >= -0.5).float()
        h_idx = h_pos.clamp(0.0, 46.999)
        hi0 = h_idx.floor().long()
        hf = h_idx - hi0.float()
        ho_lm = (torch.gather(hg48, -1, hi0) + hf * (torch.gather(hg48, -1, hi0 + 1) - torch.gather(hg48, -1, hi0))) * h_taper * voic_w

        hp_in = self.hp24_head(hc) + self.hp24_lti(c_spk).unsqueeze(1)
        if d_hp24 is not None:
            hp_in = hp_in + d_hp24.unsqueeze(1)
        hp24_raw = self._smooth_t(hp_cap_m * torch.tanh(hp_in / hp_cap_m))
        hp24 = torch.cat([torch.zeros_like(hp24_raw[:, :, :1]), hp24_raw[:, :, 1:]], dim=-1)
        p_taper = ((24.5 - (h_pos + 1.0)) / 4.0).clamp(0.0, 1.0) * (h_pos >= 0.0).float()
        p_idx = h_pos.clamp(0.0, 22.999)
        pi0 = p_idx.floor().long()
        pf = p_idx - pi0.float()
        hp_rad = (torch.gather(hp24, -1, pi0) + pf * (torch.gather(hp24, -1, pi0 + 1) - torch.gather(hp24, -1, pi0))) * p_taper * voic_w

        warp_lm = apply_diffeo_formant_warp_24k(log_env, wp_32, self.B32, self.warp_taper_7k5, max_log_slope=wp_slope) * voic_w
        st_eq = 0.35 * torch.tanh(self.studio_eq / 0.35).view(1, 1, 128)
        lm_v = torch.matmul(lg_v + st_eq, self.B128) + warp_lm + ho_lm
        lm_u = torch.matmul(lg_u, self.B64) + torch.matmul(st_eq, self.B128)
        lm_tot = (voic_w * lm_v + (1.0 - voic_w) * lm_u).clamp(-lm_lim, lm_lim)

        if bass_cap is not None:
            b_w = ((280.0 - self.freqs_24) / 100.0).clamp(0.0, 1.0).view(1, 1, -1)
            lm_tot = lm_tot * (1.0 - b_w) + torch.minimum(lm_tot, lm_tot.new_tensor(float(bass_cap))) * b_w

        H_rot = torch.complex(torch.cos(hp_rad), torch.sin(hp_rad))
        S_mid_btf = S_btf * min_phase_24k(lm_tot) * H_rot

        if self.refiner2d is not None:
            S_out_btf = self.refiner2d(
                S_mid_btf, f0_hz, voic_w, c_spk, R_tot=R_tot, bass_cap=bass_cap, lm_base_btf=lm_tot, phase_gate=self.phase_gate
            )
        else:
            S_out_btf = S_mid_btf

        if self.hn_head is not None:
            S_out_btf = self.hn_head(S_out_btf, hc, c_spk, f0_hz, voic_w, d_hn=d_hn)

        S_out = S_out_btf.transpose(1, 2).contiguous()
        im = S_out.imag
        im = torch.cat([torch.zeros_like(im[:, :1, :]), im[:, 1:-1, :], torch.zeros_like(im[:, -1:, :])], dim=1)
        y24_stft = torch.istft(torch.complex(S_out.real, im), N_FFT24, HOP24_VOC, WIN24_VOC, self.hann, center=True, length=length)
        if self.wave_head is not None:
            return self.wave_head(y24_stft, c_spk, d_wfilm=d_wfilm)
        return y24_stft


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
    f0_gain: float = 1.0
    tta_adapted: bool = False
    sim_anchor: float = 0.0
    ref_spec64: torch.Tensor | None = None   # [64] mean-centered 64-band active log-spectrum
    d_lti: torch.Tensor | None = None        # [1, 216] (v13) or [1, 224] (v15/v16) static spectral/warp residual
    d_hg32: torch.Tensor | None = None       # [1, 32] static harmonic slope residual (v12/v13)
    d_hp16: torch.Tensor | None = None       # [1, 16] static harmonic phase residual (v13)
    d_hg48: torch.Tensor | None = None       # [1, 48] static harmonic slope residual (v15/v16)
    d_hp24: torch.Tensor | None = None       # [1, 24] static harmonic phase residual (v15/v16)
    d_hn: torch.Tensor | None = None         # [1, 128] static H+N aspiration/valley residual (v16/v20)
    d_wfilm: list[torch.Tensor] | None = None  # 6x [1, 160] SpkWaveGlottalHead24k FiLM residuals (v20)
    pool: torch.Tensor | None = None         # [3072] normalized WavLM-Large pool3072 centroid (v20)
    lstats: torch.Tensor | None = None       # [5, 2048] normalized WavLM-Large L8..L24 stats centroid (v20)
    lora_hs_a: torch.Tensor | None = None    # [416, 4] (v13) or [512, 4] (v15/v16/v20) bounded/smoothed rank-4 adapter A
    lora_hs_b: torch.Tensor | None = None    # [4, 216] (v13) or [4, 224] (v15/v16/v20) bounded/smoothed rank-4 adapter B
    lora_cap: float = 0.18
    arch_ver: str = "v13"

    def to_state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "f0_prior_hz": float(self.f0_prior_hz),
            "sex": self.sex,
            "rate": float(self.rate),
            "f0_gain": float(self.f0_gain),
            "tta_adapted": bool(self.tta_adapted),
            "sim_anchor": float(self.sim_anchor),
            "lora_cap": float(self.lora_cap),
            "arch_ver": str(self.arch_ver),
            "sv": self.sv.detach().cpu().half(),
            "ec": self.ec.detach().cpu().half(),
            "c_spk": self.c_spk.detach().cpu().half(),
            "R_tot": self.R_tot.detach().cpu().half(),
        }
        for k in ("ref_spec64", "d_lti", "d_hg32", "d_hp16", "d_hg48", "d_hp24", "d_hn", "pool", "lstats", "lora_hs_a", "lora_hs_b"):
            t = getattr(self, k)
            if t is not None:
                out[k] = t.detach().cpu().half()
        if self.d_wfilm is not None:
            out["d_wfilm"] = [w.detach().cpu().half() for w in self.d_wfilm]
        return out

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device) -> "CHCV8SpeakerPack":
        def _opt(k: str) -> torch.Tensor | None:
            v = d.get(k)
            return v.to(device=device, dtype=torch.float32) if v is not None else None

        c_spk_t = d["c_spk"].to(device=device, dtype=torch.float32)
        wf_raw = d.get("d_wfilm")
        d_wfilm_t = [w.to(device=device, dtype=torch.float32) for w in wf_raw] if wf_raw is not None else None
        inferred_ver = (
            "v20" if (d_wfilm_t is not None or d.get("pool") is not None)
            else ("v16" if d.get("d_hn") is not None else ("v15" if c_spk_t.shape[-1] == 256 else "v13"))
        )
        default_cap = 0.30 if inferred_ver == "v20" else (0.26 if inferred_ver == "v16" else (0.15 if inferred_ver == "v15" else 0.18))
        return cls(
            name=str(d["name"]),
            f0_prior_hz=float(d["f0_prior_hz"]),
            sex=str(d.get("sex", "female")),
            rate=float(d.get("rate", 1.0)),
            f0_gain=float(d.get("f0_gain", 1.0)),
            tta_adapted=bool(d.get("tta_adapted", False)),
            sim_anchor=float(d.get("sim_anchor", 0.0)),
            lora_cap=float(d.get("lora_cap", default_cap)),
            arch_ver=str(d.get("arch_ver", inferred_ver)),
            sv=d["sv"].to(device=device, dtype=torch.float32),
            ec=d["ec"].to(device=device, dtype=torch.float32),
            c_spk=c_spk_t,
            R_tot=d["R_tot"].to(device=device, dtype=torch.float32),
            ref_spec64=_opt("ref_spec64"),
            d_lti=_opt("d_lti"),
            d_hg32=_opt("d_hg32"),
            d_hp16=_opt("d_hp16"),
            d_hg48=_opt("d_hg48"),
            d_hp24=_opt("d_hp24"),
            d_hn=_opt("d_hn"),
            d_wfilm=d_wfilm_t,
            pool=_opt("pool"),
            lstats=_opt("lstats"),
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
        self.is_apex_v3_gen20 = ("wave_head.td_in.weight" in msd) or (ck.get("arch") == "VocosSTFTApexV3")
        self.is_apex_v2_gen16 = self.is_apex_v3_gen20 or ("hn_head.fc_h.weight" in msd) or (ck.get("arch") == "VocosSTFTApexV2")
        self.is_apex_gen15 = self.is_apex_v2_gen16 or ("refiner2d.stem.weight" in msd) or ("hg48_head.weight" in msd)
        self.is_crown_gen13 = (not self.is_apex_gen15) and ("polisher.out.weight" in msd)
        self.step = int(ck.get("step", -1))

        if self.is_apex_gen15:
            use_ref2d = bool(ck.get("use_refiner2d", "refiner2d.stem.weight" in msd))
            rot_mode = "unit_phase" if self.is_apex_v3_gen20 else str(ck.get("rot_mode", "zero"))
            if self.is_apex_v3_gen20:
                self.arch_name = "VocosSTFTApexV3 (Gen 20 Unit-Phase + SpkWaveGlottalHead24k)"
            elif self.is_apex_v2_gen16:
                self.arch_name = f"VocosSTFTApexV2 (Gen 16 H+N, rot={rot_mode})"
            else:
                self.arch_name = f"VocosSTFTApex24k (Gen 15, rot={rot_mode})"
            self.mod: nn.Module = VocosSTFTApex24k(
                self.W_ana64_24_t,
                use_refiner2d=use_ref2d,
                rot_mode=rot_mode,
                use_hn_head=self.is_apex_v2_gen16,
                use_v3_gen20=self.is_apex_v3_gen20,
            ).to(self.device).eval()
        else:
            self.arch_name = "VocosSTFTCrown24k (Gen 13)" if self.is_crown_gen13 else "VocosSTFTClone24k (Gen 12)"
            self.mod = VocosSTFTClone24k(self.W_ana64_24_t, is_crown_gen13=self.is_crown_gen13).to(self.device).eval()
        miss, unexp = self.mod.load_state_dict(msd, strict=True)
        assert len(miss) == 0 and len(unexp) == 0, f"Unexpected ckpt mismatch: miss={miss}, unexp={unexp}"
        for p in self.mod.parameters():
            p.requires_grad_(False)

        # Gen 20 VocosSTFTApexV3 integrates speaker-conditioned SpkWaveGlottalHead24k directly,
        # eliminating the external speaker-blind 16 MB StudioPolish24k!
        self.polisher: StudioPolish24k | None = None
        if (not self.is_apex_v3_gen20) and polish_path is not None and Path(polish_path).exists():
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
        if self.is_apex_gen15:
            svs, ecs, pools, lstatss, ltass, r260s, tilts, f0_ests = [], [], [], [], [], [], [], []
            ref_xsv, ref_xem, ref_sp, ref_le_means = [], [], [], []
            for idx_r, (wav, sr) in enumerate(ref_wavs[:6]):
                x = np.asarray(wav, dtype=np.float32)
                if x.ndim > 1:
                    x = x.mean(axis=1)
                x16 = np.asarray(active_rms_normalize(resample_poly(x, SR16, int(sr)).astype(np.float32), SR16), dtype=np.float32)
                if f0_prior_hz is None:
                    f0_ests.append(estimate_median_f0_hz(x16))
                lc, r260, tilt = compute_ltas64_16k_np(x16, self.W_ana64_16, self.win16_np)
                ltass.append(torch.from_numpy(lc))
                r260s.append(r260)
                tilts.append(tilt)
                t16 = torch.from_numpy(x16).to(self.device).unsqueeze(0)
                sv_e, xr_sv, xr_ea, xr_md, Tw, pool_e, lstat_e = wavlm_enroll_v15(self.sv_model, t16, len(x16))
                ec_dt = getattr(getattr(self.ecapa2_model, "conv_1", None), "0", None)
                ec_in = t16.to(ec_dt.weight.dtype) if ec_dt is not None else t16
                ec_e = F.normalize(self.ecapa2_model(ec_in).float(), dim=-1)[0]
                svs.append(sv_e)
                ecs.append(ec_e)
                pools.append(pool_e)
                lstatss.append(lstat_e)
                act, sp64 = select_active_frames_16k(x16, Tw, self.W_ana64_16, self.win16_np, MAX_REF_FR_V15)
                ref_xsv.append(_norm_frame_slice(xr_sv[:, :Tw], act))
                ref_xem.append(torch.cat([_norm_frame_slice(xr_ea[:, :Tw], act), _norm_frame_slice(xr_md[:, :Tw], act)], dim=-1))
                ref_sp.append(torch.from_numpy(sp64))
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

            f0_pvec = float(f0_prior_hz) if f0_prior_hz is not None else float(np.median(f0_ests))
            sv_p = F.normalize(torch.stack(svs).mean(0), dim=-1)
            ec_p = F.normalize(torch.stack(ecs).mean(0), dim=-1)
            pool_p = F.normalize(torch.stack(pools).mean(0), dim=-1)
            lstats_p = F.normalize(torch.stack(lstatss).mean(0), dim=-1)
            ltas_p = torch.stack(ltass).mean(0).to(self.device)
            ref_spec64 = torch.stack(ref_le_means).mean(0).detach() if ref_le_means else None
            pvec = torch.tensor(
                [[math.log2(max(f0_pvec, 50.0) / 150.0), (float(np.mean(r260s)) - 0.25) * 2.0, float(np.mean(tilts))]],
                device=self.device,
            )
            xsv_b = torch.cat(ref_xsv, dim=0).unsqueeze(0).to(self.device)
            xem_b = torch.cat(ref_xem, dim=0).unsqueeze(0).to(self.device)
            sp_b = torch.cat(ref_sp, dim=0).unsqueeze(0).to(self.device)
            m_b = torch.ones((1, xsv_b.shape[1]), device=self.device, dtype=torch.bool)
            spk_raw = torch.cat([sv_p.unsqueeze(0) * 16.0, ec_p.unsqueeze(0) * 14.0, ltas_p.unsqueeze(0) * 2.5, pvec], dim=-1)
            R_tot = self.mod.encode_ref(xsv_b, xem_b, sp_b, m_b, spk_raw)
            c_spk = self.mod.encode_spk(spk_raw)
            if self.is_apex_v3_gen20:
                pros = estimate_ref_prosody_2pass(ref_wavs[:6])
                f0_med = float(f0_prior_hz) if f0_prior_hz is not None else float(pros["f0_med"])
                f0_gain = float(pros["f0_gain"])
                rate_out = 1.06
                lora_cap_out = 0.30
                arch_ver_out = "v20"
            elif self.is_apex_v2_gen16:
                pros = estimate_ref_prosody_2pass(ref_wavs[:6])
                f0_med = float(f0_prior_hz) if f0_prior_hz is not None else float(pros["f0_med"])
                f0_gain = float(pros["f0_gain"])
                rate_out = 1.06
                lora_cap_out = 0.26
                arch_ver_out = "v16"
            else:
                f0_med = f0_pvec
                f0_gain = 1.0
                rate_out = 1.0
                lora_cap_out = 0.15
                arch_ver_out = "v15"
            return CHCV8SpeakerPack(
                name=name,
                f0_prior_hz=f0_med,
                sv=sv_p,
                ec=ec_p,
                c_spk=c_spk,
                R_tot=R_tot,
                sex=("male" if f0_pvec < 155.0 else "female"),
                rate=rate_out,
                f0_gain=f0_gain,
                ref_spec64=ref_spec64,
                pool=(pool_p if self.is_apex_v3_gen20 else None),
                lstats=(lstats_p if self.is_apex_v3_gen20 else None),
                lora_cap=lora_cap_out,
                arch_ver=arch_ver_out,
            )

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
        steps: int | None = None,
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

        def _guard():
            return step_lock if step_lock is not None else contextlib.nullcontext()

        if self.is_apex_gen15:
            if self.is_apex_v3_gen20:
                # Gen 20 ApexV3 winning full-batch 6-anchor Phase+Pool TTA (0.6733 SIM-o / 0.7347 EC2 / 0.50% WER / ~12s)
                n_steps = max(1, int(28 if steps is None else steps))
                lora_cap = 0.30
                lr_lora = 0.0085
                kl_thr, kl_w, kl_lin = 0.032, 100.0, 0.5
                mag_w, l1_w, spec_w = 0.16, 0.04, 0.025
                pool_w, layer_w, hp_cap = 0.30, 0.15, 0.30
                use_batched_anc = True
                max_anc = 6
            elif self.is_apex_v2_gen16:
                # Gen 16 ApexV2 winning `s16ab_gold_tta24` hyperparams (0.6385 SIM-o / 0.7125 EC2 / 0.67% WER)
                n_steps = max(1, int(24 if steps is None else steps))
                lora_cap = 0.26
                lr_lora = 0.007
                kl_thr, kl_w, kl_lin = 0.028, 105.0, 1.5
                mag_w, l1_w, spec_w = 0.17, 0.16, 0.025
                pool_w, layer_w, hp_cap = 0.0, 0.0, 0.18
                use_batched_anc = False
                max_anc = 3
            else:
                # Gen 15 Apex winning KL-locked micro-adapter TTA (`mid`, per-anchor grad accumulation)
                n_steps = max(1, int(20 if steps is None else steps))
                lora_cap = 0.15
                lr_lora = 0.005
                kl_thr, kl_w, kl_lin = 0.013, 360.0, 1.5
                mag_w, l1_w, spec_w = 0.42, 0.40, 0.025
                pool_w, layer_w, hp_cap = 0.0, 0.0, 0.0
                use_batched_anc = False
                max_anc = 3
            dz_cap_v15 = max(float(dz_rel_cap), 0.45)
            n_ref_tok = min(48, R_base.shape[1])

            anc = []
            with torch.no_grad():
                y24_list = []
                for w48 in anchor_wavs_48k[:max_anc]:
                    y24 = resample_poly(np.asarray(w48, dtype=np.float32), 1, 2).astype(np.float32)
                    L24_c = min(len(y24), SR24 * 25 // 10)
                    y24_list.append(y24[:L24_c])
                L24_fix = (min(len(x) for x in y24_list) // HOP24_VOC) * HOP24_VOC if (use_batched_anc and y24_list) else 0
                for y24 in y24_list:
                    if use_batched_anc and L24_fix > 0:
                        y24 = y24[:L24_fix]
                    L24_c = len(y24)
                    f0_np = estimate_f0_autocorr_24k(y24, L24_c // HOP24_VOC + 1, pack.f0_prior_hz)
                    with _guard():
                        t24_raw = torch.from_numpy(y24).to(self.device).unsqueeze(0)
                        g_rms = float(torch.sqrt(t24_raw.pow(2).mean().clamp_min(1e-8))) / 0.0708
                        t24 = t24_raw / g_rms
                        S_c = torch.stft(t24, N_FFT24, HOP24_VOC, WIN24_VOC, hann, center=True, return_complex=True)
                        S_btf = S_c.transpose(1, 2)
                        ft_c = build_feat_132_from_S24(S_btf, self.W_ana64_24_t)
                        le_c = compute_smooth_cepstral_env_24k(S_btf, lifter_order=36)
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
            dR = torch.zeros((1, n_ref_tok, R_base.shape[-1]), device=self.device, requires_grad=True)
            d_lti = torch.zeros((1, 224), device=self.device, requires_grad=True)
            d_hg48 = torch.zeros((1, 48), device=self.device, requires_grad=True)
            d_hp24 = torch.zeros((1, 24), device=self.device, requires_grad=True)
            d_hn = torch.zeros((1, 128), device=self.device, requires_grad=True) if self.is_apex_v2_gen16 else None
            d_wfilm = (
                [torch.zeros((1, fl.out_features), device=self.device, requires_grad=True) for fl in self.mod.wave_head.td_films]
                if (self.is_apex_v3_gen20 and self.mod.wave_head is not None)
                else None
            )
            h_dim = self.mod.head_smooth.in_features
            gen = torch.Generator(device=self.device).manual_seed(20261223)
            lora_a = (torch.randn((h_dim, 4), device=self.device, generator=gen) * (1.0 / math.sqrt(h_dim))).detach().requires_grad_(True)
            lora_b = torch.zeros((4, 224), device=self.device, requires_grad=True)

            lti_ps = [d_lti, d_hg48, d_hp24] + ([d_hn] if d_hn is not None else [])
            opt_groups = [
                {"params": [dz], "lr": 0.030},
                {"params": [dR], "lr": 0.020},
                {"params": lti_ps, "lr": 0.014},
                {"params": [lora_a, lora_b], "lr": lr_lora},
            ]
            if d_wfilm is not None:
                opt_groups.append({"params": d_wfilm, "lr": 0.014})
            opt = torch.optim.Adam(opt_groups)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.004)
            last_sim = float(pack.sim_anchor)
            inv_n = 1.0 / float(max(len(anc), 1))
            pool_p = pack.pool.to(self.device) if pack.pool is not None else None
            lstats_p = pack.lstats.to(self.device) if pack.lstats is not None else None

            if use_batched_anc and anc:
                B_a = len(anc)
                S_bat = torch.cat([a[0] for a in anc], dim=0)
                L24_bat = anc[0][1]
                ft_bat = torch.cat([a[2] for a in anc], dim=0)
                le_bat = torch.cat([a[3] for a in anc], dim=0)
                f0_bat = torch.cat([a[4] for a in anc], dim=0)
                yz_bat = torch.cat([a[5] for a in anc], dim=0)
                lmz_bat = torch.cat([a[6] for a in anc], dim=0)
                lpb_bat = torch.cat([a[7] for a in anc], dim=0)
                pb_bat = torch.cat([a[8] for a in anc], dim=0)

            for _ in range(n_steps):
                with _guard():
                    opt.zero_grad(set_to_none=True)
                    c_cur = c_base + dz
                    R_cur = torch.cat([R_base[:, :n_ref_tok, :] + dR, R_base[:, n_ref_tok:, :]], dim=1)
                    if use_batched_anc and anc:
                        y24 = self.mod(
                            S_bat, L24_bat, ft_bat, le_bat, f0_bat,
                            c_cur.expand(B_a, -1), R_cur.expand(B_a, -1, -1),
                            bass_cap=self.bass_cap,
                            d_lti=d_lti,
                            d_hg48=d_hg48,
                            d_hp24=d_hp24,
                            d_hn=d_hn,
                            d_wfilm=d_wfilm,
                            lora_hs=(lora_a, lora_b),
                            lora_cap=lora_cap,
                        )
                        y16 = TAF.resample(y24, SR24, SR16)
                        y16_n = y16 * (0.0708 / torch.sqrt(y16.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8)))
                        with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                            sv_b, pool_b, lstats_b = wavlm_sv_pool_layers_diff(self.sv_model, y16_n)
                            yw = (y16_n - y16_n.mean(dim=-1, keepdim=True)) / (y16_n.std(dim=-1, keepdim=True) + 1e-6)
                            lp_c = F.log_softmax(w2v_ctc(yw.to(torch.bfloat16)).logits.float(), dim=-1)
                        ec_b = F.normalize(diff_ecapa2(y16_n).float(), dim=-1)
                        sv_cos_m = (sv_b @ pack.sv).mean()
                        last_sim = float(sv_cos_m.item())
                        kl_b = (pb_bat * (lpb_bat - lp_c)).sum(dim=-1).mean(dim=-1)
                        So_raw = torch.stft(y24.float(), N_FFT24, HOP24_VOC, WIN24_VOC, hann, center=True, return_complex=True)
                        lmag_o = torch.log(torch.sqrt(So_raw.real.pow(2) + So_raw.imag.pow(2) + 1e-7))
                        l_mag = mag_w * F.l1_loss(lmag_o, lmz_bat)
                        l_spec = 0.0
                        if ref_spec_tgt is not None:
                            So = So_raw.transpose(1, 2)
                            bpo = torch.matmul(So.real.pow(2) + So.imag.pow(2), self.W_ana64_24_t.T).clamp_min(1e-8)
                            leo = 10.0 * torch.log10(bpo)
                            fe = leo.mean(-1)
                            acto = fe > (fe.max(dim=-1, keepdim=True).values - 25.0)
                            if acto.any():
                                mo = leo[acto].mean(0)
                                l_spec = spec_w * F.l1_loss(mo - mo.mean(), ref_spec_tgt)
                        l_pool_tta = pool_w * (1.0 - (pool_b @ pool_p)).mean() if (pool_w > 0.0 and pool_p is not None) else 0.0
                        l_lay_tta = layer_w * (1.0 - (lstats_b * lstats_p.unsqueeze(0)).sum(dim=-1)).mean() if (layer_w > 0.0 and lstats_p is not None) else 0.0
                        l_anc = (
                            1.0 * (1.0 - sv_cos_m)
                            + 0.75 * (1.0 - (ec_b @ pack.ec)).mean()
                            + l_pool_tta
                            + l_lay_tta
                            + kl_w * F.relu(kl_b - kl_thr).pow(2).mean()
                            + kl_lin * kl_b.mean()
                            + l1_w * F.l1_loss(y24, yz_bat)
                            + l_mag
                            + l_spec
                        )
                        l_anc.backward()
                    else:
                        sim_sum = 0.0
                        for S_c, L24_c, ft_c, le_c, f0_c, y_zs, lmag_zs, lp_b, p_b in anc:
                            y24 = self.mod(
                                S_c, L24_c, ft_c, le_c, f0_c, c_cur, R_cur,
                                bass_cap=self.bass_cap,
                                d_lti=d_lti,
                                d_hg48=d_hg48,
                                d_hp24=d_hp24,
                                d_hn=d_hn,
                                d_wfilm=d_wfilm,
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
                            l_mag = mag_w * F.l1_loss(lmag_o, lmag_zs)
                            l_spec = 0.0
                            if ref_spec_tgt is not None:
                                So = So_raw.transpose(1, 2)
                                bpo = torch.matmul(So.real.pow(2) + So.imag.pow(2), self.W_ana64_24_t.T).clamp_min(1e-8)
                                leo = 10.0 * torch.log10(bpo)
                                acto = leo.mean(-1) > (leo.mean(-1).max() - 25.0)
                                if acto.any():
                                    mo = leo[acto].mean(0)
                                    l_spec = spec_w * F.l1_loss(mo - mo.mean(), ref_spec_tgt)
                            l_anc = (
                                1.0 * (1.0 - sv_cos)
                                + 0.75 * (1.0 - (ecv @ pack.ec))
                                + kl_w * F.relu(kl - kl_thr).pow(2)
                                + kl_lin * kl
                                + l1_w * F.l1_loss(y24, y_zs)
                                + l_mag
                                + l_spec
                            ) * inv_n
                            l_anc.backward()
                        last_sim = sim_sum * inv_n
                    l_tr = (
                        0.18 * (dz.pow(2).sum() / (c_norm * c_norm))
                        + 0.04 * dR.pow(2).mean()
                        + 0.18 * d_lti.pow(2).mean()
                        + 0.20 * d_hg48.pow(2).mean()
                        + 0.30 * d_hp24.pow(2).mean()
                        + 0.60 * (
                            (d_lti[:, 1:128] - d_lti[:, :127]).pow(2).mean()
                            + (d_lti[:, 129:192] - d_lti[:, 128:191]).pow(2).mean()
                            + (d_hg48[:, 1:] - d_hg48[:, :-1]).pow(2).mean()
                            + ((d_hp24[:, 1:] - d_hp24[:, :-1]).pow(2).mean() if self.is_apex_v3_gen20 else 0.0)
                        )
                        + 0.35 * (lora_a.pow(2).mean() + lora_b.pow(2).mean())
                        + (0.25 * d_hn.pow(2).mean() if d_hn is not None else 0.0)
                        + (0.25 * sum(w.pow(2).mean() for w in d_wfilm) / len(d_wfilm) if d_wfilm is not None else 0.0)
                    )
                    l_tr.backward()
                    opt.step()
                    sch.step()
                    with torch.no_grad():
                        dn = dz.norm().item()
                        if dn > dz_cap_v15 * c_norm:
                            dz.mul_(dz_cap_v15 * c_norm / dn)
                        d_lti.clamp_(-0.42, 0.42)
                        d_hg48.clamp_(-0.30, 0.30)
                        if self.is_apex_v2_gen16:
                            d_hp24.clamp_(-hp_cap, hp_cap)
                            if d_hn is not None:
                                d_hn.clamp_(-0.35, 0.35)
                            if d_wfilm is not None:
                                for w in d_wfilm:
                                    w.clamp_(-0.35, 0.35)
                        else:
                            d_hp24.zero_()
                if step_lock is not None:
                    time.sleep(0.01)

            return CHCV8SpeakerPack(
                name=pack.name,
                f0_prior_hz=pack.f0_prior_hz,
                sv=pack.sv,
                ec=pack.ec,
                c_spk=(c_base + dz).detach(),
                R_tot=torch.cat([R_base[:, :n_ref_tok, :] + dR, R_base[:, n_ref_tok:, :]], dim=1).detach(),
                sex=pack.sex,
                rate=pack.rate,
                f0_gain=pack.f0_gain,
                tta_adapted=True,
                sim_anchor=last_sim,
                ref_spec64=pack.ref_spec64,
                pool=pack.pool,
                lstats=pack.lstats,
                d_lti=d_lti.detach(),
                d_hg48=d_hg48.detach(),
                d_hp24=d_hp24.detach(),
                d_hn=(d_hn.detach() if d_hn is not None else None),
                d_wfilm=([w.detach() for w in d_wfilm] if d_wfilm is not None else None),
                lora_hs_a=lora_a.detach(),
                lora_hs_b=lora_b.detach(),
                lora_cap=lora_cap,
                arch_ver=("v20" if self.is_apex_v3_gen20 else ("v16" if self.is_apex_v2_gen16 else "v15")),
            )

        n_steps = max(1, int(20 if steps is None else steps))
        lora_cap = 0.18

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

        if self.is_apex_gen15:
            t24_raw = torch.from_numpy(y_b24).to(self.device).unsqueeze(0)
            g_rms = float(torch.sqrt(t24_raw.pow(2).mean().clamp_min(1e-8))) / 0.0708
            t24 = t24_raw / g_rms
            S_base = torch.stft(t24, N_FFT24, HOP24_VOC, WIN24_VOC, self.mod.hann, center=True, return_complex=True)
            S_btf = S_base.transpose(1, 2)
            feat_b = build_feat_132_from_S24(S_btf, self.W_ana64_24_t)
            log_env = compute_smooth_cepstral_env_24k(S_btf, lifter_order=36)
            f0_t = estimate_f0_autocorr_24k_gpu(t24[0], S_btf.shape[1], speaker_pack.f0_prior_hz)

            if speaker_pack.c_spk.shape[-1] == 256:
                c_spk_use = speaker_pack.c_spk
                R_tot_use = speaker_pack.R_tot
                d_lti_use = speaker_pack.d_lti if (speaker_pack.d_lti is not None and speaker_pack.d_lti.shape[-1] == 224) else None
                d_hg48_use = speaker_pack.d_hg48
                d_hp24_use = speaker_pack.d_hp24
                d_hn_use = (
                    speaker_pack.d_hn
                    if (self.is_apex_v2_gen16 and speaker_pack.d_hn is not None and speaker_pack.d_hn.shape[-1] == 128)
                    else None
                )
                d_wfilm_use = (
                    speaker_pack.d_wfilm
                    if (
                        self.is_apex_v3_gen20
                        and self.mod.wave_head is not None
                        and speaker_pack.d_wfilm is not None
                        and len(speaker_pack.d_wfilm) == len(self.mod.wave_head.td_films)
                    )
                    else None
                )
                lora_hs = (
                    (speaker_pack.lora_hs_a, speaker_pack.lora_hs_b)
                    if (
                        speaker_pack.lora_hs_a is not None
                        and speaker_pack.lora_hs_b is not None
                        and speaker_pack.lora_hs_a.shape[0] == self.mod.head_smooth.in_features
                        and speaker_pack.lora_hs_b.shape[-1] == 224
                    )
                    else None
                )
            else:
                # Backward-compatible projection for pre-existing Gen 12/13 `.chcv8.pt` speaker packs
                pvec = torch.tensor(
                    [[math.log2(max(float(speaker_pack.f0_prior_hz), 50.0) / 150.0), 0.16, 0.0]],
                    device=self.device,
                )
                spk_raw = torch.cat(
                    [
                        speaker_pack.sv.unsqueeze(0) * 16.0,
                        speaker_pack.ec.unsqueeze(0) * 14.0,
                        torch.zeros((1, 64), device=self.device),
                        pvec,
                    ],
                    dim=-1,
                )
                c_spk_use = self.mod.encode_spk(spk_raw)
                R_tot_use = self.mod.global_tok(spk_raw)
                d_lti_use = d_hg48_use = d_hp24_use = d_hn_use = d_wfilm_use = lora_hs = None

            y24_t = self.mod(
                S_base, L24, feat_b, log_env, f0_t,
                c_spk_use, R_tot_use, bass_cap=self.bass_cap,
                d_lti=d_lti_use,
                d_hg48=d_hg48_use,
                d_hp24=d_hp24_use,
                d_hn=d_hn_use,
                d_wfilm=d_wfilm_use,
                lora_hs=lora_hs,
                lora_cap=speaker_pack.lora_cap,
            )
            if self.polisher is not None:
                y24_t = self.polisher(y24_t)
            y24_out = y24_t[0].cpu().numpy() * g_rms
        else:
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
    c_dim = 256 if rt.is_apex_gen15 else 192
    r_shape = (1, 60, 320) if rt.is_apex_gen15 else (1, 40, 256)
    lti_dim = 224 if rt.is_apex_gen15 else 216
    fake_pack = CHCV8SpeakerPack(
        name="test",
        f0_prior_hz=180.0,
        sv=F.normalize(torch.randn(256, device=rt.device), dim=-1),
        ec=F.normalize(torch.randn(192, device=rt.device), dim=-1),
        c_spk=torch.randn((1, c_dim), device=rt.device),
        R_tot=torch.randn(r_shape, device=rt.device),
        lora_cap=(0.15 if rt.is_apex_gen15 else 0.18),
        arch_ver=("v15" if rt.is_apex_gen15 else "v13"),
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
    if rt.is_apex_gen15:
        # Also test loading an old v13-shaped pack on a v15 runtime
        v13_sd = {
            "name": "old_v13", "f0_prior_hz": 180.0, "sex": "female", "rate": 1.0,
            "sv": fake_pack.sv.cpu().half(), "ec": fake_pack.ec.cpu().half(),
            "c_spk": torch.randn((1, 192)).half(), "R_tot": torch.randn((1, 40, 256)).half(),
        }
        out48_v13_compat = rt.apply_wav48(dummy48, speaker_pack=CHCV8SpeakerPack.from_state_dict(v13_sd, rt.device), enabled=True)
        assert out48_v13_compat.shape == dummy48.shape and np.isfinite(out48_v13_compat).all(), "FAIL: v13->v15 compat!"
    adapted_pack = CHCV8SpeakerPack(
        name="test_adapted", f0_prior_hz=180.0,
        sv=fake_pack.sv, ec=fake_pack.ec, c_spk=fake_pack.c_spk, R_tot=fake_pack.R_tot,
        f0_gain=1.05,
        tta_adapted=True,
        ref_spec64=torch.zeros(64, device=rt.device),
        d_lti=torch.zeros((1, lti_dim), device=rt.device),
        d_hg32=(None if rt.is_apex_gen15 else torch.zeros((1, 32), device=rt.device)),
        d_hp16=(None if rt.is_apex_gen15 else torch.zeros((1, 16), device=rt.device)),
        d_hg48=(torch.zeros((1, 48), device=rt.device) if rt.is_apex_gen15 else None),
        d_hp24=(torch.zeros((1, 24), device=rt.device) if rt.is_apex_gen15 else None),
        d_hn=(torch.zeros((1, 128), device=rt.device) if rt.is_apex_v2_gen16 else None),
        d_wfilm=([torch.zeros((1, fl.out_features), device=rt.device) for fl in rt.mod.wave_head.td_films] if (rt.is_apex_v3_gen20 and rt.mod.wave_head is not None) else None),
        lora_hs_a=torch.randn((rt.mod.head_smooth.in_features, 4), device=rt.device) * 0.01,
        lora_hs_b=torch.zeros((4, lti_dim), device=rt.device),
        lora_cap=(0.30 if rt.is_apex_v3_gen20 else (0.26 if rt.is_apex_v2_gen16 else (0.15 if rt.is_apex_gen15 else 0.18))),
        arch_ver=("v20" if rt.is_apex_v3_gen20 else ("v16" if rt.is_apex_v2_gen16 else ("v15" if rt.is_apex_gen15 else "v13"))),
    )
    reloaded_adapted = CHCV8SpeakerPack.from_state_dict(adapted_pack.to_state_dict(), rt.device)
    assert abs(reloaded_adapted.f0_gain - 1.05) < 1e-4, "FAIL: f0_gain round-trip!"
    if rt.is_apex_v2_gen16:
        assert reloaded_adapted.d_hn is not None and reloaded_adapted.d_hn.shape == (1, 128), "FAIL: d_hn round-trip!"
    if rt.is_apex_v3_gen20:
        assert reloaded_adapted.d_wfilm is not None and len(reloaded_adapted.d_wfilm) == 6, "FAIL: d_wfilm round-trip!"
        assert rt.polisher is None, "FAIL: Gen 20 should bypass external StudioPolish24k!"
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
