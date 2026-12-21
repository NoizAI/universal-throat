#!/usr/bin/env python3
"""Self-Contained Path A CHCV-SpkSmooth v7 + CHCF0003 Runtime for CHIMERA GUI & Voice-Clone Server.

100% faithful to CHIMERA's physical-modeling design (ZERO 513-bin colliding r_cpx, ZERO neural vocoder replacement):
  - Input: CHIMERA native physical vocal-tract rendered waveform (`chimera render daemon`, `CHCF0002` + optional `CHCF0003` `"post_override"`).
  - Stage 1: Unit-Sphere 226-Real-Speaker Strictly-Causal Smooth WOLA Cavity (`H+N` min-phase + 24-knot monotonic formant warp +
    `H1..H32` harmonic-index glottal filter + 32-band continuous all-pass + tri-harmonic warmth + phase-aligned 2-tap memory).
  - Stage 2: Strictly-Causal 31.5ms Pitch-Synchronous Gated WaveNet Glottal-Radiation Refiner (`c=96`, 12 layers, RMS-gated `scale=0.65`).
  - Enrollment: Zero-Shot (`<0.3s`) or FiLM-only `TZ` (`3,128` scalars, ~10s on GPU) strictly from user clips; saves compact ~25 KB speaker packs.
  - Inference: Single-pass streaming causal GPU pass (~50ms per sentence, >30x faster than real time!).
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm
from torch.utils.checkpoint import checkpoint as grad_ckpt

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from tts_losses import active_rms_normalize, load_mono, resample_audio

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR_V8 = REPO / "out/hill/voice-clone-v8-planB/models"
SPEAKER_DIR_V9 = REPO / "out/hill/voice-clone-v8-planB/speakers_v9"
SPEAKER_DIR_V8 = REPO / "out/hill/voice-clone-v8-planB/speakers"
MODEL_DIR_V7 = REPO / "out/hill/voice-clone-v7-planA/models"
SPEAKER_DIR_V7 = REPO / "out/hill/voice-clone-v7-planA/speakers"
DEFAULT_CHCV_V9 = MODEL_DIR_V8 / "chcv_v9_best.pt"
DEFAULT_CHCV_V8 = MODEL_DIR_V8 / "chcv_v8_best.pt"
DEFAULT_CHCV_MULTI = MODEL_DIR_V8 / "chcv_v8_multi_best.pt"
DEFAULT_CHCF0004_GRPO = MODEL_DIR_V8 / "chcf0004_grpo.pt"
DEFAULT_CHCF_GRPO = MODEL_DIR_V8 / "chcf0003_grpo.pt"
_ENV_CHCV = os.environ.get("CHIMERA_CHCV_CKPT", "").strip()
_USE_V9_DEFAULT = DEFAULT_CHCV_V9.exists() and (
    (SPEAKER_DIR_V9.exists() and any(SPEAKER_DIR_V9.glob("*.pt"))) or not DEFAULT_CHCV_V8.exists()
)
MODEL_DIR = MODEL_DIR_V8 if (DEFAULT_CHCV_V9.exists() or DEFAULT_CHCV_V8.exists()) else MODEL_DIR_V7
SPEAKER_DIR = SPEAKER_DIR_V9 if _USE_V9_DEFAULT else (SPEAKER_DIR_V8 if DEFAULT_CHCV_V8.exists() else SPEAKER_DIR_V7)
DEFAULT_CHCV_V7 = (
    Path(_ENV_CHCV)
    if (_ENV_CHCV and Path(_ENV_CHCV).exists())
    else (DEFAULT_CHCV_V9 if _USE_V9_DEFAULT else (DEFAULT_CHCV_V8 if DEFAULT_CHCV_V8.exists() else (MODEL_DIR_V7 / "chcv_v7_last.pt")))
)
DEFAULT_CHCF0003 = (
    DEFAULT_CHCF0004_GRPO
    if DEFAULT_CHCF0004_GRPO.exists()
    else (DEFAULT_CHCF_GRPO if DEFAULT_CHCF_GRPO.exists() else (MODEL_DIR_V7 / "chcf0003_best.pt"))
)

PHYS_PROFILE_KEYS = (
    "pharynxScale", "oralScale", "epilarynx", "tension",
    "brightness", "breathiness", "oqDelta", "pharynxAreaScale",
    "openSkew", "chinkScale", "vowelTbXx", "vowelTbYy",
)

SR = 16000
N_FFT = 1024
HOP = 128
WIN = 512
N_BINS = N_FFT // 2 + 1
NB_FEAT = 64
HOP_MS = 1000.0 * HOP / SR  # 8.0 ms
EMA_TAU_S = 0.25

BASES_48 = [
    "<unk>", "i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "ɚ", "ɝ",
    "aɪ", "aʊ", "ɔɪ", "ɐ", "p", "b", "t", "d", "k", "g", "ɡ", "tʃ", "dʒ", "f", "v",
    "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɫ", "ɹ", "w", "j", "ɾ", "ʔ", "_",
]
BASE_TO_ID = {p: i for i, p in enumerate(BASES_48)}
VOWEL_CHARS = set("iɪeɛæaɑɒɔoʊuʌəɚɝɨɐ")
TONE_MAP = {"Statement": 1, "Continuation": 2, "Flat": 3, "Question": 4, "Alternative": 5, "Exclamation": 6}

ANCHOR_TEXTS = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
]


def _strip_diac(ipa: str) -> str:
    return "".join(c for c in ipa if c not in "\u0318\u0319\u031d\u031e\u031f\u0320")


def _mel_hz(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _inv_mel_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def build_basis_gen(n_bands: int, f_lo: float, f_hi: float, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log_c = np.linspace(math.log(f_lo), math.log(f_hi), n_bands)
    W_syn = np.zeros((n_bands, len(freqs)), dtype=np.float32)
    for fi, f in enumerate(freqs):
        if f <= f_lo:
            W_syn[0, fi] = 1.0
        elif f >= f_hi:
            W_syn[-1, fi] = 1.0
        else:
            lf = math.log(max(float(f), 1.0))
            idx = max(0, min(n_bands - 2, int(np.searchsorted(log_c, lf)) - 1))
            t = float((lf - log_c[idx]) / (log_c[idx + 1] - log_c[idx]))
            W_syn[idx, fi] = 1.0 - t
            W_syn[idx + 1, fi] = t
    W_ana = W_syn.copy()
    W_ana[:, freqs > 7800.0] = 0.0
    rs = W_ana.sum(axis=1, keepdims=True)
    W_ana = np.where(rs > 1e-8, W_ana / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
    return W_syn, W_ana


def build_smooth_freq_basis(n_bands: int, f_lo: float = 55.0, f_hi: float = 7800.0) -> torch.Tensor:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    W_syn, _ = build_basis_gen(n_bands, f_lo, f_hi, freqs)
    return torch.from_numpy(W_syn.astype(np.float32))


def build_band_interp(n_src: int, n_dst: int) -> torch.Tensor:
    xs = np.linspace(0.0, n_src - 1.0, n_dst)
    M = np.zeros((n_src, n_dst), dtype=np.float32)
    for j, x in enumerate(xs):
        i0 = int(math.floor(x))
        i1 = min(n_src - 1, i0 + 1)
        a = float(x - i0)
        M[i0, j] += 1.0 - a
        M[i1, j] += a
    return torch.from_numpy(M)


def compute_ltas64(x16: np.ndarray, W_ana64: np.ndarray, win_np: np.ndarray) -> np.ndarray:
    x_pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_f = (len(x_pad) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN), strides=(x_pad.strides[0] * HOP, x_pad.strides[0])
    )
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    act = frames[rms > np.percentile(rms, 35)]
    if len(act) == 0:
        act = frames
    pwr = (np.abs(np.fft.rfft(act * win_np[None, :], n=N_FFT, axis=1)) ** 2).T
    bp = np.mean(W_ana64 @ pwr, axis=1)
    log_b = 10.0 * np.log10(np.maximum(bp, 1e-8))
    return ((log_b - np.mean(log_b)) / 10.0).astype(np.float32)


def extract_feat_159(
    x16: np.ndarray,
    W_ana64: np.ndarray,
    vc6: list[float],
    emo_id: int,
    cspans: list[list[float]],
    win_np: np.ndarray,
) -> np.ndarray:
    x_pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_f = (len(x_pad) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN), strides=(x_pad.strides[0] * HOP, x_pad.strides[0])
    ).copy()
    mag = np.abs(np.fft.rfft(frames * win_np[None, :], n=N_FFT, axis=1))
    pwr = (mag * mag).T
    bp = W_ana64 @ pwr
    log_e = 10.0 * np.log10(np.maximum(bp, 1e-8))
    tot_e = 10.0 * np.log10(np.maximum(np.mean(bp, axis=0), 1e-8))

    a = math.exp(-(HOP_MS * 1e-3) / EMA_TAU_S)
    run_tot = np.empty(n_f, dtype=np.float32)
    cur = float(tot_e[0])
    for t in range(n_f):
        cur = a * cur + (1.0 - a) * float(tot_e[t])
        run_tot[t] = cur

    rel = np.clip((log_e - run_tot[None, :]) / 15.0, -3.0, 1.8).astype(np.float32)
    rel_tot = np.clip((tot_e - run_tot) / 15.0, -2.5, 1.5).astype(np.float32)
    delta = np.zeros_like(rel)
    delta[:, 1:] = np.clip(rel[:, 1:] - rel[:, :-1], -2.5, 2.5)
    delta_tot = np.zeros_like(rel_tot)
    delta_tot[1:] = np.clip(rel_tot[1:] - rel_tot[:-1], -2.5, 2.5)

    i_lo, i_hi = NB_FEAT // 3, (2 * NB_FEAT) // 3
    i_m0 = NB_FEAT // 12
    i_m1 = i_m0 + NB_FEAT // 3
    i_vh = (17 * NB_FEAT + 12) // 24
    tilt = (rel[i_hi:, :].mean(axis=0) - rel[:i_lo, :].mean(axis=0)).astype(np.float32)
    voic = (rel[i_m0:i_m1, :].mean(axis=0) - rel[i_vh:, :].mean(axis=0)).astype(np.float32)

    vc = [float(vc6[i]) if i < len(vc6) else 0.0 for i in range(6)]
    vc_norm = np.array([
        vc[0],
        math.log2(max(vc[1], 50.0) / 120.0),
        float(np.clip((vc[2] - 1.0) * 4.0, -1.5, 1.5)),
        float(np.clip((vc[3] - 1.0) * 4.0, -1.5, 1.5)),
        float(np.clip((vc[4] - 0.76) * 3.0, -1.5, 1.5)),
        float(np.clip((vc[5] - 0.08) * 5.0, -1.5, 1.5)),
    ], dtype=np.float32)
    vc_mat = np.repeat(vc_norm[:, None], n_f, axis=1)
    emo_vec = np.zeros((5, 1), dtype=np.float32)
    emo_vec[max(0, min(4, int(emo_id))), 0] = 1.0
    emo_mat = np.repeat(emo_vec, n_f, axis=1)

    txt_mat = np.zeros((16, n_f), dtype=np.float32)
    if cspans:
        sp_arr = np.asarray(cspans, dtype=np.float64)
        n_sp = sp_arr.shape[0]
        cur_sp = 0
        for fi in range(n_f):
            t_sec = ((fi + 1) * HOP) / float(SR)
            while cur_sp < n_sp and sp_arr[cur_sp, 1] <= t_sec:
                cur_sp += 1
            if cur_sp < n_sp:
                sp = sp_arr[cur_sp]
                if sp[0] <= t_sec <= sp[1]:
                    txt_mat[:15, fi] = sp[2:17].astype(np.float32)
                    txt_mat[15, fi] = float(np.clip((t_sec - sp[0]) / max(sp[1] - sp[0], 0.01), 0.0, 1.0))

    feat = np.vstack([
        rel, delta, rel_tot[None, :], delta_tot[None, :], tilt[None, :], voic[None, :],
        vc_mat, emo_mat, txt_mat,
    ]).astype(np.float32)
    return feat


def compute_bases(x_pad: torch.Tensor, win_t: torch.Tensor):
    xp = F.pad(x_pad, (WIN - HOP, WIN))
    frames = xp.unfold(1, WIN, HOP)
    fw = frames * win_t.view(1, 1, WIN)
    Z_in = torch.fft.rfft(fw, n=N_FFT, dim=-1)
    Z_prev = torch.zeros_like(Z_in)
    Z_prev[:, 1:] = Z_in[:, :-1]
    rms = torch.sqrt(frames.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    fn = (frames / rms.clamp_min(1e-3)).clamp(-4.0, 4.0)
    f_even = (fn * fn - 1.0) * 0.35 * rms
    f_odd = (torch.tanh(fn * 1.4) - fn * 0.72) * rms
    f_cub = ((fn * fn * fn) * 0.14 - fn * 0.35).clamp(-3.0, 3.0) * rms
    Z_even = torch.fft.rfft(f_even * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    Z_odd = torch.fft.rfft(f_odd * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    Z_cub = torch.fft.rfft(f_cub * win_t.view(1, 1, WIN), n=N_FFT, dim=-1)
    return Z_in, Z_prev, Z_even, Z_odd, Z_cub, frames


def synth_waves(Z_out: torch.Tensor, win_t: torch.Tensor, lens: list[int]) -> list[torch.Tensor]:
    B, T, _ = Z_out.shape
    fr = torch.fft.irfft(Z_out, n=N_FFT, dim=-1)[..., :WIN] * win_t.view(1, 1, WIN)
    L_tot = (T - 1) * HOP + WIN
    y_bat = F.fold(fr.transpose(1, 2), output_size=(1, L_tot), kernel_size=(1, WIN), stride=(1, HOP)).squeeze(1).squeeze(1)
    y_bat = y_bat * 0.5
    off = WIN - HOP
    return [y_bat[bi, off : off + lens[bi]] for bi in range(B)]


def min_phase_from_log_mag(log_mag: torch.Tensor) -> torch.Tensor:
    full = torch.cat([log_mag, log_mag[..., 1:-1].flip(-1)], dim=-1)
    cep = torch.fft.ifft(full, dim=-1).real
    n = cep.shape[-1]
    w = torch.zeros(n, device=log_mag.device, dtype=log_mag.dtype)
    w[0] = 1.0
    w[1 : n // 2] = 2.0
    w[n // 2] = 1.0
    analytic = torch.fft.fft(cep * w, dim=-1)[..., : log_mag.shape[-1]]
    return torch.exp(analytic)


def build_f0_prior_bt(
    f0_100hz_list: list[Any],
    T: int,
    device: torch.device,
) -> torch.Tensor:
    """Time-align 100 Hz engine `f0Frames` to `[B, T]` WOLA frame grid (125 Hz, 8 ms hop)."""
    B = len(f0_100hz_list)
    out = torch.zeros((B, T), device=device, dtype=torch.float32)
    t_sec = torch.clamp((torch.arange(T, device=device, dtype=torch.float32) - 1.0) * (float(HOP) / float(SR)), min=0.0)
    idx_f = t_sec * 100.0
    for bi, arr in enumerate(f0_100hz_list):
        if arr is None:
            continue
        t_arr = arr.to(device=device, dtype=torch.float32) if isinstance(arr, torch.Tensor) else torch.as_tensor(arr, device=device, dtype=torch.float32)
        if t_arr.numel() < 2:
            continue
        m_max = float(t_arr.numel() - 1)
        ix = idx_f.clamp(0.0, m_max)
        i0 = ix.long()
        i1 = (i0 + 1).clamp_max(t_arr.numel() - 1)
        fr = ix - i0.float()
        out[bi] = t_arr[i0] * (1.0 - fr) + t_arr[i1] * fr
    return out


def estimate_causal_f0_and_mask_batch(
    x_pad: torch.Tensor,
    f0_med_b: torch.Tensor,
    T_out: int,
    f0_prior_bt: torch.Tensor | None = None,
    use_v8_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = x_pad.device
    B, L = x_pad.shape
    if use_v8_mask:
        xp = F.pad(x_pad, (WIN - HOP, WIN))
        frames = xp.unfold(1, WIN, HOP)
        T = min(frames.shape[1], T_out)
        frames = frames[:, :T, :]
        f_zm = frames - frames.mean(dim=-1, keepdim=True)
        F_x = torch.fft.rfft(f_zm, n=N_FFT, dim=-1)
        ac = torch.fft.irfft(F_x * F_x.conj(), n=N_FFT, dim=-1)[..., :296]
        ac_norm = ac / ac[..., :1].clamp_min(1e-8)
        if f0_prior_bt is not None:
            fp = f0_prior_bt[:, :T].to(device=dev, dtype=torch.float32)
            fp = torch.where(fp > 45.0, fp, f0_med_b.view(B, 1).expand(B, T)).clamp(55.0, 450.0)
            f_lo_bt = (0.68 * fp).clamp(55.0, 320.0)
            f_hi_bt = (1.45 * fp).clamp(110.0, 460.0)
            lag_lo = torch.floor(SR / f_hi_bt).long().clamp(34, 286).unsqueeze(-1)
            lag_hi = torch.ceil(SR / f_lo_bt).long().clamp(38, 292).unsqueeze(-1)
        else:
            f_lo_bt = (0.55 * f0_med_b).clamp(58.0, 260.0).view(B, 1).expand(B, T)
            f_hi_bt = (1.85 * f0_med_b).clamp(145.0, 430.0).view(B, 1).expand(B, T)
            lag_lo = torch.floor(SR / f_hi_bt).long().clamp(36, 286).unsqueeze(-1)
            lag_hi = torch.ceil(SR / f_lo_bt).long().clamp(40, 292).unsqueeze(-1)
        lags = torch.arange(296, device=dev).view(1, 1, 296)
        ac_m = ac_norm.masked_fill(~((lags >= lag_lo) & (lags <= lag_hi)), -1e9)
        _, lag_best = ac_m.max(dim=-1)
        lo2, hi2 = lag_lo.squeeze(-1), lag_hi.squeeze(-1)
        y0 = ac_norm.gather(-1, torch.maximum(lag_best - 1, lo2).unsqueeze(-1)).squeeze(-1)
        y1 = ac_norm.gather(-1, lag_best.unsqueeze(-1)).squeeze(-1)
        y2 = ac_norm.gather(-1, torch.minimum(lag_best + 1, hi2).unsqueeze(-1)).squeeze(-1)
        denom = y0 - 2.0 * y1 + y2
        delta = torch.where(denom.abs() > 1e-6, 0.5 * (y0 - y2) / denom, torch.zeros_like(y1)).clamp(-0.5, 0.5)
        f0_hz = (SR / (lag_best.float() + delta).clamp_min(20.0)).clamp(f_lo_bt, f_hi_bt)
        freqs = torch.linspace(0.0, SR / 2.0, N_BINS, device=dev).view(1, 1, N_BINS)
        f0_3 = f0_hz.unsqueeze(-1)
        k_near = (freqs / f0_3).round().clamp_min(1.0)
        sigma_hz = torch.minimum(torch.full_like(f0_3, 34.0), 0.30 * f0_3).clamp_min(16.0)
        comb = torch.exp(-0.5 * ((freqs - k_near * f0_3).abs() / sigma_hz).pow(2)) * torch.sigmoid((freqs - 0.55 * f0_3) / 14.0)
        if T < T_out:
            f0_hz = F.pad(f0_hz, (0, T_out - T), mode="replicate")
            comb = F.pad(comb.transpose(1, 2), (0, T_out - T), mode="replicate").transpose(1, 2)
        return f0_hz, comb

    rem = (HOP - ((L + WIN) % HOP)) % HOP
    xp = F.pad(x_pad, (WIN - HOP, WIN + rem))
    frames = xp.unfold(1, WIN, HOP)[:, :T_out, :]
    T = frames.shape[1]
    ac_fft = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    ac = torch.fft.irfft(ac_fft.abs().pow(2), n=N_FFT, dim=-1)[:, :, :320]
    ac0 = ac[:, :, :1].clamp_min(1e-8)
    ac_n = ac / ac0
    f0_out = torch.empty((B, T), device=dev, dtype=torch.float32)
    for bi in range(B):
        fm = float(f0_med_b[bi].item())
        lo_lag = max(36, int(round(SR / min(420.0, fm * 1.90))))
        hi_lag = min(300, int(round(SR / max(58.0, fm * 0.55))))
        seg = ac_n[bi, :, lo_lag:hi_lag]
        pk_v, pk_i = seg.max(dim=-1)
        lags = (pk_i + lo_lag).float()
        f0_raw = SR / lags.clamp_min(1.0)
        f0_b = torch.where(pk_v > 0.25, f0_raw, torch.full_like(f0_raw, fm))
        f0_b = F.avg_pool1d(F.pad(f0_b.view(1, 1, T), (2, 0), mode="replicate"), kernel_size=3, stride=1).view(T)
        f0_out[bi] = f0_b
    freqs = torch.linspace(0.0, SR / 2.0, N_BINS, device=dev).view(1, 1, N_BINS)
    k_pos = freqs / f0_out.unsqueeze(-1).clamp_min(55.0)
    dist = torch.abs(k_pos - torch.round(k_pos))
    comb = torch.exp(-0.5 * (dist / 0.26).pow(2))
    hf_roll = torch.sigmoid((5200.0 - freqs) / 650.0)
    return f0_out, (comb * hf_roll).clamp(0.0, 1.0)


def extract_8_timbre_prototypes(
    x16: np.ndarray,
    x_raw_1024_t: np.ndarray,
    W_ana64: np.ndarray,
    win_np: np.ndarray,
) -> np.ndarray:
    """Partition active human frames into K=8 acoustic-timbre regimes -> [8, 192] float32."""
    x_pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_f = (len(x_pad) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN), strides=(x_pad.strides[0] * HOP, x_pad.strides[0])
    )
    pwr = (np.abs(np.fft.rfft(frames * win_np[None, :], n=N_FFT, axis=1)) ** 2).T
    bp = W_ana64 @ pwr
    log_b = 10.0 * np.log10(np.maximum(bp, 1e-8))
    fr_mean = log_b.mean(axis=0, keepdims=True)
    rel64 = np.clip((log_b - fr_mean) / 10.0, -3.0, 2.5).astype(np.float32)

    T_w = max(1, x_raw_1024_t.shape[1])
    idx_f = np.clip(np.round(np.linspace(0, max(0, n_f - 1), T_w)).astype(np.int64), 0, max(0, n_f - 1))
    r64_w = rel64[:, idx_f]
    en_w = fr_mean[0, idx_f]

    xw = x_raw_1024_t[:, :T_w].astype(np.float32)
    xw128 = xw.reshape(128, 8, T_w).mean(axis=1)
    xw128 = (xw128 - xw128.mean(axis=1, keepdims=True)) / (xw128.std(axis=1, keepdims=True) + 1e-4)
    feat192 = np.vstack([r64_w, xw128]).T

    act = en_w >= np.percentile(en_w, 30)
    if int(act.sum()) < 4:
        act = np.ones(T_w, dtype=bool)
    f_act = feat192[act]
    r_act = r64_w[:, act]
    e_act = en_w[act]

    voic_sc = r_act[10:36].mean(axis=0) - r_act[48:].mean(axis=0)
    front_sc = r_act[38:52].mean(axis=0) - r_act[22:36].mean(axis=0)
    b0 = (voic_sc >= np.median(voic_sc)).astype(np.int64)
    b1 = (front_sc >= np.median(front_sc)).astype(np.int64)
    b2 = (e_act >= np.median(e_act)).astype(np.int64)
    bucket = (b0 << 2) | (b1 << 1) | b2

    global_mean = f_act.mean(axis=0)
    protos = np.empty((8, 192), dtype=np.float32)
    for k in range(8):
        m = bucket == k
        protos[k] = f_act[m].mean(axis=0) if int(m.sum()) >= 2 else global_mean
    return protos


def compute_smooth_cepstral_env(Z_in: torch.Tensor, lifter_bins: int = 26) -> torch.Tensor:
    log_mag = torch.log(Z_in.abs().clamp_min(1e-5))
    full = torch.cat([log_mag, log_mag[..., 1:-1].flip(-1)], dim=-1)
    cep = torch.fft.ifft(full, dim=-1).real
    n = cep.shape[-1]
    idx = torch.arange(n, device=Z_in.device)
    w = torch.sigmoid((lifter_bins - torch.minimum(idx, n - idx).float()) / 3.0)
    return torch.fft.fft(cep * w, dim=-1).real[..., :N_BINS]


def apply_harmonic_index_filter(f0_hz: torch.Tensor, hg: torch.Tensor, hp: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, K = hg.shape
    h_idx = (freqs.view(1, 1, N_BINS) / f0_hz.unsqueeze(-1)) - 1.0
    taper = torch.sigmoid((float(K) - 1.5 - h_idx) / 1.8) * torch.sigmoid((h_idx + 0.5) / 0.25)
    h_c = h_idx.clamp(0.0, float(K - 1) - 1e-4)
    i0 = h_c.long()
    i1 = (i0 + 1).clamp_max(K - 1)
    frac = h_c - i0.float()
    return (
        (hg.gather(-1, i0) * (1.0 - frac) + hg.gather(-1, i1) * frac) * taper,
        (hp.gather(-1, i0) * (1.0 - frac) + hp.gather(-1, i1) * frac) * taper,
    )


def apply_monotonic_formant_warp(log_env: torch.Tensor, wp_24: torch.Tensor, B24: torch.Tensor) -> torch.Tensor:
    df_rel = 0.085 * torch.tanh(torch.matmul(wp_24, B24) / 0.085)
    bins = torch.arange(N_BINS, device=log_env.device, dtype=log_env.dtype).view(1, 1, N_BINS)
    end_taper = torch.sigmoid((bins - 6.0) / 3.0) * torch.sigmoid((440.0 - bins) / 24.0)
    w_bins = (bins + df_rel * bins * end_taper).clamp(0.0, float(N_BINS - 1) - 1e-4)
    i0 = w_bins.long()
    i1 = (i0 + 1).clamp_max(N_BINS - 1)
    frac = w_bins - i0.float()
    return ((log_env.gather(-1, i0) * (1.0 - frac) + log_env.gather(-1, i1) * frac) - log_env).clamp(-1.35, 1.35)


class CausalFiLMDwBlock(nn.Module):
    def __init__(self, d: int, spk_d: int, k: int = 5, dil: int = 1, drop: float = 0.04):
        super().__init__()
        self.pad = (k - 1) * dil
        self.dw = nn.Conv1d(d, d, k, dilation=dil, groups=d)
        self.ln = nn.LayerNorm(d)
        self.film = nn.Linear(spk_d, 2 * d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.dw(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2))
        g, b = self.film(c_spk).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.drop(self.pw2(u * torch.sigmoid(v)))


class CausalGlottalWaveNetRefiner(nn.Module):
    def __init__(
        self,
        spk_d: int = 192,
        h_dim: int = 416,
        c: int = 96,
        dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32),
        scale: float = 0.65,
    ):
        super().__init__()
        self.c = c
        self.dils = dils
        self.n_layers = len(dils)
        self.scale = scale
        self.inp = nn.Conv1d(9, c, kernel_size=5, padding=0)
        self.hc_proj = nn.Linear(h_dim, c)
        self.spk_films = nn.ModuleList([nn.Linear(spk_d, 2 * c) for _ in dils])
        self.dws = nn.ModuleList([nn.Conv1d(c, c, kernel_size=5, dilation=d, groups=c, padding=0) for d in dils])
        self.pw_fg = nn.ModuleList([nn.Conv1d(c, 2 * c, kernel_size=1) for _ in dils])
        self.pw_res = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in dils])
        self.pw_skip = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in dils])
        self.out1 = nn.Conv1d(c, c, kernel_size=1)
        self.out2 = nn.Conv1d(c, 1, kernel_size=1)
        nn.init.zeros_(self.out2.weight)
        nn.init.zeros_(self.out2.bias)

    def forward(
        self,
        ws: list[torch.Tensor],
        hc: torch.Tensor,
        c_spk: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        lens: list[int],
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B, L_max = len(ws), max(lens)
        dev = hc.device
        w_bat = torch.zeros((B, 1, L_max), device=dev, dtype=torch.float32)
        for bi, w in enumerate(ws):
            w_bat[bi, 0, : lens[bi]] = w
        w_prev = F.pad(w_bat[:, :, :-1], (1, 0))
        w_pre = w_bat - 0.95 * w_prev
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=L_max, mode="linear", align_corners=False)
        vc_up = F.interpolate(voic_w.transpose(1, 2), size=L_max, mode="linear", align_corners=False).clamp(0.0, 1.0)
        dphi = (2.0 * math.pi / float(SR)) * f0_up.clamp(50.0, 480.0)
        phi = torch.cumsum(dphi, dim=-1)
        harm_feats = torch.cat([
            torch.sin(phi) * vc_up, torch.cos(phi) * vc_up,
            torch.sin(2.0 * phi) * vc_up, torch.cos(2.0 * phi) * vc_up,
            torch.sin(3.0 * phi) * vc_up, torch.cos(3.0 * phi) * vc_up,
        ], dim=1)
        x_in = torch.cat([w_bat, w_pre, harm_feats, vc_up], dim=1)
        local_rms = torch.sqrt(F.avg_pool1d(F.pad(w_bat.pow(2), (255, 0)), kernel_size=256, stride=1) + 1e-10)
        env_gate = (local_rms / 0.012).clamp(0.0, 1.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hc_up = F.interpolate(self.hc_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            h = F.silu(self.inp(F.pad(x_in, (4, 0))) + 0.40 * hc_up)
            skip_sum = torch.zeros_like(h)
            for li, d in enumerate(self.dils):
                u = self.dws[li](F.pad(h, (4 * d, 0)))
                film = self.spk_films[li](c_spk) + (d_wn_film[li] if d_wn_film is not None else 0.0)
                gam, bet = film.chunk(2, dim=-1)
                u = u * (1.0 + 0.50 * torch.tanh(gam).unsqueeze(-1)) + 0.45 * torch.tanh(bet).unsqueeze(-1)
                f_act, g_act = self.pw_fg[li](u).chunk(2, dim=1)
                z = torch.tanh(f_act) * torch.sigmoid(g_act)
                h = h + 0.50 * self.pw_res[li](z)
                skip_sum = skip_sum + self.pw_skip[li](z)
            s_out = F.silu(skip_sum * (1.0 / math.sqrt(self.n_layers)))
            res_raw = self.out2(F.silu(self.out1(s_out))).float()

        res = env_gate * (self.scale * torch.tanh(res_raw))
        return [ws[bi] + res[bi, 0, : lens[bi]] for bi in range(B)], 0.015 * res.pow(2).mean()


class CHCVSpkSmoothV7(nn.Module):
    def __init__(
        self,
        B24: torch.Tensor,
        B32: torch.Tensor,
        B64: torch.Tensor,
        B128: torch.Tensor,
        d: int = 256,
        spk_d: int = 192,
        h_dim: int = 416,
        wn_c: int = 96,
        wn_scale: float = 0.65,
    ):
        super().__init__()
        self.d = d
        self.spk_d = spk_d
        self.h_dim = h_dim
        self.wn_c = wn_c
        self.wn_scale = wn_scale
        self.register_buffer("B24", B24)
        self.register_buffer("B32", B32)
        self.register_buffer("B64", B64)
        self.register_buffer("B128", B128)
        self.register_buffer("I32_128", build_band_interp(32, 128))
        self.register_buffer("I16_64", build_band_interp(16, 64))
        self.register_buffer("I16_32", build_band_interp(16, 32))
        self.register_buffer("I8_24", build_band_interp(8, 24))
        freqs = torch.linspace(0.0, SR / 2.0, N_BINS)
        self.register_buffer("freqs", freqs)
        self.register_buffer("hf_taper", torch.sigmoid((5800.0 - freqs) / 500.0).view(1, 1, N_BINS))
        self.register_buffer("ap_taper", (torch.sigmoid((freqs - 90.0) / 40.0) * torch.sigmoid((6500.0 - freqs) / 450.0)).view(1, 1, N_BINS))
        ang1 = 2.0 * math.pi * torch.arange(N_BINS, dtype=torch.float32) * (HOP / float(N_FFT))
        self.register_buffer("phase_adv1", torch.complex(torch.cos(ang1), torch.sin(ang1)).view(1, 1, N_BINS))
        self.register_buffer("phase_adv2", torch.complex(torch.cos(2.0 * ang1), torch.sin(2.0 * ang1)).view(1, 1, N_BINS))

        self.spk_net = nn.Sequential(
            nn.Linear(256 + 192 + 64 + 3, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(384, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.5))
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(159 + 64, d)
        self.blocks = nn.ModuleList([CausalFiLMDwBlock(d, spk_d, k=5, dil=dil, drop=0.04) for dil in (1, 2, 4, 8, 16)])
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(d)
        self.phon_proj = nn.Linear(d, h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)
        self.out_dim = 632
        self.head_smooth = nn.Linear(h_dim, self.out_dim)
        self.spk_lti = nn.Linear(spk_d, self.out_dim)
        self.wave_refiner = CausalGlottalWaveNetRefiner(spk_d=spk_d, h_dim=h_dim, c=wn_c, scale=wn_scale)

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        if delta_z is not None:
            c = c + delta_z
        return self.spk_scale.clamp(1.5, 9.0) * F.normalize(c, dim=-1)

    def forward_waves(
        self,
        feat_bct: torch.Tensor,
        bases: tuple[torch.Tensor, ...],
        c_spk: torch.Tensor,
        win_t: torch.Tensor,
        lens: list[int],
        f0_hz: torch.Tensor,
        comb_mask: torch.Tensor,
        log_env: torch.Tensor,
        lti_bias: torch.Tensor | None = None,
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        Z_in, Z_prev, Z_even, Z_odd, Z_cub, _ = bases
        Z_prev2 = torch.zeros_like(Z_in)
        Z_prev2[:, 2:] = Z_in[:, :-2]
        Z_prev_al = Z_prev * self.phase_adv1
        Z_prev2_al = Z_prev2 * self.phase_adv2

        B, _, T = feat_bct.shape
        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_bct.transpose(1, 2), c_in], dim=-1)))
        for blk in self.blocks:
            x = blk(x, c_spk)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.gru(x)
        h = F.silu(self.out_ln(x + g_out))
        sg = self.spk_gate(c_spk)
        ss = self.spk_shift(c_spk)
        hc = F.silu(self.phon_proj(h) * (1.0 + torch.tanh(sg).unsqueeze(1)) + 0.5 * ss.unsqueeze(1))

        raw = self.head_smooth(hc) + self.spk_lti(c_spk).unsqueeze(1)
        if lti_bias is not None:
            raw = raw + lti_bias.unsqueeze(1)

        voic_ac = torch.sigmoid((feat_bct[:, 131, :] + 0.10) * 3.2)
        voic_ph = (feat_bct[:, 143, :] + 0.85 * feat_bct[:, 144, :] - 0.9 * feat_bct[:, 145, :]).clamp(0.0, 1.0)
        voic_w = (0.55 * voic_ac + 0.45 * voic_ph).clamp(0.0, 1.0).unsqueeze(-1)

        lg_H = 1.90 * torch.tanh(raw[:, :, :128] / 1.90)
        lg_N = 1.20 * torch.tanh(raw[:, :, 128:192] / 1.20)
        ev_b = 0.54 * torch.tanh(raw[:, :, 192:256] / 0.54)
        od_b = 0.54 * torch.tanh(raw[:, :, 256:320] / 0.54)
        cb_b = 0.38 * torch.tanh(raw[:, :, 320:384] / 0.38)
        t1_b = 0.38 * torch.tanh(raw[:, :, 384:448] / 0.38)
        t2_b = 0.24 * torch.tanh(raw[:, :, 448:512] / 0.24)
        ap_32 = 1.25 * torch.tanh(raw[:, :, 512:544] / 1.25)
        hg_32 = 1.15 * torch.tanh(raw[:, :, 544:576] / 1.15)
        hp_32 = 1.10 * torch.tanh(raw[:, :, 576:608] / 1.10)
        hp_32 = torch.cat([torch.zeros_like(hp_32[:, :, :1]), hp_32[:, :, 1:]], dim=-1)
        wp_24 = raw[:, :, 608:632]

        warp_lm = apply_monotonic_formant_warp(log_env, wp_24, self.B24) * voic_w
        ho_lm, ho_ph = apply_harmonic_index_filter(f0_hz, hg_32, hp_32, self.freqs)
        ap_ph = torch.matmul(ap_32, self.B32) * self.ap_taper * voic_w

        M_H = comb_mask * voic_w
        Z_H = M_H * Z_in
        Z_N = (1.0 - M_H) * Z_in
        lm_H = torch.matmul(lg_H, self.B128) + warp_lm + ho_lm
        lm_N = torch.matmul(lg_N, self.B64)
        H_ph = ap_ph + ho_ph * voic_w
        H_rot = torch.complex(torch.cos(H_ph), torch.sin(H_ph))
        Z_out = Z_H * min_phase_from_log_mag(lm_H) * H_rot + Z_N * min_phase_from_log_mag(lm_N)

        fr_rms = torch.sqrt(Z_in.abs().pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        act_gate = (fr_rms / 0.005).clamp(0.0, 1.0)
        harm_gate = (act_gate * (0.15 + 0.85 * voic_w)) * self.hf_taper
        tap_gate = (act_gate * (0.35 + 0.65 * voic_w)) * self.hf_taper

        Z_out = Z_out + harm_gate * (
            torch.matmul(ev_b, self.B64) * Z_even
            + torch.matmul(od_b, self.B64) * Z_odd
            + torch.matmul(cb_b, self.B64) * Z_cub
        )
        Z_out = Z_out + tap_gate * (
            torch.matmul(t1_b, self.B64) * Z_prev_al
            + torch.matmul(t2_b, self.B64) * Z_prev2_al
        )

        ws = synth_waves(Z_out, win_t, lens)
        ws, res_reg = self.wave_refiner(ws, hc, c_spk, f0_hz, voic_w, lens, d_wn_film=d_wn_film)
        reg = (
            res_reg
            + 0.014 * (lg_H[:, :, 1:] - lg_H[:, :, :-1]).pow(2).mean()
            + 0.018 * (lg_N[:, :, 1:] - lg_N[:, :, :-1]).pow(2).mean()
            + 0.012 * ((lg_H[:, 1:] - lg_H[:, :-1]).pow(2).mean() + (ap_32[:, 1:] - ap_32[:, :-1]).pow(2).mean())
        )
        return Z_out, ws, reg


class CausalGlottalWaveNetRefinerV8(nn.Module):
    """Strictly-Causal Pitch-Sync Gated WaveNet Glottal Refiner (v8.1: 10-ch <320Hz LP + V/UV Split Gate)."""

    def __init__(
        self,
        spk_d: int = 192,
        h_dim: int = 416,
        c: int = 144,
        dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128),
        scale: float = 0.92,
        unvoiced_scale: float = 0.16,
    ):
        super().__init__()
        self.c = c
        self.dils = tuple(int(d) for d in dils)
        self.n_layers = len(self.dils)
        self.scale = float(scale)
        self.unvoiced_scale = float(unvoiced_scale)
        k_lp = 65
        n_idx = np.arange(k_lp, dtype=np.float64) - (k_lp - 1) / 2.0
        fc = 320.0 / float(SR)
        sinc = np.sinc(2.0 * fc * n_idx) * np.hamming(k_lp)
        sinc = (sinc / np.sum(sinc)).astype(np.float32)
        self.register_buffer("lp300_kern", torch.from_numpy(sinc).view(1, 1, k_lp))

        self.inp = nn.Conv1d(10, c, kernel_size=5, padding=0)
        self.hc_proj = nn.Linear(h_dim, c)
        self.hc_mid_proj = nn.Linear(h_dim, c)
        self.spk_films = nn.ModuleList([nn.Linear(spk_d, 2 * c) for _ in self.dils])
        self.dws = nn.ModuleList([nn.Conv1d(c, c, kernel_size=5, dilation=d, groups=c, padding=0) for d in self.dils])
        self.pw_fg = nn.ModuleList([nn.Conv1d(c, 2 * c, kernel_size=1) for _ in self.dils])
        self.pw_res = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in self.dils])
        self.pw_skip = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in self.dils])
        self.out1 = nn.Conv1d(c, c, kernel_size=1)
        self.out2 = nn.Conv1d(c, 1, kernel_size=1)

    def forward(
        self,
        ws: list[torch.Tensor],
        hc: torch.Tensor,
        c_spk: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        lens: list[int],
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B, L_max = len(ws), max(lens)
        dev = hc.device
        w_bat = torch.zeros((B, 1, L_max), device=dev, dtype=torch.float32)
        for bi, w in enumerate(ws):
            w_bat[bi, 0, : lens[bi]] = w
        w_prev = F.pad(w_bat[:, :, :-1], (1, 0))
        w_pre = w_bat - 0.95 * w_prev
        w_lo = F.conv1d(F.pad(w_bat, (64, 0)), self.lp300_kern)
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=L_max, mode="linear", align_corners=False)
        vc_up = F.interpolate(voic_w.transpose(1, 2), size=L_max, mode="linear", align_corners=False).clamp(0.0, 1.0)
        dphi = (2.0 * math.pi / float(SR)) * f0_up.clamp(50.0, 480.0)
        phi = torch.cumsum(dphi, dim=-1) % (2.0 * math.pi)
        harm_feats = torch.cat([
            torch.sin(phi) * vc_up, torch.cos(phi) * vc_up,
            torch.sin(2.0 * phi) * vc_up, torch.cos(2.0 * phi) * vc_up,
            torch.sin(3.0 * phi) * vc_up, torch.cos(3.0 * phi) * vc_up,
        ], dim=1)
        x_in = torch.cat([w_bat, w_pre, w_lo, harm_feats, vc_up], dim=1)
        local_rms = torch.sqrt(F.avg_pool1d(F.pad(w_bat.pow(2), (255, 0)), kernel_size=256, stride=1) + 1e-10)
        env_gate = (local_rms / 0.012).clamp(0.0, 1.0)
        mid_idx = self.n_layers // 2

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hc_up = F.interpolate(self.hc_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            hc_mid_up = F.interpolate(self.hc_mid_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            h = F.silu(self.inp(F.pad(x_in, (4, 0))) + 0.40 * hc_up)
            skip_sum = torch.zeros_like(h)
            for li, d in enumerate(self.dils):
                if li == mid_idx:
                    h = h + 0.30 * hc_mid_up
                u = self.dws[li](F.pad(h, (4 * d, 0)))
                film = self.spk_films[li](c_spk) + (d_wn_film[li] if d_wn_film is not None else 0.0)
                gam, bet = film.chunk(2, dim=-1)
                u = u * (1.0 + 0.50 * torch.tanh(gam).unsqueeze(-1)) + 0.45 * torch.tanh(bet).unsqueeze(-1)
                f_act, g_act = self.pw_fg[li](u).chunk(2, dim=1)
                z = torch.tanh(f_act) * torch.sigmoid(g_act)
                h = h + 0.50 * self.pw_res[li](z)
                skip_sum = skip_sum + self.pw_skip[li](z)
            s_out = F.silu(skip_sum * (1.0 / math.sqrt(self.n_layers)))
            res_raw = self.out2(F.silu(self.out1(s_out))).float()

        vu_scale = self.scale * vc_up + self.unvoiced_scale * (1.0 - vc_up)
        res = env_gate * (vu_scale * torch.tanh(res_raw))
        return [ws[bi] + res[bi, 0, : lens[bi]] for bi in range(B)], 0.012 * res.pow(2).mean()


class CHCVSpkSmoothV8(nn.Module):
    """Path A Plan B: 1,156-Speaker Smooth WOLA + Causal K=8 Prototype Cross-Attn + 16L V/UV-Gated Glottal WaveNet."""

    def __init__(
        self,
        B24: torch.Tensor,
        B32: torch.Tensor,
        B64: torch.Tensor,
        B128: torch.Tensor,
        d: int = 256,
        spk_d: int = 192,
        h_dim: int = 416,
        wn_c: int = 144,
        wn_dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128),
        wn_scale: float = 0.92,
        wn_unvoiced_scale: float = 0.16,
    ):
        super().__init__()
        self.d = d; self.spk_d = spk_d; self.h_dim = h_dim
        self.wn_c = wn_c; self.wn_dils = tuple(int(v) for v in wn_dils)
        self.wn_scale = wn_scale; self.wn_unvoiced_scale = wn_unvoiced_scale
        self.register_buffer("B24", B24)
        self.register_buffer("B32", B32)
        self.register_buffer("B64", B64)
        self.register_buffer("B128", B128)
        self.register_buffer("I32_128", build_band_interp(32, 128))
        self.register_buffer("I16_64", build_band_interp(16, 64))
        self.register_buffer("I16_32", build_band_interp(16, 32))
        self.register_buffer("I8_24", build_band_interp(8, 24))
        freqs = torch.linspace(0.0, SR / 2.0, N_BINS)
        self.register_buffer("freqs", freqs)
        self.register_buffer("hf_taper", torch.sigmoid((5800.0 - freqs) / 500.0).view(1, 1, N_BINS))
        self.register_buffer("ap_taper", (torch.sigmoid((freqs - 90.0) / 40.0) * torch.sigmoid((6500.0 - freqs) / 450.0)).view(1, 1, N_BINS))
        ang1 = 2.0 * math.pi * torch.arange(N_BINS, dtype=torch.float32) * (HOP / float(N_FFT))
        self.register_buffer("phase_adv1", torch.complex(torch.cos(ang1), torch.sin(ang1)).view(1, 1, N_BINS))
        self.register_buffer("phase_adv2", torch.complex(torch.cos(2.0 * ang1), torch.sin(2.0 * ang1)).view(1, 1, N_BINS))

        self.spk_net = nn.Sequential(
            nn.Linear(256 + 192 + 64 + 3, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(384, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.5))
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(159 + 64, d)
        self.blocks = nn.ModuleList([CausalFiLMDwBlock(d, spk_d, k=5, dil=dil, drop=0.04) for dil in (1, 2, 4, 8, 16)])
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(d)
        self.phon_proj = nn.Linear(d, h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)
        self.proto_enc = nn.Sequential(nn.Linear(192, spk_d), nn.LayerNorm(spk_d), nn.SiLU())
        self.proto_q = nn.Linear(d, spk_d)
        self.proto_k = nn.Linear(spk_d, spk_d)
        self.proto_v = nn.Linear(spk_d, h_dim)
        self.proto_scale = nn.Parameter(torch.full((1,), 0.02))
        self.out_dim = 632
        self.head_smooth = nn.Linear(h_dim, self.out_dim)
        self.spk_lti = nn.Linear(spk_d, self.out_dim)
        self.wave_refiner = CausalGlottalWaveNetRefinerV8(
            spk_d=spk_d, h_dim=h_dim, c=wn_c, dils=self.wn_dils, scale=wn_scale, unvoiced_scale=wn_unvoiced_scale,
        )

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        if delta_z is not None:
            c = c + delta_z
        return self.spk_scale.clamp(1.5, 9.0) * F.normalize(c, dim=-1)

    def encode_proto(self, proto_raw: torch.Tensor | None, d_proto: torch.Tensor | None = None) -> torch.Tensor | None:
        if proto_raw is None:
            return None
        p = self.proto_enc(proto_raw)
        if d_proto is not None:
            p = p + d_proto
        return F.normalize(p, dim=-1) * 2.5

    def forward_waves(
        self,
        feat_bct: torch.Tensor,
        bases: tuple[torch.Tensor, ...],
        c_spk: torch.Tensor,
        win_t: torch.Tensor,
        lens: list[int],
        f0_hz: torch.Tensor,
        comb_mask: torch.Tensor,
        log_env: torch.Tensor,
        proto_spk: torch.Tensor | None = None,
        lti_bias: torch.Tensor | None = None,
        d_wn_film: list[torch.Tensor] | None = None,
        d_bfilm: list[torch.Tensor] | None = None,
        d_gate: torch.Tensor | None = None,
        d_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        Z_in, Z_prev, Z_even, Z_odd, Z_cub, _ = bases
        Z_prev2 = torch.zeros_like(Z_in)
        Z_prev2[:, 2:] = Z_in[:, :-2]
        Z_prev_al = Z_prev * self.phase_adv1
        Z_prev2_al = Z_prev2 * self.phase_adv2

        B, _, T = feat_bct.shape
        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_bct.transpose(1, 2), c_in], dim=-1)))
        for bi, blk in enumerate(self.blocks):
            if d_bfilm is None:
                x = blk(x, c_spk)
            else:
                h_b = blk.ln(blk.dw(F.pad(x.transpose(1, 2), (blk.pad, 0))).transpose(1, 2))
                gam, bet = (blk.film(c_spk) + d_bfilm[bi]).chunk(2, dim=-1)
                h_b = h_b * (1.0 + 0.5 * torch.tanh(gam).unsqueeze(1)) + 0.5 * bet.unsqueeze(1)
                u_b, v_b = blk.pw1(h_b).chunk(2, dim=-1)
                x = x + blk.drop(blk.pw2(u_b * torch.sigmoid(v_b)))
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.gru(x)
        h = F.silu(self.out_ln(x + g_out))
        sg = self.spk_gate(c_spk) + (d_gate if d_gate is not None else 0.0)
        ss = self.spk_shift(c_spk) + (d_shift if d_shift is not None else 0.0)
        hc = F.silu(self.phon_proj(h) * (1.0 + torch.tanh(sg).unsqueeze(1)) + 0.5 * ss.unsqueeze(1))
        if proto_spk is not None:
            q_p = self.proto_q(h)
            k_p = self.proto_k(proto_spk)
            v_p = self.proto_v(proto_spk)
            attn = torch.softmax(torch.bmm(q_p, k_p.transpose(1, 2)) * (1.0 / math.sqrt(self.spk_d)), dim=-1)
            hc = hc + torch.tanh(self.proto_scale) * F.silu(torch.bmm(attn, v_p))

        raw = self.head_smooth(hc) + self.spk_lti(c_spk).unsqueeze(1)
        if lti_bias is not None:
            raw = raw + lti_bias.unsqueeze(1)

        voic_ac = torch.sigmoid((feat_bct[:, 131, :] + 0.10) * 3.2)
        voic_ph = (feat_bct[:, 143, :] + 0.85 * feat_bct[:, 144, :] - 0.9 * feat_bct[:, 145, :]).clamp(0.0, 1.0)
        voic_w = (0.55 * voic_ac + 0.45 * voic_ph).clamp(0.0, 1.0).unsqueeze(-1)

        lg_H = 1.90 * torch.tanh(raw[:, :, :128] / 1.90)
        lg_N = 1.20 * torch.tanh(raw[:, :, 128:192] / 1.20)
        ev_b = 0.54 * torch.tanh(raw[:, :, 192:256] / 0.54)
        od_b = 0.54 * torch.tanh(raw[:, :, 256:320] / 0.54)
        cb_b = 0.38 * torch.tanh(raw[:, :, 320:384] / 0.38)
        t1_b = 0.38 * torch.tanh(raw[:, :, 384:448] / 0.38)
        t2_b = 0.24 * torch.tanh(raw[:, :, 448:512] / 0.24)
        ap_32 = 1.25 * torch.tanh(raw[:, :, 512:544] / 1.25)
        hg_32 = 1.15 * torch.tanh(raw[:, :, 544:576] / 1.15)
        hp_32 = 1.10 * torch.tanh(raw[:, :, 576:608] / 1.10)
        hp_32 = torch.cat([torch.zeros_like(hp_32[:, :, :1]), hp_32[:, :, 1:]], dim=-1)
        wp_24 = raw[:, :, 608:632]

        warp_lm = apply_monotonic_formant_warp(log_env, wp_24, self.B24) * voic_w
        ho_lm, ho_ph = apply_harmonic_index_filter(f0_hz, hg_32, hp_32, self.freqs)
        ap_ph = torch.matmul(ap_32, self.B32) * self.ap_taper * voic_w

        M_H = comb_mask * voic_w
        Z_H = M_H * Z_in
        Z_N = (1.0 - M_H) * Z_in
        lm_H = torch.matmul(lg_H, self.B128) + warp_lm + ho_lm
        lm_N = torch.matmul(lg_N, self.B64)
        H_ph = ap_ph + ho_ph * voic_w
        H_rot = torch.complex(torch.cos(H_ph), torch.sin(H_ph))
        Z_out = Z_H * min_phase_from_log_mag(lm_H) * H_rot + Z_N * min_phase_from_log_mag(lm_N)

        fr_rms = torch.sqrt(Z_in.abs().pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        act_gate = (fr_rms / 0.005).clamp(0.0, 1.0)
        harm_gate = (act_gate * (0.15 + 0.85 * voic_w)) * self.hf_taper
        tap_gate = (act_gate * (0.35 + 0.65 * voic_w)) * self.hf_taper

        Z_out = Z_out + harm_gate * (
            torch.matmul(ev_b, self.B64) * Z_even + torch.matmul(od_b, self.B64) * Z_odd + torch.matmul(cb_b, self.B64) * Z_cub
        )
        Z_out = Z_out + tap_gate * (
            torch.matmul(t1_b, self.B64) * Z_prev_al + torch.matmul(t2_b, self.B64) * Z_prev2_al
        )

        ws = synth_waves(Z_out, win_t, lens)
        ws, res_reg = self.wave_refiner(ws, hc, c_spk, f0_hz, voic_w, lens, d_wn_film=d_wn_film)
        reg = (
            res_reg
            + 0.014 * (lg_H[:, :, 1:] - lg_H[:, :, :-1]).pow(2).mean()
            + 0.018 * (lg_N[:, :, 1:] - lg_N[:, :, :-1]).pow(2).mean()
            + 0.012 * sum((b[:, :, 1:] - b[:, :, :-1]).pow(2).mean() for b in (ev_b, od_b, cb_b, t1_b, t2_b))
            + 0.025 * ((ap_32[:, :, 1:] - ap_32[:, :, :-1]).pow(2).mean() + (hg_32[:, :, 1:] - hg_32[:, :, :-1]).pow(2).mean() + (hp_32[:, :, 1:] - hp_32[:, :, :-1]).pow(2).mean())
            + 0.035 * (wp_24[:, :, 1:] - wp_24[:, :, :-1]).pow(2).mean()
            + 0.012 * ((lg_H[:, 1:] - lg_H[:, :-1]).pow(2).mean() + (ap_32[:, 1:] - ap_32[:, :-1]).pow(2).mean())
            + 0.002 * lg_H.pow(2).mean() + 0.006 * lg_N.pow(2).mean() + 0.012 * wp_24.pow(2).mean()
            + 0.007 * sum(b.pow(2).mean() for b in (ev_b, od_b, cb_b, t1_b, t2_b, hg_32, hp_32))
        )
        return Z_out, ws, reg


def extract_ref_frames_np(
    x16: np.ndarray,
    x_raw_1024_t: np.ndarray,
    W_ana64: np.ndarray,
    win_np: np.ndarray,
    max_frames: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract active 50 Hz frame-level `(x_raw_in [N, 1024], spec64_utt [N, 64])` from one human clip."""
    x_pad = np.pad(x16.astype(np.float32), (WIN - HOP, WIN))
    n_f = (len(x_pad) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN), strides=(x_pad.strides[0] * HOP, x_pad.strides[0])
    )
    pwr = (np.abs(np.fft.rfft(frames * win_np[None, :], n=N_FFT, axis=1)) ** 2).T
    bp = W_ana64 @ pwr
    log_b = 10.0 * np.log10(np.maximum(bp, 1e-8))
    fr_mean = log_b.mean(axis=0)

    T_w = max(1, int(x_raw_1024_t.shape[1]))
    idx_f = np.clip(np.round(np.linspace(0, max(0, n_f - 1), T_w)).astype(np.int64), 0, max(0, n_f - 1))
    log_b_w = log_b[:, idx_f]
    en_w = fr_mean[idx_f]

    xw = x_raw_1024_t[:, :T_w].astype(np.float32)
    mu = xw.mean(axis=1, keepdims=True)
    sd = np.sqrt(xw.var(axis=1, keepdims=True) + 1e-5)
    xw_in = np.clip((xw - mu) / sd, -8.0, 8.0)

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
    xraw_act = xw_in[:, act_idx].T.astype(np.float32)
    return xraw_act, spec64_utt


def pack_ref_frames_batch(
    ref_tuples_per_item: list[list[tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    max_total_frames: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate 1..6 enrollment clips per batch item into padded `(xraw [B,L,1024], spec64 [B,L,64], mask [B,L])`."""
    B = len(ref_tuples_per_item)
    x_list, s_list, lens = [], [], []
    for clips in ref_tuples_per_item:
        if not clips:
            x_cat = torch.zeros((1, 1024), dtype=torch.float32)
            s_cat = torch.zeros((1, 64), dtype=torch.float32)
        else:
            x_cat = torch.cat([c[0].float() for c in clips], dim=0)
            s_cat = torch.cat([c[1].float() for c in clips], dim=0)
        n = int(x_cat.shape[0])
        if n > max_total_frames:
            idx = torch.linspace(0, n - 1, max_total_frames).round().long()
            x_cat = x_cat[idx]
            s_cat = s_cat[idx]
            n = max_total_frames
        x_list.append(x_cat)
        s_list.append(s_cat)
        lens.append(n)
    L_max = max(lens)
    xraw_b = torch.zeros((B, L_max, 1024), device=device, dtype=torch.float32)
    spec_b = torch.zeros((B, L_max, 64), device=device, dtype=torch.float32)
    mask_b = torch.zeros((B, L_max), device=device, dtype=torch.bool)
    for bi in range(B):
        n = lens[bi]
        xraw_b[bi, :n] = x_list[bi].to(device)
        spec_b[bi, :n] = s_list[bi].to(device)
        mask_b[bi, :n] = True
    return xraw_b, spec_b, mask_b


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, d_model: int, n_heads: int = 8, ffn_mult: int = 2, drop: float = 0.08, attn_drop: float = 0.10):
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


class PerceiverRefEncoder(nn.Module):
    def __init__(self, m_protos: int = 32, d_ref: int = 256, n_heads: int = 8, n_layers: int = 2):
        super().__init__()
        self.m_protos = m_protos
        self.d_ref = d_ref
        self.xraw_drop = nn.Dropout(0.35)
        self.xraw_stem = nn.Sequential(nn.Linear(1024, 96, bias=False), nn.LayerNorm(96), nn.SiLU())
        self.spec_stem = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU())
        self.fuse_stem = nn.Sequential(nn.Linear(224, d_ref), nn.LayerNorm(d_ref), nn.SiLU(), nn.Dropout(0.15))
        self.latents = nn.Parameter(torch.randn(1, m_protos, d_ref) * 0.02)
        self.cross_layers = nn.ModuleList([MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=n_heads, ffn_mult=2, drop=0.08, attn_drop=0.10) for _ in range(n_layers)])
        self.self_layers = nn.ModuleList([MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=n_heads, ffn_mult=2, drop=0.08, attn_drop=0.10) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(d_ref)
        self.pool_attn = nn.Sequential(nn.Linear(d_ref, d_ref // 4), nn.Tanh(), nn.Linear(d_ref // 4, 1))
        self.gmu_ln = nn.LayerNorm(d_ref)
        self.perc_proj = nn.Sequential(nn.Linear(2 * d_ref, d_ref), nn.LayerNorm(d_ref), nn.SiLU(), nn.Dropout(0.15))
        self.aux_id_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(d_ref, d_ref), nn.LayerNorm(d_ref), nn.SiLU(), nn.Linear(d_ref, 256))
        self.aux_pre_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(d_ref, 2048))

    def forward(
        self,
        xraw_b: torch.Tensor,
        spec64_b: torch.Tensor,
        ref_mask_b: torch.Tensor,
        d_R32: torch.Tensor | None = None,
        return_gmu: bool = False,
    ):
        B = xraw_b.shape[0]
        rel64 = spec64_b - spec64_b.mean(dim=-1, keepdim=True)
        xr_f = self.xraw_stem(self.xraw_drop(xraw_b))
        sp_f = self.spec_stem(torch.cat([spec64_b, rel64], dim=-1))
        fr_emb = self.fuse_stem(torch.cat([xr_f, sp_f], dim=-1))
        m_f = ref_mask_b.float().unsqueeze(-1)
        g_mu = self.gmu_ln((fr_emb * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0))
        lat = self.latents.expand(B, -1, -1)
        for ca, sa in zip(self.cross_layers, self.self_layers):
            lat = ca(lat, fr_emb, kv_mask=ref_mask_b)
            lat = sa(lat, lat, kv_mask=None)
        R_32 = self.out_ln(lat)
        if d_R32 is not None:
            R_32 = R_32 + d_R32
        w = torch.softmax(self.pool_attn(R_32), dim=1)
        c_perc = self.perc_proj(torch.cat([(w * R_32).sum(dim=1), g_mu], dim=-1))
        if return_gmu:
            return R_32, c_perc, g_mu
        return R_32, c_perc


class GlobalRefTokens(nn.Module):
    def __init__(self, spk_raw_dim: int = 515, n_tokens: int = 8, d_ref: int = 256, hidden: int = 256):
        super().__init__()
        self.n_tokens = int(n_tokens)
        self.d_ref = int(d_ref)
        self.in_drop = nn.Dropout(0.22)
        self.trunk = nn.Sequential(nn.Linear(spk_raw_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.18))
        self.tok_out = nn.Linear(hidden, self.n_tokens * self.d_ref)
        nn.init.zeros_(self.tok_out.weight)
        nn.init.zeros_(self.tok_out.bias)

    def forward(self, spk_raw: torch.Tensor) -> torch.Tensor:
        x = torch.cat([spk_raw[:, :256] / 16.0, spk_raw[:, 256:448] / 14.0, spk_raw[:, 448:512] / 5.0, spk_raw[:, 512:515]], dim=-1)
        return self.tok_out(self.trunk(self.in_drop(x))).view(spk_raw.shape[0], self.n_tokens, self.d_ref)


class CausalCrossAttnResidual(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int = 256, attn_dim: int = 256, out_dim: int | None = None, n_heads: int = 8, zero_init_out: bool = True, attn_drop: float = 0.12):
        super().__init__()
        self.attn_dim = attn_dim
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.attn_drop = float(attn_drop)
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
        ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=(self.attn_drop if self.training else 0.0))
        return self.out_proj(ctx.transpose(1, 2).contiguous().view(B, T, self.attn_dim))


class CausalGlottalWaveNetRefinerV9(nn.Module):
    """V9 Path A: 16L Pitch-Sync Gated WaveNet + Dynamic Phoneme-Cross-Attn FiLM."""

    def __init__(
        self,
        spk_d: int = 192,
        h_dim: int = 416,
        c: int = 144,
        wn_ctx_dim: int = 192,
        dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128),
        scale: float = 0.92,
        unvoiced_scale: float = 0.16,
        ckpt_group: int = 2,
    ):
        super().__init__()
        self.c = c
        self.wn_ctx_dim = wn_ctx_dim
        self.dils = tuple(int(d) for d in dils)
        self.n_layers = len(self.dils)
        self.scale = float(scale)
        self.unvoiced_scale = float(unvoiced_scale)
        self.ckpt_group = max(1, int(ckpt_group))
        k_lp = 65
        n_idx = np.arange(k_lp, dtype=np.float64) - (k_lp - 1) / 2.0
        fc = 320.0 / float(SR)
        sinc = np.sinc(2.0 * fc * n_idx) * np.hamming(k_lp)
        sinc = (sinc / np.sum(sinc)).astype(np.float32)
        self.register_buffer("lp300_kern", torch.from_numpy(sinc).view(1, 1, k_lp))
        self.inp = nn.Conv1d(10, c, kernel_size=5, padding=0)
        self.hc_proj = nn.Linear(h_dim, c)
        self.hc_mid_proj = nn.Linear(h_dim, c)
        nn.init.zeros_(self.hc_mid_proj.weight)
        nn.init.zeros_(self.hc_mid_proj.bias)
        self.spk_films = nn.ModuleList([nn.Linear(spk_d, 2 * c) for _ in self.dils])
        self.dws = nn.ModuleList([nn.Conv1d(c, c, kernel_size=5, dilation=d, groups=c, padding=0) for d in self.dils])
        self.pw_fg = nn.ModuleList([nn.Conv1d(c, 2 * c, kernel_size=1) for _ in self.dils])
        self.pw_res = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in self.dils])
        self.pw_skip = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in self.dils])
        self.wn_dyn_films = nn.ModuleList([nn.Conv1d(wn_ctx_dim, 2 * c, kernel_size=1) for _ in self.dils])
        for conv in self.wn_dyn_films:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
        self.out1 = nn.Conv1d(c, c, kernel_size=1)
        self.out2 = nn.Conv1d(c, 1, kernel_size=1)
        nn.init.zeros_(self.out2.weight)
        nn.init.zeros_(self.out2.bias)

    def _run_layer(self, h_in: torch.Tensor, f_static: torch.Tensor, ctx_up: torch.Tensor | None, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        dil = self.dils[idx]
        u = self.dws[idx](F.pad(h_in, (4 * dil, 0)))
        f_tot = f_static.unsqueeze(-1)
        if ctx_up is not None:
            f_tot = f_tot + self.wn_dyn_films[idx](ctx_up)
        gam, bet = f_tot.chunk(2, dim=1)
        u = u * (1.0 + 0.50 * torch.tanh(gam)) + 0.45 * torch.tanh(bet)
        f_act, g_act = self.pw_fg[idx](u).chunk(2, dim=1)
        z = torch.tanh(f_act) * torch.sigmoid(g_act)
        return h_in + 0.50 * self.pw_res[idx](z), self.pw_skip[idx](z)

    def forward(
        self,
        ws: list[torch.Tensor],
        hc: torch.Tensor,
        c_spk: torch.Tensor,
        f0_hz: torch.Tensor,
        voic_w: torch.Tensor,
        lens: list[int],
        wn_ctx: torch.Tensor | None = None,
        d_wn_film: list[torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B, L_max = len(ws), max(lens)
        dev = hc.device
        w_bat = torch.zeros((B, 1, L_max), device=dev, dtype=torch.float32)
        for bi, w in enumerate(ws):
            w_bat[bi, 0, : lens[bi]] = w
        w_prev = F.pad(w_bat[:, :, :-1], (1, 0))
        w_pre = w_bat - 0.95 * w_prev
        w_lo = F.conv1d(F.pad(w_bat, (64, 0)), self.lp300_kern)
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=L_max, mode="linear", align_corners=False)
        vc_up = F.interpolate(voic_w.transpose(1, 2), size=L_max, mode="linear", align_corners=False).clamp(0.0, 1.0)
        dphi = (2.0 * math.pi / float(SR)) * f0_up.clamp(50.0, 480.0)
        phi = torch.cumsum(dphi, dim=-1) % (2.0 * math.pi)
        harm_feats = torch.cat([
            torch.sin(phi) * vc_up, torch.cos(phi) * vc_up,
            torch.sin(2.0 * phi) * vc_up, torch.cos(2.0 * phi) * vc_up,
            torch.sin(3.0 * phi) * vc_up, torch.cos(3.0 * phi) * vc_up,
        ], dim=1)
        x_in = torch.cat([w_bat, w_pre, w_lo, harm_feats, vc_up], dim=1)
        local_rms = torch.sqrt(F.avg_pool1d(F.pad(w_bat.pow(2), (255, 0)), kernel_size=256, stride=1) + 1e-10)
        env_gate = (local_rms / 0.012).clamp(0.0, 1.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            hc_up = F.interpolate(self.hc_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            hc_mid_up = F.interpolate(self.hc_mid_proj(hc).transpose(1, 2), size=L_max, mode="linear", align_corners=False)
            ctx_up = F.interpolate(wn_ctx.transpose(1, 2), size=L_max, mode="linear", align_corners=False) if wn_ctx is not None else None
            h = F.silu(self.inp(F.pad(x_in, (4, 0))) + 0.40 * hc_up)
            skip_sum = torch.zeros_like(h)
            use_ckpt = self.training or torch.is_grad_enabled()
            mid_idx = self.n_layers // 2
            films = [self.spk_films[li](c_spk) + (d_wn_film[li] if d_wn_film is not None else 0.0) for li in range(self.n_layers)]
            if use_ckpt:
                for g0 in range(0, self.n_layers, self.ckpt_group):
                    g1 = min(self.n_layers, g0 + self.ckpt_group)

                    def _group_fn(h_in: torch.Tensor, mid_feat: torch.Tensor, ctx_f: torch.Tensor, *flms: torch.Tensor, s0: int = g0, s1: int = g1):
                        cur = h_in
                        sk_acc = torch.zeros_like(h_in)
                        c_in = ctx_f if wn_ctx is not None else None
                        for off, li in enumerate(range(s0, s1)):
                            if li == mid_idx:
                                cur = cur + 0.30 * mid_feat
                            cur, sk = self._run_layer(cur, flms[off], c_in, li)
                            sk_acc = sk_acc + sk
                        return cur, sk_acc

                    dummy_ctx = ctx_up if ctx_up is not None else h.new_zeros((1,))
                    h, sk_grp = grad_ckpt(_group_fn, h, hc_mid_up, dummy_ctx, *films[g0:g1], use_reentrant=False)
                    skip_sum = skip_sum + sk_grp
            else:
                for li in range(self.n_layers):
                    if li == mid_idx:
                        h = h + 0.30 * hc_mid_up
                    h, sk = self._run_layer(h, films[li], ctx_up, li)
                    skip_sum = skip_sum + sk
            s_out = F.silu(skip_sum * (1.0 / math.sqrt(self.n_layers)))
            res_raw = self.out2(F.silu(self.out1(s_out))).float()
        vu_scale = self.scale * vc_up + self.unvoiced_scale * (1.0 - vc_up)
        res = env_gate * (vu_scale * torch.tanh(res_raw))
        return [ws[bi] + res[bi, 0, : lens[bi]] for bi in range(B)], 0.012 * res.pow(2).mean()


class CHCVSpkSmoothV9(nn.Module):
    """Path A CHCV-v9: Smooth WOLA + Dual-Scale R_40 (M=32 Frame Perceiver + M_g=8 Global) + Causal WaveNet."""

    def __init__(
        self,
        B24: torch.Tensor,
        B32: torch.Tensor,
        B64: torch.Tensor,
        B128: torch.Tensor,
        d: int = 256,
        spk_d: int = 192,
        h_dim: int = 416,
        wn_c: int = 144,
        wn_dils: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128),
        wn_scale: float = 0.92,
        wn_unvoiced_scale: float = 0.16,
        m_protos: int = 32,
        d_ref: int = 256,
        wn_ctx_dim: int = 192,
        ckpt_group: int = 2,
    ):
        super().__init__()
        self.d = d; self.spk_d = spk_d; self.h_dim = h_dim
        self.wn_c = wn_c; self.wn_dils = tuple(int(v) for v in wn_dils)
        self.wn_scale = wn_scale; self.wn_unvoiced_scale = wn_unvoiced_scale
        self.m_protos = m_protos; self.d_ref = d_ref; self.wn_ctx_dim = wn_ctx_dim
        self.register_buffer("B24", B24)
        self.register_buffer("B32", B32)
        self.register_buffer("B64", B64)
        self.register_buffer("B128", B128)
        self.register_buffer("I32_128", build_band_interp(32, 128))
        self.register_buffer("I16_64", build_band_interp(16, 64))
        self.register_buffer("I16_32", build_band_interp(16, 32))
        self.register_buffer("I8_24", build_band_interp(8, 24))
        freqs = torch.linspace(0.0, SR / 2.0, N_BINS)
        self.register_buffer("freqs", freqs)
        self.register_buffer("hf_taper", torch.sigmoid((5800.0 - freqs) / 500.0).view(1, 1, N_BINS))
        self.register_buffer("ap_taper", (torch.sigmoid((freqs - 90.0) / 40.0) * torch.sigmoid((6500.0 - freqs) / 450.0)).view(1, 1, N_BINS))
        ang1 = 2.0 * math.pi * torch.arange(N_BINS, dtype=torch.float32) * (HOP / float(N_FFT))
        self.register_buffer("phase_adv1", torch.complex(torch.cos(ang1), torch.sin(ang1)).view(1, 1, N_BINS))
        self.register_buffer("phase_adv2", torch.complex(torch.cos(2.0 * ang1), torch.sin(2.0 * ang1)).view(1, 1, N_BINS))

        self.spk_net = nn.Sequential(
            nn.Linear(256 + 192 + 64 + 3, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(384, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.5))
        self.spk_in = nn.Linear(spk_d, 64)
        self.inp = nn.Linear(159 + 64, d)
        self.blocks = nn.ModuleList([CausalFiLMDwBlock(d, spk_d, k=5, dil=dil, drop=0.04) for dil in (1, 2, 4, 8, 16)])
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(d)
        self.phon_proj = nn.Linear(d, h_dim)
        self.spk_gate = nn.Linear(spk_d, h_dim)
        self.spk_shift = nn.Linear(spk_d, h_dim)

        self.ref_enc = PerceiverRefEncoder(m_protos=m_protos, d_ref=d_ref, n_heads=8, n_layers=2)
        self.global_tok = GlobalRefTokens(spk_raw_dim=515, n_tokens=8, d_ref=d_ref, hidden=256)
        self.mid_xattn = CausalCrossAttnResidual(q_dim=d, kv_dim=d_ref, attn_dim=256, out_dim=d, n_heads=8, zero_init_out=True)
        self.hc_xattn = CausalCrossAttnResidual(q_dim=d + h_dim, kv_dim=d_ref, attn_dim=256, out_dim=h_dim, n_heads=8, zero_init_out=True)
        self.wn_xattn = CausalCrossAttnResidual(q_dim=d + h_dim + 2, kv_dim=d_ref, attn_dim=256, out_dim=wn_ctx_dim, n_heads=8, zero_init_out=False)
        self.wn_ctx_ln = nn.LayerNorm(wn_ctx_dim)

        self.out_dim = 632
        self.head_smooth = nn.Linear(h_dim, self.out_dim)
        self.spk_lti = nn.Linear(spk_d, self.out_dim)
        self.wave_refiner = CausalGlottalWaveNetRefinerV9(
            spk_d=spk_d, h_dim=h_dim, c=wn_c, wn_ctx_dim=wn_ctx_dim, dils=self.wn_dils,
            scale=wn_scale, unvoiced_scale=wn_unvoiced_scale, ckpt_group=ckpt_group,
        )
        self.meta_lrs = nn.Parameter(torch.tensor([0.040, 0.050, 0.035, 0.030, 0.060, 0.060], dtype=torch.float32))

    def encode_spk(self, spk_raw: torch.Tensor, delta_z: torch.Tensor | None = None, c_perc: torch.Tensor | None = None) -> torch.Tensor:
        c = self.spk_net(spk_raw)
        if delta_z is not None:
            c = c + delta_z
        return self.spk_scale.clamp(1.5, 9.0) * F.normalize(c, dim=-1, eps=1e-6)

    def forward_waves(
        self,
        feat_bct: torch.Tensor,
        bases: tuple[torch.Tensor, ...],
        c_spk: torch.Tensor,
        win_t: torch.Tensor,
        lens: list[int],
        f0_hz: torch.Tensor,
        comb_mask: torch.Tensor,
        log_env: torch.Tensor,
        R_32: torch.Tensor | None = None,
        lti_bias: torch.Tensor | None = None,
        d_wn_film: list[torch.Tensor] | None = None,
        d_bfilm: list[torch.Tensor] | None = None,
        d_gate: torch.Tensor | None = None,
        d_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        Z_in, Z_prev, Z_even, Z_odd, Z_cub, _ = bases
        Z_prev2 = torch.zeros_like(Z_in)
        Z_prev2[:, 2:] = Z_in[:, :-2]
        Z_prev_al = Z_prev * self.phase_adv1
        Z_prev2_al = Z_prev2 * self.phase_adv2

        B, _, T = feat_bct.shape
        c_in = F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, T, 64)
        x = F.silu(self.inp(torch.cat([feat_bct.transpose(1, 2), c_in], dim=-1)))
        for bi, blk in enumerate(self.blocks):
            if d_bfilm is None:
                x = blk(x, c_spk)
            else:
                h_b = blk.ln(blk.dw(F.pad(x.transpose(1, 2), (blk.pad, 0))).transpose(1, 2))
                gam, bet = (blk.film(c_spk) + d_bfilm[bi]).chunk(2, dim=-1)
                h_b = h_b * (1.0 + 0.5 * torch.tanh(gam).unsqueeze(1)) + 0.5 * bet.unsqueeze(1)
                u_b, v_b = blk.pw1(h_b).chunk(2, dim=-1)
                x = x + blk.drop(blk.pw2(u_b * torch.sigmoid(v_b)))
            if bi == 2 and R_32 is not None:
                x = x + self.mid_xattn(x, R_32)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.gru(x)
        h = F.silu(self.out_ln(x + g_out))
        sg = self.spk_gate(c_spk) + (d_gate if d_gate is not None else 0.0)
        ss = self.spk_shift(c_spk) + (d_shift if d_shift is not None else 0.0)
        hc = F.silu(self.phon_proj(h) * (1.0 + torch.tanh(sg).unsqueeze(1)) + 0.5 * ss.unsqueeze(1))
        if R_32 is not None:
            hc = hc + self.hc_xattn(torch.cat([h, hc], dim=-1), R_32)

        raw = self.head_smooth(hc) + self.spk_lti(c_spk).unsqueeze(1)
        if lti_bias is not None:
            raw = raw + lti_bias.unsqueeze(1)

        voic_ac = torch.sigmoid((feat_bct[:, 131, :] + 0.10) * 3.2)
        voic_ph = (feat_bct[:, 143, :] + 0.85 * feat_bct[:, 144, :] - 0.9 * feat_bct[:, 145, :]).clamp(0.0, 1.0)
        voic_w = (0.55 * voic_ac + 0.45 * voic_ph).clamp(0.0, 1.0).unsqueeze(-1)

        wn_ctx = None
        if R_32 is not None:
            f0_rel = torch.log2(f0_hz.clamp(50.0, 480.0) / 150.0).unsqueeze(-1)
            q_wn = torch.cat([h, hc, f0_rel, voic_w], dim=-1)
            wn_ctx = self.wn_ctx_ln(self.wn_xattn(q_wn, R_32))

        lg_H = 1.90 * torch.tanh(raw[:, :, :128] / 1.90)
        lg_N = 1.20 * torch.tanh(raw[:, :, 128:192] / 1.20)
        ev_b = 0.54 * torch.tanh(raw[:, :, 192:256] / 0.54)
        od_b = 0.54 * torch.tanh(raw[:, :, 256:320] / 0.54)
        cb_b = 0.38 * torch.tanh(raw[:, :, 320:384] / 0.38)
        t1_b = 0.38 * torch.tanh(raw[:, :, 384:448] / 0.38)
        t2_b = 0.24 * torch.tanh(raw[:, :, 448:512] / 0.24)
        ap_32 = 1.25 * torch.tanh(raw[:, :, 512:544] / 1.25)
        hg_32 = 1.15 * torch.tanh(raw[:, :, 544:576] / 1.15)
        hp_32 = 1.10 * torch.tanh(raw[:, :, 576:608] / 1.10)
        hp_32 = torch.cat([torch.zeros_like(hp_32[:, :, :1]), hp_32[:, :, 1:]], dim=-1)
        wp_24 = raw[:, :, 608:632]

        warp_lm = apply_monotonic_formant_warp(log_env, wp_24, self.B24) * voic_w
        ho_lm, ho_ph = apply_harmonic_index_filter(f0_hz, hg_32, hp_32, self.freqs)
        ap_ph = torch.matmul(ap_32, self.B32) * self.ap_taper * voic_w

        M_H = comb_mask * voic_w
        Z_H = M_H * Z_in
        Z_N = (1.0 - M_H) * Z_in
        lm_H = torch.matmul(lg_H, self.B128) + warp_lm + ho_lm
        lm_N = torch.matmul(lg_N, self.B64)
        H_ph = ap_ph + ho_ph * voic_w
        H_rot = torch.complex(torch.cos(H_ph), torch.sin(H_ph))
        Z_out = Z_H * min_phase_from_log_mag(lm_H) * H_rot + Z_N * min_phase_from_log_mag(lm_N)

        fr_rms = torch.sqrt(Z_in.abs().pow(2).mean(dim=-1, keepdim=True) + 1e-10)
        act_gate = (fr_rms / 0.005).clamp(0.0, 1.0)
        harm_gate = (act_gate * (0.15 + 0.85 * voic_w)) * self.hf_taper
        tap_gate = (act_gate * (0.35 + 0.65 * voic_w)) * self.hf_taper

        Z_out = Z_out + harm_gate * (
            torch.matmul(ev_b, self.B64) * Z_even + torch.matmul(od_b, self.B64) * Z_odd + torch.matmul(cb_b, self.B64) * Z_cub
        )
        Z_out = Z_out + tap_gate * (
            torch.matmul(t1_b, self.B64) * Z_prev_al + torch.matmul(t2_b, self.B64) * Z_prev2_al
        )

        ws = synth_waves(Z_out, win_t, lens)
        ws, res_reg = self.wave_refiner(ws, hc, c_spk, f0_hz, voic_w, lens, wn_ctx=wn_ctx, d_wn_film=d_wn_film)
        reg = (
            res_reg
            + 0.014 * (lg_H[:, :, 1:] - lg_H[:, :, :-1]).pow(2).mean()
            + 0.018 * (lg_N[:, :, 1:] - lg_N[:, :, :-1]).pow(2).mean()
            + 0.012 * sum((b[:, :, 1:] - b[:, :, :-1]).pow(2).mean() for b in (ev_b, od_b, cb_b, t1_b, t2_b))
            + 0.025 * ((ap_32[:, :, 1:] - ap_32[:, :, :-1]).pow(2).mean() + (hg_32[:, :, 1:] - hg_32[:, :, :-1]).pow(2).mean() + (hp_32[:, :, 1:] - hp_32[:, :, :-1]).pow(2).mean())
            + 0.035 * (wp_24[:, :, 1:] - wp_24[:, :, :-1]).pow(2).mean()
            + 0.012 * ((lg_H[:, 1:] - lg_H[:, :-1]).pow(2).mean() + (ap_32[:, 1:] - ap_32[:, :-1]).pow(2).mean())
            + 0.002 * lg_H.pow(2).mean() + 0.006 * lg_N.pow(2).mean() + 0.012 * wp_24.pow(2).mean()
            + 0.007 * sum(b.pow(2).mean() for b in (ev_b, od_b, cb_b, t1_b, t2_b, hg_32, hp_32))
        )
        return Z_out, ws, reg


class _PeriodDisc(nn.Module):
    def __init__(self, p: int):
        super().__init__()
        self.p = p
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(32, 64, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(64, 128, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(256, 256, (3, 1), (1, 1), padding=(1, 0))),
        ])
        self.post = weight_norm(nn.Conv2d(256, 1, (3, 1), (1, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        b, t = x.shape
        if t % self.p != 0:
            x = F.pad(x, (0, self.p - (t % self.p)), "reflect")
        x = x.view(b, 1, x.shape[1] // self.p, self.p)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
        return self.post(x).flatten(1)


class MultiPeriodDisc(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([_PeriodDisc(p) for p in periods])

    def forward(self, y_hat: torch.Tensor) -> list[torch.Tensor]:
        return [d(y_hat) for d in self.discs]


class _SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft; self.hop = hop; self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, 32, (3, 9), (1, 1), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 3), (1, 1), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(32, 1, (3, 3), (1, 1), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        s = torch.stft(x, self.n_fft, self.hop, self.win, window=self.window, return_complex=True).abs().unsqueeze(1)
        for c in self.convs:
            s = F.leaky_relu(c(s), 0.1)
        return self.post(s).flatten(1)


class MultiResSpecDisc(nn.Module):
    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList([_SpecDisc(512, 128, 512), _SpecDisc(1024, 256, 1024), _SpecDisc(2048, 512, 2048)])

    def forward(self, y_hat: torch.Tensor) -> list[torch.Tensor]:
        return [d(y_hat) for d in self.discs]


class SpkFiLMConvBlock(nn.Module):
    def __init__(self, d: int, spk_d: int, k: int = 5, drop: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.film = nn.Linear(spk_d, 2 * d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, c_spk: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.ln(x).transpose(1, 2)).transpose(1, 2)
        g, b = self.film(c_spk).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.drop(self.pw2(u * torch.sigmoid(v)))


class CHCF0003FrontEnd(nn.Module):
    def __init__(self, d: int = 192, spk_d: int = 128):
        super().__init__()
        self.d = d; self.spk_d = spk_d
        self.emb_ipa = nn.Embedding(48, 48)
        self.emb_st = nn.Embedding(4, 8)
        self.emb_tn = nn.Embedding(8, 8)
        self.emb_pr = nn.Embedding(6, 8)
        self.spk_net = nn.Sequential(
            nn.Linear(515, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(256, spk_d),
        )
        self.spk_scale = nn.Parameter(torch.tensor(4.0))
        self.spk_in = nn.Linear(spk_d, 48)
        self.inp = nn.Linear(48 + 8 + 8 + 8 + 12 + 48, d)
        self.blocks = nn.ModuleList([SpkFiLMConvBlock(d, spk_d, k=5, drop=0.08) for _ in range(3)])
        self.bigru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.08)
        self.out_ln = nn.LayerNorm(d)
        self.spk_gate = nn.Linear(spk_d, d)
        self.spk_shift = nn.Linear(spk_d, d)
        self.head_dur = nn.Linear(d, 1)
        self.head_f0 = nn.Linear(d, 3)
        self.head_br = nn.Linear(d, 1)
        self.head_src = nn.Linear(d, 3)
        self.head_fmt = nn.Linear(d, 2)

    def encode_spk(self, cond515: torch.Tensor) -> torch.Tensor:
        return self.spk_scale.clamp(1.0, 8.0) * F.normalize(self.spk_net(cond515), dim=-1)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor, c_spk: torch.Tensor) -> dict[str, torch.Tensor]:
        B, N, _ = cat.shape
        e = torch.cat([
            self.emb_ipa(cat[:, :, 0].clamp(0, 47)),
            self.emb_st(cat[:, :, 1].clamp(0, 3)),
            self.emb_tn(cat[:, :, 2].clamp(0, 7)),
            self.emb_pr(cat[:, :, 3].clamp(0, 5)),
            cont,
            F.silu(self.spk_in(c_spk)).unsqueeze(1).expand(B, N, 48),
        ], dim=-1)
        x = F.silu(self.inp(e))
        for blk in self.blocks:
            x = blk(x, c_spk)
        with torch.backends.cudnn.flags(enabled=False):
            g_out, _ = self.bigru(x)
        h = F.silu(self.out_ln(x + g_out))
        hc = F.silu(h * (1.0 + torch.tanh(self.spk_gate(c_spk)).unsqueeze(1)) + 0.5 * self.spk_shift(c_spk).unsqueeze(1))
        src_r = self.head_src(hc)
        return {
            "dur": 0.34 * torch.tanh(self.head_dur(hc).squeeze(-1) / 0.34),
            "f0": 4.2 * torch.tanh(self.head_f0(hc) / 4.2),
            "br": 0.30 * torch.tanh(self.head_br(hc).squeeze(-1) / 0.30),
            "src": torch.stack([
                0.095 * torch.tanh(src_r[:, :, 0] / 0.095),
                0.24 * torch.tanh(src_r[:, :, 1] / 0.24),
                0.026 * torch.sigmoid(src_r[:, :, 2] - 2.0),
            ], dim=-1),
            "fmt": 1.25 * torch.tanh(self.head_fmt(hc) / 1.25),
        }


def encode_plan_features_infer(pi: dict[str, Any], sex: str, f0_med: float) -> tuple[torch.Tensor, torch.Tensor, list[bool]]:
    segs = pi.get("segments", [])
    phrases = pi.get("phrases", [])
    f0_frames = np.asarray(pi.get("f0Frames", []), dtype=np.float32)
    N = len(segs)
    stress_a = np.zeros(N, dtype=np.int64)
    tone_a = np.ones(N, dtype=np.int64)
    word_end_a = np.zeros(N, dtype=np.float32)
    pitch_role_a = np.zeros(N, dtype=np.int64)
    pos_in_ph = np.zeros(N, dtype=np.float32)
    si = 0
    for ph in phrases:
        tn = TONE_MAP.get(str(ph.get("intonation", "Statement")), 1)
        ph_segs = ph.get("segments", [])
        n_ps = max(1, len(ph_segs))
        for k, ps in enumerate(ph_segs):
            if si >= N:
                break
            st = int(ps.get("stress") or 0)
            we = 1.0 if ps.get("wordEnd", False) else 0.0
            pr = int(ps.get("pitchRole") or 0)
            ipa_c = _strip_diac(str(ps.get("ipa", "")))
            is_diph = (si + 1 < N) and (len(ipa_c) >= 2 and ipa_c[:2] in ("aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ"))
            for step_i in ([si, si + 1] if is_diph else [si]):
                stress_a[step_i] = min(3, max(0, st))
                tone_a[step_i] = tn
                word_end_a[step_i] = we if (not is_diph or step_i == si + 1) else 0.0
                pitch_role_a[step_i] = min(4, max(0, pr))
                pos_in_ph[step_i] = float(k) / float(max(1, n_ps - 1))
            si += 2 if is_diph else 1
    ipa_ids = np.zeros(N, dtype=np.int64)
    is_vowel = np.zeros(N, dtype=np.float32)
    base_dur = np.zeros(N, dtype=np.float32)
    base_f0_st = np.zeros((N, 3), dtype=np.float32)
    t0_a = np.zeros(N, dtype=np.float32)
    t1_a = np.zeros(N, dtype=np.float32)
    for i, seg in enumerate(segs):
        t0, t1 = float(seg["t0"]), float(seg["t1"])
        t0_a[i] = t0; t1_a[i] = t1
        base_dur[i] = max(0.015, t1 - t0)
        ipa = _strip_diac(str(seg.get("ipa", "")))
        ipa_ids[i] = BASE_TO_ID.get(ipa, 0)
        is_vowel[i] = 1.0 if (ipa and ipa[0] in VOWEL_CHARS) else 0.0
        for ki, frac in enumerate((0.15, 0.50, 0.85)):
            tm = t0 + frac * (t1 - t0)
            fi = int(np.clip(round(tm * 100.0), 0, max(0, len(f0_frames) - 1)))
            fv = float(f0_frames[fi]) if len(f0_frames) > 0 else f0_med
            base_f0_st[i, ki] = 12.0 * math.log2(max(fv, 50.0) / max(f0_med, 50.0))
    pos_utt = np.linspace(0.0, 1.0, N, dtype=np.float32)
    sex_f = np.full(N, 1.0 if sex == "female" else -1.0, dtype=np.float32)
    cont = np.stack([
        is_vowel, word_end_a, pos_in_ph, pos_utt,
        np.log(np.maximum(base_dur, 0.015) / 0.08),
        base_f0_st[:, 0] / 4.0, base_f0_st[:, 1] / 4.0, base_f0_st[:, 2] / 4.0,
        sex_f,
        (t0_a / max(float(pi.get("end", 1.0)), 0.2)),
        ((t1_a - t0_a) / max(float(pi.get("end", 1.0)), 0.2)),
        np.clip((f0_med - 150.0) / 60.0, -1.5, 2.5) * np.ones(N, dtype=np.float32),
    ], axis=-1).astype(np.float32)
    cat = np.stack([ipa_ids, stress_a, tone_a, pitch_role_a], axis=-1).astype(np.int64)
    return torch.from_numpy(cat).unsqueeze(0), torch.from_numpy(cont).unsqueeze(0), [bool(v > 0.5) for v in is_vowel]


def chcf0003_to_post_override(preds: dict[str, torch.Tensor], pi: dict[str, Any], is_v_list: list[bool]) -> dict[str, Any]:
    segs = pi.get("segments", [])
    N = len(segs)
    if N == 0:
        return {}
    dur_p = preds["dur"][0].detach().cpu().numpy().astype(np.float64)
    br_p = preds["br"][0].detach().cpu().numpy().astype(np.float64)
    src_p = preds["src"][0].detach().cpu().numpy().astype(np.float64)
    fmt_p = preds["fmt"][0].detach().cpu().numpy().astype(np.float64)
    dur_p = dur_p - float(np.mean(dur_p))
    br_p = br_p - float(np.mean(br_p))
    seg_dur_muls = [round(float(np.clip(math.exp(0.65 * dur_p[i]), 0.74, 1.35)), 4) for i in range(N)]
    wt0s, wt1s = [], []
    cur_o, cur_n = 0.0, 0.0
    for i, seg in enumerate(segs):
        t0, t1 = max(float(seg["t0"]), cur_o), max(float(seg["t1"]), float(seg["t0"]))
        if t0 > cur_o:
            cur_n += (t0 - cur_o); cur_o = t0
        nt0 = cur_n
        cur_n += (t1 - cur_o) * seg_dur_muls[i]; cur_o = t1
        wt0s.append(nt0); wt1s.append(cur_n)
    ov: dict[str, Any] = {"segDurMuls": seg_dur_muls}
    breath_mul_spans, src_spans, seg_splines = [], [], []
    for i in range(N):
        wt0, wt1 = wt0s[i], wt1s[i]
        if wt1 <= wt0 + 0.012:
            continue
        if abs(br_p[i]) > 0.02:
            breath_mul_spans.append([round(wt0, 4), round(wt1, 4), round(float(np.clip(math.exp(0.65 * br_p[i]), 0.78, 1.28)), 4)])
        if is_v_list[i]:
            src_spans.append([
                round(wt0, 4), round(wt1, 4),
                round(float(np.clip(0.80 * src_p[i, 0], -0.11, 0.11)), 4),
                round(float(np.clip(0.80 * src_p[i, 1], -0.26, 0.26)), 4),
                round(float(np.clip(0.80 * src_p[i, 2], 0.0, 0.028)), 4),
            ])
            df1, df2 = float(fmt_p[i, 0]), float(fmt_p[i, 1])
            d_tbx = float(np.clip(0.70 * (0.11 * df2 - 0.03 * df1), -0.18, 0.18))
            d_tby = float(np.clip(0.70 * (-0.11 * df1 + 0.05 * df2), -0.18, 0.18))
            d_jaw = float(np.clip(0.70 * (0.11 * df1), -0.16, 0.16))
            if abs(d_tbx) + abs(d_tby) + abs(d_jaw) > 0.015:
                d_mid = [round(d_tbx, 4), round(d_tby, 4), round(d_jaw, 4), 0.0, 0.0, 0.0, 0.0, 0.0]
                d_ed = [round(0.45 * v, 4) for v in d_mid]
                seg_splines.append({"segIdx": i, "dOn": d_ed, "dMid": d_mid, "dOff": d_ed})
    if breath_mul_spans: ov["breathMulSpans"] = breath_mul_spans
    if src_spans: ov["srcSpans"] = src_spans
    if seg_splines: ov["segSplines"] = seg_splines
    return ov


class CHCVv7CloneRuntime:
    """Live Path A CHCV-SpkSmooth v9 (with v8/v7 fallback) + CHCF0004-GRPO inference & enrollment engine."""

    def __init__(
        self,
        sv_model: Any,
        ec2_model: Any,
        device: str = "cuda",
        chcv_path: Path = DEFAULT_CHCV_V7,
        chcf_path: Path = DEFAULT_CHCF0003,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sv_model = sv_model
        self.ec2_model = ec2_model
        self.chcv_path = Path(chcv_path)
        self.chcf_path = Path(chcf_path)
        self.ready = False
        self.is_v9 = False
        self.is_v8 = False
        self.version = "v7"
        self.mod: CHCVSpkSmoothV7 | CHCVSpkSmoothV8 | CHCVSpkSmoothV9 | None = None
        self.saved_base_sd: dict[str, torch.Tensor] | None = None
        self.mpd: MultiPeriodDisc | None = None
        self.mrd: MultiResSpecDisc | None = None
        self.fe_mod: CHCF0003FrontEnd | None = None
        self.speakers: dict[str, dict[str, Any]] = {}

        self.win_np = np.sin(math.pi * (np.arange(WIN, dtype=np.float64) + 0.5) / WIN).astype(np.float32)
        self.win_t = torch.from_numpy(self.win_np).to(self.device)
        freqs_np = np.fft.rfftfreq(N_FFT, 1.0 / SR)
        _, self.W_ana64 = build_basis_gen(NB_FEAT, 55.0, 7700.0, freqs_np)
        self.speaker_dir = SPEAKER_DIR
        self.speaker_dir.mkdir(parents=True, exist_ok=True)
        self._load_models()
        self._load_cached_speakers()

    def _load_models(self) -> None:
        if not self.chcv_path.exists():
            print(f"[CHCV] Checkpoint not found at {self.chcv_path}; Path A runtime disabled.", flush=True)
            return
        ck = torch.load(str(self.chcv_path), map_location=self.device, weights_only=False)
        B24 = build_smooth_freq_basis(24).to(self.device)
        B32 = build_smooth_freq_basis(32).to(self.device)
        B64 = build_smooth_freq_basis(64).to(self.device)
        B128 = build_smooth_freq_basis(128).to(self.device)
        self.is_v9 = (ck.get("arch") == "CHCVSpkSmoothV9") or ("ref_enc.latents" in ck["mod"])
        self.is_v8 = (not self.is_v9) and ("proto_scale" in ck["mod"])
        self.version = "v9" if self.is_v9 else ("v8" if self.is_v8 else "v7")
        if self.is_v9:
            self.speaker_dir = SPEAKER_DIR_V9
            self.speaker_dir.mkdir(parents=True, exist_ok=True)
            self.mod = CHCVSpkSmoothV9(
                B24, B32, B64, B128,
                d=int(ck.get("d", 256)),
                spk_d=int(ck.get("spk_d", 192)),
                h_dim=int(ck.get("h_dim", 416)),
                wn_c=int(ck.get("wn_c", 144)),
                wn_dils=tuple(ck.get("wn_dils", (1, 2, 4, 8, 16, 32, 64, 128) * 2)),
                wn_scale=float(ck.get("wn_scale", 0.92)),
                wn_unvoiced_scale=float(ck.get("wn_unvoiced_scale", 0.16)),
                m_protos=int(ck.get("m_protos", 32)),
                d_ref=int(ck.get("d_ref", 256)),
                wn_ctx_dim=int(ck.get("wn_ctx_dim", 192)),
            ).to(self.device)
        elif self.is_v8:
            self.speaker_dir = SPEAKER_DIR_V8
            self.speaker_dir.mkdir(parents=True, exist_ok=True)
            self.mod = CHCVSpkSmoothV8(
                B24, B32, B64, B128,
                d=int(ck.get("d", 256)),
                spk_d=int(ck.get("spk_d", 192)),
                h_dim=int(ck.get("h_dim", 416)),
                wn_c=int(ck.get("wn_c", 144)),
                wn_dils=tuple(ck.get("wn_dils", (1, 2, 4, 8, 16, 32, 64, 128) * 2)),
                wn_scale=float(ck.get("wn_scale", 0.92)),
                wn_unvoiced_scale=float(ck.get("wn_unvoiced_scale", 0.16)),
            ).to(self.device)
        else:
            self.mod = CHCVSpkSmoothV7(
                B24, B32, B64, B128,
                d=int(ck.get("d", 256)),
                spk_d=int(ck.get("spk_d", 192)),
                h_dim=int(ck.get("h_dim", 416)),
                wn_c=int(ck.get("wn_c", 96)),
                wn_scale=float(ck.get("wn_scale", 0.65)),
            ).to(self.device)
        self.mod.load_state_dict(ck["mod"])
        self.mod.eval()
        for p in self.mod.parameters():
            p.requires_grad_(False)
        self.saved_base_sd = {k: v.detach().clone() for k, v in self.mod.state_dict().items()}
        self._param_map: dict[str, torch.Tensor] = dict(self.mod.named_parameters())
        self._gpu_delta_cache: OrderedDict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = OrderedDict()
        if "mpd" in ck and "mrd" in ck:
            self.mpd = MultiPeriodDisc().to(self.device)
            self.mrd = MultiResSpecDisc().to(self.device)
            self.mpd.load_state_dict(ck["mpd"]); self.mpd.eval()
            self.mrd.load_state_dict(ck["mrd"]); self.mrd.eval()
            for m in (self.mpd, self.mrd):
                for p in m.parameters():
                    p.requires_grad_(False)
        if self.chcf_path.exists():
            ckf = torch.load(str(self.chcf_path), map_location=self.device, weights_only=False)
            self.fe_mod = CHCF0003FrontEnd(d=int(ckf.get("d", 192)), spk_d=int(ckf.get("spk_d", 128))).to(self.device)
            self.fe_mod.load_state_dict(ckf["mod"]); self.fe_mod.eval()
            for p in self.fe_mod.parameters():
                p.requires_grad_(False)
        self.ready = True
        print(
            f"[CHCV-{self.version}] Loaded Path A CHCV-{self.version} ({self.chcv_path.name}, "
            f"wn_c={self.mod.wn_c}, scale={self.mod.wn_scale}, CHCF0003={self.chcf_path.name if self.fe_mod is not None else None}) on {self.device}",
            flush=True,
        )

    def _load_cached_speakers(self) -> None:
        if not self.speaker_dir.exists():
            return
        for p in sorted(self.speaker_dir.glob("*.pt")):
            try:
                sp = torch.load(str(p), map_location="cpu", weights_only=False)
                vid = str(sp.get("voice_id", p.stem))
                self.speakers[vid] = sp
            except Exception:
                continue
        if self.speakers:
            print(f"[CHCV-{self.version}] Loaded {len(self.speakers)} cached speaker packs: {sorted(self.speakers.keys())}", flush=True)

    def _embed_waves(self, waves_16k: list[torch.Tensor], with_ec2: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        lens = [int(w.numel()) for w in waves_16k]
        bat = torch.zeros((len(waves_16k), max(lens)), device=self.device)
        for bi, w in enumerate(waves_16k):
            bat[bi, : lens[bi]] = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            sv = self.sv_model(bat, lengths=lens).float()
        if with_ec2:
            ecs = [F.normalize(self.ec2_model(bat[bi : bi + 1, : lens[bi]]).float(), dim=-1) for bi in range(len(waves_16k))]
            return sv, torch.cat(ecs, dim=0)
        return sv, None

    def _embed_waves_with_stats(self, waves_16k: list[torch.Tensor], with_ec2: bool = False, return_xraw: bool = False):
        lens = [int(w.numel()) for w in waves_16k]
        bat = torch.zeros((len(waves_16k), max(lens)), device=self.device)
        for bi, w in enumerate(waves_16k):
            bat[bi, : lens[bi]] = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            out = self.sv_model.forward_with_stats(bat, lengths=lens, return_xraw=return_xraw)
        ec_out = torch.cat([F.normalize(self.ec2_model(bat[bi : bi + 1, : lens[bi]]).float(), dim=-1) for bi in range(len(waves_16k))], dim=0) if with_ec2 else None
        if return_xraw:
            sv, pl, pr, xr, fl = out
            return sv.float(), pl.float(), pr.float(), ec_out, xr.float(), fl
        sv, pl, pr = out
        return sv.float(), pl.float(), pr.float(), ec_out

    def _render_batch_tensors(
        self,
        daemon: PersistentRenderDaemon,
        texts: list[str],
        sex: str,
        f0_hz: float,
        f0_gain: float,
        rate: float,
        enr_sv: torch.Tensor,
        enr_ec: torch.Tensor,
        enr_lt: torch.Tensor,
        syn_lt_override: torch.Tensor | None = None,
        use_chcf0003: bool = False,
        cond515_for_fe: torch.Tensor | None = None,
        phys_prof: dict[str, Any] | None = None,
    ):
        body = {"female": 1.0, "child": 0.0} if sex == "female" else {"female": 0.0, "child": 0.0}
        prof: dict[str, Any] = {"f0Hz": float(f0_hz), "f0Gain": float(f0_gain), "rate": float(rate)}
        if phys_prof:
            for k in PHYS_PROFILE_KEYS:
                if isinstance(phys_prof.get(k), (int, float)):
                    prof[k] = round(float(phys_prof[k]), 4)
        with tempfile.TemporaryDirectory(prefix="chcv8_rnd_") as td:
            td_p = Path(td)
            plans = [{"id": f"u{i}", "text": tx, "body": body, "f0_hz": float(f0_hz), "rate": float(rate)} for i, tx in enumerate(texts)]
            daemon.clear()
            daemon.plan(plans)
            pis = daemon._call({"cmd": "plan_info", "plans": plans})["items"]
            jobs = []
            if use_chcf0003 and self.fe_mod is not None and cond515_for_fe is not None:
                for i, pi in enumerate(pis):
                    cat, cont, is_v = encode_plan_features_infer(pi, sex, f0_hz)
                    with torch.no_grad():
                        c_fe = self.fe_mod.encode_spk(cond515_for_fe.to(self.device))
                        pr_out = self.fe_mod(cat.to(self.device), cont.to(self.device), c_fe)
                    ov = chcf0003_to_post_override(pr_out, pi, is_v)
                    jobs.append({"stem": f"u{i}", "plan_id": f"u{i}", "profile": prof, "post_override": ov})
            else:
                jobs = [{"stem": f"u{i}", "plan_id": f"u{i}", "profile": prof} for i in range(len(texts))]
            daemon._call({"cmd": "render", "out_dir": str(td_p), "jobs": jobs, "disable_cavity": False, "save_meta_json": True})
            xs, fts, lens, s_lts, f0_l = [], [], [], [], []
            for i in range(len(texts)):
                x, sr = load_mono(td_p / f"u{i}.wav")
                x16 = active_rms_normalize(x if sr == SR else resample_audio(x, sr, SR), SR).astype(np.float32)
                mp = td_p / f"u{i}.cavmeta.json"
                meta = json.loads(mp.read_text()) if mp.exists() else {}
                vc6 = meta.get("voiceCond", [1.0 if sex == "female" else -1.0, float(f0_hz), 1.0, 1.0, 0.76, 0.08])
                ft = extract_feat_159(x16, self.W_ana64, vc6, 0, meta.get("cavitySpans", []), self.win_np)
                xs.append(torch.from_numpy(x16))
                fts.append(torch.from_numpy(ft))
                lens.append(len(x16))
                s_lts.append(compute_ltas64(x16, self.W_ana64, self.win_np))
                mf0 = meta.get("f0Frames")
                pf0 = pis[i].get("f0Frames", []) if i < len(pis) else []
                f0_l.append(np.asarray(mf0 if mf0 else pf0, dtype=np.float32) if (mf0 or pf0) else None)
        B = len(xs)
        syn_lt = syn_lt_override if syn_lt_override is not None else torch.from_numpy(np.mean(s_lts, axis=0)).to(self.device)
        x_pad = torch.zeros((B, max(lens)), device=self.device)
        for bi, t in enumerate(xs):
            x_pad[bi, : lens[bi]] = t.to(self.device)
        bases = compute_bases(x_pad, self.win_t)
        T = bases[0].shape[1]
        feat_b = torch.zeros((B, 159, T), device=self.device)
        for bi, f in enumerate(fts):
            tm = min(T, f.shape[1])
            feat_b[bi, :, :tm] = f[:, :tm].to(self.device)
        ldiff = (enr_lt - syn_lt) * 5.0
        pvec = torch.tensor(
            [math.log2(max(f0_hz, 50.0) / 150.0), (f0_gain - 0.9) / 0.3, (rate - 1.0) / 0.15],
            dtype=torch.float32, device=self.device,
        )
        cond1 = torch.cat([enr_sv * 16.0, enr_ec * 14.0, ldiff, pvec], dim=0)
        spk_b = cond1.unsqueeze(0).expand(B, -1)
        f0_med_b = torch.full((B,), float(f0_hz), device=self.device, dtype=torch.float32)
        use_v8_plus = self.is_v8 or self.is_v9
        f0_prior_bt = build_f0_prior_bt(f0_l, T, self.device) if use_v8_plus else None
        with torch.no_grad():
            f0_hz_t, comb_mask = estimate_causal_f0_and_mask_batch(x_pad, f0_med_b, T, f0_prior_bt=f0_prior_bt, use_v8_mask=use_v8_plus)
            log_env = compute_smooth_cepstral_env(bases[0])
        return feat_b, bases, spk_b, f0_hz_t, comb_mask, log_env, lens, syn_lt, cond1

    def enroll_speaker(
        self,
        voice_id: str,
        wav_paths: list[Path],
        daemon: PersistentRenderDaemon,
        sex: str,
        f0_hz: float,
        f0_gain: float = 0.95,
        rate: float = 1.0,
        run_tz: bool = True,
        tz_steps: int = 55,
        anchor_texts: list[str] | None = None,
        phys_prof: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self.ready and self.mod is not None
        t0 = time.time()
        f0_g_use = float(np.clip(f0_gain, 0.50, 1.45))
        use_v8_plus = self.is_v8 or self.is_v9
        svs, pools, pres, ecs, lts, protos, ref_tups = [], [], [], [], [], [], []
        for p in wav_paths[:6]:
            x, sr = load_mono(p)
            x16 = active_rms_normalize(resample_audio(x, sr, SR), SR).astype(np.float32)
            t = torch.from_numpy(x16).to(self.device)
            with torch.no_grad():
                if use_v8_plus and hasattr(self.sv_model, "forward_with_stats"):
                    sv1, pl1, pr1, ec1, xr1, fl1 = self._embed_waves_with_stats([t], with_ec2=True, return_xraw=True)
                    pools.append(pl1.squeeze(0)); pres.append(pr1.squeeze(0))
                    xr_np = xr1[0, :, : int(fl1[0].item())].cpu().numpy()
                    if self.is_v9:
                        xr_a, sp_a = extract_ref_frames_np(x16, xr_np, self.W_ana64, self.win_np, max_frames=80)
                        ref_tups.append((torch.from_numpy(xr_a), torch.from_numpy(sp_a)))
                    else:
                        protos.append(extract_8_timbre_prototypes(x16, xr_np, self.W_ana64, self.win_np))
                else:
                    sv1, ec1 = self._embed_waves([t], with_ec2=True)
            svs.append(sv1.squeeze(0)); ecs.append(ec1.squeeze(0))
            lts.append(compute_ltas64(x16, self.W_ana64, self.win_np))
        enr_sv = F.normalize(torch.stack(svs).mean(0), dim=-1)
        enr_ec = F.normalize(torch.stack(ecs).mean(0), dim=-1)
        enr_lt = torch.from_numpy(np.mean(lts, axis=0)).to(self.device)
        enr_pool = torch.stack(pools).mean(0) if pools else None
        enr_pre = torch.stack(pres).mean(0) if pres else None
        enr_proto = torch.from_numpy(np.mean(protos, axis=0).astype(np.float32)).to(self.device) if protos else None
        enr_R32 = None
        enr_cp = None
        if self.is_v9:
            xr_b, sp_b_ref, mk_b = pack_ref_frames_batch([ref_tups], self.device, max_total_frames=256)
            with torch.no_grad():
                enr_R32, enr_cp, _ = self.mod.ref_enc(xr_b, sp_b_ref, mk_b, return_gmu=True)  # type: ignore[union-attr]

        txs = anchor_texts or ANCHOR_TEXTS
        # Compute cond515 first on phys_prof carrier so CHCF0004-GRPO can modulate the anchor clips cleanly!
        ft_0, bs_0, sp_0, f0_0, cb_0, ev_0, ls_0, syn_lt0, cond1_0 = self._render_batch_tensors(
            daemon, txs, sex, f0_hz, f0_g_use, rate, enr_sv, enr_ec, enr_lt,
            use_chcf0003=False, phys_prof=phys_prof,
        )
        use_fe = bool(use_v8_plus and self.fe_mod is not None)
        if use_fe:
            ft_e, bs_e, sp_e, f0_e, cb_e, ev_e, ls_e, syn_lt, cond1 = self._render_batch_tensors(
                daemon, txs, sex, f0_hz, f0_g_use, rate, enr_sv, enr_ec, enr_lt,
                use_chcf0003=True, cond515_for_fe=cond1_0.unsqueeze(0), phys_prof=phys_prof,
            )
        else:
            ft_e, bs_e, sp_e, f0_e, cb_e, ev_e, ls_e, syn_lt, cond1 = ft_0, bs_0, sp_0, f0_0, cb_0, ev_0, ls_0, syn_lt0, cond1_0

        pr_e = enr_proto.unsqueeze(0).expand(len(txs), -1, -1) if (self.is_v8 and enr_proto is not None) else None
        R32_e = enr_R32.expand(len(txs), -1, -1) if (self.is_v9 and enr_R32 is not None) else None
        cp_e = enr_cp.expand(len(txs), -1) if (self.is_v9 and enr_cp is not None) else None
        dz_out = None
        ltb_out = None
        dproto_out = None
        dR32_out = None
        dwn_out = None
        tz_sim = 0.0
        if run_tz and tz_steps > 0:
            dz = nn.Parameter(torch.zeros(1, self.mod.spk_d, device=self.device))
            ltb = nn.Parameter(torch.zeros(1, self.mod.out_dim, device=self.device))
            d_proto = nn.Parameter(torch.zeros(1, 8, self.mod.spk_d, device=self.device)) if self.is_v8 else None
            d_R32 = nn.Parameter(torch.zeros(1, self.mod.m_protos, self.mod.d_ref, device=self.device)) if self.is_v9 else None  # type: ignore[union-attr]
            d_wn = [nn.Parameter(torch.zeros(1, 2 * self.mod.wn_c, device=self.device)) for _ in range(self.mod.wave_refiner.n_layers)]
            extra_p = [d_R32] if d_R32 is not None else ([d_proto] if d_proto is not None else [])
            tz_ps = [dz, ltb] + extra_p + d_wn
            opt = torch.optim.AdamW(tz_ps, lr=0.026, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(s, tz_steps) / float(tz_steps))))
            rng = np.random.default_rng(202620)
            ema = None
            for st in range(1, tz_steps + 1):
                opt.zero_grad(set_to_none=True)
                if self.is_v9:
                    ce = self.mod.encode_spk(sp_e, delta_z=dz, c_perc=cp_e)  # type: ignore[call-arg]
                    R40_e = torch.cat([R32_e + d_R32, self.mod.global_tok(sp_e)], dim=1)  # type: ignore[operator,union-attr]
                    _, we, reg_e = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, R_32=R40_e, lti_bias=ltb, d_wn_film=d_wn)  # type: ignore[call-arg]
                elif self.is_v8:
                    ce = self.mod.encode_spk(sp_e, dz)
                    pe = self.mod.encode_proto(pr_e, d_proto)  # type: ignore[union-attr]
                    _, we, reg_e = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, proto_spk=pe, lti_bias=ltb, d_wn_film=d_wn)
                else:
                    ce = self.mod.encode_spk(sp_e, dz)
                    _, we, reg_e = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, lti_bias=ltb, d_wn_film=d_wn)
                if use_v8_plus and enr_pool is not None and enr_pre is not None:
                    sve, pl, pr, _ = self._embed_waves_with_stats(we, with_ec2=False)
                    l_sv = 4.2 * (1.0 - (sve @ enr_sv)).mean() + 1.1 * (1.0 - F.cosine_similarity(pl, enr_pool.unsqueeze(0), dim=-1)).mean() + 0.75 * (1.0 - F.cosine_similarity(pr, enr_pre.unsqueeze(0), dim=-1)).mean()
                else:
                    sve, _ = self._embed_waves(we, with_ec2=False)
                    l_sv = 3.4 * (1.0 - (sve @ enr_sv)).mean()
                l_real = torch.zeros((), device=self.device)
                if self.mpd is not None and self.mrd is not None:
                    L_c = min(min(int(w.numel()) for w in we), 16384)
                    fb = torch.zeros((len(we), L_c), device=self.device)
                    for bi, w in enumerate(we):
                        wn = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
                        off = int(rng.integers(0, max(1, wn.numel() - L_c + 1)))
                        fb[bi] = wn[off : off + L_c]
                    yf = self.mpd(fb) + self.mrd(fb)
                    l_real = 0.25 * sum(F.mse_loss(df, torch.ones_like(df)) for df in yf) / len(yf)
                l_anc = 0.013 * dz.pow(2).mean() + 0.011 * ltb.pow(2).mean() + 0.016 * sum(x.pow(2).mean() for x in d_wn) / len(d_wn)
                if d_proto is not None:
                    l_anc = l_anc + 0.014 * d_proto.pow(2).mean()
                if d_R32 is not None:
                    l_anc = l_anc + 0.014 * d_R32.pow(2).mean()
                (l_sv + l_real + 1.3 * reg_e + l_anc).backward()
                torch.nn.utils.clip_grad_norm_(tz_ps, 2.0)
                opt.step(); sched.step()
                if st > max(1, tz_steps - 20):
                    ema = [p.detach().clone() for p in tz_ps] if ema is None else [e.mul_(0.90).add_(p.detach(), alpha=0.10) for e, p in zip(ema, tz_ps)]
            with torch.no_grad():
                if ema is not None:
                    for p, e in zip(tz_ps, ema): p.copy_(e)
                if self.is_v9:
                    ce = self.mod.encode_spk(sp_e, delta_z=dz, c_perc=cp_e)  # type: ignore[call-arg]
                    R40_e = torch.cat([R32_e + d_R32, self.mod.global_tok(sp_e)], dim=1)  # type: ignore[operator,union-attr]
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, R_32=R40_e, lti_bias=ltb, d_wn_film=d_wn)  # type: ignore[call-arg]
                elif self.is_v8:
                    ce = self.mod.encode_spk(sp_e, dz)
                    pe = self.mod.encode_proto(pr_e, d_proto)  # type: ignore[union-attr]
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, proto_spk=pe, lti_bias=ltb, d_wn_film=d_wn)
                else:
                    ce = self.mod.encode_spk(sp_e, dz)
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, lti_bias=ltb, d_wn_film=d_wn)
                sve, _ = self._embed_waves(we, with_ec2=False)
                tz_sim = float((sve @ enr_sv).mean().item())
            dz_out = dz.detach().cpu()
            ltb_out = ltb.detach().cpu()
            dproto_out = d_proto.detach().cpu() if d_proto is not None else None
            dR32_out = d_R32.detach().cpu() if d_R32 is not None else None
            dwn_out = [x.detach().cpu() for x in d_wn]
        else:
            with torch.no_grad():
                if self.is_v9:
                    ce = self.mod.encode_spk(sp_e, c_perc=cp_e)  # type: ignore[call-arg]
                    R40_e = torch.cat([R32_e, self.mod.global_tok(sp_e)], dim=1)  # type: ignore[list-item,union-attr]
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, R_32=R40_e)  # type: ignore[call-arg]
                elif self.is_v8:
                    ce = self.mod.encode_spk(sp_e)
                    pe = self.mod.encode_proto(pr_e)  # type: ignore[union-attr]
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e, proto_spk=pe)
                else:
                    ce = self.mod.encode_spk(sp_e)
                    _, we, _ = self.mod.forward_waves(ft_e, bs_e, ce, self.win_t, ls_e, f0_e, cb_e, ev_e)
                sve, _ = self._embed_waves(we, with_ec2=False)
                tz_sim = float((sve @ enr_sv).mean().item())

        clean_phys = {k: round(float(phys_prof[k]), 4) for k in PHYS_PROFILE_KEYS if phys_prof and isinstance(phys_prof.get(k), (int, float))}
        pack = {
            "version": self.version,
            "voice_id": voice_id,
            "sex": sex,
            "f0_hz": float(f0_hz),
            "f0_gain": float(f0_g_use),
            "rate": float(rate),
            "phys_prof": clean_phys,
            "mode": "tz" if (run_tz and tz_steps > 0) else "zs",
            "sim_anchor": round(tz_sim, 4),
            "enr_sv": enr_sv.detach().cpu(),
            "enr_ec": enr_ec.detach().cpu(),
            "enr_lt": enr_lt.detach().cpu(),
            "enr_proto": enr_proto.detach().cpu() if enr_proto is not None else None,
            "enr_R32": enr_R32.detach().cpu() if enr_R32 is not None else None,
            "enr_cp": enr_cp.detach().cpu() if enr_cp is not None else None,
            "syn_lt": syn_lt.detach().cpu(),
            "cond515": cond1.detach().cpu(),
            "cond515_fe": cond1_0.detach().cpu(),
            "dz": dz_out,
            "ltb": ltb_out,
            "d_proto": dproto_out,
            "d_R32": dR32_out,
            "d_wn": dwn_out,
        }
        self.speakers[voice_id] = pack
        self._invalidate_gpu_cache(voice_id)
        torch.save(pack, str(self.speaker_dir / f"{voice_id}.pt"))
        print(f"[CHCV-{self.version}] Enrolled '{voice_id}' ({pack['mode']}, anchor SIM-o={tz_sim:.4f}, {time.time()-t0:.1f}s)", flush=True)
        return pack

    def _get_gpu_deltas(self, voice_id: str, sp: dict[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        cached = self._gpu_delta_cache.get(voice_id)
        if cached is not None:
            self._gpu_delta_cache.move_to_end(voice_id)
            return cached
        deltas: dict[str, torch.Tensor] | None = sp.get("param_deltas_f16")
        entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if deltas and self.saved_base_sd is not None:
            for k, dv in deltas.items():
                p = self._param_map.get(k)
                b = self.saved_base_sd.get(k)
                if p is not None and b is not None and p.shape == dv.shape:
                    entries.append((p, b, (b + dv.to(device=self.device, dtype=b.dtype)).detach()))
        self._gpu_delta_cache[voice_id] = entries
        while len(self._gpu_delta_cache) > 8:
            self._gpu_delta_cache.popitem(last=False)
        return entries

    def _invalidate_gpu_cache(self, voice_id: str) -> None:
        self._gpu_delta_cache.pop(voice_id, None)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        parts = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", text.strip()) if s.strip()]
        if not parts:
            return [text.strip()]
        # Merge very short fragments (<18 chars) with neighbor so prosody stays natural
        merged: list[str] = []
        for p in parts:
            if merged and len(p) < 18:
                merged[-1] = merged[-1] + " " + p
            else:
                merged.append(p)
        return merged[:8]

    def synthesize_text(
        self,
        text: str,
        voice_id: str,
        daemon: PersistentRenderDaemon,
        f0_hz: float | None = None,
        rate: float | None = None,
        use_chcf0003: bool = True,
        quality_mode: str = "auto",
    ) -> tuple[bytes, dict[str, Any]]:
        assert self.ready and self.mod is not None
        if voice_id not in self.speakers:
            raise KeyError(f"Unknown CHCV-{self.version} voice_id: {voice_id}")
        t0 = time.time()
        sp = self.speakers[voice_id]
        sex = str(sp["sex"])
        f0 = float(f0_hz) if (f0_hz is not None and f0_hz > 50.0) else float(sp["f0_hz"])
        f0_g = float(sp.get("f0_gain", 0.95))
        rt = float(rate) if (rate is not None and 0.5 <= rate <= 1.8) else float(sp.get("rate", 1.0))
        if f0 < 100.0 and rate is None:
            rt = min(rt, 1.08)
        phys_prof = sp.get("phys_prof") or None

        enr_sv = sp["enr_sv"].to(self.device)
        enr_ec = sp["enr_ec"].to(self.device)
        enr_lt = sp["enr_lt"].to(self.device)
        syn_lt = sp["syn_lt"].to(self.device)
        cond_fe_t = sp.get("cond515_fe", sp.get("cond515"))
        cond_fe = cond_fe_t.unsqueeze(0) if cond_fe_t is not None else None
        use_fe = bool(use_chcf0003 and self.fe_mod is not None and cond_fe is not None)

        sents = self._split_sentences(text)
        B = len(sents)
        ft, bs, sp_b, f0_t, cb_t, ev_t, ls, _, _ = self._render_batch_tensors(
            daemon, sents, sex, f0, f0_g, rt, enr_sv, enr_ec, enr_lt,
            syn_lt_override=syn_lt, use_chcf0003=use_fe, cond515_for_fe=cond_fe, phys_prof=phys_prof,
        )
        force_zs = (quality_mode == "zs")
        dz = None if force_zs else (sp["dz"].to(self.device) if sp.get("dz") is not None else None)
        ltb = None if force_zs else (sp["ltb"].to(self.device) if sp.get("ltb") is not None else None)
        d_proto = None if force_zs else (sp["d_proto"].to(self.device) if sp.get("d_proto") is not None else None)
        d_R32 = None if force_zs else (sp["d_R32"].to(self.device) if sp.get("d_R32") is not None else None)
        d_wn = None if force_zs else ([x.to(self.device) for x in sp["d_wn"]] if sp.get("d_wn") is not None else None)
        d_bfilm = None if force_zs else ([x.to(self.device) for x in sp["d_bfilm"]] if sp.get("d_bfilm") is not None else None)
        d_gate = None if force_zs else (sp["d_gate"].to(self.device) if sp.get("d_gate") is not None else None)
        d_shift = None if force_zs else (sp["d_shift"].to(self.device) if sp.get("d_shift") is not None else None)
        pr_t = sp["enr_proto"].to(self.device).unsqueeze(0).expand(B, -1, -1) if (self.is_v8 and sp.get("enr_proto") is not None) else None
        R32_t = sp["enr_R32"].to(self.device).expand(B, -1, -1) if (self.is_v9 and sp.get("enr_R32") is not None) else None
        cp_t = sp["enr_cp"].to(self.device).expand(B, -1) if (self.is_v9 and sp.get("enr_cp") is not None) else None

        delta_entries = [] if force_zs else self._get_gpu_deltas(voice_id, sp)
        try:
            with torch.inference_mode():
                for p, _b, tgt in delta_entries:
                    p.data.copy_(tgt)
                if self.is_v9:
                    c_spk = self.mod.encode_spk(sp_b, delta_z=dz, c_perc=cp_t)  # type: ignore[call-arg]
                    R_in = (R32_t + d_R32) if (R32_t is not None and d_R32 is not None) else R32_t
                    R40_t = torch.cat([R_in, self.mod.global_tok(sp_b)], dim=1) if R_in is not None else None  # type: ignore[union-attr]
                    _, ws, _ = self.mod.forward_waves(
                        ft, bs, c_spk, self.win_t, ls, f0_t, cb_t, ev_t,
                        R_32=R40_t, lti_bias=ltb, d_wn_film=d_wn,
                        d_bfilm=d_bfilm, d_gate=d_gate, d_shift=d_shift,
                    )  # type: ignore[call-arg]
                elif self.is_v8:
                    c_spk = self.mod.encode_spk(sp_b, dz)
                    p_spk = self.mod.encode_proto(pr_t, d_proto)  # type: ignore[union-attr]
                    _, ws, _ = self.mod.forward_waves(
                        ft, bs, c_spk, self.win_t, ls, f0_t, cb_t, ev_t,
                        proto_spk=p_spk, lti_bias=ltb, d_wn_film=d_wn,
                        d_bfilm=d_bfilm, d_gate=d_gate, d_shift=d_shift,
                    )
                else:
                    c_spk = self.mod.encode_spk(sp_b, dz)
                    _, ws, _ = self.mod.forward_waves(ft, bs, c_spk, self.win_t, ls, f0_t, cb_t, ev_t, lti_bias=ltb, d_wn_film=d_wn)
        finally:
            if delta_entries:
                with torch.no_grad():
                    for p, b, _tgt in delta_entries:
                        p.data.copy_(b)

        gap = np.zeros(int(0.14 * SR), dtype=np.float32)
        chunks = [w.detach().cpu().numpy().astype(np.float32) for w in ws]
        if len(chunks) == 1:
            arr = chunks[0]
        else:
            stitched: list[np.ndarray] = []
            for ci, c in enumerate(chunks):
                if ci > 0:
                    stitched.append(gap)
                stitched.append(c)
            arr = np.concatenate(stitched, axis=0)
        arr = arr * (0.080 / max(float(np.sqrt(np.mean(arr * arr))), 1e-6))
        pk = float(np.max(np.abs(arr)))
        if pk > 0.95:
            arr = arr * (0.95 / pk)
        buf = io.BytesIO()
        sf.write(buf, arr, SR, format="WAV", subtype="PCM_16")
        elapsed_ms = round((time.time() - t0) * 1000.0, 1)
        eff_mode = "zs" if force_zs else str(sp.get("mode", "zs"))
        return buf.getvalue(), {
            "voiceId": voice_id,
            "version": self.version,
            "mode": eff_mode,
            "sentences": B,
            "useChcf0003": use_fe,
            "sampleRate": SR,
            "durationSec": round(len(arr) / float(SR), 3),
            "elapsedMs": elapsed_ms,
        }


def preenroll_builtin_tsp6(force: bool = False, only_vids: set[str] | None = None) -> None:
    """One-time pre-enrollment of the 6 built-in GUI TSP presets strictly from enrollment clips 01..04!

    Uses the Dev-verified Plan B v8.1 `PhysProf CEM + CHCF0003-GRPO (a_f0=0.0) + f0Gain>=0.50 + H1a_LowAdv025`
    recipe (strictly zero blind-clip touch: ONLY 01..04 enrollment clips!).
    """
    import sys as _sys
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCTC
    from wavlm_large_sv import WavLMLargeECAPASV

    plan_b_src = REPO / "out/plan_b_colab/src/chimera_plan_b"
    if str(plan_b_src) not in _sys.path:
        _sys.path.insert(0, str(plan_b_src))
    from core import (
        active_dur_wav,
        build_disjoint_human_babble,
        eval_utmost_diff,
        load_tsp_transcripts,
        load_utmost_model,
    )
    import parselmouth

    tsp_root = Path("/root/datasets/tsp/48k")
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sv_l = WavLMLargeECAPASV.from_pretrained(dev, local_files_only=True)
    ec2 = torch.jit.load(hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True), map_location=dev).eval()
    rt = CHCVv7CloneRuntime(sv_l, ec2, device=str(dev))
    assert rt.ready and rt.mod is not None and rt.saved_base_sd is not None, "CHCV checkpoint missing"

    utmos = load_utmost_model(REPO / "out/plan_b_colab/bundle", dev)
    w2v = AutoModelForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft", local_files_only=True).to(device=dev, dtype=torch.bfloat16).eval()
    for m_f in (utmos, w2v):
        for p in m_f.parameters():
            p.requires_grad_(False)
    u_net, u_lids = utmos.network, utmos.listener_ids
    transcripts = load_tsp_transcripts(REPO / "tools/phone-compare/alignment.tsv.gz")
    bab_t = torch.from_numpy(build_disjoint_human_babble(tsp_root, SR, 24)).to(dev)
    snr_scale = 10.0 ** (-5.0 / 20.0)
    stft_win512 = torch.hann_window(512, device=dev)

    # Reuse CEM PhysProfs if already computed on 01..04 during TSP36 eval (strictly 01..04!)
    tsp_sum: dict[str, Any] = {}
    for cand_p in (
        REPO / "out/plan_b_v9_zs/tsp36_final_v9_chcf0004/summary.json",
        REPO / "out/plan_b_v9_zs/tsp36_final_v9/summary.json",
        REPO / "out/plan_b_colab/tsp36_final_v81_arm5_ep48/summary.json",
    ):
        if cand_p.exists():
            tsp_sum = json.loads(cand_p.read_text())
            break

    def w2v_l(ws: list[torch.Tensor]) -> list[torch.Tensor]:
        ls = [int(w.numel()) for w in ws]
        bat = torch.zeros((len(ws), max(ls)), device=dev, dtype=torch.bfloat16)
        am = torch.zeros((len(ws), max(ls)), device=dev, dtype=torch.long)
        for bi, w in enumerate(ws):
            bat[bi, : ls[bi]] = ((w - w.mean()) / torch.sqrt(w.var(unbiased=False) + 1e-7)).to(torch.bfloat16)
            am[bi, : ls[bi]] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = w2v(bat, attention_mask=am).logits.float()
        return [o[bi, : int(w2v._get_feat_extract_output_lengths(li)), :] for bi, li in enumerate(ls)]

    def cflux(w_cur: list[torch.Tensor], ref_f: list[torch.Tensor]) -> torch.Tensor:
        tot = torch.zeros((), device=dev)
        for w, rf in zip(w_cur, ref_f):
            wn = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
            S = torch.stft(wn, 512, 128, 512, window=stft_win512, return_complex=True).abs()
            me = torch.log(S[38:154].pow(2).mean(dim=0) + 1e-7)
            fl = F.relu(me[1:] - me[:-1]); tm = min(fl.numel(), rf.numel())
            tot = tot + F.relu(rf[:tm] - fl[:tm]).pow(2).mean() * 3.0 + 0.35 * F.l1_loss(fl[:tm], rf[:tm])
        return tot / max(1, len(w_cur))

    presets = [
        ("fi", "FI", "FI49", "female"),
        ("fa", "FA", "FA01", "female"),
        ("fc", "FC", "FC13", "female"),
        ("mf", "MF", "MF31", "male"),
        ("mh", "MH", "MH43", "male"),
        ("ml", "ML", "ML67", "male"),
    ]
    chimera_bin = REPO / "target/release/chimera"
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=4, fs=48000, conformer_path=DEFAULT_CONFORMER)
    try:
        for vid, spk, pref, sex in presets:
            if only_vids is not None and vid not in only_vids:
                continue
            if not force and vid in rt.speakers and rt.speakers[vid].get("mode") == "h1a":
                print(f"[CHCV-{rt.version}] Preset '{vid}' already cached (mode=h1a)", flush=True)
                continue
            enr_stems = [f"{pref}_{i:02d}" for i in range(1, 5)]
            enr_wavs = [tsp_root / spk / f"{st}.wav" for st in enr_stems]
            if not all(p.exists() for p in enr_wavs):
                print(f"[CHCV-{rt.version}] Skipping '{vid}': TSP enrollment wavs missing", flush=True)
                continue
            t0 = time.time()
            # Measure prosody strictly on 01..04 (f0Gain floor 0.50)
            ps_info = tsp_sum.get("per_speaker", {}).get(spk, {})
            if ps_info.get("pros") and ps_info.get("phys_prof"):
                pros = ps_info["pros"]
                phys_prof = ps_info["phys_prof"]
            else:
                fmin, fmax = (95.0, 440.0) if sex == "female" else (55.0, 270.0)
                f0s, iqrs, hum_acts = [], [], []
                for p in enr_wavs:
                    hum_acts.append(active_dur_wav(p))
                    f0 = parselmouth.Sound(str(p)).to_pitch_ac(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax).selected_array["frequency"]
                    v = f0[f0 > 0]
                    if len(v) >= 6:
                        f0s.append(v); st_v = 12.0 * np.log2(v / np.median(v))
                        iqrs.append(float(np.percentile(st_v, 75) - np.percentile(st_v, 25)))
                pros = {
                    "f0Hz": round(float(np.median(np.concatenate(f0s))), 2),
                    "f0Gain": round(float(np.clip(float(np.mean(iqrs)) / 3.8, 0.50, 1.45)), 3),
                    "rate": 1.0,
                }
                phys_prof = {}

            f0_hz, f0_g, rate = float(pros["f0Hz"]), float(pros["f0Gain"]), float(pros["rate"])
            if f0_hz < 100.0:
                rate = min(rate, 1.08)
            svs, pools, pres, ecs, lts, protos, ref_tups = [], [], [], [], [], [], []
            for p in enr_wavs:
                x, sr = load_mono(p)
                x16 = active_rms_normalize(resample_audio(x, sr, SR), SR).astype(np.float32)
                t = torch.from_numpy(x16).to(dev)
                with torch.no_grad():
                    sv1, pl1, pr1, ec1, xr1, fl1 = rt._embed_waves_with_stats([t], with_ec2=True, return_xraw=True)
                svs.append(sv1.squeeze(0)); pools.append(pl1.squeeze(0)); pres.append(pr1.squeeze(0))
                ecs.append(ec1.squeeze(0)); lts.append(compute_ltas64(x16, rt.W_ana64, rt.win_np))
                xr_np = xr1[0, :, : int(fl1[0].item())].cpu().numpy()
                if rt.is_v9:
                    xr_a, sp_a = extract_ref_frames_np(x16, xr_np, rt.W_ana64, rt.win_np, max_frames=80)
                    ref_tups.append((torch.from_numpy(xr_a), torch.from_numpy(sp_a)))
                else:
                    protos.append(extract_8_timbre_prototypes(x16, xr_np, rt.W_ana64, rt.win_np))
            enr_sv = F.normalize(torch.stack(svs).mean(0), dim=-1)
            enr_pool = torch.stack(pools).mean(0)
            enr_pre = torch.stack(pres).mean(0)
            enr_ec = F.normalize(torch.stack(ecs).mean(0), dim=-1)
            enr_lt = torch.from_numpy(np.mean(lts, axis=0)).to(dev)
            enr_proto = torch.from_numpy(np.mean(protos, axis=0).astype(np.float32)).to(dev) if protos else None
            enr_R32 = None
            enr_cp = None
            if rt.is_v9:
                xr_b, sp_b_ref, mk_b = pack_ref_frames_batch([ref_tups], dev, max_total_frames=256)
                with torch.no_grad():
                    enr_R32, enr_cp, _ = rt.mod.ref_enc(xr_b, sp_b_ref, mk_b, return_gmu=True)  # type: ignore[union-attr]

            enr_txs = [transcripts[st] for st in enr_stems]
            _, _, _, _, _, _, _, _, cond1_0 = rt._render_batch_tensors(daemon, enr_txs, sex, f0_hz, f0_g, rate, enr_sv, enr_ec, enr_lt, use_chcf0003=False, phys_prof=phys_prof)
            ft_e, bs_e, sp_e, f0_e, cb_e, ev_e, ls_e, syn_lt, cond1 = rt._render_batch_tensors(daemon, enr_txs, sex, f0_hz, f0_g, rate, enr_sv, enr_ec, enr_lt, use_chcf0003=True, cond515_for_fe=cond1_0.unsqueeze(0), phys_prof=phys_prof)
            pr_e = enr_proto.unsqueeze(0).expand(4, -1, -1) if enr_proto is not None else None
            R32_e = enr_R32.expand(4, -1, -1) if enr_R32 is not None else None
            cp_e = enr_cp.expand(4, -1) if enr_cp is not None else None

            # Reconstruct carrier raw wavs from bs_e for clean/bab5 KL + consonant flux reference
            raw_e = synth_waves(bs_e[0], rt.win_t, ls_e)
            with torch.no_grad():
                p_ref_e = [F.softmax(lg, dim=-1) for lg in w2v_l(raw_e)]
                bab_raw = []
                for bi, w in enumerate(raw_e):
                    rms_a = torch.sqrt(w.pow(2).mean().clamp_min(1e-8))
                    off = (bi * 9137) % max(1, bab_t.numel() - w.numel())
                    nb = bab_t[off : off + w.numel()]
                    bab_raw.append(w + nb * (rms_a * snr_scale / torch.sqrt(nb.pow(2).mean().clamp_min(1e-8))))
                kl_bab0_e = [float(F.kl_div(F.log_softmax(lg[: min(lg.shape[0], pr.shape[0])], dim=-1), pr[: min(lg.shape[0], pr.shape[0])], reduction="batchmean").item()) for lg, pr in zip(w2v_l(bab_raw), p_ref_e)]
                ref_flux_e = []
                for w in raw_e:
                    wn = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
                    S = torch.stft(wn, 512, 128, 512, window=stft_win512, return_complex=True).abs()
                    me = torch.log(S[38:154].pow(2).mean(dim=0) + 1e-7)
                    ref_flux_e.append(F.relu(me[1:] - me[:-1]).detach())

            def kl_all4(w_list: list[torch.Tensor], st_i: int, kl_th: float, bab_m: float, bab_w: float, kl_w: float = 52.0) -> tuple[torch.Tensor, float]:
                ws_all = list(w_list)
                pair = (0, 1) if ((st_i // 2) % 2 == 0) else (2, 3)
                for bi in pair:
                    w = w_list[bi]; rms_a = torch.sqrt(w.pow(2).mean().clamp_min(1e-8))
                    off = (bi * 9137 + st_i * 313) % max(1, bab_t.numel() - w.numel())
                    nb = bab_t[off : off + w.numel()]
                    ws_all.append(w + nb * (rms_a * snr_scale / torch.sqrt(nb.pow(2).mean().clamp_min(1e-8))))
                lgs = w2v_l(ws_all)
                kc = sum(F.kl_div(F.log_softmax(lgs[i][: min(lgs[i].shape[0], p_ref_e[i].shape[0])], dim=-1), p_ref_e[i][: min(lgs[i].shape[0], p_ref_e[i].shape[0])], reduction="batchmean") for i in range(4)) / 4.0
                bp = torch.zeros((), device=dev)
                for j, bi in enumerate(pair):
                    lg, pr = lgs[4 + j], p_ref_e[bi]; tm = min(lg.shape[0], pr.shape[0])
                    kb = F.kl_div(F.log_softmax(lg[:tm], dim=-1), pr[:tm], reduction="batchmean")
                    bp = bp + (F.relu(kb - (kl_bab0_e[bi] + bab_m)).pow(2) * bab_w + 0.18 * F.relu(kb - kl_bab0_e[bi])) / 2.0
                return F.relu(kc - kl_th).pow(2) * kl_w + 0.22 * kc + bp, float(kc.detach().item())

            def disc_adv(w_list: list[torch.Tensor], rng_d: np.random.Generator) -> torch.Tensor:
                if rt.mpd is None or rt.mrd is None:
                    return torch.zeros((), device=dev)
                L_c = min(min(int(w.numel()) for w in w_list), 16384)
                fb = torch.zeros((len(w_list), L_c), device=dev)
                for bi, w in enumerate(w_list):
                    wn = w * (0.0708 / torch.sqrt(w.pow(2).mean().clamp_min(1e-9)))
                    off = int(rng_d.integers(0, max(1, wn.numel() - L_c + 1)))
                    fb[bi] = wn[off : off + L_c]
                yf = rt.mpd(fb) + rt.mrd(fb)
                return sum(F.mse_loss(df, torch.ones_like(df)) for df in yf) / len(yf)

            # Reset base weights
            rt.mod.load_state_dict(rt.saved_base_sd); rt.mod.eval()
            for p in rt.mod.parameters(): p.requires_grad_(False)

            # Stage 1: TZ (85 steps)
            rng_tz = np.random.default_rng(202620)
            dz = nn.Parameter(torch.zeros(1, rt.mod.spk_d, device=dev))
            ltb = nn.Parameter(torch.zeros(1, rt.mod.out_dim, device=dev))
            d_proto = nn.Parameter(torch.zeros(1, 8, rt.mod.spk_d, device=dev)) if rt.is_v8 else None
            d_R32 = nn.Parameter(torch.zeros(1, rt.mod.m_protos, rt.mod.d_ref, device=dev)) if rt.is_v9 else None  # type: ignore[union-attr]
            d_wn = [nn.Parameter(torch.zeros(1, 2 * rt.mod.wn_c, device=dev)) for _ in range(rt.mod.wave_refiner.n_layers)]
            tz_ps = [dz, ltb] + ([d_R32] if d_R32 is not None else [d_proto]) + d_wn  # type: ignore[list-item]
            opt_tz = torch.optim.AdamW(tz_ps, lr=0.026, weight_decay=1e-4)
            sched_tz = torch.optim.lr_scheduler.LambdaLR(opt_tz, lr_lambda=lambda s: 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(s, 85) / 85.0)))

            def _fwd_mod(d_bf_arg=None, d_g_arg=None, d_s_arg=None):
                if rt.is_v9:
                    ce_i = rt.mod.encode_spk(sp_e, delta_z=dz, c_perc=cp_e)  # type: ignore[call-arg,union-attr]
                    R40_i = torch.cat([R32_e + d_R32, rt.mod.global_tok(sp_e)], dim=1)  # type: ignore[operator,union-attr]
                    return rt.mod.forward_waves(ft_e, bs_e, ce_i, rt.win_t, ls_e, f0_e, cb_e, ev_e, R_32=R40_i, lti_bias=ltb, d_wn_film=d_wn, d_bfilm=d_bf_arg, d_gate=d_g_arg, d_shift=d_s_arg)  # type: ignore[call-arg,union-attr]
                return rt.mod.forward_waves(ft_e, bs_e, rt.mod.encode_spk(sp_e, dz), rt.win_t, ls_e, f0_e, cb_e, ev_e, proto_spk=rt.mod.encode_proto(pr_e, d_proto), lti_bias=ltb, d_wn_film=d_wn, d_bfilm=d_bf_arg, d_gate=d_g_arg, d_shift=d_s_arg)  # type: ignore[union-attr]

            ema_tz = None
            for st in range(1, 86):
                opt_tz.zero_grad(set_to_none=True)
                _, we, re = _fwd_mod()
                sve, pl, pr, _ = rt._embed_waves_with_stats(we, with_ec2=False)
                reg_aux = d_R32.pow(2).mean() if d_R32 is not None else d_proto.pow(2).mean()  # type: ignore[union-attr]
                loss = (
                    4.5 * (1.0 - (sve @ enr_sv)).mean() + 1.2 * (1.0 - F.cosine_similarity(pl, enr_pool.unsqueeze(0), dim=-1)).mean()
                    + 0.8 * (1.0 - F.cosine_similarity(pr, enr_pre.unsqueeze(0), dim=-1)).mean()
                    + 0.25 * disc_adv(we, rng_tz) + 0.28 * cflux(we, ref_flux_e) + 1.1 * re
                    + 0.011 * dz.pow(2).mean() + 0.010 * ltb.pow(2).mean() + 0.013 * reg_aux
                    + 0.015 * sum(x.pow(2).mean() for x in d_wn) / len(d_wn)
                )
                if st % 2 == 0 or st == 85:
                    qe, ue = eval_utmost_diff(u_net, u_lids, we, n_lids=32)
                    l_kl1, _ = kl_all4(we, st, 0.044, 0.008, 50.0, kl_w=52.0)
                    loss = loss + F.relu(3.92 - qe).pow(2).mean() * 48.0 + F.relu(4.20 - ue).pow(2).mean() * 56.0 + l_kl1
                loss.backward(); torch.nn.utils.clip_grad_norm_(tz_ps, 2.0); opt_tz.step(); sched_tz.step()
                if st > 55:
                    ema_tz = [p.detach().clone() for p in tz_ps] if ema_tz is None else [e.mul_(0.9).add_(p.detach(), alpha=0.1) for e, p in zip(ema_tz, tz_ps)]
            with torch.no_grad():
                for p, e in zip(tz_ps, ema_tz): p.copy_(e)
                _, we_tz0, _ = _fwd_mod()
                q0_t, u0_t = eval_utmost_diff(u_net, u_lids, we_tz0, n_lids=32)
                q0_base = float(q0_t.mean().item())
                u0_base = float(u0_t.mean().item())

            # Stage 2: H1a_LowAdv025 (95 steps, Joint CavHead + WaveNet + 3-of-4 LOO + EMA)
            rng_mf = np.random.default_rng(202630)
            d_bf = [nn.Parameter(torch.zeros(1, 2 * rt.mod.d, device=dev)) for _ in rt.mod.blocks]
            d_g = nn.Parameter(torch.zeros(1, rt.mod.h_dim, device=dev))
            d_s = nn.Parameter(torch.zeros(1, rt.mod.h_dim, device=dev))
            wn_ps, wn_anc, cav_ps, cav_anc = [], [], [], []
            for p in rt.mod.wave_refiner.parameters():
                p.requires_grad_(True); wn_ps.append(p); wn_anc.append((p, p.detach().clone()))
            cav_mods = (
                (rt.mod.head_smooth, rt.mod.phon_proj, rt.mod.mid_xattn, rt.mod.hc_xattn, rt.mod.wn_xattn, rt.mod.wn_ctx_ln, rt.mod.spk_lti)
                if rt.is_v9
                else (rt.mod.head_smooth, rt.mod.phon_proj, rt.mod.proto_q, rt.mod.proto_k, rt.mod.proto_v, rt.mod.spk_lti)  # type: ignore[union-attr]
            )
            for mc in cav_mods:
                for p in mc.parameters():
                    p.requires_grad_(True); cav_ps.append(p); cav_anc.append((p, p.detach().clone()))
            opt_mf = torch.optim.AdamW([
                {"params": tz_ps, "lr": 0.010},
                {"params": d_bf + [d_g, d_s], "lr": 0.018},
                {"params": wn_ps, "lr": 8.5e-4},
                {"params": cav_ps, "lr": 2.2e-4},
            ], weight_decay=1e-4)
            sched_mf = torch.optim.lr_scheduler.LambdaLR(opt_mf, lr_lambda=lambda s: 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(s, 95) / 95.0)))
            all_mf = tz_ps + d_bf + [d_g, d_s] + wn_ps + cav_ps
            ema_mf = None
            sv_scale = 1.0
            guard_boost = 1.0
            brake_hits = 0
            for st in range(1, 96):
                opt_mf.zero_grad(set_to_none=True)
                _, we, re = _fwd_mod(d_bf, d_g, d_s)
                h = (st % 4) if st <= 77 else -1
                we_sv = []
                for bi, w in enumerate(we):
                    if bi == h: continue
                    if st < 81 and rng_mf.random() < 0.55:
                        lc = max(16000, int(w.numel() * float(rng_mf.uniform(0.84, 0.98))))
                        s0 = int(rng_mf.integers(0, max(1, w.numel() - lc + 1)))
                        we_sv.append(w[s0 : s0 + lc])
                    else:
                        we_sv.append(w)
                sve, pl, pr, _ = rt._embed_waves_with_stats(we_sv, with_ec2=False)
                l_id = (
                    4.4 * (1.0 - (sve @ enr_sv)).mean()
                    + 1.15 * (1.0 - F.cosine_similarity(pl, enr_pool.unsqueeze(0), dim=-1)).mean()
                    + 0.80 * (1.0 - F.cosine_similarity(pr, enr_pre.unsqueeze(0), dim=-1)).mean()
                )
                reg_aux2 = d_R32.pow(2).mean() if d_R32 is not None else d_proto.pow(2).mean()  # type: ignore[union-attr]
                loss = (
                    sv_scale * l_id
                    + 0.25 * disc_adv(we, rng_mf) + 0.48 * cflux(we, ref_flux_e) + 1.9 * re
                    + 0.011 * dz.pow(2).mean() + 0.010 * ltb.pow(2).mean() + 0.013 * reg_aux2
                    + 0.015 * sum(x.pow(2).mean() for x in d_wn) / len(d_wn)
                    + 0.022 * (sum(b.pow(2).mean() for b in d_bf) / len(d_bf) + d_g.pow(2).mean() + d_s.pow(2).mean())
                    + 15.0 * sum((p - p0).pow(2).mean() for p, p0 in wn_anc) / len(wn_anc)
                    + 90.0 * sum((p - p0).pow(2).mean() for p, p0 in cav_anc) / len(cav_anc)
                )
                if st % 2 == 0 or st == 95:
                    qe, ue = eval_utmost_diff(u_net, u_lids, we, n_lids=32)
                    l_kl2, kc_val = kl_all4(we, st, 0.040, 0.006, 65.0, kl_w=56.0)
                    q_cur = float(qe.detach().mean().item())
                    u_cur = float(ue.detach().mean().item())
                    q_drop = max(0.0, (q0_base - q_cur) - 0.12)
                    u_drop = max(0.0, (u0_base - u_cur) - 0.14)
                    kc_exc = max(0.0, kc_val - 0.085)
                    danger = (q_drop / 0.12) + (u_drop / 0.14) + (kc_exc / 0.025)
                    if danger > 0.0:
                        brake_hits += 1
                    sv_scale = max(0.45, 1.0 - 0.45 * min(1.0, danger))
                    guard_boost = 1.0 + 0.40 * min(1.0, danger)
                    loss = loss + guard_boost * (
                        F.relu(3.98 - qe).pow(2).mean() * 78.0
                        + F.relu(4.28 - ue).pow(2).mean() * 94.0
                        + l_kl2
                    )
                loss.backward(); torch.nn.utils.clip_grad_norm_(all_mf, 1.8); opt_mf.step(); sched_mf.step()
                if st > 63:
                    ema_mf = [p.detach().clone() for p in all_mf] if ema_mf is None else [e.mul_(0.9).add_(p.detach(), alpha=0.1) for e, p in zip(ema_mf, all_mf)]
            with torch.no_grad():
                for p, e in zip(all_mf, ema_mf): p.copy_(e)
                _, we_f, _ = _fwd_mod(d_bf, d_g, d_s)
                sv_f, _ = rt._embed_waves(we_f, with_ec2=False)
                enr_sim = float((sv_f @ enr_sv).mean().item())
                sd_cur = rt.mod.state_dict()
                delta_pfx = (
                    ("wave_refiner.", "head_smooth.", "phon_proj.", "mid_xattn.", "hc_xattn.", "wn_xattn.", "wn_ctx_ln.", "spk_lti.")
                    if rt.is_v9
                    else ("wave_refiner.", "head_smooth.", "phon_proj.", "proto_q.", "proto_k.", "proto_v.", "spk_lti.")
                )
                deltas_f16 = {}
                for k, v in sd_cur.items():
                    if k in rt.saved_base_sd and k.startswith(delta_pfx):
                        diff = (v - rt.saved_base_sd[k]).detach()
                        if diff.abs().max().item() > 1e-7:
                            deltas_f16[k] = diff.to(torch.float16).cpu()
            # Restore clean base weights
            rt.mod.load_state_dict(rt.saved_base_sd); rt.mod.eval()
            for p in rt.mod.parameters(): p.requires_grad_(False)

            clean_phys = {k: round(float(phys_prof[k]), 4) for k in PHYS_PROFILE_KEYS if isinstance(phys_prof.get(k), (int, float))}
            pack = {
                "version": rt.version,
                "voice_id": vid,
                "sex": sex,
                "f0_hz": f0_hz,
                "f0_gain": f0_g,
                "rate": rate,
                "phys_prof": clean_phys,
                "mode": "h1a",
                "sim_anchor": round(enr_sim, 4),
                "enr_sv": enr_sv.detach().cpu(),
                "enr_ec": enr_ec.detach().cpu(),
                "enr_lt": enr_lt.detach().cpu(),
                "enr_proto": enr_proto.detach().cpu() if enr_proto is not None else None,
                "enr_R32": enr_R32.detach().cpu() if enr_R32 is not None else None,
                "enr_cp": enr_cp.detach().cpu() if enr_cp is not None else None,
                "syn_lt": syn_lt.detach().cpu(),
                "cond515": cond1.detach().cpu(),
                "cond515_fe": cond1_0.detach().cpu(),
                "dz": dz.detach().cpu(),
                "ltb": ltb.detach().cpu(),
                "d_proto": d_proto.detach().cpu() if d_proto is not None else None,
                "d_R32": d_R32.detach().cpu() if d_R32 is not None else None,
                "d_wn": [x.detach().cpu() for x in d_wn],
                "d_bfilm": [x.detach().cpu() for x in d_bf],
                "d_gate": d_g.detach().cpu(),
                "d_shift": d_s.detach().cpu(),
                "param_deltas_f16": deltas_f16,
            }
            rt.speakers[vid] = pack
            out_p = rt.speaker_dir / f"{vid}.pt"
            torch.save(pack, str(out_p))
            print(
                f"[CHCV-{rt.version}] Pre-enrolled '{vid}' (mode=h1a, enr SIM-o={enr_sim:.4f}, "
                f"q0={q0_base:.3f} u0={u0_base:.3f} brakeHits={brake_hits}, {out_p.stat().st_size/1e6:.2f} MB, {time.time()-t0:.1f}s)",
                flush=True,
            )
    finally:
        daemon.close()


if __name__ == "__main__":
    only_arg = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only_arg = {x.strip().lower() for x in a.split("=", 1)[1].split(",") if x.strip()}
    preenroll_builtin_tsp6(force=("--force" in sys.argv), only_vids=only_arg)
