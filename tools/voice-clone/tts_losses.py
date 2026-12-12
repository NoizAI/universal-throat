"""GPU-accelerated Modern TTS Loss & Acoustic Residual Evaluator for CHIMERA voice cloning.

Computes:
1. Speaker Identity Loss via `microsoft/wavlm-base-plus-sv` (both raw & channel-matched
   80-7800 Hz + -45 dBFS pink floor so optimization targets vocal timbre, not mic noise).
2. Shallow & Mid-Layer Neural Acoustic Loss via `microsoft/wavlm-base-plus` (L1-3 & L5-7 DTW).
3. Modern TTS Spectral Losses at 24 kHz:
   - 80-bin Log-Mel Spectrogram L1 (dB): both DTW-aligned and direct frame-aligned (Copy-Synth),
     plus LTAS (mean + std across voiced active frames) and per-band signed residuals.
   - Multi-Resolution STFT Loss (n_fft = 512, 1024, 2048): Spectral Convergence + Log-Mag L1.
   - 6-Band Physical Energy Share Delta (`80-350`, `350-500`, `500-1000`, `1-2k`, `2-4k`, `4-8k Hz`).
4. White-box Pitch, Formant (F1-F3), HNR, and H1-H2 diagnostics via Praat / Parselmouth.
"""

from __future__ import annotations

import atexit
import json
import math
import multiprocessing
import os
import subprocess
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
import scipy.signal
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoModel, AutoModelForAudioXVector

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

SR_WAVLM = 16000
SR_SPEC = 24000
TARGET_DBFS = -23.0
PINK_DBFS = -45.0
BAND_HZ = (80.0, 7800.0)

PHYS_BANDS: tuple[tuple[str, float, float], ...] = (
    ("80-350", 80.0, 350.0),
    ("350-500", 350.0, 500.0),
    ("500-1k", 500.0, 1000.0),
    ("1-2k", 1000.0, 2000.0),
    ("2-4k", 2000.0, 4000.0),
    ("4-8k", 4000.0, 8000.0),
)

_NOISE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _effective_cpus() -> int:
    """Return container cgroup CPU quota (v2 cpu.max or v1 cfs_quota) capped by os.cpu_count()."""
    host_cpus = os.cpu_count() or 8
    try:
        p2 = Path("/sys/fs/cgroup/cpu.max")
        if p2.exists():
            parts = p2.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, per = int(parts[0]), int(parts[1])
                if q > 0 and per > 0:
                    return max(1, min(host_cpus, math.ceil(q / per)))
        q1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        per1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q1.exists() and per1.exists():
            q, per = int(q1.read_text().strip()), int(per1.read_text().strip())
            if q > 0 and per > 0:
                return max(1, min(host_cpus, math.ceil(q / per)))
    except Exception:
        pass
    return host_cpus


def load_mono(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(audio.mean(axis=1), dtype=np.float64), int(sr)


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if sr_in == sr_out:
        return np.ascontiguousarray(x, dtype=np.float32)
    g = math.gcd(sr_in, sr_out)
    y = scipy.signal.resample_poly(x, sr_out // g, sr_in // g)
    return np.ascontiguousarray(y, dtype=np.float32)


def active_mask_frames(x: np.ndarray, sr: int, hop_ms: float = 10.0, thresh_db: float = -28.0) -> tuple[np.ndarray, float, float]:
    """Return active-speech frame boolean mask and active (t0, t1) in seconds."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = hop * 2
    n = len(x)
    if n < win:
        return np.ones(1, dtype=bool), 0.0, n / sr
    n_fr = 1 + (n - win) // hop
    # Vectorized frame RMS
    idx = np.arange(win)[None, :] + (np.arange(n_fr) * hop)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 98)) + 1e-12
    mask = rms >= peak_rms * (10.0 ** (thresh_db / 20.0))
    if not np.any(mask):
        return np.ones(n_fr, dtype=bool), 0.0, n / sr
    active_idx = np.flatnonzero(mask)
    t0 = float(active_idx[0] * hop / sr)
    t1 = float((active_idx[-1] * hop + win) / sr)
    return mask, t0, min(t1, n / sr)


def active_rms_normalize(x: np.ndarray, sr: int, target_dbfs: float = TARGET_DBFS) -> np.ndarray:
    """Normalize active speech RMS to target_dbfs (default -23 dBFS)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    x = x - np.mean(x)
    mask, _, _ = active_mask_frames(x, sr)
    hop = max(1, int(round(sr * 0.01)))
    win = hop * 2
    if len(x) >= win and len(mask) > 0:
        # Compute RMS strictly on active samples (vectorized difference array, zero Python loop)
        act_idx = np.flatnonzero(mask)
        if len(act_idx):
            diff = np.zeros(len(x) + 1, dtype=np.int32)
            np.add.at(diff, act_idx * hop, 1)
            np.add.at(diff, np.minimum(len(x), act_idx * hop + win), -1)
            sample_mask = np.cumsum(diff[:-1]) > 0
            rms = float(np.sqrt(np.mean(x[sample_mask] ** 2) + 1e-12)) if np.any(sample_mask) else float(np.sqrt(np.mean(x**2) + 1e-12))
        else:
            rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    if rms < 1e-7:
        return x
    gain = (10.0 ** (target_dbfs / 20.0)) / rms
    return np.clip(x * gain, -0.99, 0.99)


def trim_active(x: np.ndarray, sr: int, pad_s: float = 0.04) -> np.ndarray:
    _, t0, t1 = active_mask_frames(x, sr)
    s0 = max(0, int(round((t0 - pad_s) * sr)))
    s1 = min(len(x), int(round((t1 + pad_s) * sr)))
    if s1 - s0 < int(0.15 * sr):
        return x
    return x[s0:s1]


def _pink_floor(sr: int) -> tuple[np.ndarray, np.ndarray]:
    if sr not in _NOISE_CACHE:
        hi = min(BAND_HZ[1], sr * 0.48)
        sos = scipy.signal.butter(4, [BAND_HZ[0], hi], btype="bandpass", fs=sr, output="sos")
        n = int(sr * 20)
        rng = np.random.default_rng(0)
        spec = np.fft.rfft(rng.standard_normal(n))
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        scale = np.ones_like(freqs)
        pos = freqs > 0
        scale[pos] = 1.0 / np.sqrt(freqs[pos])
        spec *= scale
        spec[0] = 0.0
        pink = scipy.signal.sosfiltfilt(sos, np.fft.irfft(spec, n=n))
        pink -= pink.mean()
        pink *= (10.0 ** (PINK_DBFS / 20.0)) / (np.sqrt(np.mean(pink**2)) + 1e-12)
        _NOISE_CACHE[sr] = (np.ascontiguousarray(pink, dtype=np.float64), sos)
    return _NOISE_CACHE[sr]


def channel_match_16k(x_norm: np.ndarray, sr: int) -> np.ndarray:
    noise, sos = _pink_floor(sr)
    y = scipy.signal.sosfiltfilt(sos, np.asarray(x_norm, dtype=np.float64))
    if len(y) <= len(noise):
        y = y + noise[: len(y)]
    else:
        reps = (len(y) // len(noise)) + 1
        y = y + np.tile(noise, reps)[: len(y)]
    return resample_audio(y, sr, SR_WAVLM)


def extract_praat_profile(x: np.ndarray, sr: int, sex_hint: str | None = None) -> dict[str, Any]:
    """Extract F0 median, IQR (semitones), F0 track (20 ms steps), speech span, F1-F3, HNR, H1-H2."""
    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    # First broad pitch pass to detect sex if hint is None
    if sex_hint is None:
        p0 = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
        v0 = p0.selected_array["frequency"]
        v0 = v0[v0 > 0]
        med0 = float(np.median(v0)) if len(v0) else 120.0
        sex = "female" if med0 >= 145.0 else "male"
    else:
        sex = sex_hint

    f_lo, f_hi = (110.0, 420.0) if sex == "female" else (55.0, 260.0)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=f_lo, pitch_ceiling=f_hi)
    freqs = pitch.selected_array["frequency"]
    times = pitch.xs()
    voiced = freqs > 0
    v_freqs = freqs[voiced]

    if len(v_freqs) >= 5:
        f0_med = float(np.median(v_freqs))
        q25, q75 = np.percentile(v_freqs, [25, 75])
        f0_iqr_st = float(12.0 * math.log2(max(q75, 1.0) / max(q25, 1.0)))
    else:
        f0_med = 175.0 if sex == "female" else 100.0
        f0_iqr_st = 3.0

    # Smooth interpolated 20 ms F0 track for Copy-Synthesis
    track: list[list[float]] = []
    if len(v_freqs) >= 3:
        v_times = times[voiced]
        # Remove octave jumps > 8 st from median
        keep = np.abs(12.0 * np.log2(np.maximum(v_freqs, 1.0) / max(f0_med, 1.0))) < 9.0
        if np.sum(keep) >= 3:
            v_times = v_times[keep]
            v_freqs = v_freqs[keep]
        grid_t = np.arange(float(v_times[0]), float(v_times[-1]) + 0.001, 0.02)
        interp_f = np.interp(grid_t, v_times, v_freqs)
        # Light 3-point median/mean smooth
        if len(interp_f) >= 3:
            interp_f = scipy.signal.medfilt(interp_f, kernel_size=3)
        track = [[round(float(t), 4), round(float(f), 2)] for t, f in zip(grid_t, interp_f)]

    # Formants & bandwidths (Burg) at voiced frames
    max_formant = 5500.0 if sex == "female" else 5000.0
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant)
    f1s, f2s, f3s, b1s, b2s, b3s = [], [], [], [], [], []
    for t in times[voiced][::2]:
        tf = float(t)
        f1 = formant.get_value_at_time(1, tf)
        f2 = formant.get_value_at_time(2, tf)
        f3 = formant.get_value_at_time(3, tf)
        if np.isfinite(f1) and 180 < f1 < 1100:
            f1s.append(float(f1))
            b1 = formant.get_bandwidth_at_time(1, tf)
            if np.isfinite(b1) and 20 < b1 < 700:
                b1s.append(float(b1))
        if np.isfinite(f2) and 600 < f2 < 2900:
            f2s.append(float(f2))
            b2 = formant.get_bandwidth_at_time(2, tf)
            if np.isfinite(b2) and 30 < b2 < 900:
                b2s.append(float(b2))
        if np.isfinite(f3) and 1600 < f3 < 4000:
            f3s.append(float(f3))
            b3 = formant.get_bandwidth_at_time(3, tf)
            if np.isfinite(b3) and 40 < b3 < 1100:
                b3s.append(float(b3))

    # HNR
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=f_lo)
    hvals = harm.values[0]
    hvals = hvals[hvals > -100]
    hnr_mean = float(np.mean(hvals)) if len(hvals) else 10.0

    # H1-H2 on voiced frames via local FFT
    h1h2_vals = []
    win_n = int(round(0.032 * sr))
    hann = np.hanning(win_n)
    fft_freqs = np.fft.rfftfreq(win_n * 2, d=1.0 / sr)
    for t, f0 in zip(times[voiced][::3], freqs[voiced][::3]):
        c = int(round(t * sr))
        s0 = c - win_n // 2
        if s0 < 0 or s0 + win_n > len(x):
            continue
        seg = x[s0 : s0 + win_n] * hann
        mag = 20.0 * np.log10(np.abs(np.fft.rfft(seg, n=win_n * 2)) + 1e-12)
        bw = max(25.0, 0.22 * f0)
        m1 = (fft_freqs >= f0 - bw) & (fft_freqs <= f0 + bw)
        m2 = (fft_freqs >= 2 * f0 - bw) & (fft_freqs <= 2 * f0 + bw)
        if np.any(m1) and np.any(m2):
            h1h2_vals.append(float(np.max(mag[m1]) - np.max(mag[m2])))

    _, act_t0, act_t1 = active_mask_frames(x, sr)
    return {
        "sex": sex,
        "f0_median": f0_med,
        "f0_iqr_st": f0_iqr_st,
        "f0_track": track,
        "speech_t0": act_t0,
        "speech_t1": act_t1,
        "speech_dur": max(0.1, act_t1 - act_t0),
        "f1_med": float(np.median(f1s)) if f1s else 500.0,
        "f2_med": float(np.median(f2s)) if f2s else 1550.0,
        "f3_med": float(np.median(f3s)) if f3s else 2600.0,
        "b1_med": float(np.median(b1s)) if b1s else 100.0,
        "b2_med": float(np.median(b2s)) if b2s else 170.0,
        "b3_med": float(np.median(b3s)) if b3s else 240.0,
        "hnr_mean": hnr_mean,
        "h1h2_mean": float(np.mean(h1h2_vals)) if h1h2_vals else 0.0,
        "h1h2_std": float(np.std(h1h2_vals)) if len(h1h2_vals) >= 3 else 0.0,
    }


if _HAS_NUMBA:

    @njit(cache=True)
    def _dtw_align_numba(cost_mat: np.ndarray, band_ratio: float) -> tuple[np.ndarray, np.ndarray]:
        n, m = cost_mat.shape
        band = max(abs(n - m) + 4, int(round(max(n, m) * band_ratio)))
        inf = 1e18
        dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
        bt = np.zeros((n + 1, m + 1), dtype=np.int8)
        dp[0, 0] = 0.0
        slope = m / max(n, 1)
        for i in range(1, n + 1):
            center = int(round(i * slope))
            j_lo = max(1, center - band)
            j_hi = min(m, center + band)
            for j in range(j_lo, j_hi + 1):
                c_val = cost_mat[i - 1, j - 1]
                a = dp[i - 1, j - 1]
                b = dp[i - 1, j]
                c = dp[i, j - 1]
                if a <= b and a <= c:
                    dp[i, j] = a + c_val
                    bt[i, j] = 0
                elif b <= c:
                    dp[i, j] = b + c_val
                    bt[i, j] = 1
                else:
                    dp[i, j] = c + c_val
                    bt[i, j] = 2
        max_len = n + m
        rev_i = np.empty(max_len, dtype=np.int64)
        rev_j = np.empty(max_len, dtype=np.int64)
        k = 0
        i, j = n, m
        while i > 0 and j > 0:
            rev_i[k] = i - 1
            rev_j[k] = j - 1
            k += 1
            step = bt[i, j]
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        ii = np.empty(k, dtype=np.int64)
        jj = np.empty(k, dtype=np.int64)
        for p in range(k):
            ii[p] = rev_i[k - 1 - p]
            jj[p] = rev_j[k - 1 - p]
        return ii, jj


def _praat_from_wav_worker(args: tuple[str, str]) -> dict[str, Any]:
    """Top-level picklable worker for GIL-free Praat extraction in a spawn ProcessPoolExecutor."""
    wav_path, sex_hint = args
    raw, sr = load_mono(wav_path)
    norm = active_rms_normalize(raw, sr)
    return extract_praat_profile(norm, sr, sex_hint=sex_hint)


def _dtw_align_indices(cost_mat: np.ndarray, band_ratio: float = 0.28) -> tuple[np.ndarray, np.ndarray]:
    """Fast Sakoe-Chiba constrained DTW returning aligned (i_idx, j_idx) pairs (Numba JIT when available)."""
    n, m = cost_mat.shape
    if n == 0 or m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if _HAS_NUMBA:
        return _dtw_align_numba(np.ascontiguousarray(cost_mat, dtype=np.float64), float(band_ratio))
    band = max(abs(n - m) + 4, int(round(max(n, m) * band_ratio)))
    inf = 1e18
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    slope = m / max(n, 1)
    for i in range(1, n + 1):
        center = int(round(i * slope))
        j_lo = max(1, center - band)
        j_hi = min(m, center + band)
        row_c = cost_mat[i - 1]
        for j in range(j_lo, j_hi + 1):
            a = dp[i - 1, j - 1]
            b = dp[i - 1, j]
            c = dp[i, j - 1]
            if a <= b and a <= c:
                dp[i, j] = a + row_c[j - 1]
                bt[i, j] = 0
            elif b <= c:
                dp[i, j] = b + row_c[j - 1]
                bt[i, j] = 1
            else:
                dp[i, j] = c + row_c[j - 1]
                bt[i, j] = 2
    ii, jj = [], []
    i, j = n, m
    while i > 0 and j > 0:
        ii.append(i - 1)
        jj.append(j - 1)
        step = bt[i, j]
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    ii.reverse()
    jj.reverse()
    return np.asarray(ii, dtype=np.int64), np.asarray(jj, dtype=np.int64)


def extract_lpc_formant_dyn(
    lpc_env_db: np.ndarray | None,
    mel_db: np.ndarray | None,
    sex: str = "female",
) -> tuple[float, float, float]:
    """Fast CPU/NumPy vocalic F1/F2 dispersion (`f1_std_hz`, `f2_std_hz`, `vsa_log2`) from GPU LPC-22 frames."""
    if lpc_env_db is None or len(lpc_env_db) < 8:
        return 90.0, 380.0, 0.12
    env = np.asarray(lpc_env_db, dtype=np.float32)
    if mel_db is not None and len(mel_db) >= 6:
        n_min = min(len(env), len(mel_db))
        e_v = np.mean(mel_db[:n_min, 4:44], axis=1)
        thr = float(np.percentile(e_v, 95)) - 18.0
        mask = e_v >= thr
        if int(np.sum(mask)) >= 8:
            env = env[:n_min][mask]
    if len(env) < 8:
        return 90.0, 380.0, 0.12
    df = 12000.0 / float(max(env.shape[1] - 1, 1))
    s1 = env[:, 5:22]
    i1 = 5 + np.argmax(s1, axis=1)
    rows = np.arange(len(env))
    ym1 = env[rows, np.maximum(i1 - 1, 0)]
    y01 = env[rows, i1]
    yp1 = env[rows, np.minimum(i1 + 1, env.shape[1] - 1)]
    den1 = 2.0 * (ym1 - 2.0 * y01 + yp1)
    d1 = np.where(np.abs(den1) > 1e-6, (ym1 - yp1) / np.where(np.abs(den1) > 1e-6, den1, 1.0), 0.0)
    f1 = (i1 + np.clip(d1, -0.5, 0.5)) * df
    hi_b = 64 if sex == "female" else 56
    f2_slice = env[:, :hi_b].copy()
    cols = np.arange(hi_b)[None, :]
    min_i2 = np.maximum(i1 + 5, 15)[:, None]
    f2_slice = np.where(cols >= min_i2, f2_slice, -1e4)
    i2 = np.argmax(f2_slice, axis=1)
    ym2 = env[rows, np.maximum(i2 - 1, 0)]
    y02 = env[rows, i2]
    yp2 = env[rows, np.minimum(i2 + 1, env.shape[1] - 1)]
    den2 = 2.0 * (ym2 - 2.0 * y02 + yp2)
    d2 = np.where(np.abs(den2) > 1e-6, (ym2 - yp2) / np.where(np.abs(den2) > 1e-6, den2, 1.0), 0.0)
    f2 = (i2 + np.clip(d2, -0.5, 0.5)) * df
    ok = (f1 >= 220.0) & (f1 <= 1050.0) & (f2 >= 650.0) & (f2 <= 2950.0) & (f2 > f1 + 180.0)
    if int(np.sum(ok)) < 8:
        return 90.0, 380.0, 0.12
    f1v = f1[ok]
    f2v = f2[ok]
    cov = np.cov(np.log2(f1v), np.log2(f2v))
    vsa = float(math.sqrt(max(0.0, float(np.linalg.det(cov)))))
    return float(np.std(f1v)), float(np.std(f2v)), vsa


def enrich_src_stats(
    src: dict[str, float],
    lpc_env_db: np.ndarray | None,
    mel_db: np.ndarray | None,
    mel_std: np.ndarray | None,
    sex: str = "female",
) -> dict[str, float]:
    """Attach LPC vocalic formant dispersion & high-band Mel temporal std onto `src` in-place."""
    f1s, f2s, vsa = extract_lpc_formant_dyn(lpc_env_db, mel_db, sex)
    src["f1_std"] = f1s
    src["f2_std"] = f2s
    src["vsa_log2"] = vsa
    src["mel_hi_std"] = float(np.mean(mel_std[50:])) if (mel_std is not None and len(mel_std) > 50) else 8.5
    return src


@dataclass
class TargetCache:
    """Precomputed target acoustic/neural features for one reference utterance."""

    utt_id: str
    text: str
    sr: int
    wav_norm_24k: np.ndarray
    wav_16k_raw: np.ndarray
    wav_16k_cm: np.ndarray
    sv_emb_raw: np.ndarray  # [512] L2-normalized
    sv_emb_cm: np.ndarray  # [512] L2-normalized
    mel_db: np.ndarray  # [T, 80] active trimmed
    mel_mean: np.ndarray  # [80]
    mel_std: np.ndarray  # [80]
    stft_mags: list[np.ndarray]  # list of [T_r, F_r]
    band_db: np.ndarray  # [6] relative band share in dB
    praat: dict[str, Any]
    wavlm_l13: np.ndarray | None = None  # [T_w, 768] L2-normed
    wavlm_l57: np.ndarray | None = None  # [T_w, 768] L2-normed
    ecapa2_emb_raw: np.ndarray | None = None  # [192] L2-normed
    ecapa2_emb_cm: np.ndarray | None = None  # [192] L2-normed
    sim_o_emb_raw: np.ndarray | None = None  # [256] L2-normed Seed-TTS-Eval WavLM-Large-SV
    sim_o_emb_cm: np.ndarray | None = None  # [256] L2-normed Seed-TTS-Eval WavLM-Large-SV
    gpu_src_stats: dict[str, float] | None = None  # Boersma full + 3-band sub-band HNR + H1-H2
    lpc_env_db: np.ndarray | None = None  # [T, 129] 12 kHz LPC-14 vocal-tract envelope (dB)


class PersistentUTMOS:
    """Long-lived GPU UTMOS22-strong daemon in ~/.cache/chimera-utmos/.venv (same-length batched + async)."""

    def __init__(self) -> None:
        self.py = Path.home() / ".cache/chimera-utmos/.venv/bin/python"
        self.proc: subprocess.Popen[str] | None = None
        if self.py.exists():
            code = (
                "import collections, json, sys, torch, torchaudio, soundfile as sf\n"
                "from concurrent.futures import ThreadPoolExecutor\n"
                "model = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).cuda().eval()\n"
                "resamplers = {}\n"
                "io_pool = ThreadPoolExecutor(max_workers=16)\n"
                "print('UTMOS_READY', flush=True)\n"
                "def load_one(p):\n"
                "    a, sr = sf.read(p, dtype='float32', always_2d=True)\n"
                "    return a.mean(axis=1), int(sr)\n"
                "def prep_gpu(item):\n"
                "    arr, sr = item\n"
                "    x = torch.from_numpy(arr).unsqueeze(0).cuda(non_blocking=True)\n"
                "    if sr != 16000:\n"
                "        rs = resamplers.get(sr)\n"
                "        if rs is None:\n"
                "            rs = torchaudio.transforms.Resample(sr, 16000).cuda()\n"
                "            resamplers[sr] = rs\n"
                "        x = rs(x)\n"
                "    rms = x.pow(2).mean().sqrt().clamp_min(1e-9)\n"
                "    y = x * (10.0 ** (-23.0 / 20.0) / rms)\n"
                "    pk = y.abs().max()\n"
                "    if pk > 0.99: y = y * (0.99 / pk)\n"
                "    return y.squeeze(0)\n"
                "for ln in sys.stdin:\n"
                "    ln = ln.strip()\n"
                "    if not ln: continue\n"
                "    paths = json.loads(ln)\n"
                "    loaded = list(io_pool.map(load_one, paths))\n"
                "    tensors = [prep_gpu(it) for it in loaded]\n"
                "    order = sorted(range(len(tensors)), key=lambda i: int(tensors[i].numel()))\n"
                "    out = [0.0] * len(tensors)\n"
                "    with torch.inference_mode():\n"
                "        for s0 in range(0, len(order), 16):\n"
                "            chunk_idx = order[s0:s0 + 16]\n"
                "            max_l = max(int(tensors[i].numel()) for i in chunk_idx)\n"
                "            bat = torch.zeros((len(chunk_idx), max_l), device='cuda', dtype=torch.float32)\n"
                "            for bi, idx in enumerate(chunk_idx):\n"
                "                t = tensors[idx]\n"
                "                bat[bi, :int(t.numel())] = t\n"
                "            scores = model(bat, 16000).reshape(-1).tolist()\n"
                "            for idx, sc in zip(chunk_idx, scores):\n"
                "                out[idx] = float(sc)\n"
                "    print(json.dumps(out), flush=True)\n"
            )
            self.proc = subprocess.Popen(
                [str(self.py), "-u", "-c", code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            assert self.proc.stdout is not None
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    self.close()
                    break
                if line.strip() == "UTMOS_READY":
                    break
            atexit.register(self.close)

    def available(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def submit_wavs(self, paths: list[str | Path]) -> bool:
        if not self.available() or not paths:
            return False
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps([str(p) for p in paths]) + "\n")
        self.proc.stdin.flush()
        return True

    def collect_scores(self) -> list[float]:
        if not self.available():
            return []
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                return []
            s = ln.strip()
            if s.startswith("["):
                return [float(x) for x in json.loads(s)]

    def score_wavs(self, paths: list[str | Path]) -> list[float]:
        if not self.submit_wavs(paths):
            return []
        return self.collect_scores()

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None


class ModernTTSLossEngine:
    """Batched GPU Modern TTS Loss suite (`WavLM-SV`, `WavLM-Base-Plus`, `MR-STFT`, `Log-Mel`, `Bands`)."""

    def __init__(self, device: str | None = None, load_wavlm_layers: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sv_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv", local_files_only=True)
        self.sv_model = AutoModelForAudioXVector.from_pretrained(
            "microsoft/wavlm-base-plus-sv", local_files_only=True
        ).to(self.device).eval()

        # Primary SOTA Speaker Similarity: Seed-TTS-Eval WavLM-Large + ECAPA-TDNN (256D SIM-o)
        self.sim_o_model: Any | None = None
        try:
            from wavlm_large_sv import WavLMLargeECAPASV

            self.sim_o_model = WavLMLargeECAPASV.from_pretrained(self.device, local_files_only=True)
        except Exception:
            self.sim_o_model = None

        # Secondary physical fine-detail SV encoder (`Jenthe/ECAPA2`, IEEE TASLP 2024): fp16 backbone + fp32 STFT pre-proc
        self.ecapa2_model: Any | None = None
        try:
            from huggingface_hub import hf_hub_download

            ec2_path = hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True)
            ec2 = torch.jit.load(ec2_path, map_location=self.device).eval()
            if self.device.type == "cuda":
                ec2.half()
                ec2.pre_processing.float()
            self.ecapa2_model = ec2
        except Exception:
            self.ecapa2_model = None

        self.wavlm_fe = None
        self.wavlm_model = None
        if load_wavlm_layers:
            self.enable_wavlm_layers()

        # Mel filterbank at 24 kHz (80 bins, 50-11000 Hz)
        mel_fb = librosa.filters.mel(sr=SR_SPEC, n_fft=1024, n_mels=80, fmin=50.0, fmax=11000.0)
        self.mel_fb_t = torch.from_numpy(mel_fb.astype(np.float32)).to(self.device)  # [80, 513]
        self.stft_cfgs = [(512, 128), (1024, 256), (2048, 512)]
        self.windows = {n_fft: torch.hann_window(n_fft, device=self.device) for n_fft, _ in self.stft_cfgs}

        # Physical 6-band frequency masks on 1024-pt 24 kHz FFT
        freqs = np.fft.rfftfreq(1024, d=1.0 / SR_SPEC)
        self.band_masks = [
            torch.from_numpy((freqs >= lo) & (freqs < hi)).to(self.device)
            for _, lo, hi in PHYS_BANDS
        ]
        self.band_all_mask = torch.from_numpy((freqs >= 80.0) & (freqs < 8000.0)).to(self.device)

        # Cached GPU constants for Boersma-exact full + 4-band sub-band HNR (`0-1k / 1-2.5k / 2.5-4.5k / 4.5-7.5k`)
        self._hnr_win = 960
        self._hnr_hop = 240
        self._hnr_nfft = 2048
        self._hnr_hann = torch.hann_window(self._hnr_win, device=self.device)
        w_spec = torch.fft.rfft(self._hnr_hann, n=self._hnr_nfft)
        w_acf = torch.fft.irfft(w_spec.real.pow(2) + w_spec.imag.pow(2), n=self._hnr_nfft)
        self._hnr_win_acf = (w_acf / w_acf[0].clamp_min(1e-12)).clamp_min(0.08)
        self._hnr_freqs = torch.fft.rfftfreq(self._hnr_nfft, d=1.0 / SR_SPEC, device=self.device)
        self._hnr_sub_masks = [
            ((self._hnr_freqs >= lo) & (self._hnr_freqs < hi)).float()
            for lo, hi in ((50.0, 1000.0), (1000.0, 2500.0), (2500.0, 4500.0), (4500.0, 7500.0))
        ]
        # Hanson (1997) sex-adaptive A1/A2/A3 formant-region masks for GPU glottal tilt (H1-A1/A2/A3)
        self._tilt_masks = {
            "female": (
                (self._hnr_freqs >= 300.0) & (self._hnr_freqs <= 1100.0),
                (self._hnr_freqs >= 1100.0) & (self._hnr_freqs <= 2950.0),
                (self._hnr_freqs >= 2450.0) & (self._hnr_freqs <= 4300.0),
            ),
            "male": (
                (self._hnr_freqs >= 230.0) & (self._hnr_freqs <= 920.0),
                (self._hnr_freqs >= 850.0) & (self._hnr_freqs <= 2450.0),
                (self._hnr_freqs >= 2050.0) & (self._hnr_freqs <= 3700.0),
            ),
        }

        # Cached GPU constants for 24 kHz 22-order Levinson-Durbin LPC vocal-tract envelope (0..12 kHz, F1-F6!)
        self._lpc_order = 22
        self._lpc_win = 768  # 32 ms @ 24 kHz
        self._lpc_hop = 256  # 10.67 ms @ 24 kHz (exact 1:1 match to 256-hop @ 24 kHz Mel!)
        self._lpc_hann = torch.hann_window(self._lpc_win, device=self.device)
        lags = np.arange(self._lpc_order + 1, dtype=np.float64)
        # Gentle ~50 Hz Gaussian lag-window prevents spurious zero-bandwidth poles
        self._lpc_lag_w = torch.from_numpy(np.exp(-0.5 * (lags * 0.022) ** 2).astype(np.float32)).to(self.device)
        self._lpc_freqs_np = np.fft.rfftfreq(512, d=1.0 / SR_SPEC)  # 257 bins, 0..12000 Hz (46.875 Hz/bin)
        self._lpc_env_lo = (self._lpc_freqs_np >= 250.0) & (self._lpc_freqs_np <= 2500.0)
        self._lpc_env_hi = (self._lpc_freqs_np >= 2500.0) & (self._lpc_freqs_np <= 8000.0)
        self._lpc_sharp_f1 = {
            "female": (self._lpc_freqs_np >= 250.0) & (self._lpc_freqs_np <= 1150.0),
            "male": (self._lpc_freqs_np >= 200.0) & (self._lpc_freqs_np <= 950.0),
        }
        self._lpc_sharp_hi = (self._lpc_freqs_np >= 1150.0) & (self._lpc_freqs_np <= 5500.0)
        self._lpc_band_masks = {
            "female": (
                (self._lpc_freqs_np >= 280.0) & (self._lpc_freqs_np <= 1150.0),
                (self._lpc_freqs_np >= 1050.0) & (self._lpc_freqs_np <= 3050.0),
                (self._lpc_freqs_np >= 2350.0) & (self._lpc_freqs_np <= 4400.0),
                (self._lpc_freqs_np >= 3300.0) & (self._lpc_freqs_np <= 5300.0),
                (self._lpc_freqs_np >= 4600.0) & (self._lpc_freqs_np <= 7400.0),
            ),
            "male": (
                (self._lpc_freqs_np >= 220.0) & (self._lpc_freqs_np <= 950.0),
                (self._lpc_freqs_np >= 800.0) & (self._lpc_freqs_np <= 2500.0),
                (self._lpc_freqs_np >= 2000.0) & (self._lpc_freqs_np <= 3900.0),
                (self._lpc_freqs_np >= 2900.0) & (self._lpc_freqs_np <= 4600.0),
                (self._lpc_freqs_np >= 4000.0) & (self._lpc_freqs_np <= 6500.0),
            ),
        }
        self._lpc_log_hz = {
            sex: tuple(np.log(self._lpc_freqs_np[m])[None, :] for m in ms)
            for sex, ms in self._lpc_band_masks.items()
        }

        n_workers = _effective_cpus()
        self._io_pool = ThreadPoolExecutor(max_workers=min(16, n_workers))
        self._praat_pool: ProcessPoolExecutor | None = None
        self._praat_workers = min(12, max(2, n_workers - 4))
        self._tgt_gpu_cache: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
        self._pink_16k_gpu: torch.Tensor | None = None
        atexit.register(self.close)
        # Warm up Numba DTW JIT once
        _dtw_align_indices(np.zeros((4, 4), dtype=np.float64), 0.30)

    def _get_praat_pool(self) -> ProcessPoolExecutor:
        if self._praat_pool is None:
            self._praat_pool = ProcessPoolExecutor(
                max_workers=self._praat_workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        return self._praat_pool

    def close(self) -> None:
        self._io_pool.shutdown(wait=False)
        if self._praat_pool is not None:
            self._praat_pool.shutdown(wait=False)
            self._praat_pool = None
        self.sim_o_model = None
        self.ecapa2_model = None

    def enable_wavlm_layers(self) -> None:
        if self.wavlm_model is None:
            self.wavlm_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True)
            self.wavlm_model = AutoModel.from_pretrained(
                "microsoft/wavlm-base-plus", local_files_only=True
            ).to(self.device).eval()

    @torch.inference_mode()
    def sv_embeddings(self, wavs_16k: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalized [N, 512] WavLM-SV embeddings on GPU (bf16 autocast on CUDA)."""
        out = []
        use_bf16 = self.device.type == "cuda"
        for i in range(0, len(wavs_16k), batch_size):
            chunk = [np.asarray(w, dtype=np.float32) for w in wavs_16k[i : i + batch_size]]
            inputs = self.sv_fe(chunk, sampling_rate=SR_WAVLM, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                emb = self.sv_model(**inputs).embeddings
            emb = F.normalize(emb.float(), dim=-1)
            out.append(emb.cpu().numpy())
        return np.concatenate(out, axis=0)

    @torch.inference_mode()
    def ecapa2_embeddings(self, wavs_16k: list[np.ndarray]) -> np.ndarray | None:
        """Compute L2-normalized [N, 192] ECAPA2 embeddings (length-bucketed for zero padding drift)."""
        if self.ecapa2_model is None or not wavs_16k:
            return None
        lens = [len(w) for w in wavs_16k]
        max_l = max(lens)
        w_t = torch.zeros((len(wavs_16k), max_l), device=self.device, dtype=torch.float32)
        for i, w in enumerate(wavs_16k):
            w_t[i, : len(w)] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        return self._ecapa2_forward_gpu(w_t, lens)

    @torch.inference_mode()
    def _ecapa2_forward_gpu(
        self, w16_t: torch.Tensor, lengths_16k: list[int], batch_size: int = 6
    ) -> np.ndarray | None:
        """Length-bucketed GPU ECAPA2 forward (fp32 STFT pre_processing + fp16 2D/1D backbone)."""
        if self.ecapa2_model is None or w16_t.shape[0] == 0:
            return None
        n_b = w16_t.shape[0]
        # Group clips within ~125 ms (2000 samples) so attentive stats pooling sees negligible zero padding
        buckets: dict[int, list[int]] = {}
        for idx, l_i in enumerate(lengths_16k):
            buckets.setdefault(int(l_i) // 2000, []).append(idx)
        out_np: np.ndarray | None = None
        for idxs in buckets.values():
            for s0 in range(0, len(idxs), batch_size):
                sub = idxs[s0 : s0 + batch_size]
                sub_max = max(max(lengths_16k[i] for i in sub), 1600)
                x = w16_t[sub, :sub_max].float()
                emb = self.ecapa2_model(x)
                emb = F.normalize(emb.float(), dim=-1).cpu().numpy()
                if out_np is None:
                    out_np = np.empty((n_b, emb.shape[1]), dtype=np.float32)
                for k, orig_i in enumerate(sub):
                    out_np[orig_i] = emb[k]
        return out_np

    @torch.inference_mode()
    def sim_o_embeddings(self, wavs_16k: list[np.ndarray], batch_size: int = 8) -> np.ndarray | None:
        """Compute L2-normalized [N, 256] Seed-TTS-Eval WavLM-Large + ECAPA-TDNN speaker embeddings (SIM-o)."""
        if self.sim_o_model is None or not wavs_16k:
            return None
        lens = [len(w) for w in wavs_16k]
        max_l = max(lens)
        w_t = torch.zeros((len(wavs_16k), max_l), device=self.device, dtype=torch.float32)
        for i, w in enumerate(wavs_16k):
            w_t[i, : len(w)] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        return self._sim_o_forward_gpu(w_t, lens, batch_size=batch_size)

    @torch.inference_mode()
    def _sim_o_forward_gpu(
        self, w16_t: torch.Tensor, lengths_16k: list[int], batch_size: int = 8
    ) -> np.ndarray | None:
        """Length-sorted GPU Seed-TTS-Eval WavLM-Large-SV forward (bf16 autocast on CUDA, zero padding drift)."""
        if self.sim_o_model is None or w16_t.shape[0] == 0:
            return None
        n_b = w16_t.shape[0]
        order = sorted(range(n_b), key=lambda i: lengths_16k[i])
        use_bf16 = self.device.type == "cuda"
        out_np: np.ndarray | None = None
        for s0 in range(0, n_b, batch_size):
            sub = order[s0 : s0 + batch_size]
            sub_lens = [max(int(lengths_16k[i]), 1600) for i in sub]
            sub_max = max(sub_lens)
            x = w16_t[sub, :sub_max].float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                emb = self.sim_o_model(x, sub_lens)
            emb_np = F.normalize(emb.float(), dim=-1).cpu().numpy()
            if out_np is None:
                out_np = np.empty((n_b, emb_np.shape[1]), dtype=np.float32)
            for k, orig_i in enumerate(sub):
                out_np[orig_i] = emb_np[k]
        return out_np

    @torch.inference_mode()
    def wavlm_layer_features(self, wavs_16k: list[np.ndarray], batch_size: int = 16) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Extract per-utterance L2-normalized L1-3 and L5-7 mean hidden states (bf16 autocast on CUDA)."""
        self.enable_wavlm_layers()
        assert self.wavlm_fe is not None and self.wavlm_model is not None
        l13_list, l57_list = [], []
        use_bf16 = self.device.type == "cuda"
        for i in range(0, len(wavs_16k), batch_size):
            chunk = [np.asarray(w, dtype=np.float32) for w in wavs_16k[i : i + batch_size]]
            lengths = [len(w) for w in chunk]
            inputs = self.wavlm_fe(chunk, sampling_rate=SR_WAVLM, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hs = self.wavlm_model(**inputs, output_hidden_states=True).hidden_states
            # hidden_states[1..3] = L1-3, hidden_states[5..7] = L5-7
            l13 = torch.stack([hs[1], hs[2], hs[3]], dim=0).mean(dim=0).float()
            l57 = torch.stack([hs[5], hs[6], hs[7]], dim=0).mean(dim=0).float()
            l13 = F.normalize(l13, dim=-1).cpu().numpy()
            l57 = F.normalize(l57, dim=-1).cpu().numpy()
            max_len = max(lengths)
            t_max = l13.shape[1]
            for b, raw_len in enumerate(lengths):
                t_valid = max(1, int(round(t_max * (raw_len / max(max_len, 1)))))
                l13_list.append(l13[b, :t_valid])
                l57_list.append(l57[b, :t_valid])
        return l13_list, l57_list

    @torch.inference_mode()
    def spectral_features_24k_batch(
        self,
        trimmed_24k: list[np.ndarray],
        *,
        n_scales: int = 2,
    ) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]]:
        """Batched GPU STFT (first `n_scales`), 80-bin Log-Mel, LTAS, and 6-band features."""
        trimmed_t_cpu: list[torch.Tensor] = [
            t if isinstance(t, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32)).to(self.device)
            for t in trimmed_24k
        ]
        n_b = len(trimmed_t_cpu)
        pad_tail = self.stft_cfgs[max(0, n_scales - 1)][0] // 2
        lengths = [max(2048, int(y.numel())) for y in trimmed_t_cpu]
        max_len = max(lengths)
        batch_t = torch.zeros((n_b, max_len + pad_tail), device=self.device, dtype=torch.float32)
        for i, y in enumerate(trimmed_t_cpu):
            l_i = int(y.numel())
            batch_t[i, :l_i] = y
            if pad_tail > 0 and l_i >= 2:
                n_ref = min(pad_tail, l_i - 1)
                batch_t[i, l_i : l_i + n_ref] = torch.flip(y[-n_ref - 1 : -1], dims=(0,))

        stft_batches: list[torch.Tensor] = []
        mag_1024_all: torch.Tensor | None = None
        for n_fft, hop in self.stft_cfgs[:n_scales]:
            S = torch.stft(
                batch_t,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=self.windows[n_fft],
                center=True,
                return_complex=True,
            )
            mag = torch.abs(S).clamp_min(1e-5)  # [B, F, T]
            if n_fft == 1024:
                mag_1024_all = mag
            stft_batches.append(mag.transpose(1, 2))  # [B, T, F]

        assert mag_1024_all is not None
        pow_1024_all = mag_1024_all ** 2  # [B, F, T]
        mel_all = torch.matmul(self.mel_fb_t, pow_1024_all).clamp_min(1e-10)
        mel_db_all = 10.0 * torch.log10(mel_all).transpose(1, 2)  # [B, T, 80]

        stft_cpu = [sb.cpu().numpy() for sb in stft_batches]
        mel_db_cpu = mel_db_all.cpu().numpy()

        out: list[tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]] = []
        for b, L_b in enumerate(lengths):
            t_1024 = 1 + L_b // 256
            mel_db_gpu = mel_db_all[b, :t_1024]  # keep GPU slice for torch.cdist
            fr_energy = mel_db_gpu.mean(dim=1)
            thr = torch.quantile(fr_energy, 0.90) - 22.0
            act = fr_energy >= thr
            if act.sum() < 4:
                act = torch.ones_like(fr_energy, dtype=torch.bool)
            mel_act = mel_db_gpu[act]
            mel_mean_gpu = mel_act.mean(dim=0)
            mel_std_gpu = mel_act.std(dim=0)
            pow_act = pow_1024_all[b, :, :t_1024][:, act]
            tot_pow = pow_act[self.band_all_mask].sum().clamp_min(1e-12)
            band_gpu = torch.stack([10.0 * torch.log10(pow_act[m].sum().clamp_min(1e-12) / tot_pow) for m in self.band_masks])

            stft_item = [stft_cpu[si][b, : (1 + L_b // self.stft_cfgs[si][1])] for si in range(n_scales)]
            out.append(
                (
                    mel_db_gpu,
                    mel_db_cpu[b, :t_1024],
                    mel_mean_gpu.cpu().numpy(),
                    mel_std_gpu.cpu().numpy(),
                    stft_item,
                    band_gpu.cpu().numpy().astype(np.float64),
                )
            )
        return out

    @torch.inference_mode()
    def spectral_features_24k(self, wav_24k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
        """Compute active-trimmed 80-bin Log-Mel (dB), Mel mean/std, 3-scale STFT mags, and 6-band dB share."""
        y_trim = trim_active(wav_24k, SR_SPEC, pad_s=0.03)
        t = torch.from_numpy(np.ascontiguousarray(y_trim, dtype=np.float32)).to(self.device)
        if t.numel() < 2048:
            t = F.pad(t, (0, 2048 - t.numel()))

        stft_mags: list[np.ndarray] = []
        mag_1024 = None
        for n_fft, hop in self.stft_cfgs:
            S = torch.stft(
                t,
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=self.windows[n_fft],
                center=True,
                return_complex=True,
            )
            mag = torch.abs(S).clamp_min(1e-5)  # [F, T]
            if n_fft == 1024:
                mag_1024 = mag
            stft_mags.append(mag.transpose(0, 1).cpu().numpy())

        assert mag_1024 is not None
        pow_1024 = mag_1024 ** 2
        mel = torch.matmul(self.mel_fb_t, pow_1024).clamp_min(1e-10)
        mel_db_t = 10.0 * torch.log10(mel).transpose(0, 1)  # [T, 80]

        # Active frames inside trimmed clip for clean LTAS & band statistics
        fr_energy = mel_db_t.mean(dim=1)
        thr = torch.quantile(fr_energy, 0.90) - 22.0
        act = fr_energy >= thr
        if act.sum() < 4:
            act = torch.ones_like(fr_energy, dtype=torch.bool)
        mel_act = mel_db_t[act]
        mel_mean = mel_act.mean(dim=0).cpu().numpy()
        mel_std = mel_act.std(dim=0).cpu().numpy()

        # 6 physical bands (power share relative to 80-8000 Hz total power, in dB)
        pow_act = pow_1024[:, act]
        tot_pow = pow_act[self.band_all_mask].sum().clamp_min(1e-12)
        band_db = np.array(
            [
                float(10.0 * torch.log10(pow_act[m].sum().clamp_min(1e-12) / tot_pow).item())
                for m in self.band_masks
            ],
            dtype=np.float64,
        )
        return mel_db_t.cpu().numpy(), mel_mean, mel_std, stft_mags, band_db

    def prepare_target(self, utt_id: str, wav_path: str | Path, text: str, sex_hint: str | None = None, with_wavlm_layers: bool = False) -> TargetCache:
        raw, sr = load_mono(wav_path)
        norm = active_rms_normalize(raw, sr)
        wav_24k = resample_audio(norm, sr, SR_SPEC)
        wav_16k_raw = resample_audio(norm, sr, SR_WAVLM)
        wav_16k_cm = channel_match_16k(norm, sr)
        embs = self.sv_embeddings([wav_16k_raw, wav_16k_cm], batch_size=2)
        ec2_embs = self.ecapa2_embeddings([wav_16k_raw, wav_16k_cm])
        simo_embs = self.sim_o_embeddings([wav_16k_raw, wav_16k_cm], batch_size=2)
        mel_db, mel_mean, mel_std, stft_mags, band_db = self.spectral_features_24k(wav_24k)
        praat = extract_praat_profile(norm, sr, sex_hint=sex_hint)
        y_trim_t = torch.from_numpy(np.ascontiguousarray(trim_active(wav_24k, SR_SPEC, pad_s=0.03), dtype=np.float32)).to(self.device)
        gpu_src = self._gpu_source_stats_batch([y_trim_t], [str(praat["sex"])])[0]
        lpc_env = self._gpu_lpc_env_batch([y_trim_t])[0]
        enrich_src_stats(gpu_src, lpc_env, mel_db, mel_std, str(praat["sex"]))
        l13 = l57 = None
        if with_wavlm_layers:
            l13_l, l57_l = self.wavlm_layer_features([wav_16k_cm], batch_size=1)
            l13, l57 = l13_l[0], l57_l[0]
        return TargetCache(
            utt_id=utt_id,
            text=text,
            sr=sr,
            wav_norm_24k=wav_24k,
            wav_16k_raw=wav_16k_raw,
            wav_16k_cm=wav_16k_cm,
            sv_emb_raw=embs[0],
            sv_emb_cm=embs[1],
            mel_db=mel_db,
            mel_mean=mel_mean,
            mel_std=mel_std,
            stft_mags=stft_mags,
            band_db=band_db,
            praat=praat,
            wavlm_l13=l13,
            wavlm_l57=l57,
            ecapa2_emb_raw=(ec2_embs[0] if ec2_embs is not None else None),
            ecapa2_emb_cm=(ec2_embs[1] if ec2_embs is not None else None),
            sim_o_emb_raw=(simo_embs[0] if simo_embs is not None else None),
            sim_o_emb_cm=(simo_embs[1] if simo_embs is not None else None),
            gpu_src_stats=gpu_src,
            lpc_env_db=lpc_env,
        )

    def evaluate_pair(
        self,
        synth_wav_path: str | Path,
        target: TargetCache,
        *,
        sv_emb_raw: np.ndarray | None = None,
        sv_emb_cm: np.ndarray | None = None,
        ecapa2_emb_raw: np.ndarray | None = None,
        ecapa2_emb_cm: np.ndarray | None = None,
        with_wavlm_layers: bool = False,
        with_praat: bool = False,
        direct_aligned: bool = False,
    ) -> dict[str, Any]:
        """Compute full modern TTS loss breakdown for one synth WAV vs precomputed TargetCache."""
        raw, sr = load_mono(synth_wav_path)
        norm = active_rms_normalize(raw, sr)
        wav_24k = resample_audio(norm, sr, SR_SPEC)

        w16_raw_cache: np.ndarray | None = None
        w16_cm_cache: np.ndarray | None = None
        if sv_emb_raw is None or sv_emb_cm is None:
            w16_raw_cache = resample_audio(norm, sr, SR_WAVLM)
            w16_cm_cache = channel_match_16k(norm, sr)
            embs = self.sv_embeddings([w16_raw_cache, w16_cm_cache], batch_size=2)
            sv_emb_raw, sv_emb_cm = embs[0], embs[1]
        if self.ecapa2_model is not None and (ecapa2_emb_raw is None or ecapa2_emb_cm is None):
            if w16_raw_cache is None:
                w16_raw_cache = resample_audio(norm, sr, SR_WAVLM)
            if w16_cm_cache is None:
                w16_cm_cache = channel_match_16k(norm, sr)
            ec2 = self.ecapa2_embeddings([w16_raw_cache, w16_cm_cache])
            if ec2 is not None:
                ecapa2_emb_raw, ecapa2_emb_cm = ec2[0], ec2[1]

        sv_cos_raw = float(np.dot(sv_emb_raw, target.sv_emb_raw))
        sv_cos_cm = float(np.dot(sv_emb_cm, target.sv_emb_cm))
        ecapa2_cos_raw = (
            float(np.dot(ecapa2_emb_raw, target.ecapa2_emb_raw))
            if (ecapa2_emb_raw is not None and target.ecapa2_emb_raw is not None)
            else 0.0
        )
        ecapa2_cos_cm = (
            float(np.dot(ecapa2_emb_cm, target.ecapa2_emb_cm))
            if (ecapa2_emb_cm is not None and target.ecapa2_emb_cm is not None)
            else 0.0
        )

        mel_db, mel_mean, mel_std, stft_mags, band_db = self.spectral_features_24k(wav_24k)
        y_trim_t = torch.from_numpy(np.ascontiguousarray(trim_active(wav_24k, SR_SPEC, pad_s=0.03), dtype=np.float32)).to(self.device)
        src_s = self._gpu_source_stats_batch([y_trim_t], [str(target.praat["sex"])])[0]
        lpc_s = self._gpu_lpc_env_batch([y_trim_t])[0]
        enrich_src_stats(src_s, lpc_s, mel_db, mel_std, str(target.praat["sex"]))

        # DTW alignment on 80-bin Log-Mel (10.67 ms frames)
        # Cost matrix: mean L1 in dB per frame pair (normalized)
        ms = mel_db
        mt = target.mel_db
        cost = np.mean(np.abs(ms[:, None, :] - mt[None, :, :]), axis=2)
        ii, jj = _dtw_align_indices(cost, band_ratio=0.30)
        dtw_mel_l1_db = float(np.mean(np.abs(ms[ii] - mt[jj]))) if len(ii) else 20.0
        mel_band_signed = (ms[ii] - mt[jj]).mean(axis=0) if len(ii) else np.zeros(80)

        # DTW-aligned Multi-Resolution STFT Loss (using scaled path indices across 3 resolutions)
        mr_sc_list, mr_mag_list = [], []
        for s_mag, t_mag in zip(stft_mags, target.stft_mags):
            if direct_aligned:
                t_min = min(len(s_mag), len(t_mag))
                sa, ta = s_mag[:t_min], t_mag[:t_min]
            else:
                si = np.clip(np.round(ii * (len(s_mag) - 1) / max(len(ms) - 1, 1)).astype(np.int64), 0, len(s_mag) - 1)
                tj = np.clip(np.round(jj * (len(t_mag) - 1) / max(len(mt) - 1, 1)).astype(np.int64), 0, len(t_mag) - 1)
                sa, ta = s_mag[si], t_mag[tj]
            sc = float(np.linalg.norm(ta - sa) / (np.linalg.norm(ta) + 1e-8))
            log_l1 = float(np.mean(np.abs(np.log(sa + 1e-5) - np.log(ta + 1e-5))))
            mr_sc_list.append(sc)
            mr_mag_list.append(log_l1)

        mr_stft_sc = float(np.mean(mr_sc_list))
        mr_stft_mag = float(np.mean(mr_mag_list))
        mr_stft_loss = mr_stft_sc + mr_stft_mag

        ltas_mean_l1_db = float(np.mean(np.abs(mel_mean - target.mel_mean)))
        ltas_std_l1_db = float(np.mean(np.abs(mel_std - target.mel_std)))
        band_delta = band_db - target.band_db  # signed: synth - target
        band_l1_db = float(np.mean(np.abs(band_delta)))

        # Direct frame-aligned Log-Mel L1 (meaningful when timing is aligned)
        t_min_mel = min(len(ms), len(mt))
        direct_mel_l1_db = float(np.mean(np.abs(ms[:t_min_mel] - mt[:t_min_mel]))) if t_min_mel > 0 else 20.0

        lpc_env_l1, lpc_sharp_err, _ = self._score_lpc_pair(lpc_s, target.lpc_env_db, ms, mt, ii, jj, str(target.praat["sex"]))
        src_t = target.gpu_src_stats or {}
        res: dict[str, Any] = {
            "sv_cos_raw": sv_cos_raw,
            "sv_cos_cm": sv_cos_cm,
            "sv_dist_cm": 1.0 - sv_cos_cm,
            "ecapa2_cos_raw": ecapa2_cos_raw,
            "ecapa2_cos_cm": ecapa2_cos_cm,
            "dtw_mel_l1_db": dtw_mel_l1_db,
            "direct_mel_l1_db": direct_mel_l1_db,
            "mr_stft_loss": mr_stft_loss,
            "mr_stft_sc": mr_stft_sc,
            "mr_stft_mag": mr_stft_mag,
            "ltas_mean_l1_db": ltas_mean_l1_db,
            "ltas_std_l1_db": ltas_std_l1_db,
            "band_l1_db": band_l1_db,
            "lpc_env_l1_db": lpc_env_l1,
            "lpc_sharp_err_db": lpc_sharp_err,
            "hnr_b1_synth": round(float(src_s.get("hnr_b1", 0.0)), 2),
            "hnr_b1_target": round(float(src_t.get("hnr_b1", 0.0)), 2),
            "band_signed_db": {PHYS_BANDS[k][0]: round(float(band_delta[k]), 3) for k in range(len(PHYS_BANDS))},
            "synth_band_db": {PHYS_BANDS[k][0]: round(float(band_db[k]), 3) for k in range(len(PHYS_BANDS))},
            "target_band_db": {PHYS_BANDS[k][0]: round(float(target.band_db[k]), 3) for k in range(len(PHYS_BANDS))},
            "mel_band_signed_db": [round(float(x), 3) for x in mel_band_signed],
        }
        for dk in ("env_p95_p15", "crest_db", "q1_q4_db", "h1h2_tail_lift", "h1h2_lo_minus_hi", "vsa_log2", "f2_std"):
            if dk in src_s:
                res[dk] = round(float(src_s[dk]), 3)
            if dk in src_t:
                res[f"{dk}_target"] = round(float(src_t[dk]), 3)

        if with_wavlm_layers and target.wavlm_l13 is not None and target.wavlm_l57 is not None:
            w16_cm = w16_cm_cache if w16_cm_cache is not None else channel_match_16k(norm, sr)
            l13_l, l57_l = self.wavlm_layer_features([w16_cm], batch_size=1)
            for key, s_feat, t_feat in [("wavlm_l13_dtw", l13_l[0], target.wavlm_l13), ("wavlm_l57_dtw", l57_l[0], target.wavlm_l57)]:
                cmat = 1.0 - np.matmul(s_feat, t_feat.T)
                wi, wj = _dtw_align_indices(cmat, band_ratio=0.30)
                res[key] = float(np.mean(cmat[wi, wj])) if len(wi) else 1.0

        if with_praat:
            sp = extract_praat_profile(norm, sr, sex_hint=target.praat["sex"])
            res["praat"] = {
                "f0_err_st": round(12.0 * math.log2(max(sp["f0_median"], 1.0) / max(target.praat["f0_median"], 1.0)), 3),
                "f0_iqr_synth": round(sp["f0_iqr_st"], 2),
                "f0_iqr_target": round(target.praat["f0_iqr_st"], 2),
                "f1_err_hz": round(sp["f1_med"] - target.praat["f1_med"], 1),
                "f2_err_hz": round(sp["f2_med"] - target.praat["f2_med"], 1),
                "f3_err_hz": round(sp["f3_med"] - target.praat["f3_med"], 1),
                "b1_synth": round(sp["b1_med"], 1),
                "b1_target": round(target.praat.get("b1_med", 100.0), 1),
                "b2_synth": round(sp["b2_med"], 1),
                "b2_target": round(target.praat.get("b2_med", 170.0), 1),
                "b3_synth": round(sp["b3_med"], 1),
                "b3_target": round(target.praat.get("b3_med", 240.0), 1),
                "h1h2_mean_err_db": round(sp["h1h2_mean"] - target.praat["h1h2_mean"], 2),
                "h1h2_std_synth": round(sp["h1h2_std"], 2),
                "h1h2_std_target": round(target.praat["h1h2_std"], 2),
                "hnr_synth": round(sp["hnr_mean"], 2),
                "hnr_target": round(target.praat["hnr_mean"], 2),
            }
        return res

    def _prep_audio_worker(self, p: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw, sr = load_mono(p)
        norm = active_rms_normalize(raw, sr)
        w24 = resample_audio(norm, sr, SR_SPEC)
        w24_trim = trim_active(w24, SR_SPEC, pad_s=0.03)
        w16_raw = resample_audio(norm, sr, SR_WAVLM)
        w16_cm = channel_match_16k(norm, sr)
        return w24_trim, w16_raw, w16_cm

    def _get_target_gpu(self, tgt: TargetCache) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        key = (tgt.utt_id, int(tgt.mel_db.shape[0]), int(round(float(tgt.sv_emb_cm[0]) * 1e6)))
        cached = self._tgt_gpu_cache.get(key)
        if cached is not None:
            return cached
        if len(self._tgt_gpu_cache) >= 128:
            self._tgt_gpu_cache.clear()
        mel_t = torch.from_numpy(np.ascontiguousarray(tgt.mel_db, dtype=np.float32)).to(self.device)
        l13_t = (
            torch.from_numpy(np.ascontiguousarray(tgt.wavlm_l13, dtype=np.float32)).to(self.device)
            if tgt.wavlm_l13 is not None
            else None
        )
        l57_t = (
            torch.from_numpy(np.ascontiguousarray(tgt.wavlm_l57, dtype=np.float32)).to(self.device)
            if tgt.wavlm_l57 is not None
            else None
        )
        self._tgt_gpu_cache[key] = (mel_t, l13_t, l57_t)
        return mel_t, l13_t, l57_t

    @staticmethod
    def _load_mono_f32(p: str | Path) -> tuple[np.ndarray, int]:
        arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return np.ascontiguousarray(arr.mean(axis=1), dtype=np.float32), int(sr)

    @torch.inference_mode()
    def _prep_batch_gpu(
        self, wav_paths: list[str | Path]
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[int], torch.Tensor | None, list[int] | None]:
        """Load raw WAVs in threads, then active-RMS norm + resample + 80-7800 Hz pink-floor on GPU (<5 ms)."""
        items = list(self._io_pool.map(self._load_mono_f32, wav_paths))
        n_b = len(items)
        sr_set = {sr for _, sr in items}
        if len(sr_set) != 1:
            # Fallback to mixed-SR CPU worker only when batch mixes sample rates
            prep_items = list(self._io_pool.map(self._prep_audio_worker, wav_paths))
            trimmed_t = [torch.from_numpy(np.ascontiguousarray(it[0], dtype=np.float32)).to(self.device) for it in prep_items]
            lens_16 = [len(it[2]) for it in prep_items]
            max_16 = max(lens_16)
            w16_cm_t = torch.zeros((n_b, max_16), device=self.device, dtype=torch.float32)
            w16_raw_t = torch.zeros((n_b, max_16), device=self.device, dtype=torch.float32)
            for i, it in enumerate(prep_items):
                w16_raw_t[i, : len(it[1])] = torch.from_numpy(it[1])
                w16_cm_t[i, : len(it[2])] = torch.from_numpy(it[2])
            return trimmed_t, w16_cm_t, lens_16, w16_raw_t, lens_16

        sr_in = items[0][1]
        raw_lens = [len(a) for a, _ in items]
        max_len = max(raw_lens)
        # Pad length to a clean multiple of 384 so 32k/48k -> 24k/16k FFT ratios are exact integers.
        l_pad = ((max_len + 383) // 384) * 384
        x_t = torch.zeros((n_b, l_pad), device=self.device, dtype=torch.float32)
        idx_t = torch.arange(l_pad, device=self.device)[None, :]
        len_t = torch.tensor(raw_lens, device=self.device, dtype=torch.long)[:, None]
        valid_mask = idx_t < len_t
        for i, (arr, _) in enumerate(items):
            x_t[i, : len(arr)] = torch.from_numpy(arr)

        # DC remove over valid samples only
        mean_val = (x_t.sum(dim=1, keepdim=True) / len_t.clamp_min(1).float())
        x_t = (x_t - mean_val) * valid_mask

        # Active speech mask & RMS at sr_in
        hop = max(1, int(round(sr_in * 0.01)))
        win = hop * 2
        n_fr = max(1, 1 + (max_len - win) // hop)
        fr_len = min(max_len, n_fr * hop + win)
        frames = x_t[:, :fr_len].unfold(1, win, hop) if fr_len >= win else x_t[:, :win].unsqueeze(1)
        rms_fr = torch.sqrt(frames.pow(2).mean(dim=2) + 1e-12)
        valid_fr = (torch.arange(frames.shape[1], device=self.device)[None, :] * hop + win) <= len_t
        rms_valid = torch.where(valid_fr, rms_fr, torch.zeros_like(rms_fr))
        peak_fr = torch.quantile(rms_valid, 0.98, dim=1, keepdim=True).clamp_min(1e-12)
        act_fr = valid_fr & (rms_fr >= peak_fr * (10.0 ** (-28.0 / 20.0)))
        has_act = act_fr.any(dim=1, keepdim=True)
        act_fr = torch.where(has_act, act_fr, valid_fr)

        # Sample-level active RMS via frame upsample (step=hop)
        act_samp = act_fr.repeat_interleave(hop, dim=1)[:, :max_len]
        if act_samp.shape[1] < l_pad:
            act_samp = F.pad(act_samp, (0, l_pad - act_samp.shape[1]))
        act_samp = act_samp & valid_mask
        act_cnt = act_samp.sum(dim=1, keepdim=True)
        rms_samp = torch.sqrt(
            (x_t.pow(2) * act_samp).sum(dim=1, keepdim=True) / act_cnt.clamp_min(1).float() + 1e-12
        )
        gain = (10.0 ** (TARGET_DBFS / 20.0)) / rms_samp.clamp_min(1e-7)
        x_norm = torch.clamp(x_t * torch.where(rms_samp >= 1e-7, gain, torch.ones_like(gain)), -0.99, 0.99) * valid_mask

        # Single rfft handles both 24 kHz spectral loss and 16 kHz WavLM (zero scipy overhead)
        spec_in = torch.fft.rfft(x_norm, dim=1)
        n_24 = (l_pad * SR_SPEC) // sr_in
        n_16 = (l_pad * SR_WAVLM) // sr_in

        if sr_in == SR_SPEC:
            y24_all = x_norm
        else:
            s24 = spec_in[:, : n_24 // 2 + 1].clone()
            nyq_24 = min(sr_in, SR_SPEC) * 0.48
            f24 = torch.fft.rfftfreq(n_24, d=1.0 / SR_SPEC, device=self.device)
            lp24 = torch.where(f24 > nyq_24, torch.zeros_like(f24), torch.ones_like(f24))
            y24_all = torch.fft.irfft(s24 * lp24[None, :], n=n_24, dim=1) * (n_24 / l_pad)

        if sr_in == SR_WAVLM:
            s16 = spec_in
            y16_raw_all = x_norm
        else:
            s16 = spec_in[:, : n_16 // 2 + 1]
            y16_raw_all = torch.fft.irfft(s16, n=n_16, dim=1) * (n_16 / l_pad)

        # Channel match: 80-7800 Hz bandpass in Fourier domain + cached pink noise
        f16 = torch.fft.rfftfreq(n_16, d=1.0 / SR_WAVLM, device=self.device)
        bp_w = torch.sigmoid((f16 - BAND_HZ[0]) / 12.0) * (1.0 - torch.sigmoid((f16 - BAND_HZ[1]) / 180.0))
        y16_cm_all = torch.fft.irfft(s16 * bp_w[None, :], n=n_16, dim=1) * (n_16 / l_pad)
        if self._pink_16k_gpu is None:
            p16, _ = _pink_floor(SR_WAVLM)
            self._pink_16k_gpu = torch.from_numpy(np.ascontiguousarray(p16, dtype=np.float32)).to(self.device)
        p_t = self._pink_16k_gpu
        len_16 = [max(1, int(round(rl * SR_WAVLM / sr_in))) for rl in raw_lens]
        max_16_valid = max(len_16)
        if max_16_valid <= p_t.numel():
            pink_slice = p_t[:max_16_valid]
        else:
            pink_slice = p_t.repeat((max_16_valid // p_t.numel()) + 1)[:max_16_valid]
        w16_cm_t = y16_cm_all[:, :max_16_valid] + pink_slice[None, :]
        idx16 = torch.arange(max_16_valid, device=self.device)[None, :]
        m16 = idx16 < torch.tensor(len_16, device=self.device)[:, None]
        w16_cm_t = w16_cm_t * m16

        # Extract per-item trimmed 24 kHz tensors
        pad_24 = int(round(0.03 * SR_SPEC))
        fr_idx_norm = torch.arange(act_fr.shape[1], device=self.device)
        trimmed_24k: list[torch.Tensor] = []
        for i in range(n_b):
            l24_i = max(1, int(round(raw_lens[i] * SR_SPEC / sr_in)))
            act_i = torch.nonzero(act_fr[i], as_tuple=False).flatten()
            if act_i.numel() > 0:
                t0 = float(act_i[0].item() * hop / sr_in)
                t1 = float((act_i[-1].item() * hop + win) / sr_in)
                s0 = max(0, int(round(t0 * SR_SPEC)) - pad_24)
                s1 = min(l24_i, int(round(t1 * SR_SPEC)) + pad_24)
            else:
                s0, s1 = 0, l24_i
            if s1 - s0 < int(0.15 * SR_SPEC):
                s0, s1 = 0, l24_i
            trimmed_24k.append(y24_all[i, s0:s1])

        w16_raw_t = y16_raw_all[:, :max_16_valid] * m16
        return trimmed_24k, w16_cm_t, len_16, w16_raw_t, len_16

    @torch.inference_mode()
    def _wavlm_forward_gpu(
        self,
        w16_t: torch.Tensor,
        lengths_16k: list[int],
        *,
        need_sv: bool = True,
        need_l13: bool = False,
    ) -> tuple[np.ndarray | None, list[np.ndarray] | None, list[np.ndarray] | None]:
        """Run WavLM-SV and/or WavLM-Base-Plus (L1-3 + L5-7 in one pass) directly on GPU tensors."""
        n_b, l_max = w16_t.shape
        idx = torch.arange(l_max, device=self.device)[None, :]
        len_t = torch.tensor(lengths_16k, device=self.device, dtype=torch.long)[:, None]
        attn = (idx < len_t).long()
        vals = w16_t * attn

        use_bf16 = self.device.type == "cuda"
        sv_out: np.ndarray | None = None
        l13_out: list[np.ndarray] | None = None
        l57_out: list[np.ndarray] | None = None
        if need_sv:
            sv_chunks = []
            for s0 in range(0, n_b, 12):
                sub_l = lengths_16k[s0 : s0 + 12]
                sub_max = max(sub_l)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    emb = self.sv_model(input_values=vals[s0 : s0 + 12, :sub_max], attention_mask=attn[s0 : s0 + 12, :sub_max]).embeddings
                sv_chunks.append(F.normalize(emb.float(), dim=-1).cpu().numpy())
            sv_out = np.concatenate(sv_chunks, axis=0)
        if need_l13:
            self.enable_wavlm_layers()
            assert self.wavlm_model is not None
            l13_out = []
            l57_out = []
            for s0 in range(0, n_b, 12):
                sub_l = lengths_16k[s0 : s0 + 12]
                sub_max = max(sub_l)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    hs = self.wavlm_model(
                        input_values=vals[s0 : s0 + 12, :sub_max],
                        attention_mask=attn[s0 : s0 + 12, :sub_max],
                        output_hidden_states=True,
                    ).hidden_states
                l13 = F.normalize(torch.stack([hs[1], hs[2], hs[3]], dim=0).mean(dim=0).float(), dim=-1).cpu().numpy()
                l57 = F.normalize(torch.stack([hs[5], hs[6], hs[7]], dim=0).mean(dim=0).float(), dim=-1).cpu().numpy()
                t_max = l13.shape[1]
                for bi, rl in enumerate(sub_l):
                    t_v = max(1, int(round(t_max * (rl / max(sub_max, 1)))))
                    l13_out.append(l13[bi, :t_v])
                    l57_out.append(l57[bi, :t_v])
        return sv_out, l13_out, l57_out

    @torch.inference_mode()
    def _gpu_source_stats_batch(self, trimmed_24k: list[torch.Tensor], sex_hints: list[str]) -> list[dict[str, float]]:
        """Single-tensor batched GPU Boersma-exact full + 3-band sub-band HNR (`0-1.5k / 1.5-4k / 4-8k`) & H1-H2."""
        win, hop, n_fft = self._hnr_win, self._hnr_hop, self._hnr_nfft
        fr_chunks: list[torch.Tensor] = []
        spans: list[tuple[int, int]] = []
        cur = 0
        for y in trimmed_24k:
            if y.numel() < win:
                spans.append((cur, cur))
            else:
                fr = y.unfold(0, win, hop)
                fr_chunks.append(fr)
                spans.append((cur, cur + fr.shape[0]))
                cur += fr.shape[0]
        default_row = {
            "f0_med": 185.0,
            "hnr_mean": 12.0,
            "hnr_b0": 13.0,
            "hnr_b1": 4.0,
            "hnr_b2": -2.0,
            "hnr_b3": -6.0,
            "h1h2_mean": 0.0,
            "h1h2_std": 3.5,
            "h1a1": 0.0,
            "h1a2": 8.0,
            "h1a3": 18.0,
            "env_p95_p15": 19.5,
            "crest_db": 18.0,
            "q1_q4_db": 6.0,
            "f0_iqr_st": 3.8,
            "f0_p90_p10_st": 6.8,
            "f0_drop_st": 3.8,
            "h1h2_tail_lift": 0.0,
            "h1h2_lo_minus_hi": 4.0,
            "h1a3_std": 9.5,
            "hnr_tail_drop": 1.0,
        }
        if not fr_chunks:
            return [dict(default_row) for _ in trimmed_24k]

        fr_all = torch.cat(fr_chunks, dim=0)  # [N_tot, 960]
        fr_en_all = fr_all.pow(2).mean(dim=1)
        spec_all = torch.fft.rfft(fr_all * self._hnr_hann[None, :], n=n_fft, dim=1)
        mag2_all = spec_all.real.pow(2) + spec_all.imag.pow(2)
        acf_all = torch.fft.irfft(mag2_all, n=n_fft, dim=1)
        # Boersma window normalization eliminates high-F0 female bias vs Praat
        r_full_all = (acf_all / acf_all[:, :1].clamp_min(1e-12)) / self._hnr_win_acf[None, :]
        # 3-band sub-band Boersma ACFs (evaluated at the full-band pitch lag tau*)
        sub_r_all: list[torch.Tensor] = []
        for bmask in self._hnr_sub_masks:
            s_acf = torch.fft.irfft(mag2_all * bmask[None, :], n=n_fft, dim=1)
            sub_r_all.append((s_acf / s_acf[:, :1].clamp_min(1e-12)) / self._hnr_win_acf[None, :])

        out: list[dict[str, float]] = []
        freqs = self._hnr_freqs
        for idx_u, ((s0, s1), sex) in enumerate(zip(spans, sex_hints)):
            if s1 - s0 < 3:
                out.append(dict(default_row))
                continue
            y_u = trimmed_24k[idx_u]
            y_abs = y_u.abs()
            y_act = y_u[y_abs > 1e-4]
            crest_db = (
                float((20.0 * torch.log10(y_abs.max().clamp_min(1e-6) / y_act.pow(2).mean().sqrt().clamp_min(1e-6))).item())
                if int(y_act.numel()) >= 16
                else 18.0
            )
            fr_en = fr_en_all[s0:s1]
            fr_db = 10.0 * torch.log10(fr_en.clamp_min(1e-12))
            pk98 = torch.quantile(fr_db, 0.98)
            act_m = fr_db >= (pk98 - 32.0)
            db_act = fr_db[act_m] if int(act_m.sum().item()) >= 6 else fr_db
            env_p95_p15 = float((torch.quantile(db_act, 0.95) - torch.quantile(db_act, 0.15)).item())
            med_db = torch.median(db_act)
            q_len = max(1, (s1 - s0) // 4)
            q1_s = fr_db[:q_len]
            q4_s = fr_db[3 * q_len :]
            q1_m = q1_s >= (pk98 - 35.0)
            q4_m = q4_s >= (pk98 - 35.0)
            q1_db = q1_s[q1_m].mean() if bool(q1_m.any().item()) else med_db
            q4_db = q4_s[q4_m].mean() if bool(q4_m.any().item()) else med_db
            q1_q4_db = float((q1_db - q4_db).item())

            thr = torch.quantile(fr_en, 0.90) * (10.0 ** (-22.0 / 10.0))
            lag_lo = int(round(SR_SPEC / (420.0 if sex == "female" else 260.0)))
            lag_hi = int(round(SR_SPEC / (110.0 if sex == "female" else 55.0)))
            r_slice = r_full_all[s0:s1, lag_lo : lag_hi + 1]
            r_max, lag_idx = r_slice.max(dim=1)
            voiced = (fr_en >= thr) & (r_max > 0.38) & (r_max < 0.998)
            if int(voiced.sum().item()) < 3:
                row_d = dict(default_row)
                row_d.update({"crest_db": crest_db, "env_p95_p15": env_p95_p15, "q1_q4_db": q1_q4_db})
                out.append(row_d)
                continue
            r_v = r_max[voiced].clamp(0.04, 0.996)
            hnr_fr = 10.0 * torch.log10(r_v / (1.0 - r_v))
            hnr_mean = float(hnr_fr.mean().item())
            tau_v = lag_lo + lag_idx[voiced]
            voiced_local = torch.nonzero(voiced, as_tuple=False).flatten()
            v_idx = voiced_local + s0
            u_v = voiced_local.float() / max(float((s1 - s0) - 1), 1.0)
            sub_hnrs = []
            for sr_all in sub_r_all:
                rb = sr_all[v_idx, tau_v].clamp(0.02, 0.994)
                sub_hnrs.append(float((10.0 * torch.log10(rb / (1.0 - rb))).mean().item()))

            f0_v = SR_SPEC / tau_v.float()
            f0_med_t = torch.median(f0_v)
            f0_st = 12.0 * torch.log2(f0_v / f0_med_t.clamp_min(40.0))
            f0_iqr_st = float((torch.quantile(f0_st, 0.75) - torch.quantile(f0_st, 0.25)).item())
            f0_p90_p10_st = float((torch.quantile(f0_st, 0.90) - torch.quantile(f0_st, 0.10)).item())
            q1_vm, q4_vm = (u_v < 0.25), (u_v >= 0.75)
            f0_drop_st = (
                float((torch.median(f0_st[q1_vm]) - torch.median(f0_st[q4_vm])).item())
                if (bool(q1_vm.any().item()) and bool(q4_vm.any().item()))
                else 0.0
            )
            hq1_m, hq4_m = (u_v < 0.35), (u_v > 0.72)
            hnr_tail_drop = (
                float((hnr_fr[hq1_m].mean() - hnr_fr[hq4_m].mean()).item())
                if (bool(hq1_m.any().item()) and bool(hq4_m.any().item()))
                else 1.0
            )

            mag_db = 10.0 * torch.log10(mag2_all[v_idx].clamp_min(1e-12))
            bw = torch.clamp(0.22 * f0_v, min=25.0)
            m1 = (freqs[None, :] >= (f0_v - bw)[:, None]) & (freqs[None, :] <= (f0_v + bw)[:, None])
            m2 = (freqs[None, :] >= (2.0 * f0_v - bw)[:, None]) & (freqs[None, :] <= (2.0 * f0_v + bw)[:, None])
            neg_inf = torch.full_like(mag_db, -1e4)
            h1 = torch.where(m1, mag_db, neg_inf).max(dim=1).values
            h2 = torch.where(m2, mag_db, neg_inf).max(dim=1).values
            valid_hh = (h1 > -5e3) & (h2 > -5e3)
            if int(valid_hh.sum().item()) >= 4:
                hh = h1[valid_hh] - h2[valid_hh]
                h1h2_m = float(hh.mean().item())
                h1h2_s = float(hh.std().item())
                u_hh = u_v[valid_hh]
                tail_hh = u_hh >= 0.72
                body_hh = u_hh <= 0.65
                h1h2_tail_lift = (
                    float((hh[tail_hh].mean() - hh[body_hh].mean()).item())
                    if (bool(tail_hh.any().item()) and bool(body_hh.any().item()))
                    else 0.0
                )
                en_hh = fr_en[voiced_local][valid_hh]
                q75, q25 = torch.quantile(en_hh, 0.75), torch.quantile(en_hh, 0.25)
                hi_hh, lo_hh = (en_hh >= q75), (en_hh <= q25)
                h1h2_lo_minus_hi = (
                    float((hh[lo_hh].mean() - hh[hi_hh].mean()).item())
                    if (bool(lo_hh.any().item()) and bool(hi_hh.any().item()))
                    else 0.0
                )
            else:
                h1h2_m, h1h2_s, h1h2_tail_lift, h1h2_lo_minus_hi = 0.0, 3.5, 0.0, 0.0
            # Hanson (1997) glottal spectral tilt: H1-A1 (F1 damping), H1-A2, H1-A3 (LF return phase T_a)
            sex_k = "female" if sex == "female" else "male"
            ma1, ma2, ma3 = self._tilt_masks[sex_k]
            a1 = mag_db[:, ma1].max(dim=1).values
            a2 = mag_db[:, ma2].max(dim=1).values
            a3 = mag_db[:, ma3].max(dim=1).values
            valid_h1 = h1 > -5e3
            if int(valid_h1.sum().item()) >= 4:
                h1v = h1[valid_h1]
                h1a3_fr = h1v - a3[valid_h1]
                h1a1 = float((h1v - a1[valid_h1]).mean().item())
                h1a2 = float((h1v - a2[valid_h1]).mean().item())
                h1a3 = float(h1a3_fr.mean().item())
                h1a3_std = float(h1a3_fr.std().item())
            else:
                h1a1, h1a2, h1a3, h1a3_std = 0.0, 8.0, 18.0, 9.5
            out.append(
                {
                    "f0_med": float(f0_med_t.item()),
                    "hnr_mean": hnr_mean,
                    "hnr_b0": sub_hnrs[0],
                    "hnr_b1": sub_hnrs[1],
                    "hnr_b2": sub_hnrs[2],
                    "hnr_b3": sub_hnrs[3],
                    "h1h2_mean": h1h2_m,
                    "h1h2_std": h1h2_s,
                    "h1a1": h1a1,
                    "h1a2": h1a2,
                    "h1a3": h1a3,
                    "env_p95_p15": env_p95_p15,
                    "crest_db": crest_db,
                    "q1_q4_db": q1_q4_db,
                    "f0_iqr_st": f0_iqr_st,
                    "f0_p90_p10_st": f0_p90_p10_st,
                    "f0_drop_st": f0_drop_st,
                    "h1h2_tail_lift": h1h2_tail_lift,
                    "h1h2_lo_minus_hi": h1h2_lo_minus_hi,
                    "h1a3_std": h1a3_std,
                    "hnr_tail_drop": hnr_tail_drop,
                }
            )
        return out

    @torch.inference_mode()
    def _gpu_lpc_env_batch(self, trimmed_24k: list[torch.Tensor]) -> list[np.ndarray]:
        """Single-tensor batched GPU 22-order Levinson-Durbin LPC envelope at 24 kHz (`0..12 kHz`, 1:1 with Mel)."""
        p = self._lpc_order
        win, hop = self._lpc_win, self._lpc_hop
        fr_chunks: list[torch.Tensor] = []
        spans: list[tuple[int, int]] = []
        cur = 0
        for y in trimmed_24k:
            if y.numel() < 64:
                spans.append((cur, cur))
                continue
            # Pre-emphasis (0.95) at 24 kHz + center-pad so frame k matches Mel frame k 1:1
            yp = torch.cat([y[:1], y[1:] - 0.95 * y[:-1]], dim=0)
            yp = F.pad(yp, (win // 2, win // 2))
            if yp.numel() < win:
                spans.append((cur, cur))
                continue
            fr = yp.unfold(0, win, hop)
            fr_chunks.append(fr)
            spans.append((cur, cur + fr.shape[0]))
            cur += fr.shape[0]
        if not fr_chunks:
            return [np.zeros((1, 257), dtype=np.float32) for _ in trimmed_24k]

        fr_all = torch.cat(fr_chunks, dim=0) * self._lpc_hann[None, :]  # [N_tot, 768]
        spec = torch.fft.rfft(fr_all, n=2048, dim=1)
        acf = torch.fft.irfft(spec.real.pow(2) + spec.imag.pow(2), n=2048, dim=1)[:, : p + 1]
        r = acf * self._lpc_lag_w[None, :]
        r0 = r[:, 0].clamp_min(1e-8)
        r = r / r0[:, None]
        r[:, 0] = 1.0 + 1e-4  # guaranteed positive-definite Toeplitz ridge

        n_tot = r.shape[0]
        a = torch.zeros((n_tot, p + 1), device=self.device, dtype=torch.float32)
        a[:, 0] = 1.0
        err = r[:, 0].clone()
        for k in range(1, p + 1):
            if k == 1:
                acc = r[:, 1]
            else:
                acc = r[:, k] + (a[:, 1:k] * torch.flip(r[:, 1:k], dims=(1,))).sum(dim=1)
            refl = (-acc / err.clamp_min(1e-7)).clamp(-0.992, 0.992)
            if k > 1:
                a_prev = a[:, 1:k].clone()
                a[:, 1:k] = a_prev + refl[:, None] * torch.flip(a_prev, dims=(1,))
            a[:, k] = refl
            err = (err * (1.0 - refl.pow(2))).clamp_min(1e-7)

        A_f = torch.fft.rfft(a, n=512, dim=1)  # [N_tot, 257], 0..12000 Hz
        env_db = (-20.0 * torch.log10(torch.abs(A_f).clamp_min(1e-4))).cpu().numpy()
        return [
            env_db[s0:s1] if s1 > s0 else np.zeros((1, 257), dtype=np.float32)
            for s0, s1 in spans
        ]

    def _score_lpc_pair(
        self,
        lpc_s: np.ndarray | None,
        lpc_t: np.ndarray | None,
        ms: np.ndarray,
        mt: np.ndarray,
        ii: np.ndarray,
        jj: np.ndarray,
        sex: str,
    ) -> tuple[float, float, float]:
        """Return `(lpc_env_l1_db, lpc_sharp_err_db, lpc_cent_err)` on DTW-aligned voiced frames."""
        if lpc_s is None or lpc_t is None or len(ii) < 4 or len(lpc_s) < 2 or len(lpc_t) < 2:
            return 0.0, 0.0, 0.0
        ms_a = ms[ii]
        mt_a = mt[jj]
        # Voiced speech mask: high low-mid energy (200-2500 Hz)
        e_t = np.mean(mt_a[:, 4:44], axis=1)
        e_s = np.mean(ms_a[:, 4:44], axis=1)
        v_mask = (e_t >= np.percentile(e_t, 88) - 16.0) & (e_s >= np.percentile(e_s, 88) - 18.0)
        if int(np.sum(v_mask)) < 4:
            return 0.0, 0.0, 0.0
        si = np.clip(ii[v_mask], 0, len(lpc_s) - 1)
        tj = np.clip(jj[v_mask], 0, len(lpc_t) - 1)
        es = lpc_s[si]
        et = lpc_t[tj]
        # Split LPC-22 envelope: 250-2500 Hz (F1-F2) + 2500-8000 Hz (F3-F6 hypopharyngeal/epilarynx speaker identity!)
        elo, ehi = self._lpc_env_lo, self._lpc_env_hi
        es_lo = es[:, elo] - np.mean(es[:, elo], axis=1, keepdims=True)
        et_lo = et[:, elo] - np.mean(et[:, elo], axis=1, keepdims=True)
        es_hi = es[:, ehi] - np.mean(es[:, ehi], axis=1, keepdims=True)
        et_hi = et[:, ehi] - np.mean(et[:, ehi], axis=1, keepdims=True)
        env_l1 = 0.45 * float(np.mean(np.abs(es_lo - et_lo))) + 0.65 * float(np.mean(np.abs(es_hi - et_hi)))
        # Separate F1 vs F2-F5 spectral peak sharpness: strongly penalize overly narrow F1 (hollow ringing B1)
        sex_k = "female" if sex == "female" else "male"
        sf1 = self._lpc_sharp_f1[sex_k]
        sh1_s = float(np.mean(np.std(es[:, sf1], axis=1)))
        sh1_t = float(np.mean(np.std(et[:, sf1], axis=1)))
        sharp_f1_err = abs(sh1_s - sh1_t) + 1.15 * max(0.0, sh1_s - sh1_t)
        shi = self._lpc_sharp_hi
        shi_s = float(np.mean(np.std(es[:, shi], axis=1)))
        shi_t = float(np.mean(np.std(et[:, shi], axis=1)))
        sharp_hi_err = abs(shi_s - shi_t) + 0.65 * max(0.0, shi_s - shi_t)
        sharp_err = 0.60 * sharp_f1_err + 0.50 * sharp_hi_err
        # Sex-adaptive F1-F5 formant peak log-frequency centroids on pitch-invariant 24 kHz LPC-22 envelope
        b_masks = self._lpc_band_masks[sex_k]
        log_hzs = self._lpc_log_hz[sex_k]
        c_errs = []
        for bm, lhz in zip(b_masks, log_hzs):
            ws = np.exp(0.32 * (es[:, bm] - np.max(es[:, bm], axis=1, keepdims=True)))
            wt = np.exp(0.32 * (et[:, bm] - np.max(et[:, bm], axis=1, keepdims=True)))
            cs_hz = np.sum(ws * lhz, axis=1) / (np.sum(ws, axis=1) + 1e-8)
            ct_hz = np.sum(wt * lhz, axis=1) / (np.sum(wt, axis=1) + 1e-8)
            c_errs.append(float(np.mean(np.abs(cs_hz - ct_hz))))
        cent_err = 0.90 * c_errs[0] + 1.45 * c_errs[1] + 1.25 * c_errs[2] + 0.95 * c_errs[3] + 0.75 * c_errs[4]
        return env_l1, sharp_err, cent_err

    def score_batch_fast(
        self,
        wav_paths: list[str | Path],
        targets: list[TargetCache],
        *,
        direct_aligned: bool = False,
        use_wavlm_l13: bool = False,
        use_praat: bool = False,
        fast_source_stats: bool = False,
        fast_sv: bool = False,
        utmos_scorer: PersistentUTMOS | None = None,
        utmos_floor: float = 3.50,
        utmos_weight: float = 0.0,
        utmos_floors: list[float] | None = None,
        mel_ceilings: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Fast batched evaluation: GPU audio prep + async UTMOS + CUDA WavLM + ECAPA2 + LPC-14 + 3-band Boersma HNR."""
        assert len(wav_paths) == len(targets)

        # 1. Start UTMOS daemon asynchronously FIRST so it overlaps with GPU prep + WavLM + ECAPA2!
        utmos_submitted = bool(utmos_scorer is not None and utmos_scorer.submit_wavs(wav_paths))
        praat_futures: list[Future[dict[str, Any]]] | None = None
        if use_praat:
            pool = self._get_praat_pool()
            praat_futures = [
                pool.submit(_praat_from_wav_worker, (str(p), str(tgt.praat["sex"])))
                for p, tgt in zip(wav_paths, targets)
            ]

        # 2. Load raw mono f32 in threads, then active-RMS norm + resample + channel-match + trim on GPU
        trimmed_24k_t, w16_cm_t, len_16, w16_raw_t, len_16_raw = self._prep_batch_gpu(wav_paths)

        # 3. GPU forward passes: WavLM-SV + ECAPA2 (2D+1D SV) + optional WavLM L1-3/L5-7 + 24 kHz STFT/Mel + LPC-14 + 4-band HNR & Tilt
        embs_cm, l13_feats, l57_feats = self._wavlm_forward_gpu(
            w16_cm_t, len_16, need_sv=True, need_l13=use_wavlm_l13
        )
        assert embs_cm is not None
        if fast_sv:
            embs_raw = embs_cm
        elif w16_raw_t is not None and len_16_raw is not None:
            embs_raw, _, _ = self._wavlm_forward_gpu(w16_raw_t, len_16_raw, need_sv=True, need_l13=False)
            assert embs_raw is not None
        else:
            prep_items = list(self._io_pool.map(self._prep_audio_worker, wav_paths))
            embs_raw = self.sv_embeddings([it[1] for it in prep_items], batch_size=32)

        use_ecapa2 = self.ecapa2_model is not None and all(t.ecapa2_emb_cm is not None for t in targets)
        ec2_cm = self._ecapa2_forward_gpu(w16_cm_t, len_16) if use_ecapa2 else None

        spec_batch = self.spectral_features_24k_batch(trimmed_24k_t, n_scales=2)
        lpc_batch = self._gpu_lpc_env_batch(trimmed_24k_t)
        gpu_src_stats = (
            self._gpu_source_stats_batch(trimmed_24k_t, [str(t.praat["sex"]) for t in targets])
            if (fast_source_stats and not use_praat)
            else None
        )

        # Compute Mel DTW cost matrices & WavLM L1-3 / L5-7 cosine cost matrices on GPU (zero 3D CPU broadcast)
        with torch.inference_mode():
            mel_costs: list[np.ndarray] = []
            l13_costs: list[np.ndarray | None] = []
            l57_costs: list[np.ndarray | None] = []
            inv_80 = 1.0 / 80.0
            for idx, tgt in enumerate(targets):
                tgt_mel_t, tgt_l13_t, tgt_l57_t = self._get_target_gpu(tgt)
                mel_s_t = spec_batch[idx][0]
                mc = (torch.cdist(mel_s_t, tgt_mel_t, p=1.0) * inv_80).cpu().numpy()
                mel_costs.append(mc)
                if l13_feats is not None and tgt_l13_t is not None:
                    s_l13_t = torch.from_numpy(np.ascontiguousarray(l13_feats[idx], dtype=np.float32)).to(self.device)
                    l13_costs.append((1.0 - torch.matmul(s_l13_t, tgt_l13_t.T)).cpu().numpy())
                else:
                    l13_costs.append(None)
                if l57_feats is not None and tgt_l57_t is not None:
                    s_l57_t = torch.from_numpy(np.ascontiguousarray(l57_feats[idx], dtype=np.float32)).to(self.device)
                    l57_costs.append((1.0 - torch.matmul(s_l57_t, tgt_l57_t.T)).cpu().numpy())
                else:
                    l57_costs.append(None)

        # 4. Collect overlapping ProcessPool Praat & GPU UTMOS results
        praat_list: list[dict[str, Any]] | None = [f.result() for f in praat_futures] if praat_futures is not None else None
        utmos_vals: list[float] = utmos_scorer.collect_scores() if (utmos_submitted and utmos_scorer is not None) else []

        # 5. Numba DTW alignment + modern multi-ruler loss aggregation
        results: list[dict[str, Any]] = []
        for idx, tgt in enumerate(targets):
            sv_cos_cm = float(np.dot(embs_cm[idx], tgt.sv_emb_cm))
            sv_cos_raw = sv_cos_cm if fast_sv else float(np.dot(embs_raw[idx], tgt.sv_emb_raw))
            ecapa2_cos_cm = (
                float(np.dot(ec2_cm[idx], tgt.ecapa2_emb_cm))
                if (ec2_cm is not None and tgt.ecapa2_emb_cm is not None)
                else 0.0
            )
            _, ms, mel_mean, mel_std, stft_mags, band_db = spec_batch[idx]
            mt = tgt.mel_db
            ii, jj = _dtw_align_indices(mel_costs[idx], band_ratio=0.30)
            dtw_mel = float(np.mean(np.abs(ms[ii] - mt[jj]))) if len(ii) else 20.0

            # Pitch-invariant 12 kHz LPC-14 vocal-tract envelope, bandwidth sharpness & sex-adaptive F1-F3 centroids
            lpc_env_l1, lpc_sharp_err, fmt_cent_err = self._score_lpc_pair(
                lpc_batch[idx], tgt.lpc_env_db, ms, mt, ii, jj, str(tgt.praat["sex"])
            )

            mr_loss = 0.0
            for s_mag, t_mag in zip(stft_mags[:2], tgt.stft_mags[:2]):
                if direct_aligned:
                    tmin = min(len(s_mag), len(t_mag))
                    sa, ta = s_mag[:tmin], t_mag[:tmin]
                else:
                    si = np.clip(np.round(ii * (len(s_mag) - 1) / max(len(ms) - 1, 1)).astype(np.int64), 0, len(s_mag) - 1)
                    tj = np.clip(np.round(jj * (len(t_mag) - 1) / max(len(mt) - 1, 1)).astype(np.int64), 0, len(t_mag) - 1)
                    sa, ta = s_mag[si], t_mag[tj]
                sc = float(np.linalg.norm(ta - sa) / (np.linalg.norm(ta) + 1e-8))
                lm = float(np.mean(np.abs(np.log(sa + 1e-5) - np.log(ta + 1e-5))))
                mr_loss += 0.5 * (sc + lm)

            ltas_mean = float(np.mean(np.abs(mel_mean - tgt.mel_mean)))
            ltas_std = float(np.mean(np.abs(mel_std - tgt.mel_std)))
            band_signed = band_db - tgt.band_db
            band_w = np.array([0.85, 1.10, 1.35, 1.00, 1.35, 1.45], dtype=np.float64)
            band_l1 = float(np.mean(band_w * np.abs(band_signed)))

            l13_dist = l57_dist = 0.0
            lc_mat = l13_costs[idx]
            if lc_mat is not None:
                wi, wj = _dtw_align_indices(lc_mat, band_ratio=0.30)
                l13_dist = float(np.mean(lc_mat[wi, wj])) if len(wi) else 1.0
            lc57_mat = l57_costs[idx]
            if lc57_mat is not None:
                w5i, w5j = _dtw_align_indices(lc57_mat, band_ratio=0.30)
                l57_dist = float(np.mean(lc57_mat[w5i, w5j])) if len(w5i) else 1.0

            f1_err = f2_err = f3_err = f2_abs_hz = hnr_err = h1h2_err = b1_hnr_err = tilt_err = dyn_err = 0.0
            if praat_list is not None:
                sp = praat_list[idx]
                f1_err = abs(math.log(max(sp["f1_med"], 150.0) / max(tgt.praat["f1_med"], 150.0)))
                f2_err = abs(math.log(max(sp["f2_med"], 400.0) / max(tgt.praat["f2_med"], 400.0)))
                f3_err = abs(math.log(max(sp["f3_med"], 1000.0) / max(tgt.praat["f3_med"], 1000.0)))
                f2_abs_hz = abs(sp["f2_med"] - tgt.praat["f2_med"])
                hnr_err = abs(sp["hnr_mean"] - tgt.praat["hnr_mean"]) / 6.0
                h1h2_err = (
                    abs(sp["h1h2_mean"] - tgt.praat["h1h2_mean"]) / 6.0
                    + 0.55 * abs(sp["h1h2_std"] - tgt.praat["h1h2_std"]) / 4.0
                )
            elif gpu_src_stats is not None:
                gs = gpu_src_stats[idx]
                enrich_src_stats(gs, lpc_batch[idx], ms, mel_std, str(tgt.praat["sex"]))
                gt = tgt.gpu_src_stats or tgt.praat
                b1_hnr_err = abs(gs["hnr_b1"] - gt.get("hnr_b1", gs["hnr_b1"]))
                b2_hnr_err = abs(gs["hnr_b2"] - gt.get("hnr_b2", gs["hnr_b2"]))
                hnr_err = (
                    0.45 * abs(gs["hnr_mean"] - gt["hnr_mean"]) / 6.0
                    + 0.25 * abs(gs["hnr_b0"] - gt.get("hnr_b0", gs["hnr_b0"])) / 6.0
                    + 0.70 * b1_hnr_err / 6.0
                    + 0.75 * b2_hnr_err / 6.0
                    + 0.35 * abs(gs["hnr_b3"] - gt.get("hnr_b3", gs["hnr_b3"])) / 6.0
                )
                h1h2_err = (
                    abs(gs["h1h2_mean"] - gt["h1h2_mean"]) / 6.0
                    + 0.45 * abs(gs["h1h2_std"] - gt["h1h2_std"]) / 4.0
                    + 0.75 * abs(gs["h1h2_tail_lift"] - gt.get("h1h2_tail_lift", gs["h1h2_tail_lift"])) / 3.0
                    + 0.45 * abs(gs["h1h2_lo_minus_hi"] - gt.get("h1h2_lo_minus_hi", gs["h1h2_lo_minus_hi"])) / 4.0
                )
                tilt_err = (
                    0.85 * abs(gs["h1a1"] - gt.get("h1a1", gs["h1a1"])) / 8.0
                    + 0.85 * abs(gs["h1a2"] - gt.get("h1a2", gs["h1a2"])) / 10.0
                    + 1.30 * abs(gs["h1a3"] - gt.get("h1a3", gs["h1a3"])) / 10.0
                    + 0.45 * abs(gs["h1a3_std"] - gt.get("h1a3_std", gs["h1a3_std"])) / 3.5
                )
                tgt_env_rng = gt.get("env_p95_p15", gs["env_p95_p15"])
                tgt_crest = gt.get("crest_db", gs["crest_db"])
                env_drop = max(0.0, (tgt_env_rng - 1.2) - gs["env_p95_p15"])
                crest_drop = max(0.0, (tgt_crest - 0.8) - gs["crest_db"])
                dyn_err = (
                    0.65 * abs(gs["env_p95_p15"] - tgt_env_rng) / 3.5
                    + 0.55 * abs(gs["crest_db"] - tgt_crest) / 2.2
                    + 0.50 * abs(gs["q1_q4_db"] - gt.get("q1_q4_db", gs["q1_q4_db"])) / 2.8
                    + 0.45 * abs(gs["f0_iqr_st"] - gt.get("f0_iqr_st", gs["f0_iqr_st"])) / 1.5
                    + 0.30 * abs(gs["f0_drop_st"] - gt.get("f0_drop_st", gs["f0_drop_st"])) / 2.5
                    + 0.55 * abs(gs["vsa_log2"] - gt.get("vsa_log2", gs["vsa_log2"])) / 0.045
                    + 0.45 * abs(gs["f2_std"] - gt.get("f2_std", gs["f2_std"])) / 110.0
                    + 0.35 * abs(gs["mel_hi_std"] - gt.get("mel_hi_std", gs["mel_hi_std"])) / 2.5
                    + 0.70 * ((env_drop / 3.0) ** 2)
                    + 0.65 * ((crest_drop / 2.0) ** 2)
                )

            utmos_val = utmos_vals[idx] if idx < len(utmos_vals) else 0.0
            eff_floor = utmos_floors[idx] if (utmos_floors is not None and idx < len(utmos_floors)) else utmos_floor
            u_drop = max(0.0, eff_floor - utmos_val)
            utmos_pen = (8.0 * u_drop + 28.0 * (u_drop ** 2) - utmos_weight * (utmos_val - eff_floor)) if utmos_vals else 0.0
            mel_over = max(0.0, dtw_mel - mel_ceilings[idx]) if (mel_ceilings is not None and idx < len(mel_ceilings)) else 0.0
            mel_guard_pen = 0.65 * mel_over + 0.80 * (mel_over ** 2)
            hf_drop_24 = max(0.0, -0.8 - float(band_signed[4]))
            hf_drop_48 = max(0.0, -0.8 - float(band_signed[5]))
            hf_over_24 = max(0.0, float(band_signed[4]) - 1.8)
            hf_over_48 = max(0.0, float(band_signed[5]) - 1.5)
            clarity_pen = (
                0.28 * (hf_drop_24 ** 1.5)
                + 0.34 * (hf_drop_48 ** 1.5)
                + 0.30 * (hf_over_24 ** 1.5)
                + 0.45 * (hf_over_48 ** 1.5)
            )

            sv_dist = (1.0 - sv_cos_cm) if fast_sv else (0.74 * (1.0 - sv_cos_cm) + 0.26 * (1.0 - sv_cos_raw))
            sv_term = (6.20 * sv_dist + 6.40 * (1.0 - ecapa2_cos_cm)) if ec2_cm is not None else (9.20 * sv_dist)
            total = (
                sv_term
                + 0.18 * dtw_mel
                + 0.24 * mr_loss
                + 0.12 * ltas_mean
                + 0.06 * ltas_std
                + 0.24 * band_l1
                + 0.32 * lpc_env_l1
                + 0.68 * lpc_sharp_err
                + 2.50 * fmt_cent_err
                + ((1.75 * l13_dist + 1.50 * l57_dist) if use_wavlm_l13 else 0.0)
                + ((1.10 * f1_err + 1.45 * f2_err + 1.25 * f3_err) if use_praat else 0.0)
                + ((1.35 * hnr_err + 1.05 * h1h2_err + 0.90 * tilt_err + 0.50 * dyn_err) if (use_praat or gpu_src_stats is not None) else 0.0)
                + utmos_pen
                + mel_guard_pen
                + clarity_pen
            )
            results.append(
                {
                    "loss": total,
                    "sv_cos_cm": sv_cos_cm,
                    "sv_cos_raw": sv_cos_raw,
                    "ecapa2_cos_cm": ecapa2_cos_cm,
                    "emb_cm": embs_cm[idx],
                    "emb_raw": embs_raw[idx],
                    "ecapa2_emb_cm": (ec2_cm[idx] if ec2_cm is not None else None),
                    "dtw_mel_l1_db": dtw_mel,
                    "mr_stft_loss": mr_loss,
                    "ltas_mean_l1_db": ltas_mean,
                    "band_l1_db": band_l1,
                    "band_signed": band_signed,
                    "wavlm_l13_dtw": l13_dist,
                    "wavlm_l57_dtw": l57_dist,
                    "lpc_env_l1": lpc_env_l1,
                    "lpc_sharp_err": lpc_sharp_err,
                    "fmt_cent_err": fmt_cent_err,
                    "f2_abs_err_hz": f2_abs_hz,
                    "hnr_err_db": hnr_err * 6.0,
                    "b1_hnr_err_db": b1_hnr_err,
                    "tilt_err": tilt_err,
                    "utmos": utmos_val,
                }
            )
        return results
