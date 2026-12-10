#!/usr/bin/env python3
"""First-principles wild/real-audio pure-physical voice inversion for CHIMERA.

Designed for arbitrary real-world audio (clean studio, close/far mic, telephone/laptop
bandpass, EQ tilt, room reverb, moderate noise, English & cross-lingual speech):
  1. Wild front-end preprocessing: active speech VAD, noise PSD estimation + gentle Wiener
     denoising (only when SNR < 26 dB), and channel bandwidth/tilt/reverb diagnosis.
  2. First-principles acoustic invariant extraction: octave-safe dual-pass F0, vocalic-core
     formants (F1-F4, B1-B3), Fitch VTL, joint F0+VTL/F3/F4 sex classifier, Iseli-Shue-Alwan
     (2007) formant-corrected glottal source metrics (H1*-H2*, H1*-A1*, H1*-A3*), Cepstral
     Peak Prominence (CPP), 4-band sub-band HNR, and tilt-removed 24 kHz LPC-22 shape.
  3. Analytical Physical Anchoring (`analytical_physical_anchor`): solves regularized weighted
     least-squares against empirical Wave 3.2b engine sensitivity Jacobians so tract length,
     pharynx/oral balance, glottal closure/breathiness, and vowel dispersion start physically
     anchored with zero synthetic-to-real domain shift.
  4. Channel-compensated surrogate projection + multi-round real-engine closed-loop CMA-ES
     optimization (`fast` ~2.5-4s with 1 parallel engine verification batch + exact F0 lock;
     `refine` ~14-24s with multi-round Tract + Glottis/Walls + Joint Polish CMA-ES).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
import scipy.ndimage
import scipy.signal
import soundfile as sf
import torch
import torch.nn.functional as F

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from cmaes import CMAES
from param_space import (
    CLEAN_GLOTTAL_KEYS,
    LASER_ALL_KEYS,
    MUFFLE_RISK_KEYS,
    PROSODY_KEYS,
    TRACT_KEYS,
    V5_AFFINE_KEYS,
    V5_COSINE_KEYS,
    WALL_DAMP_KEYS,
    all_specs,
    default_u,
    profile_to_u,
    u_to_profile,
    u_to_z,
    z_to_u,
)
from predict_profile import (
    FEAT_DIM_V8,
    _load_encoder_cached,
    _load_surrogate_cached,
    _targets_avg_feature,
    lpc_env_64_from_frames,
    predict_profile_from_targets,
    unpack_feature_v8,
)
from tts_losses import (
    BAND_HZ,
    SR_SPEC,
    SR_WAVLM,
    ModernTTSLossEngine,
    PersistentUTMOS,
    TargetCache,
    active_rms_normalize,
    channel_match_16k,
    load_mono,
    resample_audio,
    trim_active,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CALIB_CACHE_PATH = Path(__file__).resolve().parent / "wave32b_anchor_cal.json"
DEFAULT_WILD_ENCODER = REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9_wild.pt"

FAST_PROBE_TEXT = "The birch canoe slid on the smooth planks."
REFINE_PROBES = (
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
)
# Strictly disjoint from eval_wild_clone.py TEST_SENTENCES so held-out evaluation has zero leakage
FINAL_VERIFY_PROBES = (
    "It's easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
)

# Anchor keys used for empirical Wave 3.2b physical sensitivity calibration
ANCHOR_KNOB_KEYS: tuple[str, ...] = (
    "pharynxScale",
    "oralScale",
    "larynxOffset",
    "epilarynx",
    "rootOffset",
    "pharynxAreaScale",
    "oralAreaScale",
    "lipAreaScale",
    "oralAreaTaper",
    "fossaScale",
    "fossaAreaScale",
    "oqDelta",
    "tension",
    "skew2",
    "openSkew",
    "brightness",
    "breathiness",
    "chinkScale",
    "sheenScale",
    "openAspiration",
    "zipperWedgeMs",
    "returnFilletMs",
    "pharynxWallR",
    "oralWallR",
    "mucosaR",
    "lipRadiation",
    "lipBaffle",
    "vowelTbXx",
    "vowelTbYy",
    "vowelTbXShift",
    "vowelTbYShift",
    "vowelSpace",
)

ANCHOR_METRIC_KEYS: tuple[str, ...] = (
    "log_f1",
    "log_f2",
    "log_f3",
    "log_f4",
    "log_vtl",
    "h1h2_star",
    "h1a1_star",
    "h1a3_star",
    "cpp_db",
    "hnr_b0",
    "hnr_b1",
    "hnr_b2",
    "b1_med",
    "log_f1_std",
    "log_f2_std",
    "vsa_log2",
)

# Neutral reference speech octave-band spectral profile relative to 500-1000 Hz (dB)
_NEUTRAL_BAND_CENTERS = np.array([150.0, 350.0, 750.0, 1450.0, 2900.0, 5600.0, 9000.0], dtype=np.float64)
_NEUTRAL_SPEECH_DB = np.array([-3.0, 2.0, 0.0, -5.5, -11.5, -18.5, -26.0], dtype=np.float64)


@dataclass
class ChannelProfile:
    est_snr_db: float
    low_cut_hz: float
    high_cut_hz: float
    tilt_db_oct: float
    tilt_delta_db_oct: float
    est_reverb: float
    has_channel_color: bool
    band_rel_db: np.ndarray
    channel_tags: list[str] = field(default_factory=list)
    eq_fir_24k: np.ndarray | None = None

    @property
    def note(self) -> str:
        if not self.channel_tags:
            return "clean"
        return "+".join(self.channel_tags[:3])


@dataclass
class WildAcousticStats:
    sex: str
    sex_score: float
    f0_med: float
    f0_iqr_st: float
    f0_p90_p10_st: float
    f0_drop_st: float
    f1_med: float
    f2_med: float
    f3_med: float
    f4_med: float
    b1_med: float
    b2_med: float
    b3_med: float
    f1_std: float
    f2_std: float
    vsa_log2: float
    vtl_cm: float
    h1h2_star: float
    h1a1_star: float
    h1a2_star: float
    h1a3_star: float
    h1h2_raw: float
    cpp_db: float
    hnr_mean: float
    hnr_b0: float
    hnr_b1: float
    hnr_b2: float
    hnr_b3: float
    voiced_lpc_env: np.ndarray
    voiced_lpc_notilt: np.ndarray
    n_vocalic_frames: int
    syl_rate: float = 4.2
    f1_p15: float = 360.0
    f1_p85: float = 680.0
    f2_p15: float = 1080.0
    f2_p85: float = 2020.0
    energy_dyn_db: float = 11.5
    tail_h1h2_delta: float = 0.0
    tail_cpp_drop: float = 0.0

    def metric_vector(self) -> np.ndarray:
        return np.array(
            [
                math.log(max(self.f1_med, 150.0)),
                math.log(max(self.f2_med, 450.0)),
                math.log(max(self.f3_med, 1200.0)),
                math.log(max(self.f4_med, 2000.0)),
                math.log(max(self.vtl_cm, 9.0)),
                self.h1h2_star,
                self.h1a1_star,
                self.h1a3_star,
                self.cpp_db,
                self.hnr_b0,
                self.hnr_b1,
                self.hnr_b2,
                self.b1_med,
                math.log(max(self.f1_std, 18.0)),
                math.log(max(self.f2_std, 60.0)),
                self.vsa_log2,
            ],
            dtype=np.float64,
        )


def _wiener_denoise_light(x: np.ndarray, sr: int, noise_psd: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Gentle spectral Wiener denoiser used strictly when SNR < 26 dB."""
    win = np.hanning(n_fft).astype(np.float64)
    n_pad = n_fft
    xp = np.pad(x, (n_pad, n_pad))
    n_fr = 1 + (len(xp) - n_fft) // hop
    if n_fr < 4:
        return x
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop] * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    pwr = spec.real ** 2 + spec.imag ** 2
    # Light 3x3 smoothing in time-freq for low musical noise
    gain = np.maximum(0.20, (pwr - 0.85 * noise_psd[None, :]) / (pwr + 1e-12))
    gain = scipy.ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")
    spec_out = spec * gain
    frames_out = np.fft.irfft(spec_out, n=n_fft, axis=1) * win[None, :]
    out = np.zeros(len(xp), dtype=np.float64)
    wsum = np.zeros(len(xp), dtype=np.float64)
    win2 = win ** 2
    for i in range(len(frames_out)):
        s0 = i * hop
        out[s0 : s0 + n_fft] += frames_out[i]
        wsum[s0 : s0 + n_fft] += win2
    out /= np.maximum(wsum, 1e-8)
    return out[n_pad : n_pad + len(x)]


def preprocess_wild_audio(x_in: np.ndarray, sr: int, max_sec: float = 15.0) -> tuple[np.ndarray, np.ndarray, ChannelProfile]:
    """VAD-trim active speech, diagnose channel/noise/reverb, and produce clean analysis audio (48 kHz)."""
    x = np.asarray(x_in, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 48000:
        x = resample_audio(x, sr, 48000).astype(np.float64)
        sr = 48000
    x = x - float(np.mean(x))
    sos_hp = scipy.signal.butter(4, 55.0, btype="highpass", fs=sr, output="sos")
    x = scipy.signal.sosfiltfilt(sos_hp, x)

    # Frame energy & speech-band energy ratio (10 ms hop, 25 ms win)
    hop = 480
    win = 1200
    if len(x) < win * 3:
        x_norm = active_rms_normalize(x, sr)
        ch = ChannelProfile(35.0, 70.0, 10500.0, -4.5, 0.0, 0.0, False, np.zeros(7), [])
        return x_norm, x_norm, ch

    n_fr = 1 + (len(x) - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    sos_sb = scipy.signal.butter(3, [110.0, 3200.0], btype="bandpass", fs=sr, output="sos")
    x_sb = scipy.signal.sosfiltfilt(sos_sb, x)
    frames_sb = np.lib.stride_tricks.sliding_window_view(x_sb, win)[::hop]
    rms_sb = np.sqrt(np.mean(frames_sb ** 2, axis=1) + 1e-12)

    p95 = float(np.percentile(rms_sb, 95))
    p15 = float(np.percentile(rms_sb, 15))
    thr = max(p15 * 2.2, p95 * 0.055)
    act = rms_sb >= thr

    # Bridge short gaps <= 350 ms (35 frames) and drop tiny isolated clicks < 70 ms
    gap_max = 35
    act_filled = act.copy()
    i = 0
    while i < len(act_filled):
        if not act_filled[i]:
            j = i
            while j < len(act_filled) and not act_filled[j]:
                j += 1
            if i > 0 and j < len(act_filled) and (j - i) <= gap_max:
                act_filled[i:j] = True
            i = j
        else:
            i += 1

    # Gather contiguous speech islands >= 80 ms, keeping up to max_sec
    chunks: list[np.ndarray] = []
    tot_samples = 0
    max_samples = int(max_sec * sr)
    pad_s = int(0.04 * sr)
    i = 0
    while i < len(act_filled) and tot_samples < max_samples:
        if act_filled[i]:
            j = i
            while j < len(act_filled) and act_filled[j]:
                j += 1
            if (j - i) >= 7:
                s0 = max(0, i * hop - pad_s)
                s1 = min(len(x), j * hop + win + pad_s)
                if chunks and s0 < chunks[-1].shape[0]:  # safeguard
                    pass
                seg = x[s0:s1]
                if tot_samples + len(seg) > max_samples:
                    seg = seg[: max_samples - tot_samples]
                if len(seg) > int(0.08 * sr):
                    chunks.append(seg)
                    tot_samples += len(seg)
            i = j
        else:
            i += 1

    if chunks:
        # Short crossfade/silence bridge (30 ms) between disjoint active islands
        bridge = np.zeros(int(0.03 * sr), dtype=np.float64)
        joined: list[np.ndarray] = []
        for idx, c in enumerate(chunks):
            if idx > 0:
                joined.append(bridge)
            joined.append(c)
        x_act = np.concatenate(joined, axis=0)
    else:
        x_act = x[:max_samples]

    x_act = active_rms_normalize(x_act, sr)

    # Estimate noise floor from quietest 10% frames of original signal
    n_fft_w = 1024
    hop_w = 256
    x_24 = resample_audio(x, sr, SR_SPEC).astype(np.float64)
    fr_24 = np.lib.stride_tricks.sliding_window_view(x_24, n_fft_w)[::hop_w]
    rms_24 = np.sqrt(np.mean(fr_24 ** 2, axis=1) + 1e-12)
    quiet_thr = float(np.percentile(rms_24, 10))
    quiet_m = rms_24 <= max(quiet_thr, 1e-7)
    win_w = np.hanning(n_fft_w)
    spec_q = np.fft.rfft(fr_24[quiet_m] * win_w[None, :], n=n_fft_w, axis=1)
    noise_psd_24 = np.median(spec_q.real ** 2 + spec_q.imag ** 2, axis=0) + 1e-12
    speech_p92 = float(np.percentile(rms_24, 92))
    noise_p08 = float(np.percentile(rms_24, 8))
    est_snr_db = float(20.0 * math.log10(max(speech_p92, 1e-7) / max(noise_p08, 1e-7)))
    # Clamp sanity (synthetic clean has huge silence contrast)
    est_snr_db = min(max(est_snr_db, 4.0), 60.0)

    x_act_24 = resample_audio(x_act, sr, SR_SPEC).astype(np.float64)
    if est_snr_db < 19.5:
        x_clean_24 = _wiener_denoise_light(x_act_24, SR_SPEC, noise_psd_24, n_fft=n_fft_w, hop=hop_w)
        x_clean = active_rms_normalize(resample_audio(x_clean_24, SR_SPEC, sr).astype(np.float64), sr)
    else:
        x_clean = x_act
        x_clean_24 = x_act_24

    # Channel spectrum diagnosis across active speech AND high-ZCR fricative frames (prevents false
    # "narrowband" triggers on clean wideband voices whose vocalic frames naturally roll off at -12 dB/oct!)
    fr_c = np.lib.stride_tricks.sliding_window_view(x_clean_24, n_fft_w)[::hop_w]
    rms_c = np.sqrt(np.mean(fr_c ** 2, axis=1) + 1e-12)
    zcr_c = np.mean(np.abs(np.diff(np.signbit(fr_c), axis=1)), axis=1)
    speech_m = rms_c >= float(np.percentile(rms_c, 45))
    hiz_m = (rms_c >= float(np.percentile(rms_c, 30))) & (zcr_c >= 0.12)
    if int(np.sum(speech_m)) < 4:
        speech_m = rms_c >= float(np.percentile(rms_c, 25))
    if int(np.sum(hiz_m)) < 3:
        hiz_m = speech_m
    spec_s = np.fft.rfft(fr_c[speech_m] * win_w[None, :], n=n_fft_w, axis=1)
    spec_hz = np.fft.rfft(fr_c[hiz_m] * win_w[None, :], n=n_fft_w, axis=1)
    ltas_pwr = np.mean(spec_s.real ** 2 + spec_s.imag ** 2, axis=0)
    hiz_pwr = np.mean(spec_hz.real ** 2 + spec_hz.imag ** 2, axis=0)
    freqs_24 = np.fft.rfftfreq(n_fft_w, d=1.0 / SR_SPEC)
    band_edges = [(80.0, 220.0), (220.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 7500.0), (7500.0, 11000.0)]
    band_db = np.zeros(len(band_edges), dtype=np.float64)
    hiz_db = np.zeros(len(band_edges), dtype=np.float64)
    for bi, (f0_b, f1_b) in enumerate(band_edges):
        bm = (freqs_24 >= f0_b) & (freqs_24 < f1_b)
        p_b = float(np.mean(ltas_pwr[bm])) if np.any(bm) else 1e-12
        p_h = float(np.mean(hiz_pwr[bm])) if np.any(bm) else 1e-12
        band_db[bi] = 10.0 * math.log10(max(p_b, 1e-14))
        hiz_db[bi] = 10.0 * math.log10(max(p_h, 1e-14))
    band_rel_db = band_db - band_db[2]  # relative to 500-1000 Hz anchor
    hiz_rel_db = hiz_db - hiz_db[2]

    low_cut_hz = 220.0 if (band_rel_db[0] - band_rel_db[1]) < -18.5 else 70.0
    if (hiz_rel_db[5] < -17.0 and band_rel_db[5] < -35.0) or (hiz_rel_db[5] < -22.0):
        high_cut_hz = 3600.0
    elif (hiz_rel_db[6] < -18.0 and band_rel_db[6] < -36.0) or (hiz_rel_db[5] < -14.0 and band_rel_db[5] < -32.0):
        high_cut_hz = 5200.0
    elif band_rel_db[6] < -36.0 and hiz_rel_db[6] < -12.0:
        high_cut_hz = 7200.0
    else:
        high_cut_hz = 10800.0

    # Linear spectral tilt in dB/oct across 250..min(4500, 0.9*high_cut_hz)
    f_hi_tilt = min(4500.0, 0.9 * high_cut_hz)
    tm = (freqs_24 >= 250.0) & (freqs_24 <= max(1200.0, f_hi_tilt))
    if np.sum(tm) >= 6:
        lx = np.log2(freqs_24[tm])
        ly = 10.0 * np.log10(np.maximum(ltas_pwr[tm], 1e-14))
        slope, _ = np.polyfit(lx, ly, 1)
        tilt_db_oct = float(slope)
    else:
        tilt_db_oct = -6.5
    tilt_delta = tilt_db_oct - (-6.5)

    # Reverb index: ratio of median valley floor to 90th-percentile envelope inside active speech
    fr_db = 20.0 * np.log10(np.maximum(rms_c, 1e-7))
    dyn_range_db = float(np.percentile(fr_db, 90) - np.percentile(fr_db, 20))
    # Clean dry speech has ~20-29 dB frame range; heavy reverb + noise compresses valleys
    est_reverb = float(np.clip((17.8 - dyn_range_db) / 8.0, 0.0, 1.0))

    tags: list[str] = []
    if est_snr_db < 19.5:
        tags.append(f"snr{round(est_snr_db)}dB")
    if high_cut_hz <= 4200.0:
        tags.append("narrowband")
    elif high_cut_hz <= 6000.0:
        tags.append("rolloff")
    if low_cut_hz >= 180.0:
        tags.append("hpf")
    if tilt_delta > 3.6:
        tags.append("bright-eq")
    elif tilt_delta < -3.6:
        tags.append("warm-eq")
    if est_reverb > 0.35:
        tags.append("reverb")

    has_color = bool(high_cut_hz < 6500.0 or low_cut_hz > 150.0 or abs(tilt_delta) > 3.6 or est_reverb > 0.35 or est_snr_db < 19.5)

    # Build smooth 65-tap FIR filter mimicking genuine channel EQ & bandlimit
    eq_fir_24k: np.ndarray | None = None
    if high_cut_hz < 7500.0 or low_cut_hz > 150.0 or abs(tilt_delta) > 3.4:
        # Deviation relative to standard speech band shape (clamped to [-22, +14] dB for stability)
        dev_db = np.clip(band_rel_db - _NEUTRAL_SPEECH_DB, -24.0, 14.0)
        # Preserve vocalic 500-2000 Hz shape so we don't erase formant energy differences
        dev_db[2] *= 0.25
        grid_f = np.linspace(0.0, SR_SPEC * 0.5, 129)
        interp_db = np.interp(grid_f, _NEUTRAL_BAND_CENTERS, dev_db)
        mag = 10.0 ** (interp_db / 20.0)
        mag[0] *= 0.25 if low_cut_hz > 150.0 else 0.85
        eq_fir_24k = scipy.signal.firwin2(65, grid_f / (SR_SPEC * 0.5), mag).astype(np.float32)

    ch = ChannelProfile(
        est_snr_db=round(est_snr_db, 2),
        low_cut_hz=low_cut_hz,
        high_cut_hz=high_cut_hz,
        tilt_db_oct=round(tilt_db_oct, 2),
        tilt_delta_db_oct=round(tilt_delta, 2),
        est_reverb=round(est_reverb, 3),
        has_channel_color=has_color,
        band_rel_db=band_rel_db,
        channel_tags=tags,
        eq_fir_24k=eq_fir_24k,
    )
    return x_act, x_clean, ch


def _iseli_formant_gain_db(f_hz: float, fi_hz: float, bi_hz: float, fs: float) -> float:
    """Iseli, Shue & Alwan (2007) single-formant amplitude boost (dB) relative to DC."""
    if not (np.isfinite(fi_hz) and np.isfinite(bi_hz) and fi_hz > 50.0 and bi_hz > 10.0):
        return 0.0
    r = math.exp(-math.pi * bi_hz / fs)
    omega_i = 2.0 * math.pi * fi_hz / fs
    omega = 2.0 * math.pi * f_hz / fs
    num = (1.0 - 2.0 * r * math.cos(omega_i) + r * r) ** 2
    den = (1.0 - 2.0 * r * math.cos(omega - omega_i) + r * r) * (1.0 - 2.0 * r * math.cos(omega + omega_i) + r * r)
    return 10.0 * math.log10(max(num, 1e-12) / max(den, 1e-12))


def _octave_clean_f0(freqs: np.ndarray, strength: np.ndarray) -> tuple[float, np.ndarray]:
    """Resolve pitch octave errors using weighted log2-F0 kernel density mode."""
    voiced = freqs > 0.0
    if int(np.sum(voiced)) < 4:
        return 140.0, voiced
    vf = freqs[voiced]
    vs = np.maximum(strength[voiced], 0.05)
    lf = np.log2(vf)
    grid = np.linspace(math.log2(55.0), math.log2(400.0), 180)
    bw = 0.22
    dens = np.sum(vs[:, None] * np.exp(-0.5 * ((lf[:, None] - grid[None, :]) / bw) ** 2), axis=0)
    mode_f0 = 2.0 ** float(grid[int(np.argmax(dens))])

    # Fix isolated ±1 octave errors near the dominant mode
    fixed = freqs.copy()
    for idx in np.flatnonzero(voiced):
        f = fixed[idx]
        if f > 1.72 * mode_f0 and abs(math.log2((0.5 * f) / mode_f0)) < 0.35:
            fixed[idx] = 0.5 * f
        elif f < 0.58 * mode_f0 and abs(math.log2((2.0 * f) / mode_f0)) < 0.35:
            fixed[idx] = 2.0 * f
    v_f = fixed[voiced]
    # Recompute median within ±9 semitones of mode
    keep = np.abs(12.0 * np.log2(np.maximum(v_f, 1.0) / max(mode_f0, 1.0))) < 8.5
    med = float(np.median(v_f[keep])) if int(np.sum(keep)) >= 3 else float(np.median(v_f))
    return med, voiced


def _estimate_syllable_rate_24k(x_24: np.ndarray, sr: int = SR_SPEC) -> float:
    """Language-agnostic articulation rate (syllable nuclei / active second) via de Jong-Wempe envelope peaks."""
    if len(x_24) < int(0.45 * sr):
        return 4.2
    sos = scipy.signal.butter(3, [250.0, 2800.0], btype="bandpass", fs=sr, output="sos")
    xb = scipy.signal.sosfiltfilt(sos, x_24)
    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    if len(xb) <= win + hop * 4:
        return 4.2
    fr = np.lib.stride_tricks.sliding_window_view(xb, win)[::hop]
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    env_sm = scipy.ndimage.gaussian_filter1d(env_db, sigma=2.2)
    p90 = float(np.percentile(env_sm, 90))
    act = env_sm >= (p90 - 22.0)
    # Bridge intra-word stop closures <= 160 ms (16 frames)
    act_b = act.copy()
    i = 0
    while i < len(act_b):
        if not act_b[i]:
            j = i
            while j < len(act_b) and not act_b[j]:
                j += 1
            if i > 0 and j < len(act_b) and (j - i) <= 16:
                act_b[i:j] = True
            i = j
        else:
            i += 1
    active_sec = float(np.sum(act_b)) * (hop / sr)
    if active_sec < 0.35:
        return 4.2
    peaks, _ = scipy.signal.find_peaks(env_sm, distance=11, prominence=2.5, height=p90 - 16.0)
    rate = float(len(peaks)) / active_sec
    return float(np.clip(rate, 2.1, 7.8))


def analyze_wild_acoustics(
    x_clean: np.ndarray,
    sr: int,
    channel: ChannelProfile | None = None,
    sex_hint: str | None = None,
    *,
    fast_candidate_mode: bool = False,
    skip_lpc_hnr: bool = False,
) -> WildAcousticStats:
    """Extract channel-robust physical invariants from preprocessed clean speech."""
    x_24 = resample_audio(x_clean, sr, SR_SPEC).astype(np.float64) if sr != SR_SPEC else np.asarray(x_clean, dtype=np.float64)
    snd = parselmouth.Sound(x_24, sampling_frequency=float(SR_SPEC))

    win_n = 768  # 32 ms @ 24 kHz
    hann = np.hanning(win_n)
    n_fft = 4096
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR_SPEC)

    if fast_candidate_mode and sex_hint in ("male", "female"):
        det_sex = sex_hint
        sex_score = 1.5 if det_sex == "female" else -1.5
    else:
        # Pass 1 broad pitch + octave stabilization
        p0 = snd.to_pitch_cc(time_step=0.01, pitch_floor=55.0, pitch_ceiling=420.0)
        f_raw = p0.selected_array["frequency"]
        s_raw = p0.selected_array["strength"]
        f0_init, v_mask = _octave_clean_f0(f_raw, s_raw)
        times = p0.xs()
        v_indices = np.flatnonzero(v_mask)
        if len(v_indices) < 4:
            det_sex = sex_hint if sex_hint in ("male", "female") else ("female" if f0_init >= 155.0 else "male")
            return WildAcousticStats(
                sex=det_sex, sex_score=0.0, f0_med=f0_init, f0_iqr_st=3.2, f0_p90_p10_st=6.0, f0_drop_st=2.5,
                f1_med=500.0 if det_sex == "male" else 560.0,
                f2_med=1450.0 if det_sex == "male" else 1680.0,
                f3_med=2480.0 if det_sex == "male" else 2840.0,
                f4_med=3500.0 if det_sex == "male" else 4020.0,
                b1_med=95.0, b2_med=155.0, b3_med=240.0,
                f1_std=95.0, f2_std=380.0, vsa_log2=0.14,
                vtl_cm=16.8 if det_sex == "male" else 14.6,
                h1h2_star=0.0, h1a1_star=2.0, h1a2_star=10.0, h1a3_star=20.0, h1h2_raw=1.0,
                cpp_db=14.0, hnr_mean=12.0, hnr_b0=12.0, hnr_b1=3.0, hnr_b2=-2.0, hnr_b3=-5.0,
                voiced_lpc_env=np.zeros(257, dtype=np.float32),
                voiced_lpc_notilt=np.zeros(257, dtype=np.float32),
                n_vocalic_frames=0,
            )

        v_rms = []
        v_zcr = []
        for idx in v_indices:
            c = int(round(float(times[idx]) * SR_SPEC))
            s0 = max(0, min(len(x_24) - win_n, c - win_n // 2))
            seg = x_24[s0 : s0 + win_n]
            v_rms.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
            v_zcr.append(float(np.mean(np.abs(np.diff(np.signbit(seg))))))
        v_rms_arr = np.asarray(v_rms)
        v_zcr_arr = np.asarray(v_zcr)
        rms_thr = float(np.percentile(v_rms_arr, 32))
        vocalic_sel = v_indices[(v_rms_arr >= rms_thr) & (v_zcr_arr < 0.22)]
        if len(vocalic_sel) < 5:
            vocalic_sel = v_indices

        vf_p1 = f_raw[v_mask]
        f0_p15 = float(np.percentile(vf_p1, 15)) if len(vf_p1) >= 4 else f0_init * 0.85
        fmt_ceil_p1 = 5000.0 if f0_init < 165.0 else 5450.0
        fmt_p1 = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmt_ceil_p1)
        f2_p1, f3_p1, f4_p1 = [], [], []
        for idx in vocalic_sel[::2]:
            tf = float(times[idx])
            f2 = fmt_p1.get_value_at_time(2, tf)
            f3 = fmt_p1.get_value_at_time(3, tf)
            f4 = fmt_p1.get_value_at_time(4, tf)
            if np.isfinite(f2) and 600 < f2 < 2950:
                f2_p1.append(float(f2))
            if np.isfinite(f3) and 1750 < f3 < 3800:
                f3_p1.append(float(f3))
            if np.isfinite(f4) and 2700 < f4 < 4900:
                f4_p1.append(float(f4))

        f2_est = float(np.median(f2_p1)) if f2_p1 else 1550.0
        f3_est = float(np.median(f3_p1)) if f3_p1 else 2630.0
        f4_est = float(np.median(f4_p1)) if f4_p1 else 3680.0
        if len(f3_p1) >= 4:
            df_est = (1.5 * f2_est + 2.5 * f3_est) / (1.5**2 + 2.5**2)
        else:
            df_est = (0.5 * 500.0 + 1.5 * f2_est) / (0.5**2 + 1.5**2)
        vtl_est = 35300.0 / max(2.0 * df_est, 1400.0)

        # Joint F0 (median + lower chest register p15) + VTL/F3/F4 sex classification
        score_f0 = 0.80 * ((math.log2(max(f0_init, 50.0)) - math.log2(154.0)) / 0.24) + 0.50 * ((math.log2(max(f0_p15, 50.0)) - math.log2(132.0)) / 0.24)
        score_vtl = float(np.clip((16.45 - vtl_est) / 1.10, -1.4, 1.4))
        score_f34 = float(np.clip(0.45 * ((f3_est - 2640.0) / 180.0) + 0.70 * ((f4_est - 3710.0) / 220.0), -1.4, 1.4))
        sex_score = score_f0 + 0.70 * score_vtl + 0.80 * score_f34
        if sex_hint in ("male", "female"):
            det_sex = sex_hint
        elif f0_init >= 174.0:
            det_sex = "female"
        elif f0_init <= 118.0:
            det_sex = "male"
        else:
            det_sex = "female" if sex_score >= 0.0 else "male"

    # Pass 2 sex-specific pitch & formants
    f_lo, f_hi = (105.0, 420.0) if det_sex == "female" else (55.0, 265.0)
    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=f_lo, pitch_ceiling=f_hi)
    freqs2 = pitch.selected_array["frequency"]
    strengths2 = pitch.selected_array["strength"]
    f0_med, v_mask2 = _octave_clean_f0(freqs2, strengths2)
    times2 = pitch.xs()
    vf2 = freqs2[v_mask2]
    # Keep pitch within ±9 semitones of cleaned median for IQR stats
    keep_f0 = np.abs(12.0 * np.log2(np.maximum(vf2, 1.0) / max(f0_med, 1.0))) < 9.0
    vf_clean = vf2[keep_f0] if int(np.sum(keep_f0)) >= 4 else vf2
    if len(vf_clean) >= 5:
        q25, q75 = np.percentile(vf_clean, [25, 75])
        p10, p90 = np.percentile(vf_clean, [10, 90])
        f0_iqr_st = float(12.0 * math.log2(max(q75, 1.0) / max(q25, 1.0)))
        f0_p90_p10_st = float(12.0 * math.log2(max(p90, 1.0) / max(p10, 1.0)))
        qn = max(1, len(vf_clean) // 4)
        f0_drop_st = float(12.0 * math.log2(max(np.median(vf_clean[:qn]), 1.0) / max(np.median(vf_clean[-qn:]), 1.0)))
    else:
        f0_iqr_st, f0_p90_p10_st, f0_drop_st = 3.2, 6.0, 2.5

    max_formant = 5500.0 if det_sex == "female" else 5000.0
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant)
    v_idx2 = np.flatnonzero(v_mask2)
    if len(v_idx2) < 4:
        return WildAcousticStats(
            sex=det_sex, sex_score=sex_score, f0_med=f0_med, f0_iqr_st=f0_iqr_st, f0_p90_p10_st=f0_p90_p10_st, f0_drop_st=f0_drop_st,
            f1_med=500.0 if det_sex == "male" else 560.0,
            f2_med=1450.0 if det_sex == "male" else 1680.0,
            f3_med=2480.0 if det_sex == "male" else 2840.0,
            f4_med=3500.0 if det_sex == "male" else 4020.0,
            b1_med=95.0, b2_med=155.0, b3_med=240.0,
            f1_std=95.0, f2_std=380.0, vsa_log2=0.14,
            vtl_cm=16.8 if det_sex == "male" else 14.6,
            h1h2_star=0.0, h1a1_star=2.0, h1a2_star=10.0, h1a3_star=20.0, h1h2_raw=1.0,
            cpp_db=14.0, hnr_mean=12.0, hnr_b0=12.0, hnr_b1=3.0, hnr_b2=-2.0, hnr_b3=-5.0,
            voiced_lpc_env=np.zeros(257, dtype=np.float32),
            voiced_lpc_notilt=np.zeros(257, dtype=np.float32),
            n_vocalic_frames=0,
        )
    v_rms2 = []
    v_zcr2 = []
    for idx in v_idx2:
        c = int(round(float(times2[idx]) * SR_SPEC))
        s0 = max(0, min(len(x_24) - win_n, c - win_n // 2))
        seg = x_24[s0 : s0 + win_n]
        v_rms2.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
        v_zcr2.append(float(np.mean(np.abs(np.diff(np.signbit(seg))))))
    v_rms2_a = np.asarray(v_rms2)
    v_zcr2_a = np.asarray(v_zcr2)
    voc_idx = v_idx2[(v_rms2_a >= float(np.percentile(v_rms2_a, 32))) & (v_zcr2_a < 0.22)]
    if len(voc_idx) < 5:
        voc_idx = v_idx2

    f1s, f2s, f3s, f4s, b1s, b2s, b3s = [], [], [], [], [], [], []
    f12_pairs: list[tuple[float, float]] = []
    h1h2_star_l, h1a1_star_l, h1a2_star_l, h1a3_star_l, h1h2_raw_l = [], [], [], [], []
    h1h2_pos_l: list[tuple[float, float]] = []  # (relative_time_0_1, h1h2_star)
    cpp_l: list[float] = []
    cpp_pos_l: list[tuple[float, float]] = []
    lpc_frames: list[np.ndarray] = []
    t_first_voc = float(times2[voc_idx[0]]) if len(voc_idx) > 0 else 0.0
    t_span_voc = max(float(times2[voc_idx[-1]]) - t_first_voc, 0.25) if len(voc_idx) > 1 else 1.0

    # Prepare LPC-22 coefficients on vocalic frames
    q_lo = int(round(SR_SPEC / f_hi))
    q_hi = int(round(SR_SPEC / f_lo))
    q_axis = np.arange(max(48, q_lo - 6), min(win_n // 2, q_hi + 20))
    quef_base = np.arange(48, min(win_n // 2, int(0.018 * SR_SPEC)))

    voc_iter = voc_idx[::2] if fast_candidate_mode else voc_idx
    for idx in voc_iter:
        tf = float(times2[idx])
        f0_fr = float(freqs2[idx])
        if f0_fr <= 45.0:
            continue
        f1 = formant.get_value_at_time(1, tf)
        f2 = formant.get_value_at_time(2, tf)
        f3 = formant.get_value_at_time(3, tf)
        f4 = formant.get_value_at_time(4, tf)
        b1 = formant.get_bandwidth_at_time(1, tf)
        b2 = formant.get_bandwidth_at_time(2, tf)
        b3 = formant.get_bandwidth_at_time(3, tf)

        ok1 = np.isfinite(f1) and 190.0 < f1 < 1100.0
        ok2 = np.isfinite(f2) and 600.0 < f2 < 3050.0
        ok3 = np.isfinite(f3) and 1650.0 < f3 < 4100.0
        ok4 = np.isfinite(f4) and 2700.0 < f4 < 5000.0
        if ok1:
            f1s.append(float(f1))
            if np.isfinite(b1) and 20.0 < b1 < 650.0:
                b1s.append(float(b1))
        if ok2:
            f2s.append(float(f2))
            if np.isfinite(b2) and 30.0 < b2 < 850.0:
                b2s.append(float(b2))
        if ok3:
            f3s.append(float(f3))
            if np.isfinite(b3) and 40.0 < b3 < 1050.0:
                b3s.append(float(b3))
        if ok4:
            f4s.append(float(f4))
        if ok1 and ok2 and f2 > f1 + 180.0:
            f12_pairs.append((float(f1), float(f2)))

        c = int(round(tf * SR_SPEC))
        s0 = c - win_n // 2
        if s0 < 0 or s0 + win_n > len(x_24):
            continue
        seg = x_24[s0 : s0 + win_n]
        seg_w = seg * hann
        spec_c = np.fft.rfft(seg_w, n=n_fft)
        mag_db = 20.0 * np.log10(np.abs(spec_c) + 1e-12)

        # CPP on real power cepstrum (irfft of log power spectrum -> quefrency in samples at 24 kHz)
        spec_pow = np.log(np.abs(np.fft.rfft(seg_w, n=win_n)) ** 2 + 1e-12)
        cep_raw = np.fft.irfft(spec_pow, n=win_n)[: win_n // 2]
        cep = 10.0 * np.log10(cep_raw ** 2 + 1e-12)
        if len(quef_base) > 10 and q_hi > q_lo:
            qb = quef_base[quef_base < len(cep)]
            slope_c, int_c = np.polyfit(qb, cep[qb], 1)
            q_search = np.arange(max(10, q_lo), min(len(cep), q_hi + 1))
            if len(q_search) > 2:
                pk_q = q_search[int(np.argmax(cep[q_search]))]
                cpp_val = float(cep[pk_q] - (slope_c * pk_q + int_c))
                cpp_l.append(cpp_val)
                cpp_pos_l.append(((tf - t_first_voc) / t_span_voc, cpp_val))

        # Iseli-Shue formant-corrected H1*-H2*, H1*-A1*, H1*-A3*
        bw_h = max(22.0, 0.20 * f0_fr)
        m1 = (fft_freqs >= f0_fr - bw_h) & (fft_freqs <= f0_fr + bw_h)
        m2 = (fft_freqs >= 2.0 * f0_fr - bw_h) & (fft_freqs <= 2.0 * f0_fr + bw_h)
        if np.any(m1) and np.any(m2) and ok1 and ok2:
            h1_raw = float(np.max(mag_db[m1]))
            h2_raw = float(np.max(mag_db[m2]))
            h1h2_raw_l.append(h1_raw - h2_raw)
            b1_u = float(b1) if (np.isfinite(b1) and 25.0 < b1 < 500.0) else 85.0
            b2_u = float(b2) if (np.isfinite(b2) and 30.0 < b2 < 650.0) else 150.0
            b3_u = float(b3) if (np.isfinite(b3) and 40.0 < b3 < 850.0) else 220.0
            h1_st = h1_raw - _iseli_formant_gain_db(f0_fr, float(f1), b1_u, SR_SPEC) - _iseli_formant_gain_db(f0_fr, float(f2), b2_u, SR_SPEC)
            h2_st = h2_raw - _iseli_formant_gain_db(2.0 * f0_fr, float(f1), b1_u, SR_SPEC) - _iseli_formant_gain_db(2.0 * f0_fr, float(f2), b2_u, SR_SPEC)
            h12_val = h1_st - h2_st
            h1h2_star_l.append(h12_val)
            h1h2_pos_l.append(((tf - t_first_voc) / t_span_voc, h12_val))

            ma1 = (fft_freqs >= 0.78 * f1) & (fft_freqs <= 1.22 * f1)
            ma2 = (fft_freqs >= 0.82 * f2) & (fft_freqs <= 1.18 * f2)
            if np.any(ma1):
                a1_raw = float(np.max(mag_db[ma1]))
                a1_st = a1_raw - _iseli_formant_gain_db(float(f1), float(f1), b1_u, SR_SPEC) - _iseli_formant_gain_db(float(f1), float(f2), b2_u, SR_SPEC)
                h1a1_star_l.append(h1_st - a1_st)
            if np.any(ma2):
                a2_raw = float(np.max(mag_db[ma2]))
                a2_st = a2_raw - _iseli_formant_gain_db(float(f2), float(f1), b1_u, SR_SPEC) - _iseli_formant_gain_db(float(f2), float(f2), b2_u, SR_SPEC)
                h1a2_star_l.append(h1_st - a2_st)
            if ok3:
                ma3 = (fft_freqs >= 0.84 * f3) & (fft_freqs <= 1.16 * f3)
                if np.any(ma3):
                    a3_raw = float(np.max(mag_db[ma3]))
                    a3_st = (
                        a3_raw
                        - _iseli_formant_gain_db(float(f3), float(f1), b1_u, SR_SPEC)
                        - _iseli_formant_gain_db(float(f3), float(f2), b2_u, SR_SPEC)
                        - _iseli_formant_gain_db(float(f3), float(f3), b3_u, SR_SPEC)
                    )
                    h1a3_star_l.append(h1_st - a3_st)

        # Levinson-Durbin LPC-22 envelope (skip during fast GPU candidate scoring where GPU computes LPC)
        if not skip_lpc_hnr:
            seg_pe = np.empty_like(seg)
            seg_pe[0] = seg[0]
            seg_pe[1:] = seg[1:] - 0.95 * seg[:-1]
            sp_pe = np.fft.rfft(seg_pe * hann, n=2048)
            acf = np.fft.irfft(sp_pe.real ** 2 + sp_pe.imag ** 2, n=2048)[:23]
            lags = np.arange(23, dtype=np.float64)
            acf *= np.exp(-0.5 * (lags * 0.022) ** 2)
            if acf[0] > 1e-10:
                r = acf / acf[0]
                r[0] = 1.0 + 1e-4
                a = np.zeros(23, dtype=np.float64)
                a[0] = 1.0
                err = r[0]
                for k in range(1, 23):
                    acc = r[1] if k == 1 else r[k] + float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
                    refl = float(np.clip(-acc / max(err, 1e-7), -0.992, 0.992))
                    if k > 1:
                        a_prev = a[1:k].copy()
                        a[1:k] = a_prev + refl * a_prev[::-1]
                    a[k] = refl
                    err = max(err * (1.0 - refl * refl), 1e-7)
                A_f = np.fft.rfft(a, n=512)
                lpc_frames.append((-20.0 * np.log10(np.maximum(np.abs(A_f), 1e-4))).astype(np.float32))

    # 4-band HNR on 24 kHz using vectorized Boersma-style normalized ACF
    if skip_lpc_hnr:
        hnr_mean, hnr_b0, hnr_b1, hnr_b2, hnr_b3 = 12.0, 12.0, 3.0, -2.0, -5.0
    else:
        hnr_mean, hnr_b0, hnr_b1, hnr_b2, hnr_b3 = _compute_subband_hnr_np(x_24, SR_SPEC, f_lo, f_hi)

    f1_med = float(np.median(f1s)) if f1s else (500.0 if det_sex == "male" else 560.0)
    f2_med = float(np.median(f2s)) if f2s else (1450.0 if det_sex == "male" else 1680.0)
    f3_med = float(np.median(f3s)) if f3s else (2480.0 if det_sex == "male" else 2840.0)
    f4_med = float(np.median(f4s)) if f4s else (3500.0 if det_sex == "male" else 4020.0)
    b1_med = float(np.median(b1s)) if b1s else 95.0
    b2_med = float(np.median(b2s)) if b2s else 155.0
    b3_med = float(np.median(b3s)) if b3s else 240.0

    df_fin = (1.5 * f2_med + 2.5 * f3_med) / (1.5**2 + 2.5**2)
    vtl_cm = 35300.0 / max(2.0 * df_fin, 1400.0)

    if len(f12_pairs) >= 8:
        arr12 = np.asarray(f12_pairs, dtype=np.float64)
        f1_std = float(np.std(arr12[:, 0]))
        f2_std = float(np.std(arr12[:, 1]))
        f1_p15, f1_p85 = [float(v) for v in np.percentile(arr12[:, 0], [15, 85])]
        f2_p15, f2_p85 = [float(v) for v in np.percentile(arr12[:, 1], [15, 85])]
        cov = np.cov(np.log2(arr12[:, 0]), np.log2(arr12[:, 1]))
        vsa_log2 = float(math.sqrt(max(0.0, float(np.linalg.det(cov)))))
    else:
        f1_std, f2_std, vsa_log2 = 95.0, 380.0, 0.14
        f1_p15, f1_p85 = f1_med * 0.78, f1_med * 1.25
        f2_p15, f2_p85 = f2_med * 0.74, f2_med * 1.28

    # Speaker speaking rate, dynamic loudness contrast & phrase-tail voice quality contour
    syl_rate = 4.2 if skip_lpc_hnr else _estimate_syllable_rate_24k(x_24, SR_SPEC)
    voc_rms_db = 20.0 * np.log10(np.maximum(v_rms2_a, 1e-7))
    energy_dyn_db = float(np.percentile(voc_rms_db, 90) - np.percentile(voc_rms_db, 25)) if len(voc_rms_db) >= 6 else 11.5

    if len(h1h2_pos_l) >= 8:
        mid_h = [v for p, v in h1h2_pos_l if 0.15 <= p <= 0.72]
        tail_h = [v for p, v in h1h2_pos_l if p > 0.75]
        tail_h1h2_delta = float(np.median(tail_h) - np.median(mid_h)) if (len(mid_h) >= 3 and len(tail_h) >= 2) else 0.0
    else:
        tail_h1h2_delta = 0.0

    if len(cpp_pos_l) >= 8:
        mid_c = [v for p, v in cpp_pos_l if 0.15 <= p <= 0.72]
        tail_c = [v for p, v in cpp_pos_l if p > 0.75]
        tail_cpp_drop = float(np.median(mid_c) - np.median(tail_c)) if (len(mid_c) >= 3 and len(tail_c) >= 2) else 0.0
    else:
        tail_cpp_drop = 0.0

    if lpc_frames:
        lpc_mean = np.mean(np.stack(lpc_frames, axis=0), axis=0).astype(np.float32)
    else:
        lpc_mean = np.zeros(257, dtype=np.float32)

    # Tilt-removed LPC envelope across active reliable bandwidth
    f_lpc = np.fft.rfftfreq(512, d=1.0 / SR_SPEC)
    f_hi_lpc = min(6500.0, channel.high_cut_hz * 0.92) if channel is not None else 6500.0
    m_lpc = (f_lpc >= 240.0) & (f_lpc <= max(1800.0, f_hi_lpc))
    lpc_notilt = lpc_mean.copy()
    if int(np.sum(m_lpc)) >= 8 and not skip_lpc_hnr:
        lx = np.log(f_lpc[m_lpc])
        ly = lpc_mean[m_lpc].astype(np.float64)
        sl, ic = np.polyfit(lx, ly, 1)
        lpc_notilt = (lpc_mean.astype(np.float64) - (sl * np.log(np.maximum(f_lpc, 120.0)) + ic)).astype(np.float32)

    return WildAcousticStats(
        sex=det_sex,
        sex_score=round(sex_score, 3),
        f0_med=round(f0_med, 2),
        f0_iqr_st=round(f0_iqr_st, 3),
        f0_p90_p10_st=round(f0_p90_p10_st, 3),
        f0_drop_st=round(f0_drop_st, 3),
        f1_med=round(f1_med, 1),
        f2_med=round(f2_med, 1),
        f3_med=round(f3_med, 1),
        f4_med=round(f4_med, 1),
        b1_med=round(b1_med, 1),
        b2_med=round(b2_med, 1),
        b3_med=round(b3_med, 1),
        f1_std=round(f1_std, 1),
        f2_std=round(f2_std, 1),
        vsa_log2=round(vsa_log2, 4),
        vtl_cm=round(vtl_cm, 3),
        h1h2_star=round(float(np.median(h1h2_star_l)) if h1h2_star_l else 0.0, 3),
        h1a1_star=round(float(np.median(h1a1_star_l)) if h1a1_star_l else 2.0, 3),
        h1a2_star=round(float(np.median(h1a2_star_l)) if h1a2_star_l else 10.0, 3),
        h1a3_star=round(float(np.median(h1a3_star_l)) if h1a3_star_l else 20.0, 3),
        h1h2_raw=round(float(np.median(h1h2_raw_l)) if h1h2_raw_l else 1.0, 3),
        cpp_db=round(float(np.median(cpp_l)) if cpp_l else 14.0, 3),
        hnr_mean=round(hnr_mean, 2),
        hnr_b0=round(hnr_b0, 2),
        hnr_b1=round(hnr_b1, 2),
        hnr_b2=round(hnr_b2, 2),
        hnr_b3=round(hnr_b3, 2),
        voiced_lpc_env=lpc_mean,
        voiced_lpc_notilt=lpc_notilt,
        n_vocalic_frames=len(voc_idx),
        syl_rate=round(syl_rate, 3),
        f1_p15=round(f1_p15, 1),
        f1_p85=round(f1_p85, 1),
        f2_p15=round(f2_p15, 1),
        f2_p85=round(f2_p85, 1),
        energy_dyn_db=round(energy_dyn_db, 2),
        tail_h1h2_delta=round(tail_h1h2_delta, 3),
        tail_cpp_drop=round(tail_cpp_drop, 3),
    )


def _compute_subband_hnr_np(x_24: np.ndarray, sr: int, f_lo: float, f_hi: float) -> tuple[float, float, float, float, float]:
    """Boersma-normalized full & 4-band sub-band HNR in pure NumPy."""
    win, hop, n_fft = 960, 240, 2048
    if len(x_24) < win + hop:
        return 12.0, 12.0, 3.0, -2.0, -5.0
    hann = np.hanning(win)
    w_spec = np.fft.rfft(hann, n=n_fft)
    w_acf = np.fft.irfft(w_spec.real ** 2 + w_spec.imag ** 2, n=n_fft)
    win_acf = np.maximum(w_acf / max(w_acf[0], 1e-12), 0.08)

    fr = np.lib.stride_tricks.sliding_window_view(x_24, win)[::hop]
    en = np.mean(fr ** 2, axis=1)
    thr = float(np.percentile(en, 90)) * (10.0 ** (-22.0 / 10.0))
    spec = np.fft.rfft(fr * hann[None, :], n=n_fft, axis=1)
    mag2 = spec.real ** 2 + spec.imag ** 2
    acf = np.fft.irfft(mag2, n=n_fft, axis=1)
    r_full = (acf / np.maximum(acf[:, :1], 1e-12)) / win_acf[None, :]

    lag_lo = int(round(sr / f_hi))
    lag_hi = int(round(sr / f_lo))
    r_sl = r_full[:, lag_lo : lag_hi + 1]
    li = np.argmax(r_sl, axis=1)
    r_max = r_sl[np.arange(len(li)), li]
    voiced = (en >= thr) & (r_max > 0.36) & (r_max < 0.998)
    if int(np.sum(voiced)) < 3:
        return 12.0, 12.0, 3.0, -2.0, -5.0
    v_idx = np.flatnonzero(voiced)
    tau_v = lag_lo + li[voiced]
    rv = np.clip(r_max[voiced], 0.04, 0.996)
    hnr_full = float(np.mean(10.0 * np.log10(rv / (1.0 - rv))))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    subs = []
    for lo, hi in ((50.0, 1000.0), (1000.0, 2500.0), (2500.0, 4500.0), (4500.0, 7500.0)):
        bm = ((freqs >= lo) & (freqs < hi)).astype(np.float64)
        s_acf = np.fft.irfft(mag2[v_idx] * bm[None, :], n=n_fft, axis=1)
        s_r = (s_acf / np.maximum(s_acf[:, :1], 1e-12)) / win_acf[None, :]
        rb = np.clip(s_r[np.arange(len(v_idx)), tau_v], 0.02, 0.994)
        subs.append(float(np.mean(10.0 * np.log10(rb / (1.0 - rb)))))
    return hnr_full, subs[0], subs[1], subs[2], subs[3]


def measure_or_load_chimera_calibration(
    chimera_bin: Path,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Measure exact Wave 3.2b stock baselines & physical sensitivity Jacobians for male and female."""
    bin_mtime = chimera_bin.stat().st_mtime if chimera_bin.exists() else 0.0
    if not force and CALIB_CACHE_PATH.exists():
        try:
            cached = json.loads(CALIB_CACHE_PATH.read_text())
            if (
                abs(float(cached.get("bin_mtime", 0.0)) - bin_mtime) < 1.0
                and cached.get("knobs") == list(ANCHOR_KNOB_KEYS)
                and int(cached.get("cal_ver", 1)) == 2
            ):
                return cached
        except Exception:
            pass

    if not chimera_bin.exists():
        raise FileNotFoundError(f"chimera binary not found: {chimera_bin}")

    print("[wild_clone] Measuring Wave 3.2b physical anchor calibration (v2)...", flush=True)
    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    n_jobs = min(16, max(4, (os.cpu_count() or 8) // 2))
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=n_jobs, fs=32000, conformer_path=conf_p)
    cal: dict[str, Any] = {
        "cal_ver": 2,
        "bin_mtime": bin_mtime,
        "knobs": list(ANCHOR_KNOB_KEYS),
        "metrics": list(ANCHOR_METRIC_KEYS),
    }
    try:
        daemon.plan([{"id": f"{sex}_p0", "text": FAST_PROBE_TEXT, "body": sex, "tail": 0.12} for sex in ("male", "female")])
        with tempfile.TemporaryDirectory(prefix="chimera_cal_") as td:
            td_p = Path(td)
            for sex in ("male", "female"):
                specs = all_specs(sex, include_f0=True)
                key_to_i = {s.key: i for i, s in enumerate(specs)}
                u_def = default_u(sex, include_f0=True)

                jobs: list[dict[str, Any]] = []
                meta: list[tuple[str, float, float]] = []  # (kind, du_or_0, param_idx)
                prof0 = u_to_profile(u_def, sex, include_f0=True)
                jobs.append({"stem": f"{sex}_base", "plan_id": f"{sex}_p0", "profile": prof0})
                meta.append(("base", 0.0, -1))

                step_u = 0.24
                for ki, kname in enumerate(ANCHOR_KNOB_KEYS):
                    idx = key_to_i[kname]
                    for sgn in (-1.0, +1.0):
                        u_p = u_def.copy()
                        u_p[idx] = float(np.clip(u_def[idx] + sgn * step_u, 0.02, 0.98))
                        du = float(u_p[idx] - u_def[idx])
                        if abs(du) < 1e-4:
                            continue
                        prof_p = u_to_profile(u_p, sex, include_f0=True)
                        jobs.append({"stem": f"{sex}_k{ki}_{'p' if sgn > 0 else 'm'}", "plan_id": f"{sex}_p0", "profile": prof_p})
                        meta.append((kname, du, float(idx)))

                daemon.render(td_p, jobs)
                x0, sr0 = load_mono(td_p / f"{sex}_base.wav")
                st0 = analyze_wild_acoustics(x0, sr0, sex_hint=sex, fast_candidate_mode=True)
                y0 = st0.metric_vector()
                f0_real_ratio = float(st0.f0_med / specs[0].default_for(sex))

                # Build Jacobian J [M_metrics, K_knobs] via centered differences
                M = len(ANCHOR_METRIC_KEYS)
                K = len(ANCHOR_KNOB_KEYS)
                sums = np.zeros((M, K), dtype=np.float64)
                cnts = np.zeros(K, dtype=np.float64)
                k_map = {k: i for i, k in enumerate(ANCHOR_KNOB_KEYS)}
                for job, (kname, du, _) in zip(jobs[1:], meta[1:]):
                    wp = td_p / f"{job['stem']}.wav"
                    if not wp.exists():
                        continue
                    xp, srp = load_mono(wp)
                    stp = analyze_wild_acoustics(xp, srp, sex_hint=sex, fast_candidate_mode=True)
                    yp = stp.metric_vector()
                    ki = k_map[kname]
                    sums[:, ki] += (yp - y0) / du
                    cnts[ki] += 1.0
                J = sums / np.maximum(cnts[None, :], 1.0)
                cal[sex] = {
                    "base_metrics": {k: float(v) for k, v in zip(ANCHOR_METRIC_KEYS, y0)},
                    "base_stats": {
                        "f0_med": st0.f0_med,
                        "f0_ratio": round(f0_real_ratio, 4),
                        "f0_iqr_st": st0.f0_iqr_st,
                        "f0_drop_st": st0.f0_drop_st,
                        "f1_med": st0.f1_med,
                        "f2_med": st0.f2_med,
                        "f3_med": st0.f3_med,
                        "f4_med": st0.f4_med,
                        "f1_span": round(max(80.0, st0.f1_p85 - st0.f1_p15), 1),
                        "f2_span": round(max(260.0, st0.f2_p85 - st0.f2_p15), 1),
                        "vtl_cm": st0.vtl_cm,
                        "h1h2_star": st0.h1h2_star,
                        "h1a3_star": st0.h1a3_star,
                        "cpp_db": st0.cpp_db,
                        "hnr_mean": st0.hnr_mean,
                        "syl_rate": st0.syl_rate,
                        "energy_dyn_db": st0.energy_dyn_db,
                        "tail_h1h2_delta": st0.tail_h1h2_delta,
                        "tail_cpp_drop": st0.tail_cpp_drop,
                    },
                    "jacobian": np.round(J, 5).tolist(),
                }
    finally:
        daemon.close()

    CALIB_CACHE_PATH.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"[wild_clone] Saved Wave 3.2b physical anchor calibration -> {CALIB_CACHE_PATH}", flush=True)
    return cal


def analytical_physical_anchor(
    stats: WildAcousticStats,
    cal: dict[str, Any],
    channel: ChannelProfile | None = None,
    name: str = "Custom",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Analytically invert acoustic invariants to physical `u` using calibrated Wave 3.2b physics."""
    sex = stats.sex
    specs = all_specs(sex, include_f0=True)
    key_to_i = {s.key: i for i, s in enumerate(specs)}
    u_out = default_u(sex, include_f0=True)

    sex_cal = cal[sex]
    y_base = np.array([sex_cal["base_metrics"][k] for k in ANCHOR_METRIC_KEYS], dtype=np.float64)
    J = np.array(sex_cal["jacobian"], dtype=np.float64)  # [16, 32]
    y_tgt = stats.metric_vector()
    dy = y_tgt - y_base

    # Compensate channel effects on dy before inversion so mic EQ/reverb doesn't corrupt physics!
    # Metric indices: 0:log_f1, 1:log_f2, 2:log_f3, 3:log_f4, 4:log_vtl, 5:h1h2*, 6:h1a1*, 7:h1a3*,
    #                 8:cpp, 9:hnr_b0, 10:hnr_b1, 11:hnr_b2, 12:b1_med, 13:log_f1_std, 14:log_f2_std, 15:vsa
    w_m = np.array([1.2, 1.4, 2.2, 1.8, 2.4, 1.1, 0.7, 0.85, 0.8, 0.7, 0.6, 0.4, 0.4, 0.6, 0.8, 0.8], dtype=np.float64)
    # Normalize metric scales roughly to unit variance
    m_scale = np.array([0.12, 0.11, 0.09, 0.09, 0.09, 3.8, 5.5, 6.5, 3.5, 4.5, 4.5, 4.5, 35.0, 0.25, 0.25, 0.05], dtype=np.float64)
    if channel is not None:
        if channel.high_cut_hz < 5000.0:
            w_m[3] *= 0.25  # F4 unreliable under narrowband phone filter
            w_m[7] *= 0.25  # H1-A3 attenuated by high-cut
            w_m[11] *= 0.20
        if abs(channel.tilt_delta_db_oct) > 2.8:
            # Remove obvious microphone tilt contribution from H1*-A3*
            dy[7] -= -channel.tilt_delta_db_oct * 3.5
            w_m[7] *= 0.45
        if channel.est_reverb > 0.35:
            # Reverb reduces measured HNR & CPP artificially; reduce weight rather than making source hoarse
            w_m[8] *= 0.45
            w_m[9] *= 0.40
            w_m[10] *= 0.35
            w_m[11] *= 0.30

    # Solve regularized weighted least squares on scaled Jacobian:
    # min || W_m (J_scaled * du - dy_scaled) ||^2 + || W_k * du ||^2
    dy_s = dy / m_scale
    J_s = J / m_scale[:, None]
    W_m = np.diag(w_m)
    k_reg = np.array([0.45 if k in MUFFLE_RISK_KEYS else (0.35 if k in ("pharynxScale", "oralScale") else 0.55) for k in ANCHOR_KNOB_KEYS], dtype=np.float64)
    A = J_s.T @ W_m @ J_s + np.diag(k_reg)
    b = J_s.T @ W_m @ dy_s
    du = np.linalg.solve(A, b)
    du = np.clip(du, -0.34, 0.34)

    for kname, delta in zip(ANCHOR_KNOB_KEYS, du):
        idx = key_to_i[kname]
        u_out[idx] = float(np.clip(u_out[idx] + delta, 0.04, 0.96))

    # Direct physical F0, Speaking Rate, Vowel-Space Affine & Phrase-Tail Dynamics anchoring
    bs = sex_cal["base_stats"]
    f0_cal = float(np.clip(stats.f0_med / 0.99, 62.0, 290.0))
    u_out[0] = specs[0].encode(f0_cal)

    base_iqr = float(bs.get("f0_iqr_st", 3.2))
    iqr_ratio = float(np.clip(stats.f0_iqr_st / max(base_iqr, 1.5), 0.74, 1.44))
    if "f0Gain" in key_to_i:
        ig = key_to_i["f0Gain"]
        u_out[ig] = specs[ig].encode(iqr_ratio)
    if "f0Decl" in key_to_i:
        idcl = key_to_i["f0Decl"]
        decl_est = float(np.clip(0.195 + 0.018 * (stats.f0_drop_st - float(bs.get("f0_drop_st", 2.5))), 0.10, 0.29))
        u_out[idcl] = specs[idcl].encode(decl_est)
    accent_est = float(np.clip(0.22 * (0.4 + 0.6 * iqr_ratio), 0.13, 0.35))

    # 1. Speaking rate -> GUI recommended speakingRate + VoiceProfile vowelDurScale & articSpeed
    base_syl = float(bs.get("syl_rate", 4.2))
    rate_ratio = float(np.clip(stats.syl_rate / max(base_syl, 2.2), 0.68, 1.48))
    rec_rate = round(float(np.clip(0.86 * (1.0 + 0.45 * (rate_ratio - 1.0)), 0.72, 1.12)), 2)
    if "vowelDurScale" in key_to_i:
        ivd = key_to_i["vowelDurScale"]
        u_out[ivd] = specs[ivd].encode(float(np.clip(1.0 - 0.24 * (rate_ratio - 1.0), 0.90, 1.12)))
    if "articSpeed" in key_to_i:
        ias = key_to_i["articSpeed"]
        u_out[ias] = specs[ias].encode(float(np.clip(1.0 + 0.30 * (rate_ratio - 1.0), 0.88, 1.18)))

    # 2. Direct 2D F1/F2 vowel-space affine residual (after VTL scaling) blended with Jacobian anchor
    vtl_inv = float(bs.get("vtl_cm", 16.0)) / max(stats.vtl_cm, 9.5)
    res_f1 = math.log(max(stats.f1_med, 180.0) / max(float(bs.get("f1_med", 520.0)) * vtl_inv, 180.0))
    res_f2 = math.log(max(stats.f2_med, 600.0) / max(float(bs.get("f2_med", 1550.0)) * vtl_inv, 600.0))
    f1_span_r = (stats.f1_p85 - stats.f1_p15) / max(float(bs.get("f1_span", 220.0)), 110.0)
    f2_span_r = (stats.f2_p85 - stats.f2_p15) / max(float(bs.get("f2_span", 760.0)), 320.0)
    if stats.n_vocalic_frames >= 16:
        for k_aff, target_val, blend_w in (
            ("vowelTbXShift", float(np.clip(0.45 * res_f2, -0.10, 0.10)), 0.55),
            ("vowelTbYShift", float(np.clip(-0.42 * res_f1, -0.10, 0.10)), 0.55),
            ("vowelTbXx", float(np.clip(1.0 + 0.35 * (f2_span_r - 1.0), 0.90, 1.18)), 0.50),
            ("vowelTbYy", float(np.clip(1.0 + 0.35 * (f1_span_r - 1.0), 0.90, 1.18)), 0.50),
            ("vowelSpace", float(np.clip(1.0 + 0.25 * (0.5 * (f1_span_r + f2_span_r) - 1.0), 0.90, 1.18)), 0.45),
        ):
            if k_aff in key_to_i:
                ik = key_to_i[k_aff]
                u_t = specs[ik].encode(target_val)
                u_out[ik] = float(np.clip((1.0 - blend_w) * u_out[ik] + blend_w * u_t, 0.05, 0.95))

    # 3. Phrase-end voice quality & loudness dynamics (gentle so short single-clip ending words don't over-bias)
    rev_att = 0.25 if (channel is not None and channel.est_reverb > 0.35) else 0.55
    tail_h12_rel = float(np.clip(stats.tail_h1h2_delta - float(bs.get("tail_h1h2_delta", 0.0)), -4.5, 4.5)) * rev_att
    tail_cpp_rel = float(np.clip(stats.tail_cpp_drop - float(bs.get("tail_cpp_drop", 0.0)), -3.5, 4.0)) * rev_att
    dyn_ratio = float(np.clip(stats.energy_dyn_db / max(float(bs.get("energy_dyn_db", 11.5)), 6.0), 0.72, 1.42))
    if channel is not None and channel.est_reverb > 0.35:
        dyn_ratio = 1.0 + 0.25 * (dyn_ratio - 1.0)
    for k_dyn, val_dyn in (
        ("endBreath", float(np.clip(0.84 - 0.010 * tail_h12_rel, 0.76, 0.93))),
        ("tailOq", float(np.clip(0.010 * tail_h12_rel - 0.008 * max(0.0, tail_cpp_rel), -0.10, 0.07))),
        ("tailCreak", float(np.clip(0.28 + 0.025 * tail_cpp_rel, 0.12, 0.40))),
        ("phraseRough", float(np.clip(0.15 + 0.014 * tail_cpp_rel, 0.06, 0.22))),
        ("breathDyn", float(np.clip(0.02 + 0.045 * (dyn_ratio - 1.0), 0.0, 0.11))),
        ("breathSpan", float(np.clip(1.0 + 0.28 * (dyn_ratio - 1.0), 0.84, 1.32))),
        ("oqDyn", float(np.clip(1.0 + 0.24 * (dyn_ratio - 1.0), 0.80, 1.36))),
    ):
        if k_dyn in key_to_i:
            ik = key_to_i[k_dyn]
            u_out[ik] = specs[ik].encode(val_dyn)

    prof = u_to_profile(u_out, sex, include_f0=True, accent=accent_est, name=name)
    # Diagnostic relative formant & VTL offsets
    info = {
        "sex": sex,
        "sexScore": stats.sex_score,
        "f0MedHz": stats.f0_med,
        "f0Hz": round(f0_cal, 2),
        "speakingRate": rec_rate,
        "sylRate": stats.syl_rate,
        "vtlCm": stats.vtl_cm,
        "vtlScale": round(stats.vtl_cm / max(bs["vtl_cm"], 10.0), 3),
        "pharynxScale": prof.get("pharynxScale"),
        "oralScale": prof.get("oralScale"),
        "f1Hz": stats.f1_med,
        "f2Hz": stats.f2_med,
        "f3Hz": stats.f3_med,
        "f4Hz": stats.f4_med,
        "f1ShiftPct": round(100.0 * (stats.f1_med / max(bs["f1_med"], 200.0) - 1.0), 1),
        "f2ShiftPct": round(100.0 * (stats.f2_med / max(bs["f2_med"], 500.0) - 1.0), 1),
        "f3ShiftPct": round(100.0 * (stats.f3_med / max(bs["f3_med"], 1200.0) - 1.0), 1),
        "f4ShiftPct": round(100.0 * (stats.f4_med / max(bs["f4_med"], 2000.0) - 1.0), 1),
        "hnrDb": stats.hnr_mean,
        "h1h2Db": stats.h1h2_star,
        "cppDb": stats.cpp_db,
        "oqDelta": prof.get("oqDelta"),
        "tension": prof.get("tension"),
        "breathiness": prof.get("breathiness"),
        "channelNote": channel.note if channel is not None else "clean",
    }
    return u_out, info


def wild_surrogate_optimize(
    surr_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    stats: WildAcousticStats,
    channel: ChannelProfile,
    *,
    enc_ckpt_path: Path | None = None,
    wild_enc_path: Path | None = None,
    steps: int = 180,
    n_restarts: int = 8,
    lr: float = 0.055,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Channel-aware, uncollapsed GPU surrogate projection seeded from physical anchoring."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = _load_surrogate_cached(surr_ckpt_path, dev)
    sex = stats.sex
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return u_anchor.copy(), {"pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.75}

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if wild_enc_path is not None and wild_enc_path.exists():
        p_w = predict_profile_from_targets(wild_enc_path, targets, sex_override=sex, device=str(dev))
        seeds_z.append(u_to_z(profile_to_u(p_w, sex, include_f0=True)))
    if enc_ckpt_path is not None and enc_ckpt_path.exists():
        p_e = predict_profile_from_targets(enc_ckpt_path, targets, sex_override=sex, device=str(dev))
        seeds_z.append(u_to_z(profile_to_u(p_e, sex, include_f0=True)))

    rng = np.random.default_rng(77)
    active_mask_np = np.array([i > 0 and (s.key in LASER_ALL_KEYS) for i, s in enumerate(specs)], dtype=np.float32)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.35, size=d) * active_mask_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    feat_avg = _targets_avg_feature(targets)
    tgt = unpack_feature_v8(feat_avg)
    tgt_sv = torch.from_numpy(tgt["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(tgt["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(tgt["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(tgt["mel_m"]).to(dev)[None, :]
    tgt_mel_s = torch.from_numpy(tgt["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(tgt["lpc"]).to(dev)[None, :]
    tgt_bands = torch.from_numpy(tgt["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(tgt["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(tgt["dyn"]).to(dev)[None, :] if "dyn" in tgt else None
    has_v8 = bool(ckpt.get("v8_heads", False)) and tgt_dyn is not None

    # Channel mask on 80-bin Mel (50..11000 Hz) & 64-bin LPC (234..8015 Hz) & 6 bands
    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_np = ((mel_hz >= channel.low_cut_hz * 0.9) & (mel_hz <= channel.high_cut_hz * 0.92)).astype(np.float32)
    mel_mask_t = torch.from_numpy(mel_mask_np).to(dev)[None, :]

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    lpc_mask_np = ((lpc_hz >= max(240.0, channel.low_cut_hz)) & (lpc_hz <= channel.high_cut_hz * 0.92)).astype(np.float32)
    lpc_mask_t = torch.from_numpy(lpc_mask_np).to(dev)[None, :]
    # Linear tilt projector for tilt-removed LPC comparison when channel is colored
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)
    w_lpc = lpc_mask_t[0]

    def _detilt_lpc(v: torch.Tensor) -> torch.Tensor:
        # Remove weighted mean & slope over valid bins so mic tilt doesn't pull tract/glottis
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_detilt = _detilt_lpc(tgt_lpc)

    # Tiered prior weights: keep primary tract/glottal axes expressive while regularizing
    # surrogate-sensitive secondary wall/mucosa/duct parameters so UTMOS stays crisp (3.85+)
    _fragile_keys = {
        "jitterFloor", "shimmerFloor", "returnJitter", "openAspLow", "oralMucosa",
        "valleculaScale", "sphenoidScale", "mucosaHz", "mucosalLag", "f0PerCm",
        "onsetCouple", "chinkScale", "wallMassScale", "oralWallR", "lipRadiation",
    }
    def _pw(key: str) -> float:
        if key in {"jitterFloor", "shimmerFloor", "returnJitter", "openAspLow", "oralMucosa", "valleculaScale", "sphenoidScale", "mucosalLag"}:
            return 3.6
        if key in _fragile_keys or key in MUFFLE_RISK_KEYS:
            return 2.2
        if key in {"pharynxScale", "oralScale", "epilarynx", "larynxOffset", "oqDelta", "tension", "skew2", "openSkew"}:
            return 0.24
        if key in V5_COSINE_KEYS:
            return 0.42 + 0.10 * int(key[8:])
        return 0.65

    dim_pw = torch.tensor([_pw(s.key) for s in specs], device=dev, dtype=torch.float32)
    key_to_i = {s.key: i for i, s in enumerate(specs)}
    idx_ph, idx_or = key_to_i["pharynxScale"], key_to_i["oralScale"]
    ph_s, or_s = specs[idx_ph], specs[idx_or]
    ph_lo, ph_span = math.log(ph_s.lo), math.log(ph_s.hi) - math.log(ph_s.lo)
    or_lo, or_span = math.log(or_s.lo), math.log(or_s.hi) - math.log(or_s.lo)

    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_mask_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    isf_t = torch.full((n_restarts,), 1.0 if sex == "female" else 0.0, device=dev, dtype=torch.float32)
    opt = torch.optim.Adam([z_param], lr=lr)

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())

    w_mel_abs = 0.35 if channel.has_channel_color else 0.95
    w_band = 0.25 if channel.has_channel_color else 0.70
    w_src = 0.45 if channel.est_reverb > 0.35 else 0.85
    utmos_floor = 3.82 if (stats.hnr_mean >= 9.0 and "v9" in str(surr_ckpt_path)) else 3.72  # naturalness guardrail without collapsing distinct baritones/breathy voices

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.8, 3.8) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)

        preds = [m(u_eff, isf_t) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], dim=0)
        ec2_s = torch.stack([p["ec2"] for p in preds], dim=0)
        mel_m = torch.stack([p["mel_m"] for p in preds], dim=0).mean(dim=0)
        lpc_m = torch.stack([p["lpc"] for p in preds], dim=0).mean(dim=0)
        bnd_m = torch.stack([p["bands"] for p in preds], dim=0).mean(dim=0)
        src_m = torch.stack([p["src"] for p in preds], dim=0).mean(dim=0)
        utm_s = torch.stack([p["utmos"] for p in preds], dim=0)

        sv_m = F.normalize(sv_s.mean(dim=0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(dim=0), dim=-1)
        cos_sv = (sv_m * tgt_sv).sum(dim=-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(dim=-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(dim=0) - 0.5 * utm_s.std(dim=0) if len(models) > 1 else utm_s[0]

        l_sv = 2.6 * (1.0 - cos_sv)
        l_ec2 = (4.8 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        # Channel-masked Mel mean & channel-tilt-removed LPC!
        l_mel = w_mel_abs * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(dim=-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.65 * ((_detilt_lpc(lpc_m) - tgt_lpc_detilt).abs().sum(dim=-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_band * (bnd_m - tgt_bands).abs().mean(dim=-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(dim=-1)
        l_dyn = torch.zeros_like(l_sv)
        if has_v8 and "dyn" in preds[0] and tgt_dyn is not None:
            mel_sm = torch.stack([p["mel_s"] for p in preds], dim=0).mean(dim=0)
            dyn_m = torch.stack([p["dyn"] for p in preds], dim=0).mean(dim=0)
            l_dyn = 0.65 * (((mel_sm - tgt_mel_s).abs() * mel_mask_t).sum(dim=-1) / mel_mask_t.sum().clamp_min(1.0))
            l_dyn = l_dyn + 0.85 * (dyn_m - tgt_dyn).abs().mean(dim=-1)

        l_utm = 18.0 * F.relu(3.88 - utm_pess).pow(2) if "v9" in str(surr_ckpt_path) else 14.0 * F.relu(utmos_floor - utm_pess).pow(2)
        # Soft anatomical ratio guardrail only beyond 1.14x mismatch (no 9.0x lock!)
        log_ph = ph_lo + u_eff[:, idx_ph] * ph_span
        log_or = or_lo + u_eff[:, idx_or] * or_span
        l_ratio = 2.5 * F.relu((log_ph - log_or).abs() - 0.13).pow(2)
        # Anchor-centered light prior + gentle default anchor on fragile secondary params
        l_prior = 0.012 * (dim_pw[None, :] * ((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).sum(dim=-1) / mask_t.sum().clamp_min(1.0)
        l_def = 0.022 * (dim_pw[None, :] * ((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).sum(dim=-1) / mask_t.sum().clamp_min(1.0)

        per_loss = l_sv + l_ec2 + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_ratio + l_prior + l_def
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)

        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    with torch.inference_mode():
        bi = int(torch.argmin(best_loss).item())
        u_best = best_u[bi].cpu().numpy().astype(np.float64)
        u_t = best_u[bi : bi + 1]
        pb = [m(u_t, isf_t[:1]) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], dim=0).mean(dim=0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], dim=0).mean(dim=0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], dim=0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
        }
    return u_best, diag


def _apply_channel_eq_batch(w16_t: torch.Tensor, lengths_16k: list[int], eq_fir_24k: np.ndarray) -> torch.Tensor:
    """Apply estimated channel FIR (converted from 24k to 16k) inside torch for channel-matched SV."""
    n16_taps = 45
    # Resample 24k FIR to 16k by linear frequency interp
    h_24 = np.asarray(eq_fir_24k, dtype=np.float64)
    H_24 = np.fft.rfft(h_24, n=256)
    f24 = np.fft.rfftfreq(256, d=1.0 / SR_SPEC)
    f16 = np.fft.rfftfreq(128, d=1.0 / SR_WAVLM)
    H_16 = np.interp(f16, f24, np.abs(H_24))
    h_16 = np.fft.irfft(H_16, n=128)
    h_16 = np.fft.fftshift(h_16)
    c0 = 64 - n16_taps // 2
    taps = h_16[c0 : c0 + n16_taps] * np.hanning(n16_taps)
    taps /= max(float(np.sqrt(np.sum(taps ** 2))), 1e-6)
    k = torch.from_numpy(taps.astype(np.float32)).to(w16_t.device)[None, None, :]
    y = F.conv1d(w16_t.unsqueeze(1), k, padding=n16_taps // 2).squeeze(1)
    idx = torch.arange(y.shape[1], device=y.device)[None, :]
    mask = idx < torch.tensor(lengths_16k, device=y.device)[:, None]
    return y * mask


def score_wild_candidates(
    wav_lists: list[list[Path]],
    target: TargetCache,
    stats: WildAcousticStats,
    channel: ChannelProfile,
    loss_engine: ModernTTSLossEngine,
    *,
    utmos_scorer: PersistentUTMOS | None = None,
    stock_sv_emb: np.ndarray | None = None,
    stock_ec2_emb: np.ndarray | None = None,
    stock_utmos: float | None = None,
    utmos_floor_offset: float = 0.0,
    ec2_w: float = 9.50,
    sv_w: float = 4.20,
    fmt_scale: float | None = None,
    lpc_w: float = 0.16,
) -> list[dict[str, Any]]:
    """Score candidate profiles rendered on the REAL CHIMERA engine with channel-robust losses.

    Combines:
      - ECAPA2 cosine (channel-matched + channel-FIR-matched when mic is colored)
      - WavLM-SV cosine
      - Formant F1-F4 & Fitch VTL alignment (invariant to smooth EQ)
      - Tilt-removed 24 kHz LPC-22 vocalic shape
      - Iseli-Shue glottal source alignment (H1*-H2*, H1*-A3*, CPP, sub-band HNR)
      - UTMOS safety hinge (soft floor 3.62 so naturalness stays crisp without mean collapse)
    """
    n_cands = len(wav_lists)
    flat_paths: list[Path] = []
    spans: list[tuple[int, int]] = []
    for wl in wav_lists:
        s0 = len(flat_paths)
        existing = [p for p in wl if p.exists()]
        flat_paths.extend(existing)
        spans.append((s0, len(flat_paths)))

    if not flat_paths:
        return [{"loss": 1e6, "ec2_cos": 0.0, "sv_cos": 0.0, "utmos": 0.0, "f0_med": stats.f0_med} for _ in range(n_cands)]

    utmos_ok = bool(utmos_scorer is not None and utmos_scorer.submit_wavs(flat_paths))
    trimmed_24k_t, w16_cm_t, lens_16, w16_raw_t, lens_16_raw = loss_engine._prep_batch_gpu(flat_paths)

    sv_cm, _, _ = loss_engine._wavlm_forward_gpu(w16_cm_t, lens_16, need_sv=True, need_l13=False)
    ec2_cm = loss_engine._ecapa2_forward_gpu(w16_cm_t, lens_16)
    if channel.eq_fir_24k is not None:
        w16_src_t = w16_raw_t if w16_raw_t is not None else w16_cm_t
        l16_src = lens_16_raw if lens_16_raw is not None else lens_16
        w16_eq_t = _apply_channel_eq_batch(w16_src_t, l16_src, channel.eq_fir_24k)
        sv_eq, _, _ = loss_engine._wavlm_forward_gpu(w16_eq_t, l16_src, need_sv=True, need_l13=False)
        ec2_eq = loss_engine._ecapa2_forward_gpu(w16_eq_t, l16_src)
    else:
        sv_eq, ec2_eq = None, None

    lpc_batch = loss_engine._gpu_lpc_env_batch(trimmed_24k_t)
    spec_batch = loss_engine.spectral_features_24k_batch(trimmed_24k_t, n_scales=2)
    src_batch = loss_engine._gpu_source_stats_batch(trimmed_24k_t, [stats.sex] * len(flat_paths))
    utmos_vals = utmos_scorer.collect_scores() if (utmos_ok and utmos_scorer is not None) else []

    # Fast Praat formant extraction per candidate (only 1 or 2 short probe WAVs per cand, ~4ms/clip)
    f_lpc = np.fft.rfftfreq(512, d=1.0 / SR_SPEC)
    f_hi_lpc = min(6500.0, channel.high_cut_hz * 0.92)
    m_lpc = (f_lpc >= 240.0) & (f_lpc <= max(1800.0, f_hi_lpc))
    lx_lpc = np.log(np.maximum(f_lpc, 120.0))

    tgt_ec2_cm = target.ecapa2_emb_cm
    tgt_ec2_raw = target.ecapa2_emb_raw
    tgt_sv_cm = target.sv_emb_cm
    tgt_sv_raw = target.sv_emb_raw

    out: list[dict[str, Any]] = []
    for ci, (s0, s1) in enumerate(spans):
        if s1 <= s0:
            out.append({"loss": 1e6, "ec2_cos": 0.0, "sv_cos": 0.0, "utmos": 0.0, "f0_med": stats.f0_med})
            continue

        # Candidate centroid embeddings across probes
        assert sv_cm is not None
        cand_sv = np.mean(sv_cm[s0:s1], axis=0)
        cand_sv /= max(float(np.linalg.norm(cand_sv)), 1e-8)
        sv_cos = float(np.dot(cand_sv, tgt_sv_cm))

        if ec2_cm is not None and tgt_ec2_cm is not None:
            cand_ec2 = np.mean(ec2_cm[s0:s1], axis=0)
            cand_ec2 /= max(float(np.linalg.norm(cand_ec2)), 1e-8)
            ec2_cos = float(np.dot(cand_ec2, tgt_ec2_cm))
        else:
            ec2_cos = 0.0

        if sv_eq is not None and ec2_eq is not None and tgt_ec2_raw is not None:
            cand_sv_eq = np.mean(sv_eq[s0:s1], axis=0)
            cand_sv_eq /= max(float(np.linalg.norm(cand_sv_eq)), 1e-8)
            cand_ec2_eq = np.mean(ec2_eq[s0:s1], axis=0)
            cand_ec2_eq /= max(float(np.linalg.norm(cand_ec2_eq)), 1e-8)
            sv_eq_cos = float(np.dot(cand_sv_eq, tgt_sv_raw))
            ec2_eq_cos = float(np.dot(cand_ec2_eq, tgt_ec2_raw))
            ec2_eff = 0.45 * ec2_cos + 0.55 * ec2_eq_cos
            sv_eff = 0.45 * sv_cos + 0.55 * sv_eq_cos
        else:
            ec2_eff = ec2_cos
            sv_eff = sv_cos

        # Aggregate tilt-removed LPC shape on voiced frames
        lpc_cand_l = []
        for idx in range(s0, s1):
            _, mel_db_c, _, _, _, _ = spec_batch[idx]
            env = lpc_batch[idx]
            n_m = min(len(env), len(mel_db_c))
            if n_m >= 4:
                ev = np.mean(mel_db_c[:n_m, 4:44], axis=1)
                vm = ev >= float(np.percentile(ev, 88)) - 16.0
                if int(np.sum(vm)) >= 3:
                    lpc_cand_l.append(np.mean(env[:n_m][vm], axis=0))
                    continue
            lpc_cand_l.append(np.mean(env, axis=0))
        lpc_mean = np.mean(np.stack(lpc_cand_l, axis=0), axis=0).astype(np.float64)
        sl, ic = np.polyfit(lx_lpc[m_lpc], lpc_mean[m_lpc], 1)
        lpc_notilt = lpc_mean - (sl * lx_lpc + ic)
        lpc_notilt_err = float(np.mean(np.abs(lpc_notilt[m_lpc] - stats.voiced_lpc_notilt[m_lpc])))

        # Measure formants & F0 on first probe WAV (fast & accurate; skip redundant CPU LPC/HNR since GPU computed both)
        y0, sr0 = load_mono(flat_paths[s0])
        st_c = analyze_wild_acoustics(y0, sr0, sex_hint=stats.sex, fast_candidate_mode=True, skip_lpc_hnr=True)
        f1_err = abs(math.log(max(st_c.f1_med, 150.0) / max(stats.f1_med, 150.0)))
        f2_err = abs(math.log(max(st_c.f2_med, 400.0) / max(stats.f2_med, 400.0)))
        f3_err = abs(math.log(max(st_c.f3_med, 1000.0) / max(stats.f3_med, 1000.0)))
        f4_err = abs(math.log(max(st_c.f4_med, 1800.0) / max(stats.f4_med, 1800.0)))
        vtl_err = abs(math.log(max(st_c.vtl_cm, 9.0) / max(stats.vtl_cm, 9.0)))
        fmt_loss = 1.4 * f1_err + 1.8 * f2_err + 2.6 * f3_err + (0.6 if channel.high_cut_hz < 5000 else 1.8) * f4_err + 2.8 * vtl_err

        # Source alignment (H1*-H2*, CPP, sub-band HNR)
        gs = src_batch[s0]
        h12_err = abs(st_c.h1h2_star - stats.h1h2_star) / 4.5
        h1a3_err = abs(st_c.h1a3_star - stats.h1a3_star) / 8.0 if (not channel.has_channel_color) else 0.0
        cpp_err = abs(st_c.cpp_db - stats.cpp_db) / 4.0 if channel.est_reverb < 0.35 else 0.0
        hnr_err = (abs(gs["hnr_b0"] - stats.hnr_b0) + 0.8 * abs(gs["hnr_b1"] - stats.hnr_b1)) / 9.0
        if channel.est_reverb > 0.35:
            hnr_err *= 0.30
        src_loss = 1.15 * h12_err + 0.65 * h1a3_err + 0.70 * cpp_err + 0.85 * hnr_err

        # Adaptive UTMOS floor anchored to target speaker's own stock F0 baseline so extreme sopranos
        # (>230 Hz) and deep baritones (<95 Hz) are never penalized for their natural pitch register!
        u_vals = [utmos_vals[i] for i in range(s0, s1) if i < len(utmos_vals)]
        utm = float(np.mean(u_vals)) if u_vals else 3.80
        if stock_utmos is not None and stock_utmos > 2.5:
            base_floor = min(3.80, max(3.22, stock_utmos - 0.12))
        else:
            base_floor = 3.70 if (stats.hnr_mean < 9.0 or stats.f0_med > 220.0 or stats.f0_med < 95.0) else 3.78
        u_floor = base_floor + utmos_floor_offset
        u_drop = max(0.0, u_floor - utm)
        utm_pen = (4.8 * u_drop + 20.0 * (u_drop ** 2)) if u_vals else 0.0

        # Adaptive formant/source auxiliary weight: let ECAPA2 + WavLM-SV lead on clean & high-F0 voices
        # (where Burg harmonics alias >210 Hz), while leaning more on channel-invariant formants on wild mics.
        if fmt_scale is None:
            eff_fmt = 0.42 if channel.has_channel_color else (0.18 if stats.f0_med >= 210.0 else 0.28)
        else:
            eff_fmt = fmt_scale

        # Monotonic cross-round total objective (strictly consistent between r0 and CMA-ES rounds)
        total = (
            ec2_w * (1.0 - ec2_eff)
            + sv_w * (1.0 - sv_eff)
            + eff_fmt * fmt_loss
            + lpc_w * lpc_notilt_err
            + eff_fmt * src_loss
            + utm_pen
        )
        out.append(
            {
                "loss": float(total),
                "ec2_cos": round(ec2_cos, 4),
                "ec2_eff": round(ec2_eff, 4),
                "sv_cos": round(sv_cos, 4),
                "sv_eff": round(sv_eff, 4),
                "utmos": round(utm, 3),
                "f0_med": st_c.f0_med,
                "f1_med": st_c.f1_med,
                "f2_med": st_c.f2_med,
                "f3_med": st_c.f3_med,
                "vtl_cm": st_c.vtl_cm,
                "h1h2_star": st_c.h1h2_star,
                "lpc_notilt_err": round(lpc_notilt_err, 3),
            }
        )
    return out


def _u_to_safe_profile(
    u: np.ndarray,
    sex: str,
    *,
    accent: float,
    name: str,
    allow_high_asp: bool = False,
) -> dict[str, Any]:
    """Decode u -> VoiceProfile while preventing stale-surrogate noise on secondary knobs
    and unlocking deep aspiration strictly for genuinely low-HNR / breathy speakers."""
    specs = all_specs(sex, include_f0=True)
    u_def = default_u(sex, include_f0=True)
    u_clean = np.clip(u.copy(), 0.02, 0.98)
    for i, s in enumerate(specs):
        if i == 0:
            continue
        if s.key not in LASER_ALL_KEYS:
            u_clean[i] = u_def[i]
        elif s.key in {"vowelTbXx", "vowelTbYy", "vowelTbYx", "vowelTbXy", "vowelTbXShift", "vowelTbYShift", "vowelSpace"}:
            # Moderate vowel-space expressiveness (50%) prevents noisy surrogate vowel distortion while preserving speaker setting
            u_clean[i] = u_def[i] + 0.50 * (u_clean[i] - u_def[i])
        elif s.key in {"f0TiltCouple", "voicePoleHz"}:
            u_clean[i] = u_def[i] + 0.35 * (u_clean[i] - u_def[i])
        elif s.key in {"tractCos5", "tractCos6", "tractCos7", "tractCos8"}:
            u_clean[i] = u_def[i] + 0.62 * (u_clean[i] - u_def[i])
        elif s.key.startswith("tractCos"):
            idx_c = int(s.key[8:]) if s.key[8:].isdigit() else 10
            if idx_c >= 9:
                u_clean[i] = u_def[i] + 0.32 * (u_clean[i] - u_def[i])
    prof = u_to_profile(u_clean, sex, include_f0=True, accent=accent, name=name)
    # Guard noise floors & stale-surrogate aspiration spikes on clean modal voices, while unlocking deep baritones
    bounds = {
        "jitterFloor": (None, 0.0011),
        "shimmerFloor": (None, 0.0055),
        "returnJitter": (None, 0.045),
        "oralMucosa": (None, 0.17),
        "zipperWedgeMs": (None, 0.30),
        "returnFilletMs": (None, 0.135),
        "openAspiration": (None, 0.85 if allow_high_asp else 0.22),
        "openAspLow": (None, 0.14 if allow_high_asp else 0.08),
        "chinkScale": (None, 0.10 if allow_high_asp else 0.07),
        "sheenScale": (None, 1.00),
        "larynxOffset": (-0.22, 0.22),
        "rootOffset": (-0.18, 0.18),
        "lipRadiation": (1.05, 1.65),
        "oralWallR": (0.76, 1.44),
        "pharynxWallR": (0.76, 1.44),
        "wallMassScale": (0.78, 1.28),
    }
    for k, (lo_b, hi_b) in bounds.items():
        if k in prof:
            val = float(prof[k])
            if lo_b is not None:
                val = max(lo_b, val)
            if hi_b is not None:
                val = min(hi_b, val)
            prof[k] = round(val, 5)
    return prof


def _pool_target_caches(targets: list[TargetCache]) -> TargetCache:
    """Pool multiple TargetCache segments into a single unit-normalized speaker centroid TargetCache."""
    if len(targets) == 1:
        return targets[0]
    base = targets[0]

    def _mean_norm(vecs: list[np.ndarray | None]) -> np.ndarray | None:
        valid = [v for v in vecs if v is not None]
        if not valid:
            return None
        m = np.mean(np.stack(valid, axis=0), axis=0).astype(np.float32)
        n = float(np.linalg.norm(m))
        return (m / max(n, 1e-8)).astype(np.float32)

    sv_raw = _mean_norm([t.sv_emb_raw for t in targets])
    sv_cm = _mean_norm([t.sv_emb_cm for t in targets])
    ec2_raw = _mean_norm([t.ecapa2_emb_raw for t in targets])
    ec2_cm = _mean_norm([t.ecapa2_emb_cm for t in targets])
    mel_m = np.mean(np.stack([t.mel_mean for t in targets], axis=0), axis=0).astype(np.float32)
    mel_s = np.mean(np.stack([t.mel_std for t in targets], axis=0), axis=0).astype(np.float32)
    bnd = np.mean(np.stack([t.band_db for t in targets], axis=0), axis=0).astype(np.float32)
    return TargetCache(
        utt_id=base.utt_id,
        text=base.text,
        sr=base.sr,
        wav_norm_24k=base.wav_norm_24k,
        wav_16k_raw=base.wav_16k_raw,
        wav_16k_cm=base.wav_16k_cm,
        sv_emb_raw=sv_raw if sv_raw is not None else base.sv_emb_raw,
        sv_emb_cm=sv_cm if sv_cm is not None else base.sv_emb_cm,
        mel_db=base.mel_db,
        mel_mean=mel_m,
        mel_std=mel_s,
        stft_mags=base.stft_mags,
        band_db=bnd,
        praat=base.praat,
        wavlm_l13=base.wavlm_l13,
        wavlm_l57=base.wavlm_l57,
        ecapa2_emb_raw=ec2_raw,
        ecapa2_emb_cm=ec2_cm,
        gpu_src_stats=base.gpu_src_stats,
        lpc_env_db=base.lpc_env_db,
    )


def _split_long_audio_chunks(x_clean: np.ndarray, sr: int = 48000, chunk_sec: float = 5.0, max_chunks: int = 4) -> list[np.ndarray]:
    """Split a long continuous clip (>8.5 s) into 2–4 clean segments for variance-reduced embedding pooling."""
    dur = len(x_clean) / float(sr)
    if dur < 8.5:
        return [x_clean]
    n_chunks = min(max_chunks, max(2, int(round(dur / chunk_sec))))
    step = len(x_clean) // n_chunks
    out: list[np.ndarray] = []
    for i in range(n_chunks):
        s0 = i * step
        s1 = len(x_clean) if i == n_chunks - 1 else (i + 1) * step
        seg = x_clean[s0:s1]
        if len(seg) >= int(1.5 * sr):
            out.append(active_rms_normalize(seg, sr))
    return out or [x_clean]


_PROSODY_DYN_KEYS = frozenset({
    "vowelDurScale", "articSpeed", "breathSpan", "f0Gain", "f0Decl",
})


def wild_clone_voice(
    raw_wav_path: Path | Sequence[Path],
    loss_engine: ModernTTSLossEngine,
    chimera_bin: Path,
    *,
    mode: str = "fast",
    sex_hint: str | None = None,
    name: str = "Custom",
    enc_ckpt_path: Path | None = None,
    surr_ckpt_path: Path | None = None,
    wild_enc_path: Path | None = None,
    daemon: PersistentRenderDaemon | None = None,
    utmos_scorer: PersistentUTMOS | None = None,
    conformer_path: Path | None = DEFAULT_CONFORMER,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Invert one or multiple real/wild audio clips into a pure-physical CHIMERA VoiceProfile.

    - `mode="fast"`: Wild preprocessing + multi-clip/chunk pooling + analytical anchor (VTL, F1-F4,
      speaking rate, 2D vowel space, phrase-end dynamics) + wild encoder/surrogate + 2-probe parallel
      real-engine selection (~3-4s).
    - `mode="refine"`: Full 3-stage closed-loop CMA-ES across 28 physical dims (Tract+Cosine,
      Glottis/Aspiration/Walls/Baffle, 2D Vowel-Space) + 3-probe disjoint held-out monotonicity guard (~18-24s).
    """
    t0 = time.time()
    in_paths: list[Path] = [raw_wav_path] if isinstance(raw_wav_path, (str, Path)) else [Path(p) for p in raw_wav_path]
    if not in_paths:
        raise ValueError("No audio clips provided")

    clean_clips: list[np.ndarray] = []
    channels: list[ChannelProfile] = []
    per_clip_cap = 24.0 if len(in_paths) == 1 else max(8.0, 30.0 / len(in_paths))
    for p_in in in_paths:
        x_raw, sr_raw = load_mono(p_in)
        _, x_cln, ch_i = preprocess_wild_audio(x_raw, sr_raw, max_sec=per_clip_cap)
        clean_clips.append(x_cln)
        channels.append(ch_i)

    # Concatenate preprocessed clips with a 60 ms silence bridge for rich acoustic/vowel-space analysis
    if len(clean_clips) == 1:
        x_clean = clean_clips[0]
        channel = channels[0]
        embed_segments = _split_long_audio_chunks(x_clean, 48000)
    else:
        bridge = np.zeros(int(0.06 * 48000), dtype=np.float64)
        joined: list[np.ndarray] = []
        for idx, c in enumerate(clean_clips):
            if idx > 0:
                joined.append(bridge)
            joined.append(c)
        x_clean = active_rms_normalize(np.concatenate(joined, axis=0), 48000)
        # Pick the highest-SNR / cleanest channel metadata, merging channel tags if all are colored
        channel = max(channels, key=lambda c: c.est_snr_db)
        embed_segments = []
        for c in clean_clips:
            embed_segments.extend(_split_long_audio_chunks(c, 48000, chunk_sec=6.0, max_chunks=2))
        embed_segments = embed_segments[:6]

    stats = analyze_wild_acoustics(x_clean, 48000, channel=channel, sex_hint=sex_hint)
    sex = stats.sex
    specs = all_specs(sex, include_f0=True)
    key_to_i = {s.key: i for i, s in enumerate(specs)}

    cal = measure_or_load_chimera_calibration(chimera_bin, conformer_path)
    u_anchor, anc_diag = analytical_physical_anchor(stats, cal, channel=channel, name=name)

    with tempfile.TemporaryDirectory(prefix="chimera_wild_") as td:
        td_p = Path(td)
        seg_wavs: list[Path] = []
        for si, seg in enumerate(embed_segments):
            sw = td_p / f"clean_seg{si}_48k.wav"
            sf.write(str(sw), seg.astype(np.float32), 48000)
            seg_wavs.append(sw)

        w_enc = wild_enc_path if (wild_enc_path is not None and wild_enc_path.exists()) else DEFAULT_WILD_ENCODER

        def _blend_prosody_from_anchor(u_vec: np.ndarray, u_anc: np.ndarray, sp_list: tuple[Any, ...], w_anc: float = 0.65) -> np.ndarray:
            u_b = u_vec.copy()
            u_b[0] = u_anc[0]
            for idx_k, sp_k in enumerate(sp_list):
                if sp_k.key in _PROSODY_DYN_KEYS:
                    u_b[idx_k] = float(np.clip((1.0 - w_anc) * u_b[idx_k] + w_anc * u_anc[idx_k], 0.03, 0.97))
            return u_b

        def _prepare_sex_bundle(cand_sex: str, *, fast_surr: bool = False) -> dict[str, Any]:
            st_s = stats if cand_sex == stats.sex and sex_hint == cand_sex else analyze_wild_acoustics(x_clean, 48000, channel=channel, sex_hint=cand_sex)
            sp_s = all_specs(cand_sex, include_f0=True)
            u_a, a_info = analytical_physical_anchor(st_s, cal, channel=channel, name=name)
            tgts_s = [loss_engine.prepare_target(f"{name}_{si}", sw, "", sex_hint=cand_sex) for si, sw in enumerate(seg_wavs)]
            tgt_pooled = _pool_target_caches(tgts_s)
            u_d = default_u(cand_sex, include_f0=True)
            u_d[0] = u_a[0]
            u_e: np.ndarray | None = None
            if enc_ckpt_path is not None and enc_ckpt_path.exists():
                pe = predict_profile_from_targets(enc_ckpt_path, tgts_s, sex_override=cand_sex, name=name)
                u_e = _blend_prosody_from_anchor(profile_to_u(pe, cand_sex, include_f0=True), u_a, sp_s, w_anc=0.35)
            u_w: np.ndarray | None = None
            if w_enc.exists():
                pw = predict_profile_from_targets(w_enc, tgts_s, sex_override=cand_sex, name=name)
                u_w = _blend_prosody_from_anchor(profile_to_u(pw, cand_sex, include_f0=True), u_a, sp_s, w_anc=0.35)
            u_sr: np.ndarray | None = None
            s_dg: dict[str, float] = {}
            if surr_ckpt_path is not None and surr_ckpt_path.exists():
                # Keep surrogate steps moderate (95-110) so refine never starts from a surrogate-overfit seed!
                u_sr_raw, s_dg = wild_surrogate_optimize(
                    surr_ckpt_path,
                    tgts_s,
                    u_a,
                    st_s,
                    channel,
                    enc_ckpt_path=enc_ckpt_path,
                    wild_enc_path=w_enc if w_enc.exists() else None,
                    steps=85 if fast_surr else 95,
                    n_restarts=4 if fast_surr else 5,
                )
                u_sr = _blend_prosody_from_anchor(u_sr_raw, u_a, sp_s, w_anc=0.30)
            acc = float(np.clip(0.22 * (0.4 + 0.6 * (st_s.f0_iqr_st / max(float(cal[cand_sex]["base_stats"]["f0_iqr_st"]), 1.5))), 0.13, 0.35))
            return {
                "sex": cand_sex, "stats": st_s, "specs": sp_s, "target": tgt_pooled, "targets": tgts_s,
                "u_def": u_d, "u_anc": u_a, "anc_info": a_info, "u_enc": u_e, "u_wild": u_w,
                "u_surr": u_sr, "surr_diag": s_dg, "accent": acc,
            }

        own_daemon = False
        if daemon is None and chimera_bin.exists():
            conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
            n_jobs = min(16, max(4, (os.cpu_count() or 8) // 2))
            daemon = PersistentRenderDaemon(chimera_bin, num_jobs=n_jobs, fs=32000, conformer_path=conf_p)
            own_daemon = True

        try:
            assert daemon is not None
            ambiguous_sex = sex_hint not in ("male", "female") and (120.0 <= stats.f0_med <= 164.0)
            bundle = _prepare_sex_bundle(sex, fast_surr=ambiguous_sex)

            if ambiguous_sex:
                other_sex = "male" if sex == "female" else "female"
                other_bundle = _prepare_sex_bundle(other_sex, fast_surr=True)
                daemon.plan([
                    {"id": f"amb_{sex}", "text": FAST_PROBE_TEXT, "body": sex, "tail": 0.12},
                    {"id": f"amb_{other_sex}", "text": FAST_PROBE_TEXT, "body": other_sex, "tail": 0.12},
                ])
                sdir = td_p / "amb_sex"
                sdir.mkdir(parents=True, exist_ok=True)
                sjobs: list[dict[str, Any]] = []
                b_map: dict[str, tuple[dict[str, Any], list[Path], list[np.ndarray]]] = {}
                for bn in (bundle, other_bundle):
                    bsx = bn["sex"]
                    cands_b = [bn["u_anc"]]
                    if bn["u_enc"] is not None:
                        cands_b.append(bn["u_enc"])
                    if bn["u_surr"] is not None:
                        cands_b.append(bn["u_surr"])
                        cands_b.append(0.5 * bn["u_anc"] + 0.5 * bn["u_surr"])
                    b_u_list: list[np.ndarray] = []
                    b_paths = []
                    for ci, uv in enumerate(cands_b):
                        b_u_list.append(uv)
                        st_id = f"{bsx}_{ci}"
                        sjobs.append({
                            "stem": st_id,
                            "plan_id": f"amb_{bsx}",
                            "profile": _u_to_safe_profile(uv, bsx, accent=bn["accent"], name=name),
                        })
                        b_paths.append(sdir / f"{st_id}.wav")
                    b_map[bsx] = (bn, b_paths, b_u_list)
                daemon.render(sdir, sjobs)
                sex_best_obj: dict[str, float] = {}
                for bsx, (bn, bps, b_u_list) in b_map.items():
                    valid_idx = [vi for vi, p in enumerate(bps) if p.exists()]
                    valid = [bps[vi] for vi in valid_idx]
                    if not valid:
                        sex_best_obj[bsx] = -1e9
                        continue
                    tr24, w16_c, l16_c, w16_r, l16_r = loss_engine._prep_batch_gpu(valid)
                    sv_c, _, _ = loss_engine._wavlm_forward_gpu(w16_c, l16_c, need_sv=True, need_l13=False)
                    ec2_c = loss_engine._ecapa2_forward_gpu(w16_c, l16_c)
                    utm_s = [3.8] * len(valid)
                    if utmos_scorer is not None and utmos_scorer.submit_wavs(valid):
                        utm_s = utmos_scorer.collect_scores()
                    tgt_b = bn["target"]
                    sp_b = bn["stats"]
                    specs_b = bn["specs"]
                    idx_ph_b = next(k for k, sp in enumerate(specs_b) if sp.key == "pharynxScale")
                    idx_or_b = next(k for k, sp in enumerate(specs_b) if sp.key == "oralScale")
                    anat_prior = 0.0
                    if sp_b.f4_med < 3620.0:
                        anat_prior += 0.14 if bsx == "male" else -0.14
                    elif sp_b.f4_med > 3880.0:
                        anat_prior += 0.14 if bsx == "female" else -0.14
                    if sp_b.h1h2_star < 1.5 and sp_b.f0_med < 160.0:
                        anat_prior += 0.10 if bsx == "male" else -0.10
                    objs = []
                    for loc_i, orig_vi in enumerate(valid_idx):
                        uv = b_u_list[orig_vi]
                        sv_sc = float(np.dot(sv_c[loc_i], tgt_b.sv_emb_cm)) if sv_c is not None else 0.0
                        ec_sc = float(np.dot(ec2_c[loc_i], tgt_b.ecapa2_emb_cm)) if (ec2_c is not None and tgt_b.ecapa2_emb_cm is not None) else 0.0
                        u_drop = max(0.0, 3.74 - float(utm_s[loc_i]))
                        stretch_pen = 1.6 * (float(uv[idx_ph_b] - 0.5) ** 2 + float(uv[idx_or_b] - 0.5) ** 2)
                        objs.append(2.2 * ec_sc + 1.0 * sv_sc - 1.5 * (u_drop ** 2) - stretch_pen + anat_prior)
                    sex_best_obj[bsx] = max(objs)
                shutil.rmtree(sdir, ignore_errors=True)
                winner_sex = max(sex_best_obj, key=lambda k: sex_best_obj[k])
                bundle = other_bundle if winner_sex == other_sex else bundle

            sex = bundle["sex"]
            stats = bundle["stats"]
            specs = bundle["specs"]
            key_to_i = {s.key: i for i, s in enumerate(specs)}
            target = bundle["target"]
            u_def = bundle["u_def"]
            u_anchor = bundle["u_anc"]
            anc_info = bundle["anc_info"]
            u_enc = bundle["u_enc"]
            u_wild_enc = bundle["u_wild"]
            u_surr = bundle["u_surr"]
            surr_diag = bundle["surr_diag"]
            accent_est = bundle["accent"]

            # Use 2 phonetically balanced probes in BOTH fast & refine to cut single-sentence embedding noise in half
            probes = list(REFINE_PROBES)
            plan_specs = [{"id": f"wild_{sex}_p{pi}", "text": txt, "body": sex, "tail": 0.12} for pi, txt in enumerate(probes)]
            daemon.plan(plan_specs)

            # Seed bank (candidate 0 = stock baseline at target F0 for adaptive UTMOS floor!)
            seed_bank: list[np.ndarray] = [u_def.copy(), u_anchor.copy()]
            if u_enc is not None:
                seed_bank.append(u_enc.copy())
            if u_wild_enc is not None:
                seed_bank.append(u_wild_enc.copy())
                seed_bank.append(0.5 * u_anchor + 0.5 * u_wild_enc)
            if u_surr is not None:
                seed_bank.append(u_surr.copy())
                seed_bank.append(0.35 * u_def + 0.65 * u_surr)
                seed_bank.append(0.50 * u_anchor + 0.50 * u_surr)
                u_a_s = u_anchor.copy()
                u_s_a = u_surr.copy()
                for i, s in enumerate(specs):
                    if s.key in TRACT_KEYS:
                        u_s_a[i] = u_anchor[i]
                    else:
                        u_a_s[i] = u_surr[i]
                seed_bank.append(u_a_s)
                seed_bank.append(u_s_a)

            # Targeted extreme-voice physical seeds (deep/pressed baritones & high/crisp sopranos)
            if (sex == "male" and (stats.f0_med < 105.0 or stats.hnr_mean < 9.5 or stats.h1h2_star < -2.5)):
                u_deep = (0.5 * u_anchor + 0.5 * (u_surr if u_surr is not None else u_anchor)).copy()
                for k_set, val_set in (
                    ("pharynxScale", min(1.15, float(specs[key_to_i["pharynxScale"]].decode(u_deep[key_to_i["pharynxScale"]])) * 1.05)),
                    ("larynxOffset", 0.14),
                    ("oqDelta", -0.055),
                    ("tension", 0.62),
                    ("skew2", 0.73),
                    ("openSkew", 1.06),
                    ("openAspiration", 0.72),
                    ("lipBaffle", 0.92),
                    ("pharynxWallR", 0.82),
                    ("oralWallR", 0.85),
                ):
                    if k_set in key_to_i:
                        u_deep[key_to_i[k_set]] = specs[key_to_i[k_set]].encode(val_set)
                seed_bank.append(u_deep)
            elif (sex == "female" and (stats.f0_med > 215.0 or stats.vtl_cm < 14.3)):
                u_high = (0.5 * u_anchor + 0.5 * (u_surr if u_surr is not None else u_anchor)).copy()
                for k_set, val_set in (
                    ("oralScale", max(0.89, float(specs[key_to_i["oralScale"]].decode(u_high[key_to_i["oralScale"]])) * 0.96)),
                    ("epilarynx", 0.54),
                    ("oqDelta", -0.02),
                    ("openSkew", 1.24),
                    ("lipBaffle", 0.92),
                    ("sheenScale", 0.88),
                ):
                    if k_set in key_to_i:
                        u_high[key_to_i[k_set]] = specs[key_to_i[k_set]].encode(val_set)
                seed_bank.append(u_high)

            # Two explicit VTL spread probes around u_anchor to avoid local minimum
            for dv in (-0.12, +0.12):
                uv = u_anchor.copy()
                for tk in ("pharynxScale", "oralScale"):
                    ti = key_to_i[tk]
                    uv[ti] = float(np.clip(uv[ti] + dv, 0.03, 0.97))
                seed_bank.append(uv)

            # Unlock higher openAspiration strictly for genuinely low-HNR / breathy / deep-pressed voices
            allow_high_asp = bool(stats.hnr_mean < 9.5 or (sex == "male" and stats.f0_med < 98.0 and stats.h1h2_star < -2.0))

            stock_utmos_ref: float | None = None

            def _eval_u_batch(
                u_list: list[np.ndarray],
                round_tag: str,
                stock_sv=None,
                stock_ec2=None,
                s_utm: float | None = None,
            ) -> tuple[list[dict[str, Any]], np.ndarray | None, np.ndarray | None]:
                rdir = td_p / round_tag
                rdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                wav_lists: list[list[Path]] = []
                for ci, u_v in enumerate(u_list):
                    prof = _u_to_safe_profile(u_v, sex, accent=accent_est, name=name, allow_high_asp=allow_high_asp)
                    c_wavs = []
                    for pi in range(len(probes)):
                        stem = f"c{ci:02d}_p{pi}"
                        jobs.append({"stem": stem, "plan_id": f"wild_{sex}_p{pi}", "profile": prof})
                        c_wavs.append(rdir / f"{stem}.wav")
                    wav_lists.append(c_wavs)
                daemon.render(rdir, jobs)
                scores = score_wild_candidates(
                    wav_lists, target, stats, channel, loss_engine,
                    utmos_scorer=utmos_scorer,
                    stock_sv_emb=stock_sv,
                    stock_ec2_emb=stock_ec2,
                    stock_utmos=s_utm,
                )
                s_sv = s_ec2 = None
                if round_tag == "r0" and wav_lists[0][0].exists():
                    _, w16_cm, l16, _, _ = loss_engine._prep_batch_gpu([p for p in wav_lists[0] if p.exists()])
                    sv_s, _, _ = loss_engine._wavlm_forward_gpu(w16_cm, l16, need_sv=True, need_l13=False)
                    ec2_s = loss_engine._ecapa2_forward_gpu(w16_cm, l16)
                    if sv_s is not None:
                        s_sv = np.mean(sv_s, axis=0)
                        s_sv /= max(float(np.linalg.norm(s_sv)), 1e-8)
                    if ec2_s is not None:
                        s_ec2 = np.mean(ec2_s, axis=0)
                        s_ec2 /= max(float(np.linalg.norm(s_ec2)), 1e-8)
                shutil.rmtree(rdir, ignore_errors=True)
                return scores, s_sv, s_ec2

            r0_scores, stock_sv, stock_ec2 = _eval_u_batch(seed_bank, "r0")
            stock_utmos_ref = float(r0_scores[0].get("utmos", 3.75)) if r0_scores and r0_scores[0].get("utmos", 0) > 2.5 else None
            # Re-score r0 loss consistently with measured stock_utmos_ref when stock_utmos_ref is low (e.g. soprano >220 Hz)
            if stock_utmos_ref is not None and stock_utmos_ref < 3.72:
                base_fl = min(3.80, max(3.22, stock_utmos_ref - 0.12))
                for sc_i in r0_scores:
                    u_cur = float(sc_i.get("utmos", 3.8))
                    old_fl = 3.70 if (stats.hnr_mean < 9.0 or stats.f0_med > 220.0 or stats.f0_med < 95.0) else 3.78
                    old_drop = max(0.0, old_fl - u_cur)
                    new_drop = max(0.0, base_fl - u_cur)
                    sc_i["loss"] = float(sc_i["loss"] - (4.8 * old_drop + 20.0 * old_drop ** 2) + (4.8 * new_drop + 20.0 * new_drop ** 2))

            cand_indices = list(range(1, len(seed_bank)))
            best_i = min(cand_indices, key=lambda idx: r0_scores[idx]["loss"])
            best_u = seed_bank[best_i].copy()
            best_sc = r0_scores[best_i]

            if mode == "refine":
                # 3 focused, fast CMA-ES stages across 26 high-impact physical dimensions (~18-24s):
                tract_sub = [
                    "pharynxScale", "oralScale", "larynxOffset", "epilarynx",
                    "pharynxAreaScale", "oralAreaScale", "tractCos1", "tractCos2", "tractCos3", "tractCos4",
                ]
                src_sub = [
                    "oqDelta", "tension", "skew2", "openSkew", "openAspiration",
                    "brightness", "sheenScale", "lipBaffle", "lipRadiation", "oralWallR",
                ]
                vowel_sub = [
                    "vowelTbXx", "vowelTbYy", "vowelTbXShift", "vowelTbYShift",
                    "vowelSpace", "pharynxWallR", "fossaScale", "tractCos5",
                ]

                r0_u = best_u.copy()
                stage_snapshots: list[np.ndarray] = [r0_u.copy()]
                z_cur = u_to_z(best_u)
                for stage_tag, sub_keys, n_gens, pop, sig0 in [
                    ("r_tract", tract_sub, 2, 10, 0.36),
                    ("r_src", src_sub, 2, 10, 0.34),
                    ("r_vowel", vowel_sub, 2, 10, 0.32),
                ]:
                    sub_idx = [key_to_i[k] for k in sub_keys if k in key_to_i]
                    es = CMAES(z_cur[sub_idx], sigma0=sig0, popsize=pop, seed=101 + len(sub_idx) + n_gens)
                    for gi in range(n_gens):
                        xs = es.ask()
                        u_cands: list[np.ndarray] = []
                        for x_row in xs:
                            z_try = z_cur.copy()
                            z_try[sub_idx] = np.clip(x_row, -3.4, 3.4)
                            u_cands.append(z_to_u(z_try))
                        scs, _, _ = _eval_u_batch(
                            u_cands, f"{stage_tag}_g{gi}",
                            stock_sv=stock_sv, stock_ec2=stock_ec2, s_utm=stock_utmos_ref,
                        )
                        losses = np.array([s["loss"] for s in scs], dtype=np.float64)
                        es.tell(xs, losses)
                        g_best_i = int(np.argmin(losses))
                        if losses[g_best_i] < best_sc["loss"]:
                            best_sc = scs[g_best_i]
                            best_u = u_cands[g_best_i].copy()
                            z_cur = u_to_z(best_u)
                    stage_snapshots.append(best_u.copy())

                # Disjoint 3-sentence held-out verification with STRICT similarity monotonicity guard:
                val_plans = [{"id": f"val_{sex}_{vi}", "text": txt, "body": sex, "tail": 0.12} for vi, txt in enumerate(FINAL_VERIFY_PROBES)]
                daemon.plan(val_plans)
                val_cands = [
                    u_def,
                    r0_u,
                    stage_snapshots[1],
                    stage_snapshots[2],
                    best_u,
                    0.70 * best_u + 0.30 * r0_u,
                    0.45 * best_u + 0.55 * r0_u,
                ]
                vdir = td_p / "r_val"
                vdir.mkdir(parents=True, exist_ok=True)
                vjobs = []
                vwavs: list[list[Path]] = []
                for vi, uv in enumerate(val_cands):
                    prof_v = _u_to_safe_profile(uv, sex, accent=accent_est, name=name, allow_high_asp=allow_high_asp)
                    vp = []
                    for pi in range(len(FINAL_VERIFY_PROBES)):
                        st_v = f"v{vi}_p{pi}"
                        vjobs.append({"stem": st_v, "plan_id": f"val_{sex}_{pi}", "profile": prof_v})
                        vp.append(vdir / f"{st_v}.wav")
                    vwavs.append(vp)
                daemon.render(vdir, vjobs)
                vscs = score_wild_candidates(
                    vwavs,
                    target,
                    stats,
                    channel,
                    loss_engine,
                    utmos_scorer=utmos_scorer,
                    stock_utmos=stock_utmos_ref,
                    ec2_w=12.0,
                    sv_w=4.8,
                    fmt_scale=0.15,
                    lpc_w=0.12,
                )
                shutil.rmtree(vdir, ignore_errors=True)
                val_stock_utm = float(vscs[0].get("utmos", stock_utmos_ref or 3.70))
                val_floor = min(3.78, max(3.18, val_stock_utm - 0.14))

                def _val_rank(sc_v: dict[str, Any]) -> tuple[float, float]:
                    sim = 0.72 * float(sc_v["ec2_eff"]) + 0.28 * float(sc_v["sv_eff"])
                    u_d = max(0.0, val_floor - float(sc_v.get("utmos", val_floor)))
                    obj = 12.0 * (1.0 - float(sc_v["ec2_eff"])) + 4.8 * (1.0 - float(sc_v["sv_eff"])) + 0.12 * float(sc_v.get("lpc_notilt_err", 0.0)) + 5.0 * u_d + 22.0 * (u_d ** 2)
                    return obj, sim

                r0_obj, r0_sim = _val_rank(vscs[1])
                best_vi = 1
                best_v_obj = r0_obj
                for ci_v in range(2, len(val_cands)):
                    c_obj, c_sim = _val_rank(vscs[ci_v])
                    if c_obj < best_v_obj and c_sim >= r0_sim - 0.004:
                        best_v_obj = c_obj
                        best_vi = ci_v
                best_u = val_cands[best_vi].copy()
                best_sc = vscs[best_vi]

            # Gentle realized F0 sanity check ONLY for extreme deviations (>8% mismatch); avoid pushing normal F0 sharp
            f0_meas = float(best_sc.get("f0_med", stats.f0_med))
            if f0_meas > 45.0:
                ratio = stats.f0_med / f0_meas
                if abs(ratio - 1.0) > 0.08:
                    cur_f0_hz = specs[0].decode(float(best_u[0]))
                    corr = float(np.clip(ratio, 0.92, 1.08))
                    new_f0 = float(np.clip(cur_f0_hz * corr, specs[0].lo, specs[0].hi))
                    best_u[0] = specs[0].encode(new_f0)
                    sc_fin, _, _ = _eval_u_batch([best_u], "r_f0cal", stock_sv=stock_sv, stock_ec2=stock_ec2, s_utm=stock_utmos_ref)
                    best_sc = sc_fin[0]

            prof_final = _u_to_safe_profile(best_u, sex, accent=accent_est, name=name, allow_high_asp=allow_high_asp)
            bs = cal[sex]["base_stats"]
            diag_out = {
                "sex": sex,
                "sexScore": stats.sex_score,
                "f0MedHz": stats.f0_med,
                "f0Hz": prof_final.get("f0Hz"),
                "f0IqrSt": stats.f0_iqr_st,
                "speakingRate": anc_info.get("speakingRate", 0.86),
                "sylRate": stats.syl_rate,
                "clipCount": len(in_paths),
                "vtlCm": best_sc.get("vtl_cm", stats.vtl_cm),
                "vtlScale": round(float(best_sc.get("vtl_cm", stats.vtl_cm)) / max(bs["vtl_cm"], 10.0), 3),
                "pharynxScale": prof_final.get("pharynxScale"),
                "oralScale": prof_final.get("oralScale"),
                "vowelSpace": prof_final.get("vowelSpace"),
                "vowelDurScale": prof_final.get("vowelDurScale"),
                "f1Hz": best_sc.get("f1_med", stats.f1_med),
                "f2Hz": best_sc.get("f2_med", stats.f2_med),
                "f3Hz": best_sc.get("f3_med", stats.f3_med),
                "f4Hz": stats.f4_med,
                "f1ShiftPct": round(100.0 * (stats.f1_med / max(bs["f1_med"], 200.0) - 1.0), 1),
                "f2ShiftPct": round(100.0 * (stats.f2_med / max(bs["f2_med"], 500.0) - 1.0), 1),
                "f3ShiftPct": round(100.0 * (stats.f3_med / max(bs["f3_med"], 1200.0) - 1.0), 1),
                "f4ShiftPct": round(100.0 * (stats.f4_med / max(bs["f4_med"], 2000.0) - 1.0), 1),
                "hnrDb": stats.hnr_mean,
                "h1h2Db": stats.h1h2_star,
                "cppDb": stats.cpp_db,
                "oqDelta": prof_final.get("oqDelta"),
                "tension": prof_final.get("tension"),
                "breathiness": prof_final.get("breathiness"),
                "meas_ec2_cos": best_sc.get("ec2_cos", 0.0),
                "meas_sv_cos": best_sc.get("sv_cos", 0.0),
                "meas_utmos": best_sc.get("utmos", 0.0),
                "pred_ec2_cos": surr_diag.get("pred_ec2_cos", 0.0),
                "pred_sv_cos": surr_diag.get("pred_sv_cos", 0.0),
                "pred_utmos": surr_diag.get("pred_utmos", 0.0),
                "channelNote": channel.note,
                "method": "anchor+wild-refine" if mode == "refine" else "anchor+wild-fast",
                "elapsedSec": round(time.time() - t0, 2),
            }
            return prof_final, diag_out
        finally:
            if own_daemon and daemon is not None:
                daemon.close()
