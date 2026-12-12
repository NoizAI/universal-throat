#!/usr/bin/env python3
"""ECAPA2 & WavLM-SV Causal Attribution Microscope for CHIMERA Pure-Physical Voice Cloning.

Decomposes the exact ECAPA2 / WavLM-SV gap between CHIMERA cloned speech and real human speech
on the SAME spoken sentences (using DTW frame alignment) across:
  1. Static LTAS EQ (global spectral balance / fixed resonances)
  2. Individual frequency bands (0-350, 350-1000, 1000-2500, 2500-4500, 4500-8000 Hz)
  3. Cepstral Source-Filter split:
       - Human smooth vocal-tract envelope (formants + bandwidths) + CHIMERA glottal excitation
       - CHIMERA smooth vocal-tract envelope + Human glottal excitation (harmonics + aspiration + noise)
  4. Voiced (vowel/sonorant) vs Unvoiced/Transition frames
  5. Timing / rhythm (DTW duration alignment only)
  6. Full magnitude with CHIMERA phase (magnitude vs phase split)

Zero model edits, ~12-18s on GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import scipy.signal
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tts_losses import ModernTTSLossEngine, SR_WAVLM, channel_match_16k, load_mono, resample_audio, trim_active

N_FFT = 512  # 32 ms @ 16 kHz
HOP = 128    # 8 ms @ 16 kHz

BANDS_HZ = [
    ("B0_0-350", 0.0, 350.0),
    ("B1_350-1k", 350.0, 1000.0),
    ("B2_1k-2.5k", 1000.0, 2500.0),
    ("B3_2.5k-4.5k", 2500.0, 4500.0),
    ("B4_4.5k-8k", 4500.0, 8001.0),
]


def _stft(x: np.ndarray) -> np.ndarray:
    return librosa.stft(x.astype(np.float32), n_fft=N_FFT, hop_length=HOP, window="hann")


def _istft(S: np.ndarray, length: int | None = None) -> np.ndarray:
    y = librosa.istft(S, hop_length=HOP, window="hann", length=length)
    return y.astype(np.float32)


def _dtw_align_frames(mag_src: np.ndarray, mag_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align frames of mag_src [F, T_s] and mag_ref [F, T_r] using cosine distance on log-mel."""
    eps = 1e-6
    mel_fb = librosa.filters.mel(sr=SR_WAVLM, n_fft=N_FFT, n_mels=40, fmin=80.0, fmax=7600.0)
    ms = np.log(mel_fb @ (mag_src ** 2) + eps)
    mr = np.log(mel_fb @ (mag_ref ** 2) + eps)
    # Normalize per frame so alignment follows phonetic content rather than loudness
    ms = (ms - ms.mean(axis=0, keepdims=True)) / (ms.std(axis=0, keepdims=True) + 1e-5)
    mr = (mr - mr.mean(axis=0, keepdims=True)) / (mr.std(axis=0, keepdims=True) + 1e-5)
    _, wp = librosa.sequence.dtw(X=ms, Y=mr, metric="cosine")
    wp = wp[::-1]
    # For each synth frame t_s, map to median matching ref frame t_r (keeps synth time grid!)
    t_s_len = mag_src.shape[1]
    ref_for_s = np.zeros(t_s_len, dtype=np.int64)
    buckets: list[list[int]] = [[] for _ in range(t_s_len)]
    for i_s, i_r in wp:
        buckets[int(i_s)].append(int(i_r))
    for i_s, bs in enumerate(buckets):
        ref_for_s[i_s] = int(np.median(bs)) if bs else min(i_s, mag_ref.shape[1] - 1)

    # Also map each ref frame t_r -> synth frame t_s (for rhythm-warping synth onto human timing)
    t_r_len = mag_ref.shape[1]
    s_for_ref = np.zeros(t_r_len, dtype=np.int64)
    rbuckets: list[list[int]] = [[] for _ in range(t_r_len)]
    for i_s, i_r in wp:
        rbuckets[int(i_r)].append(int(i_s))
    for i_r, bs in enumerate(rbuckets):
        s_for_ref[i_r] = int(np.median(bs)) if bs else min(i_r, t_s_len - 1)
    return ref_for_s, s_for_ref


def _cepstral_split(log_mag: np.ndarray, cutoff: int = 22) -> tuple[np.ndarray, np.ndarray]:
    """Split log-magnitude [F, T] into smooth vocal-tract envelope (env) and fine glottal excitation (exc)."""
    # Symmetric real cepstrum via irfft along freq axis
    cep = np.fft.irfft(log_mag, axis=0)  # [N_FFT, T]
    n = cep.shape[0]
    w = np.zeros(n, dtype=np.float64)
    w[:cutoff] = 1.0
    w[n - cutoff + 1 :] = 1.0
    # Smooth cosine taper over 4 quefrency bins to avoid Gibbs ringing
    for k in range(4):
        c = 0.5 * (1.0 + np.cos(np.pi * (k + 1) / 5.0))
        w[cutoff + k] = c
        w[n - cutoff - k] = c
    env = np.fft.rfft(cep * w[:, None], axis=0).real
    exc = log_mag - env
    return env, exc


def _griffin_lim_from_mag_and_phase(mag: np.ndarray, phase_init: np.ndarray, length: int, n_iter: int = 8) -> np.ndarray:
    S = mag * np.exp(1j * phase_init)
    for _ in range(n_iter):
        y = _istft(S, length=length)
        S_est = _stft(y)
        ph = np.angle(S_est[:, : mag.shape[1]])
        S = mag * np.exp(1j * ph)
    return _istft(S, length=length)


def build_probes_for_pair(x_syn_16k: np.ndarray, x_hum_16k: np.ndarray) -> dict[str, np.ndarray]:
    """Generate all causal ablation audio variants for one (CHIMERA, Human) same-sentence pair."""
    S_s = _stft(x_syn_16k)
    S_h = _stft(x_hum_16k)
    mag_s = np.abs(S_s).astype(np.float64) + 1e-7
    ph_s = np.angle(S_s)
    mag_h = np.abs(S_h).astype(np.float64) + 1e-7
    ph_h = np.angle(S_h)

    ref_for_s, s_for_ref = _dtw_align_frames(mag_s, mag_h)
    mag_h_al = mag_h[:, ref_for_s]
    ph_h_al = ph_h[:, ref_for_s]
    L_s = len(x_syn_16k)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR_WAVLM)

    probes: dict[str, np.ndarray] = {}
    probes["0_synth_base"] = x_syn_16k.astype(np.float32)

    # 1. Static LTAS EQ (smooth 16-bin global frequency transfer matching Human LTAS)
    ltas_s = np.mean(mag_s ** 2, axis=1) + 1e-10
    ltas_h = np.mean(mag_h ** 2, axis=1) + 1e-10
    ratio_db = 0.5 * 10.0 * np.log10(ltas_h / ltas_s)  # amplitude dB
    # Smooth across 7 frequency bins (~220 Hz) so it's a pure static EQ, not narrow harmonic boost
    ratio_sm = np.convolve(np.pad(ratio_db, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    eq_gain = np.clip(10.0 ** (ratio_sm / 20.0), 0.15, 6.0)
    probes["1_static_ltas_eq"] = _istft((mag_s * eq_gain[:, None]) * np.exp(1j * ph_s), length=L_s)

    # 2. Individual frequency-band substitutions (Human magnitude in band k, CHIMERA everywhere else)
    for bname, flo, fhi in BANDS_HZ:
        bm = (freqs >= flo) & (freqs < fhi)
        m_mix = mag_s.copy()
        m_mix[bm, :] = mag_h_al[bm, :]
        probes[f"2_band_{bname}"] = _istft(m_mix * np.exp(1j * ph_s), length=L_s)

    # 3. Cepstral Source-Filter decomposition (cutoff=20 -> ~1.25 ms quefrency, cleanly separates formants vs F0 harmonics)
    log_s = np.log(mag_s)
    log_h = np.log(mag_h_al)
    env_s, exc_s = _cepstral_split(log_s, cutoff=20)
    env_h, exc_h = _cepstral_split(log_h, cutoff=20)

    # 3a. Human vocal-tract envelope (F1-F5, B1-B5, trajectories) + CHIMERA glottal excitation
    probes["3a_human_tract_env"] = _istft(np.exp(env_h + exc_s) * np.exp(1j * ph_s), length=L_s)
    # 3b. CHIMERA vocal-tract envelope + Human glottal excitation (harmonics, HNR, aspiration, F0)
    probes["3b_human_source_exc"] = _istft(np.exp(env_s + exc_h) * np.exp(1j * ph_s), length=L_s)

    # 3c. Split vocal-tract envelope into static mean vs dynamic trajectories (std/delta)
    env_s_mean = env_s.mean(axis=1, keepdims=True)
    env_h_mean = env_h.mean(axis=1, keepdims=True)
    # Only static tract mean from human + dynamic trajectory from CHIMERA
    probes["3c_human_tract_mean"] = _istft(np.exp((env_s - env_s_mean + env_h_mean) + exc_s) * np.exp(1j * ph_s), length=L_s)
    # Only dynamic tract deltas from human + static mean from CHIMERA
    probes["3d_human_tract_dyn"] = _istft(np.exp((env_h - env_h_mean + env_s_mean) + exc_s) * np.exp(1j * ph_s), length=L_s)

    # 4. Voiced (low-freq dominant vowels/sonorants) vs Unvoiced/Transition frames
    lo_en = np.mean(mag_s[(freqs >= 80) & (freqs < 1000)] ** 2, axis=0)
    hi_en = np.mean(mag_s[(freqs >= 2500) & (freqs < 7500)] ** 2, axis=0) + 1e-10
    tot_en = np.mean(mag_s ** 2, axis=0)
    voiced_m = (tot_en >= float(np.percentile(tot_en, 28))) & ((lo_en / hi_en) > 1.8)
    m_v = mag_s.copy()
    m_v[:, voiced_m] = mag_h_al[:, voiced_m]
    probes["4a_human_voiced_only"] = _istft(m_v * np.exp(1j * ph_s), length=L_s)
    m_uv = mag_s.copy()
    m_uv[:, ~voiced_m] = mag_h_al[:, ~voiced_m]
    probes["4b_human_unvoiced_only"] = _istft(m_uv * np.exp(1j * ph_s), length=L_s)

    # 5. Rhythm / duration warp only (CHIMERA spectra placed on Human's frame timing)
    mag_s_warped = mag_s[:, s_for_ref]
    ph_s_warped = ph_s[:, s_for_ref]
    probes["5_human_rhythm_only"] = _griffin_lim_from_mag_and_phase(mag_s_warped, ph_s_warped, len(x_hum_16k), n_iter=6)

    # 6. Full Human magnitude + CHIMERA phase (isolates phase/micro-timing vs STFT magnitude)
    probes["6_human_mag_synth_ph"] = _istft(mag_h_al * np.exp(1j * ph_s), length=L_s)
    # 7. Full Human magnitude + Griffin-Lim phase on CHIMERA timing (isolates timing vs acoustics)
    probes["7_human_mag_gl_synth_time"] = _griffin_lim_from_mag_and_phase(mag_h_al, ph_h_al, L_s, n_iter=10)
    # 8. Human reference same sentence (upper bound check)
    probes["8_human_same_utt"] = x_hum_16k.astype(np.float32)

    return probes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v9-dir", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/audio")
    ap.add_argument("--mode", type=str, default="cloned_max", choices=["default", "cloned_bal", "cloned_max"])
    ap.add_argument("--utts-per-spk", type=int, default=4)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "out/hill/ecapa2_microscope.json")
    args = ap.parse_args()

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    speakers = ["ML", "MF", "MH", "FI", "FA", "FC"]
    hum_dir = args.v9_dir / "human"
    syn_dir = args.v9_dir / args.mode

    agg_ec2: dict[str, list[float]] = {}
    agg_sv: dict[str, list[float]] = {}
    per_spk: dict[str, dict[str, dict[str, float]]] = {}

    for spk in speakers:
        hum_wavs = sorted(hum_dir.glob(f"{spk}*.wav"))
        if len(hum_wavs) < 2:
            print(f"Skipping {spk}: found {len(hum_wavs)} wavs", flush=True)
            continue
        # Compute speaker-level held-out target centroid from OTHER sentences (leave-one-out!)
        hum_embs_ec2: list[np.ndarray] = []
        hum_embs_sv: list[np.ndarray] = []
        hum_16k: list[np.ndarray] = []
        syn_16k: list[np.ndarray] = []
        valid_stems: list[str] = []
        for hw in hum_wavs:
            sw = syn_dir / hw.name
            if not sw.exists():
                continue
            xh, srh = load_mono(hw)
            xs, srs = load_mono(sw)
            xh16 = channel_match_16k(trim_active(resample_audio(xh, srh, SR_WAVLM), SR_WAVLM), SR_WAVLM)
            xs16 = channel_match_16k(trim_active(resample_audio(xs, srs, SR_WAVLM), SR_WAVLM), SR_WAVLM)
            hum_16k.append(xh16)
            syn_16k.append(xs16)
            valid_stems.append(hw.stem)

        # Embed all human utterances once on GPU
        max_l = max(len(w) for w in hum_16k)
        bat = torch.zeros((len(hum_16k), max_l), device=loss_eng.device, dtype=torch.float32)
        lens = []
        for i, w in enumerate(hum_16k):
            bat[i, : len(w)] = torch.from_numpy(w.astype(np.float32))
            lens.append(len(w))
        sv_h, _, _ = loss_eng._wavlm_forward_gpu(bat, lens, need_sv=True, need_l13=False)
        ec2_h = loss_eng._ecapa2_forward_gpu(bat, lens)
        assert sv_h is not None and ec2_h is not None
        hum_embs_sv = [sv_h[i] for i in range(len(hum_16k))]
        hum_embs_ec2 = [ec2_h[i] for i in range(len(hum_16k))]

        spk_ec2: dict[str, list[float]] = {}
        spk_sv: dict[str, list[float]] = {}
        n_use = min(args.utts_per_spk, len(valid_stems))

        for ui in range(n_use):
            # Cross-utterance reference centroid (strictly excluding sentence ui!)
            other_ec2 = np.mean([hum_embs_ec2[j] for j in range(len(hum_16k)) if j != ui], axis=0)
            other_ec2 /= max(float(np.linalg.norm(other_ec2)), 1e-8)
            other_sv = np.mean([hum_embs_sv[j] for j in range(len(hum_16k)) if j != ui], axis=0)
            other_sv /= max(float(np.linalg.norm(other_sv)), 1e-8)

            probes = build_probes_for_pair(syn_16k[ui], hum_16k[ui])
            pnames = list(probes.keys())
            pwavs = [channel_match_16k(probes[k], SR_WAVLM) for k in pnames]
            ml = max(len(w) for w in pwavs)
            pb = torch.zeros((len(pwavs), ml), device=loss_eng.device, dtype=torch.float32)
            pl = []
            for bi, w in enumerate(pwavs):
                pb[bi, : len(w)] = torch.from_numpy(w.astype(np.float32))
                pl.append(len(w))
            sv_p, _, _ = loss_eng._wavlm_forward_gpu(pb, pl, need_sv=True, need_l13=False)
            ec2_p = loss_eng._ecapa2_forward_gpu(pb, pl)
            assert sv_p is not None and ec2_p is not None

            for bi, pname in enumerate(pnames):
                e_sc = float(np.dot(ec2_p[bi], other_ec2))
                s_sc = float(np.dot(sv_p[bi], other_sv))
                spk_ec2.setdefault(pname, []).append(e_sc)
                spk_sv.setdefault(pname, []).append(s_sc)
                agg_ec2.setdefault(pname, []).append(e_sc)
                agg_sv.setdefault(pname, []).append(s_sc)

        per_spk[spk] = {
            k: {"ec2": round(float(np.mean(spk_ec2[k])), 4), "sv": round(float(np.mean(spk_sv[k])), 4)}
            for k in spk_ec2
        }

    base_ec2 = float(np.mean(agg_ec2["0_synth_base"]))
    ceil_ec2 = float(np.mean(agg_ec2["8_human_same_utt"]))
    gap_ec2 = max(ceil_ec2 - base_ec2, 1e-6)
    base_sv = float(np.mean(agg_sv["0_synth_base"]))
    ceil_sv = float(np.mean(agg_sv["8_human_same_utt"]))
    gap_sv = max(ceil_sv - base_sv, 1e-6)

    print(f"\n=== ECAPA2 & WavLM-SV CAUSAL ATTRIBUTION MICROSCOPE (mode={args.mode}, 6 spks x {args.utts_per_spk} utts) ===")
    print(f"{'Probe':28s} | {'ECAPA2':>7s} {'ΔEC2':>7s} {'%Gap':>6s} | {'WavLM-SV':>8s} {'ΔSV':>7s} {'%Gap':>6s}")
    print("-" * 82)
    summary = {}
    for k in agg_ec2:
        e = float(np.mean(agg_ec2[k]))
        s = float(np.mean(agg_sv[k]))
        de = e - base_ec2
        ds = s - base_sv
        pe = 100.0 * de / gap_ec2
        ps = 100.0 * ds / gap_sv
        summary[k] = {
            "ec2": round(e, 4), "delta_ec2": round(de, 4), "pct_gap_ec2": round(pe, 1),
            "sv": round(s, 4), "delta_sv": round(ds, 4), "pct_gap_sv": round(ps, 1),
        }
        print(f"{k:28s} | {e:7.4f} {de:+7.4f} {pe:5.1f}% | {s:8.4f} {ds:+7.4f} {ps:5.1f}%")

    print("\n=== PER-SPEAKER KEY SPLIT (Base -> TractEnv / SourceExc / StaticLTAS -> Human) ===")
    for spk, d in per_spk.items():
        print(
            f"  {spk}: base={d['0_synth_base']['ec2']:.3f} | "
            f"LTAS={d['1_static_ltas_eq']['ec2']:.3f} | "
            f"TractEnv={d['3a_human_tract_env']['ec2']:.3f} (Mean={d['3c_human_tract_mean']['ec2']:.3f}, Dyn={d['3d_human_tract_dyn']['ec2']:.3f}) | "
            f"SourceExc={d['3b_human_source_exc']['ec2']:.3f} | "
            f"Voiced={d['4a_human_voiced_only']['ec2']:.3f} | "
            f"Rhythm={d['5_human_rhythm_only']['ec2']:.3f} | "
            f"Human={d['8_human_same_utt']['ec2']:.3f}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"mode": args.mode, "summary": summary, "per_speaker": per_spk}, indent=2) + "\n")
    print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
