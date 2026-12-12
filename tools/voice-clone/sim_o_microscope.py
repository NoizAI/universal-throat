#!/usr/bin/env python3
"""SIM-o (Seed-TTS-Eval WavLM-Large-ECAPA-SV) Causal Attribution Microscope.

Runs two complementary causal probe suites on all 17 cases in `out/hill/wild-clone-ab/`:
  - Track A (Same-Sentence DTW Causal Microscope):
      Transcribes each `*_cleanref.wav` with faster-whisper, renders the cloned `wild_refine`
      profile (and stock `default`) speaking the EXACT same sentence, then decomposes the
      `SIM-o` gap into:
        * Static LTAS EQ (0-8k, 0-4.5k, 4.5-8k, 60-350 Hz)
        * Exact sub-band replacements (60-350 Hz, 350-1k, 1k-2.5k, 2.5k-4.5k, 4.5k-8k, 0-4.5k)
        * Cepstral Source-Filter splits (0-4.5k tract env + CHIMERA glottis, full tract env,
          static vs dynamic tract env, human glottal excitation, human 60-350 Hz excitation)
        * Prosody splits (Praat PSOLA F0 contour, DTW rhythm/pauses, F0 + rhythm, and
          0-4.5k tract + prosody)
        * Voiced vs Unvoiced frames, Magnitude vs Phase
      For TSP speakers (tsp_ML/MH/FB/FC & wild_phone_ML/warm_FB/short_FC), also evaluates
      against a DISJOINT human clip[3] (so real cross-utt ceiling ~0.688 is measured directly!).
  - Track B (Direct Cross-Sentence Probes on existing `wild_refine/{cid}_s0,s1.wav`):
      Directly tests static LTAS EQ, 60-350 Hz EQ, 0-4.5k EQ, 4-8k EQ, F0 shift/IQR,
      and speaking-rate matching on the exact 17 evaluated files (`Clean-12 = 0.2326`,
      `Wild-5 = 0.1862`), plus Top-1 Speaker ID & Margin across Clean-12.

Saves `out/hill/sim_o_microscope.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_clone import ASR_PY
from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from ecapa2_microscope import _cepstral_split, _dtw_align_frames, _griffin_lim_from_mag_and_phase, _istft, _stft
from eval_wild_clone import TEST_SENTENCES, build_cases
from tts_losses import SR_WAVLM, ModernTTSLossEngine, active_rms_normalize, channel_match_16k, load_mono, resample_audio, trim_active

N_FFT = 512
HOP = 128

SUB_BANDS = [
    ("60_350", 60.0, 350.0),
    ("350_1k", 350.0, 1000.0),
    ("1k_2.5k", 1000.0, 2500.0),
    ("2.5k_4.5k", 2500.0, 4500.0),
    ("4.5k_8k", 4500.0, 8001.0),
    ("0_4.5k", 0.0, 4500.0),
]


def transcribe_wavs(wav_paths: list[Path], tmp_dir: Path) -> dict[str, str]:
    req_p = tmp_dir / "_micro_asr_req.json"
    out_p = tmp_dir / "_micro_asr_out.json"
    req_p.write_text(json.dumps([str(p) for p in wav_paths]))
    py_exe = str(ASR_PY) if ASR_PY.exists() else "python3"
    code = (
        "import json, sys, wave, numpy as np\n"
        "from faster_whisper import WhisperModel\n"
        "def load16k(path):\n"
        "    with wave.open(path) as w:\n"
        "        ch, rate = w.getnchannels(), w.getframerate()\n"
        "        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float64) / 32768.0\n"
        "    x = x.reshape(-1, ch).mean(axis=1)\n"
        "    if rate == 16000: return x.astype(np.float32)\n"
        "    n = int(round(len(x) * 16000 / rate))\n"
        "    return (np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))).astype(np.float32)\n"
        "paths = json.load(open(sys.argv[1]))\n"
        "m = WhisperModel('medium.en', device='cuda', compute_type='float16', local_files_only=True)\n"
        "res = {}\n"
        "for p in paths:\n"
        "    segs, _ = m.transcribe(load16k(p), beam_size=5, vad_filter=False)\n"
        "    res[p] = ' '.join(s.text.strip() for s in segs).strip()\n"
        "json.dump(res, open(sys.argv[2], 'w'))\n"
    )
    proc = subprocess.run([py_exe, "-c", code, str(req_p), str(out_p)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ASR failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(out_p.read_text())


def _psola_f0_transfer(x_syn: np.ndarray, x_hum: np.ndarray, sr: int = SR_WAVLM, ref_for_s: np.ndarray | None = None) -> np.ndarray:
    """Transfer Human's F0 contour (DTW-aligned) or global F0 median/IQR onto CHIMERA via Praat PSOLA."""
    try:
        s_syn = parselmouth.Sound(x_syn.astype(np.float64), sampling_frequency=float(sr))
        s_hum = parselmouth.Sound(x_hum.astype(np.float64), sampling_frequency=float(sr))
        p_s = s_syn.to_pitch(time_step=0.008, pitch_floor=55.0, pitch_ceiling=420.0)
        p_h = s_hum.to_pitch(time_step=0.008, pitch_floor=55.0, pitch_ceiling=420.0)
        f_s = p_s.selected_array["frequency"]
        f_h = p_h.selected_array["frequency"]
        vs = f_s[f_s > 0]
        vh = f_h[f_h > 0]
        if len(vs) < 5 or len(vh) < 5:
            return x_syn.astype(np.float32)

        f_lo = max(50.0, min(float(np.min(vs)), float(np.min(vh))) * 0.85)
        f_hi = min(460.0, max(float(np.max(vs)), float(np.max(vh))) * 1.15)
        manip = parselmouth.praat.call(s_syn, "To Manipulation", 0.008, f_lo, f_hi)
        pt = parselmouth.praat.call(manip, "Extract pitch tier")
        n_pts = parselmouth.praat.call(pt, "Get number of points")

        if ref_for_s is not None:
            # Time-aligned exact contour transfer
            t_pts = [parselmouth.praat.call(pt, "Get time from index", k + 1) for k in range(n_pts)]
            parselmouth.praat.call(pt, "Remove points between", 0.0, float(s_syn.duration) + 1.0)
            med_h = float(np.median(vh))
            for tp in t_pts:
                fr_s = int(np.clip(round(tp * sr / HOP), 0, len(ref_for_s) - 1))
                fr_h = int(ref_for_s[fr_s])
                t_h = (fr_h * HOP) / sr
                fh_val = float(p_h.get_value_at_time(t_h)) if t_h < s_hum.duration else np.nan
                if not np.isfinite(fh_val) or fh_val <= 45.0:
                    # Interpolate nearest voiced human pitch
                    idx_h = int(np.clip(round(t_h / 0.008), 0, len(f_h) - 1))
                    v_idx = np.flatnonzero(f_h > 0)
                    nearest = v_idx[int(np.argmin(np.abs(v_idx - idx_h)))]
                    fh_val = float(f_h[nearest])
                # Guard extreme octave glitch
                if abs(math.log2(max(fh_val, 40.0) / max(med_h, 40.0))) > 0.9:
                    fh_val = med_h
                parselmouth.praat.call(pt, "Add point", float(tp), float(fh_val))
        else:
            # Cross-sentence F0 median + IQR log-affine warp
            med_s, med_h = float(np.median(vs)), float(np.median(vh))
            iqr_s = max(float(np.percentile(vs, 75) - np.percentile(vs, 25)), 6.0)
            iqr_h = max(float(np.percentile(vh, 75) - np.percentile(vh, 25)), 6.0)
            std_s = max(float(np.std(np.log2(vs))), 0.04)
            std_h = max(float(np.std(np.log2(vh))), 0.04)
            gain = float(np.clip(std_h / std_s, 0.55, 1.85))
            vals = [(parselmouth.praat.call(pt, "Get time from index", k + 1),
                     parselmouth.praat.call(pt, "Get value from index", k + 1)) for k in range(n_pts)]
            parselmouth.praat.call(pt, "Remove points between", 0.0, float(s_syn.duration) + 1.0)
            for tp, fv in vals:
                if fv > 40.0:
                    lf_new = math.log2(med_h) + gain * (math.log2(fv) - math.log2(med_s))
                    f_new = float(np.clip(2.0 ** lf_new, 50.0, 440.0))
                    parselmouth.praat.call(pt, "Add point", float(tp), f_new)

        parselmouth.praat.call([manip, pt], "Replace pitch tier")
        res = parselmouth.praat.call(manip, "Get resynthesis (overlap-add)")
        y = res.values[0].astype(np.float32)
        if len(y) > len(x_syn):
            y = y[: len(x_syn)]
        elif len(y) < len(x_syn):
            y = np.pad(y, (0, len(x_syn) - len(y)))
        return y
    except Exception:
        return x_syn.astype(np.float32)


def _static_eq_band(x_syn: np.ndarray, x_hum: np.ndarray, flo: float, fhi: float) -> np.ndarray:
    S_s = _stft(x_syn)
    S_h = _stft(x_hum)
    mag_s = np.abs(S_s).astype(np.float64) + 1e-7
    ph_s = np.angle(S_s)
    mag_h = np.abs(S_h).astype(np.float64) + 1e-7
    ltas_s = np.mean(mag_s ** 2, axis=1) + 1e-10
    ltas_h = np.mean(mag_h ** 2, axis=1) + 1e-10
    ratio_db = 0.5 * 10.0 * np.log10(ltas_h / ltas_s)
    ratio_sm = np.convolve(np.pad(ratio_db, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    eq_gain = np.clip(10.0 ** (ratio_sm / 20.0), 0.12, 8.0)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR_WAVLM)
    bm = (freqs >= flo) & (freqs < fhi)
    g = np.ones_like(eq_gain)
    g[bm] = eq_gain[bm]
    return _istft((mag_s * g[:, None]) * np.exp(1j * ph_s), length=len(x_syn))


def _speech_rate_estimate(x: np.ndarray, sr: int = SR_WAVLM) -> float:
    from wild_clone import _estimate_syllable_rate_24k

    x24 = resample_audio(x, sr, 24000).astype(np.float64)
    return _estimate_syllable_rate_24k(x24, 24000)


def _time_stretch_match(x_syn: np.ndarray, x_hum: np.ndarray) -> np.ndarray:
    rs = _speech_rate_estimate(x_syn, SR_WAVLM)
    rh = _speech_rate_estimate(x_hum, SR_WAVLM)
    ratio = float(np.clip(rh / max(rs, 1.5), 0.72, 1.38))
    if abs(ratio - 1.0) < 0.03:
        return x_syn.astype(np.float32)
    return librosa.effects.time_stretch(x_syn.astype(np.float32), rate=ratio).astype(np.float32)


def build_same_sentence_probes(x_syn: np.ndarray, x_hum: np.ndarray, x_stock: np.ndarray) -> dict[str, np.ndarray]:
    S_s = _stft(x_syn)
    S_h = _stft(x_hum)
    mag_s = np.abs(S_s).astype(np.float64) + 1e-7
    ph_s = np.angle(S_s)
    mag_h = np.abs(S_h).astype(np.float64) + 1e-7
    ph_h = np.angle(S_h)

    ref_for_s, s_for_ref = _dtw_align_frames(mag_s, mag_h)
    mag_h_al = mag_h[:, ref_for_s]
    ph_h_al = ph_h[:, ref_for_s]
    L_s = len(x_syn)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR_WAVLM)

    probes: dict[str, np.ndarray] = {}
    probes["0a_synth_same_sent"] = x_syn.astype(np.float32)
    probes["0b_stock_same_sent"] = x_stock.astype(np.float32)

    # 1. Static LTAS EQ variants
    probes["1a_ltas_eq_full"] = _static_eq_band(x_syn, x_hum, 0.0, 8001.0)
    probes["1b_ltas_eq_0_4.5k"] = _static_eq_band(x_syn, x_hum, 0.0, 4500.0)
    probes["1c_ltas_eq_60_350"] = _static_eq_band(x_syn, x_hum, 60.0, 350.0)
    probes["1d_ltas_eq_4.5_8k"] = _static_eq_band(x_syn, x_hum, 4500.0, 8001.0)

    # 2. Exact DTW sub-band substitutions (mag_h_al in band, mag_s elsewhere)
    for bname, flo, fhi in SUB_BANDS:
        bm = (freqs >= flo) & (freqs < fhi)
        m_mix = mag_s.copy()
        m_mix[bm, :] = mag_h_al[bm, :]
        probes[f"2_band_{bname}"] = _istft(m_mix * np.exp(1j * ph_s), length=L_s)

    # 3. Cepstral Source-Filter decomposition
    log_s = np.log(mag_s)
    log_h = np.log(mag_h_al)
    env_s, exc_s = _cepstral_split(log_s, cutoff=20)
    env_h, exc_h = _cepstral_split(log_h, cutoff=20)

    # 3a: Keep CHIMERA glottal excitation, replace ONLY 0-4.5 kHz vocal-tract envelope
    bm_0_45 = freqs < 4500.0
    log_tract_045 = log_s.copy()
    log_tract_045[bm_0_45, :] = env_h[bm_0_45, :] + exc_s[bm_0_45, :]
    probes["3a_tract_env_0_4.5k"] = _istft(np.exp(log_tract_045) * np.exp(1j * ph_s), length=L_s)
    probes["3b_tract_env_full"] = _istft(np.exp(env_h + exc_s) * np.exp(1j * ph_s), length=L_s)

    env_s_m = env_s.mean(axis=1, keepdims=True)
    env_h_m = env_h.mean(axis=1, keepdims=True)
    probes["3c_tract_mean"] = _istft(np.exp((env_s - env_s_m + env_h_m) + exc_s) * np.exp(1j * ph_s), length=L_s)
    probes["3d_tract_dyn"] = _istft(np.exp((env_h - env_h_m + env_s_m) + exc_s) * np.exp(1j * ph_s), length=L_s)

    # 3e: CHIMERA tract + Human excitation
    probes["3e_human_source_exc"] = _istft(np.exp(env_s + exc_h) * np.exp(1j * ph_s), length=L_s)
    # 3f: CHIMERA tract + Human low-freq 60-350 Hz glottal excitation (harmonics/subharmonics)
    bm_lo = (freqs >= 60.0) & (freqs < 350.0)
    exc_lo_mix = exc_s.copy()
    exc_lo_mix[bm_lo, :] = exc_h[bm_lo, :]
    probes["3f_human_lo_exc_60_350"] = _istft(np.exp(env_s + exc_lo_mix) * np.exp(1j * ph_s), length=L_s)
    # 3g: 0-4.5k tract env + 4.5-8k HF band (both tract & HF sibilants/aspiration, keep 0-4.5k glottal exc)
    log_tr_hf = log_tract_045.copy()
    log_tr_hf[~bm_0_45, :] = log_h[~bm_0_45, :]
    probes["3g_tract_0_4.5k_plus_hf"] = _istft(np.exp(log_tr_hf) * np.exp(1j * ph_s), length=L_s)

    # 4. Voiced vs Unvoiced frames
    lo_en = np.mean(mag_s[(freqs >= 80) & (freqs < 1000)] ** 2, axis=0)
    hi_en = np.mean(mag_s[(freqs >= 2500) & (freqs < 7500)] ** 2, axis=0) + 1e-10
    tot_en = np.mean(mag_s ** 2, axis=0)
    voiced_m = (tot_en >= float(np.percentile(tot_en, 28))) & ((lo_en / hi_en) > 1.8)
    m_v = mag_s.copy(); m_v[:, voiced_m] = mag_h_al[:, voiced_m]
    m_uv = mag_s.copy(); m_uv[:, ~voiced_m] = mag_h_al[:, ~voiced_m]
    probes["4a_human_voiced"] = _istft(m_v * np.exp(1j * ph_s), length=L_s)
    probes["4b_human_unvoiced"] = _istft(m_uv * np.exp(1j * ph_s), length=L_s)

    # 5. Prosody ablations: F0 contour, Rhythm/Pause timing, and combinations!
    x_f0 = _psola_f0_transfer(x_syn, x_hum, sr=SR_WAVLM, ref_for_s=ref_for_s)
    probes["5a_human_f0_psola"] = x_f0
    mag_s_warped = mag_s[:, s_for_ref]
    ph_s_warped = ph_s[:, s_for_ref]
    x_rhy = _griffin_lim_from_mag_and_phase(mag_s_warped, ph_s_warped, len(x_hum), n_iter=6)
    probes["5b_human_rhythm_only"] = x_rhy
    x_f0_rhy = _psola_f0_transfer(x_rhy, x_hum, sr=SR_WAVLM, ref_for_s=np.arange(min(mag_s_warped.shape[1], mag_h.shape[1])))
    probes["5c_human_f0_plus_rhythm"] = x_f0_rhy

    # 5d: 0-4.5k tract env + F0 + rhythm!
    x_tr045 = probes["3a_tract_env_0_4.5k"]
    S_tr = _stft(x_tr045)
    m_tr_w = np.abs(S_tr)[:, s_for_ref]
    p_tr_w = np.angle(S_tr)[:, s_for_ref]
    x_tr_rhy = _griffin_lim_from_mag_and_phase(m_tr_w, p_tr_w, len(x_hum), n_iter=6)
    probes["5d_tract045_plus_prosody"] = _psola_f0_transfer(x_tr_rhy, x_hum, sr=SR_WAVLM, ref_for_s=np.arange(min(m_tr_w.shape[1], mag_h.shape[1])))

    # 6. Magnitude vs Phase
    probes["6_human_mag_synth_ph"] = _istft(mag_h_al * np.exp(1j * ph_s), length=L_s)
    probes["7_human_mag_gl_synth_time"] = _griffin_lim_from_mag_and_phase(mag_h_al, ph_h_al, L_s, n_iter=8)
    probes["8_human_same_utt"] = x_hum.astype(np.float32)
    return probes


def score_batch_simo_ec2(loss_eng: ModernTTSLossEngine, wavs_16k: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    norm_raw = [active_rms_normalize(w, SR_WAVLM).astype(np.float32) for w in wavs_16k]
    norm_cm = [channel_match_16k(w, SR_WAVLM).astype(np.float32) for w in norm_raw]
    simo = loss_eng.sim_o_embeddings(norm_raw, batch_size=16)
    ec2 = loss_eng.ecapa2_embeddings(norm_cm)
    assert simo is not None and ec2 is not None
    return simo, ec2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab-dir", type=Path, default=REPO_ROOT / "out/hill/wild-clone-ab")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "out/hill/sim_o_microscope.json")
    args = ap.parse_args()

    ab_dir = args.ab_dir
    in_dir = ab_dir / "audio/input"
    prof_dir = ab_dir / "profiles"
    refine_dir = ab_dir / "audio/wild_refine"
    cases = build_cases()
    clean_cases = [c for c in cases if c["group"] == "clean"]
    clean_ids = [c["id"] for c in clean_cases]

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)

    # Disjoint TSP held-out references (clip[3]) so we also check cross-sentence ceiling ~0.688!
    tsp_root = Path("/root/datasets/tsp/48k")
    tsp_disjoint_ref: dict[str, Path] = {}
    for cid in ("tsp_ML", "tsp_MH", "tsp_FB", "tsp_FC"):
        spk = cid.split("_")[1]
        wavs = sorted((tsp_root / spk).glob("*.wav"))
        if len(wavs) >= 4:
            tsp_disjoint_ref[cid] = wavs[3]

    # Precompute clean reference embeddings (SIM-o raw & ECAPA2 cm)
    ref_simo: dict[str, np.ndarray] = {}
    ref_ec2: dict[str, np.ndarray] = {}
    cleanref_16k: dict[str, np.ndarray] = {}
    for c in cases:
        cid = c["id"]
        x, sr = load_mono(in_dir / f"{cid}_cleanref.wav")
        x16 = trim_active(resample_audio(active_rms_normalize(x, sr), sr, SR_WAVLM), SR_WAVLM)
        cleanref_16k[cid] = x16.astype(np.float32)
        so, e2 = score_batch_simo_ec2(loss_eng, [x16])
        ref_simo[cid] = so[0]
        ref_ec2[cid] = e2[0]

    disjoint_simo: dict[str, np.ndarray] = {}
    for cid, wp in tsp_disjoint_ref.items():
        x, sr = load_mono(wp)
        x16 = resample_audio(active_rms_normalize(x, sr), sr, SR_WAVLM)
        so, _ = score_batch_simo_ec2(loss_eng, [x16])
        disjoint_simo[cid] = so[0]

    # =========================================================================
    # TRACK B: Direct cross-sentence probes on existing wild_refine/{cid}_s0,s1
    # =========================================================================
    print("=== TRACK B: Direct Probes on Existing 17 Cases (`wild_refine` s0+s1) ===", flush=True)
    track_b_names = [
        "B0_existing_wild_refine",
        "B1_ltas_0_8k",
        "B2_ltas_60_350",
        "B3_ltas_0_4.5k",
        "B4_ltas_4.5_8k",
        "B5_f0_shift_iqr",
        "B6_tempo_stretch",
        "B7_f0_plus_tempo",
        "B8_ltas_plus_f0_tempo",
    ]
    tb_embs_so: dict[str, dict[str, np.ndarray]] = {p: {} for p in track_b_names}
    tb_embs_ec2: dict[str, dict[str, np.ndarray]] = {p: {} for p in track_b_names}

    for c in cases:
        cid = c["id"]
        xref = cleanref_16k[cid]
        pair_wavs: dict[str, list[np.ndarray]] = {p: [] for p in track_b_names}
        for si in (0, 1):
            xs, srs = load_mono(refine_dir / f"{cid}_s{si}.wav")
            xs16 = resample_audio(active_rms_normalize(xs, srs), srs, SR_WAVLM).astype(np.float32)
            pair_wavs["B0_existing_wild_refine"].append(xs16)
            pair_wavs["B1_ltas_0_8k"].append(_static_eq_band(xs16, xref, 0.0, 8001.0))
            pair_wavs["B2_ltas_60_350"].append(_static_eq_band(xs16, xref, 60.0, 350.0))
            pair_wavs["B3_ltas_0_4.5k"].append(_static_eq_band(xs16, xref, 0.0, 4500.0))
            pair_wavs["B4_ltas_4.5_8k"].append(_static_eq_band(xs16, xref, 4500.0, 8001.0))
            x_f0 = _psola_f0_transfer(xs16, xref, sr=SR_WAVLM, ref_for_s=None)
            pair_wavs["B5_f0_shift_iqr"].append(x_f0)
            x_tmp = _time_stretch_match(xs16, xref)
            pair_wavs["B6_tempo_stretch"].append(x_tmp)
            x_f0_tmp = _time_stretch_match(x_f0, xref)
            pair_wavs["B7_f0_plus_tempo"].append(x_f0_tmp)
            pair_wavs["B8_ltas_plus_f0_tempo"].append(_static_eq_band(x_f0_tmp, xref, 0.0, 8001.0))

        flat_w = [pair_wavs[p][si] for p in track_b_names for si in (0, 1)]
        so_b, e2_b = score_batch_simo_ec2(loss_eng, flat_w)
        for pi, pname in enumerate(track_b_names):
            m_so = 0.5 * (so_b[2 * pi] + so_b[2 * pi + 1])
            m_so /= max(float(np.linalg.norm(m_so)), 1e-8)
            m_e2 = 0.5 * (e2_b[2 * pi] + e2_b[2 * pi + 1])
            m_e2 /= max(float(np.linalg.norm(m_e2)), 1e-8)
            tb_embs_so[pname][cid] = m_so
            tb_embs_ec2[pname][cid] = m_e2

    tb_summary: dict[str, Any] = {}
    for pname in track_b_names:
        cl_so, cl_id, cl_mrg, cl_e2 = [], [], [], []
        for cid in clean_ids:
            scs = {o: float(tb_embs_so[pname][cid] @ ref_simo[o]) for o in clean_ids}
            cl_so.append(scs[cid])
            cl_id.append(1.0 if max(scs, key=lambda o: scs[o]) == cid else 0.0)
            cl_mrg.append(scs[cid] - max(v for o, v in scs.items() if o != cid))
            cl_e2.append(float(tb_embs_ec2[pname][cid] @ ref_ec2[cid]))
        wi_so = [float(tb_embs_so[pname][c["id"]] @ ref_simo[c["id"]]) for c in cases if c["group"] == "wild"]
        tb_summary[pname] = {
            "clean12_sim_o": round(float(np.mean(cl_so)), 4),
            "clean12_id_pct": round(100.0 * float(np.mean(cl_id)), 1),
            "clean12_margin": round(float(np.mean(cl_mrg)), 4),
            "clean12_ec2": round(float(np.mean(cl_e2)), 4),
            "wild5_sim_o": round(float(np.mean(wi_so)), 4),
        }
        s = tb_summary[pname]
        print(
            f"  {pname:24s} | Clean12 SIM-o={s['clean12_sim_o']:.4f} (ID={s['clean12_id_pct']:5.1f}%, mrg={s['clean12_margin']:+.4f}) "
            f"EC2={s['clean12_ec2']:.4f} | Wild5 SIM-o={s['wild5_sim_o']:.4f}",
            flush=True,
        )

    # =========================================================================
    # TRACK A: Exact Same-Sentence DTW Causal Microscope across all 17 cases
    # =========================================================================
    print("\n=== TRACK A: Same-Sentence Exact DTW Causal Microscope (17 Cases) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="chimera_simo_micro_") as td:
        td_p = Path(td)
        unique_refs = sorted({str(in_dir / f"{c['id']}_cleanref.wav") for c in cases})
        texts = transcribe_wavs([Path(p) for p in unique_refs], td_p)

        conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
        daemon = PersistentRenderDaemon(REPO_ROOT / "target/release/chimera", num_jobs=12, fs=24000, conformer_path=conf_p)
        try:
            plans = []
            jobs = []
            for c in cases:
                cid = c["id"]
                txt = texts[str(in_dir / f"{cid}_cleanref.wav")]
                sex = c["sex"]
                plans.append({"id": f"m_{cid}", "text": txt, "body": sex, "tail": 0.12})
                prof = json.loads((prof_dir / f"{cid}_refine.voice.json").read_text())
                jobs.append({"stem": f"{cid}_ref", "plan_id": f"m_{cid}", "profile": prof})
                jobs.append({"stem": f"{cid}_stk", "plan_id": f"m_{cid}", "profile": {"base": sex}})
            daemon.plan(plans)
            daemon.render(td_p, jobs)
        finally:
            daemon.close()

        ta_probes: dict[str, dict[str, np.ndarray]] = {}
        ta_ec2: dict[str, dict[str, np.ndarray]] = {}
        ta_probe_names: list[str] | None = None

        for c in cases:
            cid = c["id"]
            xh16 = cleanref_16k[cid]
            xs, srs = load_mono(td_p / f"{cid}_ref.wav")
            xs16 = trim_active(resample_audio(active_rms_normalize(xs, srs), srs, SR_WAVLM), SR_WAVLM).astype(np.float32)
            xk, srk = load_mono(td_p / f"{cid}_stk.wav")
            xk16 = trim_active(resample_audio(active_rms_normalize(xk, srk), srk, SR_WAVLM), SR_WAVLM).astype(np.float32)

            probes = build_same_sentence_probes(xs16, xh16, xk16)
            if ta_probe_names is None:
                ta_probe_names = list(probes.keys())
                for pn in ta_probe_names:
                    ta_probes[pn] = {}
                    ta_ec2[pn] = {}
            pnames = list(probes.keys())
            so_p, e2_p = score_batch_simo_ec2(loss_eng, [probes[pn] for pn in pnames])
            for bi, pn in enumerate(pnames):
                ta_probes[pn][cid] = so_p[bi]
                ta_ec2[pn][cid] = e2_p[bi]

    assert ta_probe_names is not None
    ta_summary: dict[str, Any] = {}
    base_so_c = float(np.mean([float(ta_probes["0a_synth_same_sent"][cid] @ ref_simo[cid]) for cid in clean_ids]))
    ceil_so_c = 1.0
    print(f"{'Probe':28s} | {'C12 SIM-o':>9s} {'ΔSIM-o':>7s} {'ID%':>5s} {'Mrg':>7s} | {'C12 EC2':>7s} | {'TSP-X SIM-o':>11s} | {'W5 SIM-o':>8s}")
    print("-" * 102)
    per_case_ta: dict[str, dict[str, float]] = {c["id"]: {} for c in cases}

    for pn in ta_probe_names:
        cl_so, cl_id, cl_mrg, cl_e2 = [], [], [], []
        for cid in clean_ids:
            scs = {o: float(ta_probes[pn][cid] @ ref_simo[o]) for o in clean_ids}
            cl_so.append(scs[cid])
            cl_id.append(1.0 if max(scs, key=lambda o: scs[o]) == cid else 0.0)
            cl_mrg.append(scs[cid] - max(v for o, v in scs.items() if o != cid))
            cl_e2.append(float(ta_ec2[pn][cid] @ ref_ec2[cid]))
        tsp_x_so = [float(ta_probes[pn][cid] @ disjoint_simo[cid]) for cid in disjoint_simo]
        wi_so = [float(ta_probes[pn][c["id"]] @ ref_simo[c["id"]]) for c in cases if c["group"] == "wild"]

        for c in cases:
            cid = c["id"]
            if pn in ("0a_synth_same_sent", "1a_ltas_eq_full", "2_band_60_350", "2_band_4.5k_8k", "3a_tract_env_0_4.5k", "3b_tract_env_full", "3e_human_source_exc", "3f_human_lo_exc_60_350", "5a_human_f0_psola", "5c_human_f0_plus_rhythm", "5d_tract045_plus_prosody"):
                per_case_ta[cid][pn] = round(float(ta_probes[pn][cid] @ ref_simo[cid]), 4)

        m_so = float(np.mean(cl_so))
        m_id = 100.0 * float(np.mean(cl_id))
        m_mrg = float(np.mean(cl_mrg))
        m_e2 = float(np.mean(cl_e2))
        m_tx = float(np.mean(tsp_x_so)) if tsp_x_so else 0.0
        m_wi = float(np.mean(wi_so))
        ta_summary[pn] = {
            "clean12_sim_o": round(m_so, 4),
            "delta_sim_o": round(m_so - base_so_c, 4),
            "clean12_id_pct": round(m_id, 1),
            "clean12_margin": round(m_mrg, 4),
            "clean12_ec2": round(m_e2, 4),
            "tsp_cross_utt_sim_o": round(m_tx, 4),
            "wild5_sim_o": round(m_wi, 4),
        }
        print(
            f"{pn:28s} | {m_so:9.4f} {m_so-base_so_c:+7.4f} {m_id:4.1f}% {m_mrg:+7.4f} | {m_e2:7.4f} | {m_tx:11.4f} | {m_wi:8.4f}",
            flush=True,
        )

    print("\n=== PER-CASE KEY BREAKDOWN (Clean-12 & Wild-5 Same-Sentence SIM-o) ===")
    for c in cases:
        cid = c["id"]
        d = per_case_ta[cid]
        print(
            f"  {cid:15s}: base={d['0a_synth_same_sent']:.3f} | LTAS={d['1a_ltas_eq_full']:.3f} | "
            f"60-350={d['2_band_60_350']:.3f} HF4.5-8={d['2_band_4.5k_8k']:.3f} | "
            f"Tract0-4.5={d['3a_tract_env_0_4.5k']:.3f} SrcExc={d['3e_human_source_exc']:.3f} LoExc={d['3f_human_lo_exc_60_350']:.3f} | "
            f"F0={d['5a_human_f0_psola']:.3f} Prosody={d['5c_human_f0_plus_rhythm']:.3f} Tr+Pros={d['5d_tract045_plus_prosody']:.3f}"
        )

    out_obj = {
        "track_b_cross_sentence": tb_summary,
        "track_a_same_sentence": ta_summary,
        "per_case_same_sentence": per_case_ta,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nSaved SIM-o Causal Microscope -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
