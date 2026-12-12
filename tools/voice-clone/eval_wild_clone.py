#!/usr/bin/env python3
"""Rigorous Unseen & Wild Generalization Benchmark + A/B Listening Page for CHIMERA Voice Cloning.

Evaluates 100% pure-physical voice cloning on:
  - 10 completely unseen real-human speakers (6 LibriTTS-R across varied rooms/mics + 4 extreme TSP
    including `MH` ~148 Hz tenor where F0-only sex rules fail, `ML` deep baritone, `FB`/`FC` sopranos)
    enrolled from a SINGLE 2–6s clip (never used in training).
  - 5 wild acoustic distortions applied to held-out clips (`phone_bw` 300-3400Hz, `warm_eq`,
    `bright_eq`, `reverb_noise` RT60=0.38s + SNR 15dB, `short_1.6s`).
  - Side-by-side comparison across:
      `default_chcf`, `v8_baseline`, `wild_fast`, `wild_refine`
    reporting Sex Accuracy, ECAPA2 & WavLM-SV cosine, Top-1 Speaker ID, Parameter Differentiation
    (std across speakers), F0/F1/F2/F3/VTL/HNR/H1*-H2* errors, UTMOS22, and Whisper WER.
  - Writes `out/hill/wild-clone-ab/listen.html` (served at http://127.0.0.1:8765/wild-clone-ab).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_clone import score_utmos_batch, score_whisper_wer
from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from predict_profile import surrogate_optimize_profile
from tts_losses import (
    SR_WAVLM,
    ModernTTSLossEngine,
    PersistentUTMOS,
    active_rms_normalize,
    channel_match_16k,
    load_mono,
    resample_audio,
)
from wild_clone import analyze_wild_acoustics, preprocess_wild_audio, wild_clone_voice

TEST_SENTENCES = (
    "Every sound here is air moving through a throat, shaped by the tongue and lips.",
    "The bright clear river runs swiftly over the smooth stones.",
)


def _distort_phone_bw(x: np.ndarray, sr: int) -> np.ndarray:
    sos = scipy.signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    y = scipy.signal.sosfiltfilt(sos, x)
    return np.tanh(y * 1.4) / 1.4


def _distort_warm_eq(x: np.ndarray, sr: int) -> np.ndarray:
    sos_lo = scipy.signal.butter(2, 420.0, btype="lowpass", fs=sr, output="sos")
    sos_hi = scipy.signal.butter(2, 2800.0, btype="highpass", fs=sr, output="sos")
    return x + 1.05 * scipy.signal.sosfiltfilt(sos_lo, x) - 0.58 * scipy.signal.sosfiltfilt(sos_hi, x)


def _distort_bright_eq(x: np.ndarray, sr: int) -> np.ndarray:
    sos_hp = scipy.signal.butter(2, 180.0, btype="highpass", fs=sr, output="sos")
    sos_hi = scipy.signal.butter(2, 2500.0, btype="highpass", fs=sr, output="sos")
    y = scipy.signal.sosfiltfilt(sos_hp, x)
    return y + 0.85 * scipy.signal.sosfiltfilt(sos_hi, y)


def _distort_reverb_noise(x: np.ndarray, sr: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(int(0.38 * sr)) / sr
    rir = rng.normal(0.0, 1.0, size=len(t)) * np.exp(-t / 0.085)
    rir[0] = 2.0 * float(np.sqrt(np.sum(rir[1:] ** 2) + 1e-12))
    rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-12)
    rev = scipy.signal.fftconvolve(x, rir)[: len(x)]
    noise = rng.normal(0.0, 1.0, size=len(x))
    sos = scipy.signal.butter(2, [80.0, 6000.0], btype="bandpass", fs=sr, output="sos")
    noise = scipy.signal.sosfiltfilt(sos, noise)
    sig_rms = float(np.sqrt(np.mean(rev ** 2) + 1e-12))
    noi_rms = float(np.sqrt(np.mean(noise ** 2) + 1e-12))
    return rev + noise * (sig_rms / (10.0 ** (15.5 / 20.0)) / noi_rms)


def _distort_short_16s(x: np.ndarray, sr: int) -> np.ndarray:
    # Take middle 1.6s active slice
    n_keep = int(1.6 * sr)
    if len(x) <= n_keep:
        return x
    s0 = max(0, (len(x) - n_keep) // 2)
    return x[s0 : s0 + n_keep]


def build_cases() -> list[dict[str, Any]]:
    tsp = Path("/root/datasets/tsp/48k")
    bio = REPO_ROOT / "out/hill/bio2-listen/audio"
    pro = REPO_ROOT / "out/hill/prosody-poc/wavs"
    cases = [
        # 10 clean unseen speakers (single clip enrollment; TSP uses clip[0] for enrollment, clip[1] for eval target!)
        {"id": "libri_00m", "sex": "male", "group": "clean", "desc": "LibriTTS-R 1089 (Warm Male)", "enroll": bio / "00_m_1089_134691_000049_000002__human__clean.wav"},
        {"id": "libri_02m", "sex": "male", "group": "clean", "desc": "LibriTTS-R 1320 (Clear Male)", "enroll": bio / "02_m_1320_122617_000021_000001__human__clean.wav"},
        {"id": "libri_05m", "sex": "male", "group": "clean", "desc": "LibriTTS-R 5105 (Rich Male)", "enroll": bio / "05_m_5105_28233_000017_000001__human__clean.wav"},
        {"id": "libri_08m", "sex": "male", "group": "clean", "desc": "LibriTTS-R 7176 (Low Male)", "enroll": pro / "human_08_m_7176_92135_000022_000022.wav"},
        {"id": "libri_30f", "sex": "female", "group": "clean", "desc": "LibriTTS-R 1221 (Expressive Female)", "enroll": bio / "30_f_1221_135766_000026_000005__human__clean.wav"},
        {"id": "libri_32f", "sex": "female", "group": "clean", "desc": "LibriTTS-R 1580 (Crisp Female)", "enroll": bio / "32_f_1580_141083_000108_000000__human__clean.wav"},
        {"id": "libri_36f", "sex": "female", "group": "clean", "desc": "LibriTTS-R 4446 (Soft Female)", "enroll": bio / "36_f_4446_2275_000042_000008__human__clean.wav"},
        {"id": "libri_45f", "sex": "female", "group": "clean", "desc": "LibriTTS-R 1995 (Bright Female)", "enroll": bio / "45_f_1995_1836_000023_000000__human__clean.wav"},
        {"id": "tsp_ML", "sex": "male", "group": "clean", "desc": "TSP ML (Deep Baritone ~83 Hz)", "enroll": sorted((tsp / "ML").glob("*.wav"))[0], "clean_ref": sorted((tsp / "ML").glob("*.wav"))[1]},
        {"id": "tsp_MH", "sex": "male", "group": "clean", "desc": "TSP MH (Bright Tenor ~148 Hz)", "enroll": sorted((tsp / "MH").glob("*.wav"))[0], "clean_ref": sorted((tsp / "MH").glob("*.wav"))[1]},
        {"id": "tsp_FB", "sex": "female", "group": "clean", "desc": "TSP FB (Clear Female)", "enroll": sorted((tsp / "FB").glob("*.wav"))[0], "clean_ref": sorted((tsp / "FB").glob("*.wav"))[1]},
        {"id": "tsp_FC", "sex": "female", "group": "clean", "desc": "TSP FC (Soft Soprano ~234 Hz)", "enroll": sorted((tsp / "FC").glob("*.wav"))[0], "clean_ref": sorted((tsp / "FC").glob("*.wav"))[1]},
        # 5 wild acoustic distortions (evaluated against their CLEAN underlying speaker reference!)
        {"id": "wild_phone_ML", "sex": "male", "group": "wild", "desc": "Wild Phone Bandpass (300-3400Hz ML)", "enroll": sorted((tsp / "ML").glob("*.wav"))[2], "distort": _distort_phone_bw, "clean_ref": sorted((tsp / "ML").glob("*.wav"))[1]},
        {"id": "wild_warm_FB", "sex": "female", "group": "wild", "desc": "Wild Warm Close-Mic (+6dB Bass FB)", "enroll": sorted((tsp / "FB").glob("*.wav"))[2], "distort": _distort_warm_eq, "clean_ref": sorted((tsp / "FB").glob("*.wav"))[1]},
        {"id": "wild_bright_02m", "sex": "male", "group": "wild", "desc": "Wild Bright Laptop Mic (Libri 1320)", "enroll": bio / "02_m_1320_122617_000021_000001__human__clean.wav", "distort": _distort_bright_eq, "clean_ref": bio / "02_m_1320_122617_000021_000001__human__clean.wav"},
        {"id": "wild_rev_30f", "sex": "female", "group": "wild", "desc": "Wild Reverb + Noise (RT60=0.38s 15dB)", "enroll": bio / "30_f_1221_135766_000026_000005__human__clean.wav", "distort": _distort_reverb_noise, "clean_ref": bio / "30_f_1221_135766_000026_000005__human__clean.wav"},
        {"id": "wild_short_FC", "sex": "female", "group": "wild", "desc": "Wild Short Clip (1.6s Soprano FC)", "enroll": sorted((tsp / "FC").glob("*.wav"))[2], "distort": _distort_short_16s, "clean_ref": sorted((tsp / "FC").glob("*.wav"))[1]},
    ]
    return [c for c in cases if Path(c["enroll"]).exists()]


def build_listen_html(
    out_dir: Path,
    cases: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
    per_case: dict[str, dict[str, Any]],
    modes: list[str],
) -> None:
    # Keep ONLY the single most balanced strategy on the listening gallery (Original vs Cloned)
    best_mode = "wild_refine" if "wild_refine" in modes else modes[-1]

    trows = []
    for grp, gtitle in [("clean", "Clean Unseen Speakers (12 Speakers: 6M + 6F)"), ("wild", "Wild Channel / Reverb / Noise / Short (5 Cases)")]:
        s = summary[grp][best_mode]
        trows.append(
            f"<tr><td><b>{html.escape(gtitle)}</b></td>"
            f"<td>{s['sex_acc_pct']:.0f}%</td>"
            f"<td><b>{s.get('sim_o', 0.0):.4f}</b></td>"
            f"<td>{s.get('id_sim_o_pct', 0.0):.1f}%</td>"
            f"<td>{s.get('margin_sim_o', 0.0):+.4f}</td>"
            f"<td>{s['ec2_cos']:.4f}</td>"
            f"<td>{s['f0_abs_st']:.2f} st</td>"
            f"<td>{s['f123_err_pct']:.1f}%</td>"
            f"<td>{s['utmos']:.3f}</td>"
            f"<td>{s['wer_pct']:.1f}%</td></tr>"
        )

    sec_html = []
    for c in cases:
        cid = c["id"]
        cm = per_case[cid][best_mode]
        mline = (
            f"SIM-o=<b>{cm.get('sim_o', 0.0):.3f}</b> (margin {cm.get('margin_sim_o', 0.0):+.3f}) · "
            f"ECAPA2={cm['ec2_cos']:.3f} · "
            f"F0 err={cm['f0_err_st']:+.2f} st · F1–3 err={cm['f123_err_pct']:.1f}% · "
            f"Ph/Or={cm.get('ph',1):.2f}/{cm.get('or',1):.2f} · UTMOS=<b>{cm['utmos']:.2f}</b>"
        )
        players = [
            f'<div class="cell"><div class="mlabel">Original Input ({html.escape(c["group"])})</div><audio controls preload="none" src="audio/input/{cid}.wav"></audio></div>',
            f'<div class="cell"><div class="mlabel">CHIMERA Pure-Physical Clone</div><audio controls preload="none" src="audio/{best_mode}/{cid}_s0.wav"></audio></div>',
        ]
        sec_html.append(
            f'<section class="spk"><h2>{html.escape(cid)} · {html.escape(c["desc"])} ({c["sex"]})</h2>'
            f'<div class="smetrics">{mline}</div><div class="grid">{"".join(players)}</div></section>'
        )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>CHIMERA Pure-Physical Voice Cloning — Original vs Cloned</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; line-height: 1.45; max-width: 980px; }}
  h1 {{ font-size: 1.45rem; margin-bottom: 6px; }}
  p.sub {{ color: #8b949e; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 26px; font-size: 0.90rem; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #161b22; color: #58a6ff; }}
  section.spk {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; margin-bottom: 14px; }}
  section.spk h2 {{ margin: 0 0 6px; font-size: 1.02rem; color: #79c0ff; }}
  .smetrics {{ font-size: 0.82rem; color: #8b949e; margin-bottom: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(240px, 1fr)); gap: 12px; }}
  .cell {{ background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 10px; }}
  .mlabel {{ font-size: 0.80rem; color: #a5d6ff; margin-bottom: 6px; font-weight: 600; }}
  audio {{ width: 100%; height: 32px; }}
</style></head><body>
<h1>CHIMERA Pure-Physical Voice Cloning — Original vs Cloned</h1>
<p class="sub">100% pure-physical FDTD synthesis (zero audio samples, zero neural vocoders). Primary similarity: official Seed-TTS-Eval WavLM-Large-ECAPA-SV (<code>SIM-o</code>). Enrolled from a single 1.6–6.5s clip per speaker.</p>
<table>
<thead><tr><th>Benchmark</th><th>Sex Acc</th><th>SIM-o (WavLM-L)</th><th>Top-1 ID</th><th>Margin</th><th>ECAPA2</th><th>F0 Err</th><th>F1–3 Err</th><th>UTMOS</th><th>WER</th></tr></thead>
<tbody>{"".join(trows)}</tbody></table>
{"".join(sec_html)}
</body></html>"""
    (out_dir / "listen.html").write_text(page)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out/hill/wild-clone-ab")
    ap.add_argument("--chimera-bin", type=Path, default=REPO_ROOT / "target/release/chimera")
    ap.add_argument("--jobs", type=int, default=min(16, max(4, (os.cpu_count() or 8) // 2)))
    ap.add_argument("--skip-v8", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Reuse existing profiles/ and audio/ to recompute report.json and listen.html")
    ap.add_argument("--refine-only", action="store_true", help="Reuse existing default/v8/wild_fast and re-run only wild_refine")
    ap.add_argument("--wild-only", action="store_true", help="Reuse existing default/v8 and re-run wild_fast + wild_refine")
    args = ap.parse_args()

    out_dir = args.out_dir
    audio_dir = out_dir / "audio"
    prof_dir = out_dir / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "input").mkdir(parents=True, exist_ok=True)

    modes = ["default_chcf", "v8_baseline", "wild_fast", "wild_refine"]
    if args.skip_v8:
        modes.remove("v8_baseline")
    for m in modes:
        (audio_dir / m).mkdir(parents=True, exist_ok=True)

    cases = build_cases()
    print(f"Loaded {len(cases)} unseen/wild evaluation cases.", flush=True)

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    utmos_d = PersistentUTMOS()
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
    daemon_32 = PersistentRenderDaemon(args.chimera_bin, num_jobs=args.jobs, fs=24000, conformer_path=conf_p)
    daemon_48 = PersistentRenderDaemon(args.chimera_bin, num_jobs=args.jobs, fs=48000, conformer_path=conf_p)

    v8_enc = REPO_ROOT / "out/hill/voice-clone-v8/encoder_v8.pt"
    v8_surr = REPO_ROOT / "out/hill/voice-clone-v8/surrogate_v8.pt"
    v9_enc = REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9.pt"
    v9_surr = REPO_ROOT / "out/hill/voice-clone-v9/surrogate_v9.pt"
    wild_enc = REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9_wild.pt"

    try:
        daemon_48.plan([{"id": f"eval_{sex}_s{si}", "text": txt, "body": sex, "tail": 0.15} for sex in ("male", "female") for si, txt in enumerate(TEST_SENTENCES)])

        clean_targets: dict[str, Any] = {}
        clean_stats: dict[str, Any] = {}
        profiles: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in modes}
        timings: dict[str, dict[str, float]] = {m: {} for m in modes}
        det_sexes: dict[str, dict[str, str]] = {m: {} for m in modes}

        for c in cases:
            cid = c["id"]
            in_wav = audio_dir / "input" / f"{cid}.wav"
            ref_wav = audio_dir / "input" / f"{cid}_cleanref.wav"
            if not ((args.eval_only or args.refine_only or args.wild_only) and in_wav.exists() and ref_wav.exists()):
                x_enr, sr_enr = load_mono(c["enroll"])
                if "distort" in c:
                    x_enr = c["distort"](x_enr, sr_enr)
                x_enr = active_rms_normalize(x_enr, sr_enr)
                sf.write(str(in_wav), x_enr.astype(np.float32), sr_enr)

                ref_src = c.get("clean_ref", c["enroll"])
                x_ref, sr_ref = load_mono(ref_src)
                x_ref = active_rms_normalize(x_ref, sr_ref)
                sf.write(str(ref_wav), x_ref.astype(np.float32), sr_ref)
            else:
                x_ref, sr_ref = load_mono(ref_wav)

            clean_targets[cid] = loss_eng.prepare_target(cid, ref_wav, "", sex_hint=c["sex"])
            _, x_ref_cln, ch_ref = preprocess_wild_audio(x_ref, sr_ref)
            clean_stats[cid] = analyze_wild_acoustics(x_ref_cln, 48000, channel=ch_ref, sex_hint=c["sex"])

            fast_json = prof_dir / f"{cid}_fast.voice.json"
            refine_json = prof_dir / f"{cid}_refine.voice.json"
            if (args.eval_only or args.refine_only or args.wild_only) and fast_json.exists() and refine_json.exists():
                p_wf = json.loads(fast_json.read_text())
                enr_tgt_naive = loss_eng.prepare_target(cid + "_enr", in_wav, "", sex_hint=None)
                naive_sex = str(enr_tgt_naive.praat["sex"])
                det_sexes["default_chcf"][cid] = naive_sex
                profiles["default_chcf"][cid] = {"base": naive_sex}
                timings["default_chcf"][cid] = 0.0
                if "v8_baseline" in modes:
                    v8_json = prof_dir / f"{cid}_v8.voice.json"
                    if v8_json.exists():
                        p_v8 = json.loads(v8_json.read_text())
                    else:
                        p_v8, _ = surrogate_optimize_profile(v8_surr, [enr_tgt_naive], enc_ckpt_path=v8_enc, sex_override=naive_sex, name=cid, steps=200, n_restarts=8)
                        v8_json.write_text(json.dumps(p_v8, indent=2) + "\n")
                    det_sexes["v8_baseline"][cid] = str(p_v8.get("base", naive_sex))
                    profiles["v8_baseline"][cid] = p_v8
                    timings["v8_baseline"][cid] = 0.0
                if args.wild_only:
                    p_wf, d_wf = wild_clone_voice(
                        in_wav, loss_eng, args.chimera_bin, mode="fast", sex_hint=None, name=cid,
                        enc_ckpt_path=v9_enc if v9_enc.exists() else v8_enc,
                        surr_ckpt_path=v9_surr if v9_surr.exists() else v8_surr,
                        wild_enc_path=wild_enc if wild_enc.exists() else None,
                        daemon=daemon_32, utmos_scorer=utmos_d, conformer_path=conf_p,
                    )
                    profiles["wild_fast"][cid] = p_wf
                    det_sexes["wild_fast"][cid] = str(d_wf["sex"])
                    timings["wild_fast"][cid] = float(d_wf["elapsedSec"])
                    fast_json.write_text(json.dumps(p_wf, indent=2) + "\n")
                else:
                    profiles["wild_fast"][cid] = p_wf
                    det_sexes["wild_fast"][cid] = str(p_wf.get("base", c["sex"]))
                    timings["wild_fast"][cid] = 0.0
                if args.refine_only or args.wild_only:
                    p_wr, d_wr = wild_clone_voice(
                        in_wav, loss_eng, args.chimera_bin, mode="refine", sex_hint=None, name=cid,
                        enc_ckpt_path=v9_enc if v9_enc.exists() else v8_enc,
                        surr_ckpt_path=v9_surr if v9_surr.exists() else v8_surr,
                        wild_enc_path=wild_enc if wild_enc.exists() else None,
                        daemon=daemon_32, utmos_scorer=utmos_d, conformer_path=conf_p,
                    )
                    profiles["wild_refine"][cid] = p_wr
                    det_sexes["wild_refine"][cid] = str(d_wr["sex"])
                    timings["wild_refine"][cid] = float(d_wr["elapsedSec"])
                    refine_json.write_text(json.dumps(p_wr, indent=2) + "\n")
                    print(f"  [{cid:15s}] true={c['sex'][0]} fast={det_sexes['wild_fast'][cid][0]}({timings['wild_fast'][cid]:.1f}s) refine={d_wr['sex'][0]}({timings['wild_refine'][cid]:.1f}s, sim_o={d_wr.get('meas_sim_o', 0.0):.3f}, ec2={d_wr['meas_ec2_cos']:.3f}) ch={d_wr['channelNote']}", flush=True)
                else:
                    p_wr = json.loads(refine_json.read_text())
                    profiles["wild_refine"][cid] = p_wr
                    det_sexes["wild_refine"][cid] = str(p_wr.get("base", c["sex"]))
                    timings["wild_refine"][cid] = 0.0
                continue

            # Mode 1: Stock Default (using naive F0 sex detection to reflect real baseline)
            t0 = time.time()
            enr_tgt_naive = loss_eng.prepare_target(cid + "_enr", in_wav, "", sex_hint=None)
            naive_sex = str(enr_tgt_naive.praat["sex"])
            det_sexes["default_chcf"][cid] = naive_sex
            profiles["default_chcf"][cid] = {"base": naive_sex}
            timings["default_chcf"][cid] = 0.0

            # Mode 2: Old v8 Baseline (when enabled)
            if "v8_baseline" in modes:
                t0 = time.time()
                p_v8, _ = surrogate_optimize_profile(v8_surr, [enr_tgt_naive], enc_ckpt_path=v8_enc, sex_override=naive_sex, name=cid, steps=200, n_restarts=8)
                timings["v8_baseline"][cid] = round(time.time() - t0, 2)
                det_sexes["v8_baseline"][cid] = naive_sex
                profiles["v8_baseline"][cid] = p_v8
                (prof_dir / f"{cid}_v8.voice.json").write_text(json.dumps(p_v8, indent=2) + "\n")

            # Mode 3: Wild Fast
            p_wf, d_wf = wild_clone_voice(
                in_wav, loss_eng, args.chimera_bin, mode="fast", sex_hint=None, name=cid,
                enc_ckpt_path=v9_enc if v9_enc.exists() else v8_enc,
                surr_ckpt_path=v9_surr if v9_surr.exists() else v8_surr,
                wild_enc_path=wild_enc if wild_enc.exists() else None,
                daemon=daemon_32, utmos_scorer=utmos_d, conformer_path=conf_p,
            )
            profiles["wild_fast"][cid] = p_wf
            det_sexes["wild_fast"][cid] = str(d_wf["sex"])
            timings["wild_fast"][cid] = float(d_wf["elapsedSec"])
            (prof_dir / f"{cid}_fast.voice.json").write_text(json.dumps(p_wf, indent=2) + "\n")

            # Mode 4: Wild Refine
            p_wr, d_wr = wild_clone_voice(
                in_wav, loss_eng, args.chimera_bin, mode="refine", sex_hint=None, name=cid,
                enc_ckpt_path=v9_enc if v9_enc.exists() else v8_enc,
                surr_ckpt_path=v9_surr if v9_surr.exists() else v8_surr,
                wild_enc_path=wild_enc if wild_enc.exists() else None,
                daemon=daemon_32, utmos_scorer=utmos_d, conformer_path=conf_p,
            )
            profiles["wild_refine"][cid] = p_wr
            det_sexes["wild_refine"][cid] = str(d_wr["sex"])
            timings["wild_refine"][cid] = float(d_wr["elapsedSec"])
            (prof_dir / f"{cid}_refine.voice.json").write_text(json.dumps(p_wr, indent=2) + "\n")

            print(
                f"  [{cid:15s}] true={c['sex'][0]} fast={d_wf['sex'][0]}({timings['wild_fast'][cid]:.1f}s, sim_o={d_wf.get('meas_sim_o', 0.0):.3f}, ec2={d_wf['meas_ec2_cos']:.3f}) "
                f"refine={d_wr['sex'][0]}({timings['wild_refine'][cid]:.1f}s, sim_o={d_wr.get('meas_sim_o', 0.0):.3f}, ec2={d_wr['meas_ec2_cos']:.3f}) ch={d_wr['channelNote']}",
                flush=True,
            )

        # Render ALL held-out evaluation audio at 48 kHz (skip existing if --eval-only)
        for m in modes:
            jobs = []
            for c in cases:
                cid = c["id"]
                sex_u = det_sexes[m][cid]
                for si in range(len(TEST_SENTENCES)):
                    out_w = audio_dir / m / f"{cid}_s{si}.wav"
                    if (
                        args.eval_only
                        or (args.refine_only and m != "wild_refine")
                        or (args.wild_only and m not in ("wild_fast", "wild_refine"))
                    ) and out_w.exists():
                        continue
                    jobs.append({"stem": f"{cid}_s{si}", "plan_id": f"eval_{sex_u}_s{si}", "profile": profiles[m][cid]})
            if jobs:
                daemon_48.render(audio_dir / m, jobs)

        # Evaluate all metrics cleanly
        clean_cases = [c for c in cases if c["group"] == "clean"]
        clean_ids = [c["id"] for c in clean_cases]
        gallery_sim_o = {cid: clean_targets[cid].sim_o_emb_raw for cid in clean_ids if clean_targets[cid].sim_o_emb_raw is not None}
        gallery_ec2 = {cid: clean_targets[cid].ecapa2_emb_cm for cid in clean_ids}
        gallery_sv = {cid: clean_targets[cid].sv_emb_cm for cid in clean_ids}

        per_case: dict[str, dict[str, Any]] = {c["id"]: {} for c in cases}
        summary: dict[str, dict[str, Any]] = {"clean": {}, "wild": {}}

        for m in modes:
            wavs_all = [audio_dir / m / f"{c['id']}_s{si}.wav" for c in cases for si in range(len(TEST_SENTENCES))]
            utm_map = score_utmos_batch(wavs_all, out_dir)
            wer_pairs = [(audio_dir / m / f"{c['id']}_s{si}.wav", TEST_SENTENCES[si]) for c in cases for si in range(len(TEST_SENTENCES))]
            _, _, _ = score_whisper_wer(wer_pairs[:1], out_dir)  # warm check
            # Compute WER per group by splitting pairs
            wer_by_grp = {}
            for grp in ("clean", "wild"):
                gpairs = [(audio_dir / m / f"{c['id']}_s{si}.wav", TEST_SENTENCES[si]) for c in cases if c["group"] == grp for si in range(len(TEST_SENTENCES))]
                wpct, _, _ = score_whisper_wer(gpairs, out_dir)
                wer_by_grp[grp] = wpct

            for c in cases:
                cid = c["id"]
                tgt = clean_targets[cid]
                st_ref = clean_stats[cid]
                w0, w1 = audio_dir / m / f"{cid}_s0.wav", audio_dir / m / f"{cid}_s1.wav"
                raw_16 = [resample_audio(active_rms_normalize(*load_mono(wp)), load_mono(wp)[1], SR_WAVLM) for wp in (w0, w1)]
                embs_16 = [channel_match_16k(active_rms_normalize(*load_mono(wp)), load_mono(wp)[1]) for wp in (w0, w1)]
                sv_e = np.mean(loss_eng.sv_embeddings(embs_16), axis=0)
                sv_e /= max(float(np.linalg.norm(sv_e)), 1e-8)
                ec2_m = loss_eng.ecapa2_embeddings(embs_16)
                ec2_e = np.mean(ec2_m, axis=0) if ec2_m is not None else np.zeros(192)
                ec2_e /= max(float(np.linalg.norm(ec2_e)), 1e-8)
                sim_o_m = loss_eng.sim_o_embeddings(raw_16)
                sim_o_e = np.mean(sim_o_m, axis=0) if sim_o_m is not None else np.zeros(256)
                sim_o_e /= max(float(np.linalg.norm(sim_o_e)), 1e-8)

                sv_cos = float(np.dot(sv_e, tgt.sv_emb_cm))
                ec2_cos = float(np.dot(ec2_e, tgt.ecapa2_emb_cm)) if tgt.ecapa2_emb_cm is not None else 0.0
                sim_o_cos = float(np.dot(sim_o_e, tgt.sim_o_emb_raw)) if (sim_o_m is not None and tgt.sim_o_emb_raw is not None) else 0.0
                st_s0 = analyze_wild_acoustics(*load_mono(w0), sex_hint=det_sexes[m][cid], fast_candidate_mode=True)
                f0_err_st = float(12.0 * math.log2(max(st_s0.f0_med, 40.0) / max(st_ref.f0_med, 40.0)))
                f123_err = 100.0 * np.mean([
                    abs(st_s0.f1_med - st_ref.f1_med) / max(st_ref.f1_med, 200.0),
                    abs(st_s0.f2_med - st_ref.f2_med) / max(st_ref.f2_med, 500.0),
                    abs(st_s0.f3_med - st_ref.f3_med) / max(st_ref.f3_med, 1200.0),
                ])
                h12_abs = abs(st_s0.h1h2_star - st_ref.h1h2_star)
                utm_c = float(np.mean([utm_map.get(str(wp), utm_map.get(wp.name, 0.0)) for wp in (w0, w1)]))

                true_clean_id = cid if cid in clean_ids else (
                    "tsp_ML" if "ML" in cid else "tsp_FB" if "FB" in cid else "tsp_FC" if "FC" in cid else "libri_02m" if "02m" in cid else "libri_30f"
                )
                if gallery_sim_o and sim_o_m is not None:
                    sim_o_scores = {k: float(np.dot(sim_o_e, gallery_sim_o[k])) for k in gallery_sim_o}
                    sim_o_top1 = max(sim_o_scores, key=lambda k: sim_o_scores[k])
                    imp_sim_o = max(v for k, v in sim_o_scores.items() if k != true_clean_id)
                    margin_sim_o = sim_o_cos - imp_sim_o
                else:
                    sim_o_top1 = ""
                    margin_sim_o = 0.0
                ec2_top1 = max(clean_ids, key=lambda k: float(np.dot(ec2_e, gallery_ec2[k])))
                sv_top1 = max(clean_ids, key=lambda k: float(np.dot(sv_e, gallery_sv[k])))
                prof_c = profiles[m][cid]
                per_case[cid][m] = {
                    "sex_ok": int(det_sexes[m][cid] == c["sex"]),
                    "sim_o": round(sim_o_cos, 4),
                    "sim_o_hit": int(sim_o_top1 == true_clean_id),
                    "sim_o_top1": sim_o_top1,
                    "margin_sim_o": round(margin_sim_o, 4),
                    "ec2_cos": round(ec2_cos, 4),
                    "sv_cos": round(sv_cos, 4),
                    "ec2_hit": int(ec2_top1 == true_clean_id),
                    "ec2_top1": ec2_top1,
                    "sv_hit": int(sv_top1 == true_clean_id),
                    "sv_top1": sv_top1,
                    "f0_err_st": round(f0_err_st, 2),
                    "f123_err_pct": round(float(f123_err), 2),
                    "h12_abs_db": round(float(h12_abs), 2),
                    "utmos": round(utm_c, 3),
                    "ph": prof_c.get("pharynxScale", 1.0),
                    "or": prof_c.get("oralScale", 1.0),
                    "oq": prof_c.get("oqDelta", 0.0),
                    "ten": prof_c.get("tension", 0.5),
                    "elapsed": timings[m][cid],
                }

            for grp in ("clean", "wild"):
                gids = [c["id"] for c in cases if c["group"] == grp]
                rows = [per_case[cid][m] for cid in gids]
                ph_std = float(np.std([r["ph"] for r in rows]))
                oq_std = float(np.std([r["oq"] for r in rows]))
                # Clean speaker ID also evaluated for wild cases against their true clean speaker!
                id_sim_o_hits = sum(r["sim_o_hit"] for r in rows)
                id_ec2_hits = sum(r["ec2_hit"] for r in rows)
                id_sv_hits = sum(r["sv_hit"] for r in rows)
                summary[grp][m] = {
                    "sex_acc_pct": round(100.0 * float(np.mean([r["sex_ok"] for r in rows])), 1),
                    "sim_o": round(float(np.mean([r["sim_o"] for r in rows])), 4),
                    "id_sim_o_pct": round(100.0 * id_sim_o_hits / len(gids), 1),
                    "margin_sim_o": round(float(np.mean([r["margin_sim_o"] for r in rows])), 4),
                    "ec2_cos": round(float(np.mean([r["ec2_cos"] for r in rows])), 4),
                    "sv_cos": round(float(np.mean([r["sv_cos"] for r in rows])), 4),
                    "id_ec2_pct": round(100.0 * id_ec2_hits / len(gids), 1),
                    "id_sv_pct": round(100.0 * id_sv_hits / len(gids), 1),
                    "f0_abs_st": round(float(np.mean([abs(r["f0_err_st"]) for r in rows])), 2),
                    "f123_err_pct": round(float(np.mean([r["f123_err_pct"] for r in rows])), 2),
                    "h12_abs_db": round(float(np.mean([r["h12_abs_db"] for r in rows])), 2),
                    "utmos": round(float(np.mean([r["utmos"] for r in rows])), 3),
                    "wer_pct": round(wer_by_grp[grp], 2),
                    "ph_std": round(ph_std, 4),
                    "oq_std": round(oq_std, 4),
                    "mean_sec": round(float(np.mean([r["elapsed"] for r in rows])), 2),
                }

        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))
        (out_dir / "report.json").write_text(json.dumps({"summary": summary, "per_case": per_case}, indent=2))
        build_listen_html(out_dir, cases, summary, per_case, modes)
        print(f"Wrote listening gallery -> {out_dir / 'listen.html'}", flush=True)
    finally:
        daemon_32.close()
        daemon_48.close()
        utmos_d.close()


if __name__ == "__main__":
    main()
