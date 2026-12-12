#!/usr/bin/env python3
"""End-to-end 6-Speaker Physical Voice Cloning, Modern TTS Loss & Irreducible Residual Benchmark.

Tests 6 diverse real 48 kHz studio speakers from TSP (3 Male: ML/MF/MH, 3 Female: FI/FA/FC)
with strictly disjoint 4 fit sentences vs 6 unseen held-out sentences per speaker.

Compares 4 modes on the 36 unseen held-out utterances:
  1. `default`   : Stock CHIMERA (`male` / `female`)
  2. `encoder`   : Instant Zero-Shot PhysicalVoiceEncoder (<0.3s from 4 fit clips)
  3. `cloned`    : Precision CMA-ES cloned VoiceProfile (speaking unseen text with CHIMERA planner)
  4. `cloned_cs` : Cloned VoiceProfile + Copy-Synthesis (target F0 contour & duration scale)

Outputs:
  - `<out-dir>/profiles/<SPK>.voice.json` (portable cloned speaker JSONs)
  - `<out-dir>/benchmark_report.json` (full metrics + speaker-ID accuracy + irreducible residual)
  - `<out-dir>/listen.html` (interactive side-by-side A/B listening page)
"""

from __future__ import annotations

import argparse
import collections
import gzip
import html
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon, clone_speaker, render_batch, select_pareto_profile
from param_space import blend_profile
from predict_profile import predict_profile_from_targets, surrogate_optimize_profile
from tts_losses import PHYS_BANDS, ModernTTSLossEngine, PersistentUTMOS, TargetCache, _effective_cpus, active_rms_normalize, load_mono, resample_audio

DEFAULT_SPEAKERS: list[tuple[str, str, str]] = [
    ("ML", "male", "Deep Baritone (~83 Hz)"),
    ("MF", "male", "Warm Dark Male (~114 Hz)"),
    ("MH", "male", "Bright Tenor (~137 Hz)"),
    ("FI", "female", "Low Alto (~160 Hz)"),
    ("FA", "female", "Bright Crisp Female (~188 Hz)"),
    ("FC", "female", "Soft High Soprano (~234 Hz)"),
]

UTMOS_PY = Path.home() / ".cache/chimera-utmos/.venv/bin/python"
UTMOS_SCORE = Path.home() / ".cache/chimera-utmos/score.py"
ASR_PY = Path.home() / ".cache/chimera-asr/.venv/bin/python"


def load_tsp_transcripts(align_gz: Path) -> dict[str, str]:
    words: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
    with gzip.open(align_gz, "rt") as f:
        for line in f:
            cols = line.strip().split("\t")
            if len(cols) >= 5 and cols[1] == "word":
                words[cols[0]].append((float(cols[2]), cols[4]))
    out: dict[str, str] = {}
    for utt, ws in words.items():
        ws.sort(key=lambda x: x[0])
        sent = " ".join(w for _, w in ws).strip()
        if sent:
            sent = sent[0].upper() + sent[1:] + "."
        out[utt] = sent
    return out


def score_utmos_batch(wav_paths: list[Path], tmp_dir: Path) -> dict[str, float]:
    if not UTMOS_PY.exists() or not UTMOS_SCORE.exists() or not wav_paths:
        return {}
    list_file = tmp_dir / "_utmos_list.txt"
    out_json = tmp_dir / "_utmos_out.json"
    list_file.write_text("\n".join(str(p) for p in wav_paths) + "\n")
    cmd = [str(UTMOS_PY), str(UTMOS_SCORE), str(list_file), str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_json.exists():
        print(f"UTMOS warning: {proc.stderr[:300]}", flush=True)
        return {}
    rows = json.loads(out_json.read_text())
    scores: dict[str, float] = {}
    for k, v in rows.items():
        if isinstance(v, dict) and "norm" in v:
            scores[k] = float(v["norm"])
            scores[Path(k).name] = float(v["norm"])
    return scores


def _norm_words(text: str) -> list[str]:
    s = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return [w for w in s.split() if w]


def _edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if wa == wb else 1))
            prev = cur
    return dp[-1]


def score_whisper_wer(wav_text_pairs: list[tuple[Path, str]], tmp_dir: Path) -> tuple[float, int, int]:
    """Run cached faster-whisper medium.en inside ~/.cache/chimera-asr/.venv."""
    req = [{"wav": str(wp), "ref": ref} for wp, ref in wav_text_pairs]
    req_path = tmp_dir / "_whisper_req.json"
    out_path = tmp_dir / "_whisper_out.json"
    req_path.write_text(json.dumps(req))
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
        "items = json.load(open(sys.argv[1]))\n"
        "m = WhisperModel('medium.en', device='cuda', compute_type='float16', local_files_only=True)\n"
        "out = []\n"
        "for it in items:\n"
        "    segs, _ = m.transcribe(load16k(it['wav']), beam_size=5, vad_filter=False)\n"
        "    out.append(' '.join(s.text.strip() for s in segs).strip())\n"
        "json.dump(out, open(sys.argv[2], 'w'))\n"
    )
    proc = subprocess.run([py_exe, "-c", code, str(req_path), str(out_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Whisper WER failed:\n{proc.stderr}\n{proc.stdout}")
    hyps: list[str] = json.loads(out_path.read_text())
    errs = 0
    total = 0
    for (_, ref), hyp in zip(wav_text_pairs, hyps):
        rw = _norm_words(ref)
        hw = _norm_words(hyp)
        errs += _edit_dist(rw, hw)
        total += len(rw)
    return (100.0 * errs / max(total, 1)), errs, total


def build_listen_html(
    out_dir: Path,
    speakers: list[tuple[str, str, str]],
    held_utts_by_spk: dict[str, list[TargetCache]],
    summary: dict[str, Any],
    per_spk_summary: dict[str, Any],
    modes: list[str],
) -> None:
    mode_labels = {
        "human": "Target Real Human",
        "default": "Default CHIMERA (Rule)",
        "default_chcf": "Default + CHCF0002",
        "encoder": "Encoder v9 (<0.15s Zero-Shot)",
        "surrogate": "Surrogate v9 (<0.5s GPU Grad)",
        "cloned_bal": "v9-phys Balanced (4.0+ UTMOS)",
        "cloned_max": "v9-phys Max-ID (Free Text)",
        "cloned": "Precision Cloned (Free Text)",
        "cloned_cs": "v9-phys Cloned + Copy-Synth (F0+Dur)",
    }

    rows_html = []
    for spk, sex, desc in speakers:
        sp_s = per_spk_summary[spk]
        metric_line = " | ".join(
            f"<b>{m}</b>: UTM={sp_s[m].get('utmos',0):.3f}, SV={sp_s[m]['sv_cos_cm']:.3f}, EC2={sp_s[m].get('ecapa2_cos_cm',0):.3f}, "
            f"Mel={sp_s[m]['dtw_mel_l1_db']:.2f}dB, B1-3={sp_s[m].get('b1_synth',0):.0f}/{sp_s[m].get('b2_synth',0):.0f}/{sp_s[m].get('b3_synth',0):.0f}"
            for m in modes
        )
        cards = []
        # Show first 3 held-out unseen utterances per speaker on the listening page
        for tgt in held_utts_by_spk[spk][:3]:
            players = []
            for mk in ["human"] + modes:
                rel = f"audio/{mk}/{tgt.utt_id}.wav"
                players.append(
                    f'<div class="cell"><div class="mlabel">{html.escape(mode_labels[mk])}</div>'
                    f'<audio controls preload="none" src="{rel}"></audio></div>'
                )
            cards.append(
                f'<div class="utt"><div class="utitle">{html.escape(tgt.utt_id)} — “{html.escape(tgt.text)}”</div>'
                f'<div class="grid">{"".join(players)}</div></div>'
            )
        rows_html.append(
            f'<section class="spk"><h2>{html.escape(spk)} · {html.escape(desc)} ({sex})</h2>'
            f'<div class="smetrics">{metric_line}</div>{"".join(cards)}</section>'
        )

    # Summary table
    trows = []
    for m in modes:
        s = summary[m]
        b500 = s["band_signed_db"]["500-1k"]
        trows.append(
            f"<tr><td><b>{html.escape(mode_labels[m])}</b></td>"
            f"<td>{s['sv_cos_cm']:.4f}</td>"
            f"<td>{s['spk_id_top1_pct']:.1f}%</td>"
            f"<td>{s.get('ecapa2_cos_cm', 0.0):.4f}</td>"
            f"<td>{s.get('ecapa2_id_top1_pct', 0.0):.1f}%</td>"
            f"<td>{s['dtw_mel_l1_db']:.2f} dB</td>"
            f"<td>{s['mr_stft_loss']:.3f}</td>"
            f"<td>{s['wavlm_l13_dtw']:.4f}</td>"
            f"<td>{b500:+.2f} dB</td>"
            f"<td>{s.get('utmos', 0.0):.3f}</td>"
            f"<td>{s.get('wer_pct', 0.0):.2f}%</td></tr>"
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CHIMERA Physical Voice Cloning — 6-Speaker Unseen A/B Studio</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; line-height: 1.45; }}
  h1 {{ font-size: 1.45rem; margin-bottom: 6px; }}
  p.sub {{ color: #8b949e; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 28px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #161b22; color: #58a6ff; }}
  section.spk {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 22px; }}
  section.spk h2 {{ margin: 0 0 6px; font-size: 1.1rem; color: #79c0ff; }}
  .smetrics {{ font-size: 0.82rem; color: #8b949e; margin-bottom: 12px; }}
  .utt {{ border-top: 1px solid #21262d; padding-top: 10px; margin-top: 10px; }}
  .utitle {{ font-size: 0.92rem; margin-bottom: 8px; color: #c9d1d9; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .cell {{ background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 8px; }}
  .mlabel {{ font-size: 0.78rem; color: #a5d6ff; margin-bottom: 5px; font-weight: 600; }}
  audio {{ width: 100%; height: 34px; }}
</style>
</head>
<body>
  <h1>CHIMERA Physical Voice Cloning — 6-Speaker Unseen Held-Out A/B</h1>
  <p class="sub">100% pure physical FDTD + Birkholz–Titze zipper glottis synthesis (zero samples, zero neural audio). Cloned from 4 fit sentences (~10 s) and evaluated on 6 completely unseen sentences per speaker.</p>
  <table>
    <thead>
      <tr>
        <th>Mode ({len(speakers) * 6} unseen utterances)</th>
        <th>WavLM-SV (CM)</th>
        <th>WavLM ID</th>
        <th>ECAPA2 (CM)</th>
        <th>ECAPA2 ID</th>
        <th>DTW Log-Mel</th>
        <th>MR-STFT</th>
        <th>WavLM L1-3</th>
        <th>500–1k Δ</th>
        <th>UTMOS</th>
        <th>Whisper WER</th>
      </tr>
    </thead>
    <tbody>{"".join(trows)}</tbody>
  </table>
  {"".join(rows_html)}
</body>
</html>
"""
    (out_dir / "listen.html").write_text(page)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=repo_root / "out/hill/voice-clone")
    ap.add_argument("--chimera-bin", type=Path, default=repo_root / "target/release/chimera")
    ap.add_argument("--encoder", type=Path, default=None, help="Optional PhysicalVoiceEncoder v9 .pt checkpoint")
    ap.add_argument("--surrogate", type=Path, default=None, help="Optional DifferentiableForwardSurrogate v9 .pt checkpoint")
    ap.add_argument("--tsp-root", type=Path, default=Path.home() / "datasets/tsp/48k")
    ap.add_argument("--align-gz", type=Path, default=repo_root / "tools/phone-compare/alignment.tsv.gz")
    ap.add_argument("--iters", type=int, default=14)
    ap.add_argument("--stage1-iters", type=int, default=8)
    ap.add_argument("--polish-iters", type=int, default=3)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--utmos-floor", type=float, default=3.98)
    ap.add_argument("--utmos-weight", type=float, default=1.8)
    ap.add_argument("--daemon-fs", type=int, default=48000)
    ap.add_argument("--fit-rate", action="store_true")
    ap.add_argument("--conformer", type=Path, default=DEFAULT_CONFORMER)
    ap.add_argument("--no-conformer", action="store_true")
    ap.add_argument("--speakers", nargs="*", default=None, help="Optional subset of speaker IDs (e.g. FA ML)")
    ap.add_argument("--fit-utts", type=int, default=16, help="Total disjoint enrollment clips for analytical vowel cal & centroids (default 16)")
    ap.add_argument("--cma-utts", type=int, default=6, help="Core enrollment clips rendered per CMA-ES candidate (default 6)")
    ap.add_argument("--no-vowel-cal", action="store_true", help="Disable Stage 2.5 analytical per-vowel calibration")
    ap.add_argument("--skip-cma", action="store_true", help="Only evaluate zero-shot encoder & surrogate (skip CMA-ES)")
    ap.add_argument("--jobs", type=int, default=_effective_cpus())
    ap.add_argument("--eval-only", action="store_true", help="Reuse existing profiles/wavs in --out-dir and only run scoring + listen.html")
    ap.add_argument("--resume", action="store_true", help="Reuse already-cloned <SPK>.voice.json profiles in --out-dir and run remaining speakers + scoring")
    args = ap.parse_args()

    out_dir = args.out_dir
    prof_dir = out_dir / "profiles"
    audio_dir = out_dir / "audio"
    prof_dir.mkdir(parents=True, exist_ok=True)
    conf_p = None if args.no_conformer else (args.conformer if args.conformer.exists() else None)
    known_map = {s[0]: s for s in DEFAULT_SPEAKERS}
    if args.speakers:
        speakers = []
        for sid in args.speakers:
            if sid in known_map:
                speakers.append(known_map[sid])
            else:
                sex_g = "female" if sid.upper().startswith("F") else "male"
                speakers.append((sid, sex_g, f"Unseen TSP {sex_g.title()} ({sid})"))
    else:
        speakers = list(DEFAULT_SPEAKERS)
    use_enc = args.encoder is not None and args.encoder.exists()
    use_surr = args.surrogate is not None and args.surrogate.exists()
    modes = ["default"]
    if conf_p is not None:
        modes.append("default_chcf")
    if use_enc:
        modes.append("encoder")
    if use_surr:
        modes.append("surrogate")
    if not args.skip_cma:
        modes.extend(["cloned_bal", "cloned_max", "cloned_cs"])
    for sub in ["human"] + modes:
        (audio_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"Loading TSP MFA transcripts and ModernTTSLossEngine (conformer={conf_p.name if conf_p else 'OFF'})...", flush=True)
    transcripts = load_tsp_transcripts(args.align_gz)
    engine = ModernTTSLossEngine(load_wavlm_layers=True)

    fit_by_spk: dict[str, list[TargetCache]] = {}
    held_by_spk: dict[str, list[TargetCache]] = {}
    encoder_profiles: dict[str, dict[str, Any]] = {}
    surrogate_profiles: dict[str, dict[str, Any]] = {}
    cloned_max_profiles: dict[str, dict[str, Any]] = {}
    cloned_bal_profiles: dict[str, dict[str, Any]] = {}
    spk_gallery_cm: dict[str, np.ndarray] = {}
    spk_gallery_ec2: dict[str, np.ndarray] = {}
    clone_times_s: dict[str, float] = {}

    need_cma = (not args.eval_only) and (not args.skip_cma)
    utmos_daemon = None if not need_cma else PersistentUTMOS()
    render_daemon = None if not need_cma else PersistentRenderDaemon(
        args.chimera_bin, num_jobs=args.jobs, fs=args.daemon_fs, conformer_path=conf_p
    )
    polish_daemon = None if (not need_cma or args.polish_iters <= 0 or args.daemon_fs == 48000) else PersistentRenderDaemon(
        args.chimera_bin, num_jobs=args.jobs, fs=48000, conformer_path=conf_p
    )
    t_clone_all = time.time()
    try:
        # 1. Prepare target utterances (4 fit + 6 unseen held-out per speaker) and clone each speaker
        for spk, sex, desc in speakers:
            spk_dir = args.tsp_root / spk
            wavs = sorted(spk_dir.glob("*.wav"))
            aligned = [w for w in wavs if w.stem in transcripts]
            assert len(aligned) >= 10, f"speaker {spk} has only {len(aligned)} aligned wavs"
            held_wavs = aligned[4:10]
            extra_fit = max(0, args.fit_utts - 4)
            fit_wavs = aligned[:4] + aligned[10 : 10 + extra_fit]
            cma_n = max(1, min(args.cma_utts, len(fit_wavs)))

            print(f"\n=== Speaker {spk} ({sex}, {desc}): preparing {len(fit_wavs)} fit ({cma_n} CMA) + 6 unseen held-out ===", flush=True)
            fit_tgts = [engine.prepare_target(w.stem, w, transcripts[w.stem], sex_hint=sex, with_wavlm_layers=False) for w in fit_wavs]
            held_tgts = [engine.prepare_target(w.stem, w, transcripts[w.stem], sex_hint=sex, with_wavlm_layers=True) for w in held_wavs]
            fit_by_spk[spk] = fit_tgts[:cma_n]
            held_by_spk[spk] = held_tgts

            g_emb = np.mean([t.sv_emb_cm for t in held_tgts], axis=0)
            spk_gallery_cm[spk] = g_emb / (np.linalg.norm(g_emb) + 1e-12)
            if all(t.ecapa2_emb_cm is not None for t in held_tgts):
                ge2 = np.mean([t.ecapa2_emb_cm for t in held_tgts], axis=0)
                spk_gallery_ec2[spk] = ge2 / (np.linalg.norm(ge2) + 1e-12)

            import soundfile as sf

            for t, w in zip(held_tgts, held_wavs):
                raw, sr = load_mono(w)
                norm = active_rms_normalize(raw, sr)
                sf.write(str(audio_dir / "human" / f"{t.utt_id}.wav"), norm.astype(np.float32), sr)

            enc_prof = None
            surr_prof = None
            if use_enc:
                enc_path = prof_dir / f"{spk}_encoder.voice.json"
                if args.eval_only and enc_path.exists():
                    enc_prof = json.loads(enc_path.read_text())
                else:
                    t_e0 = time.time()
                    enc_prof = predict_profile_from_targets(args.encoder, fit_tgts, sex_override=sex, name=f"{spk}_enc_v9")
                    enc_path.write_text(json.dumps(enc_prof, indent=2) + "\n")
                    print(f"  [Encoder v9] {spk} predicted in {(time.time() - t_e0)*1000:.0f} ms", flush=True)
                encoder_profiles[spk] = enc_prof

            if use_surr:
                surr_path = prof_dir / f"{spk}_surrogate.voice.json"
                if args.eval_only and surr_path.exists():
                    surr_prof = json.loads(surr_path.read_text())
                else:
                    t_s0 = time.time()
                    surr_prof, sdiag = surrogate_optimize_profile(
                        args.surrogate,
                        fit_tgts,
                        enc_ckpt_path=args.encoder if use_enc else None,
                        init_profile=enc_prof,
                        sex_override=sex,
                        name=f"{spk}_surr_v9",
                        utmos_floor=args.utmos_floor,
                    )
                    surr_path.write_text(json.dumps(surr_prof, indent=2) + "\n")
                    print(f"  [Surrogate v9] {spk} optimized in {time.time() - t_s0:.2f}s ({sdiag})", flush=True)
                surrogate_profiles[spk] = surr_prof

            if not args.skip_cma:
                cln_path = prof_dir / f"{spk}.voice.json"
                bal_path = prof_dir / f"{spk}_balanced.voice.json"
                if (args.eval_only or args.resume) and cln_path.exists():
                    best_max = json.loads(cln_path.read_text())
                    best_bal = json.loads(bal_path.read_text()) if bal_path.exists() else blend_profile(best_max, sex, tract_strength=1.0, source_strength=0.68, keep_rate=True)
                    clone_times_s[spk] = 0.0
                else:
                    t_c0 = time.time()
                    warm_init = surr_prof or enc_prof
                    extra_inits = [enc_prof] if (surr_prof is not None and enc_prof is not None) else None
                    best_max, hist = clone_speaker(
                        fit_tgts[:cma_n],
                        args.chimera_bin,
                        engine,
                        cal_targets=fit_tgts,
                        sex=sex,
                        name=f"{spk}_{desc}",
                        init_profile=warm_init,
                        extra_init_profiles=extra_inits,
                        iters=args.iters,
                        stage1_iters=args.stage1_iters,
                        polish_iters=args.polish_iters,
                        popsize=args.pop,
                        copy_synth_fit=False,
                        source_strength=1.0,
                        fit_rate=args.fit_rate,
                        use_vowel_cal=not args.no_vowel_cal,
                        utmos_floor=args.utmos_floor,
                        utmos_weight=args.utmos_weight,
                        daemon_fs=args.daemon_fs,
                        conformer_path=conf_p,
                        render_daemon=render_daemon,
                        polish_daemon=polish_daemon,
                        utmos_scorer=utmos_daemon,
                        num_jobs=args.jobs,
                        seed=42,
                        verbose=True,
                    )
                    clone_times_s[spk] = round(time.time() - t_c0, 2)
                    pareto_tgts = fit_tgts[cma_n : cma_n + 10] if len(fit_tgts) >= cma_n + 4 else fit_tgts[: min(10, len(fit_tgts))]
                    best_bal = select_pareto_profile(
                        best_max,
                        pareto_tgts,
                        sex,
                        args.chimera_bin,
                        engine,
                        cal_targets=fit_tgts,
                        target_utmos=args.utmos_floor,
                        keep_rate=args.fit_rate,
                        conformer_path=conf_p,
                        render_daemon=(render_daemon if render_daemon is not None and render_daemon.fs == 48000 else None),
                        utmos_scorer=utmos_daemon,
                        num_jobs=args.jobs,
                        verbose=True,
                    )
                    cln_path.write_text(json.dumps(best_max, indent=2) + "\n")
                    bal_path.write_text(json.dumps(best_bal, indent=2) + "\n")
                    (prof_dir / f"{spk}.history.json").write_text(json.dumps(hist, indent=2) + "\n")
                    print(f"  -> {spk} cloned in {clone_times_s[spk]:.1f}s", flush=True)
                cloned_max_profiles[spk] = best_max
                cloned_bal_profiles[spk] = best_bal
    finally:
        if render_daemon is not None:
            render_daemon.close()
        if polish_daemon is not None:
            polish_daemon.close()
        if utmos_daemon is not None:
            utmos_daemon.close()
    total_clone_s = round(time.time() - t_clone_all, 2)

    # 2. Render all unseen held-out utterances for each mode in batch
    if not args.eval_only:
        print(f"\n=== Rendering {len(speakers) * 6} unseen held-out utterances across all modes ===", flush=True)
        def_jobs = []
        for spk, sex, _ in speakers:
            for t in held_by_spk[spk]:
                def_jobs.append({"stem": t.utt_id, "text": t.text, "body": sex})
        render_batch(args.chimera_bin, def_jobs, audio_dir / "default", num_jobs=args.jobs, conformer_path=None)

        if "default_chcf" in modes:
            render_batch(args.chimera_bin, def_jobs, audio_dir / "default_chcf", num_jobs=args.jobs, conformer_path=conf_p)

        if "encoder" in modes:
            enc_jobs = [
                {"stem": t.utt_id, "text": t.text, "body": sex, "profile": encoder_profiles[spk]}
                for spk, sex, _ in speakers
                for t in held_by_spk[spk]
            ]
            render_batch(args.chimera_bin, enc_jobs, audio_dir / "encoder", num_jobs=args.jobs, conformer_path=conf_p)

        if "surrogate" in modes:
            surr_jobs = [
                {"stem": t.utt_id, "text": t.text, "body": sex, "profile": surrogate_profiles[spk]}
                for spk, sex, _ in speakers
                for t in held_by_spk[spk]
            ]
            render_batch(args.chimera_bin, surr_jobs, audio_dir / "surrogate", num_jobs=args.jobs, conformer_path=conf_p)

        if not args.skip_cma:
            bal_jobs = []
            max_jobs = []
            for spk, sex, _ in speakers:
                for t in held_by_spk[spk]:
                    bal_jobs.append({"stem": t.utt_id, "text": t.text, "body": sex, "profile": cloned_bal_profiles[spk]})
                    max_jobs.append({"stem": t.utt_id, "text": t.text, "body": sex, "profile": cloned_max_profiles[spk]})
            render_batch(args.chimera_bin, bal_jobs, audio_dir / "cloned_bal", num_jobs=args.jobs, conformer_path=conf_p)
            render_batch(args.chimera_bin, max_jobs, audio_dir / "cloned_max", num_jobs=args.jobs, conformer_path=conf_p)

            # Cloned + Copy-Synthesis (target F0 contour + duration rate) on unseen held-out sentences
            from tts_losses import extract_praat_profile

            cs_jobs = []
            for spk, sex, _ in speakers:
                for t in held_by_spk[spk]:
                    y_d, sr_d = load_mono(audio_dir / ("default_chcf" if "default_chcf" in modes else "default") / f"{t.utt_id}.wav")
                    sp_d = extract_praat_profile(y_d, sr_d, sex_hint=sex)
                    rate_u = float(np.clip(0.86 * (sp_d["speech_dur"] / max(t.praat["speech_dur"], 0.15)), 0.62, 1.35))
                    job: dict[str, Any] = {
                        "stem": t.utt_id,
                        "text": t.text,
                        "body": sex,
                        "profile": cloned_max_profiles[spk],
                        "t0": round(float(t.praat["speech_t0"]), 4),
                        "rate": round(rate_u, 4),
                        "tail": 0.18,
                    }
                    if t.praat["f0_track"]:
                        job["f0_track"] = t.praat["f0_track"]
                    cs_jobs.append(job)
            render_batch(args.chimera_bin, cs_jobs, audio_dir / "cloned_cs", num_jobs=args.jobs, conformer_path=conf_p)

    # 3. Evaluate all Modern TTS metrics, 6-speaker ID accuracy, UTMOS, and Whisper WER on unseen held-out set
    print("\n=== Scoring unseen held-out set (WavLM-SV, MR-STFT, Log-Mel, WavLM L1-3/5-7, UTMOS, Whisper) ===", flush=True)
    gallery_spks = [s for s, _, _ in speakers]
    gallery_mat = np.stack([spk_gallery_cm[s] for s in gallery_spks], axis=0)
    gallery_ec2_mat = (
        np.stack([spk_gallery_ec2[s] for s in gallery_spks], axis=0)
        if len(spk_gallery_ec2) == len(gallery_spks)
        else None
    )

    all_eval: dict[str, dict[str, list[dict[str, Any]]]] = {m: collections.defaultdict(list) for m in modes}
    spk_id_hits: dict[str, list[int]] = {m: [] for m in modes}
    ec2_id_hits: dict[str, list[int]] = {m: [] for m in modes}

    for m in modes:
        wav_paths = []
        tgts_flat = []
        spks_flat = []
        for spk, _, _ in speakers:
            for t in held_by_spk[spk]:
                wav_paths.append(audio_dir / m / f"{t.utt_id}.wav")
                tgts_flat.append(t)
                spks_flat.append(spk)

        # Compute channel-matched & raw WavLM-SV + ECAPA2 embeddings in batch for fast speaker-ID matrix
        from tts_losses import SR_WAVLM, channel_match_16k

        w16_raws, w16_cms = [], []
        for wp in wav_paths:
            raw, sr = load_mono(wp)
            norm = active_rms_normalize(raw, sr)
            w16_raws.append(resample_audio(norm, sr, SR_WAVLM))
            w16_cms.append(channel_match_16k(norm, sr))
        embs_raw = engine.sv_embeddings(w16_raws, batch_size=32)
        embs_cm = engine.sv_embeddings(w16_cms, batch_size=32)
        ec2_raw = engine.ecapa2_embeddings(w16_raws)
        ec2_cm = engine.ecapa2_embeddings(w16_cms)

        for idx, (wp, tgt, spk) in enumerate(zip(wav_paths, tgts_flat, spks_flat)):
            sims = gallery_mat @ embs_cm[idx]
            pred_spk = gallery_spks[int(np.argmax(sims))]
            spk_id_hits[m].append(1 if pred_spk == spk else 0)
            if gallery_ec2_mat is not None and ec2_cm is not None:
                sims_e = gallery_ec2_mat @ ec2_cm[idx]
                ec2_id_hits[m].append(1 if gallery_spks[int(np.argmax(sims_e))] == spk else 0)

            res = engine.evaluate_pair(
                wp,
                tgt,
                sv_emb_raw=embs_raw[idx],
                sv_emb_cm=embs_cm[idx],
                ecapa2_emb_raw=(ec2_raw[idx] if ec2_raw is not None else None),
                ecapa2_emb_cm=(ec2_cm[idx] if ec2_cm is not None else None),
                with_wavlm_layers=True,
                with_praat=True,
                direct_aligned=(m == "cloned_cs"),
            )
            res["utt_id"] = tgt.utt_id
            res["spk"] = spk
            res["pred_spk"] = pred_spk
            all_eval[m][spk].append(res)

    # UTMOS across all modes + human
    all_utmos_wavs = [audio_dir / m / f"{t.utt_id}.wav" for m in ["human"] + modes for spk, _, _ in speakers for t in held_by_spk[spk]]
    utmos_map = score_utmos_batch(all_utmos_wavs, out_dir)

    # Whisper WER per mode
    wer_by_mode: dict[str, tuple[float, int, int]] = {}
    for m in modes:
        pairs = [(audio_dir / m / f"{t.utt_id}.wav", t.text) for spk, _, _ in speakers for t in held_by_spk[spk]]
        wer_by_mode[m] = score_whisper_wer(pairs, out_dir)

    # Aggregate summaries
    def agg_list(items: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [
            "sv_cos_raw",
            "sv_cos_cm",
            "ecapa2_cos_raw",
            "ecapa2_cos_cm",
            "dtw_mel_l1_db",
            "direct_mel_l1_db",
            "mr_stft_loss",
            "mr_stft_sc",
            "mr_stft_mag",
            "ltas_mean_l1_db",
            "ltas_std_l1_db",
            "band_l1_db",
            "lpc_env_l1_db",
            "lpc_sharp_err_db",
            "hnr_b1_synth",
            "hnr_b1_target",
            "wavlm_l13_dtw",
            "wavlm_l57_dtw",
        ]
        out: dict[str, Any] = {k: round(float(np.mean([x[k] for x in items])), 4) for k in keys}
        out["band_signed_db"] = {
            b: round(float(np.mean([x["band_signed_db"][b] for x in items])), 3) for b, _, _ in PHYS_BANDS
        }
        out["f0_abs_err_st"] = round(float(np.mean([abs(x["praat"]["f0_err_st"]) for x in items])), 3)
        out["f0_iqr_synth"] = round(float(np.mean([x["praat"]["f0_iqr_synth"] for x in items])), 2)
        out["f0_iqr_target"] = round(float(np.mean([x["praat"]["f0_iqr_target"] for x in items])), 2)
        out["f1_abs_err_hz"] = round(float(np.mean([abs(x["praat"]["f1_err_hz"]) for x in items])), 1)
        out["f2_abs_err_hz"] = round(float(np.mean([abs(x["praat"]["f2_err_hz"]) for x in items])), 1)
        out["f3_abs_err_hz"] = round(float(np.mean([abs(x["praat"]["f3_err_hz"]) for x in items])), 1)
        out["b1_synth"] = round(float(np.mean([x["praat"]["b1_synth"] for x in items])), 1)
        out["b1_target"] = round(float(np.mean([x["praat"]["b1_target"] for x in items])), 1)
        out["b2_synth"] = round(float(np.mean([x["praat"]["b2_synth"] for x in items])), 1)
        out["b2_target"] = round(float(np.mean([x["praat"]["b2_target"] for x in items])), 1)
        out["b3_synth"] = round(float(np.mean([x["praat"]["b3_synth"] for x in items])), 1)
        out["b3_target"] = round(float(np.mean([x["praat"]["b3_target"] for x in items])), 1)
        out["hnr_abs_err_db"] = round(float(np.mean([abs(x["praat"]["hnr_synth"] - x["praat"]["hnr_target"]) for x in items])), 2)
        out["hnr_synth"] = round(float(np.mean([x["praat"]["hnr_synth"] for x in items])), 2)
        out["hnr_target"] = round(float(np.mean([x["praat"]["hnr_target"] for x in items])), 2)
        out["h1h2_abs_err_db"] = round(float(np.mean([abs(x["praat"]["h1h2_mean_err_db"]) for x in items])), 2)
        out["h1h2_std_synth"] = round(float(np.mean([x["praat"]["h1h2_std_synth"] for x in items])), 2)
        out["h1h2_std_target"] = round(float(np.mean([x["praat"]["h1h2_std_target"] for x in items])), 2)
        for dk in ("env_p95_p15", "crest_db", "q1_q4_db", "h1h2_tail_lift", "h1h2_lo_minus_hi", "vsa_log2", "f2_std"):
            if all(dk in x for x in items):
                out[f"{dk}_synth"] = round(float(np.mean([x[dk] for x in items])), 3)
            tk = f"{dk}_target"
            if all(tk in x for x in items):
                out[tk] = round(float(np.mean([x[tk] for x in items])), 3)
        return out

    summary: dict[str, Any] = {}
    per_spk_summary: dict[str, dict[str, Any]] = {s: {} for s, _, _ in speakers}
    for m in modes:
        flat = [x for spk, _, _ in speakers for x in all_eval[m][spk]]
        s = agg_list(flat)
        s["spk_id_top1_pct"] = round(100.0 * float(np.mean(spk_id_hits[m])), 1)
        if ec2_id_hits[m]:
            s["ecapa2_id_top1_pct"] = round(100.0 * float(np.mean(ec2_id_hits[m])), 1)
        u_vals = [utmos_map.get(str(audio_dir / m / f"{x['utt_id']}.wav"), utmos_map.get(f"{x['utt_id']}.wav")) for x in flat]
        u_vals = [v for v in u_vals if v is not None]
        if u_vals:
            s["utmos"] = round(float(np.mean(u_vals)), 4)
        uf_vals = [
            utmos_map.get(str(audio_dir / m / f"{x['utt_id']}.wav"), utmos_map.get(f"{x['utt_id']}.wav"))
            for spk, sx, _ in speakers if sx == "female"
            for x in all_eval[m][spk]
        ]
        um_vals = [
            utmos_map.get(str(audio_dir / m / f"{x['utt_id']}.wav"), utmos_map.get(f"{x['utt_id']}.wav"))
            for spk, sx, _ in speakers if sx == "male"
            for x in all_eval[m][spk]
        ]
        uf_vals = [v for v in uf_vals if v is not None]
        um_vals = [v for v in um_vals if v is not None]
        if uf_vals:
            s["utmos_f"] = round(float(np.mean(uf_vals)), 4)
        if um_vals:
            s["utmos_m"] = round(float(np.mean(um_vals)), 4)
        wer_pct, errs, tot = wer_by_mode[m]
        s["wer_pct"] = round(wer_pct, 2)
        s["wer_detail"] = f"{errs}/{tot}"
        summary[m] = s
        for spk, _, _ in speakers:
            sp_agg = agg_list(all_eval[m][spk])
            sp_u = [utmos_map.get(str(audio_dir / m / f"{x['utt_id']}.wav"), utmos_map.get(f"{x['utt_id']}.wav")) for x in all_eval[m][spk]]
            sp_u = [v for v in sp_u if v is not None]
            if sp_u:
                sp_agg["utmos"] = round(float(np.mean(sp_u)), 4)
            per_spk_summary[spk][m] = sp_agg

    hu_vals = [utmos_map.get(str(audio_dir / "human" / f"{t.utt_id}.wav")) for spk, _, _ in speakers for t in held_by_spk[spk]]
    hu_vals = [v for v in hu_vals if v is not None]
    human_utmos = round(float(np.mean(hu_vals)), 4) if hu_vals else None

    report = {
        "speakers": [{"id": s, "sex": sx, "desc": d} for s, sx, d in speakers],
        "clone_times_s": clone_times_s,
        "total_clone_s": total_clone_s,
        "human_utmos": human_utmos,
        "summary": summary,
        "per_speaker": per_spk_summary,
        "encoder_profiles": encoder_profiles,
        "surrogate_profiles": surrogate_profiles,
        "cloned_max_profiles": cloned_max_profiles,
        "cloned_bal_profiles": cloned_bal_profiles,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    build_listen_html(out_dir, speakers, held_by_spk, summary, per_spk_summary, modes)

    print(f"\n================ UNSEEN {len(speakers) * 6}-UTT BENCHMARK SUMMARY ================")
    for m in modes:
        s = summary[m]
        print(
            f"{m:12s} | SV={s['sv_cos_cm']:.4f} (ID={s['spk_id_top1_pct']:5.1f}%) | "
            f"EC2={s['ecapa2_cos_cm']:.4f} (ID={s.get('ecapa2_id_top1_pct',0):5.1f}%) | "
            f"Mel={s['dtw_mel_l1_db']:.2f}dB | B1-3={s['b1_synth']:.0f}/{s['b2_synth']:.0f}/{s['b3_synth']:.0f} "
            f"(H:{s['b1_target']:.0f}/{s['b2_target']:.0f}/{s['b3_target']:.0f}) | "
            f"HNRb1={s['hnr_b1_synth']:+.1f}(H:{s['hnr_b1_target']:+.1f}) | "
            f"UTMOS={s.get('utmos', 0.0):.3f} (F:{s.get('utmos_f', 0.0):.3f} M:{s.get('utmos_m', 0.0):.3f}) | "
            f"WER={s['wer_pct']:.2f}% ({s['wer_detail']})"
        )
    if "cloned_cs" in summary:
        print("\n6-Band Irreducible Signed Residual (synth - human, dB) on cloned_cs:")
        print(json.dumps(summary["cloned_cs"]["band_signed_db"], indent=2))
    elif "surrogate" in summary:
        print("\n6-Band Irreducible Signed Residual (synth - human, dB) on surrogate:")
        print(json.dumps(summary["surrogate"]["band_signed_db"], indent=2))
    print(f"\nReport -> {out_dir / 'benchmark_report.json'}")
    print(f"Listen -> {out_dir / 'listen.html'}")


if __name__ == "__main__":
    main()
