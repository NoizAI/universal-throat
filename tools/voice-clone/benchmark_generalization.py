#!/usr/bin/env python3
"""17-Speaker Completely Unseen Real-Human Generalization Benchmark (Chassis v8).

Evaluates true out-of-distribution generalization across ALL 17 unseen adult studio speakers
in TSP (`~/datasets/tsp/48k/`) — 9 unseen women (FB, FD, FE, FF, FG, FH, FJ, FK, FL) and
8 unseen men (MA, MB, MC, MD, MG, MI, MJ, MK) = 102 completely unseen sentences, PLUS builds
a full 23-speaker adult gallery (Core-6 + Unseen-17) for rigorous 17-spk & 23-spk Speaker ID!

Speed-Accuracy Frontier on Unseen Humans (100% pure-physical FDTD synthesis, zero real audio in training):
  1. `default_chcf`    : Stock male/female + CHCF0002 (0 s)
  2. `encoder_v8`      : PhysicalVoiceEncoder v8 forward pass (<0.15 s)
  3. `surrogate_v8`    : 3-Member DifferentiableForwardSurrogate v8 GPU Adam (~7 s)
  4. `surr_v8_vcal`    : Surrogate v8 + exact F0 cal + analytical per-vowel cal (~14 s, zero CMA-ES!)
  5. `fast_adapt_bal`  : (Optional unseen 6-spk panel: FB, FD, FJ + MA, MC, MJ) Surrogate v8 + fast FDTD (~95 s/spk)
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from benchmark_clone import load_tsp_transcripts, score_utmos_batch, score_whisper_wer
from clone_voice import (
    DEFAULT_CONFORMER,
    PersistentRenderDaemon,
    calibrate_speaker_vowels,
    clone_speaker,
    render_batch,
    select_pareto_profile,
)
from param_space import blend_profile
from predict_profile import predict_profile_from_targets, surrogate_optimize_profile
from tts_losses import (
    PHYS_BANDS,
    SR_WAVLM,
    ModernTTSLossEngine,
    PersistentUTMOS,
    TargetCache,
    _effective_cpus,
    active_rms_normalize,
    channel_match_16k,
    extract_praat_profile,
    load_mono,
    resample_audio,
)

CORE6_IDS = ["ML", "MF", "MH", "FI", "FA", "FC"]
UNSEEN_FEMALE = ["FB", "FD", "FE", "FF", "FG", "FH", "FJ", "FK", "FL"]
UNSEEN_MALE = ["MA", "MB", "MC", "MD", "MG", "MI", "MJ", "MK"]
UNSEEN_ALL = UNSEEN_FEMALE + UNSEEN_MALE
DEFAULT_ADAPT_PANEL = ["FB", "FD", "FJ", "MA", "MC", "MJ"]


def calibrate_f0_fast(
    prof: dict[str, Any],
    fit_tgts: list[TargetCache],
    sex: str,
    chimera_bin: Path,
    conf_p: Path | None,
    tmp_dir: Path,
    num_jobs: int,
) -> dict[str, Any]:
    """Exact per-utterance F0 calibration pass (<0.4s across 8 enrollment clips)."""
    out = dict(prof)
    sub = fit_tgts[:8]
    cdir = tmp_dir / f"_f0_{time.time_ns()}"
    cdir.mkdir(parents=True, exist_ok=True)
    jobs = [{"stem": f"c_{i}", "text": t.text, "body": out.get("base", sex), "profile": out} for i, t in enumerate(sub)]
    render_batch(chimera_bin, jobs, cdir, num_jobs=min(num_jobs, len(jobs)), conformer_path=conf_p)
    ratios = []
    for i, t in enumerate(sub):
        y, sr = load_mono(cdir / f"c_{i}.wav")
        sp = extract_praat_profile(y, sr, sex_hint=sex)
        if sp["f0_median"] > 40.0 and t.praat["f0_median"] > 40.0:
            ratios.append(float(t.praat["f0_median"]) / float(sp["f0_median"]))
    if ratios:
        corr = float(np.median(ratios))
        out["f0Hz"] = round(float(np.clip(float(out.get("f0Hz", 168.0 if sex == "female" else 84.5)) * corr, 62.0, 320.0)), 2)
    return out


def build_gen_listen_html(
    out_dir: Path,
    unseen_spks: list[tuple[str, str]],
    adapt_panel: set[str],
    held_by_spk: dict[str, list[TargetCache]],
    summary_all17: dict[str, Any],
    summary_f9: dict[str, Any],
    summary_m8: dict[str, Any],
    summary_panel6: dict[str, Any],
    per_spk_summary: dict[str, dict[str, Any]],
    modes_17: list[str],
    modes_panel: list[str],
) -> None:
    labels = {
        "human": "Real Human",
        "default_chcf": "Default + CHCF (0s)",
        "encoder_v9": "Encoder v9 (<0.15s)",
        "surrogate_v9": "Surrogate v9 (<0.5s)",
        "surr_v9_vcal": "Surr v9 + VCal (<2s)",
        "fast_adapt_bal": "Fast-Adapt v9 Bal (~90s)",
        "fast_adapt_max": "Fast-Adapt v9 Max (~90s)",
    }

    def tbl_rows(summ: dict[str, Any], ms: list[str]) -> str:
        out = []
        for m in ms:
            if m not in summ:
                continue
            s = summ[m]
            out.append(
                f"<tr><td><b>{html.escape(labels.get(m, m))}</b></td>"
                f"<td>{s['sv_cos_cm']:.4f}</td>"
                f"<td>{s['id17_sv_top1']:.1f}% / {s['id23_sv_top1']:.1f}%</td>"
                f"<td>{s['ecapa2_cos_cm']:.4f}</td>"
                f"<td>{s['id17_ec2_top1']:.1f}% / {s['id23_ec2_top1']:.1f}% (T5:{s['id23_ec2_top5']:.1f}%)</td>"
                f"<td>{s['dtw_mel_l1_db']:.2f} dB</td>"
                f"<td>{s['f0_abs_err_st']:.2f} st</td>"
                f"<td>{s['b1_synth']:.0f}/{s['b2_synth']:.0f}/{s['b3_synth']:.0f}</td>"
                f"<td>{s.get('utmos', 0.0):.3f}</td>"
                f"<td>{s.get('wer_pct', 0.0):.2f}%</td></tr>"
            )
        return "".join(out)

    sec_html = []
    for spk, sex in unseen_spks:
        sp_s = per_spk_summary[spk]
        sp_modes = [m for m in modes_panel if m in sp_s] if spk in adapt_panel else [m for m in modes_17 if m in sp_s]
        mline = " | ".join(
            f"<b>{m}</b>: SV={sp_s[m]['sv_cos_cm']:.3f}, EC2={sp_s[m]['ecapa2_cos_cm']:.3f}, "
            f"F0e={sp_s[m]['f0_abs_err_st']:.2f}st, UTM={sp_s[m].get('utmos',0):.2f}"
            for m in sp_modes
        )
        cards = []
        for tgt in held_by_spk[spk][:2]:
            players = []
            for mk in ["human"] + sp_modes:
                rel = f"audio/{mk}/{tgt.utt_id}.wav"
                players.append(
                    f'<div class="cell"><div class="mlabel">{html.escape(labels.get(mk, mk))}</div>'
                    f'<audio controls preload="none" src="{rel}"></audio></div>'
                )
            cards.append(
                f'<div class="utt"><div class="utitle">{html.escape(tgt.utt_id)} — “{html.escape(tgt.text)}”</div>'
                f'<div class="grid">{"".join(players)}</div></div>'
            )
        badge = " · [6-Spk Fast-Adapt Panel]" if spk in adapt_panel else ""
        sec_html.append(
            f'<section class="spk"><h2>{html.escape(spk)} ({sex}, completely unseen){badge}</h2>'
            f'<div class="smetrics">{mline}</div>{"".join(cards)}</section>'
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CHIMERA Chassis v9-phys — 17-Speaker Unseen Real-Human Generalization</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; line-height: 1.45; }}
  h1 {{ font-size: 1.45rem; margin-bottom: 6px; }}
  h2.tbl {{ font-size: 1.1rem; color: #79c0ff; margin: 22px 0 8px; }}
  p.sub {{ color: #8b949e; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0 22px; font-size: 0.88rem; }}
  th, td {{ border: 1px solid #30363d; padding: 7px 9px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #161b22; color: #58a6ff; }}
  section.spk {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
  section.spk h2 {{ margin: 0 0 6px; font-size: 1.05rem; color: #79c0ff; }}
  .smetrics {{ font-size: 0.80rem; color: #8b949e; margin-bottom: 10px; }}
  .utt {{ border-top: 1px solid #21262d; padding-top: 8px; margin-top: 8px; }}
  .utitle {{ font-size: 0.88rem; margin-bottom: 6px; color: #c9d1d9; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px; }}
  .cell {{ background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 7px; }}
  .mlabel {{ font-size: 0.76rem; color: #a5d6ff; margin-bottom: 4px; font-weight: 600; }}
  audio {{ width: 100%; height: 32px; }}
</style>
</head>
<body>
  <h1>CHIMERA Chassis v9-phys — 17-Speaker Unseen Real-Human Generalization (102 Unseen Utterances)</h1>
  <p class="sub">100% pure-physical FDTD + Birkholz–Titze zipper glottis synthesis. Zero real audio in Encoder/Surrogate training. Evaluated on ALL 17 unseen TSP adult speakers (9 Women + 8 Men) with full 17-spk &amp; 23-spk gallery ID.</p>

  <h2 class="tbl">All 17 Completely Unseen Adults (102 unseen utterances: 9F + 8M)</h2>
  <table><thead><tr><th>Mode</th><th>WavLM-SV</th><th>SV ID (17/23)</th><th>ECAPA2</th><th>EC2 ID (17/23)</th><th>DTW Mel</th><th>F0 Err</th><th>B1/B2/B3</th><th>UTMOS</th><th>WER</th></tr></thead>
  <tbody>{tbl_rows(summary_all17, modes_17)}</tbody></table>

  <h2 class="tbl">9 Unseen Women (FB, FD, FE, FF, FG, FH, FJ, FK, FL — 54 unseen utterances)</h2>
  <table><thead><tr><th>Mode</th><th>WavLM-SV</th><th>SV ID (17/23)</th><th>ECAPA2</th><th>EC2 ID (17/23)</th><th>DTW Mel</th><th>F0 Err</th><th>B1/B2/B3</th><th>UTMOS</th><th>WER</th></tr></thead>
  <tbody>{tbl_rows(summary_f9, modes_17)}</tbody></table>

  <h2 class="tbl">8 Unseen Men (MA, MB, MC, MD, MG, MI, MJ, MK — 48 unseen utterances)</h2>
  <table><thead><tr><th>Mode</th><th>WavLM-SV</th><th>SV ID (17/23)</th><th>ECAPA2</th><th>EC2 ID (17/23)</th><th>DTW Mel</th><th>F0 Err</th><th>B1/B2/B3</th><th>UTMOS</th><th>WER</th></tr></thead>
  <tbody>{tbl_rows(summary_m8, modes_17)}</tbody></table>

  <h2 class="tbl">6-Speaker Unseen Fast-Adapt Panel (FB, FD, FJ + MA, MC, MJ — 36 unseen utterances)</h2>
  <table><thead><tr><th>Mode</th><th>WavLM-SV</th><th>SV ID (17/23)</th><th>ECAPA2</th><th>EC2 ID (17/23)</th><th>DTW Mel</th><th>F0 Err</th><th>B1/B2/B3</th><th>UTMOS</th><th>WER</th></tr></thead>
  <tbody>{tbl_rows(summary_panel6, modes_panel)}</tbody></table>

  {"".join(sec_html)}
</body>
</html>
"""
    (out_dir / "listen.html").write_text(page)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=repo_root / "out/hill/voice-clone-v9-gen")
    ap.add_argument("--chimera-bin", type=Path, default=repo_root / "target/release/chimera")
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--surrogate", type=Path, required=True)
    ap.add_argument("--tsp-root", type=Path, default=Path.home() / "datasets/tsp/48k")
    ap.add_argument("--align-gz", type=Path, default=repo_root / "tools/phone-compare/alignment.tsv.gz")
    ap.add_argument("--conformer", type=Path, default=DEFAULT_CONFORMER)
    ap.add_argument("--adapt-panel", nargs="*", default=DEFAULT_ADAPT_PANEL)
    ap.add_argument("--adapt-s1", type=int, default=5)
    ap.add_argument("--adapt-s2", type=int, default=9)
    ap.add_argument("--adapt-s3", type=int, default=3)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--utmos-floor", type=float, default=4.00)
    ap.add_argument("--fit-utts", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=min(48, _effective_cpus()))
    args = ap.parse_args()

    out_dir = args.out_dir
    prof_dir = out_dir / "profiles"
    audio_dir = out_dir / "audio"
    prof_dir.mkdir(parents=True, exist_ok=True)
    conf_p = args.conformer if args.conformer.exists() else None

    unseen_spks: list[tuple[str, str]] = [(s, "female") for s in UNSEEN_FEMALE] + [(s, "male") for s in UNSEEN_MALE]
    adapt_panel = set(args.adapt_panel)
    modes_17 = ["default_chcf", "encoder_v9", "surrogate_v9", "surr_v9_vcal"]
    modes_panel = modes_17 + ["fast_adapt_bal", "fast_adapt_max"]
    for sub in ["human"] + modes_panel:
        (audio_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"Loading TSP transcripts & ModernTTSLossEngine for 17-Speaker Unseen Generalization...", flush=True)
    transcripts = load_tsp_transcripts(args.align_gz)
    engine = ModernTTSLossEngine(load_wavlm_layers=False)

    # Build full 23-speaker gallery (Core 6 + Unseen 17) from held-out aligned[4:10]
    gallery23_sv: dict[str, np.ndarray] = {}
    gallery23_ec2: dict[str, np.ndarray] = {}
    for c_spk in CORE6_IDS:
        sex = "female" if c_spk.startswith("F") else "male"
        ws = [w for w in sorted((args.tsp_root / c_spk).glob("*.wav")) if w.stem in transcripts]
        tgts = [engine.prepare_target(w.stem, w, transcripts[w.stem], sex_hint=sex) for w in ws[4:10]]
        g_sv = np.mean([t.sv_emb_cm for t in tgts], axis=0)
        gallery23_sv[c_spk] = g_sv / (np.linalg.norm(g_sv) + 1e-12)
        if all(t.ecapa2_emb_cm is not None for t in tgts):
            g_e = np.mean([t.ecapa2_emb_cm for t in tgts], axis=0)
            gallery23_ec2[c_spk] = g_e / (np.linalg.norm(g_e) + 1e-12)

    fit_by_spk: dict[str, list[TargetCache]] = {}
    held_by_spk: dict[str, list[TargetCache]] = {}
    profs: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in modes_panel if m != "default_chcf"}
    timings: dict[str, dict[str, float]] = collections.defaultdict(dict)

    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="chimera_gen17_", dir=tmp_root) as td:
        tmp_dir = Path(td)
        # 1. Zero-shot Encoder v8 (<0.15s), Surrogate v8 (~7s), and Surrogate+VCal (~14s) for ALL 17 unseen humans!
        for spk, sex in unseen_spks:
            ws = [w for w in sorted((args.tsp_root / spk).glob("*.wav")) if w.stem in transcripts]
            held_ws = ws[4:10]
            extra = max(0, args.fit_utts - 4)
            fit_ws = ws[:4] + ws[10 : 10 + extra]
            fit_tgts = [engine.prepare_target(w.stem, w, transcripts[w.stem], sex_hint=sex) for w in fit_ws]
            held_tgts = [engine.prepare_target(w.stem, w, transcripts[w.stem], sex_hint=sex) for w in held_ws]
            fit_by_spk[spk] = fit_tgts
            held_by_spk[spk] = held_tgts

            g_sv = np.mean([t.sv_emb_cm for t in held_tgts], axis=0)
            gallery23_sv[spk] = g_sv / (np.linalg.norm(g_sv) + 1e-12)
            if all(t.ecapa2_emb_cm is not None for t in held_tgts):
                g_e = np.mean([t.ecapa2_emb_cm for t in held_tgts], axis=0)
                gallery23_ec2[spk] = g_e / (np.linalg.norm(g_e) + 1e-12)

            for t, w in zip(held_tgts, held_ws):
                raw, sr = load_mono(w)
                sf.write(str(audio_dir / "human" / f"{t.utt_id}.wav"), active_rms_normalize(raw, sr).astype(np.float32), sr)

            # (a) Encoder v9 (<0.15s)
            t0 = time.time()
            p_enc = predict_profile_from_targets(args.encoder, fit_tgts, sex_override=sex, name=f"{spk}_enc_v9")
            timings["encoder_v9"][spk] = round(time.time() - t0, 3)
            profs["encoder_v9"][spk] = p_enc
            (prof_dir / f"{spk}_encoder.voice.json").write_text(json.dumps(p_enc, indent=2) + "\n")

            # (b) Surrogate v9 GPU Adam (<0.5s)
            t0 = time.time()
            p_surr, sdiag = surrogate_optimize_profile(
                args.surrogate,
                fit_tgts,
                enc_ckpt_path=args.encoder,
                init_profile=p_enc,
                sex_override=sex,
                name=f"{spk}_surr_v9",
                utmos_floor=args.utmos_floor,
            )
            timings["surrogate_v9"][spk] = round(time.time() - t0, 3)
            profs["surrogate_v9"][spk] = p_surr
            (prof_dir / f"{spk}_surrogate.voice.json").write_text(json.dumps(p_surr, indent=2) + "\n")

            # (c) Surrogate v9 + exact F0 cal + analytical per-vowel cal (<2.0s, zero CMA-ES!)
            t0 = time.time()
            p_vcal = calibrate_f0_fast(p_surr, fit_tgts, sex, args.chimera_bin, conf_p, tmp_dir, args.jobs)
            shifts = calibrate_speaker_vowels(
                p_vcal, fit_tgts, args.chimera_bin, engine, sex, tmp_dir, num_jobs=args.jobs, conformer_path=conf_p, verbose=False
            )
            if shifts:
                p_vcal["phoneShift"] = {
                    ipa: {k: round(float(v) * 0.65, 4) for k, v in dm.items() if abs(float(v) * 0.65) >= 0.004}
                    for ipa, dm in shifts.items()
                }
                p_vcal["phoneShift"] = {ipa: dm for ipa, dm in p_vcal["phoneShift"].items() if dm}
            timings["surr_v9_vcal"][spk] = round(timings["surrogate_v9"][spk] + (time.time() - t0), 2)
            profs["surr_v9_vcal"][spk] = p_vcal
            (prof_dir / f"{spk}_surr_vcal.voice.json").write_text(json.dumps(p_vcal, indent=2) + "\n")
            print(
                f"  [Unseen {spk} ({sex})] enc={timings['encoder_v9'][spk]*1000:.0f}ms "
                f"surr={timings['surrogate_v9'][spk]:.2f}s (pred_sv={sdiag['pred_sv_cos']:.3f} pred_ec2={sdiag['pred_ec2_cos']:.3f} utm={sdiag['pred_utmos']:.2f}) "
                f"vcal={timings['surr_v9_vcal'][spk]:.2f}s (ps={len(p_vcal.get('phoneShift',{}))})",
                flush=True,
            )

        # 2. Fast-Adapt Precision v9-phys on the 6-speaker completely unseen panel (FB, FD, FJ + MA, MC, MJ)
        if adapt_panel:
            print(f"\n=== Fast-Adapt Precision v9-phys on {len(adapt_panel)} Completely Unseen Humans ===", flush=True)
            utmos_d = PersistentUTMOS()
            ren_d = PersistentRenderDaemon(args.chimera_bin, num_jobs=args.jobs, fs=48000, conformer_path=conf_p)
            try:
                for spk, sex in unseen_spks:
                    if spk not in adapt_panel:
                        continue
                    print(f"\n--- Fast-Adapting Unseen Speaker {spk} ({sex}) ---", flush=True)
                    t0 = time.time()
                    p_max, _ = clone_speaker(
                        fit_by_spk[spk][:4],
                        args.chimera_bin,
                        engine,
                        cal_targets=fit_by_spk[spk],
                        sex=sex,
                        name=f"{spk}_fast_v9",
                        init_profile=profs["surrogate_v9"][spk],
                        extra_init_profiles=[profs["encoder_v9"][spk]],
                        iters=args.adapt_s2,
                        stage1_iters=args.adapt_s1,
                        polish_iters=args.adapt_s3,
                        popsize=args.pop,
                        copy_synth_fit=False,
                        source_strength=1.0,
                        fit_rate=False,
                        use_vowel_cal=True,
                        utmos_floor=args.utmos_floor,
                        daemon_fs=48000,
                        conformer_path=conf_p,
                        render_daemon=ren_d,
                        utmos_scorer=utmos_d,
                        num_jobs=args.jobs,
                        seed=42,
                        verbose=True,
                    )
                    timings["fast_adapt_max"][spk] = round(time.time() - t0, 1)
                    pareto_tgts = fit_by_spk[spk][4:10] if len(fit_by_spk[spk]) >= 10 else fit_by_spk[spk][:6]
                    p_bal = select_pareto_profile(
                        p_max,
                        pareto_tgts,
                        sex,
                        args.chimera_bin,
                        engine,
                        cal_targets=fit_by_spk[spk],
                        target_utmos=args.utmos_floor,
                        keep_rate=False,
                        conformer_path=conf_p,
                        render_daemon=ren_d,
                        utmos_scorer=utmos_d,
                        num_jobs=args.jobs,
                        verbose=True,
                    )
                    profs["fast_adapt_max"][spk] = p_max
                    profs["fast_adapt_bal"][spk] = p_bal
                    (prof_dir / f"{spk}_fast_max.voice.json").write_text(json.dumps(p_max, indent=2) + "\n")
                    (prof_dir / f"{spk}_fast_bal.voice.json").write_text(json.dumps(p_bal, indent=2) + "\n")
                    print(f"  -> Unseen {spk} adapted in {timings['fast_adapt_max'][spk]:.1f}s", flush=True)
            finally:
                ren_d.close()
                utmos_d.close()

    # 3. Render all held-out utterances across all modes
    print("\n=== Rendering 102 unseen utterances across zero-shot/surrogate/vcal + 36 fast-adapt ===", flush=True)
    for m in modes_panel:
        jobs = []
        for spk, sex in unseen_spks:
            if m.startswith("fast_adapt") and spk not in adapt_panel:
                continue
            for t in held_by_spk[spk]:
                prof_m = profs[m][spk] if m != "default_chcf" else None
                job: dict[str, Any] = {"stem": t.utt_id, "text": t.text, "body": (prof_m.get("base", sex) if prof_m else sex)}
                if prof_m is not None:
                    job["profile"] = prof_m
                jobs.append(job)
        if jobs:
            render_batch(args.chimera_bin, jobs, audio_dir / m, num_jobs=args.jobs, conformer_path=conf_p)

    # 4. Score all metrics + 17-Speaker & 23-Speaker Gallery ID + UTMOS + Whisper WER
    print("\n=== Scoring 17-Speaker Unseen Generalization (WavLM-SV, ECAPA2, 17/23-spk ID, Mel, Praat, UTMOS, WER) ===", flush=True)
    spks17 = [s for s, _ in unseen_spks]
    spks23 = CORE6_IDS + spks17
    mat17_sv = np.stack([gallery23_sv[s] for s in spks17], axis=0)
    mat23_sv = np.stack([gallery23_sv[s] for s in spks23], axis=0)
    mat17_ec2 = np.stack([gallery23_ec2[s] for s in spks17], axis=0)
    mat23_ec2 = np.stack([gallery23_ec2[s] for s in spks23], axis=0)

    all_eval: dict[str, dict[str, list[dict[str, Any]]]] = {m: collections.defaultdict(list) for m in modes_panel}
    all_utmos_wavs: list[Path] = [audio_dir / "human" / f"{t.utt_id}.wav" for s, _ in unseen_spks for t in held_by_spk[s]]

    for m in modes_panel:
        wpaths, tgts_f, spks_f = [], [], []
        for spk, _ in unseen_spks:
            if m.startswith("fast_adapt") and spk not in adapt_panel:
                continue
            for t in held_by_spk[spk]:
                wp = audio_dir / m / f"{t.utt_id}.wav"
                wpaths.append(wp)
                tgts_f.append(t)
                spks_f.append(spk)
                all_utmos_wavs.append(wp)
        if not wpaths:
            continue

        w16_raws, w16_cms = [], []
        for wp in wpaths:
            raw, sr = load_mono(wp)
            norm = active_rms_normalize(raw, sr)
            w16_raws.append(resample_audio(norm, sr, SR_WAVLM))
            w16_cms.append(channel_match_16k(norm, sr))
        embs_raw = engine.sv_embeddings(w16_raws, batch_size=32)
        embs_cm = engine.sv_embeddings(w16_cms, batch_size=32)
        ec2_raw = engine.ecapa2_embeddings(w16_raws)
        ec2_cm = engine.ecapa2_embeddings(w16_cms)

        for idx, (wp, tgt, spk) in enumerate(zip(wpaths, tgts_f, spks_f)):
            s17 = mat17_sv @ embs_cm[idx]
            s23 = mat23_sv @ embs_cm[idx]
            e17 = mat17_ec2 @ ec2_cm[idx]
            e23 = mat23_ec2 @ ec2_cm[idx]
            top5_e23 = [spks23[i] for i in np.argsort(-e23)[:5]]

            res = engine.evaluate_pair(
                wp,
                tgt,
                sv_emb_raw=embs_raw[idx],
                sv_emb_cm=embs_cm[idx],
                ecapa2_emb_raw=(ec2_raw[idx] if ec2_raw is not None else None),
                ecapa2_emb_cm=(ec2_cm[idx] if ec2_cm is not None else None),
                with_wavlm_layers=False,
                with_praat=True,
                direct_aligned=False,
            )
            res["utt_id"] = tgt.utt_id
            res["spk"] = spk
            res["id17_sv_hit"] = 1 if spks17[int(np.argmax(s17))] == spk else 0
            res["id23_sv_hit"] = 1 if spks23[int(np.argmax(s23))] == spk else 0
            res["id17_ec2_hit"] = 1 if spks17[int(np.argmax(e17))] == spk else 0
            res["id23_ec2_hit"] = 1 if spks23[int(np.argmax(e23))] == spk else 0
            res["id23_ec2_top5"] = 1 if spk in top5_e23 else 0
            all_eval[m][spk].append(res)

    utmos_map = score_utmos_batch(all_utmos_wavs, out_dir)
    wer_by_mode_subset: dict[tuple[str, str], tuple[float, int, int]] = {}
    for m in modes_panel:
        # Compute WER on full 17 (if applicable) and on adapt panel 6
        if not m.startswith("fast_adapt"):
            pairs17 = [(audio_dir / m / f"{t.utt_id}.wav", t.text) for s, _ in unseen_spks for t in held_by_spk[s]]
            wer_by_mode_subset[(m, "all17")] = score_whisper_wer(pairs17, out_dir)
            pairs_f = [(audio_dir / m / f"{t.utt_id}.wav", t.text) for s in UNSEEN_FEMALE for t in held_by_spk[s]]
            wer_by_mode_subset[(m, "f9")] = score_whisper_wer(pairs_f, out_dir)
            pairs_m = [(audio_dir / m / f"{t.utt_id}.wav", t.text) for s in UNSEEN_MALE for t in held_by_spk[s]]
            wer_by_mode_subset[(m, "m8")] = score_whisper_wer(pairs_m, out_dir)
        pairs6 = [(audio_dir / m / f"{t.utt_id}.wav", t.text) for s, _ in unseen_spks if s in adapt_panel for t in held_by_spk[s]]
        if pairs6:
            wer_by_mode_subset[(m, "panel6")] = score_whisper_wer(pairs6, out_dir)

    def agg(items: list[dict[str, Any]], mode: str, tag: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sv_cos_cm": round(float(np.mean([x["sv_cos_cm"] for x in items])), 4),
            "ecapa2_cos_cm": round(float(np.mean([x["ecapa2_cos_cm"] for x in items])), 4),
            "id17_sv_top1": round(100.0 * float(np.mean([x["id17_sv_hit"] for x in items])), 1),
            "id23_sv_top1": round(100.0 * float(np.mean([x["id23_sv_hit"] for x in items])), 1),
            "id17_ec2_top1": round(100.0 * float(np.mean([x["id17_ec2_hit"] for x in items])), 1),
            "id23_ec2_top1": round(100.0 * float(np.mean([x["id23_ec2_hit"] for x in items])), 1),
            "id23_ec2_top5": round(100.0 * float(np.mean([x["id23_ec2_top5"] for x in items])), 1),
            "dtw_mel_l1_db": round(float(np.mean([x["dtw_mel_l1_db"] for x in items])), 3),
            "lpc_env_l1_db": round(float(np.mean([x["lpc_env_l1_db"] for x in items])), 3),
            "f0_abs_err_st": round(float(np.mean([abs(x["praat"]["f0_err_st"]) for x in items])), 3),
            "f1_abs_err_hz": round(float(np.mean([abs(x["praat"]["f1_err_hz"]) for x in items])), 1),
            "f2_abs_err_hz": round(float(np.mean([abs(x["praat"]["f2_err_hz"]) for x in items])), 1),
            "f3_abs_err_hz": round(float(np.mean([abs(x["praat"]["f3_err_hz"]) for x in items])), 1),
            "b1_synth": round(float(np.mean([x["praat"]["b1_synth"] for x in items])), 1),
            "b2_synth": round(float(np.mean([x["praat"]["b2_synth"] for x in items])), 1),
            "b3_synth": round(float(np.mean([x["praat"]["b3_synth"] for x in items])), 1),
            "b1_target": round(float(np.mean([x["praat"]["b1_target"] for x in items])), 1),
            "b2_target": round(float(np.mean([x["praat"]["b2_target"] for x in items])), 1),
            "b3_target": round(float(np.mean([x["praat"]["b3_target"] for x in items])), 1),
            "hnr_synth": round(float(np.mean([x["praat"]["hnr_synth"] for x in items])), 2),
            "hnr_target": round(float(np.mean([x["praat"]["hnr_target"] for x in items])), 2),
            "band_signed_db": {b: round(float(np.mean([x["band_signed_db"][b] for x in items])), 3) for b, _, _ in PHYS_BANDS},
        }
        for dk in ("env_p95_p15", "crest_db", "q1_q4_db", "h1h2_tail_lift", "h1h2_lo_minus_hi", "vsa_log2", "f2_std"):
            if all(dk in x for x in items):
                out[f"{dk}_synth"] = round(float(np.mean([x[dk] for x in items])), 3)
            tk = f"{dk}_target"
            if all(tk in x for x in items):
                out[tk] = round(float(np.mean([x[tk] for x in items])), 3)
        uvs = [utmos_map.get(str(audio_dir / mode / f"{x['utt_id']}.wav")) for x in items]
        uvs = [v for v in uvs if v is not None]
        if uvs:
            out["utmos"] = round(float(np.mean(uvs)), 4)
        if tag and (mode, tag) in wer_by_mode_subset:
            wpct, errs, tot = wer_by_mode_subset[(mode, tag)]
            out["wer_pct"] = round(wpct, 2)
            out["wer_detail"] = f"{errs}/{tot}"
        return out

    summary_all17 = {m: agg([x for s in spks17 for x in all_eval[m][s]], m, "all17") for m in modes_17}
    summary_f9 = {m: agg([x for s in UNSEEN_FEMALE for x in all_eval[m][s]], m, "f9") for m in modes_17}
    summary_m8 = {m: agg([x for s in UNSEEN_MALE for x in all_eval[m][s]], m, "m8") for m in modes_17}
    summary_panel6 = {m: agg([x for s in spks17 if s in adapt_panel for x in all_eval[m][s]], m, "panel6") for m in modes_panel if any(all_eval[m][s] for s in adapt_panel)}
    per_spk_summary: dict[str, dict[str, Any]] = {s: {} for s in spks17}
    for m in modes_panel:
        for s in spks17:
            if all_eval[m][s]:
                per_spk_summary[s][m] = agg(all_eval[m][s], m)

    hu_vals = [utmos_map.get(str(audio_dir / "human" / f"{t.utt_id}.wav")) for s in spks17 for t in held_by_spk[s]]
    hu_vals = [v for v in hu_vals if v is not None]

    report = {
        "unseen_speakers": [{"id": s, "sex": sx} for s, sx in unseen_spks],
        "adapt_panel": sorted(adapt_panel),
        "human_utmos": round(float(np.mean(hu_vals)), 4) if hu_vals else None,
        "timings_s": dict(timings),
        "summary_all17": summary_all17,
        "summary_f9": summary_f9,
        "summary_m8": summary_m8,
        "summary_panel6": summary_panel6,
        "per_speaker": per_spk_summary,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    build_gen_listen_html(
        out_dir, unseen_spks, adapt_panel, held_by_spk,
        summary_all17, summary_f9, summary_m8, summary_panel6,
        per_spk_summary, modes_17, modes_panel,
    )

    print("\n================ 17-SPEAKER UNSEEN GENERALIZATION (102 UNSEEN UTTS) ================")
    for m in modes_17:
        s = summary_all17[m]
        print(
            f"{m:14s} | SV={s['sv_cos_cm']:.4f} (17:{s['id17_sv_top1']:4.1f}% 23:{s['id23_sv_top1']:4.1f}%) | "
            f"EC2={s['ecapa2_cos_cm']:.4f} (17:{s['id17_ec2_top1']:4.1f}% 23:{s['id23_ec2_top1']:4.1f}% T5:{s['id23_ec2_top5']:4.1f}%) | "
            f"Mel={s['dtw_mel_l1_db']:.2f} | F0e={s['f0_abs_err_st']:.2f}st | UTM={s.get('utmos',0):.3f} | WER={s.get('wer_pct',0):.2f}%"
        )
    print("\n================ 6-SPEAKER UNSEEN FAST-ADAPT PANEL (36 UNSEEN UTTS) ================")
    for m in modes_panel:
        if m not in summary_panel6:
            continue
        s = summary_panel6[m]
        print(
            f"{m:14s} | SV={s['sv_cos_cm']:.4f} (17:{s['id17_sv_top1']:4.1f}% 23:{s['id23_sv_top1']:4.1f}%) | "
            f"EC2={s['ecapa2_cos_cm']:.4f} (17:{s['id17_ec2_top1']:4.1f}% 23:{s['id23_ec2_top1']:4.1f}% T5:{s['id23_ec2_top5']:4.1f}%) | "
            f"Mel={s['dtw_mel_l1_db']:.2f} | F0e={s['f0_abs_err_st']:.2f}st | UTM={s.get('utmos',0):.3f} | WER={s.get('wer_pct',0):.2f}%"
        )
    print(f"\nReport -> {out_dir / 'benchmark_report.json'}")
    print(f"Listen -> {out_dir / 'listen.html'}")


if __name__ == "__main__":
    main()
