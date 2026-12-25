#!/usr/bin/env python3
"""Causal single-factor & combo ablations for Rust v2 pure-physics upgrades (`chimera_v2`).

Strictly 100% pure physics (`disable_cavity: true`, `no_cavity_spans: false`, zero neural vocoder,
zero text leakage). Evaluates ONLY on `dev16` (8M + 8F); `held16` is NEVER touched.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from perceptual_scorer import LTAS_EDGES, PerceptualScorer, _load_norm_mono

BAND_LABELS = [f"{a}-{b}" for a, b in zip(LTAS_EDGES[:-1], LTAS_EDGES[1:])]

SINGLE_ABLATIONS: list[tuple[str, str | None, dict[str, float], dict[str, float]]] = [
    # (arm_name, family, v2_male, v2_female)
    ("B0_v2bin", None, {}, {}),
    ("2A_velvet_05", "2A", {"propVelvet": 0.5}, {"propVelvet": 0.5}),
    ("2A_velvet_10", "2A", {"propVelvet": 1.0}, {"propVelvet": 1.0}),
    ("2B_wallhp_160_220", "2B", {"wallRadHpHz": 160.0}, {"wallRadHpHz": 220.0}),
    ("2B_wallhp_220_300", "2B", {"wallRadHpHz": 220.0}, {"wallRadHpHz": 300.0}),
    ("2C_therm_06", "2C", {"thermalLoScale": 0.6, "thermalLoHz": 700.0}, {"thermalLoScale": 0.6, "thermalLoHz": 700.0}),
    ("2C_therm_12", "2C", {"thermalLoScale": 1.2, "thermalLoHz": 700.0}, {"thermalLoScale": 1.2, "thermalLoHz": 700.0}),
    ("2D1_vent_014", "2D1", {"ventricleArea": 0.14}, {"ventricleArea": 0.14}),
    ("2D1_vent_026", "2D1", {"ventricleArea": 0.26}, {"ventricleArea": 0.26}),
    ("2D2_subl_018", "2D2", {"sublingualArea": 0.18}, {"sublingualArea": 0.18}),
    ("2D2_subl_032", "2D2", {"sublingualArea": 0.32}, {"sublingualArea": 0.32}),
    ("2D3_bucc_018", "2D3", {"buccalArea": 0.18}, {"buccalArea": 0.18}),
    ("2D3_bucc_032", "2D3", {"buccalArea": 0.32}, {"buccalArea": 0.32}),
    ("2E_alv_055", "2E", {"alvBoostScale": 0.55}, {"alvBoostScale": 0.55}),
    ("2E_alv_075", "2E", {"alvBoostScale": 0.75}, {"alvBoostScale": 0.75}),
]

FAMILIES = ["2A", "2B", "2C", "2D1", "2D2", "2D3", "2E"]


def _check_wav_health(wav_path: Path) -> None:
    x, _ = sf.read(str(wav_path), dtype="float32")
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise RuntimeError(f"Non-finite or empty WAV generated: {wav_path}")
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if rms < 1e-6:
        raise RuntimeError(f"Silent WAV generated (rms={rms:.3e}): {wav_path}")


def _extract_ltas_13(scorer: PerceptualScorer, wav_path: Path) -> list[float]:
    w24, _ = _load_norm_mono(wav_path)
    sp = scorer._extract_spec_single(w24)
    return [float(v) for v in sp["ltas"].cpu().numpy()]


def _summarize_group(
    recs: list[dict[str, Any]],
    ltas_list: list[list[float]],
    gan_list: list[dict[str, float]] | None,
) -> dict[str, Any]:
    errs = sum(r["whisper"]["errs"] for r in recs)
    words = sum(r["whisper"]["n_words"] for r in recs)
    ltas_mean = np.mean(np.array(ltas_list, dtype=np.float64), axis=0)
    out: dict[str, Any] = {
        "n": len(recs),
        "loss_perc": round(float(np.mean([r["loss_perc"] for r in recs])), 5),
        "wavlm_lo": round(float(np.mean([r["wavlm_lo"] for r in recs])), 5),
        "wavlm_mid": round(float(np.mean([r["wavlm_mid"] for r in recs])), 5),
        "mr_stft": round(float(np.mean([r["mr_stft"] for r in recs])), 5),
        "mel_l1": round(float(np.mean([r["mel_l1"] for r in recs])), 5),
        "ltas_l1": round(float(np.mean([r["ltas_l1"] for r in recs])), 3),
        "p2v_pred": round(float(np.mean([r["p2v_pred"] for r in recs])), 2),
        "wer": round(errs / max(1, words), 5),
        "wer_errs": errs,
        "wer_words": words,
        "ltas_13": {lbl: round(float(val), 2) for lbl, val in zip(BAND_LABELS, ltas_mean)},
    }
    if gan_list is not None:
        out["gan_logit"] = round(float(np.mean([g["gan_logit"] for g in gan_list])), 4)
        out["mpd_logit"] = round(float(np.mean([g["mpd_logit"] for g in gan_list])), 4)
        out["mrd_logit"] = round(float(np.mean([g["mrd_logit"] for g in gan_list])), 4)
        out["gan_prob"] = round(float(np.mean([g["gan_prob"] for g in gan_list])), 4)
    return out


def _build_ref_ltas(scorer: PerceptualScorer, panel: list[dict[str, Any]], ref_dir: Path) -> dict[str, dict[str, float]]:
    ltas_all = [_extract_ltas_13(scorer, ref_dir / f"{it['id']}.wav") for it in panel]
    out: dict[str, dict[str, float]] = {}
    for grp, flt in [
        ("all", lambda i: True),
        ("male", lambda i: panel[i]["body"] == "male"),
        ("female", lambda i: panel[i]["body"] == "female"),
    ]:
        arr = np.mean(np.array([ltas_all[i] for i in range(len(panel)) if flt(i)], dtype=np.float64), axis=0)
        out[grp] = {lbl: round(float(val), 2) for lbl, val in zip(BAND_LABELS, arr)}
    return out


def _render_and_score_arm(
    daemon: ChimeraDaemon,
    scorer: PerceptualScorer,
    gan_scorer: Any | None,
    panel: list[dict[str, Any]],
    wav_root: Path,
    arm_name: str,
    v2_male: dict[str, float],
    v2_female: dict[str, float],
) -> dict[str, Any]:
    t0 = time.monotonic()
    arm_dir = wav_root / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for it in panel:
        v2 = v2_male if it["body"] == "male" else v2_female
        job: dict[str, Any] = {"plan_id": it["id"], "stem": it["id"]}
        if v2:
            job["v2"] = dict(v2)
        jobs.append(job)

    daemon._call({
        "cmd": "render",
        "out_dir": str(arm_dir),
        "disable_cavity": True,
        "no_cavity_spans": False,
        "jobs": jobs,
    })

    paths = [arm_dir / f"{it['id']}.wav" for it in panel]
    for p in paths:
        _check_wav_health(p)

    ids = [it["id"] for it in panel]
    texts = [it["text"] for it in panel]
    recs = scorer.score_items_paths(paths, ids, texts, with_whisper=True)
    ltas_all = [_extract_ltas_13(scorer, p) for p in paths]
    gan_all = gan_scorer.score_paths(paths) if gan_scorer is not None else None

    summary: dict[str, Any] = {}
    for grp, flt in [
        ("all", lambda i: True),
        ("male", lambda i: panel[i]["body"] == "male"),
        ("female", lambda i: panel[i]["body"] == "female"),
    ]:
        idxs = [i for i in range(len(panel)) if flt(i)]
        summary[grp] = _summarize_group(
            [recs[i] for i in idxs],
            [ltas_all[i] for i in idxs],
            [gan_all[i] for i in idxs] if gan_all is not None else None,
        )

    dt = time.monotonic() - t0
    a, m, f = summary["all"], summary["male"], summary["female"]
    gtxt = f" gan={a['gan_logit']:+.3f}" if "gan_logit" in a else ""
    print(
        f"[{arm_name:18s}] ALL loss={a['loss_perc']:.4f} wL={a['wavlm_lo']:.4f} wM={a['wavlm_mid']:.4f} "
        f"ltas={a['ltas_l1']:.2f}dB p2v={a['p2v_pred']:.2f} wer={a['wer']*100:.2f}%{gtxt} | "
        f"M={m['loss_perc']:.4f}({m['wer']*100:.1f}%) F={f['loss_perc']:.4f}({f['wer']*100:.1f}%) [{dt:.1f}s]",
        flush=True,
    )
    return {
        "arm": arm_name,
        "v2_male": dict(v2_male),
        "v2_female": dict(v2_female),
        "elapsed_s": round(dt, 2),
        "summary": summary,
    }


def _select_combo(arms_by_name: dict[str, dict[str, Any]]) -> tuple[dict[str, float], dict[str, float], dict[str, list[str]]]:
    base = arms_by_name["B0_v2bin"]["summary"]
    combo_v2: dict[str, dict[str, float]] = {"male": {}, "female": {}}
    picked: dict[str, list[str]] = {"male": [], "female": []}

    for body in ("male", "female"):
        b_loss = base[body]["loss_perc"]
        b_wer = base[body]["wer"]
        for fam in FAMILIES:
            cands = [(name, v2m, v2f) for name, fm, v2m, v2f in SINGLE_ABLATIONS if fm == fam]
            best_cand = None
            best_loss = b_loss
            for name, v2m, v2f in cands:
                st = arms_by_name[name]["summary"][body]
                if st["loss_perc"] < best_loss and st["wer"] <= b_wer + 0.015:
                    best_loss = st["loss_perc"]
                    best_cand = (name, v2m if body == "male" else v2f)
            if best_cand is not None:
                picked[body].append(best_cand[0])
                combo_v2[body].update(best_cand[1])
    return combo_v2["male"], combo_v2["female"], picked


def _print_summary_table(results: dict[str, Any]) -> None:
    print("\n=== TRACK 1 ABLATION SUMMARY (dev16) ===")
    header = f"{'ARM':18s} {'GRP':3s} | {'LOSS':>6s} {'w_lo':>6s} {'w_mid':>6s} {'stft':>6s} {'mel':>6s} {'ltas':>5s} {'p2v':>5s} {'WER':>6s} | {'GAN':>7s}"
    print(header)
    print("-" * len(header))
    for rec in results["arms"]:
        for grp, gl in (("all", "ALL"), ("male", "M"), ("female", "F")):
            s = rec["summary"][grp]
            gan_s = f"{s['gan_logit']:+7.3f}" if "gan_logit" in s else "    n/a"
            print(
                f"{rec['arm']:18s} {gl:3s} | {s['loss_perc']:6.4f} {s['wavlm_lo']:6.4f} {s['wavlm_mid']:6.4f} "
                f"{s['mr_stft']:6.4f} {s['mel_l1']:6.4f} {s['ltas_l1']:5.2f} {s['p2v_pred']:5.2f} {s['wer']*100:5.2f}% | {gan_s}"
            )

    by_name = {r["arm"]: r for r in results["arms"]}
    b0 = by_name["B0_v2bin"]["summary"]
    ref_ltas = results["ref_ltas_13"]
    for target in ("2B_wallhp_160_220", "Track1_combo"):
        if target not in by_name:
            continue
        tgt = by_name[target]["summary"]
        for body in ("male", "female"):
            print(f"\n=== 13-BAND LTAS DELTA ({target} / {body.upper()}) ===")
            print(f"{'BAND Hz':11s} | {'B0':>6s} {'TGT':>6s} {'REF':>6s} | {'dB(T-B0)':>8s} {'dB(T-REF)':>9s}")
            for lbl in BAND_LABELS:
                vb = b0[body]["ltas_13"][lbl]
                vt = tgt[body]["ltas_13"][lbl]
                vr = ref_ltas[body][lbl]
                print(f"{lbl:11s} | {vb:6.2f} {vt:6.2f} {vr:6.2f} | {vt-vb:+8.2f} {vt-vr:+9.2f}")


def cmd_rescore_gan(args: argparse.Namespace) -> None:
    res_path = args.out_dir / "results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Missing {res_path}")
    if not args.gan_ckpt.exists():
        raise FileNotFoundError(f"Missing GAN checkpoint {args.gan_ckpt}")

    from gan_discriminator import GANDiscScorer

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    results = json.loads(res_path.read_text())
    gan_scorer = GANDiscScorer(args.gan_ckpt, device=args.device)
    wav_root = args.out_dir / "wavs"

    for rec in results["arms"]:
        arm_dir = wav_root / rec["arm"]
        paths = [arm_dir / f"{it['id']}.wav" for it in panel]
        gan_all = gan_scorer.score_paths(paths)
        for grp, flt in [
            ("all", lambda i: True),
            ("male", lambda i: panel[i]["body"] == "male"),
            ("female", lambda i: panel[i]["body"] == "female"),
        ]:
            idxs = [i for i in range(len(panel)) if flt(i)]
            sub = [gan_all[i] for i in idxs]
            rec["summary"][grp]["gan_logit"] = round(float(np.mean([g["gan_logit"] for g in sub])), 4)
            rec["summary"][grp]["mpd_logit"] = round(float(np.mean([g["mpd_logit"] for g in sub])), 4)
            rec["summary"][grp]["mrd_logit"] = round(float(np.mean([g["mrd_logit"] for g in sub])), 4)
            rec["summary"][grp]["gan_prob"] = round(float(np.mean([g["gan_prob"] for g in sub])), 4)

    results["gan_ckpt"] = str(args.gan_ckpt)
    res_path.write_text(json.dumps(results, indent=2) + "\n")
    _print_summary_table(results)
    print(f"\n[Track1] Updated {res_path} with GAN scores.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/track1_ablation"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v1.pt"))
    ap.add_argument("--rescore-gan-only", action="store_true")
    args = ap.parse_args()

    if args.rescore_gan_only:
        cmd_rescore_gan(args)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_root = args.out_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008/dev16"

    scorer = PerceptualScorer(items=panel, ref_dir=ref_dir, device=args.device, need_whisper=True)
    gan_scorer = None
    if args.gan_ckpt.exists():
        from gan_discriminator import GANDiscScorer

        gan_scorer = GANDiscScorer(args.gan_ckpt, device=args.device)
        print(f"[Track1] Loaded GAN discriminator: {args.gan_ckpt}", flush=True)
    else:
        print(f"[Track1] GAN checkpoint not found yet ({args.gan_ckpt}); will score perceptual+WER only.", flush=True)

    ref_ltas = _build_ref_ltas(scorer, panel, ref_dir)
    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    arms_out: list[dict[str, Any]] = []
    arms_by_name: dict[str, dict[str, Any]] = {}

    try:
        daemon.ensure_plans(panel)
        for name, _fam, v2_m, v2_f in SINGLE_ABLATIONS:
            rec = _render_and_score_arm(daemon, scorer, gan_scorer, panel, wav_root, name, v2_m, v2_f)
            arms_out.append(rec)
            arms_by_name[name] = rec

        combo_m, combo_f, picked = _select_combo(arms_by_name)
        print(f"\n[Track1_combo] picked male={picked['male']} -> {combo_m}", flush=True)
        print(f"[Track1_combo] picked female={picked['female']} -> {combo_f}", flush=True)
        combo_rec = _render_and_score_arm(daemon, scorer, gan_scorer, panel, wav_root, "Track1_combo", combo_m, combo_f)
        combo_rec["picked"] = picked
        arms_out.append(combo_rec)
    finally:
        daemon.close()
        scorer.close()

    results = {
        "bin": str(args.bin),
        "split": "dev16",
        "disable_cavity": True,
        "no_cavity_spans": False,
        "gan_ckpt": str(args.gan_ckpt) if gan_scorer is not None else None,
        "ref_ltas_13": ref_ltas,
        "arms": arms_out,
    }
    res_path = args.out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n")
    _print_summary_table(results)
    print(f"\n[Track1] Saved {res_path}", flush=True)


if __name__ == "__main__":
    main()
