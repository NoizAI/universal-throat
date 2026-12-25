#!/usr/bin/env python3
"""Targeted 10D GlottisV6 calibration on dev48 (freezes all 60+ tract/wall/prop params at Iter5_turbo)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, acoustic_stats
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer
from perceptual_scorer import PerceptualScorer


def build_space(base_cfg: dict[str, Any], body: str) -> list[tuple[str, str, float, float]]:
    prof = base_cfg[f"profile_{body}"]
    p_oq = float(prof.get("oqDelta", 0.05))
    p_os = float(prof.get("openSkew", 1.15))
    p_rf = float(prof.get("returnFilletMs", 0.07))
    p_pg = float(prof.get("posteriorGap", 0.015))
    p_oa = float(prof.get("openAspiration", 0.06))
    p_ol = float(prof.get("openAspLow", 0.22))
    return [
        ("v2", "v6Perturb", 0.0, 1.5),
        ("v2", "v6SliceAsym", 0.0, 1.2),
        ("v2", "v6OqCap", 0.72, 0.88),
        ("v2", "v6AspDiss", 0.0, 1.25),
        ("prof", "oqDelta", max(-0.10, p_oq - 0.08), min(0.20, p_oq + 0.08)),
        ("prof", "openSkew", max(0.60, p_os - 0.35), min(1.80, p_os + 0.35)),
        ("prof", "returnFilletMs", max(0.02, p_rf * 0.50), min(0.22, max(0.10, p_rf * 1.80))),
        ("prof", "posteriorGap", 0.0, min(0.08, max(0.03, p_pg * 2.50))),
        ("prof", "openAspiration", max(0.0, p_oa * 0.30), min(0.35, max(0.08, p_oa * 2.20))),
        ("prof", "openAspLow", max(0.0, p_ol * 0.30), min(0.55, max(0.15, p_ol * 2.20))),
    ]


def vec_to_cfg(
    x: np.ndarray,
    space: list[tuple[str, str, float, float]],
    base_cfg: dict[str, Any],
    body: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg[f"v2_{body}"]["glottisV6"] = 1.0
    for val, (grp, key, lo, hi) in zip(x, space):
        v = float(np.clip(val, lo, hi))
        if grp == "v2":
            cfg[f"v2_{body}"][key] = round(v, 5)
        else:
            cfg[f"profile_{body}"][key] = round(v, 5)
    return cfg


def cfg_to_vec(
    v2_ov: dict[str, float],
    space: list[tuple[str, str, float, float]],
    base_cfg: dict[str, Any],
    body: str,
) -> np.ndarray:
    xs = []
    for grp, key, lo, hi in space:
        if grp == "v2":
            v = v2_ov.get(key, float(base_cfg[f"v2_{body}"].get(key, 0.5 * (lo + hi))))
        else:
            v = float(base_cfg[f"profile_{body}"].get(key, 0.5 * (lo + hi)))
        xs.append(float(np.clip(v, lo, hi)))
    return np.array(xs, dtype=np.float64)


def to_unit(x: np.ndarray, space: list[tuple[str, str, float, float]]) -> np.ndarray:
    lo = np.array([s[2] for s in space], dtype=np.float64)
    hi = np.array([s[3] for s in space], dtype=np.float64)
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)


def from_unit(u: np.ndarray, space: list[tuple[str, str, float, float]]) -> np.ndarray:
    lo = np.array([s[2] for s in space], dtype=np.float64)
    hi = np.array([s[3] for s in space], dtype=np.float64)
    return lo + np.clip(u, 0.0, 1.0) * (hi - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, choices=["male", "female"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p1"))
    ap.add_argument("--base-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter5_turbo.json")
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--ref-dir", type=Path, default=REPO / "exp_phys/runs/dev48_B_ref_chcv0008/dev48")
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--evals", type=int, default=72)
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads(args.base_config.read_text())
    panel_all = json.loads(args.panel.read_text())["dev48"]
    items = [it for it in panel_all if it["body"] == args.body]
    item_ids = [it["id"] for it in items]
    ref_texts = [it["text"] for it in items]
    space = build_space(base_cfg, args.body)

    wer_cap = 0.062 if args.body == "male" else 0.056
    uv2_floor = 3.05 if args.body == "male" else 2.90
    sfm_target = 0.085 if args.body == "male" else 0.105

    daemon = ChimeraDaemon(args.bin, jobs=args.jobs)
    plan_segs = daemon.get_cached_plan_info(items)
    fast_sc = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="cuda", batch_size=32)
    perc = PerceptualScorer(
        items=items,
        ref_dir=args.ref_dir,
        device=args.device,
        need_whisper=False,
        hf48_weight=0.15,
        abs_weight=0.25,
        codec48_weight=0.35,
        phone_weight=0.30,
        ctc_weight=0.20,
        plan_segments=plan_segs,
    )
    disc_v4 = GANDiscScorer(args.gan_ckpt, device=args.device, shared_wavlm=perc.wavlm)

    seeds_ov = [
        {"v6Perturb": 0.0, "v6SliceAsym": 0.0, "v6OqCap": 0.80, "v6AspDiss": 1.0},  # v6_no_perturb
        {"v6Perturb": 0.0, "v6SliceAsym": 0.0, "v6OqCap": 0.88, "v6AspDiss": 0.0},  # v6_clean_only
        {"v6Perturb": 0.5, "v6SliceAsym": 0.3, "v6OqCap": 0.86, "v6AspDiss": 1.0},  # hybrid_low_wer
        {"v6Perturb": 1.0, "v6SliceAsym": 0.6, "v6OqCap": 0.86, "v6AspDiss": 1.0},  # v6_oqcap_086
        {"v6Perturb": 0.35, "v6SliceAsym": 0.5, "v6OqCap": 0.83, "v6AspDiss": 1.0},
        {"v6Perturb": 0.20, "v6SliceAsym": 0.25, "v6OqCap": 0.80, "v6AspDiss": 1.15},
    ]
    init_u = [to_unit(cfg_to_vec(ov, space, base_cfg, args.body), space) for ov in seeds_ov]

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    hist_f = args.out_dir / "history.jsonl"

    def evaluate(u: np.ndarray, idx: int, tag: str) -> dict[str, Any]:
        nonlocal best
        x = from_unit(u, space)
        cfg = vec_to_cfg(x, space, base_cfg, args.body)
        with tempfile.TemporaryDirectory(prefix=f"gv6_{args.body}_", dir="/dev/shm") as td:
            wd = Path(td)
            rt = daemon.render_batch(
                items,
                wd,
                disable_cavity=True,
                profile_male=cfg["profile_male"],
                profile_female=cfg["profile_female"],
                v2_male=cfg["v2_male"],
                v2_female=cfg["v2_female"],
            )
            paths = [wd / f"{iid}.wav" for iid in item_ids]
            uv2_map = fast_sc.score_utmos_dir(wd, items)
            uv2 = float(np.mean([uv2_map[iid] for iid in item_ids]))
            p_rows = perc.score_items_paths(paths, item_ids, ref_texts, with_whisper=False)
            g_rows = disc_v4.score_paths(paths, full_coverage=True)
            errs = 0
            words = 0
            sfms = []
            for it in items:
                wp = wd / f"{it['id']}.wav"
                wr = fast_sc.score_whisper(wp, it["text"])
                errs += int(wr["errs"])
                words += int(wr["n_words"])
                sfms.append(float(acoustic_stats(wp)["sfm_0k5_4k"]))
        wer = errs / max(1, words)
        sfm = float(np.mean(sfms))
        loss_perc = float(np.mean([r["loss_perc"] for r in p_rows]))
        loss_abs = float(np.mean([r["loss_abs"] for r in p_rows]))
        loss_c48 = float(np.mean([r["loss_codec48"] for r in p_rows]))
        hf_mrd48 = float(np.mean([r["hf_mrd48"] for r in p_rows]))
        loss_phone = float(np.mean([r["loss_phone"] for r in p_rows]))
        loss_ctc = float(np.mean([r["loss_ctc"] for r in p_rows]))
        z_gan = float(np.mean([r["z_gan"] for r in g_rows]))
        z_ssl = float(np.mean([r["z_ssl"] for r in g_rows]))

        # Composite objective (lower is better): multi-judge + strict WER cap + UV2 floor + gentle SFM target
        wer_pen = 18.0 * max(0.0, wer - wer_cap) + 60.0 * max(0.0, wer - (wer_cap + 0.015))
        uv2_pen = 0.80 * max(0.0, uv2_floor - uv2)
        sfm_pen = 1.50 * max(0.0, sfm_target - sfm) if args.body == "female" else 0.0
        obj = (
            loss_perc
            - 0.25 * z_gan
            - 0.15 * uv2
            + 0.20 * loss_ctc
            + 0.15 * hf_mrd48
            + wer_pen
            + uv2_pen
            + sfm_pen
        )
        rec = {
            "idx": idx,
            "tag": tag,
            "body": args.body,
            "obj": round(obj, 5),
            "uv2": round(uv2, 4),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
            "sfm": round(sfm, 4),
            "loss_perc": round(loss_perc, 4),
            "loss_abs": round(loss_abs, 4),
            "loss_codec48": round(loss_c48, 4),
            "hf_mrd48": round(hf_mrd48, 4),
            "loss_phone": round(loss_phone, 4),
            "loss_ctc": round(loss_ctc, 4),
            "z_gan": round(z_gan, 4),
            "z_ssl": round(z_ssl, 4),
            "render_s": round(rt, 2),
            "params": {key: round(float(v), 5) for v, (_, key, _, _) in zip(x, space)},
            "u": [round(float(v), 5) for v in u],
            f"profile_{args.body}": cfg[f"profile_{args.body}"],
            f"v2_{args.body}": cfg[f"v2_{args.body}"],
        }
        history.append(rec)
        with hist_f.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        is_best = best is None or obj < best["obj"]
        if is_best:
            best = rec
            (args.out_dir / "best.json").write_text(json.dumps(rec, indent=2) + "\n")
        (args.out_dir / "progress.json").write_text(
            json.dumps({
                "body": args.body,
                "evals": idx + 1,
                "target": args.evals,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "best_obj": best["obj"],
                "best_tag": best["tag"],
                "best_uv2": best["uv2"],
                "best_wer": best["wer"],
                "best_sfm": best["sfm"],
                "best_z_gan": best["z_gan"],
                "best_hf_mrd48": best["hf_mrd48"],
            }, indent=2) + "\n"
        )
        print(
            f"[{args.body} {idx+1:02d}/{args.evals} {tag:10s}] obj={obj:.4f}{'*' if is_best else ' '} "
            f"UV2={uv2:.3f} WER={100*wer:.2f}%({errs}/{words}) sfm={sfm:.4f} "
            f"z_gan={z_gan:+.3f} hf={hf_mrd48:.2f} ctc={loss_ctc:.3f} perc={loss_perc:.3f} ({rt:.1f}s)",
            flush=True,
        )
        return rec

    try:
        idx = 0
        for u in init_u:
            if idx >= args.evals:
                break
            evaluate(u, idx, "seed")
            idx += 1
        # Phase A: bounded local exploration around seed elites
        n_rand = min(14, max(0, args.evals - idx))
        for _ in range(n_rand):
            base_u = init_u[int(rng.integers(0, len(init_u)))]
            u = np.clip(base_u + rng.normal(0.0, 0.22, size=len(space)), 0.0, 1.0)
            evaluate(u, idx, "explore")
            idx += 1
        # Phase B: evolutionary elite crossover + shrinking mutation
        rnd = 1
        while idx < args.evals:
            elites = sorted(history, key=lambda r: r["obj"])[:6]
            sigma = max(0.05, 0.16 * (0.78 ** (rnd - 1)))
            for _ in range(min(8, args.evals - idx)):
                p1 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                p2 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                mask = rng.random(len(space)) < 0.5
                child = np.where(mask, p1, p2) + rng.normal(0.0, sigma, size=len(space))
                evaluate(np.clip(child, 0.0, 1.0), idx, f"evo_r{rnd}")
                idx += 1
            rnd += 1
    finally:
        daemon.close()

    assert best is not None
    print(f"DONE {args.body}: best_obj={best['obj']:.4f} UV2={best['uv2']:.3f} WER={100*best['wer']:.2f}% sfm={best['sfm']:.4f} z_gan={best['z_gan']:+.3f} hf={best['hf_mrd48']:.2f} params={best['params']}", flush=True)


if __name__ == "__main__":
    main()
