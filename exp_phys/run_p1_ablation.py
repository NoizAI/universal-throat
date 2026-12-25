#!/usr/bin/env python3
"""P1 causal ablations for pure-physics Rust upgrades (`chimera_v4`).

Tests strictly opt-in P1 knobs (`viscHiScale/viscHiHz`, `closureRebound`, `jetVortex`)
on top of a frozen base configuration (`srcDriftFix=1.0`, `disable_cavity=True`) on `dev16`.
Reports `all / male / female` PerceptualScorer + full-coverage `disc_v3` z-scores + WER + render_s.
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
from gan_discriminator import GANDiscScorer
from perceptual_scorer import PerceptualScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v4"))
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v3.pt"))
    ap.add_argument("--base-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter2_v2gan.json")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/p1_ablation"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=18)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008/dev16"
    base_cfg = json.loads(args.base_config.read_text())

    pm_base = dict(base_cfg.get("profile_male", {}))
    pf_base = dict(base_cfg.get("profile_female", {}))
    v2m_base = {**dict(base_cfg.get("v2_male", {})), "srcDriftFix": 1.0}
    v2f_base = {**dict(base_cfg.get("v2_female", {})), "srcDriftFix": 1.0}

    arms: list[tuple[str, dict[str, float]]] = [
        ("base_v4bin", {}),
        ("p1_visc_08", {"viscHiScale": 0.8, "viscHiHz": 2400.0}),
        ("p1_visc_16", {"viscHiScale": 1.6, "viscHiHz": 2000.0}),
        ("p1_rebound_05", {"closureRebound": 0.5}),
        ("p1_rebound_10", {"closureRebound": 1.0}),
        ("p1_vortex_05", {"jetVortex": 0.5}),
        ("p1_vortex_10", {"jetVortex": 1.0}),
        ("p1_combo_mild", {"viscHiScale": 0.8, "viscHiHz": 2400.0, "closureRebound": 0.5, "jetVortex": 0.5}),
        ("p1_combo_strong", {"viscHiScale": 1.4, "viscHiHz": 2000.0, "closureRebound": 0.85, "jetVortex": 0.85}),
    ]

    scorer = PerceptualScorer(items=panel, ref_dir=ref_dir, device=args.device, need_whisper=True)
    gan = GANDiscScorer(args.gan_ckpt, device=args.device, shared_wavlm=scorer.wavlm)
    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    results: list[dict[str, Any]] = []

    print(
        f"{'ARM':18s} | {'LOSS':>6s} {'Z_GAN':>6s} {'Z_MPD':>6s} {'Z_MRD':>6s} {'Z_SSL':>6s} {'WER':>6s} {'P2V':>5s} | "
        f"{'M_Z':>6s} {'F_Z':>6s} {'F_MPD':>6s} | {'r_s':>5s}"
    )
    print("-" * 116)
    try:
        daemon.ensure_plans(panel)
        for name, extra in arms:
            arm_dir = args.out_dir / name
            arm_dir.mkdir(parents=True, exist_ok=True)
            jobs = []
            for it in panel:
                prof = pm_base if it["body"] == "male" else pf_base
                v2 = {**(v2m_base if it["body"] == "male" else v2f_base), **extra}
                j: dict[str, Any] = {"plan_id": it["id"], "stem": it["id"], "v2": v2}
                if prof:
                    j["profile"] = prof
                jobs.append(j)
            t0 = time.monotonic()
            daemon._call({"cmd": "render", "out_dir": str(arm_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
            dt_r = time.monotonic() - t0

            paths = [arm_dir / f"{it['id']}.wav" for it in panel]
            for p in paths:
                x, _ = sf.read(str(p), dtype="float32")
                assert x.size > 0 and np.all(np.isfinite(x)), f"Bad wav {p}"
            p_recs, wavs_24 = scorer.score_items_paths(
                paths, [it["id"] for it in panel], [it["text"] for it in panel], with_whisper=True, return_wavs_24k=True
            )
            g_recs = gan.score_wavs_24k(wavs_24, batch_size=64, full_coverage=True)

            def grp(flt: Any) -> dict[str, float]:
                idxs = [i for i in range(len(panel)) if flt(i)]
                errs = sum(p_recs[i]["whisper"]["errs"] for i in idxs)
                words = sum(p_recs[i]["whisper"]["n_words"] for i in idxs)
                return {
                    "loss_perc": round(float(np.mean([p_recs[i]["loss_perc"] for i in idxs])), 5),
                    "wavlm_lo": round(float(np.mean([p_recs[i]["wavlm_lo"] for i in idxs])), 5),
                    "wavlm_mid": round(float(np.mean([p_recs[i]["wavlm_mid"] for i in idxs])), 5),
                    "mr_stft": round(float(np.mean([p_recs[i]["mr_stft"] for i in idxs])), 5),
                    "mel_l1": round(float(np.mean([p_recs[i]["mel_l1"] for i in idxs])), 5),
                    "ltas_l1": round(float(np.mean([p_recs[i]["ltas_l1"] for i in idxs])), 2),
                    "p2v_pred": round(float(np.mean([p_recs[i]["p2v_pred"] for i in idxs])), 2),
                    "z_gan": round(float(np.mean([g_recs[i]["z_gan"] for i in idxs])), 4),
                    "z_mpd": round(float(np.mean([g_recs[i]["z_mpd"] for i in idxs])), 4),
                    "z_mrd": round(float(np.mean([g_recs[i]["z_mrd"] for i in idxs])), 4),
                    "z_ssl": round(float(np.mean([g_recs[i].get("z_ssl", 0.0) for i in idxs])), 4),
                    "mpd_logit": round(float(np.mean([g_recs[i]["mpd_logit"] for i in idxs])), 4),
                    "mrd_logit": round(float(np.mean([g_recs[i]["mrd_logit"] for i in idxs])), 4),
                    "ssl_logit": round(float(np.mean([g_recs[i].get("ssl_logit", 0.0) for i in idxs])), 4),
                    "wer": round(errs / max(1, words), 5),
                }

            rec = {
                "arm": name,
                "extra_v2": extra,
                "render_s": round(dt_r, 2),
                "all": grp(lambda i: True),
                "male": grp(lambda i: panel[i]["body"] == "male"),
                "female": grp(lambda i: panel[i]["body"] == "female"),
            }
            results.append(rec)
            a, m, f = rec["all"], rec["male"], rec["female"]
            print(
                f"{name:18s} | {a['loss_perc']:6.4f} {a['z_gan']:+6.3f} {a['z_mpd']:+6.3f} {a['z_mrd']:+6.3f} {a['z_ssl']:+6.3f} "
                f"{a['wer']*100:5.2f}% {a['p2v_pred']:5.1f} | {m['z_gan']:+6.3f} {f['z_gan']:+6.3f} {f['z_mpd']:+6.3f} | {dt_r:5.2f}",
                flush=True,
            )
    finally:
        daemon.close()
        scorer.close()

    out_path = args.out_dir / "results.json"
    out_path.write_text(
        json.dumps(
            {
                "bin": str(args.bin),
                "base_config": str(args.base_config),
                "gan_ckpt": str(args.gan_ckpt),
                "full_coverage": True,
                "arms": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[P1] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
