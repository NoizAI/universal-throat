#!/usr/bin/env python3
"""Score specified arms on dev16 & held16 with PerceptualScorer + real-human GAN disc_v2.pt."""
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import REPO
from gan_discriminator import GANDiscScorer
from perceptual_scorer import PerceptualScorer


def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    keys_p = ("loss_perc", "wavlm_lo", "wavlm_mid", "mr_stft", "mel_l1", "ltas_l1", "p2v_pred")
    keys_g = ("gan_avg", "gan_logit", "mpd_logit", "mrd_logit", "gan_prob")
    out: dict[str, Any] = {"n": len(recs)}
    for k in keys_p:
        out[k] = round(float(np.mean([r[k] for r in recs])), 5 if k != "ltas_l1" and k != "p2v_pred" else 2)
    for k in keys_g:
        out[k] = round(float(np.mean([r[k] for r in recs])), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B0_pure_fdtd,RouteA_Iter1,RouteA_Iter2_perc,B_ref_chcv0008")
    ap.add_argument("--splits", default="dev16,held16")
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v2.pt"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    panel_all = json.loads((REPO / "exp_phys/panel.json").read_text())
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    gan_scorer = GANDiscScorer(args.gan_ckpt, device=args.device)
    print(f"[SCORE] Loaded GAN disc: {args.gan_ckpt}", flush=True)

    # Cache one PerceptualScorer per split (ref_dir differs per split!)
    perc_scorers: dict[str, PerceptualScorer] = {}
    for sp in splits:
        ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008" / sp
        perc_scorers[sp] = PerceptualScorer(items=panel_all[sp], ref_dir=ref_dir, device=args.device, need_whisper=False)

    for arm in arms:
        t0 = time.monotonic()
        arm_out: dict[str, Any] = {
            "arm": arm,
            "gan_ckpt": str(args.gan_ckpt),
            "splits": {},
        }
        for sp in splits:
            items = panel_all[sp]
            wd = REPO / "exp_phys/runs" / arm / sp
            if not wd.exists():
                raise FileNotFoundError(f"Missing WAV dir: {wd}")
            wav_paths = [wd / f"{it['id']}.wav" for it in items]
            ids = [it["id"] for it in items]
            texts = [it["text"] for it in items]
            p_recs = perc_scorers[sp].score_items_paths(wav_paths, ids, texts, with_whisper=False)
            g_recs = gan_scorer.score_paths(wav_paths)

            merged: list[dict[str, Any]] = []
            for it, pr, gr in zip(items, p_recs, g_recs):
                merged.append({
                    "id": it["id"],
                    "body": it["body"],
                    "loss_perc": round(float(pr["loss_perc"]), 5),
                    "wavlm_lo": round(float(pr["wavlm_lo"]), 5),
                    "wavlm_mid": round(float(pr["wavlm_mid"]), 5),
                    "mr_stft": round(float(pr["mr_stft"]), 5),
                    "mel_l1": round(float(pr["mel_l1"]), 5),
                    "ltas_l1": round(float(pr["ltas_l1"]), 2),
                    "p2v_pred": round(float(pr["p2v_pred"]), 2),
                    "gan_avg": round(float(gr["gan_avg"]), 4),
                    "gan_logit": round(float(gr["gan_logit"]), 4),
                    "mpd_logit": round(float(gr["mpd_logit"]), 4),
                    "mrd_logit": round(float(gr["mrd_logit"]), 4),
                    "gan_prob": round(float(gr["gan_prob"]), 4),
                })

            summary = {
                "all": _summarize(merged),
                "male": _summarize([r for r in merged if r["body"] == "male"]),
                "female": _summarize([r for r in merged if r["body"] == "female"]),
            }
            arm_out["splits"][sp] = {"summary": summary, "items": merged}
            a, m, f = summary["all"], summary["male"], summary["female"]
            print(
                f"[{arm:18s} {sp:6s}] loss={a['loss_perc']:.4f} wL={a['wavlm_lo']:.4f} wM={a['wavlm_mid']:.4f} "
                f"ltas={a['ltas_l1']:.2f}dB p2v={a['p2v_pred']:.2f} | "
                f"GAN={a['gan_avg']:+.3f}(mpd={a['mpd_logit']:+.3f}/mrd={a['mrd_logit']:+.3f}) | "
                f"M(loss={m['loss_perc']:.4f} gan={m['gan_avg']:+.3f} mpd={m['mpd_logit']:+.3f}) "
                f"F(loss={f['loss_perc']:.4f} gan={f['gan_avg']:+.3f} mpd={f['mpd_logit']:+.3f})",
                flush=True,
            )
        out_path = REPO / "exp_phys/runs" / arm / "perceptual_gan.json"
        out_path.write_text(json.dumps(arm_out, indent=2) + "\n")
        print(f"  -> saved {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
