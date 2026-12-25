#!/usr/bin/env python3
"""2x2x2 dev48 ablation for Phase 3 planner switches: (v6ShortChcf, v6PhraseQ, v6EventPlan)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import itertools
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, acoustic_stats
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer, _extract_ssl_feat_from_24k, _load_frozen_wavlm7
from perceptual_scorer import PerceptualScorer
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, load_48k_norm


@torch.no_grad()
def score_v5(model: DiscV5, wavlm7: torch.nn.Module, cal: dict[str, dict[str, float]], paths: list[Path], dev: torch.device) -> list[dict[str, float]]:
    rng = random.Random(77)
    rows: list[dict[str, float]] = []
    for s in range(0, len(paths), 24):
        batch = [_crop48(load_48k_norm(p), False, rng) for p in paths[s : s + 24]]
        w48 = torch.from_numpy(np.stack(batch)).to(dev)
        w24 = _downsample_48_to_24(w48)
        ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
        mpd, m24, m48, ssl = model.forward_heads(w48, w24, ssl_f)
        hs = {
            "mpd": mpd.cpu().numpy(),
            "mrd24": m24.cpu().numpy(),
            "mrd48": m48.cpu().numpy(),
            "ssl": ssl.cpu().numpy(),
        }
        for i in range(len(batch)):
            zs = [(hs[k][i] - cal[k]["mean"]) / cal[k]["std"] for k in ("mpd", "mrd24", "mrd48", "ssl")]
            rows.append({
                "z_v5": float(np.mean(zs)),
                "mpd": float(hs["mpd"][i]),
                "mrd24": float(hs["mrd24"][i]),
                "mrd48": float(hs["mrd48"][i]),
                "ssl": float(hs["ssl"][i]),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--base-config", type=Path, default=REPO / "exp_phys/configs/route_a_v6_p2.json")
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--ref-dir", type=Path, default=REPO / "exp_phys/runs/dev48_B_ref_chcv0008/dev48")
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--disc-v4", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--out-json", type=Path, default=REPO / "exp_phys/runs/phase3_ablation_dev48/report.json")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    base_cfg = json.loads(args.base_config.read_text())
    items = json.loads(args.panel.read_text())["dev48"]
    item_ids = [it["id"] for it in items]
    ref_texts = [it["text"] for it in items]
    mi = [i for i, it in enumerate(items) if it["body"] == "male"]
    fi = [i for i, it in enumerate(items) if it["body"] == "female"]

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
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
    disc_v4 = GANDiscScorer(args.disc_v4, device=args.device, shared_wavlm=perc.wavlm)
    ckpt5 = torch.load(str(args.disc_v5), map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)

    results = []
    try:
        for sc, pq, ep in itertools.product((0, 1), repeat=3):
            tag = f"S{sc}_Q{pq}_E{ep}"
            cfg = copy.deepcopy(base_cfg)
            for k in ("v2_male", "v2_female"):
                cfg[k]["v6ShortChcf"] = float(sc)
                cfg[k]["v6PhraseQ"] = float(pq)
                cfg[k]["v6EventPlan"] = float(ep)
            with tempfile.TemporaryDirectory(prefix=f"p3_{tag}_", dir="/dev/shm") as td:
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
                uv2s = [uv2_map[iid] for iid in item_ids]
                p_rows = perc.score_items_paths(paths, item_ids, ref_texts, with_whisper=False)
                g4 = disc_v4.score_paths(paths, full_coverage=True)
                g5 = score_v5(disc_v5, wavlm7, cal5, paths, dev)
                errs = words = 0
                sfms = []
                for it in items:
                    wp = wd / f"{it['id']}.wav"
                    wr = fast_sc.score_whisper(wp, it["text"])
                    errs += int(wr["errs"])
                    words += int(wr["n_words"])
                    sfms.append(float(acoustic_stats(wp)["sfm_0k5_4k"]))
            rec = {
                "tag": tag,
                "v6ShortChcf": float(sc),
                "v6PhraseQ": float(pq),
                "v6EventPlan": float(ep),
                "uv2": round(float(np.mean(uv2s)), 4),
                "uv2_m": round(float(np.mean([uv2s[i] for i in mi])), 4),
                "uv2_f": round(float(np.mean([uv2s[i] for i in fi])), 4),
                "wer": round(errs / max(1, words), 5),
                "wer_errs": errs,
                "wer_words": words,
                "sfm": round(float(np.mean(sfms)), 4),
                "z_v5": round(float(np.mean([r["z_v5"] for r in g5])), 4),
                "z_v5_m": round(float(np.mean([g5[i]["z_v5"] for i in mi])), 4),
                "z_v5_f": round(float(np.mean([g5[i]["z_v5"] for i in fi])), 4),
                "v5_mpd": round(float(np.mean([r["mpd"] for r in g5])), 4),
                "v5_mrd24": round(float(np.mean([r["mrd24"] for r in g5])), 4),
                "v5_mrd48": round(float(np.mean([r["mrd48"] for r in g5])), 4),
                "v5_ssl": round(float(np.mean([r["ssl"] for r in g5])), 4),
                "z_v4_unseen": round(float(np.mean([r["z_gan"] for r in g4])), 4),
                "loss_perc": round(float(np.mean([r["loss_perc"] for r in p_rows])), 4),
                "loss_abs": round(float(np.mean([r["loss_abs"] for r in p_rows])), 4),
                "hf_mrd48": round(float(np.mean([r["hf_mrd48"] for r in p_rows])), 4),
                "loss_phone": round(float(np.mean([r["loss_phone"] for r in p_rows])), 4),
                "loss_ctc": round(float(np.mean([r["loss_ctc"] for r in p_rows])), 4),
                "render_s": round(rt, 2),
            }
            results.append(rec)
            print(
                f"[{tag}] UV2={rec['uv2']:.4f}(M={rec['uv2_m']:.3f},F={rec['uv2_f']:.3f}) "
                f"WER={rec['wer']*100:.2f}%({errs}/{words}) z5={rec['z_v5']:+.3f}(M={rec['z_v5_m']:+.3f},F={rec['z_v5_f']:+.3f}) "
                f"z4={rec['z_v4_unseen']:+.3f} lp={rec['loss_perc']:.3f} abs={rec['loss_abs']:.3f} "
                f"hf={rec['hf_mrd48']:.3f} ph={rec['loss_phone']:.3f} ctc={rec['loss_ctc']:.3f} ({rt:.1f}s)",
                flush=True,
            )
    finally:
        daemon.close()

    args.out_json.write_text(json.dumps({"results": results, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n")
    print(f"Saved {args.out_json} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
