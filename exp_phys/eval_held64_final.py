#!/usr/bin/env python3
"""Formal unlock & complete 6-arm evaluation on held64 (32M + 32F, panel_v2.json)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, Scorer, acoustic_stats, summarize_items
from gan_discriminator import GANDiscScorer
from p2_motor_model import (
    compute_am_flutter,
    extract_plan_features_daemon,
    load_p2_motor,
    predict_motor_tracks,
    render_with_motor_daemon,
)
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, _extract_ssl_feat_from_24k, _load_frozen_wavlm7, load_48k_norm


def score_v5_per_head(disc_v5: DiscV5, wavlm7: Any, cal5: dict[str, dict[str, float]], paths: list[Path], dev: torch.device) -> list[dict[str, float]]:
    rng = random.Random(77)
    out: list[dict[str, float]] = []
    bs = 16
    for s in range(0, len(paths), bs):
        chunk = paths[s : s + bs]
        w48_np = np.stack([_crop48(load_48k_norm(p), False, rng) for p in chunk])
        with torch.no_grad():
            w48 = torch.from_numpy(w48_np).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, m24, m48, ssl = disc_v5.forward_heads(w48, w24, ssl_f)
            hs = {
                "mpd": mpd.cpu().numpy(),
                "mrd24": m24.cpu().numpy(),
                "mrd48": m48.cpu().numpy(),
                "ssl": ssl.cpu().numpy(),
            }
        for i in range(len(chunk)):
            hz = {k: (float(hs[k][i]) - cal5[k]["mean"]) / cal5[k]["std"] for k in ("mpd", "mrd24", "mrd48", "ssl")}
            hz["z5"] = float(np.mean(list(hz.values())))
            out.append(hz)
    return out


def main() -> None:
    t0 = time.monotonic()
    out_root = Path("/workspace/ut-phys/runs/held64_final")
    out_root.mkdir(parents=True, exist_ok=True)
    items = json.loads((REPO / "exp_phys/panel_v2.json").read_text())["held64"]
    assert len(items) == 64

    bin_p3 = Path("/workspace/ut-phys/target/release/chimera_v6_p3")
    bin_v5 = Path("/workspace/ut-phys/target/release/chimera_v5")
    cfg_i4 = json.loads((REPO / "exp_phys/configs/route_a_iter4_v5.json").read_text())
    cfg_p3 = json.loads((REPO / "exp_phys/configs/route_a_v6_p3.json").read_text())
    ckpt_p2v1 = Path("/workspace/ut-phys/runs/p2_motor/best_p2_motor.pt")
    ckpt_p2v3 = Path("/workspace/ut-phys/runs/p2_motor_v3/best_p2_motor_v3.pt")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1) Render all 6 arms
    arm_specs: list[dict[str, Any]] = [
        {"name": "B0_pure_fdtd", "bin": bin_p3, "disable_cavity": True, "cfg": {}, "motor": None},
        {"name": "RouteA_Iter4_v5", "bin": bin_v5, "disable_cavity": True, "cfg": cfg_i4, "motor": None},
        {"name": "RouteA_v6_p3", "bin": bin_p3, "disable_cavity": True, "cfg": cfg_p3, "motor": None},
        {"name": "RouteA_v6_p4_P2", "bin": bin_p3, "disable_cavity": True, "cfg": cfg_p3, "motor": ("v1", ckpt_p2v1)},
        {"name": "RouteA_v6_p4_P2v3", "bin": bin_p3, "disable_cavity": True, "cfg": cfg_p3, "motor": ("v3", ckpt_p2v3)},
        {"name": "B_ref_chcv0008", "bin": bin_p3, "disable_cavity": False, "cfg": {}, "motor": None},
    ]

    for spec in arm_specs:
        name = spec["name"]
        wav_dir = out_root / name / "held64"
        if wav_dir.exists() and len(list(wav_dir.glob("*.wav"))) == 64:
            print("[SKIP RENDER] %s already has 64 wavs" % name, flush=True)
            continue
        daemon = ChimeraDaemon(bin_path=spec["bin"], jobs=16)
        try:
            if spec["motor"] is None:
                c = spec["cfg"]
                dt = daemon.render_batch(
                    items,
                    wav_dir,
                    disable_cavity=spec["disable_cavity"],
                    profile_male=c.get("profile_male"),
                    profile_female=c.get("profile_female"),
                    v2_male=c.get("v2_male"),
                    v2_female=c.get("v2_female"),
                    two_mass_male=c.get("two_mass_male"),
                    two_mass_female=c.get("two_mass_female"),
                )
            else:
                kind, ckpt_path = spec["motor"]
                pf = extract_plan_features_daemon(daemon, items, spec["cfg"])
                net = load_p2_motor(ckpt_path, device=dev)
                if kind == "v1":
                    trs = predict_motor_tracks(net, pf, device=dev, alpha=1.0, channel_mask=[1.0] * 6 + [0.0] * 6)
                else:
                    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                    trs = predict_motor_tracks(net, pf, device=dev, alpha=1.0, alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]))
                dt = render_with_motor_daemon(daemon, items, trs, wav_dir, spec["cfg"])
            print("[RENDER] %-20s dt=%.2fs -> %s" % (name, dt, wav_dir), flush=True)
        finally:
            daemon.close()

    # 2) Score UTMOSv2 + Whisper WER + acoustics + disc_v5 (per-head) + frozen unseen disc_v4 + am_flutter
    scorer = Scorer(device="cuda", whisper_device="cuda", batch_size=16, num_workers=4)
    ckpt5 = torch.load("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt", map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)
    d4 = GANDiscScorer(Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"), device="cuda:0")

    summary_all: dict[str, Any] = {}
    bm = [i for i, it in enumerate(items) if it["body"] == "male"]
    bf = [i for i, it in enumerate(items) if it["body"] == "female"]

    for spec in arm_specs:
        name = spec["name"]
        wav_dir = out_root / name / "held64"
        paths = [wav_dir / (it["id"] + ".wav") for it in items]
        ut = scorer.score_utmos_dir(wav_dir, items)
        per = []
        for it, wp in zip(items, paths):
            wh = scorer.score_whisper(wp, it["text"])
            per.append({
                "id": it["id"], "body": it["body"], "cat": it["cat"],
                "utmosv2": round(float(ut[it["id"]]), 4),
                "acoustics": acoustic_stats(wp),
                "whisper": wh,
            })
        met = summarize_items(per)
        v5_rows = score_v5_per_head(disc_v5, wavlm7, cal5, paths, dev)
        z4_rows = [r["z_gan"] for r in d4.score_paths(paths, full_coverage=True)]
        with ThreadPoolExecutor(max_workers=16) as ex:
            fl_rows = list(ex.map(compute_am_flutter, paths))

        arm_row: dict[str, Any] = {"disable_cavity": spec["disable_cavity"]}
        for g, idxs in [("all", list(range(len(items)))), ("male", bm), ("female", bf)]:
            arm_row[g] = {
                "n": len(idxs),
                "utmosv2": met[g]["utmosv2"],
                "wer": met[g]["wer_corpus"],
                "wer_errs": met[g]["wer_errs"],
                "wer_words": met[g]["wer_words"],
                "sfm": met[g]["sfm_0k5_4k"],
                "tilt_db": met[g]["tilt_db"],
                "band_db": met[g]["band_db"],
                "z5": round(float(np.mean([v5_rows[i]["z5"] for i in idxs])), 4),
                "z5_mpd": round(float(np.mean([v5_rows[i]["mpd"] for i in idxs])), 4),
                "z5_mrd24": round(float(np.mean([v5_rows[i]["mrd24"] for i in idxs])), 4),
                "z5_mrd48": round(float(np.mean([v5_rows[i]["mrd48"] for i in idxs])), 4),
                "z5_ssl": round(float(np.mean([v5_rows[i]["ssl"] for i in idxs])), 4),
                "z4_unseen": round(float(np.mean([z4_rows[i] for i in idxs])), 4),
                "am_flutter": round(float(np.mean([fl_rows[i] for i in idxs])), 5),
            }
        summary_all[name] = arm_row
        (out_root / name / "metrics.json").write_text(json.dumps({
            "run_id": "held64_" + name,
            "disable_cavity": spec["disable_cavity"],
            "splits": {"held64": {"summary": met, "items": per}},
        }, indent=2) + "\n")
        a, m, f = arm_row["all"], arm_row["male"], arm_row["female"]
        print(
            "[HELD64 %-18s] UV2=%.4f(M=%.3f,F=%.3f) WER=%.2f%%(%d/%d | M=%.2f%%,F=%.2f%%) z5=%+.4f(mpd=%+.2f,m24=%+.2f,m48=%+.2f,ssl=%+.2f) z4=%+.4f flut=%.5f" % (
                name, a["utmosv2"], m["utmosv2"], f["utmosv2"],
                100 * a["wer"], a["wer_errs"], a["wer_words"], 100 * m["wer"], 100 * f["wer"],
                a["z5"], a["z5_mpd"], a["z5_mrd24"], a["z5_mrd48"], a["z5_ssl"], a["z4_unseen"], a["am_flutter"],
            ),
            flush=True,
        )

    out_json = out_root / "summary.json"
    out_json.write_text(json.dumps({"arms": summary_all, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n")
    print("DONE held64_final in %.1fs -> %s" % (time.monotonic() - t0, out_json), flush=True)


if __name__ == "__main__":
    main()
