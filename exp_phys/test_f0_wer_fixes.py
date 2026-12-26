#!/usr/bin/env python3
"""Controlled dev48 A/B sweep for natural speaking F0, rate, consonant bursts, and am_flutter ablation.

Strictly dev48 ONLY (never held64), 100% pure FDTD (disable_cavity=True), disc_v4.pt frozen audit.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import copy
import json
import random
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, Scorer
from gan_discriminator import GANDiscScorer
from p2_motor_model import compute_am_flutter
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, _extract_ssl_feat_from_24k, _load_frozen_wavlm7, load_48k_norm


def score_v5_per_head(disc_v5: DiscV5, wavlm7: Any, cal5: dict[str, dict[str, float]], paths: list[Path], dev: torch.device) -> list[dict[str, float]]:
    rng = random.Random(77)
    out: list[dict[str, float]] = []
    for s in range(0, len(paths), 16):
        chunk = paths[s : s + 16]
        w48_np = np.stack([_crop48(load_48k_norm(p), False, rng) for p in chunk])
        with torch.no_grad():
            w48 = torch.from_numpy(w48_np).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, m24, m48, ssl = disc_v5.forward_heads(w48, w24, ssl_f)
            hs = {"mpd": mpd.cpu().numpy(), "mrd24": m24.cpu().numpy(), "mrd48": m48.cpu().numpy(), "ssl": ssl.cpu().numpy()}
        for i in range(len(chunk)):
            hz = {k: (float(hs[k][i]) - cal5[k]["mean"]) / cal5[k]["std"] for k in ("mpd", "mrd24", "mrd48", "ssl")}
            hz["z5"] = float(np.mean(list(hz.values())))
            out.append(hz)
    return out


def eval_one(
    tag: str,
    cfg: dict[str, Any],
    items: list[dict[str, Any]],
    f0_m: float | None,
    f0_f: float | None,
    rate: float | None,
    bin_path: Path,
    scorer: Scorer,
    disc_v5: DiscV5,
    wavlm7: Any,
    cal5: dict[str, dict[str, float]],
    d4: GANDiscScorer,
    dev: torch.device,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"fwfix_{tag}_", dir="/dev/shm") as td:
        wd = Path(td)
        daemon = ChimeraDaemon(bin_path=bin_path, jobs=16)
        try:
            plan_items = []
            for it in items:
                p: dict[str, Any] = {"id": it["id"], "text": it["text"], "body": it["body"], "english_speech": True}
                if it["body"] == "female" and f0_f is not None:
                    p["f0_hz"] = float(f0_f)
                elif it["body"] == "male" and f0_m is not None:
                    p["f0_hz"] = float(f0_m)
                if rate is not None:
                    p["rate"] = float(rate)
                plan_items.append(p)
            daemon._call({"cmd": "plan", "plans": plan_items})
            for it in items:
                daemon.planned.add(it["id"])
            dt = daemon.render_batch(
                items,
                wd,
                disable_cavity=True,
                profile_male=cfg.get("profile_male"),
                profile_female=cfg.get("profile_female"),
                v2_male=cfg.get("v2_male"),
                v2_female=cfg.get("v2_female"),
            )
        finally:
            daemon.close()

        paths = [wd / (it["id"] + ".wav") for it in items]
        ut_map = scorer.score_utmos_dir(wd, items)
        errs = []
        words = []
        for it, wp in zip(items, paths):
            wh = scorer.score_whisper(wp, it["text"])
            errs.append(int(wh["errs"]))
            words.append(int(wh["n_words"]))
        v5 = score_v5_per_head(disc_v5, wavlm7, cal5, paths, dev)
        z4 = [r["z_gan"] for r in d4.score_paths(paths, full_coverage=True)]
        with ThreadPoolExecutor(max_workers=16) as ex:
            fl = list(ex.map(compute_am_flutter, paths))

    def _agg(idxs: list[int]) -> dict[str, Any]:
        e = sum(errs[i] for i in idxs)
        w = sum(words[i] for i in idxs)
        return {
            "uv2": round(float(np.mean([ut_map[items[i]["id"]] for i in idxs])), 4),
            "wer": round(e / max(1, w), 5),
            "wer_errs": e,
            "wer_words": w,
            "z5": round(float(np.mean([v5[i]["z5"] for i in idxs])), 4),
            "z5_mpd": round(float(np.mean([v5[i]["mpd"] for i in idxs])), 4),
            "z5_mrd24": round(float(np.mean([v5[i]["mrd24"] for i in idxs])), 4),
            "z5_mrd48": round(float(np.mean([v5[i]["mrd48"] for i in idxs])), 4),
            "z5_ssl": round(float(np.mean([v5[i]["ssl"] for i in idxs])), 4),
            "z4_unseen": round(float(np.mean([z4[i] for i in idxs])), 4),
            "am_flutter": round(float(np.mean([fl[i] for i in idxs])), 5),
        }

    bm = [i for i, it in enumerate(items) if it["body"] == "male"]
    bf = [i for i, it in enumerate(items) if it["body"] == "female"]
    b_cs = [i for i, it in enumerate(items) if it["cat"] in ("stops_plosives", "sibilant_dense")]
    row = {
        "tag": tag,
        "f0_m": f0_m,
        "f0_f": f0_f,
        "rate": rate,
        "dt_s": round(dt, 2),
        "all": _agg(list(range(len(items)))),
        "male": _agg(bm),
        "female": _agg(bf),
        "stops_sib": _agg(b_cs) if b_cs else {},
    }
    a, m, f, cs = row["all"], row["male"], row["female"], row["stops_sib"]
    print(
        "[%-12s] ALL UV2=%.3f WER=%.2f%%(ss=%.1f%%) z5=%+.3f z4=%+.3f flut=%.4f | "
        "M UV2=%.3f WER=%.2f%% z5=%+.3f z4=%+.3f flut=%.4f | "
        "F UV2=%.3f WER=%.2f%% z5=%+.3f z4=%+.3f flut=%.4f" % (
            tag, a["uv2"], 100 * a["wer"], 100 * cs.get("wer", 0.0), a["z5"], a["z4_unseen"], a["am_flutter"],
            m["uv2"], 100 * m["wer"], m["z5"], m["z4_unseen"], m["am_flutter"],
            f["uv2"], 100 * f["wer"], f["z5"], f["z4_unseen"], f["am_flutter"],
        ),
        flush=True,
    )
    return row


def run_flutter_ablation(base_cfg: dict[str, Any], bin_path: Path) -> list[dict[str, Any]]:
    dev_items = json.loads((REPO / "exp_phys/panel_v2.json").read_text())["dev48"]
    sel_ids = {"d_m01_conv", "d_m04_nas", "d_m07_rhot", "d_m_03_sibi", "d_f01_conv", "d_f04_nas", "d_f07_rhot", "d_f_03_sibi"}
    items = [it for it in dev_items if it["id"] in sel_ids]

    def _mod(fn):
        c = copy.deepcopy(base_cfg)
        fn(c)
        return c

    cases = [
        ("v6p3_base", base_cfg),
        ("propWet=0", _mod(lambda c: [c["v2_male"].update(propWet=0.0), c["v2_female"].update(propWet=0.0)])),
        ("voicedNoise=0", _mod(lambda c: [c["profile_male"].update(voicedNoiseScale=0.0), c["profile_female"].update(voicedNoiseScale=0.0)])),
        ("sheen=0", _mod(lambda c: [c["profile_male"].update(sheenScale=0.0), c["profile_female"].update(sheenScale=0.0)])),
        ("v6AspDiss=0", _mod(lambda c: [c["v2_male"].update(v6AspDiss=0.0), c["v2_female"].update(v6AspDiss=0.0)])),
        ("subglottal=0", _mod(lambda c: [c["profile_male"].update(subglottalCouple=0.0), c["profile_female"].update(subglottalCouple=0.0)])),
        ("glottisV6=0", _mod(lambda c: [c["v2_male"].update(glottisV6=0.0), c["v2_female"].update(glottisV6=0.0)])),
        ("v6ShortChcf=0", _mod(lambda c: [c["v2_male"].update(v6ShortChcf=0.0), c["v2_female"].update(v6ShortChcf=0.0)])),
        ("all_noise=0", _mod(lambda c: [c["profile_male"].update(voicedNoiseScale=0.0, sheenScale=0.0, openAspiration=0.0, openAspLow=0.0, teethNoiseScale=0.0, constrictionNoiseScale=0.0), c["profile_female"].update(voicedNoiseScale=0.0, sheenScale=0.0, openAspiration=0.0, openAspLow=0.0, teethNoiseScale=0.0, constrictionNoiseScale=0.0)])),
    ]
    print("\n=== Sweep E: am_flutter(10-35Hz) Causal Ablation (4M+4F dev48) ===", flush=True)
    out = []
    with tempfile.TemporaryDirectory(prefix="flut_abl_", dir="/dev/shm") as td:
        for name, c in cases:
            wd = Path(td) / name
            d = ChimeraDaemon(bin_path=bin_path, jobs=8)
            try:
                d.render_batch(
                    items, wd, disable_cavity=True,
                    profile_male=c.get("profile_male"), profile_female=c.get("profile_female"),
                    v2_male=c.get("v2_male"), v2_female=c.get("v2_female"),
                )
            finally:
                d.close()
            fm = float(np.mean([compute_am_flutter(wd / (it["id"] + ".wav")) for it in items if it["body"] == "male"]))
            ff = float(np.mean([compute_am_flutter(wd / (it["id"] + ".wav")) for it in items if it["body"] == "female"]))
            rec = {"tag": name, "male_flutter": round(fm, 5), "female_flutter": round(ff, 5), "mean_flutter": round(0.5 * (fm + ff), 5)}
            out.append(rec)
            print("  [%-14s] M=%.5f  F=%.5f  MEAN=%.5f" % (name, fm, ff, 0.5 * (fm + ff)), flush=True)
    return out


def main() -> None:
    t0 = time.monotonic()
    bin_path = Path("/workspace/ut-phys/target/release/chimera_v6_p3")
    base_cfg = json.loads((REPO / "exp_phys/configs/route_a_v6_p3.json").read_text())
    dev_items = json.loads((REPO / "exp_phys/panel_v2.json").read_text())["dev48"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    scorer = Scorer(device="cuda", whisper_device="cuda", batch_size=16, num_workers=4)
    ckpt5 = torch.load("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt", map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)
    d4 = GANDiscScorer(Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"), device="cuda:0")

    def _fcons(teeth: float, cons: float, sheen: float) -> dict[str, Any]:
        c = copy.deepcopy(base_cfg)
        c["profile_female"]["teethNoiseScale"] = teeth
        c["profile_female"]["constrictionNoiseScale"] = cons
        c["profile_female"]["sheenScale"] = sheen
        return c

    configs = [
        ("f0_stock", base_cfg, 84.5, 168.0, 1.06),
        ("f0_mid1", base_cfg, 96.0, 182.0, 1.06),
        ("f0_mid2", base_cfg, 104.0, 194.0, 1.06),
        ("f0_vctk", base_cfg, 111.0, 204.0, 1.06),
        ("rate_096", base_cfg, 104.0, 194.0, 0.96),
        ("rate_088", base_cfg, 104.0, 194.0, 0.88),
        ("rate_096_stk", base_cfg, 84.5, 168.0, 0.96),
        ("f_cons_1", _fcons(1.05, 0.95, 0.28), 104.0, 194.0, 1.06),
        ("f_cons_2", _fcons(1.25, 1.15, 0.40), 104.0, 194.0, 1.06),
        ("f_cons_stk", _fcons(1.15, 1.05, 0.32), 84.5, 168.0, 1.06),
    ]

    print("=== Sweeps A/B/C: F0, Rate, Female Consonant Burst (dev48) ===", flush=True)
    rows = []
    for tag, cfg, fm, ff, rt in configs:
        rows.append(eval_one(tag, cfg, dev_items, fm, ff, rt, bin_path, scorer, disc_v5, wavlm7, cal5, d4, dev))

    flut_rows = run_flutter_ablation(base_cfg, bin_path)

    out_path = Path("/workspace/ut-phys/runs/f0_wer_fix_dev48.json")
    out_path.write_text(json.dumps({"sweeps": rows, "flutter_ablation": flut_rows, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n")
    print("DONE f0_wer_fix_dev48 in %.1fs -> %s" % (time.monotonic() - t0, out_path), flush=True)


if __name__ == "__main__":
    main()
