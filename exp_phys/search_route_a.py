#!/usr/bin/env python3
"""Fast pure-physics coordinate search on dev16 using persistent daemon + loaded UTMOSv2.

Strictly pure physics (`disable_cavity: true`, zero neural post-processing, zero text leakage).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path("/mnt/noiz-code/pengjun/universal-throat")
sys.path.insert(0, str(REPO / "exp_phys"))
from eval_harness import ChimeraDaemon, Scorer, acoustic_stats, summarize_items

os.environ.setdefault("HF_HOME", str(REPO / ".cache/hf"))
os.environ.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))


def set_param(cfg: dict[str, Any], section: str, key: str, val: Any) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out.setdefault(section, {})
    out[section][key] = val
    return out


def eval_cfg(
    daemon: ChimeraDaemon,
    scorer: Scorer,
    items: list[dict[str, Any]],
    body: str,
    cfg: dict[str, Any],
    work_dir: Path,
    with_whisper: bool = False,
) -> dict[str, Any]:
    sub = [it for it in items if it["body"] == body]
    kw: dict[str, Any] = {"disable_cavity": True}
    if body == "male":
        kw["profile_male"] = cfg.get("profile")
        kw["v2_male"] = cfg.get("v2")
        kw["two_mass_male"] = cfg.get("two_mass")
    else:
        kw["profile_female"] = cfg.get("profile")
        kw["v2_female"] = cfg.get("v2")
        kw["two_mass_female"] = cfg.get("two_mass")
    t0 = time.monotonic()
    daemon.render_batch(sub, work_dir, **kw)
    uv2 = scorer.score_utmos_dir(work_dir, sub)
    score = float(np.mean([uv2[it["id"]] for it in sub]))
    ac = [acoustic_stats(work_dir / f"{it['id']}.wav") for it in sub]
    res: dict[str, Any] = {
        "utmosv2": round(score, 4),
        "tilt_db": round(float(np.mean([a["tilt_1k5_6k_vs_100_800_db"] for a in ac])), 2),
        "crest_db": round(float(np.mean([a["crest_db"] for a in ac])), 2),
        "sfm": round(float(np.mean([a["sfm_0k5_4k"] for a in ac])), 4),
        "rms_db": round(float(np.mean([a["rms_db"] for a in ac])), 2),
        "sec": round(time.monotonic() - t0, 1),
    }
    if with_whisper and scorer.whisper is not None:
        errs = words = 0
        for it in sub:
            w = scorer.score_whisper(work_dir / f"{it['id']}.wav", it["text"])
            errs += w["errs"]
            words += w["n_words"]
        res["wer"] = round(errs / max(1, words), 5)
        res["wer_errs"] = errs
        res["wer_words"] = words
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, choices=["male", "female"])
    ap.add_argument("--sweep-json", type=Path, required=True)
    ap.add_argument("--init-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--bin", type=Path, default=Path("/var/tmp/ut-target/release/chimera"))
    ap.add_argument("--verify-wer", action="store_true")
    args = ap.parse_args()

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    sweep = json.loads(args.sweep_json.read_text())
    best_cfg = json.loads(args.init_json.read_text()) if args.init_json else {}
    work_dir = Path("/var/tmp/ut-search") / args.body

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    scorer = Scorer(need_whisper=args.verify_wer)
    history = []
    try:
        base_res = eval_cfg(daemon, scorer, panel, args.body, best_cfg, work_dir, with_whisper=args.verify_wer)
        best_res = base_res
        best_score = base_res["utmosv2"]
        base_wer = base_res.get("wer", 0.0)
        print(f"[INIT {args.body}] UV2={best_score:.4f} tilt={base_res['tilt_db']} crest={base_res['crest_db']} sfm={base_res['sfm']} wer={base_res.get('wer')} ({base_res['sec']}s)", flush=True)
        history.append({"step": "init", "cfg": copy.deepcopy(best_cfg), "res": base_res})

        for rnd in range(1, args.rounds + 1):
            improved_any = False
            for entry in sweep:
                sec = entry["section"]
                key = entry["key"]
                vals = entry["values"]
                cur_val = best_cfg.get(sec, {}).get(key, "<default>")
                best_k_val = None
                best_k_score = best_score
                best_k_res = None
                for v in vals:
                    if v == cur_val:
                        continue
                    cand = set_param(best_cfg, sec, key, v)
                    res = eval_cfg(daemon, scorer, panel, args.body, cand, work_dir, with_whisper=False)
                    tag = ""
                    if res["utmosv2"] > best_k_score + 0.002:
                        best_k_score = res["utmosv2"]
                        best_k_val = v
                        best_k_res = res
                        tag = " *"
                    print(f"  [R{rnd} {args.body}] {sec}.{key}={v} -> UV2={res['utmosv2']:.4f} ({res['utmosv2']-best_score:+.4f}) tilt={res['tilt_db']} sfm={res['sfm']} ({res['sec']}s){tag}", flush=True)
                if best_k_val is not None:
                    cand = set_param(best_cfg, sec, key, best_k_val)
                    if args.verify_wer:
                        vr = eval_cfg(daemon, scorer, panel, args.body, cand, work_dir, with_whisper=True)
                        if vr["wer"] > base_wer + 0.008:
                            print(f"    [REJECT WER] {sec}.{key}={best_k_val}: wer={vr['wer']*100:.2f}% > base+0.8pp ({base_wer*100:.2f}%)", flush=True)
                            continue
                        best_k_res = vr
                    best_cfg = cand
                    best_score = best_k_res["utmosv2"]
                    best_res = best_k_res
                    improved_any = True
                    print(f"  >>> ACCEPT {sec}.{key}={best_k_val} -> UV2={best_score:.4f} wer={best_res.get('wer')}", flush=True)
                    history.append({"step": f"r{rnd}:{sec}.{key}={best_k_val}", "cfg": copy.deepcopy(best_cfg), "res": best_res})
            if not improved_any:
                print(f"[R{rnd} {args.body}] converged.", flush=True)
                break
    finally:
        daemon.close()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"body": args.body, "best_cfg": best_cfg, "best_res": best_res, "history": history}, indent=2) + "\n")
    print(f"Saved: {args.out_json} (final UV2={best_res['utmosv2']:.4f}, wer={best_res.get('wer')})", flush=True)


if __name__ == "__main__":
    main()
