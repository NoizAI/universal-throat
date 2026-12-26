#!/usr/bin/env python3
"""Standalone 100% pure-physics renderer using pre-phonation P2MotorNet -> chimera_v6_p3."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from p2_motor_model import extract_plan_features_daemon, load_p2_motor, predict_motor_tracks, render_with_motor_daemon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--splits", default="dev48")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--alpha-m", type=float, default=None)
    ap.add_argument("--alpha-f", type=float, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--channels", default="", help="Optional comma-separated channel indices 0..11 to enable")
    args = ap.parse_args()

    panel = json.loads(args.panel.read_text())
    cfg = json.loads(args.config_json.read_text())
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    net = load_p2_motor(args.ckpt, device=dev)
    cm = None
    if args.channels.strip():
        cm = [0.0] * 12
        for tok in args.channels.split(","):
            cm[int(tok.strip())] = 1.0

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    try:
        for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
            items = panel[sp]
            pf_map = extract_plan_features_daemon(daemon, items, cfg)
            tracks = predict_motor_tracks(net, pf_map, device=dev, alpha=args.alpha, channel_mask=cm, alpha_m=args.alpha_m, alpha_f=args.alpha_f)
            sp_dir = args.out_dir / sp
            dt = render_with_motor_daemon(daemon, items, tracks, sp_dir, cfg)
            print(f"[P2 RENDER] split={sp} n={len(items)} alpha={args.alpha:.2f} (M={args.alpha_m}, F={args.alpha_f}) dt={dt:.2f}s -> {sp_dir}", flush=True)
    finally:
        daemon.close()


if __name__ == "__main__":
    main()
