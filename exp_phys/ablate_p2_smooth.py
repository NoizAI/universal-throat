#!/usr/bin/env python3
"""Fast dev48 ablation of physiological Gaussian LP smoothing & channel gating on P2v1/P2v2."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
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

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import GANDiscScorer
from p2_motor_model import (
    compute_am_flutter,
    extract_plan_features_daemon,
    gaussian_smooth_1d,
    load_p2_motor,
    predict_motor_tracks,
)
from polish_v6_p3_degrain import compute_vctk_target_ltas
from train_p2_motor import parallel_render_jobs, parallel_score_4gpu


def smooth_tracks(tracks: dict[str, np.ndarray], sigma: float) -> dict[str, np.ndarray]:
    if sigma <= 0.1:
        return {k: v.copy() for k, v in tracks.items()}
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for k, u in tracks.items():
            t = torch.from_numpy(u).unsqueeze(0)
            out[k] = gaussian_smooth_1d(t, sigma=sigma).squeeze(0).numpy().astype(np.float32)
    return out


def mean_du_std(tracks: dict[str, np.ndarray], chs: list[int]) -> float:
    vals = []
    for c in chs:
        cat = np.concatenate([u[:, c] for u in tracks.values()], axis=0)
        std = float(np.std(cat))
        if std < 1e-6:
            continue
        du = float(np.mean(np.concatenate([np.abs(np.diff(u[:, c])) for u in tracks.values() if u.shape[0] > 1], axis=0)))
        vals.append(du / std)
    return float(np.mean(vals)) if vals else 0.0


def eval_tracks(
    name: str,
    tracks: dict[str, np.ndarray | None],
    dev_items: list[dict[str, Any]],
    dev_by_id: dict[str, dict[str, Any]],
    bin_path: Path,
    cfg: dict[str, Any],
    ltas_json: Path,
    disc_v5_path: Path,
    disc_v4: GANDiscScorer,
    score_gpu: int,
    base: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    mi = [it["id"] for it in dev_items if it["body"] == "male"]
    fi = [it["id"] for it in dev_items if it["body"] == "female"]
    all_ids = [it["id"] for it in dev_items]
    with tempfile.TemporaryDirectory(prefix=f"abl_{name}_", dir="/dev/shm") as td:
        wd = Path(td)
        tasks = [(it["id"], it["id"], tracks.get(it["id"])) for it in dev_items]
        wav_map = parallel_render_jobs(bin_path, cfg, dev_by_id, tasks, wd, n_workers=2, jobs_per_worker=16)
        sc = parallel_score_4gpu(tasks, wav_map, dev_by_id, ltas_json, disc_v5_path, wd / "sc", [score_gpu], batch_size=24)
        g4_list = disc_v4.score_paths([wav_map[i] for i in all_ids], full_coverage=True)
        g4_map = {i: r["z_gan"] for i, r in zip(all_ids, g4_list)}
        with ThreadPoolExecutor(max_workers=16) as ex:
            fluts = list(ex.map(lambda i: compute_am_flutter(wav_map[i]), all_ids))
        for i, fl in zip(all_ids, fluts):
            sc[i]["am_flutter"] = fl
            sc[i]["z4"] = g4_map[i]

    def _agg(ids: list[str]) -> dict[str, Any]:
        e = sum(sc[i]["wer_errs"] for i in ids)
        w = sum(sc[i]["wer_words"] for i in ids)
        out = {
            "z5": round(float(np.mean([sc[i]["z_v5"] for i in ids])), 4),
            "z4": round(float(np.mean([sc[i]["z4"] for i in ids])), 4),
            "uv2": round(float(np.mean([sc[i]["uv2"] for i in ids])), 4),
            "wer": round(e / max(1, w), 5),
            "wer_errs": e,
            "wer_words": w,
            "ltas": round(float(np.mean([sc[i]["ltas_err"] for i in ids])), 4),
            "flut": round(float(np.mean([sc[i]["am_flutter"] for i in ids])), 5),
        }
        if base is not None:
            out["d_z5"] = round(out["z5"] - float(np.mean([base[i]["z_v5"] for i in ids])), 4)
            out["d_uv2"] = round(out["uv2"] - float(np.mean([base[i]["uv2"] for i in ids])), 4)
            out["d_flut"] = round(out["flut"] - float(np.mean([base[i]["am_flutter"] for i in ids])), 5)
        return out

    nn_tr = {k: v for k, v in tracks.items() if v is not None}
    du_std = round(mean_du_std(nn_tr, [0, 1, 2, 3, 4, 5]), 4) if nn_tr else 0.0
    row = {"name": name, "du_std": du_std, "all": _agg(all_ids), "male": _agg(mi), "female": _agg(fi)}
    a, m, f = row["all"], row["male"], row["female"]
    print(
        f"[{name:24s}] du/s={du_std:.3f} | "
        f"ALL z5={a['z5']:+.3f} z4={a['z4']:+.3f} UV2={a['uv2']:.3f} WER={100*a['wer']:.2f}% flut={a['flut']:.4f} ltas={a['ltas']:.3f} | "
        f"M z5={m['z5']:+.3f} UV2={m['uv2']:.3f} WER={100*m['wer']:.2f}% flut={m['flut']:.4f} | "
        f"F z5={f['z5']:+.3f} UV2={f['uv2']:.3f} WER={100*f['wer']:.2f}% flut={f['flut']:.4f}",
        flush=True,
    )
    return row, sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", type=Path, default=REPO / "exp_phys/configs/route_a_v6_p3.json")
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--vctk-manifest", type=Path, default=Path("/workspace/ut-phys/vctk48/manifest.json"))
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--disc-v4-audit", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--ckpt-v1", type=Path, default=Path("/workspace/ut-phys/runs/p2_motor/best_p2_motor.pt"))
    ap.add_argument("--ckpt-v2", type=Path, default=Path("/workspace/ut-phys/runs/p2_motor_v2/best_p2_motor_v2.pt"))
    ap.add_argument("--out-json", type=Path, default=Path("/workspace/ut-phys/runs/p2_motor_v3/ablate_smooth.json"))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config_json.read_text())
    dev_items = json.loads(args.panel.read_text())["dev48"]
    dev_by_id = {it["id"]: it for it in dev_items}

    ltas_json = args.out_json.parent / "vctk_target_ltas.json"
    if not ltas_json.exists():
        alt = Path("/workspace/ut-phys/runs/p2_motor_v2/vctk_target_ltas.json")
        if alt.exists():
            ltas_json.write_text(alt.read_text())
        else:
            ltas_json.write_text(json.dumps({
                "male": compute_vctk_target_ltas(args.vctk_manifest, "male"),
                "female": compute_vctk_target_ltas(args.vctk_manifest, "female"),
            }, indent=2) + "\n")

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=16)
    try:
        dev_pf = extract_plan_features_daemon(daemon, dev_items, cfg)
    finally:
        daemon.close()

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    net1 = load_p2_motor(args.ckpt_v1, device=dev)
    net2 = load_p2_motor(args.ckpt_v2, device=dev)
    disc_v4 = GANDiscScorer(args.disc_v4_audit, device=str(dev))

    cm_g05 = [1.0] * 6 + [0.0] * 6
    cm_g15 = [0.0] + [1.0] * 5 + [0.0] * 6
    cm_f0_035 = [0.35] + [1.0] * 5 + [0.0] * 6

    v1_g05_raw = predict_motor_tracks(net1, dev_pf, device=dev, alpha=1.0, channel_mask=cm_g05)
    v1_g05_lp6 = smooth_tracks(v1_g05_raw, sigma=6.0)
    v1_g15_lp6 = smooth_tracks(predict_motor_tracks(net1, dev_pf, device=dev, alpha=1.0, channel_mask=cm_g15), sigma=6.0)
    v1_f035_lp6 = smooth_tracks(predict_motor_tracks(net1, dev_pf, device=dev, alpha=1.0, channel_mask=cm_f0_035), sigma=6.0)
    v2_g05_lp6 = smooth_tracks(predict_motor_tracks(net2, dev_pf, device=dev, alpha=1.0, channel_mask=cm_g05), sigma=6.0)

    def _scale(trs: dict[str, np.ndarray], a: float) -> dict[str, np.ndarray | None]:
        return {k: (v * float(a)).astype(np.float32) for k, v in trs.items()}

    configs: list[tuple[str, dict[str, np.ndarray | None]]] = [
        ("v6_p3_base", {it["id"]: None for it in dev_items}),
        ("P2v1_raw_g05_a1.00", _scale(v1_g05_raw, 1.00)),
        ("P2v1_lp6_g05_a0.65", _scale(v1_g05_lp6, 0.65)),
        ("P2v1_lp6_g05_a0.85", _scale(v1_g05_lp6, 0.85)),
        ("P2v1_lp6_g05_a1.00", _scale(v1_g05_lp6, 1.00)),
        ("P2v1_lp6_g15_a0.65", _scale(v1_g15_lp6, 0.65)),
        ("P2v1_lp6_g15_a0.85", _scale(v1_g15_lp6, 0.85)),
        ("P2v1_lp6_g15_a1.00", _scale(v1_g15_lp6, 1.00)),
        ("P2v1_lp6_f035_a1.00", _scale(v1_f035_lp6, 1.00)),
        ("P2v2_lp6_g05_a0.50", _scale(v2_g05_lp6, 0.50)),
        ("P2v2_lp6_g05_a0.75", _scale(v2_g05_lp6, 0.75)),
        ("P2v2_lp6_g05_a1.00", _scale(v2_g05_lp6, 1.00)),
    ]

    rows = []
    base_sc = None
    for name, trs in configs:
        row, sc = eval_tracks(
            name, trs, dev_items, dev_by_id, args.bin, cfg, ltas_json, args.disc_v5, disc_v4, args.gpu, base=base_sc
        )
        if base_sc is None:
            base_sc = sc
        rows.append(row)

    del disc_v4
    torch.cuda.empty_cache()

    args.out_json.write_text(json.dumps({"results": rows, "elapsed_s": round(time.monotonic() - t0, 1)}, indent=2) + "\n")
    print(f"Saved ablation: {args.out_json} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
