#!/usr/bin/env python3
"""Train native-48kHz multi-head offline judge disc_v6.pt (4 heads: MPD24 + cMRD24 + cMRD48 + WavLM-SSL).

Upgrades disc_v5.pt with 11 multi-era pure-FDTD fake pools:
  - Reuses 5 cached pools from /workspace/ut-phys/gan_data_v5_fakes
    (B0_pure_fdtd, RouteA_Iter1, RouteA_Iter4_v5, RouteA_Iter5_turbo, RouteA_v6_p1)
  - Adds 6 fresh pools under /workspace/ut-phys/gan_data_v6_fakes
    (RouteA_v6_p3, RouteA_v6_p4_P2, RouteA_v6_p4_P2v2 [flutter negs!],
     RouteA_v6_p4_P2v3, RouteA_v6_p3_f0vctk [111/204 Hz], B0_f0vctk [111/204 Hz])
Strictly speaker-disjoint train/val & 0 text overlap with panel.json / panel_v2.json.
Leaves disc_v4.pt AND disc_v5.pt completely untouched.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import _extract_ssl_feat_from_24k, _load_frozen_wavlm7
from p2_motor_model import extract_plan_features_daemon, load_p2_motor, predict_motor_tracks, render_with_motor_daemon
from train_disc_v5 import DiscV5, V5Dataset, _crop48, _downsample_48_to_24, evaluate_model, load_48k_norm


def _blocked_texts() -> set[str]:
    p1 = json.loads((REPO / "exp_phys/panel.json").read_text())
    p2 = json.loads((REPO / "exp_phys/panel_v2.json").read_text())
    blocked = {x["text"].strip().lower() for sp in ("dev16", "held16") for x in p1[sp]}
    blocked |= {x["text"].strip().lower() for sp in ("dev48", "held64") for x in p2[sp]}
    return blocked


def collect_v5_legacy_fakes(v5_fake_root: Path) -> tuple[list[Path], list[Path]]:
    tr: list[Path] = []
    va: list[Path] = []
    for arm in ("B0_pure_fdtd", "RouteA_Iter1", "RouteA_Iter4_v5", "RouteA_Iter5_turbo", "RouteA_v6_p1"):
        for sp, dest in (("train", tr), ("val", va)):
            d = v5_fake_root / arm / sp
            if d.is_dir():
                ws = sorted(d.glob("*.wav"))
                dest.extend(ws)
                print(f"[REUSE {arm:20s} {sp:5s}] {len(ws)} wavs", flush=True)
    return tr, va


def prepare_v6_new_fakes(
    vctk_rows: list[dict[str, Any]],
    fake_root: Path,
    bin_p3: Path,
    dev: torch.device,
    n_train_per_arm: int = 120,
    n_val_per_arm: int = 40,
    jobs: int = 24,
) -> tuple[list[Path], list[Path]]:
    blocked = _blocked_texts()
    tr_rows = [r for r in vctk_rows if r["split"] == "train" and r["text"].strip().lower() not in blocked]
    va_rows = [r for r in vctk_rows if r["split"] == "val" and r["text"].strip().lower() not in blocked]
    rng = random.Random(20261226)
    tr_m = [r for r in tr_rows if r["gender"] == "male"]
    tr_f = [r for r in tr_rows if r["gender"] == "female"]
    va_m = [r for r in va_rows if r["gender"] == "male"]
    va_f = [r for r in va_rows if r["gender"] == "female"]
    rng.shuffle(tr_m)
    rng.shuffle(tr_f)
    rng.shuffle(va_m)
    rng.shuffle(va_f)

    cfg_p3 = json.loads((REPO / "exp_phys/configs/route_a_v6_p3.json").read_text())
    ckpt_v1 = Path("/workspace/ut-phys/runs/p2_motor/best_p2_motor.pt")
    ckpt_v2 = Path("/workspace/ut-phys/runs/p2_motor_v2/best_p2_motor_v2.pt")
    ckpt_v3 = Path("/workspace/ut-phys/runs/p2_motor_v3/best_p2_motor_v3.pt")

    specs: list[dict[str, Any]] = [
        {"name": "RouteA_v6_p3", "cfg": cfg_p3, "motor": None, "f0": None},
        {"name": "RouteA_v6_p4_P2", "cfg": cfg_p3, "motor": ("v1", ckpt_v1), "f0": None},
        {"name": "RouteA_v6_p4_P2v2", "cfg": cfg_p3, "motor": ("v2", ckpt_v2), "f0": None},
        {"name": "RouteA_v6_p4_P2v3", "cfg": cfg_p3, "motor": ("v3", ckpt_v3), "f0": None},
        {"name": "RouteA_v6_p3_f0vctk", "cfg": cfg_p3, "motor": None, "f0": (111.0, 204.0)},
        {"name": "B0_f0vctk", "cfg": {}, "motor": None, "f0": (111.0, 204.0)},
    ]

    loaded_nets: dict[str, Any] = {}
    train_fakes: list[Path] = []
    val_fakes: list[Path] = []

    dm = ChimeraDaemon(bin_p3, jobs=jobs)
    try:
        for ai, spc in enumerate(specs):
            name = spc["name"]
            cfg = spc["cfg"]
            f0_pair = spc["f0"]
            motor = spc["motor"]
            for split, pool_m, pool_f, n_tot in (
                ("train", tr_m, tr_f, n_train_per_arm),
                ("val", va_m, va_f, n_val_per_arm),
            ):
                out_dir = fake_root / name / split
                out_dir.mkdir(parents=True, exist_ok=True)
                half = n_tot // 2
                om = ((ai + 5) * half) % max(1, len(pool_m))
                of = ((ai + 5) * half) % max(1, len(pool_f))
                picked = [pool_m[(om + k) % len(pool_m)] for k in range(half)] + [
                    pool_f[(of + k) % len(pool_f)] for k in range(n_tot - half)
                ]
                items = [{"id": r["id"], "body": r["gender"], "text": r["text"], "cat": "vctk"} for r in picked]
                missing = [it for it in items if not (out_dir / f"{it['id']}.wav").is_file()]
                if missing:
                    t0 = time.monotonic()
                    if f0_pair is not None:
                        fm, ff = f0_pair
                        plan_items = [
                            {
                                "id": it["id"],
                                "text": it["text"],
                                "body": it["body"],
                                "english_speech": True,
                                "f0_hz": ff if it["body"] == "female" else fm,
                            }
                            for it in missing
                        ]
                        dm._call({"cmd": "plan", "plans": plan_items})
                        for it in missing:
                            dm.planned.add(it["id"])
                    if motor is None:
                        dm.render_batch(
                            missing,
                            out_dir,
                            disable_cavity=True,
                            profile_male=cfg.get("profile_male"),
                            profile_female=cfg.get("profile_female"),
                            v2_male=cfg.get("v2_male"),
                            v2_female=cfg.get("v2_female"),
                        )
                    else:
                        kind, ck_path = motor
                        if kind not in loaded_nets:
                            ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
                            loaded_nets[kind] = (load_p2_motor(ck_path, device=dev), ck)
                        net, ck = loaded_nets[kind]
                        pf = extract_plan_features_daemon(dm, missing, cfg)
                        if kind == "v1":
                            trs = predict_motor_tracks(net, pf, device=dev, alpha=1.0, channel_mask=[1.0] * 6 + [0.0] * 6)
                        elif kind == "v2":
                            trs = predict_motor_tracks(net, pf, device=dev, alpha=1.0, alpha_m=1.0, alpha_f=1.25)
                        else:
                            trs = predict_motor_tracks(
                                net, pf, device=dev, alpha=1.0,
                                alpha_m=float(ck["best_alpha_m"]), alpha_f=float(ck["best_alpha_f"]),
                            )
                        render_with_motor_daemon(dm, missing, trs, out_dir, cfg)
                    print(f"[NEW {name:20s} {split:5s}] rendered {len(missing)} wavs in {time.monotonic()-t0:.1f}s", flush=True)
                else:
                    print(f"[NEW {name:20s} {split:5s}] reused {len(items)} cached wavs", flush=True)
                dest = train_fakes if split == "train" else val_fakes
                dest.extend(out_dir / f"{it['id']}.wav" for it in items if (out_dir / f"{it['id']}.wav").is_file())
    finally:
        dm.close()
    return train_fakes, val_fakes


@torch.no_grad()
def score_eval_dirs(
    model: DiscV5,
    wavlm7: nn.Module,
    cal: dict[str, dict[str, float]],
    dev: torch.device,
) -> dict[str, Any]:
    p2 = json.loads((REPO / "exp_phys/panel_v2.json").read_text())
    out: dict[str, Any] = {}
    check_list: list[tuple[str, str, Path]] = []
    hroot = Path("/workspace/ut-phys/runs/held64_final")
    for arm in ("B_ref_chcv0008", "B0_pure_fdtd", "RouteA_Iter4_v5", "RouteA_v6_p3", "RouteA_v6_p4_P2", "RouteA_v6_p4_P2v3"):
        wd = hroot / arm / "held64"
        if wd.is_dir():
            check_list.append((f"held64_{arm}", "held64", wd))
    for arm in ("dev48_B_ref_chcv0008", "dev48_B0_pure_fdtd", "dev48_RouteA_Iter4_v5", "dev48_RouteA_v6_p3", "dev48_RouteA_v6_p4_P2", "dev48_RouteA_v6_p4_P2v2", "dev48_RouteA_v6_p4_P2v3"):
        for base in (Path("/workspace/ut-phys/runs"), REPO / "exp_phys/runs"):
            wd = base / arm / "dev48"
            if wd.is_dir():
                check_list.append((arm, "dev48", wd))
                break

    for label, split, wd in check_list:
        items = p2[split]
        paths = [wd / f"{it['id']}.wav" for it in items]
        if not all(p.is_file() for p in paths):
            continue
        rng = random.Random(77)
        acc: dict[str, list[float]] = {"mpd": [], "mrd24": [], "mrd48": [], "ssl": [], "z_v6": []}
        for s in range(0, len(paths), 24):
            batch = [_crop48(load_48k_norm(p), False, rng) for p in paths[s : s + 24]]
            w48 = torch.from_numpy(np.stack(batch)).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, mrd24, mrd48, ssl = model.forward_heads(w48, w24, ssl_f)
            hs = {"mpd": mpd.cpu().numpy(), "mrd24": mrd24.cpu().numpy(), "mrd48": mrd48.cpu().numpy(), "ssl": ssl.cpu().numpy()}
            zs = []
            for k in ("mpd", "mrd24", "mrd48", "ssl"):
                hz = (hs[k] - cal[k]["mean"]) / cal[k]["std"]
                acc[k].extend(hz.tolist())
                zs.append(hz)
            acc["z_v6"].extend(np.mean(np.stack(zs, axis=0), axis=0).tolist())
        out[label] = {
            "all": {k: round(float(np.mean(acc[k])), 4) for k in acc},
            "male_z": round(float(np.mean([acc["z_v6"][i] for i, it in enumerate(items) if it["body"] == "male"])), 4),
            "female_z": round(float(np.mean([acc["z_v6"][i] for i, it in enumerate(items) if it["body"] == "female"])), 4),
        }
        a = out[label]["all"]
        print(
            f"[DISC_V6 {label:28s}] z6={a['z_v6']:+.3f} (M={out[label]['male_z']:+.3f} F={out[label]['female_z']:+.3f}) "
            f"| mpd={a['mpd']:+.2f} m24={a['mrd24']:+.2f} m48={a['mrd48']:+.2f} ssl={a['ssl']:+.2f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/track6_gan_v6"))
    ap.add_argument("--v5-fake-root", type=Path, default=Path("/workspace/ut-phys/gan_data_v5_fakes"))
    ap.add_argument("--fake-root", type=Path, default=Path("/workspace/ut-phys/gan_data_v6_fakes"))
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--r1-weight", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(20261226)
    random.seed(20261226)

    vctk_rows = json.loads(Path("/workspace/ut-phys/vctk48/manifest.json").read_text())
    real_tr = [Path(r["real_flac"]) for r in vctk_rows if r["split"] == "train" and Path(r["real_flac"]).is_file()]
    real_va = [Path(r["real_flac"]) for r in vctk_rows if r["split"] == "val" and Path(r["real_flac"]).is_file()]

    leg_tr, leg_va = collect_v5_legacy_fakes(args.v5_fake_root)
    new_tr, new_va = prepare_v6_new_fakes(vctk_rows, args.fake_root, args.bin, dev, jobs=args.jobs)
    fake_tr = leg_tr + new_tr
    fake_va = leg_va + new_va
    print(f"[DATA V6] real_tr={len(real_tr)} fake_tr={len(fake_tr)} | real_va={len(real_va)} fake_va={len(fake_va)}", flush=True)

    ds_tr = V5Dataset(real_tr, fake_tr, train=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=6, drop_last=True, pin_memory=True)

    wavlm7 = _load_frozen_wavlm7(dev)
    model = DiscV5().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)

    best_score = None
    best_sd = None
    best_val = None
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        nb = 0
        et0 = time.monotonic()
        for r48, f48 in dl_tr:
            r48 = r48.to(dev, non_blocking=True)
            f48 = f48.to(dev, non_blocking=True)
            if args.r1_weight > 0.0:
                r48.requires_grad_(True)
            r24 = _downsample_48_to_24(r48)
            f24 = _downsample_48_to_24(f48)
            with torch.no_grad():
                r_ssl = _extract_ssl_feat_from_24k(wavlm7, r24)
                f_ssl = _extract_ssl_feat_from_24k(wavlm7, f24)
            rmpd, rm24, rm48, rssl = model.forward_heads(r48, r24, r_ssl)
            fmpd, fm24, fm48, fssl = model.forward_heads(f48, f24, f_ssl)
            loss = (
                F.relu(1.0 - rmpd).mean() + F.relu(1.0 + fmpd).mean()
                + F.relu(1.0 - rm24).mean() + F.relu(1.0 + fm24).mean()
                + F.relu(1.0 - rm48).mean() + F.relu(1.0 + fm48).mean()
                + F.relu(1.0 - rssl).mean() + F.relu(1.0 + fssl).mean()
            ) * 0.25
            if args.r1_weight > 0.0:
                grad = torch.autograd.grad(rm48.sum() + rm24.sum(), r48, create_graph=True)[0]
                r1 = grad.pow(2).flatten(1).sum(dim=1).mean()
                loss = loss + 0.5 * args.r1_weight * r1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach())
            nb += 1

        val = evaluate_model(model, wavlm7, real_va, fake_va, dev)
        gap_sum = sum(val["gaps"].values())
        cur = (val["val_auroc"], min(gap_sum, 12.0))
        is_best = best_score is None or cur > best_score
        if is_best:
            best_score = cur
            best_val = val
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[V6 ep {ep:02d}/{args.epochs}] loss={ep_loss/max(1,nb):.4f} AUROC={val['val_auroc']:.4f} "
            f"(mpd={val['aucs']['mpd']:.3f}/{val['gaps']['mpd']:+.2f} "
            f"m24={val['aucs']['mrd24']:.3f}/{val['gaps']['mrd24']:+.2f} "
            f"m48={val['aucs']['mrd48']:.3f}/{val['gaps']['mrd48']:+.2f} "
            f"ssl={val['aucs']['ssl']:.3f}/{val['gaps']['ssl']:+.2f})"
            f"{' *BEST*' if is_best else ''} dt={time.monotonic()-et0:.1f}s",
            flush=True,
        )

    assert best_sd is not None and best_val is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    ckpt = args.out_dir / "disc_v6.pt"
    torch.save({
        "arch": "v6_native48_11era",
        "state_dict": best_sd,
        "cal_stats": best_val["cal_stats"],
        "val_auroc": best_val["val_auroc"],
        "val_aucs": best_val["aucs"],
        "val_gaps": best_val["gaps"],
        "best_epoch": best_ep,
        "n_train_real": len(real_tr),
        "n_train_fake": len(fake_tr),
        "n_val_real": len(real_va),
        "n_val_fake": len(fake_va),
    }, str(ckpt))

    eval_scores = score_eval_dirs(model, wavlm7, best_val["cal_stats"], dev)
    rep = {
        "ckpt": str(ckpt),
        "best_epoch": best_ep,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "val": best_val,
        "eval_scores": eval_scores,
    }
    (args.out_dir / "report_v6.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"SAVED {ckpt} & report_v6.json ({rep['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
