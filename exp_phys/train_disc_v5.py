#!/usr/bin/env python3
"""Train native-48kHz multi-head offline judge disc_v5.pt (4 heads: MPD24 + cMRD24 + cMRD48 + WavLM-SSL).

Uses speaker-disjoint VCTK-48k studio FLACs (700M+700F train, 100M+100F val) vs
multi-era pure-FDTD fakes rendered strictly on matching-split VCTK texts
(0 overlap with panel.json, panel_v2.json dev48/held64, or val speakers).
Leaves disc_v4.pt completely untouched as a frozen independent audit judge.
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
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import (
    PeriodDisc,
    ResSpecDisc,
    SSLDiscHead,
    _extract_ssl_feat_from_24k,
    _load_frozen_wavlm7,
)

SR48 = 48000
CROP48 = 72000  # 1.5 s at 48 kHz


def _roc_auc(y_true: list[int], y_score: list[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda p: p[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_48k_norm(path: Path, target_rms: float = 0.079) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR48:
        x = soxr.resample(x, sr, SR48).astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    if rms > 1e-4:
        x = x * (target_rms / rms)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _crop48(x: np.ndarray, train: bool, rng: random.Random) -> np.ndarray:
    if x.size < CROP48:
        x = np.tile(x, (CROP48 // max(1, x.size)) + 1)[:CROP48]
    elif train:
        s = rng.randint(0, x.size - CROP48)
        x = x[s : s + CROP48]
    else:
        s = (x.size - CROP48) // 2
        x = x[s : s + CROP48]
    if train:
        gain = 10.0 ** (rng.uniform(-2.0, 2.0) / 20.0)
        x = x * gain + np.random.normal(0.0, 5e-5, size=x.shape).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


class DiscV5(nn.Module):
    """4-head native-48kHz discriminator (MPD24 + cMRD24 + cMRD48 + WavLM-SSL)."""

    def __init__(self) -> None:
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDisc(p) for p in (2, 3, 5, 7, 11)])
        self.mrds24 = nn.ModuleList([
            ResSpecDisc(512, 128, complex_ch=True),
            ResSpecDisc(1024, 256, complex_ch=True),
            ResSpecDisc(2048, 512, complex_ch=True),
        ])
        self.mrds48 = nn.ModuleList([
            ResSpecDisc(512, 128, complex_ch=True),
            ResSpecDisc(1024, 256, complex_ch=True),
            ResSpecDisc(2048, 512, complex_ch=True),
        ])
        self.ssl_head = SSLDiscHead(1536)

    def forward_heads(
        self,
        wav48: torch.Tensor,
        wav24: torch.Tensor,
        ssl_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mpd = torch.stack([m(wav24.unsqueeze(1)) for m in self.mpds], dim=0).mean(dim=0)
        mrd24 = torch.stack([m(wav24) for m in self.mrds24], dim=0).mean(dim=0)
        mrd48 = torch.stack([m(wav48) for m in self.mrds48], dim=0).mean(dim=0)
        ssl = self.ssl_head(ssl_feat)
        return mpd, mrd24, mrd48, ssl


def _downsample_48_to_24(wav48: torch.Tensor) -> torch.Tensor:
    return F.avg_pool1d(wav48.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)


class V5Dataset(Dataset):
    def __init__(self, real_paths: list[Path], fake_paths: list[Path], train: bool = True):
        self.real_paths = real_paths
        self.fake_paths = fake_paths
        self.train = train
        self.n_len = max(len(real_paths), len(fake_paths))

    def __len__(self) -> int:
        return self.n_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random if self.train else random.Random(5000 + idx)
        rp = self.real_paths[idx % len(self.real_paths)]
        fp = self.fake_paths[rng.randrange(len(self.fake_paths))] if self.train else self.fake_paths[idx % len(self.fake_paths)]
        r = _crop48(load_48k_norm(rp), self.train, rng)
        f = _crop48(load_48k_norm(fp), self.train, rng)
        return torch.from_numpy(r), torch.from_numpy(f)


def prepare_fakes(
    vctk_rows: list[dict[str, Any]],
    fake_root: Path,
    bin_v6: Path,
    n_train_per_arm: int = 120,
    n_val_per_arm: int = 40,
    jobs: int = 24,
) -> tuple[list[Path], list[Path]]:
    # Guard zero overlap with panel.json and panel_v2.json
    p1 = json.loads((REPO / "exp_phys/panel.json").read_text())
    p2 = json.loads((REPO / "exp_phys/panel_v2.json").read_text())
    blocked = {x["text"].strip().lower() for sp in ("dev16", "held16") for x in p1[sp]}
    blocked |= {x["text"].strip().lower() for sp in ("dev48", "held64") for x in p2[sp]}

    tr_rows = [r for r in vctk_rows if r["split"] == "train" and r["text"].strip().lower() not in blocked]
    va_rows = [r for r in vctk_rows if r["split"] == "val" and r["text"].strip().lower() not in blocked]
    rng = random.Random(20261225)
    tr_m = [r for r in tr_rows if r["gender"] == "male"]
    tr_f = [r for r in tr_rows if r["gender"] == "female"]
    va_m = [r for r in va_rows if r["gender"] == "male"]
    va_f = [r for r in va_rows if r["gender"] == "female"]
    rng.shuffle(tr_m); rng.shuffle(tr_f); rng.shuffle(va_m); rng.shuffle(va_f)

    arm_cfgs: list[tuple[str, Path | None]] = [
        ("B0_pure_fdtd", None),
        ("RouteA_Iter1", REPO / "exp_phys/configs/route_a_iter1.json"),
        ("RouteA_Iter4_v5", REPO / "exp_phys/configs/route_a_iter4_v5.json"),
        ("RouteA_Iter5_turbo", REPO / "exp_phys/configs/route_a_iter5_turbo.json"),
        ("RouteA_v6_p1", REPO / "exp_phys/configs/route_a_v6_p1.json"),
    ]

    dm = ChimeraDaemon(bin_v6, jobs=jobs)
    train_fakes: list[Path] = []
    val_fakes: list[Path] = []
    try:
        for ai, (arm_name, cfg_path) in enumerate(arm_cfgs):
            cfg = json.loads(cfg_path.read_text()) if cfg_path else {}
            for split, pool_m, pool_f, n_tot in [
                ("train", tr_m, tr_f, n_train_per_arm),
                ("val", va_m, va_f, n_val_per_arm),
            ]:
                out_dir = fake_root / arm_name / split
                out_dir.mkdir(parents=True, exist_ok=True)
                half = n_tot // 2
                # Disjoint slice offset per arm so fakes span diverse training texts
                om = (ai * half) % max(1, len(pool_m))
                of = (ai * half) % max(1, len(pool_f))
                picked = [pool_m[(om + k) % len(pool_m)] for k in range(half)] + [pool_f[(of + k) % len(pool_f)] for k in range(n_tot - half)]
                items = [{"id": r["id"], "body": r["gender"], "text": r["text"], "cat": "vctk"} for r in picked]
                missing = [it for it in items if not (out_dir / f"{it['id']}.wav").is_file()]
                if missing:
                    rt = dm.render_batch(
                        missing,
                        out_dir,
                        disable_cavity=True,
                        profile_male=cfg.get("profile_male"),
                        profile_female=cfg.get("profile_female"),
                        v2_male=cfg.get("v2_male"),
                        v2_female=cfg.get("v2_female"),
                    )
                    print(f"[FAKE {arm_name:18s} {split:5s}] rendered {len(missing)} clips in {rt:.1f}s", flush=True)
                else:
                    print(f"[FAKE {arm_name:18s} {split:5s}] reused {len(items)} cached clips", flush=True)
                dest = train_fakes if split == "train" else val_fakes
                dest.extend(out_dir / f"{it['id']}.wav" for it in items if (out_dir / f"{it['id']}.wav").is_file())
    finally:
        dm.close()
    return train_fakes, val_fakes


@torch.no_grad()
def evaluate_model(
    model: DiscV5,
    wavlm7: nn.Module,
    val_real: list[Path],
    val_fake: list[Path],
    dev: torch.device,
    batch_size: int = 24,
) -> dict[str, Any]:
    model.eval()
    def _run_paths(paths: list[Path]) -> dict[str, list[float]]:
        out = {"mpd": [], "mrd24": [], "mrd48": [], "ssl": []}
        rng = random.Random(9001)
        for s in range(0, len(paths), batch_size):
            batch = [_crop48(load_48k_norm(p), False, rng) for p in paths[s : s + batch_size]]
            w48 = torch.from_numpy(np.stack(batch)).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, mrd24, mrd48, ssl = model.forward_heads(w48, w24, ssl_f)
            out["mpd"].extend(mpd.cpu().tolist())
            out["mrd24"].extend(mrd24.cpu().tolist())
            out["mrd48"].extend(mrd48.cpu().tolist())
            out["ssl"].extend(ssl.cpu().tolist())
        return out

    rs = _run_paths(val_real)
    fs = _run_paths(val_fake)
    y = [1] * len(val_real) + [0] * len(val_fake)
    cal = {}
    aucs = {}
    gaps = {}
    z_all = []
    for k in ("mpd", "mrd24", "mrd48", "ssl"):
        vals = np.array(rs[k] + fs[k], dtype=np.float64)
        mu = float(np.mean(vals))
        sd = float(max(np.std(vals), 1e-4))
        cal[k] = {"mean": round(mu, 5), "std": round(sd, 5)}
        aucs[k] = round(_roc_auc(y, rs[k] + fs[k]), 5)
        gaps[k] = round(float(np.mean(rs[k]) - np.mean(fs[k])), 4)
        z_all.append((vals - mu) / sd)
    z_tot = np.mean(np.stack(z_all, axis=0), axis=0).tolist()
    val_auc = round(_roc_auc(y, z_tot), 5)
    return {"val_auroc": val_auc, "aucs": aucs, "gaps": gaps, "cal_stats": cal}


@torch.no_grad()
def score_dev48_arms(model: DiscV5, wavlm7: nn.Module, cal: dict[str, dict[str, float]], dev: torch.device) -> dict[str, Any]:
    panel = json.loads((REPO / "exp_phys/panel_v2.json").read_text())["dev48"]
    out = {}
    for arm in ("dev48_B_ref_chcv0008", "dev48_B0_pure_fdtd", "dev48_RouteA_Iter4_v5", "dev48_RouteA_Iter5_turbo", "dev48_RouteA_v6_p1"):
        wd = REPO / "exp_phys/runs" / arm / "dev48"
        if not wd.exists():
            continue
        paths = [wd / f"{it['id']}.wav" for it in panel]
        rng = random.Random(77)
        acc = {"mpd": [], "mrd24": [], "mrd48": [], "ssl": [], "z_v5": []}
        for s in range(0, len(paths), 24):
            batch = [_crop48(load_48k_norm(p), False, rng) for p in paths[s : s + 24]]
            w48 = torch.from_numpy(np.stack(batch)).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, mrd24, mrd48, ssl = model.forward_heads(w48, w24, ssl_f)
            hs = {"mpd": mpd.cpu().numpy(), "mrd24": mrd24.cpu().numpy(), "mrd48": mrd48.cpu().numpy(), "ssl": ssl.cpu().numpy()}
            zs = []
            for k in ("mpd", "mrd24", "mrd48", "ssl"):
                acc[k].extend(hs[k].tolist())
                zs.append((hs[k] - cal[k]["mean"]) / cal[k]["std"])
            acc["z_v5"].extend(np.mean(np.stack(zs, axis=0), axis=0).tolist())
        out[arm] = {
            "all": {k: round(float(np.mean(acc[k])), 4) for k in acc},
            "male_z": round(float(np.mean([acc["z_v5"][i] for i, it in enumerate(panel) if it["body"] == "male"])), 4),
            "female_z": round(float(np.mean([acc["z_v5"][i] for i, it in enumerate(panel) if it["body"] == "female"])), 4),
        }
        a = out[arm]["all"]
        print(
            f"[DISC_V5 {arm:24s}] z_v5={a['z_v5']:+.3f} (M={out[arm]['male_z']:+.3f} F={out[arm]['female_z']:+.3f}) "
            f"| mpd={a['mpd']:+.2f} mrd24={a['mrd24']:+.2f} mrd48={a['mrd48']:+.2f} ssl={a['ssl']:+.2f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5"))
    ap.add_argument("--fake-root", type=Path, default=Path("/workspace/ut-phys/gan_data_v5_fakes"))
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p1"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--r1-weight", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(2026)
    random.seed(2026)

    vctk_rows = json.loads(Path("/workspace/ut-phys/vctk48/manifest.json").read_text())
    real_tr = [Path(r["real_flac"]) for r in vctk_rows if r["split"] == "train" and Path(r["real_flac"]).is_file()]
    real_va = [Path(r["real_flac"]) for r in vctk_rows if r["split"] == "val" and Path(r["real_flac"]).is_file()]
    fake_tr, fake_va = prepare_fakes(vctk_rows, args.fake_root, args.bin, jobs=args.jobs)
    print(f"[DATA] real_tr={len(real_tr)} fake_tr={len(fake_tr)} | real_va={len(real_va)} fake_va={len(fake_va)}", flush=True)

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
                F.relu(1.0 - rmpd).mean() + F.relu(1.0 + fm24 * 0.0 + fmpd).mean()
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
            f"[V5 ep {ep:02d}/{args.epochs}] loss={ep_loss/max(1,nb):.4f} AUROC={val['val_auroc']:.4f} "
            f"(mpd={val['aucs']['mpd']:.3f}/{val['gaps']['mpd']:+.2f} "
            f"m24={val['aucs']['mrd24']:.3f}/{val['gaps']['mrd24']:+.2f} "
            f"m48={val['aucs']['mrd48']:.3f}/{val['gaps']['mrd48']:+.2f} "
            f"ssl={val['aucs']['ssl']:.3f}/{val['gaps']['ssl']:+.2f})"
            f"{' *BEST*' if is_best else ''} dt={time.monotonic()-et0:.1f}s",
            flush=True,
        )

    assert best_sd is not None and best_val is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    ckpt = args.out_dir / "disc_v5.pt"
    torch.save({
        "arch": "v5_native48",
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

    dev48_scores = score_dev48_arms(model, wavlm7, best_val["cal_stats"], dev)
    rep = {
        "ckpt": str(ckpt),
        "best_epoch": best_ep,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "val": best_val,
        "dev48_scores": dev48_scores,
    }
    (args.out_dir / "report_v5.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"SAVED {ckpt} & report_v5.json ({rep['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
