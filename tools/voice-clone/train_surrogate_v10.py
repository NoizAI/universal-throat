#!/usr/bin/env python3
"""Train 100%-synthetic BodyMix-conditioned DifferentiableForwardSurrogate v10 (`surrogate_v10_bm.pt`).

Key upgrades over `surrogate_v9.pt`:
  1. Takes continuous `(u_108, female_w, child_w)` as differentiable inputs (110D), matching
     CHIMERA 341448b's continuous `BodyMix` natively so GPU Adam can jointly optimize vocal tract,
     side cavities, wall bandwidths, glottis, AND laryngeal BodyMix (`MH` tenors, `FC` sopranos).
  2. Augments existing 4,400 `synth_dataset_v9.npz` samples with 3,600 NEW synthetic speakers
     rendered on the 341448b binary @ 24 kHz (exact os=4 -> 96 kHz FDTD clock, 0.936 EC2 fidelity
     to 48 kHz) with heavy coverage of extreme F0 (<98 Hz bass, 125-160 Hz tenors, >215 Hz sopranos),
     continuous `v9_f0_body_mix` + perturbed BodyMix, and wide `tractCos1..16` / side-cavity / wall spread.
  3. Zero real human audio anywhere in training (100% pure physical CHIMERA renders).
  4. Saves to `out/hill/voice-clone-v9/surrogate_v10_bm.pt` (never overwrites `surrogate_v9.pt`).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from param_space import all_specs, default_u, sample_random_u, u_to_profile, u_to_z, v9_f0_body_mix, z_to_u
from predict_profile import (
    FEAT_DIM_V8,
    build_feature_vector_v8,
    lpc_env_64_from_frames,
    unpack_feature_v8,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus

TRAIN_PROBES = (
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.06):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DifferentiableForwardSurrogateV10(nn.Module):
    """Differentiable forward model: (u_108, female_w, child_w) -> acoustic/neural speaker fingerprint + UTMOS."""

    def __init__(self, u_dim: int = 108, hidden: int = 768, n_blocks: int = 5):
        super().__init__()
        self.u_dim = u_dim
        self.stem = nn.Sequential(nn.Linear(u_dim + 2, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout=0.05) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.h_sv = nn.Linear(hidden, 512)
        self.h_ec2 = nn.Linear(hidden, 192)
        self.h_mel_m = nn.Linear(hidden, 80)
        self.h_mel_s = nn.Linear(hidden, 80)
        self.h_lpc = nn.Linear(hidden, 64)
        self.h_bands = nn.Linear(hidden, 6)
        self.h_src = nn.Linear(hidden, 11)
        self.h_dyn = nn.Linear(hidden, 14)
        self.h_utmos = nn.Linear(hidden, 1)

    def forward(self, u: torch.Tensor, bm: torch.Tensor) -> dict[str, torch.Tensor]:
        """u: [B, u_dim], bm: [B, 2] = (female_w, child_w)."""
        x = torch.cat([u, bm], dim=-1)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return {
            "sv": F.normalize(self.h_sv(h), dim=-1),
            "ec2": F.normalize(self.h_ec2(h), dim=-1),
            "mel_m": self.h_mel_m(h),
            "mel_s": self.h_mel_s(h),
            "lpc": self.h_lpc(h),
            "bands": self.h_bands(h),
            "src": self.h_src(h),
            "dyn": self.h_dyn(h),
            "utmos": 3.5 + 1.5 * torch.tanh(self.h_utmos(h).squeeze(-1)),
        }


def _sample_v10_profiles(rng: np.random.Generator, n_total: int) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Sample diverse 108D physical profiles + continuous BodyMix covering extreme F0 & fine tract/cavities."""
    n_male = n_total // 2
    n_fem = n_total - n_male
    us_all: list[np.ndarray] = []
    bms_all: list[np.ndarray] = []
    sexes_all: list[str] = []
    profs_all: list[dict[str, Any]] = []

    for sex, n_s in (("male", n_male), ("female", n_fem)):
        specs = all_specs(sex, include_f0=True)
        u_mat = sample_random_u(rng, n_s, sex, include_f0=True, spread=0.95)
        # Emphasize extreme F0 registers (deep bass <98 Hz, bright tenors 125-162 Hz, high sopranos >215 Hz)
        for i in range(n_s):
            mode_r = i % 4
            if sex == "male":
                if mode_r == 0:
                    f0_v = float(rng.uniform(68.0, 98.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(122.0, 165.0))
                else:
                    f0_v = float(rng.uniform(82.0, 148.0))
            else:
                if mode_r == 0:
                    f0_v = float(rng.uniform(140.0, 178.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(212.0, 282.0))
                else:
                    f0_v = float(rng.uniform(160.0, 245.0))
            u_mat[i, 0] = specs[0].encode(f0_v)

            # 70% continuous v9_f0_body_mix (with small smooth jitter so surrogate learns ∂/∂bm!), 30% pure sex
            if rng.random() < 0.70:
                bm_obj, _ = v9_f0_body_mix(sex, f0_v)
                if isinstance(bm_obj, dict):
                    fw = float(bm_obj.get("female", 0.0))
                    cw = float(bm_obj.get("child", 0.0))
                else:
                    fw = 1.0 if bm_obj == "female" else 0.0
                    cw = 0.0
                if rng.random() < 0.45:
                    if sex == "male":
                        fw = float(np.clip(fw + rng.normal(0.0, 0.14), 0.0, 0.62))
                        cw = 0.0
                    else:
                        cw = float(np.clip(cw + rng.normal(0.0, 0.05), 0.0, 0.18))
                        fw = float(np.clip(1.0 - cw + rng.normal(0.0, 0.06), 0.75, 1.0 - cw))
                bm_dict = {"female": round(fw, 3), "child": round(cw, 3)}
                base_ov: Any = bm_dict if (fw > 0.015 or cw > 0.015) and not (sex == "female" and abs(fw - 1.0) < 0.015 and cw < 0.015) else sex
                if base_ov == "male":
                    fw, cw = 0.0, 0.0
                elif base_ov == "female":
                    fw, cw = 1.0, 0.0
            else:
                base_ov = sex
                fw = 1.0 if sex == "female" else 0.0
                cw = 0.0

            prof = u_to_profile(u_mat[i], sex, include_f0=True, accent=0.22, base_override=base_ov)
            us_all.append(u_mat[i].astype(np.float32))
            bms_all.append(np.array([fw, cw], dtype=np.float32))
            sexes_all.append(sex)
            profs_all.append(prof)

    return np.stack(us_all, 0), np.stack(bms_all, 0), sexes_all, profs_all


def generate_dataset(
    out_npz: Path,
    n_new: int,
    chimera_bin: Path,
    jobs: int,
) -> dict[str, np.ndarray]:
    if out_npz.exists():
        print(f"[v10] Loading cached dataset -> {out_npz}", flush=True)
        d = np.load(out_npz)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    rng = np.random.default_rng(1009)
    us, bms, sexes, profs = _sample_v10_profiles(rng, n_new)
    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    utmos_d = PersistentUTMOS()
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=jobs, fs=24000, conformer_path=conf_p)

    feats_out = np.zeros((n_new, FEAT_DIM_V8), dtype=np.float32)
    utmos_out = np.zeros((n_new,), dtype=np.float32)
    valid_mask = np.zeros((n_new,), dtype=bool)

    try:
        daemon.plan([
            {"id": f"p_{s}_{pi}", "text": txt, "body": s, "tail": 0.10}
            for s in ("male", "female")
            for pi, txt in enumerate(TRAIN_PROBES)
        ])
        batch_sz = 64
        with tempfile.TemporaryDirectory(prefix="chimera_v10_gen_") as td:
            td_p = Path(td)
            for s0 in range(0, n_new, batch_sz):
                s1 = min(n_new, s0 + batch_sz)
                bdir = td_p / f"b{s0}"
                bdir.mkdir(parents=True, exist_ok=True)
                rjobs = []
                wavs: list[Path] = []
                b_sexes: list[str] = []
                for idx in range(s0, s1):
                    pi = idx % len(TRAIN_PROBES)
                    stem = f"u_{idx:05d}"
                    rjobs.append({"stem": stem, "plan_id": f"p_{sexes[idx]}_{pi}", "profile": profs[idx]})
                    wavs.append(bdir / f"{stem}.wav")
                    b_sexes.append(sexes[idx])
                daemon.render(bdir, rjobs)

                ex_idx = [li for li, w in enumerate(wavs) if w.exists() and w.stat().st_size > 4000]
                if ex_idx:
                    ex_wavs = [wavs[li] for li in ex_idx]
                    ex_sexes = [b_sexes[li] for li in ex_idx]
                    utm_ok = utmos_d.submit_wavs(ex_wavs)
                    tr24, w16, l16, _, _ = loss_eng._prep_batch_gpu(ex_wavs)
                    sv_b, _, _ = loss_eng._wavlm_forward_gpu(w16, l16, need_sv=True, need_l13=False)
                    ec2_b = loss_eng._ecapa2_forward_gpu(w16, l16)
                    lpc_b = loss_eng._gpu_lpc_env_batch(tr24)
                    spec_b = loss_eng.spectral_features_24k_batch(tr24, n_scales=2)
                    src_b = loss_eng._gpu_source_stats_batch(tr24, ex_sexes)
                    utm_vals = utmos_d.collect_scores() if utm_ok else [3.7] * len(ex_wavs)

                    for loc_i, li in enumerate(ex_idx):
                        g_idx = s0 + li
                        _, mel_db, mel_m, mel_s, _, band_db = spec_b[loc_i]
                        lpc_64 = lpc_env_64_from_frames(lpc_b[loc_i], mel_db)
                        fv = build_feature_vector_v8(
                            sv_b[loc_i],
                            ec2_b[loc_i] if ec2_b is not None else None,
                            mel_m,
                            mel_s,
                            lpc_64,
                            band_db,
                            src_b[loc_i],
                        )
                        if np.all(np.isfinite(fv)):
                            feats_out[g_idx] = fv
                            utmos_out[g_idx] = float(utm_vals[loc_i])
                            valid_mask[g_idx] = True

                for w in wavs:
                    w.unlink(missing_ok=True)
                try:
                    bdir.rmdir()
                except OSError:
                    pass
                if (s1 % 512 == 0) or s1 == n_new:
                    dt = time.time() - t0
                    print(f"  [v10 gen] {s1}/{n_new} valid={int(valid_mask.sum())} ({dt:.1f}s, {s1/max(dt,1):.1f} clips/s)", flush=True)
    finally:
        daemon.close()
        utmos_d.close()

    data = {
        "feats": feats_out[valid_mask],
        "utmos": utmos_out[valid_mask],
        "targets_u": us[valid_mask],
        "body_mix": bms[valid_mask],
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **data)
    print(f"[v10] Saved {len(data['utmos'])} new synthetic samples -> {out_npz} in {time.time()-t0:.1f}s", flush=True)
    return data


def train_surrogate_v10(
    new_data: dict[str, np.ndarray],
    v9_npz: Path,
    out_ckpt: Path,
    *,
    n_members: int = 3,
    epochs: int = 90,
    batch_size: int = 256,
) -> None:
    # Combine new BodyMix dataset + existing 4,400 v9 dataset (both rendered on 341448b!)
    feats_l = [new_data["feats"]]
    utmos_l = [new_data["utmos"]]
    u_l = [new_data["targets_u"]]
    bm_l = [new_data["body_mix"]]
    if v9_npz.exists():
        d9 = np.load(v9_npz)
        if d9["targets_u"].shape[1] == new_data["targets_u"].shape[1]:
            isf = d9["is_female"].astype(np.float32)
            bm9 = np.stack([isf, np.zeros_like(isf)], axis=1)
            feats_l.append(d9["feats"].astype(np.float32))
            utmos_l.append(d9["utmos"].astype(np.float32))
            u_l.append(d9["targets_u"].astype(np.float32))
            bm_l.append(bm9)
            print(f"[v10] Merged {len(isf)} samples from {v9_npz.name}", flush=True)

    feats = np.concatenate(feats_l, axis=0)
    utmos = np.concatenate(utmos_l, axis=0)
    targets_u = np.concatenate(u_l, axis=0)
    body_mix = np.concatenate(bm_l, axis=0)
    N = len(utmos)
    u_dim = targets_u.shape[1]
    print(f"[v10] Training {n_members}-member SurrogateV10 (u_dim={u_dim}+2 BodyMix) on N={N} 100%-synthetic samples...", flush=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    n_val = max(400, int(0.10 * N))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _unpack_batch(f_np: np.ndarray) -> dict[str, torch.Tensor]:
        sv = torch.from_numpy(f_np[:, :512]).to(dev)
        ec2 = torch.from_numpy(f_np[:, 512:704]).to(dev)
        mel_m = torch.from_numpy(f_np[:, 704:784]).to(dev)
        mel_s = torch.from_numpy(f_np[:, 784:864]).to(dev)
        lpc = torch.from_numpy(f_np[:, 864:928]).to(dev)
        bands = torch.from_numpy(f_np[:, 928:934]).to(dev)
        src = torch.from_numpy(f_np[:, 934:945]).to(dev)
        dyn = torch.from_numpy(f_np[:, 945:959]).to(dev)
        return {"sv": sv, "ec2": ec2, "mel_m": mel_m, "mel_s": mel_s, "lpc": lpc, "bands": bands, "src": src, "dyn": dyn}

    u_tr = torch.from_numpy(targets_u[tr_idx]).to(dev)
    bm_tr = torch.from_numpy(body_mix[tr_idx]).to(dev)
    f_tr = _unpack_batch(feats[tr_idx])
    utm_tr = torch.from_numpy(utmos[tr_idx]).to(dev)

    u_va = torch.from_numpy(targets_u[va_idx]).to(dev)
    bm_va = torch.from_numpy(body_mix[va_idx]).to(dev)
    f_va = _unpack_batch(feats[va_idx])
    utm_va = torch.from_numpy(utmos[va_idx]).to(dev)

    state_dicts = []
    member_metrics = []
    models_eval = []

    for mi in range(n_members):
        torch.manual_seed(100 + mi * 37)
        model = DifferentiableForwardSurrogateV10(u_dim=u_dim, hidden=768, n_blocks=5).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1.5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)
        best_va = float("inf")
        best_sd = None
        n_tr = len(tr_idx)

        for ep in range(epochs):
            model.train()
            order = torch.randperm(n_tr, device=dev)
            for b0 in range(0, n_tr, batch_size):
                bi = order[b0 : b0 + batch_size]
                out = model(u_tr[bi], bm_tr[bi])
                l_sv = (1.0 - (out["sv"] * f_tr["sv"][bi]).sum(-1)).mean()
                l_ec2 = (1.0 - (out["ec2"] * f_tr["ec2"][bi]).sum(-1)).mean()
                l_mel = F.smooth_l1_loss(out["mel_m"], f_tr["mel_m"][bi])
                l_mels = F.smooth_l1_loss(out["mel_s"], f_tr["mel_s"][bi])
                l_lpc = F.smooth_l1_loss(out["lpc"], f_tr["lpc"][bi])
                l_bnd = F.smooth_l1_loss(out["bands"], f_tr["bands"][bi])
                l_src = F.smooth_l1_loss(out["src"], f_tr["src"][bi])
                l_dyn = F.smooth_l1_loss(out["dyn"], f_tr["dyn"][bi])
                l_utm = F.smooth_l1_loss(out["utmos"], utm_tr[bi])
                loss = 3.0 * l_sv + 5.5 * l_ec2 + 0.8 * l_mel + 0.7 * l_mels + 1.2 * l_lpc + 0.5 * l_bnd + 0.6 * l_src + 0.6 * l_dyn + 2.2 * l_utm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                model.eval()
                with torch.inference_mode():
                    ov = model(u_va, bm_va)
                    va_ec2 = float((ov["ec2"] * f_va["ec2"]).sum(-1).mean().item())
                    va_sv = float((ov["sv"] * f_va["sv"]).sum(-1).mean().item())
                    va_utm = float((ov["utmos"] - utm_va).abs().mean().item())
                    va_obj = 5.5 * (1.0 - va_ec2) + 3.0 * (1.0 - va_sv) + 2.2 * va_utm
                    if va_obj < best_va:
                        best_va = va_obj
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_m = {"val_ec2_cos": round(va_ec2, 4), "val_sv_cos": round(va_sv, 4), "val_utm_mae": round(va_utm, 4)}

        assert best_sd is not None
        model.load_state_dict(best_sd)
        model.eval()
        models_eval.append(model)
        state_dicts.append(best_sd)
        member_metrics.append(best_m)
        print(f"  [member {mi}] {best_m}", flush=True)

    with torch.inference_mode():
        preds = [m(u_va, bm_va) for m in models_eval]
        sv_e = F.normalize(torch.stack([p["sv"] for p in preds], 0).mean(0), dim=-1)
        ec2_e = F.normalize(torch.stack([p["ec2"] for p in preds], 0).mean(0), dim=-1)
        utm_e = torch.stack([p["utmos"] for p in preds], 0).mean(0)
        lpc_e = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        ens_m = {
            "ens_val_sv_cos": round(float((sv_e * f_va["sv"]).sum(-1).mean().item()), 4),
            "ens_val_ec2_cos": round(float((ec2_e * f_va["ec2"]).sum(-1).mean().item()), 4),
            "ens_val_lpc_mae": round(float((lpc_e - f_va["lpc"]).abs().mean().item()), 4),
            "ens_val_utmos_mae": round(float((utm_e - utm_va).abs().mean().item()), 4),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
        }
        print(f"[v10] ENSEMBLE VAL: {ens_m}", flush=True)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v10_bm",
            "u_dim": u_dim,
            "hidden": 768,
            "n_blocks": 5,
            "v8_heads": True,
            "state_dicts": state_dicts,
            "member_metrics": member_metrics,
            "ensemble_metrics": ens_m,
        },
        out_ckpt,
    )
    print(f"[v10] Saved -> {out_ckpt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-new", type=int, default=3600)
    ap.add_argument("--jobs", type=int, default=min(15, max(4, _effective_cpus())))
    ap.add_argument("--out-npz", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/synth_dataset_v10_bm.npz")
    ap.add_argument("--v9-npz", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/synth_dataset_v9.npz")
    ap.add_argument("--out-ckpt", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/surrogate_v10_bm.pt")
    ap.add_argument("--chimera-bin", type=Path, default=REPO_ROOT / "target/release/chimera")
    args = ap.parse_args()

    data = generate_dataset(args.out_npz, args.n_new, args.chimera_bin, args.jobs)
    train_surrogate_v10(data, args.v9_npz, args.out_ckpt)


if __name__ == "__main__":
    main()

