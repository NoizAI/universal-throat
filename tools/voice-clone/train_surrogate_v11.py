#!/usr/bin/env python3
"""Train 100%-synthetic Wide-Anatomy + Continuous-BodyMix Forward Surrogate v11 (`surrogate_v11_wide.pt`).

Key upgrades over `surrogate_v10_bm.pt`:
  1. 114D differentiable input: `(u_108, female_w, child_w, wide_4)` where
     `wide_4 = [d_pharynx, d_oral, d_larynx, d_cos_scale]` unlocks CHIMERA's full
     Rust physiological range (`pharynxScale 0.81..1.24`, `oralScale 0.83..1.20`,
     `larynxOffset -0.62..+0.42`, `tractCos1..12` up to `±0.28`, `female_w 0.55..1.0` F
     and `0.0..0.58` M) WITHOUT changing `param_space.py` (100% backward compatible with
     all v9/v10 models, where `wide_4 = [0, 0, 0, 0]`).
  2. Every new synthetic voice renders **2 phonetically balanced probes** @ 24 kHz
     (exact integer `os=4 -> 96 kHz` FDTD waveguide) and pools unit-normalized ECAPA2,
     WavLM-SV, Mel, LPC, and UTMOS — cutting single-sentence label noise by sqrt(2).
  3. Merges 4,400 `synth_dataset_v9.npz` + 3,600 `synth_dataset_v10_bm.npz` + `N_NEW`
     (default 4,000) new 2-probe wide-anatomy voices = **12,000 100%-synthetic voices**
     (strictly ZERO real human audio in training!) into a 4-member ResMLP ensemble.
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
from param_space import all_specs, sample_random_u, u_to_profile, v9_f0_body_mix
from predict_profile import (
    FEAT_DIM_V8,
    build_feature_vector_v8,
    lpc_env_64_from_frames,
    unpack_feature_v8,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus

# 2-probe balanced pairs (strictly disjoint from eval_wild_clone.py TEST_SENTENCES)
TRAIN_PROBE_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "The birch canoe slid on the smooth planks.",
        "Glue the sheet to the dark blue background.",
    ),
    (
        "It's easy to tell the depth of a well.",
        "These days a chicken leg is a rare dish.",
    ),
)

# Physical scaling of wide_4 = [d_ph, d_or, d_lx, d_cos]
#   pharynxScale_eff = clip(pharynxScale + d_ph, 0.81, 1.24)   (d_ph in [-0.06, +0.10])
#   oralScale_eff    = clip(oralScale    + d_or, 0.83, 1.21)   (d_or in [-0.06, +0.09])
#   larynxOffset_eff = clip(larynxOffset + d_lx, -0.62, +0.42) (d_lx in [-0.34, +0.14])
#   tractCos1..12    *= (1.0 + d_cos)                          (d_cos in [-0.15, +0.50])
WIDE4_BOUNDS: tuple[tuple[float, float], ...] = (
    (-0.06, 0.10),
    (-0.06, 0.09),
    (-0.34, 0.14),
    (-0.15, 0.50),
)


def apply_wide4_to_profile(prof: dict[str, Any], wide4: np.ndarray | list[float] | None) -> dict[str, Any]:
    """Apply wide_4 physical overlays cleanly to a decoded VoiceProfile dict."""
    if wide4 is None:
        return prof
    w = np.asarray(wide4, dtype=np.float64)
    if len(w) != 4 or float(np.max(np.abs(w))) < 1e-4:
        return prof
    d_ph, d_or, d_lx, d_cos = [float(np.clip(w[i], WIDE4_BOUNDS[i][0], WIDE4_BOUNDS[i][1])) for i in range(4)]
    out = dict(prof)
    if abs(d_ph) > 1e-4 and "pharynxScale" in out:
        out["pharynxScale"] = round(float(np.clip(float(out["pharynxScale"]) + d_ph, 0.81, 1.24)), 5)
    if abs(d_or) > 1e-4 and "oralScale" in out:
        out["oralScale"] = round(float(np.clip(float(out["oralScale"]) + d_or, 0.83, 1.21)), 5)
    if abs(d_lx) > 1e-4:
        lx0 = float(out.get("larynxOffset", 0.0))
        out["larynxOffset"] = round(float(np.clip(lx0 + d_lx, -0.62, 0.42)), 5)
    if abs(d_cos) > 1e-4:
        mult = 1.0 + d_cos
        for k in list(out.keys()):
            if k.startswith("tractCos"):
                idx_s = k[8:]
                if idx_s.isdigit() and int(idx_s) <= 12:
                    out[k] = round(float(np.clip(float(out[k]) * mult, -0.30, 0.30)), 5)
    return out


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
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


class DifferentiableForwardSurrogateV11(nn.Module):
    """Differentiable forward model: (u_108, bm_2, wide_4) -> acoustic/neural speaker fingerprint + UTMOS."""

    def __init__(self, u_dim: int = 108, hidden: int = 896, n_blocks: int = 5):
        super().__init__()
        self.u_dim = u_dim
        self.stem = nn.Sequential(nn.Linear(u_dim + 6, hidden), nn.LayerNorm(hidden), nn.SiLU())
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

    def forward(self, u: torch.Tensor, bm: torch.Tensor, wide4: torch.Tensor) -> dict[str, torch.Tensor]:
        """u: [B, 108], bm: [B, 2] = (female_w, child_w), wide4: [B, 4]."""
        x = torch.cat([u, bm, wide4], dim=-1)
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


def _sample_v11_profiles(
    rng: np.random.Generator, n_total: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Sample diverse 114D physical profiles covering wide anatomy, deep bass, high sopranos & wider BodyMix."""
    n_male = n_total // 2
    n_fem = n_total - n_male
    us_all: list[np.ndarray] = []
    bms_all: list[np.ndarray] = []
    w4_all: list[np.ndarray] = []
    sexes_all: list[str] = []
    profs_all: list[dict[str, Any]] = []

    for sex, n_s in (("male", n_male), ("female", n_fem)):
        specs = all_specs(sex, include_f0=True)
        u_mat = sample_random_u(rng, n_s, sex, include_f0=True, spread=0.98)
        for i in range(n_s):
            mode_r = i % 4
            if sex == "male":
                if mode_r == 0:
                    f0_v = float(rng.uniform(66.0, 96.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(120.0, 166.0))
                else:
                    f0_v = float(rng.uniform(80.0, 146.0))
            else:
                if mode_r == 0:
                    f0_v = float(rng.uniform(138.0, 182.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(208.0, 282.0))
                else:
                    f0_v = float(rng.uniform(162.0, 242.0))
            u_mat[i, 0] = specs[0].encode(f0_v)

            # Continuous BodyMix covering wider female_w (0.55..1.0 for F, 0.0..0.58 for M)
            if rng.random() < 0.78:
                bm_obj, _ = v9_f0_body_mix(sex, f0_v)
                if isinstance(bm_obj, dict):
                    fw = float(bm_obj.get("female", 0.0))
                    cw = float(bm_obj.get("child", 0.0))
                else:
                    fw = 1.0 if bm_obj == "female" else 0.0
                    cw = 0.0
                if sex == "male":
                    if rng.random() < 0.55:
                        fw = float(np.clip(fw + rng.normal(0.0, 0.16), 0.0, 0.58))
                    cw = 0.0
                else:
                    if rng.random() < 0.65:
                        fw = float(rng.uniform(0.55, 1.0))
                        cw = float(rng.uniform(0.0, min(0.16, max(0.0, 1.0 - fw)))) if rng.random() < 0.35 else 0.0
                    else:
                        cw = float(np.clip(cw + rng.normal(0.0, 0.04), 0.0, 0.16))
                        fw = float(np.clip(fw, 0.55, 1.0 - cw))
                bm_dict = {"female": round(fw, 3), "child": round(cw, 3)}
                base_ov: Any = (
                    bm_dict
                    if (fw > 0.015 or cw > 0.015) and not (sex == "female" and abs(fw - 1.0) < 0.015 and cw < 0.015)
                    else sex
                )
                if base_ov == "male":
                    fw, cw = 0.0, 0.0
                elif base_ov == "female":
                    fw, cw = 1.0, 0.0
            else:
                base_ov = sex
                fw, cw = (1.0, 0.0) if sex == "female" else (0.0, 0.0)

            # Wide-anatomy overlays (70% active, 30% zero so model calibrates both regimes smoothly)
            w4 = np.zeros(4, dtype=np.float32)
            if rng.random() < 0.72:
                if sex == "male" and f0_v < 100.0:
                    w4[0] = float(rng.uniform(-0.02, 0.095))
                    w4[1] = float(rng.uniform(-0.02, 0.085))
                    w4[2] = float(rng.uniform(-0.32, 0.06))
                else:
                    w4[0] = float(rng.uniform(-0.055, 0.075))
                    w4[1] = float(rng.uniform(-0.055, 0.070))
                    w4[2] = float(rng.uniform(-0.24, 0.12))
                w4[3] = float(rng.uniform(-0.12, 0.48))

            prof = u_to_profile(u_mat[i], sex, include_f0=True, name=f"v11_{sex}_{i}", base_override=base_ov)
            prof = apply_wide4_to_profile(prof, w4)
            us_all.append(u_mat[i].astype(np.float32))
            bms_all.append(np.array([fw, cw], dtype=np.float32))
            w4_all.append(w4)
            sexes_all.append(sex)
            profs_all.append(prof)

    return np.stack(us_all, axis=0), np.stack(bms_all, axis=0), np.stack(w4_all, axis=0), sexes_all, profs_all


def generate_v11_dataset(
    out_npz: Path,
    chimera_bin: Path,
    *,
    n_samples: int = 4000,
    jobs: int = 15,
    chunk_size: int = 100,
    seed: int = 202611,
) -> Path:
    rng = np.random.default_rng(seed)
    us, bms, w4s, sexes, profs = _sample_v11_profiles(rng, n_samples)

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    utmos_d = PersistentUTMOS()
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=jobs, fs=24000, conformer_path=conf_p)

    feats_out = np.zeros((n_samples, FEAT_DIM_V8), dtype=np.float32)
    utmos_out = np.zeros((n_samples,), dtype=np.float32)
    valid_mask = np.zeros((n_samples,), dtype=np.bool_)

    t0 = time.time()
    try:
        plans = []
        for s in ("male", "female"):
            for pair_i, (t_a, t_b) in enumerate(TRAIN_PROBE_PAIRS):
                plans.append({"id": f"tr_{s}_{pair_i}_0", "text": t_a, "body": s, "tail": 0.12})
                plans.append({"id": f"tr_{s}_{pair_i}_1", "text": t_b, "body": s, "tail": 0.12})
        daemon.plan(plans)

        with tempfile.TemporaryDirectory(prefix="chimera_v11_gen_") as td:
            tdp = Path(td)
            for s0 in range(0, n_samples, chunk_size):
                s1 = min(n_samples, s0 + chunk_size)
                cdir = tdp / f"c{s0:05d}"
                cdir.mkdir(parents=True, exist_ok=True)
                rjobs = []
                wav_pairs: list[tuple[int, Path, Path]] = []
                for idx in range(s0, s1):
                    pair_i = idx % len(TRAIN_PROBE_PAIRS)
                    p0 = cdir / f"s{idx:05d}_0.wav"
                    p1 = cdir / f"s{idx:05d}_1.wav"
                    rjobs.append({"stem": f"s{idx:05d}_0", "plan_id": f"tr_{sexes[idx]}_{pair_i}_0", "profile": profs[idx]})
                    rjobs.append({"stem": f"s{idx:05d}_1", "plan_id": f"tr_{sexes[idx]}_{pair_i}_1", "profile": profs[idx]})
                    wav_pairs.append((idx, p0, p1))
                daemon.render(cdir, rjobs)

                valid_pairs = [(idx, p0, p1) for idx, p0, p1 in wav_pairs if p0.exists() and p1.exists()]
                if not valid_pairs:
                    continue
                flat_w = [p for _, p0, p1 in valid_pairs for p in (p0, p1)]
                utmos_ok = utmos_d.submit_wavs(flat_w)
                tr24, w16_c, l16_c, _, _ = loss_eng._prep_batch_gpu(flat_w)
                sv_b, _, _ = loss_eng._wavlm_forward_gpu(w16_c, l16_c, need_sv=True, need_l13=False)
                ec2_b = loss_eng._ecapa2_forward_gpu(w16_c, l16_c)
                lpc_b = loss_eng._gpu_lpc_env_batch(tr24)
                spec_b = loss_eng.spectral_features_24k_batch(tr24, n_scales=2)
                src_b = loss_eng._gpu_source_stats_batch(tr24, [sexes[idx] for idx, _, _ in valid_pairs for _ in range(2)])
                utm_b = utmos_d.collect_scores() if utmos_ok else [3.7] * len(flat_w)

                assert sv_b is not None and ec2_b is not None
                for li, (idx, _, _) in enumerate(valid_pairs):
                    j0, j1 = 2 * li, 2 * li + 1
                    f0_vec = _build_feat_single(sv_b[j0], ec2_b[j0], spec_b[j0], lpc_b[j0], src_b[j0])
                    f1_vec = _build_feat_single(sv_b[j1], ec2_b[j1], spec_b[j1], lpc_b[j1], src_b[j1])
                    # Average features & re-normalize unit embeddings across the 2 probes!
                    fm = 0.5 * (f0_vec + f1_vec)
                    # Re-normalize sv [0:512] and ec2 [512:704]
                    fm[:512] /= max(float(np.linalg.norm(fm[:512])), 1e-8)
                    fm[512:704] /= max(float(np.linalg.norm(fm[512:704])), 1e-8)
                    feats_out[idx] = fm
                    utmos_out[idx] = 0.5 * (float(utm_b[j0]) + float(utm_b[j1]))
                    valid_mask[idx] = True

                for f in cdir.glob("*.wav"):
                    f.unlink(missing_ok=True)
                cdir.rmdir()

                el = time.time() - t0
                rate = s1 / max(el, 1e-3)
                print(
                    f"[v11-gen] {s1:4d}/{n_samples} ({rate:.1f} spk/s = {2*rate:.1f} clips/s, el={el:.0f}s) | "
                    f"mean UTMOS={float(utmos_out[valid_mask].mean()):.3f}",
                    flush=True,
                )
    finally:
        daemon.close()
        utmos_d.close()

    keep = valid_mask
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        u=us[keep],
        bm=bms[keep],
        wide4=w4s[keep],
        sex=np.array([s for s, ok in zip(sexes, keep) if ok]),
        feat=feats_out[keep],
        utmos=utmos_out[keep],
    )
    print(f"[v11-gen] Saved {int(keep.sum())} 2-probe wide-anatomy synthetic voices -> {out_npz} ({time.time()-t0:.1f}s)", flush=True)
    return out_npz


def _build_feat_single(sv_v, ec2_v, spec_item, lpc_item, src_item) -> np.ndarray:
    _, mel_db_c, mel_m, mel_s, _, band_db = spec_item
    lpc64 = lpc_env_64_from_frames(lpc_item, mel_db_c)
    return build_feature_vector_v8(sv_v, ec2_v, mel_m, mel_s, lpc64, band_db, src_item)


def train_surrogate_v11(
    v9_npz: Path,
    v10_npz: Path,
    v11_npz: Path,
    out_ckpt: Path,
    *,
    n_ensemble: int = 4,
    epochs: int = 150,
    batch_size: int = 256,
    lr: float = 1.6e-3,
    hidden: int = 896,
    n_blocks: int = 5,
    device: str = "cuda",
) -> Path:
    """Merge v9 + v10_bm + v11_wide (all 100% pure-physical synthetic!) and train 4-member 114D ensemble."""
    u_list, bm_list, w4_list, f_list, utm_list, w_sample_list = [], [], [], [], [], []

    if v9_npz.exists():
        d9 = np.load(v9_npz, allow_pickle=True)
        u9 = d9["targets_u"].astype(np.float32)
        isf9 = d9["is_female"].astype(np.float32)
        f9 = d9["feats"].astype(np.float32)
        utm9 = d9["utmos"].astype(np.float32)
        bm9 = np.zeros((len(u9), 2), dtype=np.float32)
        bm9[:, 0] = isf9
        u_list.append(u9)
        bm_list.append(bm9)
        w4_list.append(np.zeros((len(u9), 4), dtype=np.float32))
        f_list.append(f9)
        utm_list.append(utm9)
        w_sample_list.append(np.full(len(u9), 0.75, dtype=np.float32))
        print(f"[v11-train] Loaded {len(u9)} v9 samples", flush=True)

    if v10_npz.exists():
        d10 = np.load(v10_npz, allow_pickle=True)
        u10 = d10["targets_u"].astype(np.float32)
        bm10 = d10["body_mix"].astype(np.float32)
        f10 = d10["feats"].astype(np.float32)
        utm10 = d10["utmos"].astype(np.float32)
        u_list.append(u10)
        bm_list.append(bm10)
        w4_list.append(np.zeros((len(u10), 4), dtype=np.float32))
        f_list.append(f10)
        utm_list.append(utm10)
        w_sample_list.append(np.full(len(u10), 1.0, dtype=np.float32))
        print(f"[v11-train] Loaded {len(u10)} v10_bm samples", flush=True)

    d11 = np.load(v11_npz, allow_pickle=True)
    u11 = d11["u"].astype(np.float32)
    bm11 = d11["bm"].astype(np.float32)
    w4_11 = d11["wide4"].astype(np.float32)
    f11 = d11["feat"].astype(np.float32)
    utm11 = d11["utmos"].astype(np.float32)
    u_list.append(u11)
    bm_list.append(bm11)
    w4_list.append(w4_11)
    f_list.append(f11)
    utm_list.append(utm11)
    # Upweight the new 2-probe cleaner wide-anatomy samples slightly!
    w_sample_list.append(np.full(len(u11), 1.45, dtype=np.float32))
    print(f"[v11-train] Loaded {len(u11)} v11_wide (2-probe!) samples", flush=True)

    u_all = np.concatenate(u_list, axis=0)
    bm_all = np.concatenate(bm_list, axis=0)
    w4_all = np.concatenate(w4_list, axis=0)
    f_all = np.concatenate(f_list, axis=0)
    utm_all = np.concatenate(utm_list, axis=0)
    sw_all = np.concatenate(w_sample_list, axis=0)
    n = len(u_all)
    print(f"[v11-train] Total merged 100%-synthetic dataset: {n} voices (0 real human audio!)", flush=True)

    # Validate strictly on held-out v11_wide 2-probe samples (10% of v11) + random 6% of earlier
    rng = np.random.default_rng(1337)
    n_prev = n - len(u11)
    val_prev = rng.choice(n_prev, size=min(400, n_prev // 15), replace=False) if n_prev > 0 else np.array([], dtype=int)
    val_v11 = n_prev + rng.choice(len(u11), size=max(300, len(u11) // 10), replace=False)
    va_mask = np.zeros(n, dtype=np.bool_)
    va_mask[val_prev] = True
    va_mask[val_v11] = True
    va_idx = np.where(va_mask)[0]
    tr_idx = np.where(~va_mask)[0]

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    u_t = torch.from_numpy(u_all).to(dev)
    bm_t = torch.from_numpy(bm_all).to(dev)
    w4_t = torch.from_numpy(w4_all).to(dev)
    utm_t = torch.from_numpy(utm_all).to(dev)
    sw_t = torch.from_numpy(sw_all).to(dev)

    unp = [unpack_feature_v8(f_all[i]) for i in range(n)]
    sv_t = torch.from_numpy(np.stack([x["sv"] for x in unp])).to(dev)
    ec2_t = torch.from_numpy(np.stack([x["ec2"] for x in unp])).to(dev)
    mel_m_t = torch.from_numpy(np.stack([x["mel_m"] for x in unp])).to(dev)
    mel_s_t = torch.from_numpy(np.stack([x["mel_s"] for x in unp])).to(dev)
    lpc_t = torch.from_numpy(np.stack([x["lpc"] for x in unp])).to(dev)
    bnd_t = torch.from_numpy(np.stack([x["bands"] for x in unp])).to(dev)
    src_t = torch.from_numpy(np.stack([x["src"] for x in unp])).to(dev)
    dyn_t = torch.from_numpy(np.stack([x["dyn"] for x in unp])).to(dev)

    states: list[dict[str, Any]] = []
    models_eval: list[DifferentiableForwardSurrogateV11] = []

    for mi in range(n_ensemble):
        torch.manual_seed(700 + mi * 37)
        model = DifferentiableForwardSurrogateV11(u_dim=u_all.shape[1], hidden=hidden, n_blocks=n_blocks).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        best_val = float("inf")
        best_sd: dict[str, Any] | None = None
        for ep in range(epochs):
            model.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for b0 in range(0, len(perm), batch_size):
                bi = perm[b0 : b0 + batch_size]
                w = sw_t[bi]
                w = w / w.mean().clamp_min(1e-6)
                out = model(u_t[bi], bm_t[bi], w4_t[bi])
                l_sv = (w * (1.0 - (out["sv"] * sv_t[bi]).sum(-1))).mean()
                l_ec2 = (w * (1.0 - (out["ec2"] * ec2_t[bi]).sum(-1))).mean()
                l_mel = (w * F.smooth_l1_loss(out["mel_m"], mel_m_t[bi], reduction="none").mean(-1)).mean()
                l_mels = (w * F.smooth_l1_loss(out["mel_s"], mel_s_t[bi], reduction="none").mean(-1)).mean()
                l_lpc = (w * F.smooth_l1_loss(out["lpc"], lpc_t[bi], reduction="none").mean(-1)).mean()
                l_bnd = (w * F.smooth_l1_loss(out["bands"], bnd_t[bi], reduction="none").mean(-1)).mean()
                l_src = (w * F.smooth_l1_loss(out["src"], src_t[bi], reduction="none").mean(-1)).mean()
                l_dyn = (w * F.smooth_l1_loss(out["dyn"], dyn_t[bi], reduction="none").mean(-1)).mean()
                l_utm = (w * F.smooth_l1_loss(out["utmos"], utm_t[bi], reduction="none")).mean()
                loss = 4.0 * l_sv + 7.5 * l_ec2 + 0.8 * l_mel + 0.5 * l_mels + 1.5 * l_lpc + 0.6 * l_bnd + 0.8 * l_src + 0.7 * l_dyn + 2.2 * l_utm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                model.eval()
                with torch.inference_mode():
                    vo = model(u_t[va_idx], bm_t[va_idx], w4_t[va_idx])
                    v_sv = float((vo["sv"] * sv_t[va_idx]).sum(-1).mean().item())
                    v_ec2 = float((vo["ec2"] * ec2_t[va_idx]).sum(-1).mean().item())
                    v_lpc = float((vo["lpc"] - lpc_t[va_idx]).abs().mean().item())
                    v_utm = float((vo["utmos"] - utm_t[va_idx]).abs().mean().item())
                    v_sc = 4.0 * (1.0 - v_sv) + 7.5 * (1.0 - v_ec2) + 1.5 * v_lpc + 2.2 * v_utm
                    if v_sc < best_val:
                        best_val = v_sc
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if (ep + 1) in (50, 100, epochs):
                    print(
                        f"  [m{mi} ep={ep+1:3d}] val sv={v_sv:.4f} ec2={v_ec2:.4f} lpc_mae={v_lpc:.4f} utm_mae={v_utm:.3f}",
                        flush=True,
                    )

        assert best_sd is not None
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model.eval()
        states.append(best_sd)
        models_eval.append(model)

    with torch.inference_mode():
        preds = [m(u_t[va_idx], bm_t[va_idx], w4_t[va_idx]) for m in models_eval]
        sv_ens = F.normalize(torch.stack([p["sv"] for p in preds], 0).mean(0), dim=-1)
        ec2_ens = F.normalize(torch.stack([p["ec2"] for p in preds], 0).mean(0), dim=-1)
        lpc_ens = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        utm_ens = torch.stack([p["utmos"] for p in preds], 0).mean(0)
        ens_sv = float((sv_ens * sv_t[va_idx]).sum(-1).mean().item())
        ens_ec2 = float((ec2_ens * ec2_t[va_idx]).sum(-1).mean().item())
        ens_lpc = float((lpc_ens - lpc_t[va_idx]).abs().mean().item())
        ens_utm = float((utm_ens - utm_t[va_idx]).abs().mean().item())

        # Also report metrics specifically on the clean 2-probe v11 validation slice!
        v11_only = torch.from_numpy(val_v11).to(dev)
        p11 = [m(u_t[v11_only], bm_t[v11_only], w4_t[v11_only]) for m in models_eval]
        sv11 = float((F.normalize(torch.stack([p["sv"] for p in p11], 0).mean(0), dim=-1) * sv_t[v11_only]).sum(-1).mean().item())
        ec11 = float((F.normalize(torch.stack([p["ec2"] for p in p11], 0).mean(0), dim=-1) * ec2_t[v11_only]).sum(-1).mean().item())
        u11_m = float((torch.stack([p["utmos"] for p in p11], 0).mean(0) - utm_t[v11_only]).abs().mean().item())

    print(
        f"[v11-train] ENSEMBLE ALL-VAL: sv_cos={ens_sv:.4f} ec2_cos={ens_ec2:.4f} lpc_mae={ens_lpc:.4f} utm_mae={ens_utm:.3f}\n"
        f"[v11-train] ENSEMBLE V11-2P : sv_cos={sv11:.4f} ec2_cos={ec11:.4f} utm_mae={u11_m:.3f}",
        flush=True,
    )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 11,
            "u_dim": int(u_all.shape[1]),
            "hidden": hidden,
            "n_blocks": n_blocks,
            "n_ensemble": n_ensemble,
            "n_train": int(n),
            "states": states,
            "metrics": {
                "ens_val_sv_cos": round(ens_sv, 4),
                "ens_val_ec2_cos": round(ens_ec2, 4),
                "ens_val_lpc_mae": round(ens_lpc, 4),
                "ens_val_utmos_mae": round(ens_utm, 3),
                "v11_2p_sv_cos": round(sv11, 4),
                "v11_2p_ec2_cos": round(ec11, 4),
                "v11_2p_utmos_mae": round(u11_m, 3),
            },
        },
        out_ckpt,
    )
    print(f"[v11-train] Saved 4-member 114D Surrogate v11 -> {out_ckpt}", flush=True)
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=4000)
    ap.add_argument("--jobs", type=int, default=min(15, _effective_cpus()))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--n-ensemble", type=int, default=4)
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "out/hill/voice-clone-v9"
    v9_npz = out_dir / "synth_dataset_v9.npz"
    v10_npz = out_dir / "synth_dataset_v10_bm.npz"
    v11_npz = out_dir / "synth_dataset_v11_wide.npz"
    out_ckpt = out_dir / "surrogate_v11_wide.pt"
    chimera_bin = REPO_ROOT / "target/release/chimera"

    if not args.skip_gen or not v11_npz.exists():
        generate_v11_dataset(v11_npz, chimera_bin, n_samples=args.n_samples, jobs=args.jobs)
    train_surrogate_v11(v9_npz, v10_npz, v11_npz, out_ckpt, n_ensemble=args.n_ensemble, epochs=args.epochs)


if __name__ == "__main__":
    main()
