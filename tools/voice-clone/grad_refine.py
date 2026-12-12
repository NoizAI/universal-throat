#!/usr/bin/env python3
"""Surrogate-Gradient-Guided 108D Trust-Region Real-Engine Optimizer + Cardinal-Vowel phoneShift.

Designed from the ECAPA2 Causal Attribution Microscope discovery:
  - Static LTAS / mean tract is 99% saturated (+0.004 EC2).
  - 80% of the ECAPA2 gap sits in 0-4.5 kHz at 1.25-4.0 ms quefrency (125-400 Hz resolution):
    exact formant positions/bandwidths (B1-B4), side-cavity pole-zero antiresonances (fossa,
    vallecula, sphenoid, nasal, trachea, mucosa/walls), higher-order cosine tract (tractCos1..16),
    continuous F0-coupled BodyMix (`v9_f0_body_mix`), and per-vowel articulation (`phoneShift`).

Instead of blind black-box CMA-ES in 26 dims (which freezes 82 dims and needs hundreds of renders),
this module computes exact 108D differentiable gradients + top-K randomized-SVD active subspace
from the GPU surrogate ensemble (~12 ms on RTX 5090), then performs online Trust-Region
Real-Engine Ridge-Gradient updates across ALL 108 physical dimensions in 6-8 fast batches (~8-12s).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from param_space import (
    F1_EXT_BOUNDS,
    F1_EXT_DIM,
    F1_EXT_SCALES,
    LASER_ALL_KEYS,
    MUFFLE_RISK_KEYS,
    V5_COSINE_KEYS,
    V9_EXT_BOUNDS,
    V9_EXT_DIM,
    V9_EXT_SCALES,
    V10_EXT_BOUNDS,
    V10_EXT_DIM,
    V10_EXT_SCALES,
    all_specs,
    default_u,
    encode_f1_ext_norm,
    encode_v9_ext_norm,
    encode_v10_ext_norm,
    u_to_profile,
    u_to_z,
    v9_f0_body_mix,
    z_to_u,
)
from predict_profile import _load_surrogate_cached, _targets_avg_feature, unpack_feature_v8
from train_surrogate_v10 import DifferentiableForwardSurrogateV10
from train_surrogate_v11 import WIDE4_BOUNDS, DifferentiableForwardSurrogateV11
from tts_losses import TargetCache

DEFAULT_SURROGATE_V10 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v10_bm.pt"
DEFAULT_SURROGATE_V11 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v11_wide.pt"
DEFAULT_SURROGATE_V12 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v12.pt"
DEFAULT_SURROGATE_V13 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v13.pt"
DEFAULT_SURROGATE_V14 = Path(__file__).resolve().parents[2] / "out/hill/voice-clone-v9/surrogate_v14_simo.pt"
_V10_CACHE: dict[str, tuple[float, list[DifferentiableForwardSurrogateV10], dict[str, Any]]] = {}
_V11_CACHE: dict[str, tuple[float, list[DifferentiableForwardSurrogateV11], dict[str, Any]]] = {}
_V12_CACHE: dict[str, tuple[float, list["DifferentiableForwardSurrogateV12"], dict[str, Any]]] = {}
_V13_CACHE: dict[str, tuple[float, list["DifferentiableForwardSurrogateV13"], dict[str, Any]]] = {}
_V14_CACHE: dict[str, tuple[float, list["DifferentiableForwardSurrogateV14"], dict[str, Any]]] = {}

PS16_DIM = 16
PS16_MAX_SHIFT = 0.28


class _V12ResBlock(nn.Module):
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


class DifferentiableForwardSurrogateV12(nn.Module):
    """Differentiable 128D forward model mirror for zero-cycle inference loading of surrogate_v12.pt."""

    def __init__(self, u_dim: int = 108, v9_dim: int = V9_EXT_DIM, hidden: int = 1024, n_blocks: int = 6):
        super().__init__()
        self.u_dim = u_dim
        self.v9_dim = v9_dim
        self.stem = nn.Sequential(nn.Linear(u_dim + 6 + v9_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([_V12ResBlock(hidden, dropout=0.05) for _ in range(n_blocks)])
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

    def forward(
        self, u: torch.Tensor, bm: torch.Tensor, wide4: torch.Tensor, v9_norm: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([u, bm, wide4, v9_norm], dim=-1)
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


def load_surrogate_v12_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV12], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V12_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV12] = []
    for sd in ckpt["states"]:
        m = DifferentiableForwardSurrogateV12(
            u_dim=int(ckpt["u_dim"]),
            v9_dim=int(ckpt.get("v9_dim", V9_EXT_DIM)),
            hidden=int(ckpt.get("hidden", 1024)),
            n_blocks=int(ckpt.get("n_blocks", 6)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V12_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


class DifferentiableForwardSurrogateV13(nn.Module):
    """Differentiable 140D forward model mirror for zero-cycle inference loading of surrogate_v13.pt."""

    def __init__(
        self,
        u_dim: int = 108,
        v9_dim: int = V9_EXT_DIM,
        f1_dim: int = F1_EXT_DIM,
        hidden: int = 1024,
        n_blocks: int = 6,
    ):
        super().__init__()
        self.u_dim = u_dim
        self.v9_dim = v9_dim
        self.f1_dim = f1_dim
        self.stem = nn.Sequential(nn.Linear(u_dim + 6 + v9_dim + f1_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([_V12ResBlock(hidden, dropout=0.05) for _ in range(n_blocks)])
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

    def forward(
        self,
        u: torch.Tensor,
        bm: torch.Tensor,
        wide4: torch.Tensor,
        v9_norm: torch.Tensor,
        f1_norm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([u, bm, wide4, v9_norm, f1_norm], dim=-1)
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


def load_surrogate_v13_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV13], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V13_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV13] = []
    for sd in ckpt["states"]:
        m = DifferentiableForwardSurrogateV13(
            u_dim=int(ckpt["u_dim"]),
            v9_dim=int(ckpt.get("v9_dim", V9_EXT_DIM)),
            f1_dim=int(ckpt.get("f1_dim", F1_EXT_DIM)),
            hidden=int(ckpt.get("hidden", 1024)),
            n_blocks=int(ckpt.get("n_blocks", 6)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V13_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


class DifferentiableForwardSurrogateV14(nn.Module):
    """Differentiable 164D SIM-o-Native forward model matching `train_surrogate_v14_simo.py`."""

    def __init__(
        self,
        u_dim: int = 108,
        v9_dim: int = V9_EXT_DIM,
        f1_dim: int = F1_EXT_DIM,
        v10_dim: int = V10_EXT_DIM,
        ps_dim: int = PS16_DIM,
        hidden: int = 1280,
        n_blocks: int = 6,
    ):
        super().__init__()
        self.u_dim = u_dim
        self.v9_dim = v9_dim
        self.f1_dim = f1_dim
        self.v10_dim = v10_dim
        self.ps_dim = ps_dim
        in_dim = u_dim + 6 + v9_dim + f1_dim + v10_dim + ps_dim
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([_V12ResBlock(hidden, dropout=0.05) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.h_simo = nn.Linear(hidden, 256)
        self.h_sv = nn.Linear(hidden, 512)
        self.h_ec2 = nn.Linear(hidden, 192)
        self.h_mel_m = nn.Linear(hidden, 80)
        self.h_mel_s = nn.Linear(hidden, 80)
        self.h_lpc = nn.Linear(hidden, 64)
        self.h_bands = nn.Linear(hidden, 6)
        self.h_src = nn.Linear(hidden, 11)
        self.h_dyn = nn.Linear(hidden, 14)
        self.h_utmos = nn.Linear(hidden, 1)

    def forward(
        self,
        u: torch.Tensor,
        bm: torch.Tensor,
        wide4: torch.Tensor,
        v9_norm: torch.Tensor,
        f1_norm: torch.Tensor,
        v10_norm: torch.Tensor,
        ps_norm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([u, bm, wide4, v9_norm, f1_norm, v10_norm, ps_norm], dim=-1)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.norm(h))
        return {
            "sim_o": F.normalize(self.h_simo(h), dim=-1),
            "sv": F.normalize(self.h_sv(h), dim=-1),
            "ec2": F.normalize(self.h_ec2(h), dim=-1),
            "mel_m": self.h_mel_m(h),
            "mel_s": self.h_mel_s(h),
            "lpc": self.h_lpc(h),
            "bands": self.h_bands(h),
            "src": self.h_src(h),
            "dyn": self.h_dyn(h),
            "utmos": self.h_utmos(h).squeeze(-1),
        }


def load_surrogate_v14_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV14], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V14_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV14] = []
    for sd in ckpt["states"]:
        m = DifferentiableForwardSurrogateV14(
            u_dim=int(ckpt["u_dim"]),
            v9_dim=int(ckpt.get("v9_dim", V9_EXT_DIM)),
            f1_dim=int(ckpt.get("f1_dim", F1_EXT_DIM)),
            v10_dim=int(ckpt.get("v10_dim", V10_EXT_DIM)),
            ps_dim=int(ckpt.get("ps_dim", PS16_DIM)),
            hidden=int(ckpt.get("hidden", 1280)),
            n_blocks=int(ckpt.get("n_blocks", 6)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V14_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


def load_surrogate_v11_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV11], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V11_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV11] = []
    for sd in ckpt["states"]:
        m = DifferentiableForwardSurrogateV11(
            u_dim=int(ckpt["u_dim"]),
            hidden=int(ckpt.get("hidden", 896)),
            n_blocks=int(ckpt.get("n_blocks", 5)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V11_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


def load_surrogate_v10_cached(ckpt_path: Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogateV10], dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{dev}"
    mt = ckpt_path.stat().st_mtime
    hit = _V10_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogateV10] = []
    for sd in ckpt["state_dicts"]:
        m = DifferentiableForwardSurrogateV10(
            u_dim=int(ckpt["u_dim"]),
            hidden=int(ckpt.get("hidden", 768)),
            n_blocks=int(ckpt.get("n_blocks", 5)),
        ).to(dev)
        m.load_state_dict(sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _V10_CACHE[key] = (mt, models, ckpt)
    return models, ckpt


def _bm_to_vec(bm_obj: Any, sex: str) -> tuple[float, float]:
    if isinstance(bm_obj, dict):
        return float(bm_obj.get("female", 0.0)), float(bm_obj.get("child", 0.0))
    if bm_obj == "female":
        return 1.0, 0.0
    if bm_obj == "child":
        return 0.0, 1.0
    if bm_obj == "male":
        return 0.0, 0.0
    return (1.0, 0.0) if sex == "female" else (0.0, 0.0)


def surrogate_v10_optimize_joint(
    v10_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 160,
    n_restarts: int = 8,
    lr: float = 0.06,
    device: str | None = None,
) -> tuple[np.ndarray, Any, dict[str, float]]:
    """Jointly optimize 108D physical `u` AND continuous `(female_w, child_w)` BodyMix on `surrogate_v10_bm.pt`."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v10_cached(v10_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return u_anchor.copy(), sex, {"pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.75}

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1077)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.45, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    # Half restarts start at v9_f0_body_mix, half at nominal sex so Adam explores both cleanly
    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    for ri in range(n_restarts):
        if ri % 2 == 0:
            bm0_np[ri] = [fw0, cw0]
        else:
            bm0_np[ri] = [1.0 if sex == "female" else 0.0, 0.0]

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa
    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)

    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([{"params": [z_param], "lr": lr}, {"params": [bm_param], "lr": lr * 0.18}])

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()

    w_mel = 0.12 if has_channel_color else 0.28
    w_bnd = 0.10 if has_channel_color else 0.22
    w_src = 0.18 if est_reverb > 0.35 else 0.30

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.18 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        if sex == "male":
            fw_hi_m = 0.05 if f0_hz < 102.0 else float(np.clip(0.05 + 0.53 * (f0_hz - 102.0) / 30.0, 0.05, 0.58))
            fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m)
            cw_eff = torch.zeros_like(fw_eff)
        else:
            cw_eff = bm_param[:, 1].clamp(0.0, 0.16)
            fw_eff = bm_param[:, 0].clamp(0.64, 1.0)
            fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
        bm_eff = torch.stack([fw_eff, cw_eff], dim=-1)

        preds = [m(u_eff, bm_eff) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.55 * utm_s.std(0)

        l_sv = 3.2 * (1.0 - cos_sv)
        l_ec2 = (9.5 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.0 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.25 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = 22.0 * F.relu(3.84 - utm_pess).pow(2)
        l_prior = 0.010 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.012 * (((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    with torch.inference_mode():
        bi = int(torch.argmin(best_loss).item())
        u_out = best_u[bi].cpu().numpy().astype(np.float64)
        bm_v = best_bm[bi].cpu().numpy()
        fw_out, cw_out = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_out < 0.02:
            bm_out: Any = "male"
        elif sex == "female" and abs(fw_out - 1.0) < 0.02 and cw_out < 0.02:
            bm_out = "female"
        else:
            bm_out = {"female": fw_out, "child": cw_out}
        pb = [m(best_u[bi : bi + 1], best_bm[bi : bi + 1]) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": bm_out,
        }
    return u_out, bm_out, diag


def surrogate_v11_optimize_joint(
    v11_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 160,
    n_restarts: int = 10,
    lr: float = 0.06,
    device: str | None = None,
) -> tuple[list[tuple[np.ndarray, Any, np.ndarray]], dict[str, Any]]:
    """Jointly optimize 114D `(u_108, female_w, child_w, wide_4)` on `surrogate_v11_wide.pt`.

    Returns TWO Pareto seeds `[(u_ec2, bm_ec2, w4_ec2), (u_clean, bm_clean, w4_clean)]` so real-engine
    selection gets both max-ECAPA2 and high-UTMOS wide-anatomy candidates in one 0.25s GPU pass.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v11_cached(v11_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return [(u_anchor.copy(), sex, np.zeros(4, dtype=np.float64))], {"pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.75}

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1177)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.45, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    w4_0_np = np.zeros((n_restarts, 4), dtype=np.float32)
    fw_hi_m11 = 0.05 if f0_hz < 102.0 else float(np.clip(0.05 + 0.53 * (f0_hz - 102.0) / 30.0, 0.05, 0.58))
    for ri in range(n_restarts):
        if ri % 3 == 0:
            bm0_np[ri] = [min(fw0, fw_hi_m11) if sex == "male" else fw0, cw0]
        elif ri % 3 == 1:
            bm0_np[ri] = [1.0 if sex == "female" else (min(0.32, fw_hi_m11) if f0_hz >= 122.0 else 0.0), 0.0]
        else:
            bm0_np[ri] = [0.74 if sex == "female" else min(0.24, fw_hi_m11), 0.0]
        if sex == "male" and f0_hz < 98.0 and ri % 2 == 1:
            w4_0_np[ri] = [0.04, 0.03, -0.18, 0.12]
        elif ri >= 2:
            w4_0_np[ri] = [0.0, 0.0, 0.0, 0.12 if ri % 2 == 0 else 0.0]

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa

    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    # First half restarts = max-EC2 Pareto, second half = strict high-UTMOS Pareto
    n_half = n_restarts // 2
    utm_floor_vec = torch.tensor(
        [3.82 if i < n_half else 3.92 for i in range(n_restarts)], device=dev, dtype=torch.float32
    )
    utm_w_vec = torch.tensor(
        [20.0 if i < n_half else 42.0 for i in range(n_restarts)], device=dev, dtype=torch.float32
    )

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    w4_param = torch.tensor(w4_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [z_param], "lr": lr},
        {"params": [bm_param], "lr": lr * 0.16},
        {"params": [w4_param], "lr": lr * 0.14},
    ])

    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()
    best_w4 = w4_param.detach().clone()

    w_mel = 0.12 if has_channel_color else 0.28
    w_bnd = 0.10 if has_channel_color else 0.22
    w_src = 0.18 if est_reverb > 0.35 else 0.30

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.16 * scale_lr
        opt.param_groups[2]["lr"] = lr * 0.14 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        if sex == "male":
            fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m11)
            cw_eff = torch.zeros_like(fw_eff)
        else:
            cw_eff = bm_param[:, 1].clamp(0.0, 0.16)
            fw_eff = bm_param[:, 0].clamp(0.60, 1.0)
            fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
        bm_eff = torch.stack([fw_eff, cw_eff], dim=-1)
        w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)

        preds = [m(u_eff, bm_eff, w4_eff) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.60 * utm_s.std(0)

        l_sv = 3.2 * (1.0 - cos_sv)
        l_ec2 = (10.5 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.5 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.25 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = utm_w_vec * F.relu(utm_floor_vec - utm_pess).pow(2)
        l_prior = 0.009 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.011 * (((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_w4 = 0.14 * (w4_eff[:, 0] ** 2 + w4_eff[:, 1] ** 2) + 0.04 * (w4_eff[:, 2] ** 2) + 0.025 * (w4_eff[:, 3] ** 2)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def + l_w4
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
            best_w4 = torch.where(imp[:, None], w4_eff, best_w4)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    def _decode_idx(idx: int) -> tuple[np.ndarray, Any, np.ndarray]:
        u_o = best_u[idx].cpu().numpy().astype(np.float64)
        bm_v = best_bm[idx].cpu().numpy()
        w4_o = best_w4[idx].cpu().numpy().astype(np.float64)
        fw_o, cw_o = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_o < 0.02:
            bm_o: Any = "male"
        elif sex == "female" and abs(fw_o - 1.0) < 0.02 and cw_o < 0.02:
            bm_o = "female"
        else:
            bm_o = {"female": fw_o, "child": cw_o}
        return u_o, bm_o, w4_o

    with torch.inference_mode():
        bi_ec2 = int(torch.argmin(best_loss[:n_half]).item())
        bi_cln = n_half + int(torch.argmin(best_loss[n_half:]).item())
        seeds_out = [_decode_idx(bi_ec2), _decode_idx(bi_cln)]
        pb = [m(best_u[bi_ec2 : bi_ec2 + 1], best_bm[bi_ec2 : bi_ec2 + 1], best_w4[bi_ec2 : bi_ec2 + 1]) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": seeds_out[0][1],
            "opt_wide4": [round(float(x), 3) for x in seeds_out[0][2]],
        }
    return seeds_out, diag

# Microscope v3: exact 1.25-4.0 ms quefrency (125-400 Hz bandwidth & side-cavity pole-zero) keys
FINE_TRACT_BW_KEYS = frozenset({
    "pharynxScale", "oralScale", "larynxOffset", "epilarynx", "rootOffset",
    "pharynxAreaScale", "oralAreaScale", "lipAreaScale", "oralAreaTaper",
    "fossaScale", "fossaAreaScale", "fossaAsym",
    "valleculaScale", "sphenoidScale",
    "nasalScale", "nasalCoupling", "tracheaScale", "tracheaAreaScale",
    "pharynxWallR", "oralWallR", "wallMassScale", "thermalLossScale", "thermalHz",
    "mucosaR", "mucosaHz", "oralMucosa", "lipRadiation", "lipBaffle",
    *V5_COSINE_KEYS,
    "tractCos9", "tractCos10", "tractCos11", "tractCos12",
    "tractCos13", "tractCos14", "tractCos15", "tractCos16",
})

# 4 cardinal English vowel groups for compact 8D speaker-specific `phoneShift` (TbX, TbY)
CARDINAL_VOWEL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("high_front", ("i", "ɪ", "eɪ")),
    ("low_front", ("ɛ", "æ")),
    ("low_back", ("ɑ", "ɔ", "ʌ")),
    ("high_back", ("u", "ʊ", "oʊ")),
)


def decode_cardinal_phone_shift(w8: np.ndarray, max_shift: float = 0.22) -> dict[str, dict[str, float]] | None:
    """Map an 8D vector (4 vowel groups x [TbX, TbY]) into a bounded CHIMERA VoiceProfile.phoneShift."""
    w = np.clip(np.asarray(w8, dtype=np.float64), -max_shift, max_shift)
    if float(np.max(np.abs(w))) < 0.012:
        return None
    out: dict[str, dict[str, float]] = {}
    for gi, (_, phones) in enumerate(CARDINAL_VOWEL_GROUPS):
        dx = round(float(w[2 * gi]), 4)
        dy = round(float(w[2 * gi + 1]), 4)
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            continue
        patch: dict[str, float] = {}
        if abs(dx) >= 0.01:
            patch["tbX"] = dx
        if abs(dy) >= 0.01:
            patch["tbY"] = dy
        for ph in phones:
            out[ph] = dict(patch)
    return out or None


def compute_surrogate_108d_directions(
    surr_ckpt_path: Path,
    targets: list[TargetCache],
    z_cur_np: np.ndarray,
    sex: str,
    *,
    body_mix_obj: Any = None,
    wide4_vec: np.ndarray | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    n_svd: int = 10,
    n_rsvd_probes: int = 14,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute exact 108D surrogate gradients + top-K ECAPA2/SV Jacobian SVD basis in ~12 ms on GPU."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_v11 = DEFAULT_SURROGATE_V11.exists() and ("v11" in str(surr_ckpt_path) or surr_ckpt_path == DEFAULT_SURROGATE_V11)
    use_v10 = (not use_v11) and DEFAULT_SURROGATE_V10.exists() and ("v10" in str(surr_ckpt_path) or surr_ckpt_path == DEFAULT_SURROGATE_V10)
    if use_v11:
        models_v11, ckpt = load_surrogate_v11_cached(surr_ckpt_path, dev)
    elif use_v10:
        models_v10, ckpt = load_surrogate_v10_cached(surr_ckpt_path, dev)
    else:
        models, ckpt = _load_surrogate_cached(surr_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        return {"ok": False}

    # Mask: allow ALL LASER_ALL_KEYS except F0 (index 0 stays calibrated) and extreme noise floors
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    fine_bw_np = np.array(
        [i > 0 and (s.key in FINE_TRACT_BW_KEYS) and (s.key in LASER_ALL_KEYS) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    mask_t = torch.from_numpy(active_np).to(dev)
    fine_mask_t = torch.from_numpy(fine_bw_np).to(dev)

    feat_avg = _targets_avg_feature(targets)
    tgt = unpack_feature_v8(feat_avg)
    tgt_sv = torch.from_numpy(tgt["sv"]).to(dev)
    tgt_ec2 = torch.from_numpy(tgt["ec2"]).to(dev)
    has_ec2 = float(np.linalg.norm(tgt["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(tgt["lpc"]).to(dev)

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc_np = ((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)
    w_lpc = torch.from_numpy(w_lpc_np).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn).sum()
        sl = ((v - my) * wn * dx).sum() / varx
        return (v - my - sl * dx) * w_lpc

    tgt_lpc_dt = _detilt(tgt_lpc)

    z_t = torch.tensor(z_cur_np, device=dev, dtype=torch.float32, requires_grad=True)
    u_t = torch.sigmoid(z_t.clamp(-3.8, 3.8)).unsqueeze(0)
    if use_v11:
        fw, cw = _bm_to_vec(body_mix_obj, sex)
        bm_t = torch.tensor([[fw, cw]], device=dev, dtype=torch.float32)
        w4_np = np.zeros(4, dtype=np.float32) if wide4_vec is None else np.asarray(wide4_vec, dtype=np.float32)
        w4_t = torch.tensor([w4_np.tolist()], device=dev, dtype=torch.float32)
        preds = [m(u_t, bm_t, w4_t) for m in models_v11]
    elif use_v10:
        fw, cw = _bm_to_vec(body_mix_obj, sex)
        bm_t = torch.tensor([[fw, cw]], device=dev, dtype=torch.float32)
        preds = [m(u_t, bm_t) for m in models_v10]
    else:
        isf_t = torch.tensor([1.0 if sex == "female" else 0.0], device=dev, dtype=torch.float32)
        preds = [m(u_t, isf_t) for m in models]
    sv_m = F.normalize(torch.stack([p["sv"] for p in preds], dim=0).mean(dim=0).squeeze(0), dim=-1)
    ec2_m = F.normalize(torch.stack([p["ec2"] for p in preds], dim=0).mean(dim=0).squeeze(0), dim=-1)
    lpc_m = torch.stack([p["lpc"] for p in preds], dim=0).mean(dim=0).squeeze(0)
    utm_m = torch.stack([p["utmos"] for p in preds], dim=0).mean()

    cos_sv = (sv_m * tgt_sv).sum()
    cos_ec2 = (ec2_m * tgt_ec2).sum() if has_ec2 else torch.tensor(0.0, device=dev)
    neg_lpc = -(_detilt(lpc_m) - tgt_lpc_dt).abs().sum() / w_lpc.sum().clamp_min(1.0)

    def _grad(scalar: torch.Tensor, retain: bool = True) -> np.ndarray:
        g = torch.autograd.grad(scalar, z_t, retain_graph=retain, allow_unused=True)[0]
        if g is None:
            return np.zeros(d, dtype=np.float64)
        g = g * mask_t
        v = g.detach().cpu().numpy().astype(np.float64)
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-8)

    g_ec2 = _grad(cos_ec2, retain=True) if has_ec2 else np.zeros(d, dtype=np.float64)
    g_sv = _grad(cos_sv, retain=True)
    g_lpc = _grad(neg_lpc, retain=True)
    g_utm = _grad(utm_m, retain=True)

    # Fine-tract / bandwidth / side-cavity restricted EC2+LPC ascent direction (Microscope v3!)
    g_fine_raw = (0.72 * g_ec2 + 0.28 * g_lpc) * fine_bw_np
    g_fine = g_fine_raw / max(float(np.linalg.norm(g_fine_raw)), 1e-8)

    # Combined speaker identity gradient + UTMOS-safe orthogonalized gradient
    g_id_raw = 0.72 * g_ec2 + 0.28 * g_sv if has_ec2 else g_sv
    g_id = g_id_raw / max(float(np.linalg.norm(g_id_raw)), 1e-8)
    dot_u = float(np.dot(g_id, g_utm))
    if dot_u < 0.0:
        g_safe_raw = g_id - dot_u * g_utm + 0.15 * g_utm
    else:
        g_safe_raw = g_id
    g_safe = g_safe_raw / max(float(np.linalg.norm(g_safe_raw)), 1e-8)

    # Randomized SVD of Jacobian J_{ec2+sv}(z_cur) via n_rsvd_probes fast VJPs -> top-K active 108D directions!
    rng = torch.Generator(device=dev)
    rng.manual_seed(1337)
    rows: list[np.ndarray] = [g_ec2, g_sv, g_lpc, g_fine, g_utm]
    for pi in range(n_rsvd_probes):
        r_ec2 = torch.randn(ec2_m.shape, generator=rng, device=dev)
        r_sv = torch.randn(sv_m.shape, generator=rng, device=dev)
        proj = (ec2_m * r_ec2).sum() + 0.45 * (sv_m * r_sv).sum()
        gp = torch.autograd.grad(proj, z_t, retain_graph=(pi < n_rsvd_probes - 1))[0]
        if gp is not None:
            v = (gp * mask_t).detach().cpu().numpy().astype(np.float64)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                rows.append(v / nv)

    M = np.stack(rows, axis=0)  # [R, 108]
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    V_k = Vt[: min(n_svd, Vt.shape[0]), :].astype(np.float64)  # orthonormal [K, 108]

    return {
        "ok": True,
        "g_ec2": g_ec2,
        "g_sv": g_sv,
        "g_lpc": g_lpc,
        "g_utm": g_utm,
        "g_id": g_id,
        "g_safe": g_safe,
        "g_fine": g_fine,
        "V_k": V_k,
        "active_mask": active_np.astype(np.float64),
        "pred_ec2": float(cos_ec2.item()),
        "pred_sv": float(cos_sv.item()),
        "pred_utm": float(utm_m.item()),
    }


def _fit_local_real_gradient(
    z_best: np.ndarray,
    hist_z: list[np.ndarray],
    hist_y: list[float],
    V_basis: np.ndarray,
    *,
    ridge: float = 0.35,
    max_hist: int = 48,
) -> np.ndarray | None:
    """Fit a ridge-regularized local real-engine ascent direction in active 108D subspace V_basis."""
    if len(hist_z) < 6:
        return None
    zs = np.stack(hist_z[-max_hist:], axis=0)
    ys = np.asarray(hist_y[-max_hist:], dtype=np.float64)
    dz = zs - z_best[None, :]  # [N, 108]
    # Project onto orthonormal basis V_basis [K, 108] -> [N, K]
    X = dz @ V_basis.T
    # Distance-weighted ridge regression so nearby real-engine evaluations dominate
    dist2 = np.sum(X ** 2, axis=1)
    w = np.exp(-0.22 * dist2)
    y_best = float(np.max(ys))
    dy = ys - y_best
    Xw = X * w[:, None]
    A = Xw.T @ X + ridge * np.eye(X.shape[1], dtype=np.float64)
    b = Xw.T @ dy
    try:
        coeff = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    g_full = V_basis.T @ coeff  # back to 108D!
    ng = float(np.linalg.norm(g_full))
    if ng < 1e-8 or not np.isfinite(ng):
        return None
    return g_full / ng


def resolve_body_mix_profile(
    u: np.ndarray,
    sex: str,
    *,
    use_body_mix: bool,
    base_profile_fn: Callable[[np.ndarray], dict[str, Any]],
) -> dict[str, Any]:
    """Build VoiceProfile and optionally apply 341448b continuous F0-coupled BodyMix (`v9_f0_body_mix`)."""
    prof = base_profile_fn(u)
    if not use_body_mix:
        return prof
    f0_hz = float(prof.get("f0Hz", 118.0 if sex == "male" else 185.0))
    bm, rel_scale = v9_f0_body_mix(sex, f0_hz)
    prof["base"] = bm
    if abs(rel_scale - 1.0) > 1e-4:
        for lk in ("pharynxScale", "oralScale"):
            if lk in prof:
                prof[lk] = round(float(np.clip(float(prof[lk]) / rel_scale, 0.84, 1.18)), 5)
    return prof


def surrogate_guided_108d_refine(
    u_init: np.ndarray,
    sc_init: dict[str, Any],
    surr_ckpt_path: Path | None,
    targets: list[TargetCache],
    sex: str,
    *,
    eval_u_fn: Callable[[list[np.ndarray], str], list[dict[str, Any]]],
    eval_prof_fn: Callable[[list[dict[str, Any]], str], list[dict[str, Any]]] | None = None,
    u_to_prof_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
    body_mix_obj: Any = None,
    wide4_vec: np.ndarray | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    n_rounds: int = 6,
    pop_per_round: int = 12,
    do_phone_shift: bool = True,
    phone_rounds: int = 2,
) -> tuple[np.ndarray, dict[str, Any], dict[str, dict[str, float]] | None, list[np.ndarray]]:
    """Run 108D Surrogate-Guided Trust-Region Real-Engine Refinement + optional 8D Cardinal-Vowel phoneShift.

    Returns:
      (best_u, best_score, best_phone_shift, milestone_snapshots)
    """
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    best_u = u_init.copy()
    best_sc = dict(sc_init)
    z_best = u_to_z(best_u)
    snapshots: list[np.ndarray] = [best_u.copy()]

    # Higher objective = better (-loss) for local real-engine gradient fitting
    hist_z: list[np.ndarray] = [z_best.copy()]
    hist_y: list[float] = [-float(best_sc["loss"])]
    rng = np.random.default_rng(2026)

    trust_r = 1.0
    basis_info: dict[str, Any] = {"ok": False}

    for ri in range(n_rounds):
        # Recompute exact 108D surrogate gradients + SVD active subspace at current z_best on rounds 0, 2, 4
        if surr_ckpt_path is not None and surr_ckpt_path.exists() and (ri % 2 == 0 or not basis_info.get("ok")):
            basis_info = compute_surrogate_108d_directions(
                surr_ckpt_path,
                targets,
                z_best,
                sex,
                body_mix_obj=body_mix_obj,
                wide4_vec=wide4_vec,
                high_cut_hz=high_cut_hz,
                low_cut_hz=low_cut_hz,
                n_svd=10,
                n_rsvd_probes=14,
            )

        if not basis_info.get("ok"):
            break

        g_ec2 = basis_info["g_ec2"]
        g_id = basis_info["g_id"]
        g_safe = basis_info["g_safe"]
        g_fine = basis_info["g_fine"]
        V_k = basis_info["V_k"]  # [K, 108]
        active_mask = basis_info["active_mask"]

        # Fit online real-engine local ascent direction in 108D from actual FDTD evaluations!
        g_real = _fit_local_real_gradient(z_best, hist_z, hist_y, V_k, ridge=0.40)

        cands_z: list[np.ndarray] = []
        if ri == 0 or g_real is None:
            # Round 0: multi-scale line search along exact 108D surrogate EC2 / ID / UTMOS-safe / Fine-BW gradients
            for alpha in (0.45, 1.05, 1.85):
                cands_z.append(z_best + (alpha * trust_r) * g_ec2)
            for alpha in (0.50, 1.20, 2.00):
                cands_z.append(z_best + (alpha * trust_r) * g_id)
            for alpha in (0.65, 1.45):
                cands_z.append(z_best + (alpha * trust_r) * g_safe)
            for alpha in (0.70, 1.50):
                cands_z.append(z_best + (alpha * trust_r) * g_fine)
            # 2 orthogonal active-subspace exploration probes
            while len(cands_z) < pop_per_round:
                coeff = rng.normal(0.0, 0.75 * trust_r, size=V_k.shape[0])
                cands_z.append(z_best + (coeff @ V_k) * active_mask)
        else:
            # Rounds 1..N-1: Hybrid Real-Engine Quasi-Gradient + Fresh 108D Surrogate + SVD Trust-Region!
            g_hyb = 0.60 * g_real + 0.40 * g_safe
            g_hyb /= max(float(np.linalg.norm(g_hyb)), 1e-8)
            g_hyb_fine = (0.55 * g_real + 0.45 * g_fine)
            g_hyb_fine /= max(float(np.linalg.norm(g_hyb_fine)), 1e-8)

            for alpha in (0.35, 0.80, 1.40):
                cands_z.append(z_best + (alpha * trust_r) * g_real)
            for alpha in (0.45, 1.10, 1.80):
                cands_z.append(z_best + (alpha * trust_r) * g_hyb)
            for alpha in (0.65, 1.35):
                cands_z.append(z_best + (alpha * trust_r) * g_hyb_fine)
            # Remaining slots: structured trust-region exploration in top-K active 108D subspace
            while len(cands_z) < pop_per_round:
                coeff = rng.normal(0.0, 0.62 * trust_r, size=V_k.shape[0])
                # Slight bias toward top singular vectors + g_safe
                step = (coeff @ V_k) + (0.25 * trust_r) * g_safe
                cands_z.append(z_best + step * active_mask)

        # Clip safely to logit bounds and keep F0 locked to calibrated value
        u_cands: list[np.ndarray] = []
        z_clipped: list[np.ndarray] = []
        for z_try in cands_z[:pop_per_round]:
            zc = np.clip(z_try, -3.5, 3.5)
            zc[0] = z_best[0]
            z_clipped.append(zc)
            u_cands.append(z_to_u(zc))

        scs = eval_u_fn(u_cands, f"g108_r{ri}")
        improved = False
        for zc, uc, sc in zip(z_clipped, u_cands, scs):
            loss_v = float(sc["loss"])
            hist_z.append(zc)
            hist_y.append(-loss_v)
            if loss_v < float(best_sc["loss"]):
                best_sc = dict(sc)
                best_u = uc.copy()
                z_best = zc.copy()
                improved = True

        if improved:
            trust_r = min(1.35, trust_r * 1.12)
            snapshots.append(best_u.copy())
        else:
            trust_r = max(0.32, trust_r * 0.68)

    # Optional Stage B: Fast 8D Cardinal-Vowel `phoneShift` Polish (directly targets Microscope v2 +0.036-0.045!)
    best_ps: dict[str, dict[str, float]] | None = None
    if do_phone_shift and eval_prof_fn is not None and u_to_prof_fn is not None and phone_rounds > 0:
        w_best = np.zeros(8, dtype=np.float64)
        ps_hist_w: list[np.ndarray] = [w_best.copy()]
        ps_hist_y: list[float] = [-float(best_sc["loss"])]
        sig_ps = 0.11
        base_prof = u_to_prof_fn(best_u)
        for pr in range(phone_rounds):
            w_cands: list[np.ndarray] = []
            # If we have history on round >= 1, include ridge gradient step in 8D vowel space
            if pr > 0 and len(ps_hist_w) >= 6:
                X = np.stack(ps_hist_w, axis=0) - w_best[None, :]
                dy = np.asarray(ps_hist_y, dtype=np.float64) - max(ps_hist_y)
                try:
                    gw = np.linalg.solve(X.T @ X + 0.04 * np.eye(8), X.T @ dy)
                    ngw = float(np.linalg.norm(gw))
                    if ngw > 1e-6:
                        gw = gw / ngw
                        for a in (0.06, 0.12, 0.18):
                            w_cands.append(np.clip(w_best + a * gw, -0.22, 0.22))
                except np.linalg.LinAlgError:
                    pass
            while len(w_cands) < 10:
                w_cands.append(np.clip(w_best + rng.normal(0.0, sig_ps, size=8), -0.22, 0.22))

            profs_ps: list[dict[str, Any]] = []
            for wc in w_cands:
                p_copy = dict(base_prof)
                ps_dict = decode_cardinal_phone_shift(wc)
                if ps_dict:
                    p_copy["phoneShift"] = ps_dict
                else:
                    p_copy.pop("phoneShift", None)
                profs_ps.append(p_copy)

            scs_ps = eval_prof_fn(profs_ps, f"ps_r{pr}")
            ps_imp = False
            for wc, sc in zip(w_cands, scs_ps):
                lv = float(sc["loss"])
                ps_hist_w.append(wc)
                ps_hist_y.append(-lv)
                if lv < float(best_sc["loss"]):
                    best_sc = dict(sc)
                    w_best = wc.copy()
                    best_ps = decode_cardinal_phone_shift(w_best)
                    ps_imp = True
            sig_ps = sig_ps * (1.05 if ps_imp else 0.65)

    return best_u, best_sc, best_ps, snapshots


def online_adapted_114d_refine(
    v11_ckpt_path: Path,
    targets: list[TargetCache],
    sex: str,
    f0_center_hz: float,
    init_history: list[tuple[np.ndarray, Any, np.ndarray, dict[str, Any]]],
    best_tuple: tuple[np.ndarray, Any, np.ndarray, dict[str, Any]],
    *,
    eval_batch_fn: Callable[[list[tuple[np.ndarray, Any, np.ndarray]], str], list[dict[str, Any]]],
    stock_ec2_emb: np.ndarray | None = None,
    stock_utmos_ref: float | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    n_rounds: int = 4,
    pop_per_round: int = 12,
    adam_steps: int = 80,
    device: str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, dict[str, Any], list[tuple[np.ndarray, Any, np.ndarray]]]:
    """Online Local-Residual-Adapted 114D Surrogate Trust-Region Optimizer.

    In each round:
      1. Evaluates the frozen 4-member `surrogate_v11_wide` ensemble on ALL accumulated
         real-engine FDTD observations `{(u_j, bm_j, wide4_j) -> (ec2_real_j, sv_real_j, utm_real_j)}`.
      2. Fits an exact closed-form kernel-weighted Ridge Local Residual Adapter (3 ms on GPU!)
         so the adapted 114D surrogate has ~0 bias at `x_best` and blends global nonlinear
         114D physics Jacobians with measured local real-engine slopes on ECAPA2, WavLM-SV, & UTMOS.
      3. Runs 80 steps of GPU Adam across `pop_per_round` diverse Pareto & trust-region restarts
         simultaneously in ALL 114D (`u_108 + BodyMix + wide_4`), then evaluates all 12 on the
         real CHIMERA FDTD engine in one parallel batch and feeds them back into the adapter.

    Returns: `(best_u, best_bm, best_w4, best_sc, round_snapshots)`.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v11_cached(v11_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        bu, bbm, bw4, bsc = best_tuple
        return bu.copy(), bbm, bw4.copy(), dict(bsc), [(bu.copy(), bbm, bw4.copy())]

    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    # Allow tiny F0 micro-adjustment (±0.35 st) around realized-calibrated f0_center_hz
    f0_lo_hz = max(specs[0].lo, f0_center_hz * 0.980)
    f0_hi_hz = min(specs[0].hi, f0_center_hz * 1.020)
    z_f0_lo = float(u_to_z(np.array([specs[0].encode(f0_lo_hz)]))[0])
    z_f0_hi = float(u_to_z(np.array([specs[0].encode(f0_hi_hz)]))[0])
    active_np[0] = 1.0
    mask_t = torch.from_numpy(active_np).to(dev)

    fw_hi_m = 0.05 if f0_center_hz < 102.0 else float(np.clip(0.05 + 0.53 * (f0_center_hz - 102.0) / 30.0, 0.05, 0.58))
    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]

    # Contrastive orthogonal EC2 direction (matches score_wild_candidates 1:1!)
    tgt_ec2_perp: torch.Tensor | None = None
    if has_ec2 and stock_ec2_emb is not None:
        ec_np = feat["ec2"].astype(np.float64)
        se_np = np.asarray(stock_ec2_emb, dtype=np.float64)
        perp = ec_np - float(np.dot(ec_np, se_np)) * se_np
        pn = float(np.linalg.norm(perp))
        if pn > 0.15:
            tgt_ec2_perp = torch.from_numpy((perp / pn).astype(np.float32)).to(dev)[None, :]

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)

    u_def = default_u(sex, include_f0=True)
    u_def[0] = specs[0].encode(f0_center_hz)
    z_def_t = torch.tensor(u_to_z(u_def), device=dev, dtype=torch.float32)

    best_u, best_bm, best_w4, best_sc = (
        best_tuple[0].copy(),
        best_tuple[1],
        best_tuple[2].copy(),
        dict(best_tuple[3]),
    )
    history: list[tuple[np.ndarray, Any, np.ndarray, dict[str, Any]]] = list(init_history)
    snapshots: list[tuple[np.ndarray, Any, np.ndarray]] = [(best_u.copy(), best_bm, best_w4.copy())]

    # Standardized 114D feature packing for local ridge adapter
    w4_scale = np.array([0.08, 0.08, 0.24, 0.30], dtype=np.float32)

    def _pack_114(u_v: np.ndarray, bm_o: Any, w4_v: np.ndarray) -> np.ndarray:
        fw, cw = _bm_to_vec(bm_o, sex)
        return np.concatenate([
            u_v.astype(np.float32),
            np.array([fw, cw], dtype=np.float32),
            (w4_v.astype(np.float32) / w4_scale),
        ])

    def _decode_bm(fw_v: float, cw_v: float) -> Any:
        if sex == "male":
            fw_c = round(float(np.clip(fw_v, 0.0, fw_hi_m)), 3)
            return None if fw_c < 0.02 else {"female": fw_c, "child": 0.0}
        cw_c = round(float(np.clip(cw_v, 0.0, 0.16)), 3)
        fw_c = round(float(np.clip(fw_v, 0.58, 1.0 - cw_c)), 3)
        return None if (abs(fw_c - 1.0) < 0.02 and cw_c < 0.02) else {"female": fw_c, "child": cw_c}

    base_utm_fl = min(3.82, max(3.38, (stock_utmos_ref or 3.74) - 0.09))
    rng = np.random.default_rng(202611)
    trust_scale = 1.0

    for ri in range(n_rounds):
        # 1. Fit closed-form kernel-weighted local Ridge Residual Adapter on ALL real-engine points so far!
        valid_h = [h for h in history if h[3].get("ec2_emb") is not None and h[3].get("sv_emb") is not None]
        if len(valid_h) < 4:
            break

        X_np = np.stack([_pack_114(h[0], h[1], h[2]) for h in valid_h], axis=0)  # [M, 114]
        u_h_t = torch.from_numpy(np.stack([h[0].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        bm_h_t = torch.from_numpy(np.stack([np.array(_bm_to_vec(h[1], sex), dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        w4_h_t = torch.from_numpy(np.stack([h[2].astype(np.float32) for h in valid_h], axis=0)).to(dev)

        E_real_t = torch.from_numpy(np.stack([np.asarray(h[3]["ec2_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        S_real_t = torch.from_numpy(np.stack([np.asarray(h[3]["sv_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        U_real_t = torch.tensor([float(h[3].get("utmos", 3.65)) for h in valid_h], device=dev, dtype=torch.float32)
        losses_h = np.array([float(h[3]["loss"]) for h in valid_h], dtype=np.float64)

        with torch.no_grad():
            hp = [m(u_h_t, bm_h_t, w4_h_t) for m in models]
            E0_t = F.normalize(torch.stack([p["ec2"] for p in hp], 0).mean(0), dim=-1)
            S0_t = F.normalize(torch.stack([p["sv"] for p in hp], 0).mean(0), dim=-1)
            U0_t = torch.stack([p["utmos"] for p in hp], 0).mean(0)

            x_best_np = _pack_114(best_u, best_bm, best_w4)
            x_best_t = torch.from_numpy(x_best_np).to(dev)
            dX_t = torch.from_numpy(X_np - x_best_np[None, :]).to(dev)  # [M, 114]
            dist2 = (dX_t ** 2).sum(dim=-1)
            # Combine spatial locality around x_best + performance ranking weight
            rank_order = np.argsort(losses_h)
            perf_w = np.ones(len(valid_h), dtype=np.float32)
            for rk_pos, idx_r in enumerate(rank_order[: min(8, len(valid_h))]):
                perf_w[idx_r] = 2.6 if rk_pos == 0 else (1.8 if rk_pos < 4 else 1.3)
            w_loc = torch.exp(-dist2 / 4.5) * torch.from_numpy(perf_w).to(dev)
            w_loc = w_loc / w_loc.mean().clamp_min(1e-6)

            ones = torch.ones((len(valid_h), 1), device=dev, dtype=torch.float32)
            Xa = torch.cat([ones, dX_t], dim=-1)  # [M, 115]
            Xw = Xa * w_loc[:, None]
            # Strong ridge on linear slopes (adapts smoothly as M grows 18->54), tiny ridge on bias (exact zero-bias!)
            lam_slope = max(1.8, 5.5 - 0.06 * len(valid_h))
            reg = torch.full((115,), lam_slope, device=dev, dtype=torch.float32)
            reg[0] = 0.04
            A_sys = Xw.T @ Xa + torch.diag(reg)

            dE = E_real_t - E0_t
            dS = S_real_t - S0_t
            dU = (U_real_t - U0_t)[:, None]
            sol_E = torch.linalg.solve(A_sys, Xw.T @ dE)  # [115, 192]
            sol_S = torch.linalg.solve(A_sys, Xw.T @ dS)  # [115, 512]
            sol_U = torch.linalg.solve(A_sys, Xw.T @ dU).squeeze(-1)  # [115]

            b_ec2, W_ec2 = sol_E[0:1, :], sol_E[1:, :]  # [1, 192], [114, 192]
            b_sv, W_sv = sol_S[0:1, :], sol_S[1:, :]    # [1, 512], [114, 512]
            b_utm, w_utm = sol_U[0], sol_U[1:]          # scalar, [114]

        # 2. Build 12 diverse Pareto / trust-region restarts around top real-engine incumbents
        top_inc_idx = list(np.argsort(losses_h)[: min(4, len(valid_h))])
        z_best_np = u_to_z(best_u)
        fw_b, cw_b = _bm_to_vec(best_bm, sex)

        z0_list, bm0_list, w40_list = [], [], []
        # Pareto grid: 4 trust-region weights × 3 objective balances (max-EC2, balanced, high-UTMOS)
        tr_grid = [0.04, 0.10, 0.22, 0.45]
        utm_fl_list, utm_w_list, tr_w_list, ec2_w_list = [], [], [], []
        for ci in range(pop_per_round):
            src_h = valid_h[top_inc_idx[ci % len(top_inc_idx)]] if ci < 4 else (best_u, best_bm, best_w4, best_sc)
            zb = u_to_z(src_h[0])
            fwb, cwb = _bm_to_vec(src_h[1], sex)
            w4b = src_h[2].copy()
            noise_s = (0.0 if ci == 0 else (0.14 if ci < 4 else 0.26)) * trust_scale
            z_try = zb + rng.normal(0.0, noise_s, size=d) * active_np
            z_try[0] = float(np.clip(z_try[0], z_f0_lo, z_f0_hi))
            z0_list.append(np.clip(z_try, -3.4, 3.4))
            bm_j = np.array([
                fwb + rng.normal(0.0, 0.04 * trust_scale if ci > 0 else 0.0),
                cwb + (rng.normal(0.0, 0.015) if (sex == "female" and ci > 0) else 0.0),
            ], dtype=np.float32)
            bm0_list.append(bm_j)
            w40_list.append((w4b + rng.normal(0.0, 0.03 * trust_scale if ci > 0 else 0.0, size=4)).astype(np.float32))

            tr_w = tr_grid[ci % len(tr_grid)] / max(trust_scale, 0.5)
            style = ci % 3
            if style == 0:  # Max-EC2
                utm_fl_list.append(base_utm_fl - 0.03)
                utm_w_list.append(18.0)
                ec2_w_list.append(13.5)
            elif style == 1:  # Balanced
                utm_fl_list.append(base_utm_fl + 0.02)
                utm_w_list.append(28.0)
                ec2_w_list.append(12.0)
            else:  # High-UTMOS clean Pareto
                utm_fl_list.append(base_utm_fl + 0.12)
                utm_w_list.append(44.0)
                ec2_w_list.append(10.5)
            tr_w_list.append(tr_w)

        z_param = torch.tensor(np.stack(z0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        bm_param = torch.tensor(np.stack(bm0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        w4_param = torch.tensor(np.stack(w40_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        z_fixed_row = torch.tensor(z_best_np, device=dev, dtype=torch.float32)[None, :]
        w4_scale_t = torch.from_numpy(w4_scale).to(dev)[None, :]

        utm_fl_t = torch.tensor(utm_fl_list, device=dev, dtype=torch.float32)
        utm_w_t = torch.tensor(utm_w_list, device=dev, dtype=torch.float32)
        tr_w_t = torch.tensor(tr_w_list, device=dev, dtype=torch.float32)
        ec2_w_t = torch.tensor(ec2_w_list, device=dev, dtype=torch.float32)

        lr_base = 0.055 * trust_scale
        opt = torch.optim.Adam([
            {"params": [z_param], "lr": lr_base},
            {"params": [bm_param], "lr": lr_base * 0.18},
            {"params": [w4_param], "lr": lr_base * 0.16},
        ])

        best_p_loss = torch.full((pop_per_round,), float("inf"), device=dev)
        best_p_u = torch.sigmoid(z_param.detach())
        best_p_bm = bm_param.detach().clone()
        best_p_w4 = w4_param.detach().clone()

        for st in range(adam_steps):
            frac = st / max(adam_steps - 1, 1)
            sc_lr = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = lr_base * sc_lr
            opt.param_groups[1]["lr"] = lr_base * 0.18 * sc_lr
            opt.param_groups[2]["lr"] = lr_base * 0.16 * sc_lr

            z_clamped = z_param.clamp(-3.5, 3.5)
            z_f0_c = z_clamped[:, 0:1].clamp(z_f0_lo, z_f0_hi)
            z_body = torch.cat([z_f0_c, z_clamped[:, 1:]], dim=-1)
            z_eff = z_fixed_row * (1.0 - mask_t[None, :]) + z_body * mask_t[None, :]
            u_eff = torch.sigmoid(z_eff)

            if sex == "male":
                fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m)
                cw_eff = torch.zeros_like(fw_eff)
            else:
                cw_eff = bm_param[:, 1].clamp(0.0, 0.16)
                fw_eff = bm_param[:, 0].clamp(0.58, 1.0)
                fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
            bm_eff = torch.stack([fw_eff, cw_eff], dim=-1)
            w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)

            preds = [m(u_eff, bm_eff, w4_eff) for m in models]
            ec2_s = torch.stack([p["ec2"] for p in preds], 0)
            sv_s = torch.stack([p["sv"] for p in preds], 0)
            utm_s = torch.stack([p["utmos"] for p in preds], 0)
            lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)

            ec2_0 = F.normalize(ec2_s.mean(0), dim=-1)
            sv_0 = F.normalize(sv_s.mean(0), dim=-1)
            utm_0 = utm_s.mean(0)
            ec2_unc = (1.0 - (ec2_s * ec2_0[None, :, :]).sum(-1)).mean(0)

            # Apply exact closed-form local real-engine residual correction!
            x_cur = torch.cat([u_eff, bm_eff, w4_eff / w4_scale_t], dim=-1)  # [B, 114]
            dx_cur = x_cur - x_best_t[None, :]
            # Soft-cap linear extrapolation magnitude so adapter stays strictly trustworthy
            dx_cap = torch.tanh(dx_cur / 0.85) * 0.85

            ec2_hat = F.normalize(ec2_0 + b_ec2 + dx_cap @ W_ec2, dim=-1)
            sv_hat = F.normalize(sv_0 + b_sv + dx_cap @ W_sv, dim=-1)
            utm_hat = utm_0 - 0.35 * utm_s.std(0) + b_utm + (dx_cap @ w_utm)

            cos_sv = (sv_hat * tgt_sv).sum(-1)
            cos_ec2 = (ec2_hat * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
            if tgt_ec2_perp is not None:
                ec2_obj = 0.84 * cos_ec2 + 0.16 * (ec2_hat * tgt_ec2_perp).sum(-1)
            else:
                ec2_obj = cos_ec2

            l_ec2 = (ec2_w_t * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
            l_sv = 4.6 * (1.0 - cos_sv)
            l_lpc = (0.35 if has_channel_color else 0.70) * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
            l_unc = 7.5 * ec2_unc
            u_drop = F.relu(utm_fl_t - utm_hat)
            l_utm = 4.5 * u_drop + utm_w_t * u_drop.pow(2)
            # Local trust-region around x_best + tiny global prior
            l_tr = tr_w_t * (dx_cur ** 2).mean(-1) * 14.0
            l_def = 0.008 * (((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)

            per_loss = l_ec2 + l_sv + l_lpc + l_unc + l_utm + l_tr + l_def
            with torch.no_grad():
                imp = per_loss < best_p_loss
                best_p_loss = torch.where(imp, per_loss, best_p_loss)
                best_p_u = torch.where(imp[:, None], u_eff, best_p_u)
                best_p_bm = torch.where(imp[:, None], bm_eff, best_p_bm)
                best_p_w4 = torch.where(imp[:, None], w4_eff, best_p_w4)
            opt.zero_grad()
            per_loss.sum().backward()
            opt.step()

        # 3. Decode & evaluate all 12 adapted-surrogate candidates on the REAL CHIMERA FDTD engine!
        cand_tuples: list[tuple[np.ndarray, Any, np.ndarray]] = []
        u_sol = best_p_u.detach().cpu().numpy().astype(np.float64)
        bm_sol = best_p_bm.detach().cpu().numpy()
        w4_sol = best_p_w4.detach().cpu().numpy().astype(np.float64)
        for ci in range(pop_per_round):
            cand_tuples.append((u_sol[ci], _decode_bm(float(bm_sol[ci, 0]), float(bm_sol[ci, 1])), w4_sol[ci]))

        scs = eval_batch_fn(cand_tuples, f"adapt114_r{ri}")
        improved = False
        for (uc, bmc, w4c), sc in zip(cand_tuples, scs):
            history.append((uc.copy(), bmc, w4c.copy(), dict(sc)))
            if float(sc["loss"]) < float(best_sc["loss"]):
                best_u = uc.copy()
                best_bm = bmc
                best_w4 = w4c.copy()
                best_sc = dict(sc)
                improved = True

        snapshots.append((best_u.copy(), best_bm, best_w4.copy()))
        trust_scale = min(1.30, trust_scale * 1.08) if improved else max(0.45, trust_scale * 0.72)

    # Compute Top-4 Real-Engine Model-Soup Barycenter (cancels 2-probe search variance -> boosts held-out EC2 + UTMOS + ID!)
    if len(history) >= 4:
        ord_all = np.argsort([float(h[3]["loss"]) for h in history])[:4]
        ls_top = np.array([float(history[i][3]["loss"]) for i in ord_all], dtype=np.float64)
        w_soup = np.exp(-2.0 * (ls_top - ls_top[0]))
        w_soup /= float(np.sum(w_soup))
        soup_u = sum(float(w_soup[k]) * history[ord_all[k]][0] for k in range(len(ord_all)))
        soup_w4 = sum(float(w_soup[k]) * history[ord_all[k]][2] for k in range(len(ord_all)))
        fw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_all[k]][1], sex)[0] for k in range(len(ord_all)))
        cw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_all[k]][1], sex)[1] for k in range(len(ord_all)))
        soup_bm = _decode_bm(fw_s, cw_s)
        snapshots.append((soup_u.copy(), soup_bm, soup_w4.copy()))

    return best_u, best_bm, best_w4, best_sc, snapshots


def _v9_reg_weights_for_specs(specs: list[Any], *, allow_low_hnr: bool = False) -> np.ndarray:
    """Per-dimension default-prior multipliers reflecting empirical UTMOS sensitivity.

    Penalizes area_cav pinch/squeeze (pharynxAreaScale, oralAreaScale, lipAreaScale, fossaAreaScale)
    and excessive glottal noise while leaving tractCos1..16 and vocal-tract proportions agile.
    """
    area_cav = {"pharynxAreaScale", "oralAreaScale", "lipAreaScale", "oralAreaTaper", "fossaAreaScale", "fossaAsym", "tracheaAreaScale"}
    noise_k = {"openAspiration", "openAspLow", "sheenScale", "jitterFloor", "shimmerFloor", "returnJitter", "chinkScale"}
    hi_cos = {f"tractCos{k}" for k in range(9, 17)}
    w = np.ones(len(specs), dtype=np.float32)
    for i, s in enumerate(specs):
        if s.key in area_cav:
            w[i] = 2.4
        elif s.key in noise_k:
            w[i] = 1.8 if allow_low_hnr else 3.2
        elif s.key in MUFFLE_RISK_KEYS:
            w[i] = 2.4
        elif s.key in hi_cos:
            w[i] = 1.25
        elif s.key in V5_COSINE_KEYS:
            w[i] = 0.55
    return w


def surrogate_v12_optimize_joint(
    v12_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    allow_low_hnr: bool = False,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 180,
    n_restarts: int = 12,
    lr: float = 0.055,
    device: str | None = None,
) -> tuple[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray]], dict[str, Any]]:
    """Jointly optimize ALL 128D `(u_108, female_w, child_w, wide_4, v9_14)` on `surrogate_v12.pt`.

    Returns THREE Pareto seeds [(u_ec2, bm_ec2, w4_ec2, v9_ec2), (u_bal, ...), (u_cln, ...)]
    spanning Max-EC2 and guaranteed high-UTMOS (3.78-3.95) physical basins.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v12_cached(v12_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    z14 = np.zeros(V9_EXT_DIM, dtype=np.float64)
    if int(ckpt["u_dim"]) != d:
        return [(u_anchor.copy(), sex, np.zeros(4, dtype=np.float64), z14)], {
            "pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.78
        }

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1288)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.40, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    # Enforce P0 BodyMix boundaries cleanly: males never drift into >16% female larynx
    # (P0 fold/tract knobs handle resonance), and females can reach 0.56 with soft prior only!
    fw_hi_m = 0.05 if f0_hz < 105.0 else 0.16
    fw_lo_f = 0.56
    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    w4_0_np = np.zeros((n_restarts, 4), dtype=np.float32)
    v9_0_np = np.zeros((n_restarts, V9_EXT_DIM), dtype=np.float32)
    for ri in range(n_restarts):
        if sex == "male":
            fw_c = min(fw0, fw_hi_m) if (ri % 3 == 0) else (0.0 if ri % 3 == 1 else min(0.10, fw_hi_m))
            bm0_np[ri] = [fw_c, 0.0]
        else:
            if ri % 3 == 0:
                bm0_np[ri] = [max(fw_lo_f, fw0), cw0]
            elif ri % 3 == 1:
                bm0_np[ri] = [1.0, 0.0]
            else:
                bm0_np[ri] = [0.88, 0.0]
        if sex == "male" and f0_hz < 102.0 and ri % 2 == 1:
            w4_0_np[ri] = [0.04, 0.03, -0.18, 0.14]
            v9_0_np[ri, 2] = 0.22   # glottalReturnAsym
            v9_0_np[ri, 4] = -0.25  # chestTilt
        elif ri % 2 == 1:
            w4_0_np[ri] = [0.0, 0.0, 0.0, 0.12]
        v9_0_np[ri, 6] = -0.16 if ri % 2 == 0 else -0.06  # dynJawCos1 prior toward clearer open vowels

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa

    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    # 3 Pareto slices: Max-EC2 (0..t1), Balanced High-UTMOS (t1..t2), Strict UTMOS>=3.85 (t2..n)
    t1 = max(1, n_restarts // 3)
    t2 = max(t1 + 1, (2 * n_restarts) // 3)
    utm_floors, utm_ws, ec2_ws = [], [], []
    for i in range(n_restarts):
        if i < t1:
            utm_floors.append(3.70 if not allow_low_hnr else 3.60)
            utm_ws.append(22.0)
            ec2_ws.append(13.0)
        elif i < t2:
            utm_floors.append(3.78 if not allow_low_hnr else 3.68)
            utm_ws.append(34.0)
            ec2_ws.append(11.8)
        else:
            utm_floors.append(3.86 if not allow_low_hnr else 3.76)
            utm_ws.append(50.0)
            ec2_ws.append(10.4)
    utm_floor_vec = torch.tensor(utm_floors, device=dev, dtype=torch.float32)
    utm_w_vec = torch.tensor(utm_ws, device=dev, dtype=torch.float32)
    ec2_w_vec = torch.tensor(ec2_ws, device=dev, dtype=torch.float32)

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    w4_param = torch.tensor(w4_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    v9_param = torch.tensor(v9_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [z_param], "lr": lr},
        {"params": [bm_param], "lr": lr * 0.14},
        {"params": [w4_param], "lr": lr * 0.14},
        {"params": [v9_param], "lr": lr * 0.45},
    ])

    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    # Mild shrinkage toward neutral for chestSubharm & roughnessDelta so smooth voices stay pure
    v9_prior_w = torch.tensor(
        [0.10, 0.10, 0.08, 0.08, 0.08, 0.28, 0.05, 0.06, 0.07, 0.06, 0.07, 0.08, 0.24 if not allow_low_hnr else 0.10, 0.06],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()
    best_w4 = w4_param.detach().clone()
    best_v9 = v9_param.detach().clone()

    w_mel = 0.12 if has_channel_color else 0.28
    w_bnd = 0.10 if has_channel_color else 0.22
    w_src = 0.18 if est_reverb > 0.35 else 0.30

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.14 * scale_lr
        opt.param_groups[2]["lr"] = lr * 0.14 * scale_lr
        opt.param_groups[3]["lr"] = lr * 0.45 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_hz, fw_hi_m, fw_lo_f, female_w=0.28, male_w=0.30)
        w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
        v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
        v9_norm = v9_eff / v9_sc

        preds = [m(u_eff, bm_eff, w4_eff, v9_norm) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.55 * utm_s.std(0)

        l_sv = 3.4 * (1.0 - cos_sv)
        l_ec2 = (ec2_w_vec * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.0 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.35 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = utm_w_vec * F.relu(utm_floor_vec - utm_pess).pow(2)
        l_prior = 0.008 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.014 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
        l_w4 = 0.12 * (w4_eff[:, 0] ** 2 + w4_eff[:, 1] ** 2) + 0.04 * (w4_eff[:, 2] ** 2) + 0.025 * (w4_eff[:, 3] ** 2)
        l_v9 = (v9_prior_w * (v9_norm ** 2)).mean(-1)
        if sex == "female":
            l_bm_f = 0.08 * F.relu(0.84 - bm_eff[:, 0]).pow(2)
        else:
            l_bm_f = 0.25 * (bm_eff[:, 0] ** 2)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def + l_w4 + l_v9 + l_bm_f
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
            best_w4 = torch.where(imp[:, None], w4_eff, best_w4)
            best_v9 = torch.where(imp[:, None], v9_eff, best_v9)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    def _decode_idx(idx: int) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray]:
        u_o = best_u[idx].cpu().numpy().astype(np.float64)
        bm_v = best_bm[idx].cpu().numpy()
        w4_o = best_w4[idx].cpu().numpy().astype(np.float64)
        v9_o = best_v9[idx].cpu().numpy().astype(np.float64)
        fw_o, cw_o = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_o < 0.02:
            bm_o: Any = "male"
        elif sex == "female" and abs(fw_o - 1.0) < 0.02 and cw_o < 0.02:
            bm_o = "female"
        else:
            bm_o = {"female": fw_o, "child": cw_o}
        return u_o, bm_o, w4_o, v9_o

    with torch.inference_mode():
        bi_ec2 = int(torch.argmin(best_loss[:t1]).item())
        bi_bal = t1 + int(torch.argmin(best_loss[t1:t2]).item())
        bi_cln = t2 + int(torch.argmin(best_loss[t2:]).item())
        seeds_out = [_decode_idx(bi_ec2), _decode_idx(bi_bal), _decode_idx(bi_cln)]
        v9_norm_b = best_v9[bi_bal : bi_bal + 1] / v9_sc
        pb = [m(best_u[bi_bal : bi_bal + 1], best_bm[bi_bal : bi_bal + 1], best_w4[bi_bal : bi_bal + 1], v9_norm_b) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": seeds_out[1][1],
            "opt_wide4": [round(float(x), 3) for x in seeds_out[1][2]],
            "opt_v9": [round(float(x), 3) for x in seeds_out[1][3]],
        }
    return seeds_out, diag


def online_adapted_128d_refine(
    v12_ckpt_path: Path,
    targets: list[TargetCache],
    sex: str,
    f0_center_hz: float,
    init_history: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, dict[str, Any]]],
    best_tuple: tuple[np.ndarray, Any, np.ndarray, np.ndarray, dict[str, Any]],
    *,
    eval_batch_fn: Callable[[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray]], str], list[dict[str, Any]]],
    stock_ec2_emb: np.ndarray | None = None,
    stock_sim_o_emb: np.ndarray | None = None,
    tgt_sim_o_emb: np.ndarray | None = None,
    stock_utmos_ref: float | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    allow_low_hnr: bool = False,
    n_rounds: int = 4,
    pop_per_round: int = 12,
    adam_steps: int = 85,
    device: str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, dict[str, Any], list[tuple[np.ndarray, Any, np.ndarray, np.ndarray]]]:
    """Online Local-Residual-Adapted 128D Surrogate Trust-Region Optimizer (u_108 + BodyMix + wide_4 + v9_14).

    Eliminates surrogate-to-FDTD bias locally via exact GPU ridge residual modeling across all 128D,
    steers away from UTMOS-degrading area_cav distortions, keeps BodyMix clean using P0 fold decoupling,
    and constructs a UTMOS-guarded Top-4 Model-Soup Barycenter.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v12_cached(v12_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        bu, bbm, bw4, bv9, bsc = best_tuple
        return bu.copy(), bbm, bw4.copy(), bv9.copy(), dict(bsc), [(bu.copy(), bbm, bw4.copy(), bv9.copy())]

    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    f0_lo_hz = max(specs[0].lo, f0_center_hz * 0.985)
    f0_hi_hz = min(specs[0].hi, f0_center_hz * 1.015)
    z_f0_lo = float(u_to_z(np.array([specs[0].encode(f0_lo_hz)]))[0])
    z_f0_hi = float(u_to_z(np.array([specs[0].encode(f0_hi_hz)]))[0])
    active_np[0] = 1.0
    mask_t = torch.from_numpy(active_np).to(dev)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)

    fw_hi_m = 0.05 if f0_center_hz < 105.0 else 0.16
    fw_lo_f = 0.72
    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]

    tgt_ec2_perp: torch.Tensor | None = None
    if has_ec2 and stock_ec2_emb is not None:
        ec_np = feat["ec2"].astype(np.float64)
        se_np = np.asarray(stock_ec2_emb, dtype=np.float64)
        perp = ec_np - float(np.dot(ec_np, se_np)) * se_np
        pn = float(np.linalg.norm(perp))
        if pn > 0.15:
            tgt_ec2_perp = torch.from_numpy((perp / pn).astype(np.float32)).to(dev)[None, :]

    tgt_sim_o_t: torch.Tensor | None = None
    tgt_sim_o_perp: torch.Tensor | None = None
    if tgt_sim_o_emb is not None and float(np.linalg.norm(tgt_sim_o_emb)) > 1e-3:
        so_np = np.asarray(tgt_sim_o_emb, dtype=np.float64)
        so_np = so_np / max(float(np.linalg.norm(so_np)), 1e-8)
        tgt_sim_o_t = torch.from_numpy(so_np.astype(np.float32)).to(dev)[None, :]
        if stock_sim_o_emb is not None:
            ss_np = np.asarray(stock_sim_o_emb, dtype=np.float64)
            s_perp = so_np - float(np.dot(so_np, ss_np)) * ss_np
            spn = float(np.linalg.norm(s_perp))
            if spn > 0.15:
                tgt_sim_o_perp = torch.from_numpy((s_perp / spn).astype(np.float32)).to(dev)[None, :]

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)

    u_def = default_u(sex, include_f0=True)
    u_def[0] = specs[0].encode(f0_center_hz)
    z_def_t = torch.tensor(u_to_z(u_def), device=dev, dtype=torch.float32)

    best_u, best_bm, best_w4, best_v9, best_sc = (
        best_tuple[0].copy(),
        best_tuple[1],
        best_tuple[2].copy(),
        best_tuple[3].copy(),
        dict(best_tuple[4]),
    )
    history: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, dict[str, Any]]] = list(init_history)
    snapshots: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray]] = [
        (best_u.copy(), best_bm, best_w4.copy(), best_v9.copy())
    ]

    w4_scale = np.array([0.08, 0.08, 0.24, 0.30], dtype=np.float32)
    dim_x = 128

    def _pack_128(u_v: np.ndarray, bm_o: Any, w4_v: np.ndarray, v9_v: np.ndarray) -> np.ndarray:
        fw, cw = _bm_to_vec(bm_o, sex)
        return np.concatenate([
            u_v.astype(np.float32),
            np.array([fw, cw], dtype=np.float32),
            (w4_v.astype(np.float32) / w4_scale),
            encode_v9_ext_norm(v9_v),
        ])

    def _decode_bm(fw_v: float, cw_v: float) -> Any:
        if sex == "male":
            fw_c = round(float(np.clip(fw_v, 0.0, fw_hi_m)), 3)
            return None if fw_c < 0.02 else {"female": fw_c, "child": 0.0}
        cw_c = round(float(np.clip(cw_v, 0.0, 0.14)), 3)
        fw_c = round(float(np.clip(fw_v, fw_lo_f, 1.0 - cw_c)), 3)
        return None if (abs(fw_c - 1.0) < 0.02 and cw_c < 0.02) else {"female": fw_c, "child": cw_c}

    # Balanced high-UTMOS guardrail anchored to stock naturalness without freezing probe optimization
    s_ref = stock_utmos_ref or 3.78
    base_utm_fl = min(3.84, max(3.58 if allow_low_hnr else 3.68, s_ref - 0.05))
    rng = np.random.default_rng(202612)
    trust_scale = 1.0
    v9_prior_w = torch.tensor(
        [0.06, 0.06, 0.05, 0.05, 0.05, 0.24, 0.04, 0.05, 0.06, 0.05, 0.06, 0.06, 0.20 if not allow_low_hnr else 0.08, 0.05],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    for ri in range(n_rounds):
        valid_h = [h for h in history if h[4].get("ec2_emb") is not None and h[4].get("sv_emb") is not None]
        if len(valid_h) < 4:
            break

        X_np = np.stack([_pack_128(h[0], h[1], h[2], h[3]) for h in valid_h], axis=0)
        u_h_t = torch.from_numpy(np.stack([h[0].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        bm_h_t = torch.from_numpy(np.stack([np.array(_bm_to_vec(h[1], sex), dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        w4_h_t = torch.from_numpy(np.stack([h[2].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        v9n_h_t = torch.from_numpy(np.stack([encode_v9_ext_norm(h[3]) for h in valid_h], axis=0)).to(dev)

        E_real_t = torch.from_numpy(np.stack([np.asarray(h[4]["ec2_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        S_real_t = torch.from_numpy(np.stack([np.asarray(h[4]["sv_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        U_real_t = torch.tensor([float(h[4].get("utmos", 3.68)) for h in valid_h], device=dev, dtype=torch.float32)
        losses_h = np.array([float(h[4]["loss"]) for h in valid_h], dtype=np.float64)

        with torch.no_grad():
            hp = [m(u_h_t, bm_h_t, w4_h_t, v9n_h_t) for m in models]
            E0_t = F.normalize(torch.stack([p["ec2"] for p in hp], 0).mean(0), dim=-1)
            S0_t = F.normalize(torch.stack([p["sv"] for p in hp], 0).mean(0), dim=-1)
            U0_t = torch.stack([p["utmos"] for p in hp], 0).mean(0)

            x_best_np = _pack_128(best_u, best_bm, best_w4, best_v9)
            x_best_t = torch.from_numpy(x_best_np).to(dev)
            dX_t = torch.from_numpy(X_np - x_best_np[None, :]).to(dev)
            dist2 = (dX_t ** 2).sum(dim=-1)
            rank_order = np.argsort(losses_h)
            perf_w = np.ones(len(valid_h), dtype=np.float32)
            for rk_pos, idx_r in enumerate(rank_order[: min(8, len(valid_h))]):
                perf_w[idx_r] = 2.6 if rk_pos == 0 else (1.8 if rk_pos < 4 else 1.3)
            w_loc = torch.exp(-dist2 / 5.5) * torch.from_numpy(perf_w).to(dev)
            w_loc = w_loc / w_loc.mean().clamp_min(1e-6)

            ones = torch.ones((len(valid_h), 1), device=dev, dtype=torch.float32)
            Xa = torch.cat([ones, dX_t], dim=-1)  # [M, 129]
            Xw = Xa * w_loc[:, None]
            lam_slope = (
                max(6.5, 10.5 - 0.04 * len(valid_h))
                if has_channel_color
                else max(2.2, 6.0 - 0.055 * len(valid_h))
            )
            reg = torch.full((dim_x + 1,), lam_slope, device=dev, dtype=torch.float32)
            reg[0] = 0.05
            A_sys = Xw.T @ Xa + torch.diag(reg)

            sol_E = torch.linalg.solve(A_sys, Xw.T @ (E_real_t - E0_t))
            sol_S = torch.linalg.solve(A_sys, Xw.T @ (S_real_t - S0_t))
            sol_U = torch.linalg.solve(A_sys, Xw.T @ (U_real_t - U0_t)[:, None]).squeeze(-1)

            b_ec2, W_ec2 = sol_E[0:1, :], sol_E[1:, :]
            b_sv, W_sv = sol_S[0:1, :], sol_S[1:, :]
            b_utm, w_utm = sol_U[0], sol_U[1:]

            # Online local linear model directly for Seed-TTS-Eval WavLM-Large-SV (SIM-o, 256D)
            # Strong ridge prevents 128D linear extrapolation noise without a global SIM-o prior.
            has_simo_h = tgt_sim_o_t is not None and all(h[4].get("sim_o_emb") is not None for h in valid_h)
            if has_simo_h:
                SimO_real_t = torch.from_numpy(
                    np.stack([np.asarray(h[4]["sim_o_emb"], dtype=np.float32) for h in valid_h], axis=0)
                ).to(dev)
                lam_so = max(24.0, 38.0 - 0.15 * len(valid_h))
                reg_so = torch.full((dim_x + 1,), lam_so, device=dev, dtype=torch.float32)
                reg_so[0] = 0.06
                A_so = Xw.T @ Xa + torch.diag(reg_so)
                sol_SO = torch.linalg.solve(A_so, Xw.T @ SimO_real_t)
                b_simo, W_simo = sol_SO[0:1, :], sol_SO[1:, :]
            else:
                b_simo = W_simo = None

        top_inc_idx = list(np.argsort(losses_h)[: min(4, len(valid_h))])
        z_best_np = u_to_z(best_u)
        z0_list, bm0_list, w40_list, v90_list = [], [], [], []
        tr_grid = [0.03, 0.08, 0.18, 0.34]
        utm_fl_list, utm_w_list, tr_w_list, ec2_w_list = [], [], [], []
        for ci in range(pop_per_round):
            src_h = valid_h[top_inc_idx[ci % len(top_inc_idx)]] if ci < 4 else (best_u, best_bm, best_w4, best_v9, best_sc)
            zb = u_to_z(src_h[0])
            fwb, cwb = _bm_to_vec(src_h[1], sex)
            w4b = src_h[2].copy()
            v9b = src_h[3].copy()
            noise_s = (0.0 if ci == 0 else (0.14 if ci < 4 else (0.24 if ci < 8 else 0.34))) * trust_scale
            z_try = zb + rng.normal(0.0, noise_s, size=d) * active_np
            z_try[0] = float(np.clip(z_try[0], z_f0_lo, z_f0_hi))
            z0_list.append(np.clip(z_try, -3.4, 3.4))
            bm0_list.append(np.array([
                fwb + rng.normal(0.0, (0.045 if ci >= 8 else 0.03) * trust_scale if ci > 0 else 0.0),
                cwb + (rng.normal(0.0, 0.015) if (sex == "female" and ci > 0) else 0.0),
            ], dtype=np.float32))
            w40_list.append((w4b + rng.normal(0.0, (0.038 if ci >= 8 else 0.025) * trust_scale if ci > 0 else 0.0, size=4)).astype(np.float32))
            v9_j = v9b + (rng.normal(0.0, (0.24 if ci >= 8 else 0.16) * trust_scale, size=V9_EXT_DIM) * V9_EXT_SCALES if ci > 0 else 0.0)
            v90_list.append(v9_j.astype(np.float32))

            tr_w = tr_grid[ci % len(tr_grid)] / max(trust_scale, 0.65)
            style = ci % 3
            if style == 0:    # Max-EC2
                utm_fl_list.append(base_utm_fl - 0.04)
                utm_w_list.append(26.0)
                ec2_w_list.append(14.0)
            elif style == 1:  # Balanced
                utm_fl_list.append(base_utm_fl + 0.02)
                utm_w_list.append(40.0)
                ec2_w_list.append(12.4)
            else:             # High-UTMOS clean Pareto
                utm_fl_list.append(base_utm_fl + 0.08)
                utm_w_list.append(58.0)
                ec2_w_list.append(10.8)
            tr_w_list.append(tr_w)

        z_param = torch.tensor(np.stack(z0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        bm_param = torch.tensor(np.stack(bm0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        w4_param = torch.tensor(np.stack(w40_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        v9_param = torch.tensor(np.stack(v90_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        z_fixed_row = torch.tensor(z_best_np, device=dev, dtype=torch.float32)[None, :]
        w4_scale_t = torch.from_numpy(w4_scale).to(dev)[None, :]

        utm_fl_t = torch.tensor(utm_fl_list, device=dev, dtype=torch.float32)
        utm_w_t = torch.tensor(utm_w_list, device=dev, dtype=torch.float32)
        tr_w_t = torch.tensor(tr_w_list, device=dev, dtype=torch.float32)
        ec2_w_t = torch.tensor(ec2_w_list, device=dev, dtype=torch.float32)

        lr_base = 0.052 * trust_scale
        opt = torch.optim.Adam([
            {"params": [z_param], "lr": lr_base},
            {"params": [bm_param], "lr": lr_base * 0.14},
            {"params": [w4_param], "lr": lr_base * 0.16},
            {"params": [v9_param], "lr": lr_base * 0.42},
        ])

        best_p_loss = torch.full((pop_per_round,), float("inf"), device=dev)
        best_p_u = torch.sigmoid(z_param.detach())
        best_p_bm = bm_param.detach().clone()
        best_p_w4 = w4_param.detach().clone()
        best_p_v9 = v9_param.detach().clone()

        for st in range(adam_steps):
            frac = st / max(adam_steps - 1, 1)
            sc_lr = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = lr_base * sc_lr
            opt.param_groups[1]["lr"] = lr_base * 0.14 * sc_lr
            opt.param_groups[2]["lr"] = lr_base * 0.16 * sc_lr
            opt.param_groups[3]["lr"] = lr_base * 0.42 * sc_lr

            z_clamped = z_param.clamp(-3.5, 3.5)
            z_f0_c = z_clamped[:, 0:1].clamp(z_f0_lo, z_f0_hi)
            z_body = torch.cat([z_f0_c, z_clamped[:, 1:]], dim=-1)
            z_eff = z_fixed_row * (1.0 - mask_t[None, :]) + z_body * mask_t[None, :]
            u_eff = torch.sigmoid(z_eff)

            bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_center_hz, fw_hi_m, fw_lo_f, female_w=0.24, male_w=0.26)
            w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
            v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
            v9n_eff = v9_eff / v9_sc

            preds = [m(u_eff, bm_eff, w4_eff, v9n_eff) for m in models]
            ec2_s = torch.stack([p["ec2"] for p in preds], 0)
            sv_s = torch.stack([p["sv"] for p in preds], 0)
            utm_s = torch.stack([p["utmos"] for p in preds], 0)
            lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)

            ec2_0 = F.normalize(ec2_s.mean(0), dim=-1)
            sv_0 = F.normalize(sv_s.mean(0), dim=-1)
            utm_0 = utm_s.mean(0)
            ec2_unc = (1.0 - (ec2_s * ec2_0[None, :, :]).sum(-1)).mean(0)

            x_cur = torch.cat([u_eff, bm_eff, w4_eff / w4_scale_t, v9n_eff], dim=-1)
            dx_cur = x_cur - x_best_t[None, :]
            dx_cap = torch.tanh(dx_cur / 0.85) * 0.85

            ec2_hat = F.normalize(ec2_0 + b_ec2 + dx_cap @ W_ec2, dim=-1)
            sv_hat = F.normalize(sv_0 + b_sv + dx_cap @ W_sv, dim=-1)
            utm_hat = utm_0 - 0.35 * utm_s.std(0) + b_utm + (dx_cap @ w_utm)

            cos_sv = (sv_hat * tgt_sv).sum(-1)
            cos_ec2 = (ec2_hat * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
            ec2_obj = (0.84 * cos_ec2 + 0.16 * (ec2_hat * tgt_ec2_perp).sum(-1)) if tgt_ec2_perp is not None else cos_ec2

            if b_simo is not None and W_simo is not None and tgt_sim_o_t is not None:
                simo_hat = F.normalize(b_simo + dx_cap @ W_simo, dim=-1)
                cos_simo = (simo_hat * tgt_sim_o_t).sum(-1)
                simo_obj = (0.84 * cos_simo + 0.16 * (simo_hat * tgt_sim_o_perp).sum(-1)) if tgt_sim_o_perp is not None else cos_simo
                l_simo = ec2_w_t * 0.55 * (1.0 - simo_obj)
                l_ec2 = (ec2_w_t * 0.75 * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
                l_sv = 2.6 * (1.0 - cos_sv)
            else:
                l_simo = torch.zeros_like(cos_sv)
                l_ec2 = (ec2_w_t * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
                l_sv = 4.6 * (1.0 - cos_sv)
            l_lpc = (0.35 if has_channel_color else 0.75) * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
            l_unc = 7.5 * ec2_unc
            u_drop = F.relu(utm_fl_t - utm_hat)
            l_utm = 5.5 * u_drop + utm_w_t * u_drop.pow(2)
            l_tr = tr_w_t * (dx_cur ** 2).mean(-1) * 14.0
            l_def = 0.011 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
            l_v9 = 0.08 * (v9_prior_w * (v9n_eff ** 2)).mean(-1)

            per_loss = l_simo + l_ec2 + l_sv + l_lpc + l_unc + l_utm + l_tr + l_def + l_v9
            with torch.no_grad():
                imp = per_loss < best_p_loss
                best_p_loss = torch.where(imp, per_loss, best_p_loss)
                best_p_u = torch.where(imp[:, None], u_eff, best_p_u)
                best_p_bm = torch.where(imp[:, None], bm_eff, best_p_bm)
                best_p_w4 = torch.where(imp[:, None], w4_eff, best_p_w4)
                best_p_v9 = torch.where(imp[:, None], v9_eff, best_p_v9)
            opt.zero_grad()
            per_loss.sum().backward()
            opt.step()

        cand_tuples: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray]] = []
        u_sol = best_p_u.detach().cpu().numpy().astype(np.float64)
        bm_sol = best_p_bm.detach().cpu().numpy()
        w4_sol = best_p_w4.detach().cpu().numpy().astype(np.float64)
        v9_sol = best_p_v9.detach().cpu().numpy().astype(np.float64)
        for ci in range(pop_per_round):
            cand_tuples.append((u_sol[ci], _decode_bm(float(bm_sol[ci, 0]), float(bm_sol[ci, 1])), w4_sol[ci], v9_sol[ci]))

        scs = eval_batch_fn(cand_tuples, f"adapt128_r{ri}")
        improved = False
        for (uc, bmc, w4c, v9c), sc in zip(cand_tuples, scs):
            history.append((uc.copy(), bmc, w4c.copy(), v9c.copy(), dict(sc)))
            if float(sc["loss"]) < float(best_sc["loss"]):
                best_u = uc.copy()
                best_bm = bmc
                best_w4 = w4c.copy()
                best_v9 = v9c.copy()
                best_sc = dict(sc)
                improved = True

        snapshots.append((best_u.copy(), best_bm, best_w4.copy(), best_v9.copy()))
        trust_scale = min(1.30, trust_scale * 1.08) if improved else max(0.65, trust_scale * 0.78)

    # UTMOS-Guarded Top-4 Model-Soup Barycenter (boosts held-out EC2 + keeps high UTMOS!)
    if len(history) >= 4:
        ord_by_loss = list(np.argsort([float(h[4]["loss"]) for h in history]))
        top_u_ref = max(float(history[i][4].get("utmos", 3.65)) for i in ord_by_loss[: min(8, len(ord_by_loss))])
        min_utm_soup = max(3.60 if not allow_low_hnr else 3.52, min(base_utm_fl, top_u_ref - 0.10))
        clean_ord = [i for i in ord_by_loss if float(history[i][4].get("utmos", 3.65)) >= min_utm_soup][:4]
        ord_use = clean_ord if len(clean_ord) >= 3 else ord_by_loss[:4]
        ls_top = np.array([float(history[i][4]["loss"]) for i in ord_use], dtype=np.float64)
        w_soup = np.exp(-2.2 * (ls_top - ls_top[0]))
        w_soup /= float(np.sum(w_soup))
        soup_u = sum(float(w_soup[k]) * history[ord_use[k]][0] for k in range(len(ord_use)))
        soup_w4 = sum(float(w_soup[k]) * history[ord_use[k]][2] for k in range(len(ord_use)))
        soup_v9 = sum(float(w_soup[k]) * history[ord_use[k]][3] for k in range(len(ord_use)))
        fw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[0] for k in range(len(ord_use)))
        cw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[1] for k in range(len(ord_use)))
        soup_bm = _decode_bm(fw_s, cw_s)
        snapshots.append((soup_u.copy(), soup_bm, soup_w4.copy(), soup_v9.copy()))

    return best_u, best_bm, best_w4, best_v9, best_sc, snapshots


def surrogate_v13_optimize_joint(
    v13_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    allow_low_hnr: bool = False,
    extra_seeds_u: list[np.ndarray] | None = None,
    steps: int = 190,
    n_restarts: int = 12,
    lr: float = 0.055,
    device: str | None = None,
) -> tuple[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    """Jointly optimize ALL 140D `(u_108, bm_2, wide_4, v9_14, f1_12)` on `surrogate_v13.pt`."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v13_cached(v13_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    z14 = np.zeros(V9_EXT_DIM, dtype=np.float64)
    z12 = np.zeros(F1_EXT_DIM, dtype=np.float64)
    if int(ckpt["u_dim"]) != d:
        return [(u_anchor.copy(), sex, np.zeros(4, dtype=np.float64), z14, z12)], {
            "pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.78
        }

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1408)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 3)]
        seeds_z.append(base_z + rng.normal(0.0, 0.40, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    fw_hi_m = 0.05 if f0_hz < 105.0 else 0.16
    fw_lo_f = 0.56
    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    w4_0_np = np.zeros((n_restarts, 4), dtype=np.float32)
    v9_0_np = np.zeros((n_restarts, V9_EXT_DIM), dtype=np.float32)
    f1_0_np = np.zeros((n_restarts, F1_EXT_DIM), dtype=np.float32)
    f1_prior_vec = np.array([-0.14, 0.18, 0.20, 0.78, -0.06, 0.20, 0.10, -0.12, -0.12, 0.0, 0.0, 0.0], dtype=np.float32)
    for ri in range(n_restarts):
        if sex == "male":
            fw_c = min(fw0, fw_hi_m) if (ri % 3 == 0) else (0.0 if ri % 3 == 1 else min(0.10, fw_hi_m))
            bm0_np[ri] = [fw_c, 0.0]
        else:
            if ri % 3 == 0:
                bm0_np[ri] = [max(fw_lo_f, fw0), cw0]
            elif ri % 3 == 1:
                bm0_np[ri] = [1.0, 0.0]
            else:
                bm0_np[ri] = [0.88, 0.0]
        if sex == "male" and f0_hz < 102.0 and ri % 2 == 1:
            w4_0_np[ri] = [0.04, 0.03, -0.18, 0.14]
            v9_0_np[ri, 2] = 0.22
            v9_0_np[ri, 4] = -0.25
        elif ri % 2 == 1:
            w4_0_np[ri] = [0.0, 0.0, 0.0, 0.12]
        v9_0_np[ri, 6] = -0.18 if ri % 2 == 0 else -0.08
        if ri % 3 == 0:
            f1_0_np[ri] = f1_prior_vec
        elif ri % 3 == 2:
            f1_0_np[ri] = 0.55 * f1_prior_vec

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa

    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    t1 = max(1, n_restarts // 3)
    t2 = max(t1 + 1, (2 * n_restarts) // 3)
    utm_floors, utm_ws, ec2_ws = [], [], []
    for i in range(n_restarts):
        if i < t1:
            utm_floors.append(3.70 if not allow_low_hnr else 3.60)
            utm_ws.append(22.0)
            ec2_ws.append(13.2)
        elif i < t2:
            utm_floors.append(3.78 if not allow_low_hnr else 3.68)
            utm_ws.append(34.0)
            ec2_ws.append(12.0)
        else:
            utm_floors.append(3.86 if not allow_low_hnr else 3.76)
            utm_ws.append(50.0)
            ec2_ws.append(10.6)
    utm_floor_vec = torch.tensor(utm_floors, device=dev, dtype=torch.float32)
    utm_w_vec = torch.tensor(utm_ws, device=dev, dtype=torch.float32)
    ec2_w_vec = torch.tensor(ec2_ws, device=dev, dtype=torch.float32)

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    w4_param = torch.tensor(w4_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    v9_param = torch.tensor(v9_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    f1_param = torch.tensor(f1_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [z_param], "lr": lr},
        {"params": [bm_param], "lr": lr * 0.14},
        {"params": [w4_param], "lr": lr * 0.16},
        {"params": [v9_param], "lr": lr * 0.45},
        {"params": [f1_param], "lr": lr * 0.50},
    ])

    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    f1_lo = 0.45 * torch.tensor([b[0] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    f1_hi = 0.45 * torch.tensor([b[1] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    f1_sc = torch.from_numpy(F1_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    v9_prior_w = torch.tensor(
        [0.10, 0.10, 0.08, 0.08, 0.08, 0.28, 0.04, 0.06, 0.07, 0.06, 0.07, 0.08, 0.24 if not allow_low_hnr else 0.10, 0.06],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()
    best_w4 = w4_param.detach().clone()
    best_v9 = v9_param.detach().clone()
    best_f1 = f1_param.detach().clone()

    w_mel = 0.12 if has_channel_color else 0.28
    w_bnd = 0.10 if has_channel_color else 0.22
    w_src = 0.18 if est_reverb > 0.35 else 0.30

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.14 * scale_lr
        opt.param_groups[2]["lr"] = lr * 0.16 * scale_lr
        opt.param_groups[3]["lr"] = lr * 0.45 * scale_lr
        opt.param_groups[4]["lr"] = lr * 0.50 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_hz, fw_hi_m, fw_lo_f, female_w=0.28, male_w=0.30)
        w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
        v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
        f1_eff = torch.clamp(f1_param, f1_lo, f1_hi)
        v9_norm = v9_eff / v9_sc
        f1_norm = f1_eff / f1_sc

        preds = [m(u_eff, bm_eff, w4_eff, v9_norm, f1_norm) for m in models]
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.55 * utm_s.std(0)

        l_sv = 3.5 * (1.0 - cos_sv)
        l_ec2 = (ec2_w_vec * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_unc = 9.0 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.45 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.45 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.55 * (dyn_m - tgt_dyn).abs().mean(-1)
        l_utm = utm_w_vec * F.relu(utm_floor_vec - utm_pess).pow(2)
        l_prior = 0.008 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.014 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
        l_w4 = 0.12 * (w4_eff[:, 0] ** 2 + w4_eff[:, 1] ** 2) + 0.04 * (w4_eff[:, 2] ** 2) + 0.025 * (w4_eff[:, 3] ** 2)
        l_v9 = (v9_prior_w * (v9_norm ** 2)).mean(-1)
        l_f1 = 0.045 * (f1_norm ** 2).mean(-1)
        if sex == "female":
            l_bm_f = 0.08 * F.relu(0.84 - bm_eff[:, 0]).pow(2)
        else:
            l_bm_f = 0.25 * (bm_eff[:, 0] ** 2)

        per_loss = l_sv + l_ec2 + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def + l_w4 + l_v9 + l_f1 + l_bm_f
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
            best_w4 = torch.where(imp[:, None], w4_eff, best_w4)
            best_v9 = torch.where(imp[:, None], v9_eff, best_v9)
            best_f1 = torch.where(imp[:, None], f1_eff, best_f1)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    def _decode_idx(idx: int) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]:
        u_o = best_u[idx].cpu().numpy().astype(np.float64)
        bm_v = best_bm[idx].cpu().numpy()
        w4_o = best_w4[idx].cpu().numpy().astype(np.float64)
        v9_o = best_v9[idx].cpu().numpy().astype(np.float64)
        f1_o = best_f1[idx].cpu().numpy().astype(np.float64)
        fw_o, cw_o = round(float(bm_v[0]), 3), round(float(bm_v[1]), 3)
        if sex == "male" and fw_o < 0.02:
            bm_o: Any = "male"
        elif sex == "female" and abs(fw_o - 1.0) < 0.02 and cw_o < 0.02:
            bm_o = "female"
        else:
            bm_o = {"female": fw_o, "child": cw_o}
        return u_o, bm_o, w4_o, v9_o, f1_o

    with torch.inference_mode():
        bi_ec2 = int(torch.argmin(best_loss[:t1]).item())
        bi_bal = t1 + int(torch.argmin(best_loss[t1:t2]).item())
        bi_cln = t2 + int(torch.argmin(best_loss[t2:]).item())
        seeds_out = [_decode_idx(bi_ec2), _decode_idx(bi_bal), _decode_idx(bi_cln)]
        pb = [
            m(
                best_u[bi_bal : bi_bal + 1],
                best_bm[bi_bal : bi_bal + 1],
                best_w4[bi_bal : bi_bal + 1],
                best_v9[bi_bal : bi_bal + 1] / v9_sc,
                best_f1[bi_bal : bi_bal + 1] / f1_sc,
            )
            for m in models
        ]
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": seeds_out[1][1],
            "opt_wide4": [round(float(x), 3) for x in seeds_out[1][2]],
            "opt_v9": [round(float(x), 3) for x in seeds_out[1][3]],
            "opt_f1": [round(float(x), 3) for x in seeds_out[1][4]],
        }
    return seeds_out, diag


def online_adapted_140d_refine(
    v13_ckpt_path: Path,
    targets: list[TargetCache],
    sex: str,
    f0_center_hz: float,
    init_history: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]],
    best_tuple: tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]],
    *,
    eval_batch_fn: Callable[[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]], str], list[dict[str, Any]]],
    stock_ec2_emb: np.ndarray | None = None,
    stock_sim_o_emb: np.ndarray | None = None,
    tgt_sim_o_emb: np.ndarray | None = None,
    stock_utmos_ref: float | None = None,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    allow_low_hnr: bool = False,
    n_rounds: int = 4,
    pop_per_round: int = 12,
    adam_steps: int = 85,
    device: str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]]]:
    """Online Local-Residual-Adapted 140D Surrogate Trust-Region Optimizer (u_108 + bm_2 + wide_4 + v9_14 + f1_12)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v13_cached(v13_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        bu, bbm, bw4, bv9, bf1, bsc = best_tuple
        return bu.copy(), bbm, bw4.copy(), bv9.copy(), bf1.copy(), dict(bsc), [(bu.copy(), bbm, bw4.copy(), bv9.copy(), bf1.copy())]

    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    f0_lo_hz = max(specs[0].lo, f0_center_hz * 0.985)
    f0_hi_hz = min(specs[0].hi, f0_center_hz * 1.015)
    z_f0_lo = float(u_to_z(np.array([specs[0].encode(f0_lo_hz)]))[0])
    z_f0_hi = float(u_to_z(np.array([specs[0].encode(f0_hi_hz)]))[0])
    active_np[0] = 1.0
    mask_t = torch.from_numpy(active_np).to(dev)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)

    fw_hi_m = 0.05 if f0_center_hz < 105.0 else 0.16
    fw_lo_f = 0.72
    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    f1_lo = 0.45 * torch.tensor([b[0] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    f1_hi = 0.45 * torch.tensor([b[1] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    f1_sc = torch.from_numpy(F1_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]

    tgt_ec2_perp: torch.Tensor | None = None
    if has_ec2 and stock_ec2_emb is not None:
        ec_np = feat["ec2"].astype(np.float64)
        se_np = np.asarray(stock_ec2_emb, dtype=np.float64)
        perp = ec_np - float(np.dot(ec_np, se_np)) * se_np
        pn = float(np.linalg.norm(perp))
        if pn > 0.15:
            tgt_ec2_perp = torch.from_numpy((perp / pn).astype(np.float32)).to(dev)[None, :]

    tgt_sim_o_t: torch.Tensor | None = None
    tgt_sim_o_perp: torch.Tensor | None = None
    if tgt_sim_o_emb is not None and float(np.linalg.norm(tgt_sim_o_emb)) > 1e-3:
        so_np = np.asarray(tgt_sim_o_emb, dtype=np.float64)
        so_np = so_np / max(float(np.linalg.norm(so_np)), 1e-8)
        tgt_sim_o_t = torch.from_numpy(so_np.astype(np.float32)).to(dev)[None, :]
        if stock_sim_o_emb is not None:
            ss_np = np.asarray(stock_sim_o_emb, dtype=np.float64)
            s_perp = so_np - float(np.dot(so_np, ss_np)) * ss_np
            spn = float(np.linalg.norm(s_perp))
            if spn > 0.15:
                tgt_sim_o_perp = torch.from_numpy((s_perp / spn).astype(np.float32)).to(dev)[None, :]

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)

    u_def = default_u(sex, include_f0=True)
    u_def[0] = specs[0].encode(f0_center_hz)
    z_def_t = torch.tensor(u_to_z(u_def), device=dev, dtype=torch.float32)

    best_u, best_bm, best_w4, best_v9, best_f1, best_sc = (
        best_tuple[0].copy(),
        best_tuple[1],
        best_tuple[2].copy(),
        best_tuple[3].copy(),
        best_tuple[4].copy(),
        dict(best_tuple[5]),
    )
    history: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = list(init_history)
    snapshots: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]] = [
        (best_u.copy(), best_bm, best_w4.copy(), best_v9.copy(), best_f1.copy())
    ]

    w4_scale = np.array([0.08, 0.08, 0.24, 0.30], dtype=np.float32)
    dim_x = 140

    def _pack_140(u_v: np.ndarray, bm_o: Any, w4_v: np.ndarray, v9_v: np.ndarray, f1_v: np.ndarray) -> np.ndarray:
        fw, cw = _bm_to_vec(bm_o, sex)
        return np.concatenate([
            u_v.astype(np.float32),
            np.array([fw, cw], dtype=np.float32),
            (w4_v.astype(np.float32) / w4_scale),
            encode_v9_ext_norm(v9_v),
            encode_f1_ext_norm(f1_v),
        ])

    def _decode_bm(fw_v: float, cw_v: float) -> Any:
        if sex == "male":
            fw_c = round(float(np.clip(fw_v, 0.0, fw_hi_m)), 3)
            return None if fw_c < 0.02 else {"female": fw_c, "child": 0.0}
        cw_c = round(float(np.clip(cw_v, 0.0, 0.14)), 3)
        fw_c = round(float(np.clip(fw_v, fw_lo_f, 1.0 - cw_c)), 3)
        return None if (abs(fw_c - 1.0) < 0.02 and cw_c < 0.02) else {"female": fw_c, "child": cw_c}

    s_ref = stock_utmos_ref or 3.76
    base_utm_fl = min(3.78, max(3.54 if allow_low_hnr else 3.64, s_ref - 0.07))
    rng = np.random.default_rng(202613)
    trust_scale = 1.0
    v9_prior_w = torch.tensor(
        [0.06, 0.06, 0.05, 0.05, 0.05, 0.24, 0.04, 0.05, 0.06, 0.05, 0.06, 0.06, 0.20 if not allow_low_hnr else 0.08, 0.05],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    for ri in range(n_rounds):
        valid_h = [h for h in history if h[5].get("ec2_emb") is not None and h[5].get("sv_emb") is not None]
        if len(valid_h) < 4:
            break

        X_np = np.stack([_pack_140(h[0], h[1], h[2], h[3], h[4]) for h in valid_h], axis=0)
        u_h_t = torch.from_numpy(np.stack([h[0].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        bm_h_t = torch.from_numpy(np.stack([np.array(_bm_to_vec(h[1], sex), dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        w4_h_t = torch.from_numpy(np.stack([h[2].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        v9n_h_t = torch.from_numpy(np.stack([encode_v9_ext_norm(h[3]) for h in valid_h], axis=0)).to(dev)
        f1n_h_t = torch.from_numpy(np.stack([encode_f1_ext_norm(h[4]) for h in valid_h], axis=0)).to(dev)

        E_real_t = torch.from_numpy(np.stack([np.asarray(h[5]["ec2_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        S_real_t = torch.from_numpy(np.stack([np.asarray(h[5]["sv_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        U_real_t = torch.tensor([float(h[5].get("utmos", 3.68)) for h in valid_h], device=dev, dtype=torch.float32)
        losses_h = np.array([float(h[5]["loss"]) for h in valid_h], dtype=np.float64)

        with torch.no_grad():
            hp = [m(u_h_t, bm_h_t, w4_h_t, v9n_h_t, f1n_h_t) for m in models]
            E0_t = F.normalize(torch.stack([p["ec2"] for p in hp], 0).mean(0), dim=-1)
            S0_t = F.normalize(torch.stack([p["sv"] for p in hp], 0).mean(0), dim=-1)
            U0_t = torch.stack([p["utmos"] for p in hp], 0).mean(0)

            x_best_np = _pack_140(best_u, best_bm, best_w4, best_v9, best_f1)
            x_best_t = torch.from_numpy(x_best_np).to(dev)
            dX_t = torch.from_numpy(X_np - x_best_np[None, :]).to(dev)
            dist2 = (dX_t ** 2).sum(dim=-1)
            rank_order = np.argsort(losses_h)
            perf_w = np.ones(len(valid_h), dtype=np.float32)
            for rk_pos, idx_r in enumerate(rank_order[: min(8, len(valid_h))]):
                perf_w[idx_r] = 2.4 if rk_pos == 0 else (1.7 if rk_pos < 4 else 1.25)
            w_loc = torch.exp(-dist2 / 6.5) * torch.from_numpy(perf_w).to(dev)
            w_loc = w_loc / w_loc.mean().clamp_min(1e-6)

            ones = torch.ones((len(valid_h), 1), device=dev, dtype=torch.float32)
            Xa = torch.cat([ones, dX_t], dim=-1)  # [M, 141]
            Xw = Xa * w_loc[:, None]
            lam_slope = max(5.5, 9.5 - 0.04 * len(valid_h))
            reg = torch.full((dim_x + 1,), lam_slope, device=dev, dtype=torch.float32)
            reg[0] = 0.06
            A_sys = Xw.T @ Xa + torch.diag(reg)

            sol_E = torch.linalg.solve(A_sys, Xw.T @ (E_real_t - E0_t))
            sol_S = torch.linalg.solve(A_sys, Xw.T @ (S_real_t - S0_t))
            sol_U = torch.linalg.solve(A_sys, Xw.T @ (U_real_t - U0_t)[:, None]).squeeze(-1)

            b_ec2, W_ec2 = sol_E[0:1, :], sol_E[1:, :]
            b_sv, W_sv = sol_S[0:1, :], sol_S[1:, :]
            b_utm, w_utm = sol_U[0], sol_U[1:]

            # Online local linear model directly for Seed-TTS-Eval WavLM-Large-SV (SIM-o, 256D)
            has_simo_h = tgt_sim_o_t is not None and all(h[5].get("sim_o_emb") is not None for h in valid_h)
            if has_simo_h:
                SimO_real_t = torch.from_numpy(
                    np.stack([np.asarray(h[5]["sim_o_emb"], dtype=np.float32) for h in valid_h], axis=0)
                ).to(dev)
                lam_so = max(24.0, 38.0 - 0.15 * len(valid_h))
                reg_so = torch.full((dim_x + 1,), lam_so, device=dev, dtype=torch.float32)
                reg_so[0] = 0.06
                A_so = Xw.T @ Xa + torch.diag(reg_so)
                sol_SO = torch.linalg.solve(A_so, Xw.T @ SimO_real_t)
                b_simo, W_simo = sol_SO[0:1, :], sol_SO[1:, :]
            else:
                b_simo = W_simo = None

        top_inc_idx = list(np.argsort(losses_h)[: min(4, len(valid_h))])
        z_best_np = u_to_z(best_u)
        z0_list, bm0_list, w40_list, v90_list, f10_list = [], [], [], [], []
        tr_grid = [0.03, 0.08, 0.18, 0.34]
        utm_fl_list, utm_w_list, tr_w_list, ec2_w_list = [], [], [], []
        for ci in range(pop_per_round):
            src_h = valid_h[top_inc_idx[ci % len(top_inc_idx)]] if ci < 4 else (best_u, best_bm, best_w4, best_v9, best_f1, best_sc)
            zb = u_to_z(src_h[0])
            fwb, cwb = _bm_to_vec(src_h[1], sex)
            w4b = src_h[2].copy()
            v9b = src_h[3].copy()
            f1b = src_h[4].copy()
            noise_s = (0.0 if ci == 0 else (0.14 if ci < 4 else (0.24 if ci < 8 else 0.34))) * trust_scale
            z_try = zb + rng.normal(0.0, noise_s, size=d) * active_np
            z_try[0] = float(np.clip(z_try[0], z_f0_lo, z_f0_hi))
            z0_list.append(np.clip(z_try, -3.4, 3.4))
            bm0_list.append(np.array([
                fwb + rng.normal(0.0, (0.045 if ci >= 8 else 0.03) * trust_scale if ci > 0 else 0.0),
                cwb + (rng.normal(0.0, 0.015) if (sex == "female" and ci > 0) else 0.0),
            ], dtype=np.float32))
            w40_list.append((w4b + rng.normal(0.0, (0.038 if ci >= 8 else 0.025) * trust_scale if ci > 0 else 0.0, size=4)).astype(np.float32))
            v9_j = v9b + (rng.normal(0.0, (0.22 if ci >= 8 else 0.15) * trust_scale, size=V9_EXT_DIM) * V9_EXT_SCALES if ci > 0 else 0.0)
            f1_j = f1b + (rng.normal(0.0, (0.24 if ci >= 8 else 0.16) * trust_scale, size=F1_EXT_DIM) * F1_EXT_SCALES if ci > 0 else 0.0)
            v90_list.append(v9_j.astype(np.float32))
            f10_list.append(f1_j.astype(np.float32))

            tr_w = tr_grid[ci % len(tr_grid)] / max(trust_scale, 0.65)
            style = ci % 3
            if style == 0:    # Max-EC2
                utm_fl_list.append(base_utm_fl - 0.04)
                utm_w_list.append(22.0)
                ec2_w_list.append(14.0)
            elif style == 1:  # Balanced
                utm_fl_list.append(base_utm_fl + 0.02)
                utm_w_list.append(34.0)
                ec2_w_list.append(12.6)
            else:             # High-UTMOS clean Pareto
                utm_fl_list.append(base_utm_fl + 0.09)
                utm_w_list.append(52.0)
                ec2_w_list.append(11.0)
            tr_w_list.append(tr_w)

        z_param = torch.tensor(np.stack(z0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        bm_param = torch.tensor(np.stack(bm0_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        w4_param = torch.tensor(np.stack(w40_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        v9_param = torch.tensor(np.stack(v90_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        f1_param = torch.tensor(np.stack(f10_list, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        z_fixed_row = torch.tensor(z_best_np, device=dev, dtype=torch.float32)[None, :]
        w4_scale_t = torch.from_numpy(w4_scale).to(dev)[None, :]

        utm_fl_t = torch.tensor(utm_fl_list, device=dev, dtype=torch.float32)
        utm_w_t = torch.tensor(utm_w_list, device=dev, dtype=torch.float32)
        tr_w_t = torch.tensor(tr_w_list, device=dev, dtype=torch.float32)
        ec2_w_t = torch.tensor(ec2_w_list, device=dev, dtype=torch.float32)

        lr_base = 0.052 * trust_scale
        opt = torch.optim.Adam([
            {"params": [z_param], "lr": lr_base},
            {"params": [bm_param], "lr": lr_base * 0.14},
            {"params": [w4_param], "lr": lr_base * 0.16},
            {"params": [v9_param], "lr": lr_base * 0.42},
            {"params": [f1_param], "lr": lr_base * 0.48},
        ])

        best_p_loss = torch.full((pop_per_round,), float("inf"), device=dev)
        best_p_u = torch.sigmoid(z_param.detach())
        best_p_bm = bm_param.detach().clone()
        best_p_w4 = w4_param.detach().clone()
        best_p_v9 = v9_param.detach().clone()
        best_p_f1 = f1_param.detach().clone()

        for st in range(adam_steps):
            frac = st / max(adam_steps - 1, 1)
            sc_lr = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = lr_base * sc_lr
            opt.param_groups[1]["lr"] = lr_base * 0.14 * sc_lr
            opt.param_groups[2]["lr"] = lr_base * 0.16 * sc_lr
            opt.param_groups[3]["lr"] = lr_base * 0.42 * sc_lr
            opt.param_groups[4]["lr"] = lr_base * 0.48 * sc_lr

            z_clamped = z_param.clamp(-3.5, 3.5)
            z_f0_c = z_clamped[:, 0:1].clamp(z_f0_lo, z_f0_hi)
            z_body = torch.cat([z_f0_c, z_clamped[:, 1:]], dim=-1)
            z_eff = z_fixed_row * (1.0 - mask_t[None, :]) + z_body * mask_t[None, :]
            u_eff = torch.sigmoid(z_eff)

            bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_center_hz, fw_hi_m, fw_lo_f, female_w=0.24, male_w=0.26)
            w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
            v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
            f1_eff = torch.clamp(f1_param, f1_lo, f1_hi)
            v9n_eff = v9_eff / v9_sc
            f1n_eff = f1_eff / f1_sc

            preds = [m(u_eff, bm_eff, w4_eff, v9n_eff, f1n_eff) for m in models]
            ec2_s = torch.stack([p["ec2"] for p in preds], 0)
            sv_s = torch.stack([p["sv"] for p in preds], 0)
            utm_s = torch.stack([p["utmos"] for p in preds], 0)
            lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)

            ec2_0 = F.normalize(ec2_s.mean(0), dim=-1)
            sv_0 = F.normalize(sv_s.mean(0), dim=-1)
            utm_0 = utm_s.mean(0)
            ec2_unc = (1.0 - (ec2_s * ec2_0[None, :, :]).sum(-1)).mean(0)

            x_cur = torch.cat([u_eff, bm_eff, w4_eff / w4_scale_t, v9n_eff, f1n_eff], dim=-1)
            dx_cur = x_cur - x_best_t[None, :]
            dx_cap = torch.tanh(dx_cur / 0.85) * 0.85

            ec2_hat = F.normalize(ec2_0 + b_ec2 + dx_cap @ W_ec2, dim=-1)
            sv_hat = F.normalize(sv_0 + b_sv + dx_cap @ W_sv, dim=-1)
            utm_hat = utm_0 - 0.35 * utm_s.std(0) + b_utm + (dx_cap @ w_utm)

            cos_sv = (sv_hat * tgt_sv).sum(-1)
            cos_ec2 = (ec2_hat * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
            ec2_obj = (0.84 * cos_ec2 + 0.16 * (ec2_hat * tgt_ec2_perp).sum(-1)) if tgt_ec2_perp is not None else cos_ec2

            if b_simo is not None and W_simo is not None and tgt_sim_o_t is not None:
                simo_hat = F.normalize(b_simo + dx_cap @ W_simo, dim=-1)
                cos_simo = (simo_hat * tgt_sim_o_t).sum(-1)
                simo_obj = (0.84 * cos_simo + 0.16 * (simo_hat * tgt_sim_o_perp).sum(-1)) if tgt_sim_o_perp is not None else cos_simo
                l_simo = ec2_w_t * 0.55 * (1.0 - simo_obj)
                l_ec2 = (ec2_w_t * 0.75 * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
                l_sv = 2.6 * (1.0 - cos_sv)
            else:
                l_simo = torch.zeros_like(cos_sv)
                l_ec2 = (ec2_w_t * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
                l_sv = 4.6 * (1.0 - cos_sv)
            l_lpc = (0.35 if has_channel_color else 0.85) * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
            l_unc = 7.5 * ec2_unc
            u_drop = F.relu(utm_fl_t - utm_hat)
            l_utm = 5.5 * u_drop + utm_w_t * u_drop.pow(2)
            l_tr = tr_w_t * (dx_cur ** 2).mean(-1) * 14.0
            l_def = 0.011 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
            l_v9 = 0.07 * (v9_prior_w * (v9n_eff ** 2)).mean(-1)
            l_f1 = 0.04 * (f1n_eff ** 2).mean(-1)

            per_loss = l_simo + l_ec2 + l_sv + l_lpc + l_unc + l_utm + l_tr + l_def + l_v9 + l_f1
            with torch.no_grad():
                imp = per_loss < best_p_loss
                best_p_loss = torch.where(imp, per_loss, best_p_loss)
                best_p_u = torch.where(imp[:, None], u_eff, best_p_u)
                best_p_bm = torch.where(imp[:, None], bm_eff, best_p_bm)
                best_p_w4 = torch.where(imp[:, None], w4_eff, best_p_w4)
                best_p_v9 = torch.where(imp[:, None], v9_eff, best_p_v9)
                best_p_f1 = torch.where(imp[:, None], f1_eff, best_p_f1)
            opt.zero_grad()
            per_loss.sum().backward()
            opt.step()

        cand_tuples: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]] = []
        u_sol = best_p_u.detach().cpu().numpy().astype(np.float64)
        bm_sol = best_p_bm.detach().cpu().numpy()
        w4_sol = best_p_w4.detach().cpu().numpy().astype(np.float64)
        v9_sol = best_p_v9.detach().cpu().numpy().astype(np.float64)
        f1_sol = best_p_f1.detach().cpu().numpy().astype(np.float64)
        for ci in range(pop_per_round):
            cand_tuples.append((u_sol[ci], _decode_bm(float(bm_sol[ci, 0]), float(bm_sol[ci, 1])), w4_sol[ci], v9_sol[ci], f1_sol[ci]))

        scs = eval_batch_fn(cand_tuples, f"adapt140_r{ri}")
        improved = False
        for (uc, bmc, w4c, v9c, f1c), sc in zip(cand_tuples, scs):
            history.append((uc.copy(), bmc, w4c.copy(), v9c.copy(), f1c.copy(), dict(sc)))
            if float(sc["loss"]) < float(best_sc["loss"]):
                best_u = uc.copy()
                best_bm = bmc
                best_w4 = w4c.copy()
                best_v9 = v9c.copy()
                best_f1 = f1c.copy()
                best_sc = dict(sc)
                improved = True

        snapshots.append((best_u.copy(), best_bm, best_w4.copy(), best_v9.copy(), best_f1.copy()))
        trust_scale = min(1.30, trust_scale * 1.08) if improved else max(0.65, trust_scale * 0.78)

    if len(history) >= 4:
        ord_by_loss = list(np.argsort([float(h[5]["loss"]) for h in history]))
        top_u_ref = max(float(history[i][5].get("utmos", 3.65)) for i in ord_by_loss[: min(8, len(ord_by_loss))])
        min_utm_soup = max(3.62 if not allow_low_hnr else 3.52, min(base_utm_fl, top_u_ref - 0.10))
        clean_ord = [i for i in ord_by_loss if float(history[i][5].get("utmos", 3.65)) >= min_utm_soup][:4]
        ord_use = clean_ord if len(clean_ord) >= 3 else ord_by_loss[:4]
        ls_top = np.array([float(history[i][5]["loss"]) for i in ord_use], dtype=np.float64)
        w_soup = np.exp(-2.2 * (ls_top - ls_top[0]))
        w_soup /= float(np.sum(w_soup))
        soup_u = sum(float(w_soup[k]) * history[ord_use[k]][0] for k in range(len(ord_use)))
        soup_w4 = sum(float(w_soup[k]) * history[ord_use[k]][2] for k in range(len(ord_use)))
        soup_v9 = sum(float(w_soup[k]) * history[ord_use[k]][3] for k in range(len(ord_use)))
        soup_f1 = sum(float(w_soup[k]) * history[ord_use[k]][4] for k in range(len(ord_use)))
        fw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[0] for k in range(len(ord_use)))
        cw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[1] for k in range(len(ord_use)))
        soup_bm = _decode_bm(fw_s, cw_s)
        snapshots.append((soup_u.copy(), soup_bm, soup_w4.copy(), soup_v9.copy(), soup_f1.copy()))

    return best_u, best_bm, best_w4, best_v9, best_f1, best_sc, snapshots


def _extract_simo_target_tensor(
    targets: list[TargetCache],
    tgt_sim_o_emb: np.ndarray | None,
    dev: torch.device,
) -> tuple[torch.Tensor | None, bool]:
    if tgt_sim_o_emb is not None and float(np.linalg.norm(tgt_sim_o_emb)) > 1e-3:
        v = np.asarray(tgt_sim_o_emb, dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        return torch.from_numpy(v).to(dev)[None, :], True
    vecs = [
        np.asarray(t.sim_o_emb_raw if t.sim_o_emb_raw is not None else t.sim_o_emb_cm, dtype=np.float32)
        for t in targets
        if (t.sim_o_emb_raw is not None or t.sim_o_emb_cm is not None)
    ]
    if not vecs:
        return None, False
    m = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    m /= max(float(np.linalg.norm(m)), 1e-8)
    return torch.from_numpy(m).to(dev)[None, :], True


def _decode_bm_obj(sex: str, fw_v: float, cw_v: float, fw_hi_m: float, fw_lo_f: float) -> Any:
    if sex == "male":
        fw_c = round(float(np.clip(fw_v, 0.0, fw_hi_m)), 3)
        return "male" if fw_c < 0.02 else {"female": fw_c, "child": 0.0}
    cw_c = round(float(np.clip(cw_v, 0.0, 0.14)), 3)
    fw_c = round(float(np.clip(fw_v, max(fw_lo_f, 0.93 - cw_c), 1.0 - cw_c)), 3)
    return "female" if (abs(fw_c - 1.0) < 0.02 and cw_c < 0.02) else {"female": fw_c, "child": cw_c}


def _bm_eff_and_loss(
    bm_param: torch.Tensor,
    sex: str,
    f0_hz: float,
    fw_hi_m: float,
    fw_lo_f: float,
    *,
    female_w: float = 0.28,
    male_w: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp 2D bodyMix weights (preventing cross-sex leak while allowing soprano child blend >=205 Hz) and compute prior loss."""
    if sex == "male":
        fw_eff = bm_param[:, 0].clamp(0.0, fw_hi_m)
        cw_eff = torch.zeros_like(fw_eff)
        return torch.stack([fw_eff, cw_eff], dim=-1), male_w * (fw_eff ** 2)
    cw_max = 0.14 if f0_hz >= 205.0 else 0.08
    cw_eff = bm_param[:, 1].clamp(0.0, cw_max)
    fw_eff = bm_param[:, 0].clamp(fw_lo_f, 1.0)
    fw_eff = torch.minimum(fw_eff, 1.0 - cw_eff)
    cw_pen_w = 0.04 if f0_hz >= 205.0 else 0.22
    l_bm = female_w * F.relu(0.95 - (fw_eff + cw_eff)).pow(2) + cw_pen_w * (cw_eff ** 2)
    return torch.stack([fw_eff, cw_eff], dim=-1), l_bm


_F1_ASYM_SCALES = np.array([0.85, 0.85, 0.40, 0.40, 0.40, 0.40, 0.40, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float32)


def _asym_f1_bounds(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric F1/tract extension bounds keeping tract cosines/proportions agile while capping UTMOS-toxic jaw/mouth deltas."""
    sc = torch.from_numpy(_F1_ASYM_SCALES).to(dev)[None, :]
    f1_lo = sc * torch.tensor([b[0] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    f1_hi = sc * torch.tensor([b[1] for b in F1_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    return f1_lo, f1_hi


def surrogate_v14_optimize_joint(
    v14_ckpt_path: Path,
    targets: list[TargetCache],
    u_anchor: np.ndarray,
    sex: str,
    *,
    tgt_sim_o_emb: np.ndarray | None = None,
    rate_prior: float = 0.0,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    allow_low_hnr: bool = False,
    extra_seeds_u: list[np.ndarray] | None = None,
    extra_v14_seed: tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    steps: int = 200,
    n_restarts: int = 15,
    lr: float = 0.055,
    device: str | None = None,
) -> tuple[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[str, Any]]:
    """Jointly optimize ALL 164D `(u_108, bm_2, wide_4, v9_14, f1_12, v10_8, ps_16)` for Seed-TTS-Eval SIM-o."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v14_cached(v14_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    z14 = np.zeros(V9_EXT_DIM, dtype=np.float64)
    z12 = np.zeros(F1_EXT_DIM, dtype=np.float64)
    z8 = np.zeros(V10_EXT_DIM, dtype=np.float64)
    z16 = np.zeros(PS16_DIM, dtype=np.float64)
    if int(ckpt["u_dim"]) != d:
        return [(u_anchor.copy(), sex, np.zeros(4, dtype=np.float64), z14, z12, z8, z16)], {
            "pred_sim_o": 0.0, "pred_sv_cos": 0.0, "pred_ec2_cos": 0.0, "pred_utmos": 3.78
        }

    u_def = default_u(sex, include_f0=True)
    u_def[0] = u_anchor[0]
    f0_hz = float(specs[0].decode(float(u_anchor[0])))
    bm_init_obj, _ = v9_f0_body_mix(sex, f0_hz)
    fw0, cw0 = _bm_to_vec(bm_init_obj, sex)

    z_def_np = u_to_z(u_def)
    z_anc_np = u_to_z(u_anchor)
    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )

    seeds_z: list[np.ndarray] = [z_anc_np.copy(), z_def_np.copy()]
    if extra_v14_seed is not None:
        seeds_z.append(u_to_z(extra_v14_seed[0]))
    if extra_seeds_u:
        for eu in extra_seeds_u:
            if eu is not None:
                seeds_z.append(u_to_z(eu))
    rng = np.random.default_rng(1414)
    while len(seeds_z) < n_restarts:
        base_z = seeds_z[len(seeds_z) % min(len(seeds_z), 4)]
        seeds_z.append(base_z + rng.normal(0.0, 0.36, size=d) * active_np)
    z0_batch = np.stack(seeds_z[:n_restarts], axis=0)

    fw_hi_m = 0.05 if f0_hz < 105.0 else 0.18
    fw_lo_f = 0.85 if f0_hz >= 205.0 else 0.90
    bm0_np = np.zeros((n_restarts, 2), dtype=np.float32)
    w4_0_np = np.zeros((n_restarts, 4), dtype=np.float32)
    v9_0_np = np.zeros((n_restarts, V9_EXT_DIM), dtype=np.float32)
    f1_0_np = np.zeros((n_restarts, F1_EXT_DIM), dtype=np.float32)
    v10_0_np = np.zeros((n_restarts, V10_EXT_DIM), dtype=np.float32)
    ps_0_np = np.zeros((n_restarts, PS16_DIM), dtype=np.float32)

    f1_prior_vec = np.array([-0.04, 0.06, 0.04, 0.12, -0.02, 0.04, 0.03, -0.03, -0.04, 0.0, 0.0, 0.0], dtype=np.float32)
    v10_0_np[:, 7] = float(np.clip(rate_prior, V10_EXT_BOUNDS[7][0], V10_EXT_BOUNDS[7][1]))

    for ri in range(n_restarts):
        if extra_v14_seed is not None and ri in (2, 7, 12):
            fw_e, cw_e = _bm_to_vec(extra_v14_seed[1], sex)
            bm0_np[ri] = [fw_e, cw_e]
            w4_0_np[ri] = np.asarray(extra_v14_seed[2], dtype=np.float32)
            v9_0_np[ri] = np.asarray(extra_v14_seed[3], dtype=np.float32)
            f1_0_np[ri] = _F1_ASYM_SCALES * np.asarray(extra_v14_seed[4], dtype=np.float32)
            v10_0_np[ri] = np.asarray(extra_v14_seed[5], dtype=np.float32)
            ps_0_np[ri] = np.asarray(extra_v14_seed[6], dtype=np.float32)
            continue
        if sex == "male":
            fw_c = min(fw0, fw_hi_m) if (ri % 3 == 0) else (0.0 if ri % 3 == 1 else min(0.10, fw_hi_m))
            bm0_np[ri] = [fw_c, 0.0]
        else:
            bm_f_alt = [0.90, 0.10] if f0_hz >= 205.0 else [0.95, 0.0]
            bm0_np[ri] = [max(fw_lo_f, fw0), cw0] if (ri % 3 == 0) else ([1.0, 0.0] if ri % 3 == 1 else bm_f_alt)
        if sex == "male" and f0_hz < 102.0 and ri % 2 == 1:
            w4_0_np[ri] = [0.04, 0.03, -0.18, 0.14]
            v9_0_np[ri, 2] = 0.20
            v9_0_np[ri, 4] = 0.25
            v10_0_np[ri, 3] = -40.0
        elif ri % 2 == 1:
            w4_0_np[ri] = [0.0, 0.0, 0.0, 0.12]
        v9_0_np[ri, 6] = -0.14 if ri % 2 == 0 else -0.06
        if ri % 3 == 2 and ri < max(1, n_restarts // 3):
            f1_0_np[ri] = f1_prior_vec

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_simo, has_simo = _extract_simo_target_tensor(targets, tgt_sim_o_emb, dev)
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(feat["mel_m"]).to(dev)[None, :]
    tgt_mels = torch.from_numpy(feat["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]
    tgt_bnd = torch.from_numpy(feat["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(feat["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(feat["dyn"]).to(dev)[None, :]

    import librosa

    mel_hz = librosa.mel_frequencies(n_mels=80, fmin=50.0, fmax=11000.0)
    mel_mask_t = torch.from_numpy(((mel_hz >= low_cut_hz * 0.9) & (mel_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)[None, :]
    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    z_anc_t = torch.tensor(z_anc_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_np, device=dev, dtype=torch.float32)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_anc_np[0])

    t1 = max(1, n_restarts // 3)
    t2 = max(t1 + 1, (2 * n_restarts) // 3)
    utm_floors, utm_ws, simo_ws, ec2_ws = [], [], [], []
    for i in range(n_restarts):
        if i < t1:
            utm_floors.append(3.74 if not allow_low_hnr else 3.62)
            utm_ws.append(34.0)
            simo_ws.append(18.5)
            ec2_ws.append(4.6)
        elif i < t2:
            utm_floors.append(3.82 if not allow_low_hnr else 3.70)
            utm_ws.append(50.0)
            simo_ws.append(16.5)
            ec2_ws.append(4.2)
        else:
            utm_floors.append(3.90 if not allow_low_hnr else 3.78)
            utm_ws.append(72.0)
            simo_ws.append(14.5)
            ec2_ws.append(3.8)
    utm_floor_vec = torch.tensor(utm_floors, device=dev, dtype=torch.float32)
    utm_w_vec = torch.tensor(utm_ws, device=dev, dtype=torch.float32)
    simo_w_vec = torch.tensor(simo_ws, device=dev, dtype=torch.float32)
    ec2_w_vec = torch.tensor(ec2_ws, device=dev, dtype=torch.float32)

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    bm_param = torch.tensor(bm0_np, device=dev, dtype=torch.float32, requires_grad=True)
    w4_param = torch.tensor(w4_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    v9_param = torch.tensor(v9_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    f1_param = torch.tensor(f1_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    v10_param = torch.tensor(v10_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    ps_param = torch.tensor(ps_0_np, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [z_param], "lr": lr},
        {"params": [bm_param], "lr": lr * 0.14},
        {"params": [w4_param], "lr": lr * 0.16},
        {"params": [v9_param], "lr": lr * 0.44},
        {"params": [f1_param], "lr": lr * 0.48},
        {"params": [v10_param], "lr": lr * 0.45},
        {"params": [ps_param], "lr": lr * 0.36},
    ])

    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    f1_lo, f1_hi = _asym_f1_bounds(dev)
    f1_sc = torch.from_numpy(F1_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    v10_lo = torch.tensor([b[0] for b in V10_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v10_hi = torch.tensor([b[1] for b in V10_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v10_sc = torch.from_numpy(V10_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    v9_prior_w = torch.tensor(
        [0.18, 0.18, 0.14, 0.14, 0.14, 0.48, 0.05, 0.06, 0.07, 0.06, 0.07, 0.14, 0.42 if not allow_low_hnr else 0.16, 0.06],
        device=dev,
        dtype=torch.float32,
    )[None, :]
    f1_prior_w = torch.tensor(
        [0.12, 0.10, 0.38, 0.36, 0.32, 0.32, 0.28, 0.12, 0.08, 0.08, 0.09, 0.10],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    best_loss = torch.full((n_restarts,), float("inf"), device=dev)
    best_u = torch.sigmoid(z_param.detach())
    best_bm = bm_param.detach().clone()
    best_w4 = w4_param.detach().clone()
    best_v9 = v9_param.detach().clone()
    best_f1 = f1_param.detach().clone()
    best_v10 = v10_param.detach().clone()
    best_ps = ps_param.detach().clone()

    w_mel = 0.22 if has_channel_color else 0.50
    w_bnd = 0.16 if has_channel_color else 0.34
    w_src = 0.28 if est_reverb > 0.35 else 0.48
    rate_prior_t = torch.tensor(float(np.clip(rate_prior, V10_EXT_BOUNDS[7][0], V10_EXT_BOUNDS[7][1])), device=dev, dtype=torch.float32)
    w_rate_reg = 0.45 if est_reverb > 0.35 else 0.15

    for st in range(steps):
        frac = st / max(steps - 1, 1)
        scale_lr = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr * scale_lr
        opt.param_groups[1]["lr"] = lr * 0.14 * scale_lr
        opt.param_groups[2]["lr"] = lr * 0.16 * scale_lr
        opt.param_groups[3]["lr"] = lr * 0.44 * scale_lr
        opt.param_groups[4]["lr"] = lr * 0.48 * scale_lr
        opt.param_groups[5]["lr"] = lr * 0.45 * scale_lr
        opt.param_groups[6]["lr"] = lr * 0.36 * scale_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-3.5, 3.5) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)
        bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_hz, fw_hi_m, fw_lo_f, female_w=0.28, male_w=0.30)
        w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
        v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
        f1_eff = torch.clamp(f1_param, f1_lo, f1_hi)
        v10_eff = torch.clamp(v10_param, v10_lo, v10_hi)
        ps_eff = torch.clamp(ps_param, -0.24, 0.24)
        v9_norm = v9_eff / v9_sc
        f1_norm = f1_eff / f1_sc
        v10_norm = v10_eff / v10_sc
        ps_norm = ps_eff / PS16_MAX_SHIFT

        preds = [m(u_eff, bm_eff, w4_eff, v9_norm, f1_norm, v10_norm, ps_norm) for m in models]
        simo_s = torch.stack([p["sim_o"] for p in preds], 0)
        sv_s = torch.stack([p["sv"] for p in preds], 0)
        ec2_s = torch.stack([p["ec2"] for p in preds], 0)
        utm_s = torch.stack([p["utmos"] for p in preds], 0)
        mel_m = torch.stack([p["mel_m"] for p in preds], 0).mean(0)
        mels_m = torch.stack([p["mel_s"] for p in preds], 0).mean(0)
        lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        bnd_m = torch.stack([p["bands"] for p in preds], 0).mean(0)
        src_m = torch.stack([p["src"] for p in preds], 0).mean(0)
        dyn_m = torch.stack([p["dyn"] for p in preds], 0).mean(0)

        simo_m = F.normalize(simo_s.mean(0), dim=-1)
        sv_m = F.normalize(sv_s.mean(0), dim=-1)
        ec2_m = F.normalize(ec2_s.mean(0), dim=-1)
        simo_unc = (1.0 - (simo_s * simo_m[None, :, :]).sum(-1)).mean(0)
        ec2_unc = (1.0 - (ec2_s * ec2_m[None, :, :]).sum(-1)).mean(0)

        cos_simo = (simo_m * tgt_simo).sum(-1) if (has_simo and tgt_simo is not None) else torch.zeros_like(simo_unc)
        cos_sv = (sv_m * tgt_sv).sum(-1)
        cos_ec2 = (ec2_m * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
        utm_pess = utm_s.mean(0) - 0.55 * utm_s.std(0)

        l_simo = (simo_w_vec * (1.0 - cos_simo)) if has_simo else torch.zeros_like(cos_sv)
        l_sv = 1.60 * (1.0 - cos_sv)
        l_ec2 = (ec2_w_vec * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(cos_sv)
        l_unc = 8.0 * simo_unc + 4.0 * ec2_unc
        l_mel = w_mel * (((mel_m - tgt_mel).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0))
        l_lpc = 1.25 * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
        l_bnd = w_bnd * (bnd_m - tgt_bnd).abs().mean(-1)
        l_src = w_src * (src_m[:, 1:] - tgt_src[:, 1:]).abs().mean(-1)
        l_dyn = 0.35 * (((mels_m - tgt_mels).abs() * mel_mask_t).sum(-1) / mel_mask_t.sum().clamp_min(1.0)) + 0.42 * (dyn_m - tgt_dyn).abs().mean(-1)
        u_drp = F.relu(utm_floor_vec - utm_pess)
        l_utm = 6.0 * u_drp + utm_w_vec * u_drp.pow(2)
        l_prior = 0.008 * (((z_eff - z_anc_t[None, :]) ** 2) * mask_t[None, :]).mean(-1)
        l_def = 0.014 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
        l_w4 = 0.12 * (w4_eff[:, 0] ** 2 + w4_eff[:, 1] ** 2) + 0.04 * (w4_eff[:, 2] ** 2) + 0.025 * (w4_eff[:, 3] ** 2)
        l_v9 = (v9_prior_w * (v9_norm ** 2)).mean(-1)
        l_f1 = (f1_prior_w * (f1_norm ** 2)).mean(-1)
        l_v10 = 0.06 * (v10_norm[:, :7] ** 2).mean(-1) + w_rate_reg * ((v10_eff[:, 7] - rate_prior_t) / 0.20) ** 2
        l_ps = 0.075 * (ps_norm ** 2).mean(-1)

        per_loss = l_simo + l_ec2 + l_sv + l_unc + l_mel + l_lpc + l_bnd + l_src + l_dyn + l_utm + l_prior + l_def + l_w4 + l_v9 + l_f1 + l_v10 + l_ps + l_bm_f
        with torch.no_grad():
            imp = per_loss < best_loss
            best_loss = torch.where(imp, per_loss, best_loss)
            best_u = torch.where(imp[:, None], u_eff, best_u)
            best_bm = torch.where(imp[:, None], bm_eff, best_bm)
            best_w4 = torch.where(imp[:, None], w4_eff, best_w4)
            best_v9 = torch.where(imp[:, None], v9_eff, best_v9)
            best_f1 = torch.where(imp[:, None], f1_eff, best_f1)
            best_v10 = torch.where(imp[:, None], v10_eff, best_v10)
            best_ps = torch.where(imp[:, None], ps_eff, best_ps)
        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    def _decode_idx(idx: int):
        u_o = best_u[idx].cpu().numpy().astype(np.float64)
        bm_v = best_bm[idx].cpu().numpy()
        bm_o = _decode_bm_obj(sex, float(bm_v[0]), float(bm_v[1]), fw_hi_m, fw_lo_f)
        return (
            u_o,
            bm_o,
            best_w4[idx].cpu().numpy().astype(np.float64),
            best_v9[idx].cpu().numpy().astype(np.float64),
            best_f1[idx].cpu().numpy().astype(np.float64),
            best_v10[idx].cpu().numpy().astype(np.float64),
            best_ps[idx].cpu().numpy().astype(np.float64),
        )

    with torch.inference_mode():
        bi_simo = int(torch.argmin(best_loss[:t1]).item())
        bi_bal = t1 + int(torch.argmin(best_loss[t1:t2]).item())
        bi_cln = t2 + int(torch.argmin(best_loss[t2:]).item())
        seeds_out = [_decode_idx(bi_simo), _decode_idx(bi_bal), _decode_idx(bi_cln)]
        if extra_v14_seed is not None and n_restarts > 7:
            best_enc_seeded = min((2, 7, 12), key=lambda k: float(best_loss[k].item()) if k < n_restarts else 1e9)
            if best_enc_seeded not in (bi_simo, bi_bal, bi_cln):
                seeds_out.append(_decode_idx(best_enc_seeded))
        pb = [
            m(
                best_u[bi_bal : bi_bal + 1],
                best_bm[bi_bal : bi_bal + 1],
                best_w4[bi_bal : bi_bal + 1],
                best_v9[bi_bal : bi_bal + 1] / v9_sc,
                best_f1[bi_bal : bi_bal + 1] / f1_sc,
                best_v10[bi_bal : bi_bal + 1] / v10_sc,
                best_ps[bi_bal : bi_bal + 1] / PS16_MAX_SHIFT,
            )
            for m in models
        ]
        simo_b = F.normalize(torch.stack([p["sim_o"] for p in pb], 0).mean(0), dim=-1)
        sv_b = F.normalize(torch.stack([p["sv"] for p in pb], 0).mean(0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in pb], 0).mean(0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in pb], 0).mean().item())
        diag = {
            "pred_sim_o": round(float((simo_b * tgt_simo).sum().item()), 4) if (has_simo and tgt_simo is not None) else 0.0,
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "opt_body_mix": seeds_out[1][1],
            "opt_rate": round(1.0 + float(seeds_out[1][5][7]), 3),
        }
    return seeds_out, diag


def online_adapted_164d_refine(
    v14_ckpt_path: Path,
    targets: list[TargetCache],
    sex: str,
    f0_center_hz: float,
    init_history: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]],
    best_tuple: tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]],
    *,
    eval_batch_fn: Callable[[list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], str], list[dict[str, Any]]],
    stock_ec2_emb: np.ndarray | None = None,
    stock_sim_o_emb: np.ndarray | None = None,
    tgt_sim_o_emb: np.ndarray | None = None,
    stock_utmos_ref: float | None = None,
    rate_prior: float = 0.0,
    high_cut_hz: float = 10800.0,
    low_cut_hz: float = 70.0,
    has_channel_color: bool = False,
    est_reverb: float = 0.0,
    allow_low_hnr: bool = False,
    n_rounds: int = 4,
    pop_per_round: int = 12,
    adam_steps: int = 90,
    device: str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Online Nonlinear-Residual-Adapted 164D SIM-o Trust-Region Optimizer (`u_108+bm_2+w4_4+v9_14+f1_12+v10_8+ps_16`)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = load_surrogate_v14_cached(v14_ckpt_path, dev)
    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    if int(ckpt["u_dim"]) != d:
        bu, bbm, bw4, bv9, bf1, bv10, bps, bsc = best_tuple
        return bu.copy(), bbm, bw4.copy(), bv9.copy(), bf1.copy(), bv10.copy(), bps.copy(), dict(bsc), [
            (bu.copy(), bbm, bw4.copy(), bv9.copy(), bf1.copy(), bv10.copy(), bps.copy())
        ]

    freeze_keys = {"jitterFloor", "shimmerFloor", "returnJitter", "roughness", "velumBias"}
    active_np = np.array(
        [i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in freeze_keys) for i, s in enumerate(specs)],
        dtype=np.float32,
    )
    f0_lo_hz = max(specs[0].lo, f0_center_hz * 0.985)
    f0_hi_hz = min(specs[0].hi, f0_center_hz * 1.015)
    z_f0_lo = float(u_to_z(np.array([specs[0].encode(f0_lo_hz)]))[0])
    z_f0_hi = float(u_to_z(np.array([specs[0].encode(f0_hi_hz)]))[0])
    active_np[0] = 1.0
    mask_t = torch.from_numpy(active_np).to(dev)
    reg_w_t = torch.from_numpy(_v9_reg_weights_for_specs(specs, allow_low_hnr=allow_low_hnr)).to(dev)

    fw_hi_m = 0.05 if f0_center_hz < 105.0 else 0.18
    fw_lo_f = 0.85 if f0_center_hz >= 205.0 else 0.90
    w4_lo = torch.tensor([b[0] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    w4_hi = torch.tensor([b[1] for b in WIDE4_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_lo = torch.tensor([b[0] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_hi = torch.tensor([b[1] for b in V9_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v9_sc = torch.from_numpy(V9_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    f1_lo, f1_hi = _asym_f1_bounds(dev)
    f1_sc = torch.from_numpy(F1_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)
    v10_lo = torch.tensor([b[0] for b in V10_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v10_hi = torch.tensor([b[1] for b in V10_EXT_BOUNDS], device=dev, dtype=torch.float32)[None, :]
    v10_sc = torch.from_numpy(V10_EXT_SCALES).to(dev)[None, :].clamp_min(1e-6)

    feat = unpack_feature_v8(_targets_avg_feature(targets))
    tgt_sv = torch.from_numpy(feat["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(feat["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(feat["ec2"])) > 1e-3
    tgt_lpc = torch.from_numpy(feat["lpc"]).to(dev)[None, :]

    tgt_ec2_perp: torch.Tensor | None = None
    if has_ec2 and stock_ec2_emb is not None:
        ec_np = feat["ec2"].astype(np.float64)
        se_np = np.asarray(stock_ec2_emb, dtype=np.float64)
        perp = ec_np - float(np.dot(ec_np, se_np)) * se_np
        pn = float(np.linalg.norm(perp))
        if pn > 0.15:
            tgt_ec2_perp = torch.from_numpy((perp / pn).astype(np.float32)).to(dev)[None, :]

    tgt_sim_o_t, has_tgt_simo = _extract_simo_target_tensor(targets, tgt_sim_o_emb, dev)
    tgt_sim_o_perp: torch.Tensor | None = None
    if tgt_sim_o_t is not None and stock_sim_o_emb is not None:
        so_np = tgt_sim_o_t[0].detach().cpu().numpy().astype(np.float64)
        ss_np = np.asarray(stock_sim_o_emb, dtype=np.float64)
        s_perp = so_np - float(np.dot(so_np, ss_np)) * ss_np
        spn = float(np.linalg.norm(s_perp))
        if spn > 0.15:
            tgt_sim_o_perp = torch.from_numpy((s_perp / spn).astype(np.float32)).to(dev)[None, :]

    lpc_hz = np.linspace(234.0, 8015.0, 64)
    w_lpc = torch.from_numpy(((lpc_hz >= max(240.0, low_cut_hz)) & (lpc_hz <= high_cut_hz * 0.92)).astype(np.float32)).to(dev)
    lx = torch.from_numpy(np.log(lpc_hz).astype(np.float32)).to(dev)

    def _detilt(v: torch.Tensor) -> torch.Tensor:
        wn = w_lpc / w_lpc.sum().clamp_min(1.0)
        mx = (lx * wn).sum()
        dx = lx - mx
        varx = (wn * dx * dx).sum().clamp_min(1e-6)
        my = (v * wn[None, :]).sum(dim=-1, keepdim=True)
        sl = ((v - my) * (wn * dx)[None, :]).sum(dim=-1, keepdim=True) / varx
        return (v - my - sl * dx[None, :]) * w_lpc[None, :]

    tgt_lpc_dt = _detilt(tgt_lpc)
    u_def = default_u(sex, include_f0=True)
    u_def[0] = specs[0].encode(f0_center_hz)
    z_def_t = torch.tensor(u_to_z(u_def), device=dev, dtype=torch.float32)

    best_u, best_bm, best_w4, best_v9, best_f1, best_v10, best_ps, best_sc = (
        best_tuple[0].copy(),
        best_tuple[1],
        best_tuple[2].copy(),
        best_tuple[3].copy(),
        best_tuple[4].copy(),
        best_tuple[5].copy(),
        best_tuple[6].copy(),
        dict(best_tuple[7]),
    )
    history = list(init_history)
    snapshots: list[tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (best_u.copy(), best_bm, best_w4.copy(), best_v9.copy(), best_f1.copy(), best_v10.copy(), best_ps.copy())
    ]

    w4_scale = np.array([0.08, 0.08, 0.24, 0.30], dtype=np.float32)
    dim_x = 164

    def _pack_164(u_v, bm_o, w4_v, v9_v, f1_v, v10_v, ps_v) -> np.ndarray:
        fw, cw = _bm_to_vec(bm_o, sex)
        return np.concatenate([
            u_v.astype(np.float32),
            np.array([fw, cw], dtype=np.float32),
            (w4_v.astype(np.float32) / w4_scale),
            encode_v9_ext_norm(v9_v),
            encode_f1_ext_norm(f1_v),
            encode_v10_ext_norm(v10_v),
            (ps_v.astype(np.float32) / PS16_MAX_SHIFT),
        ])

    s_ref = stock_utmos_ref or 3.76
    base_utm_fl = min(3.78, max(3.60 if allow_low_hnr else 3.71, s_ref - 0.04))
    rng = np.random.default_rng(202614)
    trust_scale = 1.0
    v9_prior_w = torch.tensor(
        [0.11, 0.11, 0.09, 0.09, 0.09, 0.42, 0.04, 0.05, 0.06, 0.05, 0.06, 0.11, 0.36 if not allow_low_hnr else 0.14, 0.05],
        device=dev,
        dtype=torch.float32,
    )[None, :]
    f1_prior_w = torch.tensor(
        [0.10, 0.09, 0.36, 0.34, 0.30, 0.30, 0.26, 0.10, 0.07, 0.07, 0.08, 0.09],
        device=dev,
        dtype=torch.float32,
    )[None, :]
    rate_prior_t = torch.tensor(float(np.clip(rate_prior, V10_EXT_BOUNDS[7][0], V10_EXT_BOUNDS[7][1])), device=dev, dtype=torch.float32)
    w_rate_reg = 0.45 if est_reverb > 0.35 else 0.16

    for ri in range(n_rounds):
        valid_h = [h for h in history if h[7].get("ec2_emb") is not None and h[7].get("sv_emb") is not None]
        if len(valid_h) < 4:
            break

        X_np = np.stack([_pack_164(h[0], h[1], h[2], h[3], h[4], h[5], h[6]) for h in valid_h], axis=0)
        u_h_t = torch.from_numpy(np.stack([h[0].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        bm_h_t = torch.from_numpy(np.stack([np.array(_bm_to_vec(h[1], sex), dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        w4_h_t = torch.from_numpy(np.stack([h[2].astype(np.float32) for h in valid_h], axis=0)).to(dev)
        v9n_h_t = torch.from_numpy(np.stack([encode_v9_ext_norm(h[3]) for h in valid_h], axis=0)).to(dev)
        f1n_h_t = torch.from_numpy(np.stack([encode_f1_ext_norm(h[4]) for h in valid_h], axis=0)).to(dev)
        v10n_h_t = torch.from_numpy(np.stack([encode_v10_ext_norm(h[5]) for h in valid_h], axis=0)).to(dev)
        psn_h_t = torch.from_numpy(np.stack([h[6].astype(np.float32) / PS16_MAX_SHIFT for h in valid_h], axis=0)).to(dev)

        E_real_t = torch.from_numpy(np.stack([np.asarray(h[7]["ec2_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        S_real_t = torch.from_numpy(np.stack([np.asarray(h[7]["sv_emb"], dtype=np.float32) for h in valid_h], axis=0)).to(dev)
        U_real_t = torch.tensor([float(h[7].get("utmos", 3.68)) for h in valid_h], device=dev, dtype=torch.float32)
        losses_h = np.array([float(h[7]["loss"]) for h in valid_h], dtype=np.float64)

        with torch.no_grad():
            hp = [m(u_h_t, bm_h_t, w4_h_t, v9n_h_t, f1n_h_t, v10n_h_t, psn_h_t) for m in models]
            SimO_0_t = F.normalize(torch.stack([p["sim_o"] for p in hp], 0).mean(0), dim=-1)
            E0_t = F.normalize(torch.stack([p["ec2"] for p in hp], 0).mean(0), dim=-1)
            S0_t = F.normalize(torch.stack([p["sv"] for p in hp], 0).mean(0), dim=-1)
            U0_t = torch.stack([p["utmos"] for p in hp], 0).mean(0)

            x_best_np = _pack_164(best_u, best_bm, best_w4, best_v9, best_f1, best_v10, best_ps)
            x_best_t = torch.from_numpy(x_best_np).to(dev)
            dX_t = torch.from_numpy(X_np - x_best_np[None, :]).to(dev)
            dist2 = (dX_t ** 2).sum(dim=-1)
            rank_order = np.argsort(losses_h)
            perf_w = np.ones(len(valid_h), dtype=np.float32)
            for rk_pos, idx_r in enumerate(rank_order[: min(8, len(valid_h))]):
                perf_w[idx_r] = 2.5 if rk_pos == 0 else (1.75 if rk_pos < 4 else 1.25)
            w_loc = torch.exp(-dist2 / 7.5) * torch.from_numpy(perf_w).to(dev)
            w_loc = w_loc / w_loc.mean().clamp_min(1e-6)

            ones = torch.ones((len(valid_h), 1), device=dev, dtype=torch.float32)
            Xa = torch.cat([ones, dX_t], dim=-1)
            Xw = Xa * w_loc[:, None]
            lam_slope = max(5.5, 10.0 - 0.04 * len(valid_h))
            reg = torch.full((dim_x + 1,), lam_slope, device=dev, dtype=torch.float32)
            reg[0] = 0.06
            A_sys = Xw.T @ Xa + torch.diag(reg)

            sol_E = torch.linalg.solve(A_sys, Xw.T @ (E_real_t - E0_t))
            sol_S = torch.linalg.solve(A_sys, Xw.T @ (S_real_t - S0_t))
            sol_U = torch.linalg.solve(A_sys, Xw.T @ (U_real_t - U0_t)[:, None]).squeeze(-1)
            b_ec2, W_ec2 = sol_E[0:1, :], sol_E[1:, :]
            b_sv, W_sv = sol_S[0:1, :], sol_S[1:, :]
            b_utm, w_utm = sol_U[0], sol_U[1:]

            # Nonlinear residual adaptation directly on top of SurrogateV14 `SimO_0_t`!
            has_simo_h = has_tgt_simo and tgt_sim_o_t is not None and all(h[7].get("sim_o_emb") is not None for h in valid_h)
            if has_simo_h:
                SimO_real_t = torch.from_numpy(
                    np.stack([np.asarray(h[7]["sim_o_emb"], dtype=np.float32) for h in valid_h], axis=0)
                ).to(dev)
                lam_so = max(5.2, 10.5 - 0.045 * len(valid_h))
                reg_so = torch.full((dim_x + 1,), lam_so, device=dev, dtype=torch.float32)
                reg_so[0] = 0.05
                A_so = Xw.T @ Xa + torch.diag(reg_so)
                sol_SO = torch.linalg.solve(A_so, Xw.T @ (SimO_real_t - SimO_0_t))
                b_simo, W_simo = sol_SO[0:1, :], sol_SO[1:, :]
            else:
                b_simo = W_simo = None

        top_inc_idx = list(np.argsort(losses_h)[: min(4, len(valid_h))])
        z_best_np = u_to_z(best_u)
        z0_l, bm0_l, w40_l, v90_l, f10_l, v100_l, ps0_l = [], [], [], [], [], [], []
        tr_grid = [0.03, 0.08, 0.16, 0.30]
        utm_fl_l, utm_w_l, tr_w_l, simo_w_l, ec2_w_l = [], [], [], [], []
        for ci in range(pop_per_round):
            src_h = valid_h[top_inc_idx[ci % len(top_inc_idx)]] if ci < 4 else (best_u, best_bm, best_w4, best_v9, best_f1, best_v10, best_ps, best_sc)
            zb = u_to_z(src_h[0])
            fwb, cwb = _bm_to_vec(src_h[1], sex)
            w4b, v9b, f1b, v10b, psb = src_h[2].copy(), src_h[3].copy(), src_h[4].copy(), src_h[5].copy(), src_h[6].copy()
            ns = (0.0 if ci == 0 else (0.12 if ci < 4 else (0.22 if ci < 8 else 0.32))) * trust_scale
            z_try = zb + rng.normal(0.0, ns, size=d) * active_np
            z_try[0] = float(np.clip(z_try[0], z_f0_lo, z_f0_hi))
            z0_l.append(np.clip(z_try, -3.4, 3.4))
            bm0_l.append(np.array([
                fwb + rng.normal(0.0, (0.04 if ci >= 8 else 0.025) * trust_scale if ci > 0 else 0.0),
                cwb + (rng.normal(0.0, 0.015) if (sex == "female" and ci > 0) else 0.0),
            ], dtype=np.float32))
            w40_l.append((w4b + (rng.normal(0.0, 0.025 * trust_scale, size=4) if ci > 0 else 0.0)).astype(np.float32))
            v90_l.append((v9b + (rng.normal(0.0, 0.16 * trust_scale, size=V9_EXT_DIM) * V9_EXT_SCALES if ci > 0 else 0.0)).astype(np.float32))
            f10_l.append((f1b + (rng.normal(0.0, 0.18 * trust_scale, size=F1_EXT_DIM) * F1_EXT_SCALES if ci > 0 else 0.0)).astype(np.float32))
            v100_l.append((v10b + (rng.normal(0.0, 0.16 * trust_scale, size=V10_EXT_DIM) * V10_EXT_SCALES if ci > 0 else 0.0)).astype(np.float32))
            ps0_l.append((psb + (rng.normal(0.0, 0.035 * trust_scale, size=PS16_DIM) if ci > 0 else 0.0)).astype(np.float32))

            tr_w_l.append(tr_grid[ci % len(tr_grid)] / max(trust_scale, 0.65))
            style = ci % 3
            if style == 0:
                utm_fl_l.append(base_utm_fl - 0.04)
                utm_w_l.append(32.0)
                simo_w_l.append(19.0)
                ec2_w_l.append(3.4)
            elif style == 1:
                utm_fl_l.append(base_utm_fl + 0.02)
                utm_w_l.append(48.0)
                simo_w_l.append(17.0)
                ec2_w_l.append(3.0)
            else:
                utm_fl_l.append(base_utm_fl + 0.08)
                utm_w_l.append(68.0)
                simo_w_l.append(15.0)
                ec2_w_l.append(2.6)

        z_param = torch.tensor(np.stack(z0_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        bm_param = torch.tensor(np.stack(bm0_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        w4_param = torch.tensor(np.stack(w40_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        v9_param = torch.tensor(np.stack(v90_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        f1_param = torch.tensor(np.stack(f10_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        v10_param = torch.tensor(np.stack(v100_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        ps_param = torch.tensor(np.stack(ps0_l, axis=0), device=dev, dtype=torch.float32, requires_grad=True)
        z_fixed_row = torch.tensor(z_best_np, device=dev, dtype=torch.float32)[None, :]
        w4_scale_t = torch.from_numpy(w4_scale).to(dev)[None, :]

        utm_fl_t = torch.tensor(utm_fl_l, device=dev, dtype=torch.float32)
        utm_w_t = torch.tensor(utm_w_l, device=dev, dtype=torch.float32)
        tr_w_t = torch.tensor(tr_w_l, device=dev, dtype=torch.float32)
        simo_w_t = torch.tensor(simo_w_l, device=dev, dtype=torch.float32)
        ec2_w_t = torch.tensor(ec2_w_l, device=dev, dtype=torch.float32)

        lr_base = 0.050 * trust_scale
        opt = torch.optim.Adam([
            {"params": [z_param], "lr": lr_base},
            {"params": [bm_param], "lr": lr_base * 0.14},
            {"params": [w4_param], "lr": lr_base * 0.16},
            {"params": [v9_param], "lr": lr_base * 0.42},
            {"params": [f1_param], "lr": lr_base * 0.46},
            {"params": [v10_param], "lr": lr_base * 0.44},
            {"params": [ps_param], "lr": lr_base * 0.38},
        ])

        best_p_loss = torch.full((pop_per_round,), float("inf"), device=dev)
        best_p_u = torch.sigmoid(z_param.detach())
        best_p_bm = bm_param.detach().clone()
        best_p_w4 = w4_param.detach().clone()
        best_p_v9 = v9_param.detach().clone()
        best_p_f1 = f1_param.detach().clone()
        best_p_v10 = v10_param.detach().clone()
        best_p_ps = ps_param.detach().clone()

        for st in range(adam_steps):
            frac = st / max(adam_steps - 1, 1)
            sc_lr = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for gi, mult in enumerate((1.0, 0.14, 0.16, 0.42, 0.46, 0.44, 0.38)):
                opt.param_groups[gi]["lr"] = lr_base * mult * sc_lr

            z_clamped = z_param.clamp(-3.5, 3.5)
            z_f0_c = z_clamped[:, 0:1].clamp(z_f0_lo, z_f0_hi)
            z_body = torch.cat([z_f0_c, z_clamped[:, 1:]], dim=-1)
            z_eff = z_fixed_row * (1.0 - mask_t[None, :]) + z_body * mask_t[None, :]
            u_eff = torch.sigmoid(z_eff)

            bm_eff, l_bm_f = _bm_eff_and_loss(bm_param, sex, f0_center_hz, fw_hi_m, fw_lo_f, female_w=0.24, male_w=0.26)
            w4_eff = torch.clamp(w4_param, w4_lo, w4_hi)
            v9_eff = torch.clamp(v9_param, v9_lo, v9_hi)
            f1_eff = torch.clamp(f1_param, f1_lo, f1_hi)
            v10_eff = torch.clamp(v10_param, v10_lo, v10_hi)
            ps_eff = torch.clamp(ps_param, -0.24, 0.24)
            v9n_eff = v9_eff / v9_sc
            f1n_eff = f1_eff / f1_sc
            v10n_eff = v10_eff / v10_sc
            psn_eff = ps_eff / PS16_MAX_SHIFT

            preds = [m(u_eff, bm_eff, w4_eff, v9n_eff, f1n_eff, v10n_eff, psn_eff) for m in models]
            simo_s = torch.stack([p["sim_o"] for p in preds], 0)
            ec2_s = torch.stack([p["ec2"] for p in preds], 0)
            sv_s = torch.stack([p["sv"] for p in preds], 0)
            utm_s = torch.stack([p["utmos"] for p in preds], 0)
            lpc_m = torch.stack([p["lpc"] for p in preds], 0).mean(0)

            simo_0 = F.normalize(simo_s.mean(0), dim=-1)
            ec2_0 = F.normalize(ec2_s.mean(0), dim=-1)
            sv_0 = F.normalize(sv_s.mean(0), dim=-1)
            utm_0 = utm_s.mean(0)
            simo_unc = (1.0 - (simo_s * simo_0[None, :, :]).sum(-1)).mean(0)
            ec2_unc = (1.0 - (ec2_s * ec2_0[None, :, :]).sum(-1)).mean(0)

            x_cur = torch.cat([u_eff, bm_eff, w4_eff / w4_scale_t, v9n_eff, f1n_eff, v10n_eff, psn_eff], dim=-1)
            dx_cur = x_cur - x_best_t[None, :]
            dx_cap = torch.tanh(dx_cur / 0.85) * 0.85

            ec2_hat = F.normalize(ec2_0 + b_ec2 + dx_cap @ W_ec2, dim=-1)
            sv_hat = F.normalize(sv_0 + b_sv + dx_cap @ W_sv, dim=-1)
            utm_hat = utm_0 - 0.35 * utm_s.std(0) + b_utm + (dx_cap @ w_utm)

            cos_sv = (sv_hat * tgt_sv).sum(-1)
            cos_ec2 = (ec2_hat * tgt_ec2).sum(-1) if has_ec2 else torch.zeros_like(cos_sv)
            ec2_obj = (0.84 * cos_ec2 + 0.16 * (ec2_hat * tgt_ec2_perp).sum(-1)) if tgt_ec2_perp is not None else cos_ec2

            if tgt_sim_o_t is not None:
                if b_simo is not None and W_simo is not None:
                    simo_hat = F.normalize(simo_0 + b_simo + dx_cap @ W_simo, dim=-1)
                else:
                    simo_hat = simo_0
                cos_simo = (simo_hat * tgt_sim_o_t).sum(-1)
                simo_obj = (0.86 * cos_simo + 0.14 * (simo_hat * tgt_sim_o_perp).sum(-1)) if tgt_sim_o_perp is not None else cos_simo
                l_simo = simo_w_t * (1.0 - simo_obj)
            else:
                l_simo = torch.zeros_like(cos_sv)

            l_ec2 = (ec2_w_t * (1.0 - ec2_obj)) if has_ec2 else torch.zeros_like(cos_sv)
            l_sv = 1.10 * (1.0 - cos_sv)
            l_lpc = (0.28 if has_channel_color else 0.65) * ((_detilt(lpc_m) - tgt_lpc_dt).abs().sum(-1) / w_lpc.sum().clamp_min(1.0))
            l_unc = 8.0 * simo_unc + 3.5 * ec2_unc
            u_drop = F.relu(utm_fl_t - utm_hat)
            l_utm = 8.0 * u_drop + utm_w_t * u_drop.pow(2)
            l_tr = tr_w_t * (dx_cur ** 2).mean(-1) * 14.0
            l_def = 0.011 * (((z_eff - z_def_t[None, :]) ** 2) * (mask_t * reg_w_t)[None, :]).mean(-1)
            l_v9 = 0.07 * (v9_prior_w * (v9n_eff ** 2)).mean(-1)
            l_f1 = (f1_prior_w * (f1n_eff ** 2)).mean(-1)
            l_v10 = 0.05 * (v10n_eff[:, :7] ** 2).mean(-1) + w_rate_reg * ((v10_eff[:, 7] - rate_prior_t) / 0.20) ** 2
            l_ps = 0.07 * (psn_eff ** 2).mean(-1)

            per_loss = l_simo + l_ec2 + l_sv + l_lpc + l_unc + l_utm + l_tr + l_def + l_v9 + l_f1 + l_v10 + l_ps + l_bm_f
            with torch.no_grad():
                imp = per_loss < best_p_loss
                best_p_loss = torch.where(imp, per_loss, best_p_loss)
                best_p_u = torch.where(imp[:, None], u_eff, best_p_u)
                best_p_bm = torch.where(imp[:, None], bm_eff, best_p_bm)
                best_p_w4 = torch.where(imp[:, None], w4_eff, best_p_w4)
                best_p_v9 = torch.where(imp[:, None], v9_eff, best_p_v9)
                best_p_f1 = torch.where(imp[:, None], f1_eff, best_p_f1)
                best_p_v10 = torch.where(imp[:, None], v10_eff, best_p_v10)
                best_p_ps = torch.where(imp[:, None], ps_eff, best_p_ps)
            opt.zero_grad()
            per_loss.sum().backward()
            opt.step()

        u_sol = best_p_u.detach().cpu().numpy().astype(np.float64)
        bm_sol = best_p_bm.detach().cpu().numpy()
        w4_sol = best_p_w4.detach().cpu().numpy().astype(np.float64)
        v9_sol = best_p_v9.detach().cpu().numpy().astype(np.float64)
        f1_sol = best_p_f1.detach().cpu().numpy().astype(np.float64)
        v10_sol = best_p_v10.detach().cpu().numpy().astype(np.float64)
        ps_sol = best_p_ps.detach().cpu().numpy().astype(np.float64)
        cand_tuples = [
            (u_sol[ci], _decode_bm_obj(sex, float(bm_sol[ci, 0]), float(bm_sol[ci, 1]), fw_hi_m, fw_lo_f), w4_sol[ci], v9_sol[ci], f1_sol[ci], v10_sol[ci], ps_sol[ci])
            for ci in range(pop_per_round)
        ]

        scs = eval_batch_fn(cand_tuples, f"adapt164_r{ri}")
        improved = False
        for (uc, bmc, w4c, v9c, f1c, v10c, psc), sc in zip(cand_tuples, scs):
            history.append((uc.copy(), bmc, w4c.copy(), v9c.copy(), f1c.copy(), v10c.copy(), psc.copy(), dict(sc)))
            if float(sc["loss"]) < float(best_sc["loss"]):
                best_u, best_bm = uc.copy(), bmc
                best_w4, best_v9, best_f1 = w4c.copy(), v9c.copy(), f1c.copy()
                best_v10, best_ps = v10c.copy(), psc.copy()
                best_sc = dict(sc)
                improved = True

        snapshots.append((best_u.copy(), best_bm, best_w4.copy(), best_v9.copy(), best_f1.copy(), best_v10.copy(), best_ps.copy()))
        trust_scale = min(1.30, trust_scale * 1.08) if improved else max(0.65, trust_scale * 0.78)

    if len(history) >= 4:
        ord_by_loss = list(np.argsort([float(h[7]["loss"]) for h in history]))
        top_u_ref = max(float(history[i][7].get("utmos", 3.65)) for i in ord_by_loss[: min(8, len(ord_by_loss))])
        min_utm_soup = max(3.68 if not allow_low_hnr else 3.58, min(base_utm_fl, top_u_ref - 0.08))
        clean_ord = [i for i in ord_by_loss if float(history[i][7].get("utmos", 3.65)) >= min_utm_soup][:4]
        ord_use = clean_ord if len(clean_ord) >= 3 else ord_by_loss[:4]
        ls_top = np.array([float(history[i][7]["loss"]) for i in ord_use], dtype=np.float64)
        w_soup = np.exp(-2.2 * (ls_top - ls_top[0]))
        w_soup /= float(np.sum(w_soup))
        soup_u = sum(float(w_soup[k]) * history[ord_use[k]][0] for k in range(len(ord_use)))
        soup_w4 = sum(float(w_soup[k]) * history[ord_use[k]][2] for k in range(len(ord_use)))
        soup_v9 = sum(float(w_soup[k]) * history[ord_use[k]][3] for k in range(len(ord_use)))
        soup_f1 = sum(float(w_soup[k]) * history[ord_use[k]][4] for k in range(len(ord_use)))
        soup_v10 = sum(float(w_soup[k]) * history[ord_use[k]][5] for k in range(len(ord_use)))
        soup_ps = sum(float(w_soup[k]) * history[ord_use[k]][6] for k in range(len(ord_use)))
        fw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[0] for k in range(len(ord_use)))
        cw_s = sum(float(w_soup[k]) * _bm_to_vec(history[ord_use[k]][1], sex)[1] for k in range(len(ord_use)))
        soup_bm = _decode_bm_obj(sex, fw_s, cw_s, fw_hi_m, fw_lo_f)
        snapshots.append((soup_u.copy(), soup_bm, soup_w4.copy(), soup_v9.copy(), soup_f1.copy(), soup_v10.copy(), soup_ps.copy()))

    return best_u, best_bm, best_w4, best_v9, best_f1, best_v10, best_ps, best_sc, snapshots



