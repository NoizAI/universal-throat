#!/usr/bin/env python3
"""Shared P2MotorNet architecture (100% pre-phonation 100 Hz motor controller) & helpers."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 31
MOTOR_DIM = 12

# 60% of Rust hard clamps so generated motions stay natural & physiological:
# [d_f0_st, d_breath, d_oq, d_sharp, d_asym, d_asp, d_tb_x, d_tb_y, d_jaw, d_lip_ap, d_epi, d_velum]
MAX_AMP = np.array(
    [1.50, 0.15, 0.072, 0.15, 0.12, 0.12, 0.36, 0.27, 0.21, 0.21, 0.15, 0.09],
    dtype=np.float32,
)
# P2MotorNet v2: strictly glottal (0..5) + epilarynx (10), zero tongue/lip/jaw/velum distortion!
ACTIVE_V2_CHANNELS = [0, 1, 2, 3, 4, 5, 10]
MAX_AMP_V2 = np.array(
    [1.35, 0.14, 0.072, 0.15, 0.12, 0.08, 0.0, 0.0, 0.0, 0.0, 0.15, 0.0],
    dtype=np.float32,
)
# P2MotorNet v3: strictly 6 glottal channels (0..5) with gender-specific physiological bounds
ACTIVE_V3_CHANNELS = [0, 1, 2, 3, 4, 5]
MAX_AMP_V3_M = np.array(
    [0.75, 0.14, 0.072, 0.14, 0.12, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
MAX_AMP_V3_F = np.array(
    [1.35, 0.15, 0.072, 0.15, 0.12, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
CHANNEL_NAMES = [
    "d_f0_st",
    "d_breath",
    "d_oq",
    "d_sharp",
    "d_asym",
    "d_asp",
    "d_tb_x",
    "d_tb_y",
    "d_jaw",
    "d_lip_ap",
    "d_epi",
    "d_velum",
]


def binomial_smooth_1d(x: torch.Tensor, passes: int = 2) -> torch.Tensor:
    """Differentiable [0.25, 0.5, 0.25] edge-padded smoothing on [B, T, C]."""
    k = x.new_tensor([0.25, 0.5, 0.25]).view(1, 1, 3)
    c = x.shape[-1]
    weight = k.repeat(c, 1, 1)
    y = x.transpose(1, 2)  # [B, C, T]
    for _ in range(passes):
        yp = F.pad(y, (1, 1), mode="replicate")
        y = F.conv1d(yp, weight, groups=c)
    return y.transpose(1, 2)


def gaussian_smooth_1d(x: torch.Tensor, sigma: float = 6.0) -> torch.Tensor:
    """Differentiable zero-phase Gaussian LP smoothing on [B, T, C] (edge-replicated)."""
    if sigma <= 0.1 or x.shape[1] < 2:
        return x
    rad = max(1, int(math.ceil(2.5 * float(sigma))))
    grid = torch.arange(-rad, rad + 1, dtype=x.dtype, device=x.device)
    ker = torch.exp(-0.5 * (grid / float(sigma)) ** 2)
    ker = ker / ker.sum()
    c = x.shape[-1]
    weight = ker.view(1, 1, -1).repeat(c, 1, 1)
    y = x.transpose(1, 2)  # [B, C, T]
    yp = F.pad(y, (rad, rad), mode="replicate")
    y = F.conv1d(yp, weight, groups=c)
    return y.transpose(1, 2)


def compute_am_flutter(wav_path: str | Path) -> float:
    """10-35 Hz amplitude flutter ratio relative to 1-8 Hz speech envelope energy."""
    import soundfile as sf

    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop = max(1, int(sr) // 100)
    n = len(x) // hop
    if n < 16:
        return 0.0
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    le = np.log(rms + 1e-5)
    L = np.abs(np.fft.rfft(le - float(np.mean(le))))
    freqs = np.fft.rfftfreq(len(le), d=0.01)
    am_lo = float(np.sum(L[(freqs >= 1.0) & (freqs < 8.0)] ** 2))
    am_flut = float(np.sum(L[(freqs >= 10.0) & (freqs <= 35.0)] ** 2))
    return float(am_flut / (am_lo + 1e-9))


def smooth_np(u: np.ndarray, sigma_frames: float = 4.0) -> np.ndarray:
    """Gaussian-smooth a [T, C] motor trajectory along time."""
    if sigma_frames <= 0.1 or u.shape[0] < 3:
        return u.astype(np.float32, copy=True)
    rad = max(1, int(math.ceil(2.5 * sigma_frames)))
    grid = np.arange(-rad, rad + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (grid / float(sigma_frames)) ** 2)
    ker /= np.sum(ker)
    out = np.empty_like(u, dtype=np.float32)
    for c in range(u.shape[1]):
        padded = np.pad(u[:, c], (rad, rad), mode="edge")
        out[:, c] = np.convolve(padded, ker, mode="valid")
    return out


def sample_smooth_motor(
    n_frames: int,
    rng: np.random.Generator,
    scale: float = 0.65,
    sigma_range: tuple[float, float] = (4.0, 12.0),
    active_channels: list[int] | None = None,
    sparse_prob: float = 0.35,
) -> np.ndarray:
    """Sample a smooth low-frequency physiological residual trajectory [T, 12]."""
    raw = rng.normal(0.0, 1.0, size=(n_frames, MOTOR_DIM)).astype(np.float32)
    sigma = float(rng.uniform(*sigma_range))
    sm = smooth_np(raw, sigma_frames=sigma)
    # Normalize variance roughly to unit std per channel after smoothing
    std = np.std(sm, axis=0, keepdims=True) + 1e-5
    sm = sm / std
    # Optionally sparsify channels so individual knobs get clean attribution
    mask = np.ones((1, MOTOR_DIM), dtype=np.float32)
    if active_channels is not None:
        mask[:] = 0.0
        for c in active_channels:
            mask[0, c] = 1.0
    elif rng.random() < sparse_prob:
        keep = rng.random(MOTOR_DIM) < 0.5
        if not np.any(keep):
            keep[int(rng.integers(0, MOTOR_DIM))] = True
        mask[0, ~keep] = 0.0
    # Add occasional slow utterance-level bias (helps systematic speaker/LTAS shift)
    bias = rng.normal(0.0, 0.35, size=(1, MOTOR_DIM)).astype(np.float32)
    u = np.tanh((sm * 0.65 + bias) * scale) * MAX_AMP[None, :] * mask
    return u.astype(np.float32)


class ResDilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float = 0.05) -> None:
        super().__init__()
        pad = dilation
        self.norm1 = nn.LayerNorm(ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=pad, dilation=dilation)
        self.norm2 = nn.LayerNorm(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = F.gelu(self.norm1(x))
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h)))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(h)


class P2MotorNet(nn.Module):
    """5-block residual dilated 1D TCN (~300K params), strictly pre-phonation."""

    def __init__(self, feat_dim: int = FEAT_DIM, motor_dim: int = MOTOR_DIM, ch: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.motor_dim = motor_dim
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.register_buffer("max_amp", torch.from_numpy(MAX_AMP.copy()))
        self.in_proj = nn.Linear(feat_dim, ch)
        self.blocks = nn.ModuleList([ResDilatedBlock(ch, d, dropout=dropout) for d in (1, 2, 4, 8, 16)])
        self.out_norm = nn.LayerNorm(ch)
        self.out_head = nn.Linear(ch, motor_dim)
        # Zero-init output head so Step 0 is exact RouteA_v6_p3 baseline!
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.feat_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)))

    def forward(self, feats: torch.Tensor, alpha: float = 1.0, channel_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = (feats - self.feat_mean) / self.feat_std
        x = self.in_proj(x)
        for blk in self.blocks:
            x = blk(x)
        raw = self.out_head(F.gelu(self.out_norm(x)))
        sm = binomial_smooth_1d(raw, passes=2)
        u = torch.tanh(sm) * self.max_amp * float(alpha)
        if channel_mask is not None:
            u = u * channel_mask
        return u


class P2MotorNetV2(nn.Module):
    """Gender-split 7-channel dilated TCN (glottal 0..5 + epilarynx 10), strictly pre-phonation."""

    def __init__(self, feat_dim: int = FEAT_DIM, motor_dim: int = MOTOR_DIM, ch: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.motor_dim = motor_dim
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.register_buffer("max_amp", torch.from_numpy(MAX_AMP_V2.copy()))
        self.in_proj = nn.Linear(feat_dim, ch)
        self.blocks = nn.ModuleList([ResDilatedBlock(ch, d, dropout=dropout) for d in (1, 2, 4, 8, 16)])
        self.out_norm = nn.LayerNorm(ch)
        self.out_head_m = nn.Linear(ch, motor_dim)
        self.out_head_f = nn.Linear(ch, motor_dim)
        nn.init.zeros_(self.out_head_m.weight)
        nn.init.zeros_(self.out_head_m.bias)
        nn.init.zeros_(self.out_head_f.weight)
        nn.init.zeros_(self.out_head_f.bias)

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.feat_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)))

    def forward(
        self,
        feats: torch.Tensor,
        alpha: float = 1.0,
        channel_mask: torch.Tensor | None = None,
        alpha_m: float | None = None,
        alpha_f: float | None = None,
    ) -> torch.Tensor:
        # Determine pre-phonation body flag from raw last feature BEFORE z-score normalization
        is_fem = (feats[:, 0, -1] > 0.5).to(feats.dtype).view(-1, 1, 1)
        x = (feats - self.feat_mean) / self.feat_std
        x = self.in_proj(x)
        for blk in self.blocks:
            x = blk(x)
        h = F.gelu(self.out_norm(x))
        raw = self.out_head_f(h) * is_fem + self.out_head_m(h) * (1.0 - is_fem)
        sm = binomial_smooth_1d(raw, passes=2)
        am = float(alpha if alpha_m is None else alpha_m)
        af = float(alpha if alpha_f is None else alpha_f)
        a_scale = af * is_fem + am * (1.0 - is_fem)
        u = torch.tanh(sm) * self.max_amp * a_scale
        if channel_mask is not None:
            u = u * channel_mask
        return u


class P2MotorNetV3(nn.Module):
    """Gender-split 6-channel glottal dilated TCN with two-stage physiological Gaussian LP."""

    def __init__(
        self,
        feat_dim: int = FEAT_DIM,
        motor_dim: int = MOTOR_DIM,
        ch: int = 128,
        dropout: float = 0.05,
        sigma: float = 4.5,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.motor_dim = motor_dim
        self.sigma = float(sigma)
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.register_buffer("max_amp_m", torch.from_numpy(MAX_AMP_V3_M.copy()))
        self.register_buffer("max_amp_f", torch.from_numpy(MAX_AMP_V3_F.copy()))
        self.in_proj = nn.Linear(feat_dim, ch)
        self.blocks = nn.ModuleList([ResDilatedBlock(ch, d, dropout=dropout) for d in (1, 2, 4, 8, 16)])
        self.out_norm = nn.LayerNorm(ch)
        self.out_head_m = nn.Linear(ch, motor_dim)
        self.out_head_f = nn.Linear(ch, motor_dim)
        nn.init.zeros_(self.out_head_m.weight)
        nn.init.zeros_(self.out_head_m.bias)
        nn.init.zeros_(self.out_head_f.weight)
        nn.init.zeros_(self.out_head_f.bias)

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.feat_std.copy_(torch.from_numpy(np.maximum(std, 1e-4).astype(np.float32)))

    def forward(
        self,
        feats: torch.Tensor,
        alpha: float = 1.0,
        channel_mask: torch.Tensor | None = None,
        alpha_m: float | None = None,
        alpha_f: float | None = None,
    ) -> torch.Tensor:
        # Determine pre-phonation body flag from raw last feature BEFORE z-score normalization
        is_fem = (feats[:, 0, -1] > 0.5).to(feats.dtype).view(-1, 1, 1)
        x = (feats - self.feat_mean) / self.feat_std
        x = self.in_proj(x)
        for blk in self.blocks:
            x = blk(x)
        h = F.gelu(self.out_norm(x))
        raw = self.out_head_f(h) * is_fem + self.out_head_m(h) * (1.0 - is_fem)
        u_unit = gaussian_smooth_1d(torch.tanh(gaussian_smooth_1d(raw, sigma=self.sigma)), sigma=self.sigma)
        am = float(alpha if alpha_m is None else alpha_m)
        af = float(alpha if alpha_f is None else alpha_f)
        a_scale = af * is_fem + am * (1.0 - is_fem)
        amp = self.max_amp_f * is_fem + self.max_amp_m * (1.0 - is_fem)
        u = u_unit * amp * a_scale
        if channel_mask is not None:
            u = u * channel_mask
        return u


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def extract_plan_features_daemon(
    daemon: Any,
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Call chimera_v6_p3 daemon `plan_features` sharing exact render replanning."""
    daemon.ensure_plans(items)
    jobs = []
    for it in items:
        is_f = it["body"] == "female"
        j: dict[str, Any] = {"plan_id": it["id"], "stem": it["id"]}
        prof = cfg.get("profile_female" if is_f else "profile_male")
        v2 = cfg.get("v2_female" if is_f else "v2_male")
        if prof:
            j["profile"] = prof
        if v2:
            j["v2"] = v2
        jobs.append(j)
    resp = daemon._call({"cmd": "plan_features", "jobs": jobs})
    out: dict[str, dict[str, Any]] = {}
    for row in resp["items"]:
        arr = np.asarray(row["features"], dtype=np.float32)
        assert arr.ndim == 2 and arr.shape[1] == FEAT_DIM, f"bad plan_features shape: {arr.shape}"
        assert np.all(np.isfinite(arr)), f"non-finite plan_features for {row['stem']}"
        out[row["stem"]] = {
            "stem": row["stem"],
            "n_frames": int(row["n_frames"]),
            "dt": float(row["dt"]),
            "end": float(row["end"]),
            "is_female": bool(row["is_female"]),
            "base_f0": float(row["base_f0"]),
            "features": arr,
        }
    return out


def render_with_motor_daemon(
    daemon: Any,
    items: list[dict[str, Any]],
    tracks: dict[str, np.ndarray | None],
    out_dir: Path,
    cfg: dict[str, Any],
    stems: dict[str, str] | None = None,
) -> float:
    """Render pure-physics WAVs via chimera_v6_p3 with optional 100 Hz motor tracks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    daemon.ensure_plans(items)
    jobs = []
    for it in items:
        iid = it["id"]
        is_f = it["body"] == "female"
        stem = stems[iid] if stems else iid
        j: dict[str, Any] = {"plan_id": iid, "stem": stem}
        prof = cfg.get("profile_female" if is_f else "profile_male")
        v2 = cfg.get("v2_female" if is_f else "v2_male")
        if prof:
            j["profile"] = prof
        if v2:
            j["v2"] = v2
        tr = tracks.get(iid)
        if tr is not None:
            tr_c = np.clip(np.nan_to_num(tr, nan=0.0, posinf=0.0, neginf=0.0), -MAX_AMP / 0.6, MAX_AMP / 0.6)
            j["motor_track_100hz"] = np.round(tr_c.astype(np.float64), 4).tolist()
        jobs.append(j)
    t0 = time.monotonic()
    daemon._call({
        "cmd": "render",
        "out_dir": str(out_dir),
        "disable_cavity": True,
        "jobs": jobs,
    })
    return time.monotonic() - t0


def load_p2_motor(ckpt_path: Path, device: torch.device | str = "cpu") -> P2MotorNet | P2MotorNetV2 | P2MotorNetV3:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    arch = ck.get("arch", "p2_v1")
    if arch == "p2_v3_phys_lp":
        net: P2MotorNet | P2MotorNetV2 | P2MotorNetV3 = P2MotorNetV3(
            feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
            motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
            ch=int(ck.get("ch", 128)),
            sigma=float(ck.get("sigma", 4.5)),
        ).to(device).eval()
    elif arch == "p2_v2_gender":
        net = P2MotorNetV2(
            feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
            motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
            ch=int(ck.get("ch", 128)),
        ).to(device).eval()
    else:
        net = P2MotorNet(
            feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
            motor_dim=int(ck.get("motor_dim", MOTOR_DIM)),
            ch=int(ck.get("ch", 128)),
        ).to(device).eval()
    net.load_state_dict(ck["state_dict"])
    return net


@torch.no_grad()
def predict_motor_tracks(
    net: P2MotorNet | P2MotorNetV2 | P2MotorNetV3,
    pf_map: dict[str, dict[str, Any]],
    device: torch.device | str = "cpu",
    alpha: float = 1.0,
    channel_mask: list[float] | None = None,
    alpha_m: float | None = None,
    alpha_f: float | None = None,
) -> dict[str, np.ndarray]:
    cm = None
    if channel_mask is not None:
        cm = torch.tensor(channel_mask, dtype=torch.float32, device=device).view(1, 1, MOTOR_DIM)
    out: dict[str, np.ndarray] = {}
    net.eval()
    is_split = isinstance(net, (P2MotorNetV2, P2MotorNetV3))
    for iid, row in pf_map.items():
        x = torch.from_numpy(row["features"]).unsqueeze(0).to(device)
        if is_split:
            u = net(x, alpha=alpha, channel_mask=cm, alpha_m=alpha_m, alpha_f=alpha_f).squeeze(0).cpu().numpy()
        else:
            a_eff = (alpha_f if row.get("is_female") else alpha_m) if (alpha_m is not None and alpha_f is not None) else alpha
            u = net(x, alpha=a_eff, channel_mask=cm).squeeze(0).cpu().numpy()
        out[iid] = u.astype(np.float32)
    return out
