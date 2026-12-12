#!/usr/bin/env python3
"""Chassis v8 PhysicalVoiceEncoder (instant <0.15s zero-shot) & DifferentiableForwardSurrogate Ensemble (GPU grad-opt).

100% pure-physical parameter inversion:
  - `PhysicalVoiceEncoder`: maps 959-d speaker acoustic/neural fingerprint
    (WavLM-SV 512 + ECAPA2 192 + Log-Mel mean/std 160 + 24kHz LPC-22 voiced env 64 + 6-band dB + 11-d GPU source stats + 14-d dynamic range stats)
    -> normalized physical VoiceProfile vector `u in (0, 1)^D`.
  - `DifferentiableForwardSurrogate`: 3-member Deep Ensemble mapping `(u, is_female)`
    -> predicted `(WavLM-SV, ECAPA2, Log-Mel mean/std, LPC-22 env, 6-band dB, 11-d source stats, 14-d dyn stats, UTMOS)`.
    Because its input is ALWAYS a valid physical `u`, it has ZERO input domain shift on real human voices;
    multi-start GPU Adam optimization (`surrogate_optimize_profile`) projects any unseen real human directly
    onto the CHIMERA physical manifold while enforcing `UTMOS >= 3.74`, noise/prosody guardrails, and ensemble confidence!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from param_space import (
    CLEAN_GLOTTAL_KEYS,
    F1_EXT_BOUNDS,
    F1_EXT_DIM,
    F1_EXT_SCALES,
    LASER_ALL_KEYS,
    MUFFLE_RISK_KEYS,
    PROSODY_KEYS,
    TRACT_KEYS,
    V5_AFFINE_KEYS,
    V5_COSINE_KEYS,
    V9_EXT_BOUNDS,
    V9_EXT_DIM,
    V9_EXT_SCALES,
    V10_EXT_BOUNDS,
    V10_EXT_DIM,
    V10_EXT_SCALES,
    WALL_DAMP_KEYS,
    all_specs,
    default_u,
    profile_to_u,
    u_to_profile,
    u_to_z,
)
from tts_losses import ModernTTSLossEngine, TargetCache

FEAT_DIM_V7 = 512 + 192 + 80 + 80 + 64 + 6 + 11  # 945
FEAT_DIM_V8 = FEAT_DIM_V7 + 14  # 959
FEAT_DIM = FEAT_DIM_V8
_LPC_SRC_IDX = np.linspace(5.0, 171.0, 64, dtype=np.float32)  # 234 Hz .. 8015 Hz at 24 kHz / 512 FFT


def lpc_env_64_from_frames(lpc_env_db: np.ndarray | None, mel_db: np.ndarray | None) -> np.ndarray:
    """Compute voiced-frame mean 24 kHz LPC-22 envelope (234..8015 Hz) binned to 64 normalized dims."""
    if lpc_env_db is None or len(lpc_env_db) == 0:
        return np.zeros(64, dtype=np.float32)
    env = np.asarray(lpc_env_db, dtype=np.float32)
    if mel_db is not None and len(mel_db) >= 4:
        n_min = min(len(env), len(mel_db))
        e_v = np.mean(mel_db[:n_min, 4:44], axis=1)
        thr = float(np.percentile(e_v, 88)) - 16.0
        mask = e_v >= thr
        if int(np.sum(mask)) >= 4:
            env = env[:n_min][mask]
    mean_257 = env.mean(axis=0)  # [257]
    # Linear interpolation onto 64 bins covering 234..8015 Hz
    lo_i = np.floor(_LPC_SRC_IDX).astype(np.int64)
    hi_i = np.minimum(lo_i + 1, len(mean_257) - 1)
    frac = _LPC_SRC_IDX - lo_i
    b64 = (1.0 - frac) * mean_257[lo_i] + frac * mean_257[hi_i]
    b64 = (b64 - float(b64.mean())) / 12.0
    return np.ascontiguousarray(b64, dtype=np.float32)


def build_feature_vector_v8(
    sv_emb_cm: np.ndarray,
    ecapa2_emb_cm: np.ndarray | None,
    mel_mean: np.ndarray,
    mel_std: np.ndarray,
    lpc_env_64: np.ndarray,
    band_db: np.ndarray,
    gpu_src_stats: dict[str, Any] | None,
    f0_override: float | None = None,
) -> np.ndarray:
    """Pack utterance acoustic/neural stats into a loudness-invariant 959-d float32 vector."""
    sv = np.asarray(sv_emb_cm, dtype=np.float32)
    sv = sv / (float(np.linalg.norm(sv)) + 1e-8)
    if ecapa2_emb_cm is not None:
        ec2 = np.asarray(ecapa2_emb_cm, dtype=np.float32)
        ec2 = ec2 / (float(np.linalg.norm(ec2)) + 1e-8)
    else:
        ec2 = np.zeros(192, dtype=np.float32)
    mel_m = (np.asarray(mel_mean, dtype=np.float32) - float(np.mean(mel_mean))) / 15.0
    mel_s = np.asarray(mel_std, dtype=np.float32) / 15.0
    lpc = np.asarray(lpc_env_64, dtype=np.float32)
    bands = np.asarray(band_db, dtype=np.float32) / 15.0
    st = gpu_src_stats or {}
    f0_v = float(f0_override) if (f0_override is not None and f0_override > 45.0) else float(st.get("f0_med", 130.0))
    src = np.array(
        [
            math.log(max(f0_v, 45.0) / 130.0),
            (float(st.get("hnr_mean", 12.0)) - 12.0) / 6.0,
            (float(st.get("hnr_b0", 12.0)) - 12.0) / 6.0,
            (float(st.get("hnr_b1", 4.0)) - 4.0) / 6.0,
            (float(st.get("hnr_b2", -2.0)) + 2.0) / 6.0,
            (float(st.get("hnr_b3", -6.0)) + 6.0) / 6.0,
            float(st.get("h1h2_mean", 0.0)) / 8.0,
            (float(st.get("h1h2_std", 3.5)) - 3.5) / 3.0,
            float(st.get("h1a1", 0.0)) / 12.0,
            (float(st.get("h1a2", 8.0)) - 8.0) / 12.0,
            (float(st.get("h1a3", 18.0)) - 18.0) / 12.0,
        ],
        dtype=np.float32,
    )
    mel_hi_s = float(np.mean(mel_std[50:])) if len(mel_std) > 50 else 8.5
    dyn = np.array(
        [
            (float(st.get("env_p95_p15", 19.5)) - 19.5) / 4.0,
            (float(st.get("crest_db", 18.0)) - 18.0) / 2.5,
            (float(st.get("q1_q4_db", 6.0)) - 6.0) / 3.0,
            (float(st.get("f0_iqr_st", 3.8)) - 3.8) / 2.0,
            (float(st.get("f0_p90_p10_st", 6.8)) - 6.8) / 3.0,
            (float(st.get("f0_drop_st", 3.8)) - 3.8) / 3.0,
            float(st.get("h1h2_tail_lift", 0.0)) / 4.0,
            (float(st.get("h1h2_lo_minus_hi", 4.0)) - 4.0) / 5.0,
            (float(st.get("h1a3_std", 9.5)) - 9.5) / 3.5,
            (float(st.get("hnr_tail_drop", 1.0)) - 1.0) / 3.5,
            (float(st.get("f1_std", 90.0)) - 90.0) / 35.0,
            (float(st.get("f2_std", 380.0)) - 380.0) / 110.0,
            (float(st.get("vsa_log2", 0.12)) - 0.12) / 0.05,
            (float(st.get("mel_hi_std", mel_hi_s)) - 8.5) / 3.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([sv, ec2, mel_m, mel_s, lpc, bands, src, dyn], axis=0)


build_feature_vector_v7 = build_feature_vector_v8


def target_to_feature_v8(t: TargetCache) -> np.ndarray:
    lpc64 = lpc_env_64_from_frames(t.lpc_env_db, t.mel_db)
    f0_med = float(t.praat.get("f0_median", 0.0)) if t.praat else None
    return build_feature_vector_v8(
        t.sv_emb_cm,
        t.ecapa2_emb_cm,
        t.mel_mean,
        t.mel_std,
        lpc64,
        t.band_db,
        t.gpu_src_stats,
        f0_override=f0_med,
    )


target_to_feature_v7 = target_to_feature_v8


def unpack_feature_v8(feat: np.ndarray) -> dict[str, np.ndarray]:
    """Unpack 959-d (or legacy 945-d) feature vector into named acoustic components."""
    f = np.asarray(feat, dtype=np.float32)
    out = {
        "sv": f[0:512],
        "ec2": f[512:704],
        "mel_m": f[704:784],
        "mel_s": f[784:864],
        "lpc": f[864:928],
        "bands": f[928:934],
        "src": f[934:945],
    }
    if len(f) >= FEAT_DIM_V8:
        out["dyn"] = f[945:959]
    return out


unpack_feature_v7 = unpack_feature_v8


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PhysicalVoiceEncoder(nn.Module):
    """Inverse physical encoder: (audio_features_945, is_female) -> normalized u in (0, 1)^D."""

    def __init__(self, in_dim: int = FEAT_DIM_V8, out_dim: int = 108, hidden: int = 640, n_blocks: int = 4, dropout: float = 0.16):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.out_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor, is_female: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, is_female.unsqueeze(-1)], dim=-1)
        h = self.in_proj(h)
        h = self.blocks(h)
        return torch.sigmoid(self.out_head(h))


IN_DIM_V14 = 256 + FEAT_DIM_V8  # 1215
PS_DIM_V14 = 16
PS_MAX_SHIFT_V14 = 0.28
WIDE4_SCALES_V14 = np.array([0.10, 0.09, 0.34, 0.50], dtype=np.float32)


class WildPhysicalEncoderV14(nn.Module):
    """Inverse 1215D SIM-o-native encoder -> normalized `(u_108, bm_2, wide4_norm_4, v9_14, f1_12, v10_8, ps_16)`."""

    def __init__(
        self,
        in_dim: int = IN_DIM_V14,
        u_dim: int = 108,
        delta_dim: int = 2 + 4 + V9_EXT_DIM + F1_EXT_DIM + V10_EXT_DIM + PS_DIM_V14,
        hidden: int = 896,
        n_blocks: int = 5,
        dropout: float = 0.16,
    ):
        super().__init__()
        self.u_dim = u_dim
        self.delta_dim = delta_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim + 1, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.u_head = nn.Linear(hidden, u_dim)
        self.bm_head = nn.Linear(hidden, 2)
        self.ext_head = nn.Linear(hidden, delta_dim - 2)

    def forward(self, x: torch.Tensor, is_female: torch.Tensor) -> dict[str, torch.Tensor]:
        h = torch.cat([x, is_female.unsqueeze(-1)], dim=-1)
        h = F.silu(self.norm(self.blocks(self.in_proj(h))))
        u = torch.sigmoid(self.u_head(h))
        bm_raw = torch.sigmoid(self.bm_head(h))
        bm = torch.stack([bm_raw[:, 0], 0.25 * bm_raw[:, 1]], dim=-1)
        ext = torch.tanh(self.ext_head(h))
        return {"u": u, "bm": bm, "ext": ext}


class DifferentiableForwardSurrogate(nn.Module):
    """Differentiable forward acoustic emulator: (u in [0,1]^D, is_female) -> acoustic & neural targets."""

    def __init__(self, u_dim: int = 108, hidden: int = 640, n_blocks: int = 4, dropout: float = 0.08, v8_heads: bool = True):
        super().__init__()
        self.v8_heads = bool(v8_heads)
        self.in_proj = nn.Sequential(
            nn.Linear(u_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head_sv = nn.Linear(hidden, 512)
        self.head_ec2 = nn.Linear(hidden, 192)
        self.head_mel = nn.Linear(hidden, 80)
        self.head_lpc = nn.Linear(hidden, 64)
        self.head_bands = nn.Linear(hidden, 6)
        self.head_src = nn.Linear(hidden, 11)
        self.head_utmos = nn.Linear(hidden, 1)
        if self.v8_heads:
            self.head_mel_s = nn.Linear(hidden, 80)
            self.head_dyn = nn.Linear(hidden, 14)

    def forward(self, u: torch.Tensor, is_female: torch.Tensor) -> dict[str, torch.Tensor]:
        # Center u around 0.5 for well-conditioned gradients
        x = torch.cat([2.0 * u - 1.0, is_female.unsqueeze(-1)], dim=-1)
        h = F.silu(self.norm(self.blocks(self.in_proj(x))))
        out = {
            "sv": F.normalize(self.head_sv(h), dim=-1),
            "ec2": F.normalize(self.head_ec2(h), dim=-1),
            "mel_m": self.head_mel(h),
            "lpc": self.head_lpc(h),
            "bands": self.head_bands(h),
            "src": self.head_src(h),
            "utmos": self.head_utmos(h).squeeze(-1),
        }
        if self.v8_heads:
            out["mel_s"] = self.head_mel_s(h)
            out["dyn"] = self.head_dyn(h)
        return out


_MODEL_CACHE: dict[str, Any] = {}


def _load_encoder_v14_cached(ckpt_path: str | Path, dev: torch.device) -> tuple[WildPhysicalEncoderV14, dict[str, Any]]:
    key = f"enc14::{Path(ckpt_path).resolve()}::{dev}"
    mt = Path(ckpt_path).stat().st_mtime
    hit = _MODEL_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1.0:
        return hit[1], hit[2]
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    model = WildPhysicalEncoderV14(
        in_dim=int(ckpt["in_dim"]),
        u_dim=int(ckpt["u_dim"]),
        delta_dim=int(ckpt["delta_dim"]),
        hidden=int(ckpt.get("hidden", 896)),
        n_blocks=int(ckpt.get("n_blocks", 5)),
        dropout=0.0,
    ).to(dev).eval()
    model.load_state_dict(ckpt["state_dict"])
    _MODEL_CACHE[key] = (mt, model, ckpt)
    return model, ckpt


def _load_encoder_cached(ckpt_path: str | Path, dev: torch.device) -> tuple[PhysicalVoiceEncoder, dict[str, Any]]:
    key = f"enc::{Path(ckpt_path).resolve()}::{dev}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    model = PhysicalVoiceEncoder(
        in_dim=int(ckpt["in_dim"]),
        out_dim=int(ckpt["out_dim"]),
        hidden=int(ckpt.get("hidden", 640)),
        n_blocks=int(ckpt.get("n_blocks", 4)),
        dropout=0.0,
    ).to(dev).eval()
    model.load_state_dict(ckpt["state_dict"])
    _MODEL_CACHE[key] = (model, ckpt)
    return model, ckpt


def _load_surrogate_cached(ckpt_path: str | Path, dev: torch.device) -> tuple[list[DifferentiableForwardSurrogate], dict[str, Any]]:
    key = f"surr::{Path(ckpt_path).resolve()}::{dev}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    models: list[DifferentiableForwardSurrogate] = []
    for sd in ckpt["state_dicts"]:
        m = DifferentiableForwardSurrogate(
            u_dim=int(ckpt["u_dim"]),
            hidden=int(ckpt.get("hidden", 640)),
            n_blocks=int(ckpt.get("n_blocks", 4)),
            dropout=0.0,
            v8_heads=bool(ckpt.get("v8_heads", False)),
        ).to(dev).eval()
        m.load_state_dict(sd)
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    _MODEL_CACHE[key] = (models, ckpt)
    return models, ckpt


def _targets_avg_feature(targets: list[TargetCache]) -> np.ndarray:
    feats = np.stack([target_to_feature_v7(t) for t in targets], axis=0)
    avg = feats.mean(axis=0)
    # Re-normalize averaged speaker embeddings so centroid stays unit norm
    sv = avg[0:512]
    avg[0:512] = sv / (float(np.linalg.norm(sv)) + 1e-8)
    ec2 = avg[512:704]
    n_ec = float(np.linalg.norm(ec2))
    if n_ec > 1e-6:
        avg[512:704] = ec2 / n_ec
    return avg


def _calibrated_f0_and_accent(targets: list[TargetCache], sex: str) -> tuple[float, float, float]:
    f0_med = float(np.median([t.praat["f0_median"] for t in targets]))
    # Empirical CHIMERA Conformer spoken median F0 / profile f0Hz ratio
    f0_ratio = 0.965 if sex == "female" else 0.975
    f0_cal = float(np.clip(f0_med / f0_ratio, 62.0, 315.0))
    iqr = float(np.median([t.praat["f0_iqr_st"] for t in targets]))
    # Sex-specific realized stock CHCF0002 IQR baseline (`3.27 st` female, `3.10 st` male)
    base_iqr = 3.27 if sex == "female" else 3.10
    ratio = iqr / base_iqr
    accent_est = float(np.clip(0.22 * ratio, 0.10, 0.40))
    f0_gain = float(np.clip(ratio, 0.68, 1.70))
    return f0_cal, accent_est, f0_gain


@torch.inference_mode()
def predict_profile_from_targets(
    ckpt_path: str | Path,
    targets: list[TargetCache],
    *,
    sex_override: str | None = None,
    name: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Predict a CHIMERA Chassis v8 VoiceProfile from 1..N TargetCache clips in <50 ms."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = _load_encoder_cached(ckpt_path, dev)
    mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feat_std"], dtype=np.float32)
    in_dim = int(ckpt["in_dim"])

    sex = sex_override
    if sex is None:
        votes = [t.praat["sex"] for t in targets]
        sex = "female" if votes.count("female") > len(votes) / 2 else "male"

    feat_avg = _targets_avg_feature(targets)[:in_dim][None, :]
    feat_norm = (feat_avg - mean[None, :]) / np.maximum(std[None, :], 1e-5)

    x = torch.from_numpy(feat_norm).to(dev)
    isf = torch.tensor([1.0 if sex == "female" else 0.0], dtype=torch.float32, device=dev)
    u_pred = model(x, isf)[0].cpu().numpy().astype(np.float64)

    specs = all_specs(sex, include_f0=True)
    u_def = default_u(sex, include_f0=True)
    if len(u_pred) < len(specs):
        u_pred = np.concatenate([u_pred, u_def[len(u_pred) :]], axis=0)
    elif len(u_pred) > len(specs):
        u_pred = u_pred[: len(specs)]

    # Keep inactive muffle-risk keys pinned to stock defaults
    for i, s in enumerate(specs):
        if i > 0 and s.key not in LASER_ALL_KEYS:
            u_pred[i] = u_def[i]

    f0_cal, accent_est, f0_gain_est = _calibrated_f0_and_accent(targets, sex)
    u_pred[0] = specs[0].encode(f0_cal)
    if in_dim < FEAT_DIM_V8:
        key_idx = {s.key: i for i, s in enumerate(specs)}
        if "f0Gain" in key_idx:
            ig = key_idx["f0Gain"]
            u_pred[ig] = 0.55 * specs[ig].encode(f0_gain_est) + 0.45 * u_pred[ig]
        accent_use = accent_est
    else:
        accent_use = 0.22
    return u_to_profile(u_pred, sex, include_f0=True, accent=accent_use, name=name)


@torch.inference_mode()
def predict_v14_from_targets(
    ckpt_path: str | Path,
    targets: list[TargetCache],
    *,
    sex_override: str | None = None,
    device: str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Predict full 164D Chassis v10 seed `(u_108, bm, w4_4, v9_14, f1_12, v10_8, ps_16)` via SIM-o Encoder v14."""
    p = Path(ckpt_path)
    if not p.exists() or not targets:
        return None
    simo_vecs = [t.sim_o_emb_raw if t.sim_o_emb_raw is not None else t.sim_o_emb_cm for t in targets]
    valid_so = [np.asarray(v, dtype=np.float32) for v in simo_vecs if v is not None]
    if not valid_so:
        return None
    so_avg = np.mean(np.stack(valid_so, axis=0), axis=0).astype(np.float32)
    so_avg /= max(float(np.linalg.norm(so_avg)), 1e-8)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = _load_encoder_v14_cached(p, dev)
    mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feat_std"], dtype=np.float32)
    sex = sex_override
    if sex is None:
        votes = [t.praat["sex"] for t in targets]
        sex = "female" if votes.count("female") > len(votes) / 2 else "male"

    feat8 = _targets_avg_feature(targets)
    x_raw = np.concatenate([so_avg, feat8], axis=0)[: int(ckpt["in_dim"])][None, :]
    x_norm = (x_raw - mean[None, :]) / np.maximum(std[None, :], 1e-4)
    out = model(torch.from_numpy(x_norm).to(dev), torch.tensor([1.0 if sex == "female" else 0.0], dtype=torch.float32, device=dev))

    u_pred = out["u"][0].cpu().numpy().astype(np.float64)
    specs = all_specs(sex, include_f0=True)
    u_def = default_u(sex, include_f0=True)
    for i, s in enumerate(specs):
        if i > 0 and s.key not in LASER_ALL_KEYS:
            u_pred[i] = u_def[i]
    f0_cal, _, _ = _calibrated_f0_and_accent(targets, sex)
    u_pred[0] = specs[0].encode(f0_cal)

    bm_raw = out["bm"][0].cpu().numpy()
    fw, cw = float(bm_raw[0]), float(bm_raw[1])
    if sex == "male":
        fw = float(np.clip(fw, 0.0, 0.05 if f0_cal < 105.0 else 0.22))
        bm_o: Any = "male" if fw < 0.02 else {"female": round(fw, 3), "child": 0.0}
    else:
        cw = round(float(np.clip(cw, 0.0, 0.14 if f0_cal >= 205.0 else 0.08)), 3)
        fw_floor = 0.85 if f0_cal >= 205.0 else 0.90
        fw = round(float(np.clip(fw, max(fw_floor, 0.93 - cw), 1.0 - cw)), 3)
        bm_o = "female" if (abs(fw - 1.0) < 0.02 and cw < 0.02) else {"female": fw, "child": cw}

    ext = out["ext"][0].cpu().numpy().astype(np.float64)
    w4_sc = np.asarray(ckpt.get("wide4_scales", WIDE4_SCALES_V14.tolist()), dtype=np.float64)
    w4_lo = np.array([-0.06, -0.06, -0.34, -0.15], dtype=np.float64)
    w4_hi = np.array([0.10, 0.09, 0.14, 0.50], dtype=np.float64)
    w4 = np.clip(ext[0:4] * w4_sc, w4_lo, w4_hi)
    v9 = np.clip(ext[4:18] * V9_EXT_SCALES.astype(np.float64), [b[0] for b in V9_EXT_BOUNDS], [b[1] for b in V9_EXT_BOUNDS])
    f1 = np.clip(ext[18:30] * F1_EXT_SCALES.astype(np.float64), [b[0] for b in F1_EXT_BOUNDS], [b[1] for b in F1_EXT_BOUNDS])
    v10 = np.clip(ext[30:38] * V10_EXT_SCALES.astype(np.float64), [b[0] for b in V10_EXT_BOUNDS], [b[1] for b in V10_EXT_BOUNDS])
    ps16 = np.clip(ext[38:54] * PS_MAX_SHIFT_V14, -PS_MAX_SHIFT_V14, PS_MAX_SHIFT_V14)
    return u_pred, bm_o, w4, v9, f1, v10, ps16


V9_FROZEN_KEYS: frozenset[str] = frozenset(
    {
        "vowelDurScale", "articZeta", "articSpeed", "overlap", "endBreath", "breathDyn", "breathSpan",
        "jitterFloor", "shimmerFloor", "returnJitter", "openAspLow", "chinkScale", "posteriorGap",
        "velumBias", "jawOffset", "tbXOffset", "tbYOffset", "sourceDrift",
        "vowelTbXy", "vowelTbYx", "vowelTbXShift", "vowelTbYShift", "vowelJawShift", "vowelRootShift",
    }
)

V9_GUARD_CAPS: tuple[tuple[str, float, float], ...] = (
    ("constrictionNoiseScale", 1.18, 2.5),
    ("teethNoiseScale", 1.20, 2.4),
    ("glottalNoiseScale", 1.18, 2.4),
    ("oralMucosa", 0.18, 3.4),
    ("zipperWedgeMs", 0.30, 3.4),
    ("returnFilletMs", 0.13, 3.4),
    ("openAspiration", 0.65, 3.0),
    ("lipBaffle", 0.92, 3.2),
    ("lipRadiation", 1.54, 2.6),
    ("thermalLossScale", 1.18, 2.6),
    ("pharynxWallR", 1.24, 2.5),
    ("oralWallR", 1.24, 2.5),
    ("wallMassScale", 1.15, 2.5),
    ("mucosaR", 1.24, 2.8),
    ("tracheaRad", 0.23, 2.6),
    ("tracheaScale", 1.14, 2.4),
    ("tracheaAreaScale", 1.28, 2.0),
    ("valleculaScale", 1.65, 2.0),
    ("sphenoidScale", 1.55, 2.2),
    ("fossaScale", 1.28, 2.0),
    ("fossaAreaScale", 1.62, 2.0),
    ("pharynxAreaScale", 1.16, 2.2),
    ("oralAreaScale", 1.16, 2.2),
    ("lipAreaScale", 1.16, 2.2),
    ("vowelTbXx", 1.08, 3.2),
    ("vowelTbYy", 1.08, 3.2),
    ("vowelSpace", 1.08, 3.2),
    ("vowelLipRound", 1.12, 2.6),
    ("vowelJawScale", 1.08, 3.0),
    ("larynxOffset", 0.14, 2.6),
    ("rootOffset", 0.14, 2.6),
    ("f0Gain", 1.22, 2.8),
    ("tension", 0.64, 3.4),
    ("phraseRough", 0.22, 2.6),
)

V9_FLOOR_GUARDS: tuple[tuple[str, float, float], ...] = (
    ("vowelTbXx", 0.92, 3.2),
    ("vowelTbYy", 0.92, 3.2),
    ("vowelSpace", 0.92, 3.2),
    ("vowelLipRound", 0.88, 2.6),
    ("vowelJawScale", 0.92, 3.0),
    ("larynxOffset", -0.14, 2.6),
    ("rootOffset", -0.14, 2.6),
    ("mucosaR", 0.80, 2.8),
    ("tracheaRad", 0.13, 3.0),
    ("tracheaScale", 0.86, 2.4),
    ("tracheaAreaScale", 0.68, 2.0),
    ("valleculaScale", 0.50, 2.2),
    ("sphenoidScale", 0.34, 2.2),
    ("fossaScale", 0.74, 2.0),
    ("fossaAreaScale", 0.65, 2.0),
    ("pharynxAreaScale", 0.84, 2.2),
    ("oralAreaScale", 0.84, 2.2),
    ("lipAreaScale", 0.84, 2.2),
    ("thermalLossScale", 0.85, 2.8),
    ("pharynxWallR", 0.84, 2.8),
    ("oralWallR", 0.84, 2.8),
    ("wallMassScale", 0.86, 2.8),
    ("lipBaffle", 0.46, 2.8),
    ("lipRadiation", 1.14, 2.4),
    ("f0Gain", 0.84, 3.0),
    ("tension", 0.38, 3.2),
    ("sheenScale", 0.26, 2.8),
)

V9_RATIO_PEN_W = 30.0
V9_LEN_DEADZONE = 0.075
V9_LEN_IN_W = 8.0
V9_LEN_OUT_W = 85.0
V9_COS_BASE = 0.032
V9_COS_SLOPE = 0.05
V9_COS_DIFF = 0.06


def v9_prior_weight(key: str, sex: str, *, default_w: float = 1.4) -> float:
    if key in MUFFLE_RISK_KEYS:
        return 3.4
    if key in {"vowelDurScale", "articZeta", "articSpeed", "overlap", "endBreath", "breathDyn", "breathSpan"}:
        return 7.0
    if key in {"chinkScale", "posteriorGap", "jitterFloor", "shimmerFloor", "returnJitter", "openAspLow"}:
        return 4.2
    if key in {"openAspiration", "oralMucosa", "zipperWedgeMs", "returnFilletMs"}:
        return 2.6
    if key in {"larynxOffset", "rootOffset", "velumBias", "velumCoart", "jawOffset", "lipProtOffset", "tbXOffset", "tbYOffset"}:
        return 2.4
    if key in {"tracheaRad", "thermalLossScale", "pharynxWallR", "oralWallR", "wallMassScale", "mucosaR"}:
        return 2.0
    if key in {"constrictionNoiseScale", "teethNoiseScale", "glottalNoiseScale"}:
        return 2.0
    if key in {"vowelSpace", "vowelLipRound", "vowelJawScale", "vowelTbXx", "vowelTbYy"}:
        return 1.6
    if key in {"vowelTbXy", "vowelTbYx", "vowelTbXShift", "vowelTbYShift", "vowelJawShift", "vowelRootShift"}:
        return 2.0
    if key in V5_AFFINE_KEYS:
        return 1.3
    if key == "tension" and sex == "female":
        return 1.2
    if key in {"pharynxScale", "oralScale"}:
        return 1.8
    if key in V5_COSINE_KEYS:
        mode_k = int(key[8:])
        return 0.28 + 0.04 * mode_k
    if key in CLEAN_GLOTTAL_KEYS:
        return 0.70
    if key in PROSODY_KEYS:
        return 1.8
    if key in WALL_DAMP_KEYS:
        return 1.6
    if key in TRACT_KEYS or key == "f0Hz":
        return 0.80
    return default_w


def surrogate_optimize_profile(
    surr_ckpt_path: str | Path,
    targets: list[TargetCache],
    *,
    enc_ckpt_path: str | Path | None = None,
    init_profile: dict[str, Any] | None = None,
    sex_override: str | None = None,
    name: str | None = None,
    steps: int = 360,
    lr: float = 0.055,
    utmos_floor: float = 4.00,
    utmos_weight: float = 1.8,
    prior_weight: float = 0.024,
    n_restarts: int = 8,
    device: str | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Optimize a Chassis v9-phys VoiceProfile via Deep Ensemble Forward Surrogate GPU Adam.

    Returns `(profile_dict, predicted_diagnostics_dict)`.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, ckpt = _load_surrogate_cached(surr_ckpt_path, dev)

    sex = sex_override
    if sex is None:
        votes = [t.praat["sex"] for t in targets]
        sex = "female" if votes.count("female") > len(votes) / 2 else "male"

    specs = all_specs(sex, include_f0=True)
    d = len(specs)
    assert int(ckpt["u_dim"]) == d, f"surrogate u_dim={ckpt['u_dim']} != param_space {d}"

    f0_cal, accent_est, f0_gain_est = _calibrated_f0_and_accent(targets, sex)
    u_def = default_u(sex, include_f0=True, f0_hz=f0_cal)
    f0_ref = 168.0 if sex == "female" else 84.5
    len_f0_prior = float(np.clip((f0_ref / max(f0_cal, 50.0)) ** 0.22, 0.90, 1.12))
    u_prior = u_def.copy()
    for _i, _s in enumerate(specs):
        if _s.key in {"pharynxScale", "oralScale"}:
            u_prior[_i] = _s.encode(len_f0_prior)
    z_def_np = u_to_z(u_prior)

    if init_profile is not None:
        u_start = profile_to_u({**init_profile, "base": sex, "f0Hz": f0_cal}, sex, include_f0=True)
    elif enc_ckpt_path is not None and Path(enc_ckpt_path).exists():
        enc_prof = predict_profile_from_targets(enc_ckpt_path, targets, sex_override=sex, device=str(dev))
        u_start = profile_to_u(enc_prof, sex, include_f0=True)
    else:
        u_start = u_def.copy()
        if "f0Gain" in {s.key for s in specs}:
            ig = [s.key for s in specs].index("f0Gain")
            u_start[ig] = specs[ig].encode(f0_gain_est)
    z_start_np = u_to_z(u_start)

    active_mask_np = np.array([i > 0 and (s.key in LASER_ALL_KEYS) and (s.key not in V9_FROZEN_KEYS) for i, s in enumerate(specs)], dtype=np.float32)

    dim_pw = torch.tensor([v9_prior_weight(s.key, sex, default_w=1.25) for s in specs], device=dev, dtype=torch.float32)
    key_to_idx = {s.key: i for i, s in enumerate(specs)}
    idx_ph = key_to_idx["pharynxScale"]
    idx_or = key_to_idx["oralScale"]
    epi_cap = 0.70 if sex == "female" else 0.86
    epi_flr = 0.46 if sex == "female" else 0.62
    guard_pairs = [
        (key_to_idx[k], specs[key_to_idx[k]].encode(cap), wt)
        for k, cap, wt in (*V9_GUARD_CAPS, ("epilarynx", epi_cap, 2.5))
        if k in key_to_idx
    ]
    floor_pairs = [
        (key_to_idx[k], specs[key_to_idx[k]].encode(flr), wt)
        for k, flr, wt in (*V9_FLOOR_GUARDS, ("epilarynx", epi_flr, 2.5))
        if k in key_to_idx
    ]
    log_len_prior = math.log(len_f0_prior)
    cos_indices = [key_to_idx[f"tractCos{k}"] for k in range(1, 17)]
    cos_lo = specs[cos_indices[0]].lo
    cos_span = specs[cos_indices[0]].hi - cos_lo
    cos_weights = torch.tensor([V9_COS_BASE * (1.0 + V9_COS_SLOPE * k) for k in range(1, 17)], device=dev, dtype=torch.float32)
    ph_spec, or_spec = specs[idx_ph], specs[idx_or]
    ph_log_lo, ph_log_span = math.log(ph_spec.lo), math.log(ph_spec.hi) - math.log(ph_spec.lo)
    or_log_lo, or_log_span = math.log(or_spec.lo), math.log(or_spec.hi) - math.log(or_spec.lo)

    feat_avg = _targets_avg_feature(targets)
    tgt = unpack_feature_v8(feat_avg)
    tgt_sv = torch.from_numpy(tgt["sv"]).to(dev)[None, :]
    tgt_ec2 = torch.from_numpy(tgt["ec2"]).to(dev)[None, :]
    has_ec2 = float(np.linalg.norm(tgt["ec2"])) > 1e-3
    tgt_mel = torch.from_numpy(tgt["mel_m"]).to(dev)[None, :]
    tgt_mel_s = torch.from_numpy(tgt["mel_s"]).to(dev)[None, :]
    tgt_lpc = torch.from_numpy(tgt["lpc"]).to(dev)[None, :]
    tgt_bands = torch.from_numpy(tgt["bands"]).to(dev)[None, :]
    tgt_src = torch.from_numpy(tgt["src"]).to(dev)[None, :]
    tgt_dyn = torch.from_numpy(tgt["dyn"]).to(dev)[None, :] if "dyn" in tgt else None
    has_v8 = bool(ckpt.get("v8_heads", False)) and tgt_dyn is not None
    # Dynamic weights across the 14 dyn targets: emphasize env_p95_p15, crest_db, q1_q4_db, f0_iqr, h12_tail_lift, vsa_log2
    dyn_w = torch.tensor(
        [1.45, 1.35, 1.15, 1.25, 0.85, 0.70, 1.65, 1.05, 0.80, 0.55, 0.80, 1.15, 1.35, 0.90],
        device=dev,
        dtype=torch.float32,
    )[None, :]

    # Build multi-start initial batch [B, D]
    rng = np.random.default_rng(42)
    z0_batch = np.repeat(z_start_np[None, :], n_restarts, axis=0)
    if n_restarts >= 2:
        z0_batch[1] = z_def_np.copy()
    if n_restarts >= 3:
        z0_batch[2] = 0.5 * z_start_np + 0.5 * z_def_np
    for b in range(3, n_restarts):
        z0_batch[b] = z_start_np + rng.normal(0.0, 0.35, size=d) * active_mask_np

    z_def_t = torch.tensor(z_def_np, device=dev, dtype=torch.float32)
    mask_t = torch.tensor(active_mask_np, device=dev, dtype=torch.float32)
    z_fixed = z_def_t[None, :].clone()
    z_fixed[:, 0] = float(z_start_np[0])  # pin F0 to calibrated target F0

    z_param = torch.tensor(z0_batch, device=dev, dtype=torch.float32, requires_grad=True)
    isf_t = torch.full((n_restarts,), 1.0 if sex == "female" else 0.0, device=dev, dtype=torch.float32)
    opt = torch.optim.Adam([z_param], lr=lr)

    best_loss_per = torch.full((n_restarts,), float("inf"), device=dev)
    best_u_per = torch.sigmoid(z_param.detach())

    for st in range(steps):
        # Cosine LR decay
        frac = st / max(steps - 1, 1)
        cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        z_eff = z_fixed * (1.0 - mask_t[None, :]) + z_param.clamp(-4.2, 4.2) * mask_t[None, :]
        u_eff = torch.sigmoid(z_eff)

        preds = [m(u_eff, isf_t) for m in models]
        sv_stack = torch.stack([p["sv"] for p in preds], dim=0)      # [M, B, 512]
        ec2_stack = torch.stack([p["ec2"] for p in preds], dim=0)    # [M, B, 192]
        mel_mean = torch.stack([p["mel_m"] for p in preds], dim=0).mean(dim=0)
        lpc_mean = torch.stack([p["lpc"] for p in preds], dim=0).mean(dim=0)
        band_mean = torch.stack([p["bands"] for p in preds], dim=0).mean(dim=0)
        src_mean = torch.stack([p["src"] for p in preds], dim=0).mean(dim=0)
        utmos_stack = torch.stack([p["utmos"] for p in preds], dim=0)  # [M, B]

        sv_mean = F.normalize(sv_stack.mean(dim=0), dim=-1)
        ec2_mean = F.normalize(ec2_stack.mean(dim=0), dim=-1)
        cos_sv = (sv_mean * tgt_sv).sum(dim=-1)
        cos_ec2 = (ec2_mean * tgt_ec2).sum(dim=-1) if has_ec2 else torch.zeros_like(cos_sv)

        # Epistemic ensemble disagreement penalty prevents adversarial surrogate hallucination
        if len(models) > 1:
            sv_dis = (1.0 - (sv_stack * sv_mean.unsqueeze(0)).sum(dim=-1)).mean(dim=0)
            ec2_dis = (1.0 - (ec2_stack * ec2_mean.unsqueeze(0)).sum(dim=-1)).mean(dim=0)
            utmos_pess = utmos_stack.mean(dim=0) - 0.5 * utmos_stack.std(dim=0)
        else:
            sv_dis = torch.zeros_like(cos_sv)
            ec2_dis = torch.zeros_like(cos_sv)
            utmos_pess = utmos_stack[0]

        l_sv = 3.40 * (1.0 - cos_sv)
        l_ec2 = (7.20 * (1.0 - cos_ec2)) if has_ec2 else torch.zeros_like(l_sv)
        l_mel = 1.25 * (mel_mean - tgt_mel).abs().mean(dim=-1)
        l_lpc = 1.65 * (lpc_mean - tgt_lpc).abs().mean(dim=-1)
        l_band = 0.90 * (band_mean - tgt_bands).abs().mean(dim=-1)
        # Skip index 0 (F0) in src_mean since F0 is pinned; weight 4-band HNR + H1-H2 + H1-A1/A2/A3
        l_src = 0.85 * (src_mean[:, 1:] - tgt_src[:, 1:]).abs().mean(dim=-1)
        l_dyn = torch.zeros_like(l_sv)
        if has_v8 and "dyn" in preds[0] and tgt_dyn is not None:
            mel_s_mean = torch.stack([p["mel_s"] for p in preds], dim=0).mean(dim=0)
            dyn_mean = torch.stack([p["dyn"] for p in preds], dim=0).mean(dim=0)
            l_mel_s = 0.90 * (mel_s_mean - tgt_mel_s).abs().mean(dim=-1)
            l_dyn_core = 1.25 * ((dyn_mean - tgt_dyn).abs() * dyn_w).mean(dim=-1)
            # Soft directional hinge preventing female dynamic compression below target
            shortfall = F.relu(tgt_dyn[:, [0, 1, 2, 3, 11, 12]] - dyn_mean[:, [0, 1, 2, 3, 11, 12]])
            l_dyn = l_mel_s + l_dyn_core + 0.70 * shortfall.pow(2).sum(dim=-1)
        l_utm = 22.0 * F.relu(utmos_floor - utmos_pess).pow(2) - utmos_weight * (utmos_pess - utmos_floor).clamp(-0.50, 0.35)
        l_unc = 2.2 * sv_dis + 2.6 * ec2_dis

        log_ph = ph_log_lo + u_eff[:, idx_ph] * ph_log_span
        log_or = or_log_lo + u_eff[:, idx_or] * or_log_span
        l_ratio = V9_RATIO_PEN_W * (log_ph - log_or).pow(2)
        l_len = V9_LEN_IN_W * ((log_ph - log_len_prior).pow(2) + (log_or - log_len_prior).pow(2)) + V9_LEN_OUT_W * (
            F.relu((log_ph - log_len_prior).abs() - V9_LEN_DEADZONE).pow(2)
            + F.relu((log_or - log_len_prior).abs() - V9_LEN_DEADZONE).pow(2)
        )
        l_prior = prior_weight * (dim_pw[None, :] * ((z_eff - z_def_t[None, :]) ** 2) * mask_t[None, :]).sum(dim=-1) / mask_t.sum().clamp_min(1.0)
        cos_phys = cos_lo + u_eff[:, cos_indices] * cos_span
        l_cos = (cos_weights[None, :] * cos_phys.pow(2)).sum(dim=-1) + V9_COS_DIFF * (cos_phys[:, 8:] - cos_phys[:, 7:-1]).pow(2).sum(dim=-1)
        l_guard = torch.zeros_like(l_sv)
        for g_idx, g_cap, g_wt in guard_pairs:
            l_guard = l_guard + g_wt * F.relu((u_eff[:, g_idx] - g_cap) / 0.14).pow(2)
        for f_idx, f_min, f_wt in floor_pairs:
            l_guard = l_guard + f_wt * F.relu((f_min - u_eff[:, f_idx]) / 0.14).pow(2)

        per_loss = l_sv + l_ec2 + l_mel + l_lpc + l_band + l_src + l_dyn + l_utm + l_unc + l_ratio + l_len + l_prior + l_cos + l_guard
        with torch.no_grad():
            improved = per_loss < best_loss_per
            best_loss_per = torch.where(improved, per_loss, best_loss_per)
            best_u_per = torch.where(improved[:, None], u_eff, best_u_per)

        opt.zero_grad()
        per_loss.sum().backward()
        opt.step()

    with torch.inference_mode():
        best_i = int(torch.argmin(best_loss_per).item())
        u_best = best_u_per[best_i].cpu().numpy().astype(np.float64)
        u_t = best_u_per[best_i : best_i + 1]
        isf_1 = isf_t[:1]
        preds_b = [m(u_t, isf_1) for m in models]
        sv_b = F.normalize(torch.stack([p["sv"] for p in preds_b], dim=0).mean(dim=0), dim=-1)
        ec2_b = F.normalize(torch.stack([p["ec2"] for p in preds_b], dim=0).mean(dim=0), dim=-1)
        utm_b = float(torch.stack([p["utmos"] for p in preds_b], dim=0).mean().item())
        diag = {
            "pred_sv_cos": round(float((sv_b * tgt_sv).sum().item()), 4),
            "pred_ec2_cos": round(float((ec2_b * tgt_ec2).sum().item()), 4) if has_ec2 else 0.0,
            "pred_utmos": round(utm_b, 3),
            "surr_loss": round(float(best_loss_per[best_i].item()), 4),
        }

    accent_use = 0.22 if has_v8 else accent_est
    prof = u_to_profile(u_best, sex, include_f0=True, accent=accent_use, name=name)
    return prof, diag


def main() -> None:
    ap = argparse.ArgumentParser(description="Instant zero-shot & surrogate-grad physical voice cloning (Chassis v9-phys).")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained PhysicalVoiceEncoder v9 .pt checkpoint")
    ap.add_argument("--surrogate", type=Path, default=None, help="Optional DifferentiableForwardSurrogate v9 .pt checkpoint")
    ap.add_argument("--ref", nargs="+", type=Path, required=True, help="Reference WAV file(s)")
    ap.add_argument("--out", type=Path, required=True, help="Output VoiceProfile JSON")
    ap.add_argument("--sex", choices=["male", "female"], default=None)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--utmos-floor", type=float, default=4.00)
    args = ap.parse_args()

    engine = ModernTTSLossEngine()
    targets = [engine.prepare_target(p.stem, p, "", sex_hint=args.sex) for p in args.ref]
    if args.surrogate and args.surrogate.exists():
        prof, diag = surrogate_optimize_profile(
            args.surrogate,
            targets,
            enc_ckpt_path=args.ckpt,
            sex_override=args.sex,
            name=args.name or args.out.stem,
            utmos_floor=args.utmos_floor,
        )
        print(f"Surrogate-v9 optimized VoiceProfile -> {args.out} ({diag})")
    else:
        prof = predict_profile_from_targets(args.ckpt, targets, sex_override=args.sex, name=args.name or args.out.stem)
        print(f"Encoder-v9 predicted VoiceProfile -> {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prof, indent=2) + "\n")


if __name__ == "__main__":
    main()
