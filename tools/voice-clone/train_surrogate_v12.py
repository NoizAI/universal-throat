#!/usr/bin/env python3
"""Train 128D Chassis v9 DifferentiableForwardSurrogateV12 Ensemble (100% pure-physical synthetic).

Extends the pure-physical 114D manifold (u_108, bm_2, wide_4) with the 14D Chassis v9 overlay:
  - P0 decoupled fold geometry: foldLengthScale, foldOpenPhaseBias
  - P1 deep-chest & glottal kinematics: glottalReturnAsym, subglottalCouple, chestTilt,
    chestSubharm, roughnessDelta
  - P2 dynamic vowel-coupled tract & bandwidth + F0 swing: dynJawCos1..3, dynTbxCos1..2,
    dynOpenDamp, f0GainDelta

All training samples (legacy v9/v10/v11 + fresh 2-probe v12 renders) are 100% pure-physical
CHIMERA synthesis (zero real human audio). Existing v9/v10/v11 datasets are exact at neutral
v9_ext = zeros(14) because Chassis v9 defaults preserve bit-identity.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOICE_CLONE_DIR = Path(__file__).resolve().parent
if str(VOICE_CLONE_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_CLONE_DIR))

from param_space import (
    V9_EXT_BOUNDS,
    V9_EXT_DIM,
    V9_EXT_SCALES,
    all_specs,
    apply_v9_ext_to_profile,
    encode_v9_ext_norm,
    sample_random_u,
    u_to_profile,
    v9_f0_body_mix,
)
from predict_profile import FEAT_DIM_V8, unpack_feature_v8
from train_surrogate_v11 import (
    TRAIN_PROBE_PAIRS,
    ResBlock,
    _build_feat_single,
    apply_wide4_to_profile,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus
from wild_clone import DEFAULT_CONFORMER, REPO_ROOT, PersistentRenderDaemon


class DifferentiableForwardSurrogateV12(nn.Module):
    """Differentiable 128D forward model: (u_108, bm_2, wide_4, v9_norm_14) -> acoustic + UTMOS."""

    def __init__(self, u_dim: int = 108, v9_dim: int = V9_EXT_DIM, hidden: int = 1024, n_blocks: int = 6):
        super().__init__()
        self.u_dim = u_dim
        self.v9_dim = v9_dim
        self.stem = nn.Sequential(nn.Linear(u_dim + 6 + v9_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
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

    def forward(
        self, u: torch.Tensor, bm: torch.Tensor, wide4: torch.Tensor, v9_norm: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """u: [B, 108], bm: [B, 2], wide4: [B, 4], v9_norm: [B, 14]."""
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


def _sample_v12_profiles(
    rng: np.random.Generator, n_total: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Sample diverse 128D pure-physical profiles covering Chassis v9 P0/P1/P2 + clean UTMOS ridge."""
    n_male = n_total // 2
    n_fem = n_total - n_male
    us_all: list[np.ndarray] = []
    bms_all: list[np.ndarray] = []
    w4_all: list[np.ndarray] = []
    v9_all: list[np.ndarray] = []
    sexes_all: list[str] = []
    profs_all: list[dict[str, Any]] = []

    area_cav_keys = {"pharynxAreaScale", "oralAreaScale", "lipAreaScale", "oralAreaTaper", "fossaAreaScale", "fossaAsym", "tracheaAreaScale"}
    noise_keys = {"openAspiration", "openAspLow", "sheenScale", "jitterFloor", "shimmerFloor", "returnJitter"}

    for sex, n_s in (("male", n_male), ("female", n_fem)):
        specs = all_specs(sex, include_f0=True)
        area_idx = [j for j, s in enumerate(specs) if s.key in area_cav_keys]
        noise_idx = [j for j, s in enumerate(specs) if s.key in noise_keys]
        u_def = np.array([s.encode(s.default_for(sex)) for s in specs], dtype=np.float64)
        u_mat = sample_random_u(rng, n_s, sex, include_f0=True, spread=0.96)

        for i in range(n_s):
            mode_r = i % 5
            if sex == "male":
                if mode_r == 0:
                    f0_v = float(rng.uniform(66.0, 96.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(122.0, 166.0))
                else:
                    f0_v = float(rng.uniform(80.0, 148.0))
            else:
                if mode_r == 0:
                    f0_v = float(rng.uniform(138.0, 185.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(208.0, 282.0))
                else:
                    f0_v = float(rng.uniform(160.0, 245.0))
            u_mat[i, 0] = specs[0].encode(f0_v)

            # High-UTMOS clean subset (36%): keep area_cav and glottal noise gentle so surrogate
            # accurately maps high-UTMOS (3.75-4.05) + high-ECAPA2 tract+dyn+fold configurations.
            is_clean_tier = (i % 10) < 4
            if is_clean_tier:
                for idx_k in area_idx + noise_idx:
                    u_mat[i, idx_k] = u_def[idx_k] + 0.25 * (u_mat[i, idx_k] - u_def[idx_k])

            # Continuous BodyMix: keep strong pure-female representation (0.72..1.0) paired with P0 folds
            if rng.random() < 0.80:
                bm_obj, _ = v9_f0_body_mix(sex, f0_v)
                fw = float(bm_obj.get("female", 0.0)) if isinstance(bm_obj, dict) else (1.0 if bm_obj == "female" else 0.0)
                cw = float(bm_obj.get("child", 0.0)) if isinstance(bm_obj, dict) else 0.0
                if sex == "male":
                    fw = float(np.clip(fw + rng.normal(0.0, 0.12), 0.0, 0.35)) if rng.random() < 0.45 else 0.0
                    cw = 0.0
                else:
                    if rng.random() < 0.70:
                        fw = float(rng.uniform(0.72, 1.0)) if (is_clean_tier or rng.random() < 0.65) else float(rng.uniform(0.56, 1.0))
                        cw = float(rng.uniform(0.0, min(0.14, max(0.0, 1.0 - fw)))) if rng.random() < 0.25 else 0.0
                    else:
                        cw = float(np.clip(cw + rng.normal(0.0, 0.03), 0.0, 0.14))
                        fw = float(np.clip(fw, 0.68, 1.0 - cw))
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

            # Wide-anatomy overlays
            w4 = np.zeros(4, dtype=np.float32)
            if rng.random() < 0.78:
                if sex == "male" and f0_v < 100.0:
                    w4[0] = float(rng.uniform(-0.02, 0.095))
                    w4[1] = float(rng.uniform(-0.02, 0.085))
                    w4[2] = float(rng.uniform(-0.32, 0.06))
                else:
                    w4[0] = float(rng.uniform(-0.055, 0.085))
                    w4[1] = float(rng.uniform(-0.055, 0.078))
                    w4[2] = float(rng.uniform(-0.24, 0.12))
                w4[3] = float(rng.uniform(-0.12, 0.48))

            # Chassis v9 14D delta overlay (85% active, 15% exact neutral for calibration)
            v9 = np.zeros(V9_EXT_DIM, dtype=np.float32)
            if rng.random() < 0.85:
                tier = i % 3
                scale_m = 0.55 if tier == 0 else (0.85 if tier == 1 else 1.05)
                for k in range(V9_EXT_DIM):
                    lo_d, hi_d = V9_EXT_BOUNDS[k]
                    if k == 5:  # chestSubharm mostly low, occasionally tested up to 0.30
                        if rng.random() < (0.45 if (sex == "male" and f0_v < 155.0) else 0.15):
                            v9[k] = float(rng.uniform(0.0, hi_d * 0.80))
                    elif k == 12:  # roughnessDelta
                        prob_r = 0.50 if sex == "male" else 0.25
                        if rng.random() < prob_r:
                            v9[k] = float(rng.uniform(0.0, hi_d * (0.90 if not is_clean_tier else 0.55)))
                    elif k == 13:  # f0GainDelta
                        if rng.random() < 0.55:
                            v9[k] = float(rng.uniform(lo_d, hi_d))
                    else:
                        if rng.random() < 0.82:
                            std_k = 0.45 * float(V9_EXT_SCALES[k]) * scale_m
                            v9[k] = float(np.clip(rng.normal(0.0, std_k), lo_d, hi_d))
                # Focus extra P1 deep chest excitation on <105 Hz male voices
                if sex == "male" and f0_v < 105.0 and rng.random() < 0.5:
                    v9[2] = float(rng.uniform(-0.15, 0.36))
                    v9[3] = float(rng.uniform(0.0, 0.80))
                    v9[4] = float(rng.uniform(-0.55, 0.55))

            prof = u_to_profile(u_mat[i], sex, include_f0=True, name=f"v12_{sex}_{i}", base_override=base_ov)
            prof = apply_wide4_to_profile(prof, w4)
            prof = apply_v9_ext_to_profile(prof, v9)
            us_all.append(u_mat[i].astype(np.float32))
            bms_all.append(np.array([fw, cw], dtype=np.float32))
            w4_all.append(w4)
            v9_all.append(v9)
            sexes_all.append(sex)
            profs_all.append(prof)

    return (
        np.stack(us_all, axis=0),
        np.stack(bms_all, axis=0),
        np.stack(w4_all, axis=0),
        np.stack(v9_all, axis=0),
        sexes_all,
        profs_all,
    )


def _score_gpu_subbatched(loss_eng: ModernTTSLossEngine, flat_w: list[Path], sex_rep: list[str], sub_bs: int = 32):
    """Run feature extraction in bounded GPU sub-batches to stay safe alongside sibling sessions."""
    sv_l, ec2_l, spec_l, lpc_l, src_l = [], [], [], [], []
    for k0 in range(0, len(flat_w), sub_bs):
        k1 = min(len(flat_w), k0 + sub_bs)
        w_sub = flat_w[k0:k1]
        s_sub = sex_rep[k0:k1]
        tr24, w16_c, l16_c, _, _ = loss_eng._prep_batch_gpu(w_sub)
        sv_b, _, _ = loss_eng._wavlm_forward_gpu(w16_c, l16_c, need_sv=True, need_l13=False)
        ec2_b = loss_eng._ecapa2_forward_gpu(w16_c, l16_c)
        lpc_b = loss_eng._gpu_lpc_env_batch(tr24)
        spec_b = loss_eng.spectral_features_24k_batch(tr24, n_scales=2)
        src_b = loss_eng._gpu_source_stats_batch(tr24, s_sub)
        assert sv_b is not None and ec2_b is not None
        sv_l.append(sv_b)
        ec2_l.append(ec2_b)
        spec_l.extend(spec_b)
        lpc_l.extend(lpc_b)
        src_l.extend(src_b)
        del tr24, w16_c, l16_c
    return np.concatenate(sv_l, axis=0), np.concatenate(ec2_l, axis=0), spec_l, lpc_l, src_l


def generate_v12_dataset(
    out_npz: Path,
    chimera_bin: Path,
    *,
    n_samples: int = 3600,
    jobs: int = 48,
    chunk_size: int = 120,
    seed: int = 202612,
) -> Path:
    """Render pure-physical 2-probe synthetic dataset across 128D Chassis v9 manifold."""
    rng = np.random.default_rng(seed)
    us, bms, w4s, v9s, sexes, profs = _sample_v12_profiles(rng, n_samples)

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

        with tempfile.TemporaryDirectory(prefix="chimera_v12_gen_") as td:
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
                sex_rep = [sexes[idx] for idx, _, _ in valid_pairs for _ in range(2)]
                utmos_ok = utmos_d.submit_wavs(flat_w)
                sv_b, ec2_b, spec_b, lpc_b, src_b = _score_gpu_subbatched(loss_eng, flat_w, sex_rep, sub_bs=32)
                utm_b = utmos_d.collect_scores() if utmos_ok else [3.7] * len(flat_w)

                assert sv_b is not None and ec2_b is not None
                for li, (idx, _, _) in enumerate(valid_pairs):
                    j0, j1 = 2 * li, 2 * li + 1
                    f0_vec = _build_feat_single(sv_b[j0], ec2_b[j0], spec_b[j0], lpc_b[j0], src_b[j0])
                    f1_vec = _build_feat_single(sv_b[j1], ec2_b[j1], spec_b[j1], lpc_b[j1], src_b[j1])
                    fm = 0.5 * (f0_vec + f1_vec)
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
                    f"[v12-gen] {s1:4d}/{n_samples} ({rate:.1f} spk/s = {2*rate:.1f} clips/s, el={el:.0f}s) | "
                    f"mean UTMOS={float(utmos_out[valid_mask].mean()):.3f}",
                    flush=True,
                )
    finally:
        daemon.close()
        utmos_d.close()
        loss_eng.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    keep = valid_mask
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        u=us[keep],
        bm=bms[keep],
        wide4=w4s[keep],
        v9=v9s[keep],
        sex=np.array([s for s, ok in zip(sexes, keep) if ok]),
        feat=feats_out[keep],
        utmos=utmos_out[keep],
    )
    print(f"[v12-gen] Saved {int(keep.sum())} 2-probe Chassis v9 synthetic voices -> {out_npz} ({time.time()-t0:.1f}s)", flush=True)
    return out_npz


def train_surrogate_v12(
    v9_npz: Path,
    v10_npz: Path,
    v11_npz: Path,
    v12_npz: Path,
    out_ckpt: Path,
    *,
    n_ensemble: int = 4,
    epochs: int = 160,
    batch_size: int = 256,
    lr: float = 1.4e-3,
    hidden: int = 1024,
    n_blocks: int = 6,
    device: str = "cuda",
) -> Path:
    """Merge pure-physical v9+v10+v11+v12 synthetic datasets and train 4-member 128D ensemble."""
    u_list, bm_list, w4_list, v9_list, f_list, utm_list, w_sample_list = [], [], [], [], [], [], []

    if v9_npz.exists():
        d9 = np.load(v9_npz, allow_pickle=True)
        u9 = d9["targets_u"].astype(np.float32)
        bm9 = np.zeros((len(u9), 2), dtype=np.float32)
        bm9[:, 0] = d9["is_female"].astype(np.float32)
        u_list.append(u9)
        bm_list.append(bm9)
        w4_list.append(np.zeros((len(u9), 4), dtype=np.float32))
        v9_list.append(np.zeros((len(u9), V9_EXT_DIM), dtype=np.float32))
        f_list.append(d9["feats"].astype(np.float32))
        utm_list.append(d9["utmos"].astype(np.float32))
        w_sample_list.append(np.full(len(u9), 0.70, dtype=np.float32))
        print(f"[v12-train] Loaded {len(u9)} v9 samples", flush=True)

    if v10_npz.exists():
        d10 = np.load(v10_npz, allow_pickle=True)
        u10 = d10["targets_u"].astype(np.float32)
        u_list.append(u10)
        bm_list.append(d10["body_mix"].astype(np.float32))
        w4_list.append(np.zeros((len(u10), 4), dtype=np.float32))
        v9_list.append(np.zeros((len(u10), V9_EXT_DIM), dtype=np.float32))
        f_list.append(d10["feats"].astype(np.float32))
        utm_list.append(d10["utmos"].astype(np.float32))
        w_sample_list.append(np.full(len(u10), 0.90, dtype=np.float32))
        print(f"[v12-train] Loaded {len(u10)} v10_bm samples", flush=True)

    if v11_npz.exists():
        d11 = np.load(v11_npz, allow_pickle=True)
        u11 = d11["u"].astype(np.float32)
        u_list.append(u11)
        bm_list.append(d11["bm"].astype(np.float32))
        w4_list.append(d11["wide4"].astype(np.float32))
        v9_list.append(np.zeros((len(u11), V9_EXT_DIM), dtype=np.float32))
        f_list.append(d11["feat"].astype(np.float32))
        utm_list.append(d11["utmos"].astype(np.float32))
        w_sample_list.append(np.full(len(u11), 1.45, dtype=np.float32))
        print(f"[v12-train] Loaded {len(u11)} v11_wide samples", flush=True)

    d12 = np.load(v12_npz, allow_pickle=True)
    u12 = d12["u"].astype(np.float32)
    bm12 = d12["bm"].astype(np.float32)
    w4_12 = d12["wide4"].astype(np.float32)
    v9_12 = encode_v9_ext_norm(d12["v9"]).astype(np.float32)
    f12 = d12["feat"].astype(np.float32)
    utm12 = d12["utmos"].astype(np.float32)
    u_list.append(u12)
    bm_list.append(bm12)
    w4_list.append(w4_12)
    v9_list.append(v9_12)
    f_list.append(f12)
    utm_list.append(utm12)
    w_v12 = np.where(utm12 >= 3.58, 2.35, 1.85).astype(np.float32)
    w_sample_list.append(w_v12)
    print(f"[v12-train] Loaded {len(u12)} v12_v9phys samples (mean UTMOS={float(utm12.mean()):.3f})", flush=True)

    u_all = np.concatenate(u_list, axis=0)
    bm_all = np.concatenate(bm_list, axis=0)
    w4_all = np.concatenate(w4_list, axis=0)
    v9_all = np.concatenate(v9_list, axis=0)
    f_all = np.concatenate(f_list, axis=0)
    utm_all = np.clip(np.concatenate(utm_list, axis=0), 2.1, 4.9)
    sw_all = np.concatenate(w_sample_list, axis=0)
    n = len(u_all)

    v12_start = n - len(u12)
    rng = np.random.default_rng(202612)
    perm_all = rng.permutation(n)
    val_mask = np.zeros(n, dtype=bool)
    val_mask[perm_all[: max(220, int(0.05 * n))]] = True
    val_v12 = np.flatnonzero(val_mask & (np.arange(n) >= v12_start))
    if len(val_v12) < 90:
        cand_v12 = np.arange(v12_start, n)
        rng.shuffle(cand_v12)
        val_mask[cand_v12[:140]] = True
        val_v12 = np.flatnonzero(val_mask & (np.arange(n) >= v12_start))

    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    print(
        f"[v12-train] Training {n_ensemble}-member 128D SurrogateV12 (h={hidden}, b={n_blocks}, "
        f"N={n}, train={len(tr_idx)}, val={len(va_idx)}, v12_val={len(val_v12)}) on {dev}",
        flush=True,
    )

    u_t = torch.from_numpy(u_all).to(dev)
    bm_t = torch.from_numpy(bm_all).to(dev)
    w4_t = torch.from_numpy(w4_all).to(dev)
    v9_t = torch.from_numpy(v9_all).to(dev)
    utm_t = torch.from_numpy(utm_all).to(dev)
    sw_t = torch.from_numpy(sw_all).to(dev)

    unp = [unpack_feature_v8(f_all[i]) for i in range(n)]
    sv_t = F.normalize(torch.from_numpy(np.stack([x["sv"] for x in unp])).to(dev), dim=-1)
    ec2_t = F.normalize(torch.from_numpy(np.stack([x["ec2"] for x in unp])).to(dev), dim=-1)
    mel_m_t = torch.from_numpy(np.stack([x["mel_m"] for x in unp])).to(dev)
    mel_s_t = torch.from_numpy(np.stack([x["mel_s"] for x in unp])).to(dev)
    lpc_t = torch.from_numpy(np.stack([x["lpc"] for x in unp])).to(dev)
    bnd_t = torch.from_numpy(np.stack([x["bands"] for x in unp])).to(dev)
    src_t = torch.from_numpy(np.stack([x["src"] for x in unp])).to(dev)
    dyn_t = torch.from_numpy(np.stack([x["dyn"] for x in unp])).to(dev)

    states: list[dict[str, Any]] = []
    models_eval: list[DifferentiableForwardSurrogateV12] = []

    for mi in range(n_ensemble):
        torch.manual_seed(900 + mi * 41)
        model = DifferentiableForwardSurrogateV12(
            u_dim=int(u_all.shape[1]), v9_dim=int(v9_all.shape[1]), hidden=hidden, n_blocks=n_blocks
        ).to(dev)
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
                out = model(u_t[bi], bm_t[bi], w4_t[bi], v9_t[bi])
                l_sv = (w * (1.0 - (out["sv"] * sv_t[bi]).sum(-1))).mean()
                l_ec2 = (w * (1.0 - (out["ec2"] * ec2_t[bi]).sum(-1))).mean()
                l_mel = (w * F.smooth_l1_loss(out["mel_m"], mel_m_t[bi], reduction="none").mean(-1)).mean()
                l_mels = (w * F.smooth_l1_loss(out["mel_s"], mel_s_t[bi], reduction="none").mean(-1)).mean()
                l_lpc = (w * F.smooth_l1_loss(out["lpc"], lpc_t[bi], reduction="none").mean(-1)).mean()
                l_bnd = (w * F.smooth_l1_loss(out["bands"], bnd_t[bi], reduction="none").mean(-1)).mean()
                l_src = (w * F.smooth_l1_loss(out["src"], src_t[bi], reduction="none").mean(-1)).mean()
                l_dyn = (w * F.smooth_l1_loss(out["dyn"], dyn_t[bi], reduction="none").mean(-1)).mean()
                l_utm = (w * F.smooth_l1_loss(out["utmos"], utm_t[bi], reduction="none")).mean()
                loss = 4.2 * l_sv + 8.5 * l_ec2 + 0.85 * l_mel + 0.55 * l_mels + 2.0 * l_lpc + 0.6 * l_bnd + 0.85 * l_src + 0.75 * l_dyn + 3.2 * l_utm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                model.eval()
                with torch.inference_mode():
                    vo = model(u_t[va_idx], bm_t[va_idx], w4_t[va_idx], v9_t[va_idx])
                    v_sv = float((vo["sv"] * sv_t[va_idx]).sum(-1).mean().item())
                    v_ec2 = float((vo["ec2"] * ec2_t[va_idx]).sum(-1).mean().item())
                    v_lpc = float((vo["lpc"] - lpc_t[va_idx]).abs().mean().item())
                    v_utm = float((vo["utmos"] - utm_t[va_idx]).abs().mean().item())
                    v_sc = 4.2 * (1.0 - v_sv) + 8.5 * (1.0 - v_ec2) + 2.0 * v_lpc + 3.2 * v_utm
                    if v_sc < best_val:
                        best_val = v_sc
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if (ep + 1) in (40, 80, 120, epochs):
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
        preds = [m(u_t[va_idx], bm_t[va_idx], w4_t[va_idx], v9_t[va_idx]) for m in models_eval]
        sv_ens = F.normalize(torch.stack([p["sv"] for p in preds], 0).mean(0), dim=-1)
        ec2_ens = F.normalize(torch.stack([p["ec2"] for p in preds], 0).mean(0), dim=-1)
        lpc_ens = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        utm_ens = torch.stack([p["utmos"] for p in preds], 0).mean(0)
        ens_sv = float((sv_ens * sv_t[va_idx]).sum(-1).mean().item())
        ens_ec2 = float((ec2_ens * ec2_t[va_idx]).sum(-1).mean().item())
        ens_lpc = float((lpc_ens - lpc_t[va_idx]).abs().mean().item())
        ens_utm = float((utm_ens - utm_t[va_idx]).abs().mean().item())

        v12_only = torch.from_numpy(val_v12).to(dev)
        p12 = [m(u_t[v12_only], bm_t[v12_only], w4_t[v12_only], v9_t[v12_only]) for m in models_eval]
        sv12 = float((F.normalize(torch.stack([p["sv"] for p in p12], 0).mean(0), dim=-1) * sv_t[v12_only]).sum(-1).mean().item())
        ec12 = float((F.normalize(torch.stack([p["ec2"] for p in p12], 0).mean(0), dim=-1) * ec2_t[v12_only]).sum(-1).mean().item())
        u12_m = float((torch.stack([p["utmos"] for p in p12], 0).mean(0) - utm_t[v12_only]).abs().mean().item())

    print(
        f"[v12-train] ENSEMBLE ALL-VAL: sv_cos={ens_sv:.4f} ec2_cos={ens_ec2:.4f} lpc_mae={ens_lpc:.4f} utm_mae={ens_utm:.3f}\n"
        f"[v12-train] ENSEMBLE V12-2P : sv_cos={sv12:.4f} ec2_cos={ec12:.4f} utm_mae={u12_m:.3f}",
        flush=True,
    )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 12,
            "u_dim": int(u_all.shape[1]),
            "v9_dim": int(v9_all.shape[1]),
            "v9_scales": V9_EXT_SCALES.tolist(),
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
                "v12_2p_sv_cos": round(sv12, 4),
                "v12_2p_ec2_cos": round(ec12, 4),
                "v12_2p_utmos_mae": round(u12_m, 3),
            },
        },
        out_ckpt,
    )
    print(f"[v12-train] Saved 4-member 128D Surrogate v12 -> {out_ckpt}", flush=True)
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=3600)
    ap.add_argument("--jobs", type=int, default=min(48, _effective_cpus()))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--n-ensemble", type=int, default=4)
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "out/hill/voice-clone-v9"
    v9_npz = out_dir / "synth_dataset_v9.npz"
    v10_npz = out_dir / "synth_dataset_v10_bm.npz"
    v11_npz = out_dir / "synth_dataset_v11_wide.npz"
    v12_npz = out_dir / "synth_dataset_v12_v9phys.npz"
    out_ckpt = out_dir / "surrogate_v12.pt"
    chimera_bin = REPO_ROOT / "target/release/chimera"

    if not args.skip_gen or not v12_npz.exists():
        generate_v12_dataset(v12_npz, chimera_bin, n_samples=args.n_samples, jobs=args.jobs)
    train_surrogate_v12(
        v9_npz,
        v10_npz,
        v11_npz,
        v12_npz,
        out_ckpt,
        n_ensemble=args.n_ensemble,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
