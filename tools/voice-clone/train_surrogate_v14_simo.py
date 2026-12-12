#!/usr/bin/env python3
"""Train 164D SIM-o-Native Pure-Physical DifferentiableForwardSurrogateV14 (`surrogate_v14_simo.pt`).

100% pure-physical CHIMERA synthetic voice training (ZERO real human audio):
  - Extends Chassis v9/v13 (`u_108, bm_2, wide_4, v9_14, f1_12`) with:
      * `v10_8`: Chassis v10 physical & prosodic extensions
        (`aspirationHz, voicedNoiseScale, directivityDb, chestFreqHz,
          sonorantShadeScale, glottalSlitScale, stressedDurScale, rate`)
      * `ps_16`: 16D phoneme-conditioned vowel/sonorant `phoneShift`
        (8 families × `[tbX, tbY]`, directly driving time-varying vowel tract trajectories)
  - Extracts the Seed-TTS-Eval primary metric embedding (`256D WavLM-Large-ECAPA-SV SIM-o`)
    pooled across 2 balanced CHIMERA probes, alongside `ECAPA2 (192D)`, `WavLM-Base-SV (512D)`,
    `Log-Mel (80+80)`, `LPC-64`, `6-band`, `src (11)`, `dyn (14)`, and `UTMOS`.
  - Trains a 4-member deep ResMLP ensemble (`hidden=1280, blocks=6`) jointly across all 19,200+
    legacy synthetic voices (`v9..v13`) and `N` fresh 2-probe `v14_simo` voices, adding both
    cosine similarity loss and batch pairwise Gram matrix alignment on the `256D SIM-o` head.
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
    F1_EXT_BOUNDS,
    F1_EXT_DIM,
    F1_EXT_SCALES,
    V9_EXT_BOUNDS,
    V9_EXT_DIM,
    V9_EXT_SCALES,
    V10_EXT_BOUNDS,
    V10_EXT_DIM,
    V10_EXT_SCALES,
    all_specs,
    apply_f1_ext_to_profile,
    apply_v9_ext_to_profile,
    apply_v10_ext_to_profile,
    encode_f1_ext_norm,
    encode_v9_ext_norm,
    encode_v10_ext_norm,
    sample_random_u,
    u_to_profile,
    v9_f0_body_mix,
)
from predict_profile import FEAT_DIM_V8, unpack_feature_v8
from train_surrogate_v11 import (
    TRAIN_PROBE_PAIRS,
    WIDE4_BOUNDS,
    ResBlock,
    _build_feat_single,
    apply_wide4_to_profile,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus
from vowel_phone_shift import decode_16d_phone_shift
from wild_clone import DEFAULT_CONFORMER, REPO_ROOT, PersistentRenderDaemon

PS_DIM = 16
PS_MAX_SHIFT = 0.28

# Extra balanced Harvard pair disjoint from eval_wild_clone.py TEST_SENTENCES
TRAIN_PROBE_PAIRS_V14: tuple[tuple[str, str], ...] = TRAIN_PROBE_PAIRS + (
    (
        "The boy was there when the sun rose.",
        "Kick the ball straight and follow through.",
    ),
)


def _quantize_encode_ps16(raw_ps16: np.ndarray) -> tuple[np.ndarray, dict[str, dict[str, float]] | None]:
    """Apply threshold quantization matching `decode_16d_phone_shift` and return normalized ps16."""
    w = np.clip(np.asarray(raw_ps16, dtype=np.float64), -PS_MAX_SHIFT, PS_MAX_SHIFT)
    w_q = np.where(np.abs(w) >= 0.012, np.round(w, 4), 0.0)
    ps_dict = decode_16d_phone_shift(w_q, max_shift=PS_MAX_SHIFT)
    if ps_dict is None:
        w_q = np.zeros(PS_DIM, dtype=np.float64)
    return (w_q / PS_MAX_SHIFT).astype(np.float32), ps_dict


class DifferentiableForwardSurrogateV14(nn.Module):
    """Differentiable 164D forward model: (u_108, bm_2, wide_4, v9_14, f1_12, v10_8, ps_16) -> SIM-o + acoustic."""

    def __init__(
        self,
        u_dim: int = 108,
        v9_dim: int = V9_EXT_DIM,
        f1_dim: int = F1_EXT_DIM,
        v10_dim: int = V10_EXT_DIM,
        ps_dim: int = PS_DIM,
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
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout=0.05) for _ in range(n_blocks)])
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


def _sample_v14_profiles(rng: np.random.Generator, n_samples: int):
    """Sample diverse 164D pure-physical voices covering bass, tenor, contralto, soprano, phoneShift & rate."""
    n_m = n_samples // 2
    n_f = n_samples - n_m
    us_all, bms_all, w4_all, v9_all, f1_all, v10_all, ps_all = [], [], [], [], [], [], []
    sexes_all: list[str] = []
    profs_all: list[dict[str, Any]] = []
    noise_keys = {"roughness", "jitterFloor", "shimmerFloor", "glottalNoiseScale", "posteriorGap", "sourceDrift", "openAspiration"}

    for sex, n_s in (("male", n_m), ("female", n_f)):
        specs = all_specs(sex, include_f0=True)
        u_def = np.array([s.encode(s.default_for(sex)) for s in specs], dtype=np.float64)
        noise_idx = [j for j, s in enumerate(specs) if s.key in noise_keys]
        key_idx = {s.key: j for j, s in enumerate(specs)}
        spread = np.where((np.arange(n_s) % 3) == 0, 0.28, np.where((np.arange(n_s) % 3) == 1, 0.44, 0.58))
        u_mat = np.empty((n_s, len(specs)), dtype=np.float64)

        for i in range(n_s):
            u_base = sample_random_u(rng, 1, sex, spread=float(spread[i]), include_f0=True)[0]
            u_mat[i] = u_base

            # Wide F0 distribution including deep basses (68..96 Hz) & high tenors (130..165 Hz)
            f0_v = float(specs[0].decode(float(u_mat[i, 0])))
            if sex == "male":
                mode_r = i % 5
                if mode_r == 0:
                    f0_v = float(rng.uniform(68.0, 96.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(126.0, 168.0))
                elif mode_r == 2:
                    f0_v = float(rng.uniform(94.0, 134.0))
            else:
                mode_r = i % 5
                if mode_r == 0:
                    f0_v = float(rng.uniform(144.0, 182.0))
                elif mode_r == 1:
                    f0_v = float(rng.uniform(215.0, 278.0))
                elif mode_r == 2:
                    f0_v = float(rng.uniform(175.0, 232.0))
            u_mat[i, 0] = specs[0].encode(f0_v)

            is_deep_bass = sex == "male" and f0_v < 96.0
            is_high_tenor = sex == "male" and f0_v >= 132.0
            is_low_female = sex == "female" and f0_v < 185.0

            # Keep clean tier clean of excess roughness/jitter so UTMOS ceiling stays well-calibrated
            is_clean_tier = (i % 10) < 5
            if is_clean_tier:
                for idx_k in noise_idx:
                    u_mat[i, idx_k] = u_def[idx_k] + 0.25 * (u_mat[i, idx_k] - u_def[idx_k])

            # Ensure deep chest or crisp/breathy OQ regimes appear often in u_108
            if is_deep_bass and "oqDelta" in key_idx:
                j_oq = key_idx["oqDelta"]
                u_mat[i, j_oq] = specs[j_oq].encode(float(rng.uniform(-0.14, 0.02)))
            if is_low_female and "oqDelta" in key_idx and (i % 2 == 0):
                j_oq = key_idx["oqDelta"]
                u_mat[i, j_oq] = specs[j_oq].encode(float(rng.uniform(-0.04, 0.14)))

            # Continuous BodyMix
            if rng.random() < 0.82:
                bm_obj, _ = v9_f0_body_mix(sex, f0_v)
                fw = float(bm_obj.get("female", 0.0)) if isinstance(bm_obj, dict) else (1.0 if bm_obj == "female" else 0.0)
                cw = float(bm_obj.get("child", 0.0)) if isinstance(bm_obj, dict) else 0.0
                if sex == "male":
                    if is_deep_bass:
                        fw = 0.0
                    elif is_high_tenor:
                        fw = float(rng.uniform(0.05, 0.38))
                    else:
                        fw = float(np.clip(fw + rng.normal(0.0, 0.12), 0.0, 0.30)) if rng.random() < 0.45 else 0.0
                    cw = 0.0
                else:
                    fw = float(rng.uniform(0.45, 1.0)) if is_low_female else (float(rng.uniform(0.62, 1.0)) if rng.random() < 0.65 else float(rng.uniform(0.84, 1.0)))
                    cw = float(rng.uniform(0.0, min(0.14, max(0.0, 1.0 - fw)))) if rng.random() < 0.22 else 0.0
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
            if rng.random() < 0.80:
                w4[0] = float(rng.uniform(WIDE4_BOUNDS[0][0] * 0.9, WIDE4_BOUNDS[0][1] * 0.95))
                w4[1] = float(rng.uniform(WIDE4_BOUNDS[1][0] * 0.9, WIDE4_BOUNDS[1][1] * 0.95))
                w4[2] = float(rng.uniform(WIDE4_BOUNDS[2][0] * 0.9, WIDE4_BOUNDS[2][1] * 0.9))
                w4[3] = float(rng.uniform(WIDE4_BOUNDS[3][0], WIDE4_BOUNDS[3][1]))

            # Chassis v9 14D delta overlay (88% active)
            v9 = np.zeros(V9_EXT_DIM, dtype=np.float32)
            if rng.random() < 0.88:
                scale_m = 0.70 if (i % 3 == 0) else (0.95 if (i % 3 == 1) else 1.15)
                for k in range(V9_EXT_DIM):
                    lo_d, hi_d = V9_EXT_BOUNDS[k]
                    if k == 4 and is_deep_bass:
                        v9[k] = float(rng.uniform(0.10, hi_d))
                    elif k == 5:
                        if rng.random() < (0.48 if is_deep_bass else (0.30 if sex == "male" else 0.08)):
                            v9[k] = float(rng.uniform(0.0, hi_d * 0.80))
                    elif k == 12:
                        if rng.random() < (0.38 if sex == "male" else 0.20):
                            v9[k] = float(rng.uniform(0.0, hi_d * (0.85 if not is_clean_tier else 0.45)))
                    elif k == 13:
                        if rng.random() < 0.55:
                            v9[k] = float(rng.uniform(lo_d, hi_d))
                    else:
                        if rng.random() < 0.86:
                            std_k = 0.52 * float(V9_EXT_SCALES[k]) * scale_m
                            v9[k] = float(np.clip(rng.normal(0.0, std_k), lo_d, hi_d))

            # 12D Unlocked F1 & Wide-Tract overlay (90% active)
            f1 = np.zeros(F1_EXT_DIM, dtype=np.float32)
            if rng.random() < 0.90:
                if (i % 4) in (0, 1):
                    f1[0] = float(rng.uniform(-0.32, 0.12))
                    f1[1] = float(rng.uniform(-0.06, 0.46))
                    f1[2] = float(rng.uniform(-0.06, 0.52))
                    f1[3] = float(rng.uniform(0.10, 1.30))
                    f1[4] = float(rng.uniform(-0.18, 0.04))
                    f1[5] = float(rng.uniform(-0.02, 0.42))
                    f1[6] = float(rng.uniform(-0.04, 0.25))
                    f1[7] = float(rng.uniform(-0.25, 0.12))
                    f1[8] = float(rng.uniform(-0.24, 0.14))
                    f1[9] = float(rng.uniform(-0.20, 0.20))
                    f1[10] = float(rng.uniform(-0.18, 0.18))
                    f1[11] = float(rng.uniform(-0.18, 0.18))
                else:
                    for k in range(F1_EXT_DIM):
                        lo_d, hi_d = F1_EXT_BOUNDS[k]
                        if rng.random() < 0.85:
                            f1[k] = float(rng.uniform(lo_d, hi_d))

            # Chassis v10 8D physical & prosodic overlay (88% active)
            v10 = np.zeros(V10_EXT_DIM, dtype=np.float32)
            if rng.random() < 0.88:
                for k in range(V10_EXT_DIM):
                    lo_d, hi_d = V10_EXT_BOUNDS[k]
                    if rng.random() < 0.86:
                        if k == 3 and is_deep_bass:
                            v10[k] = float(rng.uniform(lo_d, -10.0))
                        elif k == 7:
                            # Dense rate coverage within +/-0.18 plus tails
                            v10[k] = float(np.clip(rng.normal(0.0, 0.11), lo_d, hi_d))
                        elif k == 6:
                            v10[k] = float(np.clip(rng.normal(0.0, 0.11), lo_d, hi_d))
                        elif rng.random() < 0.55:
                            std_k = 0.55 * float(V10_EXT_SCALES[k])
                            v10[k] = float(np.clip(rng.normal(0.0, std_k), lo_d, hi_d))
                        else:
                            v10[k] = float(rng.uniform(lo_d, hi_d))

            # 16D phoneShift (80% active — direct time-varying vowel tract dynamic lever!)
            ps_raw = np.zeros(PS_DIM, dtype=np.float64)
            if rng.random() < 0.80:
                ps_std = 0.19 if (i % 2 == 0) else 0.12
                ps_raw = rng.normal(0.0, ps_std, size=PS_DIM)
                if rng.random() < 0.35:
                    # Coherent family drops for sparse realism
                    keep_f = rng.random(PS_DIM // 2) < 0.65
                    for fi in range(PS_DIM // 2):
                        if not keep_f[fi]:
                            ps_raw[2 * fi : 2 * fi + 2] = 0.0
            ps_norm, ps_dict = _quantize_encode_ps16(ps_raw)

            prof = u_to_profile(u_mat[i], sex, include_f0=True, name=f"v14_{sex}_{i}", base_override=base_ov)
            prof = apply_wide4_to_profile(prof, w4)
            prof = apply_v9_ext_to_profile(prof, v9)
            prof = apply_f1_ext_to_profile(prof, f1)
            prof = apply_v10_ext_to_profile(prof, v10, sex=sex)
            if ps_dict is not None:
                prof["phoneShift"] = ps_dict

            us_all.append(u_mat[i].astype(np.float32))
            bms_all.append(np.array([fw, cw], dtype=np.float32))
            w4_all.append(w4)
            v9_all.append(v9)
            f1_all.append(f1)
            v10_all.append(v10)
            ps_all.append(ps_norm)
            sexes_all.append(sex)
            profs_all.append(prof)

    return (
        np.stack(us_all, axis=0),
        np.stack(bms_all, axis=0),
        np.stack(w4_all, axis=0),
        np.stack(v9_all, axis=0),
        np.stack(f1_all, axis=0),
        np.stack(v10_all, axis=0),
        np.stack(ps_all, axis=0),
        sexes_all,
        profs_all,
    )


def _score_gpu_subbatched_v14(
    loss_eng: ModernTTSLossEngine,
    flat_w: list[Path],
    sex_rep: list[str],
    sub_bs: int = 16,
):
    """Extract SIM-o (256D) + WavLM-Base-SV (512D) + ECAPA2 (192D) + Spec + LPC-64 + Src in bounded VRAM batches."""
    simo_l, sv_l, ec2_l, spec_l, lpc_l, src_l = [], [], [], [], [], []
    for k0 in range(0, len(flat_w), sub_bs):
        k1 = min(len(flat_w), k0 + sub_bs)
        w_sub = flat_w[k0:k1]
        s_sub = sex_rep[k0:k1]
        tr24, w16_c, l16_c, _, _ = loss_eng._prep_batch_gpu(w_sub)
        simo_b = loss_eng._sim_o_forward_gpu(w16_c, l16_c, batch_size=sub_bs)
        sv_b, _, _ = loss_eng._wavlm_forward_gpu(w16_c, l16_c, need_sv=True, need_l13=False)
        ec2_b = loss_eng._ecapa2_forward_gpu(w16_c, l16_c)
        lpc_b = loss_eng._gpu_lpc_env_batch(tr24)
        spec_b = loss_eng.spectral_features_24k_batch(tr24, n_scales=2)
        src_b = loss_eng._gpu_source_stats_batch(tr24, s_sub)
        assert simo_b is not None and sv_b is not None and ec2_b is not None
        simo_l.append(simo_b)
        sv_l.append(sv_b)
        ec2_l.append(ec2_b)
        spec_l.extend(spec_b)
        lpc_l.extend(lpc_b)
        src_l.extend(src_b)
        del tr24, w16_c, l16_c
    return (
        np.concatenate(simo_l, axis=0),
        np.concatenate(sv_l, axis=0),
        np.concatenate(ec2_l, axis=0),
        spec_l,
        lpc_l,
        src_l,
    )


def generate_v14_dataset(
    out_npz: Path,
    chimera_bin: Path,
    *,
    n_samples: int = 4800,
    jobs: int = 40,
    chunk_size: int = 128,
    seed: int = 202614,
) -> Path:
    """Render 100% pure-physical 2-probe synthetic dataset across 164D SIM-o + Chassis v10 manifold."""
    rng = np.random.default_rng(seed)
    us, bms, w4s, v9s, f1s, v10s, pss, sexes, profs = _sample_v14_profiles(rng, n_samples)

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    assert loss_eng.sim_o_model is not None, "Seed-TTS-Eval WavLM-Large-ECAPA-SV (sim_o_model) required"
    utmos_d = PersistentUTMOS()
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=jobs, fs=24000, conformer_path=conf_p)

    simo_out = np.zeros((n_samples, 256), dtype=np.float32)
    feats_out = np.zeros((n_samples, FEAT_DIM_V8), dtype=np.float32)
    utmos_out = np.zeros((n_samples,), dtype=np.float32)
    valid_mask = np.zeros((n_samples,), dtype=np.bool_)

    t0 = time.time()
    try:
        plans = []
        for s in ("male", "female"):
            for pair_i, (t_a, t_b) in enumerate(TRAIN_PROBE_PAIRS_V14):
                plans.append({"id": f"tr_{s}_{pair_i}_0", "text": t_a, "body": s, "tail": 0.12})
                plans.append({"id": f"tr_{s}_{pair_i}_1", "text": t_b, "body": s, "tail": 0.12})
        daemon.plan(plans)

        with tempfile.TemporaryDirectory(prefix="chimera_v14_gen_") as td:
            tdp = Path(td)
            for s0 in range(0, n_samples, chunk_size):
                s1 = min(n_samples, s0 + chunk_size)
                cdir = tdp / f"c{s0:05d}"
                cdir.mkdir(parents=True, exist_ok=True)
                rjobs = []
                wav_pairs: list[tuple[int, Path, Path]] = []
                for idx in range(s0, s1):
                    pair_i = idx % len(TRAIN_PROBE_PAIRS_V14)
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
                simo_b, sv_b, ec2_b, spec_b, lpc_b, src_b = _score_gpu_subbatched_v14(
                    loss_eng, flat_w, sex_rep, sub_bs=16
                )
                utm_b = utmos_d.collect_scores() if utmos_ok else [3.7] * len(flat_w)

                for li, (idx, _, _) in enumerate(valid_pairs):
                    j0, j1 = 2 * li, 2 * li + 1
                    so_m = 0.5 * (simo_b[j0] + simo_b[j1])
                    so_m /= max(float(np.linalg.norm(so_m)), 1e-8)
                    simo_out[idx] = so_m.astype(np.float32)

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
                    f"[v14-gen] {s1:4d}/{n_samples} ({rate:.1f} spk/s = {2*rate:.1f} clips/s, el={el:.0f}s) | "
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
        f1=f1s[keep],
        v10=v10s[keep],
        ps=pss[keep],
        sex=np.array([s for s, ok in zip(sexes, keep) if ok]),
        sim_o=simo_out[keep],
        feat=feats_out[keep],
        utmos=utmos_out[keep],
    )
    print(f"[v14-gen] Saved {int(keep.sum())} 2-probe SIM-o pure-physical voices -> {out_npz} ({time.time()-t0:.1f}s)", flush=True)
    return out_npz


def train_surrogate_v14(
    v9_npz: Path,
    v10_npz: Path,
    v11_npz: Path,
    v12_npz: Path,
    v13_npz: Path,
    v14_npz: Path,
    out_ckpt: Path,
    *,
    n_ensemble: int = 4,
    epochs: int = 165,
    batch_size: int = 256,
    lr: float = 1.35e-3,
    hidden: int = 1280,
    n_blocks: int = 6,
    device: str = "cuda",
) -> Path:
    """Merge legacy v9..v13 + fresh SIM-o v14 datasets and train 4-member 164D ensemble."""
    u_list, bm_list, w4_list, v9_list, f1_list, v10_list, ps_list = [], [], [], [], [], [], []
    f_list, simo_list, has_simo_list, utm_list, w_sample_list = [], [], [], [], []

    def _append_legacy(
        u_arr: np.ndarray,
        bm_arr: np.ndarray,
        w4_arr: np.ndarray,
        v9_arr: np.ndarray,
        f1_arr: np.ndarray,
        f_arr: np.ndarray,
        utm_arr: np.ndarray,
        weight: float,
        tag: str,
    ) -> None:
        m = len(u_arr)
        u_list.append(u_arr.astype(np.float32))
        bm_list.append(bm_arr.astype(np.float32))
        w4_list.append(w4_arr.astype(np.float32))
        v9_list.append(v9_arr.astype(np.float32))
        f1_list.append(f1_arr.astype(np.float32))
        v10_list.append(np.zeros((m, V10_EXT_DIM), dtype=np.float32))
        ps_list.append(np.zeros((m, PS_DIM), dtype=np.float32))
        f_list.append(f_arr.astype(np.float32))
        simo_list.append(np.zeros((m, 256), dtype=np.float32))
        has_simo_list.append(np.zeros((m,), dtype=np.bool_))
        utm_list.append(utm_arr.astype(np.float32))
        w_sample_list.append(np.full(m, weight, dtype=np.float32))
        print(f"[v14-train] Loaded {m} {tag} samples", flush=True)

    if v9_npz.exists():
        d9 = np.load(v9_npz, allow_pickle=True)
        u9 = d9["targets_u"]
        bm9 = np.zeros((len(u9), 2), dtype=np.float32)
        bm9[:, 0] = d9["is_female"]
        _append_legacy(u9, bm9, np.zeros((len(u9), 4)), np.zeros((len(u9), V9_EXT_DIM)), np.zeros((len(u9), F1_EXT_DIM)), d9["feats"], d9["utmos"], 0.55, "v9")

    if v10_npz.exists():
        d10 = np.load(v10_npz, allow_pickle=True)
        u10 = d10["targets_u"]
        _append_legacy(u10, d10["body_mix"], np.zeros((len(u10), 4)), np.zeros((len(u10), V9_EXT_DIM)), np.zeros((len(u10), F1_EXT_DIM)), d10["feats"], d10["utmos"], 0.70, "v10_bm")

    if v11_npz.exists():
        d11 = np.load(v11_npz, allow_pickle=True)
        u11 = d11["u"]
        _append_legacy(u11, d11["bm"], d11["wide4"], np.zeros((len(u11), V9_EXT_DIM)), np.zeros((len(u11), F1_EXT_DIM)), d11["feat"], d11["utmos"], 0.95, "v11_wide")

    if v12_npz.exists():
        d12 = np.load(v12_npz, allow_pickle=True)
        u12 = d12["u"]
        _append_legacy(u12, d12["bm"], d12["wide4"], encode_v9_ext_norm(d12["v9"]), np.zeros((len(u12), F1_EXT_DIM)), d12["feat"], d12["utmos"], 1.30, "v12_v9phys")

    if v13_npz.exists():
        d13 = np.load(v13_npz, allow_pickle=True)
        u13 = d13["u"]
        _append_legacy(u13, d13["bm"], d13["wide4"], encode_v9_ext_norm(d13["v9"]), encode_f1_ext_norm(d13["f1"]), d13["feat"], d13["utmos"], 1.55, "v13_f1unlock")

    d14 = np.load(v14_npz, allow_pickle=True)
    u14 = d14["u"].astype(np.float32)
    bm14 = d14["bm"].astype(np.float32)
    w4_14 = d14["wide4"].astype(np.float32)
    v9_14 = encode_v9_ext_norm(d14["v9"]).astype(np.float32)
    f1_14 = encode_f1_ext_norm(d14["f1"]).astype(np.float32)
    v10_14 = encode_v10_ext_norm(d14["v10"]).astype(np.float32)
    ps_14 = d14["ps"].astype(np.float32)
    simo14 = d14["sim_o"].astype(np.float32)
    f14 = d14["feat"].astype(np.float32)
    utm14 = d14["utmos"].astype(np.float32)
    u_list.append(u14)
    bm_list.append(bm14)
    w4_list.append(w4_14)
    v9_list.append(v9_14)
    f1_list.append(f1_14)
    v10_list.append(v10_14)
    ps_list.append(ps_14)
    f_list.append(f14)
    simo_list.append(simo14)
    has_simo_list.append(np.ones((len(u14),), dtype=np.bool_))
    utm_list.append(utm14)
    w_sample_list.append(np.where(utm14 >= 3.55, 3.20, 2.65).astype(np.float32))
    print(f"[v14-train] Loaded {len(u14)} v14_simo samples (mean UTMOS={float(utm14.mean()):.3f})", flush=True)

    u_all = np.concatenate(u_list, axis=0)
    bm_all = np.concatenate(bm_list, axis=0)
    w4_all = np.concatenate(w4_list, axis=0)
    v9_all = np.concatenate(v9_list, axis=0)
    f1_all = np.concatenate(f1_list, axis=0)
    v10_all = np.concatenate(v10_list, axis=0)
    ps_all = np.concatenate(ps_list, axis=0)
    f_all = np.concatenate(f_list, axis=0)
    simo_all = np.concatenate(simo_list, axis=0)
    has_simo_all = np.concatenate(has_simo_list, axis=0)
    utm_all = np.clip(np.concatenate(utm_list, axis=0), 2.1, 4.9)
    sw_all = np.concatenate(w_sample_list, axis=0)
    n = len(u_all)

    v14_start = n - len(u14)
    rng = np.random.default_rng(202614)
    perm_all = rng.permutation(n)
    val_mask = np.zeros(n, dtype=bool)
    val_mask[perm_all[: max(320, int(0.05 * n))]] = True
    val_v14 = np.flatnonzero(val_mask & (np.arange(n) >= v14_start))
    if len(val_v14) < 240:
        cand_v14 = np.arange(v14_start, n)
        rng.shuffle(cand_v14)
        val_mask[cand_v14[:280]] = True
        val_v14 = np.flatnonzero(val_mask & (np.arange(n) >= v14_start))

    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)
    tr_sim_idx = np.flatnonzero((~val_mask) & has_simo_all)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    print(
        f"[v14-train] Training {n_ensemble}-member 164D SurrogateV14-SIMo (h={hidden}, b={n_blocks}, "
        f"N={n}, train={len(tr_idx)}, val={len(va_idx)}, v14_val={len(val_v14)}) on {dev}",
        flush=True,
    )

    u_t = torch.from_numpy(u_all).to(dev)
    bm_t = torch.from_numpy(bm_all).to(dev)
    w4_t = torch.from_numpy(w4_all).to(dev)
    v9_t = torch.from_numpy(v9_all).to(dev)
    f1_t = torch.from_numpy(f1_all).to(dev)
    v10_t = torch.from_numpy(v10_all).to(dev)
    ps_t = torch.from_numpy(ps_all).to(dev)
    utm_t = torch.from_numpy(utm_all).to(dev)
    sw_t = torch.from_numpy(sw_all).to(dev)
    simo_t = F.normalize(torch.from_numpy(simo_all).to(dev), dim=-1)
    has_simo_t = torch.from_numpy(has_simo_all).to(dev)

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
    models_eval: list[DifferentiableForwardSurrogateV14] = []

    for mi in range(n_ensemble):
        torch.manual_seed(1400 + mi * 47)
        model = DifferentiableForwardSurrogateV14(
            u_dim=int(u_all.shape[1]),
            v9_dim=int(v9_all.shape[1]),
            f1_dim=int(f1_all.shape[1]),
            v10_dim=int(v10_all.shape[1]),
            ps_dim=PS_DIM,
            hidden=hidden,
            n_blocks=n_blocks,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        best_val = float("inf")
        best_sd: dict[str, Any] | None = None
        v14_only = torch.from_numpy(val_v14).to(dev)

        for ep in range(epochs):
            model.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            # Oversample v14 SIM-o slice slightly inside each epoch so SIM-o gradient is strong and dense
            sim_perm = tr_sim_idx[rng.permutation(len(tr_sim_idx))]
            sim_ptr = 0
            for b0 in range(0, len(perm), batch_size):
                bi = perm[b0 : b0 + batch_size]
                # Guarantee >= 64 SIM-o samples per step by appending a slice of v14
                s_end = sim_ptr + 64
                if s_end > len(sim_perm):
                    sim_perm = tr_sim_idx[rng.permutation(len(tr_sim_idx))]
                    sim_ptr = 0
                    s_end = 64
                bi_full = np.concatenate([bi, sim_perm[sim_ptr:s_end]], axis=0)
                sim_ptr = s_end

                w = sw_t[bi_full]
                w = w / w.mean().clamp_min(1e-6)
                out = model(
                    u_t[bi_full],
                    bm_t[bi_full],
                    w4_t[bi_full],
                    v9_t[bi_full],
                    f1_t[bi_full],
                    v10_t[bi_full],
                    ps_t[bi_full],
                )
                l_sv = (w * (1.0 - (out["sv"] * sv_t[bi_full]).sum(-1))).mean()
                l_ec2 = (w * (1.0 - (out["ec2"] * ec2_t[bi_full]).sum(-1))).mean()
                l_mel = (w * F.smooth_l1_loss(out["mel_m"], mel_m_t[bi_full], reduction="none").mean(-1)).mean()
                l_mels = (w * F.smooth_l1_loss(out["mel_s"], mel_s_t[bi_full], reduction="none").mean(-1)).mean()
                l_lpc = (w * F.smooth_l1_loss(out["lpc"], lpc_t[bi_full], reduction="none").mean(-1)).mean()
                l_bnd = (w * F.smooth_l1_loss(out["bands"], bnd_t[bi_full], reduction="none").mean(-1)).mean()
                l_src = (w * F.smooth_l1_loss(out["src"], src_t[bi_full], reduction="none").mean(-1)).mean()
                l_dyn = (w * F.smooth_l1_loss(out["dyn"], dyn_t[bi_full], reduction="none").mean(-1)).mean()
                l_utm = (w * F.smooth_l1_loss(out["utmos"], utm_t[bi_full], reduction="none")).mean()

                sm = has_simo_t[bi_full]
                if bool(sm.sum().item() >= 8):
                    sp = out["sim_o"][sm]
                    st = simo_t[bi_full][sm]
                    ws = sw_t[bi_full][sm]
                    ws = ws / ws.mean().clamp_min(1e-6)
                    l_simo = (ws * (1.0 - (sp * st).sum(-1))).mean()
                    # Pairwise inter-speaker SIM-o similarity matrix alignment teaches true separation axes
                    g_p = sp @ sp.T
                    g_t = st @ st.T
                    l_gram = F.smooth_l1_loss(g_p, g_t, beta=0.04)
                else:
                    l_simo = torch.zeros((), device=dev)
                    l_gram = torch.zeros((), device=dev)

                loss = (
                    12.5 * l_simo
                    + 6.0 * l_gram
                    + 3.2 * l_sv
                    + 5.8 * l_ec2
                    + 0.85 * l_mel
                    + 0.55 * l_mels
                    + 2.2 * l_lpc
                    + 0.6 * l_bnd
                    + 0.9 * l_src
                    + 0.8 * l_dyn
                    + 3.2 * l_utm
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                model.eval()
                with torch.inference_mode():
                    vo = model(u_t[va_idx], bm_t[va_idx], w4_t[va_idx], v9_t[va_idx], f1_t[va_idx], v10_t[va_idx], ps_t[va_idx])
                    vo14 = model(u_t[v14_only], bm_t[v14_only], w4_t[v14_only], v9_t[v14_only], f1_t[v14_only], v10_t[v14_only], ps_t[v14_only])
                    v_simo = float((vo14["sim_o"] * simo_t[v14_only]).sum(-1).mean().item())
                    v_ec2 = float((vo["ec2"] * ec2_t[va_idx]).sum(-1).mean().item())
                    v_lpc = float((vo["lpc"] - lpc_t[va_idx]).abs().mean().item())
                    v_utm = float((vo["utmos"] - utm_t[va_idx]).abs().mean().item())
                    v_sc = 12.5 * (1.0 - v_simo) + 5.8 * (1.0 - v_ec2) + 2.2 * v_lpc + 3.2 * v_utm
                    if v_sc < best_val:
                        best_val = v_sc
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if (ep + 1) in (40, 80, 120, epochs):
                    print(
                        f"  [m{mi} ep={ep+1:3d}] val simo={v_simo:.4f} ec2={v_ec2:.4f} lpc={v_lpc:.4f} utm={v_utm:.3f}",
                        flush=True,
                    )

        assert best_sd is not None
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model.eval()
        states.append(best_sd)
        models_eval.append(model)

    with torch.inference_mode():
        preds = [m(u_t[va_idx], bm_t[va_idx], w4_t[va_idx], v9_t[va_idx], f1_t[va_idx], v10_t[va_idx], ps_t[va_idx]) for m in models_eval]
        sv_ens = F.normalize(torch.stack([p["sv"] for p in preds], 0).mean(0), dim=-1)
        ec2_ens = F.normalize(torch.stack([p["ec2"] for p in preds], 0).mean(0), dim=-1)
        lpc_ens = torch.stack([p["lpc"] for p in preds], 0).mean(0)
        utm_ens = torch.stack([p["utmos"] for p in preds], 0).mean(0)
        ens_sv = float((sv_ens * sv_t[va_idx]).sum(-1).mean().item())
        ens_ec2 = float((ec2_ens * ec2_t[va_idx]).sum(-1).mean().item())
        ens_lpc = float((lpc_ens - lpc_t[va_idx]).abs().mean().item())
        ens_utm = float((utm_ens - utm_t[va_idx]).abs().mean().item())

        v14_only = torch.from_numpy(val_v14).to(dev)
        p14 = [m(u_t[v14_only], bm_t[v14_only], w4_t[v14_only], v9_t[v14_only], f1_t[v14_only], v10_t[v14_only], ps_t[v14_only]) for m in models_eval]
        simo14_ens = F.normalize(torch.stack([p["sim_o"] for p in p14], 0).mean(0), dim=-1)
        ens_simo14 = float((simo14_ens * simo_t[v14_only]).sum(-1).mean().item())
        sv14 = float((F.normalize(torch.stack([p["sv"] for p in p14], 0).mean(0), dim=-1) * sv_t[v14_only]).sum(-1).mean().item())
        ec14 = float((F.normalize(torch.stack([p["ec2"] for p in p14], 0).mean(0), dim=-1) * ec2_t[v14_only]).sum(-1).mean().item())
        u14_m = float((torch.stack([p["utmos"] for p in p14], 0).mean(0) - utm_t[v14_only]).abs().mean().item())

    print(
        f"[v14-train] ENSEMBLE ALL-VAL: sv_cos={ens_sv:.4f} ec2_cos={ens_ec2:.4f} lpc_mae={ens_lpc:.4f} utm_mae={ens_utm:.3f}\n"
        f"[v14-train] ENSEMBLE V14-2P : sim_o={ens_simo14:.4f} sv_cos={sv14:.4f} ec2_cos={ec14:.4f} utm_mae={u14_m:.3f}",
        flush=True,
    )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 14,
            "u_dim": int(u_all.shape[1]),
            "v9_dim": int(v9_all.shape[1]),
            "f1_dim": int(f1_all.shape[1]),
            "v10_dim": int(v10_all.shape[1]),
            "ps_dim": PS_DIM,
            "ps_max_shift": PS_MAX_SHIFT,
            "v9_scales": V9_EXT_SCALES.tolist(),
            "f1_scales": F1_EXT_SCALES.tolist(),
            "v10_scales": V10_EXT_SCALES.tolist(),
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
                "v14_2p_sim_o_cos": round(ens_simo14, 4),
                "v14_2p_sv_cos": round(sv14, 4),
                "v14_2p_ec2_cos": round(ec14, 4),
                "v14_2p_utmos_mae": round(u14_m, 3),
            },
        },
        out_ckpt,
    )
    print(f"[v14-train] Saved 4-member 164D SIM-o Surrogate -> {out_ckpt}", flush=True)
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 164D SIM-o-Native DifferentiableForwardSurrogateV14.")
    ap.add_argument("--n-samples", type=int, default=4800)
    ap.add_argument("--jobs", type=int, default=min(40, _effective_cpus()))
    ap.add_argument("--epochs", type=int, default=165)
    ap.add_argument("--ensemble", type=int, default=4)
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / "out/hill/voice-clone-v9"
    v9_npz = out_dir / "synth_dataset_v9.npz"
    v10_npz = out_dir / "synth_dataset_v10_bm.npz"
    v11_npz = out_dir / "synth_dataset_v11_wide.npz"
    v12_npz = out_dir / "synth_dataset_v12_v9phys.npz"
    v13_npz = out_dir / "synth_dataset_v13_f1unlock.npz"
    v14_npz = out_dir / "synth_dataset_v14_simo.npz"
    out_ckpt = out_dir / "surrogate_v14_simo.pt"
    chimera_bin = REPO_ROOT / "target/release/chimera"

    if not args.train_only and (args.gen_only or not v14_npz.exists()):
        generate_v14_dataset(v14_npz, chimera_bin, n_samples=args.n_samples, jobs=args.jobs)
    if args.gen_only:
        return

    train_surrogate_v14(
        v9_npz,
        v10_npz,
        v11_npz,
        v12_npz,
        v13_npz,
        v14_npz,
        out_ckpt,
        n_ensemble=args.ensemble,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
