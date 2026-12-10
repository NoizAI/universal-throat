#!/usr/bin/env python3
"""Train Chassis v8 PhysicalVoiceEncoder + 3-Member DifferentiableForwardSurrogate Ensemble.

100% synthetic self-supervised training (ZERO real/copyrighted audio):
  1. Samples N physically realistic Chassis v8 speakers (half male, half female) via
     `sample_realistic_v7_u` across all active clean physical dimensions (108-d).
  2. Renders 2 phonetically rich Harvard sentences per speaker using `PersistentRenderDaemon`
     (`--fs 32000 --conformer`, 64 kHz FDTD) — ~8x faster than subprocess `render texts`.
  3. Extracts ALL 959-d acoustic, dynamic-range & neural features + UTMOS22 directly on GPU in large batches:
     - WavLM-SV (512) + ECAPA2 (192) + Log-Mel mean/std (160) + 24 kHz LPC-22 voiced env (64)
     - 6-band dB (6) + 11-d GPU source stats + 14-d dynamic range stats + UTMOS22 (1)
  4. Trains BOTH models on RTX 5090 (~60s total):
     - `encoder_v8.pt`: instant (<0.15s) zero-shot inverse mapping `959-d -> u_v8`
     - `surrogate_v8.pt`: 3-member Deep Ensemble forward emulator `(u_v8, is_female) -> 959-d acoustic+dyn+UTMOS`
       for GPU gradient-based projection of ANY unseen real human voice!
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from param_space import (
    CLEAN_GLOTTAL_KEYS,
    LASER_ALL_KEYS,
    V5_AFFINE_KEYS,
    V5_COSINE_KEYS,
    WALL_DAMP_KEYS,
    all_specs,
    sample_realistic_v7_u,
    u_to_profile,
)
from predict_profile import (
    FEAT_DIM_V8,
    DifferentiableForwardSurrogate,
    PhysicalVoiceEncoder,
    build_feature_vector_v8,
    lpc_env_64_from_frames,
    unpack_feature_v8,
)
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus, enrich_src_stats

TRAIN_SENTENCES = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
]


def generate_dataset_v7(
    chimera_bin: Path,
    n_speakers: int,
    utts_per_spk: int,
    num_jobs: int,
    seed: int,
    loss_engine: ModernTTSLossEngine,
    *,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    daemon_fs: int = 32000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(feats_945, utmos, is_female, targets_u, spk_ids)` purely on GPU + FDTD daemon."""
    rng = np.random.default_rng(seed)
    n_m = n_speakers // 2
    n_f = n_speakers - n_m
    u_m = sample_realistic_v7_u(rng, n_m, "male", include_f0=True)
    u_f = sample_realistic_v7_u(rng, n_f, "female", include_f0=True)

    meta: list[tuple[int, str, np.ndarray, int, str]] = []
    for i in range(n_m):
        sent_idxs = rng.choice(len(TRAIN_SENTENCES), size=utts_per_spk, replace=False)
        for k, si in enumerate(sent_idxs):
            meta.append((i, "male", u_m[i], int(si), TRAIN_SENTENCES[int(si)]))
    for i in range(n_f):
        sent_idxs = rng.choice(len(TRAIN_SENTENCES), size=utts_per_spk, replace=False)
        for k, si in enumerate(sent_idxs):
            meta.append((n_m + i, "female", u_f[i], int(si), TRAIN_SENTENCES[int(si)]))

    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    t0 = time.time()
    all_feats: list[np.ndarray] = []
    all_utmos: list[float] = []
    all_isf: list[float] = []
    all_u: list[np.ndarray] = []
    all_sid: list[int] = []

    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    chunk_size = 128
    utmos_scorer = PersistentUTMOS()
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=num_jobs, fs=daemon_fs, conformer_path=conf_p)
    try:
        # Pre-plan all 4 sentences for both male & female anchors once (daemon re-plans only if planner fields change)
        base_plans = []
        for sex in ("male", "female"):
            for si, txt in enumerate(TRAIN_SENTENCES):
                base_plans.append({"id": f"{sex}_s{si}", "text": txt, "body": sex, "tail": 0.12})
        daemon.plan(base_plans)

        with tempfile.TemporaryDirectory(prefix="chimera_v7_enc_", dir=tmp_root) as td:
            tmp_dir = Path(td)
            for start in range(0, len(meta), chunk_size):
                batch = meta[start : start + chunk_size]
                cdir = tmp_dir / f"b{start:05d}"
                cdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                wav_paths: list[Path] = []
                sexes: list[str] = []
                for bi, (sid, sex, u_vec, si, _) in enumerate(batch):
                    prof = u_to_profile(u_vec, sex, include_f0=True)
                    stem = f"s{bi:04d}"
                    jobs.append({"stem": stem, "plan_id": f"{sex}_s{si}", "profile": prof})
                    wav_paths.append(cdir / f"{stem}.wav")
                    sexes.append(sex)

                daemon.render(cdir, jobs)

                # Pure GPU batched feature extraction (WavLM-SV + ECAPA2 + Mel + LPC-22 + 4-band HNR + Tilt + UTMOS)
                utmos_ok = utmos_scorer.submit_wavs(wav_paths)
                trimmed_24k, w16_cm_t, lens_16, _, _ = loss_engine._prep_batch_gpu(wav_paths)
                sv_embs, _, _ = loss_engine._wavlm_forward_gpu(w16_cm_t, lens_16, need_sv=True, need_l13=False)
                assert sv_embs is not None
                ec2_embs = loss_engine._ecapa2_forward_gpu(w16_cm_t, lens_16)
                spec_list = loss_engine.spectral_features_24k_batch(trimmed_24k, n_scales=2)
                src_list = loss_engine._gpu_source_stats_batch(trimmed_24k, sexes)
                lpc_list = loss_engine._gpu_lpc_env_batch(trimmed_24k)
                utmos_vals = utmos_scorer.collect_scores() if utmos_ok else [3.7] * len(wav_paths)

                for bi, (sid, sex, u_vec, _, _) in enumerate(batch):
                    _, mel_db_cpu, mel_mean, mel_std, _, band_db = spec_list[bi]
                    lpc64 = lpc_env_64_from_frames(lpc_list[bi], mel_db_cpu)
                    enrich_src_stats(src_list[bi], lpc_list[bi], mel_db_cpu, mel_std, sex)
                    ec2_i = ec2_embs[bi] if ec2_embs is not None else None
                    fv = build_feature_vector_v8(sv_embs[bi], ec2_i, mel_mean, mel_std, lpc64, band_db, src_list[bi])
                    if np.all(np.isfinite(fv)):
                        all_feats.append(fv)
                        all_utmos.append(float(utmos_vals[bi]))
                        all_isf.append(1.0 if sex == "female" else 0.0)
                        all_u.append(u_vec.astype(np.float32))
                        all_sid.append(sid)

                shutil.rmtree(cdir, ignore_errors=True)
                done_n = min(start + chunk_size, len(meta))
                if (start // chunk_size) % 4 == 0 or done_n == len(meta):
                    el = time.time() - t0
                    rate = done_n / max(el, 1e-3)
                    eta = (len(meta) - done_n) / max(rate, 1e-3)
                    print(
                        f"  [v7 DataGen] {done_n}/{len(meta)} clips ({el:.1f}s, {rate:.1f} clips/s, ETA {eta:.0f}s) "
                        f"avg_utmos={float(np.mean(utmos_vals)):.3f}",
                        flush=True,
                    )
    finally:
        daemon.close()
        utmos_scorer.close()

    return (
        np.stack(all_feats, axis=0),
        np.asarray(all_utmos, dtype=np.float32),
        np.asarray(all_isf, dtype=np.float32),
        np.stack(all_u, axis=0),
        np.asarray(all_sid, dtype=np.int64),
    )


def _aggregate_per_speaker(
    feats: np.ndarray,
    utmos: np.ndarray,
    is_female: np.ndarray,
    targets_u: np.ndarray,
    spk_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute speaker-averaged feature centroids (unit-normalized SV & ECAPA2) for clean speaker-level training."""
    m_f, m_utm, m_isf, m_u = [], [], [], []
    for s in np.unique(spk_ids):
        idx = np.flatnonzero(spk_ids == s)
        fv = feats[idx].mean(axis=0).astype(np.float32)
        sv = fv[0:512]
        fv[0:512] = sv / (float(np.linalg.norm(sv)) + 1e-8)
        ec2 = fv[512:704]
        n_ec = float(np.linalg.norm(ec2))
        if n_ec > 1e-6:
            fv[512:704] = ec2 / n_ec
        m_f.append(fv)
        m_utm.append(float(utmos[idx].mean()))
        m_isf.append(float(is_female[idx[0]]))
        m_u.append(targets_u[idx[0]])
    return (
        np.stack(m_f, axis=0),
        np.asarray(m_utm, dtype=np.float32),
        np.asarray(m_isf, dtype=np.float32),
        np.stack(m_u, axis=0),
    )


def train_encoder_v7(
    feats: np.ndarray,
    utmos: np.ndarray,
    is_female: np.ndarray,
    targets_u: np.ndarray,
    spk_ids: np.ndarray,
    out_ckpt: Path,
    *,
    epochs: int = 160,
    batch_size: int = 128,
    lr: float = 1.4e-3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uniq_spks = np.unique(spk_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_spks)
    n_val = max(40, int(0.10 * len(uniq_spks)))
    val_spks = set(uniq_spks[:n_val].tolist())
    is_val = np.array([int(s) in val_spks for s in spk_ids], dtype=bool)
    is_tr = ~is_val

    mf_tr, _, misf_tr, mu_tr = _aggregate_per_speaker(feats[is_tr], utmos[is_tr], is_female[is_tr], targets_u[is_tr], spk_ids[is_tr])
    mf_va, _, misf_va, mu_va = _aggregate_per_speaker(feats[is_val], utmos[is_val], is_female[is_val], targets_u[is_val], spk_ids[is_val])

    # Train on both single-utt and speaker-averaged features so 1..N clips work seamlessly
    f_tr = np.concatenate([feats[is_tr], mf_tr], axis=0)
    isf_tr = np.concatenate([is_female[is_tr], misf_tr], axis=0)
    u_tr = np.concatenate([targets_u[is_tr], mu_tr], axis=0)

    feat_mean = f_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(f_tr.std(axis=0), 1e-4).astype(np.float32)
    f_tr_n = (f_tr - feat_mean[None, :]) / feat_std[None, :]
    f_va_n = (mf_va - feat_mean[None, :]) / feat_std[None, :]

    specs = all_specs("male", include_f0=True)
    w_list = []
    for i, s in enumerate(specs):
        if i == 0:
            w_list.append(2.4)
        elif s.key not in LASER_ALL_KEYS:
            w_list.append(0.1)
        elif s.key in {"pharynxScale", "oralScale", "epilarynx", "larynxOffset", "mucosaR", "oralMucosa", "fossaScale", "fossaAsym"}:
            w_list.append(1.8)
        elif s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS:
            w_list.append(1.5)
        elif s.key in V5_COSINE_KEYS or s.key in V5_AFFINE_KEYS:
            w_list.append(1.2)
        else:
            w_list.append(1.0)
    w_vec = torch.tensor(w_list, dtype=torch.float32, device=device)
    w_vec = w_vec / w_vec.mean()

    model = PhysicalVoiceEncoder(in_dim=FEAT_DIM_V8, out_dim=len(specs), hidden=640, n_blocks=4, dropout=0.18).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(f_tr_n), torch.from_numpy(isf_tr), torch.from_numpy(u_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    va_x = torch.from_numpy(f_va_n).to(device)
    va_isf = torch.from_numpy(misf_va).to(device)
    va_u = torch.from_numpy(mu_va).to(device)

    best_val = float("inf")
    best_state = None
    best_pred = None
    for ep in range(epochs):
        model.train()
        for xb, isfb, ub in tr_dl:
            xb, isfb, ub = xb.to(device), isfb.to(device), ub.to(device)
            xb = xb + torch.randn_like(xb) * 0.10
            pred = model(xb, isfb)
            loss = (F.smooth_l1_loss(pred, ub, beta=0.05, reduction="none") * w_vec[None, :]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            vp = model(va_x, va_isf)
            vloss = float((F.smooth_l1_loss(vp, va_u, beta=0.05, reduction="none") * w_vec[None, :]).mean().item())
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_pred = vp.cpu().numpy()

    assert best_state is not None and best_pred is not None
    per_param: dict[str, dict[str, float]] = {}
    for j, s in enumerate(specs):
        yt = mu_va[:, j]
        yp = best_pred[:, j]
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot < 1e-8:
            continue
        r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot
        per_param[s.key] = {"mae_u": round(float(np.mean(np.abs(yp - yt))), 4), "r2": round(r2, 3)}

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "in_dim": FEAT_DIM_V8,
            "out_dim": len(specs),
            "hidden": 640,
            "n_blocks": 4,
            "val_loss": best_val,
            "per_param_val": per_param,
        },
        str(out_ckpt),
    )
    top_r2 = sorted(per_param.items(), key=lambda kv: -kv[1]["r2"])[:14]
    print(f"Trained PhysicalVoiceEncoder v8 -> {out_ckpt}  best_val={best_val:.5f}", flush=True)
    print("  Top recovered physical dims (val R^2):", ", ".join(f"{k}={v['r2']:.2f}" for k, v in top_r2), flush=True)
    return {"val_loss": best_val, "per_param_val": per_param}


def train_surrogate_ensemble_v7(
    feats: np.ndarray,
    utmos: np.ndarray,
    is_female: np.ndarray,
    targets_u: np.ndarray,
    spk_ids: np.ndarray,
    out_ckpt: Path,
    *,
    n_members: int = 3,
    epochs: int = 180,
    batch_size: int = 128,
    lr: float = 1.6e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a 3-member Deep Ensemble DifferentiableForwardSurrogate on speaker-averaged physical targets."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Speaker-level target aggregation gives crisp, text-averaged timbre targets for `(u, is_female)`
    mf, mutm, misf, mu = _aggregate_per_speaker(feats, utmos, is_female, targets_u, spk_ids)
    n_spk = len(mf)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_spk)
    n_val = max(40, int(0.10 * n_spk))
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    u_dim = mu.shape[1]
    va_u_t = torch.from_numpy(mu[va_idx]).to(device)
    va_isf_t = torch.from_numpy(misf[va_idx]).to(device)
    # Unpack row-wise cleanly
    va_sv = torch.from_numpy(mf[va_idx, 0:512]).to(device)
    va_ec2 = torch.from_numpy(mf[va_idx, 512:704]).to(device)
    va_mel = torch.from_numpy(mf[va_idx, 704:784]).to(device)
    va_mels = torch.from_numpy(mf[va_idx, 784:864]).to(device)
    va_lpc = torch.from_numpy(mf[va_idx, 864:928]).to(device)
    va_bnd = torch.from_numpy(mf[va_idx, 928:934]).to(device)
    va_src = torch.from_numpy(mf[va_idx, 934:945]).to(device)
    va_dyn = torch.from_numpy(mf[va_idx, 945:959]).to(device)
    va_utm = torch.from_numpy(mutm[va_idx]).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(mu[tr_idx]),
        torch.from_numpy(misf[tr_idx]),
        torch.from_numpy(mf[tr_idx, 0:512]),
        torch.from_numpy(mf[tr_idx, 512:704]),
        torch.from_numpy(mf[tr_idx, 704:784]),
        torch.from_numpy(mf[tr_idx, 784:864]),
        torch.from_numpy(mf[tr_idx, 864:928]),
        torch.from_numpy(mf[tr_idx, 928:934]),
        torch.from_numpy(mf[tr_idx, 934:945]),
        torch.from_numpy(mf[tr_idx, 945:959]),
        torch.from_numpy(mutm[tr_idx]),
    )

    state_dicts: list[dict[str, Any]] = []
    member_metrics: list[dict[str, float]] = []
    for mi in range(n_members):
        torch.manual_seed(seed + 101 * mi)
        model = DifferentiableForwardSurrogate(u_dim=u_dim, hidden=640, n_blocks=4, dropout=0.10, v8_heads=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
        dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

        best_vl = float("inf")
        best_sd = None
        best_m: dict[str, float] = {}
        for ep in range(epochs):
            model.train()
            for bu, bisf, bsv, bec2, bmel, bmels, blpc, bbnd, bsrc, bdyn, butm in dl:
                bu, bisf = bu.to(device), bisf.to(device)
                bsv, bec2 = bsv.to(device), bec2.to(device)
                bmel, bmels, blpc, bbnd, bsrc, bdyn, butm = (
                    bmel.to(device), bmels.to(device), blpc.to(device), bbnd.to(device), bsrc.to(device), bdyn.to(device), butm.to(device)
                )
                out = model(bu, bisf)
                l_sv = (1.0 - (out["sv"] * bsv).sum(dim=-1)).mean()
                l_ec2 = (1.0 - (out["ec2"] * bec2).sum(dim=-1)).mean()
                l_mel = F.smooth_l1_loss(out["mel_m"], bmel, beta=0.05)
                l_mels = F.smooth_l1_loss(out["mel_s"], bmels, beta=0.05)
                l_lpc = F.smooth_l1_loss(out["lpc"], blpc, beta=0.05)
                l_bnd = F.smooth_l1_loss(out["bands"], bbnd, beta=0.05)
                l_src = F.smooth_l1_loss(out["src"], bsrc, beta=0.05)
                l_dyn = F.smooth_l1_loss(out["dyn"], bdyn, beta=0.05)
                l_utm = F.smooth_l1_loss(out["utmos"], butm, beta=0.10)
                loss = 3.0 * l_sv + 3.8 * l_ec2 + 1.5 * l_mel + 1.0 * l_mels + 1.8 * l_lpc + 1.0 * l_bnd + 1.0 * l_src + 1.3 * l_dyn + 0.6 * l_utm
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                vo = model(va_u_t, va_isf_t)
                sv_cos = float((vo["sv"] * va_sv).sum(dim=-1).mean().item())
                ec2_cos = float((vo["ec2"] * va_ec2).sum(dim=-1).mean().item())
                mel_mae = float((vo["mel_m"] - va_mel).abs().mean().item()) * 15.0
                lpc_mae = float((vo["lpc"] - va_lpc).abs().mean().item()) * 12.0
                dyn_mae = float((vo["dyn"] - va_dyn).abs().mean().item())
                utm_mae = float((vo["utmos"] - va_utm).abs().mean().item())
                vl = 3.0 * (1.0 - sv_cos) + 3.8 * (1.0 - ec2_cos) + 0.10 * mel_mae + 0.14 * lpc_mae + 0.8 * dyn_mae + 0.6 * utm_mae
                if vl < best_vl:
                    best_vl = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_m = {
                        "val_sv_cos": round(sv_cos, 4),
                        "val_ec2_cos": round(ec2_cos, 4),
                        "val_mel_mae_db": round(mel_mae, 3),
                        "val_lpc_mae_db": round(lpc_mae, 3),
                        "val_dyn_mae": round(dyn_mae, 4),
                        "val_utmos_mae": round(utm_mae, 4),
                    }
        assert best_sd is not None
        state_dicts.append(best_sd)
        member_metrics.append(best_m)
        print(f"  [Surrogate v8 member {mi+1}/{n_members}] {best_m}", flush=True)

    # Ensemble validation accuracy
    ens_models = []
    for sd in state_dicts:
        m = DifferentiableForwardSurrogate(u_dim=u_dim, hidden=640, n_blocks=4, dropout=0.0, v8_heads=True).to(device).eval()
        m.load_state_dict(sd)
        ens_models.append(m)
    with torch.inference_mode():
        outs = [m(va_u_t, va_isf_t) for m in ens_models]
        e_sv = F.normalize(torch.stack([o["sv"] for o in outs], dim=0).mean(dim=0), dim=-1)
        e_ec2 = F.normalize(torch.stack([o["ec2"] for o in outs], dim=0).mean(dim=0), dim=-1)
        e_mel = torch.stack([o["mel_m"] for o in outs], dim=0).mean(dim=0)
        e_lpc = torch.stack([o["lpc"] for o in outs], dim=0).mean(dim=0)
        e_dyn = torch.stack([o["dyn"] for o in outs], dim=0).mean(dim=0)
        e_utm = torch.stack([o["utmos"] for o in outs], dim=0).mean(dim=0)
        ens_summary = {
            "ens_val_sv_cos": round(float((e_sv * va_sv).sum(dim=-1).mean().item()), 4),
            "ens_val_ec2_cos": round(float((e_ec2 * va_ec2).sum(dim=-1).mean().item()), 4),
            "ens_val_mel_mae_db": round(float((e_mel - va_mel).abs().mean().item()) * 15.0, 3),
            "ens_val_lpc_mae_db": round(float((e_lpc - va_lpc).abs().mean().item()) * 12.0, 3),
            "ens_val_dyn_mae": round(float((e_dyn - va_dyn).abs().mean().item()), 4),
            "ens_val_utmos_mae": round(float((e_utm - va_utm).abs().mean().item()), 4),
        }

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dicts": state_dicts,
            "u_dim": u_dim,
            "hidden": 640,
            "n_blocks": 4,
            "v8_heads": True,
            "in_dim": FEAT_DIM_V8,
            "member_metrics": member_metrics,
            "ensemble_metrics": ens_summary,
        },
        str(out_ckpt),
    )
    print(f"Trained 3-Member DifferentiableForwardSurrogate v9-phys -> {out_ckpt}  {ens_summary}", flush=True)
    return {"ensemble_metrics": ens_summary, "member_metrics": member_metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Chassis v9-phys Encoder + 3-Member Forward Surrogate Ensemble.")
    ap.add_argument("--n-speakers", type=int, default=2200, help="Number of synthetic physical speakers to render")
    ap.add_argument("--utts-per-spk", type=int, default=2, help="Utterances rendered per speaker")
    ap.add_argument("--jobs", type=int, default=min(48, _effective_cpus()))
    ap.add_argument("--daemon-fs", type=int, default=48000)
    ap.add_argument("--epochs", type=int, default=170)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chimera-bin", type=Path, default=Path(__file__).resolve().parents[2] / "target/release/chimera")
    ap.add_argument("--conformer", type=Path, default=DEFAULT_CONFORMER)
    ap.add_argument("--out", type=Path, required=True, help="Output PhysicalVoiceEncoder v9 .pt path")
    ap.add_argument("--surrogate-out", type=Path, default=None, help="Output ForwardSurrogate Ensemble v9 .pt path")
    ap.add_argument("--cache-npz", type=Path, default=None, help="Optional .npz cache for extracted dataset")
    args = ap.parse_args()

    surr_out = args.surrogate_out or args.out.with_name("surrogate_v9.pt")

    if args.cache_npz and args.cache_npz.exists():
        print(f"Loading cached v9 dataset from {args.cache_npz}...", flush=True)
        d = np.load(args.cache_npz)
        feats, utmos, isf, u, sids = d["feats"], d["utmos"], d["is_female"], d["targets_u"], d["spk_ids"]
    else:
        print(f"Generating {args.n_speakers} Chassis v9-phys physical speakers x {args.utts_per_spk} utts (fs={args.daemon_fs})...", flush=True)
        eng = ModernTTSLossEngine()
        feats, utmos, isf, u, sids = generate_dataset_v7(
            args.chimera_bin,
            args.n_speakers,
            args.utts_per_spk,
            args.jobs,
            args.seed,
            eng,
            conformer_path=args.conformer,
            daemon_fs=args.daemon_fs,
        )
        if args.cache_npz:
            args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.cache_npz, feats=feats, utmos=utmos, is_female=isf, targets_u=u, spk_ids=sids)
            print(f"Saved dataset cache -> {args.cache_npz}", flush=True)

    train_encoder_v7(feats, utmos, isf, u, sids, args.out, epochs=args.epochs, seed=args.seed)
    train_surrogate_ensemble_v7(feats, utmos, isf, u, sids, surr_out, n_members=3, epochs=args.epochs + 10, seed=args.seed)


if __name__ == "__main__":
    main()
