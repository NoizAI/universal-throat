#!/usr/bin/env python3
"""Train Phase 4 P2MotorNetV3: gender-split 6-ch glottal TCN with two-stage Gaussian LP.

Fixes P2v2's 10-35 Hz flutter shortcut:
- Strictly 6 glottal channels (0..5); zero d_epi (ch10) & zero articulation distortion (ch6..11).
- Gender-specific physiological bounds (Male F0 capped at +/-0.75 st, Female +/-1.35 st).
- Two-stage differentiable Gaussian LP (sigma=4.5 -> eff 6.36 frames = 63.6 ms) inside both
  P2MotorNetV3 and candidate optimization.
- Direct 10-35 Hz am_flutter penalty + stronger UV2 (+1.35) & WER (-14.0) guardrails.
- Smooth mean+std pooling in SurrogateNetV3 (no max_h spike exploitation).
- Strong teacher anchoring in hybrid_v3 (huber_w=0.45) + alpha=0.0 evaluated per gender.
- Strictly zero-overlap train280 (140M + 140F), frozen unseen disc_v4.pt audit, held64 SEALED.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import GANDiscScorer
from p2_motor_model import (
    ACTIVE_V3_CHANNELS,
    CHANNEL_NAMES,
    FEAT_DIM,
    MAX_AMP_V3_F,
    MAX_AMP_V3_M,
    MOTOR_DIM,
    P2MotorNetV3,
    compute_am_flutter,
    count_params,
    extract_plan_features_daemon,
    gaussian_smooth_1d,
    predict_motor_tracks,
    smooth_np,
)
from polish_v6_p3_degrain import compute_vctk_target_ltas
from train_p2_motor import build_train240, parallel_render_jobs, parallel_score_4gpu, spearman_corr

_ACTIVE_MASK = np.zeros((MOTOR_DIM,), dtype=np.float32)
for _c in ACTIVE_V3_CHANNELS:
    _ACTIVE_MASK[_c] = 1.0
_AMP_DEN_M = np.where(MAX_AMP_V3_M > 1e-6, MAX_AMP_V3_M, 1.0).astype(np.float32)
_AMP_DEN_F = np.where(MAX_AMP_V3_F > 1e-6, MAX_AMP_V3_F, 1.0).astype(np.float32)


def body_amp(is_fem: float) -> np.ndarray:
    return MAX_AMP_V3_F if is_fem > 0.5 else MAX_AMP_V3_M


def body_amp_den(is_fem: float) -> np.ndarray:
    return _AMP_DEN_F if is_fem > 0.5 else _AMP_DEN_M


def attach_am_flutter(scores: dict[str, dict[str, Any]], wav_map: dict[str, Path], keys: list[str]) -> None:
    with ThreadPoolExecutor(max_workers=16) as ex:
        vals = list(ex.map(lambda k: compute_am_flutter(wav_map[k]), keys))
    for k, v in zip(keys, vals):
        scores[k]["am_flutter"] = float(v)


def sample_v3_motor(
    n_frames: int,
    is_fem: float,
    rng: np.random.Generator,
    scale: float = 0.65,
    sigma_range: tuple[float, float] = (7.0, 20.0),
) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=(n_frames, MOTOR_DIM)).astype(np.float32)
    sm = smooth_np(raw, sigma_frames=float(rng.uniform(*sigma_range)))
    sm = sm / (np.std(sm, axis=0, keepdims=True) + 1e-5)
    mask = _ACTIVE_MASK.reshape(1, MOTOR_DIM).copy()
    if rng.random() < 0.35:
        keep = [c for c in ACTIVE_V3_CHANNELS if rng.random() < 0.55]
        if not keep:
            keep = [int(rng.choice(ACTIVE_V3_CHANNELS))]
        mask[:] = 0.0
        for c in keep:
            mask[0, c] = 1.0
    bias = rng.normal(0.0, 0.55, size=(1, MOTOR_DIM)).astype(np.float32)
    amp = body_amp(is_fem)
    return (np.tanh((sm * 0.55 + bias) * scale) * amp[None, :] * mask).astype(np.float32)


def reward_v3(rec: dict[str, Any], base_rec: dict[str, Any]) -> float:
    dz5 = rec["z_v5"] - base_rec["z_v5"]
    duv = rec["uv2"] - base_rec["uv2"]
    dlt = base_rec["ltas_err"] - rec["ltas_err"]
    wer_pen = 14.0 * max(0.0, rec["wer"] - base_rec["wer"])
    flut_pen = 10.0 * max(0.0, rec["am_flutter"] - base_rec["am_flutter"])
    return 1.05 * dz5 + 1.35 * duv + 0.35 * dlt - wer_pen - flut_pen


def teacher_accept(rec: dict[str, Any], base_rec: dict[str, Any], rew: float, prev_best: float) -> bool:
    return (
        rec["wer"] <= base_rec["wer"] + 1e-6
        and rec["uv2"] >= base_rec["uv2"] - 0.05
        and rec["am_flutter"] <= base_rec["am_flutter"] + 0.003
        and rew > prev_best + 1e-4
    )


class SurrogateNetV3(nn.Module):
    """Gender-conditioned sequence surrogate with smooth mean+std pooling (no max spikes)."""

    def __init__(self, feat_dim: int = FEAT_DIM, motor_dim: int = MOTOR_DIM, ch: int = 96) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim + motor_dim * 2, ch)
        self.c1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=5, padding=4, dilation=2)
        self.n1 = nn.LayerNorm(ch)
        self.n2 = nn.LayerNorm(ch)
        self.head = nn.Sequential(
            nn.Linear(ch * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.u_skip_m = nn.Linear(motor_dim, 1)
        self.u_skip_f = nn.Linear(motor_dim, 1)

    def forward(self, pf_norm: torch.Tensor, u_norm: torch.Tensor, mask: torch.Tensor, is_fem: torch.Tensor) -> torch.Tensor:
        x = torch.cat([pf_norm, u_norm, u_norm * is_fem], dim=-1)
        h = self.proj(x)
        h = h + F.gelu(self.c1(self.n1(h).transpose(1, 2)).transpose(1, 2))
        h = h + F.gelu(self.c2(self.n2(h).transpose(1, 2)).transpose(1, 2))
        m = mask.unsqueeze(-1)
        den = m.sum(dim=1).clamp_min(1.0)
        mean_h = (h * m).sum(dim=1) / den
        var_h = (((h - mean_h.unsqueeze(1)) ** 2) * m).sum(dim=1) / den
        std_h = torch.sqrt(var_h + 1e-5)
        mean_u = (u_norm * m).sum(dim=1) / den
        isf = is_fem.view(-1, 1)
        skip = self.u_skip_f(mean_u) * isf + self.u_skip_m(mean_u) * (1.0 - isf)
        return self.head(torch.cat([mean_h, std_h], dim=-1)).squeeze(-1) + skip.squeeze(-1)


def fit_surrogate_v3(
    replay: list[tuple[str, np.ndarray, float]],
    pf_norm: dict[str, np.ndarray],
    is_fem_map: dict[str, float],
    device: torch.device,
    epochs: int = 40,
    seed: int = 0,
) -> tuple[SurrogateNetV3, float, float, float]:
    rng = np.random.default_rng(seed)
    idxs = np.arange(len(replay))
    rng.shuffle(idxs)
    n_val = max(30, int(0.10 * len(replay)))
    val_idx, tr_idx = idxs[:n_val], idxs[n_val:]

    def _collate(sel: np.ndarray):
        max_t = max(replay[i][1].shape[0] for i in sel)
        bs = len(sel)
        pf_b = np.zeros((bs, max_t, FEAT_DIM), dtype=np.float32)
        u_b = np.zeros((bs, max_t, MOTOR_DIM), dtype=np.float32)
        m_b = np.zeros((bs, max_t), dtype=np.float32)
        f_b = np.zeros((bs, 1, 1), dtype=np.float32)
        y_b = np.zeros((bs,), dtype=np.float32)
        for j, idx in enumerate(sel):
            iid, u, y = replay[idx]
            t = u.shape[0]
            isf = is_fem_map[iid]
            pf_b[j, :t] = pf_norm[iid][:t]
            u_b[j, :t] = (u / body_amp_den(isf)[None, :]) * _ACTIVE_MASK[None, :]
            m_b[j, :t] = 1.0
            f_b[j, 0, 0] = isf
            y_b[j] = y
        return (
            torch.from_numpy(pf_b).to(device),
            torch.from_numpy(u_b).to(device),
            torch.from_numpy(m_b).to(device),
            torch.from_numpy(f_b).to(device),
            torch.from_numpy(y_b).to(device),
        )

    net = SurrogateNetV3().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-3)
    for _ in range(epochs):
        net.train()
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), 64):
            pf_t, u_t, m_t, f_t, y_t = _collate(tr_idx[s : s + 64])
            loss = F.smooth_l1_loss(net(pf_t, u_t, m_t, f_t), y_t, beta=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

    net.eval()
    preds, ys, fs = [], [], []
    with torch.no_grad():
        for s in range(0, len(val_idx), 128):
            pf_t, u_t, m_t, f_t, y_t = _collate(val_idx[s : s + 128])
            preds.extend(net(pf_t, u_t, m_t, f_t).cpu().numpy().tolist())
            ys.extend(y_t.cpu().numpy().tolist())
            fs.extend(f_t.view(-1).cpu().numpy().tolist())
    pa, ya, fa = np.array(preds), np.array(ys), np.array(fs)
    rho_all = spearman_corr(pa, ya)
    rho_m = spearman_corr(pa[fa < 0.5], ya[fa < 0.5])
    rho_f = spearman_corr(pa[fa > 0.5], ya[fa > 0.5])
    return net, rho_all, rho_m, rho_f


def generate_cands_v3(
    surr: SurrogateNetV3,
    pf_norm: dict[str, np.ndarray],
    is_fem_map: dict[str, float],
    best_u: dict[str, np.ndarray],
    item_ids: list[str],
    device: torch.device,
    rng: np.random.Generator,
    n_surr: int = 5,
    n_rand: int = 5,
    trust_scale: float = 0.50,
    sigma: float = 4.5,
) -> list[tuple[str, str, np.ndarray]]:
    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)
    am_t = torch.from_numpy(_ACTIVE_MASK).to(device).view(1, 1, MOTOR_DIM)
    tasks: list[tuple[str, str, np.ndarray]] = []
    step_sizes = np.linspace(0.10, 0.40, max(n_surr, n_rand))
    for iid in item_ids:
        isf_val = is_fem_map[iid]
        amp = body_amp(isf_val)
        amp_den = body_amp_den(isf_val)
        pf = torch.from_numpy(pf_norm[iid]).unsqueeze(0).to(device)
        t_len = pf.shape[1]
        m = torch.ones((1, t_len), device=device)
        isf = torch.tensor([[[isf_val]]], dtype=torch.float32, device=device)
        u0_n = (best_u[iid] / amp_den[None, :]) * _ACTIVE_MASK[None, :]
        z0 = np.arctanh(np.clip(u0_n, -0.95, 0.95)).astype(np.float32)
        z = torch.from_numpy(z0).unsqueeze(0).to(device).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=0.12)
        saved = []
        for step in range(18):
            u_sm = gaussian_smooth_1d(torch.tanh(gaussian_smooth_1d(z, sigma=sigma)), sigma=sigma) * am_t
            rew = surr(pf, u_sm, m, isf).sum()
            reg = 0.12 * (u_sm[:, 1:] - u_sm[:, :-1]).pow(2).mean() + 0.04 * u_sm.pow(2).mean()
            loss = -(rew - reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step in (2, 5, 9, 13, 17):
                saved.append((u_sm.detach().squeeze(0).cpu().numpy() * amp[None, :]).astype(np.float32))
        for j, cand_u in enumerate(saved[:n_surr]):
            tasks.append((f"cand_{iid}_s{j}", iid, cand_u))
        for j in range(n_rand):
            du = sample_v3_motor(
                t_len, isf_val, rng, scale=float(step_sizes[j % len(step_sizes)]) * trust_scale * 2.5, sigma_range=(7.0, 20.0)
            )
            cand_u = np.clip(best_u[iid] + du, -amp[None, :], amp[None, :]).astype(np.float32)
            tasks.append((f"cand_{iid}_r{j}", iid, cand_u))
    for p in surr.parameters():
        p.requires_grad_(True)
    return tasks


def distill_v3(
    net: P2MotorNetV3,
    pf_map: dict[str, dict[str, Any]],
    is_fem_map: dict[str, float],
    best_u: dict[str, np.ndarray],
    train_ids: list[str],
    device: torch.device,
    epochs: int = 85,
    lr: float = 1.5e-3,
) -> float:
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(123)
    act_t = torch.from_numpy(_ACTIVE_MASK).to(device).view(1, 1, MOTOR_DIM)
    den_m_t = torch.from_numpy(_AMP_DEN_M).to(device).view(1, 1, MOTOR_DIM)
    den_f_t = torch.from_numpy(_AMP_DEN_F).to(device).view(1, 1, MOTOR_DIM)
    last_loss = 0.0
    for _ in range(epochs):
        perm = train_ids.copy()
        rng.shuffle(perm)
        tot = 0.0
        nb = 0
        for s in range(0, len(perm), 24):
            chunk = perm[s : s + 24]
            max_t = max(pf_map[i]["n_frames"] for i in chunk)
            xb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            yb = np.zeros((len(chunk), max_t, MOTOR_DIM), dtype=np.float32)
            mb = np.zeros((len(chunk), max_t, 1), dtype=np.float32)
            fb = np.zeros((len(chunk), 1, 1), dtype=np.float32)
            for j, iid in enumerate(chunk):
                t = pf_map[iid]["n_frames"]
                isf = is_fem_map[iid]
                xb[j, :t] = pf_map[iid]["features"]
                yb[j, :t] = (best_u[iid] / body_amp_den(isf)[None, :]) * _ACTIVE_MASK[None, :]
                mb[j, :t, 0] = 1.0
                fb[j, 0, 0] = isf
            xt = torch.from_numpy(xb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)
            ft = torch.from_numpy(fb).to(device)
            den_t = den_f_t * ft + den_m_t * (1.0 - ft)
            pred_n = (net(xt, alpha=1.0) / den_t) * act_t
            denom = (mt.sum() * len(ACTIVE_V3_CHANNELS)).clamp_min(1.0)
            huber = F.smooth_l1_loss(pred_n * mt, yt * mt, beta=0.15, reduction="sum") / denom
            tv = (pred_n[:, 1:] - pred_n[:, :-1]).pow(2).mean()
            l2 = (pred_n * mt).pow(2).sum() / denom
            loss = huber + 0.10 * tv + 0.02 * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        last_loss = tot / max(1, nb)
    return last_loss


def hybrid_v3(
    base_net: P2MotorNetV3,
    surr: SurrogateNetV3,
    pf_map: dict[str, dict[str, Any]],
    pf_norm: dict[str, np.ndarray],
    is_fem_map: dict[str, float],
    best_u: dict[str, np.ndarray],
    train_ids: list[str],
    device: torch.device,
    epochs: int = 55,
    lr: float = 8e-4,
    tv_w: float = 0.10,
    l2_w: float = 0.04,
    huber_w: float = 0.45,
) -> P2MotorNetV3:
    cand = copy.deepcopy(base_net).to(device)
    cand.train()
    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)
    act_t = torch.from_numpy(_ACTIVE_MASK).to(device).view(1, 1, MOTOR_DIM)
    den_m_t = torch.from_numpy(_AMP_DEN_M).to(device).view(1, 1, MOTOR_DIM)
    den_f_t = torch.from_numpy(_AMP_DEN_F).to(device).view(1, 1, MOTOR_DIM)
    opt = torch.optim.AdamW(cand.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(321)
    for _ in range(epochs):
        perm = train_ids.copy()
        rng.shuffle(perm)
        for s in range(0, len(perm), 24):
            chunk = perm[s : s + 24]
            max_t = max(pf_map[i]["n_frames"] for i in chunk)
            xb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            xnb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            yb = np.zeros((len(chunk), max_t, MOTOR_DIM), dtype=np.float32)
            mb = np.zeros((len(chunk), max_t), dtype=np.float32)
            fb = np.zeros((len(chunk), 1, 1), dtype=np.float32)
            for j, iid in enumerate(chunk):
                t = pf_map[iid]["n_frames"]
                isf = is_fem_map[iid]
                xb[j, :t] = pf_map[iid]["features"]
                xnb[j, :t] = pf_norm[iid][:t]
                yb[j, :t] = (best_u[iid] / body_amp_den(isf)[None, :]) * _ACTIVE_MASK[None, :]
                mb[j, :t] = 1.0
                fb[j, 0, 0] = isf
            xt = torch.from_numpy(xb).to(device)
            xnt = torch.from_numpy(xnb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)
            ft = torch.from_numpy(fb).to(device)
            mt3 = mt.unsqueeze(-1)
            den_t = den_f_t * ft + den_m_t * (1.0 - ft)
            pred_n = (cand(xt, alpha=1.0) / den_t) * act_t
            surr_rew = surr(xnt, pred_n, mt, ft).mean()
            denom = (mt3.sum() * len(ACTIVE_V3_CHANNELS)).clamp_min(1.0)
            huber = F.smooth_l1_loss(pred_n * mt3, yt * mt3, beta=0.15, reduction="sum") / denom
            tv = (pred_n[:, 1:] - pred_n[:, :-1]).pow(2).mean()
            l2 = (pred_n * mt3).pow(2).sum() / denom
            loss = -surr_rew + huber_w * huber + tv_w * tv + l2_w * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
            opt.step()
        sched.step()
    for p in surr.parameters():
        p.requires_grad_(True)
    return cand


def _body_stats_from_scores(
    ids: list[str],
    sc: dict[str, dict[str, Any]],
    g4_map: dict[str, float],
    base_scores: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    e = sum(sc[i]["wer_errs"] for i in ids)
    w = sum(sc[i]["wer_words"] for i in ids)
    be = sum(base_scores[i]["wer_errs"] for i in ids)
    bw = sum(base_scores[i]["wer_words"] for i in ids)
    z5 = float(np.mean([sc[i]["z_v5"] for i in ids]))
    uv = float(np.mean([sc[i]["uv2"] for i in ids]))
    lt = float(np.mean([sc[i]["ltas_err"] for i in ids]))
    fl = float(np.mean([sc[i]["am_flutter"] for i in ids]))
    z4 = float(np.mean([g4_map[i] for i in ids]))
    return {
        "z5": round(z5, 4),
        "d_z5": round(z5 - float(np.mean([base_scores[i]["z_v5"] for i in ids])), 4),
        "z4": round(z4, 4),
        "uv2": round(uv, 4),
        "d_uv2": round(uv - float(np.mean([base_scores[i]["uv2"] for i in ids])), 4),
        "wer": round(e / max(1, w), 5),
        "wer_errs": e,
        "wer_words": w,
        "d_wer": round((e / max(1, w)) - (be / max(1, bw)), 5),
        "ltas": round(lt, 4),
        "d_ltas": round(lt - float(np.mean([base_scores[i]["ltas_err"] for i in ids])), 4),
        "flutter": round(fl, 5),
        "d_flutter": round(fl - float(np.mean([base_scores[i]["am_flutter"] for i in ids])), 5),
    }


def eval_dev48_v3(
    net: P2MotorNetV3,
    dev_items: list[dict[str, Any]],
    dev_pf: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    bin_path: Path,
    ltas_json: Path,
    disc_v5_path: Path,
    disc_v4_path: Path,
    alphas: list[float],
    device: torch.device,
    score_gpu: int,
    base_scores: dict[str, dict[str, Any]],
    base_g4_map: dict[str, float],
    tag: str,
) -> list[dict[str, Any]]:
    dev_by_id = {it["id"]: it for it in dev_items}
    all_ids = [it["id"] for it in dev_items]
    mi = [it["id"] for it in dev_items if it["body"] == "male"]
    fi = [it["id"] for it in dev_items if it["body"] == "female"]
    disc_v4 = GANDiscScorer(disc_v4_path, device=str(device))
    results = []
    for alpha in alphas:
        if abs(alpha) < 1e-8:
            sc = base_scores
            g4_map = base_g4_map
        else:
            tracks = predict_motor_tracks(net, dev_pf, device=device, alpha=alpha)
            with tempfile.TemporaryDirectory(prefix=f"p2v3dev_{tag}_", dir="/dev/shm") as td:
                wd = Path(td)
                tasks = [(it["id"], it["id"], tracks[it["id"]]) for it in dev_items]
                wav_map = parallel_render_jobs(bin_path, cfg, dev_by_id, tasks, wd, n_workers=2, jobs_per_worker=16)
                sc = parallel_score_4gpu(tasks, wav_map, dev_by_id, ltas_json, disc_v5_path, wd / "sc", [score_gpu], batch_size=24)
                attach_am_flutter(sc, wav_map, all_ids)
                g4_list = disc_v4.score_paths([wav_map[i] for i in all_ids], full_coverage=True)
                g4_map = {i: r["z_gan"] for i, r in zip(all_ids, g4_list)}

        all_s = _body_stats_from_scores(all_ids, sc, g4_map, base_scores)
        m_s = _body_stats_from_scores(mi, sc, g4_map, base_scores)
        f_s = _body_stats_from_scores(fi, sc, g4_map, base_scores)
        rec = {"tag": tag, "alpha": alpha, "all": all_s, "male": m_s, "female": f_s}
        results.append(rec)
        print(
            f"[DEV48 {tag} a={alpha:.2f}] "
            f"ALL z5={all_s['z5']:+.3f}({all_s['d_z5']:+.3f}) z4={all_s['z4']:+.3f} UV2={all_s['uv2']:.3f}({all_s['d_uv2']:+.3f}) WER={100*all_s['wer']:.2f}% flut={all_s['flutter']:.4f}({all_s['d_flutter']:+.4f}) | "
            f"M z5={m_s['z5']:+.3f} UV2={m_s['uv2']:.3f} WER={100*m_s['wer']:.2f}% flut={m_s['flutter']:.4f} | "
            f"F z5={f_s['z5']:+.3f} UV2={f_s['uv2']:.3f} WER={100*f_s['wer']:.2f}% flut={f_s['flutter']:.4f}",
            flush=True,
        )
    del disc_v4
    torch.cuda.empty_cache()
    return results


def body_obj_v3(st: dict[str, Any]) -> float:
    return (
        1.05 * st["d_z5"]
        + 1.35 * st["d_uv2"]
        - 0.35 * st["d_ltas"]
        - 14.0 * max(0.0, st["d_wer"])
        - 10.0 * max(0.0, st["d_flutter"])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--vctk-manifest", type=Path, default=Path("/workspace/ut-phys/vctk48/manifest.json"))
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--disc-v4-audit", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/p2_motor_v3"))
    ap.add_argument("--n-per-body", type=int, default=140)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--init-rollouts", type=int, default=8)
    ap.add_argument("--n-surr-cands", type=int, default=5)
    ap.add_argument("--n-rand-cands", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=4.5)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--render-workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    device = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    cfg = json.loads(args.config_json.read_text())
    train_items = build_train240(args.vctk_manifest, n_per_body=args.n_per_body, seed=args.seed)
    dev_items = json.loads(args.panel.read_text())["dev48"]
    tr_by_id = {it["id"]: it for it in train_items}
    dev_by_id = {it["id"]: it for it in dev_items}
    train_ids = [it["id"] for it in train_items]
    dev_ids = [it["id"] for it in dev_items]
    is_fem_map = {it["id"]: (1.0 if it["body"] == "female" else 0.0) for it in train_items}

    target_ltas = {
        "male": compute_vctk_target_ltas(args.vctk_manifest, "male"),
        "female": compute_vctk_target_ltas(args.vctk_manifest, "female"),
    }
    ltas_json = args.out_dir / "vctk_target_ltas.json"
    ltas_json.write_text(json.dumps(target_ltas, indent=2) + "\n")

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=16)
    try:
        tr_pf = extract_plan_features_daemon(daemon, train_items, cfg)
        dev_pf = extract_plan_features_daemon(daemon, dev_items, cfg)
    finally:
        daemon.close()

    all_feats = np.concatenate([tr_pf[i]["features"] for i in train_ids], axis=0)
    feat_mean = all_feats.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(all_feats.std(axis=0), 1e-4).astype(np.float32)
    pf_norm = {i: ((tr_pf[i]["features"] - feat_mean) / feat_std).astype(np.float32) for i in train_ids}
    print(
        f"[PLAN FEAT] train={len(train_ids)} dev={len(dev_items)} sigma={args.sigma} active_ch={[CHANNEL_NAMES[c] for c in ACTIVE_V3_CHANNELS]}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="p2v3base_", dir="/dev/shm") as td:
        wd = Path(td)
        tr_base_tasks = [(iid, iid, None) for iid in train_ids]
        tr_wavs = parallel_render_jobs(args.bin, cfg, tr_by_id, tr_base_tasks, wd / "tr", args.render_workers)
        tr_base = parallel_score_4gpu(tr_base_tasks, tr_wavs, tr_by_id, ltas_json, args.disc_v5, wd / "tr_sc", gpus)
        attach_am_flutter(tr_base, tr_wavs, train_ids)

        dev_base_tasks = [(it["id"], it["id"], None) for it in dev_items]
        dev_wavs = parallel_render_jobs(args.bin, cfg, dev_by_id, dev_base_tasks, wd / "dev", 2)
        dev_base = parallel_score_4gpu(dev_base_tasks, dev_wavs, dev_by_id, ltas_json, args.disc_v5, wd / "dev_sc", [gpus[-1]], batch_size=24)
        attach_am_flutter(dev_base, dev_wavs, dev_ids)
        disc_v4 = GANDiscScorer(args.disc_v4_audit, device=str(device))
        g4_list = disc_v4.score_paths([dev_wavs[i] for i in dev_ids], full_coverage=True)
        dev_base_g4_map = {i: r["z_gan"] for i, r in zip(dev_ids, g4_list)}
        dev_base_z4 = float(np.mean(list(dev_base_g4_map.values())))
        del disc_v4
        torch.cuda.empty_cache()

    base_errs = sum(dev_base[i]["wer_errs"] for i in dev_ids)
    base_words = sum(dev_base[i]["wer_words"] for i in dev_ids)
    print(
        f"[DEV48 BASE] z5={np.mean([dev_base[i]['z_v5'] for i in dev_ids]):+.4f} "
        f"z4_unseen={dev_base_z4:+.4f} UV2={np.mean([dev_base[i]['uv2'] for i in dev_ids]):.4f} "
        f"WER={100*base_errs/max(1,base_words):.2f}%({base_errs}/{base_words}) "
        f"flut={np.mean([dev_base[i]['am_flutter'] for i in dev_ids]):.4f} "
        f"ltas={np.mean([dev_base[i]['ltas_err'] for i in dev_ids]):.3f}",
        flush=True,
    )

    net = P2MotorNetV3(feat_dim=FEAT_DIM, motor_dim=MOTOR_DIM, ch=128, sigma=args.sigma).to(device)
    net.set_norm(feat_mean, feat_std)
    print(f"[MODEL] P2MotorNetV3 params={count_params(net):,} sigma={args.sigma}", flush=True)

    best_u = {iid: np.zeros((tr_pf[iid]["n_frames"], MOTOR_DIM), dtype=np.float32) for iid in train_ids}
    best_rew = {iid: 0.0 for iid in train_ids}
    replay: list[tuple[str, np.ndarray, float]] = [(iid, best_u[iid].copy(), 0.0) for iid in train_ids]

    best_dev_score = -1e9
    best_ckpt_info: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for rnd in range(1, args.rounds + 1):
        rt0 = time.monotonic()
        print(f"\n========== ROUND {rnd}/{args.rounds} ==========", flush=True)
        if rnd == 1:
            n_exp = args.init_rollouts
            centers = {iid: np.zeros_like(best_u[iid]) for iid in train_ids}
            exp_scale = 0.65
        else:
            n_exp = max(4, args.init_rollouts // 2)
            centers = predict_motor_tracks(net, tr_pf, device=device, alpha=1.0)
            exp_scale = 0.40 * (0.75 ** (rnd - 2))

        exp_tasks: list[tuple[str, str, np.ndarray | None]] = []
        exp_map: dict[str, tuple[str, np.ndarray]] = {}
        for iid in train_ids:
            t_len = tr_pf[iid]["n_frames"]
            isf = is_fem_map[iid]
            amp = body_amp(isf)
            for j in range(n_exp):
                du = sample_v3_motor(t_len, isf, rng, scale=exp_scale, sigma_range=(7.0, 20.0))
                u = np.clip(centers[iid] + du, -amp[None, :], amp[None, :]).astype(np.float32)
                key = f"r{rnd}_e_{iid}_{j}"
                exp_tasks.append((key, iid, u))
                exp_map[key] = (iid, u)

        with tempfile.TemporaryDirectory(prefix=f"p2v3r{rnd}_exp_", dir="/dev/shm") as td:
            wd = Path(td)
            wmap = parallel_render_jobs(args.bin, cfg, tr_by_id, exp_tasks, wd / "w", args.render_workers)
            sc = parallel_score_4gpu(exp_tasks, wmap, tr_by_id, ltas_json, args.disc_v5, wd / "s", gpus)
            attach_am_flutter(sc, wmap, list(exp_map.keys()))
        n_acc_exp = 0
        for key, (iid, u) in exp_map.items():
            r = sc[key]
            rew = reward_v3(r, tr_base[iid])
            replay.append((iid, u, rew))
            if teacher_accept(r, tr_base[iid], rew, best_rew[iid]):
                best_rew[iid] = rew
                best_u[iid] = u.copy()
                n_acc_exp += 1
        print(f"[R{rnd} EXP] replay={len(replay)} new_best={n_acc_exp} mean_best_rew={np.mean(list(best_rew.values())):+.4f}", flush=True)

        surr, rho, rho_m, rho_f = fit_surrogate_v3(replay, pf_norm, is_fem_map, device=device, epochs=40, seed=args.seed + rnd)
        print(f"[R{rnd} SURROGATE] rho={rho:+.3f} (M={rho_m:+.3f}, F={rho_f:+.3f}, replay={len(replay)})", flush=True)

        n_surr = args.n_surr_cands if rho > 0.25 else max(2, args.n_surr_cands // 2)
        n_rand = args.n_rand_cands + (args.n_surr_cands - n_surr)
        cand_raw = generate_cands_v3(
            surr, pf_norm, is_fem_map, best_u, train_ids, device, rng,
            n_surr=n_surr, n_rand=n_rand, trust_scale=max(0.25, 0.55 * (0.8 ** (rnd - 1))), sigma=args.sigma,
        )
        cand_map = {k: (iid, u) for k, iid, u in cand_raw}
        cand_tasks: list[tuple[str, str, np.ndarray | None]] = [(k, iid, u) for k, iid, u in cand_raw]
        with tempfile.TemporaryDirectory(prefix=f"p2v3r{rnd}_cand_", dir="/dev/shm") as td:
            wd = Path(td)
            wmap = parallel_render_jobs(args.bin, cfg, tr_by_id, cand_tasks, wd / "w", args.render_workers)
            sc = parallel_score_4gpu(cand_tasks, wmap, tr_by_id, ltas_json, args.disc_v5, wd / "s", gpus)
            attach_am_flutter(sc, wmap, list(cand_map.keys()))
        n_acc_cand = 0
        n_surr_win = 0
        for key, (iid, u) in cand_map.items():
            r = sc[key]
            rew = reward_v3(r, tr_base[iid])
            replay.append((iid, u, rew))
            if teacher_accept(r, tr_base[iid], rew, best_rew[iid]):
                best_rew[iid] = rew
                best_u[iid] = u.copy()
                n_acc_cand += 1
                if "_s" in key.split("_")[-1]:
                    n_surr_win += 1

        improved = sum(1 for v in best_rew.values() if v > 0.0)
        ch_stats = {}
        for lbl, sel in [("male", [i for i in train_ids if is_fem_map[i] < 0.5]), ("female", [i for i in train_ids if is_fem_map[i] > 0.5])]:
            cat = np.concatenate([best_u[i] for i in sel], axis=0)
            ch_stats[lbl] = {CHANNEL_NAMES[c]: round(float(cat[:, c].mean()), 4) for c in ACTIVE_V3_CHANNELS}
        print(
            f"[R{rnd} TEACHER] improved={improved}/{len(train_ids)} new_from_cand={n_acc_cand} (surr_wins={n_surr_win}) mean_rew={np.mean(list(best_rew.values())):+.4f}",
            flush=True,
        )
        print(f"  mean M: {ch_stats['male']}", flush=True)
        print(f"  mean F: {ch_stats['female']}", flush=True)

        dist_loss = distill_v3(net, tr_pf, is_fem_map, best_u, train_ids, device=device, epochs=90 if rnd == 1 else 70)
        print(f"[R{rnd} DISTILL] loss={dist_loss:.5f}", flush=True)

        candidates: list[tuple[str, P2MotorNetV3]] = [(f"r{rnd}_distill", net)]
        if rho > 0.25:
            candidates.append((f"r{rnd}_hyb_med", hybrid_v3(net, surr, tr_pf, pf_norm, is_fem_map, best_u, train_ids, device, tv_w=0.10, l2_w=0.04, huber_w=0.45)))

        all_dev_res = []
        round_best_sc = -1e9
        round_best_net = net
        for cname, cnet in candidates:
            cres = eval_dev48_v3(
                cnet, dev_items, dev_pf, cfg, args.bin, ltas_json, args.disc_v5, args.disc_v4_audit,
                [0.0, 0.5, 0.75, 1.0, 1.25], device, gpus[-1], dev_base, dev_base_g4_map, tag=cname,
            )
            all_dev_res.extend(cres)
            bm = max(cres, key=lambda r: body_obj_v3(r["male"]))
            bf = max(cres, key=lambda r: body_obj_v3(r["female"]))
            pair_sc = 0.5 * (body_obj_v3(bm["male"]) + body_obj_v3(bf["female"]))
            # Prefer non-zero net as exploration seed for next round
            nz_cres = [r for r in cres if r["alpha"] > 0.0]
            nz_bm = max(nz_cres, key=lambda r: body_obj_v3(r["male"]))
            nz_bf = max(nz_cres, key=lambda r: body_obj_v3(r["female"]))
            nz_sc = 0.5 * (body_obj_v3(nz_bm["male"]) + body_obj_v3(nz_bf["female"]))
            if nz_sc > round_best_sc:
                round_best_sc = nz_sc
                round_best_net = cnet
            if pair_sc > best_dev_score:
                best_dev_score = pair_sc
                best_ckpt_info = {
                    "round": rnd,
                    "policy": cname,
                    "alpha_m": bm["alpha"],
                    "alpha_f": bf["alpha"],
                    "male": bm["male"],
                    "female": bf["female"],
                    "pair_sc": round(pair_sc, 5),
                }
                torch.save({
                    "arch": "p2_v3_phys_lp",
                    "sigma": float(args.sigma),
                    "state_dict": {k: v.detach().cpu() for k, v in cnet.state_dict().items()},
                    "feat_dim": FEAT_DIM,
                    "motor_dim": MOTOR_DIM,
                    "ch": 128,
                    "best_alpha_m": bm["alpha"],
                    "best_alpha_f": bf["alpha"],
                    "policy": cname,
                    "round": rnd,
                    "active_channels": ACTIVE_V3_CHANNELS,
                    "channel_names": CHANNEL_NAMES,
                    "max_amp_m": MAX_AMP_V3_M.tolist(),
                    "max_amp_f": MAX_AMP_V3_F.tolist(),
                }, str(args.out_dir / "best_p2_motor_v3.pt"))

        net = round_best_net
        history.append({
            "round": rnd,
            "surrogate_rho": round(rho, 4),
            "rho_m": round(rho_m, 4),
            "rho_f": round(rho_f, 4),
            "improved_train": improved,
            "mean_best_rew": round(float(np.mean(list(best_rew.values()))), 5),
            "ch_means": ch_stats,
            "distill_loss": round(dist_loss, 5),
            "dev48": all_dev_res,
            "elapsed_s": round(time.monotonic() - rt0, 1),
        })
        (args.out_dir / "summary.json").write_text(json.dumps({
            "base_dev48": {
                "z_v5": round(float(np.mean([dev_base[i]["z_v5"] for i in dev_ids])), 4),
                "z_v4_unseen": round(dev_base_z4, 4),
                "uv2": round(float(np.mean([dev_base[i]["uv2"] for i in dev_ids])), 4),
                "wer": round(base_errs / max(1, base_words), 5),
                "am_flutter": round(float(np.mean([dev_base[i]["am_flutter"] for i in dev_ids])), 5),
                "ltas_err": round(float(np.mean([dev_base[i]["ltas_err"] for i in dev_ids])), 4),
            },
            "best": best_ckpt_info,
            "history": history,
            "total_elapsed_s": round(time.monotonic() - t0, 1),
        }, indent=2) + "\n")

    print(f"\nDONE P2MotorNetV3: best={best_ckpt_info} total={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
