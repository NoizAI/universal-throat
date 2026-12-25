#!/usr/bin/env python3
"""Train Phase 4 P2MotorNet (100% pre-phonation 100 Hz motor controller) on Vast 4x3090.

Real-FDTD-Verified Surrogate Teacher + DAgger Loop:
  1. Build strictly disjoint train240 (120M + 120F) from VCTK-48k train manifest
     (0 text/speaker overlap with panel.json, panel_v2.json dev48/held64, or VCTK val).
  2. Extract 100 Hz plan_features [T, 31] from chimera_v6_p3 daemon.
  3. Per round:
     - Render baseline (R1) + smooth random/policy-centered motor trajectories on REAL FDTD.
     - Score ALL rollouts across 4x3090 GPUs via score_p2_shard.py (disc_v5 + UV2 + WER + VCTK LTAS + SFM).
     - Fit offline differentiable sequence SurrogateNet(plan_feat, u) -> delta_metrics,
       checking held-out Spearman correlation on 10% rollout split.
     - Generate K candidate trajectories per utterance (surrogate-backprop + smooth elite perturbations),
       RENDER ALL CANDIDATES THROUGH REAL chimera_v6_p3 FDTD, and accept u*_i ONLY IF real-FDTD
       composite reward strictly beats current best u*_i AND wer_cand <= wer_base.
     - Distill P2MotorNet(plan_features) -> u* (Huber + temporal TV smoothness + L2 shrinkage).
     - Evaluate P2MotorNet on dev48 directly on REAL chimera_v6_p3 across alpha in {0.5, 0.75, 1.0, 1.25},
       logging BOTH training judges (disc_v5, UV2, WER, LTAS, SFM) AND FROZEN UNSEEN disc_v4.pt!
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import re
import subprocess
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
    CHANNEL_NAMES,
    FEAT_DIM,
    MAX_AMP,
    MOTOR_DIM,
    P2MotorNet,
    binomial_smooth_1d,
    count_params,
    extract_plan_features_daemon,
    predict_motor_tracks,
    render_with_motor_daemon,
    sample_smooth_motor,
    smooth_np,
)
from polish_v6_p3_degrain import compute_vctk_target_ltas


def norm_txt(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def build_train240(vctk_manifest: Path, n_per_body: int = 120, seed: int = 2026) -> list[dict[str, Any]]:
    rows = json.loads(vctk_manifest.read_text())
    forbidden_texts: set[str] = set()
    for ppath in (REPO / "exp_phys/panel.json", REPO / "exp_phys/panel_v2.json"):
        pd = json.loads(ppath.read_text())
        for sp_items in pd.values():
            if isinstance(sp_items, list):
                for it in sp_items:
                    if isinstance(it, dict) and "text" in it:
                        forbidden_texts.add(norm_txt(it["text"]))
    val_speakers = {r["speaker"] for r in rows if r.get("split") == "val"}
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for body in ("male", "female"):
        cands = [
            r for r in rows
            if r.get("split") == "train"
            and str(r.get("gender", "")).lower() == body
            and r.get("speaker") not in val_speakers
            and 1.2 <= float(r.get("dur_s", 0.0)) <= 5.5
            and norm_txt(r.get("text", "")) not in forbidden_texts
        ]
        # Deduplicate by normalized text
        uniq: dict[str, dict[str, Any]] = {}
        for r in cands:
            nt = norm_txt(r["text"])
            if nt and nt not in uniq:
                uniq[nt] = r
        pool = list(uniq.values())
        rng.shuffle(pool)
        assert len(pool) >= n_per_body, f"Not enough disjoint {body} texts: {len(pool)} < {n_per_body}"
        for i, r in enumerate(pool[:n_per_body]):
            out.append({
                "id": f"tr_{body[0]}{i:03d}_{r['id']}",
                "body": body,
                "speaker": r["speaker"],
                "text": r["text"],
                "dur_s": float(r["dur_s"]),
            })
    # Strict zero-overlap assertion
    tr_texts = {norm_txt(x["text"]) for x in out}
    tr_spks = {x["speaker"] for x in out}
    assert len(tr_texts & forbidden_texts) == 0, "Text overlap with panel.json / panel_v2.json!"
    assert len(tr_spks & val_speakers) == 0, "Speaker overlap with VCTK val!"
    print(f"[DATA] train{len(out)} built (0 text overlap with panel/panel_v2, 0 speaker overlap with VCTK val)", flush=True)
    return out


def composite_reward(rec: dict[str, Any], base_rec: dict[str, Any]) -> float:
    """Scalar real-FDTD reward relative to baseline (higher is better!)."""
    dz5 = rec["z_v5"] - base_rec["z_v5"]
    duv = rec["uv2"] - base_rec["uv2"]
    dlt = base_rec["ltas_err"] - rec["ltas_err"]
    # Mild reward for non-excessive SFM improvement? Keep gentle so we don't chase hiss
    wer_diff = rec["wer"] - base_rec["wer"]
    wer_pen = 6.0 * max(0.0, wer_diff)
    return 1.20 * dz5 + 0.65 * duv + 0.35 * dlt - wer_pen


def parallel_render_jobs(
    bin_path: Path,
    cfg: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
    render_tasks: list[tuple[str, str, np.ndarray | None]],  # (key, item_id, track)
    out_dir: Path,
    n_workers: int = 4,
    jobs_per_worker: int = 16,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = [render_tasks[i::n_workers] for i in range(n_workers)]

    def _run_shard(sh: list[tuple[str, str, np.ndarray | None]]) -> None:
        if not sh:
            return
        daemon = ChimeraDaemon(bin_path=bin_path, jobs=jobs_per_worker)
        try:
            # Batch by unique item list for caching
            uniq_items = list({tid: items_by_id[tid] for _, tid, _ in sh}.values())
            daemon.ensure_plans(uniq_items)
            jobs = []
            for key, tid, tr in sh:
                it = items_by_id[tid]
                is_f = it["body"] == "female"
                j: dict[str, Any] = {"plan_id": tid, "stem": key}
                prof = cfg.get("profile_female" if is_f else "profile_male")
                v2 = cfg.get("v2_female" if is_f else "v2_male")
                if prof:
                    j["profile"] = prof
                if v2:
                    j["v2"] = v2
                if tr is not None:
                    tr_c = np.clip(np.nan_to_num(tr, nan=0.0, posinf=0.0, neginf=0.0), -MAX_AMP / 0.6, MAX_AMP / 0.6)
                    j["motor_track_100hz"] = np.round(tr_c.astype(np.float64), 4).tolist()
                jobs.append(j)
            for s in range(0, len(jobs), 256):
                daemon._call({
                    "cmd": "render",
                    "out_dir": str(out_dir),
                    "disable_cavity": True,
                    "jobs": jobs[s : s + 256],
                })
        finally:
            daemon.close()

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_shard, sh) for sh in shards]
        for f in futs:
            f.result()
    print(f"[PARALLEL RENDER] {len(render_tasks)} clips across {n_workers} daemons in {time.monotonic()-t0:.1f}s", flush=True)
    return {k: out_dir / f"{k}.wav" for k, _, _ in render_tasks}


def parallel_score_4gpu(
    render_tasks: list[tuple[str, str, np.ndarray | None]],
    wav_map: dict[str, Path],
    items_by_id: dict[str, dict[str, Any]],
    ltas_json: Path,
    disc_v5_path: Path,
    work_dir: Path,
    gpus: list[int],
    batch_size: int = 32,
) -> dict[str, dict[str, Any]]:
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    n_g = len(gpus)
    shards = [render_tasks[i::n_g] for i in range(n_g)]
    procs = []
    out_files = []
    for gi, (gpu_id, sh) in enumerate(zip(gpus, shards)):
        if not sh:
            continue
        mf = work_dir / f"mf_g{gpu_id}.json"
        of = work_dir / f"sc_g{gpu_id}.jsonl"
        out_files.append(of)
        payload = [
            {
                "key": key,
                "wav": str(wav_map[key]),
                "text": items_by_id[tid]["text"],
                "body": items_by_id[tid]["body"],
            }
            for key, tid, _ in sh
        ]
        mf.write_text(json.dumps(payload))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "score_p2_shard.py"),
            "--manifest", str(mf),
            "--out-jsonl", str(of),
            "--ltas-json", str(ltas_json),
            "--disc-v5", str(disc_v5_path),
            "--device", "cuda:0",
            "--batch-size", str(batch_size),
        ]
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    for p in procs:
        out, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"score_p2_shard failed (rc={p.returncode}): {err}\n{out}")

    scores: dict[str, dict[str, Any]] = {}
    for of in out_files:
        for ln in of.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                scores[r["key"]] = r
    print(f"[PARALLEL SCORE] {len(scores)} clips across GPUs {gpus} in {time.monotonic()-t0:.1f}s", flush=True)
    return scores


class SurrogateNet(nn.Module):
    """Offline differentiable sequence surrogate (plan_feat, u) -> scalar delta_reward."""

    def __init__(self, feat_dim: int = FEAT_DIM, motor_dim: int = MOTOR_DIM, ch: int = 96) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim + motor_dim, ch)
        self.c1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=5, padding=4, dilation=2)
        self.n1 = nn.LayerNorm(ch)
        self.n2 = nn.LayerNorm(ch)
        self.head = nn.Sequential(
            nn.Linear(ch * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Also include a direct pooled linear skip on normalized u for global shifts
        self.u_skip = nn.Linear(motor_dim, 1)

    def forward(self, pf: torch.Tensor, u_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # pf: [B, T, F], u_norm: [B, T, 12], mask: [B, T] (1 valid, 0 pad)
        x = torch.cat([pf, u_norm], dim=-1)
        h = self.proj(x)
        h = h + F.gelu(self.c1(self.n1(h).transpose(1, 2)).transpose(1, 2))
        h = h + F.gelu(self.c2(self.n2(h).transpose(1, 2)).transpose(1, 2))
        m = mask.unsqueeze(-1)
        den = m.sum(dim=1).clamp_min(1.0)
        mean_h = (h * m).sum(dim=1) / den
        mean_u = (u_norm * m).sum(dim=1) / den
        masked_h = h.masked_fill(m < 0.5, -1e9)
        max_h = masked_h.max(dim=1).values
        pred = self.head(torch.cat([mean_h, max_h], dim=-1)).squeeze(-1) + self.u_skip(mean_u).squeeze(-1)
        return pred


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / den) if den > 1e-12 else 0.0


def fit_surrogate(
    replay: list[tuple[str, np.ndarray, float]],  # (item_id, u [T,12], reward_delta)
    pf_norm: dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 35,
    seed: int = 0,
) -> tuple[SurrogateNet, float]:
    rng = np.random.default_rng(seed)
    idxs = np.arange(len(replay))
    rng.shuffle(idxs)
    n_val = max(20, int(0.10 * len(replay)))
    val_idx = idxs[:n_val]
    tr_idx = idxs[n_val:]

    def _collate(sel: np.ndarray):
        max_t = max(replay[i][1].shape[0] for i in sel)
        bs = len(sel)
        pf_b = np.zeros((bs, max_t, FEAT_DIM), dtype=np.float32)
        u_b = np.zeros((bs, max_t, MOTOR_DIM), dtype=np.float32)
        m_b = np.zeros((bs, max_t), dtype=np.float32)
        y_b = np.zeros((bs,), dtype=np.float32)
        for j, idx in enumerate(sel):
            iid, u, y = replay[idx]
            t = u.shape[0]
            pf_b[j, :t] = pf_norm[iid][:t]
            u_b[j, :t] = u / MAX_AMP[None, :]
            m_b[j, :t] = 1.0
            y_b[j] = y
        return (
            torch.from_numpy(pf_b).to(device),
            torch.from_numpy(u_b).to(device),
            torch.from_numpy(m_b).to(device),
            torch.from_numpy(y_b).to(device),
        )

    net = SurrogateNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-3)
    bs = 64
    for _ in range(epochs):
        net.train()
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), bs):
            pf_t, u_t, m_t, y_t = _collate(tr_idx[s : s + bs])
            pred = net(pf_t, u_t, m_t)
            loss = F.smooth_l1_loss(pred, y_t, beta=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

    net.eval()
    preds, ys = [], []
    with torch.no_grad():
        for s in range(0, len(val_idx), 128):
            pf_t, u_t, m_t, y_t = _collate(val_idx[s : s + 128])
            preds.extend(net(pf_t, u_t, m_t).cpu().numpy().tolist())
            ys.extend(y_t.cpu().numpy().tolist())
    rho = spearman_corr(np.array(preds), np.array(ys))
    return net, rho


def generate_surrogate_candidates(
    surr: SurrogateNet,
    pf_norm: dict[str, np.ndarray],
    best_u: dict[str, np.ndarray],
    item_ids: list[str],
    device: torch.device,
    rng: np.random.Generator,
    n_surr: int = 5,
    n_rand: int = 5,
    trust_scale: float = 0.50,
) -> list[tuple[str, str, np.ndarray]]:
    """For each item generate K=n_surr+n_rand smooth candidate motor trajectories."""
    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)
    tasks: list[tuple[str, str, np.ndarray]] = []
    step_sizes = np.linspace(0.08, 0.35, n_surr)
    for iid in item_ids:
        pf = torch.from_numpy(pf_norm[iid]).unsqueeze(0).to(device)
        t_len = pf.shape[1]
        m = torch.ones((1, t_len), device=device)
        u0_np = (best_u[iid] / MAX_AMP[None, :]).astype(np.float32)
        u0 = np.arctanh(np.clip(u0_np, -0.95, 0.95))
        # Surrogate gradient ascent on raw pre-tanh smoothed trajectory
        z = torch.from_numpy(u0).unsqueeze(0).to(device).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=0.12)
        saved_surr = []
        for step in range(18):
            u_sm = torch.tanh(binomial_smooth_1d(z, passes=2))
            rew = surr(pf, u_sm, m).sum()
            reg = 0.08 * (u_sm[:, 1:] - u_sm[:, :-1]).pow(2).mean() + 0.04 * u_sm.pow(2).mean()
            loss = -(rew - reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step in (2, 5, 9, 13, 17):
                saved_surr.append((u_sm.detach().squeeze(0).cpu().numpy() * MAX_AMP[None, :]).astype(np.float32))
        for j, cand_u in enumerate(saved_surr[:n_surr]):
            tasks.append((f"cand_{iid}_s{j}", iid, cand_u))
        for j in range(n_rand):
            noise = sample_smooth_motor(t_len, rng, scale=float(step_sizes[j % len(step_sizes)]) * trust_scale * 2.5, sigma_range=(5.0, 14.0))
            cand_u = np.clip(best_u[iid] + noise, -MAX_AMP[None, :], MAX_AMP[None, :]).astype(np.float32)
            tasks.append((f"cand_{iid}_r{j}", iid, cand_u))
    for p in surr.parameters():
        p.requires_grad_(True)
    return tasks


def distill_policy(
    net: P2MotorNet,
    pf_map: dict[str, dict[str, Any]],
    best_u: dict[str, np.ndarray],
    train_ids: list[str],
    device: torch.device,
    epochs: int = 80,
    lr: float = 1.5e-3,
) -> float:
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(123)
    bs = 24
    last_loss = 0.0
    for _ in range(epochs):
        perm = train_ids.copy()
        rng.shuffle(perm)
        tot = 0.0
        nb = 0
        for s in range(0, len(perm), bs):
            chunk = perm[s : s + bs]
            max_t = max(pf_map[i]["n_frames"] for i in chunk)
            xb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            yb = np.zeros((len(chunk), max_t, MOTOR_DIM), dtype=np.float32)
            mb = np.zeros((len(chunk), max_t, 1), dtype=np.float32)
            for j, iid in enumerate(chunk):
                t = pf_map[iid]["n_frames"]
                xb[j, :t] = pf_map[iid]["features"]
                yb[j, :t] = best_u[iid] / MAX_AMP[None, :]
                mb[j, :t, 0] = 1.0
            xt = torch.from_numpy(xb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)
            pred_n = net(xt, alpha=1.0) / net.max_amp
            huber = F.smooth_l1_loss(pred_n * mt, yt * mt, beta=0.15, reduction="sum") / (mt.sum() * MOTOR_DIM).clamp_min(1.0)
            tv = (pred_n[:, 1:] - pred_n[:, :-1]).pow(2).mean()
            l2 = (pred_n * mt).pow(2).sum() / (mt.sum() * MOTOR_DIM).clamp_min(1.0)
            loss = huber + 0.08 * tv + 0.015 * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        last_loss = tot / max(1, nb)
    return last_loss


def train_policy_hybrid(
    base_net: P2MotorNet,
    surr: SurrogateNet,
    pf_map: dict[str, dict[str, Any]],
    pf_norm: dict[str, np.ndarray],
    best_u: dict[str, np.ndarray],
    train_ids: list[str],
    device: torch.device,
    epochs: int = 50,
    lr: float = 8e-4,
    tv_w: float = 0.10,
    l2_w: float = 0.03,
    huber_w: float = 0.12,
) -> P2MotorNet:
    """Copy base_net and fine-tune directly against offline differentiable surrogate + teacher anchor."""
    import copy

    cand = copy.deepcopy(base_net).to(device)
    cand.train()
    surr.eval()
    for p in surr.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(cand.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(321)
    bs = 24
    for _ in range(epochs):
        perm = train_ids.copy()
        rng.shuffle(perm)
        for s in range(0, len(perm), bs):
            chunk = perm[s : s + bs]
            max_t = max(pf_map[i]["n_frames"] for i in chunk)
            xb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            xnb = np.zeros((len(chunk), max_t, FEAT_DIM), dtype=np.float32)
            yb = np.zeros((len(chunk), max_t, MOTOR_DIM), dtype=np.float32)
            mb = np.zeros((len(chunk), max_t), dtype=np.float32)
            for j, iid in enumerate(chunk):
                t = pf_map[iid]["n_frames"]
                xb[j, :t] = pf_map[iid]["features"]
                xnb[j, :t] = pf_norm[iid][:t]
                yb[j, :t] = best_u[iid] / MAX_AMP[None, :]
                mb[j, :t] = 1.0
            xt = torch.from_numpy(xb).to(device)
            xnt = torch.from_numpy(xnb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)
            mt3 = mt.unsqueeze(-1)
            pred_n = cand(xt, alpha=1.0) / cand.max_amp
            surr_rew = surr(xnt, pred_n, mt).mean()
            huber = F.smooth_l1_loss(pred_n * mt3, yt * mt3, beta=0.15, reduction="sum") / (mt3.sum() * MOTOR_DIM).clamp_min(1.0)
            tv = (pred_n[:, 1:] - pred_n[:, :-1]).pow(2).mean()
            l2 = (pred_n * mt3).pow(2).sum() / (mt3.sum() * MOTOR_DIM).clamp_min(1.0)
            loss = -surr_rew + huber_w * huber + tv_w * tv + l2_w * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
            opt.step()
        sched.step()
    for p in surr.parameters():
        p.requires_grad_(True)
    return cand


def eval_dev48(
    net: P2MotorNet,
    dev_items: list[dict[str, Any]],
    dev_pf: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    bin_path: Path,
    ltas_json: Path,
    disc_v5_path: Path,
    disc_v4_path: Path,
    out_dir: Path,
    alphas: list[float],
    device: torch.device,
    score_gpu: int,
    base_scores: dict[str, dict[str, Any]],
    channel_mask: list[float] | None = None,
    tag: str = "dev48",
) -> list[dict[str, Any]]:
    dev_by_id = {it["id"]: it for it in dev_items}
    results = []
    disc_v4 = GANDiscScorer(disc_v4_path, device=str(device))
    for alpha in alphas:
        tracks = predict_motor_tracks(net, dev_pf, device=device, alpha=alpha, channel_mask=channel_mask)
        with tempfile.TemporaryDirectory(prefix=f"p2dev_{tag}_", dir="/dev/shm") as td:
            wd = Path(td)
            tasks = [(it["id"], it["id"], tracks[it["id"]]) for it in dev_items]
            wav_map = parallel_render_jobs(bin_path, cfg, dev_by_id, tasks, wd, n_workers=2, jobs_per_worker=16)
            sc = parallel_score_4gpu(tasks, wav_map, dev_by_id, ltas_json, disc_v5_path, wd / "sc", [score_gpu], batch_size=24)
            paths = [wav_map[it["id"]] for it in dev_items]
            g4 = disc_v4.score_paths(paths, full_coverage=True)
        errs = sum(sc[it["id"]]["wer_errs"] for it in dev_items)
        words = sum(sc[it["id"]]["wer_words"] for it in dev_items)
        z5 = float(np.mean([sc[it["id"]]["z_v5"] for it in dev_items]))
        uv2 = float(np.mean([sc[it["id"]]["uv2"] for it in dev_items]))
        lt = float(np.mean([sc[it["id"]]["ltas_err"] for it in dev_items]))
        sfm = float(np.mean([sc[it["id"]]["sfm"] for it in dev_items]))
        z4 = float(np.mean([r["z_gan"] for r in g4]))
        wer = errs / max(1, words)
        mi = [it["id"] for it in dev_items if it["body"] == "male"]
        fi = [it["id"] for it in dev_items if it["body"] == "female"]
        rec = {
            "tag": tag,
            "alpha": alpha,
            "z_v5": round(z5, 4),
            "z_v5_m": round(float(np.mean([sc[i]["z_v5"] for i in mi])), 4),
            "z_v5_f": round(float(np.mean([sc[i]["z_v5"] for i in fi])), 4),
            "z_v4_unseen": round(z4, 4),
            "uv2": round(uv2, 4),
            "uv2_m": round(float(np.mean([sc[i]["uv2"] for i in mi])), 4),
            "uv2_f": round(float(np.mean([sc[i]["uv2"] for i in fi])), 4),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
            "ltas_err": round(lt, 4),
            "sfm": round(sfm, 4),
            "d_z5": round(z5 - float(np.mean([base_scores[it["id"]]["z_v5"] for it in dev_items])), 4),
            "d_uv2": round(uv2 - float(np.mean([base_scores[it["id"]]["uv2"] for it in dev_items])), 4),
            "d_ltas": round(lt - float(np.mean([base_scores[it["id"]]["ltas_err"] for it in dev_items])), 4),
        }
        results.append(rec)
        print(
            f"[DEV48 {tag} a={alpha:.2f}] z5={z5:+.4f}({rec['d_z5']:+.4f}, M={rec['z_v5_m']:+.3f}, F={rec['z_v5_f']:+.3f}) "
            f"z4_unseen={z4:+.4f} UV2={uv2:.4f}({rec['d_uv2']:+.4f}) WER={wer*100:.2f}%({errs}/{words}) "
            f"ltas={lt:.3f}({rec['d_ltas']:+.3f}) sfm={sfm:.4f}",
            flush=True,
        )
    del disc_v4
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--vctk-manifest", type=Path, default=Path("/workspace/ut-phys/vctk48/manifest.json"))
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--disc-v4-audit", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/p2_motor"))
    ap.add_argument("--n-per-body", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--init-rollouts", type=int, default=8)
    ap.add_argument("--n-surr-cands", type=int, default=5)
    ap.add_argument("--n-rand-cands", type=int, default=5)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--render-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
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

    # Compute & cache real VCTK-48k gender target LTAS
    target_ltas = {
        "male": compute_vctk_target_ltas(args.vctk_manifest, "male"),
        "female": compute_vctk_target_ltas(args.vctk_manifest, "female"),
    }
    ltas_json = args.out_dir / "vctk_target_ltas.json"
    ltas_json.write_text(json.dumps(target_ltas, indent=2) + "\n")

    # 1) Pre-extract 100 Hz plan_features for train240 & dev48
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
    print(f"[PLAN FEAT] train={len(train_ids)} dev={len(dev_items)} total_tr_frames={len(all_feats)}", flush=True)

    # 2) Baseline renders & scores on train240 and dev48 (alpha=0)
    with tempfile.TemporaryDirectory(prefix="p2base_", dir="/dev/shm") as td:
        wd = Path(td)
        tr_base_tasks = [(iid, iid, None) for iid in train_ids]
        tr_wavs = parallel_render_jobs(args.bin, cfg, tr_by_id, tr_base_tasks, wd / "tr", args.render_workers)
        tr_base = parallel_score_4gpu(tr_base_tasks, tr_wavs, tr_by_id, ltas_json, args.disc_v5, wd / "tr_sc", gpus)

        dev_base_tasks = [(it["id"], it["id"], None) for it in dev_items]
        dev_wavs = parallel_render_jobs(args.bin, cfg, dev_by_id, dev_base_tasks, wd / "dev", 2)
        dev_base = parallel_score_4gpu(dev_base_tasks, dev_wavs, dev_by_id, ltas_json, args.disc_v5, wd / "dev_sc", [gpus[-1]], batch_size=24)
        disc_v4 = GANDiscScorer(args.disc_v4_audit, device=str(device))
        dev_base_z4 = float(np.mean([r["z_gan"] for r in disc_v4.score_paths([dev_wavs[it["id"]] for it in dev_items], full_coverage=True)]))
        del disc_v4
        torch.cuda.empty_cache()

    base_errs = sum(dev_base[it["id"]]["wer_errs"] for it in dev_items)
    base_words = sum(dev_base[it["id"]]["wer_words"] for it in dev_items)
    print(
        f"[DEV48 BASE] z5={np.mean([dev_base[it['id']]['z_v5'] for it in dev_items]):+.4f} "
        f"z4_unseen={dev_base_z4:+.4f} UV2={np.mean([dev_base[it['id']]['uv2'] for it in dev_items]):.4f} "
        f"WER={100*base_errs/max(1,base_words):.2f}%({base_errs}/{base_words}) "
        f"ltas={np.mean([dev_base[it['id']]['ltas_err'] for it in dev_items]):.3f}",
        flush=True,
    )

    net = P2MotorNet(feat_dim=FEAT_DIM, motor_dim=MOTOR_DIM, ch=128).to(device)
    net.set_norm(feat_mean, feat_std)
    print(f"[MODEL] P2MotorNet params={count_params(net):,}", flush=True)

    best_u: dict[str, np.ndarray] = {iid: np.zeros((tr_pf[iid]["n_frames"], MOTOR_DIM), dtype=np.float32) for iid in train_ids}
    best_rew: dict[str, float] = {iid: 0.0 for iid in train_ids}
    best_rec: dict[str, dict[str, Any]] = {iid: tr_base[iid] for iid in train_ids}
    replay: list[tuple[str, np.ndarray, float]] = [(iid, best_u[iid].copy(), 0.0) for iid in train_ids]

    best_dev_score = -1e9
    best_ckpt_info: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for rnd in range(1, args.rounds + 1):
        rt0 = time.monotonic()
        print(f"\n========== ROUND {rnd}/{args.rounds} ==========", flush=True)
        # Step A: Exploration rollouts (R1 around 0; R2+ around current policy rollout)
        if rnd == 1:
            n_exp = args.init_rollouts
            centers = {iid: np.zeros_like(best_u[iid]) for iid in train_ids}
            exp_scale = 0.65
        else:
            n_exp = max(4, args.init_rollouts // 2)
            pol_u = predict_motor_tracks(net, tr_pf, device=device, alpha=1.0)
            centers = pol_u
            exp_scale = 0.40 * (0.75 ** (rnd - 2))

        exp_tasks: list[tuple[str, str, np.ndarray | None]] = []
        exp_map: dict[str, tuple[str, np.ndarray]] = {}
        for iid in train_ids:
            t_len = tr_pf[iid]["n_frames"]
            for j in range(n_exp):
                du = sample_smooth_motor(t_len, rng, scale=exp_scale, sigma_range=(4.0, 12.0))
                u = np.clip(centers[iid] + du, -MAX_AMP[None, :], MAX_AMP[None, :]).astype(np.float32)
                key = f"r{rnd}_e_{iid}_{j}"
                exp_tasks.append((key, iid, u))
                exp_map[key] = (iid, u)

        with tempfile.TemporaryDirectory(prefix=f"p2r{rnd}_exp_", dir="/dev/shm") as td:
            wd = Path(td)
            wmap = parallel_render_jobs(args.bin, cfg, tr_by_id, exp_tasks, wd / "w", args.render_workers)
            sc = parallel_score_4gpu(exp_tasks, wmap, tr_by_id, ltas_json, args.disc_v5, wd / "s", gpus)
        n_acc_exp = 0
        for key, (iid, u) in exp_map.items():
            r = sc[key]
            rew = composite_reward(r, tr_base[iid])
            replay.append((iid, u, rew))
            if r["wer"] <= tr_base[iid]["wer"] + 1e-6 and rew > best_rew[iid] + 1e-4:
                best_rew[iid] = rew
                best_u[iid] = u.copy()
                best_rec[iid] = r
                n_acc_exp += 1
        print(f"[R{rnd} EXP] replay={len(replay)} new_best_from_exp={n_acc_exp}/{len(train_ids)} mean_best_rew={np.mean(list(best_rew.values())):+.4f}", flush=True)

        # Step B: Fit offline sequence surrogate & verify held-out Spearman rho
        surr, rho = fit_surrogate(replay, pf_norm, device=device, epochs=35, seed=args.seed + rnd)
        print(f"[R{rnd} SURROGATE] held-out Spearman rho={rho:+.3f} (n_replay={len(replay)})", flush=True)

        # Step C: Generate K candidates per utterance (surrogate backprop + smooth elite perturbations) & VERIFY ON REAL FDTD
        n_surr = args.n_surr_cands if rho > 0.25 else max(2, args.n_surr_cands // 2)
        n_rand = args.n_rand_cands + (args.n_surr_cands - n_surr)
        cand_raw = generate_surrogate_candidates(
            surr, pf_norm, best_u, train_ids, device, rng, n_surr=n_surr, n_rand=n_rand, trust_scale=max(0.25, 0.55 * (0.8 ** (rnd - 1)))
        )
        cand_map = {k: (iid, u) for k, iid, u in cand_raw}
        cand_tasks: list[tuple[str, str, np.ndarray | None]] = [(k, iid, u) for k, iid, u in cand_raw]
        with tempfile.TemporaryDirectory(prefix=f"p2r{rnd}_cand_", dir="/dev/shm") as td:
            wd = Path(td)
            wmap = parallel_render_jobs(args.bin, cfg, tr_by_id, cand_tasks, wd / "w", args.render_workers)
            sc = parallel_score_4gpu(cand_tasks, wmap, tr_by_id, ltas_json, args.disc_v5, wd / "s", gpus)
        n_acc_cand = 0
        n_surr_win = 0
        for key, (iid, u) in cand_map.items():
            r = sc[key]
            rew = composite_reward(r, tr_base[iid])
            replay.append((iid, u, rew))
            if r["wer"] <= tr_base[iid]["wer"] + 1e-6 and rew > best_rew[iid] + 1e-4:
                best_rew[iid] = rew
                best_u[iid] = u.copy()
                best_rec[iid] = r
                n_acc_cand += 1
                if "_s" in key.split("_")[-1]:
                    n_surr_win += 1
        improved = sum(1 for v in best_rew.values() if v > 0.0)
        mean_u_rms = np.sqrt(np.mean(np.concatenate([best_u[i] / MAX_AMP[None, :] for i in train_ids], axis=0) ** 2, axis=0))
        print(
            f"[R{rnd} TEACHER] improved={improved}/{len(train_ids)} new_from_cand={n_acc_cand} (surr_wins={n_surr_win}) "
            f"mean_best_rew={np.mean(list(best_rew.values())):+.4f} "
            f"top_ch={[(CHANNEL_NAMES[c], round(float(mean_u_rms[c]), 3)) for c in np.argsort(-mean_u_rms)[:5]]}",
            flush=True,
        )

        # Step D: Distill P2MotorNet(plan_features) -> u* (+ optional direct surrogate policy optimization)
        dist_loss = distill_policy(net, tr_pf, best_u, train_ids, device=device, epochs=90 if rnd == 1 else 70)
        print(f"[R{rnd} DISTILL] loss={dist_loss:.5f}", flush=True)

        # Step E: Evaluate distill-only AND hybrid surrogate-policy on REAL chimera_v6_p3 dev48
        # (parallel_score_4gpu uses gpus[-1] while disc_v4 audit stays on gpus[0] -> zero VRAM contention!)
        candidates: list[tuple[str, P2MotorNet]] = [(f"r{rnd}_distill", net)]
        if rho > 0.25:
            hyb_low = train_policy_hybrid(net, surr, tr_pf, pf_norm, best_u, train_ids, device=device, tv_w=0.08, l2_w=0.02, huber_w=0.12)
            hyb_med = train_policy_hybrid(net, surr, tr_pf, pf_norm, best_u, train_ids, device=device, tv_w=0.14, l2_w=0.05, huber_w=0.12)
            candidates.append((f"r{rnd}_hyb_low", hyb_low))
            candidates.append((f"r{rnd}_hyb_med", hyb_med))

        all_dev_res: list[dict[str, Any]] = []
        round_best_sc = -1e9
        round_best_net = net
        round_best_dr: dict[str, Any] | None = None
        for cname, cnet in candidates:
            cres = eval_dev48(
                cnet, dev_items, dev_pf, cfg, args.bin, ltas_json, args.disc_v5, args.disc_v4_audit,
                args.out_dir, [0.5, 0.75, 1.0, 1.25], device, gpus[-1], dev_base, tag=cname,
            )
            all_dev_res.extend(cres)
            for dr in cres:
                wer_over = max(0.0, dr["wer"] - (base_errs / max(1, base_words)))
                sc_dev = 1.2 * dr["d_z5"] + 0.65 * dr["d_uv2"] - 0.35 * dr["d_ltas"] - 8.0 * wer_over
                if sc_dev > round_best_sc:
                    round_best_sc = sc_dev
                    round_best_net = cnet
                    round_best_dr = dr
                if sc_dev > best_dev_score:
                    best_dev_score = sc_dev
                    best_ckpt_info = {"round": rnd, "policy": cname, "alpha": dr["alpha"], "dev48": dr, "sc_dev": round(sc_dev, 5)}
                    torch.save({
                        "state_dict": {k: v.detach().cpu() for k, v in cnet.state_dict().items()},
                        "feat_dim": FEAT_DIM,
                        "motor_dim": MOTOR_DIM,
                        "ch": 128,
                        "best_alpha": dr["alpha"],
                        "policy": cname,
                        "round": rnd,
                        "dev48": dr,
                        "channel_names": CHANNEL_NAMES,
                        "max_amp": MAX_AMP.tolist(),
                    }, str(args.out_dir / "best_p2_motor.pt"))

        net = round_best_net
        # Early attribution check on R1 if best dev48 shows weak gain
        if rnd == 1 and round_best_dr is not None:
            if round_best_dr["d_z5"] <= 0.0 and round_best_dr["d_uv2"] <= 0.0:
                print("[R1 DIAG] Running glottal (0-5) vs tract (6-11) channel ablation...", flush=True)
                eval_dev48(net, dev_items, dev_pf, cfg, args.bin, ltas_json, args.disc_v5, args.disc_v4_audit, args.out_dir, [round_best_dr["alpha"]], device, gpus[-1], dev_base, channel_mask=[1]*6 + [0]*6, tag="r1_glottal_only")
                eval_dev48(net, dev_items, dev_pf, cfg, args.bin, ltas_json, args.disc_v5, args.disc_v4_audit, args.out_dir, [round_best_dr["alpha"]], device, gpus[-1], dev_base, channel_mask=[0]*6 + [1]*6, tag="r1_tract_only")

        history.append({
            "round": rnd,
            "surrogate_rho": round(rho, 4),
            "improved_train": improved,
            "mean_best_rew": round(float(np.mean(list(best_rew.values()))), 5),
            "mean_u_rms": {CHANNEL_NAMES[c]: round(float(mean_u_rms[c]), 4) for c in range(MOTOR_DIM)},
            "distill_loss": round(dist_loss, 5),
            "dev48": all_dev_res,
            "elapsed_s": round(time.monotonic() - rt0, 1),
        })
        (args.out_dir / "summary.json").write_text(json.dumps({
            "base_dev48": {
                "z_v5": round(float(np.mean([dev_base[it["id"]]["z_v5"] for it in dev_items])), 4),
                "z_v4_unseen": round(dev_base_z4, 4),
                "uv2": round(float(np.mean([dev_base[it["id"]]["uv2"] for it in dev_items])), 4),
                "wer": round(base_errs / max(1, base_words), 5),
                "ltas_err": round(float(np.mean([dev_base[it["id"]]["ltas_err"] for it in dev_items])), 4),
            },
            "best": best_ckpt_info,
            "history": history,
            "total_elapsed_s": round(time.monotonic() - t0, 1),
        }, indent=2) + "\n")

    print(f"\nDONE P2MotorNet: best={best_ckpt_info} total={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
