#!/usr/bin/env python3
"""2-phase pure-physics optimizer: Differentiable ResMLP Ensemble Surrogate + Joint CMA-ES.

Strictly 100% pure physics (`disable_cavity: true`, zero neural vocoder, zero text leakage).
Optimizes ONLY on `dev16` for the target body (`male` or `female`); `held16` is NEVER touched.

Phase 1:
  - Warm-start with B0 (stock), RouteA_Iter1 winner, plus Sobol/LHS random physical perturbations.
  - Train a 4-member PyTorch ResMLP ensemble surrogate on GPU: u_norm -> (DET-UV2, WER).
  - Run batched Adam gradient ascent with ensemble-uncertainty penalty from 64 restarts.
  - Verify top-16 diverse proposals on REAL Rust FDTD + FastGPUScorer (UTMOSv2 + Whisper),
    append to training buffer, retrain ensemble for `--al-rounds` active-learning rounds.

Phase 2:
  - Seed `cma.CMAEvolutionStrategy` from the best verified Phase 1 physical vector.
  - Run `--cma-gens` generations (`popsize=16` real FDTD + GPU evaluations per generation).
  - Atomically checkpoint `best_config.json`, `progress.json`, and `history.jsonl` every batch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import cma
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import ChimeraDaemon, REPO
from fast_gpu_scorer import FastGPUScorer

# Strictly verified camelCase keys from crates/chimera/src/voice/profile.rs & SpokenV2Tuning.
# Tuple: (section, key, lo, hi, stock_male, stock_female)
PARAM_SPACE: list[tuple[str, str, float, float, float, float]] = [
    # SpokenPropagation (human_voice.rs SpokenV2Tuning)
    ("v2", "propHpHz", 0.0, 220.0, 0.0, 0.0),
    ("v2", "propMidHz", 500.0, 1800.0, 950.0, 950.0),
    ("v2", "propMidDb", -5.5, 2.8, -2.5, -2.5),
    ("v2", "propWet", 0.02, 0.35, 0.17, 0.17),
    ("v2", "obstruentProtect", 0.0, 1.0, 0.0, 0.0),
    ("v2", "highF0Smooth", 0.0, 1.0, 0.0, 0.0),
    # Tract geometry & side cavities (VoiceProfile)
    ("profile", "pharynxScale", 0.90, 1.12, 1.0, 1.0),
    ("profile", "oralScale", 0.92, 1.10, 1.0, 1.0),
    ("profile", "pharynxAreaScale", 0.72, 1.28, 1.0, 1.0),
    ("profile", "oralAreaTaper", -0.35, 0.30, 0.0, 0.0),
    ("profile", "fossaScale", 0.75, 1.35, 1.0, 1.0),
    ("profile", "fossaAreaScale", 0.55, 1.65, 1.0, 1.0),
    ("profile", "fossaAsym", 0.78, 1.28, 1.0, 1.0),
    ("profile", "valleculaScale", 0.20, 2.00, 1.0, 1.0),
    ("profile", "sphenoidScale", 0.20, 2.00, 1.0, 1.0),
    ("profile", "nasalCoupling", 0.55, 1.45, 1.0, 1.0),
    # Wall, mucosa, thermal & radiation
    ("profile", "wallMassScale", 0.65, 1.40, 1.0, 1.0),
    ("profile", "pharynxWallR", 0.55, 1.85, 1.0, 1.0),
    ("profile", "oralWallR", 0.55, 1.85, 1.0, 1.0),
    ("profile", "mucosaHz", 480.0, 900.0, 650.0, 650.0),
    ("profile", "mucosaR", 0.35, 2.20, 0.55, 0.55),
    ("profile", "oralMucosa", 0.0, 1.0, 0.25, 0.25),
    ("profile", "thermalLossScale", 0.20, 2.30, 1.0, 1.0),
    ("profile", "thermalHz", 1400.0, 5200.0, 2800.0, 2800.0),
    ("profile", "lipBaffle", 0.45, 1.80, 1.0, 1.0),
    ("profile", "tracheaRad", 0.0, 0.30, 0.08, 0.08),
    ("profile", "chestTilt", -0.45, 0.60, 0.0, 0.0),
    ("profile", "chestFreqHz", 125.0, 300.0, 200.0, 200.0),
    ("profile", "directivityDb", -4.5, 3.5, 0.0, 0.0),
    # Glottis & micro-dynamics
    ("profile", "zipperWedgeMs", 0.12, 0.78, 0.22, 0.22),
    ("profile", "returnFilletMs", 0.03, 0.35, 0.08, 0.08),
    ("profile", "openSkew", 0.75, 1.60, 1.0, 1.0),
    ("profile", "oqDelta", -0.10, 0.10, 0.0, 0.0),
    ("profile", "posteriorGap", 0.0, 0.05, 0.0, 0.0),
    ("profile", "mucosalLag", -0.04, 0.05, 0.0, 0.0),
    ("profile", "glottalReturnAsym", -0.45, 0.30, 0.0, 0.0),
    ("profile", "subglottalCouple", -0.25, 0.70, 0.0, 0.0),
    # Turbulence & sibilants
    ("profile", "aspirationHz", 1100.0, 4200.0, 1700.0, 2500.0),
    ("profile", "teethNoiseScale", 0.40, 1.50, 1.0, 1.0),
    ("profile", "voicedNoiseScale", 0.35, 1.65, 1.0, 1.0),
    ("profile", "constrictionNoiseScale", 0.45, 1.65, 1.0, 1.0),
    ("profile", "sibilantBandScale", 0.78, 1.28, 1.0, 1.0),
]

DIM = len(PARAM_SPACE)
LOS = np.array([p[2] for p in PARAM_SPACE], dtype=np.float64)
HIS = np.array([p[3] for p in PARAM_SPACE], dtype=np.float64)


def default_vec(body: str) -> np.ndarray:
    idx = 5 if body == "female" else 4
    vals = np.array([p[idx] for p in PARAM_SPACE], dtype=np.float64)
    return np.clip((vals - LOS) / (HIS - LOS), 0.0, 1.0)


def cfg_to_vec(cfg: dict[str, Any], body: str) -> np.ndarray:
    u = default_vec(body).copy()
    prof = cfg.get("profile") or {}
    v2 = cfg.get("v2") or {}
    for i, (sec, key, lo, hi, _, _) in enumerate(PARAM_SPACE):
        src = v2 if sec == "v2" else prof
        if key in src and src[key] is not None:
            u[i] = np.clip((float(src[key]) - lo) / (hi - lo), 0.0, 1.0)
    return u


def vec_to_cfg(u: np.ndarray) -> dict[str, dict[str, float]]:
    uc = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    out: dict[str, dict[str, float]] = {"profile": {}, "v2": {}}
    for i, (sec, key, lo, hi, _, _) in enumerate(PARAM_SPACE):
        out[sec][key] = round(float(lo + uc[i] * (hi - lo)), 5)
    return out


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        tmp = f.name
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def objective(uv2: float, wer: float, wer_cap: float) -> float:
    return uv2 - 10.0 * max(0.0, wer - wer_cap) + 0.35 * max(0.0, wer_cap - wer)


class ResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SurrogateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 192, n_blocks: int = 3):
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 2)  # (uv2, wer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def train_ensemble_and_propose(
    X_np: np.ndarray,
    uv2_np: np.ndarray,
    wer_np: np.ndarray,
    wer_cap: float,
    elite_u: np.ndarray,
    rng: np.random.Generator,
    device: str,
    n_members: int = 4,
    n_propose: int = 16,
    steps: int = 240,
) -> list[np.ndarray]:
    dev = torch.device(device)
    X = torch.tensor(X_np, dtype=torch.float32, device=dev)
    y_u = torch.tensor(uv2_np, dtype=torch.float32, device=dev)
    y_w = torch.tensor(wer_np, dtype=torch.float32, device=dev)

    u_mean, u_std = y_u.mean(), y_u.std().clamp_min(1e-3)
    w_mean, w_std = y_w.mean(), y_w.std().clamp_min(1e-3)
    Y = torch.stack([(y_u - u_mean) / u_std, (y_w - w_mean) / w_std], dim=-1)

    n = X.shape[0]
    models: list[SurrogateMLP] = []
    for m in range(n_members):
        torch.manual_seed(1000 + n * 7 + m * 31)
        model = SurrogateMLP(DIM).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        idx = torch.randint(0, n, (n,), device=dev) if n > 64 else torch.arange(n, device=dev)
        Xm, Ym = X[idx], Y[idx]
        model.train()
        for _ in range(steps):
            noise = 0.01 * torch.randn_like(Xm)
            pred = model((Xm + noise).clamp(0.0, 1.0))
            loss = F.huber_loss(pred, Ym, delta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        models.append(model)

    # Differentiable gradient ascent from 64 restarts (32 near elites + 32 global)
    n_starts = 64
    starts = []
    for k in range(n_starts):
        if k < 32:
            base = elite_u[k % len(elite_u)]
            starts.append(np.clip(base + rng.normal(0.0, 0.14, size=DIM), 0.0, 1.0))
        else:
            starts.append(rng.uniform(0.0, 1.0, size=DIM))
    z = torch.tensor(np.stack(starts), dtype=torch.float32, device=dev)
    # logit parameterization keeps u strictly inside (0, 1)
    z_raw = torch.logit(z.clamp(1e-3, 1.0 - 1e-3)).detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z_raw], lr=0.08)

    for _ in range(120):
        u_cur = torch.sigmoid(z_raw)
        preds = torch.stack([mdl(u_cur) for mdl in models], dim=0)  # (M, B, 2)
        pu = preds[:, :, 0] * u_std + u_mean
        pw = preds[:, :, 1] * w_std + w_mean
        mu_u, sd_u = pu.mean(dim=0), pu.std(dim=0)
        mu_w = pw.mean(dim=0)
        # Conservative acquisition: reward mean UV2, penalize uncertainty & predicted WER overshoot
        acq = mu_u - 0.35 * sd_u - 10.0 * F.relu(mu_w - wer_cap) + 0.35 * F.relu(wer_cap - mu_w)
        loss = -acq.mean()
        opt_z.zero_grad(set_to_none=True)
        loss.backward()
        opt_z.step()

    with torch.no_grad():
        u_final = torch.sigmoid(z_raw)
        preds = torch.stack([mdl(u_final) for mdl in models], dim=0)
        pu = (preds[:, :, 0] * u_std + u_mean).mean(dim=0)
        su = (preds[:, :, 0] * u_std + u_mean).std(dim=0)
        pw = (preds[:, :, 1] * w_std + w_mean).mean(dim=0)
        scores = (pu - 0.25 * su - 10.0 * F.relu(pw - wer_cap) + 0.35 * F.relu(wer_cap - pw)).cpu().numpy()
        u_cand = u_final.cpu().numpy()

    # Greedy diverse selection (min L2 distance in normalized space from already chosen & existing)
    order = np.argsort(-scores)
    chosen: list[np.ndarray] = []
    for idx in order:
        cand = u_cand[idx].astype(np.float64)
        if chosen and min(float(np.linalg.norm(cand - c)) for c in chosen) < 0.22:
            continue
        chosen.append(cand)
        if len(chosen) >= n_propose:
            break
    while len(chosen) < n_propose:
        base = elite_u[rng.integers(0, len(elite_u))]
        chosen.append(np.clip(base + rng.normal(0.0, 0.16, size=DIM), 0.0, 1.0))
    return chosen


def eval_population(
    daemon: ChimeraDaemon,
    scorer: FastGPUScorer,
    items: list[dict[str, Any]],
    body: str,
    vecs: list[np.ndarray],
    work_dir: Path,
    tag: str,
) -> list[dict[str, Any]]:
    """Render all (candidate x utterance) in one parallel Rust FDTD daemon batch, then score on GPU."""
    t0 = time.monotonic()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    daemon.ensure_plans(items)

    jobs = []
    meta = []  # (cand_idx, item_idx, stem)
    for ci, u in enumerate(vecs):
        cfg = vec_to_cfg(u)
        for ii, it in enumerate(items):
            stem = f"c{ci:03d}_{ii:02d}"
            jobs.append({
                "plan_id": it["id"],
                "stem": stem,
                "profile": cfg["profile"],
                "v2": cfg["v2"],
            })
            meta.append((ci, ii, stem))

    t_r0 = time.monotonic()
    daemon._call({
        "cmd": "render",
        "out_dir": str(work_dir),
        "disable_cavity": True,
        "no_cavity_spans": False,
        "jobs": jobs,
    })
    t_r = time.monotonic() - t_r0

    t_s0 = time.monotonic()
    wav_paths = [work_dir / f"{stem}.wav" for _, _, stem in meta]
    ref_texts = [items[ii]["text"] for _, ii, _ in meta]
    raw_scores = scorer.score_batch_candidates(wav_paths, ref_texts, with_acoustics=False)
    t_s = time.monotonic() - t_s0

    results = []
    n_items = len(items)
    for ci, u in enumerate(vecs):
        slice_r = raw_scores[ci * n_items : (ci + 1) * n_items]
        uv2 = float(np.mean([r["utmosv2"] for r in slice_r]))
        errs = sum(r["whisper"]["errs"] for r in slice_r)
        words = sum(r["whisper"]["n_words"] for r in slice_r)
        wer = errs / max(1, words)
        results.append({
            "tag": tag,
            "u": [round(float(x), 5) for x in u],
            "cfg": vec_to_cfg(u),
            "utmosv2": round(uv2, 5),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
        })
    dt = time.monotonic() - t0
    print(
        f"[{tag}] n={len(vecs)} render={t_r:.2f}s score={t_s:.2f}s total={dt:.2f}s ({len(vecs)/max(dt,1e-3):.2f} cand/s)",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", choices=["male", "female"], required=True)
    ap.add_argument("--init-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter1.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--init-random", type=int, default=160)
    ap.add_argument("--al-rounds", type=int, default=8)
    ap.add_argument("--al-batch", type=int, default=16)
    ap.add_argument("--cma-gens", type=int, default=25)
    ap.add_argument("--cma-pop", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / "_tmp_wavs"
    hist_path = args.out_dir / "history.jsonl"
    best_path = args.out_dir / "best_config.json"
    prog_path = args.out_dir / "progress.json"

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    items = [it for it in panel if it["body"] == args.body]
    assert len(items) == 8, f"Expected 8 dev16 items for {args.body}, got {len(items)}"

    rng = np.random.default_rng(args.seed + (100 if args.body == "female" else 0))

    init_full = json.loads(args.init_config.read_text())
    init_body_cfg = {
        "profile": init_full.get(f"profile_{args.body}", {}),
        "v2": init_full.get(f"v2_{args.body}", {}),
    }
    u_stock = default_vec(args.body)
    u_iter1 = cfg_to_vec(init_body_cfg, args.body)

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    scorer = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="auto", batch_size=16, io_threads=8)

    X_list: list[np.ndarray] = []
    uv2_list: list[float] = []
    wer_list: list[float] = []
    obj_list: list[float] = []
    best_rec: dict[str, Any] | None = None
    wer_cap = 0.0
    t_start = time.monotonic()

    def record(recs: list[dict[str, Any]], phase: str) -> None:
        nonlocal best_rec
        with hist_path.open("a") as hf:
            for r in recs:
                o = objective(r["utmosv2"], r["wer"], wer_cap)
                r["obj"] = round(o, 5)
                r["phase"] = phase
                X_list.append(np.array(r["u"], dtype=np.float64))
                uv2_list.append(r["utmosv2"])
                wer_list.append(r["wer"])
                obj_list.append(o)
                hf.write(json.dumps(r) + "\n")
                if best_rec is None or o > best_rec["obj"]:
                    best_rec = r
                    atomic_json(best_path, {
                        "body": args.body,
                        "phase": phase,
                        "tag": r["tag"],
                        "utmosv2": r["utmosv2"],
                        "wer": r["wer"],
                        "wer_errs": r["wer_errs"],
                        "wer_words": r["wer_words"],
                        "wer_cap": round(wer_cap, 5),
                        "obj": r["obj"],
                        f"profile_{args.body}": r["cfg"]["profile"],
                        f"v2_{args.body}": r["cfg"]["v2"],
                    })
        atomic_json(prog_path, {
            "body": args.body,
            "phase": phase,
            "evals": len(X_list),
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "wer_cap": round(wer_cap, 5),
            "best_uv2": best_rec["utmosv2"] if best_rec else None,
            "best_wer": best_rec["wer"] if best_rec else None,
            "best_obj": best_rec["obj"] if best_rec else None,
            "best_tag": best_rec["tag"] if best_rec else None,
        })

    try:
        # Step 0: Evaluate anchors (B0 stock & RouteA_Iter1)
        anchors = eval_population(daemon, scorer, items, args.body, [u_stock, u_iter1], work_dir, "anchor")
        wer_cap = min(anchors[0]["wer"], anchors[1]["wer"]) + 0.004
        print(
            f"[ANCHOR {args.body}] stock UV2={anchors[0]['utmosv2']:.4f} WER={anchors[0]['wer']*100:.2f}% | "
            f"iter1 UV2={anchors[1]['utmosv2']:.4f} WER={anchors[1]['wer']*100:.2f}% | wer_cap={wer_cap*100:.2f}%",
            flush=True,
        )
        record(anchors, "anchor")

        # Phase 1A: Warm-start exploration (mix of local around Iter1 + global uniform)
        init_vecs: list[np.ndarray] = []
        n_local = args.init_random // 2
        for _ in range(n_local):
            init_vecs.append(np.clip(u_iter1 + rng.normal(0.0, 0.22, size=DIM), 0.0, 1.0))
        for _ in range(args.init_random - n_local):
            init_vecs.append(rng.uniform(0.0, 1.0, size=DIM))

        for off in range(0, len(init_vecs), 32):
            batch = init_vecs[off : off + 32]
            recs = eval_population(daemon, scorer, items, args.body, batch, work_dir, f"init_{off}")
            record(recs, "surrogate_init")
            assert best_rec is not None
            print(
                f"  -> [INIT {args.body} {len(X_list)}] best UV2={best_rec['utmosv2']:.4f} "
                f"WER={best_rec['wer']*100:.2f}% obj={best_rec['obj']:.4f}",
                flush=True,
            )

        # Phase 1B: Differentiable ResMLP Ensemble Surrogate + Active Gradient Ascent
        for rnd in range(1, args.al_rounds + 1):
            X_np = np.stack(X_list, axis=0)
            uv2_np = np.array(uv2_list, dtype=np.float64)
            wer_np = np.array(wer_list, dtype=np.float64)
            obj_np = np.array(obj_list, dtype=np.float64)
            elite_idx = np.argsort(-obj_np)[: min(12, len(obj_np))]
            elite_u = X_np[elite_idx]

            props = train_ensemble_and_propose(
                X_np, uv2_np, wer_np, wer_cap, elite_u, rng, args.device, n_members=4, n_propose=args.al_batch
            )
            recs = eval_population(daemon, scorer, items, args.body, props, work_dir, f"surr_r{rnd}")
            record(recs, f"surrogate_r{rnd}")
            assert best_rec is not None
            mean_b = float(np.mean([r["utmosv2"] for r in recs]))
            print(
                f"  -> [SURR R{rnd}/{args.al_rounds} {args.body} evals={len(X_list)}] "
                f"batch_mean={mean_b:.4f} best UV2={best_rec['utmosv2']:.4f} "
                f"WER={best_rec['wer']*100:.2f}% obj={best_rec['obj']:.4f}",
                flush=True,
            )

        # Phase 2: Joint CMA-ES Polishing seeded from best Phase 1 vector
        assert best_rec is not None
        x0 = np.array(best_rec["u"], dtype=np.float64)
        es = cma.CMAEvolutionStrategy(
            x0,
            0.12,
            {
                "bounds": [0.0, 1.0],
                "popsize": args.cma_pop,
                "seed": args.seed + (200 if args.body == "female" else 0),
                "verbose": -9,
            },
        )
        for gen in range(1, args.cma_gens + 1):
            sols = [np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0) for s in es.ask()]
            recs = eval_population(daemon, scorer, items, args.body, sols, work_dir, f"cma_g{gen}")
            fits = [-objective(r["utmosv2"], r["wer"], wer_cap) for r in recs]
            es.tell(sols, fits)
            record(recs, f"cma_g{gen}")
            assert best_rec is not None
            mean_b = float(np.mean([r["utmosv2"] for r in recs]))
            print(
                f"  -> [CMA G{gen}/{args.cma_gens} {args.body} evals={len(X_list)}] "
                f"batch_mean={mean_b:.4f} best UV2={best_rec['utmosv2']:.4f} "
                f"WER={best_rec['wer']*100:.2f}% obj={best_rec['obj']:.4f}",
                flush=True,
            )

        print(f"DONE {args.body}: best={best_path} UV2={best_rec['utmosv2']:.4f} WER={best_rec['wer']*100:.2f}%", flush=True)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        scorer.close()
        daemon.close()


if __name__ == "__main__":
    main()
