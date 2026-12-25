#!/usr/bin/env python3
"""2-phase pure-physics optimizer: Differentiable ResMLP Ensemble Surrogate + Joint CMA-ES.

Strictly 100% pure physics (`disable_cavity: true`, zero neural vocoder, zero text leakage).
Optimizes ONLY on `dev16` for the target body (`male` or `female`); `held16` is NEVER touched.

Default `--objective perceptual` optimizes GPU-native `WavLM-Base-Plus L1-3/5-7 + MR-STFT +
80-bin Log-Mel + 13-band LTAS + Peak-to-Valley + WER guardrail` against offline `B_ref_chcv0008`
target WAVs (fixing raw UTMOSv2 reward hacking!).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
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
from perceptual_scorer import PerceptualScorer

# Strictly verified camelCase keys from crates/chimera/src/voice/profile.rs & SpokenV2Tuning.
# Tuple: (section, key, lo, hi, stock_male, stock_female)
PARAM_SPACE: list[tuple[str, str, float, float, float, float]] = [
    # SpokenPropagation (human_voice.rs SpokenV2Tuning)
    ("v2", "propHpHz", 0.0, 220.0, 0.0, 0.0),
    ("v2", "propMidHz", 500.0, 1800.0, 950.0, 950.0),
    ("v2", "propMidDb", -5.5, 3.0, -2.5, -2.5),
    ("v2", "propWet", 0.02, 0.35, 0.17, 0.13),
    ("v2", "obstruentProtect", 0.0, 1.0, 0.0, 0.0),
    ("v2", "highF0Smooth", 0.0, 1.0, 0.0, 0.0),
    # Tract geometry & side cavities (VoiceProfile) — includes tractCos1/2 & epilarynx to undo CHCV-era pre-emphasis!
    ("profile", "pharynxScale", 0.86, 1.16, 1.0, 0.95),
    ("profile", "oralScale", 0.90, 1.16, 1.0, 1.06),
    ("profile", "pharynxAreaScale", 0.62, 1.35, 0.76, 1.0),
    ("profile", "oralAreaTaper", -0.38, 0.35, -0.24, 0.0),
    ("profile", "tractCos1", -0.30, 0.30, 0.16, 0.0),
    ("profile", "tractCos2", -0.30, 0.30, 0.20, 0.0),
    ("profile", "epilarynx", 0.25, 0.95, 0.8397, 0.59),
    ("profile", "fossaScale", 0.75, 1.35, 1.0, 0.94),
    ("profile", "fossaAreaScale", 0.55, 1.80, 1.0, 1.45),
    ("profile", "fossaAsym", 0.78, 1.30, 1.0, 1.12),
    ("profile", "valleculaScale", 0.20, 2.00, 1.0, 1.0),
    ("profile", "sphenoidScale", 0.20, 2.00, 1.0, 1.0),
    ("profile", "nasalCoupling", 0.55, 1.45, 1.0, 1.0),
    # Wall, mucosa, thermal & radiation
    ("profile", "wallMassScale", 0.65, 1.40, 1.0, 1.0),
    ("profile", "pharynxWallR", 0.55, 1.85, 1.0, 1.0),
    ("profile", "oralWallR", 0.55, 1.85, 1.0, 1.0),
    ("profile", "mucosaHz", 480.0, 900.0, 650.0, 650.0),
    ("profile", "mucosaR", 0.25, 2.20, 0.62, 0.62),
    ("profile", "oralMucosa", 0.0, 1.0, 0.32, 0.32),
    ("profile", "thermalLossScale", 0.20, 2.30, 1.0, 1.0),
    ("profile", "thermalHz", 1400.0, 5200.0, 2800.0, 2800.0),
    ("profile", "lipBaffle", 0.35, 1.80, 0.50, 0.72),
    ("profile", "tracheaRad", 0.0, 0.35, 0.08, 0.08),
    ("profile", "chestTilt", -0.60, 0.80, -0.34, -0.56),
    ("profile", "chestFreqHz", 125.0, 320.0, 200.0, 200.0),
    ("profile", "directivityDb", -6.0, 3.8, 2.15, -0.60),
    # Glottis & micro-dynamics (exact ZipperConfig::conversational + set_spoken_english overrides)
    ("profile", "zipperWedgeMs", 0.12, 0.78, 0.265, 0.260),
    ("profile", "returnFilletMs", 0.03, 0.35, 0.095, 0.078),
    ("profile", "openSkew", 0.75, 1.75, 1.50, 1.34),
    ("profile", "oqDelta", -0.10, 0.12, 0.0, 0.0),
    ("profile", "posteriorGap", 0.0, 0.08, 0.0, 0.050),
    ("profile", "mucosalLag", -0.04, 0.05, 0.02, 0.01),
    ("profile", "glottalReturnAsym", -0.45, 0.30, -0.07513, -0.07513),
    ("profile", "subglottalCouple", -0.20, 0.85, 0.35, 0.55),
    ("profile", "openAspiration", 0.0, 0.60, 0.08, 0.16),
    ("profile", "openAspLow", 0.0, 0.80, 0.14, 0.28),
    ("profile", "sheenScale", 0.10, 1.80, 1.0, 0.45),
    # Turbulence & sibilants
    ("profile", "aspirationHz", 1100.0, 4200.0, 1700.0, 2500.0),
    ("profile", "teethNoiseScale", 0.35, 1.50, 1.0, 1.0),
    ("profile", "voicedNoiseScale", 0.35, 1.80, 1.0, 1.40),
    ("profile", "constrictionNoiseScale", 0.45, 1.65, 1.0, 1.0),
    ("profile", "sibilantBandScale", 0.75, 1.32, 1.0, 1.0),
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


def calc_obj(primary: float, wer: float, wer_cap: float, mode: str) -> float:
    if mode == "perceptual":
        # primary = -loss_perc (higher is better)
        return primary - 6.0 * max(0.0, wer - wer_cap) + 0.30 * max(0.0, wer_cap - wer)
    return primary - 10.0 * max(0.0, wer - wer_cap) + 0.35 * max(0.0, wer_cap - wer)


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
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def train_ensemble_and_propose(
    X_np: np.ndarray,
    prim_np: np.ndarray,
    wer_np: np.ndarray,
    wer_cap: float,
    mode: str,
    elite_u: np.ndarray,
    rng: np.random.Generator,
    device: str,
    n_members: int = 4,
    n_propose: int = 16,
    steps: int = 240,
) -> list[np.ndarray]:
    dev = torch.device(device)
    X = torch.tensor(X_np, dtype=torch.float32, device=dev)
    y_p = torch.tensor(prim_np, dtype=torch.float32, device=dev)
    y_w = torch.tensor(wer_np, dtype=torch.float32, device=dev)

    p_mean, p_std = y_p.mean(), y_p.std().clamp_min(1e-3)
    w_mean, w_std = y_w.mean(), y_w.std().clamp_min(1e-3)
    Y = torch.stack([(y_p - p_mean) / p_std, (y_w - w_mean) / w_std], dim=-1)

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

    pen_w = 6.0 if mode == "perceptual" else 10.0
    rew_w = 0.30 if mode == "perceptual" else 0.35

    starts = []
    for k in range(64):
        if k < 32:
            base = elite_u[k % len(elite_u)]
            starts.append(np.clip(base + rng.normal(0.0, 0.14, size=DIM), 0.0, 1.0))
        else:
            starts.append(rng.uniform(0.0, 1.0, size=DIM))
    z = torch.tensor(np.stack(starts), dtype=torch.float32, device=dev)
    z_raw = torch.logit(z.clamp(1e-3, 1.0 - 1e-3)).detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z_raw], lr=0.08)

    for _ in range(120):
        u_cur = torch.sigmoid(z_raw)
        preds = torch.stack([mdl(u_cur) for mdl in models], dim=0)
        pp = preds[:, :, 0] * p_std + p_mean
        pw = preds[:, :, 1] * w_std + w_mean
        mu_p, sd_p = pp.mean(dim=0), pp.std(dim=0)
        mu_w = pw.mean(dim=0)
        acq = mu_p - 0.35 * sd_p - pen_w * F.relu(mu_w - wer_cap) + rew_w * F.relu(wer_cap - mu_w)
        loss = -acq.mean()
        opt_z.zero_grad(set_to_none=True)
        loss.backward()
        opt_z.step()

    with torch.no_grad():
        u_final = torch.sigmoid(z_raw)
        preds = torch.stack([mdl(u_final) for mdl in models], dim=0)
        pp = (preds[:, :, 0] * p_std + p_mean).mean(dim=0)
        sp = (preds[:, :, 0] * p_std + p_mean).std(dim=0)
        pw = (preds[:, :, 1] * w_std + w_mean).mean(dim=0)
        scores = (pp - 0.25 * sp - pen_w * F.relu(pw - wer_cap) + rew_w * F.relu(wer_cap - pw)).cpu().numpy()
        u_cand = u_final.cpu().numpy()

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
    scorer: Any,
    mode: str,
    items: list[dict[str, Any]],
    vecs: list[np.ndarray],
    work_dir: Path,
    tag: str,
) -> list[dict[str, Any]]:
    t0 = time.monotonic()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    daemon.ensure_plans(items)

    jobs = []
    meta = []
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
    if mode == "perceptual":
        item_ids = [items[ii]["id"] for _, ii, _ in meta]
        raw_scores = scorer.score_items_paths(wav_paths, item_ids, ref_texts, with_whisper=True)
    else:
        raw_scores = scorer.score_batch_candidates(wav_paths, ref_texts, with_acoustics=False)
    t_s = time.monotonic() - t_s0

    results = []
    n_items = len(items)
    for ci, u in enumerate(vecs):
        slice_r = raw_scores[ci * n_items : (ci + 1) * n_items]
        errs = sum(r["whisper"]["errs"] for r in slice_r)
        words = sum(r["whisper"]["n_words"] for r in slice_r)
        wer = errs / max(1, words)
        rec: dict[str, Any] = {
            "tag": tag,
            "u": [round(float(x), 5) for x in u],
            "cfg": vec_to_cfg(u),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
        }
        if mode == "perceptual":
            lp = float(np.mean([r["loss_perc"] for r in slice_r]))
            rec["primary"] = round(-lp, 5)
            rec["loss_perc"] = round(lp, 5)
            rec["wavlm_lo"] = round(float(np.mean([r["wavlm_lo"] for r in slice_r])), 5)
            rec["wavlm_mid"] = round(float(np.mean([r["wavlm_mid"] for r in slice_r])), 5)
            rec["mr_stft"] = round(float(np.mean([r["mr_stft"] for r in slice_r])), 5)
            rec["mel_l1"] = round(float(np.mean([r["mel_l1"] for r in slice_r])), 5)
            rec["ltas_l1"] = round(float(np.mean([r["ltas_l1"] for r in slice_r])), 3)
            rec["p2v_pred"] = round(float(np.mean([r["p2v_pred"] for r in slice_r])), 2)
        else:
            uv2 = float(np.mean([r["utmosv2"] for r in slice_r]))
            rec["primary"] = round(uv2, 5)
            rec["utmosv2"] = round(uv2, 5)
        results.append(rec)

    dt = time.monotonic() - t0
    print(
        f"[{tag}] n={len(vecs)} render={t_r:.2f}s score={t_s:.2f}s total={dt:.2f}s ({len(vecs)/max(dt,1e-3):.2f} cand/s)",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", choices=["male", "female"], required=True)
    ap.add_argument("--objective", choices=["perceptual", "utmos"], default="perceptual")
    ap.add_argument("--init-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter1.json")
    ap.add_argument("--ref-dir", type=Path, default=REPO / "exp_phys/runs/B_ref_chcv0008/dev16")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--io-procs", type=int, default=8)
    ap.add_argument("--init-random", type=int, default=192)
    ap.add_argument("--al-rounds", type=int, default=10)
    ap.add_argument("--al-batch", type=int, default=16)
    ap.add_argument("--cma-gens", type=int, default=30)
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
    if args.objective == "perceptual":
        scorer: Any = PerceptualScorer(items=items, ref_dir=args.ref_dir, device=args.device, need_whisper=True)
    else:
        scorer = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="auto", batch_size=32, io_procs=args.io_procs)

    X_list: list[np.ndarray] = []
    prim_list: list[float] = []
    wer_list: list[float] = []
    obj_list: list[float] = []
    best_rec: dict[str, Any] | None = None
    wer_cap = 0.0
    t_start = time.monotonic()

    def fmt_rec(r: dict[str, Any]) -> str:
        if args.objective == "perceptual":
            return (
                f"loss={r['loss_perc']:.4f} (wL={r['wavlm_lo']:.4f} wM={r['wavlm_mid']:.4f} "
                f"stft={r['mr_stft']:.3f} mel={r['mel_l1']:.3f} ltas={r['ltas_l1']:.2f}dB p2v={r['p2v_pred']:.1f}dB) "
                f"WER={r['wer']*100:.2f}%"
            )
        return f"UV2={r['utmosv2']:.4f} WER={r['wer']*100:.2f}%"

    def record(recs: list[dict[str, Any]], phase: str) -> None:
        nonlocal best_rec
        with hist_path.open("a") as hf:
            for r in recs:
                o = calc_obj(r["primary"], r["wer"], wer_cap, args.objective)
                r["obj"] = round(o, 5)
                r["phase"] = phase
                X_list.append(np.array(r["u"], dtype=np.float64))
                prim_list.append(r["primary"])
                wer_list.append(r["wer"])
                obj_list.append(o)
                hf.write(json.dumps(r) + "\n")
                if best_rec is None or o > best_rec["obj"]:
                    best_rec = r
                    payload: dict[str, Any] = {
                        "body": args.body,
                        "objective": args.objective,
                        "phase": phase,
                        "tag": r["tag"],
                        "wer": r["wer"],
                        "wer_errs": r["wer_errs"],
                        "wer_words": r["wer_words"],
                        "wer_cap": round(wer_cap, 5),
                        "obj": r["obj"],
                        f"profile_{args.body}": r["cfg"]["profile"],
                        f"v2_{args.body}": r["cfg"]["v2"],
                    }
                    for k in ("loss_perc", "wavlm_lo", "wavlm_mid", "mr_stft", "mel_l1", "ltas_l1", "p2v_pred", "utmosv2"):
                        if k in r:
                            payload[k] = r[k]
                    atomic_json(best_path, payload)
        prog: dict[str, Any] = {
            "body": args.body,
            "objective": args.objective,
            "phase": phase,
            "evals": len(X_list),
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "wer_cap": round(wer_cap, 5),
            "best_obj": best_rec["obj"] if best_rec else None,
            "best_tag": best_rec["tag"] if best_rec else None,
            "best_wer": best_rec["wer"] if best_rec else None,
        }
        if best_rec:
            for k in ("loss_perc", "wavlm_lo", "wavlm_mid", "mr_stft", "mel_l1", "ltas_l1", "p2v_pred", "utmosv2"):
                if k in best_rec:
                    prog[f"best_{k}"] = best_rec[k]
        atomic_json(prog_path, prog)

    try:
        anchors = eval_population(daemon, scorer, args.objective, items, [u_stock, u_iter1], work_dir, "anchor")
        if args.objective == "utmos":
            expected_b0 = 3.056 if args.body == "male" else 2.352
            expected_i1 = 3.358 if args.body == "male" else 2.683
            assert abs(anchors[0]["utmosv2"] - expected_b0) < 0.025
            assert abs(anchors[1]["utmosv2"] - expected_i1) < 0.025
        wer_cap = min(anchors[0]["wer"], anchors[1]["wer"]) + 0.008
        print(
            f"[ANCHOR {args.body}] stock: {fmt_rec(anchors[0])} | iter1: {fmt_rec(anchors[1])} | wer_cap={wer_cap*100:.2f}%",
            flush=True,
        )
        record(anchors, "anchor")

        # Phase 1A: Warm-start exploration (mix of local around B0, local around Iter1, and global uniform)
        init_vecs: list[np.ndarray] = []
        n_b0 = args.init_random // 3
        n_i1 = args.init_random // 3
        for _ in range(n_b0):
            init_vecs.append(np.clip(u_stock + rng.normal(0.0, 0.22, size=DIM), 0.0, 1.0))
        for _ in range(n_i1):
            init_vecs.append(np.clip(u_iter1 + rng.normal(0.0, 0.22, size=DIM), 0.0, 1.0))
        for _ in range(args.init_random - n_b0 - n_i1):
            init_vecs.append(rng.uniform(0.0, 1.0, size=DIM))

        for off in range(0, len(init_vecs), 32):
            batch = init_vecs[off : off + 32]
            recs = eval_population(daemon, scorer, args.objective, items, batch, work_dir, f"init_{off}")
            record(recs, "surrogate_init")
            assert best_rec is not None
            print(f"  -> [INIT {args.body} {len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

        # Phase 1B: Differentiable ResMLP Ensemble Surrogate + Active Gradient Ascent
        for rnd in range(1, args.al_rounds + 1):
            X_np = np.stack(X_list, axis=0)
            p_np = np.array(prim_list, dtype=np.float64)
            w_np = np.array(wer_list, dtype=np.float64)
            o_np = np.array(obj_list, dtype=np.float64)
            elite_idx = np.argsort(-o_np)[: min(12, len(o_np))]
            elite_u = X_np[elite_idx]

            props = train_ensemble_and_propose(
                X_np, p_np, w_np, wer_cap, args.objective, elite_u, rng, args.device, n_members=4, n_propose=args.al_batch
            )
            recs = eval_population(daemon, scorer, args.objective, items, props, work_dir, f"surr_r{rnd}")
            record(recs, f"surrogate_r{rnd}")
            assert best_rec is not None
            print(f"  -> [SURR R{rnd}/{args.al_rounds} {args.body} evals={len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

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
            recs = eval_population(daemon, scorer, args.objective, items, sols, work_dir, f"cma_g{gen}")
            fits = [-calc_obj(r["primary"], r["wer"], wer_cap, args.objective) for r in recs]
            es.tell(sols, fits)
            record(recs, f"cma_g{gen}")
            assert best_rec is not None
            print(f"  -> [CMA G{gen}/{args.cma_gens} {args.body} evals={len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

        print(f"DONE {args.body}: {fmt_rec(best_rec)}", flush=True)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        scorer.close()
        daemon.close()


if __name__ == "__main__":
    main()
