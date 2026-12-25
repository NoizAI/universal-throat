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
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import cma
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import ChimeraDaemon, REPO
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer, SR as GAN_SR, V3_FIXES_DEFAULT, finetune_adversarial_disc, load_24k_file
from perceptual_scorer import PerceptualScorer

V5_FIXES_DEFAULT: dict[str, float] = {
    "srcDriftFix": 1.0,
    "epilarynxFix": 1.0,
    "articStable": 1.0,
    "closedPortFix": 1.0,
    "finalBurstFix": 1.0,
}

# Strictly verified camelCase keys from crates/chimera/src/voice/profile.rs & SpokenV2Tuning.
# Tuple: (section, key, lo, hi, stock_male, stock_female)
BASE_PARAM_SPACE: list[tuple[str, str, float, float, float, float]] = [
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
    ("profile", "directivityDb", -6.0, 6.0, 2.15, -0.60),
    # Glottis & micro-dynamics (exact ZipperConfig::conversational + set_spoken_english overrides)
    ("profile", "zipperWedgeMs", 0.12, 0.55, 0.265, 0.260),
    ("profile", "returnFilletMs", 0.03, 0.28, 0.095, 0.078),
    ("profile", "openSkew", 0.75, 1.75, 1.50, 1.34),
    ("profile", "oqDelta", -0.10, 0.12, 0.0, 0.0),
    ("profile", "posteriorGap", 0.0, 0.08, 0.0, 0.050),
    ("profile", "mucosalLag", -0.04, 0.05, 0.02, 0.01),
    ("profile", "glottalReturnAsym", -0.45, 0.30, -0.07513, -0.07513),
    ("profile", "subglottalCouple", -0.20, 0.85, 0.35, 0.55),
    ("profile", "openAspiration", 0.0, 0.60, 0.08, 0.16),
    ("profile", "openAspLow", 0.0, 0.80, 0.14, 0.28),
    ("profile", "sheenScale", 0.10, 1.80, 0.40, 0.18),
    # Turbulence & sibilants
    ("profile", "aspirationHz", 1100.0, 4200.0, 1700.0, 2500.0),
    ("profile", "teethNoiseScale", 0.35, 1.50, 1.0, 1.0),
    ("profile", "voicedNoiseScale", 0.35, 1.80, 1.0, 1.40),
    ("profile", "constrictionNoiseScale", 0.45, 1.65, 1.0, 1.0),
    ("profile", "sibilantBandScale", 0.75, 1.32, 1.0, 1.0),
]

V2_PARAM_SPACE: list[tuple[str, str, float, float, float, float]] = [
    ("v2", "propVelvet", 0.0, 1.0, 0.0, 0.0),
    ("v2", "wallRadHpHz", 0.0, 320.0, 0.0, 0.0),
    ("v2", "thermalLoScale", 0.0, 2.4, 0.0, 0.0),
    ("v2", "thermalLoHz", 300.0, 1400.0, 700.0, 700.0),
    ("v2", "ventricleArea", 0.0, 0.40, 0.0, 0.0),
    ("v2", "sublingualArea", 0.0, 0.45, 0.0, 0.0),
    ("v2", "buccalArea", 0.0, 0.45, 0.0, 0.0),
    ("v2", "alvBoostScale", 0.25, 1.35, 1.0, 1.0),
]

# V5 unlocked pure-physics space (gender-aware: female unlocks mod0B2/B3 & femaleContactWiden;
# male drops dead alvBoostScale; both unlock hfAirHz, sonorantShade, glottal & P1 fixed controls).
V5_COMMON_EXTRA: list[tuple[str, str, float, float, float, float]] = [
    ("v2", "hfAirHz", 10000.0, 24000.0, 13500.0, 13500.0),
    ("profile", "sonorantShadeScale", 0.0, 1.80, 1.0, 1.35),
    ("profile", "sheenBandScale", 0.45, 1.65, 1.0, 1.0),
    ("profile", "tension", 0.20, 0.80, 0.45217, 0.40766),
    ("profile", "brightness", 0.0, 0.75, 0.25648, 0.25561),
    ("profile", "skew2", 0.38, 0.92, 0.649, 0.660),
    ("profile", "foldOpenPhaseBias", -0.10, 0.14, 0.0, 0.0),
    ("profile", "oqDyn", 0.40, 2.20, 1.42, 1.42),
    ("profile", "tbXOffset", -0.35, 0.35, 0.0, 0.07),
    ("profile", "jawOffset", -0.15, 0.20, 0.0, -0.03),
    ("v2", "viscHiScale", 0.0, 2.0, 0.0, 0.0),
    ("v2", "viscHiHz", 1400.0, 4800.0, 2400.0, 2400.0),
    ("v2", "closureRebound", 0.0, 1.0, 0.0, 0.0),
    ("v2", "jetVortex", 0.0, 1.0, 0.0, 0.0),
]

V5_FEMALE_EXTRA: list[tuple[str, str, float, float, float, float]] = [
    ("v2", "mod0B2Scale", 0.0, 1.25, 1.0, 1.0),
    ("v2", "mod0B3Scale", 0.0, 1.25, 1.0, 1.0),
    ("v2", "femaleContactWiden", 0.0, 1.25, 1.0, 1.0),
]


class ParamSpace:
    def __init__(self, use_v2: bool = False, use_v5: bool = False, body: str = "male"):
        self.use_v2 = use_v2 or use_v5
        self.use_v5 = use_v5
        self.body = body
        items = list(BASE_PARAM_SPACE)
        if self.use_v2:
            v2_items = [p for p in V2_PARAM_SPACE if not (use_v5 and body == "male" and p[1] == "alvBoostScale")]
            items.extend(v2_items)
        if use_v5:
            items.extend(V5_COMMON_EXTRA)
            if body == "female":
                items.extend(V5_FEMALE_EXTRA)
        self.items = items
        self.dim = len(self.items)
        self.los = np.array([p[2] for p in self.items], dtype=np.float64)
        self.his = np.array([p[3] for p in self.items], dtype=np.float64)

    def default_vec(self, body: str) -> np.ndarray:
        idx = 5 if body == "female" else 4
        vals = np.array([p[idx] for p in self.items], dtype=np.float64)
        return np.clip((vals - self.los) / (self.his - self.los), 0.0, 1.0)

    def cfg_to_vec(self, cfg: dict[str, Any], body: str) -> np.ndarray:
        u = self.default_vec(body).copy()
        prof = cfg.get("profile") or {}
        v2 = cfg.get("v2") or {}
        for i, (sec, key, lo, hi, _, _) in enumerate(self.items):
            src = v2 if sec == "v2" else prof
            if key in src and src[key] is not None:
                u[i] = np.clip((float(src[key]) - lo) / (hi - lo), 0.0, 1.0)
        return u

    def vec_to_cfg(
        self,
        u: np.ndarray,
        extra_v2: dict[str, float] | None = None,
        base_profile: dict[str, Any] | None = None,
        base_v2: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, float]]:
        uc = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        prof_out: dict[str, float] = {k: float(v) for k, v in (base_profile or {}).items() if v is not None}
        v2_out: dict[str, float] = {k: float(v) for k, v in (base_v2 or {}).items() if v is not None}
        if extra_v2:
            v2_out.update(extra_v2)
        out: dict[str, dict[str, float]] = {"profile": prof_out, "v2": v2_out}
        for i, (sec, key, lo, hi, _, _) in enumerate(self.items):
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


def calc_obj(
    primary: float,
    wer: float,
    wer_cap: float,
    mode: str,
    mpd_logit: float | None = None,
    mpd_floor: float | None = None,
    utmosv2: float | None = None,
    utmos_floor: float | None = None,
    utmos_weight: float = 0.45,
) -> float:
    if mode in ("perceptual", "perceptual_gan"):
        val = primary - 6.0 * max(0.0, wer - wer_cap) + 0.30 * max(0.0, wer_cap - wer)
        if mode == "perceptual_gan" and mpd_logit is not None and mpd_floor is not None:
            val -= 3.0 * max(0.0, mpd_floor - mpd_logit)
        if utmosv2 is not None and utmos_floor is not None:
            val -= utmos_weight * max(0.0, utmos_floor - utmosv2)
        return val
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
    dim: int,
    n_members: int = 4,
    n_propose: int = 16,
    steps: int = 240,
    wer_valid: np.ndarray | None = None,
) -> list[np.ndarray]:
    dev = torch.device(device)
    X = torch.tensor(X_np, dtype=torch.float32, device=dev)
    y_p = torch.tensor(prim_np, dtype=torch.float32, device=dev)
    y_w = torch.tensor(wer_np, dtype=torch.float32, device=dev)
    wv_t = (
        torch.tensor(wer_valid, dtype=torch.float32, device=dev)
        if wer_valid is not None
        else torch.ones_like(y_w)
    )
    wv_bool = wv_t > 0.5

    p_mean, p_std = y_p.mean(), y_p.std().clamp_min(1e-3)
    if int(wv_bool.sum().item()) >= 2:
        w_mean, w_std = y_w[wv_bool].mean(), y_w[wv_bool].std().clamp_min(1e-3)
    else:
        w_mean, w_std = y_w.mean(), y_w.std().clamp_min(1e-3)
    Y = torch.stack([(y_p - p_mean) / p_std, (y_w - w_mean) / w_std], dim=-1)

    n = X.shape[0]
    models: list[SurrogateMLP] = []
    for m in range(n_members):
        torch.manual_seed(1000 + n * 7 + m * 31)
        model = SurrogateMLP(dim).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        idx = torch.randint(0, n, (n,), device=dev) if n > 64 else torch.arange(n, device=dev)
        Xm, Ym, Wm = X[idx], Y[idx], wv_t[idx]
        w_denom = Wm.sum().clamp_min(1.0)
        model.train()
        for _ in range(steps):
            noise = 0.01 * torch.randn_like(Xm)
            pred = model((Xm + noise).clamp(0.0, 1.0))
            loss_p = F.huber_loss(pred[:, 0], Ym[:, 0], delta=1.0)
            loss_w_el = F.huber_loss(pred[:, 1], Ym[:, 1], delta=1.0, reduction="none")
            loss_w = (loss_w_el * Wm).sum() / w_denom
            loss = 0.5 * (loss_p + loss_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        models.append(model)

    pen_w = 6.0 if mode in ("perceptual", "perceptual_gan") else 10.0
    rew_w = 0.30 if mode in ("perceptual", "perceptual_gan") else 0.35

    starts = []
    for k in range(64):
        if k < 32:
            base = elite_u[k % len(elite_u)]
            starts.append(np.clip(base + rng.normal(0.0, 0.14, size=dim), 0.0, 1.0))
        else:
            starts.append(rng.uniform(0.0, 1.0, size=dim))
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
        chosen.append(np.clip(base + rng.normal(0.0, 0.16, size=dim), 0.0, 1.0))
    return chosen


def _render_chunk(
    daemon: ChimeraDaemon,
    space: ParamSpace,
    items: list[dict[str, Any]],
    vecs: list[np.ndarray],
    offset: int,
    chunk_dir: Path,
    extra_v2: dict[str, float] | None,
    base_profile: dict[str, Any] | None = None,
    base_v2: dict[str, Any] | None = None,
) -> tuple[list[Path], list[tuple[int, int, str]], float]:
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    meta: list[tuple[int, int, str]] = []
    for li, u in enumerate(vecs):
        ci = offset + li
        cfg = space.vec_to_cfg(u, extra_v2=extra_v2, base_profile=base_profile, base_v2=base_v2)
        for ii, it in enumerate(items):
            stem = f"c{ci:03d}_{ii:02d}"
            jobs.append({"plan_id": it["id"], "stem": stem, "profile": cfg["profile"], "v2": cfg["v2"]})
            meta.append((ci, ii, stem))
    t0 = time.monotonic()
    daemon._call({"cmd": "render", "out_dir": str(chunk_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
    return [chunk_dir / f"{stem}.wav" for _, _, stem in meta], meta, time.monotonic() - t0


def _score_chunk(
    scorer: Any,
    gan_scorer: GANDiscScorer | None,
    uv2_scorer: FastGPUScorer | None,
    mode: str,
    items: list[dict[str, Any]],
    wav_paths: list[Path],
    meta: list[tuple[int, int, str]],
    *,
    gan_weight: float = 0.0,
    use_zscore: bool = False,
    whisper_screen_margin: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, float]] | None, list[float] | None, float]:
    t0 = time.monotonic()
    ref_texts = [items[ii]["text"] for _, ii, _ in meta]
    gan_scores = None
    uv2_scores = None
    raws_16: list[np.ndarray] | None = None
    do_screen = whisper_screen_margin is not None and mode in ("perceptual", "perceptual_gan") and getattr(scorer, "whisper", None) is not None
    need_r16 = (uv2_scorer is not None and getattr(uv2_scorer, "gpu_preprocess", False)) or do_screen
    if mode == "perceptual_gan":
        assert gan_scorer is not None
        item_ids = [items[ii]["id"] for _, ii, _ in meta]
        res = scorer.score_items_paths(
            wav_paths, item_ids, ref_texts, with_whisper=not do_screen, return_wavs_24k=True, return_raw_16k=need_r16
        )
        if need_r16:
            raw_scores, wavs_24, raws_16 = res
        else:
            raw_scores, wavs_24 = res
        gan_scores = gan_scorer.score_wavs_24k(wavs_24, batch_size=64)
    elif mode == "perceptual":
        item_ids = [items[ii]["id"] for _, ii, _ in meta]
        res = scorer.score_items_paths(
            wav_paths, item_ids, ref_texts, with_whisper=not do_screen, return_raw_16k=need_r16
        )
        if need_r16:
            raw_scores, raws_16 = res
        else:
            raw_scores = res
    else:
        raw_scores = scorer.score_batch_candidates(wav_paths, ref_texts, with_acoustics=False)

    if do_screen and raws_16 is not None:
        n_items = len(items)
        n_cands = len(meta) // max(1, n_items)
        cand_scores = []
        for ci in range(n_cands):
            sl = raw_scores[ci * n_items : (ci + 1) * n_items]
            lp = float(np.mean([r["loss_perc"] for r in sl]))
            gt = 0.0
            if mode == "perceptual_gan" and gan_scores is not None:
                gs = gan_scores[ci * n_items : (ci + 1) * n_items]
                gt = float(np.mean([g.get("z_gan", g["gan_avg"]) if use_zscore else g["gan_avg"] for g in gs]))
            cand_scores.append(-lp + gan_weight * gt)
        order = np.argsort(-np.asarray(cand_scores))
        best_s = max(cand_scores) if cand_scores else 0.0
        keep_cands = set(int(i) for i in order[: max(1, (n_cands + 1) // 2)])
        assert whisper_screen_margin is not None
        for ci, sc_v in enumerate(cand_scores):
            if sc_v >= best_s - whisper_screen_margin:
                keep_cands.add(ci)
        for idx, (ci_item, _ii, _stem) in enumerate(meta):
            loc_ci = idx // max(1, n_items)
            if loc_ci in keep_cands:
                raw_scores[idx]["whisper"] = scorer.score_whisper_audio(raws_16[idx], ref_texts[idx])
            else:
                raw_scores[idx]["whisper"] = {"errs": 1, "n_words": 1, "wer": 1.0, "skipped": True}

    if uv2_scorer is not None and mode in ("perceptual", "perceptual_gan"):
        if raws_16 is not None and getattr(uv2_scorer, "gpu_preprocess", False):
            uv2_scores = uv2_scorer.score_utmos_wavs_16k(raws_16)
        else:
            uv2_raw = uv2_scorer.score_batch_candidates(wav_paths, ref_texts, with_acoustics=False)
            uv2_scores = [float(r["utmosv2"]) for r in uv2_raw]
    return raw_scores, gan_scores, uv2_scores, time.monotonic() - t0


def eval_population(
    daemon: ChimeraDaemon,
    scorer: Any,
    gan_scorer: GANDiscScorer | None,
    gan_weight: float,
    space: ParamSpace,
    mode: str,
    items: list[dict[str, Any]],
    vecs: list[np.ndarray],
    work_dir: Path,
    tag: str,
    *,
    extra_v2: dict[str, float] | None = None,
    base_profile: dict[str, Any] | None = None,
    base_v2: dict[str, Any] | None = None,
    uv2_scorer: FastGPUScorer | None = None,
    use_zscore: bool = False,
    pipeline: bool = True,
    chunk_size: int = 4,
    whisper_screen_margin: float | None = None,
) -> list[dict[str, Any]]:
    """Double-buffered CPU-render + GPU-score evaluation (zero duplicate WAV reads)."""
    t0 = time.monotonic()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    daemon.ensure_plans(items)

    chunks = [(off, vecs[off : off + chunk_size]) for off in range(0, len(vecs), chunk_size)] if (pipeline and len(vecs) >= max(8, chunk_size * 2)) else [(0, vecs)]
    raw_all: list[dict[str, Any]] = []
    gan_all: list[dict[str, float]] = []
    uv2_all: list[float] = []
    t_r = 0.0
    t_s = 0.0

    sc_kw = {
        "gan_weight": gan_weight,
        "use_zscore": use_zscore,
        "whisper_screen_margin": whisper_screen_margin,
    }
    if len(chunks) == 1:
        off, cvecs = chunks[0]
        wpaths, meta, dt_r = _render_chunk(daemon, space, items, cvecs, off, work_dir / "_c0", extra_v2, base_profile, base_v2)
        t_r += dt_r
        rs, gs, us, dt_s = _score_chunk(scorer, gan_scorer, uv2_scorer, mode, items, wpaths, meta, **sc_kw)
        t_s += dt_s
        raw_all.extend(rs)
        if gs is not None:
            gan_all.extend(gs)
        if us is not None:
            uv2_all.extend(us)
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_render_chunk, daemon, space, items, chunks[0][1], chunks[0][0], work_dir / "_c0", extra_v2, base_profile, base_v2)
            for idx in range(len(chunks)):
                wpaths, meta, dt_r = fut.result()
                t_r += dt_r
                next_fut = None
                if idx + 1 < len(chunks):
                    noff, nvecs = chunks[idx + 1]
                    next_fut = pool.submit(_render_chunk, daemon, space, items, nvecs, noff, work_dir / f"_c{(idx + 1) % 2}", extra_v2, base_profile, base_v2)
                rs, gs, us, dt_s = _score_chunk(scorer, gan_scorer, uv2_scorer, mode, items, wpaths, meta, **sc_kw)
                t_s += dt_s
                raw_all.extend(rs)
                if gs is not None:
                    gan_all.extend(gs)
                if us is not None:
                    uv2_all.extend(us)
                fut = next_fut  # type: ignore[assignment]

    results = []
    n_items = len(items)
    for ci, u in enumerate(vecs):
        slice_r = raw_all[ci * n_items : (ci + 1) * n_items]
        errs = sum(r["whisper"]["errs"] for r in slice_r)
        words = sum(r["whisper"]["n_words"] for r in slice_r)
        wer = errs / max(1, words)
        rec: dict[str, Any] = {
            "tag": tag,
            "u": [round(float(x), 5) for x in u],
            "cfg": space.vec_to_cfg(u, extra_v2=extra_v2, base_profile=base_profile, base_v2=base_v2),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
            "whisper_skipped": any(bool(r["whisper"].get("skipped", False)) for r in slice_r),
        }
        if uv2_all:
            rec["utmosv2"] = round(float(np.mean(uv2_all[ci * n_items : (ci + 1) * n_items])), 4)
        if mode in ("perceptual", "perceptual_gan"):
            lp = float(np.mean([r["loss_perc"] for r in slice_r]))
            rec["loss_perc"] = round(lp, 5)
            rec["wavlm_lo"] = round(float(np.mean([r["wavlm_lo"] for r in slice_r])), 5)
            rec["wavlm_mid"] = round(float(np.mean([r["wavlm_mid"] for r in slice_r])), 5)
            rec["mr_stft"] = round(float(np.mean([r["mr_stft"] for r in slice_r])), 5)
            rec["mel_l1"] = round(float(np.mean([r["mel_l1"] for r in slice_r])), 5)
            rec["ltas_l1"] = round(float(np.mean([r["ltas_l1"] for r in slice_r])), 3)
            rec["p2v_pred"] = round(float(np.mean([r["p2v_pred"] for r in slice_r])), 2)
            if "hf48_l1_db" in slice_r[0]:
                rec["hf48_l1_db"] = round(float(np.mean([r["hf48_l1_db"] for r in slice_r])), 2)
            for opt_k in ("loss_abs", "abs_sfm", "abs_formant", "abs_cpp_hnr", "abs_tilt", "loss_codec48", "codec48_cos", "hf_mrd48", "loss_phone", "phone_vowel", "phone_fric", "phone_stop", "phone_nasal", "loss_ctc"):
                if opt_k in slice_r[0]:
                    rec[opt_k] = round(float(np.mean([r[opt_k] for r in slice_r])), 4)
            if mode == "perceptual_gan":
                slice_g = gan_all[ci * n_items : (ci + 1) * n_items]
                g_avg = float(np.mean([g["gan_avg"] for g in slice_g]))
                g_tot = float(np.mean([g["gan_logit"] for g in slice_g]))
                g_mpd = float(np.mean([g["mpd_logit"] for g in slice_g]))
                g_mrd = float(np.mean([g["mrd_logit"] for g in slice_g]))
                z_gan = float(np.mean([g.get("z_gan", g["gan_avg"]) for g in slice_g]))
                rec["gan_avg"] = round(g_avg, 4)
                rec["gan_logit"] = round(g_tot, 4)
                rec["mpd_logit"] = round(g_mpd, 4)
                rec["mrd_logit"] = round(g_mrd, 4)
                rec["z_gan"] = round(z_gan, 4)
                if "z_mpd" in slice_g[0] and "z_mrd" in slice_g[0]:
                    z_mpd_m = float(np.mean([g["z_mpd"] for g in slice_g]))
                    z_mrd_m = float(np.mean([g["z_mrd"] for g in slice_g]))
                    rec["z_mpd"] = round(z_mpd_m, 4)
                    rec["z_mrd"] = round(z_mrd_m, 4)
                    z_mpd_b = float(1.5 * np.tanh(z_mpd_m / 1.5))
                    z_mrd_b = float(1.5 * np.tanh(z_mrd_m / 1.5))
                    if "ssl_logit" in slice_g[0]:
                        z_ssl_m = float(np.mean([g["z_ssl"] for g in slice_g]))
                        z_ssl_b = float(2.5 * np.tanh(z_ssl_m / 2.5))
                        z_gan_b = (z_mpd_b + z_mrd_b + z_ssl_b) / 3.0
                    else:
                        z_gan_b = 0.5 * (z_mpd_b + z_mrd_b)
                    rec["z_gan_bounded"] = round(z_gan_b, 4)
                else:
                    z_gan_b = z_gan
                if "ssl_logit" in slice_g[0]:
                    rec["ssl_logit"] = round(float(np.mean([g["ssl_logit"] for g in slice_g])), 4)
                    rec["z_ssl"] = round(float(np.mean([g["z_ssl"] for g in slice_g])), 4)
                gan_term = z_gan_b if use_zscore else g_avg
                rec["primary"] = round(-lp + gan_weight * gan_term, 5)
            else:
                rec["primary"] = round(-lp, 5)
        else:
            uv2 = float(np.mean([r["utmosv2"] for r in slice_r]))
            rec["primary"] = round(uv2, 5)
            rec["utmosv2"] = round(uv2, 5)
        results.append(rec)

    dt = time.monotonic() - t0
    print(
        f"[{tag}] n={len(vecs)} render={t_r:.2f}s score={t_s:.2f}s wall={dt:.2f}s ({len(vecs)/max(dt,1e-3):.2f} cand/s)",
        flush=True,
    )
    return results


def render_adv_fakes(
    daemon: ChimeraDaemon,
    space: ParamSpace,
    items: list[dict[str, Any]],
    elite_vecs: list[np.ndarray],
    raw_dir: Path,
    adv_dir: Path,
    extra_v2: dict[str, float] | None = None,
    base_profile: dict[str, Any] | None = None,
    base_v2: dict[str, Any] | None = None,
) -> int:
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    if adv_dir.exists():
        shutil.rmtree(adv_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    adv_dir.mkdir(parents=True, exist_ok=True)
    daemon.ensure_plans(items)
    jobs = []
    for ci, u in enumerate(elite_vecs):
        cfg = space.vec_to_cfg(u, extra_v2=extra_v2, base_profile=base_profile, base_v2=base_v2)
        for ii, it in enumerate(items):
            stem = f"adv_{ci:02d}_{ii:02d}"
            jobs.append({"plan_id": it["id"], "stem": stem, "profile": cfg["profile"], "v2": cfg["v2"]})
    daemon._call({
        "cmd": "render",
        "out_dir": str(raw_dir),
        "disable_cavity": True,
        "no_cavity_spans": False,
        "jobs": jobs,
    })
    count = 0
    for j in jobs:
        wp = raw_dir / f"{j['stem']}.wav"
        if wp.exists():
            x24 = load_24k_file(wp)
            sf.write(str(adv_dir / f"{j['stem']}.wav"), x24, GAN_SR, subtype="PCM_16")
            count += 1
    shutil.rmtree(raw_dir, ignore_errors=True)
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", choices=["male", "female"], required=True)
    ap.add_argument("--objective", choices=["perceptual", "perceptual_gan", "utmos"], default="perceptual")
    ap.add_argument("--v2-space", action="store_true")
    ap.add_argument("--v5-space", action="store_true")
    ap.add_argument("--v3-fixes", action="store_true")
    ap.add_argument("--v5-fixes", action="store_true")
    ap.add_argument("--hf48-weight", type=float, default=0.0)
    ap.add_argument("--abs-weight", type=float, default=0.0)
    ap.add_argument("--codec48-weight", type=float, default=0.0)
    ap.add_argument("--phone-weight", type=float, default=0.0)
    ap.add_argument("--ctc-weight", type=float, default=0.0)
    ap.add_argument("--optimizer", choices=["surrogate_cma", "turbo_blocks"], default="surrogate_cma")
    ap.add_argument("--block-sweeps", type=int, default=2)
    ap.add_argument("--turbo-rounds", type=int, default=12)
    ap.add_argument("--chunk-size", type=int, default=4)
    ap.add_argument("--no-shm-workdir", action="store_true")
    ap.add_argument("--whisper-screen-margin", type=float, default=None)
    ap.add_argument("--wer-cap-max", type=float, default=None)
    ap.add_argument("--no-cavity-daemon", action="store_true")
    ap.add_argument("--gan-zscore", action="store_true")
    ap.add_argument("--no-mpd-floor", action="store_true")
    ap.add_argument("--uv2-io-procs", type=int, default=0)
    ap.add_argument("--uv2-cpu-preprocess", action="store_true")
    ap.add_argument("--no-pipeline", action="store_true")
    ap.add_argument("--utmos-floor", type=float, default=None)
    ap.add_argument("--utmos-weight", type=float, default=0.45)
    ap.add_argument("--adv-texts-manifest", type=Path, default=Path("/workspace/ut-phys/gan_data_v4/manifest_f0.json"))
    ap.add_argument("--init-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter1.json")
    ap.add_argument("--extra-anchor", type=Path, default=None)
    ap.add_argument("--gan-ckpt", type=Path, default=None)
    ap.add_argument("--gan-weight", type=float, default=0.18)
    ap.add_argument("--adv-refresh-cma", action="store_true")
    ap.add_argument("--gan-data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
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

    if args.objective == "perceptual_gan" and args.gan_ckpt is None:
        raise ValueError("--gan-ckpt is required when --objective perceptual_gan")

    space = ParamSpace(use_v2=args.v2_space, use_v5=args.v5_space, body=args.body)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shm_root = Path("/dev/shm")
    use_shm = (not args.no_shm_workdir) and shm_root.is_dir() and (shutil.disk_usage(shm_root).free >= 4 * 1024**3)
    if use_shm:
        work_dir = shm_root / f"ut_opt_{args.out_dir.name}_{os.getpid()}"
    else:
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
    u_stock = space.default_vec(args.body)
    u_iter1 = space.cfg_to_vec(init_body_cfg, args.body)
    anchor_vecs = [u_stock, u_iter1]
    anchor_names = ["stock", "iter1"]

    u_extra: np.ndarray | None = None
    u_extra_v2: np.ndarray | None = None
    u_v5_anchor: np.ndarray | None = None
    if args.extra_anchor is not None:
        ex_full = json.loads(args.extra_anchor.read_text())
        ex_cfg = {
            "profile": ex_full.get(f"profile_{args.body}", {}),
            "v2": ex_full.get(f"v2_{args.body}", {}),
        }
        u_extra = space.cfg_to_vec(ex_cfg, args.body)
        anchor_vecs.append(u_extra)
        anchor_names.append("extra")
        if args.v5_space:
            if args.body == "female":
                v5_cfg = {
                    "profile": {**dict(ex_cfg["profile"]), "directivityDb": 1.0, "sonorantShadeScale": 0.6, "epilarynx": 0.59},
                    "v2": {**dict(ex_cfg["v2"]), "mod0B2Scale": 0.0, "mod0B3Scale": 0.0, "hfAirHz": 22000.0, "femaleContactWiden": 0.0},
                }
                u_v5_anchor = space.cfg_to_vec(v5_cfg, args.body)
                anchor_vecs.append(u_v5_anchor)
                anchor_names.append("fem_lib")
            else:
                v5_cfg = {
                    "profile": dict(ex_cfg["profile"]),
                    "v2": {**dict(ex_cfg["v2"]), "hfAirHz": 20000.0, "viscHiScale": 0.8, "viscHiHz": 2400.0},
                }
                u_v5_anchor = space.cfg_to_vec(v5_cfg, args.body)
                anchor_vecs.append(u_v5_anchor)
                anchor_names.append("male_v5")
        elif args.v2_space:
            ex_v2_cfg = {
                "profile": dict(ex_cfg["profile"]),
                "v2": {**dict(ex_cfg["v2"]), "thermalLoScale": 1.2, "thermalLoHz": 700.0},
            }
            u_extra_v2 = space.cfg_to_vec(ex_v2_cfg, args.body)
            anchor_vecs.append(u_extra_v2)
            anchor_names.append("extra+therm12")

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs, no_cavity=args.no_cavity_daemon)
    extra_v2: dict[str, float] | None = None
    if args.v5_fixes:
        extra_v2 = dict(V5_FIXES_DEFAULT)
    elif args.v3_fixes:
        extra_v2 = dict(V3_FIXES_DEFAULT)
    gan_scorer: GANDiscScorer | None = None
    uv2_scorer: FastGPUScorer | None = None
    if args.objective in ("perceptual", "perceptual_gan"):
        plan_segments = daemon.get_cached_plan_info(items) if args.phone_weight > 0.0 else None
        scorer: Any = PerceptualScorer(
            items=items,
            ref_dir=args.ref_dir,
            device=args.device,
            need_whisper=True,
            hf48_weight=args.hf48_weight,
            abs_weight=args.abs_weight,
            codec48_weight=args.codec48_weight,
            phone_weight=args.phone_weight,
            ctc_weight=args.ctc_weight,
            plan_segments=plan_segments,
        )
        if args.utmos_floor is not None:
            uv2_scorer = FastGPUScorer(
                device=args.device,
                need_whisper=False,
                batch_size=32,
                io_procs=args.uv2_io_procs,
                gpu_preprocess=not args.uv2_cpu_preprocess,
            )
        if args.objective == "perceptual_gan":
            assert args.gan_ckpt is not None
            gan_scorer = GANDiscScorer(args.gan_ckpt, device=args.device, shared_wavlm=scorer.wavlm)
            print(
                f"[INIT] Space={space.dim}D opt={args.optimizer} (v5={args.v5_space} abs={args.abs_weight} c48={args.codec48_weight} "
                f"phone={args.phone_weight} ctc={args.ctc_weight} hf48={args.hf48_weight} zscore={args.gan_zscore} "
                f"uv2_floor={args.utmos_floor} gpu_uv2={not args.uv2_cpu_preprocess} shm={use_shm} chunk={args.chunk_size} "
                f"wscreen={args.whisper_screen_margin}), gan={args.gan_ckpt} (w={args.gan_weight}, {gan_scorer.arch})",
                flush=True,
            )
        else:
            print(
                f"[INIT] Space={space.dim}D opt={args.optimizer} (v5={args.v5_space} abs={args.abs_weight} c48={args.codec48_weight} "
                f"phone={args.phone_weight} ctc={args.ctc_weight} hf48={args.hf48_weight} uv2_floor={args.utmos_floor} "
                f"gpu_uv2={not args.uv2_cpu_preprocess} shm={use_shm} chunk={args.chunk_size})",
                flush=True,
            )
    else:
        scorer = FastGPUScorer(
            device=args.device,
            need_whisper=True,
            whisper_device="auto",
            batch_size=32,
            io_procs=args.io_procs,
            gpu_preprocess=not args.uv2_cpu_preprocess,
        )

    X_list: list[np.ndarray] = []
    prim_list: list[float] = []
    prim_eff_list: list[float] = []
    wer_list: list[float] = []
    wer_valid_list: list[bool] = []
    obj_list: list[float] = []
    best_rec: dict[str, Any] | None = None
    wer_cap = 0.0
    mpd_floor: float | None = None
    t_start = time.monotonic()
    cur_disc_tag = gan_scorer.arch if gan_scorer else "none"
    extra_keys = ("loss_perc", "wavlm_lo", "wavlm_mid", "mr_stft", "mel_l1", "ltas_l1", "p2v_pred", "hf48_l1_db", "loss_abs", "loss_codec48", "hf_mrd48", "loss_phone", "loss_ctc", "gan_avg", "gan_logit", "mpd_logit", "mrd_logit", "ssl_logit", "z_gan", "z_ssl", "utmosv2")

    def fmt_rec(r: dict[str, Any]) -> str:
        uv_s = f" UV2={r['utmosv2']:.3f}" if "utmosv2" in r else ""
        hf_s = f" hf48={r['hf48_l1_db']:.2f}dB" if "hf48_l1_db" in r else ""
        if args.objective == "perceptual_gan":
            ssl_s = f"/ssl={r['ssl_logit']:+.3f}" if "ssl_logit" in r else ""
            zg_s = f" z={r['z_gan']:+.3f}" if args.gan_zscore and "z_gan" in r else ""
            return (
                f"loss={r['loss_perc']:.4f} gan={r['gan_avg']:+.3f}{zg_s}(mpd={r['mpd_logit']:+.3f}/mrd={r['mrd_logit']:+.3f}{ssl_s}) "
                f"(wL={r['wavlm_lo']:.4f} wM={r['wavlm_mid']:.4f} stft={r['mr_stft']:.3f} mel={r['mel_l1']:.3f} "
                f"ltas={r['ltas_l1']:.2f}dB p2v={r['p2v_pred']:.1f}dB{hf_s}){uv_s} WER={r['wer']*100:.2f}%"
            )
        if args.objective == "perceptual":
            return (
                f"loss={r['loss_perc']:.4f} (wL={r['wavlm_lo']:.4f} wM={r['wavlm_mid']:.4f} "
                f"stft={r['mr_stft']:.3f} mel={r['mel_l1']:.3f} ltas={r['ltas_l1']:.2f}dB p2v={r['p2v_pred']:.1f}dB{hf_s}){uv_s} "
                f"WER={r['wer']*100:.2f}%"
            )
        return f"UV2={r['utmosv2']:.4f} WER={r['wer']*100:.2f}%"

    def record(recs: list[dict[str, Any]], phase: str) -> None:
        nonlocal best_rec
        with hist_path.open("a") as hf:
            for r in recs:
                o = calc_obj(
                    r["primary"],
                    r["wer"],
                    wer_cap,
                    args.objective,
                    r.get("mpd_logit"),
                    mpd_floor,
                    r.get("utmosv2"),
                    args.utmos_floor,
                    args.utmos_weight,
                )
                r["obj"] = round(o, 5)
                r["phase"] = phase
                r["disc_tag"] = cur_disc_tag
                X_list.append(np.array(r["u"], dtype=np.float64))
                prim_list.append(r["primary"])
                uv_pen = (
                    args.utmos_weight * max(0.0, args.utmos_floor - float(r["utmosv2"]))
                    if (args.utmos_floor is not None and "utmosv2" in r)
                    else 0.0
                )
                prim_eff_list.append(float(r["primary"]) - uv_pen)
                wer_list.append(r["wer"])
                wer_valid_list.append(not bool(r.get("whisper_skipped", False)))
                obj_list.append(o)
                hf.write(json.dumps(r) + "\n")
                if best_rec is None or o > best_rec["obj"]:
                    best_rec = r
                    payload: dict[str, Any] = {
                        "body": args.body,
                        "objective": args.objective,
                        "dim": space.dim,
                        "v2_space": args.v2_space,
                        "gan_weight": args.gan_weight if args.objective == "perceptual_gan" else 0.0,
                        "disc_tag": cur_disc_tag,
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
                    for k in extra_keys:
                        if k in r:
                            payload[k] = r[k]
                    atomic_json(best_path, payload)
        prog: dict[str, Any] = {
            "body": args.body,
            "objective": args.objective,
            "dim": space.dim,
            "disc_tag": cur_disc_tag,
            "phase": phase,
            "evals": len(X_list),
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "wer_cap": round(wer_cap, 5),
            "best_obj": best_rec["obj"] if best_rec else None,
            "best_tag": best_rec["tag"] if best_rec else None,
            "best_wer": best_rec["wer"] if best_rec else None,
        }
        if best_rec:
            for k in extra_keys:
                if k in best_rec:
                    prog[f"best_{k}"] = best_rec[k]
        atomic_json(prog_path, prog)

    base_profile = {} if args.v5_space else dict(init_body_cfg["profile"])
    base_v2 = {} if args.v5_space else dict(init_body_cfg["v2"])
    try:
        ev_kw = {
            "extra_v2": extra_v2,
            "base_profile": base_profile,
            "base_v2": base_v2,
            "uv2_scorer": uv2_scorer,
            "use_zscore": args.gan_zscore,
            "pipeline": not args.no_pipeline,
            "chunk_size": args.chunk_size,
        }
        ev_kw_init = {**ev_kw, "whisper_screen_margin": args.whisper_screen_margin}
        anchors = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, anchor_vecs, work_dir, "anchor", **ev_kw)
        if args.objective == "utmos":
            expected_b0 = 3.056 if args.body == "male" else 2.352
            expected_i1 = 3.358 if args.body == "male" else 2.683
            assert abs(anchors[0]["utmosv2"] - expected_b0) < 0.025
            assert abs(anchors[1]["utmosv2"] - expected_i1) < 0.025
        # Always compute wer_cap & mpd_floor strictly from baseline anchors!
        wer_cap = min(anchors[0]["wer"], anchors[1]["wer"]) + 0.008
        if args.wer_cap_max is not None:
            wer_cap = min(wer_cap, args.wer_cap_max)
        if args.objective == "perceptual_gan" and args.gan_zscore and not args.no_mpd_floor:
            mpd_floor = float(anchors[0]["mpd_logit"]) - 0.025
        anchor_msg = " | ".join(f"{nm}: {fmt_rec(an)}" for nm, an in zip(anchor_names, anchors))
        mf_s = f" | mpd_floor={mpd_floor:+.3f}" if mpd_floor is not None else ""
        print(f"[ANCHOR {args.body}] {anchor_msg} | wer_cap={wer_cap*100:.2f}%{mf_s}", flush=True)
        record(anchors, "anchor")

        # Phase 1A: Warm-start exploration
        init_vecs: list[np.ndarray] = []
        if u_extra is not None:
            n_q = args.init_random // 4
            n_rem = args.init_random - 3 * n_q
            if u_v5_anchor is not None:
                # 25% tight around extra_anchor, 25% medium around extra_anchor, 25% v5_anchor, 25% wider stock/uniform
                for _ in range(n_q):
                    init_vecs.append(np.clip(u_extra + rng.normal(0.0, 0.08, size=space.dim), 0.0, 1.0))
                for _ in range(n_q):
                    init_vecs.append(np.clip(u_extra + rng.normal(0.0, 0.16, size=space.dim), 0.0, 1.0))
                for _ in range(n_q):
                    init_vecs.append(np.clip(u_v5_anchor + rng.normal(0.0, 0.15, size=space.dim), 0.0, 1.0))
                n_s = n_rem // 2
                for _ in range(n_s):
                    init_vecs.append(np.clip(u_stock + rng.normal(0.0, 0.22, size=space.dim), 0.0, 1.0))
                for _ in range(n_rem - n_s):
                    init_vecs.append(rng.uniform(0.0, 1.0, size=space.dim))
            else:
                base_v2_u = u_extra_v2 if u_extra_v2 is not None else u_iter1
                for _ in range(n_q):
                    init_vecs.append(np.clip(u_extra + rng.normal(0.0, 0.16, size=space.dim), 0.0, 1.0))
                for _ in range(n_q):
                    sig = np.full(space.dim, 0.18, dtype=np.float64)
                    if args.v2_space:
                        sig[-len(V2_PARAM_SPACE) :] = 0.35
                    init_vecs.append(np.clip(base_v2_u + rng.normal(0.0, sig, size=space.dim), 0.0, 1.0))
                for _ in range(n_q):
                    init_vecs.append(np.clip(u_stock + rng.normal(0.0, 0.22, size=space.dim), 0.0, 1.0))
                for _ in range(n_rem):
                    init_vecs.append(rng.uniform(0.0, 1.0, size=space.dim))
        else:
            n_b0 = args.init_random // 3
            n_i1 = args.init_random // 3
            for _ in range(n_b0):
                init_vecs.append(np.clip(u_stock + rng.normal(0.0, 0.22, size=space.dim), 0.0, 1.0))
            for _ in range(n_i1):
                init_vecs.append(np.clip(u_iter1 + rng.normal(0.0, 0.22, size=space.dim), 0.0, 1.0))
            for _ in range(args.init_random - n_b0 - n_i1):
                init_vecs.append(rng.uniform(0.0, 1.0, size=space.dim))

        for off in range(0, len(init_vecs), 32):
            batch = init_vecs[off : off + 32]
            recs = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, batch, work_dir, f"init_{off}", **ev_kw_init)
            record(recs, "surrogate_init")
            assert best_rec is not None
            print(f"  -> [INIT {args.body} {len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

        turbo_coord = None
        if args.optimizer == "turbo_blocks":
            from opt_turbo_blocks import TuRBOBlockCoordinator

            turbo_coord = TuRBOBlockCoordinator(space, device=args.device, batch_size=args.al_batch, n_trs=3, seed=args.seed)
            for sw in range(1, args.block_sweeps + 1):
                for bi in range(len(turbo_coord.blocks)):
                    X_np = np.stack(X_list, axis=0)
                    p_np = np.array(prim_eff_list, dtype=np.float64)
                    w_np = np.array(wer_list, dtype=np.float64)
                    wv_np = np.array(wer_valid_list, dtype=bool)
                    o_np = np.array(obj_list, dtype=np.float64)
                    b_name, props = turbo_coord.propose_block(
                        bi, X_np, p_np, w_np, o_np, wer_cap, args.objective, wer_valid=wv_np, n_propose=args.al_batch
                    )
                    recs = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, props, work_dir, f"blk_s{sw}_{b_name}", **ev_kw)
                    record(recs, f"turbo_blk_s{sw}_{b_name}")
                    turbo_coord.update_block(b_name, obj_list[-len(recs) :], props)
                    assert best_rec is not None
                    print(f"  -> [BLK S{sw}/{args.block_sweeps} {b_name} {args.body} evals={len(X_list)} L={turbo_coord.block_trs[b_name].length:.3f}] BEST: {fmt_rec(best_rec)}", flush=True)
        else:
            # Phase 1B: Differentiable ResMLP Ensemble Surrogate + Active Gradient Ascent
            for rnd in range(1, args.al_rounds + 1):
                X_np = np.stack(X_list, axis=0)
                p_np = np.array(prim_eff_list, dtype=np.float64)
                w_np = np.array(wer_list, dtype=np.float64)
                wv_np = np.array(wer_valid_list, dtype=bool)
                o_np = np.array(obj_list, dtype=np.float64)
                elite_idx = np.argsort(-o_np)[: min(12, len(o_np))]
                elite_u = X_np[elite_idx]

                props = train_ensemble_and_propose(
                    X_np, p_np, w_np, wer_cap, args.objective, elite_u, rng, args.device, dim=space.dim, n_members=4, n_propose=args.al_batch, wer_valid=wv_np
                )
                recs = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, props, work_dir, f"surr_r{rnd}", **ev_kw)
                record(recs, f"surrogate_r{rnd}")
                assert best_rec is not None
                print(f"  -> [SURR R{rnd}/{args.al_rounds} {args.body} evals={len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

        # Optional Phase 1 -> Phase 2 online adversarial discriminator refresh
        assert best_rec is not None
        x0 = np.array(best_rec["u"], dtype=np.float64)
        if args.adv_refresh_cma and args.objective == "perceptual_gan" and args.gan_ckpt is not None:
            if best_path.exists():
                shutil.copy2(best_path, args.out_dir / "best_config_phase1.json")
            o_np = np.array(obj_list, dtype=np.float64)
            order = np.argsort(-o_np)
            top_elites: list[np.ndarray] = []
            for idx in order:
                cand = X_list[int(idx)]
                if top_elites and min(float(np.linalg.norm(cand - e)) for e in top_elites) < 0.08:
                    continue
                top_elites.append(cand)
                if len(top_elites) >= 12:
                    break
            adv_items = items
            if args.adv_texts_manifest.exists():
                m_rows = json.loads(args.adv_texts_manifest.read_text())
                forbidden = {it["text"].strip().lower() for it in json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]}
                forbidden |= {it["text"].strip().lower() for it in json.loads((REPO / "exp_phys/panel.json").read_text()).get("held16", [])}
                cands = [r for r in m_rows if r.get("split") == "train" and r.get("body") == args.body and r.get("text", "").strip().lower() not in forbidden]
                if len(cands) >= 24:
                    pick = rng.choice(len(cands), size=24, replace=False)
                    adv_items = [
                        {"id": f"advt_{k:02d}_{cands[int(i)]['id']}", "text": cands[int(i)]["text"], "body": args.body}
                        for k, i in enumerate(pick)
                    ]
            n_fakes = render_adv_fakes(
                daemon, space, adv_items, top_elites, args.out_dir / "_adv_raw", args.out_dir / "adv_fakes",
                extra_v2=extra_v2, base_profile=base_profile, base_v2=base_v2,
            )
            adv_ckpt = args.out_dir / "disc_adv.pt"
            print(f"[ADV-REFRESH {args.body}] Rendered {n_fakes} hard elite fakes from {len(top_elites)} elites x {len(adv_items)} texts; fine-tuning D (ep=1, ratio=0.20)...", flush=True)
            finetune_adversarial_disc(
                base_ckpt=args.gan_ckpt,
                data_dir=args.gan_data_dir,
                hard_fake_dir=args.out_dir / "adv_fakes",
                out_ckpt=adv_ckpt,
                device=args.device,
                epochs=1,
                lr=5e-5,
                r1_weight=0.01,
                hard_fake_ratio=0.20,
                shared_wavlm=scorer.wavlm if hasattr(scorer, "wavlm") else None,
            )
            gan_scorer = GANDiscScorer(adv_ckpt, device=args.device, shared_wavlm=scorer.wavlm if hasattr(scorer, "wavlm") else None)
            cur_disc_tag = "disc_adv"
            best_rec = None
            re_eval = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, [anchor_vecs[0], x0], work_dir, "adv_seed", **ev_kw)
            if args.gan_zscore and not args.no_mpd_floor:
                mpd_floor = float(re_eval[0]["mpd_logit"]) - 0.025
            record([re_eval[1]], "adv_seed")
            assert best_rec is not None
            mf_adv = f"{mpd_floor:+.3f}" if mpd_floor is not None else "off"
            print(f"[ADV-SEED {args.body}] mpd_floor={mf_adv} | x0 under disc_adv: {fmt_rec(best_rec)}", flush=True)

        if turbo_coord is not None:
            # Phase C: Joint Multi-TR TuRBO Polish
            for rnd in range(1, args.turbo_rounds + 1):
                X_np = np.stack(X_list, axis=0)
                p_np = np.array(prim_eff_list, dtype=np.float64)
                w_np = np.array(wer_list, dtype=np.float64)
                wv_np = np.array(wer_valid_list, dtype=bool)
                o_np = np.array(obj_list, dtype=np.float64)
                props, tr_ids = turbo_coord.propose_joint(
                    X_np, p_np, w_np, o_np, wer_cap, args.objective, wer_valid=wv_np, n_propose=args.cma_pop
                )
                recs = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, props, work_dir, f"turbo_r{rnd}", **ev_kw)
                record(recs, f"turbo_r{rnd}")
                n_rst = turbo_coord.update_joint(tr_ids, obj_list[-len(recs) :], props, np.stack(X_list, axis=0), np.array(obj_list, dtype=np.float64))
                lens = "/".join(f"{t.length:.2f}" for t in turbo_coord.joint_trs)
                assert best_rec is not None
                print(f"  -> [TURBO R{rnd}/{args.turbo_rounds} {args.body} evals={len(X_list)} L={lens} rst={n_rst}] BEST: {fmt_rec(best_rec)}", flush=True)
        else:
            # Phase 2: Joint CMA-ES Polishing seeded from best Phase 1 vector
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
                recs = eval_population(daemon, scorer, gan_scorer, args.gan_weight, space, args.objective, items, sols, work_dir, f"cma_g{gen}", **ev_kw)
                fits = [
                    -calc_obj(
                        r["primary"],
                        r["wer"],
                        wer_cap,
                        args.objective,
                        r.get("mpd_logit"),
                        mpd_floor,
                        r.get("utmosv2"),
                        args.utmos_floor,
                        args.utmos_weight,
                    )
                    for r in recs
                ]
                es.tell(sols, fits)
                record(recs, f"cma_g{gen}")
                assert best_rec is not None
                print(f"  -> [CMA G{gen}/{args.cma_gens} {args.body} evals={len(X_list)}] BEST: {fmt_rec(best_rec)}", flush=True)

        print(f"DONE {args.body}: {fmt_rec(best_rec)}", flush=True)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if uv2_scorer is not None:
            uv2_scorer.close()
        scorer.close()
        daemon.close()


if __name__ == "__main__":
    main()
