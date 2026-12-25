#!/usr/bin/env python3
"""GPU Exact ARD-GP TuRBO + Physical Subsystem Block-Coordinate Optimizer.

Lightweight pure-PyTorch implementation (zero gpytorch/botorch dependency):
  - `build_physical_blocks(space)`: exact disjoint partition of 69D Male / 73D Female
    into 4 physical subsystems (`glottis`, `tract_cavities`, `wall_rad_prop`, `turbulence`).
  - `ExactARDGP`: Matérn-5/2 ARD Gaussian Process fit via Cholesky LML with Adam and
    automatic jitter escalation; exact posterior Cholesky Thompson sampling on GPU.
  - `TuRBOBlockCoordinator`:
      * Phase B (Block-Coordinate TuRBO): cycles across physical subsystems, fitting
        feasibility-aware ARD-GPs over full history and proposing trust-region steps
        restricted strictly to the active subsystem block around the incumbent.
      * Phase C (Joint Multi-TR TuRBO Polish): runs `n_trs=3` simultaneous trust regions
        over the full 69D/73D space, allocating batch evaluations by Thompson sampling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

BLOCK_NAMES = ("glottis", "tract_cavities", "wall_rad_prop", "turbulence")

_GLOTTIS_KEYS = {
    "zipperWedgeMs",
    "returnFilletMs",
    "openSkew",
    "oqDelta",
    "posteriorGap",
    "mucosalLag",
    "glottalReturnAsym",
    "subglottalCouple",
    "openAspiration",
    "openAspLow",
    "sheenScale",
    "sheenBandScale",
    "sonorantShadeScale",
    "tension",
    "brightness",
    "skew2",
    "foldOpenPhaseBias",
    "oqDyn",
    "closureRebound",
    "femaleContactWiden",
}

_TRACT_KEYS = {
    "pharynxScale",
    "oralScale",
    "pharynxAreaScale",
    "oralAreaTaper",
    "tractCos1",
    "tractCos2",
    "epilarynx",
    "fossaScale",
    "fossaAreaScale",
    "fossaAsym",
    "valleculaScale",
    "sphenoidScale",
    "nasalCoupling",
    "ventricleArea",
    "sublingualArea",
    "buccalArea",
    "tbXOffset",
    "jawOffset",
}

_WALL_RAD_PROP_KEYS = {
    "propHpHz",
    "propMidHz",
    "propMidDb",
    "propWet",
    "propVelvet",
    "hfAirHz",
    "obstruentProtect",
    "highF0Smooth",
    "wallMassScale",
    "pharynxWallR",
    "oralWallR",
    "wallRadHpHz",
    "mucosaHz",
    "mucosaR",
    "oralMucosa",
    "thermalLossScale",
    "thermalHz",
    "thermalLoScale",
    "thermalLoHz",
    "viscHiScale",
    "viscHiHz",
    "lipBaffle",
    "tracheaRad",
    "chestTilt",
    "chestFreqHz",
    "directivityDb",
    "mod0B2Scale",
    "mod0B3Scale",
}

_TURBULENCE_KEYS = {
    "aspirationHz",
    "teethNoiseScale",
    "voicedNoiseScale",
    "constrictionNoiseScale",
    "sibilantBandScale",
    "alvBoostScale",
    "jetVortex",
}


def build_physical_blocks(space: Any) -> list[tuple[str, list[int]]]:
    """Partition EVERY index of `space.items` into 4 disjoint physical subsystems."""
    buckets: dict[str, list[int]] = {name: [] for name in BLOCK_NAMES}
    unknown: list[str] = []
    for idx, (_sec, key, *_rest) in enumerate(space.items):
        if key in _GLOTTIS_KEYS:
            buckets["glottis"].append(idx)
        elif key in _TRACT_KEYS:
            buckets["tract_cavities"].append(idx)
        elif key in _WALL_RAD_PROP_KEYS:
            buckets["wall_rad_prop"].append(idx)
        elif key in _TURBULENCE_KEYS:
            buckets["turbulence"].append(idx)
        else:
            unknown.append(key)
    if unknown:
        raise ValueError(f"Unassigned ParamSpace keys in build_physical_blocks: {unknown}")
    seen: list[int] = []
    for name in BLOCK_NAMES:
        seen.extend(buckets[name])
    if len(seen) != space.dim or len(set(seen)) != space.dim:
        raise AssertionError(f"Block partition mismatch: got {len(seen)} unique {len(set(seen))} vs dim={space.dim}")
    return [(name, buckets[name]) for name in BLOCK_NAMES]


def _matern52_ard(x1: torch.Tensor, x2: torch.Tensor, log_ls: torch.Tensor, log_out: torch.Tensor) -> torch.Tensor:
    ls = torch.exp(log_ls).clamp(0.05, 4.0)
    z1 = x1 / ls
    z2 = x2 / ls
    d2 = torch.cdist(z1, z2, p=2.0).square().clamp_min(1e-12)
    r = torch.sqrt(d2)
    sr5 = math.sqrt(5.0) * r
    return torch.exp(log_out) * (1.0 + sr5 + (5.0 / 3.0) * d2) * torch.exp(-sr5)


def _safe_cholesky(mat: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(mat.shape[0], device=mat.device, dtype=mat.dtype)
    for jitter in (1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2):
        try:
            return torch.linalg.cholesky(mat + jitter * eye)
        except torch.linalg.LinAlgError:
            continue
    # Fallback eigenvalue clamp for guaranteed SPD
    evals, evecs = torch.linalg.eigh(0.5 * (mat + mat.transpose(-1, -2)))
    evals = evals.clamp_min(1e-3)
    return torch.linalg.cholesky((evecs * evals[None, :]) @ evecs.transpose(-1, -2))


class ExactARDGP:
    """Matérn-5/2 ARD Gaussian Process with Cholesky LML fitting & Thompson sampling."""

    def __init__(self, device: str | torch.device = "cuda:0", max_n: int = 320):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.max_n = max_n
        self.x_tr: torch.Tensor | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.log_ls: torch.Tensor | None = None
        self.log_out: torch.Tensor | None = None
        self.log_noise: torch.Tensor | None = None
        self.L: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None

    def _subsample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        if n <= self.max_n:
            return X, y
        n_elite = int(self.max_n * 0.6)
        n_rem = self.max_n - n_elite
        order = np.argsort(-y)
        elite_idx = order[:n_elite]
        rem_pool = order[n_elite:]
        # Take a deterministic spread from recent / remaining history
        sel_rem = rem_pool[np.linspace(0, len(rem_pool) - 1, n_rem).astype(int)]
        keep = np.concatenate([elite_idx, sel_rem])
        return X[keep], y[keep]

    def fit(self, X_np: np.ndarray, y_np: np.ndarray, *, steps: int = 90, lr: float = 0.08) -> None:
        Xs, ys = self._subsample(X_np, y_np)
        n, d = Xs.shape
        x_t = torch.tensor(Xs, dtype=torch.float32, device=self.device)
        y_m = float(np.mean(ys))
        y_s = float(np.std(ys))
        if y_s < 1e-6:
            y_s = 1.0
        y_t = torch.tensor((ys - y_m) / y_s, dtype=torch.float32, device=self.device)

        log_ls = torch.full((d,), math.log(0.6), dtype=torch.float32, device=self.device, requires_grad=True)
        log_out = torch.tensor(0.0, dtype=torch.float32, device=self.device, requires_grad=True)
        log_noise = torch.tensor(math.log(0.04), dtype=torch.float32, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([log_ls, log_out, log_noise], lr=lr)
        eye = torch.eye(n, device=self.device, dtype=torch.float32)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            K = _matern52_ard(x_t, x_t, log_ls.clamp(math.log(0.05), math.log(4.0)), log_out.clamp(-4.0, 4.0))
            noise = torch.exp(log_noise).clamp(1e-4, 0.5)
            K_n = K + (noise + 1e-4) * eye
            try:
                L = torch.linalg.cholesky(K_n)
            except torch.linalg.LinAlgError:
                L = _safe_cholesky(K_n)
            a = torch.cholesky_solve(y_t[:, None], L).squeeze(-1)
            nll = 0.5 * (y_t @ a) + torch.log(L.diag()).sum() + 0.5 * n * math.log(2.0 * math.pi)
            # Mild weakly-informative prior to avoid lengthscale collapse in high D
            prior = 0.01 * (log_ls - math.log(0.6)).square().mean()
            loss = nll / max(n, 1) + prior
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_ls.clamp_(math.log(0.05), math.log(4.0))
                log_out.clamp_(-4.0, 4.0)
                log_noise.clamp_(math.log(1e-4), math.log(0.5))

        with torch.no_grad():
            K = _matern52_ard(x_t, x_t, log_ls, log_out)
            noise = float(torch.exp(log_noise).clamp(1e-4, 0.5).item())
            L = _safe_cholesky(K + noise * eye)
            alpha = torch.cholesky_solve(y_t[:, None], L).squeeze(-1)

        self.x_tr = x_t
        self.y_mean = y_m
        self.y_std = y_s
        self.log_ls = log_ls.detach()
        self.log_out = log_out.detach()
        self.log_noise = log_noise.detach()
        self.L = L.detach()
        self.alpha = alpha.detach()

    @torch.no_grad()
    def predict(self, X_cand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.x_tr is not None and self.L is not None and self.alpha is not None
        assert self.log_ls is not None and self.log_out is not None
        K_s = _matern52_ard(self.x_tr, X_cand, self.log_ls, self.log_out)  # (N, M)
        mu = K_s.transpose(0, 1) @ self.alpha
        v = torch.linalg.solve_triangular(self.L, K_s, upper=False)
        k_diag = torch.exp(self.log_out).expand(X_cand.shape[0])
        var = (k_diag - v.square().sum(dim=0)).clamp_min(1e-6)
        return mu * self.y_std + self.y_mean, torch.sqrt(var) * self.y_std

    @torch.no_grad()
    def thompson_sample(self, X_cand: torch.Tensor, n_samples: int = 1, max_joint: int = 384) -> torch.Tensor:
        """Draw correlated posterior samples over up to `max_joint` candidates.

        Returns tensor of shape `(n_samples, M)`.
        """
        assert self.x_tr is not None and self.L is not None and self.alpha is not None
        assert self.log_ls is not None and self.log_out is not None
        M = X_cand.shape[0]
        if M > max_joint:
            mu, sd = self.predict(X_cand)
            eps = torch.randn((n_samples, M), device=self.device, dtype=torch.float32)
            return mu[None, :] + sd[None, :] * eps
        K_s = _matern52_ard(self.x_tr, X_cand, self.log_ls, self.log_out)
        mu = K_s.transpose(0, 1) @ self.alpha
        v = torch.linalg.solve_triangular(self.L, K_s, upper=False)
        K_ss = _matern52_ard(X_cand, X_cand, self.log_ls, self.log_out)
        cov = K_ss - v.transpose(0, 1) @ v
        cov = 0.5 * (cov + cov.transpose(0, 1))
        Lc = _safe_cholesky(cov)
        z = torch.randn((M, n_samples), device=self.device, dtype=torch.float32)
        samples = mu[:, None] + Lc @ z  # (M, n_samples)
        return (samples.transpose(0, 1) * self.y_std) + self.y_mean


@dataclass
class TrustRegionState:
    dim: int
    batch_size: int
    length: float = 0.45
    length_min: float = 0.02
    length_max: float = 1.60
    succ_tol: int = 3
    fail_tol: int = field(init=False)
    succ_cnt: int = 0
    fail_cnt: int = 0
    best_val: float = -1e18
    center: np.ndarray | None = None
    restarts: int = 0

    def __post_init__(self) -> None:
        self.fail_tol = max(4, math.ceil(self.dim / max(1, self.batch_size)))

    def update(self, cand_vals: np.ndarray, cand_x: np.ndarray | None = None) -> bool:
        """Update TR side length. Returns True if TR collapsed and restarted."""
        if cand_vals.size == 0:
            return False
        b_idx = int(np.argmax(cand_vals))
        b_val = float(cand_vals[b_idx])
        if b_val > self.best_val + 1e-4:
            self.best_val = b_val
            if cand_x is not None:
                self.center = cand_x[b_idx].copy()
            self.succ_cnt += 1
            self.fail_cnt = 0
        else:
            self.succ_cnt = 0
            self.fail_cnt += 1

        if self.succ_cnt >= self.succ_tol:
            self.length = min(self.length * 1.6, self.length_max)
            self.succ_cnt = 0
        elif self.fail_cnt >= self.fail_tol:
            self.length *= 0.5
            self.fail_cnt = 0

        if self.length < self.length_min:
            self.length = 0.45
            self.succ_cnt = 0
            self.fail_cnt = 0
            self.restarts += 1
            return True
        return False


def _sobol_perturbation(
    center: np.ndarray,
    active_idx: list[int],
    n_cand: int,
    length: float,
    ls_active: np.ndarray | None,
    rng: np.random.Generator,
    prob_perturb: float | None = None,
) -> np.ndarray:
    """Generate TuRBO trust-region candidates varying ONLY `active_idx`."""
    d_act = len(active_idx)
    c_act = center[active_idx]
    if ls_active is not None and ls_active.size == d_act:
        # Eriksson et al. ARD lengthscale-weighted TR box
        weights = ls_active / max(float(np.exp(np.mean(np.log(np.clip(ls_active, 1e-3, 10.0))))), 1e-3)
        weights = np.clip(weights, 0.25, 2.5)
    else:
        weights = np.ones(d_act, dtype=np.float64)
    lo = np.clip(c_act - 0.5 * length * weights, 0.0, 1.0)
    hi = np.clip(c_act + 0.5 * length * weights, 0.0, 1.0)

    # Low-discrepancy stratified uniform samples in [0, 1]^d_act
    u_raw = rng.random((n_cand, d_act), dtype=np.float64)
    pert = lo[None, :] + u_raw * (hi - lo)[None, :]
    p_mask = prob_perturb if prob_perturb is not None else min(20.0 / max(d_act, 1), 1.0)
    mask = rng.random((n_cand, d_act)) <= p_mask
    # Ensure at least one dimension moves per candidate
    empty = ~mask.any(axis=1)
    if np.any(empty):
        for r in np.nonzero(empty)[0]:
            mask[r, rng.integers(0, d_act)] = True
    cand_act = np.where(mask, pert, c_act[None, :])

    out = np.repeat(center[None, :], n_cand, axis=0)
    out[:, active_idx] = cand_act
    return np.clip(out, 0.0, 1.0)


class TuRBOBlockCoordinator:
    """Coordinates Block-Coordinate TuRBO (Phase B) and Joint Multi-TR TuRBO (Phase C)."""

    def __init__(
        self,
        space: Any,
        *,
        device: str | torch.device = "cuda:0",
        batch_size: int = 16,
        n_trs: int = 3,
        seed: int = 42,
    ):
        self.space = space
        self.dim = space.dim
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.batch_size = batch_size
        self.blocks = build_physical_blocks(space)
        self.rng = np.random.default_rng(seed)
        self.gp_prim = ExactARDGP(device=self.device, max_n=320)
        self.gp_wer = ExactARDGP(device=self.device, max_n=320)

        self.block_trs = {
            name: TrustRegionState(dim=len(idxs), batch_size=batch_size, length=0.50)
            for name, idxs in self.blocks
        }
        self.joint_trs = [
            TrustRegionState(dim=self.dim, batch_size=batch_size, length=0.40)
            for _ in range(n_trs)
        ]

    def _fit_gps(
        self,
        X_np: np.ndarray,
        prim_np: np.ndarray,
        wer_np: np.ndarray,
        wer_valid: np.ndarray | None = None,
        steps: int = 70,
    ) -> None:
        self.gp_prim.fit(X_np, prim_np, steps=steps)
        if wer_valid is not None:
            m = np.asarray(wer_valid, dtype=bool)
            if int(m.sum()) >= 4:
                self.gp_wer.fit(X_np[m], wer_np[m], steps=max(40, steps // 2))
                return
        self.gp_wer.fit(X_np, wer_np, steps=max(40, steps // 2))

    def _score_thompson_feasible(
        self,
        X_cand_np: np.ndarray,
        n_pick: int,
        wer_cap: float,
        obj_mode: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rank candidate pool by joint Thompson sample minus WER feasibility penalty."""
        X_t = torch.tensor(X_cand_np, dtype=torch.float32, device=self.device)
        ts_p = self.gp_prim.thompson_sample(X_t, n_samples=1, max_joint=384).squeeze(0)
        mu_w, sd_w = self.gp_wer.predict(X_t)
        ts_w = mu_w + 0.25 * sd_w
        pen_w = 6.0 if obj_mode in ("perceptual", "perceptual_gan") else 10.0
        rew_w = 0.30 if obj_mode in ("perceptual", "perceptual_gan") else 0.35
        acq = ts_p - pen_w * F.relu(ts_w - wer_cap) + rew_w * F.relu(wer_cap - ts_w)
        acq_np = acq.cpu().numpy()
        order = np.argsort(-acq_np)
        chosen_idx: list[int] = []
        for idx in order:
            c = X_cand_np[int(idx)]
            if chosen_idx and min(float(np.linalg.norm(c - X_cand_np[j])) for j in chosen_idx) < 0.03:
                continue
            chosen_idx.append(int(idx))
            if len(chosen_idx) >= n_pick:
                break
        while len(chosen_idx) < n_pick:
            chosen_idx.append(int(order[len(chosen_idx) % len(order)]))
        return X_cand_np[chosen_idx], acq_np[chosen_idx]

    def propose_block(
        self,
        block_idx: int,
        X_np: np.ndarray,
        prim_np: np.ndarray,
        wer_np: np.ndarray,
        obj_np: np.ndarray,
        wer_cap: float,
        obj_mode: str,
        *,
        wer_valid: np.ndarray | None = None,
        n_propose: int | None = None,
        pool_size: int = 384,
        gp_steps: int = 70,
    ) -> tuple[str, list[np.ndarray]]:
        b_name, active_idx = self.blocks[block_idx % len(self.blocks)]
        tr = self.block_trs[b_name]
        n_p = n_propose if n_propose is not None else self.batch_size
        best_i = int(np.argmax(obj_np))
        center = X_np[best_i].copy()
        tr.center = center
        if float(obj_np[best_i]) > tr.best_val:
            tr.best_val = float(obj_np[best_i])

        self._fit_gps(X_np, prim_np, wer_np, wer_valid=wer_valid, steps=gp_steps)
        assert self.gp_prim.log_ls is not None
        ls_full = torch.exp(self.gp_prim.log_ls).cpu().numpy()
        ls_act = ls_full[active_idx]

        # Draw 75% inside TR box, 25% wider jittered block exploration
        n_tr = int(pool_size * 0.75)
        n_ex = pool_size - n_tr
        c_tr = _sobol_perturbation(center, active_idx, n_tr, tr.length, ls_act, self.rng, prob_perturb=0.85)
        c_ex = _sobol_perturbation(center, active_idx, n_ex, min(1.0, tr.length * 1.8), None, self.rng, prob_perturb=0.50)
        pool = np.concatenate([c_tr, c_ex], axis=0)
        chosen, _ = self._score_thompson_feasible(pool, n_p, wer_cap, obj_mode)
        return b_name, [chosen[i].astype(np.float64) for i in range(n_p)]

    def update_block(self, block_name: str, obj_vals: list[float], xs: list[np.ndarray]) -> bool:
        return self.block_trs[block_name].update(np.asarray(obj_vals, dtype=np.float64), np.stack(xs, axis=0))

    def propose_joint(
        self,
        X_np: np.ndarray,
        prim_np: np.ndarray,
        wer_np: np.ndarray,
        obj_np: np.ndarray,
        wer_cap: float,
        obj_mode: str,
        *,
        wer_valid: np.ndarray | None = None,
        n_propose: int | None = None,
        pool_per_tr: int = 256,
        gp_steps: int = 75,
    ) -> tuple[list[np.ndarray], list[int]]:
        """Joint Multi-TR TuRBO proposal over full space. Returns `(vecs, tr_ids)`."""
        n_p = n_propose if n_propose is not None else self.batch_size
        self._fit_gps(X_np, prim_np, wer_np, wer_valid=wer_valid, steps=gp_steps)
        assert self.gp_prim.log_ls is not None
        ls_full = torch.exp(self.gp_prim.log_ls).cpu().numpy()

        # Seed any uninitialized or restarted TR centers from top diverse elites
        order = np.argsort(-obj_np)
        elite_centers: list[np.ndarray] = []
        for idx in order:
            c = X_np[int(idx)]
            if elite_centers and min(float(np.linalg.norm(c - e)) for e in elite_centers) < 0.12:
                continue
            elite_centers.append(c.copy())
            if len(elite_centers) >= len(self.joint_trs) * 2:
                break
        if not elite_centers:
            elite_centers = [X_np[int(order[0])].copy()]

        all_idx = list(range(self.dim))
        pools = []
        tr_tags = []
        for ti, tr in enumerate(self.joint_trs):
            if tr.center is None:
                tr.center = elite_centers[ti % len(elite_centers)].copy()
                tr.best_val = float(obj_np[int(order[0])]) if ti == 0 else -1e18
            else:
                # Gently keep TR 0 anchored on global incumbent when improving
                if ti == 0 and float(obj_np[int(order[0])]) > tr.best_val:
                    tr.center = X_np[int(order[0])].copy()
                    tr.best_val = float(obj_np[int(order[0])])
            p_i = _sobol_perturbation(tr.center, all_idx, pool_per_tr, tr.length, ls_full, self.rng)
            pools.append(p_i)
            tr_tags.extend([ti] * pool_per_tr)

        pool_all = np.concatenate(pools, axis=0)
        tr_tags_arr = np.asarray(tr_tags, dtype=np.int64)
        # Batched Thompson sample per TR (keeps joint Cholesky <= 384)
        scores = np.empty(pool_all.shape[0], dtype=np.float64)
        pen_w = 6.0 if obj_mode in ("perceptual", "perceptual_gan") else 10.0
        rew_w = 0.30 if obj_mode in ("perceptual", "perceptual_gan") else 0.35
        offset = 0
        for p_i in pools:
            Xt = torch.tensor(p_i, dtype=torch.float32, device=self.device)
            ts_p = self.gp_prim.thompson_sample(Xt, n_samples=1, max_joint=384).squeeze(0)
            mu_w, sd_w = self.gp_wer.predict(Xt)
            ts_w = mu_w + 0.25 * sd_w
            acq = ts_p - pen_w * F.relu(ts_w - wer_cap) + rew_w * F.relu(wer_cap - ts_w)
            scores[offset : offset + p_i.shape[0]] = acq.cpu().numpy()
            offset += p_i.shape[0]

        rank = np.argsort(-scores)
        chosen: list[int] = []
        for idx in rank:
            c = pool_all[int(idx)]
            if chosen and min(float(np.linalg.norm(c - pool_all[j])) for j in chosen) < 0.05:
                continue
            chosen.append(int(idx))
            if len(chosen) >= n_p:
                break
        while len(chosen) < n_p:
            chosen.append(int(rank[len(chosen) % len(rank)]))

        return [pool_all[j].astype(np.float64) for j in chosen], [int(tr_tags_arr[j]) for j in chosen]

    def update_joint(self, tr_ids: list[int], obj_vals: list[float], xs: list[np.ndarray], X_np: np.ndarray, obj_np: np.ndarray) -> int:
        n_restarts = 0
        by_tr: dict[int, tuple[list[float], list[np.ndarray]]] = {}
        for ti, v, x in zip(tr_ids, obj_vals, xs):
            by_tr.setdefault(ti, ([], []))
            by_tr[ti][0].append(v)
            by_tr[ti][1].append(x)
        for ti, (vs, xlist) in by_tr.items():
            restarted = self.joint_trs[ti].update(np.asarray(vs, dtype=np.float64), np.stack(xlist, axis=0))
            if restarted:
                n_restarts += 1
                self.joint_trs[ti].center = None
                self.joint_trs[ti].best_val = -1e18
        return n_restarts
