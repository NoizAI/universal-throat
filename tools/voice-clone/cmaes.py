"""Minimal, deterministic, pure-NumPy CMA-ES (Hansen 2016) for physical voice cloning.

Supports full covariance adaptation in ~15-35D continuous spaces, clean ask/tell API,
and warm-starting from an initial mean vector `x0` (e.g. predicted by our neural encoder).
"""

from __future__ import annotations

import math

import numpy as np


class CMAES:
    def __init__(
        self,
        x0: np.ndarray,
        sigma0: float = 0.7,
        popsize: int | None = None,
        seed: int = 42,
    ):
        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.n = int(self.mean.shape[0])
        self.sigma = float(sigma0)
        self.rng = np.random.default_rng(seed)

        self.lam = int(popsize) if popsize is not None else int(4 + math.floor(3 * math.log(self.n)))
        self.mu = self.lam // 2
        w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = w / np.sum(w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        # Adaptation constants (Hansen 2016 tutorial defaults)
        n = self.n
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff))
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(n, dtype=np.float64)
        self.ps = np.zeros(n, dtype=np.float64)
        self.B = np.eye(n, dtype=np.float64)
        self.D = np.ones(n, dtype=np.float64)
        self.C = np.eye(n, dtype=np.float64)
        self.invsqrtC = np.eye(n, dtype=np.float64)
        self.gen = 0
        self.best_x = self.mean.copy()
        self.best_f = float("inf")

    def ask(self, n: int | None = None) -> np.ndarray:
        """Sample `n` (default `popsize`) candidate vectors of shape [n, dim]."""
        cnt = int(n) if n is not None else self.lam
        z = self.rng.standard_normal((cnt, self.n))
        y = (z * self.D[None, :]) @ self.B.T
        xs = self.mean[None, :] + self.sigma * y
        # Always include current mean as candidate 0 on generation 0 for clean baseline anchoring
        if self.gen == 0 and cnt > 0:
            xs[0] = self.mean.copy()
        return xs

    def tell(self, xs: np.ndarray, fitness: np.ndarray) -> None:
        """Update distribution from candidate matrix [lam, n] and scalar losses [lam] (minimize)."""
        xs = np.asarray(xs, dtype=np.float64)
        f = np.asarray(fitness, dtype=np.float64)
        order = np.argsort(f)
        if f[order[0]] < self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = xs[order[0]].copy()

        old_mean = self.mean.copy()
        sel = xs[order[: self.mu]]
        self.mean = self.weights @ sel

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * (self.invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(self.ps))
        self.gen += 1
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) < (1.4 + 2.0 / (self.n + 1.0)) * self.chi_n else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        artmp = (sel - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (artmp.T * self.weights[None, :]) @ artmp
        c1a = self.c1 * (1.0 - (1.0 - hsig) * self.cc * (2.0 - self.cc))
        self.C = (1.0 - c1a - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc) + self.cmu * rank_mu
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = min(max(self.sigma, 0.03), 3.0)

        # Eigen-decomposition
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-10)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = (self.B * (1.0 / self.D)[None, :]) @ self.B.T
