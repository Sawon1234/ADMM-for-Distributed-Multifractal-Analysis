"""Plug-and-play prior modules (proximal operators acting on theta = [c, zeta]).

Every module exposes ``prox(theta, step)`` = argmin_x  R(x) + ||x - theta||^2 /(2 step)
for one node (theta of shape (Q,2)).  ``step`` is ignored by indicator priors.

  NoPrior            R = 0
  ConcavePrior       R = indicator{ zeta concave on the q-grid, zeta(0) = 0 }
                     (physical admissibility: tau(q) = zeta(q) - 1 is concave,
                     hence h(q) = zeta(q)/q is non-increasing and the Legendre
                     spectrum is well defined).  Exact Euclidean projection by
                     non-negative least squares on a hinge basis.
  SmoothPrior        R = lam/2 ||D2 zeta||^2 (second differences across q,
                     anchored at zeta(0)=0): a linear (Tikhonov) denoiser.
  DenoiserPrior      wraps any callable D(theta) (plug-and-play denoiser).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

__all__ = ["NoPrior", "ConcavePrior", "SmoothPrior", "DenoiserPrior", "is_concave"]


class NoPrior:
    name = "none"
    smooth = True

    def prox(self, th, step=1.0):
        return th

    def value(self, th):
        return 0.0


def _grid(qs):
    G = np.unique(np.concatenate([np.asarray(qs, dtype=float), [0.0]]))
    keep = np.array([np.any(np.isclose(g, qs)) for g in G])
    return G, keep


class ConcavePrior:
    """Projection of zeta onto {concave on qs U {0}, zeta(0)=0}; c is free."""
    name = "concave"
    smooth = False

    def __init__(self, qs):
        qs = np.asarray(qs, dtype=float)
        G, keep = _grid(qs)
        self.order = np.argsort(qs)
        knots = G[1:-1]
        cols = [G, -G]
        for k in knots:
            cols.append(-(np.maximum(G - k, 0) - max(0 - k, 0)))
        Bfull = np.stack(cols, 1)                    # rows on G
        # map rows of G (excluding the anchor) back to the order of qs
        idx = np.array([np.argmin(np.abs(G - q)) for q in qs])
        self.Bq = Bfull[idx]
        self.qs = qs

    def project_zeta(self, z):
        coef, _ = nnls(self.Bq, z, maxiter=50 * self.Bq.shape[1])
        return self.Bq @ coef

    def project_zeta_weighted(self, z, wts):
        """argmin_{y in C} sum_q wts_q (y_q - z_q)^2."""
        r = np.sqrt(np.maximum(wts, 1e-300))
        coef, _ = nnls(self.Bq * r[:, None], z * r, maxiter=50 * self.Bq.shape[1])
        return self.Bq @ coef

    def prox(self, th, step=1.0):
        out = th.copy()
        out[:, 1] = self.project_zeta(th[:, 1])
        return out

    def value(self, th):
        return 0.0 if is_concave(self.qs, th[:, 1]) else np.inf


def is_concave(qs, z, tol=1e-9):
    G, keep = _grid(qs)
    zz = np.zeros(G.size)
    order = np.argsort(qs)
    for q, v in zip(qs, z):
        zz[np.argmin(np.abs(G - q))] = v
    s = np.diff(zz) / np.diff(G)
    return bool(np.all(np.diff(s) <= tol * (1 + np.abs(s[:-1]))))


class SmoothPrior:
    """R(theta) = lam/2 * || D2 zeta ||^2 with zeta(0)=0 inserted on the grid."""
    name = "smooth"
    smooth = True

    def __init__(self, qs, lam=1.0):
        qs = np.asarray(qs, dtype=float)
        G, keep = _grid(qs)
        idx = np.array([np.argmin(np.abs(G - q)) for q in qs])
        E = np.zeros((G.size, qs.size))          # zeta on G from zeta on qs
        E[idx, np.arange(qs.size)] = 1.0
        D = np.zeros((G.size - 2, G.size))
        for k in range(G.size - 2):
            h1, h2 = G[k + 1] - G[k], G[k + 2] - G[k + 1]
            D[k, k], D[k, k + 1], D[k, k + 2] = 1 / h1, -(1 / h1 + 1 / h2), 1 / h2
        self.H = (D @ E).T @ (D @ E)
        self.lam = lam
        self.qs = qs

    def prox(self, th, step=1.0):
        out = th.copy()
        Aop = np.eye(self.qs.size) + step * self.lam * self.H
        out[:, 1] = np.linalg.solve(Aop, th[:, 1])
        return out

    def grad(self, th):
        g = np.zeros_like(th)
        g[:, 1] = self.lam * self.H @ th[:, 1]
        return g

    def value(self, th):
        return 0.5 * self.lam * th[:, 1] @ self.H @ th[:, 1]


class DenoiserPrior:
    """Plug-and-play: any map D(theta)->theta used in place of the prox."""
    name = "pnp"
    smooth = False

    def __init__(self, D, name="pnp"):
        self.D, self.name = D, name

    def prox(self, th, step=1.0):
        return self.D(th)

    def value(self, th):
        return 0.0
