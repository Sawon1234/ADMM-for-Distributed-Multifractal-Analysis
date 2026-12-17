"""Separable quasi-likelihood (QL) objective for distributed scaling regression.

Node i holds log partition sums logM_i(q,s_j) and counts n_i(s_j).  With
deterministic normalisers c_j (expected global counts) define
    a_iqj = logM_i(q,s_j) - log c_j ,   pi_ij = n_i(s_j) / c_j ,
    eta_qj(theta) = c_q + zeta_q * ell_j ,  ell_j = log2 s_j - mean ,
and the (capped) Gamma/log-link quasi-likelihood
    f_i(theta) = sum_{q,j} w_j [ psi_B(a_iqj - eta_qj) + pi_ij * eta_qj ].
Summed over nodes this depends on the data only through the pooled sums, its
unconstrained per-scale minimiser is eta = log(pooled mean moment), and it is a
first-order equivalent of OLS on log pooled moments (Proposition 2).
psi_B equals exp below the cap B and is its second-order Taylor extension
above, which makes every f_i globally smooth (Lemma 1).
"""
from __future__ import annotations

import numpy as np

__all__ = ["QLProblem", "psi", "build_problem"]


def psi(t, B):
    """psi_B, psi_B', psi_B'' (elementwise)."""
    t = np.asarray(t, dtype=float)
    eB = np.exp(B)
    lo = t <= B
    e = np.exp(np.where(lo, t, B))
    d = np.where(lo, 0.0, t - B)
    v = np.where(lo, e, eB * (1 + d + 0.5 * d * d))
    g = np.where(lo, e, eB * (1 + d))
    h = np.where(lo, e, eB)
    return v, g, h


class QLProblem:
    """Container of node data; theta has shape (Q, 2) = [c_q, zeta_q]."""

    def __init__(self, logM, n, scales, qs, c=None, w=None, B=5.0):
        logM = np.asarray(logM, dtype=float)
        if logM.ndim == 2:
            logM, n = logM[None], np.asarray(n)[None]
        self.K, self.Q, self.J = logM.shape
        self.qs = np.asarray(qs, dtype=float)
        self.scales = np.asarray(scales, dtype=float)
        l2 = np.log2(self.scales)
        self.ell_mean = l2.mean()
        self.ell = l2 - self.ell_mean
        n = np.asarray(n, dtype=float)
        self.c = n.sum(0) if c is None else np.asarray(c, dtype=float)
        self.w = np.ones(self.J) if w is None else np.asarray(w, dtype=float)
        # natural-log moments -> base-2 regression: eta is in log2 units scaled
        # by ln 2 below so that zeta is the usual log2-log2 slope.
        self.A = logM - np.log(self.c)[None, None, :]
        self.P = n / self.c[None, :]
        self.B = float(B)
        self.X = np.stack([np.ones(self.J), self.ell], 1) * np.log(2.0)  # eta in nats

    # -- eta ------------------------------------------------------------
    def eta(self, th):
        """th: (..., Q, 2) -> eta (..., Q, J) in nats."""
        return th[..., 0:1] * np.log(2.0) + th[..., 1:2] * (self.ell * np.log(2.0))

    def _t(self, th, idx=None):
        A = self.A if idx is None else self.A[idx]
        return A - self.eta(th)

    # -- node-wise value / gradient / hessian ---------------------------
    def _parts(self, th, idx=None):
        t = self._t(th, idx)
        v, g, h = psi(t, self.B)
        P = self.P if idx is None else self.P[idx]
        return t, v, g, h, P

    def node_values(self, th, idx=None):
        """f_i(theta_i), th: (K,Q,2) (or (Q,2) with a node index idx)."""
        t, v, g, h, P = self._parts(th, idx)
        e = self.eta(th)
        return (self.w * (v + P[..., None, :] * e)).sum(axis=(-2, -1))

    def node_grads(self, th, idx=None):
        """grad_theta f_i at theta_i; th (K,Q,2) -> (K,Q,2)."""
        t, v, g, h, P = self._parts(th, idx)
        de = self.w * (-g + P[..., None, :])         # d f / d eta  (K,Q,J)
        return de @ self.X                            # (K,Q,2)

    def node_hess(self, th, idx=None):
        """Per-node, per-q 2x2 Hessian blocks (K,Q,2,2)."""
        t, v, g, h, P = self._parts(th, idx)
        W = self.w * h
        return np.einsum("...qj,ja,jb->...qab", W, self.X, self.X)

    # -- global objective --------------------------------------------------
    def _bc(self, th):
        return np.array(np.broadcast_to(th, (self.K,) + th.shape))

    def value(self, th):
        """F(theta) = sum_i f_i(theta)."""
        return self.node_values(self._bc(th)).sum()

    def grad(self, th):
        return self.node_grads(self._bc(th)).sum(0)

    def hess(self, th):
        """Per-q 2x2 Hessian blocks of F (F is separable across q)."""
        return self.node_hess(self._bc(th)).sum(0)

    # -- initialisation ------------------------------------------------------
    def local_ols(self):
        """theta_i^0: per-node OLS of log2(local mean moment) on log2 scale."""
        Xr = np.stack([np.ones(self.J), self.ell], 1)
        th = np.zeros((self.K, self.Q, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            Y = (self.A - np.log(np.maximum(self.P, 1e-300))[:, None, :]) / np.log(2.0)
        for i in range(self.K):
            for k in range(self.Q):
                y = Y[i, k]
                ok = np.isfinite(y)
                if ok.sum() >= 2:
                    th[i, k] = np.linalg.lstsq(Xr[ok], y[ok], rcond=None)[0]
        return th


def build_problem(logM, n, fe, qs, N, **kw):
    """QLProblem with deterministic normalisers c_j = fe.expected_counts(N)."""
    return QLProblem(logM, n, fe.scales, qs, c=fe.expected_counts(N), **kw)
