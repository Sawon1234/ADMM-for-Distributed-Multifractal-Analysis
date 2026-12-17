"""Baselines for distributed multifractal estimation.

css         consensus on sufficient statistics: Metropolis average consensus on
            the moment arrays (Q*J + J floats per message), each node then
            solves the QL problem on its running average (exact in the limit).
naive       average of the local estimates (divide-and-conquer practice); its
            limit is biased (Proposition 3).
dgd         projected decentralized gradient descent (constant step: inexact).
pg_extra    PG-EXTRA (Shi et al., 2015): exact first-order method with a prox.
"""
from __future__ import annotations

import numpy as np

from .admm import rel_err
from .ql import QLProblem
from .solvers import central_solve

__all__ = ["css", "naive", "dgd", "pg_extra", "solve_from_pooled"]


def solve_from_pooled(prob, M, n, prior):
    """QL estimate from (scaled) pooled sums M (Q,J) and counts n (J)."""
    with np.errstate(divide="ignore"):
        logM = np.log(M)
    p1 = QLProblem(logM[None], n[None], prob.scales, prob.qs, c=prob.c, w=prob.w, B=prob.B)
    return central_solve(p1, prior)


def css(prob, graph, prior, ref, iters=200, checkpoints=None):
    """Average consensus on [exp(A_i), P_i]; returns error history."""
    K = prob.K
    S = np.concatenate([np.exp(prob.A).reshape(K, -1), prob.P], axis=1)
    QJ = prob.Q * prob.J
    if checkpoints is None:
        checkpoints = np.unique(np.round(np.geomspace(1, iters, 15)).astype(int))
    hist = {"it": [], "err": [], "floats": []}
    fpi = 2.0 * graph.n_edges * S.shape[1]
    X = S.copy()
    for k in range(1, iters + 1):
        X = graph.W @ X
        if k in checkpoints:
            ths = []
            for i in range(K):
                M = X[i, :QJ].reshape(prob.Q, prob.J) * K
                n = X[i, QJ:] * K
                ths.append(solve_from_pooled(prob, M * prob.c, n * prob.c, prior))
            e, _ = rel_err(np.stack(ths), ref)
            hist["it"].append(k); hist["err"].append(e); hist["floats"].append(k * fpi)
    hist["floats_per_it"] = fpi
    return hist


def naive(prob, prior=None):
    """Average of local OLS estimates (and optionally project the average)."""
    th = prob.local_ols().mean(0)
    if prior is not None:
        th = prior.prox(th)
    return th


def _alpha(prob, ref, scale=1.0):
    """Step 1/L with L the largest node curvature at the solution and at the
    initial point (the exponential loss is not globally Lipschitz-smooth)."""
    from .admm import lam_max_blocks
    thK = np.broadcast_to(ref, (prob.K,) + ref.shape).copy()
    L = max(lam_max_blocks(prob.node_hess(thK)).max(),
            lam_max_blocks(prob.node_hess(prob.local_ols())).max())
    return scale / L


def dgd(prob, graph, prior, ref, iters=1000, alpha=None, record_every=10):
    alpha = _alpha(prob, ref) if alpha is None else alpha
    th = prob.local_ols()
    hist = {"it": [], "err": [], "floats": [], "alpha": alpha}
    fpi = 2.0 * graph.n_edges * th[0].size
    for k in range(iters + 1):
        if k % record_every == 0:
            hist["it"].append(k); hist["err"].append(rel_err(th, ref)[0]); hist["floats"].append(k * fpi)
        y = graph.apply(graph.W, th) - alpha * prob.node_grads(th)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
            hist["diverged"] = k
            break
        th = np.stack([prior.prox(y[i], alpha / prob.K) for i in range(prob.K)])
    return th, hist


def pg_extra(prob, graph, prior, ref, iters=1000, alpha=None, record_every=10):
    """PG-EXTRA with mixing W and W~ = (I+W)/2, regulariser R/K at every node."""
    if alpha is None:
        # EXTRA step condition alpha < 2 lambda_min(W~)/L (Shi et al., 2015)
        lmin = float(np.linalg.eigvalsh(0.5 * (np.eye(prob.K) + graph.W.toarray())).min())
        alpha = _alpha(prob, ref, max(lmin, 1e-3))
    K = prob.K
    prox = lambda Z: np.stack([prior.prox(Z[i], alpha / K) for i in range(K)])
    Wt = lambda Z: 0.5 * (Z + graph.apply(graph.W, Z))
    x0 = prob.local_ols()
    g0 = prob.node_grads(x0)
    z_half = graph.apply(graph.W, x0) - alpha * g0
    x1 = prox(z_half)
    hist = {"it": [0, 1], "err": [rel_err(x0, ref)[0], rel_err(x1, ref)[0]], "alpha": alpha}
    if iters <= 1:
        hist["floats"] = [0, 0]
        return x1, hist
    fpi = 2.0 * graph.n_edges * x0[0].size
    xp, x, gp = x0, x1, g0
    for k in range(2, iters + 1):
        g = prob.node_grads(x)
        z_half = graph.apply(graph.W, x) + z_half - Wt(xp) - alpha * (g - gp)
        if not np.all(np.isfinite(z_half)) or np.abs(z_half).max() > 1e6:
            hist["diverged"] = k
            break
        xn = prox(z_half)
        xp, x, gp = x, xn, g
        if k % record_every == 0:
            hist["it"].append(k); hist["err"].append(rel_err(x, ref)[0])
    hist["floats"] = [k * fpi for k in hist["it"]]
    return x, hist
