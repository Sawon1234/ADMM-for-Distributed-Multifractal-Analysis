"""PnP-MF-ADMM: decentralized ADMM with a plug-and-play prior.

Node i keeps theta_i (Q x 2) and a dual phi_i.  With
    b_i^k = rho * sum_{j in N_i} (theta_i^k + theta_j^k) - phi_i^k ,
one iteration is

  exact local step (mode="exact"):
    theta_i^+ = argmin_theta f_i(theta) + R(theta)/K + rho d_i ||theta||^2 - <b_i^k, theta>
                + (tau_e/2) ||theta - theta_i^k||^2      (tau_e > 0 tiny, default 1e-3 rho)

  linearized local step (mode="linear"):
    u_i       = [ tau_i theta_i^k + b_i^k - grad f_i(theta_i^k) ] / (2 rho d_i + tau_i)
    theta_i^+ = prox_{R/(K(2 rho d_i + tau_i))}(u_i)       <- plug-and-play slot

  dual step:
    phi_i^+   = phi_i^k + rho * sum_{j in N_i} (theta_i^+ - theta_j^+).

Each node broadcasts theta_i^+ (2Q floats) once per iteration.  Theorem 1 of
the paper: both variants converge to the centralized estimator for any proper
closed convex prior (linear variant: tau_i > L_i / 2); Theorem 2: linear rate
for smooth priors.
"""
from __future__ import annotations

import numpy as np

from .priors import SmoothPrior, ConcavePrior

__all__ = ["pnp_mf_admm", "rel_err", "default_rho"]


def rel_err(th, ref):
    """max_i ||theta_i - ref|| / ||ref||  (full vector and zeta part)."""
    d = th - ref[None]
    full = np.sqrt((d ** 2).sum(axis=(1, 2))).max() / np.linalg.norm(ref)
    z = np.sqrt((d[..., 1] ** 2).sum(axis=1)).max() / np.linalg.norm(ref[:, 1])
    return full, z


def lam_max_blocks(H):
    """lambda_max of 2x2 blocks; H (...,2,2) -> (...)."""
    a, b, d = H[..., 0, 0], H[..., 0, 1], H[..., 1, 1]
    return 0.5 * (a + d) + np.sqrt(0.25 * (a - d) ** 2 + b * b)


def default_rho(prob, graph, rho_bar=1.0):
    """Scale-free penalty: rho = rho_bar * lambda_max(H0) / (K * mean degree),
    H0 = sum_j w_j x_j x_j^T is the Hessian of the global QL loss at a perfect
    power-law fit (data independent thanks to the normalisation)."""
    H0 = (prob.w[:, None, None] * np.einsum("ja,jb->jab", prob.X, prob.X)).sum(0)
    return rho_bar * np.linalg.eigvalsh(H0).max() / (prob.K * graph.deg.mean())


def _local_exact(prob, prior, th0, b, wdiag, smooth, K, iters=50, tol=1e-12):
    """Vectorised (over nodes) damped Newton / projected Newton for
    min f_i(th) + R(th)/K + 0.5 * wdiag_i ||th||^2 - <b_i, th>."""
    x = th0.copy()
    Kn, Q = x.shape[0], x.shape[1]
    wd = wdiag[:, None]

    def obj(z):
        v = prob.node_values(z) + 0.5 * wdiag * (z ** 2).sum(axis=(1, 2)) - (b * z).sum(axis=(1, 2))
        if smooth:
            v = v + np.array([prior.value(z[i]) for i in range(Kn)]) / K
        return v

    f = obj(x)
    active = np.ones(Kn, bool)
    n_it = 0
    for it in range(iters):
        n_it = it + 1
        g = prob.node_grads(x) + wd[..., None] * x - b
        H = prob.node_hess(x).copy()
        H[..., 0, 0] += wd
        H[..., 1, 1] += wd
        a, bb, d = H[..., 0, 0], H[..., 0, 1], H[..., 1, 1]
        if smooth:
            # full Newton on zeta coupling through the Tikhonov term
            gs = np.stack([prior.grad(x[i]) for i in range(Kn)]) / K
            g = g + gs
            xn = x.copy()
            for i in np.where(active)[0]:
                Hf = np.zeros((2 * Q, 2 * Q))
                for q in range(Q):
                    Hf[2 * q:2 * q + 2, 2 * q:2 * q + 2] = H[i, q]
                idz = np.arange(Q) * 2 + 1
                Hf[np.ix_(idz, idz)] += prior.lam * prior.H / K
                xn[i] = x[i] - np.linalg.solve(Hf, g[i].ravel()).reshape(Q, 2)
        elif isinstance(prior, ConcavePrior):
            S = d - bb * bb / a
            gt = g[..., 1] - bb * g[..., 0] / a
            xn = x.copy()
            for i in np.where(active)[0]:
                zn = prior.project_zeta_weighted(x[i, :, 1] - gt[i] / S[i], S[i])
                dz = zn - x[i, :, 1]
                cn = x[i, :, 0] - g[i, :, 0] / a[i] - (bb[i] / a[i]) * dz
                xn[i] = np.stack([cn, zn], 1)
        else:
            det = a * d - bb * bb
            dc = -(d * g[..., 0] - bb * g[..., 1]) / det
            dz = -(-bb * g[..., 0] + a * g[..., 1]) / det
            xn = x + np.stack([dc, dz], -1)
        # damping (Armijo on the projection arc / Newton direction)
        fn = obj(xn)
        t = np.ones(Kn)
        bad = fn > f + 1e-12 * np.abs(f)
        while np.any(bad) and t.min() > 1e-10:
            t = np.where(bad, 0.5 * t, t)
            xt = x + t[:, None, None] * (xn - x)
            fn_t = obj(xt)
            xn = np.where(bad[:, None, None], xt, xn)
            fn = np.where(bad, fn_t, fn)
            bad = fn > f + 1e-12 * np.abs(f)
        step = np.sqrt(((xn - x) ** 2).sum(axis=(1, 2)))
        x, f = xn, fn
        active = step > tol * (1 + np.sqrt((x ** 2).sum(axis=(1, 2))))
        if not np.any(active):
            break
    return x, n_it


def pnp_mf_admm(prob, graph, prior, rho=None, rho_bar=1.0, iters=500, ref=None,
                mode="exact", tau=None, kappa=0.6, adapt=True, theta0=None, tau_exact=1e-3,
                record_every=1, tol=0.0, verbose=False):
    K = prob.K
    assert graph.K == K
    if rho is None:
        rho = default_rho(prob, graph, rho_bar)
    deg = graph.deg
    th = prob.local_ols() if theta0 is None else theta0.copy()
    phi = np.zeros_like(th)
    smooth = isinstance(prior, SmoothPrior)

    def curv(t):
        lm = lam_max_blocks(prob.node_hess(t)).max(axis=1)
        if smooth:
            lm = lm + prior.lam * np.linalg.eigvalsh(prior.H).max() / K
        return lm

    if mode == "linear":
        tau_v = kappa * curv(th) if tau is None else \
            np.broadcast_to(np.asarray(tau, dtype=float), (K,)).copy()
    hist = {"it": [], "err": [], "err_zeta": [], "cons": [], "floats": [],
            "rho": rho, "mode": mode, "inner": []}
    floats_per_it = 2.0 * graph.n_edges * th[0].size
    n_tau_updates = 0
    for k in range(iters + 1):
        if ref is not None and (k % record_every == 0 or k == iters):
            e, ez = rel_err(th, ref)
            cons = np.sqrt(((th - th.mean(0)) ** 2).sum(axis=(1, 2))).max()
            hist["it"].append(k); hist["err"].append(e); hist["err_zeta"].append(ez)
            hist["cons"].append(cons); hist["floats"].append(k * floats_per_it)
            if tol > 0 and e < tol:
                break
        if k == iters:
            break
        b = rho * graph.apply(graph.Lp, th) - phi
        if mode == "exact":
            te = tau_exact * rho
            th_new, nin = _local_exact(prob, prior, th, b + te * th,
                                       2 * rho * deg + te, smooth, K)
            hist["inner"].append(nin)
        else:
            g = prob.node_grads(th)
            if smooth:
                g = g + np.stack([prior.grad(th[i]) for i in range(K)]) / K
            tv = tau_v[:, None, None]
            u = (tv * th + b - g) / (2 * rho * deg[:, None, None] + tv)
            if smooth or prior.name == "none":
                th_new = u
            else:
                step = 1.0 / (K * (2 * rho * deg + tau_v))
                th_new = np.stack([prior.prox(u[i], step[i]) for i in range(K)])
        phi = phi + rho * graph.apply(graph.Lm, th_new)
        th = th_new
        if mode == "linear" and adapt:
            lm = kappa * curv(th)
            bump = lm > tau_v
            if np.any(bump):
                tau_v = np.where(bump, 1.5 * lm, tau_v)
                n_tau_updates += 1
    hist["n_tau_updates"] = n_tau_updates
    hist["floats_per_it"] = floats_per_it
    return th, hist
