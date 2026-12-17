"""Centralized reference solvers (used only to measure optimization error).

* NoPrior / SmoothPrior: damped Newton on F(theta) (+ R), exact gradient,
  exact block Hessian.
* ConcavePrior: variable-metric projected Newton: the per-q Schur complements
  of the Hessian give a diagonal metric on zeta, the intercepts are minimised
  in closed form, and an Armijo search on the projection arc ensures descent.
"""
from __future__ import annotations

import numpy as np

from .priors import ConcavePrior, SmoothPrior, NoPrior

__all__ = ["central_solve"]


def _F(prob, prior, th):
    v = prob.value(th)
    if isinstance(prior, SmoothPrior):
        v += prior.value(th)
    return v


def _G(prob, prior, th):
    g = prob.grad(th)
    if isinstance(prior, SmoothPrior):
        g = g + prior.grad(th)
    return g


def _full_hess(prob, prior, th):
    Q = prob.Q
    Hb = prob.hess(th)
    H = np.zeros((2 * Q, 2 * Q))
    for q in range(Q):
        H[2 * q:2 * q + 2, 2 * q:2 * q + 2] = Hb[q]
    if isinstance(prior, SmoothPrior):
        idx = np.arange(Q) * 2 + 1
        H[np.ix_(idx, idx)] += prior.lam * prior.H
    return H


def central_solve(prob, prior=None, x0=None, iters=200, tol=1e-14):
    prior = NoPrior() if prior is None else prior
    x = prob.local_ols().mean(0) if x0 is None else x0.copy()
    if isinstance(prior, ConcavePrior):
        return _projected_newton(prob, prior, prior.prox(x), iters, tol)
    f = _F(prob, prior, x)
    for _ in range(iters):
        g = _G(prob, prior, x).ravel()
        H = _full_hess(prob, prior, x)
        d = -np.linalg.solve(H, g).reshape(x.shape)
        t = 1.0
        while True:
            xn = x + t * d
            fn = _F(prob, prior, xn)
            if fn <= f + 1e-4 * t * np.dot(g, d.ravel()) or t < 1e-12:
                break
            t *= 0.5
        x, f = xn, fn
        if np.linalg.norm(t * d) <= tol * max(1.0, np.linalg.norm(x)):
            break
    return x


def _projected_newton(prob, prior, x, iters, tol):
    f = _F(prob, prior, x)
    for _ in range(iters):
        g = _G(prob, prior, x)
        Hb = prob.hess(x)
        a, b, d = Hb[:, 0, 0], Hb[:, 0, 1], Hb[:, 1, 1]
        S = d - b * b / a
        gt = g[:, 1] - b * g[:, 0] / a
        t = 1.0
        while True:
            zt = x[:, 1] - t * gt / S
            zn = prior.project_zeta_weighted(zt, S)
            dz = zn - x[:, 1]
            cn = x[:, 0] - t * g[:, 0] / a - (b / a) * dz
            xn = np.stack([cn, zn], 1)
            fn = _F(prob, prior, xn)
            dec = np.sum(g * (xn - x))
            if fn <= f + 1e-4 * dec or t < 1e-12:
                break
            t *= 0.5
        step = np.linalg.norm(xn - x)
        x, f = xn, fn
        if step <= tol * max(1.0, np.linalg.norm(x)):
            break
    return x
