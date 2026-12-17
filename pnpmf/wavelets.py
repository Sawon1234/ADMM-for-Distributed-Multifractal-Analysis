"""Orthonormal Daubechies filters and the MODWT pyramid on a global time grid.

The filters are computed by spectral factorisation, so no external wavelet
package is needed.  ``daubechies(N)`` returns the length-2N scaling filter with
N vanishing moments (N=1 is Haar), normalised so that sum(h) = sqrt(2).
"""
from __future__ import annotations

import numpy as np
from math import comb

__all__ = ["daubechies", "qmf", "modwt_levels"]


def daubechies(n_vm: int) -> np.ndarray:
    """Minimum-phase Daubechies scaling filter with ``n_vm`` vanishing moments."""
    if n_vm < 1:
        raise ValueError("n_vm must be >= 1")
    if n_vm == 1:
        return np.array([1.0, 1.0]) / np.sqrt(2.0)
    N = n_vm
    # P(y) = sum_{k<N} C(N-1+k, k) y^k with y = sin^2(w/2) = (2 - z - 1/z)/4.
    # Build the Laurent polynomial in z of degree 2(N-1) and take the roots
    # inside the unit circle (minimum phase).
    poly = np.zeros(2 * N - 1)
    base = np.array([-0.25, 0.5, -0.25])  # (2 - z - z^-1)/4, coeffs of z^1,z^0,z^-1
    acc = np.array([1.0])
    for k in range(N):
        coef = comb(N - 1 + k, k)
        term = coef * acc
        pad = (2 * N - 1 - term.size) // 2
        poly[pad: pad + term.size] += term
        acc = np.convolve(acc, base)
    roots = np.roots(poly)
    inside = roots[np.abs(roots) < 1.0]
    inside = inside[np.argsort(np.abs(inside))][: N - 1]
    h = np.array([1.0])
    for _ in range(N):
        h = np.convolve(h, [1.0, 1.0])
    for r in inside:
        h = np.convolve(h, [1.0, -r])
    h = np.real(h)
    h = h * np.sqrt(2.0) / h.sum()
    return h


def qmf(h: np.ndarray) -> np.ndarray:
    """Wavelet (high-pass) filter g_l = (-1)^l h_{L-1-l}."""
    L = h.size
    return np.array([(-1) ** l * h[L - 1 - l] for l in range(L)])


def _dilate(f: np.ndarray, step: int) -> np.ndarray:
    if step == 1:
        return f.copy()
    out = np.zeros((f.size - 1) * step + 1)
    out[::step] = f
    return out


def modwt_levels(y: np.ndarray, J: int, n_vm: int = 3):
    """Non-circular MODWT wavelet coefficients of ``y`` for levels 1..J.

    Returns a list ``W`` where ``W[j-1]`` holds the *valid* level-j
    coefficients and ``first[j-1]`` the index (relative to ``y``) of the sample
    at which the first valid coefficient ends, i.e. ``W[j-1][k]`` depends on
    ``y[first+k-L_j+1 : first+k+1]`` only.  Coefficients are L1-normalised
    (MODWT filters h/sqrt(2) per stage), so for a self-similar profile with
    exponent H their magnitude scales as 2^{jH}.
    """
    h = daubechies(n_vm) / np.sqrt(2.0)
    g = qmf(daubechies(n_vm)) / np.sqrt(2.0)
    V = np.asarray(y, dtype=float)
    off = 0
    W, first = [], []
    for j in range(1, J + 1):
        step = 2 ** (j - 1)
        gu, hu = _dilate(g, step), _dilate(h, step)
        if V.size < gu.size:
            W.append(np.zeros(0))
            first.append(off + gu.size - 1)
            V = np.zeros(0)
            continue
        Wj = np.convolve(V, gu, mode="valid")
        Vj = np.convolve(V, hu, mode="valid")
        off = off + gu.size - 1
        W.append(Wj)
        first.append(off)
        V = Vj
    return W, first
