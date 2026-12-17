"""Synthetic processes with known scaling functions zeta(q) (profile convention:
the analysed object is the profile/walk, so E|F(s)|^q ~ s^zeta(q))."""
from __future__ import annotations

import numpy as np

__all__ = ["fgn", "mrw", "binomial_cascade", "zeta_theory", "spectrum_theory"]


def _circulant_gaussian(cov_first_row, n, rng, size=1):
    """Exact Gaussian sample with stationary covariance via circulant embedding.

    For n >= 2^24 a single-precision FFT path is used to bound memory (~2 GB
    for n = 2^25); smaller sizes use double precision.
    """
    r = np.asarray(cov_first_row, dtype=float)
    if n >= 2 ** 24 and size == 1:
        import scipy.fft as sfft
        c = np.concatenate([r, r[-2:0:-1]])
        M = c.size
        lam = sfft.rfft(c).real          # c is symmetric -> real spectrum
        del c
        lam = np.sqrt(np.clip(lam, 0.0, None) / M).astype(np.float32)
        full = np.concatenate([lam, lam[-2:0:-1]])
        del lam
        z = (rng.standard_normal(M, dtype=np.float32)
             + 1j * rng.standard_normal(M, dtype=np.float32)).astype(np.complex64)
        z *= full
        del full
        y = sfft.fft(z, overwrite_x=True)
        return y.real[:n].astype(np.float64)
    m = r.size
    c = np.concatenate([r, r[-2:0:-1]])
    lam = np.fft.fft(c).real
    lam = np.clip(lam, 0.0, None)
    M = c.size
    out = []
    for _ in range(size):
        z = rng.standard_normal(M) + 1j * rng.standard_normal(M)
        y = np.fft.fft(np.sqrt(lam / M) * z)
        out.append(y.real[:n])
    return out[0] if size == 1 else np.array(out)


def fgn(N, H, rng):
    """Fractional Gaussian noise (Davies-Harte), unit variance."""
    k = np.arange(N + 1, dtype=float)
    r = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    return _circulant_gaussian(r, N, rng)


def mrw(N, lam2, rng, T=None):
    """Multifractal random walk increments (Bacry-Delour-Muzy, 2001).

    dX(t) = eps(t) exp(omega(t)),  Cov(omega(t), omega(t+tau)) =
    lam2 * log(T / (|tau| + 1)) for |tau| < T, E omega = -Var omega.
    Walk scaling: zeta(q) = (1/2 + lam2) q - lam2 q^2 / 2 (scales << T).
    """
    if T is None:
        T = N
    T = min(T, N)
    tau = np.arange(N + 1, dtype=float)
    r = np.where(tau < T, lam2 * np.log(T / (tau + 1.0)), 0.0)
    om = _circulant_gaussian(r, N, rng)
    om = om - r[0]
    eps = rng.standard_normal(N)
    return eps * np.exp(om)


def binomial_cascade(n_levels, a, rng):
    """Conservative random binomial cascade of length 2^n_levels (increments)."""
    x = np.ones(1)
    for _ in range(n_levels):
        flip = rng.random(x.size) < 0.5
        left = np.where(flip, a, 1 - a)
        x = np.stack([x * left, x * (1 - left)], axis=1).ravel()
    return x * x.size


def zeta_theory(model, qs, **kw):
    qs = np.asarray(qs, dtype=float)
    if model == "fgn":
        return kw["H"] * qs
    if model == "mrw":
        l2 = kw["lam2"]
        return (0.5 + l2) * qs - 0.5 * l2 * qs ** 2
    if model == "cascade":
        a = kw["a"]
        return 1.0 - np.log2(a ** qs + (1 - a) ** qs)
    raise ValueError(model)


def spectrum_theory(model, qs, **kw):
    """(alpha(q), D(alpha(q))) from the Legendre transform of zeta."""
    qs = np.asarray(qs, dtype=float)
    if model == "fgn":
        return np.full_like(qs, kw["H"]), np.ones_like(qs)
    if model == "mrw":
        l2 = kw["lam2"]
        al = 0.5 + l2 - l2 * qs
    elif model == "cascade":
        a = kw["a"]
        w = a ** qs * np.log2(a) + (1 - a) ** qs * np.log2(1 - a)
        al = -w / (a ** qs + (1 - a) ** qs)
    else:
        raise ValueError(model)
    z = zeta_theory(model, qs, **kw)
    return al, 1 + qs * al - z
