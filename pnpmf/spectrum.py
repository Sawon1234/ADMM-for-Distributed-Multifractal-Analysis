"""Legendre spectrum from an estimated scaling function zeta(q)."""
from __future__ import annotations

import numpy as np

__all__ = ["legendre", "width"]


def legendre(qs, zeta):
    """alpha(q) = zeta'(q) (finite differences on qs U {0}, zeta(0)=0) and
    D(alpha) = 1 + q alpha - zeta(q).  Returns arrays ordered like ``qs``."""
    qs = np.asarray(qs, dtype=float)
    G = np.unique(np.concatenate([qs, [0.0]]))
    z = np.zeros(G.size)
    pos = np.array([np.argmin(np.abs(G - q)) for q in qs])
    z[pos] = zeta
    al = np.gradient(z, G)
    al_q = al[pos]
    return al_q, 1.0 + qs * al_q - zeta


def width(qs, zeta):
    a, _ = legendre(qs, zeta)
    return float(a.max() - a.min())
