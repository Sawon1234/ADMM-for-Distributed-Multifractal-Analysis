"""Block partitioning, halo exchange and local sufficient statistics.

A long series x[0..N) is split into K contiguous blocks.  Node i owns the
anchors in [a_i, b_i) and, with halo exchange, additionally receives
``halo()`` samples from its time-neighbours.  The only global scalars it needs
are N and the global mean (one scalar average consensus).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

__all__ = ["block_bounds", "log_moments", "node_stats", "distributed_stats",
           "central_stats", "NodeStats"]


def block_bounds(N, K, lengths=None):
    if lengths is not None:
        e = np.concatenate([[0], np.cumsum(lengths)])
        assert e[-1] == N
        return e[:-1].astype(int), e[1:].astype(int)
    e = np.round(np.linspace(0, N, K + 1)).astype(int)
    return e[:-1], e[1:]


def log_moments(terms, qs, p, floor=0.0):
    """log sum_v T_v^(p q) for every q (rows) and scale (columns).

    Terms with T^p <= floor are treated as zero and discarded.  ``floor`` is a
    resolution threshold proportional to the global standard deviation (one
    scalar consensus), so that segments that are exactly polynomial in exact
    arithmetic (e.g. runs of zero returns in quantized prices) are discarded
    identically by every node instead of contributing round-off.
    """
    qs = np.asarray(qs, dtype=float)
    Q, J = qs.size, len(terms)
    logM = np.full((Q, J), -np.inf)
    n = np.zeros(J)
    tfloor = floor ** (1.0 / p) if floor > 0 else 0.0
    for j, T in enumerate(terms):
        T = T[T > tfloor]
        n[j] = T.size
        if T.size == 0:
            continue
        L = np.log(T) * p
        for k, q in enumerate(qs):
            logM[k, j] = logsumexp(q * L)
    return logM, n


class NodeStats:
    """Sufficient statistics of one node: log-moments (Q x J) and counts (J)."""

    def __init__(self, logM, n):
        self.logM, self.n = logM, n


def _profile(seg, mean):
    return np.cumsum(seg - mean)


REL_FLOOR = 1e-6


def node_stats(x, mean, N, a, b, fe, qs, halo=True, sd=0.0):
    """Statistics of the node owning anchors [a,b).

    ``x`` is the full series (only the slice [e0,e1) is read; in a real
    deployment the node holds [a,b) and receives the halo from neighbours).
    For bivariate front-ends ``x`` and ``mean`` are pairs.
    """
    hl, hr = fe.halo() if halo else (0, 0)
    e0, e1 = max(0, a - hl), min(N, b + hr)
    if fe.bivariate:
        Y = (_profile(x[0][e0:e1], mean[0]), _profile(x[1][e0:e1], mean[1]))
    else:
        Y = _profile(x[e0:e1], mean)
    T = fe.terms(Y, e0, a, b, N)
    logM, n = log_moments(T, qs, fe.p, floor=REL_FLOOR * sd)
    return NodeStats(logM, n)


def distributed_stats(x, K, fe, qs, halo=True, lengths=None):
    """Stack node statistics: returns logM (K,Q,J), n (K,J), bounds."""
    N, mean, sd = _globals(x, fe)
    A, B = block_bounds(N, K, lengths)
    S = [node_stats(x, mean, N, a, b, fe, qs, halo, sd) for a, b in zip(A, B)]
    logM = np.stack([s.logM for s in S])
    n = np.stack([s.n for s in S])
    return logM, n, (A, B)


def _globals(x, fe):
    """N, mean and std: scalar average consensus on (sum, sum of squares, N_i)."""
    if fe.bivariate:
        return x[0].size, (x[0].mean(), x[1].mean()), float(np.sqrt(x[0].std() * x[1].std()))
    return x.size, x.mean(), float(x.std())


def central_stats(x, fe, qs):
    N, mean, sd = _globals(x, fe)
    s = node_stats(x, mean, N, 0, N, fe, qs, halo=False, sd=sd)
    return s.logM, s.n


def pool(logM, n):
    """Exact pooling of node statistics (what consensus on statistics computes)."""
    return logsumexp(logM, axis=0), n.sum(axis=0)
