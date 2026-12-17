"""Plug-in multifractal front-ends.

Every front-end maps a (block of a) profile to a list of positive *terms*
``T_v(s)`` per scale ``s``; the q-th order partition function is
``M(q, s) = sum_v T_v(s)^(p*q)`` (``p = 1/2`` for squared fluctuations,
``p = 1`` for wavelet magnitudes).  All front-ends are *s-local* on a *global
anchor grid* (Assumption 1 of the paper): every term is attached to a global
anchor index and depends only on the profile inside a window of bounded length
around that anchor.  A node that owns anchors in ``[own_start, own_end)`` and
holds the profile on ``[ext_start, ext_start+len(Y))`` therefore reproduces
exactly the centralized terms for its anchors, provided its halo is large
enough (``halo()``).  Anchors whose window is not covered are skipped, which is
the "no-halo" setting analysed in Proposition 1.

Implemented front-ends (cf. Ihlen's toolbox list):
  MFDFA(m)        multifractal DFA, polynomial detrending of order m, 2N_s segments
  MFDMA(theta)    multifractal detrending moving average (backward theta=0,
                  centred theta=0.5)
  MODWTSF(nvm)    structure functions of non-circular MODWT coefficients (q>0)
  WaveletLeaders  wavelet leaders built from MODWT coefficients
  CWTMax          CWT (Mexican hat) modulus-maxima partition function with
                  supremum over finer scales (WTMM-type)
  MFDXA(m)        bivariate multifractal detrended cross-correlation analysis
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import fftconvolve

from .wavelets import modwt_levels

__all__ = ["MFDFA", "MFDMA", "MODWTSF", "WaveletLeaders", "CWTMax", "MFDXA",
           "make_frontend", "FRONTENDS"]


def _anchor_range(first, step, count, lo, hi):
    """Indices v in [0,count) with lo <= first + v*step < hi."""
    if count <= 0 or hi <= lo:
        return 0, 0
    v0 = max(0, -(-(lo - first) // step))
    v1 = min(count, -(-(hi - first) // step))
    return v0, max(v0, v1)


class FrontEnd:
    name = "base"
    p = 1.0
    bivariate = False
    q_negative_ok = True

    def __init__(self, scales):
        self.scales = np.asarray(scales)

    def halo(self):
        raise NotImplementedError

    def terms(self, Y, e0, a, b, N):
        raise NotImplementedError

    def expected_counts(self, N):
        return N / self.scales.astype(float)

    def describe(self):
        return self.name


# --------------------------------------------------------------------- MFDFA
class MFDFA(FrontEnd):
    p = 0.5

    def __init__(self, scales, order=1):
        super().__init__(np.asarray(scales, dtype=int))
        self.order = int(order)
        self.name = f"MFDFA{self.order}"
        self._basis = {}

    def _Q1(self, s):
        if s not in self._basis:
            t = (np.arange(s) - (s - 1) / 2.0) / s
            V = np.vander(t, self.order + 1, increasing=True)
            Q, _ = np.linalg.qr(V)
            self._basis[s] = Q[:, 1:]
        return self._basis[s]

    def halo(self):
        return 0, int(self.scales.max())

    def expected_counts(self, N):
        return np.array([2 * (N // int(s)) for s in self.scales], dtype=float)

    def _fluct(self, Y, e0, first, s, count, a, b, e1):
        lo = max(a, e0)
        hi = min(b, e1 - s + 1)
        v0, v1 = _anchor_range(first, s, count, lo, hi)
        n = v1 - v0
        if n <= 0:
            return np.zeros(0)
        i0 = first + v0 * s - e0
        seg = Y[i0: i0 + n * s].reshape(n, s)
        seg = seg - seg.mean(axis=1, keepdims=True)
        Q1 = self._Q1(s)
        proj = seg @ Q1
        F2 = (np.einsum("ij,ij->i", seg, seg) - np.einsum("ij,ij->i", proj, proj)) / s
        return F2

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y.size
        out = []
        for s in self.scales:
            s = int(s)
            cnt = N // s
            fw = self._fluct(Y, e0, 0, s, cnt, a, b, e1)
            bw = self._fluct(Y, e0, N % s, s, cnt, a, b, e1)
            out.append(np.concatenate([fw, bw]))
        return out


# --------------------------------------------------------------------- MFDXA
class MFDXA(MFDFA):
    bivariate = True

    def __init__(self, scales, order=1):
        super().__init__(scales, order)
        self.name = f"MFDXA{self.order}"

    def _cross(self, Y, e0, first, s, count, a, b, e1):
        Yx, Yy = Y
        lo = max(a, e0)
        hi = min(b, e1 - s + 1)
        v0, v1 = _anchor_range(first, s, count, lo, hi)
        n = v1 - v0
        if n <= 0:
            return np.zeros(0)
        i0 = first + v0 * s - e0
        sx = Yx[i0: i0 + n * s].reshape(n, s)
        sy = Yy[i0: i0 + n * s].reshape(n, s)
        sx = sx - sx.mean(axis=1, keepdims=True)
        sy = sy - sy.mean(axis=1, keepdims=True)
        Q1 = self._Q1(s)
        px, py = sx @ Q1, sy @ Q1
        F = (np.einsum("ij,ij->i", sx, sy) - np.einsum("ij,ij->i", px, py)) / s
        return np.abs(F)

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y[0].size
        out = []
        for s in self.scales:
            s = int(s)
            cnt = N // s
            fw = self._cross(Y, e0, 0, s, cnt, a, b, e1)
            bw = self._cross(Y, e0, N % s, s, cnt, a, b, e1)
            out.append(np.concatenate([fw, bw]))
        return out


# --------------------------------------------------------------------- MFDMA
class MFDMA(FrontEnd):
    p = 0.5

    def __init__(self, scales, theta=0.0):
        super().__init__(np.asarray(scales, dtype=int))
        self.theta = float(theta)
        self.name = f"MFDMA({self.theta:g})"

    def _c(self, n):
        return int(np.floor((n - 1) * self.theta))

    def halo(self):
        n = int(self.scales.max())
        return n - 1, n - 1 + self._c(n)

    def expected_counts(self, N):
        return np.array([(N - int(n) + 1) // int(n) for n in self.scales], dtype=float)

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y.size
        C = np.concatenate([[0.0], np.cumsum(Y)])
        out = []
        for n in self.scales:
            n = int(n)
            c = self._c(n)
            first = n - 1 - c
            count = (N - n + 1) // n
            lo = max(a, e0 + (n - 1 - c))
            hi = min(b, e1 - (n - 1 + c))
            v0, v1 = _anchor_range(first, n, count, lo, hi)
            m = v1 - v0
            if m <= 0:
                out.append(np.zeros(0))
                continue
            t0 = first + v0 * n
            t = np.arange(t0, t0 + m * n) - e0
            ma = (C[t + c + 1] - C[t - (n - 1 - c)]) / n
            eps = (Y[t] - ma).reshape(m, n)
            out.append(np.einsum("ij,ij->i", eps, eps) / n)
        return out


# ------------------------------------------------------------ wavelet based
class _WaveletBase(FrontEnd):
    p = 1.0

    def __init__(self, j1=3, j2=10, n_vm=3):
        self.j1, self.j2, self.n_vm = int(j1), int(j2), int(n_vm)
        super().__init__(2 ** np.arange(self.j1, self.j2 + 1))
        self.L = 2 * self.n_vm

    def Lj(self, j):
        return (2 ** j - 1) * (self.L - 1) + 1


class MODWTSF(_WaveletBase):
    q_negative_ok = False

    def __init__(self, j1=3, j2=10, n_vm=3):
        super().__init__(j1, j2, n_vm)
        self.name = f"MODWT-SF(db{self.n_vm})"

    def halo(self):
        return self.Lj(self.j2) - 1, 0

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y.size
        W, first = modwt_levels(Y, self.j2, self.n_vm)
        out = []
        for j in range(self.j1, self.j2 + 1):
            step = 2 ** j
            lo = max(a, e0 + first[j - 1])
            hi = min(b, e1)
            v0, v1 = _anchor_range(0, step, N // step + 1, lo, hi)
            if v1 <= v0:
                out.append(np.zeros(0))
                continue
            t = np.arange(v0, v1) * step
            vals = np.abs(W[j - 1][t - e0 - first[j - 1]])
            out.append(vals[vals > 0])
        return out


class WaveletLeaders(_WaveletBase):
    def __init__(self, j1=3, j2=10, n_vm=3):
        super().__init__(j1, j2, n_vm)
        self.name = f"WL(db{self.n_vm})"

    def w(self, j):
        return 3 * 2 ** (j - 1)

    def halo(self):
        return self.Lj(self.j2) - 1 + self.w(self.j2), self.w(self.j2)

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y.size
        W, first = modwt_levels(Y, self.j2, self.n_vm)
        out = []
        A = None
        for j in range(1, self.j2 + 1):
            # A_j(t) = max_{j'<=j} |W_j'(t)| on the support where level j is valid
            f = first[j - 1]
            cur = np.abs(W[j - 1])
            if A is None:
                A = cur
            else:
                A = np.maximum(A[f - first[j - 2]:], cur)
            if j < self.j1:
                continue
            step = 2 ** j
            wj = self.w(j)
            if A.size == 0:
                out.append(np.zeros(0))
                continue
            Lmax = maximum_filter1d(A, size=2 * wj + 1, mode="nearest")
            lo = max(a, e0 + f + wj)
            hi = min(b, e1 - wj)
            v0, v1 = _anchor_range(0, step, N // step + 1, lo, hi)
            if v1 <= v0:
                out.append(np.zeros(0))
                continue
            t = np.arange(v0, v1) * step
            vals = Lmax[t - e0 - f]
            out.append(vals[vals > 0])
        return out


# --------------------------------------------------------------------- CWT
class CWTMax(FrontEnd):
    p = 1.0

    def __init__(self, scales=None, a_min=4.0, a_max=512.0, n_scales=13):
        if scales is None:
            scales = np.geomspace(a_min, a_max, n_scales)
        super().__init__(np.asarray(scales, dtype=float))
        self.hw = np.ceil(5 * self.scales).astype(int)
        self.name = "CWT-max(MexH)"
        self._k = {}

    def kernel(self, j):
        if j not in self._k:
            a, h = self.scales[j], self.hw[j]
            u = np.arange(-h, h + 1) / a
            k = (1 - u ** 2) * np.exp(-u ** 2 / 2) / a
            # exact zero mean: constants (profile offsets) are annihilated
            self._k[j] = k - k.mean()
        return self._k[j]

    def win(self, j):
        return int(np.ceil(self.scales[j]))

    def halo(self):
        h = int(self.hw.max()) + 1 + self.win(self.scales.size - 1)
        return h, h

    def expected_counts(self, N):
        return N / self.scales

    def terms(self, Y, e0, a, b, N):
        e1 = e0 + Y.size
        out = []
        S = None
        for j in range(self.scales.size):
            h = int(self.hw[j])
            if Y.size < 2 * h + 3:
                out.append(np.zeros(0))
                continue
            Wj = np.abs(fftconvolve(Y, self.kernel(j), mode="valid"))  # t = e0+h+k
            if S is None:
                S = Wj
                Sh = h
            else:
                S = np.maximum(S[h - Sh: h - Sh + Wj.size], Wj)
                Sh = h
            w = self.win(j)
            lo = max(a, e0 + h + 1 + w)
            hi = min(b, e1 - h - 1 - w)
            if hi <= lo:
                out.append(np.zeros(0))
                continue
            Smax = maximum_filter1d(S, size=2 * w + 1, mode="nearest")
            k = np.arange(lo, hi) - (e0 + h)
            c, l, r = Wj[k], Wj[k - 1], Wj[k + 1]
            ismax = (c > l) & (c >= r)
            vals = Smax[k[ismax]]
            out.append(vals[vals > 0])
        return out


FRONTENDS = {
    "MFDFA1": lambda sc: MFDFA(sc, 1),
    "MFDFA2": lambda sc: MFDFA(sc, 2),
    "MFDMA0": lambda sc: MFDMA(sc, 0.0),
    "MFDMA0.5": lambda sc: MFDMA(sc, 0.5),
}


def make_frontend(name, scales=None, j1=3, j2=10, n_vm=3, **kw):
    """Factory: name in {MFDFA1, MFDFA2, MFDMA0, MFDMA0.5, MODWTSF, WL, CWT, MFDXA1}."""
    if name in FRONTENDS:
        return FRONTENDS[name](scales)
    if name == "MFDXA1":
        return MFDXA(scales, 1)
    if name == "MODWTSF":
        return MODWTSF(j1, j2, n_vm)
    if name == "WL":
        return WaveletLeaders(j1, j2, n_vm)
    if name == "CWT":
        return CWTMax(**kw)
    raise ValueError(name)
