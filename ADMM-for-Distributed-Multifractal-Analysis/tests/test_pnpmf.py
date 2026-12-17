"""Fast unit tests (run with `pytest -q`)."""
import numpy as np
import pytest

from pnpmf.wavelets import daubechies, qmf
from pnpmf.frontends import make_frontend
from pnpmf.partition import distributed_stats, central_stats, pool
from pnpmf.synth import mrw, fgn, binomial_cascade, zeta_theory
from pnpmf.ql import build_problem
from pnpmf.priors import NoPrior, ConcavePrior, SmoothPrior, is_concave
from pnpmf.solvers import central_solve
from pnpmf.graphs import make_graph
from pnpmf.admm import pnp_mf_admm
from pnpmf.baselines import css, naive
from pnpmf.spectrum import legendre

QS = np.array([-3, -2, -1, -0.5, 0.5, 1, 2, 3.0])
SC = np.unique(np.geomspace(16, 1024, 8).astype(int))


@pytest.fixture(scope="module")
def series():
    return mrw(2 ** 16, 0.04, np.random.default_rng(0))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_daubechies_orthonormal_and_moments(n):
    h = daubechies(n)
    g = qmf(h)
    assert np.isclose(h @ h, 1.0)
    for k in range(1, n):
        assert abs(h[2 * k:] @ h[:-2 * k]) < 1e-12
    for p in range(n):
        assert abs(np.sum(g * np.arange(g.size) ** p)) < 1e-8


@pytest.mark.parametrize("name", ["MFDFA1", "MFDFA2", "MFDMA0", "MFDMA0.5", "MODWTSF", "WL", "CWT"])
def test_exact_decomposition_with_halo(series, name):
    fe = make_frontend(name, SC, j1=4, j2=10, a_min=8, a_max=256, n_scales=8)
    qs = QS if fe.q_negative_ok else QS[QS > 0]
    lc, nc = central_stats(series, fe, qs)
    ld, nd, _ = distributed_stats(series, 8, fe, qs, halo=True)
    lp, npool = pool(ld, nd)
    assert np.array_equal(npool, nc)
    fin = np.isfinite(lc)
    assert np.max(np.abs(lp[fin] - lc[fin])) < 1e-6
    ld2, nd2, _ = distributed_stats(series, 8, fe, qs, halo=False)
    assert pool(ld2, nd2)[1].sum() < nc.sum()        # terms are lost without halo


def test_bivariate_exact(series):
    y = series + np.random.default_rng(1).standard_normal(series.size)
    fe = make_frontend("MFDXA1", SC)
    lc, nc = central_stats((series, y), fe, QS)
    ld, nd, _ = distributed_stats((series, y), 8, fe, QS)
    lp, npool = pool(ld, nd)
    assert np.max(np.abs(lp - lc)) < 1e-6 and np.array_equal(npool, nc)


def test_ql_close_to_ols_and_scaling(series):
    fe = make_frontend("MFDFA1", SC)
    ld, nd, _ = distributed_stats(series, 8, fe, QS)
    p = build_problem(ld, nd, fe, QS, series.size)
    th = central_solve(p, NoPrior())
    assert np.max(np.abs(p.grad(th))) < 1e-8
    lp, npool = pool(ld, nd)
    y = (lp - np.log(npool)) / np.log(2)
    z_ols = np.polyfit(p.ell, y.T, 1)[0]
    assert np.max(np.abs(th[:, 1] - z_ols)) < 1e-2
    assert np.max(np.abs(th[:, 1] - zeta_theory("mrw", QS, lam2=0.04))) < 0.25


def test_concave_projection():
    pr = ConcavePrior(QS)
    z = np.random.default_rng(3).standard_normal(QS.size)
    zp = pr.project_zeta(z)
    assert is_concave(QS, zp)
    assert np.allclose(pr.project_zeta(zp), zp, atol=1e-10)          # idempotent
    zc = 0.6 * QS - 0.05 * QS ** 2
    assert np.allclose(pr.project_zeta(zc), zc, atol=1e-10)          # fixes concave points


@pytest.mark.parametrize("mode", ["exact", "linear"])
@pytest.mark.parametrize("prior_name", ["none", "concave", "smooth"])
def test_admm_reaches_centralized(series, mode, prior_name):
    fe = make_frontend("MFDFA1", SC)
    ld, nd, _ = distributed_stats(series, 16, fe, QS)
    p = build_problem(ld, nd, fe, QS, series.size)
    prior = {"none": NoPrior(), "concave": ConcavePrior(QS), "smooth": SmoothPrior(QS, 0.1)}[prior_name]
    ref = central_solve(p, prior)
    g = make_graph("rgg", 16, seed=0)
    th, h = pnp_mf_admm(p, g, prior, iters=1500, ref=ref, mode=mode, record_every=50)
    assert h["err"][-1] < 1e-6


def test_css_and_naive(series):
    fe = make_frontend("MFDFA1", SC)
    ld, nd, _ = distributed_stats(series, 16, fe, QS)
    p = build_problem(ld, nd, fe, QS, series.size)
    ref = central_solve(p, NoPrior())
    h = css(p, make_graph("complete", 16), NoPrior(), ref, iters=5, checkpoints=[5])
    assert h["err"][-1] < 1e-8                  # complete graph: exact after one step
    assert np.linalg.norm(naive(p) - ref) > 1e-4


def test_legendre_monofractal():
    a, D = legendre(QS, 0.7 * QS)
    assert np.allclose(a, 0.7) and np.allclose(D, 1.0)
