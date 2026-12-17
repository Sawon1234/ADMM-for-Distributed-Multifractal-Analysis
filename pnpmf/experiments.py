"""All experiments of the paper.  Each ``run_*`` function returns a JSON-able
dict and is deterministic given its seed.  ``python -m pnpmf.experiments NAME``
runs one experiment and stores ``results/NAME.json``.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from .frontends import make_frontend
from .partition import distributed_stats, central_stats, pool, block_bounds
from .synth import fgn, mrw, binomial_cascade, zeta_theory, spectrum_theory
from .ql import build_problem
from .priors import NoPrior, ConcavePrior, SmoothPrior, DenoiserPrior, is_concave
from .solvers import central_solve
from .graphs import make_graph
from .admm import pnp_mf_admm, rel_err, default_rho
from .baselines import css, naive, dgd, pg_extra
from .spectrum import legendre, width

RESULTS = os.environ.get("PNPMF_RESULTS", "results")

QS = np.array([q for q in np.arange(-5, 5.01, 0.5) if q != 0])
QS_POS = QS[QS > 0]
MODELS = {"cascade": dict(a=0.7), "mrw": dict(lam2=0.04), "fgn": dict(H=0.7)}


def synth(model, N, rng):
    if model == "cascade":
        return binomial_cascade(int(np.log2(N)), MODELS["cascade"]["a"], rng)
    if model == "mrw":
        return mrw(N, MODELS["mrw"]["lam2"], rng)
    if model == "fgn":
        return fgn(N, MODELS["fgn"]["H"], rng)
    raise ValueError(model)


def zth(model, qs=QS):
    return zeta_theory(model, qs, **MODELS[model])


def dfa_scales(smin=16, smax=4096, J=14):
    return np.unique(np.geomspace(smin, smax, J).astype(int))


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return obj


def load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ E1
def frontend_suite(N, j1=4, j2=12):
    sc = dfa_scales(16, 2 ** j2, 14)
    return {
        "MFDFA1": make_frontend("MFDFA1", sc),
        "MFDFA2": make_frontend("MFDFA2", sc),
        "MFDMA0": make_frontend("MFDMA0", sc),
        "MFDMA0.5": make_frontend("MFDMA0.5", sc),
        "MODWT-SF": make_frontend("MODWTSF", j1=j1, j2=j2, n_vm=3),
        "WL": make_frontend("WL", j1=j1, j2=j2, n_vm=3),
        "CWT-max": make_frontend("CWT", a_min=8, a_max=2 ** (j2 - 2), n_scales=12),
        "MFDXA1": make_frontend("MFDXA1", sc),
    }


def run_exactness(N=2 ** 20, Ks=(16, 128), seed=1):
    """Table: exact pooling with halo, boundary loss without halo, timings."""
    rng = np.random.default_rng(seed)
    x = mrw(N, 0.04, rng)
    # bivariate pair: two MRWs sharing the log-volatility process
    z = rng.standard_normal(N)
    y = 0.6 * x / np.std(x) + 0.8 * z * np.abs(x) / np.std(x)
    out = {"N": N, "Ks": list(Ks), "rows": []}
    for name, fe in frontend_suite(N).items():
        qs = QS_POS if not fe.q_negative_ok else QS
        sig = (x, y) if fe.bivariate else x
        t0 = time.time(); lc, nc = central_stats(sig, fe, qs); tc = time.time() - t0
        pc = build_problem(lc, nc, fe, qs, N)
        thc = central_solve(pc, ConcavePrior(qs))
        hl, hr = fe.halo()
        row = {"frontend": name, "t_central": tc, "halo": hl + hr, "J": int(fe.scales.size),
               "q_range": [float(qs.min()), float(qs.max())]}
        for K in Ks:
            t0 = time.time()
            ld, nd, _ = distributed_stats(sig, K, fe, qs, halo=True)
            td = (time.time() - t0) / K
            lp, npool = pool(ld, nd)
            fin = np.isfinite(lc)
            rel = float(np.max(np.abs(lp[fin] - lc[fin])))
            dcount = float(np.max(np.abs(npool - nc)))
            ld2, nd2, _ = distributed_stats(sig, K, fe, qs, halo=False)
            lp2, np2 = pool(ld2, nd2)
            lost = float(1 - np2.sum() / nc.sum())
            ok = np2 > 0
            p2 = build_problem(ld2, nd2, fe, qs, N)
            # no-halo estimate (scales that lost all terms are dropped)
            if np.all(ok):
                th2 = central_solve(p2, ConcavePrior(qs))
                dz_nohalo = float(np.max(np.abs(th2[:, 1] - thc[:, 1])))
            else:
                dz_nohalo = float("nan")
            # decentralized ADMM on the halo statistics (RGG graph)
            pd = build_problem(ld, nd, fe, qs, N)
            g = make_graph("rgg", K, seed=seed)
            th, h = pnp_mf_admm(pd, g, ConcavePrior(qs), iters=3000, ref=thc, record_every=10, tol=1e-10)
            row[f"K{K}"] = {"dlogM": rel, "dcount": dcount, "lost_frac": lost,
                            "dzeta_nohalo": dz_nohalo, "t_node": td,
                            "admm_err": float(h["err"][-1]), "admm_iters": int(h["it"][-1]),
                            "halo_over_block": (hl + hr) / (N / K)}
        out["rows"].append(row)
        print(name, {k: v for k, v in row.items() if k.startswith("K")}, flush=True)
    return save("exactness", out)


# ------------------------------------------------------------------ E4
def run_naive_bias(N=2 ** 22, Ks=(1, 4, 16, 64, 256, 1024), R=16, seed=10,
                   models=("cascade", "mrw", "fgn")):
    """Bias of naive averaging vs exact (= centralized) distributed estimation."""
    sc = dfa_scales(16, 1024, 12)
    fe = make_frontend("MFDFA1", sc)
    out = {"N": N, "Ks": list(Ks), "R": R, "qs": QS, "scales": sc, "models": {}}
    for model in models:
        zt = zth(model)
        ex, nv, wex, wnv = [], {K: [] for K in Ks}, [], {K: [] for K in Ks}
        for r in range(R):
            rng = np.random.default_rng(seed + 1000 * r + {"cascade": 0, "mrw": 1, "fgn": 2}[model])
            x = synth(model, N, rng)
            for K in Ks:
                ld, nd, _ = distributed_stats(x, K, fe, QS)
                p = build_problem(ld, nd, fe, QS, N)
                if K == Ks[0]:
                    th = central_solve(p, NoPrior())
                    ex.append(th[:, 1] - zt); wex.append(width(QS, th[:, 1]))
                thn = naive(p)
                nv[K].append(thn[:, 1] - zt); wnv[K].append(width(QS, thn[:, 1]))
            print(model, r, flush=True)
        ex = np.array(ex)
        out["models"][model] = {
            "zeta_theory": zt, "width_theory": width(QS, zt),
            "exact_bias": ex.mean(0), "exact_rmse": np.sqrt((ex ** 2).mean(0)),
            "exact_width": [float(np.mean(wex)), float(np.std(wex))],
            "naive_bias": {str(K): np.array(nv[K]).mean(0) for K in Ks},
            "naive_rmse": {str(K): np.sqrt((np.array(nv[K]) ** 2).mean(0)) for K in Ks},
            "naive_width": {str(K): [float(np.mean(wnv[K])), float(np.std(wnv[K]))] for K in Ks},
        }
    return save("naive_bias", out)


# ------------------------------------------------------------------ E2
def _stats_for(model, N, K, seed, fe=None, qs=QS):
    rng = np.random.default_rng(seed)
    x = synth(model, N, rng)
    fe = fe or make_frontend("MFDFA1", dfa_scales(16, 4096, 14))
    ld, nd, _ = distributed_stats(x, K, fe, qs)
    return build_problem(ld, nd, fe, qs, N), fe


def run_convergence(N=2 ** 22, K=64, seed=3, graphs=("ring", "rgg"), models=("mrw", "cascade"),
                    iters=2000):
    out = {"N": N, "K": K, "runs": {}}
    for model in models:
        prob, fe = _stats_for(model, N, K, seed)
        prior = ConcavePrior(QS)
        ref = central_solve(prob, prior)
        nv = naive(prob)
        e_naive = float(np.linalg.norm(nv - ref) / np.linalg.norm(ref))
        for gk in graphs:
            g = make_graph(gk, K, seed=seed)
            key = f"{model}-{gk}"
            res = {"lam2": g.lam2, "edges": g.n_edges, "naive_err": e_naive}
            t0 = time.time()
            _, h = pnp_mf_admm(prob, g, prior, iters=iters, ref=ref, record_every=5, tol=1e-13)
            res["admm_exact"] = {k: h[k] for k in ("it", "err", "floats")}; res["admm_exact"]["time"] = time.time() - t0
            t0 = time.time()
            _, h = pnp_mf_admm(prob, g, prior, iters=iters, ref=ref, record_every=5, mode="linear", tol=1e-13)
            res["admm_linear"] = {k: h[k] for k in ("it", "err", "floats")}; res["admm_linear"]["time"] = time.time() - t0
            # first-order baselines: best of a step-size grid (the exponential
            # QL loss has no global Lipschitz constant, so we tune)
            for meth, fn in (("pg_extra", pg_extra), ("dgd", dgd)):
                best = None
                for sc in (1.0, 0.3, 0.1, 0.03):
                    a0 = None
                    _, h0 = fn(prob, g, prior, ref, iters=1, record_every=1)
                    a0 = h0["alpha"]
                    t0 = time.time()
                    _, h = fn(prob, g, prior, ref, iters=iters, record_every=5, alpha=sc * a0)
                    h["time"] = time.time() - t0
                    h["alpha_scale"] = sc
                    fin = np.isfinite(h["err"][-1]) and "diverged" not in h
                    if fin and (best is None or h["err"][-1] < best["err"][-1]):
                        best = h
                if best is None:
                    best = h
                res[meth] = {k: best[k] for k in ("it", "err", "floats", "time", "alpha_scale")}
            t0 = time.time()
            h = css(prob, g, prior, ref, iters=iters,
                    checkpoints=np.unique(np.round(np.geomspace(1, iters, 25)).astype(int)))
            res["css"] = {k: h[k] for k in ("it", "err", "floats")}; res["css"]["time"] = time.time() - t0
            out["runs"][key] = res
            print(key, {m: (res[m]["err"][-1], res[m]["it"][-1]) for m in
                        ("admm_exact", "admm_linear", "pg_extra", "dgd", "css")}, flush=True)
    return save("convergence", out)


# ------------------------------------------------------------------ E3
def iters_to(h, eps):
    for k, e in zip(h["it"], h["err"]):
        if e <= eps:
            return int(k)
    return None


def run_scaling(N=2 ** 22, Ks=(16, 32, 64, 128, 256), kinds=("ring", "grid", "er", "rgg", "star", "complete"),
                seed=4, eps=1e-6, iters=6000, rho_bars=(0.1, 0.3, 1, 3, 10), rho_iters=3000):
    out = {"N": N, "eps": eps, "rows": [], "rho": []}
    rng = np.random.default_rng(seed)
    x = synth("mrw", N, rng)
    fe = make_frontend("MFDFA1", dfa_scales(16, 4096, 14))
    prior = ConcavePrior(QS)
    for K in Ks:
        ld, nd, _ = distributed_stats(x, K, fe, QS)
        prob = build_problem(ld, nd, fe, QS, N)
        ref = central_solve(prob, prior)
        for kind in kinds:
            if kind == "grid" and int(round(np.sqrt(K))) ** 2 != K:
                continue
            g = make_graph(kind, K, seed=seed)
            _, h = pnp_mf_admm(prob, g, prior, iters=iters, ref=ref, record_every=1, tol=eps)
            row = {"K": K, "inner_mean": float(np.mean(h["inner"])) if h["inner"] else None, "graph": kind, "lam2": g.lam2, "lam_max": g.lam_max,
                   "edges": g.n_edges, "iters": iters_to(h, eps),
                   "floats": None if iters_to(h, eps) is None else iters_to(h, eps) * h["floats_per_it"]}
            out["rows"].append(row)
            print(row, flush=True)
        if K == 64:
            for kind in ("ring", "rgg", "er"):
                g = make_graph(kind, K, seed=seed)
                for rb in rho_bars:
                    _, h = pnp_mf_admm(prob, g, prior, rho_bar=rb, iters=rho_iters, ref=ref, record_every=1, tol=eps)
                    out["rho"].append({"graph": kind, "rho_bar": rb, "iters": iters_to(h, eps)})
                    print(out["rho"][-1], flush=True)
    return save("scaling", out)


# ------------------------------------------------------------------ E5
def run_prior(Ns=(2 ** 10, 2 ** 12, 2 ** 14), R=200, seed=7, models=("cascade", "mrw"), K=4,
              tol_alpha=0.01):
    """Monte Carlo benefit of the PnP priors at small/moderate sample sizes."""
    qs = np.array([q for q in np.arange(-8, 8.01, 0.5) if q != 0])
    out = {"qs": qs, "R": R, "rows": []}
    for model in models:
        zt = zeta_theory(model, qs, **MODELS[model])
        for N in Ns:
            sc = dfa_scales(16, max(64, N // 16), 8)
            fe = make_frontend("MFDFA1", sc)
            errs = {"none": [], "concave": [], "smooth": [], "concave+smooth": [], "naive": []}
            nonconc = 0
            wid = {k: [] for k in errs}
            for r in range(R):
                rng = np.random.default_rng(seed + r + 7919 * N + (0 if model == "mrw" else 31))
                x = synth(model, N, rng)
                ld, nd, _ = distributed_stats(x, K, fe, qs)
                p = build_problem(ld, nd, fe, qs, N)
                th0 = central_solve(p, NoPrior())
                a0, _ = legendre(qs, th0[:, 1])
                da = np.diff(a0[np.argsort(qs)])
                nonconc += int(da.max() > tol_alpha)          # material violation: alpha increases
                thc = central_solve(p, ConcavePrior(qs))
                sp = SmoothPrior(qs, lam=0.05)
                ths = central_solve(p, sp)
                thcs = ConcavePrior(qs).prox(ths)
                thn = naive(p)
                for k, th in [("none", th0), ("concave", thc), ("smooth", ths), ("concave+smooth", thcs),
                              ("naive", thn)]:
                    errs[k].append(th[:, 1] - zt)
                    wid[k].append(width(qs, th[:, 1]))
            row = {"model": model, "N": N, "nonconcave_frac": nonconc / R, "tol_alpha": tol_alpha,
                   "width_theory": width(qs, zt)}
            for k in errs:
                e = np.array(errs[k])
                ext = np.abs(qs) >= 4
                row[k] = {"rmse": float(np.sqrt((e ** 2).mean())), "rmse_q": np.sqrt((e ** 2).mean(0)),
                          "rmse_ext": float(np.sqrt((e[:, ext] ** 2).mean())),
                          "rmse_mid": float(np.sqrt((e[:, ~ext] ** 2).mean())),
                          "width_mean": float(np.mean(wid[k])), "width_std": float(np.std(wid[k])),
                          "width_rmse": float(np.sqrt(np.mean((np.array(wid[k]) - width(qs, zt)) ** 2)))}
            out["rows"].append(row)
            print(model, N, row["nonconcave_frac"], {k: row[k]["rmse"] for k in errs}, flush=True)
    return save("prior", out)


# ------------------------------------------------------------------ E7
def run_frontends(N=2 ** 20, K=8, R=10, seed=21, models=("mrw", "cascade", "fgn")):
    out = {"N": N, "K": K, "R": R, "rows": []}
    names = list(frontend_suite(N).keys())
    names.remove("MFDXA1")
    for model in models:
        acc = {n: [] for n in names}
        tnode = {n: [] for n in names}
        for r in range(R):
            rng = np.random.default_rng(seed + 100 * r + (0 if model == "mrw" else 1 if model == "cascade" else 2))
            x = synth(model, N, rng)
            for name, fe in frontend_suite(N).items():
                if name == "MFDXA1":
                    continue
                qs = QS if fe.q_negative_ok else QS_POS
                t0 = time.time()
                ld, nd, _ = distributed_stats(x, K, fe, qs)
                tnode[name].append((time.time() - t0) / K)
                p = build_problem(ld, nd, fe, qs, N)
                th = central_solve(p, ConcavePrior(qs))
                acc[name].append((qs, th[:, 1] - zeta_theory(model, qs, **MODELS[model])))
            print(model, r, flush=True)
        for name in names:
            qs = acc[name][0][0]
            E = np.array([a[1] for a in acc[name]])
            sel = np.abs(qs) <= 4
            out["rows"].append({"model": model, "frontend": name, "qs": qs,
                                "bias_q": E.mean(0), "rmse_q": np.sqrt((E ** 2).mean(0)),
                                "rmse_4": float(np.sqrt((E[:, sel] ** 2).mean())),
                                "t_node": float(np.mean(tnode[name]))})
    return save("frontends", out)


# ------------------------------------------------------------------ E8
def run_largescale(N=2 ** 25, K=256, seed=5, frontends=("MFDFA1", "WL")):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    x = mrw(N, 0.04, rng)
    tgen = time.time() - t0
    out = {"N": N, "K": K, "t_gen": tgen, "rows": []}
    for name in frontends:
        fe = make_frontend(name, dfa_scales(16, 8192, 14), j1=4, j2=13)
        qs = QS
        A, B = block_bounds(N, K)
        mean, sd = x.mean(), float(x.std())
        from .partition import node_stats
        tn = []
        stats = []
        for a, b in zip(A, B):
            t0 = time.time()
            stats.append(node_stats(x, mean, N, a, b, fe, qs, sd=sd))
            tn.append(time.time() - t0)
        ld = np.stack([s.logM for s in stats]); nd = np.stack([s.n for s in stats])
        prob = build_problem(ld, nd, fe, qs, N)
        t0 = time.time(); ref = central_solve(prob, ConcavePrior(qs)); tref = time.time() - t0
        g = make_graph("rgg", K, seed=seed)
        t0 = time.time()
        th, h = pnp_mf_admm(prob, g, ConcavePrior(qs), iters=5000, ref=ref, record_every=1, tol=1e-8)
        import networkx as nx
        hops = float(nx.average_shortest_path_length(g.G))
        tadmm = time.time() - t0
        hl, hr = fe.halo()
        it10 = iters_to(h, 1e-8)
        row = {"frontend": name, "t_node_max": max(tn), "t_node_mean": float(np.mean(tn)),
               "t_total_serial": float(np.sum(tn)), "t_admm": tadmm, "iters_1e-8": it10,
               "iters_1e-6": iters_to(h, 1e-6), "iters_1e-4": iters_to(h, 1e-4),
               "iters_1e-3": iters_to(h, 1e-3), "final_err": float(h["err"][-1]),
               "mean_hops": hops, "hist_it": h["it"][::10], "hist_err": h["err"][::10],
               "floats_admm": None if it10 is None else it10 * h["floats_per_it"],
               "floats_per_node_per_it": 2 * prob.Q * float(g.deg.mean()),
               "floats_raw_central": float(N), "halo_floats": float((hl + hr) * (K - 1)),
               "edges": g.n_edges, "Q": prob.Q, "J": prob.J,
               "zeta": th.mean(0)[:, 1], "zeta_theory": zth("mrw")}
        # what a single machine would have taken: sum of node times (same code path)
        out["rows"].append(row)
        print({k: v for k, v in row.items() if not isinstance(v, np.ndarray)}, flush=True)
    return save("largescale", out)


# ------------------------------------------------------------------ E9
def run_realdata(root="data/financial-data", seed=9, datasets=("EURUSD", "SPX")):
    from .data import load_oanda_shards, load_histdata_shards, returns_from_shards, deseasonalize
    out = {"datasets": {}}
    for ds in datasets:
        shards = load_oanda_shards(root) if ds == "EURUSD" else load_histdata_shards(root)
        r, L, tod = returns_from_shards(shards)
        r, prof = deseasonalize(r, tod, L)
        N, K = r.size, L.size
        t_first = str(shards[0]["time"].iloc[0]); t_last = str(shards[-1]["time"].iloc[-1])
        dres = {"N": N, "K": K, "L_min": int(L.min()), "L_max": int(L.max()),
                "period": [t_first, t_last], "frontends": {}}
        g = make_graph("rgg", K, seed=seed)
        dres["graph"] = {"edges": g.n_edges, "lam2": g.lam2}
        for name in ("MFDFA1", "WL"):
            fe = make_frontend(name, dfa_scales(16, 4096, 14), j1=4, j2=12)
            qs = QS
            ld, nd, _ = distributed_stats(r, K, fe, qs, lengths=L)
            lc, nc = central_stats(r, fe, qs)
            lp, npool = pool(ld, nd)
            prob = build_problem(ld, nd, fe, qs, N)
            prior = ConcavePrior(qs)
            ref = central_solve(prob, prior)
            p1 = build_problem(lc, nc, fe, qs, N)
            ref_c = central_solve(p1, prior)
            t0 = time.time()
            th, h = pnp_mf_admm(prob, g, prior, iters=3000, ref=ref, record_every=5, tol=1e-12)
            tadmm = time.time() - t0
            nv = naive(prob)
            # block-shuffled surrogate (each node shuffles its own shard)
            rng = np.random.default_rng(seed)
            rs = r.copy()
            e = np.concatenate([[0], np.cumsum(L)])
            for i in range(K):
                rng.shuffle(rs[e[i]:e[i + 1]])
            lds, nds, _ = distributed_stats(rs, K, fe, qs, lengths=L)
            ps = build_problem(lds, nds, fe, qs, N)
            ths = central_solve(ps, prior)
            fr = {"qs": qs, "zeta": th.mean(0)[:, 1], "zeta_central": ref_c[:, 1],
                  "zeta_naive": nv[:, 1], "zeta_shuffled": ths[:, 1],
                  "dlogM": float(np.max(np.abs(lp - lc)[np.isfinite(lc)])),
                  "dzeta_central": float(np.max(np.abs(th.mean(0)[:, 1] - ref_c[:, 1]))),
                  "admm": {k: h[k] for k in ("it", "err", "floats")}, "t_admm": tadmm,
                  "iters_1e-10": iters_to(h, 1e-10)}
            for key in ("zeta", "zeta_naive", "zeta_shuffled"):
                a, D = legendre(qs, fr[key])
                fr[key.replace("zeta", "alpha")] = a
                fr[key.replace("zeta", "D")] = D
                fr[key.replace("zeta", "width")] = float(a.max() - a.min())
            dres["frontends"][name] = fr
            print(ds, name, {k: fr[k] for k in ("dlogM", "dzeta_central", "width", "width_naive",
                                              "width_shuffled", "iters_1e-10")}, flush=True)
        out["datasets"][ds] = dres
    return save("realdata", out)


EXPERIMENTS = {
    "realdata": run_realdata,
    "exactness": run_exactness, "naive_bias": run_naive_bias, "convergence": run_convergence,
    "scaling": run_scaling, "prior": run_prior, "frontends": run_frontends,
    "largescale": run_largescale,
}



# ------------------------------------------------------------------ S: PnP denoiser in the L-step
def run_denoiser(N=2 ** 20, K=32, seed=8, iters=1500):
    """L-step with a plug-in denoiser D = P_C o S (smoothing then concave
    projection), which is not a proximal operator: we monitor the fixed-point
    residual and the consensus error, and compare the fixed point with the
    centralized estimate obtained with the concavity prior alone."""
    rng = np.random.default_rng(seed)
    x = synth("mrw", N, rng)
    fe = make_frontend("MFDFA1", dfa_scales(16, 4096, 14))
    ld, nd, _ = distributed_stats(x, K, fe, QS)
    prob = build_problem(ld, nd, fe, QS, N)
    cp, sp = ConcavePrior(QS), SmoothPrior(QS, lam=0.5)
    D = DenoiserPrior(lambda th: cp.prox(sp.prox(th, 1.0)), name="smooth-then-project")
    g = make_graph("rgg", K, seed=seed)
    ref = central_solve(prob, cp)
    out = {"N": N, "K": K}
    for lab, prior in (("concave", cp), ("denoiser", D)):
        th, h = pnp_mf_admm(prob, g, prior, iters=iters, mode="linear", ref=ref, record_every=10)
        out[lab] = {"it": h["it"], "err": h["err"], "cons": h["cons"],
                    "zeta": th.mean(0)[:, 1], "dist_to_concave_solution": float(
                        np.linalg.norm(th.mean(0) - ref) / np.linalg.norm(ref))}
        print(lab, out[lab]["cons"][-1], out[lab]["dist_to_concave_solution"], flush=True)
    return save("denoiser", out)


EXPERIMENTS["denoiser"] = run_denoiser


if __name__ == "__main__":
    for name in sys.argv[1:]:
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"[{name}] done in {time.time() - t0:.1f}s", flush=True)
