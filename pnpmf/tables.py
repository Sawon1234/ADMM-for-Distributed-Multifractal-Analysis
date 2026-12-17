"""LaTeX tables of the paper, generated from results/*.json into paper/tables/."""
from __future__ import annotations

import json
import math
import os

import numpy as np

RESULTS = os.environ.get("PNPMF_RESULTS", "results")
TABDIR = os.environ.get("PNPMF_TABLES", os.path.join("paper", "tables"))


def _load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


def _write(name, body):
    os.makedirs(TABDIR, exist_ok=True)
    with open(os.path.join(TABDIR, name + ".tex"), "w") as f:
        f.write(body)
    return body


def sci(x, d=1):
    """1.2e-13 -> $1.2\\times10^{-13}$."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m /= 10; e += 1
    return f"${m:.{d}f}\\times10^{{{e}}}$"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def fx(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    return f"{x:.{d}f}"


def it_str(r, tol=1e-10):
    return f"{r['admm_iters']}" if r["admm_err"] <= tol else f"$>${r['admm_iters']}"


# ------------------------------------------------------------------ Table II
def tab_exact():
    d = _load("exactness")
    K1, K2 = d["Ks"]
    lines = []
    for r in d["rows"]:
        a, b = r[f"K{K1}"], r[f"K{K2}"]
        dl = max(a["dlogM"], b["dlogM"])
        lines.append(" & ".join([
            r["frontend"], str(r["halo"]), sci(dl),
            pct(a["lost_frac"], 2), pct(b["lost_frac"], 2),
            fx(a["dzeta_nohalo"]), fx(b["dzeta_nohalo"]),
            it_str(a), it_str(b),
        ]) + r" \\")
    return _write("tab_exact", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ prior
def tab_prior():
    d = _load("prior")
    lines = []
    names = {"cascade": "cascade", "mrw": "MRW"}
    for r in d["rows"]:
        cells = [names[r["model"]], f"$2^{{{int(np.log2(r['N']))}}}$", pct(r["nonconcave_frac"], 0)]
        for k in ("none", "concave", "concave+smooth"):
            cells.append(fx(r[k]["rmse"], 3))
        for k in ("none", "concave", "concave+smooth"):
            cells.append(fx(r[k]["width_rmse"], 2))
        lines.append(" & ".join(cells) + r" \\")
    return _write("tab_prior", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ front-ends
def tab_frontends():
    d = _load("frontends")
    order = ["MFDFA1", "MFDFA2", "MFDMA0", "MFDMA0.5", "MODWT-SF", "WL", "CWT-max"]
    models = ["mrw", "cascade", "fgn"]
    lines = []
    for fe in order:
        cells = [fe]
        t = None
        for m in models:
            r = [x for x in d["rows"] if x["frontend"] == fe and x["model"] == m][0]
            cells.append(fx(r["rmse_4"], 3))
            t = r["t_node"]
        cells.append(f"{1000 * t:.0f}")
        lines.append(" & ".join(cells) + r" \\")
    return _write("tab_frontends", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ large scale
def tab_large():
    d = _load("largescale")
    lines = []
    for r in d["rows"]:
        fpi = r["floats_per_node_per_it"] * d["K"]          # numbers per iteration network-wide
        lines.append(" & ".join([
            r["frontend"], f"{r['t_node_mean']:.2f}", f"{r['t_node_max']:.2f}", f"{r['t_total_serial']:.0f}",
            str(r["iters_1e-4"]), str(r["iters_1e-8"]), f"{r['t_admm']:.0f}",
            sci(r["iters_1e-4"] * fpi, 1), sci(r["iters_1e-8"] * fpi, 1),
            sci(r["floats_raw_central"] * r["mean_hops"], 1),
        ]) + r" \\")
    return _write("tab_large", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ real data
def tab_real():
    d = _load("realdata")
    lines = []
    lab = {"EURUSD": "EUR/USD", "SPX": "S\\&P 500"}
    for ds, dd in d["datasets"].items():
        for fe in ("MFDFA1", "WL"):
            fr = dd["frontends"][fe]
            qs = np.array(fr["qs"])
            i2 = int(np.argmin(np.abs(qs - 2)))
            h2 = fr["zeta"][i2] / qs[i2]
            lines.append(" & ".join([
                lab[ds], fe, fx(h2, 3), fx(fr["width"], 3), fx(fr["width_naive"], 3),
                fx(fr["width_shuffled"], 3), sci(fr["dzeta_central"], 1),
                str(fr["iters_1e-10"]) if fr["iters_1e-10"] is not None else "$>$" + str(fr["admm"]["it"][-1]),
            ]) + r" \\")
    return _write("tab_real", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ convergence summary (supplement)
def tab_conv():
    d = _load("convergence")
    meth = [("admm_exact", "PnP-MF-ADMM (E)"), ("admm_linear", "PnP-MF-ADMM (L)"),
            ("pg_extra", "PG-EXTRA"), ("dgd", "DGD"), ("css", "CSS")]
    keys = list(d["runs"].keys())
    lines = []
    for m, lab in meth:
        cells = [lab]
        for key in keys:
            h = d["runs"][key][m]
            err = np.array(h["err"], dtype=float)
            it = np.array(h["it"]); fl = np.array(h["floats"], dtype=float)
            ok = np.where(err <= 1e-6)[0]
            fin = float(err[np.isfinite(err)][-1]) if np.any(np.isfinite(err)) else float("inf")
            cells.append(sci(fin) if fin < 1 else "div.")
            cells.append(sci(float(fl[ok[0]]), 1) if ok.size else "---")
        lines.append(" & ".join(cells) + r" \\")
    return _write("tab_conv", "\n".join(lines) + "\n")


ALL = {"exact": tab_exact, "prior": tab_prior, "frontends": tab_frontends, "large": tab_large,
       "real": tab_real, "conv": tab_conv}



# ------------------------------------------------------------------ naive (supplement)
def tab_naive():
    d = _load("naive_bias")
    qs = np.array(d["qs"])
    sel = [int(np.argmin(np.abs(qs - q))) for q in (-5, -2, 2, 5)]
    lab = {"cascade": "cascade", "mrw": "MRW", "fgn": "fGn"}
    lines = []
    for m, r in d["models"].items():
        rows = [("QL (exact)", r["exact_rmse"]), ("pooled LS", r["naive_rmse"]["1"])]
        rows += [(f"shard avg., $K={K}$", r["naive_rmse"][K]) for K in ("16", "256", "1024")]
        for i, (name, v) in enumerate(rows):
            v = np.array(v)
            cells = [lab[m] if i == 0 else "", name] + [fx(v[k], 3) for k in sel]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    return _write("tab_naive", "\n".join(lines[:-1]) + "\n")


# ------------------------------------------------------------------ numbers quoted in the text
def _first_below(h, eps):
    e = np.array(h["err"], dtype=float)
    ok = np.where(e <= eps)[0]
    if not ok.size:
        return None, None
    return int(h["it"][ok[0]]), float(h["floats"][ok[0]])


def numbers():
    out = {}
    try:
        d = _load("naive_bias")
        wf = d["models"]["fgn"]["naive_width"]
        out["NBfgnA"] = fx(wf["1"][0], 3); out["NBfgnB"] = fx(wf["1024"][0], 3)
        wc = d["models"]["cascade"]["naive_width"]; wm = d["models"]["mrw"]["naive_width"]
        out["NBcasc"] = fx(wc["1"][0] - wc["1024"][0], 2)
        out["NBmrw"] = fx(wm["1024"][0] - wm["1"][0], 2)
        qs = np.array(d["qs"]); i5 = int(np.argmin(np.abs(qs + 5)))
        out["NBrmseA"] = fx(d["models"]["cascade"]["naive_rmse"]["1"][i5], 3)
        out["NBrmseB"] = fx(d["models"]["cascade"]["naive_rmse"]["16"][i5], 3)
        bf = d["models"]["fgn"]["naive_bias"]
        ea = bf["16"][i5] - bf["1"][i5]; eb = bf["1024"][i5] - bf["1"][i5]
        out["NBextraA"] = f"${ea:.4f}$"; out["NBextraB"] = f"${eb:.3f}$"; out["NBextraR"] = f"{eb / ea:.0f}"
    except FileNotFoundError:
        pass
    try:
        c = _load("convergence")["runs"]
        r = c["mrw-rgg"]
        ia, fa = _first_below(r["admm_exact"], 1e-8)
        ic, fc = _first_below(r["css"], 1e-8)
        il, _ = _first_below(r["admm_linear"], 1e-8)
        out["CVa"] = str(ia); out["CVb"] = sci(fa, 1); out["CVc"] = str(ic); out["CVd"] = sci(fc, 1)
        out["CVe"] = f"{fc / fa:.1f}"; out["CVf"] = str(il)
        rc = c["cascade-rgg"]
        _, fa6 = _first_below(rc["admm_exact"], 1e-6); _, fc6 = _first_below(rc["css"], 1e-6)
        out["CVg"] = f"{fc6 / fa6:.1f}"
    except FileNotFoundError:
        pass
    try:
        s = _load("scaling")
        rows = s["rows"]
        well = [r for r in rows if r["graph"] in ("complete", "er", "star") and r["iters"]]
        lo = min(r["iters"] for r in well if r["K"] == 16)
        hi = [r["iters"] for r in well if r["K"] == max(x["K"] for x in well)]
        out["SCa"] = f"about {lo} at $K=16$ to {min(hi)}--{max(hi)} at $K={max(x['K'] for x in well)}$"
        ring = {r["K"]: r["iters"] for r in rows if r["graph"] == "ring"}
        out["SCb"] = str(ring.get(16)); out["SCc"] = str(ring.get(64))
        ratios = []
        for g in ("ring", "rgg", "er"):
            rr = [r for r in s["rho"] if r["graph"] == g and r["iters"]]
            best = min(r["iters"] for r in rr)
            one = [r["iters"] for r in rr if r["rho_bar"] == 1][0]
            ratios.append(one / best)
        out["SCd"] = f"{max(ratios):.1f}"
        inner = [r["inner_mean"] for r in rows if r.get("inner_mean")]
        out["SCe"] = f"{min(inner):.1f}--{max(inner):.1f}"
    except FileNotFoundError:
        pass
    try:
        pr = _load("prior")
        fr = [r["nonconcave_frac"] for r in pr["rows"]]
        out["PRfmin"] = pct(min(fr), 0); out["PRfmax"] = pct(max(fr), 0)
        gains = [1 - r["concave"]["rmse"] / r["none"]["rmse"] for r in pr["rows"]]
        out["PRgmin"] = pct(min(gains), 1); out["PRgmax"] = pct(max(gains), 1)
        wg = [1 - r["concave"]["width_rmse"] / r["none"]["width_rmse"] for r in pr["rows"]]
        out["PRwworst"] = pct(-min(wg), 0)
        out["PRwlarge"] = pct(max(-w for w, r in zip(wg, pr["rows"]) if r["N"] == max(x["N"] for x in pr["rows"])), 0)
    except FileNotFoundError:
        pass
    try:
        rd = _load("realdata")["datasets"]
        out["RDeuA"] = fx(rd["EURUSD"]["frontends"]["MFDFA1"]["width"], 2)
        out["RDeuB"] = fx(rd["EURUSD"]["frontends"]["MFDFA1"]["width_naive"], 2)
        out["RDspA"] = fx(rd["SPX"]["frontends"]["MFDFA1"]["width"], 2)
        out["RDspB"] = fx(rd["SPX"]["frontends"]["MFDFA1"]["width_naive"], 2)
    except FileNotFoundError:
        pass
    try:
        lg = _load("largescale")
        rows = {r["frontend"]: r for r in lg["rows"]}
        out["LGdfa"] = f"{rows['MFDFA1']['t_node_mean']:.2f}\\,s"
        out["LGwl"] = f"{rows['WL']['t_node_mean']:.1f}\\,s"
        rng = lambda v: f"{min(v)}--{max(v)}" if len(set(v)) > 1 else str(v[0])
        out["LGit"] = rng([r["iters_1e-8"] for r in lg["rows"]])
        out["LGitfour"] = rng([r["iters_1e-4"] for r in lg["rows"]])
        K = lg["K"]
        f4 = [r["iters_1e-4"] * r["floats_per_node_per_it"] * K / (r["floats_raw_central"] * r["mean_hops"])
              for r in lg["rows"]]
        f8 = [r["iters_1e-8"] * r["floats_per_node_per_it"] * K / (r["floats_raw_central"] * r["mean_hops"])
              for r in lg["rows"]]
        out["LGfourfrac"] = f"{100 * min(f4):.0f}--{100 * max(f4):.0f}\\%"
        out["LGeightfrac"] = f"{min(f8):.1f}--{max(f8):.1f}"
        out["LGhops"] = f"{lg['rows'][0]['mean_hops']:.1f}"
        out["LGbreak"] = sci(max(r["iters_1e-8"] * r["floats_per_node_per_it"] * K / r["mean_hops"]
                                 for r in lg["rows"]), 1)
        hf = {r["frontend"]: 100 * r["halo_floats"] / r["floats_raw_central"] for r in lg["rows"]}
        out["LGhalo"] = f"{hf['MFDFA1']:.0f}\\% (MFDFA1) and {hf['WL']:.0f}\\% (WL)"
        qs = np.array([q for q in np.arange(-5, 5.01, 0.5) if q != 0])
        sel = np.abs(qs) <= 2
        errs = [np.max(np.abs(np.array(r["zeta"])[sel] - np.array(r["zeta_theory"])[sel])) for r in lg["rows"]]
        out["LGerr"] = fx(max(errs), 3)
    except FileNotFoundError:
        pass
    try:
        dn = _load("denoiser")
        out["DNcons"] = sci(dn["denoiser"]["cons"][-1], 1)
        out["DNdist"] = sci(dn["denoiser"]["dist_to_concave_solution"], 1)
        out["DNerr"] = sci(dn["concave"]["err"][-1], 1)
    except FileNotFoundError:
        pass
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(out.items())) + "\n"
    return _write("numbers", body)


def tab_scaling():
    d = _load("scaling")
    kinds = ["ring", "grid", "er", "rgg", "star", "complete"]
    Ks = sorted({r["K"] for r in d["rows"]})
    lines = []
    for kind in kinds:
        cells = [kind]
        for K in Ks:
            r = [x for x in d["rows"] if x["K"] == K and x["graph"] == kind]
            if not r:
                cells.append("n/a")
            else:
                r = r[0]
                cells.append(f"{r['iters']} ({r['lam2']:.2g})" if r["iters"] else f"$>$6000 ({r['lam2']:.2g})")
        lines.append(" & ".join(cells) + r" \\")
    return _write("tab_scaling", "\n".join(lines) + "\n")


ALL.update({"naive": tab_naive, "numbers": numbers, "scaling": tab_scaling})


if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or ALL):
        try:
            ALL[n]()
            print("table", n)
        except FileNotFoundError as e:
            print("missing results for", n, e)
