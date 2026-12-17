"""Figures of the paper (vector PDF), generated from results/*.json."""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RESULTS = os.environ.get("PNPMF_RESULTS", "results")
FIGDIR = os.environ.get("PNPMF_FIGURES", "figures")

# validated categorical palette (fixed order) and text inks
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-", "--"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "mathtext.fontset": "cm",
})

W1, W2 = 3.5, 7.16


def _load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ schematic
def fig_schematic():
    fig, ax = plt.subplots(figsize=(W2, 2.05))
    ax.set_xlim(0, 120); ax.set_ylim(0, 30); ax.axis("off")
    fs = 6.0

    def box(x, y, w, h, text, fc="#f3f2ef"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    fc=fc, ec=INK2, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                     lw=0.8, color=INK2))

    ax.text(12, 28.6, "record split into shards", ha="center", fontsize=fs, color=INK)
    for k, x0 in enumerate([1, 9, 17]):
        ax.add_patch(plt.Rectangle((x0, 21), 7, 4, fc=C[k], ec="none", alpha=0.9))
        ax.text(x0 + 3.5, 23, f"$I_{k + 1}$", ha="center", va="center", fontsize=7, color="white")
    ax.add_patch(plt.Rectangle((15.6, 20.3), 2.8, 5.4, fc="none", ec=INK, lw=0.6, ls="--"))
    ax.text(17, 19.6, "halo (once)", ha="center", va="top", fontsize=5.6, color=INK2)
    box(28, 19, 21, 8, "plug-in front-end $\\Phi$\nMFDFA, MFDMA, WL,\nMODWT-SF, CWT-max,\nMF-DXA", fc="#eaf2fc")
    arrow(24.6, 23, 27.4, 23)
    box(53, 19, 18, 8, "local partition sums\n$M_i(q,s_j)$, $n_i(s_j)$\nexact: $\\Sigma_i M_i = M$")
    arrow(49.6, 23, 52.4, 23)
    box(75, 19, 18, 8, "separable, convex\nQL criterion $f_i(\\theta)$\n$\\theta=(c_q,\\zeta_q)_{q}$")
    arrow(71.6, 23, 74.4, 23)
    ax.text(108, 28.6, "communication graph", ha="center", fontsize=fs, color=INK)
    pts = np.array([[100, 24.5], [106, 27], [115, 25], [112, 20], [103, 19.5]])
    for a_, b_ in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]:
        ax.plot(*pts[[a_, b_]].T, color=INK2, lw=0.7, zorder=1)
    for k, pt in enumerate(pts):
        ax.scatter(*pt, s=34, color=C[k], zorder=2, edgecolor="white", lw=0.8)
    arrow(93.6, 23, 97.5, 23)
    box(2, 2, 48, 10.5, "PnP-MF-ADMM at node $i$, iteration $k$:\n"
        "1) local step: E (Newton) or L (one gradient)\n"
        "2) send $\\theta_i^{k+1}$ ($2Q$ numbers) to neighbors\n"
        "3) dual: $\\phi_i \\leftarrow \\phi_i+\\rho\\,\\Sigma_{j}(\\theta_i-\\theta_j)$", fc="#fdf0ea")
    box(55, 2, 27, 10.5, "plug-in prior $R$ (prox oracle)\nconcavity $\\iota_{\\mathcal{C}}$ (NNLS)\n"
        "smoothness $\\Vert D_2\\zeta\\Vert^2$\ndenoiser $\\mathcal{D}$", fc="#eaf7f1")
    box(87, 2, 31, 10.5, "every node obtains the\ncentralized estimate\n"
        "$\\hat\\zeta(q)$, $h(q)$, $D(\\alpha)$", fc="#f3f2ef")
    arrow(84, 18.6, 30, 13.2)
    arrow(50.6, 8.0, 54.4, 8.0); arrow(54.4, 6.3, 50.6, 6.3)
    arrow(82.6, 7.2, 86.4, 7.2)
    ax.annotate("", xy=(108, 13.2), xytext=(108, 18.6),
                arrowprops=dict(arrowstyle="<|-|>", color=INK2, lw=0.8, mutation_scale=7))
    ax.text(109.3, 15.9, "$\\theta_j^k$", fontsize=fs, color=INK2)
    _save(fig, "fig_schematic")


# ------------------------------------------------------------------ naive bias
def fig_naive():
    d = _load("naive_bias")
    Ks = d["Ks"]
    qs = np.array(d["qs"])
    names = {"cascade": "binomial cascade", "mrw": "MRW", "fgn": "fGn"}
    fig, axs = plt.subplots(1, 2, figsize=(W1 * 1.12, 2.05))
    ax = axs[0]
    R = d["R"]
    for k, m in enumerate(["cascade", "mrw", "fgn"]):
        r = d["models"][m]
        mu = np.array([r["naive_width"][str(K)][0] for K in Ks])
        se = np.array([r["naive_width"][str(K)][1] for K in Ks]) / np.sqrt(R)
        y = mu - mu[0]
        ax.plot(Ks, y, color=C[k], marker=MARK[k], ls=LS[k], lw=1.1, label=names[m])
        ax.fill_between(Ks, y - se, y + se, color=C[k], alpha=0.15, lw=0)
    ax.axhline(0, color=INK, lw=0.9, ls="--")
    ax.text(1.1, 0.085, "dashed: exact distributed\n(independent of $K$)", fontsize=5.8, color=INK2, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("number of shards $K$ ($N=2^{22}$)")
    ax.set_ylabel(r"change of $\Delta\alpha$")
    ax.legend(loc="lower left", fontsize=6)
    ax.set_title("(a) shift of the spectrum width")
    ax = axs[1]
    r = d["models"]["fgn"]
    sel = [1, 16, 256, 1024]
    for k, K in enumerate(sel):
        ax.plot(qs, r["naive_bias"][str(K)], color=C[k], marker=MARK[k], ms=2.5, lw=1,
                label=("pooled log-log LS ($K=1$)" if K == 1 else f"shard average, $K={K}$"))
    ax.plot(qs, r["exact_bias"], color=INK, lw=1.2, ls="--", label="exact distributed (QL)")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("$q$"); ax.set_ylabel(r"bias of $\hat\zeta(q)$")
    ax.set_title("(b) fGn, bias of $\\hat\\zeta(q)$")
    ax.legend(fontsize=5.0, loc="lower center", ncol=1, handlelength=1.5)
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig_naive")


# ------------------------------------------------------------------ convergence
METH = [("admm_exact", "PnP-MF-ADMM (E)"), ("admm_linear", "PnP-MF-ADMM (L)"),
        ("pg_extra", "PG-EXTRA"), ("dgd", "projected DGD"), ("css", "CSS (moment consensus)")]


def fig_convergence():
    d = _load("convergence")
    runs = d["runs"]
    panels = [("mrw-rgg", "it", "(a) MRW, RGG"), ("mrw-rgg", "floats", "(b) MRW, RGG"),
              ("mrw-ring", "it", "(c) MRW, ring"), ("cascade-rgg", "floats", "(d) cascade, RGG")]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.85), sharey=True)
    for ax, (key, xk, title) in zip(axs, panels):
        r = runs[key]
        for k, (m, lab) in enumerate(METH):
            h = r[m]
            x = np.array(h[xk], dtype=float)
            y = np.array(h["err"], dtype=float)
            ok = np.isfinite(y)
            if xk == "floats":
                x = x / 1e6
            ax.plot(x[ok], np.maximum(y[ok], 1e-14), color=C[k], ls=LS[k], lw=1.1, label=lab,
                    marker=MARK[k] if m == "css" else None, ms=2.5)
        ax.axhline(r["naive_err"], color=INK2, lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 2)
        ax.set_xlabel("iteration" if xk == "it" else "numbers sent ($\\times10^6$)")
        ax.set_title(title)
        if xk == "floats":
            ax.set_xlim(0, np.array(r["admm_exact"]["floats"])[-1] / 1e6)
        ax.text(0.97 * ax.get_xlim()[1], r["naive_err"] * 1.6, "shard average", fontsize=5.5,
                color=INK2, ha="right", va="bottom")
    axs[0].set_ylabel(r"$\max_i\|\theta_i^k-\hat\theta\|/\|\hat\theta\|$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10), fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_convergence")


# ------------------------------------------------------------------ scaling
def fig_scaling():
    d = _load("scaling")
    rows = d["rows"]
    kinds = ["ring", "grid", "rgg", "er", "star", "complete"]
    lab = {"ring": "ring", "grid": "2-D torus", "rgg": "random geometric", "er": "Erd\u0151s\u2013R\u00e9nyi",
           "star": "star", "complete": "complete"}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.95))
    for k, kind in enumerate(kinds):
        rr = [r for r in rows if r["graph"] == kind and r["iters"] is not None]
        if not rr:
            continue
        Ks = [r["K"] for r in rr]; it = [r["iters"] for r in rr]
        axs[0].plot(Ks, it, color=C[k], marker=MARK[k], ls=LS[k], label=lab[kind])
        x = [ (r["edges"] * 2 / r["K"]) / r["lam2"] for r in rr]
        axs[1].scatter(x, it, color=C[k], marker=MARK[k], s=12, label=lab[kind])
    axs[0].set_xscale("log", base=2); axs[0].set_yscale("log")
    axs[0].set_xlabel("number of nodes $K$"); axs[0].set_ylabel("iterations to $10^{%d}$" % round(np.log10(d["eps"])))
    axs[0].set_title("(a) iterations vs. $K$")
    axs[0].legend(fontsize=5.6, ncol=2, loc="upper left")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel(r"graph condition number $\bar d/\lambda_2$")
    axs[1].set_title("(b) iterations vs. $\\bar d/\\lambda_2$")
    # reference slope 1/2 and 1
    xs = np.array([1, 1e3])
    axs[1].plot(xs, 60 * xs ** 0.5, color=INK2, lw=0.7, ls=":")
    axs[1].text(4e2, 60 * 4e2 ** 0.5 * 0.45, "slope 1/2", fontsize=5.8, color=INK2, ha="center")
    for k, kind in enumerate(["ring", "rgg", "er"]):
        rr = [r for r in d["rho"] if r["graph"] == kind]
        rb = [r["rho_bar"] for r in rr]; it = [r["iters"] if r["iters"] is not None else np.nan for r in rr]
        axs[2].plot(rb, it, color=C[[0, 2, 3][k]], marker=MARK[[0, 2, 3][k]], ls=LS[[0, 2, 3][k]], label=lab[kind])
    axs[2].set_xscale("log"); axs[2].set_yscale("log")
    axs[2].axvline(1.0, color=INK2, lw=0.7, ls=":")
    axs[2].set_xlabel(r"penalty multiplier $\bar\rho$ ($K=64$)")
    axs[2].set_title("(c) sensitivity to $\\rho$")
    axs[2].legend(fontsize=5.8, loc="upper center")
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_scaling")


# ------------------------------------------------------------------ prior
def fig_prior_example(seed=3, N=2 ** 10, model="cascade"):
    """One small-sample realization: spectra with and without the priors."""
    from .experiments import synth, dfa_scales, MODELS
    from .frontends import make_frontend
    from .partition import distributed_stats
    from .ql import build_problem
    from .priors import NoPrior, ConcavePrior, SmoothPrior
    from .solvers import central_solve
    from .spectrum import legendre
    from .synth import zeta_theory, spectrum_theory
    qs = np.array([q for q in np.arange(-8, 8.01, 0.5) if q != 0])
    fe = make_frontend("MFDFA1", dfa_scales(16, max(64, N // 16), 8))
    best = None
    for s in range(seed, seed + 400):
        x = synth(model, N, np.random.default_rng(s))
        ld, nd, _ = distributed_stats(x, 4, fe, qs)
        p = build_problem(ld, nd, fe, qs, N)
        th0 = central_solve(p, NoPrior())
        a0, D0 = legendre(qs, th0[:, 1])
        if np.diff(a0[np.argsort(qs)]).max() > 0.05:
            best = (s, p, th0)
            break
    s, p, th0 = best
    thc = central_solve(p, ConcavePrior(qs))
    ths = ConcavePrior(qs).prox(central_solve(p, SmoothPrior(qs, lam=0.05)))
    zt = zeta_theory(model, qs, **MODELS[model])
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.75))
    for k, (th, lab) in enumerate([(th0, "no prior"), (thc, r"concavity $\iota_\mathcal{C}$"),
                                   (ths, "smooth + concave")]):
        a, D = legendre(qs, th[:, 1])
        o = np.argsort(qs)
        axs[0].plot(qs[o], (th[:, 1] / qs)[o], color=C[k], ls=LS[k], marker=MARK[k], ms=2, lw=1, label=lab)
        axs[1].plot(a[o], D[o], color=C[k], ls=LS[k], marker=MARK[k], ms=2, lw=1, label=lab)
    at, Dt = spectrum_theory(model, qs, **MODELS[model])
    o = np.argsort(qs)
    axs[0].plot(qs[o], (zt / qs)[o], color=INK, lw=0.8, ls=":", label="theory")
    axs[1].plot(at[o], Dt[o], color=INK, lw=0.8, ls=":", label="theory")
    axs[0].set_xlabel("$q$"); axs[0].set_ylabel("$h(q)=\\zeta(q)/q$")
    axs[1].set_xlabel(r"$\alpha$"); axs[1].set_ylabel(r"$D(\alpha)$")
    axs[1].set_ylim(-0.6, 1.1)
    axs[0].legend(fontsize=5.4, loc="lower left")
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_prior")
    return s


# ------------------------------------------------------------------ real data
def fig_realdata():
    d = _load("realdata")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9))
    titles = {"EURUSD": "(a) EUR/USD", "SPX": "(b) S&P 500"}
    for ax, ds in zip(axs[:2], ["EURUSD", "SPX"]):
        dd = d["datasets"][ds]
        fes = ["MFDFA1"] if ds == "EURUSD" else ["MFDFA1", "WL"]
        for k, fe in enumerate(fes):
            fr = dd["frontends"][fe]
            qs = np.array(fr["qs"]); o = np.argsort(qs)
            ax.plot(np.array(fr["alpha"])[o], np.array(fr["D"])[o], color=C[k], marker=MARK[k], ms=2,
                    lw=1.1, label=f"{fe}: exact distributed")
            ax.plot(np.array(fr["alpha_naive"])[o], np.array(fr["D_naive"])[o], color=C[k], ls="--",
                    lw=0.9, label=f"{fe}: shard average")
            ax.plot(np.array(fr["alpha_shuffled"])[o], np.array(fr["D_shuffled"])[o], color=C[k], ls=":",
                    lw=0.9, label=f"{fe}: shard-shuffled")
        ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$D(\alpha)$")
        ax.set_ylim(-0.6, 1.08 if ds == "SPX" else 1.55)
        ax.set_title(titles[ds] + f", $N={dd['N'] / 1e6:.1f}$M, $K={dd['K']}$")
    axs[0].legend(fontsize=5.2, loc="upper left")
    axs[1].legend(fontsize=5.0, loc="lower right")
    ax = axs[2]
    for k, ds in enumerate(["EURUSD", "SPX"]):
        for j, fe in enumerate(["MFDFA1", "WL"]):
            h = d["datasets"][ds]["frontends"][fe]["admm"]
            ax.plot(h["it"], np.maximum(h["err"], 1e-14), color=C[2 * k + j], ls=LS[2 * k + j], lw=1.1,
                    label=f"{ds.replace('EURUSD', 'EUR/USD').replace('SPX', 'S&P 500')}, {fe}")
    ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("relative error to centralized")
    ax.set_title("(c) PnP-MF-ADMM on RGG")
    ax.legend(fontsize=5.4, loc="center right")
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_realdata")


def fig_denoiser():
    d = _load("denoiser")
    fig, ax = plt.subplots(figsize=(W1, 1.7))
    for k, (lab, name) in enumerate([("concave", r"L-step, prox of $\iota_\mathcal{C}$"),
                                      ("denoiser", r"L-step, denoiser $P_\mathcal{C}\circ S_\lambda$")]):
        h = d[lab]
        ax.plot(h["it"], np.maximum(h["cons"], 1e-14), color=C[k], ls=LS[k], label=name + ": consensus")
    h = d["concave"]
    ax.plot(h["it"], np.maximum(h["err"], 1e-14), color=C[2], ls=":", label="prox: error to centralized")
    ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("residual")
    ax.legend(fontsize=5.6)
    _save(fig, "fig_denoiser")


def fig_supp_frontends():
    d = _load("frontends")
    order = ["MFDFA1", "MFDFA2", "MFDMA0", "MFDMA0.5", "MODWT-SF", "WL", "CWT-max"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=False)
    for ax, m, t in zip(axs, ["mrw", "cascade", "fgn"], ["(a) MRW", "(b) cascade", "(c) fGn"]):
        for k, fe in enumerate(order):
            r = [x for x in d["rows"] if x["frontend"] == fe and x["model"] == m][0]
            qs = np.array(r["qs"]); o = np.argsort(qs)
            ax.plot(qs[o], np.array(r["rmse_q"])[o], color=C[k], ls=LS[k], marker=MARK[k], ms=2, lw=1, label=fe)
        ax.set_yscale("log"); ax.set_xlabel("$q$"); ax.set_title(t)
    axs[0].set_ylabel(r"RMSE of $\hat\zeta(q)$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.1), fontsize=6)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_supp_frontends")


def fig_supp_naive():
    d = _load("naive_bias")
    qs = np.array(d["qs"])
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.7, 1.9))
    for ax, m, t in zip(axs, ["cascade", "mrw"], ["(a) binomial cascade", "(b) MRW"]):
        r = d["models"][m]
        for k, K in enumerate([1, 16, 256, 1024]):
            ax.plot(qs, r["naive_bias"][str(K)], color=C[k], marker=MARK[k], ms=2.5, lw=1,
                    label=("pooled log-log LS" if K == 1 else f"shard average, $K={K}$"))
        ax.plot(qs, r["exact_bias"], color=INK, lw=1.2, ls="--", label="exact distributed (QL)")
        ax.axhline(0, color=INK2, lw=0.6); ax.set_xlabel("$q$"); ax.set_title(t)
    axs[0].set_ylabel(r"bias of $\hat\zeta(q)$")
    axs[1].legend(fontsize=5.6)
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_supp_naive")


def fig_supp_real_h():
    d = _load("realdata")
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.7, 1.8))
    for ax, ds, t in zip(axs, ["EURUSD", "SPX"], ["(a) EUR/USD", "(b) S&P 500"]):
        for k, fe in enumerate(["MFDFA1", "WL"]):
            fr = d["datasets"][ds]["frontends"][fe]
            qs = np.array(fr["qs"]); o = np.argsort(qs)
            ax.plot(qs[o], (np.array(fr["zeta"]) / qs)[o], color=C[k], marker=MARK[k], ms=2, lw=1.1,
                    label=f"{fe}: exact")
            ax.plot(qs[o], (np.array(fr["zeta_naive"]) / qs)[o], color=C[k], ls="--", lw=0.9,
                    label=f"{fe}: shard average")
        ax.set_xlabel("$q$"); ax.set_title(t)
    axs[0].set_ylabel("$h(q)$"); axs[0].legend(fontsize=5.6)
    fig.tight_layout(w_pad=0.8)
    _save(fig, "fig_supp_real_h")


ALL = {"schematic": fig_schematic, "naive": fig_naive, "convergence": fig_convergence,
       "scaling": fig_scaling, "prior": fig_prior_example, "realdata": fig_realdata,
       "denoiser": fig_denoiser, "supp_frontends": fig_supp_frontends,
       "supp_naive": fig_supp_naive, "supp_real_h": fig_supp_real_h}

if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or ALL):
        ALL[n]()
        print("figure", n)
