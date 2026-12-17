# PnP-MF-ADMM: Plug-and-Play ADMM for Distributed Multifractal Analysis of Large-Scale Time Series

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sawon1234/ADMM-for-Distributed-Multifractal-Analysis/blob/main/PnP_MF_ADMM.ipynb)

This repository contains the code, the stored results and the LaTeX sources of the paper
*"Plug-and-Play ADMM for Distributed Multifractal Analysis of Large-Scale Time Series"*

A long record is split into shards held by the nodes of a network.
Each node computes local partition sums with **any** multifractal front-end.
With a one-time halo exchange, these sums add up *exactly* to the centralized ones.
The nodes then run a decentralized ADMM on a separable quasi-likelihood criterion, with a **plug-and-play prior** on the scaling function (concavity, smoothness, or a denoiser).
Every node converges to the estimate that a single machine holding the whole record would compute, and it exchanges only `2Q` numbers per neighbor and iteration.

## One notebook reproduces everything

Open **`PnP_MF_ADMM.ipynb`** in Google Colab (badge above) and choose *Runtime → Run all*.

| Part | What it does | Default time |
|---|---|---|
| 0 | clone and install (Colab) | < 1 min |
| 1 | recompute flags (all `False` = use stored `results/*.json`) | — |
| 2 | quick demo: 2^18-sample MRW, 16 nodes, all three estimators | ~30 s |
| 3 | recompute selected experiments | 0 (stored) |
| 4 | all figures of the paper (`figures/`) | ~1 min |
| 5 | all tables of the paper (`paper/tables/*.tex`) and a check against the manuscript | seconds |
| 6 | unit tests | ~2 min |
| 7 | zip of figures, tables and results | seconds |

Recomputing every experiment from scratch takes about 2.5 hours on a Colab CPU.
The real-data experiment downloads about 420 MB of public intraday data from
[FutureSharks/financial-data](https://github.com/FutureSharks/financial-data) (sparse checkout of two folders).

## Package layout

```
pnpmf/
  wavelets.py     Daubechies filters (spectral factorization) and the non-circular MODWT
  frontends.py    s-local front-ends: MFDFA, MFDMA, MODWT-SF, wavelet leaders, CWT-max, MF-DXA
  partition.py    shards, halo exchange, local partition sums, exact pooling
  ql.py           separable quasi-likelihood criterion (Prop. 2, Lemma 1)
  priors.py       plug-and-play priors: concavity (NNLS projection), smoothness, denoisers
  admm.py         PnP-MF-ADMM, exact (Newton) and linearized local steps (Alg. 1)
  baselines.py    consensus on statistics (CSS), shard averaging, DGD, PG-EXTRA
  solvers.py      centralized reference solvers
  graphs.py       ring, torus, Erdos-Renyi, random geometric, star, complete graphs
  synth.py        fGn, multifractal random walk, binomial cascade, theoretical zeta(q)
  spectrum.py     Legendre spectrum
  data.py         EUR/USD and S&P 500 intraday shards
  experiments.py  every experiment of the paper (results/*.json)
  figures.py      every figure of the paper
  tables.py       every table of the paper
tests/            pytest suite
paper/            main.tex, supplement.tex, references.bib, tables/, figures/
```

## Minimal example

```python
import numpy as np
from pnpmf.synth import mrw
from pnpmf.frontends import make_frontend
from pnpmf.partition import distributed_stats
from pnpmf.ql import build_problem
from pnpmf.priors import ConcavePrior
from pnpmf.graphs import make_graph
from pnpmf.admm import pnp_mf_admm

N, K = 2**18, 16
qs = np.array([q for q in np.arange(-4, 4.01, 0.5) if q != 0])
x = mrw(N, 0.04, np.random.default_rng(0))
fe = make_frontend("WL", j1=4, j2=11)          # or "MFDFA1", "MFDMA0", "CWT", ...
logM, n, _ = distributed_stats(x, K, fe, qs)  # each node: its shard + halo
prob = build_problem(logM, n, fe, qs, N)
theta, hist = pnp_mf_admm(prob, make_graph("rgg", K), ConcavePrior(qs), iters=500)
zeta = theta[0][:, 1]                          # every node holds the same estimate
```

## Reproducibility notes

* All experiments are seeded; `results/*.json` were produced by `python -m pnpmf.experiments <name>`.
* Figures and tables are generated only from these JSON files.
* Part 5 of the notebook compares the generated tables with those included in the main paper.

## After uploading to GitHub

If the repository lives under another account or name, run
`python set_github_user.py <user> [--repo NAME]` to update the Colab badge, the notebook and the citation file.

## License

MIT (see `LICENSE`). The intraday data belong to their respective providers and are not redistributed here.
