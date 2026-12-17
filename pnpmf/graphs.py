"""Communication graphs and the matrices used by the decentralized solvers."""
from __future__ import annotations

import numpy as np
import networkx as nx
import scipy.sparse as sp

__all__ = ["make_graph", "Graph"]


class Graph:
    def __init__(self, G: nx.Graph, name=""):
        G = nx.convert_node_labels_to_integers(G)
        if not nx.is_connected(G):
            raise ValueError("graph must be connected")
        self.G, self.name = G, name
        self.K = G.number_of_nodes()
        Adj = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
        self.Adj = sp.csr_matrix(Adj)
        self.deg = np.asarray(self.Adj.sum(1)).ravel()
        D = sp.diags(self.deg)
        self.Lm = sp.csr_matrix(D - self.Adj)       # signed Laplacian  L_-
        self.Lp = sp.csr_matrix(D + self.Adj)       # signless Laplacian L_+
        self.n_edges = G.number_of_edges()
        ev = np.linalg.eigvalsh(self.Lm.toarray())
        self.lam2 = float(ev[1])                    # algebraic connectivity
        self.lam_max = float(ev[-1])
        # Metropolis-Hastings weights (for consensus-type baselines)
        rows, cols, vals = [], [], []
        for i, j in G.edges():
            wij = 1.0 / (1 + max(self.deg[i], self.deg[j]))
            rows += [i, j]; cols += [j, i]; vals += [wij, wij]
        W = sp.csr_matrix((vals, (rows, cols)), shape=(self.K, self.K))
        W = W + sp.diags(1.0 - np.asarray(W.sum(1)).ravel())
        self.W = sp.csr_matrix(W)
        evW = np.sort(np.abs(np.linalg.eigvalsh(self.W.toarray())))
        self.slem = float(evW[-2])                  # second largest |eigenvalue|

    def apply(self, M, X):
        """Apply a K x K sparse matrix to node-stacked arrays X (K, ...)."""
        sh = X.shape
        return (M @ X.reshape(sh[0], -1)).reshape(sh)


def make_graph(kind, K, seed=0, **kw):
    rng = np.random.default_rng(seed)
    if kind == "ring":
        G = nx.cycle_graph(K)
    elif kind == "path":
        G = nx.path_graph(K)
    elif kind == "star":
        G = nx.star_graph(K - 1)
    elif kind == "complete":
        G = nx.complete_graph(K)
    elif kind == "grid":
        r = int(round(np.sqrt(K)))
        assert r * r == K, "grid needs a square K"
        G = nx.grid_2d_graph(r, r, periodic=True)
    elif kind == "er":
        p = kw.get("p", min(1.0, 2.0 * np.log(K) / K))
        s = seed
        while True:
            G = nx.erdos_renyi_graph(K, p, seed=int(s))
            if nx.is_connected(G):
                break
            s += 1000
    elif kind == "rgg":
        r = kw.get("radius", np.sqrt(2.0 * np.log(K) / (np.pi * K)) * 1.2)
        s = seed
        while True:
            G = nx.random_geometric_graph(K, r, seed=int(s))
            if nx.is_connected(G):
                break
            s += 1000
    else:
        raise ValueError(kind)
    return Graph(G, kind)
