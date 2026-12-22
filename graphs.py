"""Synthetic directed graphs for the PageRank experiments.

Every function returns a sparse CSR adjacency matrix W with one source per row:
W[j, i] = 1 when there is an edge j -> i. A dangling node is an empty row.
"""

import numpy as np
from scipy import sparse


def from_edges(source, target, n):
    """Adjacency matrix of the n-node graph with edges source[k] -> target[k]."""
    return sparse.csr_matrix((np.ones(len(source)), (source, target)), shape=(n, n))


def four_node():
    """Graph from the lecture slides: 0->1, 0->2, 1->2, 2->0. Node 3 is dangling."""
    return from_edges([0, 0, 1, 2], [1, 2, 2, 0], 4)


def rank_sink(n):
    """The last 3 nodes form a cycle that no edge leaves (n >= 5).

    The other nodes form a cycle too, and each one also links to a sink node.
    """
    m = n - 3
    rest = np.arange(m)
    sink = np.arange(3)
    source = np.concatenate([rest, rest, m + sink])
    target = np.concatenate([(rest + 1) % m, m + rest % 3, m + (sink + 1) % 3])
    return from_edges(source, target, n)


def communities(sizes, p_in, p_out, seed=0):
    """Directed stochastic block model, with nodes numbered group by group.

    Each edge exists with probability p_in inside a group and p_out between groups.
    """
    rng = np.random.default_rng(seed)

    def block(rows, cols, p):
        # Draw the number of edges, then their positions: same law as one coin
        # flip per pair, without building a dense matrix.
        cells = rows * cols
        edges = rng.choice(cells, rng.binomial(cells, p), replace=False)
        return sparse.csr_matrix(
            (np.ones(len(edges)), (edges // cols, edges % cols)), shape=(rows, cols)
        )

    W = sparse.bmat(
        [[block(a, b, p_in if i == j else p_out) for j, b in enumerate(sizes)]
         for i, a in enumerate(sizes)],
        format="csr",
    )
    W.setdiag(0)  # no self-links
    W.eliminate_zeros()
    return W


def random_graph(n, p, seed=0):
    """Random directed graph where each edge exists with probability p.

    Well connected when p is clearly larger than log(n) / n.
    """
    return communities([n], p, p, seed)

def real_graph(path="data/web-Stanford.txt.gz"):
    """Real graph from a SNAP edge list: one 'source target' pair per line."""

    edges = np.loadtxt(path, dtype=int)  # skips the lines starting with '#'
    
    nodes, index = np.unique(edges, return_inverse=True)

    source, target = index.reshape(-1, 2).T

    return from_edges(source, target, len(nodes))