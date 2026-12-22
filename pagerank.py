"""PageRank by power iteration, without ever forming the Google matrix

    G = alpha * (S + u d^T) + (1 - alpha) * v 1^T.
"""

import numpy as np
from scipy import sparse


def build_transition(W):
    """Return S = W^T D and d, where d[j] = 1 if node j is dangling, else 0.

    The columns of S sum to 1, except the dangling ones, which are zero.
    """
    outdegree = np.asarray(W.sum(axis=1)).ravel()
    d = (outdegree == 0).astype(float) # marks the dangling nodes 
    D = sparse.diags(1 / (outdegree + d))  # adding d avoids 0-division
    return (W.T @ D).tocsr(), d


def G_matvec(x, S, d, alpha, u, v):
    """Compute G x using only sparse and vector operations."""
    return alpha * (S @ x + u * (d @ x)) + (1 - alpha) * v * x.sum()


def power_iteration(S, d, alpha=0.85, u=None, v=None, tol=1e-10, max_iter=10000):
    """Repeat x <- G x, from the uniform vector, until ||G x - x||_1 <= tol.

    u (where dangling nodes jump) and v (where restarts land) are probability
    vectors, uniform by default. Return x, the residual history and the number
    of matvecs. The last residual is the one of the returned x.
    """
    n = len(d)
    x = np.full(n, 1 / n)
    u = x if u is None else u
    v = x if v is None else v # with probability  1 - alpha the navigator follows the v prob. dist. instead of
                              # the path, thats the personalization vector 
    residuals = []
    for matvecs in range(1, max_iter + 1):
        Gx = G_matvec(x, S, d, alpha, u, v)
        residuals.append(np.abs(Gx - x).sum())
        if residuals[-1] <= tol:
            return x, residuals, matvecs
        x = Gx
    raise RuntimeError(f"no convergence in {max_iter} iterations")
