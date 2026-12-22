"""Check pagerank.py on the 4-node graph of the slides: python check_four_node.py

The graph is small enough to write G as a dense matrix and solve exactly.
"""

import numpy as np

from graphs import four_node
from pagerank import G_matvec, build_transition, power_iteration

alpha, tol = 0.85, 1e-10
u = v = np.full(4, 1 / 4)

# P copied from the slides (column j = where node j sends its score).
P = np.array([[0,   0, 1, 1/4],
              [1/2, 0, 0, 1/4],
              [1/2, 1, 0, 1/4],
              [0,   0, 0, 1/4]])
G = alpha * P + (1 - alpha) * np.outer(v, np.ones(4))

# 1. The transition matrix is the one in the slides.
S, d = build_transition(four_node())
assert np.allclose(S.toarray() + np.outer(u, d), P)

# 2. G_matvec gives the same product as the dense G.
z = np.array([0.1, 0.2, 0.3, 0.5])
assert np.allclose(G_matvec(z, S, d, alpha, u, v), G @ z)

# 3. Power iteration finds the solution of (I - alpha P) x = (1 - alpha) v.
x, residuals, matvecs = power_iteration(S, d, alpha, tol=tol)
exact = np.linalg.solve(np.eye(4) - alpha * P, (1 - alpha) * v)
error = np.abs(x - exact).sum()
assert error <= tol / (1 - alpha)  # error bound from the slides

# 4. The result is a probability vector.
assert np.all(x > 0) and np.isclose(x.sum(), 1)

print("node  power iteration  exact")
for i in range(4):
    print(f"{i:4}  {x[i]:15.10f}  {exact[i]:.10f}")
print(f"matvecs: {matvecs}, residual: {residuals[-1]:.1e}, error: {error:.1e}")
print("All checks passed.")
