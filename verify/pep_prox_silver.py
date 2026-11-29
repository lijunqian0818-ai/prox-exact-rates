"""Feasibility screen: exact worst case of proximal GD with silver stepsizes.

Solves the performance estimation SDP for
    x_{t+1} = prox_{a_t h}(x_t - a_t grad f(x_t)),   F = f + h,
f convex 1-smooth, h closed convex proper, ||x_0 - x_*|| <= 1,
objective F(x_n) - F(x_*), and compares with the value conjectured in
Bok & Altschuler (arXiv:2412.05497, Appendix A.2):  1 / (4 rho^k - 4),  n = 2^k - 1.

Written from scratch (cvxpy); no third-party PEP code is used.
Usage: python theory/checks/pep_prox_silver.py [kmax]
"""
import sys
import numpy as np
import cvxpy as cp

RHO = 1 + np.sqrt(2)


def silver(k):
    n = 2 ** k - 1
    out = []
    for t in range(1, n + 1):
        v = 0
        while t % 2 == 0:
            t //= 2
            v += 1
        out.append(1 + RHO ** (v - 1))
    return out


def solve(steps, solver="CLARABEL", verbose=False):
    n = len(steps)
    # basis: d, g_0..g_n, g_*, s_1..s_n   (s_* = -g_*)
    dim = 1 + (n + 1) + 1 + n
    e = np.eye(dim)
    d = e[0]
    g = {i: e[1 + i] for i in range(n + 1)}
    g["*"] = e[n + 2]
    s = {i: e[n + 2 + i] for i in range(1, n + 1)}
    s["*"] = -g["*"]
    x = {"*": np.zeros(dim), 0: d}
    for i in range(n):
        x[i + 1] = x[i] - steps[i] * (g[i] + s[i + 1])

    G = cp.Variable((dim, dim), PSD=True)
    fv = cp.Variable(n + 1)
    hv = cp.Variable(n)
    f = {i: fv[i] for i in range(n + 1)}
    f["*"] = 0
    h = {i: hv[i - 1] for i in range(1, n + 1)}
    h["*"] = 0

    def ip(u, v):
        return cp.sum(cp.multiply(np.outer(u, v), G))

    cons, labels = [], []
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i != j:
                cons.append(f[i] >= f[j] + ip(g[j], x[i] - x[j]) + 0.5 * ip(g[i] - g[j], g[i] - g[j]))
                labels.append(("f", i, j))
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i != j:
                cons.append(h[i] >= h[j] + ip(s[j], x[i] - x[j]))
                labels.append(("h", i, j))
    cons.append(ip(d, d) <= 1)
    labels.append(("R", 0, 0))
    prob = cp.Problem(cp.Maximize(f[n] + h[n]), cons)
    prob.solve(solver=solver, verbose=verbose)
    duals = {lab: float(c.dual_value) for lab, c in zip(labels, cons)}
    return prob.value, duals, np.linalg.matrix_rank(G.value, tol=1e-6)


if __name__ == "__main__":
    kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    # sanity: constant step 1, known exact rate 1/(4N) for proximal gradient
    for N in (1, 2, 3):
        v, _, _ = solve([1.0] * N)
        print(f"sanity const step 1, N={N}: pep={v:.8f}  1/(4N)={1/(4*N):.8f}")
    for k in range(1, kmax + 1):
        st = silver(k)
        v, duals, rk = solve(st)
        conj = 1 / (4 * RHO ** k - 4)
        proven = RHO / (np.sqrt(2) * (4 * RHO ** k - 2))
        print(f"k={k} n={len(st)} pep={v:.9f} conj={conj:.9f} rel.gap={(v-conj)/conj:+.2e} "
              f"proven_ub={proven:.9f} rank(G)={rk}")
        if k <= 2:
            print("  nonzero duals:")
            for lab, val in duals.items():
                if abs(val) > 1e-6:
                    print(f"    {lab}: {val:.7f}")
