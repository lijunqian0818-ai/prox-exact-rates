"""Independent small PEP models for n = 1 and n = 2 (PLAN.md E0.5).

Deliberately different from pep_common.build: the Gram basis consists of the POINTS and the
gradients (x_0, x_1, [x_2], g_0, g_1, [g_2], g_*), with x_* = 0; the subgradients are derived,
s_{t+1} = (x_t - x_{t+1})/alpha_t - g_t, s_* = -g_*.  Every inequality is written out by hand
(no loop over pairs, no shared constraint generator).  L = 1, R = 1.
"""
import numpy as np
import cvxpy as cp


def one_step(al):
    X0, X1, G0, G1, GS = np.eye(5)
    S1 = (X0 - X1) / al - G0
    Z = cp.Variable((5, 5), PSD=True)
    f0, f1, h1 = cp.Variable(), cp.Variable(), cp.Variable()

    def ip(u, v):
        return cp.sum(cp.multiply(0.5 * (np.outer(u, v) + np.outer(v, u)), Z))

    def sq(u):
        return ip(u, u)

    cons = [
        f0 - f1 - ip(G1, X0 - X1) - 0.5 * sq(G0 - G1) >= 0,
        f1 - f0 - ip(G0, X1 - X0) - 0.5 * sq(G1 - G0) >= 0,
        f0 - ip(GS, X0) - 0.5 * sq(G0 - GS) >= 0,
        -f0 + ip(G0, X0) - 0.5 * sq(GS - G0) >= 0,
        f1 - ip(GS, X1) - 0.5 * sq(G1 - GS) >= 0,
        -f1 + ip(G1, X1) - 0.5 * sq(GS - G1) >= 0,
        h1 + ip(GS, X1) >= 0,              # h_1 >= h_* + <s_*, x_1>,  s_* = -g_*
        -h1 + ip(S1, X1) >= 0,             # h_* >= h_1 + <s_1, -x_1>
        sq(X0) <= 1,
    ]
    prob = cp.Problem(cp.Maximize(f1 + h1), cons)
    prob.solve(solver="CLARABEL")
    return float(prob.value), prob.status


def two_steps(a0, a1):
    X0, X1, X2, G0, G1, G2, GS = np.eye(7)
    S1 = (X0 - X1) / a0 - G0
    S2 = (X1 - X2) / a1 - G1
    Z = cp.Variable((7, 7), PSD=True)
    f0, f1, f2, h1, h2 = cp.Variable(), cp.Variable(), cp.Variable(), cp.Variable(), cp.Variable()

    def ip(u, v):
        return cp.sum(cp.multiply(0.5 * (np.outer(u, v) + np.outer(v, u)), Z))

    def sq(u):
        return ip(u, u)

    cons = [
        # smooth convex interpolation, 12 ordered pairs among {0, 1, 2, *}
        f0 - f1 - ip(G1, X0 - X1) - 0.5 * sq(G0 - G1) >= 0,
        f0 - f2 - ip(G2, X0 - X2) - 0.5 * sq(G0 - G2) >= 0,
        f0 - ip(GS, X0) - 0.5 * sq(G0 - GS) >= 0,
        f1 - f0 - ip(G0, X1 - X0) - 0.5 * sq(G1 - G0) >= 0,
        f1 - f2 - ip(G2, X1 - X2) - 0.5 * sq(G1 - G2) >= 0,
        f1 - ip(GS, X1) - 0.5 * sq(G1 - GS) >= 0,
        f2 - f0 - ip(G0, X2 - X0) - 0.5 * sq(G2 - G0) >= 0,
        f2 - f1 - ip(G1, X2 - X1) - 0.5 * sq(G2 - G1) >= 0,
        f2 - ip(GS, X2) - 0.5 * sq(G2 - GS) >= 0,
        -f0 + ip(G0, X0) - 0.5 * sq(GS - G0) >= 0,
        -f1 + ip(G1, X1) - 0.5 * sq(GS - G1) >= 0,
        -f2 + ip(G2, X2) - 0.5 * sq(GS - G2) >= 0,
        # subgradient inequalities, 6 ordered pairs among {1, 2, *}
        h1 - h2 - ip(S2, X1 - X2) >= 0,
        h2 - h1 - ip(S1, X2 - X1) >= 0,
        h1 + ip(GS, X1) >= 0,
        h2 + ip(GS, X2) >= 0,
        -h1 + ip(S1, X1) >= 0,
        -h2 + ip(S2, X2) >= 0,
        sq(X0) <= 1,
    ]
    prob = cp.Problem(cp.Maximize(f2 + h2), cons)
    prob.solve(solver="CLARABEL")
    return float(prob.value), prob.status
