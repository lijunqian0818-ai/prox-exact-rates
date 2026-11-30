"""Numerical search for a sparse dual certificate of the three-step silver bound (proximal gradient descent).

Certificate form (L = 1, x_* = 0, d = x_0 - x_*):
    tau*||d||^2 - (F(x_3) - F(x_*)) = sum lam_ij Qf_ij + sum mu_ij Qh_ij + <S, G>,  S PSD,
with
    Qf_ij = f_i - f_j - <g_j, x_i - x_j> - 1/2 ||g_i - g_j||^2 >= 0   (i,j in {0,1,2,3,*})
    Qh_ij = h_i - h_j - <s_j, x_i - x_j> >= 0                           (i,j in {1,2,3,*})
Basis of the Gram space: d, g0, g1, g2, g3, g*, s1, s2, s3  (s_* = -g_*).

This file only provides the numerical machinery (used by the exploration and by the
(a,b,a) scan); the exact certificate is verified in thmB_verify.py.
"""
import numpy as np
import cvxpy as cp

NAMES = ["d", "g0", "g1", "g2", "g3", "g*", "s1", "s2", "s3"]


def build(steps):
    n = len(steps)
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
    nlin = (n + 1) + n  # f0..fn, h1..hn

    def fvec(i):
        v = np.zeros(nlin)
        if i != "*":
            v[i] = 1
        return v

    def hvec(i):
        v = np.zeros(nlin)
        if i != "*":
            v[n + i] = 1
        return v

    def sym(u, v):
        return 0.5 * (np.outer(u, v) + np.outer(v, u))

    cons = {}
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i != j:
                A = -sym(g[j], x[i] - x[j]) - 0.5 * np.outer(g[i] - g[j], g[i] - g[j])
                cons[("f", i, j)] = (fvec(i) - fvec(j), A)
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i != j:
                A = -sym(s[j], x[i] - x[j])
                cons[("h", i, j)] = (hvec(i) - hvec(j), A)
    obj = fvec(n) + hvec(n)
    D = np.outer(d, d)
    return cons, obj, D, dim


def dual(steps, tau=None, support=None, weights=None, zero=(), fixed=None, solver="CLARABEL"):
    """Solve the dual.  tau=None: minimize tau.  Otherwise tau fixed and minimize
    the weighted l1 norm of the multipliers.  support: iterable of allowed labels."""
    cons, obj, D, dim = build(steps)
    labs = list(cons)
    m = cp.Variable(len(labs), nonneg=True)
    S = cp.Variable((dim, dim), PSD=True)
    t = cp.Variable() if tau is None else tau
    lin = sum(m[k] * cons[l][0] for k, l in enumerate(labs))
    quad = sum(m[k] * cons[l][1] for k, l in enumerate(labs))
    C = [lin == -obj, t * D - quad == S]
    for k, l in enumerate(labs):
        if (support is not None and l not in support) or l in zero:
            C.append(m[k] == 0)
        if fixed and l in fixed:
            C.append(m[k] == fixed[l])
    if tau is None:
        o = cp.Minimize(t)
    else:
        w = np.ones(len(labs)) if weights is None else np.array([weights.get(l, 1.0) for l in labs])
        o = cp.Minimize(w @ m)
    p = cp.Problem(o, C)
    try:
        p.solve(solver=solver)
    except cp.SolverError:
        return None
    if p.status not in ("optimal", "optimal_inaccurate"):
        return None
    return dict(status=p.status, value=p.value, tau=(t.value if tau is None else tau),
                mult={l: float(m.value[k]) for k, l in enumerate(labs)}, S=S.value)


if __name__ == "__main__":
    r2 = np.sqrt(2)
    steps = [r2, 2.0, r2]
    tau = 1 / (4 * (2 + 2 * r2))
    r = dual(steps)
    print("min tau", r["tau"], "target", tau, "diff", r["tau"] - tau)
    for l, v in r["mult"].items():
        if v > 1e-6:
            print("  ", l, f"{v:.8f}")
