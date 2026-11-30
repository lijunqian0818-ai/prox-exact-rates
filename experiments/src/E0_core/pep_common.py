"""Performance-estimation SDP for proximal gradient descent: primal and dual forms.

    x_{t+1} = prox_{a_t h}(x_t - a_t grad f(x_t)),  F = f + h,
    f convex L-smooth, h closed convex proper, ||x_0 - x_*|| <= R, objective F(x_n) - F(x_*).

Basis of the Gram space (general case): d = x_0 - x_*, g_0..g_n, g_*, s_1..s_n  (s_* = -g_*).
Variants: has_h=False (h = 0: s = 0, g_* = 0, basis d, g_0..g_n);
          has_f=False (f = 0: g = 0, s_* = 0, basis d, s_1..s_n).
Every constraint k reads   a_k . F + <A_k, G> >= 0   (F = vector of function values, f_* = h_* = 0).

Written from scratch on top of cvxpy; same primal model as verify/pep_prox_silver.py (paper, appendix "Experimental details",
"The performance-estimation problem").
"""
import time
import warnings

import numpy as np
import cvxpy as cp

DEFAULT = {}
TIGHT = dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10, max_iter=500)
SCS_OPTS = dict(eps_abs=1e-9, eps_rel=1e-9, max_iters=200000)


class Model:
    pass


def build(steps, L=1.0, has_f=True, has_h=True):
    n = len(steps)
    names = ["d"]
    if has_f:
        names += [f"g{i}" for i in range(n + 1)]
        if has_h:
            names += ["g*"]
    if has_h:
        names += [f"s{i}" for i in range(1, n + 1)]
    dim = len(names)
    pos = {nm: k for k, nm in enumerate(names)}
    e = np.eye(dim)
    zero = np.zeros(dim)
    d = e[0]
    g, s = {}, {}
    for i in range(n + 1):
        g[i] = e[pos[f"g{i}"]] if has_f else zero
    g["*"] = e[pos["g*"]] if (has_f and has_h) else zero
    for i in range(1, n + 1):
        s[i] = e[pos[f"s{i}"]] if has_h else zero
    s["*"] = -g["*"]
    x = {"*": zero, 0: d}
    for i in range(n):
        x[i + 1] = x[i] - steps[i] * (g[i] + s[i + 1])

    nf = (n + 1) if has_f else 0
    nh = n if has_h else 0
    nF = nf + nh

    def fvec(i):
        v = np.zeros(nF)
        if i != "*":
            v[i] = 1
        return v

    def hvec(i):
        v = np.zeros(nF)
        if i != "*":
            v[nf + i - 1] = 1
        return v

    def sym(u, v):
        return 0.5 * (np.outer(u, v) + np.outer(v, u))

    labels, a, A = [], [], []
    if has_f:
        fpts = list(range(n + 1)) + ["*"]
        for i in fpts:
            for j in fpts:
                if i != j:
                    labels.append(("f", i, j))
                    a.append(fvec(i) - fvec(j))
                    A.append(-sym(g[j], x[i] - x[j]) - (0.5 / L) * np.outer(g[i] - g[j], g[i] - g[j]))
    if has_h:
        hpts = list(range(1, n + 1)) + ["*"]
        for i in hpts:
            for j in hpts:
                if i != j:
                    labels.append(("h", i, j))
                    a.append(hvec(i) - hvec(j))
                    A.append(-sym(s[j], x[i] - x[j]))
    obj = np.zeros(nF)
    if has_f:
        obj += fvec(n)
    if has_h:
        obj += hvec(n)
    M = Model()
    M.n, M.dim, M.names, M.pos, M.labels = n, dim, names, pos, labels
    M.a = np.array(a)
    M.A = np.array(A)
    M.Aflat = M.A.reshape(len(A), dim * dim)
    M.obj, M.D, M.nF, M.nf, M.nh = obj, np.outer(d, d), nF, nf, nh
    M.steps, M.L, M.has_f, M.has_h = list(steps), L, has_f, has_h
    M.x, M.g, M.s = x, g, s
    return M


def _solve(prob, solver, opts):
    t0 = time.perf_counter()
    status, warn = "error", ""
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            prob.solve(solver=solver, **opts)
            warn = "; ".join(sorted({str(w.message)[:80] for w in wl}))
        status = prob.status
    except Exception as ex:  # solver error: recorded, never hidden
        status = "error:" + type(ex).__name__
        warn = str(ex)[:200]
    return status, warn, time.perf_counter() - t0


def solve_primal(M, R=1.0, solver="CLARABEL", opts=None):
    opts = DEFAULT if opts is None else opts
    G = cp.Variable((M.dim, M.dim), PSD=True)
    F = cp.Variable(M.nF)
    gv = cp.reshape(G, (M.dim * M.dim,), order="F")
    cons = [M.a @ F + M.Aflat @ gv >= 0, cp.sum(cp.multiply(M.D, G)) <= R * R]
    prob = cp.Problem(cp.Maximize(M.obj @ F), cons)
    status, warn, dt = _solve(prob, solver, opts)
    ok = G.value is not None and F.value is not None
    return dict(status=status, warn=warn, time=dt, value=(float(prob.value) if ok and prob.value is not None else np.nan),
                G=(0.5 * (G.value + G.value.T) if ok else None), F=(np.array(F.value) if ok else None))


def solve_dual(M, R=1.0, solver="CLARABEL", opts=None, support=None):
    opts = DEFAULT if opts is None else opts
    K = len(M.labels)
    m = cp.Variable(K, nonneg=True)
    S = cp.Variable((M.dim, M.dim), PSD=True)
    tau = cp.Variable()
    quad = cp.reshape(M.Aflat.T @ m, (M.dim, M.dim), order="F")
    cons = [M.a.T @ m == -M.obj, tau * M.D - quad == S]
    if support is not None:
        for k, lab in enumerate(M.labels):
            if lab not in support:
                cons.append(m[k] == 0)
    prob = cp.Problem(cp.Minimize(tau * R * R), cons)
    status, warn, dt = _solve(prob, solver, opts)
    ok = m.value is not None and tau.value is not None
    return dict(status=status, warn=warn, time=dt, value=(float(prob.value) if ok and prob.value is not None else np.nan),
                m=(np.array(m.value) if ok else None), tau=(float(tau.value) if ok else np.nan))


# ---------------------------------------------------------------------------------------------
# Back-up witness procedure (margin SDP); fixed on 2026-11-28, after the first run (paper, appendix "Experimental details",
# "Witness recovery")
def solve_margin(M, floor, R=1.0, solver="CLARABEL", opts=None):
    """Margin SDP (fallback way of FINDING a witness; the witness is verified independently):
        max t  s.t.  a_k.F + <A_k,G> >= t,  R^2 - <D,G> >= t,  obj.F - floor >= t,  G PSD."""
    opts = TIGHT if opts is None else opts
    G = cp.Variable((M.dim, M.dim), PSD=True)
    F = cp.Variable(M.nF)
    t = cp.Variable()
    gv = cp.reshape(G, (M.dim * M.dim,), order="F")
    cons = [M.a @ F + M.Aflat @ gv >= t, R * R - cp.sum(cp.multiply(M.D, G)) >= t, M.obj @ F - floor >= t]
    prob = cp.Problem(cp.Maximize(t), cons)
    status, warn, dt = _solve(prob, solver, opts)
    ok = G.value is not None and F.value is not None and t.value is not None
    return dict(status=status, warn=warn, time=dt, t=(float(t.value) if ok else np.nan),
                G=(0.5 * (G.value + G.value.T) if ok else None), F=(np.array(F.value) if ok else None))


def polish_dual(M, m):
    """Clip negative multipliers, then the minimum-norm correction restoring a^T m = -obj (tau unchanged)."""
    m0 = np.clip(np.asarray(m, dtype=float), 0.0, None)
    corr = np.linalg.lstsq(M.a.T, -M.obj - M.a.T @ m0, rcond=None)[0]
    return m0 + corr


def scaled_model(M, lam, phi):
    """Diagonal change of variables G = Lam Gt Lam, F = phi Ft, every inequality row divided by phi.
    lam: vector of length dim with lam[0] = 1 (so D is unchanged).  Equivalent problem; value_t = value / phi."""
    lam = np.asarray(lam, dtype=float)
    assert lam[0] == 1.0
    M2 = Model()
    M2.__dict__.update(M.__dict__)
    M2.A = M.A * lam[None, :, None] * lam[None, None, :] / phi
    M2.Aflat = M2.A.reshape(len(M2.A), M.dim * M.dim)
    M2._lam, M2._phi = lam, phi
    return M2


def unscale_primal(M2, pr):
    """Map a primal solution of scaled_model back to the original variables."""
    if pr["G"] is None:
        return None, None
    lam = M2._lam
    return pr["G"] * lam[:, None] * lam[None, :], pr["F"] * M2._phi


def unscale_dual(M2, du):
    """(m, tau) in the original variables: multipliers unchanged, tau = phi * tau_t."""
    if du["m"] is None:
        return None, np.nan
    return du["m"], du["tau"] * M2._phi
