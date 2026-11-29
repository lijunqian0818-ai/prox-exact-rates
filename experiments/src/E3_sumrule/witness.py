"""Primal-side witnesses (PLAN.md section 2.3): recovery from a Gram matrix, LP repair of the
function values, floating-point check (V1), exact rational check (V2), explicit instance (V3).

A witness is finite data  d = x_0 - x_*,  g_0..g_n, g_*,  s_1..s_n  (vectors in R^r),
f_0..f_n, h_1..h_n  (with x_* = 0, f_* = h_* = 0, s_* = -g_*), the iterates being DEFINED by
x_{t+1} = x_t - a_t (g_t + s_{t+1}).  If all smooth-convex interpolation inequalities (L = 1),
all subgradient inequalities and ||d||^2 <= 1 hold, the interpolation theorems of
Taylor-Hendrickx-Glineur give functions (f, h) realising the data, so F(x_n) - F_* = f_n + h_n
is attained by proximal gradient descent on an actual instance in dimension r.

`check_data` is written with explicit formulas (it does not use the matrices of pep.build) and
works for floats and for fractions.Fraction alike.
"""
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

ETAS = (1e-12, 1e-10, 1e-8)


def check_data(steps, d, g, gstar, s, f, h, half=0.5):
    """Return (min slack over all inequalities, ||d||^2, objective f_n + h_n).

    d: vector; g: list of n+1 vectors (g_0..g_n); gstar: vector; s: list of n vectors (s_1..s_n);
    f: list of n+1 numbers; h: list of n numbers.  Generic in the number type."""
    n = len(steps)

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))

    def sub(u, v):
        return [a - b for a, b in zip(u, v)]

    zero = [d[0] * 0 for _ in d]
    X = [list(d)]
    for t in range(n):
        X.append([xi - steps[t] * (gi + si) for xi, gi, si in zip(X[t], g[t], s[t])])
    fpts = [(X[i], list(g[i]), f[i]) for i in range(n + 1)] + [(zero, list(gstar), zero[0])]
    hpts = [(X[i], list(s[i - 1]), h[i - 1]) for i in range(1, n + 1)]
    hpts.append((zero, [-a for a in gstar], zero[0]))
    slacks = []
    for i, (xi, gi, fi) in enumerate(fpts):
        for j, (xj, gj, fj) in enumerate(fpts):
            if i != j:
                dg = sub(gi, gj)
                slacks.append(fi - fj - dot(gj, sub(xi, xj)) - half * dot(dg, dg))
    for i, (xi, si, hi) in enumerate(hpts):
        for j, (xj, sj, hj) in enumerate(hpts):
            if i != j:
                slacks.append(hi - hj - dot(sj, sub(xi, xj)))
    return min(slacks), dot(d, d), f[n] + h[n - 1]


def split(F, v, n):
    """Rows of the factor F (m x r) -> named vectors; v -> f, h."""
    d = F[0]
    g = [F[1 + i] for i in range(n + 1)]
    gstar = F[n + 2]
    s = [F[n + 2 + i] for i in range(1, n + 1)]
    return d, g, gstar, s, list(v[:n + 1]), list(v[n + 1:])


def exact_step(a):
    """Exact rational used for the stepsize in V2: the nominal grid rational when the float is
    (to 1e-13) a rational with denominator <= 100000, otherwise the float's exact dyadic value."""
    fr = Fraction(float(a))
    nom = fr.limit_denominator(100000)
    if abs(float(nom) - float(a)) < 1e-13:
        return nom, "nominal"
    return fr, "dyadic"


def recover(B, steps, G, c, do_v2=True):
    """PLAN 2.3 steps 1-6.  Returns dict (found, v1, v2, obj, rank, eta, ...) -- obj is the
    float objective of the repaired data; 'found' means LP feasible and V1 passed."""
    n = B["n"]
    w, V = np.linalg.eigh(G)
    w = np.clip(w, 0.0, None)
    if w.max() <= 0:
        return dict(found=False, why="zero_gram")
    keep = w > 1e-10 * w.max()
    F = V[:, keep] * np.sqrt(w[keep])
    nd = np.linalg.norm(F[0])
    if nd <= 0:
        return dict(found=False, why="zero_d")
    F = F * ((1.0 - 1e-12) / nd)
    Gw = F @ F.T
    qk = np.einsum("kij,ij->k", B["AM"], Gw)
    out = dict(found=False, why="lp_infeasible", rank=int(keep.sum()))
    for eta in ETAS:
        res = linprog(-B["obj"], A_ub=-B["LIN"], b_ub=qk - eta, bounds=[(None, None)] * B["nl"],
                      method="highs",
                      options=dict(primal_feasibility_tolerance=1e-10,
                                   dual_feasibility_tolerance=1e-10))
        # (HiGHS's default feasibility tolerance 1e-7 reports "optimal" for LPs whose margin
        #  version is infeasible; 1e-10 is the smallest value HiGHS accepts.)
        if res.status != 0:
            out["why"] = "lp_status_%d" % res.status
            break  # a larger margin cannot become feasible
        d, g, gstar, s, f, h = split(F, res.x, n)
        ms, dd, ob = check_data([float(a) for a in steps], d, g, gstar, s, f, h)
        if ms >= 0 and dd <= 1.0:
            out.update(found=True, v1=True, eta=eta, obj=float(ob), why="",
                       F=F, v=np.array(res.x))
            break
        out["why"] = "v1_failed"
    if not out["found"]:
        return out
    out["v2"] = None
    if do_v2:
        out.update(verify_exact(steps, F, out["v"], n, c))
    return out


def verify_exact(steps, F, v, n, c_float):
    """V2: exact rational arithmetic on the SAME finite data (floats read as dyadic rationals)."""
    st, kinds = [], []
    for a in steps:
        e, k = exact_step(a)
        st.append(e)
        kinds.append(k)
    Fq = [[Fraction(float(x)) for x in row] for row in F]
    vq = [Fraction(float(x)) for x in v]
    d, g, gstar, s, f, h = split(Fq, vq, n)
    ms, dd, ob = check_data(st, d, g, gstar, s, f, h, half=Fraction(1, 2))
    c = Fraction(1) / (4 * sum(st))
    ok = (ms >= 0) and (dd <= 1) and (ob > c)
    return dict(v2=bool(ok), v2_feasible=bool(ms >= 0 and dd <= 1),
                v2_delta=float((ob - c) / c), v2_step="+".join(sorted(set(kinds))))


# ----------------------------------------------------------------------------- V3
def _prox_maxaffine(z, P, beta, alpha):
    """argmin_x  max_j (beta_j + <P_j, x>) + ||x - z||^2 / (2 alpha), via its dual QP on the
    simplex:  max_lam  lam.(beta + P z) - (alpha/2) ||P^T lam||^2 ;  x = z - alpha P^T lam."""
    # The number of pieces is <= 5, so the QP is solved by enumerating active sets (KKT systems
    # solved by least squares); an interior-point solve was only accurate to ~1e-7 here.
    import itertools
    k = P.shape[0]
    best = None
    for size in range(1, k + 1):
        for A in itertools.combinations(range(k), size):
            A = list(A)
            PA = P[A]
            M = np.zeros((size + 1, size + 1))
            M[:size, :size] = -alpha * PA @ PA.T
            M[:size, size] = -1.0
            M[size, :size] = 1.0
            rhs = np.concatenate([-(beta[A] + PA @ z), [1.0]])
            sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
            lam, t = sol[:size], sol[size]
            x = z - alpha * (PA.T @ lam)
            vals = beta + P @ x
            viol = max(float(np.max(-lam)), float(np.max(vals - t)),
                       float(np.max(np.abs(vals[A] - t))), abs(float(lam.sum()) - 1.0))
            if best is None or viol < best[0]:
                best = (viol, x)
            if viol <= 1e-13:
                return x
    return best[1]


def explicit_instance(steps, F, v, n):
    """V3: build explicit (f, h) from the data and RUN proximal gradient descent.

    h(x)  = max_j [h_j + <s_j, x - x_j>]                       (j in {1..n, *})
    f     = (psi + 1/2||.||^2)^*,  psi(u) = max_i [psi_i + <x_i - g_i, u - g_i>],
            psi_i = <g_i, x_i> - f_i - 1/2||g_i||^2             (i in {0..n, *})
    so that grad f(x) = prox_psi(x) and f(x) = <x, u> - psi(u) - 1/2||u||^2 at u = grad f(x).
    Returns the trajectory gap and its distance to the data."""
    d, g, gstar, s, f, h = split(F, v, n)
    r = F.shape[1]
    X = [np.array(d)]
    for t in range(n):
        X.append(X[t] - steps[t] * (g[t] + s[t]))
    xs = X + [np.zeros(r)]
    gs = [np.array(a) for a in g] + [np.array(gstar)]
    fs = list(f) + [0.0]
    Pp = np.array([xs[i] - gs[i] for i in range(n + 2)])
    bp = np.array([gs[i] @ xs[i] - fs[i] - 0.5 * gs[i] @ gs[i] - Pp[i] @ gs[i]
                   for i in range(n + 2)])
    hx = X[1:] + [np.zeros(r)]
    hsub = [np.array(a) for a in s] + [-np.array(gstar)]
    hv = list(h) + [0.0]
    Ph = np.array(hsub)
    bh = np.array([hv[j] - hsub[j] @ hx[j] for j in range(n + 1)])

    def grad_f(x):
        return _prox_maxaffine(x, Pp, bp, 1.0)

    def f_val(x):
        u = grad_f(x)
        return x @ u - np.max(bp + Pp @ u) - 0.5 * u @ u

    def h_val(x):
        return np.max(bh + Ph @ x)

    x = np.array(d, dtype=float)
    traj_err = 0.0
    for t in range(n):
        gt = grad_f(x)
        traj_err = max(traj_err, float(np.abs(gt - gs[t]).max()))
        x = _prox_maxaffine(x - steps[t] * gt, Ph, bh, steps[t])
        traj_err = max(traj_err, float(np.abs(x - X[t + 1]).max()))
    gap = (f_val(x) + h_val(x)) - (f_val(np.zeros(r)) + h_val(np.zeros(r)))
    return dict(v3_gap=float(gap), v3_data_obj=float(f[n] + h[n - 1]),
                v3_traj_err=traj_err, v3_gap_err=float(abs(gap - (f[n] + h[n - 1]))))
