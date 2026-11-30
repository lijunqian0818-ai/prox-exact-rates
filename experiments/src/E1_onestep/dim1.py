"""One-dimensional one-step worst case, by a decomposition into convex subproblems (experiment E1(b)).

Normalisation x_* = 0, x_0 = 1.  Fix x_1 = xi.  Unknowns z = (g0, g1, gs, f0, f1); s1 = (1 - xi)/alpha - g0.
Inner problem v(alpha; xi) = max f1 + s1*xi subject to the six smooth-convex interpolation inequalities
(convex: affine minus convex quadratic >= 0) and (s1 + gs)*xi >= 0.  Convex QCQP -> SOCP, solved with
CLARABEL called directly (no cvxpy overhead); feasibility is re-checked with numpy.
"""
import math

import numpy as np
import scipy.sparse as sp
import clarabel

IG0, IG1, IGS, IF0, IF1 = range(5)
PAIRS = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]      # index 2 = '*'
GI = [IG0, IG1, IGS]
FI = [IF0, IF1, None]
_SET = clarabel.DefaultSettings()
_SET.verbose = False
_SET.tol_gap_abs = 1e-10
_SET.tol_gap_rel = 1e-10
_SET.tol_feas = 1e-10
_SET.max_iter = 200
_P = sp.csc_matrix((5, 5))


def slacks(al, xi, z):
    """The six interpolation slacks and the subgradient slack, recomputed with numpy."""
    X = (1.0, xi, 0.0)
    g = (z[IG0], z[IG1], z[IGS])
    f = (z[IF0], z[IF1], 0.0)
    q = [f[i] - f[j] - g[j] * (X[i] - X[j]) - 0.5 * (g[i] - g[j]) ** 2 for i, j in PAIRS]
    s1 = (1.0 - xi) / al - z[IG0]
    return np.array(q), (s1 + z[IGS]) * xi, s1


def inner(al, xi):
    """Returns (value, status, max_violation, z).  value = -inf if infeasible, nan if the solve failed."""
    X = (1.0, xi, 0.0)
    rowsA, b, cones = [], [], []
    if xi != 0.0:
        sg = 1.0 if xi > 0 else -1.0
        r = np.zeros(5)
        r[IG0], r[IGS] = sg, -sg                 # s = sg*((1-xi)/al - g0 + gs) >= 0
        rowsA.append(r)
        b.append(sg * (1.0 - xi) / al)
        cones.append(clarabel.NonnegativeConeT(1))
    for i, j in PAIRS:
        t = np.zeros(5)                          # t = f_i - f_j - g_j (x_i - x_j)
        if FI[i] is not None:
            t[FI[i]] += 1.0
        if FI[j] is not None:
            t[FI[j]] -= 1.0
        t[GI[j]] -= (X[i] - X[j])
        u = np.zeros(5)
        u[GI[i]] += 1.0
        u[GI[j]] -= 1.0
        rowsA += [-t, -t, -u]                    # (t + 1/2, t - 1/2, u) in SOC  <=>  u^2 <= 2 t
        b += [0.5, -0.5, 0.0]
        cones.append(clarabel.SecondOrderConeT(3))
    q = np.zeros(5)
    q[IF1] = -1.0
    q[IG0] = xi                                  # minimise -(f1 - xi*g0); constant xi(1-xi)/al added below
    solver = clarabel.DefaultSolver(_P, q, sp.csc_matrix(np.array(rowsA)), np.array(b), cones, _SET)
    sol = solver.solve()
    st = str(sol.status)
    if "PrimalInfeasible" in st:
        return -math.inf, st, math.nan, None
    if "Solved" not in st:
        return math.nan, st, math.nan, None
    z = np.array(sol.x)
    qs, lin, s1 = slacks(al, xi, z)
    viol = max(0.0, -qs.min(), -lin)
    val = z[IF1] + s1 * xi
    return float(val), st, float(viol), z


def v_of(al, xi, stats=None):
    val, st, viol, _ = inner(al, xi)
    if stats is not None:
        stats[st] = stats.get(st, 0) + 1
        if viol == viol and viol > stats.get("_max_viol", 0.0):
            stats["_max_viol"] = viol
    if val != val or (viol == viol and viol > 1e-8):
        if stats is not None:
            stats["_rejected"] = stats.get("_rejected", 0) + 1
        return -math.inf
    return val


def golden(fun, lo, hi, tol=1e-8):
    gr = (math.sqrt(5) - 1) / 2
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = fun(c), fun(d)
    best = (fc, c) if fc >= fd else (fd, d)
    while hi - lo > tol:
        if fc >= fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = fun(c)
            best = max(best, (fc, c))
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = fun(d)
            best = max(best, (fd, d))
    return best


def scan(al, h=1e-3, lim=1.5, extra=(), max_refine=60, refine=True):
    """Grid scan of v(al; .) on [-lim, lim] with mesh h (+ extra points), three segments xi<0, xi=0, xi>0,
    golden-section refinement of every candidate peak.  Returns a dict."""
    stats = {}
    nside = int(round(lim / h))
    xs = sorted(set([k * h for k in range(-nside, nside + 1)] + [float(e) for e in extra if -lim <= e <= lim] + [0.0]))
    vals = [v_of(al, x, stats) for x in xs]
    xs_a, vals_a = np.array(xs), np.array(vals)
    peaks = []
    for seg in (xs_a < 0, xs_a == 0, xs_a > 0):
        idx = np.where(seg)[0]
        for pos, i in enumerate(idx):
            if not np.isfinite(vals_a[i]):
                continue
            left = vals_a[idx[pos - 1]] if pos > 0 else -math.inf
            right = vals_a[idx[pos + 1]] if pos + 1 < len(idx) else -math.inf
            if vals_a[i] >= left and vals_a[i] >= right:
                lo = xs_a[idx[pos - 1]] if pos > 0 else xs_a[i]
                hi = xs_a[idx[pos + 1]] if pos + 1 < len(idx) else xs_a[i]
                # stay inside the segment: next to 0 the bracket ends 1e-9 away from 0
                if xs_a[i] < 0 and pos + 1 == len(idx):
                    hi = -1e-9
                if xs_a[i] > 0 and pos == 0:
                    lo = 1e-9
                peaks.append(dict(xi=float(xs_a[i]), v=float(vals_a[i]), lo=float(lo), hi=float(hi)))
    peaks.sort(key=lambda p: -p["v"])
    n_cand = len(peaks)
    refined = []
    if refine:
        for p in peaks[:max_refine]:
            if p["hi"] - p["lo"] > 1e-8:
                bv, bx = golden(lambda t: v_of(al, t, stats), p["lo"], p["hi"])
            else:
                bv, bx = p["v"], p["xi"]
            if p["v"] > bv:
                bv, bx = p["v"], p["xi"]
            refined.append(dict(xi_grid=p["xi"], v_grid=p["v"], xi_ref=float(bx), v_ref=float(bv)))
    k = int(np.nanargmax(np.where(np.isfinite(vals_a), vals_a, -np.inf)))
    grid_max, grid_arg = float(vals_a[k]), float(xs_a[k])
    if refined:
        br = max(refined, key=lambda r: r["v_ref"])
        best, best_xi = (br["v_ref"], br["xi_ref"]) if br["v_ref"] >= grid_max else (grid_max, grid_arg)
    else:
        best, best_xi = grid_max, grid_arg
    return dict(xs=xs_a, vals=vals_a, grid_max=grid_max, grid_arg=grid_arg, best=best, best_xi=best_xi,
                n_candidates=n_cand, n_refined=len(refined), refined=refined, stats=stats,
                at_endpoint=bool(abs(abs(best_xi) - lim) < 1e-12))


# ----------------------------------------------------------------------------- V3: explicit instance
def explicit_instance(al, xi, z):
    """Explicit one-dimensional (f, h) interpolating the data, by the conjugate construction behind the
    smooth convex interpolation theorem (Taylor-Hendrickx-Glineur): f = (phi + |.|^2/2)^*, with phi the
    max of the affine minorants of f^* - |.|^2/2 at the data; h = max of the two affine minorants.
    Returns callables f, df, h, prox."""
    X = np.array([1.0, xi, 0.0])
    g = np.array([z[IG0], z[IG1], z[IGS]])
    fv = np.array([z[IF0], z[IF1], 0.0])
    c = X - g                                   # slopes of phi
    phi_i = g * X - fv - 0.5 * g * g
    icpt = phi_i - c * g                        # phi(t) = max_i (icpt_i + c_i t)

    def phi(t):
        return float(np.max(icpt + c * t))

    def argmax_g(x):
        cands = list(x - c)
        for i in range(3):
            for k in range(i + 1, 3):
                if abs(c[i] - c[k]) > 1e-14:
                    cands.append((icpt[k] - icpt[i]) / (c[i] - c[k]))
        vals = [t * x - 0.5 * t * t - phi(t) for t in cands]
        k = int(np.argmax(vals))
        return cands[k], vals[k]

    s1 = (1.0 - xi) / al - z[IG0]
    ss = -z[IGS]
    h1 = s1 * xi

    def f(x):
        return argmax_g(x)[1]

    def df(x):
        return argmax_g(x)[0]

    def h(x):
        return max(h1 + s1 * (x - xi), ss * x)

    def prox(v, a):
        cands = [v - a * s1, v - a * ss]
        if abs(s1 - ss) > 1e-14:
            cands.append((h1 - s1 * xi) / (ss - s1))
        vals = [h(u) + (u - v) ** 2 / (2 * a) for u in cands]
        return cands[int(np.argmin(vals))]

    return f, df, h, prox
