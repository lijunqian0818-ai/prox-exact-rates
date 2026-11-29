"""Performance-estimation SDP for proximal gradient descent (L = 1, R = 1), primal and dual form.

    x_{t+1} = prox_{a_t h}(x_t - a_t grad f(x_t)),  F = f + h,
    f convex 1-smooth, h closed convex proper, ||x_0 - x_*|| <= 1, objective F(x_n) - F(x_*).

Both forms are assembled directly in CLARABEL's standard form (no cvxpy), because E3 needs
several 10^5 solves.  The constraint data follow theory/checks/thmB_search.py::build:

    Qf_ij = f_i - f_j - <g_j, x_i - x_j> - 1/2 ||g_i - g_j||^2 >= 0   (i != j in {0..n, *})
    Qh_ij = h_i - h_j - <s_j, x_i - x_j> >= 0                           (i != j in {1..n, *})

Gram basis: d = x_0 - x_*, g_0..g_n, g_*, s_1..s_n   (s_* = -g_*, x_* = 0, f_* = h_* = 0).

Primal form: maximise f_n + h_n over (G >= 0, f, h)        -> lower bounds / witnesses.
Dual form:   minimise tau over (m >= 0, S = tau*D - sum m_k A_k >= 0) -> upper bounds.

All residuals reported by `residuals_primal` / `residuals_dual` are recomputed with numpy from
the returned variable values; solver-reported numbers and status strings are only recorded.
NUMERICAL EVIDENCE ONLY.
"""
import functools

import numpy as np
import scipy.sparse as sp
import clarabel

SQ2 = np.sqrt(2.0)
SETTINGS = {
    # "default" = CLARABEL defaults (tol 1e-8, max_iter 200); "tight" = PLAN.md section 2.2
    "default": dict(),
    "tight": dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10, max_iter=500),
}
BAD_STATUS = ("PrimalInfeasible", "DualInfeasible", "AlmostPrimalInfeasible",
              "AlmostDualInfeasible", "Unsolved")


@functools.lru_cache(maxsize=None)
def _tri(m):
    """Index set of CLARABEL's PSD triangle (upper triangle, column by column) and scaling."""
    ii, jj = [], []
    for j in range(m):
        for i in range(j + 1):
            ii.append(i)
            jj.append(j)
    ii, jj = np.array(ii), np.array(jj)
    sc = np.where(ii == jj, 1.0, SQ2)
    return ii, jj, sc


def svec(A):
    ii, jj, sc = _tri(A.shape[-1])
    return A[..., ii, jj] * sc


def smat(v, m):
    ii, jj, sc = _tri(m)
    A = np.zeros((m, m))
    A[ii, jj] = v / sc
    A[jj, ii] = v / sc
    return A


def build(steps):
    """Return dict with labels, LIN (K x nl), AM (K x m x m), obj (nl), D (m x m)."""
    n = len(steps)
    m = 2 * n + 3
    e = np.eye(m)
    d = e[0]
    g = {i: e[1 + i] for i in range(n + 1)}
    g["*"] = e[n + 2]
    s = {i: e[n + 2 + i] for i in range(1, n + 1)}
    s["*"] = -g["*"]
    x = {"*": np.zeros(m), 0: d}
    for i in range(n):
        x[i + 1] = x[i] - steps[i] * (g[i] + s[i + 1])
    nl = 2 * n + 1  # f_0..f_n, h_1..h_n

    def fvec(i):
        v = np.zeros(nl)
        if i != "*":
            v[i] = 1.0
        return v

    def hvec(i):
        v = np.zeros(nl)
        if i != "*":
            v[n + i] = 1.0
        return v

    def sym(u, v):
        return 0.5 * (np.outer(u, v) + np.outer(v, u))

    labels, LIN, AM = [], [], []
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i != j:
                labels.append(("f", i, j))
                LIN.append(fvec(i) - fvec(j))
                AM.append(-sym(g[j], x[i] - x[j]) - 0.5 * np.outer(g[i] - g[j], g[i] - g[j]))
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i != j:
                labels.append(("h", i, j))
                LIN.append(hvec(i) - hvec(j))
                AM.append(-sym(s[j], x[i] - x[j]))
    obj = fvec(n) + hvec(n)
    return dict(n=n, m=m, nl=nl, labels=labels, LIN=np.array(LIN), AM=np.array(AM), obj=obj,
                D=np.outer(d, d))


def _settings(name):
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.max_threads = 1
    for k, v in SETTINGS[name].items():
        setattr(st, k, v)
    return st


def _run(q, A, b, cones, setting):
    nv = len(q)
    P = sp.csc_matrix((nv, nv))
    try:
        sol = clarabel.DefaultSolver(P, q, sp.csc_matrix(A), b, cones, _settings(setting)).solve()
    except Exception as exc:  # noqa: BLE001  (recorded, never hidden)
        return None, "Exception:" + type(exc).__name__, float("nan"), 0, None
    status = str(sol.status).split(".")[-1]
    x = np.array(sol.x, dtype=float)
    return x, status, float(sol.solve_time), int(sol.iterations), np.array(sol.z, dtype=float)


def solve_primal(B, setting="default", extra=None):
    """Primal form.  extra = dict(margin=True, floor=value) solves the 'centred witness' problem
    max t  s.t.  Q_k >= t, 1 - <D,G> >= t, obj >= floor + t, G PSD   (used only as a fallback
    way of FINDING a witness; the witness is still verified independently)."""
    K, m, nl = len(B["labels"]), B["m"], B["nl"]
    N = m * (m + 1) // 2
    SA = svec(B["AM"])  # K x N
    svD = svec(B["D"])
    if extra is None:
        A = np.block([[-SA, -B["LIN"]],
                      [svD[None, :], np.zeros((1, nl))],
                      [-np.eye(N), np.zeros((N, nl))]])
        b = np.concatenate([np.zeros(K), [1.0], np.zeros(N)])
        q = np.concatenate([np.zeros(N), -B["obj"]])
        cones = [clarabel.NonnegativeConeT(K + 1), clarabel.PSDTriangleConeT(m)]
    else:
        # variables [svec(G), v, t]
        A = np.block([[-SA, -B["LIN"], np.ones((K, 1))],
                      [svD[None, :], np.zeros((1, nl)), np.ones((1, 1))],
                      [np.zeros((1, N)), -B["obj"][None, :], np.ones((1, 1))],
                      [-np.eye(N), np.zeros((N, nl)), np.zeros((N, 1))]])
        b = np.concatenate([np.zeros(K), [1.0], [-extra["floor"]], np.zeros(N)])
        q = np.concatenate([np.zeros(N), np.zeros(nl), [-1.0]])
        cones = [clarabel.NonnegativeConeT(K + 2), clarabel.PSDTriangleConeT(m)]
    x, status, t, it, z = _run(q, A, b, cones, setting)
    out = dict(status=status, time=t, iters=it, usable=False)
    if x is None or status in BAD_STATUS or not np.all(np.isfinite(x)):
        return out
    out["G"] = smat(x[:N], m)
    out["v"] = x[N:N + nl]
    out["usable"] = True
    if extra is not None:
        out["t"] = float(x[-1])
    elif z is not None and np.all(np.isfinite(z)):
        # conic dual variables of the primal form = a second dual candidate (multipliers of
        # Q_k >= 0, and tau = multiplier of <D,G> <= 1); verified independently like any other
        out["z_mult"] = z[:K].copy()
        out["z_tau"] = float(z[K])
    return out


def solve_dual(B, setting="default", support=None):
    """Dual form.  support: optional set of labels; multipliers outside it are removed."""
    labels = B["labels"]
    keep = np.array([support is None or l in support for l in labels])
    K, m, nl = int(keep.sum()), B["m"], B["nl"]
    N = m * (m + 1) // 2
    SA = svec(B["AM"])[keep]  # K x N
    LIN = B["LIN"][keep]
    svD = svec(B["D"])
    A = np.block([[np.zeros((nl, 1)), LIN.T],
                  [np.zeros((K, 1)), -np.eye(K)],
                  [-svD[:, None], SA.T]])
    b = np.concatenate([-B["obj"], np.zeros(K), np.zeros(N)])
    q = np.concatenate([[1.0], np.zeros(K)])
    cones = [clarabel.ZeroConeT(nl), clarabel.NonnegativeConeT(K), clarabel.PSDTriangleConeT(m)]
    x, status, t, it, _ = _run(q, A, b, cones, setting)
    out = dict(status=status, time=t, iters=it, usable=False)
    if x is None or status in BAD_STATUS or not np.all(np.isfinite(x)):
        return out
    mult = np.zeros(len(labels))
    mult[keep] = x[1:]
    out["tau"] = float(x[0])
    out["mult"] = mult
    out["usable"] = True
    return out


def residuals_primal(B, pr):
    """Independent residuals of a primal-form solution (numpy only)."""
    G, v = pr["G"], pr["v"]
    Q = B["LIN"] @ v + np.einsum("kij,ij->k", B["AM"], G)
    scale = max(1.0, float(np.abs(G).max()), float(np.abs(v).max()))
    return dict(p=float(B["obj"] @ v),
                lmin_G=float(np.linalg.eigvalsh(G)[0]),
                maxviol=float(max(0.0, -Q.min())),
                normres=float(max(0.0, np.sum(B["D"] * G) - 1.0)),
                scale=scale,
                eig=np.linalg.eigvalsh(G))


def residuals_dual(B, du):
    """Independent residuals of a dual-form solution.  S is RECOMPUTED as tau*D - sum m_k A_k."""
    mlt, tau = du["mult"], du["tau"]
    S = tau * B["D"] - np.einsum("k,kij->ij", mlt, B["AM"])
    lineq = B["LIN"].T @ mlt + B["obj"]
    scale = max(1.0, float(np.abs(mlt).max()), abs(tau))
    return dict(d=float(tau),
                min_m=float(mlt.min()),
                lmin_S=float(np.linalg.eigvalsh(S)[0]),
                lineq=float(np.abs(lineq).max()),
                scale=scale)


def polish(B, tau, mult, support=None):
    """Cheap repair of a dual candidate: clip negative multipliers, then the minimum-norm
    correction (within the allowed support) that restores  LIN^T m = -obj.  tau is unchanged.
    The result is just another candidate; its residuals are recomputed by residuals_dual."""
    keep = np.array([support is None or l in support for l in B["labels"]])
    m0 = np.clip(mult, 0.0, None) * keep
    Lk = B["LIN"][keep]
    corr = np.linalg.lstsq(Lk.T, -B["obj"] - B["LIN"].T @ m0, rcond=None)[0]
    m1 = m0.copy()
    m1[keep] += corr
    return dict(tau=float(tau), mult=m1)


def dual_candidates(B, pr, du, support=None):
    """All dual candidates of one solve-set with their independent residuals:
    'dual' (dual form), 'pz' (conic duals of the primal form), and their polished versions."""
    raw = []
    if du is not None and du.get("usable"):
        raw.append(("dual", du["tau"], du["mult"]))
    if pr is not None and pr.get("usable") and "z_mult" in pr and support is None:
        raw.append(("pz", pr["z_tau"], pr["z_mult"]))
    out = []
    for src, tau, mult in raw:
        for pol in (False, True):
            cand = polish(B, tau, mult, support) if pol else dict(tau=tau, mult=mult)
            r = residuals_dual(B, cand)
            r["src"] = src + ("+polish" if pol else "")
            r["mult"] = cand["mult"]
            r["res_ok"] = bool(r["min_m"] >= -1e-8 and r["lmin_S"] >= -1e-8
                               and r["lineq"] <= 1e-8)
            out.append(r)
    return out
