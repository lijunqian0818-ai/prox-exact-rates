"""Witness recovery and verification (PLAN.md 2.3): Gram solution -> finite data -> LP repair of
function values -> float check (V1) -> exact check over Q or Q(sqrt 2) (V2).  L = 1, R = 1 only.
"""
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from exact import Q2, exact_check, gram_from_factor

ETAS = (1e-12, 1e-10, 1e-8)
LP_SCALE = 1e4


def factor_from_gram(G, rel_tol=1e-10):
    """Step 1: eigen-decomposition, negative eigenvalues set to 0, directions below
    rel_tol * lambda_max dropped.  Returns P (dim x r) with G ~ P P^T, and the eigenvalues."""
    w, V = np.linalg.eigh(0.5 * (G + G.T))
    keep = w > rel_tol * w.max()
    return V[:, keep] * np.sqrt(w[keep]), w


def full_gram_exact(M, P_exact, weights=None):
    """Exact Gram in the full basis (d, g_0..g_n, g_*, s_1..s_n) expected by exact_check, from a
    factor given in the basis of model M (general model only)."""
    assert M.has_f and M.has_h
    return gram_from_factor(P_exact, weights)


def recover(M, G, steps_exact, c_exact=None, c_float=None):
    """Steps 1-6 for the general model (has_f and has_h, L = 1).
    Returns a dict; 'v1' True iff the float check passes, 'v2' True iff the exact check passes;
    'obj' is the witness objective (float) of the last LP that was feasible."""
    out = dict(rank=0, eta=np.nan, lp_status="not_run", v1=False, v2=False, obj=np.nan,
               v1_min_slack=np.nan, v2_min_slack=np.nan, v2_cmp_c="", note="")
    if G is None:
        out["note"] = "no primal solution"
        return out
    P, w = factor_from_gram(G)
    out["rank"] = int(P.shape[1])
    nd = float(np.linalg.norm(P[0]))
    if nd <= 0:
        out["note"] = "d = 0"
        return out
    P = P * ((1.0 / nd) * (1.0 - 1e-12))                      # step 2
    Gp = P @ P.T
    quad = M.Aflat @ Gp.reshape(-1)                           # <A_k, G'>
    for eta in ETAS:                                          # step 3
        # rows scaled by LP_SCALE and HiGHS feasibility tolerance set to its minimum (1e-10), so that the LP
        # solution violates the unscaled rows by at most ~1e-14 < eta (HiGHS default tolerance is 1e-7 > eta)
        res = linprog(-M.obj, A_ub=-M.a * LP_SCALE, b_ub=(quad - eta) * LP_SCALE, bounds=[(None, None)] * M.nF,
                      method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
        out["eta"], out["lp_status"] = eta, {0: "optimal", 2: "infeasible", 3: "unbounded"}.get(res.status, f"status{res.status}")
        if res.status != 0:
            continue
        F = np.array(res.x)
        slack = M.a @ F + quad                                # step 4 (float)
        out["obj"] = float(M.obj @ F)
        out["v1_min_slack"] = float(slack.min())
        out["v1"] = bool(slack.min() >= 0 and Gp[0, 0] <= 1.0)
        # step 5 (exact): floats are taken as exact binary rationals
        Px = [[Q2(Fraction(float(v))) for v in row] for row in P]
        gram = full_gram_exact(M, Px)
        n = M.n
        ex = exact_check(steps_exact, gram, [Fraction(float(v)) for v in F[: n + 1]],
                         [Fraction(float(v)) for v in F[n + 1:]], c_exact)
        out["v2"] = bool(ex["feasible"])
        out["v2_min_slack"] = ex["min_slack"]
        out["v2_cmp_c"] = {1: "obj>c", 0: "obj=c", -1: "obj<c"}.get(ex.get("cmp_c"), "")
        out["v2_obj"] = ex["obj_float"]
        if out["v1"] and out["v2"]:
            break
    if out["lp_status"] != "optimal":
        out["note"] = "LP infeasible for all margins: no witness"
    return out


def witness_level(wd, c):
    """Evidence level reached by a witness w.r.t. the closed-form value c (float)."""
    if not wd["v1"]:
        return "none"
    if wd["obj"] >= c * (1 + 1e-5):
        return "V2" if (wd["v2"] and wd["v2_cmp_c"] == "obj>c") else "V1"
    return "feasible_below" if wd["v2"] else "feasible_float_only"
