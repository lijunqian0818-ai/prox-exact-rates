"""Independent residuals and the labelling rule (paper, appendix "Experimental details", "Residuals and evidence rules").

Everything is recomputed with numpy from the returned variable values; nothing reported by
the solver (status, objective, residuals) is used to decide feasibility.
"""
import numpy as np

DUAL_RES_TOL = 1e-8      # absolute (evidence level N)
HOLD_TOL = 1e-6
FAIL_TOL = 1e-5


def primal_residuals(M, G, F, R=1.0):
    if G is None or F is None:
        return dict(p=np.nan, lam_min_G=np.nan, max_viol=np.nan, norm_res=np.nan, scale_p=np.nan)
    G = 0.5 * (G + G.T)
    slack = M.a @ F + M.Aflat @ G.reshape(-1)
    sc = max(1.0, float(np.abs(G).max()), float(np.abs(F).max()) if F.size else 0.0)
    return dict(p=float(M.obj @ F),
                lam_min_G=float(np.linalg.eigvalsh(G).min()),
                max_viol=float(max(0.0, -slack.min())),
                min_slack=float(slack.min()),
                norm_res=float(max(0.0, float(np.sum(M.D * G)) - R * R)),
                norm_val=float(np.sum(M.D * G)),
                scale_p=sc)


def dual_residuals(M, m, tau, R=1.0):
    if m is None or not np.isfinite(tau):
        return dict(d=np.nan, min_mult=np.nan, lam_min_S=np.nan, eq_res=np.nan, scale_d=np.nan)
    S = tau * M.D - (M.Aflat.T @ m).reshape(M.dim, M.dim)
    S = 0.5 * (S + S.T)
    eq = M.a.T @ m + M.obj
    sc = max(1.0, float(np.abs(m).max()), abs(tau))
    return dict(d=float(tau * R * R), min_mult=float(m.min()),
                lam_min_S=float(np.linalg.eigvalsh(S).min()),
                eq_res=float(np.abs(eq).max()) if eq.size else 0.0, scale_d=sc)


def dual_ok(dr):
    return (np.isfinite(dr["d"]) and dr["min_mult"] >= -DUAL_RES_TOL and dr["lam_min_S"] >= -DUAL_RES_TOL
            and dr["eq_res"] <= DUAL_RES_TOL)


def classify(c, p, dr, witness_obj=None, pstatus="", dstatus=""):
    """Label by the evidence rules.  c: closed-form value; p: primal value; dr: dual residual dict;
    witness_obj: objective of a V1-verified witness (None if no witness).
    Returns (label, reason)."""
    d = dr["d"]
    bad = ("infeasible", "unbounded", "error")
    if witness_obj is not None and witness_obj >= c * (1 + FAIL_TOL):
        return "fails", f"V1 witness objective {witness_obj:.12g} >= c(1+1e-5)"
    if (not np.isfinite(d)) or (not np.isfinite(p)) or any(b in pstatus for b in bad) or any(b in dstatus for b in bad):
        return "undetermined:solver_fail", f"status primal={pstatus} dual={dstatus}"
    dd = (d - c) / c
    if not dual_ok(dr):
        return "undetermined:residual", (f"dual residuals min_mult={dr['min_mult']:.2e} lam_min_S={dr['lam_min_S']:.2e} "
                                          f"eq={dr['eq_res']:.2e} (delta_d={dd:+.2e})")
    if dd < -HOLD_TOL:
        return "ERROR:dual_below_c", f"delta_d={dd:+.2e} with dual residuals OK (impossible if c is attained)"
    gap = abs(d - p) / abs(d)
    if dd <= HOLD_TOL and gap <= HOLD_TOL:
        return "holds", f"delta_d={dd:+.2e}, rel p-d gap={gap:.2e}, dual residuals OK"
    if dd <= HOLD_TOL:
        return "undetermined:pd_gap", f"delta_d={dd:+.2e} but rel p-d gap={gap:.2e} > 1e-6"
    if dd < FAIL_TOL:
        return "undetermined:gap", f"1e-6 < delta_d={dd:+.2e} < 1e-5"
    return "undetermined:dual_high_no_witness", f"delta_d={dd:+.2e} and no verified witness above c(1+1e-5)"


def old_rule(c, d):
    """First-version rule (dual value only): 'holds' iff |d - c|/c < 1e-6."""
    if not np.isfinite(d):
        return "n/a"
    return "holds" if abs(d - c) / c < 1e-6 else "fails"


# ---------------------------------------------------------------------------------------------
# Arbitration rule of the reported run ("v3"; fixed on 2026-11-28, AFTER the first run).
BAD_STATUS = ("infeasible", "unbounded", "error")
STAGE_ORDER = ("default", "tight", "scs")          # S1 -> S2 -> S3


def stage_admissible(p, dr, pstatus="", dstatus=""):
    """Independent residual test of one stage (does not involve the closed-form value c):
    (a) both forms returned finite values and no infeasible/unbounded/error status;
    (b) dual residuals <= 1e-8 (dual_ok);  (c) |d - p| / |d| <= 1e-6.   Returns (bool, reason)."""
    d = dr["d"]
    if (not np.isfinite(d)) or (not np.isfinite(p)) or any(b in str(pstatus) for b in BAD_STATUS) \
            or any(b in str(dstatus) for b in BAD_STATUS):
        return False, f"(a) status primal={pstatus} dual={dstatus}"
    if not dual_ok(dr):
        return False, (f"(b) dual residuals min_mult={dr['min_mult']:.3e} lam_min_S={dr['lam_min_S']:.3e} "
                       f"eq={dr['eq_res']:.3e}")
    gap = abs(d - p) / abs(d)
    if not gap <= HOLD_TOL:
        return False, f"(c) rel p-d gap={gap:.3e} > 1e-6"
    return True, f"ok (rel gap {gap:.2e})"


def arbitrate(c, stages):
    """stages: list of (name, p, dual_residual_dict, pstatus, dstatus) in the order S1, S2, S3.
    Returns dict(stage, core, reason, adm) with core in
      'holds' | 'above' (delta_d > 1e-6; a witness search decides) | 'ERROR:dual_below_c' | 'none'."""
    adm = {}
    chosen = None
    for name, p, dr, ps, ds in stages:
        ok, why = stage_admissible(p, dr, ps, ds)
        adm[name] = (ok, why)
        if ok and chosen is None:
            chosen = (name, p, dr)
    if chosen is None:
        return dict(stage="", core="none", reason="no admissible stage: " + "; ".join(f"{k}: {v[1]}" for k, v in adm.items()),
                    adm=adm, p=np.nan, d=np.nan)
    name, p, dr = chosen
    dd = (dr["d"] - c) / c
    if dd < -HOLD_TOL:
        core = "ERROR:dual_below_c"
    elif dd <= HOLD_TOL:
        core = "holds"
    else:
        core = "above"
    return dict(stage=name, core=core, reason=f"stage {name}: delta_d={dd:+.3e}, {adm[name][1]}", adm=adm, p=p, d=dr["d"])
