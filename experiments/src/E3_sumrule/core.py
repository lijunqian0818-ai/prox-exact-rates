"""E3: per-point evaluation and classification (rules fixed BEFORE the full run, 2026-11-28).

Rules (paper, appendix "Experimental details", "Residuals and evidence rules") with c = SR = 1/(4 sum a_t):

  per solve-set (CLARABEL "default" settings / "tight" settings, each: primal form + dual form)
    fails         witness recovered from the primal solution passes the floating-point check (V1)
                  and has objective >= c (1 + 1e-5)
    holds         dual usable, dual residuals <= 1e-8 (min multiplier >= -1e-8,
                  lambda_min(S) >= -1e-8, |linear equalities| <= 1e-8), delta_d <= 1e-6,
                  delta_d >= -1e-6, and |d - p| / d <= 1e-6
    undetermined  everything else; subclass in {gap, dual_high_no_witness, residual,
                  solver_fail, below_lower_bound}

  final label (evidence union; every label is backed by its own certificate):
    fails if some solve-set (or the fallback witness search) gives a verified witness;
    holds if some solve-set gives 'holds';  both at once -> undetermined/conflict (bug hunt);
    otherwise undetermined with the subclass of the tight set (default set if tight unusable).

  REPORTED RUN ("v3"; rule fixed on 2026-11-28 AFTER the first run): the final label is
  no longer the evidence union described above.  It is decided by the FIRST ADMISSIBLE stage in the order
  S1 (default) -> S2 (tight) -> S3 (SCS, solved only if S1 and S2 are both inadmissible and no witness was
  found); a stage is admissible iff both forms are usable, a dual candidate with residuals <= 1e-8 exists and
  |d - p|/|d| <= 1e-6.  The union label is still written to label_union / sub_union for comparison.

  label_old = first-version rule (dual value only): holds iff |delta_d| < 1e-6 (tight dual if
  usable, else default), else fails.  Reported for comparison only.

Implementation choices that the protocol leaves open:
  * every point (not only the audit set) is solved with both settings;
  * V2 (exact rational check) is attempted for every witness, not only for representatives;
  * fallback witness search ("margin" SDP, pep.solve_primal(extra=...)) when the plain recovery
    yields no witness although delta > 1e-5.  The fallback only changes how a witness is FOUND;
    it is verified by exactly the same V1 / V2 checks.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import pep  # noqa: E402
import witness as wt  # noqa: E402

TOL_HOLD = 1e-6
TOL_FAIL = 1e-5
TOL_RES = 1e-8
THMB_SUPPORT = {("f", 0, 1), ("f", 1, 2), ("f", 1, 3), ("f", 2, 3),
                ("f", "*", 0), ("f", "*", 1), ("f", "*", 2), ("f", "*", 3),
                ("h", 1, 2), ("h", 2, 1), ("h", 1, 3), ("h", 2, 3),
                ("h", "*", 1), ("h", "*", 2), ("h", "*", 3)}


# ------------------------------------------------------------------ analytic conditions
def cr5_lhs(steps):
    """Condat-Richtarik condition (5) (arXiv:2611.32428, L = 1): a_t + a_t/(2 S_t) <= 2 for all
    t, S_t = sum_{j >= t} a_j.  Returns max_t [a_t + a_t/(2 S_t)] - 2  (<= 0 iff admissible)."""
    a = np.asarray(steps, dtype=float)
    S = np.cumsum(a[::-1])[::-1]
    return float(np.max(a + a / (2 * S)) - 2.0)


def quad_lhs(steps):
    """Quadratic necessary condition: max_{lam in [0,1]} 2 S lam prod_t (1 - a_t lam)^2 (<= 1 is
    necessary for the sum rule; instance f = (lam/2) x^2, h = 0).  Evaluated on the complete
    candidate set: endpoints, 1/a_t, and the real roots in [0,1] of
        q(lam) = prod_t (1 - a_t lam) - 2 lam sum_t a_t prod_{s != t} (1 - a_s lam)
    (p' = 2 S prod_t(1 - a_t lam) q).  Roots by numpy.roots (companion matrix, ~1e-13)."""
    a = [float(t) for t in steps]
    S = sum(a)
    P = np.poly1d([1.0])
    for t in a:
        P = P * np.poly1d([-t, 1.0])
    q = P
    for i, t in enumerate(a):
        Pi = np.poly1d([1.0])
        for j, u in enumerate(a):
            if j != i:
                Pi = Pi * np.poly1d([-u, 1.0])
        q = q - 2 * t * np.poly1d([1.0, 0.0]) * Pi
    cand = [0.0, 1.0] + [1 / t for t in a if 1 / t <= 1]
    for r in np.roots(q.coeffs):
        if abs(r.imag) < 1e-9 and 0 <= r.real <= 1:
            cand.append(float(r.real))
    return float(max(2 * S * lam * np.prod([(1 - t * lam) ** 2 for t in a]) for lam in cand))


# ------------------------------------------------------------------ per-set solve + label
def _solve_set(B, c, setting):
    pr = pep.solve_primal(B, setting)
    du = pep.solve_dual(B, setting)
    out = dict(p_status=pr["status"], d_status=du["status"], p_time=pr["time"],
               d_time=du["time"], p_iters=pr["iters"], d_iters=du["iters"],
               p_usable=pr["usable"], d_usable=du["usable"])
    if pr["usable"]:
        rp = pep.residuals_primal(B, pr)
        out.update(p=rp["p"], lmin_G=rp["lmin_G"], maxviol=rp["maxviol"], normres=rp["normres"],
                   p_scale=rp["scale"], delta_p=(rp["p"] - c) / c, G=pr["G"],
                   rank_G=int(np.sum(rp["eig"] > 1e-6 * rp["eig"].max())))
    if du["usable"]:
        rd = pep.residuals_dual(B, du)
        out.update(raw_d=rd["d"], raw_min_m=rd["min_m"], raw_lmin_S=rd["lmin_S"],
                   raw_lineq=rd["lineq"], raw_delta_d=(rd["d"] - c) / c,
                   raw_res_ok=int(rd["min_m"] >= -TOL_RES and rd["lmin_S"] >= -TOL_RES
                                  and rd["lineq"] <= TOL_RES))
    # Dual candidate used for classification: among all candidates (dual form, conic duals of
    # the primal form, and their polished versions) whose INDEPENDENT residuals pass, the one
    # with the smallest value; if none passes, the one with the smallest worst residual (the
    # point is then reported as 'residual').  Raw dual-form numbers are stored as raw_*.
    cands = pep.dual_candidates(B, pr, du)
    out["d_usable"] = bool(cands)
    if cands:
        good = [r for r in cands if r["res_ok"]]
        if good:
            rd = min(good, key=lambda r: r["d"])
        else:
            rd = min(cands, key=lambda r: max(-r["min_m"], -r["lmin_S"], r["lineq"]))
        out.update(d=rd["d"], min_m=rd["min_m"], lmin_S=rd["lmin_S"], lineq=rd["lineq"],
                   d_scale=rd["scale"], delta_d=(rd["d"] - c) / c, mult=rd["mult"],
                   d_src=rd["src"], d_res_ok=int(rd["res_ok"]))
    if pr["usable"] and cands:
        out["gap_abs"] = out["d"] - out["p"]
        out["gap_rel"] = (out["d"] - out["p"]) / max(abs(out["d"]), 1e-12)
    return out


def _label_set(c, R, wit):
    if wit is not None and wit.get("found") and wit["obj"] >= c * (1 + TOL_FAIL):
        return "fails", "witness"
    if not R["d_usable"]:
        return "undetermined", "solver_fail"
    if not (R["min_m"] >= -TOL_RES and R["lmin_S"] >= -TOL_RES and R["lineq"] <= TOL_RES):
        return "undetermined", "residual"
    dd = R["delta_d"]
    if dd > TOL_FAIL:
        return "undetermined", "dual_high_no_witness"
    if dd > TOL_HOLD:
        return "undetermined", "gap"
    if dd < -TOL_HOLD:
        return "undetermined", "below_lower_bound"
    if not R["p_usable"]:
        return "undetermined", "solver_fail"
    if abs(R["d"] - R["p"]) / abs(R["d"]) > TOL_HOLD:
        return "undetermined", "residual"  # primal-dual gap of the two forms too large
    return "holds", "dual"


def _admissible(R):
    """Admissibility test of a stage (independent of c): (a) both forms usable, (b) a dual candidate with
    residuals <= 1e-8 exists (the stage's d is the smallest such candidate), (c) |d - p|/|d| <= 1e-6."""
    if not (R.get("p_usable") and R.get("d_usable") and R.get("d_res_ok")):
        return False
    return bool(abs(R["d"] - R["p"]) / abs(R["d"]) <= TOL_HOLD)


_PC = None


def _pep_common():
    """cvxpy model of experiments/src/E0_core/pep_common.py (same basis and constraint order as
    pep.build), loaded lazily; used only for stage S3 (SCS)."""
    global _PC
    if _PC is None:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "E0_core",
                            "pep_common.py")
        spec = importlib.util.spec_from_file_location("e0_pep_common", path)
        _PC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PC)
    return _PC


def _solve_scs_set(steps, B, c):
    """Stage S3: SCS (eps_abs = eps_rel = 1e-9, max_iters = 2e5), primal + dual form; the dual
    point is the dual-form solution; residuals recomputed with pep.residuals_*."""
    out = dict(p_usable=False, d_usable=False, d_res_ok=0, p_status="", d_status="")
    bad = ("infeasible", "unbounded", "error")
    try:
        pc = _pep_common()
        M = pc.build(steps)
        assert [tuple(l) for l in M.labels] == [tuple(l) for l in B["labels"]]
        pr = pc.solve_primal(M, solver="SCS", opts=pc.SCS_OPTS)
        du = pc.solve_dual(M, solver="SCS", opts=pc.SCS_OPTS)
    except Exception as exc:  # noqa: BLE001  (recorded, never hidden)
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        return out
    out.update(p_status=pr["status"], d_status=du["status"])
    if pr["G"] is not None and not any(b in pr["status"] for b in bad):
        rp = pep.residuals_primal(B, dict(G=pr["G"], v=pr["F"]))
        out.update(p_usable=True, p=rp["p"], lmin_G=rp["lmin_G"], maxviol=rp["maxviol"],
                   normres=rp["normres"], delta_p=(rp["p"] - c) / c, G=pr["G"])
    if du["m"] is not None and np.isfinite(du["tau"]) and not any(b in du["status"] for b in bad):
        rd = pep.residuals_dual(B, dict(tau=du["tau"], mult=du["m"]))
        ok = int(rd["min_m"] >= -TOL_RES and rd["lmin_S"] >= -TOL_RES and rd["lineq"] <= TOL_RES)
        out.update(d_usable=True, d=rd["d"], min_m=rd["min_m"], lmin_S=rd["lmin_S"],
                   lineq=rd["lineq"], delta_d=(rd["d"] - c) / c, d_res_ok=ok, d_src="scs_dual")
    if out["p_usable"] and out["d_usable"]:
        out["gap_rel"] = (out["d"] - out["p"]) / max(abs(out["d"]), 1e-12)
    return out


def _wit_public(w):
    if w is None:
        return dict(found=False, why="not_attempted")
    return {k: v for k, v in w.items() if k not in ("F", "v")}


def eval_point(steps, support=False, keep_data=False, settings=("default", "tight")):
    """Full pipeline for one schedule.  Returns a flat dict (one CSV row)."""
    steps = [float(a) for a in steps]
    c = 1.0 / (4.0 * sum(steps))
    B = pep.build(steps)
    row = dict(n=len(steps), c=c, cr5_lhs=cr5_lhs(steps), quad_lhs=quad_lhs(steps))
    row["cr5"] = int(row["cr5_lhs"] <= 0)
    row["quad_ok"] = int(row["quad_lhs"] <= 1)
    for i, a in enumerate(steps):
        row["a%d" % i] = repr(a)
    sets, labels, wits = {}, {}, {}
    for name in settings:
        R = _solve_set(B, c, name)
        w = None
        if R["p_usable"] and max(R.get("delta_p", -1), R.get("delta_d", -1)) > TOL_HOLD:
            w = wt.recover(B, steps, R["G"], c)
        sets[name], wits[name] = R, w
        labels[name] = _label_set(c, R, w)
        tag = "def" if name == "default" else name
        for k in ("p_status", "d_status", "p", "d", "delta_p", "delta_d", "lmin_G", "maxviol",
                  "normres", "p_scale", "min_m", "lmin_S", "lineq", "d_scale", "d_src",
                  "raw_d", "raw_delta_d", "raw_min_m", "raw_lmin_S", "raw_lineq", "raw_res_ok",
                  "gap_abs",
                  "gap_rel", "p_time", "d_time", "p_iters", "d_iters", "rank_G"):
            row["%s_%s" % (tag, k)] = R.get(k, "")
        row["label_%s" % tag] = labels[name][0]
        row["sub_%s" % tag] = labels[name][1]
    # ---- arbitration rule and back-up witness procedure of the reported run ("v3"; fixed on 2026-11-28 AFTER
    # ---- the first run) ----
    # arbitration: the FIRST admissible stage in the order S1 (default) -> S2 (tight) -> S3 (SCS) decides
    def good(w):
        return w is not None and w.get("found") and w["obj"] >= c * (1 + TOL_FAIL)

    def core_of(R):
        dd = R["delta_d"]
        return "below" if dd < -TOL_HOLD else ("holds" if dd <= TOL_HOLD else "above")

    arb = None
    for name in settings:
        row["adm_%s" % ("def" if name == "default" else name)] = int(_admissible(sets[name]))
        if arb is None and _admissible(sets[name]):
            arb = name
    core = core_of(sets[arb]) if arb else "none"
    # witness search: main procedure on the S1, then S2 primal solutions, then the margin SDP
    best, best_from = None, ""
    for name in settings:
        if good(wits.get(name)):
            best, best_from = wits[name], name
            break
    best_main = best
    have = [labels[k][0] for k in labels]
    dmax = max([sets[k].get("delta_d", -1) for k in sets] + [sets[k].get("delta_p", -1)
                                                             for k in sets])
    fb = None
    if best is None and core != "holds" and dmax > TOL_FAIL:
        floor = c * (1 + 2 * TOL_FAIL)
        prm = pep.solve_primal(B, "tight", extra=dict(floor=floor))
        if prm["usable"] and prm.get("t", -1) > 0:
            fb = wt.recover(B, steps, prm["G"], c)
            if good(fb):
                best, best_from = fb, "margin"
        row["fb_status"] = prm["status"]
        row["fb_t"] = prm.get("t", "")
    else:
        row["fb_status"], row["fb_t"] = "", ""
    # label of the FIRST-ROUND rule (evidence union over S1, S2; fallback only if no set says holds):
    # kept for comparison only
    old_fb = best_main is None and "holds" not in have and dmax > TOL_FAIL
    best_old = best_main if best_main is not None else (fb if (old_fb and good(fb)) else None)
    if (best_old is not None) and ("holds" in have):
        row["label_union"], row["sub_union"] = "undetermined", "conflict"
    elif best_old is not None:
        row["label_union"], row["sub_union"] = "fails", "witness"
    elif "holds" in have:
        row["label_union"], row["sub_union"] = "holds", "dual"
    else:
        ref = "tight" if ("tight" in sets and sets["tight"]["d_usable"]) else list(sets)[0]
        row["label_union"], row["sub_union"] = "undetermined", labels[ref][1]
    # S3 (SCS): only if neither S1 nor S2 is admissible and no verified witness decided the label
    row["scs_run"] = 0
    if arb is None and best is None:
        R3 = _solve_scs_set(steps, B, c)
        row["scs_run"] = 1
        sets["scs"] = R3
        for k in ("p_status", "d_status", "p", "d", "delta_p", "delta_d", "lmin_G", "maxviol", "normres",
                  "min_m", "lmin_S", "lineq", "gap_rel", "error"):
            row["scs_%s" % k] = R3.get(k, "")
        row["adm_scs"] = int(_admissible(R3))
        w3 = None
        if R3["p_usable"] and max(R3.get("delta_p", -1), R3.get("delta_d", -1)) > TOL_HOLD:
            w3 = wt.recover(B, steps, R3["G"], c)
        wits["scs"] = w3
        if good(w3):
            best, best_from = w3, "scs"
        if _admissible(R3):
            arb, core = "scs", core_of(R3)
    # final label (reported run, "v3")
    if (best is not None) and core == "holds":
        lab, sub = "undetermined", "conflict"
    elif best is not None:
        lab, sub = "fails", "witness"
    elif core == "holds":
        lab, sub = "holds", "dual"
    elif core == "below":
        lab, sub = "undetermined", "below_lower_bound"
    elif core == "above":
        lab, sub = "undetermined", ("gap" if sets[arb]["delta_d"] < TOL_FAIL else "dual_high_no_witness")
    else:
        lab, sub = "undetermined", "no_admissible_solve"
    row["label"], row["subclass"] = lab, sub
    row["arb_stage"] = arb or ""
    for k in ("p", "d", "delta_p", "delta_d", "gap_rel"):
        row["arb_%s" % k] = sets[arb].get(k, "") if arb else ""
    # the same final rule if ONLY the raw dual-form solution is admitted as dual evidence
    raw_holds = any(
        R.get("raw_res_ok") and abs(R["raw_delta_d"]) <= TOL_HOLD and R["p_usable"]
        and abs(R["raw_d"] - R["p"]) / abs(R["raw_d"]) <= TOL_HOLD for R in sets.values())
    row["label_rawdual"] = "fails" if best is not None else ("holds" if raw_holds
                                                             else "undetermined")
    # witness columns
    wshow = best if best is not None else (wits.get("tight") or wits.get("default") or fb)
    wp = _wit_public(wshow)
    row["wit_from"] = best_from if best is not None else ""
    for k in ("found", "why", "rank", "eta", "obj", "v2", "v2_feasible", "v2_delta", "v2_step"):
        row["wit_%s" % k] = wp.get(k, "")
    row["wit_delta"] = (wp["obj"] - c) / c if wp.get("found") else ""
    # old rule
    ref = sets["tight"] if ("tight" in sets and "raw_delta_d" in sets["tight"]) \
        else sets[list(sets)[0]]
    row["label_old"] = ("holds" if abs(ref["raw_delta_d"]) < TOL_HOLD else "fails") \
        if "raw_delta_d" in ref else "failed"
    # support of the three-step silver certificate (three-step schedules only)
    if support and len(steps) == 3:
        row.update(_support_eval(B, c))
    if keep_data:
        row["_wit"] = best
        row["_sets"] = sets
        row["_B"] = B
    return row


def eval_task(task):
    """Pool worker: task = (key, steps, support)."""
    key, steps, support = task
    try:
        row = eval_point(steps, support=support)
    except Exception as exc:  # noqa: BLE001
        row = dict(n=len(steps), label="undetermined", subclass="solver_fail",
                   error="%s: %s" % (type(exc).__name__, exc))
        for i, a in enumerate(steps):
            row["a%d" % i] = repr(float(a))
    return key, row


def support_task(task):
    """Pool worker: dual restricted to the support of the three-step silver certificate only.  task = (key, (a, b))."""
    key, (a, b) = task
    steps = [a, b, a]
    B = pep.build(steps)
    row = dict(a=repr(a), b=repr(b))
    row.update(_support_eval(B, 1.0 / (4 * sum(steps))))
    return key, row


def _support_eval(B, c):
    """Dual restricted to the 15-element support of the three-step silver certificate, default and
    tight settings.  'attains' = some candidate (raw or polished) has passing residuals and
    |delta| <= 1e-6.  Not attaining is NOT a certified exclusion."""
    row = dict(sup_status="", sup_tau="", sup_delta="", sup_res_ok="", sup_attains=0)
    cands, sts = [], []
    for setting in ("default", "tight"):
        ds = pep.solve_dual(B, setting, support=THMB_SUPPORT)
        sts.append(ds["status"])
        cands += pep.dual_candidates(B, None, ds, support=THMB_SUPPORT)
    row["sup_status"] = "/".join(sts)
    if cands:
        good = [r for r in cands if r["res_ok"]]
        rs = min(good, key=lambda r: r["d"]) if good else \
            min(cands, key=lambda r: max(-r["min_m"], -r["lmin_S"], r["lineq"]))
        dl = (rs["d"] - c) / c
        row.update(sup_tau=rs["d"], sup_delta=dl, sup_res_ok=int(rs["res_ok"]),
                   sup_attains=int(rs["res_ok"] and abs(dl) <= TOL_HOLD))
    return row
