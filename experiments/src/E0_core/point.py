"""One parameter point, full protocol of the experiments (general model, L = R = 1):
default CLARABEL primal + dual, independent residuals, witness recovery, label;
optionally the audit re-solves (tight CLARABEL, SCS)."""
import sys
import time

import numpy as np

from pep_common import build, solve_primal, solve_dual, solve_margin, TIGHT, SCS_OPTS
from residuals import primal_residuals, dual_residuals, classify, old_rule, dual_ok, arbitrate
from witness import recover, witness_level


class Tee:
    def __init__(self, path, mode="w"):
        self.f = open(path, mode, encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def versions():
    import cvxpy, clarabel, scs, scipy, sympy
    return (f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}, cvxpy {cvxpy.__version__}, "
            f"clarabel {clarabel.__version__}, scs {scs.__version__}, sympy {sympy.__version__}")


def _pack(prefix, pr, rp, du, rd, c):
    row = {}
    row[f"{prefix}_p_status"] = pr["status"]
    row[f"{prefix}_p_warn"] = pr["warn"]
    row[f"{prefix}_p_time"] = pr["time"]
    row[f"{prefix}_p"] = rp["p"]
    row[f"{prefix}_p_solver_value"] = pr["value"]
    for k in ("lam_min_G", "max_viol", "norm_res", "scale_p"):
        row[f"{prefix}_{k}"] = rp.get(k, np.nan)
    row[f"{prefix}_d_status"] = du["status"]
    row[f"{prefix}_d_warn"] = du["warn"]
    row[f"{prefix}_d_time"] = du["time"]
    row[f"{prefix}_d"] = rd["d"]
    for k in ("min_mult", "lam_min_S", "eq_res", "scale_d"):
        row[f"{prefix}_{k}"] = rd.get(k, np.nan)
    row[f"{prefix}_gap_abs"] = rd["d"] - rp["p"]
    row[f"{prefix}_gap_rel"] = (rd["d"] - rp["p"]) / max(abs(rd["d"]), 1e-12) if np.isfinite(rd["d"]) else np.nan
    row[f"{prefix}_delta_p"] = (rp["p"] - c) / c
    row[f"{prefix}_delta_d"] = (rd["d"] - c) / c
    row[f"{prefix}_dual_res_ok"] = bool(dual_ok(rd))
    return row


def full_point(steps_f, steps_x, c, c_exact=None, audit=True, scs=True, do_witness=True, scs_time_limit=None,
               keep=False, diag_margin=False):
    """Returns a flat dict (one CSV row).  steps_f: floats; steps_x: exact steps (Q2)."""
    M = build(steps_f)
    row = dict(n=M.n, steps=" ".join(repr(float(s)) for s in steps_f), c=c)
    pr, du = solve_primal(M), solve_dual(M)
    rp, rd = primal_residuals(M, pr["G"], pr["F"]), dual_residuals(M, du["m"], du["tau"])
    row.update(_pack("def", pr, rp, du, rd, c))
    wd = recover(M, pr["G"], steps_x, c_exact) if do_witness else None
    wobj = wd["obj"] if (wd is not None and wd["v1"]) else None
    label, reason = classify(c, rp["p"], rd, wobj, pr["status"], du["status"])
    if label == "fails" and wd is not None:
        label = "fails:" + witness_level(wd, c)
    row["label"], row["label_reason"] = label, reason
    row["label_old_rule_dual_only"] = old_rule(c, rd["d"])
    if wd is not None:
        for k in ("rank", "eta", "lp_status", "v1", "v2", "obj", "v1_min_slack", "v2_min_slack", "v2_cmp_c", "note"):
            row[f"wit_{k}"] = wd[k]
        row["wit_level"] = witness_level(wd, c)
        row["wit_delta"] = (wd["obj"] - c) / c if np.isfinite(wd["obj"]) else np.nan
    if pr["G"] is not None:
        ev = np.sort(np.linalg.eigvalsh(pr["G"]))[::-1]
        row["G_eigs"] = " ".join(f"{v:.3e}" for v in ev)
        row["G_numrank_1e-6"] = int((ev > 1e-6 * ev[0]).sum())
    if audit:
        prt, dut = solve_primal(M, opts=TIGHT), solve_dual(M, opts=TIGHT)
        rpt, rdt = primal_residuals(M, prt["G"], prt["F"]), dual_residuals(M, dut["m"], dut["tau"])
        row.update(_pack("tight", prt, rpt, dut, rdt, c))
        lt, rt = classify(c, rpt["p"], rdt, wobj, prt["status"], dut["status"])
        if lt == "fails" and wd is not None:
            lt = "fails:" + witness_level(wd, c)
        row["label_tight"], row["label_tight_reason"] = lt, rt
        row["resolve_diff_d"] = rdt["d"] - rd["d"]
        row["resolve_diff_p"] = rpt["p"] - rp["p"]
        if scs:
            o = dict(SCS_OPTS)
            if scs_time_limit:
                o["time_limit_secs"] = scs_time_limit
            prs, dus = solve_primal(M, solver="SCS", opts=o), solve_dual(M, solver="SCS", opts=o)
            rps, rds = primal_residuals(M, prs["G"], prs["F"]), dual_residuals(M, dus["m"], dus["tau"])
            row.update(_pack("scs", prs, rps, dus, rds, c))
            row["scs_minus_clarabel_d"] = rds["d"] - rd["d"]
            row["scs_minus_clarabel_p"] = rps["p"] - rp["p"]
    # label_any (rule fixed 2026-11-28 after the E0 smoke test, before the E1/E2 runs): evidence level N asks
    # for a dual point with d <= c(1+1e-6) and residuals <= 1e-8; such a point from ANY of the protocol's solves
    # (default, tight, SCS) is accepted.  The per-solve labels are kept in separate columns.
    labs = [row["label"]] + ([row["label_tight"]] if audit else [])
    if audit and scs:
        ls, _ = classify(c, rps["p"], rds, wobj, prs["status"], dus["status"])
        row["label_scs"] = ls
        labs.append(ls)
    if any(l.startswith("fails") or l.startswith("ERROR") for l in labs):
        row["label_any"] = next(l for l in labs if l.startswith("fails") or l.startswith("ERROR"))
    elif "holds" in labs:
        row["label_any"] = "holds"
    else:
        row["label_any"] = row["label_tight"] if audit else row["label"]
    # ---- arbitration rule and back-up witness procedure of the reported run ("v3"; fixed on 2026-11-28 AFTER
    # ---- the first run, see paper, appendix "Experimental details", "Which solve determines a label") ----
    # arbitration: first admissible stage in the order S1 (default) -> S2 (tight) -> S3 (SCS) decides the label
    stg = [("default", pr, rp, du, rd)]
    if audit:
        stg.append(("tight", prt, rpt, dut, rdt))
        if scs:
            stg.append(("scs", prs, rps, dus, rds))
    arb = arbitrate(c, [(nm, rp_["p"], rd_, pr_["status"], du_["status"]) for nm, pr_, rp_, du_, rd_ in stg])
    for nm in arb["adm"]:
        row[f"adm_{nm}"], row[f"adm_{nm}_reason"] = bool(arb["adm"][nm][0]), arb["adm"][nm][1]
    row["v3_stage"], row["v3_p"], row["v3_d"] = arb["stage"], arb["p"], arb["d"]
    row["v3_delta_p"] = (arb["p"] - c) / c if np.isfinite(arb["p"]) else np.nan
    row["v3_delta_d"] = (arb["d"] - c) / c if np.isfinite(arb["d"]) else np.nan
    row["v3_gap_rel"] = (arb["d"] - arb["p"]) / abs(arb["d"]) if np.isfinite(arb["d"]) else np.nan

    def _good(w):
        return w is not None and w["v1"] and np.isfinite(w["obj"]) and w["obj"] >= c * (1 + 1e-5)

    dvals = [v for nm, pr_, rp_, du_, rd_ in stg for v in ((rp_["p"] - c) / c, (rd_["d"] - c) / c) if np.isfinite(v)]
    dmax = max(dvals) if dvals else np.nan
    best, method = None, ""
    row["margin_status"], row["margin_t"] = "", ""

    def _margin(tag):
        mg = solve_margin(M, c * (1 + 2e-5))
        row[f"{tag}_status"], row[f"{tag}_t"] = mg["status"], mg["t"]
        if mg["G"] is not None and np.isfinite(mg["t"]) and mg["t"] > 0 and not any(b in mg["status"] for b in ("infeasible", "unbounded", "error")):
            return recover(M, mg["G"], steps_x, c_exact)
        return None

    if do_witness and arb["core"] != "holds" and np.isfinite(dmax) and dmax > 1e-5:
        for nm, pr_, rp_, du_, rd_ in stg:                      # main procedure on S1, S2, S3 primal solutions
            w = wd if nm == "default" else recover(M, pr_["G"], steps_x, c_exact)
            if _good(w):
                best, method = w, "main:" + nm
                break
        if best is None:                                        # margin SDP only if the main procedure gave nothing
            w = _margin("margin")
            if _good(w):
                best, method = w, "margin"
    elif do_witness and _good(wd):
        best, method = wd, "main:default"
    if diag_margin and any(np.isfinite(rp_["p"]) and (rp_["p"] - c) / c > 1e-5 for nm, pr_, rp_, du_, rd_ in stg) \
            and row["margin_status"] == "":
        w = _margin("diag_margin")                              # diagnostic of an apparent primal violation
        row["diag_margin_wit"] = witness_level(w, c) if w is not None else "none"
        if _good(w) and best is None:
            best, method = w, "margin(diagnostic)"
    if best is not None:
        lv3 = "ERROR:conflict" if arb["core"] == "holds" else "fails:" + witness_level(best, c)
    elif arb["core"] == "none":
        lv3 = "undetermined:no_admissible_solve"
    elif arb["core"] == "above":
        lv3 = "undetermined:gap" if row["v3_delta_d"] < 1e-5 else "undetermined:dual_high_no_witness"
    else:
        lv3 = arb["core"]                                       # 'holds' or 'ERROR:dual_below_c'
    row["label_v3"], row["v3_reason"] = lv3, arb["reason"]
    row["wit_method"] = method
    if best is not None:
        for k in ("rank", "eta", "v1", "v2", "obj", "v2_cmp_c"):
            row[f"v3wit_{k}"] = best[k]
        row["v3wit_level"] = witness_level(best, c)
        row["v3wit_delta"] = (best["obj"] - c) / c
    row["settings"] = "CLARABEL default; tight=tol_gap_abs/rel=tol_feas=1e-10,max_iter=500; SCS eps_abs=eps_rel=1e-9,max_iters=2e5"
    if keep:
        row["_M"], row["_pr"], row["_du"] = M, pr, du
    return row


def write_csv(path, rows):
    import csv
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
