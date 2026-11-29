"""E2, PLAN.md version 3, Section 14.4: second confirmation of the silver values that does not rely on SCS.

    experiments/.venv/Scripts/python experiments/src/E2_silver/run_confirm.py [--smoke] [--kmax 5]

Registered 2026-11-28 AFTER the first-round results (confirmatory, not blind).  For each k:
  (A) hybrid interval: exact check over Q(sqrt 2) of the Bok-Altschuler instance (objective exactly c) as the
      lower end; CLARABEL dual point (S1 raw, S1 polished, S2 raw, S2 polished: first with passing residuals) as
      the upper end.  Pass: exact check ok and -1e-6 <= (d_A - c)/c <= 1e-6.
  (B) CLARABEL on the diagonally rescaled model (Lam = diag(1, a, .., a), a = 1/(2(rho^k - 1)), F = c Ft, rows / c),
      S1 and S2 settings; solutions mapped back and residuals recomputed in the ORIGINAL model.  Pass: first
      setting whose stage test (a)(b)(c) of Section 14.1 passes has -1e-6 <= delta_d <= 1e-6.
  (C) diagnostic margin SDP (floor = c(1 + 2e-5)) on the unscaled and on the rescaled model (CLARABEL tight).
Nothing here enters the arbitration of Section 14.1.  NUMERICAL EVIDENCE ONLY (except the exact check in (A)).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E0_core"))
from exact import Q2, RHO as RHO_X, exact_check, gram_from_factor  # noqa: E402
from formulas import silver, RHO  # noqa: E402
from pep_common import (build, solve_primal, solve_dual, solve_margin, polish_dual, scaled_model, unscale_primal,  # noqa: E402
                        unscale_dual, TIGHT)
from residuals import primal_residuals, dual_residuals, dual_ok, stage_admissible  # noqa: E402
from witness import recover, witness_level  # noqa: E402
from point import write_csv, Tee, versions  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E2_silver")
BAD = ("infeasible", "unbounded", "error")


def exact_instance(k):
    """Bok-Altschuler App. A.2 instance: f(x) = a x, h = indicator of [0, inf), x_0 = 1 (same data as E0.1)."""
    sf, sx = silver(k)
    n = len(sf)
    ax = Q2(1) / (2 * (RHO_X ** k - 1))
    xx = [Q2(1)]
    for st in sx:
        xx.append(xx[-1] - st * ax)
    cx = Q2(1) / (4 * (RHO_X ** k) - 4)
    Px = [[1]] + [[ax]] * (n + 2) + [[0]] * n
    ex = exact_check(sx, gram_from_factor(Px, None), [ax * v for v in xx], [0] * n, cx)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kmax", type=int, default=5)
    args = ap.parse_args()
    out = os.path.join(OUT, "smoke") if args.smoke else OUT
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "confirm_log.txt"))
    kmax = 2 if args.smoke else args.kmax
    t0 = time.time()
    log(f"E2 second confirmation (PLAN v3 14.4)  start {time.strftime('%Y-%m-%d %H:%M:%S')}  smoke={args.smoke} kmax={kmax}")
    log(versions())
    rows = []
    for k in range(1, kmax + 1):
        tk = time.time()
        sf, sx = silver(k)
        n = len(sf)
        c = 1 / (4 * RHO ** k - 4)
        cx = Q2(1) / (4 * (RHO_X ** k) - 4)
        a = 1 / (2 * (RHO ** k - 1))
        M = build(sf)
        row = dict(k=k, n_steps=n, c=c)
        # ---------------- (A)
        ex = exact_instance(k)
        row.update(A_exact_feasible=bool(ex["feasible"]), A_exact_n_violated=ex["n_violated"], A_exact_min_slack=ex["min_slack"],
                   A_exact_obj_equals_c=bool(ex["cmp_c"] == 0))
        cands = []
        duals = {}
        for nm, opts in (("S1", None), ("S2", TIGHT)):
            du = solve_dual(M, opts=opts)
            duals[nm] = du
            if du["m"] is not None:
                cands.append((nm + ":raw", du["m"], du["tau"], du["status"]))
                cands.append((nm + ":polished", polish_dual(M, du["m"]), du["tau"], du["status"]))
        row["A_pass"], row["A_source"] = False, ""
        for src, m, tau, st in cands:
            dr = dual_residuals(M, m, tau)
            dd = (dr["d"] - c) / c
            ok = dual_ok(dr) and not any(b in st for b in BAD)
            log(f"k={k} (A) candidate {src:12s} status={st} d={dr['d']:.13f} delta_d={dd:+.3e} min_mult={dr['min_mult']:.2e} "
                f"lam_min_S={dr['lam_min_S']:.2e} eq={dr['eq_res']:.2e} residuals_ok={ok}")
            row[f"A_{src}_delta_d"], row[f"A_{src}_lam_min_S"] = dd, dr["lam_min_S"]
            row[f"A_{src}_min_mult"], row[f"A_{src}_eq_res"], row[f"A_{src}_res_ok"] = dr["min_mult"], dr["eq_res"], bool(ok)
            if ok and row["A_source"] == "":
                row.update(A_source=src, A_d=dr["d"], A_delta_d=dd, A_lam_min_S=dr["lam_min_S"], A_min_mult=dr["min_mult"],
                           A_eq_res=dr["eq_res"])
                row["A_pass"] = bool(ex["feasible"] and ex["cmp_c"] == 0 and -1e-6 <= dd <= 1e-6)
        log(f"k={k} (A) exact instance feasible={ex['feasible']} obj==c: {ex['cmp_c'] == 0}; dual source={row['A_source'] or 'none'} "
            f"delta_d={row.get('A_delta_d', float('nan')):+.3e}  ->  A_pass={row['A_pass']}")
        # ---------------- (B)
        lam = np.ones(M.dim)
        lam[1:] = a
        M2 = scaled_model(M, lam, c)
        row["B_pass"], row["B_setting"] = False, ""
        for nm, opts in (("S1", None), ("S2", TIGHT)):
            pr2, du2 = solve_primal(M2, opts=opts), solve_dual(M2, opts=opts)
            G, F = unscale_primal(M2, pr2)
            m, tau = unscale_dual(M2, du2)
            rp, rd = primal_residuals(M, G, F), dual_residuals(M, m, tau)
            ok, why = stage_admissible(rp["p"], rd, pr2["status"], du2["status"])
            dp, dd = (rp["p"] - c) / c, (rd["d"] - c) / c
            pre = f"B_{nm}"
            row.update({f"{pre}_p_status": pr2["status"], f"{pre}_d_status": du2["status"], f"{pre}_p": rp["p"], f"{pre}_d": rd["d"],
                        f"{pre}_delta_p": dp, f"{pre}_delta_d": dd,
                        f"{pre}_gap_rel": (rd["d"] - rp["p"]) / abs(rd["d"]) if np.isfinite(rd["d"]) else np.nan,
                        f"{pre}_lam_min_G": rp.get("lam_min_G", np.nan), f"{pre}_max_viol": rp.get("max_viol", np.nan),
                        f"{pre}_norm_res": rp.get("norm_res", np.nan), f"{pre}_min_mult": rd["min_mult"],
                        f"{pre}_lam_min_S": rd["lam_min_S"], f"{pre}_eq_res": rd["eq_res"], f"{pre}_admissible": bool(ok),
                        f"{pre}_adm_reason": why, f"{pre}_p_time": pr2["time"], f"{pre}_d_time": du2["time"]})
            pres_ok = bool(np.isfinite(rp["p"]) and rp["lam_min_G"] >= -1e-8 and rp["max_viol"] <= 1e-8 and rp["norm_res"] <= 1e-8)
            row[f"{pre}_primal_res_ok_1e-8"] = pres_ok
            log(f"k={k} (B) scaled CLARABEL {nm}: status {pr2['status']}/{du2['status']} p={rp['p']:.13f} d={rd['d']:.13f} "
                f"delta_p={dp:+.3e} delta_d={dd:+.3e} lam_min_S={rd['lam_min_S']:.2e} min_mult={rd['min_mult']:.2e} eq={rd['eq_res']:.2e} "
                f"lam_min_G={rp.get('lam_min_G', float('nan')):.2e} max_viol={rp.get('max_viol', float('nan')):.2e} admissible={ok} [{why}] "
                f"primal_res<=1e-8: {pres_ok}  ({pr2['time']:.1f}+{du2['time']:.1f}s)")
            if ok and row["B_setting"] == "":
                row.update(B_setting=nm, B_delta_d=dd, B_delta_p=dp, B_primal_res_ok=pres_ok)
                row["B_pass"] = bool(-1e-6 <= dd <= 1e-6)
        log(f"k={k} (B) first admissible setting: {row['B_setting'] or 'none'}  ->  B_pass={row['B_pass']}")
        # ---------------- (C)
        for tag, Mx, floor in (("C_unscaled", M, c * (1 + 2e-5)), ("C_scaled", M2, 1 + 2e-5)):
            mg = solve_margin(Mx, floor)
            row[f"{tag}_status"], row[f"{tag}_t"], row[f"{tag}_time"] = mg["status"], mg["t"], mg["time"]
            lvl = "not_attempted(t<=0 or unusable)"
            if mg["G"] is not None and np.isfinite(mg["t"]) and mg["t"] > 0 and not any(b in mg["status"] for b in BAD):
                G = mg["G"] if Mx is M else unscale_primal(M2, mg)[0]
                w = recover(M, G, sx, cx)
                lvl = witness_level(w, c)
                row[f"{tag}_wit_obj"], row[f"{tag}_wit_v1"], row[f"{tag}_wit_v2"] = w["obj"], w["v1"], w["v2"]
            row[f"{tag}_wit_level"] = lvl
            log(f"k={k} (C) margin SDP {tag}: status={mg['status']} t={mg['t']:+.3e} witness={lvl} ({mg['time']:.1f}s)")
        if row["B_pass"]:
            row["level"] = "B: second solver (rescaled CLARABEL) meets all holds conditions"
        elif row["A_pass"]:
            row["level"] = "A only: exact lower-bound instance + CLARABEL dual point (hybrid interval)"
        else:
            row["level"] = "neither A nor B"
        row["seconds"] = time.time() - tk
        log(f"k={k} conclusion level: {row['level']}  ({row['seconds']:.1f} s)")
        rows.append(row)
        write_csv(os.path.join(out, "confirm.csv"), rows)
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
