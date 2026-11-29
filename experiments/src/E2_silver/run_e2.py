"""E2: silver stepsizes, n = 2^k - 1 steps (PLAN.md Section 5).  Table 1.

    experiments/.venv/Scripts/python experiments/src/E2_silver/run_e2.py [--smoke] [--kmax 5] [--scs-limit 600]

Per k: prox-gradient PEP (primal + dual; default CLARABEL, tight CLARABEL, SCS), independent residuals, witness
recovery with exact verification over Q(sqrt 2), label; and the same schedule for unconstrained GD (h = 0).
Results are appended to silver.csv after every k, so a time-out at k = 5 loses nothing.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E0_core"))
from exact import Q2, RHO as RHO_X  # noqa: E402
from formulas import silver, RHO, SQ2  # noqa: E402
from pep_common import build, solve_primal, solve_dual, TIGHT, SCS_OPTS  # noqa: E402
from residuals import primal_residuals, dual_residuals, arbitrate  # noqa: E402
from point import full_point, write_csv, Tee, versions  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E2_silver")


def gd_block(steps, c, scs_limit):
    """Unconstrained GD (h = 0) with the same schedule: all three solver settings."""
    M = build(steps, has_h=False)
    row = {}
    o = dict(SCS_OPTS)
    o["time_limit_secs"] = scs_limit
    stages = []
    for pre, solver, opts in (("def", "CLARABEL", None), ("tight", "CLARABEL", TIGHT), ("scs", "SCS", o)):
        pr, du = solve_primal(M, solver=solver, opts=opts), solve_dual(M, solver=solver, opts=opts)
        rp, rd = primal_residuals(M, pr["G"], pr["F"]), dual_residuals(M, du["m"], du["tau"])
        stages.append(({"def": "default"}.get(pre, pre), rp["p"], rd, pr["status"], du["status"]))
        row.update({f"gd_{pre}_p": rp["p"], f"gd_{pre}_d": rd["d"], f"gd_{pre}_p_status": pr["status"], f"gd_{pre}_d_status": du["status"],
                    f"gd_{pre}_delta_p": (rp["p"] - c) / c, f"gd_{pre}_delta_d": (rd["d"] - c) / c,
                    f"gd_{pre}_lam_min_G": rp["lam_min_G"], f"gd_{pre}_max_viol": rp["max_viol"], f"gd_{pre}_norm_res": rp["norm_res"],
                    f"gd_{pre}_min_mult": rd["min_mult"], f"gd_{pre}_lam_min_S": rd["lam_min_S"], f"gd_{pre}_eq_res": rd["eq_res"],
                    f"gd_{pre}_p_time": pr["time"], f"gd_{pre}_d_time": du["time"]})
    row["gd_closed_form"] = c
    # PLAN v3 14.1: the same arbitration (first admissible stage S1 -> S2 -> S3) for the unconstrained-GD column
    arb = arbitrate(c, stages)
    row["gd_v3_stage"], row["gd_v3_core"], row["gd_v3_reason"] = arb["stage"], arb["core"], arb["reason"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kmax", type=int, default=5)
    ap.add_argument("--scs-limit", type=float, default=600.0)
    args = ap.parse_args()
    out = os.path.join(OUT, "smoke") if args.smoke else OUT
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "log.txt"))
    kmax = 2 if args.smoke else args.kmax
    t0 = time.time()
    log(f"E2 silver table  start {time.strftime('%Y-%m-%d %H:%M:%S')}  smoke={args.smoke} kmax={kmax} scs_limit={args.scs_limit}s")
    log(versions())
    rows = []
    for k in range(1, kmax + 1):
        tk = time.time()
        sf, sx = silver(k)
        n = len(sf)
        c = 1 / (4 * RHO ** k - 4)
        cx = Q2(1) / (4 * (RHO_X ** k) - 4)
        proved = RHO / (SQ2 * (4 * RHO ** k - 2))
        row = dict(k=k, n_steps=n, sum_alpha=sum(sf), rho_k_minus_1=RHO ** k - 1, proved_upper_bound_BA=proved, conjectured=c, gram_dim=2 * n + 3)
        r = full_point(sf, sx, c, cx, audit=True, scs=True, do_witness=True, scs_time_limit=args.scs_limit, diag_margin=True)
        r.pop("n", None)
        r["steps"] = f"silver(k={k})"
        row.update(r)
        log(f"k={k} n={n}: c={c:.12f}  default p={r['def_p']:.12f} d={r['def_d']:.12f} ({r['def_p_status']}/{r['def_d_status']}, "
            f"{r['def_p_time']:.1f}+{r['def_d_time']:.1f}s) label={r['label']} [{r['label_reason']}]")
        log(f"      tight   p={r['tight_p']:.12f} d={r['tight_d']:.12f} ({r['tight_p_status']}/{r['tight_d_status']}, "
            f"{r['tight_p_time']:.1f}+{r['tight_d_time']:.1f}s) label={r['label_tight']} [{r['label_tight_reason']}]")
        log(f"      SCS     p={r['scs_p']:.12f} d={r['scs_d']:.12f} ({r['scs_p_status']}/{r['scs_d_status']}, "
            f"{r['scs_p_time']:.1f}+{r['scs_d_time']:.1f}s) label={r.get('label_scs')}  SCS-CLARABEL(d)={r['scs_minus_clarabel_d']:+.2e}")
        log(f"      label_v3={r['label_v3']} (arbitrated stage: {r['v3_stage'] or 'none'}) [{r['v3_reason']}]")
        log(f"      admissible: " + "; ".join(f"{nm}={r.get('adm_' + nm)} [{r.get('adm_' + nm + '_reason')}]" for nm in ("default", "tight", "scs")))
        log(f"      wit_method={r['wit_method']!r} margin: {r.get('margin_status')!r} t={r.get('margin_t')!r}; diag_margin: "
            f"{r.get('diag_margin_status', '')!r} t={r.get('diag_margin_t', '')!r} wit={r.get('diag_margin_wit', '')!r}")
        log(f"      label_any={r['label_any']}  witness: lp={r['wit_lp_status']} eta={r['wit_eta']} v1={r['wit_v1']} v2={r['wit_v2']} "
            f"obj={r['wit_obj']} level={r['wit_level']} rank={r['wit_rank']}  numrank(G)={r.get('G_numrank_1e-6')}")
        cg = 1 / (4 * RHO ** k - 2)
        g = gd_block(sf, cg, args.scs_limit)
        row.update(g)
        log(f"      GD(h=0): closed form {cg:.12f}; default p={g['gd_def_p']:.12f} d={g['gd_def_d']:.12f}; tight p={g['gd_tight_p']:.12f} "
            f"d={g['gd_tight_d']:.12f}; SCS p={g['gd_scs_p']:.12f} d={g['gd_scs_d']:.12f} ({g['gd_scs_p_status']}/{g['gd_scs_d_status']})")
        log(f"      GD arbitration: stage={g['gd_v3_stage'] or 'none'} core={g['gd_v3_core']} [{g['gd_v3_reason']}]")
        row["seconds_total_k"] = time.time() - tk
        log(f"      k={k} total {row['seconds_total_k']:.1f} s")
        rows.append(row)
        write_csv(os.path.join(out, "silver.csv"), rows)
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
