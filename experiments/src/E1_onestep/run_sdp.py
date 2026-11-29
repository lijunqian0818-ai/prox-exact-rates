"""E1(a): one-step PEP value on the stepsize grid of PLAN.md Section 4(a), any dimension.

    experiments/.venv/Scripts/python experiments/src/E1_onestep/run_sdp.py [--smoke]

Every grid point gets the full protocol (default CLARABEL primal + dual, residuals, witness, label) AND the
audit re-solves (tight CLARABEL, SCS).  The plan asks for the audit only on the special points, on [1.45, 1.75]
and on a 5% sample of the rest; auditing every point is a superset of that (so no sampling seed is needed).
"""
import argparse
import os
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E0_core"))
from exact import Q2, SQRT2  # noqa: E402
from formulas import W, W_exact, W1, ALPHA1, B2_X  # noqa: E402
from point import full_point, write_csv, Tee, versions  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E1_onestep")


def grid(smoke=False):
    pts = {}

    def add(ex, name=""):
        key = (ex.a, ex.b)
        if key in pts:
            if name:
                pts[key]["special"] = name
        else:
            pts[key] = dict(exact=ex, special=name)

    if smoke:
        for s in ("0.5", "1.0", "1.5", "1.6", "1.9"):
            add(Q2(Fraction(s)))
    else:
        for k in range(1, 40):
            add(Q2(Fraction(5 * k, 100)))
        for k in range(61):
            add(Q2(Fraction(1450 + 5 * k, 1000)))
    add(SQRT2, "sqrt2")
    add(Q2(Fraction(3, 2)), "3/2")
    add(Q2(Fraction(ALPHA1)), "alpha_1 (float value taken as exact rational)")
    add(Q2(Fraction(8, 5)), "8/5")
    add(B2_X, "1+1/sqrt2")
    add(Q2(Fraction("1.99")), "1.99")
    return sorted(pts.values(), key=lambda d: float(d["exact"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = os.path.join(OUT, "smoke") if args.smoke else OUT
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "log_sdp.txt"))
    t0 = time.time()
    log(f"E1(a) one-step SDP  start {time.strftime('%Y-%m-%d %H:%M:%S')}  smoke={args.smoke}")
    log(versions())
    rows = []
    for pt in grid(args.smoke):
        ax = pt["exact"]
        af = float(ax)
        c = W(af)
        r = full_point([af], [ax], c, W_exact(ax))
        row = dict(alpha=repr(af), special=pt["special"], in_mid_grid=bool(1.45 <= af <= 1.75), W=c, W1=W1(af))
        row.update(r)
        rows.append(row)
        log(f"  alpha={af:.6f} {pt['special'][:12]:12s} W={c:.10f} p={r['def_p']:.10f} d={r['def_d']:.10f} "
            f"dd={r['def_delta_d']:+.1e} ddT={r['tight_delta_d']:+.1e} label={r['label']} | tight={r['label_tight']} | "
            f"scs={r.get('label_scs')} | any={r['label_any']} | v3={r['label_v3']}@{r['v3_stage']} | wit={r['wit_level']} rankG={r.get('G_numrank_1e-6')}")
    write_csv(os.path.join(out, "sdp.csv"), rows)

    def cnt(key):
        o = {}
        for r in rows:
            o[r[key]] = o.get(r[key], 0) + 1
        return o

    log(f"points: {len(rows)}")
    for key in ("label_v3", "v3_stage", "wit_method", "label", "label_tight", "label_scs", "label_any", "label_old_rule_dual_only", "wit_level",
                "def_p_status", "def_d_status", "tight_p_status", "tight_d_status", "scs_p_status", "scs_d_status"):
        log(f"count {key}: {cnt(key)}")
    for pre in ("def", "tight", "scs"):
        log(f"max |delta_d| {pre}: {max(abs(r[pre + '_delta_d']) for r in rows):.3e}; max |delta_p| {pre}: "
            f"{max(abs(r[pre + '_delta_p']) for r in rows):.3e}; max delta_d: {max(r[pre + '_delta_d'] for r in rows):+.3e}; "
            f"min delta_d: {min(r[pre + '_delta_d'] for r in rows):+.3e}")
    log(f"max |SCS - CLARABEL| dual value: {max(abs(r['scs_minus_clarabel_d']) for r in rows):.3e}")
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
