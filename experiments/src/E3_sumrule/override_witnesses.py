"""E3: re-derive and re-verify, in exact rational arithmetic, the witnesses behind the label overrides.

The classifier of the reported run (core.eval_point) labels a point `fails` only if a witness has floating-point
objective >= c (1 + 1e-5).  A witness with a smaller excess that nevertheless passes the exact check V2 does not
change the label.  This script
  1. finds, in every E3 table of the reported run, the points whose label is not `fails` although the recorded
     witness passed V2 (column wit_v2 == True);
  2. re-solves each of them with the same code path as core.eval_point (stages S1 "default", S2 "tight"; main
     witness procedure witness.recover on each primal solution; the back-up margin SDP is not triggered at a
     point unless some solve exceeds c by more than 1e-5, as in core.eval_point);
  3. re-checks every recovered witness with an exact checker written independently of witness.check_data
     (function exact_check below; fractions.Fraction only);
  4. stores the witness data (floats as hex strings, i.e. exact dyadic rationals) in
     results/<version>/E3_sumrule/override_witnesses/<id>.json, so that final_labels.py can repeat the exact
     check without any solver.

What a passing exact check proves: for the EXACT stepsizes listed under "steps_exact" (the nominal rationals
for grid nodes; for off-grid points the binary value of the floating-point stepsize), there are an L-smooth
convex f (L = 1) and a closed proper convex h such that proximal gradient descent from x_0 with
||x_0 - x_*|| <= 1 ends with F(x_n) - F_* > 1 / (4 sum_t a_t).  (Interpolation theorems of Taylor, Hendrickx
and Glineur; correctness of this checker is assumed.)

Usage (repository root):  PEP_RESULTS_VERSION=v3 python experiments/src/E3_sumrule/override_witnesses.py
       --check-only : do not solve; only repeat the exact check on the stored JSON files.
"""
import csv
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
WDIR = os.path.join(OUT, "override_witnesses")
TABLES = ["two_nodes", "aba_nodes", "two_probes", "aba_probes", "two_slices", "aba_slices", "asym",
          "breakpoints", "order", "special", "firstround_resolved"]


def exact_step(a):
    """Same convention as witness.exact_step: nominal rational if the float is (to 1e-13) a rational with
    denominator <= 100000, otherwise the exact binary value of the float."""
    fr = Fraction(float(a))
    nom = fr.limit_denominator(100000)
    if abs(float(nom) - float(a)) < 1e-13:
        return nom, "nominal"
    return fr, "dyadic"


def exact_check(steps, d, g, gstar, s, f, h):
    """Independent exact check.  All arguments are Fractions (vectors = lists of Fractions).

    Points: x_* = 0 with f_* = h_* = 0, gradient g_*, subgradient s_* = -g_* (optimality);
            x_0 = d;  x_{t+1} = x_t - a_t (g_t + s_{t+1}),  t = 0..n-1  (proximal gradient step with
            s_{t+1} in dh(x_{t+1})).
    Conditions:
      (F) f_i >= f_j + <g_j, x_i - x_j> + 1/2 ||g_i - g_j||^2   for all ordered pairs of {0..n, *}   (L = 1)
      (H) h_i >= h_j + <s_j, x_i - x_j>                         for all ordered pairs of {1..n, *}
      (R) ||x_0 - x_*||^2 <= 1
    Returns the smallest slacks, ||d||^2, the objective f_n + h_n and c = 1 / (4 sum a_t), all exact."""
    n = len(steps)
    r = len(d)

    def ip(u, v):
        return sum((u[k] * v[k] for k in range(r)), Fraction(0))

    xs = [list(d)]
    for t in range(n):
        xs.append([xs[t][k] - steps[t] * (g[t][k] + s[t][k]) for k in range(r)])
    zero = [Fraction(0)] * r
    P = {i: (xs[i], g[i], f[i]) for i in range(n + 1)}
    P["*"] = (zero, list(gstar), Fraction(0))
    Q = {i: (xs[i], s[i - 1], h[i - 1]) for i in range(1, n + 1)}
    Q["*"] = (zero, [-v for v in gstar], Fraction(0))
    sf, sh = [], []
    for i in P:
        for j in P:
            if i == j:
                continue
            xi, gi, fi = P[i]
            xj, gj, fj = P[j]
            dx = [xi[k] - xj[k] for k in range(r)]
            dg = [gi[k] - gj[k] for k in range(r)]
            sf.append(fi - fj - ip(gj, dx) - ip(dg, dg) / 2)
    for i in Q:
        for j in Q:
            if i == j:
                continue
            xi, si, hi = Q[i]
            xj, sj, hj = Q[j]
            sh.append(hi - hj - ip(sj, [xi[k] - xj[k] for k in range(r)]))
    c = Fraction(1) / (4 * sum(steps))
    return dict(min_slack_f=min(sf), min_slack_h=min(sh), n_ineq_f=len(sf), n_ineq_h=len(sh),
                norm2_d=ip(d, d), obj=f[n] + h[n - 1], c=c)


def verdict(res):
    feas = res["min_slack_f"] >= 0 and res["min_slack_h"] >= 0 and res["norm2_d"] <= 1
    return bool(feas), bool(feas and res["obj"] > res["c"])


def _fx(v):
    return Fraction(float.fromhex(v))


def check_data_dict(steps, D):
    return exact_check(steps, [_fx(v) for v in D["d"]], [[_fx(v) for v in row] for row in D["g"]],
                       [_fx(v) for v in D["gstar"]], [[_fx(v) for v in row] for row in D["s"]],
                       [_fx(v) for v in D["f"]], [_fx(v) for v in D["h"]])


def check_file(path):
    """Repeat the exact check on a stored witness file.
    Returns (passes, best passing record or None, file content)."""
    with open(path, encoding="utf-8") as fh:
        J = json.load(fh)
    steps = [Fraction(a) for a in J["steps_exact"]]
    best = None
    for name, W in J["witnesses"].items():
        if not W.get("data"):
            continue
        res = check_data_dict(steps, W["data"])
        feas, ok = verdict(res)
        rec = dict(stage=name, feasible=feas, passes=ok, obj=res["obj"], c=res["c"],
                   excess=res["obj"] - res["c"], rel_excess=(res["obj"] - res["c"]) / res["c"])
        if ok and (best is None or rec["excess"] > best["excess"]):
            best = rec
    return (best is not None), best, J


def find_points():
    csv.field_size_limit(10 ** 9)
    pts = []
    for name in TABLES:
        p = os.path.join(OUT, name + ".csv")
        if not os.path.exists(p):
            print("  (table %s.csv not present; skipped)" % name)
            continue
        with open(p, encoding="utf-8") as fh:
            for k, r in enumerate(csv.DictReader(fh)):
                if r["label"] != "fails" and r["wit_v2"] == "True":
                    n = int(r["n"])
                    pts.append(dict(table=name, row=k, n=n, steps=[float(r["a%d" % i]) for i in range(n)],
                                    steps_repr=[r["a%d" % i] for i in range(n)], raw=r))
    return pts


def point_id(table, row, r):
    if table.endswith("_nodes"):
        return "%s_i%s_j%s" % (table, r["i"], r["j"])
    return "%s_row%d" % (table, row)


def main():
    os.makedirs(WDIR, exist_ok=True)
    if "--check-only" in sys.argv:
        allok = True
        for fn in sorted(os.listdir(WDIR)):
            if fn.endswith(".json"):
                ok, best, J = check_file(os.path.join(WDIR, fn))
                allok &= ok
                print("%-34s %s  stage=%s  rel. excess=%.6e" % (
                    fn, "PASS" if ok else "FAIL", best and best["stage"],
                    float(best["rel_excess"]) if best else 0))
        print("ALL PASS" if allok else "SOME FAILED")
        sys.exit(0 if allok else 1)

    import core
    import pep
    import witness as wt

    pts = find_points()
    print("points with a recorded exact witness and a label other than `fails`: %d" % len(pts))
    for p in pts:
        steps, n, raw = p["steps"], p["n"], p["raw"]
        c = 1.0 / (4.0 * sum(steps))
        B = pep.build(steps)
        ex = [exact_step(a) for a in steps]
        st = [e[0] for e in ex]
        J = dict(id=point_id(p["table"], p["row"], raw), table=p["table"], family=raw["family"],
                 kind=raw["kind"], tag=raw["tag"], i=raw["i"], j=raw["j"], n=n,
                 steps_float_repr=p["steps_repr"], steps_exact=[str(e[0]) for e in ex],
                 steps_kind=[e[1] for e in ex],
                 step_rounding_abs=["%.3e" % abs(float(e[0] - Fraction(sr))) if e[1] == "dyadic" else "0"
                                    for e, sr in zip(ex, p["steps_repr"])],
                 raw_label=raw["label"], raw_subclass=raw["subclass"], raw_arb_stage=raw["arb_stage"],
                 raw_arb_delta_d=raw["arb_delta_d"], raw_wit_obj=raw["wit_obj"],
                 raw_wit_v2_delta=raw["wit_v2_delta"], raw_fb_status=raw["fb_status"],
                 c_exact=str(Fraction(1) / (4 * sum(st))), witnesses={})
        print("\n%s  steps=%s (%s)  raw label=%s/%s" % (J["id"], J["steps_exact"], "+".join(J["steps_kind"]),
                                                       raw["label"], raw["subclass"]))
        dmax = -1.0
        for name in ("default", "tight"):
            R = core._solve_set(B, c, name)
            dmax = max(dmax, R.get("delta_d", -1), R.get("delta_p", -1))
            W = dict(delta_p=R.get("delta_p"), delta_d=R.get("delta_d"), attempted=False)
            if R["p_usable"] and max(R.get("delta_p", -1), R.get("delta_d", -1)) > core.TOL_HOLD:
                w = wt.recover(B, steps, R["G"], c)
                W.update(attempted=True, found=bool(w.get("found")), why=w.get("why", ""))
                if w.get("found"):
                    d, g, gstar, s, f, h = wt.split(w["F"], w["v"], n)

                    def hx(v):
                        return float(v).hex()

                    D = dict(d=[hx(v) for v in d], g=[[hx(v) for v in row] for row in g],
                             gstar=[hx(v) for v in gstar], s=[[hx(v) for v in row] for row in s],
                             f=[hx(v) for v in f], h=[hx(v) for v in h])
                    res = check_data_dict(st, D)
                    feas, ok = verdict(res)
                    W.update(rank=int(w["rank"]), eta=w["eta"], obj_float=w["obj"],
                             v2_of_witness_py=bool(w.get("v2")), exact_feasible=feas, exact_passes=ok,
                             exact_obj=str(res["obj"]), exact_excess=str(res["obj"] - res["c"]),
                             exact_rel_excess="%.12e" % float((res["obj"] - res["c"]) / res["c"]),
                             exact_min_slack_f="%.3e" % float(res["min_slack_f"]),
                             exact_min_slack_h="%.3e" % float(res["min_slack_h"]),
                             exact_norm2_d_minus_1="%.3e" % float(res["norm2_d"] - 1),
                             n_ineq=res["n_ineq_f"] + res["n_ineq_h"],
                             reproduces_recorded_obj=(repr(w["obj"]) == raw["wit_obj"]), data=D)
                    print("  %-7s witness: rank %d, obj(float)=%r, recorded=%s, exact check %s, "
                          "rel. excess %s, witness.py V2=%s" % (
                              name, w["rank"], w["obj"], raw["wit_obj"], "PASS" if ok else "FAIL",
                              W["exact_rel_excess"], w.get("v2")))
                else:
                    print("  %-7s witness: not found (%s)" % (name, w.get("why")))
            else:
                print("  %-7s witness: not attempted (delta_p=%s, delta_d=%s)" % (name, R.get("delta_p"),
                                                                                R.get("delta_d")))
            J["witnesses"][name] = W
        J["margin_sdp_triggered"] = bool(dmax > core.TOL_FAIL)
        print("  back-up margin SDP triggered by the rule of core.eval_point: %s (max delta = %.3e)"
              % (J["margin_sdp_triggered"], dmax))
        with open(os.path.join(WDIR, J["id"] + ".json"), "w", encoding="utf-8") as fh:
            json.dump(J, fh, indent=1)


if __name__ == "__main__":
    main()
