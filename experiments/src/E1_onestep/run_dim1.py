"""E1(b): one-dimensional search (PLAN.md Section 4(b)).

    experiments/.venv/Scripts/python experiments/src/E1_onestep/run_dim1.py [--smoke] [--procs 6]

Outputs (experiments/results/E1_onestep/): dim1.csv, dim1_scans.npz, dim1_scan_curves.csv, dim1_mesh.csv,
dim1_v3.csv, dim1_slsqp_seed*.csv, witnesses/dim1_*.json, log_dim1.txt.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E0_core"))
sys.path.insert(0, HERE)
from exact import Q2  # noqa: E402
from formulas import W, W1, W1_exact, ALPHA1, B2, B2_X  # noqa: E402
from pep_common import build  # noqa: E402
from witness import recover, witness_level  # noqa: E402
from point import write_csv, Tee, versions  # noqa: E402
import dim1  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E1_onestep")
SEEDS = (20261128, 1, 2)
MESH_ALPHAS = [("0.5", None), ("1.0", None), ("1.3", None), ("1.5", None), ("alpha_1", None), ("1.6", None),
               ("1+1/sqrt2", None), ("1.9", None)]


def alpha_list(smoke):
    pts = {}

    def add(ex, name):
        pts[(ex.a, ex.b)] = dict(exact=ex, name=name)

    if smoke:
        for s in ("1.0", "1.5", "1.6", "1.9"):
            add(Q2(Fraction(s)), s)
    else:
        for k in range(61):
            fr = Fraction(1450 + 5 * k, 1000)
            add(Q2(fr), f"{float(fr):.3f}")
        for s in ("0.5", "1.0", "1.3", "1.9", "1.98"):
            add(Q2(Fraction(s)), s)
    add(Q2(Fraction(ALPHA1)), "alpha_1")
    add(B2_X, "1+1/sqrt2")
    return sorted(pts.values(), key=lambda d: float(d["exact"]))


def extras(al):
    # end points / degenerate positions and the xi of the two extremal instances of Prop. A.2
    return (-1.0, 0.0, 1.0, 1.0 - al, 0.5)


def _slsqp_task(args):
    seed, idx, al, nstarts, path = args
    spec = importlib.util.spec_from_file_location("thmA_dim1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng([seed, idx])
    t0 = time.time()
    val = mod.scalar_worst_case(al, nstarts, rng)
    return seed, idx, al, float(val), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    out = os.path.join(OUT, "smoke") if args.smoke else OUT
    os.makedirs(os.path.join(out, "witnesses"), exist_ok=True)
    log = Tee(os.path.join(out, "log_dim1.txt"))
    t0 = time.time()
    log(f"E1(b) one-dimensional search  start {time.strftime('%Y-%m-%d %H:%M:%S')}  smoke={args.smoke}")
    log(versions())
    h = 4e-3 if args.smoke else 1e-3
    alphas = alpha_list(args.smoke)
    rows, scans, v3rows = [], {}, []
    rep = {"0.5", "1.0", "1.3", "1.500", "1.5", "alpha_1", "1.600", "1.6", "1+1/sqrt2", "1.9"}
    for pt in alphas:
        ax, name = pt["exact"], pt["name"]
        al = float(ax)
        ts = time.time()
        r = dim1.scan(al, h=h, lim=1.5, extra=extras(al))
        scans[name] = (r["xs"], r["vals"])
        val, st, viol, z = dim1.inner(al, r["best_xi"])
        w1 = W1(al)
        row = dict(alpha=repr(al), name=name, W1=w1, W=W(al), best=r["best"], best_xi=r["best_xi"], diff_W1=r["best"] - w1,
                   grid_max=r["grid_max"], grid_arg=r["grid_arg"], n_candidate_peaks=r["n_candidates"], n_refined=r["n_refined"],
                   peaks=json.dumps([[round(p["xi_ref"], 9), p["v_ref"]] for p in r["refined"][:10]]),
                   max_at_scan_endpoint=r["at_endpoint"], inner_status_counts=json.dumps({k: v for k, v in r["stats"].items() if not k.startswith("_")}),
                   inner_max_viol_seen=r["stats"].get("_max_viol", 0.0), inner_rejected=r["stats"].get("_rejected", 0),
                   best_status=st, best_viol=viol, mesh=h, seconds=time.time() - ts)
        # V1 / V2 on the optimal data (witness pipeline of PLAN 2.3 applied to the rank-one data)
        if z is not None:
            s1 = (1.0 - r["best_xi"]) / al - z[dim1.IG0]
            P = np.array([[1.0], [z[dim1.IG0]], [z[dim1.IG1]], [z[dim1.IGS]], [s1]])
            M = build([al])
            wd = recover(M, P @ P.T, [ax], W1_exact(ax))
            row.update(wit_lp_status=wd["lp_status"], wit_eta=wd["eta"], wit_v1=wd["v1"], wit_v2=wd["v2"], wit_obj=wd["obj"],
                       wit_obj_minus_W1=wd["obj"] - w1, wit_v2_cmp_W1=wd["v2_cmp_c"], wit_level=witness_level(wd, w1),
                       wit_rank=wd["rank"])
            json.dump(dict(alpha=al, name=name, xi=r["best_xi"], g0=z[0], g1=z[1], gs=z[2], f0=z[3], f1=z[4], s1=s1, h1=s1 * r["best_xi"],
                           value=val, W1=w1, max_violation=viol,
                           note="alpha_1 is not in Q(sqrt 2): exact check uses the float value as a rational" if name == "alpha_1" else ""),
                      open(os.path.join(out, "witnesses", f"dim1_{name.replace('/', '_').replace('+', 'p')}.json"), "w"), indent=1)
            # V3 on representative alphas: explicit (f, h), run one step directly
            if name in rep:
                f, df, hfun, prox = dim1.explicit_instance(al, r["best_xi"], z)
                x1 = prox(1.0 - al * df(1.0), al)
                gap = f(x1) + hfun(x1) - f(0.0) - hfun(0.0)
                xs = np.linspace(-3, 3, 6001)
                Fv = np.array([f(x) + hfun(x) for x in xs])
                dfv = np.array([df(x) for x in xs])
                slopes = np.diff(dfv) / np.diff(xs)
                v3 = dict(alpha=repr(al), name=name, xi_data=r["best_xi"], x1_run=x1, abs_x1_err=abs(x1 - r["best_xi"]), gap_data=val,
                          gap_run=gap, abs_gap_err=abs(gap - val), W1=w1, gap_run_minus_W1=gap - w1,
                          min_F_minus_F0_on_grid=float(Fv.min() - (f(0.0) + hfun(0.0))), df_slope_min=float(slopes.min()),
                          df_slope_max=float(slopes.max()), df0_minus_gs=df(0.0) - z[dim1.IGS], df1_minus_g0=df(1.0) - z[dim1.IG0])
                # Pass rule = PLAN 4(b): trajectory and gap agree with the data to 1e-8 (plus: 0 minimises F on a grid).
                # f = (phi + |.|^2/2)^* is convex and 1-smooth by construction for ANY data, so the finite-difference
                # slopes of df (step 1e-3, noise ~1e-5 from data errors ~1e-8) are recorded as a diagnostic only.
                v3["passed"] = bool(v3["abs_x1_err"] <= 1e-8 and v3["abs_gap_err"] <= 1e-8 and v3["min_F_minus_F0_on_grid"] >= -1e-8)
                v3rows.append(v3)
        rows.append(row)
        log(f"  alpha={al:.6f} {name:10s} best={r['best']:.10f} at xi={r['best_xi']:+.7f} W1={w1:.10f} diff={r['best'] - w1:+.2e} "
            f"peaks={r['n_candidates']} wit={row.get('wit_level')} lp={row.get('wit_lp_status')} ({row['seconds']:.1f}s)")
    write_csv(os.path.join(out, "dim1.csv"), rows)
    write_csv(os.path.join(out, "dim1_v3.csv"), v3rows)
    np.savez_compressed(os.path.join(out, "dim1_scans.npz"), **{f"xs_{k}": v[0] for k, v in scans.items()},
                        **{f"vals_{k}": v[1] for k, v in scans.items()})
    crow = []
    for k, (xs, vals) in scans.items():
        if k in rep:
            crow += [dict(name=k, xi=float(x), v=float(v)) for x, v in zip(xs, vals)]
    write_csv(os.path.join(out, "dim1_scan_curves.csv"), crow)
    mx = max(abs(r["diff_W1"]) for r in rows)
    log(f"1-D search: {len(rows)} stepsizes, mesh {h:g}; max |best - W1| = {mx:.3e}; max (best - W1) = {max(r['diff_W1'] for r in rows):+.3e}; "
        f"min (best - W1) = {min(r['diff_W1'] for r in rows):+.3e}; maxima at scan endpoint: {sum(r['max_at_scan_endpoint'] for r in rows)}")
    log(f"witness levels on optimal 1-D data: { {k: sum(r.get('wit_level') == k for r in rows) for k in set(r.get('wit_level') for r in rows)} }")
    log(f"V3 (explicit instance re-run): {sum(r['passed'] for r in v3rows)}/{len(v3rows)} passed; max |gap err| "
        f"{max(r['abs_gap_err'] for r in v3rows):.2e}; max |x1 err| {max(r['abs_x1_err'] for r in v3rows):.2e}")

    # mesh-convergence table
    mrows = []
    by_name = {p["name"]: p for p in alphas}
    mesh_names = [n for n in ("0.5", "1.0", "1.3", "1.500", "1.5", "alpha_1", "1.600", "1.6", "1+1/sqrt2", "1.9") if n in by_name]
    meshes = [4e-3, 2e-3] if args.smoke else [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4]
    for name in mesh_names:
        al = float(by_name[name]["exact"])
        for hh in meshes:
            ts = time.time()
            r = dim1.scan(al, h=hh, lim=1.5, extra=())          # no extra points: pure mesh effect
            mrows.append(dict(alpha=repr(al), name=name, mesh=hh, n_grid=len(r["xs"]), grid_max=r["grid_max"], grid_arg=r["grid_arg"],
                              refined_max=r["best"], refined_arg=r["best_xi"], W1=W1(al), grid_max_minus_W1=r["grid_max"] - W1(al),
                              refined_minus_W1=r["best"] - W1(al), n_candidate_peaks=r["n_candidates"], seconds=time.time() - ts))
    write_csv(os.path.join(out, "dim1_mesh.csv"), mrows)
    log(f"mesh table: {len(mrows)} scans; max |grid_max - W1| = {max(abs(r['grid_max_minus_W1']) for r in mrows):.3e}; "
        f"max |refined - W1| = {max(abs(r['refined_minus_W1']) for r in mrows):.3e}")

    # multi-start SLSQP cross-check (local method: can only under-estimate), 3 seeds x 300 starts
    path = os.path.join(ROOT, "verify", "thmA_dim1.py")
    nst = 20 if args.smoke else 300
    tasks = [(seed, i, float(p["exact"]), nst, path) for seed in SEEDS for i, p in enumerate(alphas)]
    ts = time.time()
    with Pool(args.procs) as pool:
        res = pool.map(_slsqp_task, tasks, chunksize=1)
    names = [p["name"] for p in alphas]
    for seed in SEEDS:
        srows = [dict(seed=seed, alpha=repr(al), name=names[i], slsqp_best=v, W1=W1(al), diff_W1=v - W1(al), n_starts=nst, seconds=dt)
                 for (sd, i, al, v, dt) in res if sd == seed]
        write_csv(os.path.join(out, f"dim1_slsqp_seed{seed}.csv"), srows)
        log(f"SLSQP seed {seed}: max (best - W1) = {max(r['diff_W1'] for r in srows):+.3e}; min (best - W1) = {min(r['diff_W1'] for r in srows):+.3e}; "
            f"#alphas with best < W1 - 5e-7: {sum(r['diff_W1'] < -5e-7 for r in srows)}/{len(srows)}")
    log(f"SLSQP wall time {time.time() - ts:.1f} s with {args.procs} processes")
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
