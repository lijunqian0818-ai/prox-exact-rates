"""E3 audit: cross-check with a different algorithm (SCS, first-order).

The SDP is modelled here a SECOND time, expression by expression in cvxpy (it does not use
pep.build), and solved with SCS (eps_abs = eps_rel = 1e-9, max_iters = 2e5).  The SCS result
never enters the classification; we report |SCS value - CLARABEL primal value| and SCS's own
feasibility residuals ("re-solve consistency", not "solver accuracy").

Audit set (per family, from <family>_nodes.csv):
  (i)   every apparent violation (delta_d or delta_p above 1e-7, or label != holds);
  (ii)  every near-boundary node: corner of a cell of level >= 1 of the adaptive tree, or
        |delta| > 1e-7;
  (iii) all special / order-check points;
  (iv)  5% of the remaining nodes at random (seeds 0, 1, 2; at least 20 per seed).
CLARABEL with tight settings was already run on EVERY point by run_e3.py.  SCS is run on the
audit set up to --cap points per family and per category (seeded subsample if larger; the cap
is a deviation from the protocol fixed before the run and is reported in the paper).

Usage: python experiments/src/E3_sumrule/audit_scs.py [--cap 1500] [--smoke]
"""
import csv
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
warnings.filterwarnings("ignore")
_MODELS = {}


def model(n):
    """Parametrised cvxpy model of the primal PEP for n steps (independent of pep.build)."""
    import cvxpy as cp
    if n in _MODELS:
        return _MODELS[n]
    dim = 2 * n + 3
    e = np.eye(dim)
    alpha = [cp.Parameter(nonneg=True) for _ in range(n)]
    G = cp.Variable((dim, dim), PSD=True)
    fv = cp.Variable(n + 1)
    hv = cp.Variable(n)
    g = {i: e[1 + i] for i in range(n + 1)}
    g["*"] = e[n + 2]
    s = {i: e[n + 2 + i] for i in range(1, n + 1)}
    s["*"] = -g["*"]
    w = [g[t] + s[t + 1] for t in range(n)]          # x_{t+1} = x_t - alpha_t w_t

    def q(u, v):                                      # <u, v> in the Gram metric
        return cp.sum(cp.multiply(np.outer(u, v), G))

    def ip_x(u, i):                                   # <u, x_i>,  x_* = 0, x_0 = d
        if i == "*":
            return 0.0
        return q(u, e[0]) - sum(alpha[t] * q(u, w[t]) for t in range(i))

    f = {i: fv[i] for i in range(n + 1)}
    f["*"] = 0.0
    h = {i: hv[i - 1] for i in range(1, n + 1)}
    h["*"] = 0.0
    cons = []
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i != j:
                dg = g[i] - g[j]
                cons.append(f[i] - f[j] - (ip_x(g[j], i) - ip_x(g[j], j)) - 0.5 * q(dg, dg) >= 0)
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i != j:
                cons.append(h[i] - h[j] - (ip_x(s[j], i) - ip_x(s[j], j)) >= 0)
    cons.append(q(e[0], e[0]) <= 1)
    prob = cp.Problem(cp.Maximize(fv[n] + hv[n - 1]), cons)
    _MODELS[n] = (prob, alpha, G, cons)
    return _MODELS[n]


def scs_task(task):
    key, steps = task
    prob, alpha, G, cons = model(len(steps))
    for a, v in zip(alpha, steps):
        a.value = float(v)
    t0 = time.time()
    out = dict(scs_status="", scs_value="", scs_lmin_G="", scs_maxviol="", scs_time="",
               scs_iters="")
    try:
        # warm_start=False: cvxpy's default (True) re-used the previous solve of the cached parametrised problem in
        # each worker, which made the audit depend on the order of the tasks (found in the re-run of
        # 2026-11-28; see the paper's appendix "Experimental details").  Code-defect fix; no rule or threshold changed.
        prob.solve(solver="SCS", eps_abs=1e-9, eps_rel=1e-9, max_iters=200000, warm_start=False)
        out["scs_status"] = prob.status
        out["scs_value"] = float(prob.value)
        out["scs_lmin_G"] = float(np.linalg.eigvalsh(G.value)[0])
        out["scs_maxviol"] = float(max(c.violation() for c in cons))
        out["scs_iters"] = prob.solver_stats.num_iters
    except Exception as exc:  # noqa: BLE001
        out["scs_status"] = "Exception:%s" % type(exc).__name__
    out["scs_time"] = time.time() - t0
    return key, out


def audit_sets(outdir, family):
    with open(os.path.join(outdir, "%s_nodes.csv" % family), encoding="utf-8") as fh:
        nodes = list(csv.DictReader(fh))
    with open(os.path.join(outdir, "%s_cells.csv" % family), encoding="utf-8") as fh:
        cells = list(csv.DictReader(fh))
    near = set()
    for c in cells:
        if int(c["level"]) >= 1:
            i0, j0, s = int(c["i0"]), int(c["j0"]), int(c["size"])
            near.update([(i0, j0), (i0 + s, j0), (i0, j0 + s), (i0 + s, j0 + s)])
    cat = {"violation": [], "near_boundary": [], "random5": []}
    rest = []
    for r in nodes:
        dd = max(float(r["tight_delta_d"] or "nan"), float(r["tight_delta_p"] or "nan"))
        k = (int(r["i"]), int(r["j"]))
        if r["label"] != "holds" or dd > 1e-7:
            cat["violation"].append(r)
        elif k in near or abs(dd) > 1e-7:
            cat["near_boundary"].append(r)
        else:
            rest.append(r)
    picked = set()
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        m = max(20, int(round(0.05 * len(rest))))
        for idx in rng.choice(len(rest), size=min(m, len(rest)), replace=False):
            picked.add(int(idx))
    cat["random5"] = [rest[i] for i in sorted(picked)]
    return cat


def main():
    smoke = "--smoke" in sys.argv
    cap = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 1500
    outdir = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
    if smoke:
        outdir = os.path.join(outdir, "smoke")
        cap = 10
    logp = os.path.join(outdir, "log.txt")

    def log(msg):
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    import cvxpy
    import scs
    log("=== SCS audit start; cvxpy %s scs %s; cap per category %d ===" %
        (cvxpy.__version__, scs.__version__, cap))
    rows, tasks = [], []
    for family in ("two", "aba"):
        cat = audit_sets(outdir, family)
        for name, lst in cat.items():
            n_all = len(lst)
            if n_all > cap:
                rng = np.random.default_rng(12345)
                lst = [lst[i] for i in sorted(rng.choice(n_all, size=cap, replace=False))]
            log("audit %s/%s: %d in audit set, SCS run on %d" % (family, name, n_all, len(lst)))
            for r in lst:
                st = [float(r["a%d" % i]) for i in range(int(r["n"]))]
                key = len(rows)
                rows.append(dict(family=family, category=name, i=r["i"], j=r["j"],
                                 steps=" ".join(r["a%d" % i] for i in range(int(r["n"]))),
                                 label=r["label"], c=r["c"], clarabel_tight_p=r["tight_p"],
                                 clarabel_tight_d=r["tight_d"], clarabel_def_p=r["def_p"],
                                 clarabel_def_d=r["def_d"]))
                tasks.append((key, st))
    for fn in ("special.csv", "order.csv"):
        p = os.path.join(outdir, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    st = [float(r["a%d" % i]) for i in range(int(r["n"]))]
                    key = len(rows)
                    rows.append(dict(family=r["family"], category=fn[:-4], i="", j="",
                                     steps=" ".join(repr(a) for a in st), label=r["label"],
                                     c=r["c"], clarabel_tight_p=r["tight_p"],
                                     clarabel_tight_d=r["tight_d"], clarabel_def_p=r["def_p"],
                                     clarabel_def_d=r["def_d"]))
                    tasks.append((key, st))
    t0 = time.time()
    with mp.Pool(8) as pool:
        for key, out in pool.imap_unordered(scs_task, tasks, chunksize=4):
            rows[key].update(out)
    for r in rows:
        if r.get("scs_value") not in ("", None):
            r["scs_minus_clarabel_p"] = float(r["scs_value"]) - float(r["clarabel_tight_p"])
            r["scs_rel_diff"] = r["scs_minus_clarabel_p"] / float(r["c"])
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(outdir, "audit_scs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    log("=== SCS audit end: %d solves in %.1fs ===" % (len(rows), time.time() - t0))


if __name__ == "__main__":
    main()
