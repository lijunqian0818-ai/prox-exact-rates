"""E3 follow-ups that need the transition located more finely than the grid:

(1) `bisect`   : for every level-0 column and row of both families, each label change found on
                 the adaptive grid is bisected (to 1e-9 in the swept coordinate) twice:
                 t_holds = last point labelled 'holds', t_fails = first point labelled 'fails'.
                 t_fails - t_holds is the width of the undetermined band at that location.
                 Bisection assumes ONE transition inside the (already h0/8-wide) grid bracket;
                 this is a local assumption, not a global one.  Output: <family>_boundary.csv.
                 Used by the exploratory fit (explore_fit.py) and by the tables of the paper.
(2) `offsets`  : the analogue of check E0.4 for E3: at 6 transition locations per family, evaluate the schedule
                 at geometric offsets +-10^-j (j = 1..8) from the bisected transition, along
                 the swept coordinate (NOT along the true normal -- a deviation from the protocol).
                 Output: breakpoints.csv.
NUMERICAL EVIDENCE ONLY.

Usage: python experiments/src/E3_sumrule/boundary.py [--smoke]
"""
import csv
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
from run_e3 import ROOT, SQ2, steps_of, write_csv  # noqa: E402

BIS_TOL = 1e-9


def _label(family, fixed, val, t):
    st = steps_of(family, val, t) if fixed == "x" else steps_of(family, t, val)
    return core.eval_point(st)


def bisect_task(task):
    """task = (family, fixed, val, t_a, lab_a, t_b, lab_b).  Returns dict."""
    family, fixed, val, ta, la, tb, lb = task
    out = dict(family=family, fixed=fixed, val=repr(val), grid_t_a=repr(ta), grid_lab_a=la,
               grid_t_b=repr(tb), grid_lab_b=lb)
    # orient: 'h' end is the holds side
    if la == "holds" and lb != "holds":
        th, tn = ta, tb
    elif lb == "holds" and la != "holds":
        th, tn = tb, ta
    else:
        out["note"] = "no holds end"
        return out
    # (A) boundary of the 'holds' label
    lo, hi = th, tn
    n_eval = 0
    while abs(hi - lo) > BIS_TOL:
        mid = 0.5 * (lo + hi)
        n_eval += 1
        if _label(family, fixed, val, mid)["label"] == "holds":
            lo = mid
        else:
            hi = mid
    out["t_holds"] = repr(lo)
    # (B) boundary of the 'fails' label, searched between t_holds and the far end
    lo2, hi2 = lo, tn
    r_end = _label(family, fixed, val, tn)
    if r_end["label"] != "fails":
        out["note"] = "far end not fails"
        out["t_fails"] = ""
    else:
        while abs(hi2 - lo2) > BIS_TOL:
            mid = 0.5 * (lo2 + hi2)
            n_eval += 1
            if _label(family, fixed, val, mid)["label"] == "fails":
                hi2 = mid
            else:
                lo2 = mid
        out["t_fails"] = repr(hi2)
        out["band_width"] = abs(hi2 - lo)
    rh = _label(family, fixed, val, lo)
    out.update(n_eval=n_eval, delta_d_at_t_holds=rh["tight_delta_d"],
               cr5_at_t_holds=rh["cr5"], cr5_lhs_at_t_holds=rh["cr5_lhs"],
               quad_lhs_at_t_holds=rh["quad_lhs"])
    if fixed == "x":
        out["x"], out["y"] = repr(val), repr(lo)
    else:
        out["x"], out["y"] = repr(lo), repr(val)
    return out


def offsets_task(task):
    family, fixed, val, t_holds, t_fails, side, j = task
    sgn = 1.0 if t_fails > t_holds else -1.0     # direction from holds to fails
    t = (t_fails + sgn * 10.0 ** (-j)) if side == "fails_side" else (t_holds - sgn * 10.0 ** (-j))
    r = _label(family, fixed, val, t)
    r.update(family=family, kind="offset", tag="%s=%.6f" % (fixed, val), i="", j="",
             x=repr(val if fixed == "x" else t), y=repr(t if fixed == "x" else val),
             side=side, offset_exp=-j, t=repr(t), t_holds=repr(t_holds), t_fails=repr(t_fails))
    return r


def brackets(outdir, family, smoke):
    """Label changes along level-0 columns and rows of the adaptive grid."""
    with open(os.path.join(outdir, "%s_nodes.csv" % family), encoding="utf-8") as fh:
        nodes = list(csv.DictReader(fh))
    stride = 8  # fine units per level-0 cell
    out = []
    for fixed, key, other in (("x", "i", "j"), ("y", "j", "i")):
        lines = {}
        for r in nodes:
            k = int(r[key])
            if k % stride == 0:
                lines.setdefault(k, []).append(r)
        for k in sorted(lines):
            lst = sorted(lines[k], key=lambda r: int(r[other]))
            val = float(lst[0]["x" if fixed == "x" else "y"])
            for ra, rb in zip(lst[:-1], lst[1:]):
                if ra["label"] != rb["label"]:
                    ca = "y" if fixed == "x" else "x"
                    out.append((family, fixed, val, float(ra[ca]), ra["label"],
                                float(rb[ca]), rb["label"]))
    if smoke:
        out = out[::25]
    return out


def main():
    smoke = "--smoke" in sys.argv
    outdir = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
    logp = os.path.join(outdir, "log.txt")

    def log(msg):
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log("=== boundary.py start (smoke=%s) ===" % smoke)
    t0 = time.time()
    with mp.Pool(8) as pool:
        bnd = {}
        for family in ("two", "aba"):
            tasks = brackets(outdir, family, smoke)
            rows = pool.map(bisect_task, tasks, chunksize=2)
            bnd[family] = rows
            name = "%s_boundary%s.csv" % (family, "_smoke" if smoke else "")
            write_csv(os.path.join(outdir, name), rows, meta=["family", "fixed", "val", "x", "y"])
            bw = [r["band_width"] for r in rows if r.get("band_width") not in (None, "")]
            log("bisect %s: %d grid brackets; band width (t_fails - t_holds): n=%d max=%.3e "
                "median=%.3e; notes: %d" % (family, len(rows), len(bw), max(bw) if bw else -1,
                                            sorted(bw)[len(bw) // 2] if bw else -1,
                                            sum(1 for r in rows if r.get("note"))))
        # ---- geometric offsets at 6 locations per family (fixed in advance)
        want = {"two": [("x", 0.25), ("x", 0.75), ("x", 1.25), ("x", 1.5), ("y", 0.5),
                        ("y", 1.0)],
                "aba": [("x", 0.5), ("x", 1.0), ("x", 1.4), ("x", 1.5), ("y", 1.0), ("y", 2.0)]}
        tasks = []
        for family in ("two", "aba"):
            for fixed, val in want[family]:
                cands = [r for r in bnd[family] if r["fixed"] == fixed
                         and abs(float(r["val"]) - val) < 1e-9 and r.get("t_fails")]
                if not cands:
                    log("offsets: no bisected transition on %s %s=%g" % (family, fixed, val))
                    continue
                r = cands[-1]  # the transition with the largest swept coordinate
                for side in ("holds_side", "fails_side"):
                    for j in range(1, 9):
                        tasks.append((family, fixed, val, float(r["t_holds"]),
                                      float(r["t_fails"]), side, j))
        rows = pool.map(offsets_task, tasks, chunksize=2)
        write_csv(os.path.join(outdir, "breakpoints%s.csv" % ("_smoke" if smoke else "")), rows)
    log("=== boundary.py end: %.1fs ===" % (time.time() - t0))


if __name__ == "__main__":
    main()
