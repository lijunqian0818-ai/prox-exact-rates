"""Numerical scan of the three-step family (a, b, a) for proximal gradient descent (L = 1, R = 1).

This is an early exploratory scan, made before experiment E3.  Its figure is not used in the paper;
E3 re-evaluates its grid (stage `firstround` of E3_sumrule/run_e3.py reads grid.csv).
It uses the dual-SDP helper module `verify/thmB_search.py`; its output grid.csv is included.

For each grid point the performance-estimation SDP (dual form)
is solved and compared with the "sum rule" value 1/(4(2a+b)).  A second solve restricts the
multipliers to the 15-element support of the three-step silver certificate, to see where a certificate
of the same shape can exist.  NUMERICAL EVIDENCE ONLY -- nothing here is a proof.

Usage (from the repository root):
    python experiments/src/sumrule_aba/scan.py            # full grid (a few minutes, CPU)
    python experiments/src/sumrule_aba/scan.py --smoke    # 3 x 3 grid
"""
import csv
import os
import sys
import warnings

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "verify"))
from thmB_search import dual  # noqa: E402

warnings.filterwarnings("ignore")
TOL = 1e-6  # relative tolerance for "equal to the sum-rule value"
SUPPORT = {("f", 0, 1), ("f", 1, 2), ("f", 1, 3), ("f", 2, 3),
           ("f", "*", 0), ("f", "*", 1), ("f", "*", 2), ("f", "*", 3),
           ("h", 1, 2), ("h", 2, 1), ("h", 1, 3), ("h", 2, 3),
           ("h", "*", 1), ("h", "*", 2), ("h", "*", 3)}


def quad_necessary(a, b):
    """Necessary condition from f = (lam/2) x^2, h = 0: max over lam in [0,1] of
    p(lam) = 2*S*lam*(1 - a*lam)^4*(1 - b*lam)^2 must be <= 1  (S = 2a + b).

    The maximum is evaluated on the complete candidate set (no sampling): the endpoints
    0 and 1 and all stationary points in [0,1].  Since
        p'(lam) = 2*S*(1 - a*lam)^3*(1 - b*lam)*[1 - (5a+3b)*lam + 7ab*lam^2],
    the stationary points are 1/a, 1/b (where p = 0) and the two roots of the quadratic,
    which are real because (5a+3b)^2 - 28ab = 25a^2 + 2ab + 9b^2 > 0.  Closed-form roots in
    double precision (rounding error ~1e-15, no discretisation error)."""
    S = 2 * a + b
    disc = (5 * a + 3 * b) ** 2 - 28 * a * b
    sq = np.sqrt(disc)
    # numerically stable form of the two roots of 7ab*lam^2 - (5a+3b)*lam + 1 = 0
    r_small = 2.0 / ((5 * a + 3 * b) + sq)
    r_large = ((5 * a + 3 * b) + sq) / (14 * a * b)
    cand = [0.0, 1.0] + [c for c in (1 / a, 1 / b, r_small, r_large) if 0.0 <= c <= 1.0]
    return float(max(2 * S * lam * (1 - a * lam) ** 4 * (1 - b * lam) ** 2 for lam in cand))


def main():
    smoke = "--smoke" in sys.argv
    A = np.linspace(1.0, 1.6, 3 if smoke else 25)
    B = np.linspace(1.5, 2.4, 3 if smoke else 37)
    pts = [(a, b) for a in A for b in B] + ([] if smoke else [(np.sqrt(2), 2.0)])
    outdir = os.path.join(ROOT, "experiments", "results", "sumrule_aba")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "grid_smoke.csv" if smoke else "grid.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "pep_value", "sumrule_value", "rel_diff", "sumrule_holds",
                    "pep_value_thmB_support", "thmB_support_attains_sumrule",
                    "quad_necessary_lhs", "solver_status", "solver_status_thmB_support"])
        for a, b in pts:
            steps = [a, b, a]
            sr = 1 / (4 * (2 * a + b))
            r = dual(steps)
            if r is None:
                w.writerow([a, b, "", sr, "", "", "", "", quad_necessary(a, b), "failed", "not_run"])
                continue
            rel = (r["tau"] - sr) / sr
            rs = dual(steps, support=SUPPORT)
            vs = rs["tau"] if rs is not None else float("nan")
            # status of the support-restricted solve ("failed" = solver error, infeasible or unbounded)
            st_s = rs["status"] if rs is not None else "failed"
            w.writerow([f"{a:.6f}", f"{b:.6f}", f"{r['tau']:.10f}", f"{sr:.10f}", f"{rel:.3e}",
                        int(abs(rel) < TOL), f"{vs:.10f}", int(abs((vs - sr) / sr) < TOL),
                        f"{quad_necessary(a, b):.6f}", r["status"], st_s])
            fh.flush()
    print("wrote", path)


if __name__ == "__main__":
    main()
