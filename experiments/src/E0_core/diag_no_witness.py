"""Diagnostic for E0.6 points labelled undetermined:dual_high_no_witness: why does the witness LP fail?
For the recovered vectors, report the smallest 'pair sums' Qf_ij+Qf_ji and Qh_ij+Qh_ji (these do not depend on
the function values; a negative or zero value makes the LP with a positive margin infeasible).
Run: experiments/.venv/Scripts/python experiments/src/E0_core/diag_no_witness.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pep_common import build, solve_primal, TIGHT
from witness import factor_from_gram
from formulas import SR
out = open(os.path.join(HERE, "..", "..", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E0_core", "order_no_witness_diagnostic.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
for st in [[1.0, 2.0], [2.4, 1.3], [1.3, 2.4], [1.9, 0.6, 1.3], [1.9, 1.3, 0.6], [1.0, 1.8]]:
    M = build(st)
    for nm, o in (("default", None), ("tight", TIGHT)):
        pr = solve_primal(M, opts=o)
        P, w = factor_from_gram(pr["G"]); P = P / np.linalg.norm(P[0]) * (1 - 1e-12); G = P @ P.T
        quad = M.Aflat @ G.reshape(-1)
        idx = {lab: k for k, lab in enumerate(M.labels)}
        sums = sorted((quad[k] + quad[idx[(t, j, i)]], (t, i, j)) for (t, i, j), k in idx.items() if str(i) < str(j))
        log(f"steps={st} {nm}: status={pr['status']} p={pr['value']:.10f} SR={SR(st):.10f} rank={P.shape[1]} "
            f"three smallest pair sums: " + "; ".join(f"{v:+.2e} {lab}" for v, lab in sums[:3]))
out.close()
