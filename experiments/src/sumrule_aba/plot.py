"""Plot the region of the (a, b, a) family where the sum rule holds numerically.

Reads experiments/results/sumrule_aba/grid.csv, writes experiments/figures/sumrule_aba.{png,pdf}.
Usage (from the repository root):  python experiments/src/sumrule_aba/plot.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
rows = list(csv.DictReader(open(os.path.join(ROOT, "experiments", "results", "sumrule_aba", "grid.csv"))))
rows = [r for r in rows if r["solver_status"] != "failed"]
a = np.array([float(r["a"]) for r in rows])
b = np.array([float(r["b"]) for r in rows])
holds = np.array([int(r["sumrule_holds"]) for r in rows]).astype(bool)
supp = np.array([int(r["thmB_support_attains_sumrule"]) for r in rows]).astype(bool)
quad = np.array([float(r["quad_necessary_lhs"]) for r in rows])

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.scatter(a[~holds], b[~holds], s=14, c="#d0d0d0", marker="s", label="sum rule fails (PEP value larger)")
ax.scatter(a[holds & ~supp], b[holds & ~supp], s=14, c="#f0a030", marker="s",
           label="sum rule holds; Thm-B support insufficient")
ax.scatter(a[holds & supp], b[holds & supp], s=14, c="#2a7fbf", marker="s",
           label="sum rule holds; Thm-B support suffices")
viol = quad > 1 + 1e-9
ax.scatter(a[viol], b[viol], s=5, c="k", marker="x", linewidths=0.6,
           label="quadratic necessary condition violated")
ax.plot([np.sqrt(2)], [2.0], marker="*", ms=15, c="red", mec="k", ls="none", label=r"silver $(\sqrt{2},2,\sqrt{2})$")
ax.set_xlabel("a")
ax.set_ylabel("b")
ax.set_title(r"Schedule $(a,b,a)$: is the worst case equal to $R^2/(4(2a+b))$?  (numerical, tol $10^{-6}$)",
             fontsize=9)
ax.legend(fontsize=7, loc="lower left", framealpha=0.95)
fig.tight_layout()
out = os.path.join(ROOT, "experiments", "figures")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "sumrule_aba.png"), dpi=200)
fig.savefig(os.path.join(out, "sumrule_aba.pdf"))
print("wrote", os.path.join(out, "sumrule_aba.png"))
