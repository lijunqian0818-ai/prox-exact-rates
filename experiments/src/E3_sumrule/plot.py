"""Figure 2: where the sum rule F(x_n) - F_* <= R^2 / (4 sum a_t) is numerically attained.

(a) two steps (a0, a1);  (b) three steps (a, b, a).  Data: results/E3_sumrule/*_nodes.csv,
*_cells.csv, aba_support_grid.csv.  The region is drawn from the leaf cells of the adaptive
grid (holds / fails only if all four corners agree; everything else is 'undetermined').
Colour-blind-safe palette (Okabe-Ito) with redundant line styles / hatching / markers.
Legend wording (2026-11-29, labels only, data unchanged): the classes `holds` / `fails` of the
result files are printed as "numerically consistent with the sum rule" / "violated (exact
witness)".  "Numerically consistent" is floating-point evidence, not a proof; "violated" means
that every corner node of the cell carries a witness that passed the exact rational check.
Labels (2026-11-29): the figure is drawn from the FINAL labels, in which an exactly verified witness makes a
node "violated" whatever its excess (final_cells_<family>.csv, written by final_labels.py).  With the final
labels no grid node is undetermined, so the dark band consists of mixed cells only.  `--raw` draws the labels
of the classifier instead (<family>_cells.csv; witness threshold 1e-5) and writes fig2_sumrule_rawlabels.*.
The version of the figure drawn from the raw labels before this change is kept as fig2_sumrule_v4.*.

Usage: python experiments/src/E3_sumrule/plot.py [--raw]
"""
import csv
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
from run_e3 import ROOT, FAMILIES  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
FIG = os.path.join(ROOT, "experiments", "figures")
C_HOLD, C_FAIL, C_UND = "#BFE3F5", "#FFFFFF", "#4D4D4D"
C_CR, C_QUAD, C_SUP = "#0072B2", "#D55E00", "#009E73"
RAW = "--raw" in sys.argv


def rd(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def raster(family):
    cfg = FAMILIES[family]
    nx, ny = 8 * cfg["nx"], 8 * cfg["ny"]
    img = np.zeros((ny, nx), dtype=np.uint8)
    code = {"fails": 0, "holds": 1, "unresolved": 2}
    for c in rd(("%s_cells.csv" if RAW else "final_cells_%s.csv") % family):
        if c["leaf"] == "1":
            i0, j0, s = int(c["i0"]), int(c["j0"]), int(c["size"])
            img[j0:j0 + s, i0:i0 + s] = code[c["cls"]]
    lo = cfg["base"] / cfg["den"]
    ext = [lo, lo + nx / cfg["den"], lo, lo + ny / cfg["den"]]
    return img, ext


def cr_field(family, X, Y):
    if family == "two":
        return np.maximum(Y + 0.5, X + X / (2 * (X + Y))) - 2.0
    return np.maximum.reduce([X + 0.5, Y + Y / (2 * (X + Y)), X + X / (2 * (2 * X + Y))]) - 2.0


def quad_field(family, xs, ys):
    Z = np.empty((len(ys), len(xs)))
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            Z[a, b] = core.quad_lhs([x, y] if family == "two" else [x, y, x])
    return Z


def panel(ax, family):
    img, ext = raster(family)
    ax.imshow(img, origin="lower", extent=ext, cmap=ListedColormap([C_FAIL, C_HOLD, C_UND]),
              vmin=0, vmax=2, interpolation="nearest", aspect="auto", rasterized=True, zorder=0)
    xs = np.linspace(ext[0], ext[1], 361)
    ys = np.linspace(ext[2], ext[3], 361)
    X, Y = np.meshgrid(xs, ys)
    CR = cr_field(family, X, Y)
    ax.contourf(X, Y, CR, levels=[-10, 0], colors="none", hatches=["////"], zorder=1)
    for coll in ax.collections[-1:]:
        coll.set_edgecolor(C_CR)
        coll.set_linewidth(0.0)
    ax.contour(X, Y, CR, levels=[0], colors=[C_CR], linewidths=1.6, linestyles="solid", zorder=3)
    Q = quad_field(family, xs[::2], ys[::2])
    ax.contour(xs[::2], ys[::2], Q, levels=[1.0], colors=[C_QUAD], linewidths=1.6,
               linestyles="dashed", zorder=3)
    if family == "aba":
        sg = rd("aba_support_grid.csv")
        ii = sorted({int(r["i"]) for r in sg})
        jj = sorted({int(r["j"]) for r in sg})
        Z = np.zeros((len(jj), len(ii)))
        pi = {v: k for k, v in enumerate(ii)}
        pj = {v: k for k, v in enumerate(jj)}
        for r in sg:
            Z[pj[int(r["j"])], pi[int(r["i"])]] = float(r["sup_attains"])
        cfg = FAMILIES["aba"]
        sx = [(cfg["base"] + i) / cfg["den"] for i in ii]
        sy = [(cfg["base"] + j) / cfg["den"] for j in jj]
        ax.contour(sx, sy, Z, levels=[0.5], colors=[C_SUP], linewidths=1.5, linestyles="dashdot",
                   zorder=4)
        ax.plot([np.sqrt(2)], [2.0], marker="*", ms=13, mfc="#F0E442", mec="k", mew=0.9,
                ls="none", zorder=6)
        ax.set_xlabel(r"outer stepsizes $a\,L$")
        ax.set_ylabel(r"middle stepsize $b\,L$")
        ax.set_title(r"(b) three steps $(a,\,b,\,a)$", fontsize=10)
    else:
        ax.plot([1.5], [1.5], marker="D", ms=6.5, mfc="#F0E442", mec="k", mew=0.9, ls="none",
                zorder=6)
        ax.set_xlabel(r"first stepsize $\alpha_0 L$")
        ax.set_ylabel(r"second stepsize $\alpha_1 L$")
        ax.set_title(r"(a) two steps $(\alpha_0,\,\alpha_1)$", fontsize=10)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.tick_params(labelsize=8)


def main():
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "hatch.linewidth": 0.5, "hatch.color": C_CR})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.5))
    panel(axes[0], "two")
    panel(axes[1], "aba")
    handles = [
        Patch(fc=C_HOLD, ec="0.4", lw=0.6, label="numerically consistent with the sum rule"),
        Patch(fc=C_FAIL, ec="0.4", lw=0.6, label="violated (exact witness)"),
        Patch(fc=C_UND, ec="0.4", lw=0.6, label=("undetermined / mixed cells (thin band)" if RAW else
                                                 "mixed cells: corner labels differ (thin band)")),
        Patch(fc="none", ec=C_CR, lw=1.6, hatch="////",
              label="admissible (Condat–Richtárik)"),
        Line2D([], [], color=C_QUAD, lw=1.6, ls="dashed",
               label="quadratic necessary condition (boundary)"),
        Line2D([], [], color=C_SUP, lw=1.5, ls="dashdot",
               label="certificate support of the silver three-step proof still attains the value (b)"),
        Line2D([], [], marker="D", ms=6.5, mfc="#F0E442", mec="k", ls="none",
               label=r"$(3/2,\,3/2)$ (a)"),
        Line2D([], [], marker="*", ms=12, mfc="#F0E442", mec="k", ls="none",
               label=r"silver schedule $(\sqrt{2},\,2,\,\sqrt{2})$, exact value proved (b)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.9, frameon=False,
               bbox_to_anchor=(0.5, -0.005), handlelength=2.6, columnspacing=1.5)
    fig.suptitle(r"Sum rule $F(x_n)-F_*\leq R^2/(4\sum_t\alpha_t)$: numerical map "
                 r"with exact counterexamples", fontsize=9.5, y=0.985)
    fig.tight_layout(rect=(0, 0.2, 1, 0.965))
    os.makedirs(FIG, exist_ok=True)
    for ext_ in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig2_sumrule%s.%s" % ("_rawlabels" if RAW else "", ext_)), dpi=300)
    print("wrote", os.path.join(FIG, "fig2_sumrule%s.pdf" % ("_rawlabels" if RAW else "")),
          "(raw labels)" if RAW else "(final labels)")


if __name__ == "__main__":
    main()
