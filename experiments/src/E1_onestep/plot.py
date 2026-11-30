"""E1: summary numbers (e1_summary.json, dimgap.csv) and Figure 1 from the result files.

    python experiments/src/E1_onestep/plot.py
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E0_core"))
from formulas import W, W1, ALPHA1, B1, B2  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E1_onestep")
FIG = os.path.join(ROOT, "experiments", "figures")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cnt(rows, key):
    o = {}
    for r in rows:
        o[r[key]] = o.get(r[key], 0) + 1
    return o


def main():
    sdp, d1, mesh, v3 = load("sdp.csv"), load("dim1.csv"), load("dim1_mesh.csv"), load("dim1_v3.csv")
    for r in sdp:
        r["a"] = float(r["alpha"])
    for r in d1:
        r["a"] = float(r["alpha"])
    S = {}
    S["sdp_points"] = len(sdp)
    for k in ("label_v3", "v3_stage", "wit_method", "label", "label_tight", "label_scs", "label_any", "label_old_rule_dual_only", "wit_level", "def_p_status",
              "def_d_status", "tight_p_status", "tight_d_status", "scs_p_status", "scs_d_status"):
        S["count_" + k] = cnt(sdp, k)
    for pre in ("def", "tight", "scs"):
        dd = np.array([float(r[pre + "_delta_d"]) for r in sdp])
        dp = np.array([float(r[pre + "_delta_p"]) for r in sdp])
        S[f"{pre}_delta_d_min_max"] = [dd.min(), dd.max()]
        S[f"{pre}_delta_p_min_max"] = [dp.min(), dp.max()]
        S[f"{pre}_max_rel_pd_gap"] = float(max(abs(float(r[pre + "_gap_rel"])) for r in sdp))
        S[f"{pre}_worst_lam_min_S"] = float(min(float(r[pre + "_lam_min_S"]) for r in sdp))
        S[f"{pre}_worst_min_mult"] = float(min(float(r[pre + "_min_mult"]) for r in sdp))
        S[f"{pre}_worst_eq_res"] = float(max(float(r[pre + "_eq_res"]) for r in sdp))
        S[f"{pre}_worst_lam_min_G"] = float(min(float(r[pre + "_lam_min_G"]) for r in sdp))
        S[f"{pre}_worst_primal_viol"] = float(max(float(r[pre + "_max_viol"]) for r in sdp))
    # arbitrated stage (the first admissible of S1 -> S2 -> S3)
    S["v3_not_holds_points"] = [dict(alpha=r["alpha"], label_v3=r["label_v3"], reason=r["v3_reason"]) for r in sdp if r["label_v3"] != "holds"]
    arb = [r for r in sdp if r["v3_stage"]]
    S["v3_delta_d_min_max"] = [min(float(r["v3_delta_d"]) for r in arb), max(float(r["v3_delta_d"]) for r in arb)]
    S["v3_delta_p_min_max"] = [min(float(r["v3_delta_p"]) for r in arb), max(float(r["v3_delta_p"]) for r in arb)]
    S["v3_max_rel_pd_gap"] = max(abs(float(r["v3_gap_rel"])) for r in arb)
    S["v3_stage_by_regime"] = {
        "alpha<3/2": cnt([r for r in sdp if r["a"] < B1 - 1e-9], "v3_stage"),
        "3/2<=alpha<=1+1/sqrt2": cnt([r for r in sdp if B1 - 1e-9 <= r["a"] <= B2 + 1e-9], "v3_stage"),
        "alpha>1+1/sqrt2": cnt([r for r in sdp if r["a"] > B2 + 1e-9], "v3_stage")}
    S["v3_stage_special_points"] = {r["special"]: r["v3_stage"] for r in sdp if r["special"]}
    S["max_abs_scs_minus_clarabel_dual"] = float(max(abs(float(r["scs_minus_clarabel_d"])) for r in sdp))
    S["max_witness_delta"] = float(np.nanmax([float(r["wit_delta"]) if r["wit_delta"] not in ("", "nan") else np.nan for r in sdp]))
    S["numrank_G_by_regime"] = {
        "alpha<3/2": cnt([r for r in sdp if r["a"] < B1 - 1e-9], "G_numrank_1e-6"),
        "3/2<alpha<1+1/sqrt2": cnt([r for r in sdp if B1 + 1e-9 < r["a"] < B2 - 1e-9], "G_numrank_1e-6"),
        "alpha>1+1/sqrt2": cnt([r for r in sdp if r["a"] > B2 + 1e-9], "G_numrank_1e-6")}
    # one-dimensional search
    diff = np.array([float(r["diff_W1"]) for r in d1])
    S["dim1_points"] = len(d1)
    S["dim1_diff_W1_min_max"] = [diff.min(), diff.max()]
    S["dim1_all_within_5e-7"] = bool(np.all(np.abs(diff) <= 5e-7))
    S["dim1_wit_levels"] = cnt(d1, "wit_level")
    S["dim1_max_at_endpoint"] = sum(r["max_at_scan_endpoint"] == "True" for r in d1)
    S["dim1_candidate_peaks"] = cnt(d1, "n_candidate_peaks")
    S["dim1_inner_rejected_total"] = sum(int(r["inner_rejected"]) for r in d1)
    S["dim1_inner_max_viol_seen"] = max(float(r["inner_max_viol_seen"]) for r in d1)
    st = {}
    for r in d1:
        for k, v in json.loads(r["inner_status_counts"]).items():
            st[k] = st.get(k, 0) + v
    S["dim1_inner_status_counts"] = st
    S["dim1_v3_passed"] = [sum(r["passed"] == "True" for r in v3), len(v3)]
    S["dim1_v3_max_gap_err"] = max(float(r["abs_gap_err"]) for r in v3)
    for seed in (20261128, 1, 2):
        sl = load(f"dim1_slsqp_seed{seed}.csv")
        dv = np.array([float(r["diff_W1"]) for r in sl])
        S[f"slsqp_seed{seed}_diff_min_max"] = [dv.min(), dv.max()]
        S[f"slsqp_seed{seed}_exceeds_W1_plus_5e-7"] = int((dv > 5e-7).sum())
        S[f"slsqp_seed{seed}_below_W1_minus_5e-7"] = int((dv < -5e-7).sum())
    sl_all = np.array([[float(r["slsqp_best"]) for r in load(f"dim1_slsqp_seed{s}.csv")] for s in (20261128, 1, 2)])
    S["slsqp_std_over_seeds_max"] = float(sl_all.std(axis=0, ddof=1).max())
    # dimension gap on [3/2, 1+1/sqrt2]
    by = {round(r["a"], 12): r for r in sdp}
    grows = []
    for r in d1:
        if B1 - 1e-12 <= r["a"] <= B2 + 1e-12 and round(r["a"], 12) in by:
            s = by[round(r["a"], 12)]
            row = dict(alpha=r["alpha"], d_default=float(s["def_d"]), d_tight=float(s["tight_d"]),
                       d_arbitrated=(float(s["v3_d"]) if s["v3_stage"] else float("nan")), v3_stage=s["v3_stage"], dim1_value=float(r["best"]),
                       W=W(r["a"]), W1=W1(r["a"]))
            row["gap_numeric"] = row["d_default"] - row["dim1_value"]
            row["gap_numeric_tight"] = row["d_tight"] - row["dim1_value"]
            row["gap_formula"] = row["W"] - row["W1"]
            row["abs_err"] = abs(row["gap_numeric"] - row["gap_formula"])
            row["abs_err_tight"] = abs(row["gap_numeric_tight"] - row["gap_formula"])
            row["gap_numeric_arbitrated"] = row["d_arbitrated"] - row["dim1_value"]
            row["abs_err_arbitrated"] = abs(row["gap_numeric_arbitrated"] - row["gap_formula"])
            row["formula_gap_ge_1e-5"] = bool(row["gap_formula"] >= 1e-5)
            grows.append(row)
    with open(os.path.join(RES, "dimgap.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grows[0]))
        w.writeheader()
        w.writerows(grows)
    S["dimgap_points"] = len(grows)
    S["dimgap_max_abs_err"] = max(r["abs_err"] for r in grows)
    S["dimgap_max_abs_err_tight"] = max(r["abs_err_tight"] for r in grows)
    S["dimgap_max_abs_err_arbitrated"] = float(np.nanmax([r["abs_err_arbitrated"] for r in grows]))
    S["dimgap_arbitrated_positive_where_formula_gap_ge_1e-5"] = [
        sum(r["gap_numeric_arbitrated"] > 0 for r in grows if r["formula_gap_ge_1e-5"]), sum(r["formula_gap_ge_1e-5"] for r in grows)]
    S["dimgap_min_arbitrated_on_those"] = min(r["gap_numeric_arbitrated"] for r in grows if r["formula_gap_ge_1e-5"])
    big = [r for r in grows if r["formula_gap_ge_1e-5"]]
    S["dimgap_points_with_formula_gap_ge_1e-5"] = len(big)
    S["dimgap_numeric_positive_on_those"] = sum(r["gap_numeric"] > 0 for r in big)
    S["dimgap_min_numeric_on_those"] = min(r["gap_numeric"] for r in big)
    S["dimgap_max_formula"] = max(r["gap_formula"] for r in grows)
    S["dimgap_argmax_alpha"] = max(grows, key=lambda r: r["gap_formula"])["alpha"]
    S["mesh_table_max_abs_grid_minus_W1_by_mesh"] = {m: max(abs(float(r["grid_max_minus_W1"])) for r in mesh if r["mesh"] == m)
                                                     for m in sorted({r["mesh"] for r in mesh}, key=float)}
    S["mesh_table_max_abs_refined_minus_W1_by_mesh"] = {m: max(abs(float(r["refined_minus_W1"])) for r in mesh if r["mesh"] == m)
                                                        for m in sorted({r["mesh"] for r in mesh}, key=float)}
    with open(os.path.join(RES, "e1_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=1, default=float)
    for k, v in S.items():
        print(k, ":", v)

    # ------------------------------------------------------------------ Figure 1
    BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#555555"
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.6, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.4, 3.55))
    fig.subplots_adjust(left=0.15, right=0.975, top=0.98, bottom=0.335)

    def curves(a, lw=1.5, vtop=None):
        segs = [(np.linspace(0.04, B1, 400), BLUE, r"$1/(4\alpha)$"), (np.linspace(B1, B2, 200), VERM, r"$1/(8\alpha(2-\alpha))$"),
                (np.linspace(B2, 1.995, 200), GREEN, r"$(\alpha-1)^2/2$")]
        hs = []
        for xs, col, lab in segs:
            hs.append(a.plot(xs, [W(x) for x in xs], color=col, lw=lw, label=lab, zorder=3)[0])
        xs = np.linspace(0.04, 1.995, 1200)
        hs.append(a.plot(xs, [W1(x) for x in xs], color="k", lw=0.8, ls=(0, (3, 2)), zorder=4)[0])
        for b in (B1, B2):
            if vtop is None:
                a.axvline(b, color=GREY, lw=0.5, ls=":", zorder=1)
            else:   # main panel: stop below the inset
                a.plot([b, b], [0.1, vtop], color=GREY, lw=0.5, ls=":", zorder=1)
        return hs

    hs = curves(ax, vtop=0.5)
    coarse = [r for r in sdp if abs(r["a"] * 20 - round(r["a"] * 20)) < 1e-9 or r["special"]]
    def dval(r):
        return float(r["v3_d"]) if r["v3_stage"] else float(r["def_d"])

    cg_ = [r for r in coarse if r["v3_stage"]]
    h_sdp = ax.plot([r["a"] for r in cg_], [dval(r) for r in cg_], ls="none", marker="o", ms=3.4, mfc="none", mec="k",
                    mew=0.6, zorder=5)[0]
    cb_ = [r for r in coarse if not r["v3_stage"]]
    h_bad = None
    if cb_:
        h_bad = ax.plot([r["a"] for r in cb_], [dval(r) for r in cb_], ls="none", marker="o", ms=3.4, mfc="0.6", mec="0.4",
                        mew=0.6, zorder=5)[0]
    c1 = [r for r in d1 if abs(r["a"] * 20 - round(r["a"] * 20)) < 1e-9 or r["name"] in ("1.98",)]
    h_1d = ax.plot([r["a"] for r in c1], [float(r["best"]) for r in c1], ls="none", marker="x", ms=3.6, mec="#CC79A7", mew=0.9, zorder=6)[0]
    ax.set_yscale("log")
    ax.set_xlim(0, 2)
    ax.set_ylim(0.1, 6.5)
    ax.set_xlabel(r"stepsize $\alpha L$")
    ax.set_ylabel(r"worst-case $(F(x_1)-F_\star)/(L R^2)$")
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(B1 - 0.02, 0.108, r"$\frac{3}{2}$", ha="right", va="bottom", fontsize=7.5, color=GREY)
    ax.text(B2 + 0.02, 0.108, r"$1{+}\frac{1}{\sqrt{2}}$", ha="left", va="bottom", fontsize=7.5, color=GREY)
    # inset: middle regime, linear axis
    ins = ax.inset_axes([0.37, 0.47, 0.60, 0.50])
    ins.set_zorder(10)
    ins.patch.set_facecolor("white")
    ins.patch.set_alpha(1.0)
    curves(ins, lw=1.3)
    mid = [r for r in sdp if 1.45 - 1e-9 <= r["a"] <= 1.75 + 1e-9 and (abs(r["a"] * 100 - round(r["a"] * 100)) < 1e-9 or r["special"])]
    ins.plot([r["a"] for r in mid if r["v3_stage"]], [dval(r) for r in mid if r["v3_stage"]], ls="none", marker="o", ms=3.0, mfc="none", mec="k", mew=0.55, zorder=5)
    if any(not r["v3_stage"] for r in mid):
        ins.plot([r["a"] for r in mid if not r["v3_stage"]], [dval(r) for r in mid if not r["v3_stage"]], ls="none", marker="o", ms=3.0,
                 mfc="0.6", mec="0.4", mew=0.55, zorder=5)
    m1 = [r for r in d1 if 1.45 - 1e-9 <= r["a"] <= 1.75 + 1e-9 and (abs(r["a"] * 100 - round(r["a"] * 100)) < 1e-9 or r["name"] in ("alpha_1", "1+1/sqrt2"))]
    ins.plot([r["a"] for r in m1], [float(r["best"]) for r in m1], ls="none", marker="x", ms=3.2, mec="#CC79A7", mew=0.8, zorder=6)
    ins.set_xlim(1.45, 1.75)
    ins.set_ylim(0.140, 0.29)
    ins.set_xticks([1.5, 1.6, 1.7])
    ins.set_yticks([0.16, 0.20, 0.24, 0.28])
    ins.tick_params(labelsize=6.5, length=2)
    ins.axhline(1 / 6, color=GREY, lw=0.4, ls="-", zorder=0)
    ins.annotate(r"$\frac{1}{6}$ at $\alpha=\frac{3}{2}$", xy=(1.5, 1 / 6), xytext=(1.458, 0.222), fontsize=6.5,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY), color="k")
    ins.annotate(r"$0.15972$ at $\alpha_1\approx1.5652$", xy=(ALPHA1, 1 / (4 * ALPHA1)), xytext=(1.578, 0.1475), fontsize=6.5,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY), color="k", va="center")
    handles = [hs[0], hs[1], hs[2], hs[3], h_sdp, h_1d]
    labels = [r"$W(\alpha)=1/(4\alpha)$", r"$W(\alpha)=1/(8\alpha(2-\alpha))$", r"$W(\alpha)=(\alpha-1)^2/2$",
              "known lower bound [Condat–Richtárik]\n= one-dimensional exact value",
              "SDP value, any dimension (numerical)", "largest value found by 1-D search"]
    if h_bad is not None:
        handles.append(h_bad)
        labels.append("SDP value, no solve passed the residual test")
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=0.9,
               handlelength=1.9, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.45)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig1_onestep.pdf"))
    fig.savefig(os.path.join(FIG, "fig1_onestep.png"), dpi=300)
    plt.close(fig)

    # appendix figure: v(alpha; xi) against xi (number and width of the peaks)
    cur = load("dim1_scan_curves.csv")
    names = ["1.0", "1.500", "alpha_1", "1.600", "1+1/sqrt2", "1.9"]
    fig, axs = plt.subplots(2, 3, figsize=(6.8, 3.4), sharex=True)
    for a, nm in zip(axs.ravel(), names):
        pts = [(float(r["xi"]), float(r["v"])) for r in cur if r["name"] == nm and r["v"] not in ("-inf", "nan")]
        xs, vs = zip(*pts)
        al = float(next(r["alpha"] for r in d1 if r["name"] == nm))
        a.plot(xs, vs, color=BLUE, lw=0.9)
        a.axhline(W1(al), color="k", lw=0.6, ls=(0, (3, 2)))
        a.set_title(rf"$\alpha={al:.4f}$", fontsize=8, pad=2)
        a.set_ylim(-0.02, 1.15 * W1(al))
        a.set_xlim(-1.05, 1.05)
    for a in axs[1]:
        a.set_xlabel(r"$\xi = x_1$  ($x_0=1$, $x_\star=0$)")
    for a in axs[:, 0]:
        a.set_ylabel(r"$v(\alpha;\xi)$")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "figS1_dim1_scan.pdf"))
    fig.savefig(os.path.join(FIG, "figS1_dim1_scan.png"), dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
