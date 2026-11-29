"""Table 1 from experiments/results/E2_silver/silver.csv -> table1.csv, table1.tex.

    experiments/.venv/Scripts/python experiments/src/E2_silver/make_table.py

Rule for the printed SDP values (fixed before the full run): among the three solves (default CLARABEL, tight
CLARABEL, SCS) take the one with the smallest uncertainty
    u = |d - p| + dual residuals (PSD, equality, sign) + primal residuals (PSD, inequality, normalisation),
and print p and d with floor(-log10(u / value)) significant digits (at most 9, at least 1).
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E2_silver"))
# PLAN v3 14.6: no theorem name in tables / figures; the paper text decides it ("Sec. 4" is a placeholder number)
STATUS = {1: "known (Condat--Richt\\'arik)", 2: "proved in Sec.~4"}
STATUS_TXT = {1: "known (Condat-Richtarik)", 2: "proved in Sec. 4"}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def unc(r, pre, gd=False):
    g = "gd_" if gd else ""
    p, d = fnum(r[f"{g}{pre}_p"]), fnum(r[f"{g}{pre}_d"])
    if not (math.isfinite(p) and math.isfinite(d)):
        return math.inf, p, d
    res = (max(0.0, -fnum(r[f"{g}{pre}_lam_min_S"])) + fnum(r[f"{g}{pre}_eq_res"]) + max(0.0, -fnum(r[f"{g}{pre}_min_mult"]))
           + fnum(r[f"{g}{pre}_max_viol"]) + max(0.0, -fnum(r[f"{g}{pre}_lam_min_G"])) + fnum(r[f"{g}{pre}_norm_res"]))
    u = abs(d - p) + res
    return (u if math.isfinite(u) else math.inf), p, d


def best(r, gd=False):
    """PLAN v3 14.1: printed values come from the ARBITRATED stage (first admissible of S1 -> S2 -> S3).
    If no stage is admissible, fall back to the first-round rule (smallest uncertainty) and flag it."""
    stage = r.get("gd_v3_stage" if gd else "v3_stage", "")
    if stage:
        pre = {"default": "def"}.get(stage, stage)
        u, p, d = unc(r, pre, gd)
        return u, p, d, pre, True
    cands = [(unc(r, pre, gd), pre) for pre in ("def", "tight", "scs")]
    (u, p, d), pre = min(cands, key=lambda t: t[0][0])
    return u, p, d, pre, False


def sig(x, n):
    if not math.isfinite(x):
        return "n/a"
    dec = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))     # fixed-point with exactly n significant digits
    return f"{x:.{dec}f}"


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return "$" + m + r"\!\cdot\!10^{" + str(int(e)) + "}$"


def digits(u, val):
    if not math.isfinite(u) or u <= 0:
        return 9
    return int(max(1, min(9, math.floor(-math.log10(u / abs(val))))))


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "silver.csv"), encoding="utf-8")))
    conf = {}
    cpath = os.path.join(RES, "confirm.csv")
    if os.path.exists(cpath):
        conf = {int(r["k"]): r for r in csv.DictReader(open(cpath, encoding="utf-8"))}
    out, tex, used, notes = [], [], [], []
    for r in rows:
        k = int(r["k"])
        c, ub, cg = float(r["conjectured"]), float(r["proved_upper_bound_BA"]), float(r["gd_closed_form"])
        u, p, d, pre, arb_ok = best(r)
        nd = digits(u, c)
        ug, pg, dg, preg, arb_ok_g = best(r, gd=True)
        ndg = digits(ug, cg)
        name = {"def": "CLARABEL default", "tight": "CLARABEL tight", "scs": "SCS"}
        o = dict(k=k, n=int(r["n_steps"]), sum_alpha=f"{float(r['sum_alpha']):.9g}", proved_upper_bound_BokAltschuler=f"{ub:.9g}",
                 lower_bound_instance=f"{c:.9g}", sdp_primal=sig(p, nd), sdp_dual=sig(d, nd), sdp_solve_used=name[pre],
                 sdp_sig_digits=nd, sdp_uncertainty=f"{u:.2e}", rel_gap_d_minus_p=f"{(d - p) / d:.1e}",
                 delta_p=f"{(p - c) / c:+.1e}", delta_d=f"{(d - c) / c:+.1e}",
                 dual_res_lam_min_S=f"{fnum(r[pre + '_lam_min_S']):.1e}", dual_res_eq=f"{fnum(r[pre + '_eq_res']):.1e}",
                 primal_res_max_viol=f"{fnum(r[pre + '_max_viol']):.1e}", primal_res_lam_min_G=f"{fnum(r[pre + '_lam_min_G']):.1e}",
                 label_v3=r.get("label_v3", ""), arbitrated_stage=r.get("v3_stage", "") or "none (fallback: smallest uncertainty)",
                 gd_arbitrated_stage=r.get("gd_v3_stage", "") or "none (fallback: smallest uncertainty)",
                 confirm_A_pass=conf.get(k, {}).get("A_pass", ""), confirm_A_source=conf.get(k, {}).get("A_source", ""),
                 confirm_A_delta_d=conf.get(k, {}).get("A_delta_d", ""), confirm_B_pass=conf.get(k, {}).get("B_pass", ""),
                 confirm_B_setting=conf.get(k, {}).get("B_setting", ""), confirm_level=conf.get(k, {}).get("level", ""),
                 label_default=r["label"], label_tight=r["label_tight"], label_scs=r.get("label_scs", ""), label_any=r["label_any"],
                 witness=r["wit_level"], witness_obj_rel_to_c=(f"{fnum(r['wit_delta']):+.1e}" if r["wit_delta"] not in ("", "nan") else "n/a"),
                 gd_sdp_primal=sig(pg, ndg), gd_sdp_dual=sig(dg, ndg), gd_solve_used=name[preg], gd_sig_digits=ndg,
                 gd_closed_form=f"{cg:.9g}", gd_delta_d=f"{(dg - cg) / cg:+.1e}",
                 ratio_conjectured_over_proved=f"{c / ub:.5f}",
                 status_exact_value=STATUS_TXT.get(k, "numerical evidence only"))
        out.append(o)
        maxres = max(abs(fnum(r[pre + "_lam_min_S"])), fnum(r[pre + "_eq_res"]), fnum(r[pre + "_max_viol"]), abs(fnum(r[pre + "_lam_min_G"])))
        used.append(f"k={k}: {name[pre]}{'' if arb_ok else ' [no admissible stage; fallback]'} (prox-GD), "
                    f"{name[preg]}{'' if arb_ok_g else ' [no admissible stage; fallback]'} (GD)")
        # PLAN v3 14.4: conclusion level of the second confirmation (only stated for k >= 3, wording fixed in the plan)
        mark = ""
        if k >= 3 and conf.get(k):
            lv = conf[k].get("level", "")
            if lv.startswith("B"):
                mark, txt = "b", ("all conditions of the numerical test are met by two solvers independently "
                                  "(SCS; CLARABEL after a diagonal rescaling)")
            elif lv.startswith("A"):
                mark, txt = "a", ("the full primal--dual test is met by one solver only (" + name[pre] + "); independently of it, "
                                  "the value lies between the exact lower-bound instance and a CLARABEL dual point, "
                                  "within $10^{-6}$ (relative)")
            else:
                mark, txt = "c", "single-solver result (" + name[pre] + ")"
            if (mark, txt) not in notes:
                notes.append((mark, txt))
        o["table_note_mark"] = mark
        sup = ("$^{" + mark + "}$") if mark else ""
        tex.append(f"{k} & {o['n']} & {float(r['sum_alpha']):.4f} & {sig(ub, 7)} & {sig(c, 8)} & {o['sdp_primal']} / {o['sdp_dual']} & "
                   f"{sci(abs((d - p) / d))} / {sci(maxres)} & {o['gd_sdp_primal']} / {o['gd_sdp_dual']} & {sig(cg, 8)} & "
                   f"{STATUS.get(k, 'numerical evidence only')}{sup} \\\\")
    with open(os.path.join(RES, "table1.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    body = "\n".join(tex)
    latex = r"""% Table 1 -- generated by experiments/src/E2_silver/make_table.py from experiments/results/E2_silver/silver.csv
% requires \usepackage{booktabs}
\begin{table}[t]
\centering
\caption{Silver stepsizes: proved bound, conjectured exact value and SDP value ($L=R=1$, $n=2^k-1$ steps,
$\rho=1+\sqrt2$). SDP values are floating-point (numerical) and are printed only to the digits supported by the
primal--dual interval and the feasibility residuals. The unconstrained-GD column concerns a different function
class ($h=0$) and is a structural comparison, not a competing method; its closed form $1/(4\rho^k-2)$ is as reported
by Bok--Altschuler (attributed to Wang et al., 2024; original not checked by us). For $k\ge 3$ the value
$1/(4\rho^k-4)$ is supported by numerical evidence only.}
\label{tab:silver}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}rrrcccccccl@{}}
\toprule
$k$ & $n$ & $\sum_t\alpha_t$ & \shortstack{proved upper\\bound (B--A)} & \shortstack{lower-bound\\instance $\frac{1}{4\rho^k-4}$} &
\shortstack{SDP value\\(primal / dual)} & \shortstack{rel.\ gap /\\max residual} & \shortstack{unconstr.\ GD:\\SDP (primal / dual)} &
$\frac{1}{4\rho^k-2}$ & \shortstack{status of the\\exact value} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    latex = latex.replace("{@{}rrrcccccccl@{}}", "{@{}rrrccccccl@{}}")
    if notes:
        note_tex = chr(10).join(r"\par\smallskip{\footnotesize $^{" + m + "}$ " + t[0].upper() + t[1:] + ".}" for m, t in sorted(notes))
        latex = latex.replace(r"\end{tabular}" + chr(10), r"\end{tabular}" + chr(10) + note_tex + chr(10))
    latex = latex.replace("experiments/results/E2_silver/silver.csv",
                          "experiments/results/" + (os.environ.get("PEP_RESULTS_VERSION", "") + "/" if os.environ.get("PEP_RESULTS_VERSION") else "")
                          + "E2_silver/silver.csv")
    latex = latex.replace("% requires", "% printed SDP values: arbitrated stage (PLAN v3 Sec. 14.1: first admissible of CLARABEL default -> "
                          "CLARABEL tight -> SCS) -- " + "; ".join(used) + chr(10) + "% requires")
    with open(os.path.join(RES, "table1.tex"), "w", encoding="utf-8") as fh:
        fh.write(latex)
    for o in out:
        print(o)
    print(latex)


if __name__ == "__main__":
    main()
