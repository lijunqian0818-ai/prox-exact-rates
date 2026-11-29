"""E3: tables computed from the raw CSVs -> results/E3_sumrule/summary.json and summary.txt.

Area statistics follow PLAN.md section 6: leaf cells of the adaptive tree, area-weighted on the
fixed comparison domain; a cell counts as holds / fails only if all 4 corners agree, otherwise
'unresolved'.  The same cell rule is used for Condat-Richtarik condition (5) and for the
quadratic necessary condition.  Nothing here is a proof.

Usage: python experiments/src/E3_sumrule/analyze.py
"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_e3 import ROOT, FAMILIES, LMAX  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
C = collections.Counter


def rd(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fl(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def label_stats(rows):
    d = dict(n=len(rows), label=dict(C(r["label"] for r in rows)),
             subclass=dict(C("%s/%s" % (r["label"], r["subclass"]) for r in rows)),
             label_old_rule=dict(C(r["label_old"] for r in rows)),
             label_rawdual_only=dict(C(r["label_rawdual"] for r in rows)),
             label_default_set=dict(C(r["label_def"] for r in rows)),
             label_tight_set=dict(C(r["label_tight"] for r in rows)),
             status_default_primal=dict(C(r["def_p_status"] for r in rows)),
             status_default_dual=dict(C(r["def_d_status"] for r in rows)),
             status_tight_primal=dict(C(r["tight_p_status"] for r in rows)),
             status_tight_dual=dict(C(r["tight_d_status"] for r in rows)),
             dual_source_tight=dict(C(r["tight_d_src"] for r in rows)))
    # PLAN v3 14.1: arbitration bookkeeping ('label' is the version-3 label; 'label_union' the first-round rule)
    d["v3_subclass"] = dict(C("%s/%s" % (r["label"], r["subclass"]) for r in rows))
    d["v3_arb_stage"] = dict(C(r.get("arb_stage", "") or "none" for r in rows))
    d["v3_arb_stage_by_label"] = dict(C("%s@%s" % (r["label"], r.get("arb_stage", "") or "none") for r in rows))
    d["v3_scs_stage_run"] = sum(r.get("scs_run", "") == "1" for r in rows)
    d["v3_adm_def"] = dict(C(r.get("adm_def", "") for r in rows))
    d["v3_adm_tight"] = dict(C(r.get("adm_tight", "") for r in rows))
    d["first_round_rule_label_union"] = dict(C(r.get("label_union", "") for r in rows))
    d["first_round_rule_subclass_union"] = dict(C("%s/%s" % (r.get("label_union", ""), r.get("sub_union", ""))
                                                  for r in rows))
    d["union_to_v3_changes"] = dict(C("%s/%s -> %s/%s" % (r.get("label_union", ""), r.get("sub_union", ""),
                                                           r["label"], r["subclass"])
                                      for r in rows if r.get("label_union", "") != r["label"]))
    fails = [r for r in rows if r["label"] == "fails"]
    holds = [r for r in rows if r["label"] == "holds"]
    d["fails_witness_from"] = dict(C(r["wit_from"] for r in fails))
    d["fails_with_V2"] = sum(r["wit_v2"] == "True" for r in fails)
    d["fails_witness_rank"] = dict(C(r["wit_rank"] for r in fails))
    if fails:
        d["fails_min_witness_delta"] = min(fl(r["wit_delta"]) for r in fails)
        d["fails_min_delta_d"] = min(fl(r["tight_delta_d"]) for r in fails)
    if holds:
        dd = np.array([fl(r["arb_delta_d"]) for r in holds])
        gp = np.array([abs(fl(r["arb_gap_rel"])) for r in holds])
        d["holds_delta_d_min_max"] = [float(dd.min()), float(dd.max())]
        d["holds_max_abs_gap_rel"] = float(np.nanmax(gp))
        pf = {"default": "def", "tight": "tight", "scs": "scs"}
        d["holds_max_dual_residual"] = float(max(max(-fl(r[pf[r["arb_stage"]] + "_min_m"]),
                                                     -fl(r[pf[r["arb_stage"]] + "_lmin_S"]),
                                                     fl(r[pf[r["arb_stage"]] + "_lineq"])) for r in holds))
    d["holds_outside_CR5"] = sum(r["cr5"] == "0" for r in holds)
    d["sanity_CR5_but_fails"] = sum(r["cr5"] == "1" for r in fails)
    d["sanity_CR5_but_not_holds"] = sum(r["cr5"] == "1" and r["label"] != "holds" for r in rows)
    d["sanity_quad_violated_but_holds"] = sum(r["quad_ok"] == "0" for r in holds)
    d["fails_with_quad_ok"] = sum(r["quad_ok"] == "1" for r in fails)
    d["undetermined_points"] = [dict(steps=[r.get("a%d" % i) for i in range(int(r["n"]))],
                                     subclass=r["subclass"], arb_stage=r.get("arb_stage", ""),
                                     arb_delta_d=r.get("arb_delta_d", ""), def_delta_d=r["def_delta_d"],
                                     label_union=r.get("label_union", ""), delta_d=r["tight_delta_d"],
                                     delta_p=r["tight_delta_p"], wit_delta=r["wit_delta"])
                                for r in rows if r["label"] == "undetermined"]
    return d


def area_stats(family, lcap=LMAX, shrink=0.0):
    cfg = FAMILIES[family]
    nodes = {(int(r["i"]), int(r["j"])): r for r in rd("%s_nodes.csv" % family)}
    cells = rd("%s_cells.csv" % family)
    sub = {(int(c["level"]), int(c["ci"]), int(c["cj"])) for c in cells if c["leaf"] == "0"}
    X0, X1 = 0, 8 * cfg["nx"]
    Y0, Y1 = 0, 8 * cfg["ny"]
    bx0, bx1 = X0 + shrink * (X1 - X0), X1 - shrink * (X1 - X0)
    by0, by1 = Y0 + shrink * (Y1 - Y0), Y1 - shrink * (Y1 - Y0)
    acc = collections.defaultdict(float)
    nleaf = C()
    for c in cells:
        L = int(c["level"])
        key = (L, int(c["ci"]), int(c["cj"]))
        is_leaf = (L == lcap) or (L < lcap and key not in sub)
        if L > lcap or not is_leaf:
            continue
        i0, j0, s = int(c["i0"]), int(c["j0"]), int(c["size"])
        w = max(0.0, min(i0 + s, bx1) - max(i0, bx0)) * max(0.0, min(j0 + s, by1) - max(j0, by0))
        if w <= 0:
            continue
        cor = [nodes[(i0, j0)], nodes[(i0 + s, j0)], nodes[(i0, j0 + s)], nodes[(i0 + s, j0 + s)]]
        labs = {r["label"] for r in cor}
        cls = "holds" if labs == {"holds"} else ("fails" if labs == {"fails"} else "unresolved")
        crs = {r["cr5"] for r in cor}
        cr = "in" if crs == {"1"} else ("out" if crs == {"0"} else "mixed")
        qs = {r["quad_ok"] for r in cor}
        q = "ok" if qs == {"1"} else ("viol" if qs == {"0"} else "mixed")
        acc[cls] += w
        acc["cr_" + cr] += w
        acc["quad_" + q] += w
        acc["%s&cr_%s" % (cls, cr)] += w
        acc["%s&quad_%s" % (cls, q)] += w
        nleaf[cls] += 1
    tot = (bx1 - bx0) * (by1 - by0)
    unit = (1.0 / cfg["den"]) ** 2
    a = {k: v / tot for k, v in acc.items()}
    g = lambda k: a.get(k, 0.0)  # noqa: E731
    out = dict(domain_area=tot * unit, leaves=dict(nleaf),
               A_holds=g("holds"), A_fails=g("fails"), A_unresolved=g("unresolved"),
               A_CR5_in=g("cr_in"), A_CR5_mixed=g("cr_mixed"),
               A_quad_ok=g("quad_ok"), A_quad_mixed=g("quad_mixed"),
               A_holds_and_CR5_in=g("holds&cr_in"), A_holds_and_CR5_out=g("holds&cr_out"),
               A_holds_and_CR5_mixed=g("holds&cr_mixed"),
               A_fails_and_quad_ok=g("fails&quad_ok"),
               A_CR5_in_not_holds=g("fails&cr_in") + g("unresolved&cr_in"))
    if g("holds") > 0:
        out["CR5_share_of_holds_point"] = g("cr_in") / g("holds")
        out["CR5_share_of_holds_range"] = [g("cr_in") / (g("holds") + g("unresolved")),
                                           (g("cr_in") + g("cr_mixed")) / g("holds")]
        out["holds_area_range_fraction_of_domain"] = [g("holds"), g("holds") + g("unresolved")]
        out["quad_ok_area_over_holds"] = g("quad_ok") / g("holds")
    return out


def slice_runs(rows):
    out = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    for tag, lst in by.items():
        lst.sort(key=lambda r: fl(r["t"]))
        runs = []
        for r in lst:
            if runs and runs[-1][0] == r["label"]:
                runs[-1][2] = fl(r["t"])
                runs[-1][3] += 1
            else:
                runs.append([r["label"], fl(r["t"]), fl(r["t"]), 1])
        trans = []
        for ra, rb in zip(runs[:-1], runs[1:]):
            trans.append("%s->%s in [%.7f, %.7f]" % (ra[0], rb[0], ra[2], rb[1]))
        out[tag] = dict(sweep=lst[0]["sweep"], n_points=len(lst), n_label_changes=len(runs) - 1,
                        runs=[dict(label=a, t_from=b, t_to=c, n=n) for a, b, c, n in runs],
                        transitions=trans)
    return out


def main():
    S = {}
    for fam in ("two", "aba"):
        nodes = rd("%s_nodes.csv" % fam)
        S["%s_nodes" % fam] = label_stats(nodes)
        S["%s_nodes" % fam]["by_kind"] = dict(C(r["kind"].split("_pass")[0] for r in nodes))
        S["%s_level0" % fam] = label_stats([r for r in nodes if r["kind"] == "level0"])
        S["%s_area" % fam] = area_stats(fam)
        S["%s_area_sensitivity" % fam] = {
            "level_h0/%d" % (1 << L): area_stats(fam, lcap=L) for L in range(LMAX + 1)}
        S["%s_area_sensitivity" % fam]["subdomain_shrunk_20pct"] = area_stats(fam, shrink=0.1)
        pr = rd("%s_probes.csv" % fam)
        S["%s_cells_leaf_classes" % fam] = dict(C(c["cls"] for c in rd("%s_cells.csv" % fam) if c["leaf"] == "1"))
        S["%s_probes" % fam] = dict(
            n=len(pr), label=dict(C(r["label"] for r in pr)),
            by_seed={t: dict(C(r["label"] for r in pr if r["tag"] == t))
                     for t in sorted({r["tag"] for r in pr})},
            leaf_class=dict(C(r["leaf_class"] for r in pr)),
            mismatches=sum(r["mismatch"] == "1" for r in pr),
            in_unresolved_leaf=sum(r["leaf_class"] == "unresolved" for r in pr),
            stats=label_stats(pr))
        sl = rd("%s_slices.csv" % fam)
        S["%s_slices" % fam] = dict(stats=label_stats(sl), runs=slice_runs(sl))
        bd = [r for r in rd("%s_boundary.csv" % fam) if r.get("band_width")]
        bw = np.array([fl(r["band_width"]) for r in bd])
        S["%s_band" % fam] = dict(n_transitions_bisected=len(bd), band_width_max=float(bw.max()),
                                  band_width_median=float(np.median(bw)),
                                  band_width_min=float(bw.min()),
                                  n_band_gt_1em4=int((bw > 1e-4).sum()),
                                  widest=[dict(fixed=r["fixed"], val=r["val"], t_holds=r["t_holds"],
                                               t_fails=r["t_fails"], width=r["band_width"])
                                          for r in sorted(bd, key=lambda r: -fl(r["band_width"]))[:5]])
        # finest-level unresolved cells
        cells = rd("%s_cells.csv" % fam)
        fin = [c for c in cells if c["leaf"] == "1" and c["cls"] == "unresolved"]
        S["%s_unresolved_cells" % fam] = dict(n=len(fin), by_level=dict(C(c["level"] for c in fin)),
                                             cell_width=FAMILIES[fam]["h0"] / 8)
    # reversal symmetry on the level-0 two-step grid
    n0 = {(int(r["i"]), int(r["j"])): r["label"] for r in rd("two_nodes.csv")
          if r["kind"] == "level0"}
    pairs = [(k, (k[1], k[0])) for k in n0 if k[0] < k[1] and (k[1], k[0]) in n0]
    diff = [(a, b) for a, b in pairs if n0[a] != n0[b]]
    S["two_reversal_level0"] = dict(pairs=len(pairs), different_label=len(diff),
                                    both_holds=sum(n0[a] == n0[b] == "holds" for a, b in pairs),
                                    both_fails=sum(n0[a] == n0[b] == "fails" for a, b in pairs),
                                    holds_only_when_larger_step_last=sum(
                                        n0[a] == "holds" and n0[b] != "holds" for a, b in diff),
                                    holds_only_when_larger_step_first=sum(
                                        n0[b] == "holds" and n0[a] != "holds" for a, b in diff))
    # asymmetric three-step
    asym = rd("asym.csv")
    S["asym"] = dict(box=label_stats([r for r in asym if r["kind"] == "box"]),
                     random=label_stats([r for r in asym if r["kind"] == "rand"]),
                     random_by_seed={t: dict(C(r["label"] for r in asym if r["tag"] == t))
                                     for t in ("seed0", "seed1", "seed2")},
                     support_attains_among_holds=dict(
                         C(r["sup_attains"] for r in asym if r["label"] == "holds")))
    order = rd("order.csv")
    S["order"] = [dict(group=r["kind"], variant=r["tag"],
                       steps=[fl(r["a%d" % i]) for i in range(int(r["n"]))], label=r["label"],
                       delta_d=fl(r["tight_delta_d"]), delta_p=fl(r["tight_delta_p"]),
                       cr5=r["cr5"], quad_lhs=fl(r["quad_lhs"]), wit_delta=fl(r["wit_delta"]),
                       v2=r["wit_v2"]) for r in order]
    S["order_hard_check_min_delta_d"] = min(fl(r["tight_delta_d"]) for r in order)
    fr = rd("firstround_resolved.csv")
    S["firstround"] = dict(stats=label_stats(fr),
                           label_changed=sum(r["label_changed"] == "1" for r in fr),
                           support_attains_first_vs_now=dict(
                               C("%s->%s" % (r["first_support_attains"], r["sup_attains"])
                                 for r in fr)),
                           first_status=dict(C(r["first_status"] for r in fr)),
                           inaccurate_first_now_label=dict(
                               C(r["label"] for r in fr
                                 if r["first_status"] == "optimal_inaccurate")))
    sg = rd("aba_support_grid.csv")
    S["support_grid"] = dict(n=len(sg), attains=sum(r["sup_attains"] == "1" for r in sg),
                             res_not_ok=sum(r["sup_res_ok"] == "0" for r in sg),
                             status=dict(C(r["sup_status"] for r in sg)))
    an = rd("aba_nodes.csv")
    S["support_on_nodes"] = dict(C("%s/support_%s" % (r["label"], r["sup_attains"]) for r in an))
    S["special"] = [dict(tag=r["tag"], label=r["label"], delta_d=fl(r["tight_delta_d"]),
                         delta_p=fl(r["tight_delta_p"]), cr5=r["cr5"], cr5_lhs=fl(r["cr5_lhs"]),
                         quad_lhs=fl(r["quad_lhs"]), sup_attains=r.get("sup_attains", ""),
                         d_src=r["tight_d_src"], gap_rel=fl(r["tight_gap_rel"]))
                    for r in rd("special.csv")]
    au = rd("audit_scs.csv")
    if au:
        A = {}
        for cat in sorted({(r["family"], r["category"]) for r in au}):
            lst = [r for r in au if (r["family"], r["category"]) == cat]
            rdv = np.array([abs(fl(r.get("scs_rel_diff"))) for r in lst])
            viol = np.array([max(fl(r["scs_maxviol"]), -fl(r["scs_lmin_G"])) for r in lst])
            A["%s/%s" % cat] = dict(
                n=len(lst), status=dict(C(r["scs_status"] for r in lst)),
                rel_diff_median=float(np.nanmedian(rdv)), rel_diff_p99=float(np.nanquantile(rdv, .99)),
                rel_diff_max=float(np.nanmax(rdv)), n_rel_diff_gt_1em6=int((rdv > 1e-6).sum()),
                n_rel_diff_gt_1em5=int((rdv > 1e-5).sum()),
                scs_residual_max=float(np.nanmax(viol)),
                n_scs_residual_gt_1em8=int((viol > 1e-8).sum()),
                time_total=float(sum(fl(r["scs_time"]) for r in lst)))
        hold_out = [r for r in au if r["label"] == "holds" and r["category"] != "order"]
        S["audit_scs"] = A
    wsd = rd("witness_study.csv")
    S["witness_study"] = [{k: r.get(k, "") for k in
                           ("family", "group", "k", "steps", "delta_d", "quad_lhs", "wit_from",
                            "wit_rank", "wit_delta", "v2", "v2_delta", "v3", "v3_traj_err",
                            "v3_gap_err", "extreme_rank_1e-6", "extreme_norm_g",
                            "extreme_norm_gstar", "extreme_norm_s")} for r in wsd]
    bp = rd("breakpoints.csv")
    B = collections.defaultdict(dict)
    for r in bp:
        B["%s %s" % (r["family"], r["tag"])]["%s 1e%s" % (r["side"], r["offset_exp"])] = \
            "%s/%s (tight delta_d=%.2e)" % (r["label"], r["subclass"], fl(r["tight_delta_d"]))
    S["breakpoint_offsets"] = B
    S["breakpoint_offsets_n"] = len(bp)
    S["breakpoint_offsets_labels"] = dict(C("%s/%s" % (r["label"], r["subclass"]) for r in bp))
    S["breakpoint_offsets_undetermined"] = [
        dict(family=r["family"], tag=r["tag"], side=r["side"], offset_exp=r["offset_exp"], subclass=r["subclass"],
             arb_stage=r.get("arb_stage", ""), arb_delta_d=r.get("arb_delta_d", ""), tight_delta_d=r["tight_delta_d"])
        for r in bp if r["label"] == "undetermined"]
    # nodes that are holds and violate condition (5): how many were re-solved by the SCS audit, and agreement
    if au:
        key = {(r["family"], r["i"], r["j"]): r for r in au if r["i"] != ""}
        for fam in ("two", "aba"):
            hv = [r for r in rd("%s_nodes.csv" % fam) if r["label"] == "holds" and r["cr5"] == "0"]
            inn = [key[(fam, r["i"], r["j"])] for r in hv if (fam, r["i"], r["j"]) in key]
            S["%s_holds_outside_CR5_scs_audit" % fam] = dict(
                n_nodes=len(hv), in_scs_audit=len(inn),
                scs_within_1e6=sum(abs(fl(a.get("scs_rel_diff"))) <= 1e-6 for a in inn))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=1, default=str)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(S, indent=1, default=str))
    print("wrote summary.json")


if __name__ == "__main__":
    main()
