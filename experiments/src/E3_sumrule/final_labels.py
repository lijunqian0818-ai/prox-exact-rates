"""E3: final labels with exact evidence taking precedence ("exact-evidence-first").

The classifier of the reported run (core.eval_point; column `label` of the raw tables) turns a witness into the
label `fails` only if its floating-point objective is at least c (1 + 1e-5).  The raw tables are NOT modified by
this script.  It writes a second set of labels:

    label_final = fails          if a witness that passes the exact rational check exists at the point
                                 (no threshold on the excess);
                = label (raw)    otherwise.

Evidence used for "a witness that passes the exact check exists":
  * rows whose raw label is already `fails`: the recorded column wit_v2 (the exact check run during the reported
    run; the witness data of these rows were not stored, so the check is not repeated here);
  * rows whose label CHANGES (raw label holds / undetermined, recorded wit_v2 == True): the witness stored by
    override_witnesses.py is re-checked here in exact arithmetic, and the override is applied only if that check
    passes.  A missing or failing stored witness is an error (exit code 1).

The exact check refutes the sum rule at the EXACT stepsizes used in the check: the nominal rationals for grid
nodes, and the binary (dyadic) value of the floating-point stepsize for off-grid points (column wit_v2_step).

Limits: a point keeps `holds` or `undetermined` if the pipeline computed no exactly verified witness there; the
witness search was only run where some solve exceeded c by more than 1e-6 (relative).  `holds` is never a proof.

Output (results/<version>/E3_sumrule/):
  final_labels_two.csv, final_labels_aba.csv   one row per grid node
  final_labels_points.csv                      one row per point of the other E3 tables (probes, slices, ...)
  final_cells_two.csv, final_cells_aba.csv     the cells of the adaptive grid with the class recomputed from
                                               the final node labels (column cls; cls_raw = class in *_cells.csv)
  final_labels_summary.json                    counts and area statistics before / after

Usage (repository root):  PEP_RESULTS_VERSION=v3 python experiments/src/E3_sumrule/final_labels.py
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import override_witnesses as ow  # noqa: E402
from run_e3 import ROOT, FAMILIES, LMAX  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
C = collections.Counter
POINT_TABLES = ["two_probes", "aba_probes", "two_slices", "aba_slices", "asym", "breakpoints", "order",
                "special", "firstround_resolved"]
COLS = ["table", "row", "kind", "tag", "i", "j", "n", "a0", "a1", "a2", "label_raw", "label_final",
        "overridden", "exact_witness", "reverified_here", "wit_from", "wit_v2_step",
        "wit_rel_excess_exact", "override_witness_file"]


def rd(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return None
    csv.field_size_limit(10 ** 9)
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def wr(name, rows, cols):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def relabel(table, rows, errors):
    """Rows of a raw table -> rows of the final-label table."""
    out = []
    for k, r in enumerate(rows):
        n = int(r["n"])
        o = dict(table=table, row=k, family=r["family"], kind=r["kind"], tag=r["tag"], i=r["i"], j=r["j"], n=n,
                 label_raw=r["label"], label_final=r["label"], overridden=0,
                 exact_witness=int(r["wit_v2"] == "True"), reverified_here=0, wit_from=r["wit_from"],
                 wit_v2_step=r["wit_v2_step"], wit_rel_excess_float=r["wit_delta"],
                 wit_rel_excess_exact=r["wit_v2_delta"], override_witness_file="")
        for t in range(n):
            o["a%d" % t] = r["a%d" % t]
        if r["label"] == "fails" and r["wit_v2"] != "True":
            errors.append("%s row %d: raw label fails without a recorded exact witness" % (table, k))
        if r["label"] != "fails" and r["wit_v2"] == "True":
            fn = ow.point_id(table, k, r) + ".json"
            path = os.path.join(ow.WDIR, fn)
            if not os.path.exists(path):
                errors.append("%s row %d: stored witness %s missing; label not changed" % (table, k, fn))
            else:
                ok, best, J = ow.check_file(path)
                same = J["steps_float_repr"] == [r["a%d" % t] for t in range(n)]
                if ok and same:
                    stages = [nm for nm, W in J["witnesses"].items() if W.get("exact_passes")]
                    tagm = {"default": "S1", "tight": "S2"}
                    o.update(label_final="fails", overridden=1, reverified_here=1,
                             wit_from="main(%s)" % "+".join(tagm[s] for s in stages),
                             wit_rel_excess_exact=repr(float(best["rel_excess"])), override_witness_file=fn)
                else:
                    errors.append("%s row %d: stored witness %s fails the exact re-check or belongs to other "
                                  "stepsizes; label not changed" % (table, k, fn))
        out.append(o)
    return out


def cells_final(family, lab):
    """Cells of the adaptive grid with the class recomputed from the node labels `lab`."""
    cells = rd("%s_cells.csv" % family)
    out = []
    for c in cells:
        i0, j0, s = int(c["i0"]), int(c["j0"]), int(c["size"])
        labs = {lab[(i0, j0)], lab[(i0 + s, j0)], lab[(i0, j0 + s)], lab[(i0 + s, j0 + s)]}
        cls = "holds" if labs == {"holds"} else ("fails" if labs == {"fails"} else "unresolved")
        o = dict(c)
        o["cls_raw"] = c["cls"]
        o["cls"] = cls
        out.append(o)
    return out


def area_stats(family, nodes, lab, lcap=LMAX, shrink=0.0):
    """Same computation as analyze.area_stats, with the node labels passed in `lab`."""
    cfg = FAMILIES[family]
    cells = rd("%s_cells.csv" % family)
    sub = {(int(c["level"]), int(c["ci"]), int(c["cj"])) for c in cells if c["leaf"] == "0"}
    X1, Y1 = 8 * cfg["nx"], 8 * cfg["ny"]
    bx0, bx1 = shrink * X1, X1 - shrink * X1
    by0, by1 = shrink * Y1, Y1 - shrink * Y1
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
        ks = [(i0, j0), (i0 + s, j0), (i0, j0 + s), (i0 + s, j0 + s)]
        labs = {lab[k] for k in ks}
        cls = "holds" if labs == {"holds"} else ("fails" if labs == {"fails"} else "unresolved")
        crs = {nodes[k]["cr5"] for k in ks}
        cr = "in" if crs == {"1"} else ("out" if crs == {"0"} else "mixed")
        acc[cls] += w
        acc["cr_" + cr] += w
        acc["%s&cr_%s" % (cls, cr)] += w
        nleaf[cls] += 1
    tot = (bx1 - bx0) * (by1 - by0)
    g = lambda k: acc.get(k, 0.0) / tot  # noqa: E731
    return dict(leaves=dict(nleaf), A_holds=g("holds"), A_fails=g("fails"), A_unresolved=g("unresolved"),
                A_CR5_in=g("cr_in"), A_CR5_mixed=g("cr_mixed"),
                CR5_share_of_holds_point=g("cr_in") / g("holds"),
                CR5_share_of_holds_range=[g("cr_in") / (g("holds") + g("unresolved")),
                                          (g("cr_in") + g("cr_mixed")) / g("holds")])


def fit_agreement(family, nodes, lab):
    """Same computation as explore_fit.py (guess_vs_node_labels), with the node labels passed in `lab`."""
    import numpy as np
    import explore_fit as ef
    keys = sorted(nodes)
    X = np.array([float(nodes[k]["x"]) for k in keys])
    Y = np.array([float(nodes[k]["y"]) for k in keys])
    L = np.array([lab[k] for k in keys])
    guess = np.ones(len(keys), dtype=bool)
    for fn in ef.ARCS[family].values():
        guess &= fn(X, Y) <= 0
    det = L != "undetermined"
    return dict(decided_nodes=int(det.sum()), guess_holds_but_fails=int((guess & det & (L == "fails")).sum()),
                guess_fails_but_holds=int((~guess & det & (L == "holds")).sum()))


def main():
    errors = []
    S = {"rule": "label_final = fails if an exactly verified witness exists (no threshold on the excess), "
                 "otherwise the raw label; raw tables unchanged"}
    print("E3 final labels (exact evidence first); raw tables are not modified\n")
    print("%-22s %7s | %-28s | %-28s | %s" % ("table", "points", "raw holds/fails/undet.",
                                              "final holds/fails/undet.", "overridden"))
    over_all = []
    for fam in ("two", "aba"):
        rows = rd("%s_nodes.csv" % fam)
        if rows is None:
            print("%s_nodes.csv not present (it is not shipped in the repository; regenerate with run_e3.py)"
                  % fam)
            errors.append("%s_nodes.csv missing" % fam)
            continue
        fin = relabel("%s_nodes" % fam, rows, errors)
        wr("final_labels_%s.csv" % fam, fin, COLS)
        nodes = {(int(r["i"]), int(r["j"])): r for r in rows}
        raw = {k: r["label"] for k, r in nodes.items()}
        new = {(int(o["i"]), int(o["j"])): o["label_final"] for o in fin}
        cf = cells_final(fam, new)
        wr("final_cells_%s.csv" % fam, cf, list(cf[0].keys()))
        cr, cn = C(raw.values()), C(new.values())
        ov = [o for o in fin if o["overridden"]]
        over_all += ov
        print("%-22s %7d | %-28s | %-28s | %d" % (
            fam + "_nodes", len(fin), "%d / %d / %d" % (cr["holds"], cr["fails"], cr["undetermined"]),
            "%d / %d / %d" % (cn["holds"], cn["fails"], cn["undetermined"]), len(ov)))
        leaf_changed = [c for c in cf if c["leaf"] == "1" and c["cls"] != c["cls_raw"]]
        fails_fin = [o for o in fin if o["label_final"] == "fails"]
        byid = {(o["i"], o["j"]): o for o in fin}
        # probes: disagreement of a probe's final label with the final class of its enclosing leaf
        mism = None
        pr = rd("%s_probes.csv" % fam)
        if pr is not None:
            ccls = {(int(c["level"]), int(c["ci"]), int(c["cj"])): c["cls"] for c in cf}
            prf = relabel("%s_probes" % fam, pr, [])
            mism = sum(1 for r, o in zip(pr, prf)
                       if ccls[(int(r["leaf_level"]), int(r["leaf_ci"]), int(r["leaf_cj"]))] != "unresolved"
                       and o["label_final"] != ccls[(int(r["leaf_level"]), int(r["leaf_ci"]), int(r["leaf_cj"]))])
        S["%s_nodes" % fam] = dict(
            n=len(fin), raw=dict(cr), final=dict(cn), overridden=len(ov),
            overridden_nodes=[dict(i=o["i"], j=o["j"], steps=[o["a%d" % t] for t in range(int(o["n"]))],
                                   label_raw=o["label_raw"], wit_from=o["wit_from"],
                                   rel_excess=o["wit_rel_excess_exact"]) for o in ov],
            overridden_admissible_CR=sum(nodes[(int(o["i"]), int(o["j"]))]["cr5"] == "1" for o in ov),
            overridden_quad_ok=sum(nodes[(int(o["i"]), int(o["j"]))]["quad_ok"] == "1" for o in ov),
            overridden_level0=sum(nodes[(int(o["i"]), int(o["j"]))]["kind"] == "level0" for o in ov),
            final_fails_without_exact_witness=sum(not o["exact_witness"] for o in fails_fin),
            final_fails_admissible_CR=sum(nodes[(int(o["i"]), int(o["j"]))]["cr5"] == "1" for o in fails_fin),
            final_fails_witness_from=dict(C(o["wit_from"] for o in fails_fin)),
            final_fails_step_kind=dict(C(o["wit_v2_step"] for o in fails_fin)),
            final_fails_min_rel_excess=min(float(o["wit_rel_excess_exact"]) for o in fails_fin),
            leaf_cells_raw=dict(C(c["cls_raw"] for c in cf if c["leaf"] == "1")),
            leaf_cells_final=dict(C(c["cls"] for c in cf if c["leaf"] == "1")),
            leaf_cells_changed=[dict(level=c["level"], x0=c["x0"], x1=c["x1"], y0=c["y0"], y1=c["y1"],
                                     raw=c["cls_raw"], final=c["cls"]) for c in leaf_changed],
            area_raw=area_stats(fam, nodes, raw), area_final=area_stats(fam, nodes, new),
            area_shrunk20_raw=area_stats(fam, nodes, raw, shrink=0.1),
            area_shrunk20_final=area_stats(fam, nodes, new, shrink=0.1),
            fit_raw=fit_agreement(fam, nodes, raw), fit_final=fit_agreement(fam, nodes, new),
            probes_mismatch_with_final_cells=mism)
        del byid
    pts = []
    for t in POINT_TABLES:
        rows = rd(t + ".csv")
        if rows is None:
            print("%-22s not present; skipped" % t)
            continue
        fin = relabel(t, rows, errors)
        pts += fin
        cr, cn = C(o["label_raw"] for o in fin), C(o["label_final"] for o in fin)
        ov = [o for o in fin if o["overridden"]]
        over_all += ov
        print("%-22s %7d | %-28s | %-28s | %d" % (
            t, len(fin), "%d / %d / %d" % (cr["holds"], cr["fails"], cr["undetermined"]),
            "%d / %d / %d" % (cn["holds"], cn["fails"], cn["undetermined"]), len(ov)))
        S[t] = dict(n=len(fin), raw=dict(cr), final=dict(cn), overridden=len(ov),
                    final_fails_without_exact_witness=sum(
                        o["label_final"] == "fails" and not o["exact_witness"] for o in fin))
    if pts:
        wr("final_labels_points.csv", pts, COLS)
    print("\noverridden points (exact check repeated here on the stored witness):")
    for o in over_all:
        print("  %-20s %-34s raw=%-12s -> fails  steps=%s  [%s]  rel. excess %s  from %s" % (
            o["table"], o["override_witness_file"], o["label_raw"],
            [o["a%d" % t] for t in range(int(o["n"]))], o["wit_v2_step"], o["wit_rel_excess_exact"],
            o["wit_from"]))
    S["overridden_total"] = len(over_all)
    S["errors"] = errors
    for fam in ("two", "aba"):
        k = "%s_nodes" % fam
        if k in S:
            a, b = S[k]["area_raw"], S[k]["area_final"]
            print("\n%s: leaf cells raw %s -> final %s; changed leaf cells: %d" % (
                fam, S[k]["leaf_cells_raw"], S[k]["leaf_cells_final"], len(S[k]["leaf_cells_changed"])))
            for nm, v in (("raw", a), ("final", b)):
                print("   area %-5s consistent %.6f violated %.6f unresolved %.6f | admissible share of "
                      "consistent area %.4f, range [%.4f, %.4f]" % (
                          nm, v["A_holds"], v["A_fails"], v["A_unresolved"], v["CR5_share_of_holds_point"],
                          v["CR5_share_of_holds_range"][0], v["CR5_share_of_holds_range"][1]))
            print("   fit curves vs labels: raw %s; final %s" % (S[k]["fit_raw"], S[k]["fit_final"]))
            print("   probes disagreeing with the final class of their leaf cell: %s"
                  % S[k]["probes_mismatch_with_final_cells"])
    with open(os.path.join(OUT, "final_labels_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, indent=1)
    if errors:
        print("\nERRORS:")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    print("\nwrote final_labels_{two,aba,points}.csv, final_cells_{two,aba}.csv, final_labels_summary.json")


if __name__ == "__main__":
    main()
