"""E3(d): representative witnesses (V1 -> V2 -> V3) and what the extreme solutions look like.

Selection rule (fixed before looking at any witness): per family, from the level-0 nodes in
(i, j) order, 6 equally spaced 'fails' nodes ("exceeds SR") and 6 equally spaced 'fails' nodes
at which the quadratic necessary condition is satisfied ("quad allows, PEP fails").
V2 for all 24; V3 (explicit (f, h), proximal gradient actually run) for the first and the last
of each group of 6.  Output: witnesses/<family>_<group>_<k>.json and witness_study.csv.

Descriptors of the EXTREME solution (tight primal SDP solution, not the centred witness):
numerical rank of G, f_i, h_i, ||g_i||, ||s_i||.  These are observations only.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
import witness as wt  # noqa: E402
from run_e3 import ROOT, steps_of, write_csv  # noqa: E402


def pick(rows, k=6):
    if len(rows) <= k:
        return rows
    idx = np.linspace(0, len(rows) - 1, k).round().astype(int)
    return [rows[i] for i in idx]


def main():
    outdir = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
    wdir = os.path.join(outdir, "witnesses")
    os.makedirs(wdir, exist_ok=True)
    out = []
    for family in ("two", "aba"):
        with open(os.path.join(outdir, "%s_nodes.csv" % family), encoding="utf-8") as fh:
            nodes = [r for r in csv.DictReader(fh) if r["kind"] == "level0"]
        nodes.sort(key=lambda r: (int(r["i"]), int(r["j"])))
        fails = [r for r in nodes if r["label"] == "fails"]
        groups = {"exceeds_SR": pick(fails),
                  "quad_ok_but_fails": pick([r for r in fails if r["quad_ok"] == "1"])}
        for gname, lst in groups.items():
            for k, r in enumerate(lst):
                st = steps_of(family, float(r["x"]), float(r["y"]))
                row = core.eval_point(st, keep_data=True)
                w, B, n = row["_wit"], row["_B"], len(st)
                rec = dict(family=family, group=gname, k=k, steps=" ".join(repr(a) for a in st),
                           label=row["label"], c=row["c"], delta_d=row["tight_delta_d"],
                           delta_p=row["tight_delta_p"], quad_lhs=row["quad_lhs"],
                           cr5_lhs=row["cr5_lhs"], wit_from=row["wit_from"],
                           wit_rank=row["wit_rank"], wit_delta=row["wit_delta"],
                           v1=bool(w is not None and w.get("found")),
                           v2=row["wit_v2"], v2_delta=row["wit_v2_delta"],
                           v2_step=row["wit_v2_step"])
                # extreme (tight primal) solution descriptors
                S = row["_sets"]["tight"]
                if S.get("p_usable"):
                    G = S["G"]
                    ev = np.linalg.eigvalsh(G)
                    rec["extreme_rank_1e-6"] = int(np.sum(ev > 1e-6 * ev.max()))
                    rec["extreme_eigs"] = " ".join("%.3e" % e for e in ev[::-1])
                    dg = np.sqrt(np.clip(np.diag(G), 0, None))
                    rec["extreme_norm_d"] = dg[0]
                    rec["extreme_norm_g"] = " ".join("%.5f" % v for v in dg[1:n + 2])
                    rec["extreme_norm_gstar"] = dg[n + 2]
                    rec["extreme_norm_s"] = " ".join("%.5f" % v for v in dg[n + 3:])
                js = dict(rec)
                if w is not None and w.get("found"):
                    js["F_rows"] = "d, g_0..g_n, g_*, s_1..s_n"
                    js["F"] = [[float(x) for x in rw] for rw in w["F"]]
                    js["f_h_values"] = [float(x) for x in w["v"]]
                    if k in (0, len(lst) - 1):
                        try:
                            v3 = wt.explicit_instance(st, w["F"], w["v"], n)
                            rec.update(v3)
                            js.update(v3)
                            rec["v3"] = bool(v3["v3_traj_err"] <= 1e-8 and v3["v3_gap_err"] <= 1e-8
                                             and v3["v3_gap"] > row["c"])
                        except Exception as exc:  # noqa: BLE001
                            rec["v3"] = "error: %s" % exc
                with open(os.path.join(wdir, "%s_%s_%d.json" % (family, gname, k)), "w",
                          encoding="utf-8") as fh:
                    json.dump(js, fh, indent=1)
                out.append(rec)
                print(family, gname, k, st, "v2", rec["v2"], "rank", rec["wit_rank"],
                      "extreme rank", rec.get("extreme_rank_1e-6"), "v3", rec.get("v3", ""),
                      rec.get("v3_traj_err", ""), rec.get("v3_gap_err", ""))
    write_csv(os.path.join(outdir, "witness_study.csv"), out, meta=["family", "group", "k"])


if __name__ == "__main__":
    main()
