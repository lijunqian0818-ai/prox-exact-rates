"""NOT PART OF THE PRE-SPECIFIED PROTOCOL (exploration only): guess closed-form pieces of the numerical boundary.

Everything here was guessed AFTER looking at the E3 data and is tested on the same data, so the
agreement below is a fit error, not a validation.  Nothing is a result.

Boundary points: <family>_boundary.csv (bisection of the 'holds' label to 1e-9); the point is
moved by band/9 towards the holds side (linear extrapolation of delta from 1e-6 to 0, valid on
arcs where the excess grows linearly).

Two steps (x = a0, y = a1, S = x + y):
  A:  2 y^2 - 3 y - x = 0          (i.e.  a1 <= 3/2 + a0 / (2 a1))
  B:  x + x / (2 S) = 2            (first inequality of Condat-Richtarik (5))
  C:  (2 S + 1) (x - 1)^2 (y - 1)^2 = 1
Three steps (a, b, a), S = 2a + b:
  A': 2 b^2 + 2 a b - 2 a^2 - 3 b - 5 a = 0
  C': (2 S + 1) (a - 1)^4 (b - 1)^2 = 1
Output: explore_fit.json
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_e3 import ROOT  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")


def rd(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def bpoints(family):
    P = []
    for r in rd("%s_boundary.csv" % family):
        if not r.get("t_holds") or not r.get("band_width"):
            continue
        th, tf, bw = float(r["t_holds"]), float(r["t_fails"]), float(r["band_width"])
        t = th - np.sign(tf - th) * bw / 9
        v = float(r["val"])
        P.append((v, t, bw, 0) if r["fixed"] == "x" else (t, v, bw, 1))
    return np.array(P)


ARCS = {
    "two": {"A: 2y^2-3y-x": lambda x, y: 2 * y ** 2 - 3 * y - x,
            "B: x+x/(2S)-2": lambda x, y: x + x / (2 * (x + y)) - 2,
            "C: (2S+1)(x-1)^2(y-1)^2-1": lambda x, y: (2 * (x + y) + 1) * ((x - 1) * (y - 1)) ** 2 - 1},
    "aba": {"A': 2b^2+2ab-2a^2-3b-5a": lambda a, b: 2 * b * b + 2 * a * b - 2 * a * a - 3 * b - 5 * a,
            "C': (2S+1)(a-1)^4(b-1)^2-1": lambda a, b: (2 * (2 * a + b) + 1) * (a - 1) ** 4 * (b - 1) ** 2 - 1},
}


def dist_to_curve(fn, x, y, fixed):
    """|residual| / |d residual / d(swept coordinate)|: first-order distance along the sweep."""
    h = 1e-6
    d = np.where(fixed == 0, (fn(x, y + h) - fn(x, y - h)) / (2 * h),
                 (fn(x + h, y) - fn(x - h, y)) / (2 * h))
    return np.abs(fn(x, y)) / np.maximum(np.abs(d), 1e-12)


def main():
    R = {"warning": "post-hoc guesses fitted and tested on the same data; not results"}
    for fam in ("two", "aba"):
        P = bpoints(fam)
        x, y, bw, fx = P.T
        D = np.array([dist_to_curve(fn, x, y, fx) for fn in ARCS[fam].values()])
        best = D.argmin(axis=0)
        info = {"n_boundary_points": len(P)}
        for k, name in enumerate(ARCS[fam]):
            m = (best == k) & (D[k] < 1e-4)
            if m.any():
                info[name] = dict(n_points_within_1em4=int(m.sum()),
                                  median_distance=float(np.median(D[k][m])),
                                  max_distance=float(D[k][m].max()),
                                  n_points_within_2em6=int((D[k] < 2e-6).sum()),
                                  x_range=[float(x[m].min()), float(x[m].max())],
                                  y_range=[float(y[m].min()), float(y[m].max())])
        un = D.min(axis=0) >= 1e-4
        info["unexplained_points"] = dict(
            n=int(un.sum()),
            points=[[round(float(a), 6), round(float(b), 6), float(w)]
                    for a, b, w in sorted(zip(x[un], y[un], bw[un]))])
        R[fam] = info
        # agreement of the guessed region with ALL node labels
        nodes = rd("%s_nodes.csv" % fam)
        X = np.array([float(r["x"]) for r in nodes])
        Y = np.array([float(r["y"]) for r in nodes])
        lab = np.array([r["label"] for r in nodes])
        guess = np.ones(len(nodes), dtype=bool)
        for fn in ARCS[fam].values():
            guess &= fn(X, Y) <= 0
        det = lab != "undetermined"
        gh, gf = guess & det, (~guess) & det
        bad1 = gh & (lab == "fails")
        bad2 = gf & (lab == "holds")
        R[fam]["guess_vs_node_labels"] = dict(
            nodes=int(det.sum()), agree=int((gh & (lab == "holds")).sum() + (gf & (lab == "fails")).sum()),
            guess_holds_but_fails=int(bad1.sum()), guess_fails_but_holds=int(bad2.sum()),
            box_of_guess_holds_but_fails=[float(X[bad1].min()), float(X[bad1].max()),
                                          float(Y[bad1].min()), float(Y[bad1].max())] if bad1.any() else None,
            box_of_guess_fails_but_holds=[float(X[bad2].min()), float(X[bad2].max()),
                                          float(Y[bad2].min()), float(Y[bad2].max())] if bad2.any() else None)
    # two-step peak arc D: low-degree algebraic fits (singular values of the monomial matrix)
    P = bpoints("two")
    x, y, bw, fx = P.T
    D = np.array([dist_to_curve(fn, x, y, fx) for fn in ARCS["two"].values()])
    m = D.min(axis=0) >= 1e-4
    xd, yd = x[m], y[m]
    fits = {}
    for deg in (2, 3):
        mons = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
        M = np.array([[a ** i * b ** j for i, j in mons] for a, b in zip(xd, yd)])
        sv = np.linalg.svd(M / np.linalg.norm(M, axis=0), compute_uv=False)
        fits["degree_%d" % deg] = dict(n_coefficients=len(mons), n_points=int(m.sum()),
                                       smallest_singular_values=[float(s) for s in sv[-3:]])
    R["two"]["peak_arc_D_polynomial_fits"] = fits
    R["two"]["peak_arc_D_note"] = ("excess grows like distance^1.5 across this arc, so its points "
                                   "are only known to ~3e-5; no closed form identified")

    # multi-step pattern suggested by A, B, A':  2 a_t S_t - 3 a_t - 4 T_t - P_t (1 + 2 T_t) <= 0
    # (S_t suffix sum incl. t, T_t = S_t - a_t, P_t prefix sum) together with the quadratic
    # condition (2S+1) prod (1 - a_t)^2 <= 1 -- tested on the asymmetric / order schedules.
    def hyp(st):
        st = np.array(st)
        S = st.sum()
        ok = (2 * S + 1) * np.prod((1 - st) ** 2) <= 1
        for t in range(len(st)):
            St, Pt = st[t:].sum(), st[:t].sum()
            Tt = St - st[t]
            ok &= 2 * st[t] * St - 3 * st[t] - 4 * Tt - Pt * (1 + 2 * Tt) <= 0
        return bool(ok)

    rows = rd("asym.csv") + rd("order.csv")
    tab = {"hyp_true&holds": 0, "hyp_true&fails": 0, "hyp_false&holds": 0, "hyp_false&fails": 0}
    ex = []
    for r in rows:
        st = [float(r["a%d" % i]) for i in range(int(r["n"]))]
        if r["label"] == "undetermined":
            continue
        k = "hyp_%s&%s" % ("true" if hyp(st) else "false", r["label"])
        tab[k] += 1
        if k in ("hyp_true&fails",) and len(ex) < 8:
            ex.append([round(a, 4) for a in st])
    R["multi_step_pattern_test_on_asym_and_order"] = dict(
        formula="for all t: 2 a_t S_t - 3 a_t - 4 T_t - P_t (1 + 2 T_t) <= 0, and "
                "(2S+1) prod_t (1 - a_t)^2 <= 1", counts=tab, examples_hyp_true_but_fails=ex)
    with open(os.path.join(OUT, "explore_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
