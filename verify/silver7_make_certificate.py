"""Generate the exact certificate for the 7-step silver schedule (k = 3) and write
theory/checks/silver7_certificate.json.

The multipliers below were found numerically (silver7_search.py: complementary slackness,
facial reduction, greedy support reduction; silver7_round.py: sequential rounding to
Q(sqrt 2) followed by an exact solve of the linear conditions).  This script
  1. builds the residual matrix  S = tau*d d^T - sum lam A^f - sum mu A^h  exactly over Q(sqrt 2),
  2. checks S v1 = S v2 = 0 for the two lower-bound instances,
  3. computes an exact LDL^T factorisation (15 strictly positive pivots; the pivot order is
     chosen among random orders, seed 0, to keep the numbers small),
  4. checks that the remaining 2x2 Schur complement is exactly zero,
  5. writes multipliers and squares as strings.
It is NOT the verifier: silver7_verify.py re-checks everything from the JSON alone.

Usage (from the project root):  python theory/checks/silver7_make_certificate.py [main|s37] [n_orders]
"""
import json
import os
import random
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import silver7_exact as X  # noqa: E402
from silver7_exact import Q2  # noqa: E402


def q(a, b=0):
    return Q2(Fr(a), Fr(b))


# (i, j) -> multiplier of Qf_ij / Qh_ij ; "*" is the comparison point u (= x_* in the theorem).
# Variant "main": 43 multipliers; the block 4..7 carries exactly the k = 2 certificate
# (silver7_round.py n43 2e-4 0.7 k2block).  Variant "s37": 37 multipliers, the smallest
# support found (silver7_round.py s37 1e-4 0.6).
VARIANTS = {
    "main": ({
        (0, 1): q("5/14", "-3/14"),
        (1, 2): q("3", "-37/18"),
        (1, 3): q("-10/3", "43/18"),
        (2, 3): q("1", "-1/2"),
        (3, 2): q("-1/3", "1/3"),
        (3, 4): q("3/28", "-1/28"),
        (3, 5): q("-1/4", "1/4"),
        (3, 6): q("3/14", "-1/14"),
        (3, 7): q("3/14", "-1/14"),
        (4, 5): q("1/2", "-1/4"),
        (5, 6): q("-1/2", "1/2"),
        (5, 7): q("-1/2", "1/2"),
        (6, 7): q("1/2", "0"),
        ("*", 0): q("5/14", "-3/14"),
        ("*", 1): q("-29/42", "23/42"),
        ("*", 2): q("-5/3", "11/9"),
        ("*", 3): q("16/7", "-187/126"),
        ("*", 4): q("11/28", "-3/14"),
        ("*", 5): q("-5/4", "1"),
        ("*", 6): q("11/14", "-3/7"),
        ("*", 7): q("11/14", "-3/7"),
    }, {
        (1, 2): q("3/2", "-1"),
        (2, 1): q("83/186", "-53/186"),
        (1, 3): q("10/9", "-7/9"),
        (2, 3): q("-1/3", "1/3"),
        (3, 4): q("3/2", "-1"),
        (3, 5): q("-17/28", "19/42"),
        (3, 6): q("1/28", "1/14"),
        (3, 7): q("2/3", "-5/12"),
        (4, 3): q("5/6", "-1/2"),
        (4, 5): q("1/2", "-1/3"),
        (4, 7): q("-1/3", "1/3"),
        (5, 6): q("-1/4", "1/4"),
        (6, 5): q("-1/4", "1/4"),
        (5, 7): q("1/2", "-1/4"),
        (6, 7): q("0", "1/4"),
        ("*", 1): q("604/279", "-833/558"),
        ("*", 2): q("-43/31", "65/62"),
        ("*", 3): q("-1/63", "13/252"),
        ("*", 4): q("-1/2", "1/2"),
        ("*", 5): q("17/28", "-31/84"),
        ("*", 6): q("-1/28", "5/28"),
        ("*", 7): q("1/6", "1/12"),
    }),
    "s37": ({
        (0, 1): q("5/14", "-3/14"),
        (1, 2): q("3/2", "-1"),
        (1, 3): q("-11/6", "4/3"),
        (2, 3): q("209/434", "-61/434"),
        (3, 2): q("-4/7", "1/2"),
        (3, 4): q("-19/14", "29/28"),
        (3, 5): q("85/56", "-27/28"),
        (3, 6): q("1/8", "0"),
        (4, 5): q("-1/2", "1/2"),
        (5, 6): q("-1/4", "9/16"),
        (6, 7): q("2/3", "1/6"),
        ("*", 0): q("5/14", "-3/14"),
        ("*", 1): q("-29/42", "23/42"),
        ("*", 2): q("-97/217", "78/217"),
        ("*", 3): q("694/651", "-809/1302"),
        ("*", 4): q("6/7", "-15/28"),
        ("*", 5): q("-71/56", "115/112"),
        ("*", 6): q("19/24", "-19/48"),
        ("*", 7): q("1/3", "-1/6"),
    }, {
        (1, 2): q("-14/9", "7/6"),
        (2, 1): q("-2/3", "1/2"),
        (2, 3): q("-1/31", "4/31"),
        (3, 4): q("-7/6", "11/12"),
        (3, 5): q("0", "1/12"),
        (3, 6): q("15/14", "-29/42"),
        (4, 3): q("-1/3", "1/3"),
        (4, 5): q("-1/2", "1/2"),
        (5, 6): q("1/3", "0"),
        (5, 7): q("-7/6", "11/12"),
        (6, 7): q("1/2", "1/9"),
        ("*", 1): q("-8/9", "2/3"),
        ("*", 2): q("239/279", "-50/93"),
        ("*", 3): q("176/651", "-199/1302"),
        ("*", 4): q("1/3", "-1/12"),
        ("*", 5): q("-1/3", "1/3"),
        ("*", 6): q("-19/21", "101/126"),
        ("*", 7): q("5/3", "-37/36"),
    }),
}
NPIV = X.DIM - 2


def size(sq):
    return sum(len(str(p.a)) + len(str(p.b)) for p, _ in sq) + \
        sum(len(str(c.a)) + len(str(c.b)) for _, f in sq for c in f.values())


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "main"
    ntry = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    LAM, MU = VARIANTS[variant]
    mult = {("f",) + k: v for k, v in LAM.items()}
    mult.update({("h",) + k: v for k, v in MU.items()})
    assert all(v.positive() for v in mult.values())
    # linear conditions
    A, b = X.linear_system(list(mult))
    vals = list(mult.values())
    for row, rhs in zip(A, b):
        acc = Q2(0)
        for c, v in zip(row, vals):
            if not c.iszero():
                acc = acc + c * v
        assert acc == rhs, "linear condition violated"
    S = X.residual(mult)
    for vv in (X.V1, X.V2):
        for r in range(X.DIM):
            acc = Q2(0)
            for c in range(X.DIM):
                acc = acc + S[r][c] * vv[c]
            assert acc.iszero()
    rnd = random.Random(0)
    best = None
    names = X.NAMES
    for t in range(ntry):
        order = list(range(X.DIM))
        rnd.shuffle(order)
        sq, rest = X.ldl(S, order, NPIV)
        if sq is None:
            continue                       # zero pivot met (the two left-out vectors are unsuitable)
        assert all(e.iszero() for row in rest for e in row), "Schur complement not zero"
        sz = size(sq)
        if best is None or sz < best[0]:
            best = (sz, order, sq)
    assert best is not None, "no admissible pivot order found"
    sz, order, sq = best
    print("pivot order:", [names[i] for i in order], "size", sz)
    squares = [{"coef": p.s(), "form": {names[i]: c.s() for i, c in form.items()}} for p, form in sq]

    def lab(k):
        return f"{'s' if k[0] == '*' else k[0]},{k[1]}"

    cert = {
        "theorem": "silver 7-step proximal gradient descent (k = 3), L = 1",
        "variant": variant,
        "conventions": {
            "points": "0..7 = iterates x_0..x_7 ; s = comparison point u (the minimiser x_* in the theorem)",
            "vectors": {"d": "x_0 - u", "g0..g7": "grad f(x_i)", "gs": "grad f(u)",
                        "s1..s7": "s_{i+1} = (x_i - x_{i+1})/alpha_i - g_i  in  subdiff h(x_{i+1})"},
            "Qf_ij": "f(x_i) - f(x_j) - <g_j, x_i - x_j> - (1/2)*||g_i - g_j||^2  >= 0",
            "Qh_ij": "h(x_i) - h(x_j) - <s_j, x_i - x_j>  >= 0",
            "identity": "tau*||d||^2 - (F(x_7) - F(u)) = sum lam_ij*Qf_ij + sum mu_ij*Qh_ij "
                        "+ sum_k coef_k * <form_k, form_k>",
        },
        "steps": [a.s() for a in X.STEPS],
        "tau": X.TAU.s(),
        "lambda": {lab(k): v.s() for k, v in LAM.items()},
        "mu": {lab(k): v.s() for k, v in MU.items()},
        "sos_scale": "1",
        "pivot_order": [names[i] for i in order],
        "sos": squares,
        "kernel_of_residual": {
            "v1 (f = a*x, h = indicator of x>=0)": {n: ("1" if n == "d" else "a") for n in names if n[0] in "dg"},
            "v2 (f = 0, h = a*|x|)": {n: ("1" if n == "d" else "a") for n in names if n[0] in "ds"},
            "a": X.AA.s(),
        },
    }
    import cert_paths
    out = cert_paths.cert("silver7_certificate.json" if variant == "main"
                          else f"silver7_certificate_{variant}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(cert, fh, indent=1)
    print("wrote", out)
    print("pivots:", [f"{float(p):.4g}" for p, _ in sq])


if __name__ == "__main__":
    main()
