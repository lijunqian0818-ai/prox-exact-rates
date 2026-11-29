"""Generate the LaTeX tables of certificate coefficients for paper/appendix_proofs.tex.

Reads (read-only):
    theory/checks/thmA_certificate.json
    theory/checks/thmB_certificate.json
    theory/checks/silver7_certificate.json
    theory/checks/twostep_certificate.json
(in the public repository layout the script lives in verify/ and reads certificates/)
Writes:
    paper/generated/thmA_M1.tex, thmA_M2.tex, thmA_M3.tex   residual matrices (one step)
    paper/generated/silver3_M.tex                           9x9 residual matrix (three steps)
    paper/generated/silver7_mult.tex                        43 multipliers (seven steps)
    paper/generated/silver7_sos.tex                         15 squares (seven steps)
    paper/generated/twostep_mult.tex, twostep_S.tex,
    paper/generated/twostep_minors.tex                      two-step rational certificate (6/5, 9/5)

Nothing is typed by hand: every coefficient printed in these files is computed from
the JSON files.  Self-checks (all exact, no floating point):
  (1) each residual matrix is rebuilt from the multipliers alone and compared with
      sum_k c_k a_k a_k^T built from the squares of the JSON;
  (2) the function-value balance equations;
  (3) positivity of all multipliers and square coefficients (silver certificates);
  (4) tau = 1/(4 sum alpha), and the squares vanish on the two extremal instances;
  (5) read-back: every number written to a .tex file is parsed back from the LaTeX
      source and compared with the value in the JSON.

Usage (from the project root):   python paper/gen_cert_tables.py
Exit code 0 and a final line "SELF-CHECK: PASS" mean that everything agreed.
"""
from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
CHECKS = ROOT / "theory" / "checks"
if not CHECKS.is_dir():            # public repository layout: verify/gen_cert_tables.py
    CHECKS = ROOT / "certificates"
OUT = ROOT / "paper" / "generated"
SQRT2 = sp.sqrt(2)

RESULTS: list[tuple[str, bool]] = []


def record(name: str, ok: bool) -> None:
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


# ----------------------------------------------------------------------------------
# exact arithmetic in Q(sqrt 2)
# ----------------------------------------------------------------------------------
class Q2:
    """p + q*sqrt(2) with p, q rational."""

    __slots__ = ("p", "q")

    def __init__(self, p=0, q=0):
        self.p = Fraction(p)
        self.q = Fraction(q)

    @staticmethod
    def parse(s: str) -> "Q2":
        e = sp.expand(sp.sympify(s, rational=True))
        q = e.coeff(SQRT2)
        p = sp.expand(e - q * SQRT2)
        if not (p.is_Rational and q.is_Rational):
            raise ValueError(f"not in Q(sqrt 2): {s!r}")
        return Q2(Fraction(int(p.p), int(p.q)), Fraction(int(q.p), int(q.q)))

    def __add__(self, o):
        o = _q2(o)
        return Q2(self.p + o.p, self.q + o.q)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.p, -self.q)

    def __sub__(self, o):
        return self + (-_q2(o))

    def __rsub__(self, o):
        return _q2(o) - self

    def __mul__(self, o):
        o = _q2(o)
        return Q2(self.p * o.p + 2 * self.q * o.q, self.p * o.q + self.q * o.p)

    __rmul__ = __mul__

    def __eq__(self, o):
        o = _q2(o)
        return self.p == o.p and self.q == o.q

    def __hash__(self):
        return hash((self.p, self.q))

    def is_zero(self) -> bool:
        return self.p == 0 and self.q == 0

    def is_positive(self) -> bool:
        p, q = self.p, self.q
        if p >= 0 and q >= 0:
            return p > 0 or q > 0
        if p <= 0 and q <= 0:
            return False
        if p > 0:  # q < 0
            return p * p > 2 * q * q
        return 2 * q * q > p * p  # p < 0 < q

    def __float__(self):
        return float(self.p) + float(self.q) * 2 ** 0.5

    def __repr__(self):
        return f"Q2({self.p}, {self.q})"


def _q2(x) -> Q2:
    return x if isinstance(x, Q2) else Q2(x)


# ----------------------------------------------------------------------------------
# LaTeX output of numbers in Q(sqrt 2), and the inverse (for the read-back check)
# ----------------------------------------------------------------------------------
LONG_DIGITS = 7  # common denominators with at least this many digits use the slash style


def _sqrt_term(b: int) -> str:
    """LaTeX of |b|*sqrt(2), b a nonzero integer (sign handled by the caller)."""
    b = abs(b)
    return r"\sqrt{2}" if b == 1 else rf"{b}\sqrt{{2}}"


def _numerator(a: int, b: int) -> str:
    """LaTeX of a + b*sqrt(2), a and b integers, not both zero; positive term first."""
    if b == 0:
        return str(a)
    if a == 0:
        return ("-" if b < 0 else "") + _sqrt_term(b)
    if a > 0 and b > 0:
        return f"{a}+{_sqrt_term(b)}"
    if a > 0 > b:
        return f"{a}-{_sqrt_term(b)}"
    if a < 0 < b:
        return f"{_sqrt_term(b)}-{-a}"
    return f"-{-a}-{_sqrt_term(b)}"


def tex_q2(x: Q2, frac: str = r"\frac") -> str:
    """Compact form (a + b sqrt 2)/D with a common denominator D."""
    D = lcm(x.p.denominator, x.q.denominator)
    a, b = int(x.p * D), int(x.q * D)
    if a == 0 and b == 0:
        return "0"
    if D == 1:
        return _numerator(a, b)
    if b == 0 or a == 0 or (a < 0 and b < 0):
        sign = "-" if (a < 0 or b < 0) else ""
        return f"{sign}{frac}{{{_numerator(abs(a), abs(b))}}}{{{D}}}"
    return f"{frac}{{{_numerator(a, b)}}}{{{D}}}"


def tex_q2_slash(x: Q2) -> str:
    """Form p + (q) sqrt 2 with p, q written as n/d (used for very long numbers)."""

    def fr(v: Fraction) -> str:
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"

    if x.q == 0:
        return fr(x.p)
    qpart = rf"({fr(abs(x.q))})\sqrt{{2}}"
    if x.p == 0:
        return ("-" if x.q < 0 else "") + qpart
    return f"{fr(x.p)}{'-' if x.q < 0 else '+'}{qpart}"


def tex_q2_auto(x: Q2) -> tuple[str, bool]:
    """Return (LaTeX, needs_parentheses_as_a_coefficient)."""
    D = lcm(x.p.denominator, x.q.denominator)
    if len(str(D)) >= LONG_DIGITS:
        return tex_q2_slash(x), (x.p != 0 and x.q != 0)
    s = tex_q2(x, r"\tfrac")
    return s, (D == 1 and x.p != 0 and x.q != 0)


def untex_q2(s: str) -> Q2:
    """Inverse of the three printers above: parse LaTeX back to an element of Q(sqrt 2)."""
    t = s.replace(r"\tfrac", r"\frac").replace(" ", "")
    t = re.sub(r"([0-9)])\\sqrt\{2\}", r"\1*sqrt(2)", t)
    t = t.replace(r"\sqrt{2}", "sqrt(2)")
    while True:
        t2 = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
        if t2 == t:
            break
        t = t2
    if "\\" in t or "{" in t:
        raise ValueError(f"cannot parse back: {s!r} -> {t!r}")
    return Q2.parse(t)


def extract_macro_args(text: str, macro: str) -> list[str]:
    """All arguments of \\macro{...} in order (brace matching)."""
    out, i, key = [], 0, "\\" + macro + "{"
    while True:
        j = text.find(key, i)
        if j < 0:
            return out
        k, depth = j + len(key), 1
        start = k
        while depth:
            c = text[k]
            depth += (c == "{") - (c == "}")
            k += 1
        out.append(text[start:k - 1])
        i = k


def vec_tex(name: str) -> str:
    if name == "d":
        return "d"
    if name == "gs":
        return r"g_{\st}"
    return f"{name[0]}_{{{name[1:]}}}"


def pt_tex(p: str) -> str:
    return r"\st" if p in ("s", "*") else p


HEADER = "% AUTO-GENERATED by paper/gen_cert_tables.py from {src} -- do not edit by hand.\n"


# ----------------------------------------------------------------------------------
# generic PEP bookkeeping for a schedule (silver certificates)
# ----------------------------------------------------------------------------------
def basis(n: int) -> list[str]:
    return ["d"] + [f"g{i}" for i in range(n + 1)] + ["gs"] + [f"s{i}" for i in range(1, n + 1)]


def point_vectors(n: int, steps: list[Q2]) -> dict[str, dict[str, Q2]]:
    """x_i - u as a dict basis-vector -> coefficient; point 's' is the comparison point."""
    pts = {"s": {}}
    cur = {"d": Q2(1)}
    pts["0"] = dict(cur)
    for t in range(n):
        cur = dict(cur)
        cur[f"g{t}"] = cur.get(f"g{t}", Q2(0)) - steps[t]
        cur[f"s{t + 1}"] = cur.get(f"s{t + 1}", Q2(0)) - steps[t]
        pts[str(t + 1)] = dict(cur)
    return pts


def lin_sub(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Q2(0)) - v
    return out


def add_outer(M: dict, u: dict, v: dict, c) -> None:
    """M += c * (u v^T + v u^T)/2, i.e. the quadratic form c*<u, v>."""
    for a, ca in u.items():
        for b, cb in v.items():
            w = c * ca * cb * Fraction(1, 2)
            M[(a, b)] = M.get((a, b), Q2(0)) + w
            M[(b, a)] = M.get((b, a), Q2(0)) + w


def gname(p: str) -> str:
    return "gs" if p == "s" else f"g{p}"


def residual_from_multipliers(n, steps, tau, lam, mu):
    """Matrix of tau*|d|^2 - sum lam*Qf_quad - sum mu*Qh_quad, and function-value balances."""
    pts = point_vectors(n, steps)
    M: dict = {}
    fbal: dict = {}
    hbal: dict = {}
    add_outer(M, {"d": Q2(1)}, {"d": Q2(1)}, tau)
    for key, l in lam.items():
        i, j = key.split(",")
        fbal[i] = fbal.get(i, Q2(0)) + l
        fbal[j] = fbal.get(j, Q2(0)) - l
        diff = lin_sub(pts[i], pts[j])
        gi, gj = {gname(i): Q2(1)}, {gname(j): Q2(1)}
        # Qf_quad = -<g_j, x_i - x_j> - (1/2)|g_i - g_j|^2 ; we subtract lam * Qf_quad
        add_outer(M, gj, diff, l)
        gd = lin_sub(gi, gj)
        add_outer(M, gd, gd, l * Fraction(1, 2))
    for key, m in mu.items():
        i, j = key.split(",")
        if j == "s":
            raise ValueError("Qh_(i,*) is not expected in the silver certificates")
        hbal[i] = hbal.get(i, Q2(0)) + m
        hbal[j] = hbal.get(j, Q2(0)) - m
        diff = lin_sub(pts[i], pts[j])
        add_outer(M, {f"s{j}": Q2(1)}, diff, m)
    return M, fbal, hbal


def residual_from_squares(sos, scale):
    M: dict = {}
    for term in sos:
        add_outer(M, term["form"], term["form"], scale * term["coef"])
    return M


def matrices_equal(M1, M2, names) -> bool:
    return all(M1.get((a, b), Q2(0)) == M2.get((a, b), Q2(0)) for a in names for b in names)


def load_silver(path: Path):
    J = json.loads(path.read_text(encoding="utf-8"))
    steps = [Q2.parse(s) for s in J["steps"]]
    n = len(steps)
    tau = Q2.parse(J["tau"])
    lam = {k: Q2.parse(v) for k, v in J["lambda"].items()}
    mu = {k: Q2.parse(v) for k, v in J["mu"].items()}
    scale = Q2.parse(J["sos_scale"])
    sos = [{"coef": Q2.parse(t["coef"]), "form": {k: Q2.parse(v) for k, v in t["form"].items()}}
           for t in J["sos"]]
    a = Q2.parse(J["kernel_of_residual"]["a"])
    return J, n, steps, tau, lam, mu, scale, sos, a


def check_silver(tag, n, steps, tau, lam, mu, scale, sos, a):
    names = basis(n)
    M_mult, fbal, hbal = residual_from_multipliers(n, steps, tau, lam, mu)
    M_sos = residual_from_squares(sos, scale)
    record(f"{tag}: residual matrix from multipliers == sum of squares (exact, Q(sqrt 2))",
           matrices_equal(M_mult, M_sos, names))
    want_f = {str(i): Q2(0) for i in range(n)} | {str(n): Q2(-1), "s": Q2(1)}
    want_h = {str(i): Q2(0) for i in range(1, n)} | {str(n): Q2(-1), "s": Q2(1)}
    ok = all(fbal.get(k, Q2(0)) == v for k, v in want_f.items()) and \
        all(hbal.get(k, Q2(0)) == v for k, v in want_h.items())
    record(f"{tag}: function-value balance equations", ok)
    record(f"{tag}: all multipliers and square coefficients > 0",
           all(v.is_positive() for v in lam.values()) and all(v.is_positive() for v in mu.values())
           and all(t["coef"].is_positive() for t in sos))
    total = Q2(0)
    for s in steps:
        total = total + s
    record(f"{tag}: tau * 4 * sum(alpha) == 1", tau * 4 * total == Q2(1))
    record(f"{tag}: a * 2 * sum(alpha) == 1 (slope of the extremal instances)",
           a * 2 * total == Q2(1))
    v1 = {"d": Q2(1)} | {f"g{i}": a for i in range(n + 1)} | {"gs": a}
    v2 = {"d": Q2(1)} | {f"s{i}": a for i in range(1, n + 1)}
    ok = True
    for t in sos:
        for v in (v1, v2):
            acc = Q2(0)
            for k, c in t["form"].items():
                acc = acc + c * v.get(k, Q2(0))
            ok = ok and acc.is_zero()
    record(f"{tag}: all squares vanish on the two extremal instances", ok)
    return M_mult


# ----------------------------------------------------------------------------------
# three-step silver schedule: the 9x9 matrix
# ----------------------------------------------------------------------------------
def gen_silver3(expected: dict):
    J, n, steps, tau, lam, mu, scale, sos, a = load_silver(CHECKS / "thmB_certificate.json")
    M = check_silver("silver3", n, steps, tau, lam, mu, scale, sos, a)
    names = basis(n)
    record("silver3: sos_scale == 1/8", scale == Q2(Fraction(1, 8)))
    lines = [HEADER.format(src="theory/checks/thmB_certificate.json"),
             "% Entries of the matrix M with  residual form = (1/8) v^T M v.\n",
             r"\begin{array}{c|" + "c" * len(names) + "}\n",
             " & " + " & ".join(vec_tex(v) for v in names) + r"\\\hline" + "\n"]
    exp = []
    for r in names:
        row = [vec_tex(r)]
        for c in names:
            val = M.get((r, c), Q2(0)) * 8
            exp.append(val)
            row.append(rf"\cnum{{{tex_q2(val)}}}")
        lines.append(" & ".join(row) + r"\\" + "\n")
    lines.append(r"\end{array}" + "\n")
    (OUT / "silver3_M.tex").write_text("".join(lines), encoding="utf-8")
    expected["silver3_M.tex"] = exp
    pivots = [next(iter(t["form"])) for t in sos]
    record("silver3: pivot order s1,g2,d,g3,s3,gs,g0 with unit leading coefficients",
           pivots == ["s1", "g2", "d", "g3", "s3", "gs", "g0"]
           and all(t["form"][p] == Q2(1) for t, p in zip(sos, pivots)))


# ----------------------------------------------------------------------------------
# seven-step silver schedule: multipliers and squares
# ----------------------------------------------------------------------------------
def gen_silver7(expected: dict):
    J, n, steps, tau, lam, mu, scale, sos, a = load_silver(CHECKS / "silver7_certificate.json")
    check_silver("silver7", n, steps, tau, lam, mu, scale, sos, a)
    record("silver7: 21 + 22 = 43 multipliers, 15 squares, sos_scale == 1",
           len(lam) == 21 and len(mu) == 22 and len(sos) == 15 and scale == Q2(1))
    record("silver7: no inequality Qh_(i,*) is used", all(not k.endswith(",s") for k in mu))
    want_steps = [Q2(0, 1), Q2(2), Q2(0, 1), Q2(2, 1), Q2(0, 1), Q2(2), Q2(0, 1)]
    record("silver7: steps are (sqrt2, 2, sqrt2, 2+sqrt2, sqrt2, 2, sqrt2)", steps == want_steps)
    record("silver7: tau == (5 sqrt2 - 6)/56", tau == Q2(Fraction(-6, 56), Fraction(5, 56)))

    # --- multiplier table -------------------------------------------------------------
    lam_items, mu_items = list(lam.items()), list(mu.items())
    exp = []
    lines = [HEADER.format(src="theory/checks/silver7_certificate.json")]
    for r in range(max(len(lam_items), len(mu_items))):
        cells = []
        for items, mac in ((lam_items, r"\Qf"), (mu_items, r"\Qh")):
            if r < len(items):
                key, val = items[r]
                i, j = key.split(",")
                exp.append(val)
                cells += [rf"${mac}{{{pt_tex(i)}}}{{{pt_tex(j)}}}$",
                          rf"$\cnum{{{tex_q2(val, r'\tfrac')}}}$", f"${float(val):.6f}$"]
            else:
                cells += ["", "", ""]
        lines.append(" & ".join(cells) + r"\\" + "\n")
    (OUT / "silver7_mult.tex").write_text("".join(lines), encoding="utf-8")
    expected["silver7_mult.tex"] = exp

    # --- squares ----------------------------------------------------------------------
    order = J["pivot_order"]
    exp = []
    lines = [HEADER.format(src="theory/checks/silver7_certificate.json"),
             "% Uses \\cnum (prints its argument), \\cneg (prints X, stands for -X; the minus\n"
             "% sign is printed in front) and \\cunit (prints nothing), "
             "defined in appendix_proofs.tex.\n"]
    echelon = True
    for k, t in enumerate(sos, start=1):
        keys = list(t["form"])
        echelon = echelon and keys[0] == order[k - 1] and t["form"][keys[0]] == Q2(1) \
            and not any(p in t["form"] for p in order[:k - 1])
        exp.append(t["coef"])
        ctex, _ = tex_q2_auto(t["coef"])
        lines.append(rf"\par\smallskip\noindent\hangindent=2em\hangafter=1 $k={k}$:\quad "
                     rf"$c_{{{k}}}=\cnum{{{ctex}}}\approx{float(t['coef']):.3g}$;\quad "
                     rf"$\ell_{{{k}}}={{}}$")
        first = True
        for name in keys:
            c = t["form"][name]
            exp.append(c)
            v = vec_tex(name)
            if c == Q2(1):
                body, sign = rf"\cunit{{1}}{v}", "+"
            elif c == Q2(-1):
                body, sign = rf"\cunit{{-1}}{v}", "-"
            else:
                ctex, par = tex_q2_auto(c)
                if not par and ctex.startswith("-"):
                    # print "- X v" instead of "+ -X v"; \cneg{X} prints X and stands for -X
                    body, sign = rf"\cneg{{{ctex[1:]}}}\,{v}", "-"
                else:
                    body = (rf"(\cnum{{{ctex}}})\,{v}" if par else rf"\cnum{{{ctex}}}\,{v}")
                    sign = "+"
            if first:
                lines.append(f"${'-' if sign == '-' else ''}{body}$")
                first = False
            else:
                lines.append(f" ${sign}\\,{body}$")
        lines.append(".\n")
    (OUT / "silver7_sos.tex").write_text("".join(lines), encoding="utf-8")
    expected["silver7_sos.tex"] = exp
    record("silver7: squares are in echelon form w.r.t. the pivot order of the JSON "
           "(leading coefficient 1, no earlier pivot variable)", echelon)
    record("silver7: the two non-pivot variables are s1 and g0", order[15:] == ["s1", "g0"])


# ----------------------------------------------------------------------------------
# one step (Theorem A): symbolic residual matrices
# ----------------------------------------------------------------------------------
AL = sp.Symbol("alpha", positive=True)
A_NAMES = ["d", "g0", "g1", "gs", "s1"]


def thmA_matrix_from_multipliers(W, lam, mu):
    V = {n: sp.Symbol(n) for n in A_NAMES}
    d, g0, g1, gs, s1 = (V[n] for n in A_NAMES)
    x = {"0": d, "1": d - AL * (g0 + s1), "*": sp.Integer(0)}
    g = {"0": g0, "1": g1, "*": gs}
    s = {"1": s1, "*": -gs}
    form = W * d * d
    fb = {"0": 0, "1": 0, "*": 0}
    hb = {"1": 0, "*": 0}
    for key, l in lam.items():
        i, j = key.split(",")
        fb[i] += l
        fb[j] -= l
        form -= l * (-g[j] * (x[i] - x[j]) - sp.Rational(1, 2) * (g[i] - g[j]) ** 2)
    for key, m in mu.items():
        i, j = key.split(",")
        hb[i] += m
        hb[j] -= m
        form -= m * (-s[j] * (x[i] - x[j]))
    return sp.expand(form), V, fb, hb


def poly_tex(p: sp.Expr) -> str:
    """LaTeX of an integer polynomial in alpha (explicit, easy to parse back)."""
    P = sp.Poly(p, AL)
    out = ""
    for (e,), c in P.terms():
        c = int(c)
        mon = "" if e == 0 else (r"\alpha" if e == 1 else rf"\alpha^{{{e}}}")
        mag = abs(c)
        body = (str(mag) if (mag != 1 or e == 0) else "") + mon
        out += ("-" if c < 0 else ("+" if out else "")) + body
    return out


def ratfun_tex(expr: sp.Expr) -> str:
    """LaTeX of a rational function of alpha whose denominator is c*alpha^i*(2-alpha)^j."""
    expr = sp.factor(sp.together(expr))
    if expr == 0:
        return "0"
    num, den = sp.fraction(expr)
    cd, dfac = sp.factor_list(den, AL)
    cn, nfac = sp.factor_list(num, AL)
    const = sp.Rational(cn, cd)
    dparts = []
    for f, e in sorted(dfac, key=lambda fe: sp.expand(fe[0] - AL) != 0):
        if sp.expand(f - AL) == 0:
            dparts.append(r"\alpha" + (rf"^{{{e}}}" if e > 1 else ""))
        elif sp.expand(f - (AL - 2)) == 0:
            if e % 2:
                const = -const
            dparts.append(r"(2-\alpha)" + (rf"^{{{e}}}" if e > 1 else ""))
        else:
            raise ValueError(f"unexpected denominator factor {f}")
    nparts = []
    lone = len(nfac) == 1 and nfac[0][1] == 1
    for f, e in sorted(nfac, key=lambda fe: len(sp.Poly(fe[0], AL).terms())):
        P = sp.Poly(f, AL)
        if P.LC() < 0:
            f = -f
            if e % 2:
                const = -const
        single = len(sp.Poly(f, AL).terms()) == 1
        body = poly_tex(f) if single else f"({poly_tex(f)})"
        nparts.append(body + (rf"^{{{e}}}" if e > 1 else ""))
    sign = "-" if const < 0 else ""
    cnum, cden = abs(const).p, abs(const).q
    if lone and nparts[0].startswith("(") and cnum == 1:
        nparts[0] = nparts[0][1:-1]  # a lone factor needs no parentheses
    ntex = ("" if (cnum == 1 and nparts) else str(cnum)) + "".join(nparts)
    dtex = ("" if (cden == 1 and dparts) else str(cden)) + "".join(dparts)
    if cden == 1 and not dparts:
        return sign + ntex
    return rf"{sign}\frac{{{ntex}}}{{{dtex}}}"


def untex_ratfun(s: str) -> sp.Expr:
    t = s.replace(r"\alpha", "a").replace(" ", "")
    t = re.sub(r"\^\{(\d+)\}", r"**\1", t)
    while True:
        t2 = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"(?<=[0-9a)])(?=[a(])", "*", t)
    if "\\" in t or "{" in t:
        raise ValueError(f"cannot parse back: {s!r} -> {t!r}")
    return sp.sympify(t, locals={"a": AL}, rational=True)


def gen_thmA(expected_sym: dict):
    J = json.loads((CHECKS / "thmA_certificate.json").read_text(encoding="utf-8"))
    loc = {"alpha": AL} | {n: sp.Symbol(n) for n in A_NAMES}
    for idx, key in enumerate(("regime1", "regime2", "regime3"), start=1):
        R = J["regimes"][key]
        W = sp.sympify(R["W"], locals=loc, rational=True)
        lam = {k: sp.sympify(v, locals=loc, rational=True) for k, v in R["lam"].items()}
        mu = {k: sp.sympify(v, locals=loc, rational=True) for k, v in R["mu"].items()}
        form, V, fb, hb = thmA_matrix_from_multipliers(W, lam, mu)
        sq = sum(sp.sympify(t["coeff"], locals=loc, rational=True)
                 * sp.sympify(t["vector"], locals=loc, rational=True) ** 2 for t in R["sos"])
        record(f"thmA {key}: residual form from multipliers == sum of squares (alpha symbolic)",
               sp.simplify(form - sp.expand(sq)) == 0)
        record(f"thmA {key}: function-value balance",
               all(sp.simplify(v) == 0 for v in (fb["0"], fb["1"] + 1, fb["*"] - 1,
                                                 hb["1"] + 1, hb["*"] - 1)))
        lines = [HEADER.format(src="theory/checks/thmA_certificate.json"),
                 r"\begin{array}{c|ccccc}" + "\n",
                 " & " + " & ".join(vec_tex(v) for v in A_NAMES) + r"\\\hline" + "\n"]
        exp = []
        P = sp.Poly(form, *[V[n] for n in A_NAMES])
        for r in A_NAMES:
            row = [vec_tex(r)]
            for c in A_NAMES:
                mon = [0] * 5
                mon[A_NAMES.index(r)] += 1
                mon[A_NAMES.index(c)] += 1
                coeff = P.coeff_monomial(tuple(mon))
                entry = sp.factor(coeff if r == c else coeff / 2)
                exp.append(entry)
                row.append(rf"\cnum{{{ratfun_tex(entry)}}}")
            lines.append(" & ".join(row) + r"\\[0.6ex]" + "\n")
        lines.append(r"\end{array}" + "\n")
        (OUT / f"thmA_M{idx}.tex").write_text("".join(lines), encoding="utf-8")
        expected_sym[f"thmA_M{idx}.tex"] = exp


# ----------------------------------------------------------------------------------
# two-step rational certificate for the stepsizes (6/5, 9/5)
# ----------------------------------------------------------------------------------
T_NAMES = ["d", "g0", "g1", "g2", "gs", "s1", "s2"]


def frac_tex(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return rf"{sign}\tfrac{{{abs(x.numerator)}}}{{{x.denominator}}}"


def untex_frac(t: str) -> Fraction:
    t = t.replace(" ", "")
    m = re.fullmatch(r"(-?)\\tfrac\{(\d+)\}\{(\d+)\}", t)
    if m:
        return Fraction(int(m.group(1) + m.group(2)), int(m.group(3)))
    if re.fullmatch(r"-?\d+", t):
        return Fraction(int(t))
    raise ValueError(f"cannot parse back: {t!r}")


def gen_twostep(expected_frac: dict):
    src = "theory/checks/twostep_certificate.json"
    J = json.loads((CHECKS / "twostep_certificate.json").read_text(encoding="utf-8"))
    F = Fraction
    n = len(T_NAMES)
    unit = {nm: [F(int(i == k)) for i in range(n)] for k, nm in enumerate(T_NAMES)}
    add = lambda u, v, c=1: [a + c * b for a, b in zip(u, v)]
    a0, a1 = (F(x) for x in J["steps"])
    tau = F(J["tau"])
    g = {"0": unit["g0"], "1": unit["g1"], "2": unit["g2"], "*": unit["gs"]}
    sub = {"1": unit["s1"], "2": unit["s2"], "*": [-c for c in unit["gs"]]}
    x = {"*": [F(0)] * n, "0": unit["d"]}
    x["1"] = add(x["0"], add(g["0"], sub["1"]), -a0)
    x["2"] = add(x["1"], add(g["1"], sub["2"]), -a1)
    M = [[F(0)] * n for _ in range(n)]

    def bil(u, v, c):                      # M += c * <u, v>
        for i in range(n):
            for j in range(n):
                M[i][j] += c * (u[i] * v[j] + v[i] * u[j]) / 2

    bil(unit["d"], unit["d"], tau)
    fbal = {k: F(0) for k in g}
    hbal = {k: F(0) for k in sub}
    lam = {tuple(k.split(",")): F(v) for k, v in J["lam_f"].items()}
    mu = {tuple(k.split(",")): F(v) for k, v in J["mu_h"].items()}
    for (i, j), c in lam.items():          # Qf_ij = f_i - f_j - <g_j, x_i-x_j> - (1/2)|g_i-g_j|^2
        bil(g[j], add(x[i], x[j], -1), c)
        dg = add(g[i], g[j], -1)
        bil(dg, dg, c / 2)
        fbal[i] += c
        fbal[j] -= c
    for (i, j), c in mu.items():           # Qh_ij = h_i - h_j - <s_j, x_i-x_j>
        bil(sub[j], add(x[i], x[j], -1), c)
        hbal[i] += c
        hbal[j] -= c
    S = [[F(v) for v in row] for row in J["S"]]
    record("twostep: tau = 1/(4(alpha_0+alpha_1)) = 1/12", tau == 1 / (4 * (a0 + a1)) == F(1, 12))
    record("twostep: 13 multipliers positive", all(v > 0 for v in list(lam.values()) + list(mu.values()))
           and len(lam) == 9 and len(mu) == 4)
    record("twostep: function-value balance (f_2, h_2: -1; f_*, h_*: +1; others 0)",
           fbal == {"0": 0, "1": 0, "2": -1, "*": 1} and hbal == {"1": 0, "2": -1, "*": 1})
    record("twostep: residual matrix rebuilt from the multipliers == matrix S of the data file", M == S)
    ker = [[F(v) for v in row] for row in J["kernel"]]
    record("twostep: S annihilates the two kernel vectors",
           all(sum(S[i][j] * kv[j] for j in range(n)) == 0 for kv in ker for i in range(n)))
    idx = [T_NAMES.index(nm) for nm in J["complement_basis"]]
    comp = sp.Matrix(5, 5, lambda i, j: sp.Rational(S[idx[i]][idx[j]].numerator, S[idx[i]][idx[j]].denominator))
    minors = [F(int(m.p), int(m.q)) for m in (comp[:k, :k].det() for k in range(1, 6))]
    record("twostep: five leading principal minors positive and equal to the data file",
           all(m > 0 for m in minors) and minors == [F(v) for v in J["leading_minors_of_compression"]])
    full = sp.Matrix(7, 7, lambda i, j: (
        sp.Rational(ker[j][i].numerator, ker[j][i].denominator) if j < 2 else int(i == idx[j - 2])))
    record("twostep: kernel vectors + complement basis form a basis of R^7", full.det() != 0)

    # --- multipliers table
    lf = [(f"$\\Qf{{{pt_tex(i)}}}{{{pt_tex(j)}}}$", c) for (i, j), c in lam.items()]
    lh = [(f"$\\Qh{{{pt_tex(i)}}}{{{pt_tex(j)}}}$", c) for (i, j), c in mu.items()]
    lines, exp = [HEADER.format(src=src)], []
    for r in range(max(len(lf), len(lh))):
        cells = []
        for lst in (lf, lh):
            if r < len(lst):
                nm, c = lst[r]
                cells += [nm, rf"$\cnum{{{frac_tex(c)}}}$", f"${float(c):.6f}$"]
                exp.append(c)
            else:
                cells += ["", "", ""]
        lines.append(" & ".join(cells) + r"\\" + "\n")
    (OUT / "twostep_mult.tex").write_text("".join(lines), encoding="utf-8")
    expected_frac["twostep_mult.tex"] = exp
    # --- matrix S
    lines, exp = [HEADER.format(src=src), r"\begin{array}{c|ccccccc}" + "\n",
                  " & " + " & ".join(vec_tex(v) for v in T_NAMES) + r"\\\hline" + "\n"], []
    for i, r in enumerate(T_NAMES):
        row = [vec_tex(r)]
        for j in range(n):
            row.append(rf"\cnum{{{frac_tex(S[i][j])}}}")
            exp.append(S[i][j])
        lines.append(" & ".join(row) + r"\\[0.5ex]" + "\n")
    lines.append(r"\end{array}" + "\n")
    (OUT / "twostep_S.tex").write_text("".join(lines), encoding="utf-8")
    expected_frac["twostep_S.tex"] = exp
    # --- minors
    body = ",\\quad\n".join(rf"\cnum{{{frac_tex(m)}}}" for m in minors)
    (OUT / "twostep_minors.tex").write_text(HEADER.format(src=src) + body + "\n", encoding="utf-8")
    expected_frac["twostep_minors.tex"] = minors


# ----------------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    expected: dict[str, list[Q2]] = {}
    expected_sym: dict[str, list[sp.Expr]] = {}
    gen_thmA(expected_sym)
    gen_silver3(expected)
    gen_silver7(expected)
    expected_frac: dict[str, list[Fraction]] = {}
    gen_twostep(expected_frac)
    for fname, exp in expected_frac.items():
        text = (OUT / fname).read_text(encoding="utf-8")
        got = [untex_frac(a) for a in extract_macro_args(text, "cnum")]
        record(f"read-back {fname}: {len(exp)} rationals parsed from LaTeX equal the JSON values",
               len(got) == len(exp) and all(g_ == e_ for g_, e_ in zip(got, exp)))

    # read-back check: parse the numbers out of the generated LaTeX and compare
    for fname, exp in expected.items():
        text = (OUT / fname).read_text(encoding="utf-8")
        got = []
        for m in re.finditer(r"\\(cnum|cunit|cneg)\{", text):
            arg = extract_macro_args(text[m.start():], m.group(1))[0]
            val = untex_q2(arg)
            got.append(-val if m.group(1) == "cneg" else val)
        record(f"read-back {fname}: {len(exp)} numbers parsed from LaTeX equal the JSON values",
               len(got) == len(exp) and all(g == e for g, e in zip(got, exp)))
    for fname, exp in expected_sym.items():
        text = (OUT / fname).read_text(encoding="utf-8")
        got = [untex_ratfun(a) for a in extract_macro_args(text, "cnum")]
        record(f"read-back {fname}: {len(exp)} entries parsed from LaTeX equal the computed ones",
               len(got) == len(exp) and all(sp.simplify(g - e) == 0 for g, e in zip(got, exp)))

    ok = all(r for _, r in RESULTS)
    print(f"SELF-CHECK: {'PASS' if ok else 'FAIL'}  ({sum(r for _, r in RESULTS)}/{len(RESULTS)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
