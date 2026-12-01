"""Translate the chain certificates of the 15- and 31-step silver schedules
(certificates/silverE_chain_k4.json, certificates/silverE_chain_k5.json) into Lean 4.

These certificates prove Proposition "silver schedules with 15 and 31 steps" of the paper
(Section "Silver schedules with up to 31 steps"; appendix "The silver schedules with 15 and 31
steps: chain certificates").

Usage (from the repository root):
    python verify/silverE_to_lean.py 4      # reads certificates/silverE_chain_k4.json,
                                            # writes lean/ProxExactRates/CertSilver15.lean
    python verify/silverE_to_lean.py 5      # reads certificates/silverE_chain_k5.json,
                                            # writes lean/ProxExactRates/CertSilver31.lean
    python verify/silverE_to_lean.py 4 --analyze    # only print sizes / margins, write nothing
Optional:  --json PATH  --out PATH   (default: the paths above)
           --standalone   (K = 5: emit the common part too and import Silver7Lower instead of
                           CertSilver15; for testing the file in isolation)
           --split N      (state the residual of links with >= N multipliers through an extra
                           lemma `..._res` in the atoms; off by default, not used for the shipped files)
           --chunk B      (budget of expanded inner products per LDL chunk lemma, default 3000)
Requirements: Python 3, numpy (only to find the rounded floating-point LDL; every decision is
then re-checked in exact rational arithmetic).  The output is deterministic for a given numpy
build; a different floating-point LDL would give different (equally valid) rounded numbers.

Statement certified (L = 1, K levels, n = 2^K - 1 silver steps, S = rho^K - 1, rho = 1 + sqrt 2):
    4 S (F(x_n) - F(u)) <= |x_0 - u|^2   for every comparison point u in dom h,
through the chain  |x_0-u|^2 >= Phi_1(x_1) >= Phi_2(x_3) >= ... >= Phi_{K-1}(x_{m_{K-1}}) >= 4S(F_n-F_u).
The certificate (multipliers and potentials, exact numbers in Q(sqrt 2)) is taken unchanged from
the JSON file; it is the one checked by verify/silverE_verify.py.

What this script adds (all exact, standard-library Fractions only):

1. Coordinates.  For the link x_a -> x_b the Lean proof works with the atoms
       x_a, ..., x_b, xs, g_a, ..., g_b, gs, s_a
   (the later subgradients are eliminated through the step relation
   s_{i+1} = c_i (x_i - x_{i+1}) - g_i,  c_i = 1/alpha_i written in Q(sqrt 2)).
2. Residual.  R_X = residual quadratic form of the link in these atoms (computed modulo
   r^2 = 2).  The function values must cancel exactly.
3. Kernel elimination.  R_X annihilates three explicit vectors: translation t (all x's and xs
   equal to 1), and the two affine equality instances k1 (all g = sigma), k2 (s_a = sigma, s = sigma),
   whose x-parts are 1 - sigma S_i.  On the coordinates (xs, gs, s_a) these are (1,0,0),
   (0,sigma,0), (0,0,sigma), hence for all vectors
       R_X[X] = Rk[w],   w_p = X_p - t_p xs - (k1_p/sigma) gs - (k2_p/sigma) s_a   (p not in {xs,gs,s_a}),
   Rk = principal block of R_X on the remaining coordinates.  R_X t = R_X k1 = R_X k2 = 0 is
   checked exactly.
4. PSD of Rk (free vectors w).  Rk = L D L^T + E with L unit lower triangular and D diagonal
   *rational* (rounded floating-point LDL of Rk - eps*diag(Rk)), D > 0, and E = Rk - L D L^T
   computed exactly; E is checked to be diagonally dominant with nonnegative diagonal in exact
   Q(sqrt 2) arithmetic, so
       E[w] = sum_{p<q} |E_pq| |w_p + sgn(E_pq) w_q|^2 + sum_p (E_pp - sum_{q != p} |E_pq|) |w_p|^2.
   This gives an explicit sum of squares with nonnegative weights.
5. r as a free variable.  In Lean sqrt 2 is a real r with r > 0, r^2 = 2.  The link identity
   (step 2/3) holds only modulo r^2 - 2; the script expands both sides as polynomials in r
   (exactly as written in the Lean statement), divides the difference by r^2 - 2 (remainder must be
   zero) and writes the quotient as an explicit correction term.  The PSD identity (step 4) is a
   genuine polynomial identity (all entries are linear in r on both sides).
6. Link 0 is the one-step identity: residual = r(2 - r) |g_0 - g_1 + (g_1 - g_u)/(2 - r)|^2.

Every identity is re-checked here in exact arithmetic before any Lean text is written; Lean then
re-proves each identity by `gram_expand; ring` and each sign by `norm_num` (a coefficient a + b r
is shown >= 0 by `SilverE.lin_nonneg`: it is >= 0 at both rational ends lo < sqrt 2 < hi).

Lean-side engineering notes (no effect on what is proved):
* long sums are parenthesised in groups of <= 24 terms (`group_sum`) to keep the term depth small
  (`simp` hit maxRecDepth on 600-term left-nested sums);
* the nonnegativity of the right-hand side is proved goal by goal (`group_tactic`), after
  `clear key`: keeping the 1-MB identity in the local context made each small `norm_num` call
  expensive (memory grew without bound).
"""
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert_paths  # noqa: E402  (locations of certificates/ and lean/ProxExactRates/)

DEF_JSON = cert_paths.cert("silverE_chain_k{K}.json")
DEF_OUT = os.path.join(cert_paths.LEAN_SRC_DIR, "CertSilver{n}.lean")


# ------------------------------------------------------------------------------------------
# Q(sqrt 2) (reduced) and Q[r] (unreduced polynomials in r)
# ------------------------------------------------------------------------------------------
class Q2:
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        o = q2(o); return Q2(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        o = q2(o); return Q2(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return q2(o) - self

    def __mul__(self, o):
        o = q2(o); return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * q2(o).inv()

    def iszero(self):
        return self.a == 0 and self.b == 0

    def __eq__(self, o):
        o = q2(o); return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def sign(self):
        a, b = self.a, self.b
        if a == 0 and b == 0:
            return 0
        if a >= 0 and b >= 0:
            return 1
        if a <= 0 and b <= 0:
            return -1
        big = a * a > 2 * b * b
        return (1 if a > 0 else -1) if big else (1 if b > 0 else -1)

    def __float__(self):
        return float(self.a) + float(self.b) * 2 ** 0.5

    def pr(self):
        return Pr({0: self.a, 1: self.b})


def q2(o):
    return o if isinstance(o, Q2) else Q2(o)


class Pr:
    """Polynomial in r with rational coefficients (no reduction)."""
    __slots__ = ("c",)

    def __init__(self, c=None):
        self.c = {k: Fr(v) for k, v in (c or {}).items() if v != 0}

    @staticmethod
    def const(v):
        return Pr({0: Fr(v)})

    def __add__(self, o):
        o = pr(o); d = dict(self.c)
        for k, v in o.c.items():
            d[k] = d.get(k, 0) + v
        return Pr(d)
    __radd__ = __add__

    def __neg__(self):
        return Pr({k: -v for k, v in self.c.items()})

    def __sub__(self, o):
        return self + (-pr(o))

    def __rsub__(self, o):
        return pr(o) - self

    def __mul__(self, o):
        o = pr(o); d = {}
        for k1, v1 in self.c.items():
            for k2, v2 in o.c.items():
                d[k1 + k2] = d.get(k1 + k2, 0) + v1 * v2
        return Pr(d)
    __rmul__ = __mul__

    def iszero(self):
        return not self.c

    def reduce(self):
        out = Q2()
        for k, v in self.c.items():
            out = out + Q2(v * 2 ** (k // 2), 0) if k % 2 == 0 else out + Q2(0, v * 2 ** (k // 2))
        return out

    def div_r2m2(self):
        """Exact division by r^2 - 2; raises if the remainder is not zero."""
        c = dict(self.c)
        if not c:
            return Pr()
        deg = max(c)
        q = {}
        for k in range(deg, 1, -1):
            v = c.get(k, 0)
            if v:
                q[k - 2] = v
                c[k] = 0
                c[k - 2] = c.get(k - 2, 0) + 2 * v
        if any(v != 0 for v in c.values()):
            raise ValueError("not divisible by r^2 - 2")
        return Pr(q)


def pr(o):
    if isinstance(o, Pr):
        return o
    if isinstance(o, Q2):
        return o.pr()
    return Pr.const(o)


# ------------------------------------------------------------------------------------------
# Lean text for numbers
# ------------------------------------------------------------------------------------------
def frac(v):
    v = Fr(v)
    return f"{v.numerator}" if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def lean_q2(v):
    """Lean real literal for a + b r (as written, i.e. the polynomial a + b r)."""
    v = q2(v)
    if v.b == 0:
        return f"({frac(v.a)} : ℝ)"
    if v.a == 0:
        return f"(({frac(v.b)} : ℝ) * r)"
    return f"(({frac(v.a)} : ℝ) + ({frac(v.b)} : ℝ) * r)"


def lean_pr(p):
    p = pr(p)
    if p.iszero():
        return "(0 : ℝ)"
    parts = []
    for k in sorted(p.c):
        v = p.c[k]
        if k == 0:
            parts.append(f"({frac(v)} : ℝ)")
        elif k == 1:
            parts.append(f"({frac(v)} : ℝ) * r")
        else:
            parts.append(f"({frac(v)} : ℝ) * r ^ {k}")
    return "(" + " + ".join(parts) + ")"


# ------------------------------------------------------------------------------------------
# Schedule
# ------------------------------------------------------------------------------------------
R2 = Q2(0, 1)
RHO = Q2(1, 1)


def qpow(x, k):
    out = Q2(1)
    for _ in range(k):
        out = out * x
    return out


def v2(t):
    v = 0
    while t % 2 == 0:
        t //= 2; v += 1
    return v


def step_val(t):
    """silver stepsize pi_t (t >= 1), reduced in Q(sqrt 2)."""
    v = v2(t)
    return R2 if v == 0 else Q2(1) + qpow(RHO, v - 1)


# ------------------------------------------------------------------------------------------
# Atoms, vectors, Gram polynomials
# ------------------------------------------------------------------------------------------
# atoms: ("x", i), ("xs",), ("g", i), ("gs",), ("s", i)
def atom_lean(a):
    if a[0] == "w":
        return f"w{a[1]}"
    if a[0] == "xs":
        return "xs"
    if a[0] == "gs":
        return "gs"
    return f"{a[0]} {a[1]}"


def akey(a):
    order = {"x": 0, "xs": 1, "g": 2, "gs": 3, "s": 4, "w": 5}
    return (order[a[0]], a[1] if len(a) > 1 else -1)


def vec(*pairs):
    """vector = dict atom -> coefficient (Pr or Q2)"""
    out = {}
    for c, a in pairs:
        out[a] = out.get(a, Pr()) + pr(c)
    return out


def vadd(u, v, t=1):
    out = dict(u)
    for a, c in v.items():
        out[a] = out.get(a, Pr()) + pr(t) * c
    return out


def vscale(u, t):
    return {a: pr(t) * c for a, c in u.items()}


class GP:
    """Gram polynomial: quadratic part {(a,b) sorted: Pr} + linear part {name: Pr}."""

    def __init__(self):
        self.q = {}
        self.l = {}

    def addq(self, a, b, c):
        k = (a, b) if akey(a) <= akey(b) else (b, a)
        self.q[k] = self.q.get(k, Pr()) + c

    def addl(self, n, c):
        self.l[n] = self.l.get(n, Pr()) + pr(c)

    def add_ip(self, u, v, c=1):
        c = pr(c)
        for a, ca in u.items():
            for b, cb in v.items():
                self.addq(a, b, c * ca * cb)

    def add_gp(self, o, c=1):
        c = pr(c)
        for k, v in o.q.items():
            self.q[k] = self.q.get(k, Pr()) + c * v
        for k, v in o.l.items():
            self.l[k] = self.l.get(k, Pr()) + c * v

    def clean(self):
        self.q = {k: v for k, v in self.q.items() if not v.iszero()}
        self.l = {k: v for k, v in self.l.items() if not v.iszero()}
        return self


# ------------------------------------------------------------------------------------------
# Certificate loading
# ------------------------------------------------------------------------------------------
def parse_q2(l):
    return Q2(Fr(l[0]), Fr(l[1]))


def parse_key(s):
    kind, i, j = s.split(",")
    return (kind, i if i == "u" else int(i), j if j == "u" else int(j))


class Chain:
    def __init__(self, path):
        cert = json.load(open(path))
        self.K = K = cert["K"]
        self.n = n = 2 ** K - 1
        self.steps = [step_val(t) for t in range(1, n + 1)]      # steps[i] = alpha_i (x_i -> x_{i+1})
        self.S = sum(self.steps, Q2())
        assert self.S == qpow(RHO, K) - 1
        self.sigma = Q2(1) / (2 * self.S)
        self.cps = [0] + [2 ** j - 1 for j in range(1, K + 1)]
        self.pots = {}
        for j, p in cert["potentials"].items():
            th = parse_q2(p["theta"])
            M = [[parse_q2(e) for e in row] for row in p["M"]]
            assert all(M[a][b] == M[b][a] for a in range(3) for b in range(3))
            self.pots[int(j)] = (th, M)
        self.mult = {int(j): {parse_key(k): parse_q2(v) for k, v in s.items()}
                     for j, s in cert["segments"].items()}
        # inverse stepsizes c_i = 1/alpha_i (reduced)
        self.cinv = [a.inv() for a in self.steps]

    # partial sums S_i = alpha_0 + ... + alpha_{i-1}
    def Ssum(self, i):
        return sum(self.steps[:i], Q2())


# ------------------------------------------------------------------------------------------
# Link data in the X atoms
# ------------------------------------------------------------------------------------------
class Link:
    def __init__(self, ch, j):
        self.ch, self.j = ch, j
        self.a, self.b = a, b = ch.cps[j], ch.cps[j + 1]
        self.first = (j == 0)
        self.last = (j == ch.K - 1)
        X = [("x", i) for i in range(a, b + 1)] + [("xs",)] + [("g", i) for i in range(a, b + 1)] + [("gs",)]
        if a >= 1:
            X.append(("s", a))
        self.X = X
        # vectors as functions of the atoms
        self.x = {i: vec((1, ("x", i))) for i in range(a, b + 1)}
        self.x["u"] = vec((1, ("xs",)))
        self.g = {i: vec((1, ("g", i))) for i in range(a, b + 1)}
        self.g["u"] = vec((1, ("gs",)))
        # s_i written as in the Lean statement: atom s_a, and for i > a the eliminated form
        self.s = {}
        if a >= 1:
            self.s[a] = vec((1, ("s", a)))
        for i in range(a, b):
            c = ch.cinv[i]
            self.s[i + 1] = vadd(vscale(vadd(self.x[i], self.x[i + 1], -1), c), self.g[i], -1)

    # ---- expressions exactly as written in the Lean statement (unreduced polynomials) ----
    def qslack(self, kind, i, j):
        """GP of the slack  Q_ij  as written in Lean."""
        G = GP()
        if kind == "f":
            # fv i - (fv j + <g j, x i - x j> + 1/2 |g j - g i|^2)
            G.addl(self.fn("f", i), 1); G.addl(self.fn("f", j), -1)
            G.add_ip(self.g[j], vadd(self.x[i], self.x[j], -1), -1)
            dg = vadd(self.g[j], self.g[i], -1)
            G.add_ip(dg, dg, Fr(-1, 2))
        else:
            if j == "u":
                raise ValueError("Qh_{i,u} not allowed")
            if i == 0:
                raise ValueError("h(x_0) not used")
            G.addl(self.fn("h", i), 1); G.addl(self.fn("h", j), -1)
            G.add_ip(self.s[j], vadd(self.x[i], self.x[j], -1), -1)
        return G

    @staticmethod
    def fn(kind, i):
        return f"{kind}s" if i == "u" else f"{kind}{i}"

    def pot(self, m, th, M):
        G = GP()
        G.addl(self.fn("f", m), th); G.addl(self.fn("h", m), th)
        G.addl("fs", -th); G.addl("hs", -th)
        d = vadd(self.x[m], self.x["u"], -1)
        q = vadd(self.g[m], self.s[m])
        bb = vadd(self.g[m], self.g["u"], -1)
        V = [d, q, bb]
        for p in range(3):
            for qq in range(p, 3):
                c = M[p][qq]
                if c.iszero():
                    continue
                G.add_ip(V[p], V[qq], c if p == qq else 2 * c)
        return G

    def Va(self):
        if self.first:
            G = GP(); d = vadd(self.x[0], self.x["u"], -1); G.add_ip(d, d, 1); return G
        return self.pot(self.a, *self.ch.pots[self.j])

    def Vb(self):
        if self.last:
            G = GP(); c = 4 * self.ch.S
            G.addl(self.fn("f", self.b), c); G.addl(self.fn("h", self.b), c)
            G.addl("fs", -c); G.addl("hs", -c)
            return G
        return self.pot(self.b, *self.ch.pots[self.j + 1])

    def lhs(self):
        """Va - Vb - sum lam Q  (as Lean sees it, unreduced)."""
        G = GP(); G.add_gp(self.Va()); G.add_gp(self.Vb(), -1)
        for (kind, i, j), lam in self.ch.mult[self.j].items():
            if lam.iszero():
                continue
            G.add_gp(self.qslack(kind, i, j), -lam.pr())
        return G.clean()

    # ---- kernel vectors in the X atoms ----
    def kernels(self):
        ch = self.ch; sig = ch.sigma
        t = {a: Q2(0) for a in self.X}; k1 = dict(t); k2 = dict(t)
        for i in range(self.a, self.b + 1):
            t[("x", i)] = Q2(1)
            xv = Q2(1) - sig * ch.Ssum(i)
            k1[("x", i)] = xv; k2[("x", i)] = xv
            k1[("g", i)] = sig
        t[("xs",)] = Q2(1)
        k1[("gs",)] = sig
        if self.a >= 1:
            k2[("s", self.a)] = sig
        return t, k1, k2


def reduced_matrix(G, X):
    """symmetric matrix (Q2) of the quadratic part of a GP (coefficients reduced mod r^2 - 2)."""
    idx = {a: i for i, a in enumerate(X)}
    n = len(X)
    M = [[Q2() for _ in range(n)] for _ in range(n)]
    for (a, b), c in G.q.items():
        v = c.reduce()
        if a == b:
            M[idx[a]][idx[a]] = M[idx[a]][idx[a]] + v
        else:
            h = v * Q2(Fr(1, 2))
            M[idx[a]][idx[b]] = M[idx[a]][idx[b]] + h
            M[idx[b]][idx[a]] = M[idx[b]][idx[a]] + h
    return M


# ------------------------------------------------------------------------------------------
# Rounded LDL + diagonally dominant remainder
# ------------------------------------------------------------------------------------------
def psd_decomposition(Rk, digits=14, eps_frac=0.5, log=print):
    import numpy as np
    n = len(Rk)
    F = np.array([[float(v) for v in row] for row in Rk])
    dg = np.sqrt(np.diag(F))
    Fs = F / np.outer(dg, dg)
    lam = np.linalg.eigvalsh(Fs)
    lmin = lam[0]
    log(f"      Rk {n}x{n}: scaled min eig {lmin:.3e}, max {lam[-1]:.3e}, max diag {max(np.diag(F)):.3e}")
    if lmin <= 0:
        raise SystemExit("Rk not positive definite in floating point")
    for attempt in range(8):
        eps = eps_frac * lmin
        A = F - eps * np.diag(np.diag(F))
        # LDL^T in floating point (no pivoting)
        L = np.eye(n); D = np.zeros(n); W = A.copy()
        for k in range(n):
            D[k] = W[k, k]
            L[k + 1:, k] = W[k + 1:, k] / D[k]
            W[k + 1:, k + 1:] -= np.outer(L[k + 1:, k], W[k, k + 1:])
        # round to `digits` decimal digits after the point
        sc = 10 ** digits
        Lh = [[Fr(0)] * n for _ in range(n)]
        Dh = [Fr(0)] * n
        for p in range(n):
            Lh[p][p] = Fr(1)
            for k in range(p):
                Lh[p][k] = Fr(round(L[p, k] * sc), sc)
            Dh[p] = Fr(round(D[p] * sc), sc)
        if min(Dh) <= 0:
            raise SystemExit("rounded D not positive")
        # exact remainder E = Rk - Lh Dh Lh^T
        E = [[Rk[p][q] - sum((Lh[p][k] * Dh[k] * Lh[q][k] for k in range(min(p, q) + 1)), Fr(0))
              for q in range(n)] for p in range(n)]
        ok = True
        worst = None
        for p in range(n):
            s = E[p][p]
            for q in range(n):
                if q != p:
                    s = s - (E[p][q] if E[p][q].sign() >= 0 else -E[p][q])
            if s.sign() < 0:
                ok = False; worst = p; break
        if ok:
            log(f"      decomposition: eps = {eps:.2e}, digits = {digits}: E diagonally dominant (exact)")
            return Lh, Dh, E
        log(f"      attempt {attempt}: E not diagonally dominant at row {worst} (digits {digits}); retry")
        digits += 4
    raise SystemExit("could not find a diagonally dominant remainder")


def analyze(ch, log=print):
    for j in range(ch.K):
        lk = Link(ch, j)
        G = lk.lhs()
        lin_ok = all(v.reduce().iszero() for v in G.l.values())
        log(f"link {j}: x_{lk.a} -> x_{lk.b}, atoms {len(lk.X)}, multipliers {len(ch.mult[j])}, fn values cancel: {lin_ok}")
        RX = reduced_matrix(G, lk.X)
        if lk.first:
            continue
        t, k1, k2 = lk.kernels()
        kok = all(sum((RX[p][q] * kv[lk.X[q]] for q in range(len(lk.X))), Q2()).iszero()
                  for kv in (t, k1, k2) for p in range(len(lk.X)))
        log(f"   R_X t = R_X k1 = R_X k2 = 0: {kok}")
        keep = [p for p, a in enumerate(lk.X) if a not in (("xs",), ("gs",), ("s", lk.a))]
        Rk = [[RX[p][q] for q in keep] for p in keep]
        psd_decomposition(Rk, log=log)


# ------------------------------------------------------------------------------------------
# Lean emission
# ------------------------------------------------------------------------------------------
def vec_lean(v):
    """Lean text of a vector given as dict atom -> coefficient (Pr of degree <= 1 or Q2)."""
    parts = []
    for a in sorted(v, key=akey):
        c = v[a] if isinstance(v[a], Q2) else pr(v[a]).reduce()
        if not isinstance(v[a], Q2) and max(pr(v[a]).c, default=0) > 1:
            raise ValueError("vector coefficient of degree > 1 in r")
        if c.iszero():
            continue
        if c == Q2(1):
            parts.append(("+", atom_lean(a)))
        elif c == Q2(-1):
            parts.append(("-", atom_lean(a)))
        else:
            parts.append(("+", f"{lean_q2(c)} • {atom_lean(a)}"))
    if not parts:
        return "(0 : E)"
    out = parts[0][1] if parts[0][0] == "+" else f"-{parts[0][1]}"
    for sg, t in parts[1:]:
        out += f" {sg} {t}"
    return out


def gp_quad_lean(G, coef_fmt=None):
    coef_fmt = coef_fmt or lean_pr
    terms = []
    for (a, b) in sorted(G.q, key=lambda k: (akey(k[0]), akey(k[1]))):
        c = G.q[(a, b)]
        if c.iszero():
            continue
        terms.append(f"{coef_fmt(c)} * ⟪{atom_lean(a)}, {atom_lean(b)}⟫")
    return terms


GROUP = 24


def group_split(items):
    """split a list into a balanced tree of groups of size <= GROUP (nested lists)."""
    if len(items) <= GROUP:
        return list(items)
    k = -(-len(items) // GROUP)
    size = -(-len(items) // k)
    return [group_split(items[i:i + size]) for i in range(0, len(items), size)]


def group_sum(texts, sep="\n      + "):
    """sum of texts with parentheses so that the nesting depth stays small."""
    tree = group_split(texts)

    def go(t, top):
        if isinstance(t, str):
            return t
        inner = sep.join(go(u, False) for u in t)
        return inner if top else f"({inner})"
    if len(texts) <= GROUP:
        return sep.join(texts)
    return go(tree, True)


def group_tactic(proofs, indent="  "):
    """tactic script proving 0 <= (group_sum of the terms) goal by goal (each leaf is closed by
    `exact` against a fully known goal, which keeps elaboration local)."""
    tree = group_split(proofs) if len(proofs) > GROUP else list(proofs)

    def go(t, ind):
        if isinstance(t, str):
            return [f"{ind}exact {t}"]
        if len(t) == 1:
            return go(t[0], ind)
        ref = "?_"
        for _ in range(len(t) - 1):
            ref = f"(add_nonneg {ref} ?_)"
        lines = [f"{ind}refine {ref}"]
        for u in t:
            sub = go(u, ind + "  ")
            sub[0] = ind + "· " + sub[0][len(ind) + 2:]
            lines.extend(sub)
        return lines
    return "\n".join(go(tree, indent))


def pos_proof(v):
    """proof text of 0 <= a + b r (the literal lean_q2(v)), from hr, hlo, hhi; v > 0 in Q(sqrt 2)."""
    v = q2(v)
    if v.b == 0:
        return "(by norm_num)"
    if v.a == 0:
        return "(mul_nonneg (by norm_num) hr.le)"
    return "(SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num))"


def slack_proof(kind, i, j, n, w):
    if kind == "f":
        if i == "u":
            h = f"hFu {j}"
        elif j == "u":
            h = f"hFu' {i}"
        else:
            h = f"hF {i} {j}"
    else:
        nn = "(by norm_num)"
        if i == "u":
            h = f"hHu {j} {nn} {nn}"
        else:
            h = f"hH {i} {j} {nn} {nn} {nn} {nn}"
    return f"(mul_nonneg {pos_proof(w)} (sub_nonneg.mpr ({h})))"


def slack_lean(kind, i, j):
    def X(p):
        return "xs" if p == "u" else f"x {p}"

    def Gv(p):
        return "gs" if p == "u" else f"g {p}"

    def Fv(p):
        return "fs" if p == "u" else f"fv {p}"

    def Hv(p):
        return "hs" if p == "u" else f"hv {p}"
    if kind == "f":
        return f"({Fv(i)} - ({Fv(j)} + ⟪{Gv(j)}, {X(i)} - {X(j)}⟫ + 1 / 2 * ‖{Gv(j)} - {Gv(i)}‖ ^ 2))"
    return f"({Hv(i)} - ({Hv(j)} + ⟪s {j}, {X(i)} - {X(j)}⟫))"


def pot_lean(th, M, m):
    args = " ".join(lean_q2(v) for v in [th, M[0][0], M[0][1], M[0][2], M[1][1], M[1][2], M[2][2]])
    return (f"SilverE.chainPot {args} (fv {m} + hv {m} - (fs + hs)) (x {m} - xs) (g {m} + s {m}) "
            f"(g {m} - gs)")


class Bounds:
    """collects coefficients a + b r that must be > 0; picks rational lo < sqrt 2 < hi."""

    def __init__(self):
        self.ab = []

    def need(self, v):
        v = q2(v)
        assert v.sign() > 0, "nonpositive weight"
        self.ab.append((v.a, v.b))

    def choose(self):
        p0, q0, p1, q1 = 1, 1, 3, 2
        for _ in range(400):
            c0, c1 = Fr(p0, q0), Fr(p1, q1)
            lo, hi = min(c0, c1), max(c0, c1)
            assert lo * lo < 2 < hi * hi
            if all(a + b * lo > 0 and a + b * hi > 0 for a, b in self.ab):
                return lo, hi
            p0, q0, p1, q1 = p1, q1, 2 * p1 + p0, 2 * q1 + q0
        raise SystemExit("bounds: some coefficient is not positive")


HYPS = """    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ {n} → 1 ≤ j → j ≤ {n} → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ {n} → hv j + ⟪s j, xs - x j⟫ ≤ hs)"""


def e_hyp(ch, i):
    """hypothesis text  s (i+1) = c_i • (x i - x (i+1)) - g i."""
    return f"s {i + 1} = {lean_q2(ch.cinv[i])} • (x {i} - x {i + 1}) - g {i}"


def mat_eq(A, B):
    return all(x_ == y_ for r1, r2 in zip(A, B) for x_, y_ in zip(r1, r2))


def emit_link(ch, j, nm, bounds, chunk_budget, log, split=False):
    lk = Link(ch, j)
    a, b = lk.a, lk.b
    out = []
    G = lk.lhs()
    if any(not v.iszero() for v in G.l.values()):
        raise SystemExit(f"link {j}: function values do not cancel")
    RX = reduced_matrix(G, lk.X)
    mults = [(k, v) for k, v in ch.mult[j].items() if not v.iszero()]
    for _, v in mults:
        bounds.need(v)
    rhs = GP()
    nw = None
    if lk.first:
        al = ch.steps[0]
        W = al * (2 - al)
        ell = vadd(vadd(lk.g[0], lk.g[1], -1), vscale(vadd(lk.g[1], lk.g["u"], -1), (2 - al).inv()))
        bounds.need(W)
        T = GP(); T.add_ip(ell, ell, W)
        if not mat_eq(reduced_matrix(T, lk.X), RX):
            raise SystemExit("link 0: residual is not the stated rank-one form")
        rhs.add_ip(ell, ell, W.pr())
        res_text = f"{lean_q2(W)} * ‖{vec_lean(ell)}‖ ^ 2"
    else:
        t, k1, k2 = lk.kernels()
        nX = len(lk.X)
        for kv in (t, k1, k2):
            for p in range(nX):
                if not sum((RX[p][q] * kv[lk.X[q]] for q in range(nX)), Q2()).iszero():
                    raise SystemExit(f"link {j}: kernel condition fails")
        dele = [("xs",), ("gs",), ("s", a)]
        keep = [p for p, at in enumerate(lk.X) if at not in dele]
        sig = ch.sigma
        wv = []
        for p in keep:
            at = lk.X[p]
            v = {at: Q2(1)}
            if not t[at].iszero():
                v[("xs",)] = -t[at]
            if not k1[at].iszero():
                v[("gs",)] = -(k1[at] / sig)
            if not k2[at].iszero():
                v[("s", a)] = -(k2[at] / sig)
            wv.append({kk: vv.pr() for kk, vv in v.items()})
        Rk = [[RX[p][q] for q in keep] for p in keep]
        m = len(keep)
        coef = {}
        for p in range(m):
            for q in range(p, m):
                c = Rk[p][q] if p == q else 2 * Rk[p][q]
                if not c.iszero():
                    coef[(p, q)] = c
        for (p, q), c in coef.items():
            rhs.add_ip(wv[p], wv[q], c.pr())
        wargs = " ".join(f"w{p}" for p in range(m))
        rdef_terms = [f"{lean_q2(c)} * ⟪w{p}, w{q}⟫" for (p, q), c in sorted(coef.items())]
        out.append(f"/-- Residual quadratic form of link {j} (`x_{a} → x_{b}`) in the kernel-free "
                   f"coordinates `w`. -/\nnoncomputable def silver{nm}_R{j} (r : ℝ) ({wargs} : E) : ℝ :=\n  "
                   + group_sum(rdef_terms, "\n  + "))
        Lh, Dh, E = psd_decomposition(Rk, log=log)
        out.append(emit_psd(nm, j, m, coef, Lh, Dh, E, bounds, chunk_budget))
        wtexts = [vec_lean(v) for v in wv]
        res_text = f"silver{nm}_R{j} r " + " ".join(f"({wt})" for wt in wtexts)
        nw = m
    def corr_of(A, B):
        d = GP(); d.add_gp(A); d.add_gp(B, -1); d.clean()
        if d.l:
            raise SystemExit("unexpected linear part in the correction")
        c = GP()
        for k, v in d.q.items():
            c.q[k] = v.div_r2m2()
        c.clean()
        t_ = gp_quad_lean(c)
        return (group_sum(t_, "\n          + ") if t_ else "0"), len(t_)
    split = split and nw is not None
    if split:
        # S_X: the residual written directly in the atoms (coefficients reduced mod r^2 - 2)
        SXgp = GP(); sx_terms = []
        nX = len(lk.X)
        for p in range(nX):
            for q in range(p, nX):
                c = RX[p][q] if p == q else 2 * RX[p][q]
                if c.iszero():
                    continue
                SXgp.add_ip({lk.X[p]: Pr.const(1)}, {lk.X[q]: Pr.const(1)}, c.pr())
                sx_terms.append(f"{lean_q2(c)} * ⟪{atom_lean(lk.X[p])}, {atom_lean(lk.X[q])}⟫")
        SX = "(" + group_sum(sx_terms, "\n        + ") + ")"
        corrA_text, nA = corr_of(rhs, SXgp)
        corr_text, ncorr = corr_of(G, SXgp)
        out.append(f"""set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- Link {j}: the residual form in the coordinates `w`, expanded in the atoms. -/
theorem silver{nm}_link{j}_res {{x g s : ℕ → E}} {{xs gs : E}} {{r : ℝ}} :
    {res_text}
      = {SX}
      + (r ^ 2 - 2) * ({corrA_text}) := by
  simp only [silver{nm}_R{j}]
  gram_expand
  ring""")
        res_in_key = SX
    else:
        corr_text, ncorr = corr_of(G, rhs)
        res_in_key = res_text
    corr_terms = [None] * ncorr
    Va = "‖x 0 - xs‖ ^ 2" if lk.first else pot_lean(*ch.pots[j], a)
    Vb = (f"{lean_q2(4 * ch.S)} * (fv {b} + hv {b} - (fs + hs))" if lk.last
          else pot_lean(*ch.pots[j + 1], b))
    ehyps = "\n".join(f"    (e{i + 1} : {e_hyp(ch, i)})" for i in range(a, b))
    slack_terms = [f"{lean_q2(v)} * {slack_lean(*k)}" for k, v in mults]
    body = group_sum(slack_terms + [res_in_key]) + f"\n      + (r ^ 2 - 2) * ({corr_text})"
    unf = ["SilverE.chainPot"] + ([f"silver{nm}_R{j}"] if (not lk.first and not split) else []) + [f"e{i + 1}" for i in range(a, b)]
    nterms = len(slack_terms) + 1
    proofs = [slack_proof(*k, ch.n, v) for k, v in mults]
    if nw is not None:
        proofs.append(f"(silver{nm}_psd{j} hr hr2 " + " ".join("_" for _ in range(nw)) + ")")
    else:
        proofs.append(f"(mul_nonneg {pos_proof(W)} (sq_nonneg _))")
    closer = group_tactic(proofs)
    zero = "rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key"
    if split:
        zero = (f"have hA := silver{nm}_link{j}_res (x := x) (g := g) (s := s) (xs := xs) (gs := gs) (r := r)\n"
                f"  rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key hA\n"
                f"  rw [← hA] at key\n  clear hA")
    out.append(f"""set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Link {j} of the chain** (`x_{a} → x_{b}`, {b - a} step{'s' if b - a > 1 else ''}, {len(mults)} interpolation multipliers). -/
theorem silver{nm}_link{j} {{x g s : ℕ → E}} {{xs gs : E}} {{fv hv : ℕ → ℝ}} {{fs hs r : ℝ}}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
{HYPS.format(n=ch.n)}
{ehyps} :
    {Vb} ≤ {Va} := by
  obtain ⟨hlo, hhi⟩ := silver{nm}_bounds hr hr2
  have key : {Va} - {Vb}
      = {body} := by
    simp only [{', '.join(unf)}]
    gram_expand
    ring
  {zero}
  rw [← sub_nonneg, key]
  clear key
{closer}""")
    log(f"  link {j}: {len(mults)} multipliers, correction terms {len(corr_terms)}")
    return "\n\n".join(out)


def emit_psd(nm, j, m, coef, Lh, Dh, E, bounds, budget):
    """chunk lemmas + PSD lemma for the residual form of link j; checks every identity exactly."""
    wargs = " ".join(f"w{p}" for p in range(m))
    W = [{("w", p): Pr.const(1)} for p in range(m)]
    ells = []
    for k in range(m):
        ells.append({("w", p): Pr.const(Lh[p][k]) for p in range(k, m) if Lh[p][k] != 0})
    chunks, cur, size = [], [], 0
    for k in range(m):
        sz = len(ells[k]) ** 2
        if cur and size + sz > budget:
            chunks.append(cur); cur, size = [], 0
        cur.append(k); size += sz
    if cur:
        chunks.append(cur)
    out = []
    total = GP()
    sq_texts = []
    for t, C in enumerate(chunks):
        Gc = GP()
        for k in C:
            Gc.add_ip(ells[k], ells[k], Pr.const(Dh[k]))
        Gc.clean()
        total.add_gp(Gc)
        sq = "(" + " + ".join(f"({frac(Dh[k])} : ℝ) * ‖{vec_lean(ells[k])}‖ ^ 2" for k in C) + ")"
        sq_texts.append(sq)
        gtxt = group_sum(gp_quad_lean(Gc))
        out.append(f"""set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
theorem silver{nm}_psd{j}_c{t} ({wargs} : E) :
    {sq}
      = {gtxt} := by
  gram_expand
  ring""")
    et = []
    epf = []
    for p in range(m):
        dsum = E[p][p]
        for q in range(m):
            if q != p and not E[p][q].iszero():
                dsum = dsum - (E[p][q] if E[p][q].sign() > 0 else -E[p][q])
        assert dsum.sign() >= 0
        if not dsum.iszero():
            bounds.need(dsum)
            et.append(f"{lean_q2(dsum)} * ‖w{p}‖ ^ 2")
            epf.append(f"(mul_nonneg {pos_proof(dsum)} (sq_nonneg _))")
            total.add_ip(W[p], W[p], dsum.pr())
    for p in range(m):
        for q in range(p + 1, m):
            e = E[p][q]
            if e.iszero():
                continue
            if e.sign() > 0:
                wgt = e; sgn = "+"; vv = vadd(W[p], W[q])
            else:
                wgt = -e; sgn = "-"; vv = vadd(W[p], W[q], -1)
            bounds.need(wgt)
            et.append(f"{lean_q2(wgt)} * ‖w{p} {sgn} w{q}‖ ^ 2")
            epf.append(f"(mul_nonneg {pos_proof(wgt)} (sq_nonneg _))")
            total.add_ip(vv, vv, wgt.pr())
    lhs = GP()
    for (p, q), c in coef.items():
        lhs.add_ip(W[p], W[q], c.pr())
    d = GP(); d.add_gp(lhs); d.add_gp(total, -1); d.clean()
    if d.q or d.l:
        raise SystemExit(f"PSD identity of link {j} fails")
    for k in range(m):
        assert Dh[k] > 0
    rws = ", ".join(f"silver{nm}_psd{j}_c{t} {wargs}" for t in range(len(chunks)))
    allterms = sq_texts + et
    body = group_sum(allterms)
    out.append(f"""set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- The residual form of link {j} is positive semidefinite: {m} rounded `LDLᵀ` squares plus a
diagonally dominant remainder written as {len(et)} weighted squares. -/
theorem silver{nm}_psd{j} {{r : ℝ}} (hr : 0 < r) (hr2 : r ^ 2 = 2) ({wargs} : E) :
    0 ≤ silver{nm}_R{j} r {wargs} := by
  obtain ⟨hlo, hhi⟩ := silver{nm}_bounds hr hr2
  have key : silver{nm}_R{j} r {wargs}
      = {body} := by
    rw [{rws}]
    simp only [silver{nm}_R{j}]
    gram_expand
    ring
  rw [key]
  clear key
{group_tactic(["(by positivity)"] * len(sq_texts) + epf)}""")
    return "\n\n".join(out)


# ------------------------------------------------------------------------------------------
# File templates
# ------------------------------------------------------------------------------------------
def lean_q2_sqrt(v):
    return lean_q2(v).replace(" * r)", " * Real.sqrt 2)")


# stepsize classes: v = nu_2(t);  value written as a polynomial in r (reduced form)
STEP_TEXT = {0: "Real.sqrt 2", 1: "2", 2: "2 + Real.sqrt 2", 3: "4 + 2 * Real.sqrt 2", 4: "8 + 5 * Real.sqrt 2"}


def step_pr(v):
    val = R2 if v == 0 else Q2(1) + qpow(RHO, v - 1)
    return val.pr()


def common_text():
    inv_lemmas = []
    for v in range(5):
        al = step_pr(v)
        c = (R2 if v == 0 else Q2(1) + qpow(RHO, v - 1)).inv()
        Q = (al * c.pr() - 1).div_r2m2()
        inv_lemmas.append(f"""theorem silverStep_inv_{v} {{t : ℕ}} (ht : v2 t = {v}) :
    (silverStep t)⁻¹ = {lean_q2_sqrt(c)} := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v{v} ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination {lean_pr(Q).replace('* r', '* Real.sqrt 2')} * h2""")
    return COMMON.replace("@INV_LEMMAS@", "\n\n".join(inv_lemmas))


COMMON = r"""namespace SilverE

/-! ### The silver schedule -/

/-- `v2Aux k t` is the 2-adic valuation of `t`, computed with fuel `k` (structural recursion, so
that concrete values are checked by `decide`). -/
def v2Aux : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, t => if t ≠ 0 ∧ t % 2 = 0 then v2Aux k (t / 2) + 1 else 0

/-- The 2-adic valuation `ν₂(t)` of `t ≥ 1` (fuel `t` is enough, see `v2_spec`). -/
def v2 (t : ℕ) : ℕ := v2Aux t t

theorem v2Aux_spec : ∀ (k t : ℕ), 0 < t → t ≤ k →
    2 ^ v2Aux k t ∣ t ∧ ¬ 2 ^ (v2Aux k t + 1) ∣ t
  | 0, t, h0, ht => by omega
  | k + 1, t, h0, ht => by
    rw [v2Aux]
    split_ifs with hc
    · obtain ⟨m, rfl⟩ : ∃ m, t = 2 * m := ⟨t / 2, by omega⟩
      rw [show 2 * m / 2 = m by omega]
      obtain ⟨h1, h2⟩ := v2Aux_spec k m (by omega) (by omega)
      refine ⟨?_, fun hd => h2 ?_⟩
      · rw [pow_succ, mul_comm]
        exact mul_dvd_mul_left 2 h1
      · rw [pow_succ, mul_comm] at hd
        exact Nat.dvd_of_mul_dvd_mul_left two_pos hd
    · refine ⟨by simp, ?_⟩
      intro hd
      rw [zero_add, pow_one] at hd
      omega

/-- `v2 t` is the exponent of `2` in `t ≥ 1`: `2 ^ v2 t ∣ t` and `¬ 2 ^ (v2 t + 1) ∣ t`. -/
theorem v2_spec {t : ℕ} (ht : 0 < t) : 2 ^ v2 t ∣ t ∧ ¬ 2 ^ (v2 t + 1) ∣ t :=
  v2Aux_spec t t ht le_rfl

/-- **Silver stepsize** `π_t` (`t ≥ 1`, `L = 1`): `√2` if `t` is odd, otherwise `1 + ρ ^ (ν₂(t) - 1)`
with `ρ = 1 + √2`.  The first `2^K - 1` values form the silver schedule `π^(K)`:
`√2, 2, √2, 2 + √2, √2, 2, √2, 1 + ρ², …`. -/
noncomputable def silverStep (t : ℕ) : ℝ :=
  if v2 t = 0 then Real.sqrt 2 else 1 + (1 + Real.sqrt 2) ^ (v2 t - 1)

theorem silverStep_pos (t : ℕ) : 0 < silverStep t := by
  unfold silverStep
  split_ifs
  · exact Real.sqrt_pos.mpr two_pos
  · positivity

theorem silverStep_v0 {t : ℕ} (ht : v2 t = 0) : silverStep t = Real.sqrt 2 := by
  rw [silverStep, ht, if_pos rfl]

theorem silverStep_v1 {t : ℕ} (ht : v2 t = 1) : silverStep t = 2 := by
  rw [silverStep, ht, if_neg (by norm_num), show (1 : ℕ) - 1 = 0 from rfl, pow_zero]
  norm_num

theorem silverStep_v2 {t : ℕ} (ht : v2 t = 2) : silverStep t = 2 + Real.sqrt 2 := by
  rw [silverStep, ht, if_neg (by norm_num), show (2 : ℕ) - 1 = 1 from rfl, pow_one]
  ring

theorem silverStep_v3 {t : ℕ} (ht : v2 t = 3) : silverStep t = 4 + 2 * Real.sqrt 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep, ht, if_neg (by norm_num), show (3 : ℕ) - 1 = 2 from rfl]
  linear_combination h2

theorem silverStep_v4 {t : ℕ} (ht : v2 t = 4) : silverStep t = 8 + 5 * Real.sqrt 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep, ht, if_neg (by norm_num), show (4 : ℕ) - 1 = 3 from rfl]
  linear_combination (Real.sqrt 2 + 3) * h2

/-! Inverse stepsizes, in the form used by the certificates. -/

@INV_LEMMAS@

/-! ### Potentials and `√2` bounds -/

/-- Chain potential `θ·(F - F_u) + M[d, q, b]` with `M` symmetric, given by its upper triangle. -/
noncomputable def chainPot {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (θ m00 m01 m02 m11 m12 m22 Fgap : ℝ) (d q b : E) : ℝ :=
  θ * Fgap + m00 * ‖d‖ ^ 2 + 2 * m01 * ⟪d, q⟫ + 2 * m02 * ⟪d, b⟫ + m11 * ‖q‖ ^ 2
    + 2 * m12 * ⟪q, b⟫ + m22 * ‖b‖ ^ 2

/-- Rational bounds for a positive square root of `2`. -/
theorem sqrt_two_between {r lo hi : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (hlo0 : 0 ≤ lo)
    (hlo : lo * lo < 2) (hhi0 : 0 ≤ hi) (hhi : 2 < hi * hi) : lo < r ∧ r < hi := by
  have h2 : r * r = 2 := by rw [← hr2]; ring
  constructor
  · by_contra hc
    rw [not_lt] at hc
    have h3 : r * r ≤ lo * lo := mul_le_mul hc hc hr.le hlo0
    linarith
  · by_contra hc
    rw [not_lt] at hc
    have h3 : hi * hi ≤ r * r := mul_le_mul hc hc hhi0 hr.le
    linarith

/-- A function `a + b r` that is nonnegative at both ends of an interval containing `r` is
nonnegative at `r` (used to check the sign of the certificate coefficients). -/
theorem lin_nonneg {a b lo hi r : ℝ} (hlo : lo < r) (hhi : r < hi)
    (h1 : 0 ≤ a + b * lo) (h2 : 0 ≤ a + b * hi) : 0 ≤ a + b * r := by
  rcases le_total 0 b with hb | hb
  · linarith [mul_le_mul_of_nonneg_left hlo.le hb]
  · linarith [mul_le_mul_of_nonpos_left hhi.le hb]

/-! ### Lower-bound instance for an arbitrary schedule -/

/-- For positive stepsizes `α 1, …, α n` with sum `S > 0` and `R > 0`: on `ℝ`, with `f = 0`,
`h = b|·|`, `b = R/(2S)` and `x₀ = R`, every proximal gradient step subtracts `α_t b`
(soft thresholding on the positive side) and `x_n = R/2`. -/
theorem seq_lower {α : ℕ → ℝ} {n : ℕ} {R S : ℝ} (hα : ∀ t, 0 < α t)
    (hS : ∑ t ∈ Finset.range n, α (t + 1) = S) (hSpos : 0 < S) (hR : 0 < R) :
    ∃ x : ℕ → ℝ, x 0 = R ∧ x n = R / 2 ∧
      ∀ i, i < n → IsProxWithin (fun y : ℝ => R / (2 * S) * |y|) univ (α (i + 1))
        (x i - α (i + 1) • (0 : ℝ)) (x (i + 1)) := by
  have hS0 : S ≠ 0 := hSpos.ne'
  have hb0 : 0 ≤ R / (2 * S) := by positivity
  have hbS : R / (2 * S) * S = R / 2 := by field_simp
  refine ⟨fun i => R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1), by simp, ?_, ?_⟩
  · show R - R / (2 * S) * ∑ t ∈ Finset.range n, α (t + 1) = R / 2
    rw [hS, hbS]
    ring
  · intro i hi
    have hle : ∑ t ∈ Finset.range (i + 1), α (t + 1) ≤ S := by
      rw [← hS]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr (by omega))
        (fun t _ _ => (hα (t + 1)).le)
    rw [Finset.sum_range_succ] at hle
    have hm := mul_le_mul_of_nonneg_left hle hb0
    have hz : α (i + 1) * (R / (2 * S)) ≤ R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) := by
      nlinarith
    have key := Silver3.isProx_mul_abs hb0 (hα (i + 1)) hz
    have e : R - R / (2 * S) * ∑ t ∈ Finset.range (i + 1), α (t + 1)
        = R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) - α (i + 1) * (R / (2 * S)) := by
      rw [Finset.sum_range_succ]
      ring
    show IsProxWithin (fun y : ℝ => R / (2 * S) * |y|) univ (α (i + 1))
      (R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) - α (i + 1) • (0 : ℝ))
      (R - R / (2 * S) * ∑ t ∈ Finset.range (i + 1), α (t + 1))
    rw [smul_zero, sub_zero, e]
    exact key

end SilverE"""


def sched_lemmas(ch, nm):
    """per-t value lemmas + list + sum"""
    n, K = ch.n, ch.K
    lines = []
    lst = ", ".join(STEP_TEXT[v2(t)] for t in range(1, n + 1))
    vals = " ".join(f"(SilverE.silverStep_v{v2(t)} (by decide : SilverE.v2 {t} = {v2(t)}))"
                    for t in range(1, n + 1))
    S = sum((step_pr(v2(t)) for t in range(1, n + 1)), Pr())
    rhoK = Pr({0: 1, 1: 1})
    p = Pr.const(1)
    for _ in range(K):
        p = p * rhoK
    Q = (S - (p - 1)).div_r2m2()
    Q4 = (pr(4) * (p - 1) - (4 * ch.S).pr()).div_r2m2()
    simps = ", ".join(f"SilverE.silverStep_v{v2(t)} (by decide : SilverE.v2 {t} = {v2(t)})"
                      for t in range(1, n + 1))
    return f"""/-- The {n} stepsizes of the silver schedule `π^({K})`, listed. -/
theorem silver{nm}_steps :
    (List.range {n}).map (fun i => SilverE.silverStep (i + 1)) = [{lst}] := by
  simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons,
    List.map_nil, List.cons_append, Nat.reduceAdd]
  rw [{simps}]

/-- Total length of the schedule: `∑ π_t = ρ^{K} - 1`. -/
theorem silver{nm}_sum_steps :
    ∑ t ∈ Finset.range {n}, SilverE.silverStep (t + 1) = (1 + Real.sqrt 2) ^ {K} - 1 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.reduceAdd]
  rw [{simps}]
  linear_combination {lean_pr(Q).replace('* r', '* Real.sqrt 2')} * h2

/-- `4 (ρ^{K} - 1)` in the form used by the certificate. -/
theorem silver{nm}_const : 4 * ((1 + Real.sqrt 2) ^ {K} - 1) = {lean_q2_sqrt(4 * ch.S)} := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  linear_combination {lean_pr(Q4).replace('* r', '* Real.sqrt 2')} * h2"""


def chain_text(ch, nm):
    n, K = ch.n, ch.K
    ehyps = "\n".join(f"    (e{i + 1} : {e_hyp(ch, i)})" for i in range(n))

    def call(j):
        a, b = ch.cps[j], ch.cps[j + 1]
        es = " ".join(f"e{i + 1}" for i in range(a, b))
        return f"(silver{nm}_link{j} hr hr2 hF hFu hFu' hH hHu {es})"
    term = call(0)
    for j in range(1, K):
        term = f"{call(j)}.trans\n    ({term})"
    return f"""/-- **The chain, algebraic form** (`r` plays the role of `√2`):
`4 S (F_{n} - F_u) ≤ ‖x₀ - u‖²` with `S = ρ^{K} - 1`, from the interpolation inequalities only. -/
theorem silver{nm}_chain {{x g s : ℕ → E}} {{xs gs : E}} {{fv hv : ℕ → ℝ}} {{fs hs r : ℝ}}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
{HYPS.format(n=n)}
{ehyps} :
    {lean_q2(4 * ch.S)} * (fv {n} + hv {n} - (fs + hs)) ≤ ‖x 0 - xs‖ ^ 2 :=
  {term}"""


def function_level_text(ch, nm):
    n, K = ch.n, ch.K
    es = []
    for i in range(n):
        t = i + 1
        es.append(f"""  have e{t} : s {t} = {lean_q2_sqrt(ch.cinv[i])} • (x {i} - x {t}) - f' (x {i}) := by
    show (SilverE.silverStep {t})⁻¹ • (x {i} - x {t}) - f' (x {i}) = _
    rw [SilverE.silverStep_inv_{v2(t)} (t := {t}) (by decide)]""")
    enames = " ".join(f"e{t}" for t in range(1, n + 1))
    return FUNC.replace("@N@", str(n)).replace("@K@", str(K)).replace("@ES@", "\n".join(es)) \
        .replace("@ENAMES@", enames).replace("@S4@", lean_q2_sqrt(4 * ch.S))


FUNC = r"""section FunctionLevel@N@

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **@N@-step silver schedule, upper bound** (`L = 1`, any real inner product space, any comparison
point `xs ∈ D`): if `f` is convex with 1-Lipschitz gradient, `h` is convex on `D`, and
`x₁, …, x_@N@` are the proximal gradient iterates with the silver stepsizes `π_1, …, π_@N@`, then
`F(x_@N@) - F(xs) ≤ ‖x₀ - xs‖² / (4(ρ^@K@ - 1))`, `ρ = 1 + √2`. -/
theorem silver@N@_rate_prox {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp : ∀ i, i < @N@ → IsProxWithin h D (SilverE.silverStep (i + 1))
      (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) :
    f (x @N@) + h (x @N@) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1)) := by
  have hr : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hst : ∀ i, i < @N@ → IsProxGradStep f' h D (SilverE.silverStep (i + 1)) (x i) (x (i + 1)) :=
    fun i hi => isProxGradStep_of_prox (SilverE.silverStep_pos (i + 1)).ne' hh (hp i hi)
  have I : ∀ y z : E, f y + ⟪f' y, z - y⟫ + 1 / 2 * ‖f' y - f' z‖ ^ 2 ≤ f z := by
    intro y z
    have := smooth_convex_interp one_pos hconv hf hL y z
    rw [mul_one] at this
    exact this
  set s : ℕ → E := fun j => (SilverE.silverStep j)⁻¹ • (x (j - 1) - x j) - f' (x (j - 1)) with hsdef
  have hH : ∀ i j : ℕ, 1 ≤ i → i ≤ @N@ → 1 ≤ j → j ≤ @N@ → h (x j) + ⟪s j, x i - x j⟫ ≤ h (x i) := by
    intro i j hi1 hi2 hj1 hj2
    obtain ⟨i', rfl⟩ : ∃ i', i = i' + 1 := ⟨i - 1, by omega⟩
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    exact (hst j' (by omega)).2 (x (i' + 1)) (hst i' (by omega)).1
  have hHu : ∀ j : ℕ, 1 ≤ j → j ≤ @N@ → h (x j) + ⟪s j, xs - x j⟫ ≤ h xs := by
    intro j hj1 hj2
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    exact (hst j' (by omega)).2 xs hxs
@ES@
  have key := silver@N@_chain (x := x) (g := fun i => f' (x i)) (s := s) (fv := fun i => f (x i))
    (hv := fun i => h (x i)) (xs := xs) (gs := f' xs) (fs := f xs) (hs := h xs) hr hr2
    (fun i j => I (x j) (x i)) (fun j => I (x j) xs) (fun i => I xs (x i)) hH hHu @ENAMES@
  have hpos : (0 : ℝ) < @S4@ := by positivity
  beta_reduce at key
  rw [silver@N@_const, le_div_iff₀ hpos]
  linarith

/-- The same bound with the genuine minimiser (as in `silver7_exact`). -/
theorem silver@N@_upper_bound {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : ∀ i, i < @N@ → IsProxWithin h D (SilverE.silverStep (i + 1))
      (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) :
    f (x @N@) + h (x @N@) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1)) :=
  silver@N@_rate_prox hconv hf hL hh hmin.1 hp

/-- **@N@-step silver, upper bound for general `L > 0`** (stepsizes `π_t / L`, any comparison
point `xs ∈ D`). -/
theorem silver@N@_rate_prox_general_L {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    {L : ℝ} (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp : ∀ i, i < @N@ → IsProxWithin h D (SilverE.silverStep (i + 1) / L)
      (x i - (SilverE.silverStep (i + 1) / L) • f' (x i)) (x (i + 1))) :
    f (x @N@) + h (x @N@) - (f xs + h xs)
      ≤ L * ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1)) := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hlip : GradLipschitz (fun z => L⁻¹ • f' z) 1 := by
    have := scale_gradLipschitz hLi hL
    rwa [inv_mul_cancel₀ hLpos.ne'] at this
  have key := silver@N@_rate_prox (scale_convexOn hLi hconv)
    (fun z => scale_hasGradAt L⁻¹ (hf z)) hlip (scale_convexOn hLi hh) hxs
    (fun i hi => scale_isProxWithin hLi (SilverE.silverStep_pos (i + 1))
      (div_eq_mul_inv _ _).symm (hp i hi))
  have e : L⁻¹ * f (x @N@) + L⁻¹ * h (x @N@) - (L⁻¹ * f xs + L⁻¹ * h xs)
      = L⁻¹ * (f (x @N@) + h (x @N@) - (f xs + h xs)) := by ring
  rw [e, inv_mul_le_iff₀ hLpos] at key
  rw [mul_div_assoc]
  exact key

end FunctionLevel@N@

/-! ### Lower bound and exact value -/

/-- **Lower-bound instance for the @N@-step silver schedule.**  For every `R > 0` there is a
one-dimensional instance (`f = 0`, `h = b|·|`, `b = R/(2(ρ^@K@ - 1))`, `x₀ = R`, `x_* = 0` a genuine
minimiser, `h` finite everywhere) satisfying every hypothesis of `silver@N@_rate_prox`, with
`‖x₀ - x_*‖ = R` and `F(x_@N@) - F(x_*) = R² / (4(ρ^@K@ - 1))`. -/
theorem silver@N@_lower_instance {R : ℝ} (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      (∀ i, i < @N@ → IsProxWithin h univ (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) ∧
      ‖x 0 - xs‖ = R ∧
      f (x @N@) + h (x @N@) - (f xs + h xs) = R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1)) := by
  have hS := silver@N@_sum_steps
  have hSpos : 0 < (1 + Real.sqrt 2) ^ @K@ - 1 := by
    rw [← hS]
    exact Finset.sum_pos (fun t _ => SilverE.silverStep_pos _) ⟨0, by simp⟩
  have hS0 : (1 + Real.sqrt 2) ^ @K@ - 1 ≠ 0 := hSpos.ne'
  obtain ⟨x, hx0, hxn, hprox⟩ := SilverE.seq_lower (α := SilverE.silverStep)
    (fun t => SilverE.silverStep_pos t) hS hSpos hR
  have hb0 : 0 ≤ R / (2 * ((1 + Real.sqrt 2) ^ @K@ - 1)) := by positivity
  refine ⟨fun _ => 0, fun y => R / (2 * ((1 + Real.sqrt 2) ^ @K@ - 1)) * |y|, fun _ => 0, x, 0,
    convexOn_const 0 convex_univ, Silver3.hasGradAt_zero, ?_, Silver3.convexOn_mul_abs hb0, ?_,
    hprox, ?_, ?_⟩
  · intro y z
    simp
  · refine ⟨mem_univ _, fun y _ => ?_⟩
    have : 0 ≤ R / (2 * ((1 + Real.sqrt 2) ^ @K@ - 1)) * |y| := mul_nonneg hb0 (abs_nonneg y)
    simpa using this
  · rw [hx0]
    simp [abs_of_pos hR]
  · rw [hxn]
    have hR2 : |R / 2| = R / 2 := abs_of_pos (by linarith)
    simp only [hR2, abs_zero, mul_zero, add_zero, zero_add, sub_zero]
    field_simp
    ring

/-- **The constant of the @N@-step silver bound cannot be improved.** -/
theorem silver@N@_constant_optimal (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
      ConvexOn ℝ univ f → (∀ z, HasGradAt f (f' z) z) → GradLipschitz f' 1 →
      ConvexOn ℝ univ h → IsMinimizerWithin f h univ xs →
      (∀ i, i < @N@ → IsProxWithin h univ (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) →
      f (x @N@) + h (x @N@) - (f xs + h xs) ≤ c * ‖x 0 - xs‖ ^ 2) :
    1 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1)) ≤ c := by
  obtain ⟨f, h, f', x, xs, h1, h2, h3, h4, h5, hp, hn, hg⟩ := silver@N@_lower_instance one_pos
  have := hc f h f' x xs h1 h2 h3 h4 h5 hp
  rw [hg, hn] at this
  simpa using this

/-- **Exact worst-case constant of the @N@-step silver schedule, `L = 1`.**
1. Upper bound in every real inner product space, for every comparison point `xs ∈ D`.
2. Attainment on `E = ℝ` for every `R > 0`. -/
theorem silver@N@_exact :
    (∀ (E : Type) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
      (f h : E → ℝ) (f' : E → E) (D : Set E) (x : ℕ → E) (xs : E),
      ConvexOn ℝ univ f → (∀ z, HasGradAt f (f' z) z) → GradLipschitz f' 1 →
      ConvexOn ℝ D h → xs ∈ D →
      (∀ i, i < @N@ → IsProxWithin h D (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) →
      f (x @N@) + h (x @N@) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1))) ∧
    (∀ R : ℝ, 0 < R →
      ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
        ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' 1 ∧
        ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
        (∀ i, i < @N@ → IsProxWithin h univ (SilverE.silverStep (i + 1))
          (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) ∧
        ‖x 0 - xs‖ = R ∧
        f (x @N@) + h (x @N@) - (f xs + h xs) = R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1))) :=
  ⟨fun _ _ _ _ _ _ _ _ _ hconv hf hL hh hxs hp => silver@N@_rate_prox hconv hf hL hh hxs hp,
    fun _ hR => silver@N@_lower_instance hR⟩

/-- The set of @N@-step silver gaps over one-dimensional finite-valued `L`-instances (stepsizes
`π_t / L`, `xs` a minimiser) with `‖x₀ - x_*‖ = R`. -/
def silver@N@GapSetL (L R : ℝ) : Set ℝ :=
  {v | ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
    ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' L ∧
    ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
    (∀ i, i < @N@ → IsProxWithin h univ (SilverE.silverStep (i + 1) / L)
      (x i - (SilverE.silverStep (i + 1) / L) • f' (x i)) (x (i + 1))) ∧
    ‖x 0 - xs‖ = R ∧ f (x @N@) + h (x @N@) - (f xs + h xs) = v}

/-- **@N@-step silver, exact value for general `L > 0` (real line)**: the worst gap is
`L R² / (4(ρ^@K@ - 1))`.  (The upper bound holds in every real inner product space:
`silver@N@_rate_prox_general_L`.) -/
theorem silver@N@_exact_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    IsGreatest (silver@N@GapSetL L R) (L * R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ @K@ - 1))) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨f, h, f', x, xs, c1, c2, c3, c4, c5, hp, hn, hg⟩ := silver@N@_lower_instance hR
    refine ⟨fun z => L * f z, fun z => L * h z, fun z => L • f' z, x, xs,
      scale_convexOn hL c1, fun z => scale_hasGradAt L (c2 z), ?_, scale_convexOn hL c4,
      scale_isMinimizerWithin hL c5,
      fun i hi => scale_isProxWithin hL (div_pos (SilverE.silverStep_pos (i + 1)) hL)
        (div_mul_cancel₀ _ hL.ne') (hp i hi), hn, ?_⟩
    · have := scale_gradLipschitz hL c3
      rwa [mul_one] at this
    · show L * f (x @N@) + L * h (x @N@) - (L * f xs + L * h xs) = _
      rw [mul_div_assoc, ← hg]
      ring
  · rintro v ⟨f, h, f', x, xs, c1, c2, c3, c4, c5, hp, hn, rfl⟩
    have := silver@N@_rate_prox_general_L hL c1 c2 c3 c4 c5.1 hp
    rwa [hn] at this"""


HEADER = r"""@IMPORT@

/-!
# Proximal gradient descent with the silver schedule `π^(@K@)` (@N@ steps): exact constant

**This whole file is written by `verify/silverE_to_lean.py` (certificate part computed from
`certificates/silverE_chain_k@K@.json`, the rest a fixed template kept in the same script).
Do not edit by hand; rerun the script.**

Statement (`L = 1`; Proposition "silver schedules with 15 and 31 steps" of the paper, `k = @K@`):
for `f` convex with 1-Lipschitz gradient, `h` convex on `D`, and every comparison point `xs ∈ D`,
`F(x_@N@) - F(xs) ≤ ‖x₀ - xs‖² / (4(ρ^@K@ - 1))`, `ρ = 1 + √2`, and the constant is attained.

Proof: the potential chain `‖x₀ - u‖² ≥ Φ₁(x₁) ≥ Φ₂(x₃) ≥ … ≥ 4(ρ^@K@ - 1)(F(x_@N@) - F(u))`.
Each link `silver@N@_link j` is an identity
`Φ_j - Φ_{j+1} = Σ λ·(interpolation slack) + R_j(w) + (r² - 2)·(correction)`,
with `λ ≥ 0` (checked by `norm_num` at rational bounds `lo < r < hi` of `r = √2`, via
`SilverE.lin_nonneg`), and
`R_j` a quadratic form in kernel-free coordinates `w` that is proved positive semidefinite in
`silver@N@_psd j` (rounded `LDLᵀ` squares with rational weights plus a diagonally dominant remainder
written as weighted squares `‖w_p ± w_q‖²`).  All identities are polynomial identities in `r`
and the Gram entries, proved by `gram_expand; ring`.

Conventions: `x i`, `g i = ∇f(x i)`, `s i` (the prox subgradient at `x i`), `fv i = f(x i)`,
`hv i = h(x i)`; `xs, gs, fs, hs` refer to the comparison point.  No inequality with a subgradient
at `xs`, and no value `h(x₀)`, is used.
-/

set_option linter.style.longLine false
set_option linter.unusedVariables false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates
"""


def generate(ch, log=print, chunk_budget=3000, standalone=False, split_min=10 ** 9):
    nm = str(ch.n)
    bounds = Bounds()
    parts = []
    for j in range(ch.K):
        parts.append(emit_link(ch, j, nm, bounds, chunk_budget, log,
                               split=len(ch.mult[j]) >= split_min))
    lo, hi = bounds.choose()
    log(f"  sqrt 2 bounds: {lo} < r < {hi}")
    btxt = f"""/-- Rational bounds for `r = √2`, tight enough to decide the sign of every coefficient below. -/
theorem silver{nm}_bounds {{r : ℝ}} (hr : 0 < r) (hr2 : r ^ 2 = 2) :
    ({frac(lo)} : ℝ) < r ∧ r < ({frac(hi)} : ℝ) :=
  SilverE.sqrt_two_between hr hr2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)"""
    common = (ch.K == 4) or standalone
    imp = ("import ProxExactRates.Silver7Lower" if common else "import ProxExactRates.CertSilver15")
    head = HEADER.replace("@IMPORT@", imp).replace("@K@", str(ch.K)).replace("@N@", nm)
    body = [head]
    if common:
        body.append(common_text())
    body.append(sched_lemmas(ch, nm))
    body.append("section Certificate" + nm + "\n\nvariable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]")
    body.append(btxt)
    body.extend(parts)
    body.append(chain_text(ch, nm))
    body.append("end Certificate" + nm)
    body.append(function_level_text(ch, nm))
    body.append("end ProxExactRates\n")
    return "\n\n".join(body)


def main():
    args = sys.argv[1:]
    K = int(args[0])
    jpath = DEF_JSON.format(K=K)
    if "--json" in args:
        jpath = args[args.index("--json") + 1]
    ch = Chain(jpath)
    if "--analyze" in args:
        analyze(ch)
        return 0
    budget = 3000
    if "--chunk" in args:
        budget = int(args[args.index("--chunk") + 1])
    out = DEF_OUT.format(n=ch.n)
    if "--out" in args:
        out = args[args.index("--out") + 1]
    print(f"K = {K}, n = {ch.n}, certificate {jpath}")
    split_min = 10 ** 9
    if "--split" in args:
        split_min = int(args[args.index("--split") + 1])
    text = generate(ch, chunk_budget=budget, standalone="--standalone" in args, split_min=split_min)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {out} ({len(text.splitlines())} lines, {len(text.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
