"""Exact verifier for the chain certificates of the silver schedules with 15 and 31 steps
(Proposition "silver schedules with 15 and 31 steps" of the paper; appendix "The silver schedules
with 15 and 31 steps: chain certificates").

Usage (from the repository root):
    python verify/silverE_verify.py                                       (all published chain
                                                                           certificates, k = 2..5)
    python verify/silverE_verify.py certificates/silverE_chain_k4.json   (one file)
Prints PASS / FAIL per check.  k = 4, 5 (15 and 31 steps) are the certificates used in the
paper; k = 2, 3 (3 and 7 steps) are chain certificates obtained by the same construction, which
differ from the certificates used for the three- and seven-step results and are not used in
any proof of the paper.

Statement certified (L = 1, K levels, n = 2^K - 1 steps of the silver schedule):
    F(x_n) - F(u) <= |x_0 - u|^2 / (4 S_K),   S_K = rho^K - 1,  for every u in dom h,
through the chain of inequalities
    |x_0-u|^2 >= Phi_1(x_1) >= Phi_2(x_3) >= ... >= Phi_{K-1}(x_{2^{K-1}-1}) >= 4 S_K (F_n - F_u),
    Phi_j = theta_j (F - F_u) + M_j[d, q, b],   d = x - u, q = g + s, b = g - g_u
(g = grad f(x), s = the prox subgradient of h at x, g_u = grad f(u)).

Each link "V_a >= V_b" over the steps a..b-1 is certified by an identity
    V_a - V_b = sum_l lam_l Q_l + R(vectors),   lam_l >= 0,
with Q_l interpolation inequalities among x_a..x_b and u
    Qf_ij = f_i - f_j - <g_j, x_i - x_j> - |g_i - g_j|^2 / 2      (i, j in {a..b, u})
    Qh_ij = h_i - h_j - <s_j, x_i - x_j>                          (j in {max(a,1)..b}, i in the same set or u)
and R a positive semidefinite quadratic form in the segment's vectors
    D = x_a - u, g_a..g_b, g_u, s_a (if a >= 1), s_{a+1}..s_b.
PSD is checked exactly:  R k1 = R k2 = 0 for the two kernel vectors (affine equality instances)
and the principal block of R obtained by deleting the coordinates (g_u, s_b) has an exact LDL^T
factorisation with strictly positive pivots.  (Every vector is a vector supported off (g_u, s_b)
plus a combination of k1, k2, since k1, k2 restricted to (g_u, s_b) are (sigma,0), (0,sigma).)

All arithmetic is exact in Q(sqrt 2) (pairs of Python Fractions).  No floating point is used
for any decision.
"""
import json, os, sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cert_paths  # noqa: E402  (location of certificates/)


class Q2:
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        o = _c(o); return Q2(self.a + o.a, self.b + o.b)
    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        o = _c(o); return Q2(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return _c(o) - self

    def __mul__(self, o):
        o = _c(o)
        if self.b == 0 and o.b == 0:
            return Q2(self.a * o.a)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)
    __rmul__ = __mul__

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * _c(o).inv()

    def iszero(self):
        return self.a == 0 and self.b == 0

    def __eq__(self, o):
        o = _c(o); return self.a == o.a and self.b == o.b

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

    def tolist(self):
        return [str(self.a), str(self.b)]

    @staticmethod
    def fromlist(l):
        return Q2(Fr(l[0]), Fr(l[1]))


def _c(o):
    return o if isinstance(o, Q2) else Q2(o)


R2 = Q2(0, 1)
RHO = Q2(1, 1)
ZERO = Q2(0)


def qpow(x, k):
    r = Q2(1)
    for _ in range(k):
        r = r * x
    return r


def silver(K):
    out = []
    for t in range(1, 2 ** K):
        v = 0
        while t % 2 == 0:
            t //= 2; v += 1
        out.append(R2 if v == 0 else Q2(1) + qpow(RHO, v - 1))
    return out


class Segment:
    """Exact data of the segment x_a -> x_b of a schedule (global step list `steps`)."""

    def __init__(self, steps, a, b, sigma):
        self.a, self.b = a, b
        names = ["D"] + [f"g{i}" for i in range(a, b + 1)] + ["gu"]
        names += [f"s{i}" for i in range(max(a, 1), b + 1)]
        self.names = names
        self.r = r = len(names)
        idx = {nm: i for i, nm in enumerate(names)}
        self.idx = idx

        def unit(nm):
            v = [ZERO] * r; v[idx[nm]] = Q2(1); return v
        self.g = {i: unit(f"g{i}") for i in range(a, b + 1)}
        self.g["u"] = unit("gu")
        self.s = {i: unit(f"s{i}") for i in range(max(a, 1), b + 1)}
        self.x = {"u": [ZERO] * r, a: unit("D")}
        for i in range(a, b):
            w = [p + q for p, q in zip(self.g[i], self.s[i + 1])]
            self.x[i + 1] = [p - steps[i] * q for p, q in zip(self.x[i], w)]
        # function values: f_a..f_b, h_{max(a,1)}..h_b   (f_u = h_u = 0)
        self.fnames = [f"f{i}" for i in range(a, b + 1)] + [f"h{i}" for i in range(max(a, 1), b + 1)]
        self.fidx = {nm: i for i, nm in enumerate(self.fnames)}
        # kernel vectors
        Sa = sum(steps[:a], ZERO)
        xa = Q2(1) - sigma * Sa
        k1 = [ZERO] * r; k2 = [ZERO] * r
        k1[idx["D"]] = xa; k2[idx["D"]] = xa
        for nm in names:
            if nm.startswith("g"):
                k1[idx[nm]] = sigma
            elif nm.startswith("s"):
                k2[idx[nm]] = sigma
        self.kern = (k1, k2)
        self.keep = [i for i, nm in enumerate(names) if nm not in ("gu", f"s{b}")]

    # quadratic forms as dense r x r lists
    def zero(self):
        return [[ZERO] * self.r for _ in range(self.r)]

    def add_outer(self, M, u, v, c):
        """M += c * (u v^T + v u^T)/2"""
        h = c * Q2(Fr(1, 2))
        nzu = [(i, ui) for i, ui in enumerate(u) if not ui.iszero()]
        nzv = [(j, vj) for j, vj in enumerate(v) if not vj.iszero()]
        for i, ui in nzu:
            for j, vj in nzv:
                t = h * ui * vj
                M[i][j] = M[i][j] + t
                M[j][i] = M[j][i] + t

    def lin(self):
        return [ZERO] * len(self.fnames)

    def Q(self, kind, i, j):
        """(lin, A) of the interpolation quantity Q^kind_{ij} >= 0."""
        lin = self.lin(); A = self.zero()
        pre = "f" if kind == "f" else "h"
        if i != "u":
            lin[self.fidx[f"{pre}{i}"]] = lin[self.fidx[f"{pre}{i}"]] + 1
        if j != "u":
            lin[self.fidx[f"{pre}{j}"]] = lin[self.fidx[f"{pre}{j}"]] - 1
        dx = [p - q for p, q in zip(self.x[i], self.x[j])]
        if kind == "f":
            self.add_outer(A, self.g[j], dx, Q2(-1))
            gd = [p - q for p, q in zip(self.g[i], self.g[j])]
            self.add_outer(A, gd, gd, Q2(Fr(-1, 2)))
        else:
            if j == "u":
                raise ValueError("Qh_{i,u} is not allowed (no subgradient at u)")
            if i != "u" and i == 0:
                raise ValueError("h(x_0) is not used")
            self.add_outer(A, self.s[j], dx, Q2(-1))
        return lin, A

    def potential(self, t, theta, M):
        """theta (F_t - F_u) + M[d, q, b] at the point t (t >= 1)."""
        lin = self.lin(); A = self.zero()
        lin[self.fidx[f"f{t}"]] = theta
        lin[self.fidx[f"h{t}"]] = theta
        vecs = [self.x[t], [p + q for p, q in zip(self.g[t], self.s[t])],
                [p - q for p, q in zip(self.g[t], self.g["u"])]]
        for p in range(3):
            for q in range(3):
                if not M[p][q].iszero():
                    self.add_outer(A, vecs[p], vecs[q], M[p][q])
        return lin, A

    def start(self):
        lin = self.lin(); A = self.zero()
        self.add_outer(A, self.x[0], self.x[0], Q2(1))
        return lin, A

    def final(self, c):
        lin = self.lin(); A = self.zero()
        lin[self.fidx[f"f{self.b}"]] = c
        lin[self.fidx[f"h{self.b}"]] = c
        return lin, A


def ldl_positive(A):
    """True iff the symmetric Q2 matrix A is positive definite (exact LDL^T, no pivoting)."""
    n = len(A)
    A = [row[:] for row in A]
    for k in range(n):
        p = A[k][k]
        if p.sign() <= 0:
            return False, k
        pi = p.inv()
        for i in range(k + 1, n):
            f = A[i][k]
            if f.iszero():
                continue
            fi = f * pi
            for j in range(i, n):
                A[i][j] = A[i][j] - fi * A[k][j]
                A[j][i] = A[i][j]
    return True, n


def residual(seg, Va, Vb, mult):
    """(lin, R) of  Va - Vb - sum lam Q."""
    lin = [p - q for p, q in zip(Va[0], Vb[0])]
    R = [[p - q for p, q in zip(ra, rb)] for ra, rb in zip(Va[1], Vb[1])]
    for (kind, i, j), lam in mult.items():
        l, A = seg.Q(kind, i, j)
        lin = [p - lam * q for p, q in zip(lin, l)]
        for p in range(seg.r):
            Ap = A[p]; Rp = R[p]
            for q in range(seg.r):
                if not Ap[q].iszero():
                    Rp[q] = Rp[q] - lam * Ap[q]
    return lin, R


def check_segment(seg, Va, Vb, mult, log):
    ok = True
    neg = [k for k, v in mult.items() if v.sign() < 0]
    log(f"    multipliers >= 0 ({len(mult)}): {'PASS' if not neg else 'FAIL ' + str(neg[:3])}")
    ok &= not neg
    lin, R = residual(seg, Va, Vb, mult)
    z = all(v.iszero() for v in lin)
    log(f"    function values cancel: {'PASS' if z else 'FAIL'}")
    ok &= z
    sym = all(R[p][q] == R[q][p] for p in range(seg.r) for q in range(p))
    kz = all(sum((R[p][q] * k[q] for q in range(seg.r)), ZERO).iszero() for k in seg.kern for p in range(seg.r))
    log(f"    residual symmetric, R k1 = R k2 = 0: {'PASS' if (sym and kz) else 'FAIL'}")
    ok &= sym and kz
    sub = [[R[p][q] for q in seg.keep] for p in seg.keep]
    pd, k = ldl_positive(sub)
    log(f"    principal block ({len(seg.keep)}x{len(seg.keep)}) positive definite (exact LDL): {'PASS' if pd else 'FAIL at pivot ' + str(k)}")
    ok &= pd
    return ok


def parse_key(s):
    kind, i, j = s.split(",")
    return (kind, i if i == "u" else int(i), j if j == "u" else int(j))


def verify(path, log=print):
    cert = json.load(open(path))
    K = cert["K"]
    steps = silver(K); n = len(steps)
    S = sum(steps, ZERO)
    okS = (S == qpow(RHO, K) - 1)
    sigma = Q2(1) / (2 * S)
    log(f"K = {K}, n = {n}, S = rho^K - 1: {'PASS' if okS else 'FAIL'}")
    ok = okS
    cps = [0] + [2 ** j - 1 for j in range(1, K + 1)]
    pots = {int(j): (Q2.fromlist(p["theta"]), [[Q2.fromlist(e) for e in row] for row in p["M"]])
            for j, p in cert["potentials"].items()}
    for j, (th, M) in pots.items():
        ok &= all(M[p][q] == M[q][p] for p in range(3) for q in range(3))
    # Phi_1 must be the one-step potential 2 sqrt2 (F-F_u) + |d|^2 + 2|q|^2 - |b|^2
    if K >= 2:
        th, M = pots[1]
        e1 = (th == 2 * R2 and M[0][0] == 1 and M[1][1] == 2 and M[2][2] == -1
              and all(M[p][q].iszero() for p in range(3) for q in range(3) if p != q))
        log(f"Phi_1 is the one-step potential diag(1,2,-1), theta = 2 sqrt2: {'PASS' if e1 else 'FAIL'}")
        ok &= e1
    for j in range(K):
        a, b = cps[j], cps[j + 1]
        seg = Segment(steps, a, b, sigma)
        Va = seg.start() if j == 0 else seg.potential(a, *pots[j])
        Vb = seg.final(4 * S) if j == K - 1 else seg.potential(b, *pots[j + 1])
        mult = {parse_key(k): Q2.fromlist(v) for k, v in cert["segments"][str(j)].items()}
        bad = [k for k in mult if any(p != "u" and not (a <= p <= b) for p in k[1:])]
        ok &= not bad
        log(f"  link {j}: x_{a} -> x_{b}  ({b - a} steps, {seg.r} vectors)")
        if j == 0 and K >= 2:
            # one-step identity: residual is the rank-one form alpha(2-alpha)|g_0 - g_1 + (g_1-g_u)/(2-alpha)|^2
            al = steps[0]
            lin, R = residual(seg, Va, Vb, mult)
            w = [p - q for p, q in zip(seg.g[0], seg.g[1])]
            bb = [(p - q) / (2 - al) for p, q in zip(seg.g[1], seg.g["u"])]
            w = [p + q for p, q in zip(w, bb)]
            T = seg.zero(); seg.add_outer(T, w, w, al * (2 - al))
            e = (all(v.iszero() for v in lin) and all(R[p][q] == T[p][q] for p in range(seg.r) for q in range(seg.r))
                 and all(v.sign() >= 0 for v in mult.values()) and (al * (2 - al)).sign() > 0)
            log(f"    one-step identity (residual = alpha(2-alpha)|delta + b/(2-alpha)|^2): {'PASS' if e else 'FAIL'}")
            ok &= e
        else:
            ok &= check_segment(seg, Va, Vb, mult, log)
    log(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    paths = sys.argv[1:] or [cert_paths.cert("silverE_chain_k%d.json" % k) for k in (2, 3, 4, 5)]
    res = [verify(p) for p in paths]
    sys.exit(0 if all(res) else 1)
