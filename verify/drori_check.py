"""Check of Drori (PhD thesis, 2014), Section 2.8: Theorem 2.7 / Corollary 2.8 / Theorem 2.9.

Projected gradient method  y_i = x_{i-1} - (h_{i-1}/L) f'(x_{i-1}),  x_i = P_C(y_i),  claimed bound
    f(x_N) - f(x_*) <= L ||x_0 - x_*||^2 / (4 sum_k h_k)
under the stepsize condition   a_{i+1} h_{i+1} / (2 a_i + b_i) <= 1   for every i.

What this script does (L = 1, R = 1 throughout):
  Part A  Drori's dual point, built literally from the thesis formulas (matrices A_i, B_i, C_i, D_i, E):
          linear constraints, the claimed sum-of-squares identity (symbolic for N = 1, 2, 3, 4; numeric for
          random schedules), PSD of S-hat versus the stepsize condition (the condition turns out to be
          sufficient but NOT necessary for S-hat >= 0), and the simplification
          condition  <=>  h_i <= 1 + u_i/u_{i+1},  u_i = P_i/(2S - P_i).
  Part F  Feasibility region of Drori's dual point (S-hat PSD), strictly larger than the condition
          stated in Theorem 2.7: exact rational PSD tests, random sampling, PEP, two-step scan.
  Part B  The same multipliers in the proximal setting: balance of the h-values (so that the
          certificate bounds F(x_N) - F(x_*) for a general convex h and any x_0).
  Part C  Condition (5) of Condat-Richtarik (arXiv:2611.32428) versus Drori's condition:
          examples, random sampling for N = 2..6.
  Part D  PEP values (floating point SDP, three variants: general prox h; h = indicator;
          h = indicator and x_0 in C) on schedules of interest.
  Part E  Our schedules (one step, silver 3 and 7, two-step pairs) against Drori's condition;
          the Bok-Altschuler A.2 instance versus Theorem 2.9.

Numerical output is evidence, not proof.  Written from scratch; no third-party PEP code.
Usage:  python verify/drori_check.py [--no-pep] [--no-sym]      (needs numpy, sympy, cvxpy)
"""
import sys
import itertools
import numpy as np

RHO = 1 + np.sqrt(2)
TOL = 1e-9


# ----------------------------------------------------------------------------- conditions
def drori_multipliers(h):
    """a_0..a_N (a_0 = 0, a_N with h_N := 1), b_0..b_{N-1}, c_0..c_{N-1}, d_0..d_N, e.  Thesis p.37."""
    h = list(h)
    N = len(h)
    S = sum(h)
    P = [sum(h[:i]) for i in range(N + 1)]
    hx = h + [1]                       # h_N arbitrary ("not actually used")
    a = [0] + [P[i] / (hx[i] * (2 * S - P[i])) for i in range(1, N + 1)]
    b = []
    for i in range(N):
        if i == N - 1:
            b.append(1 / h[N - 1] - a[N - 1])          # thesis: b_{N-1} = 1/h_{N-1} - a_{N-1}
        elif i == 0:
            b.append(h[1] / h[0] * a[1])               # thesis: b_0 = (h_1/h_0) a_1
        else:
            b.append(h[i + 1] / h[i] * a[i + 1] - a[i])
    c = [P[i + 1] / (2 * S - P[i]) for i in range(N)]
    d = [c[0]] + [c[i] - c[i - 1] for i in range(1, N)] + [1 - c[N - 1]]
    e = 1 / (4 * S)
    return a, b, c, d, e, hx


def drori_ratio(h):
    """max_i a_{i+1} h_{i+1} / (2 a_i + b_i), i = 0..N-1  (<= 1 means Theorem 2.7 applies)."""
    a, b, c, d, e, hx = drori_multipliers(h)
    N = len(h)
    return max(a[i + 1] * hx[i + 1] / (2 * a[i] + b[i]) for i in range(N))


def drori_simplified(h):
    """max_i h_i / (1 + u_i/u_{i+1}),  u_i = P_i/(2S - P_i)."""
    N = len(h)
    S = sum(h)
    u = [sum(h[:i]) / (2 * S - sum(h[:i])) for i in range(N + 1)]
    return max(h[i] / (1 + u[i] / u[i + 1]) for i in range(N))


def cr_value(h):
    """max_t  h_t + h_t/(2 S_t),  S_t = sum_{j>=t} h_j  (<= 2 means admissible, condition (5), L=1)."""
    N = len(h)
    return max(h[t] + h[t] / (2 * sum(h[t:])) for t in range(N))


def silver(k):
    out = []
    for t in range(1, 2 ** k):
        v = 0
        while t % 2 == 0:
            t //= 2
            v += 1
        out.append(1 + RHO ** (v - 1))
    return out


# ----------------------------------------------------------------------------- Part A
def drori_matrices(h, lib=np):
    """A_i (i=1..N-1), B_i, C_i (i=0..N-1), D_i (i=0..N), E as in the thesis p.36.
    Basis xi = (xi_0..xi_N, psi_0..psi_N, xi_*, psi_*)   [x_0..x_N, g_0..g_N, x_*, g_*]."""
    N = len(h)
    n = 2 * N + 4
    # NOTE: the thesis writes "(2N+2) x (2N+2)" and u_* = e_{2N+1}, v_* = e_{2N+2}; with N+1 points and
    # N+1 gradients plus x_*, g_* the size must be 2N+4.  We use 2N+4 (off-by-one in the thesis text).
    if lib is np:
        I = np.eye(n)
        outer = np.outer
        sym = lambda M: (M + M.T) / 2
    else:
        I = lib.eye(n)
        outer = lambda p, q: p.T * q if False else (p.reshape(n, 1) * q.reshape(1, n))
        sym = lambda M: (M + M.T) / 2
    row = (lambda i: I[i]) if lib is np else (lambda i: I[:, i])
    u = [row(i) for i in range(N + 1)]
    v = [row(N + 1 + i) for i in range(N + 1)]
    us, vs = row(2 * N + 2), row(2 * N + 3)
    A = {i: sym(outer(u[i] - u[i + 1], u[i] - u[i + 1]) - h[i] * outer(v[i], u[i] - u[i + 1]))
         for i in range(0, N)}        # i = 0 included for convenience; its multiplier a_0 is 0
    B = {i: sym(outer(u[i] - u[i + 1], us - u[i + 1]) - h[i] * outer(v[i], us - u[i + 1]))
         for i in range(N)}
    half = 0.5 if lib is np else lib.Rational(1, 2)
    C = {i: sym(half * outer(v[i + 1] - v[i], v[i + 1] - v[i]) + outer(v[i + 1], u[i] - u[i + 1]))
         for i in range(N)}
    D = {i: sym(half * outer(v[i] - vs, v[i] - vs) + outer(v[i], us - u[i])) for i in range(N + 1)}
    E = outer(u[0] - us, u[0] - us)
    return A, B, C, D, E


def drori_S(h):
    a, b, c, d, e, hx = drori_multipliers(h)
    N = len(h)
    A, B, C, D, E = drori_matrices(h)
    S = e * E
    for i in range(1, N):
        S = S + a[i] * A[i]
    for i in range(N):
        S = S + b[i] * B[i] + c[i] * C[i]
    for i in range(N + 1):
        S = S + d[i] * D[i]
    return S


def drori_identity_rhs(h, xi):
    """Right-hand side of the thesis identity (p.38) evaluated at the vector xi (numeric)."""
    a, b, c, d, e, hx = drori_multipliers(h)
    N = len(h)
    x = xi[:N + 1]
    p = xi[N + 1:2 * N + 2]
    xs, ps = xi[2 * N + 2], xi[2 * N + 3]
    tot = 0.0
    for i in range(N):
        ah = a[i + 1] * hx[i + 1]
        q = 2 * a[i] + b[i]
        lin = (x[i] - ah / c[i] * x[i + 1] - ah / q * p[i] + ah / q * p[i + 1]
               + ah * (c[i] - a[i] * hx[i]) / c[i] * xs)
        # NOTE: the thesis prints the xi_* coefficient as  + a_{i+1}h_{i+1}(c_i - a_i h_i)/c_i ; see below
        tot += c[i] * q / (2 * ah) * lin ** 2 + c[i] / 2 * (1 - ah / q) * (p[i] - p[i + 1]) ** 2
    for i in range(N + 1):
        tot += 0.5 * d[i] * (p[i] - ps) ** 2
    return tot


def part_A(do_sym=True):
    print("=" * 100)
    print("PART A  Drori's dual point (thesis p.37-38), built literally")
    rng = np.random.default_rng(0)
    # A1: linear constraints and sign of multipliers; simplification of the condition
    worst_lin, worst_simpl, neg = 0.0, 0.0, 0
    for _ in range(2000):
        N = int(rng.integers(1, 9))
        h = list(rng.uniform(0.05, 2.5, N))
        a, b, c, d, e, hx = drori_multipliers(h)
        lin = [c[0] - d[0]] + [c[i] - c[i - 1] - d[i] for i in range(1, N)] + [c[N - 1] + d[N] - 1]
        worst_lin = max(worst_lin, max(abs(t) for t in lin))
        neg += any(t < -1e-12 for t in a + b + c + d)
        r1, r2 = drori_ratio(h), drori_simplified(h)
        worst_simpl = max(worst_simpl, abs(r1 - r2) / max(1, r1))
    print(f"A1 linear dual constraints (2000 random schedules, N<=8): max |residual| = {worst_lin:.2e}")
    print(f"A2 multipliers a,b,c,d >= 0 for every positive schedule: violations = {neg}")
    print(f"A3 ratio a_(i+1)h_(i+1)/(2a_i+b_i) == h_i/(1+u_i/u_(i+1)): max rel. diff = {worst_simpl:.2e}")

    # A4: the printed identity, numerically
    worst_id = 0.0
    for _ in range(300):
        N = int(rng.integers(1, 7))
        h = list(rng.uniform(0.2, 1.9, N))
        S = drori_S(h)
        xi = rng.normal(size=2 * N + 4)
        lhs = xi @ S @ xi
        rhs = drori_identity_rhs(h, xi)
        worst_id = max(worst_id, abs(lhs - rhs) / max(1.0, abs(lhs)))
    print(f"A4 thesis identity xi^T S xi == sum of squares (300 random h, xi): max rel. residual = {worst_id:.2e}")

    # A5: PSD of S-hat versus the condition
    agree, total, mism = 0, 0, []
    for _ in range(3000):
        N = int(rng.integers(1, 8))
        h = list(rng.uniform(0.2, 2.2, N))
        if rng.random() < 0.5:
            h[0] = rng.uniform(0.2, 1.0)
        r = drori_ratio(h)
        if abs(r - 1) < 1e-6:
            continue
        lam = np.linalg.eigvalsh(drori_S(h)).min()
        psd = lam > -1e-10
        total += 1
        if psd == (r <= 1):
            agree += 1
        else:
            mism.append((h, r, lam))
    print(f"A5 [S-hat PSD] == [condition holds] on {total} random schedules: agree {agree}, disagree {len(mism)}")
    cond_not_psd = sum(1 for m in mism if m[1] <= 1)
    print(f"     condition holds but S-hat not PSD: {cond_not_psd}   (must be 0 if the identity is right)")
    print(f"     S-hat PSD although the condition fails: {len(mism) - cond_not_psd}   (see Part F)")
    for m in mism[:3]:
        print("     e.g.:", np.round(m[0], 4), f"ratio {m[1]:.4f}  min eig {m[2]:+.1e}")

    if do_sym:
        import sympy as sp
        for N in (1, 2, 3, 4):
            hs = sp.symbols(f"h0:{N}", positive=True)
            h = list(hs)
            S_ = sum(h)
            P = [sum(h[:i]) for i in range(N + 1)]
            hx = h + [sp.Integer(1)]
            a = [sp.Integer(0)] + [P[i] / (hx[i] * (2 * S_ - P[i])) for i in range(1, N + 1)]
            b = []
            for i in range(N):
                if i == N - 1:
                    b.append(1 / h[N - 1] - a[N - 1])
                elif i == 0:
                    b.append(h[1] / h[0] * a[1])
                else:
                    b.append(h[i + 1] / h[i] * a[i + 1] - a[i])
            c = [P[i + 1] / (2 * S_ - P[i]) for i in range(N)]
            d = [c[0]] + [c[i] - c[i - 1] for i in range(1, N)] + [1 - c[N - 1]]
            e = 1 / (4 * S_)
            x = sp.symbols(f"x0:{N + 1}")
            p = sp.symbols(f"p0:{N + 1}")
            xs, ps = sp.symbols("xs ps")
            half = sp.Rational(1, 2)
            lhs = e * (x[0] - xs) ** 2
            for i in range(1, N):
                lhs += a[i] * ((x[i] - x[i + 1]) ** 2 - h[i] * p[i] * (x[i] - x[i + 1]))
            for i in range(N):
                lhs += b[i] * ((x[i] - x[i + 1]) * (xs - x[i + 1]) - h[i] * p[i] * (xs - x[i + 1]))
                lhs += c[i] * (half * (p[i + 1] - p[i]) ** 2 + p[i + 1] * (x[i] - x[i + 1]))
            for i in range(N + 1):
                lhs += d[i] * (half * (p[i] - ps) ** 2 + p[i] * (xs - x[i]))
            rhs = 0
            for i in range(N):
                ah = a[i + 1] * hx[i + 1]
                q = 2 * a[i] + b[i]
                lin = (x[i] - ah / c[i] * x[i + 1] - ah / q * p[i] + ah / q * p[i + 1]
                       + ah * (c[i] - a[i] * hx[i]) / c[i] * xs)
                rhs += c[i] * q / (2 * ah) * lin ** 2 + c[i] / 2 * (1 - ah / q) * (p[i] - p[i + 1]) ** 2
            for i in range(N + 1):
                rhs += half * d[i] * (p[i] - ps) ** 2
            # both sides are quadratic forms in (x, p, xs, ps): compare all second derivatives exactly
            vs_ = list(x) + list(p) + [xs, ps]
            expr = lhs - rhs
            bad = 0
            for i1, v1 in enumerate(vs_):
                dv = sp.diff(expr, v1)
                for v2 in vs_[i1:]:
                    if sp.cancel(sp.together(sp.diff(dv, v2))) != 0:
                        bad += 1
            const = sp.cancel(sp.together(expr.subs({v: 0 for v in vs_})))
            ok = (bad == 0 and const == 0)
            print(f"A6 symbolic identity, N={N}, h_i free positive symbols: nonzero Hessian entries of lhs-rhs = {bad}"
                  f" of {len(vs_) * (len(vs_) + 1) // 2}   {'PASS' if ok else 'FAIL'}", flush=True)


# ----------------------------------------------------------------------------- Part B
def part_B():
    print("=" * 100)
    print("PART B  Do Drori's multipliers also balance the h-values of a general proximal term?")
    print("   Drori's A_i is h_i * [<s_(i+1), x_i - x_(i+1)> <= 0],  B_i is h_i * [<s_(i+1), x_* - x_(i+1)> <= 0],")
    print("   s_(i+1) = (y_(i+1) - x_(i+1))/h_i.  For a convex h these become")
    print("   h(x_i) - h(x_(i+1)) - <s_(i+1), x_i - x_(i+1)> >= 0  and  h(x_*) - h(x_(i+1)) - <s_(i+1), x_* - x_(i+1)> >= 0.")
    print("   Net coefficient of h(x_j) in  sum a_i h_i (.) + sum b_i h_i (.)  must be -1 at j=N, 0 for 1<=j<N, +1 at *.")
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(2000):
        N = int(rng.integers(1, 9))
        h = list(rng.uniform(0.05, 2.5, N))
        a, b, c, d, e, hx = drori_multipliers(h)
        coef = np.zeros(N + 2)          # h(x_0) .. h(x_N), h(x_*)
        for i in range(1, N):           # A_i, i = 1..N-1 (a_0 = 0: h(x_0) never enters)
            coef[i] += a[i] * h[i]
            coef[i + 1] -= a[i] * h[i]
        for i in range(N):
            coef[N + 1] += b[i] * h[i]
            coef[i + 1] -= b[i] * h[i]
        target = np.zeros(N + 2)
        target[N] = -1
        target[N + 1] = 1
        worst = max(worst, np.abs(coef - target).max())
    print(f"B1 balance residual over 2000 random schedules (N<=8): {worst:.2e}"
          f"   {'PASS' if worst < 1e-10 else 'FAIL'}")
    print("   => the same dual point certifies  F(x_N) - F(x_*) <= ||x_0-x_*||^2/(4 sum h)  for f + h, h convex,")
    print("      x_0 arbitrary (h(x_0) has coefficient 0), whenever S-hat is PSD.  (Algebraic remark; see Part D for PEP.)")


# ----------------------------------------------------------------------------- Part C
def part_C():
    print("=" * 100)
    print("PART C  Drori's condition versus condition (5) of arXiv:2611.32428")
    rows = [
        ("(1)", [1.0]),
        ("(1.2)", [1.2]),
        ("(1.5)", [1.5]),
        ("(1,1)", [1.0, 1.0]),
        ("(1,1.28)", [1.0, 1.28]),
        ("(1,1.3)", [1.0, 1.3]),
        ("(1.4,1.4)", [1.4, 1.4]),
        ("(1,1,1.41)", [1, 1, 1.41]),
        ("(1,1,1,1.5)", [1, 1, 1, 1.5]),
        ("(1,1,1,1,1.56)", [1, 1, 1, 1, 1.56]),
        ("(1,1,1,1,1.6)", [1, 1, 1, 1, 1.6]),
        ("(1,1,1,1,1,1.6)", [1, 1, 1, 1, 1, 1.6]),
        ("1 x20, 1.8", [1] * 20 + [1.8]),
        ("1 x20, 1.7, 1", [1] * 20 + [1.7, 1]),
        ("(1,1.5,1.5,1.5)", [1, 1.5, 1.5, 1.5]),
        ("(1.01,1,1,1)", [1.01, 1, 1, 1]),
        ("(6/5,9/5)", [1.2, 1.8]),
        ("(9/5,6/5)", [1.8, 1.2]),
        ("silver3", silver(2)),
        ("silver7", silver(3)),
        ("(2,sqrt2,sqrt2)", [2, np.sqrt(2), np.sqrt(2)]),
    ]
    print(f"{'schedule':<18}{'Drori ratio':>12}{'  D?':>5}{'CR (5) value':>14}{'  CR?':>6}")
    for name, h in rows:
        r, v = drori_ratio(h), cr_value(h)
        print(f"{name:<18}{r:>12.5f}{'yes' if r <= 1 + TOL else 'no':>5}{v:>14.5f}{'yes' if v <= 2 + TOL else 'no':>6}")
    rng = np.random.default_rng(2)
    print("random sampling, h_i ~ U(0.02, 2.2), 50000 schedules per N:")
    print(f"{'N':>3}{'D only':>10}{'CR only':>10}{'both':>10}{'neither':>10}")
    for N in range(1, 8):
        H = rng.uniform(0.02, 2.2, size=(50000, N))
        cnt = [0, 0, 0, 0]
        ex = None
        for h in H:
            D = drori_simplified(list(h)) <= 1
            Cc = cr_value(list(h)) <= 2
            cnt[0 if (D and not Cc) else 1 if (Cc and not D) else 2 if (D and Cc) else 3] += 1
            if D and not Cc and ex is None:
                ex = h
        print(f"{N:>3}{cnt[0]:>10}{cnt[1]:>10}{cnt[2]:>10}{cnt[3]:>10}"
              + (f"   first D-only sample: {np.round(ex, 3)}" if ex is not None else ""))
    print("largest last step allowed by Drori after P = sum of earlier steps: h <= (2-P+sqrt((P-2)^2+16P))/4")
    for P in (1, 2, 3, 4, 5, 10, 20, 100):
        print(f"   P={P:>4}: h_last <= {(2 - P + np.sqrt((P - 2) ** 2 + 16 * P)) / 4:.5f}   (CR: h_last <= 1.5)")


# ----------------------------------------------------------------------------- Part D
def pep(steps, mode="prox", solver="CLARABEL"):
    """Worst case of F(x_n) - F(x_*), ||x_0 - x_*|| <= 1, L = 1.
    mode = 'prox'      : h closed convex proper (general proximal term), x_0 arbitrary
           'proj'      : h = indicator of a closed convex set, x_0 arbitrary
           'proj_feas' : h = indicator, x_0 in C  (Drori's setting)
    Interpolation of an indicator: <s_j, x_i - x_j> <= 0 for all points x_i in C (h-values all 0).
    """
    import cvxpy as cp
    n = len(steps)
    dim = 1 + (n + 1) + 1 + n
    e = np.eye(dim)
    d = e[0]
    g = {i: e[1 + i] for i in range(n + 1)}
    g["*"] = e[n + 2]
    s = {i: e[n + 2 + i] for i in range(1, n + 1)}
    s["*"] = -g["*"]
    x = {"*": np.zeros(dim), 0: d}
    for i in range(n):
        x[i + 1] = x[i] - steps[i] * (g[i] + s[i + 1])
    G = cp.Variable((dim, dim), PSD=True)
    fv = cp.Variable(n + 1)
    f = {i: fv[i] for i in range(n + 1)}
    f["*"] = 0
    if mode == "prox":
        hv = cp.Variable(n)
        h = {i: hv[i - 1] for i in range(1, n + 1)}
    else:
        h = {i: 0 for i in range(1, n + 1)}
    h["*"] = 0

    def ip(u, v):
        return cp.sum(cp.multiply(np.outer(u, v), G))

    cons = []
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i != j:
                cons.append(f[i] >= f[j] + ip(g[j], x[i] - x[j]) + 0.5 * ip(g[i] - g[j], g[i] - g[j]))
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i != j:
                cons.append(h[i] >= h[j] + ip(s[j], x[i] - x[j]))
    if mode == "proj_feas":
        for j in hpts:                      # x_0 in C: it satisfies every supporting inequality
            cons.append(0 >= ip(s[j], x[0] - x[j]))
    cons.append(ip(d, d) <= 1)
    prob = cp.Problem(cp.Maximize(f[n] + h[n]), cons)
    prob.solve(solver=solver)
    return prob.value


def part_D():
    print("=" * 100)
    print("PART D  PEP values (CLARABEL, floating point).  rule = 1/(4 sum h).  rel = (pep - rule)/rule")
    print("        The one-dimensional instance of Thm 2.9 gives pep >= rule for every positive schedule.")
    rows = [
        ("(1)", [1.0]),
        ("(0.5,0.5,0.5)", [0.5] * 3),
        ("(1,1,1)", [1.0] * 3),
        ("(1,1.28)", [1.0, 1.28]),
        ("(1,1,1.41)", [1, 1, 1.41]),
        ("(0.7,1.1,0.9,1.3)", [0.7, 1.1, 0.9, 1.3]),
        ("(1,1,1,1.5)", [1, 1, 1, 1.5]),
        ("(1,1,1,1,1.56)", [1, 1, 1, 1, 1.56]),
        ("(1,1,1,1,1,1.6)", [1, 1, 1, 1, 1, 1.6]),
        ("1 x8, 1.7", [1] * 8 + [1.7]),
        ("1 x8, 1.6, 1", [1] * 8 + [1.6, 1]),
        ("(1,1,1,1,1.6)", [1, 1, 1, 1, 1.6]),
        ("(1,1,1,1,1.7)", [1, 1, 1, 1, 1.7]),
        ("(1,1,1,1,1.8)", [1, 1, 1, 1, 1.8]),
        ("(1,1,1,1,1.9)", [1, 1, 1, 1, 1.9]),
        ("(1.05,1,1,1)", [1.05, 1, 1, 1]),
        ("(1.2,1,1,1)", [1.2, 1, 1, 1]),
        ("(1.4,1.4)", [1.4, 1.4]),
        ("(6/5,9/5)", [1.2, 1.8]),
        ("(9/5,6/5)", [1.8, 1.2]),
        ("silver3", silver(2)),
        ("(1.2)", [1.2]),
        ("(1.6)", [1.6]),
    ]
    print(f"{'schedule':<20}{'D?':>4}{'CR?':>5}{'rule':>12}{'pep prox':>13}{'rel':>10}{'pep proj':>13}{'rel':>10}"
          f"{'pep proj,x0 in C':>18}{'rel':>10}")
    for name, hh in rows:
        D = drori_ratio(hh) <= 1 + TOL
        Cc = cr_value(hh) <= 2 + TOL
        rule = 1 / (4 * sum(hh))
        vals = [pep(hh, m) for m in ("prox", "proj", "proj_feas")]
        line = f"{name:<20}{'yes' if D else 'no':>4}{'yes' if Cc else 'no':>5}{rule:>12.8f}"
        for v, w in zip(vals, (13, 13, 18)):
            line += f"{v:>{w}.8f}{(v - rule) / rule:>+10.1e}"
        print(line)
    # random Drori-admissible schedules that violate (5)
    rng = np.random.default_rng(3)
    print("random schedules satisfying Drori's condition (N in 4..7); * = violates (5):")
    done, worst = 0, 0.0
    while done < 12:
        N = int(rng.integers(4, 8))
        hh = list(rng.uniform(0.3, 1.0, 1)) + list(rng.uniform(0.5, 1.95, N - 1))
        if drori_ratio(hh) > 1:
            continue
        if done < 8 and cr_value(hh) <= 2:
            continue
        rule = 1 / (4 * sum(hh))
        v1, v2 = pep(hh, "prox"), pep(hh, "proj")
        worst = max(worst, abs(v1 - rule) / rule, abs(v2 - rule) / rule)
        print(f"   {'*' if cr_value(hh) > 2 else ' '} {np.round(hh, 3)}  ratio={drori_ratio(hh):.3f} CR={cr_value(hh):.3f}"
              f"  rule={rule:.8f} prox rel={(v1 - rule) / rule:+.1e} proj rel={(v2 - rule) / rule:+.1e}")
        done += 1
    print(f"   max |rel| over these: {worst:.1e}")


# ----------------------------------------------------------------------------- Part E
def part_E():
    print("=" * 100)
    print("PART E  Our statements against Drori's condition")
    print("E1 one step: Drori's condition for N=1 is h_0 <= 1 exactly:")
    for al in (0.5, 1.0, 1.0001, 1.2, 1.5, 1.6, 1.9):
        print(f"     alpha={al}: ratio={drori_ratio([al]):.5f}  ->  {'covered' if drori_ratio([al]) <= 1 + TOL else 'NOT covered'}")
    print("E2 any schedule with first step > 1 violates the condition (i=0 term equals h_0):")
    rng = np.random.default_rng(4)
    bad = 0
    for _ in range(5000):
        N = int(rng.integers(1, 9))
        hh = list(rng.uniform(0.05, 2.2, N))
        a, b, c, d, e, hx = drori_multipliers(hh)
        bad += abs(a[1] * hx[1] / (2 * a[0] + b[0]) - hh[0]) > 1e-9
    print(f"     i=0 ratio == h_0 on 5000 random schedules: mismatches = {bad}")
    for name, hh in (("silver3 (sqrt2,2,sqrt2)", silver(2)), ("silver7", silver(3)), ("silver15", silver(4)),
                     ("(6/5,9/5)", [1.2, 1.8]), ("(9/5,6/5)", [1.8, 1.2])):
        a, b, c, d, e, hx = drori_multipliers(hh)
        per = [a[i + 1] * hx[i + 1] / (2 * a[i] + b[i]) for i in range(len(hh))]
        print(f"E3 {name:<24} per-step ratios {np.round(per, 4)}  -> {'covered' if max(per) <= 1 + TOL else 'NOT covered'}")
    print("E4 Bok-Altschuler A.2 instance: slope a = 1/(2(rho^k - 1)) versus Drori Thm 2.9: c = 1/(2 sum h)")
    for k in (1, 2, 3, 4, 5):
        hh = silver(k)
        cD = 1 / (2 * sum(hh))
        aBA = 1 / (2 * (RHO ** k - 1))
        # run the method on f = c x, C = [0, inf), x_0 = 1
        xx = 1.0
        for t in hh:
            xx = max(xx - t * cD, 0.0)
        print(f"     k={k}: sum h = {sum(hh):.10f}  rho^k-1 = {RHO ** k - 1:.10f}  c_Drori = {cD:.10f}  a_BA = {aBA:.10f}"
              f"  gap = {cD * xx:.10f}  1/(4rho^k-4) = {1 / (4 * RHO ** k - 4):.10f}")
    print("E5 Theorem 2.9 instance on arbitrary positive schedules (gap == 1/(4 sum h)):")
    worst = 0.0
    for _ in range(2000):
        N = int(rng.integers(1, 12))
        hh = rng.uniform(0.01, 5, N)
        cD = 1 / (2 * hh.sum())
        xx = 1.0
        for t in hh:
            xx = max(xx - t * cD, 0.0)
        worst = max(worst, abs(cD * xx - 1 / (4 * hh.sum())) * 4 * hh.sum())
    print(f"     max rel. deviation over 2000 random schedules: {worst:.2e}")


# ----------------------------------------------------------------------------- Part F
def exact_S(h):
    """S-hat in exact rational arithmetic (h given as Fractions)."""
    from fractions import Fraction as Fr
    N = len(h)
    n = 2 * N + 4
    S_ = sum(h)
    P = [sum(h[:i], Fr(0)) for i in range(N + 1)]
    hx = list(h) + [Fr(1)]
    a = [Fr(0)] + [P[i] / (hx[i] * (2 * S_ - P[i])) for i in range(1, N + 1)]
    b = []
    for i in range(N):
        if i == N - 1:
            b.append(1 / h[N - 1] - a[N - 1])
        elif i == 0:
            b.append(h[1] / h[0] * a[1])
        else:
            b.append(h[i + 1] / h[i] * a[i + 1] - a[i])
    c = [P[i + 1] / (2 * S_ - P[i]) for i in range(N)]
    d = [c[0]] + [c[i] - c[i - 1] for i in range(1, N)] + [1 - c[N - 1]]
    e = 1 / (4 * S_)
    M = [[Fr(0)] * n for _ in range(n)]

    def add(w, p, q):                    # w * sym(p q^T), p, q sparse dicts
        for i, pi in p.items():
            for j, qj in q.items():
                M[i][j] += w * pi * qj / 2
                M[j][i] += w * pi * qj / 2

    def vec(*pairs):
        out = {}
        for idx, val in pairs:
            out[idx] = out.get(idx, Fr(0)) + val
        return out
    U = lambda i: i
    V = lambda i: N + 1 + i
    us, vs = 2 * N + 2, 2 * N + 3
    add(e, vec((U(0), Fr(1)), (us, Fr(-1))), vec((U(0), Fr(1)), (us, Fr(-1))))
    for i in range(N):
        dx = vec((U(i), Fr(1)), (U(i + 1), Fr(-1)))
        ds = vec((us, Fr(1)), (U(i + 1), Fr(-1)))
        if i >= 1:
            add(a[i], dx, dx)
            add(-a[i] * h[i], vec((V(i), Fr(1))), dx)
        add(b[i], dx, ds)
        add(-b[i] * h[i], vec((V(i), Fr(1))), ds)
        dg = vec((V(i + 1), Fr(1)), (V(i), Fr(-1)))
        add(c[i] / 2, dg, dg)
        add(c[i], vec((V(i + 1), Fr(1))), dx)
    for i in range(N + 1):
        dg = vec((V(i), Fr(1)), (vs, Fr(-1)))
        add(d[i] / 2, dg, dg)
        add(d[i], vec((V(i), Fr(1))), vec((us, Fr(1)), (U(i), Fr(-1))))
    return M


def exact_psd(M):
    """Exact PSD test by symmetric elimination over Q.  Returns (is_psd, rank)."""
    n = len(M)
    M = [row[:] for row in M]
    rank = 0
    for k in range(n):
        if M[k][k] < 0:
            return False, rank
        if M[k][k] == 0:
            if any(M[k][j] != 0 for j in range(k + 1, n)):
                return False, rank
            continue
        rank += 1
        for i in range(k + 1, n):
            if M[i][k] != 0:
                fac = M[i][k] / M[k][k]
                for j in range(k, n):
                    M[i][j] -= fac * M[k][j]
        for i in range(k + 1, n):
            M[i][k] = 0
    return True, rank


def part_F(do_pep=True):
    from fractions import Fraction as Fr
    print("=" * 100)
    print("PART F  Where is Drori's dual point feasible (S-hat PSD)?  -- beyond the condition stated in Thm 2.7")
    me = lambda hh: np.linalg.eigvalsh(drori_S(hh)).min()
    a, b, c, d, e, hx = drori_multipliers([1.3])
    print(f"F1 N=1 multipliers at h=1.3: b_0*h_0={b[0] * 1.3:.4f} c_0={c[0]:.4f} d_0={d[0]:.4f} d_1={d[1]:.4f} e*4h={e * 4 * 1.3:.4f}")
    print("      (= lambda_01 = lambda_*0 = lambda_*1 = 1/2, mu_*1 = 1: the regime-1 multipliers of the one-step theorem)")
    lo, hi = 1.0, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if me([mid]) > -1e-12 else (lo, mid)
    print(f"   N=1: S-hat PSD iff h <= {lo:.6f}   (Drori states h <= 1; (5) gives 3/2)")
    # consistency of the exact builder with the numpy builder
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(50):
        N = int(rng.integers(1, 6))
        hq = [Fr(int(rng.integers(1, 40)), 20) for _ in range(N)]
        Mx = np.array([[float(t) for t in row] for row in exact_S(hq)])
        worst = max(worst, np.abs(Mx - drori_S([float(t) for t in hq])).max())
    print(f"F2 exact rational S-hat vs numpy S-hat (50 random rational schedules): max |diff| = {worst:.1e}")
    print("   exact rational PSD test of S-hat (symmetric elimination over Q):")
    for name, hh in (("(1)", [Fr(1)]), ("(3/2)", [Fr(3, 2)]), ("(151/100)", [Fr(151, 100)]),
                     ("(1,8/5)", [Fr(1), Fr(8, 5)]), ("(8/5,1)", [Fr(8, 5), Fr(1)]),
                     ("(7/5,7/5)", [Fr(7, 5), Fr(7, 5)]), ("(8/5,3/2)", [Fr(8, 5), Fr(3, 2)]),
                     ("(6/5,9/5)", [Fr(6, 5), Fr(9, 5)]), ("(9/5,6/5)", [Fr(9, 5), Fr(6, 5)]),
                     ("(1,1,1,1,39/25)", [Fr(1)] * 4 + [Fr(39, 25)]),
                     ("(1,1,1,1,8/5)", [Fr(1)] * 4 + [Fr(8, 5)]),
                     ("(1,1,1,1,19/10)", [Fr(1)] * 4 + [Fr(19, 10)]),
                     ("(2/5,9/10,8/5)", [Fr(2, 5), Fr(9, 10), Fr(8, 5)]),
                     ("(1/2,7/10,9/5,7/10)", [Fr(1, 2), Fr(7, 10), Fr(9, 5), Fr(7, 10)])):
        ok, rk = exact_psd(exact_S(hh))
        hf = [float(t) for t in hh]
        print(f"   {name:<22} S-hat PSD (exact): {str(ok):<6} rank {rk:>2}/{2 * len(hh) + 4}   float min eig {me(hf):+.2e}"
              f"   Drori cond: {'yes' if drori_ratio(hf) <= 1 + TOL else 'no':<4} (5): {'yes' if cr_value(hf) <= 2 + TOL else 'no'}")
    rng = np.random.default_rng(5)
    tab = {}
    for _ in range(30000):
        N = int(rng.integers(1, 8))
        hh = list(rng.uniform(0.02, 2.2, N))
        key = (bool(me(hh) > -1e-9), bool(drori_simplified(hh) <= 1), bool(cr_value(hh) <= 2))
        tab[key] = tab.get(key, 0) + 1
    print("F3 30000 random schedules (N in 1..7, h_i ~ U(0.02,2.2)); float test min eig > -1e-9:")
    print("   (S-hat PSD, Drori cond, (5)) : count")
    for k in sorted(tab, reverse=True):
        print(f"   {k} : {tab[k]}")
    if not do_pep:
        return
    print("F4 PEP on schedules where S-hat is PSD but neither stated condition holds, and on (5)-admissible ones where it is not:")
    for name, hh in (("(1,1.6)", [1, 1.6]), ("(1.6,1)", [1.6, 1.0]), ("(0.4,0.9,1.6)", [0.4, 0.9, 1.6]),
                     ("(0.5,0.7,1.8,0.7)", [0.5, 0.7, 1.8, 0.7]), ("(1,1,1,1,1.6)", [1, 1, 1, 1, 1.6]),
                     ("(1.6,1.5)", [1.6, 1.5]), ("(1.54,0.03,0.1)", [1.54, 0.03, 0.1])):
        rule = 1 / (4 * sum(hh))
        v1, v2 = pep(hh, "prox"), pep(hh, "proj_feas")
        print(f"   {name:<20} S-hat min eig {me(hh):+.1e}  Drori {'yes' if drori_ratio(hh) <= 1 + TOL else 'no':<4}"
              f"(5) {'yes' if cr_value(hh) <= 2 + TOL else 'no':<4} rule {rule:.8f}  prox rel {(v1 - rule) / rule:+.1e}"
              f"  proj(x0 in C) rel {(v2 - rule) / rule:+.1e}")
    print("F5 two steps (h0, h1): largest h1 for which each criterion holds")
    print("   (Drori cond, (5), S-hat PSD: 0.005 grid on (0, 2.2];  PEP sum rule, prox: 0.05 grid, rel < 1e-6)")
    print(f"   {'h0':>5}{'Drori cond':>12}{'(5)':>8}{'S-hat PSD':>11}{'interval':>9}{'PEP holds':>11}{'interval':>9}")
    grid = np.arange(0.005, 2.2001, 0.005)
    for h0 in (0.25, 0.5, 0.75, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8):
        Dm = max([t for t in grid if drori_ratio([h0, t]) <= 1 + TOL], default=float("nan"))
        Cm = max([t for t in grid if cr_value([h0, t]) <= 2 + TOL], default=float("nan"))
        ps = [me([h0, t]) > -1e-9 for t in grid]
        Pm = max([t for t, o in zip(grid, ps) if o], default=float("nan"))
        Pint = (sum(ps) == 0) or all(ps[:max(i for i, o in enumerate(ps) if o) + 1])
        coarse = np.arange(0.05, 2.2001, 0.05)
        hold = []
        for t in coarse:
            rule = 1 / (4 * (h0 + t))
            hold.append((pep([h0, t], "prox") - rule) / rule < 1e-6)
        if any(hold):
            last = max(i for i, o in enumerate(hold) if o)
            Em, Eint = coarse[last], all(hold[:last + 1])
            holes = [round(float(coarse[i]), 2) for i in range(last) if not hold[i]]
        else:
            Em, Eint, holes = float("nan"), True, []
        print(f"   {h0:>5.2f}{Dm:>12.3f}{Cm:>8.3f}{Pm:>11.3f}{str(Pint):>9}{Em:>11.2f}{str(Eint):>9}"
              + (f"   PEP fails at h1 = {holes}" if holes else ""))
    print("   (floating point, indicative only)")


if __name__ == "__main__":
    np.set_printoptions(linewidth=200)
    part_A(do_sym="--no-sym" not in sys.argv)
    part_B()
    part_C()
    part_E()
    part_F(do_pep="--no-pep" not in sys.argv)
    if "--no-pep" not in sys.argv:
        part_D()
