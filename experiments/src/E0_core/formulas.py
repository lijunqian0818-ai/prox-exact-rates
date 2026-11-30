"""Closed-form values and schedules used by E0 / E1 / E2 (float and exact versions)."""
import math
from fractions import Fraction

from exact import Q2, RHO as RHO_X

SQ2 = math.sqrt(2.0)
RHO = 1.0 + SQ2
B1 = 1.5
B2 = 1.0 + 1.0 / SQ2
B2_X = Q2(1, Fraction(1, 2))          # 1 + sqrt(2)/2
# alpha_1: unique root of 2 a (a-1)^2 = 1 in (1,2)
def _alpha1():
    lo, hi = 1.5, 1.7
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 2 * mid * (mid - 1) ** 2 - 1 > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


ALPHA1 = _alpha1()


def W(al):
    """One-step theorem: three-piece one-step worst case (L = R = 1)."""
    if al <= B1:
        return 1 / (4 * al)
    if al <= B2:
        return 1 / (8 * al * (2 - al))
    return (al - 1) ** 2 / 2


def W_pieces(al):
    return 1 / (4 * al), 1 / (8 * al * (2 - al)), (al - 1) ** 2 / 2


def W_exact(al):
    """al: Q2.  Exact W(al)."""
    al = Q2.of(al)
    if al <= Q2(Fraction(3, 2)):
        return Q2(1) / (4 * al)
    if al <= B2_X:
        return Q2(1) / (8 * al * (2 - al))
    return (al - 1) * (al - 1) / 2


def W1(al):
    """Dimension-one proposition: one-dimensional value."""
    return max(1 / (4 * al), (al - 1) ** 2 / 2)


def W1_exact(al):
    al = Q2.of(al)
    a, b = Q2(1) / (4 * al), (al - 1) * (al - 1) / 2
    return a if a >= b else b


def SR(steps):
    return 1.0 / (4.0 * sum(steps))


def SR_exact(steps):
    tot = Q2(0)
    for s in steps:
        tot = tot + Q2.of(s)
    return Q2(1) / (4 * tot)


def silver(k):
    """Silver schedule, n = 2^k - 1 steps: alpha_t = 1 + rho^(nu(t+1) - 1). Returns (floats, exact)."""
    n = 2 ** k - 1
    fl, ex = [], []
    for t in range(1, n + 1):
        v = 0
        while t % 2 == 0:
            t //= 2
            v += 1
        fl.append(1 + RHO ** (v - 1))
        ex.append(Q2(1) + RHO_X ** (v - 1))
    return fl, ex


def cond5(steps):
    """Condat-Richtarik condition (5): alpha_t + alpha_t / (2 S_t) <= 2, S_t = sum_{j>=t} alpha_j."""
    n = len(steps)
    return all(steps[t] + steps[t] / (2 * sum(steps[t:])) <= 2 + 1e-15 for t in range(n))


def step_exact(x):
    """Exact representation of a step given as a decimal string / Fraction / Q2 / float."""
    if isinstance(x, Q2):
        return x
    if isinstance(x, (str, int, Fraction)):
        return Q2(Fraction(x))
    return Q2(Fraction(x))            # exact binary value of the float


def mk(x):
    """(float, exact) pair from a decimal string, Fraction, int or Q2."""
    ex = step_exact(x)
    return float(ex) if ex.b != 0 else float(ex.a), ex
