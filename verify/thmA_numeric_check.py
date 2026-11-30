"""Numerical cross-checks for the one-step theorem (independent of the symbolic script).

Run from the repository root:   python verify/thmA_numeric_check.py

(1) PEP SDP value (pep_prox_silver.solve) vs the closed form W(alpha) on a grid,
    including points next to both breakpoints.
(2) The certificate identity evaluated with random vectors in R^6 and random
    function values (floating point), reading the certificate back from the
    exported JSON file (so the JSON itself is tested).
(3) The three lower-bound instances evaluated numerically: the prox step is
    computed by brute-force minimisation (not by the closed form), 1-smoothness /
    convexity are spot-checked, and F(x) >= F(x_*) is spot-checked.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pep_prox_silver import solve  # noqa: E402

S2 = 1 + 1 / np.sqrt(2)
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {extra}" if extra else ""))


def W(al):
    if al <= 1.5:
        return 1 / (4 * al)
    if al <= S2:
        return 1 / (8 * al * (2 - al))
    return (al - 1) ** 2 / 2


def check_sdp():
    grid = [0.2, 0.5, 1.0, 1.3, 1.45, 1.49, 1.5, 1.51, 1.55, 1.6, 1.65, 1.7, S2 - 0.005, S2, S2 + 0.005,
            1.75, 1.8, 1.9, 1.97]
    worst = 0.0
    for al in grid:
        v, _, _ = solve([al])
        rel = (v - W(al)) / W(al)
        worst = max(worst, abs(rel))
        print(f"   alpha={al:.5f}  sdp={v:.9f}  W={W(al):.9f}  rel.diff={rel:+.2e}")
    report("SDP value matches W(alpha) on the grid (|rel.diff| < 1e-5)", worst < 1e-5, f"max |rel.diff| = {worst:.2e}")


def check_identity_from_json(trials=200, seed=0):
    rng = np.random.default_rng(seed)
    with open(__import__("cert_paths").cert("thmA_certificate.json"), encoding="utf-8") as fh:
        cert = json.load(fh)
    samples = {"regime1": (0.01, 1.5), "regime2": (1.5, S2), "regime3": (S2, 1.999)}
    for name, reg in cert["regimes"].items():
        lo, hi = samples[name]
        worst, minco = 0.0, np.inf
        for _ in range(trials):
            al = rng.uniform(lo, hi)
            vec = {k: rng.standard_normal(6) for k in ("d", "g0", "g1", "gs", "s1")}
            fval = {"0": rng.standard_normal(), "1": rng.standard_normal(), "*": rng.standard_normal()}
            hval = {"1": rng.standard_normal(), "*": rng.standard_normal()}
            x = {"*": np.zeros(6), "0": vec["d"], "1": vec["d"] - al * (vec["g0"] + vec["s1"])}
            g = {"0": vec["g0"], "1": vec["g1"], "*": vec["gs"]}
            s = {"1": vec["s1"], "*": -vec["gs"]}
            env = {"alpha": al}

            def ev(expr, extra=None):
                return eval(expr, {"__builtins__": {}}, dict(env, **(extra or {})))

            rhs = 0.0
            for key, val in reg["lam"].items():
                i, j = key.split(",")
                lam = ev(val)
                minco = min(minco, lam)
                rhs += lam * (fval[i] - fval[j] - g[j] @ (x[i] - x[j]) - 0.5 * np.sum((g[i] - g[j]) ** 2))
            for key, val in reg["mu"].items():
                i, j = key.split(",")
                mu = ev(val)
                minco = min(minco, mu)
                rhs += mu * (hval[i] - hval[j] - s[j] @ (x[i] - x[j]))
            for term in reg["sos"]:
                co = ev(term["coeff"])
                minco = min(minco, co)
                v = ev(term["vector"], vec)
                rhs += co * (v @ v)
            lhs = ev(reg["W"]) * (vec["d"] @ vec["d"]) - (fval["1"] + hval["1"] - fval["*"] - hval["*"])
            worst = max(worst, abs(lhs - rhs) / (1 + abs(lhs)))
        report(f"{name}: JSON certificate identity on {trials} random instances", worst < 1e-9,
               f"max rel. residual = {worst:.1e}, min coefficient seen = {minco:.3e}")
        report(f"{name}: all JSON coefficients nonnegative on sampled alphas", minco >= -1e-12)


def brute_prox(h, v, al, x_init):
    """argmin_x  h(x) + ||x - v||^2 / (2 al)   by Nelder-Mead (h may be nonsmooth)."""
    obj = lambda x: h(x) + np.sum((x - v) ** 2) / (2 * al)
    best = None
    for start in (x_init, v, np.zeros_like(v)):
        r = minimize(obj, start, method="Nelder-Mead",
                     options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 20000, "maxfev": 20000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def spot_check_class(f, gradf, h, dim, rng, n=300):
    """Spot-check: grad f 1-Lipschitz, f convex (gradient inequality), h convex (midpoint), F >= F(0)."""
    ok = True
    for _ in range(n):
        x, y = 3 * rng.standard_normal(dim), 3 * rng.standard_normal(dim)
        ok &= np.linalg.norm(gradf(x) - gradf(y)) <= np.linalg.norm(x - y) + 1e-12
        ok &= f(y) >= f(x) + gradf(x) @ (y - x) - 1e-12
        ok &= h((x + y) / 2) <= (h(x) + h(y)) / 2 + 1e-12
        ok &= f(x) + h(x) >= f(np.zeros(dim)) + h(np.zeros(dim)) - 1e-12
    return ok


def check_instances():
    rng = np.random.default_rng(1)
    # regime 1
    for al in (0.3, 1.0, 1.5):
        c = 1 / (2 * al)
        f = lambda x: 0.0
        gradf = lambda x: np.zeros(1)
        h = lambda x: c * abs(x[0])
        x0 = np.array([1.0])
        x1 = brute_prox(h, x0 - al * gradf(x0), al, x0)
        gap = f(x1) + h(x1)
        report(f"instance regime 1, alpha={al}: brute-force prox gives gap = 1/(4 alpha)",
               abs(gap - 1 / (4 * al)) < 1e-7 and spot_check_class(f, gradf, h, 1, rng),
               f"gap={gap:.9f}, W={W(al):.9f}")
    # regime 2
    for al in (1.5, 1.55, 1.6, 1.65, 1.7, S2):
        t = al - 1
        u = np.array([t / np.sqrt(1 - t * t), np.sqrt(max(0.0, 1 - 2 * t * t) / (1 - t * t))])
        y = np.array([-u[0] / (2 * t), u[1] / 2])
        s = np.array([(1 - 2 * t * t) / (2 * al * t) * u[0], u[1] / (2 * al)])
        f = lambda x: 0.5 * x[0] ** 2
        gradf = lambda x: np.array([x[0], 0.0])
        h = lambda x: max(0.0, s @ x)
        x1 = brute_prox(h, u - al * gradf(u), al, u)
        gap = f(x1) + h(x1)
        report(f"instance regime 2, alpha={al:.5f}: brute-force prox gives gap = 1/(8 alpha (2-alpha))",
               abs(gap - W(al)) < 1e-6 and np.linalg.norm(x1 - y) < 1e-5 and abs(u @ u - 1) < 1e-12
               and spot_check_class(f, gradf, h, 2, rng),
               f"gap={gap:.9f}, W={W(al):.9f}, |x1-y|={np.linalg.norm(x1 - y):.1e}")
    # regime 3
    for al in (S2, 1.8, 1.95):
        f = lambda x: 0.5 * x[0] ** 2
        gradf = lambda x: np.array([x[0]])
        h = lambda x: 0.0
        x0 = np.array([1.0])
        x1 = brute_prox(h, x0 - al * gradf(x0), al, x0)
        gap = f(x1) + h(x1)
        report(f"instance regime 3, alpha={al:.5f}: gap = (alpha-1)^2/2",
               abs(gap - W(al)) < 1e-7 and spot_check_class(f, gradf, h, 1, rng),
               f"gap={gap:.9f}, W={W(al):.9f}")


if __name__ == "__main__":
    check_identity_from_json()
    check_instances()
    check_sdp()
    print("\nOVERALL:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)
