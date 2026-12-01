"""Run every exact verification of the repository and report PASS / FAIL per step.

Usage (from the repository root):   python verify/run_all.py [--verbose]

Steps
  1-9   exact-arithmetic verifiers of the certificates and of the explicit instances;
  10-11 regenerate the two generated Lean files from the certificate JSON and compare them,
        byte for byte, with lean/ProxExactRates/CertSilver3.lean and CertSilver7.lean;
  12-13 regenerate the LaTeX fragments of the appendix (certificate tables, verbatim Lean
        statements) and check that paper/generated/ is unchanged;
  14    recompute the SHA-256 of every file listed in CHECKSUMS.txt;
  15    Drori's dual point at the two silver schedules: exact negative directions in Q(sqrt 2);
  16    which certificates use the optimality of the comparison point (one step: symbolic in the
        stepsize; two-step certificate: exact rationals);
  17-18 chain certificates of the 15- and 31-step silver schedules (exact in Q(sqrt 2));
  19    the stepwise composition rule (identities, exact examples);
  20-21 regenerate CertSilver15.lean and CertSilver31.lean from the chain certificates.

A step passes if the script exits with code 0, its summary line (OVERALL / SELF-CHECK) says
PASS, and none of its output lines reports a failed check.  Exit code 0 iff all steps pass.
This script does not build the Lean project; see the README for `lake build`.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CERT = os.path.join(ROOT, "certificates")
LEAN = os.path.join(ROOT, "lean", "ProxExactRates")
GEN = os.path.join(ROOT, "paper", "generated")
VERBOSE = "--verbose" in sys.argv


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def run(args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable] + args, cwd=ROOT, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout + p.stderr


def summary_ok(code, out):
    lines = out.splitlines()
    summ = [l for l in lines if l.strip().startswith(("OVERALL", "SELF-CHECK"))]
    failed = [l for l in lines if l.lstrip().startswith(("FAIL", "[FAIL]"))]
    npass = sum(1 for l in lines if l.lstrip().startswith(("PASS", "[PASS]")) or l.rstrip().endswith(": PASS"))
    ok = code == 0 and bool(summ) and all("PASS" in l and "FAIL" not in l for l in summ) and not failed
    return ok, f"{npass} checks reported PASS" if ok else (failed[0] if failed else f"exit code {code}")


def step_script(script, *extra):
    def f():
        code, out = run([os.path.join("verify", script), *extra])
        ok, info = summary_ok(code, out)
        return ok, info, out
    return f


def step_to_lean(script, target):
    def f():
        with tempfile.TemporaryDirectory() as tmp:
            outp = os.path.join(tmp, target)
            code, out = run([os.path.join("verify", script), outp])
            same = code == 0 and os.path.exists(outp) and sha(outp) == sha(os.path.join(LEAN, target))
        return same, ("regenerated file is byte-identical to lean/ProxExactRates/" + target
                      if same else "regenerated file DIFFERS from the stored one"), out
    return f


def step_generator(script):
    def f():
        before = {n: sha(os.path.join(GEN, n)) for n in sorted(os.listdir(GEN))}
        code, out = run([os.path.join("verify", script)])
        after = {n: sha(os.path.join(GEN, n)) for n in sorted(os.listdir(GEN))}
        ok, info = summary_ok(code, out)
        same = before == after
        return ok and same, (info + "; paper/generated/ unchanged" if same
                             else "paper/generated/ CHANGED: " + ", ".join(
                                 n for n in after if before.get(n) != after[n])), out
    return f


def step_chain_to_lean(level, target):
    def f():
        with tempfile.TemporaryDirectory() as tmp:
            outp = os.path.join(tmp, target)
            code, out = run([os.path.join("verify", "silverE_to_lean.py"), str(level), "--json",
                             os.path.join(CERT, "silverE_chain_k%d.json" % level), "--out", outp])
            same = code == 0 and os.path.exists(outp) and sha(outp) == sha(os.path.join(LEAN, target))
        return same, ("regenerated file is byte-identical to lean/ProxExactRates/" + target
                      if same else "regenerated file DIFFERS from the stored one (the rounded LDL "
                      "depends on the numpy build; the stored file is still checked by Lean)"), out
    return f


def step_checksums():
    bad, n = [], 0
    with open(os.path.join(ROOT, "CHECKSUMS.txt"), encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            h, rel = line.split(None, 1)
            rel = rel.strip()
            n += 1
            p = os.path.join(ROOT, *rel.split("/"))
            if not os.path.exists(p) or sha(p) != h:
                bad.append(rel)
    return not bad, (f"{n} files match CHECKSUMS.txt" if not bad else "MISMATCH: " + ", ".join(bad)), ""


STEPS = [
    ("one step: three certificates, instances, breakpoints (alpha symbolic)", step_script("thmA_verify.py")),
    ("one step on the real line (identities of the proof; numerical search)", step_script("thmA_dim1.py")),
    ("one step, all alpha > 0", step_script("alpha_ge2_verify.py")),
    ("projected-gradient instances", step_script("proj_verify.py")),
    ("three-step silver certificate, exact in Q(sqrt 2)", step_script("thmB_verify.py")),
    ("three-step silver: rank / kernel of the residual", step_script("thmB_rank2_check.py")),
    ("seven-step silver certificate (43 multipliers), exact in Q(sqrt 2)", step_script("silver7_verify.py")),
    ("seven-step silver, second certificate (37 multipliers)",
     step_script("silver7_verify.py", os.path.join(CERT, "silver7_certificate_s37.json"))),
    ("order sensitivity: exact counterexamples; two-step rational certificate",
     step_script("order_counterexample.py")),
    ("thmB_certificate.json -> CertSilver3.lean", step_to_lean("thmB_to_lean.py", "CertSilver3.lean")),
    ("silver7_certificate.json -> CertSilver7.lean", step_to_lean("silver7_to_lean.py", "CertSilver7.lean")),
    ("certificate tables of the appendix (gen_cert_tables.py)", step_generator("gen_cert_tables.py")),
    ("verbatim Lean statements of the appendix (gen_lean_statements.py)",
     step_generator("gen_lean_statements.py")),
    ("SHA-256 of certificates and Lean sources (CHECKSUMS.txt)", step_checksums),
    ("Drori's dual point is infeasible at the silver schedules (exact, Q(sqrt 2))",
     step_script("drori_silver_exact.py")),
    ("optimality of the comparison point: which certificates use it",
     step_script("comparison_point_check.py")),
    ("15-step silver chain certificate, exact in Q(sqrt 2)",
     step_script("silverE_verify.py", os.path.join(CERT, "silverE_chain_k4.json"))),
    ("31-step silver chain certificate, exact in Q(sqrt 2)",
     step_script("silverE_verify.py", os.path.join(CERT, "silverE_chain_k5.json"))),
    ("stepwise composition rule: identities and exact examples",
     step_script("thmD1_verify.py")),
    ("silverE_chain_k4.json -> CertSilver15.lean", step_chain_to_lean(4, "CertSilver15.lean")),
    ("silverE_chain_k5.json -> CertSilver31.lean", step_chain_to_lean(5, "CertSilver31.lean")),
]


def main():
    print(f"python {sys.version.split()[0]} | repository root: {ROOT}")
    results = []
    for k, (name, fn) in enumerate(STEPS, start=1):
        t0 = time.time()
        try:
            ok, info, out = fn()
        except Exception as exc:  # a crash of the driver counts as a failure of the step
            ok, info, out = False, f"driver error: {exc!r}", ""
        dt = time.time() - t0
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {k:2d}/{len(STEPS)}  {name}  ({info}; {dt:.1f}s)")
        if VERBOSE or not ok:
            print("    " + out.replace("\n", "\n    "))
    print(f"ALL: {'PASS' if all(results) else 'FAIL'}  ({sum(results)}/{len(results)} steps)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
