# Exact worst-case rates of proximal gradient descent: certificates, verification scripts and Lean 4 proofs

This repository accompanies the paper *Exact Worst-Case Rates of Proximal Gradient Descent with Long
Stepsizes: A Dimension-Dependent One-Step Rate and Silver Schedules up to 31 Steps* by Junqian Li
(University of Michigan, Ann Arbor; sources and PDF in `paper/`). It contains everything the proofs in
the paper depend on that is not printed in full there:

- `certificates/` - the dual certificates (multipliers and sums of squares; for the 15- and
  31-step silver schedules, chain certificates: potentials and multipliers) as JSON data files;
- `verify/` - Python scripts that check every certificate and every explicit worst-case
  instance in exact arithmetic (rational numbers, `Q(sqrt 2)`, or symbolic in the stepsize),
  and the generators that produce the Lean certificate files and the LaTeX tables of the paper
  from the same JSON files;
- `lean/` - a Lean 4 / Mathlib project (`ProxExactRates`) that proves the main results;
- `experiments/` - the performance-estimation (PEP) semidefinite programs, the experiment
  scripts and their results (numerical evidence only; no proof depends on them);
- `paper/` - the LaTeX sources and the PDF of the paper; `paper/generated/` holds the machine-generated
  LaTeX fragments (certificate tables, verbatim Lean statements);
- `CHECKSUMS.txt` - SHA-256 of every file in `certificates/` and of every `.lean` file.

Setting: minimise `F = f + h`, `f` convex with `L`-Lipschitz gradient, `h` proper closed convex;
`x_{t+1} = prox_{alpha_t h}(x_t - alpha_t grad f(x_t))`; performance measure
`F(x_n) - F(x_*)` against `||x_0 - x_*||^2 <= R^2`.

## 1. Results and where to find their evidence

Names of results follow the paper; section numbers are not repeated here because they may
change between versions (the appendix "Complete proofs" has one subsection per row).
All Lean names are in the namespace `ProxExactRates`.

| Result | In the paper | Certificate file | Verification script(s) | Lean theorem(s) |
|---|---|---|---|---|
| **One step, exact worst case** `L W(alpha L) R^2` for every `alpha > 0` (three-piece `W`); tight for `dim >= 2` | Theorem "exact worst case of one proximal-gradient step"; appendix: "the three certificates in full", "scaling, embedding and the role of the dimension", "arbitrary stepsize" | `thmA_certificate.json` | `thmA_verify.py`, `alpha_ge2_verify.py` | identities `cert_regime1`, `cert_regime2`, `cert_regime3`; upper bound `one_step_le_W`; instances `lower_short`, `lower_mid`, `lower_long`, `W_attained`; exact value `one_step_exact`, `one_step_exact_general_L`, `one_step_exact_general_L_of_one_lt_rank`, `one_step_exact_general_L_of_two_le_finrank` |
| Best single stepsize `3/(2L)` (`dim >= 2`) | Corollary after the theorem | - | `thmA_verify.py` | `W_lt_of_ne`, `W_min` |
| **Dimension one**: exact value `L W_1(alpha L) R^2`, strictly smaller than `W` on `(3/2, 1 + 1/sqrt 2)` | Proposition on dimension one; appendix "Dimension one" | none (the proof is a case analysis, not a certificate) | `thmA_dim1.py` | `onedim_core`, `one_step_le_W₁`, `one_step_exact_real_W₁`, `one_step_exact_real_general_L`, `W₁_lt_W`, `W_not_attained_real`, `W₁_lt_one_sixth` |
| **Projected gradient descent** attains the same values, also with a feasible start | Corollary "projected gradient descent"; appendix "Projected gradient descent: complements" | - | `proj_verify.py` | `ProjInstance`, `ProjInstance.gap_le`, `lower_mid_projected`, `W_attained_projected_mid` |
| **Three-step silver schedule** `(sqrt2, 2, sqrt2)/L`: exact constant `1/(4 rho^2 - 4)`, `rho = 1 + sqrt2` | Three-step silver result; appendix on the three-step certificate | `thmB_certificate.json` | `thmB_verify.py`, `thmB_rank2_check.py`; `thmB_to_lean.py` (JSON -> `CertSilver3.lean`) | `silver3_identity`, `cert_silver3`, `silver3_rate_prox`, `silver3_upper_bound`, `silver3_lower_instance`, `silver3_exact`, `silver3_exact_general_L` |
| **Seven-step silver schedule**: exact constant `1/(4 rho^3 - 4)` | Seven-step silver result; appendix "The seven-step silver schedule: certificate and proof" | `silver7_certificate.json` (43 multipliers, 15 squares; the one printed in the paper); `silver7_certificate_s37.json` (a second, different certificate with 37 multipliers) | `silver7_verify.py` (both files); `silver7_to_lean.py` (JSON -> `CertSilver7.lean`) | `silver7_identity`, `cert_silver7`, `silver7_rate_prox`, `silver7_lower_instance`, `silver7_lower_explicit`, `silver7_exact`, `silver7_exact_general_L` |
| **Silver schedules with 15 and 31 steps** `pi^(4)`, `pi^(5)`: exact constant `1/(4 rho^k - 4)`, `k = 4, 5` | Proposition "silver schedules with 15 and 31 steps"; appendix "The silver schedules with 15 and 31 steps: chain certificates" | `silverE_chain_k4.json`, `silverE_chain_k5.json` (chain certificates: the potentials and, for every link of the chain, the multipliers with the pairs of points they belong to; the residual form of each link is recomputed by the verifier) | `silverE_verify.py`; `silverE_to_lean.py` (JSON -> `CertSilver15.lean`, `CertSilver31.lean`) | `silver15_chain`, `silver15_rate_prox`, `silver15_upper_bound`, `silver15_rate_prox_general_L`, `silver15_lower_instance`, `silver15_constant_optimal`, `silver15_exact`, `silver15_exact_general_L`, `silver15_steps`, the same nine with prefix `silver31_`, and `SilverE.v2_spec` |
| Chain certificates for `k = 2, 3` (3 and 7 steps) from the same construction; they differ from the certificates of the three- and seven-step results and are not used in any proof | paragraph after the proof of the 15/31-step result; same appendix | `silverE_chain_k2.json`, `silverE_chain_k3.json` | `silverE_verify.py` (run without arguments it checks `k = 2, 3, 4, 5`; `run_all.py` checks `k = 4, 5` only) | not formalised |
| **Stepwise composition rule**: if the chain `(S_i, A_i)` of a schedule is defined and `A_n >= -S_n`, then `F(x_n) - F(u) <= ||x_0 - u||^2 / (4 sum_i alpha_i)`; exact examples | Theorem "stepwise composition rule" (Section "A stepwise sufficient condition for the sum rule"); appendix "The stepwise composition rule: complete proof" | - (the certificate is given by formulas) | `thmD1_verify.py` (identities of the lemmas, rational entries of the table of examples) | `quadD1_nonneg`, `stepD1_alg`, `stepD1`, `convD1_alg`, `chainD1`, `chainD1_rate`, `chainD1_rate_prox`; examples `chainV5a`, `chainV5b`, `chainV5c`, `chainV5g`, `chainNov`, `chainV5e_breaks`, `rate_V5c`, `rate_V5g`, `rate_Nov` (all for `L = 1`) |
| **Order sensitivity of the sum rule**: lower bound `(alpha_0 - 1)^2 R^2/(4T + 2)`; `(2, sqrt2, sqrt2)` and `(9/5, 6/5)` violate the sum rule | Proposition "order sensitivity", parts (a), (b) and the second half of (c); appendix "Order sensitivity of the sum rule: exact computations" | - (explicit one-dimensional instances) | `order_counterexample.py`, parts A, B, C1-C2 | not formalised |
| **Two-step schedule `(6/5, 9/5)`** satisfies the sum rule (rational certificate) | Proposition "order sensitivity", part (c); appendix "The certificate for the schedule (6/5, 9/5)" | `twostep_certificate.json` | `order_counterexample.py`, part C (C3-C13); `gen_cert_tables.py` (independent rebuild of the matrix) | not formalised |
| Remark on the dual point of Drori's thesis: it is **not** feasible at the two silver schedules (explicit vectors `v` with `v^T S v < 0`, exact in `Q(sqrt 2)`) | Remark "the dual point of Drori's thesis" | - | `drori_silver_exact.py` (exact); `drori_check.py` (the other statements of that remark; partly floating point, needs `cvxpy`; not run by `run_all.py`) | not formalised |
| Which certificates use the optimality of the comparison point: first one-step piece and the two-step certificate `(6/5, 9/5)` do not (they hold for every comparison point of `dom h`); second and third one-step pieces do, through `Q^h_{1*}`; exact constant without optimality `max{1/(4a), (a-1)^2/(2a(2-a))}` on `(0,2)` | discussion of the one-step certificates; remark after the two-step certificate | `twostep_certificate.json` | `comparison_point_check.py` | not formalised |
| Numerical consistency checks (PEP semidefinite programs) | Section "Numerical consistency checks"; appendix "Experimental details" | - | `experiments/src/` | - |

Generators of the paper's machine-written fragments: `verify/gen_cert_tables.py` (certificate
tables, from the JSON files) and `verify/gen_lean_statements.py` (the verbatim Lean statements
of the appendix "Lean statements", copied from `lean/ProxExactRates/*.lean`).

Provenance scripts (not run by `run_all.py`): `verify/thmB_make_certificate.py`,
`verify/silver7_make_certificate.py` (with its module `verify/silver7_exact.py`) rebuild the
silver certificate files - multipliers hard-coded in the script, squares by an exact
`LDL^T` factorisation - and **overwrite** the JSON files in `certificates/`; they were not
re-run for this release, so it has not been checked here that they reproduce the stored files
byte for byte. The numerical search that found the multipliers is not part of this repository,
and neither is the program that constructed the chain certificates `silverE_chain_k*.json`.
`verify/thmA_numeric_check.py` and `verify/pep_prox_silver.py` are an optional floating-point
cross-check (they need `cvxpy`).

### Naming

File names and a few identifiers use working labels that predate the numbering of the paper.
They correspond to the results of the paper as follows (numbers as in the version of the paper
in `paper/`; the descriptive names are the stable reference):

| Label in file names / identifiers | Result in the paper |
|---|---|
| `thmA` (`thmA_certificate.json`, `thmA_verify.py`, `thmA_common.py`, `thmA_numeric_check.py`; LaTeX fragments `thmA_M1..3.tex`) | Theorem 1, "exact worst case of one proximal-gradient step" (the one-step theorem), and Corollary 2 on the best single stepsize |
| `thmA_dim1.py` | Proposition 3, "dimension one" |
| `regime1`, `regime2`, `regime3` (keys of `thmA_certificate.json`; Lean names `cert_regime1..3`; "regime 1/2/3" in comments) | the three pieces of the one-step constant `W`: `alpha L <= 3/2`; `3/2 <= alpha L <= 1 + 1/sqrt 2`; `alpha L >= 1 + 1/sqrt 2` |
| `proj` (`proj_verify.py`, Lean file `Projected.lean`) | Corollary 4, "projected gradient descent" |
| `thmB` (`thmB_certificate.json`, `thmB_verify.py`, `thmB_rank2_check.py`, `thmB_to_lean.py`, `thmB_make_certificate.py`), `silver3` (Lean names, `silver3_M.tex`) | Proposition 5, "three-step silver schedule" |
| `silver7` (`silver7_certificate*.json`, `silver7_*.py`, Lean names, `silver7_*.tex`) | Proposition 6, "seven-step silver schedule" |
| `silverE` (`silverE_chain_k*.json`, `silverE_verify.py`, `silverE_to_lean.py`, Lean namespace `SilverE`), `silver15`, `silver31` (Lean names, `CertSilver15.lean`, `CertSilver31.lean`) | Proposition 7, "silver schedules with 15 and 31 steps" (chain certificates) |
| `order_counterexample.py`, `twostep` (`twostep_certificate.json`, `twostep_*.tex`) | Proposition 8, "order sensitivity" (the two-step certificate is its part (c)) |
| `thmD1`, `D1` (`thmD1_verify.py`, `StepwiseD1.lean`, Lean names `quadD1_nonneg`, `stepD1_alg`, `stepD1`, `convD1_alg`, `chainD1*`) | Theorem 9, "stepwise composition rule" |
| `V5a`, `V5b`, `V5c`, `V5e`, `V5g`, `Nov` (Lean names `chainV5*`, `schedV5*`, `rate_V5*`, `schedNov`, `chainNov`, `rate_Nov`) | examples of the stepwise composition rule: `V5a` = `(sqrt 2)`, `V5b` = `(1, 1)`, `V5c` = `(1, 8/5)`, `V5e` = the silver prefix `(sqrt 2, 2)` (where the chain breaks), `V5g` = `(3/2, 3/2)`, `Nov` = `(8/5, 1, 31/20)` |
| `CertPilot.lean` | the first piece (`alpha <= 3/2`) of the one-step upper bound; the file was the first one written, hence the name |

The JSON field `"theorem"` of `thmA_certificate.json` and `thmB_certificate.json` holds the
working labels `A` and `B` (the files are kept byte for byte; see `CHECKSUMS.txt`). Names used
only in the experiment files are explained in Section 3.3.

## 2. Pinned versions

**Lean.** `lean/lean-toolchain` contains exactly:

```
leanprover/lean4:v4.37.0-rc1
```

(`lean --version`: `Lean (version 4.37.0-rc1, x86_64-w64-windows-gnu, commit 0b77e12952ad39077d80d8bd6b66d601f225c321, Release)`;
`lake --version`: `Lake version 5.0.0-src+0b77e12 (Lean version 4.37.0-rc1)`.)

**Mathlib and its dependencies** (from `lean/lake-manifest.json`; `lakefile.toml` requires
`mathlib` from `leanprover-community` at `rev = "v4.37.0-rc1"`):

| package | input rev | commit |
|---|---|---|
| mathlib | `v4.37.0-rc1` | `31ce06eaadf4a200c0e1407c5f10953cf606b8f8` |
| plausible | `main` | `0d8633efc105d6b15b59a8103614ae0291ee8827` |
| LeanSearchClient | `main` | `146200e1ecbf7397e361475b5c0905adc5fe0670` |
| importGraph | `main` | `cf947504529b8e2ee114e852133d13e4ac923e9b` |
| proofwidgets | `main` | `197b8bdfd8bbfea6dff6ac04170a710b231c3aaa` |
| aesop | `master` | `637fdbb8689a3387a82568b07355231f892144d7` |
| Qq | `master` | `ad0c9f87cfe7b41b93446472004724a1646a22f4` |
| batteries | `main` | `87486d547af639cb39c01f0d2f8025aa47d7dde1` |
| Cli | `v4.37.0-rc1` | `c830de39b67d5d447d854a4e390fff9bb0a9c897` |

**Python.** Python 3.14.10 (Windows 11). Packages, as installed when the results were
produced (`experiments/requirements.txt`):

| package | version | needed by |
|---|---|---|
| sympy | 1.14.0 | `verify/` |
| numpy | 2.5.4 | `verify/` (`thmA_dim1.py`, `thmB_verify.py`, `silver7_verify.py`: floating-point sanity checks next to the exact ones; `silverE_to_lean.py`: rounded `LDL^T`, re-checked exactly), `experiments/` |
| scipy | 1.18.1 | `verify/thmA_dim1.py`, `experiments/` |
| cvxpy | 1.9.3 | `experiments/` only |
| clarabel | 0.11.1 | `experiments/` only |
| scs | 3.3.2 | `experiments/` only |
| matplotlib | 3.11.2 | `experiments/` (plots) only |

The exact verifiers use only the Python standard library (`fractions`), `sympy`, and, in the
three scripts named above, `numpy` / `scipy`.

## 3. Reproduction

### 3.1 Exact verification (about 2.5 minutes)

```
pip install sympy==1.14.0 numpy==2.5.4 scipy==1.18.1
python verify/run_all.py            # add --verbose to see the output of every script
```

Expected output (timings will differ):

```
[PASS]  1/21  one step: three certificates, instances, breakpoints (alpha symbolic)  (43 checks reported PASS; 1.2s)
[PASS]  2/21  one step on the real line (identities of the proof; numerical search)  (16 checks reported PASS; 31.9s)
[PASS]  3/21  one step, all alpha > 0  (13 checks reported PASS; 0.8s)
[PASS]  4/21  projected-gradient instances  (23 checks reported PASS; 0.7s)
[PASS]  5/21  three-step silver certificate, exact in Q(sqrt 2)  (8 checks reported PASS; 1.8s)
[PASS]  6/21  three-step silver: rank / kernel of the residual  (6 checks reported PASS; 0.5s)
[PASS]  7/21  seven-step silver certificate (43 multipliers), exact in Q(sqrt 2)  (10 checks reported PASS; 4.0s)
[PASS]  8/21  seven-step silver, second certificate (37 multipliers)  (10 checks reported PASS; 4.2s)
[PASS]  9/21  order sensitivity: exact counterexamples; two-step rational certificate  (25 checks reported PASS; 0.5s)
[PASS] 10/21  thmB_certificate.json -> CertSilver3.lean  (regenerated file is byte-identical to lean/ProxExactRates/CertSilver3.lean; 0.9s)
[PASS] 11/21  silver7_certificate.json -> CertSilver7.lean  (regenerated file is byte-identical to lean/ProxExactRates/CertSilver7.lean; 53.6s)
[PASS] 12/21  certificate tables of the appendix (gen_cert_tables.py)  (42 checks reported PASS; paper/generated/ unchanged; 1.0s)
[PASS] 13/21  verbatim Lean statements of the appendix (gen_lean_statements.py)  (0 checks reported PASS; paper/generated/ unchanged; 0.1s)
[PASS] 14/21  SHA-256 of certificates and Lean sources (CHECKSUMS.txt)  (28 files match CHECKSUMS.txt; 0.0s)
[PASS] 15/21  Drori's dual point is infeasible at the silver schedules (exact, Q(sqrt 2))  (16 checks reported PASS; 0.2s)
[PASS] 16/21  optimality of the comparison point: which certificates use it  (24 checks reported PASS; 1.2s)
[PASS] 17/21  15-step silver chain certificate, exact in Q(sqrt 2)  (16 checks reported PASS; 0.6s)
[PASS] 18/21  31-step silver chain certificate, exact in Q(sqrt 2)  (20 checks reported PASS; 16.0s)
[PASS] 19/21  stepwise composition rule: identities and exact examples  (0 checks reported PASS; 0.6s)
[PASS] 20/21  silverE_chain_k4.json -> CertSilver15.lean  (regenerated file is byte-identical to lean/ProxExactRates/CertSilver15.lean; 0.3s)
[PASS] 21/21  silverE_chain_k5.json -> CertSilver31.lean  (regenerated file is byte-identical to lean/ProxExactRates/CertSilver31.lean; 0.7s)
ALL: PASS  (21/21 steps)
```

(This is the output of the run made in this directory on 2026-12-01, Python 3.14.10, after the
last change to the files outside `paper/`; the first line printed, which names the Python
version and the directory, is omitted. The
"checks reported" counts are counts of output lines and are informative only; steps 13 and 19
print a single summary line.) Each script can also be run on its own, e.g.
`python verify/silver7_verify.py`; it prints every check it performs.

What "exact" means here: steps 1, 3, 4 are symbolic in the stepsize (sympy); steps 5-8 use
numbers `p + q sqrt 2` stored as pairs of rationals, with signs decided by comparing squares;
step 9 uses `Q(sqrt 2)` and rational arithmetic; step 15 uses `Q(sqrt 2)` (its cross-check
against `drori_check.py` needs `numpy` and is skipped, not failed, without it); step 16 is
symbolic in the stepsize for one step and uses exact rationals for the two-step certificate;
steps 17-18 use `Q(sqrt 2)` as in steps 5-8 (the residual form of every link of the chain is
recomputed from the multipliers and shown positive semidefinite by an exact `LDL^T`
factorisation with positive pivots); step 19 is symbolic (sympy) for the identities and uses
exact rationals for the examples. Step 2 verifies the algebraic identities of
the one-dimensional proof symbolically and, in addition, contains a *numerical* search for
counterexamples, which is supporting evidence only. Steps 5, 7, 8 also print a floating-point
sanity test on random instances; it is not part of the proof.

Checksums can also be verified with `sha256sum -c CHECKSUMS.txt`. The files must be checked
out byte for byte (`.gitattributes` disables end-of-line conversion).

### 3.2 Lean

```
cd lean
lake exe cache get      # downloads the compiled Mathlib for the pinned commit
lake build
```

`elan` installs the toolchain named in `lean-toolchain` automatically. Expected: the build
ends with `Build completed successfully` and exit code 0; warnings are printed (see the build
log below), no errors. To print the axioms used by a theorem, put e.g.

```
import ProxExactRates
open ProxExactRates
#print axioms silver7_exact
```

in a file and run `lake env lean <file>`.

`CertSilver3.lean` and `CertSilver7.lean` are generated from the JSON certificates by
`verify/thmB_to_lean.py` and `verify/silver7_to_lean.py`; `CertSilver15.lean` and
`CertSilver31.lean` by `verify/silverE_to_lean.py` (`python verify/silverE_to_lean.py 4`, resp. `5`,
reads `certificates/silverE_chain_k4.json`, resp. `_k5.json`, and writes the Lean file). `run_all.py`
(steps 10-11 and 20-21) checks that regenerating them reproduces the stored files exactly. The
generator for the 15- and 31-step files uses `numpy` only to find a rounded floating-point `LDL^T`
factorisation, which it then re-checks in exact arithmetic; with a different `numpy` build the
rounded numbers, and hence the generated file, may differ while remaining valid (steps 20-21
would then report a difference although the stored files are still proved by Lean). All other
Lean files are hand-written.

### 3.3 Experiments (about 7 minutes on the machine described in the paper)

```
pip install -r experiments/requirements.txt
export PEP_RESULTS_VERSION=v3        # PowerShell: $env:PEP_RESULTS_VERSION = "v3"
python experiments/src/E0_core/run_e0.py
python experiments/src/E1_onestep/run_sdp.py
python experiments/src/E1_onestep/run_dim1.py --procs 6
python experiments/src/E1_onestep/plot.py
python experiments/src/E2_silver/run_e2.py
python experiments/src/E2_silver/run_confirm.py
python experiments/src/E2_silver/make_table.py
python experiments/src/E3_sumrule/run_e3.py
python experiments/src/E3_sumrule/boundary.py
python experiments/src/E3_sumrule/audit_scs.py --cap 1000000
python experiments/src/E3_sumrule/witness_study.py
python experiments/src/E3_sumrule/analyze.py
python experiments/src/E3_sumrule/override_witnesses.py   # re-solves the 7 overridden points, stores their witnesses
python experiments/src/E3_sumrule/final_labels.py         # final labels (exact evidence first); needs the *_nodes.csv tables
python experiments/src/E3_sumrule/plot.py                 # figure 2 from the final labels (--raw: classifier labels)
python experiments/src/E3_sumrule/explore_fit.py
```

With `PEP_RESULTS_VERSION=v3` the scripts write to `experiments/results/v3/`, the run reported
in the paper; without it they write to `experiments/results/` (an earlier run, kept unmodified;
the paper's appendix lists the differences). Every run script accepts `--smoke` for a reduced
test. The experiments are floating-point computations: values reproduce to the accuracy stated
in the paper's appendix, not bit for bit.

Not everything under `experiments/results/` is included: 17 raw tables larger than 2 MB
(135 MB in total) are omitted and listed, with sizes and SHA-256, in
`experiments/results/OMITTED.md`; the commands above regenerate them. Three working reports
written while the experiments were run are also not included (same file).

**Two sets of labels in experiment E3.** The tables written by `run_e3.py` and `boundary.py`
(`*_nodes.csv`, `*_cells.csv`, `breakpoints.csv`, ..., column `label`) are the unmodified output of
the classifier, which labels a point `fails` ("violated") only if a counterexample with objective at
least `c (1 + 1e-5)` was found. The paper reports the *final labels* of
`experiments/results/v3/E3_sumrule/final_labels_{two,aba,points}.csv` (written by `final_labels.py`;
columns `label_raw`, `label_final`, `overridden`): a point is `fails` whenever a counterexample that
passes the exact rational check exists, whatever its excess, and keeps the classifier's label
otherwise. The two sets differ at 7 of the 46,776 points: six grid nodes (five two-step, one
three-step) go from `undetermined` to `fails`, and one off-grid point of `breakpoints.csv` goes from
`holds` to `fails`. The witnesses of these 7 points are stored in
`experiments/results/v3/E3_sumrule/override_witnesses/` and can be re-checked in exact arithmetic,
without any solver, by `python experiments/src/E3_sumrule/override_witnesses.py --check-only`
(standard library only). `final_cells_{two,aba}.csv` are the grid cells classified from the final
node labels; figure 2 is drawn from them. The earlier figure drawn from the classifier's labels is
kept as `experiments/figures/fig2_sumrule_v4.*`. The witness data of the other violated points were
not stored; their exact check was run during the reported run and is recorded in the column
`wit_v2` of the raw tables.

What was edited in the result files, as opposed to produced by the scripts: in two log files an
absolute path of the authors' machine was replaced by `<repo>`; in five files of
`experiments/results/v3/` (`E2_confirm_stdout.txt`, `E2_silver/confirm_log.txt`,
`E2_silver/smoke/confirm_log.txt`, `E2_silver/make_table_stdout.txt`, `E2_silver/table1.tex`) a
reference to a section of an internal planning document was deleted from one line each, and
the same words were deleted from the two print statements that produce these lines
(`run_confirm.py`, `make_table.py`). No number was changed, and no CSV, JSON or NPZ file was
edited. The comments and docstrings of the scripts were reworded on 2026-11-29 so that they refer
to the paper instead of internal documents; apart from the two print statements just named, no
executable line was changed, and the experiments were not re-run afterwards. On the same day the
legends of `fig1_onestep` and `fig2_sumrule` were reworded (label strings in the two `plot.py`
scripts only; no data file was recomputed or changed).

Running the experiment scripts from this directory layout was tested only for
`run_e0.py --smoke` (before the comments were reworded). `experiments/src/sumrule_aba/scan.py`
is an early exploratory scan that is not in the list above; it uses the helper module
`verify/thmB_search.py`. Its output `experiments/results/sumrule_aba/grid.csv` is included,
because experiment E3 re-evaluates that grid (stage `firstround` of `run_e3.py`).

Names that occur in the result files and scripts:

| Name | Meaning |
|---|---|
| `results/v3/`, `PEP_RESULTS_VERSION=v3`, columns `label_v3`, `v3_stage`, `v3_reason`, `v3_p`, `v3_d`, `pass_line_v3_1e7` | the reported run (a rerun under rules revised after inspecting a first run; it checks that the revised procedure is reproducible and is not an independent validation) and its labelling rule (the "arbitration rule" of the paper's appendix "Experimental details": the label is decided by the first admissible solver stage) |
| `results/E0_core/` ... `results/E3_sumrule/` (no `v3`) | the first run, made before the arbitration rule was fixed; kept unmodified for comparison |
| stages `S1`, `S2`, `S3`; prefixes `def_`, `tight_`, `scs_`; values `default`, `tight`, `scs` | the three solves of one point: CLARABEL with default settings, CLARABEL with tightened settings, SCS |
| `arbitrated_stage`, `arb_stage`, `gd_arbitrated_stage`, `adm_def`, `adm_tight`, `adm_scs` | which stage decided the label; whether a stage was admissible |
| labels `holds`, `fails`, `undetermined` | "numerically consistent", "violated", "undetermined" in the paper |
| `label_tight`, `label_scs`, `label_def`; in the files of E0-E2 also `label` | label that a single stage alone would give (in E0-E2, `label` is the one of the default settings) |
| `label`, `subclass` in the raw tables of `results/v3/E3_sumrule/` | the label given by the classifier of the reported run (witness threshold `1e-5`) |
| `label_raw`, `label_final`, `overridden` in `final_labels_*.csv`; `cls_raw`, `cls` in `final_cells_*.csv` | classifier label and the label reported in the paper (exact evidence first); see section 3.3 |
| `label_any`, `label_union`, `label_old`, `label_old_rule_dual_only`, `label_rawdual_only` | labels under the rules of the first run and under two simpler rules, kept for comparison only |
| `wit_*`, `V1`, `V2`, `V3` | witness (finite counterexample) recovery and its three levels of checking |
| `fb_*`, `margin_*`, `diag_margin_*` | the back-up witness procedure ("margin SDP") |
| `sup_*`, `solver_status_thmB_support` | dual problem restricted to the support of the three-step silver certificate |
| `cr5`, `cr5_lhs` | condition (5) of Condat and Richtarik (arXiv:2611.32428) |
| `firstround` (stage of `run_e3.py`, file `firstround_resolved.csv`) | re-evaluation of the grid of the early scan `sumrule_aba` |
| `stdout_audit_warmstart_run.txt`, `summary_before_audit_fix.json` | output of the SCS cross-check before a defect of the script (warm start) was fixed; see the paper's appendix |
| `status_exact_value` in `E2_silver/table1.csv`, last column of `table1.tex` | status of the closed form at the time the table was generated; the first-run file says "Theorem B" for the three-step silver result (Proposition 5 of the paper), and both files say "numerical evidence only" for `k = 3`, which was proved afterwards (Proposition 6) |
| `experiments/figures/*_v2.*` | figures of the first run |
| `experiments/figures/*_v3.*` | figures of the reported run with the legends as first rendered; the files without suffix are the same data with reworded legends and are the ones used in the paper |

## 4. Build log

Commands run on 2026-12-01 in a Lean project whose source files are byte-identical to
`lean/` (comparison of all 19 `.lean` files, of `lakefile.toml`, `lean-toolchain` and
`lake-manifest.json`; the SHA-256 of the `.lean` files are in `CHECKSUMS.txt` and are rechecked
by `run_all.py`, step 14). Windows 11, toolchain as pinned above.

`lake build` (whole project), after the build directory of the project itself had been removed,
so that all 18 modules and the root module were compiled from source (Mathlib was taken from
the compiled cache; wall time 208 s). The lines of the output that report a compiled module,
and the last line:

```
⚠ [18291/18329] Built ProxExactRates.Defs (3.5s)
⚠ [18293/18329] Built ProxExactRates.SmoothConvex (4.7s)
⚠ [18295/18329] Built ProxExactRates.Prox (3.7s)
⚠ [18297/18329] Built ProxExactRates.CertPilot (4.3s)
⚠ [18299/18329] Built ProxExactRates.CertOneStep (5.4s)
⚠ [18301/18329] Built ProxExactRates.StepwiseD1 (5.5s)
⚠ [18303/18329] Built ProxExactRates.OneStepLower (4.7s)
⚠ [18305/18329] Built ProxExactRates.CertSilver3 (5.8s)
⚠ [18307/18329] Built ProxExactRates.OneStepExact (3.9s)
⚠ [18309/18329] Built ProxExactRates.Silver3Lower (4.2s)
⚠ [18311/18329] Built ProxExactRates.Projected (4.7s)
⚠ [18313/18329] Built ProxExactRates.OneDim (5.3s)
⚠ [18315/18329] Built ProxExactRates.GeneralL (3.7s)
⚠ [18317/18329] Built ProxExactRates.OrthoPair (3.3s)
⚠ [18319/18329] Built ProxExactRates.CertSilver7 (54s)
⚠ [18321/18329] Built ProxExactRates.Silver7Lower (4.8s)
⚠ [18323/18329] Built ProxExactRates.CertSilver15 (24s)
⚠ [18325/18329] Built ProxExactRates.CertSilver31 (93s)
⚠ [18327/18329] Built ProxExactRates (3.2s)
Build completed successfully (18329 jobs).
EXIT=0
```

The sign `⚠` means that the module was compiled with warnings; there were no errors. The kinds
of warning in the build output are: the note that the files
import `Mathlib` without using the module system; style linters (`show` used where `change`
is meant, missing copyright header, numeric projections on `Subtype`, unused section variables,
unused tactics, lines longer than 100 characters); deprecation of `if_pos` / `if_neg` in this
Mathlib version; and the `maxHeartbeats` linter, see "Known limitations".

`#print axioms` (file with `import ProxExactRates`, `open ProxExactRates`, run with
`lake env lean` after the build above; exit code 0). Every one of
the 85 declarations queried (the 50 of (a)-(c) and the 35 of (d)) reports exactly
`[propext, Classical.choice, Quot.sound]`.

(a) The 18 main theorems ("the 18 theorems that were queried" in the paper), actual output:

```
'ProxExactRates.one_step_le_W' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact_general_L_of_one_lt_rank' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact_general_L_of_two_le_finrank' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact_real_W₁' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_exact_real_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W₁_lt_W' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W_lt_of_ne' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_rate_prox' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_exact_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_rate_prox' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_exact_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.ProjInstance.gap_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.lower_mid_projected' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W_attained_projected_mid' depends on axioms: [propext, Classical.choice, Quot.sound]
```

(b) The other 20 theorems named in the table of Section 1 (certificate identities, instances,
auxiliary statements) and, in addition, `one_step_le_W₁_general_L` (21 in total), actual output:

```
'ProxExactRates.cert_regime1' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.cert_regime2' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.cert_regime3' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.lower_short' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.lower_mid' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.lower_long' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W_attained' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W_min' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.onedim_core' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_le_W₁' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.one_step_le_W₁_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W_not_attained_real' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W₁_lt_one_sixth' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.cert_silver3' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_upper_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver3_lower_instance' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.cert_silver7' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_lower_instance' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver7_lower_explicit' depends on axioms: [propext, Classical.choice, Quot.sound]
```

(c) The 11 definitions and structures printed in the paper's appendix "Lean statements"
(for a definition the query reports the axioms its body depends on), actual output:

```
'ProxExactRates.HasGradAt' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.GradLipschitz' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.IsProxWithin' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.IsMinimizerWithin' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.OneStepInstance' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.gapSet' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.OneStepInstanceL' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.gapSetL' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.W₁' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.ProjInstance' depends on axioms: [propext, Classical.choice, Quot.sound]
```

(d) The 15- and 31-step silver schedules (19 declarations: `chain`, `rate_prox`, `upper_bound`,
`rate_prox_general_L`, `lower_instance`, `constant_optimal`, `exact`, `exact_general_L`, `steps`,
each with the prefixes `silver15_` and `silver31_`, and `SilverE.v2_spec`) and the stepwise
composition rule (16 declarations of `StepwiseD1.lean`), actual output:

```
'ProxExactRates.silver15_rate_prox' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_upper_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_rate_prox_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_lower_instance' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_constant_optimal' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_exact_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_chain' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver15_steps' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_rate_prox' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_upper_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_rate_prox_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_lower_instance' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_constant_optimal' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_exact_general_L' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_chain' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.silver31_steps' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.SilverE.v2_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.quadD1_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.stepD1_alg' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.stepD1' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.convD1_alg' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainD1' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainD1_rate' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainD1_rate_prox' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainV5c' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainV5g' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainV5b' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainV5a' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainV5e_breaks' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.rate_V5c' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.rate_V5g' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.chainNov' depends on axioms: [propext, Classical.choice, Quot.sound]
'ProxExactRates.rate_Nov' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Correspondence with the paper's appendix "Lean statements". That appendix prints 25
declarations: 14 theorems and the 11 definitions / structures of (c). The 14 printed
theorems are all among the 18 of (a):
`one_step_le_W`, `one_step_exact`, `one_step_exact_general_L`,
`one_step_exact_general_L_of_one_lt_rank`, `one_step_exact_general_L_of_two_le_finrank`,
`one_step_exact_real_W₁`, `W₁_lt_W`, `silver3_rate_prox`, `silver3_exact`,
`silver7_rate_prox`, `silver7_exact`, `ProjInstance.gap_le`, `lower_mid_projected`,
`W_attained_projected_mid`. The 4 theorems of (a) that are queried but not printed in the
appendix are `one_step_exact_real_general_L`, `W_lt_of_ne`, `silver3_exact_general_L`,
`silver7_exact_general_L`. The list of printed declarations is the table `GROUPS` in
`verify/gen_lean_statements.py`.

These are the three standard axioms of Lean 4 / Mathlib. The sources contain no `sorry`, no
user-declared `axiom` and no `native_decide` (text search over all `.lean` files).

An earlier state of this repository (commit `132c987`, 2026-11-29, Windows 11) was also checked
from a fresh clone: `python verify/run_all.py` reported 16/16 steps PASS, and
`lake exe cache get && lake build` in `lean/` ended with
`Build completed successfully (18323 jobs)`; the project's own Lean files were compiled from
source in the clone, while the Mathlib cache files were already present in the machine's
user-level cache, so the download of the Mathlib cache itself was not exercised from scratch.
Since that commit, comments and docstrings of the Lean files and of the scripts have been
reworded (no declaration, statement or proof was changed: with comments removed, each `.lean`
file is identical to its version in that commit). After that, the 15- and 31-step silver
results and the stepwise composition rule were added: three Lean files (`StepwiseD1.lean`,
`CertSilver15.lean`, `CertSilver31.lean`) and their imports in `ProxExactRates.lean`, four
certificate files (`silverE_chain_k2.json` to `silverE_chain_k5.json`), three scripts
(`silverE_verify.py`, `silverE_to_lean.py`, `thmD1_verify.py`), and steps 17-21 of `run_all.py`.
The build and the outputs printed in this README are those of the current files; the
fresh-clone check has not been repeated for them.

## 5. Known limitations: how the Lean statements differ from the statements in the paper

The Lean theorems are not literal transcriptions of the paper's statements. The paper's
appendix "Lean statements" prints them verbatim. The differences:

Common to all results
- **Existence is a hypothesis.** The theorems have the form "if `x_1, ..., x_n` are prox points
  (and `x_*` is a minimiser), then ...". Existence of prox points for closed proper convex `h`
  on a Hilbert space is not formalised; correspondingly lower semicontinuity of `h` and
  completeness of the space are neither assumed nor used (the space is any real inner product
  space).
- **Extended-valued `h`.** Lean uses a real-valued `h` together with a set `D` on which `h` is
  convex, instead of `h : E -> (-inf, +inf]`; values outside `D` are never used. Indicator
  functions are `D = C`, `h = 0`.
- **Gradient.** The gradient is an explicit map `f'` with the derivative property at every
  point (`HasGradAt`).
- **Exactness.** No supremum-type "worst-case value" is defined. Exactness is the statement
  that a number is the greatest element (`IsGreatest`) of the set of gaps of instances with
  `||x_0 - x_*|| = R`, where the instances in that set have finite-valued continuous `h`
  (`D = univ`). The upper bounds themselves are proved for a general domain `D`; that the
  exact value is the same over the larger class follows on paper but is not a Lean statement.
  The step from `||x_0 - x_*||^2` to `R^2` under `||x_0 - x_*|| <= R` is not stated separately.
- **General `L`.** The rescaling is not formalised as a bijection between classes of instances;
  upper bounds are scaled down and instances scaled up separately and then combined.

Where Lean proves less than the paper states
- **Dimension one** is formalised on `E = ℝ`, not on an arbitrary one-dimensional space; the
  statement about the best stepsize on the line only through `W₁ (313/200) < W (3/2) = 1/6`
  (existence and uniqueness of the minimiser `alpha_1` and monotonicity of `W₁` are not
  formalised).
- **Silver schedules.** The upper bounds hold in every real inner product space, but the
  lower-bound instances, and hence `silver3_exact`, `silver7_exact`, `silver15_exact`,
  `silver31_exact` and their general-`L` versions, are for `E = ℝ` only (embedding the line into
  a general space is not formalised). Of the two extremal instances given in the paper for three
  and seven steps only `f = 0`, `h = a|x|` is formalised.
- **Stepwise composition rule.** Formalised for `L = 1` only, with the subgradient `s_n` generated
  by the last step; the remark on general `L` and on steps at most `1/L`, the proposition "no step
  of length 2 from the zero state" and the optimality of the update for the displayed multipliers
  are not formalised. Of the table of examples, the rows `(sqrt 2)`, `(3/2, 3/2)`, `(1, 8/5)`,
  `(8/5, 1, 31/20)` and the break of `(sqrt 2, 2)` are formalised (`chainV5a`, `chainV5g`,
  `chainV5c`, `chainNov`, `chainV5e_breaks`); the breaks of `(8/5, 3/2)` and `(6/5, 9/5)` are
  checked only by `verify/thmD1_verify.py`. `chainV5b` (the schedule `(1, 1)`) is an additional
  example that is not in the table.
- **Best stepsize.** Lean proves that `3/2` is the unique minimiser of `W` over `alpha > 0`
  and that `W` is continuous on `(0,2)`; strict monotonicity statements are not formalised.
- **Dimension hypothesis.** `2 <= finrank` excludes infinite-dimensional spaces (Mathlib's
  `finrank` is 0 there); these are covered by the versions with `1 < Module.rank`.
- **Projected gradient descent.** Only the two middle-regime instances and the upper bound are
  formalised; the two outer-regime projected instances and the strict infeasibility of the
  starting point in the first instance are not. The feasible-start instance is the second
  component of `lower_mid_projected`.
- **Not formalised at all:** the order-sensitivity proposition (one-sided Huber instances),
  the two-step rational certificate for `(6/5, 9/5)`, the second seven-step certificate
  (`silver7_certificate_s37.json`), the chain certificates for `k = 2, 3`
  (`silverE_chain_k2.json`, `silverE_chain_k3.json`; not used in any proof), and everything
  numerical.

Where Lean proves more
- The silver upper bounds hold for an arbitrary comparison point of `D`, not only a minimiser.

Other points
- **Heartbeat limit.** The generated files switch off the default elaboration time limit
  (`set_option maxHeartbeats 0 in`): `CertSilver7.lean` for two declarations
  (`silver7_identity`, which also raises `maxRecDepth`, and `cert_silver7`), `CertSilver15.lean`
  for 10 and `CertSilver31.lean` for 18 declarations, each of these together with
  `set_option maxRecDepth 100000 in`. No other file changes these limits.
- **`sqrt 2` in the generated files.** The certificate identities are proved with a free
  symbol `r` and the hypothesis `r^2 = 2` (the generators reduce modulo `r^2 - 2` exactly;
  in the 15- and 31-step files each link identity carries an explicit multiple of `r^2 - 2`);
  the theorems with `Real.sqrt 2` are obtained by specialisation.
- **What the verification does not cover.** Lean and the scripts verify the formal statements
  and the algebraic identities. They do not verify the comparison with earlier bounds in the
  literature, the existence of prox points, or any numerical statement.
- The certificates for the silver schedules and for the two-step schedule were found by
  numerical search followed by rounding and an exact solve; they are not unique and no
  structure is claimed for them. The search code is not part of this repository.
- **Names.** File and declaration names carry historical working labels (see "Naming" in
  Section 1): `D1` stands for the stepwise composition rule, `SilverE` / `silverE` for the chain
  certificates of the 15- and 31-step schedules, `V5*` and `Nov` for examples of the stepwise
  rule.

## 6. AI use

See `paper/ai_disclosure.md`.

## 7. License

Code and data (Lean sources, Python scripts, certificate files, result files): Apache License 2.0,
see `LICENSE`. Contents of `paper/` (text, figures, tables): CC BY 4.0, see `LICENSE-paper.md`.

## 8. Citation

```bibtex
@misc{li2026proxexactrates,
  author       = {Junqian Li},
  title        = {Exact Worst-Case Rates of Proximal Gradient Descent with Long Stepsizes:
                  A Dimension-Dependent One-Step Rate and Two Silver Schedules},
  year         = {2026},
  howpublished = {\url{https://github.com/lijunqian0818-ai/prox-exact-rates}},
  note         = {Paper, Lean 4 proofs, certificates and verification scripts}
}
```
