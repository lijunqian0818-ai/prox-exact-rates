# paper/

LaTeX sources and PDF of the paper

> Junqian Li (University of Michigan, Ann Arbor), *Exact Worst-Case Rates of Proximal Gradient Descent with Long Stepsizes: A Dimension-Dependent One-Step Rate and Two Silver Schedules*.

- `main.pdf` — compiled paper.
- `main.tex`, `appendix_proofs.tex`, `appendix_experiments.tex`, `references.bib` — sources
  (`pdflatex main && bibtex main && pdflatex main && pdflatex main`).
- `generated/` — LaTeX fragments generated from the certificate files and the Lean sources
  (see `../verify/gen_cert_tables.py`, `../verify/gen_lean_statements.py`).
- `figures/`, `tables/` — figures and tables produced by the scripts in `../experiments/`.
- `ai_disclosure.md` — statement on the use of AI systems.

The paper and figures are licensed under CC BY 4.0 (see `../LICENSE-paper.md`).
