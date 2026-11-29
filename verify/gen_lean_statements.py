"""Copy the statements of the main Lean theorems, verbatim, into LaTeX.

Reads (read-only) the Lean sources
    ProxExactRates/ProxExactRates/*.lean          (project working tree), or
    lean/ProxExactRates/*.lean                    (public repository layout; script in verify/)
Writes
    paper/generated/lean_statements.tex    one \\subsubsection-free block per group, each
                                           statement inside a verbatim environment
    paper/generated/lean_unicode.tex       definitions that let pdfLaTeX print the non-ASCII
                                           characters occurring in those statements

Nothing is typed by hand: every line inside a verbatim environment is a line of a .lean file
(for theorems: from the keyword `theorem` up to, and excluding, the `:=` that starts the proof;
for definitions and structures: the whole declaration).  The script checks this by a read-back:
it parses the generated file, and tests that every verbatim line (minus the `-- file:line`
header) is a substring of the corresponding source line.

Usage:  python paper/gen_lean_statements.py      (prints SELF-CHECK: PASS on success)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN = ROOT / "ProxExactRates" / "ProxExactRates"
if not LEAN.is_dir():
    LEAN = ROOT / "lean" / "ProxExactRates"
OUT = ROOT / "paper" / "generated"

# (group title, label suffix, [(file, declaration name, with_context)])
GROUPS = [
    ("Basic definitions", "defs", [
        ("Defs.lean", "HasGradAt", True),
        ("Defs.lean", "GradLipschitz", False),
        ("Defs.lean", "IsProxWithin", False),
        ("Defs.lean", "IsMinimizerWithin", False),
    ]),
    ("One step: the constant, the upper bound and the exact value", "onestep", [
        ("OneStepExact.lean", "W", False),
        ("OneStepExact.lean", "one_step_le_W", True),
        ("OneStepLower.lean", "OneStepInstance", True),
        ("OneStepExact.lean", "gapSet", False),
        ("OneStepExact.lean", "one_step_exact", False),
        ("GeneralL.lean", "OneStepInstanceL", True),
        ("GeneralL.lean", "gapSetL", False),
        ("GeneralL.lean", "one_step_exact_general_L", True),
        ("OrthoPair.lean", "one_step_exact_general_L_of_one_lt_rank", True),
        ("OrthoPair.lean", "one_step_exact_general_L_of_two_le_finrank", False),
    ]),
    ("One step on the real line", "dimone", [
        ("OneDim.lean", "W\u2081", False),
        ("OneDim.lean", "one_step_exact_real_W\u2081", False),
        ("OneDim.lean", "W\u2081_lt_W", False),
    ]),
    ("Three-step silver schedule", "silver3", [
        ("CertSilver3.lean", "silver3_rate_prox", True),
        ("Silver3Lower.lean", "silver3_exact", False),
    ]),
    ("Seven-step silver schedule", "silver7", [
        ("CertSilver7.lean", "silver7_rate_prox", True),
        ("Silver7Lower.lean", "silver7_exact", False),
    ]),
    ("Projected gradient descent", "proj", [
        ("Projected.lean", "ProjInstance", True),
        ("Projected.lean", "ProjInstance.gap_le", False),
        ("Projected.lean", "lower_mid_projected", False),
        ("Projected.lean", "W_attained_projected_mid", False),
    ]),
]

# non-ASCII characters -> LaTeX (math mode unless noted)
UNI = {
    "\u211d": r"\ensuremath{\mathbb{R}}", "\u03b1": r"\ensuremath{\alpha}",
    "\u2016": r"\ensuremath{\Vert}", "\u27ea": r"\ensuremath{\langle}",
    "\u27eb": r"\ensuremath{\rangle}", "\u2192": r"\ensuremath{\to}",
    "\u2200": r"\ensuremath{\forall}", "\u2203": r"\ensuremath{\exists}",
    "\u2227": r"\ensuremath{\wedge}", "\u2228": r"\ensuremath{\vee}",
    "\u2264": r"\ensuremath{\le}", "\u2265": r"\ensuremath{\ge}", "\u2260": r"\ensuremath{\ne}",
    "\u2208": r"\ensuremath{\in}", "\u2022": r"\ensuremath{\bullet}",
    "\u2081": r"\ensuremath{{}_{1}}", "\u2080": r"\ensuremath{{}_{0}}",
    "\u2082": r"\ensuremath{{}_{2}}", "\u2194": r"\ensuremath{\leftrightarrow}",
    "\u207b": r"\ensuremath{{}^{-}}", "\u00b9": r"\ensuremath{{}^{1}}",
    "\u00b2": r"\ensuremath{{}^{2}}", "\u21a6": r"\ensuremath{\mapsto}",
    "\u27e8": r"\ensuremath{\langle}", "\u27e9": r"\ensuremath{\rangle}",
    "\u2223": r"\ensuremath{\mid}", "\u00b7": r"\ensuremath{\cdot}",
}

DECL = re.compile(r"^(?:private |protected )?(?:noncomputable )?(theorem|lemma|def|structure)\s+(\S+)")


def load(fname: str) -> list[str]:
    return (LEAN / fname).read_text(encoding="utf-8").split("\n")


def find_decl(lines: list[str], name: str) -> tuple[int, str]:
    hits = [(i, m.group(1)) for i, l in enumerate(lines)
            if (m := DECL.match(l)) and m.group(2) == name]
    if len(hits) != 1:
        raise SystemExit(f"declaration {name!r}: {len(hits)} matches")
    return hits[0]


def extract(lines: list[str], name: str) -> tuple[int, list[str]]:
    i, kind = find_decl(lines, name)
    out = []
    if kind in ("def", "structure"):
        j = i
        while j < len(lines) and lines[j].strip():
            out.append(lines[j])
            j += 1
        return i, out
    j = i
    while True:                                  # theorem: stop at the ':=' that starts the proof
        l = lines[j]
        k = l.rfind(":=")
        if k >= 0 and l[k:].strip() in (":=", ":= by"):
            if l[:k].strip():
                out.append(l[:k].rstrip())
            return i, out
        out.append(l)
        j += 1
        if j >= len(lines) or not lines[j].strip():
            raise SystemExit(f"{name}: end of statement not found")


def context(lines: list[str], upto: int) -> list[tuple[int, str]]:
    """`variable` lines in force at line `upto` (sections/namespaces closed before are dropped)."""
    stack: list[list[tuple[int, str]]] = [[]]
    in_comment = False
    for i, l in enumerate(lines[:upto]):
        if in_comment or l.lstrip().startswith("/-"):      # skip block comments / docstrings
            in_comment = "-/" not in l
            continue
        if re.match(r"^(section|namespace)\b", l):
            stack.append([])
        elif re.match(r"^end\b", l) and len(stack) > 1:
            stack.pop()
        elif l.startswith("variable "):
            stack[-1].append((i, l))
    return [v for lvl in stack for v in lvl]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tex = ["% AUTO-GENERATED by paper/gen_lean_statements.py from the Lean sources -- do not edit by hand.\n"]
    record: list[tuple[str, int, str]] = []       # (file, 0-based line, emitted text)
    used = set()
    for title, lab, items in GROUPS:
        tex.append(f"\n\\paragraph{{{title}.}}\\label{{app:lean:{lab}}}\n")
        for fname, name, with_ctx in items:
            lines = load(fname)
            i, stmt = extract(lines, name)
            block = [f"-- {fname}, line {i + 1}"]
            if with_ctx:
                for ci, cl in context(lines, i):
                    block.append(cl)
                    record.append((fname, ci, cl))
            for k, l in enumerate(stmt):
                block.append(l)
                record.append((fname, i + k, l))
            for l in block:
                if len(l) > 100:
                    raise SystemExit(f"{fname}:{name}: line longer than 100 characters")
                used.update(ch for ch in l if ord(ch) > 127)
            tex.append("\\begin{verbatim}\n" + "\n".join(block) + "\n\\end{verbatim}\n")
    missing = sorted(used - set(UNI))
    if missing:
        raise SystemExit("no LaTeX mapping for: " + " ".join(f"U+{ord(c):04X}" for c in missing))
    (OUT / "lean_statements.tex").write_text("".join(tex), encoding="utf-8", newline="\n")
    uni = ["% AUTO-GENERATED by paper/gen_lean_statements.py -- do not edit by hand.\n",
           "% Lets pdfLaTeX (inputenc utf8) print the non-ASCII characters of the Lean statements.\n",
           "\\makeatletter\n",
           "\\providecommand{\\leanuc}[1]{\\makebox[0.525em][c]{#1}}\n"]
    for ch in sorted(used):
        uni.append(f"\\@namedef{{u8:\\detokenize{{{ch}}}}}{{\\leanuc{{{UNI[ch]}}}}}% U+{ord(ch):04X}\n")
    uni.append("\\makeatother\n")
    (OUT / "lean_unicode.tex").write_text("".join(uni), encoding="utf-8", newline="\n")

    # read-back: every emitted line is (a prefix-substring of) the source line it claims to be
    ok = True
    back = (OUT / "lean_statements.tex").read_text(encoding="utf-8")
    vlines = [l for blk in re.findall(r"\\begin\{verbatim\}\n(.*?)\n\\end\{verbatim\}", back, re.S)
              for l in blk.split("\n") if not l.startswith("-- ")]
    ok = ok and len(vlines) == len(record)
    for got, (fname, li, _) in zip(vlines, record):
        src = load(fname)[li]
        ok = ok and (got == src or (src.startswith(got) and src[len(got):].strip() in (":=", ":= by")))
    n = sum(len(it) for _, _, it in GROUPS)
    print(f"{n} declarations, {len(vlines)} source lines, {len(used)} non-ASCII characters")
    print("SELF-CHECK:", "PASS" if ok else "FAIL",
          "(every verbatim line equals its Lean source line, up to the trailing ':=')")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
