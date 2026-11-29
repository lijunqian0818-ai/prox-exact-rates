"""E3 driver: region where the sum rule F(x_n) - F_* = R^2 / (4 sum a_t) is numerically attained.

Families: two steps (a0, a1) on D2 = [0.05, 3.0] x [0.05, 2.2]; three steps (a, b, a) on
D3 = [0.05, 2.0] x [0.05, 2.6]  (experiments/PLAN.md section 6).  NUMERICAL EVIDENCE ONLY.

Usage (from the project root; <= 8 worker processes).  Version 3 (PLAN.md Section 14): run with
experiments/.venv/Scripts/python and PEP_RESULTS_VERSION=v3 (results go to experiments/results/v3/E3_sumrule/).
    python experiments/src/E3_sumrule/run_e3.py --smoke          # tiny version, ~1 minute
    python experiments/src/E3_sumrule/run_e3.py                  # full run
    python experiments/src/E3_sumrule/run_e3.py --stages grid_two,slices   # selected stages
Stages: grid_two grid_aba probes slices asym order firstround support special
Each stage writes its own CSV in experiments/results/E3_sumrule/ (smoke: .../smoke/).
"""
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NPROC = 8
SQ2 = float(np.sqrt(2.0))

# family -> (base, den, nx, ny): fine-lattice coordinate(i) = (base + i) / den, i = 0..8*nx
FAMILIES = {
    "two": dict(base=16, den=320, nx=118, ny=86, h0=0.025),   # [0.05,3.0] x [0.05,2.2]
    "aba": dict(base=8, den=160, nx=39, ny=51, h0=0.05),      # [0.05,2.0] x [0.05,2.6]
}
LMAX = 3  # h0 / 8
META = ["family", "kind", "tag", "i", "j", "x", "y"]
_LOG = None


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def steps_of(family, x, y):
    return [x, y] if family == "two" else [x, y, x]


class Lattice:
    def __init__(self, family, smoke=False):
        cfg = dict(FAMILIES[family])
        self.family = family
        self.base, self.den = cfg["base"], cfg["den"]
        self.nx, self.ny, self.h0 = cfg["nx"], cfg["ny"], cfg["h0"]
        self.lmax = LMAX
        self.stride = 1
        if smoke:  # coarse sub-lattice: level-0 spacing 8*h0, one refinement level
            self.stride = 8
            self.nx //= 8
            self.ny //= 8
            self.lmax = 1
        self.fin = 1 << LMAX  # fine units per (non-smoke) level-0 cell

    def coord(self, i):
        return float(Fraction(self.base + i, self.den))

    def cell_size(self, L):  # in fine units
        return (self.fin * self.stride) >> L

    def corners(self, cell):
        L, ci, cj = cell
        s = self.cell_size(L)
        return [(ci * s, cj * s), ((ci + 1) * s, cj * s), (ci * s, (cj + 1) * s),
                ((ci + 1) * s, (cj + 1) * s)]

    def inside(self, L, ci, cj):
        return 0 <= ci < self.nx << L and 0 <= cj < self.ny << L


def write_csv(path, rows, meta=META):
    keys = list(meta)
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_batch(pool, tasks, what=""):
    """tasks: list of (key, steps, support).  Returns {key: row}."""
    out = {}
    t0 = time.time()
    if not tasks:
        return out
    for k, (key, row) in enumerate(pool.imap_unordered(core.eval_task, tasks, chunksize=8)):
        out[key] = row
    cnt = {}
    for r in out.values():
        cnt[r["label"]] = cnt.get(r["label"], 0) + 1
    log("  batch %-22s %6d points  %.1fs  labels %s" % (what, len(tasks), time.time() - t0, cnt))
    return out


# ------------------------------------------------------------------------- adaptive grid
class Tree:
    def __init__(self, lat):
        self.lat = lat
        self.cells = {L: set() for L in range(lat.lmax + 1)}
        self.cells[0] = {(0, ci, cj) for ci in range(lat.nx) for cj in range(lat.ny)}
        self.subdivided = set()
        self.lab = {}     # (i, j) -> label
        self.rows = {}    # (i, j) -> row
        self.passes = 0

    def active(self, cell):
        labs = {self.lab[c] for c in self.lat.corners(cell)}
        return not (labs == {"holds"} or labs == {"fails"})

    def classify_nodes(self, pool, nodes, kind):
        lat = self.lat
        nodes = sorted(set(nodes) - set(self.lab))
        tasks = [((i, j), steps_of(lat.family, lat.coord(i), lat.coord(j)), lat.family == "aba")
                 for (i, j) in nodes]
        res = run_batch(pool, tasks, "%s/%s" % (lat.family, kind))
        for (i, j), row in res.items():
            row.update(family=lat.family, kind=kind, tag="", i=i, j=j, x=repr(lat.coord(i)),
                       y=repr(lat.coord(j)))
            self.rows[(i, j)] = row
            self.lab[(i, j)] = row["label"]

    def subdivide(self, pool, need, kind):
        new_nodes = []
        for cell in need:
            L, ci, cj = cell
            if cell in self.subdivided or L >= self.lat.lmax:
                continue
            self.subdivided.add(cell)
            for a in (0, 1):
                for b in (0, 1):
                    ch = (L + 1, 2 * ci + a, 2 * cj + b)
                    self.cells[L + 1].add(ch)
                    new_nodes.extend(self.lat.corners(ch))
        self.classify_nodes(pool, new_nodes, kind)

    def refine(self, pool):
        """Fixpoint of: every active cell and its ring of 8 neighbours (same level) is
        subdivided, down to level lmax; coarser leaves covering a ring position are split."""
        lat = self.lat
        while True:
            need = set()
            for L in range(lat.lmax + 1):
                for cell in self.cells[L]:
                    if not self.active(cell):
                        continue
                    _, ci, cj = cell
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if not lat.inside(L, ci + di, cj + dj):
                                continue
                            nb = (L, ci + di, cj + dj)
                            if nb in self.cells[L]:
                                if L < lat.lmax and nb not in self.subdivided:
                                    need.add(nb)
                            else:
                                for La in range(L - 1, -1, -1):
                                    anc = (La, (ci + di) >> (L - La), (cj + dj) >> (L - La))
                                    if anc in self.cells[La]:
                                        need.add(anc)
                                        break
            if not need:
                break
            self.passes += 1
            self.subdivide(pool, need, "refine_pass%d" % self.passes)

    def leaf_of(self, fi, fj):
        """Deepest cell containing the fine-lattice position (fi, fj) (floats allowed)."""
        lat = self.lat
        s0 = lat.cell_size(0)
        cell = (0, min(int(fi // s0), lat.nx - 1), min(int(fj // s0), lat.ny - 1))
        while cell in self.subdivided:
            L, ci, cj = cell
            s = lat.cell_size(L + 1)
            cell = (L + 1, min(int(fi // s), (lat.nx << (L + 1)) - 1),
                    min(int(fj // s), (lat.ny << (L + 1)) - 1))
        return cell

    def cell_class(self, cell):
        labs = {self.lab[c] for c in self.lat.corners(cell)}
        if labs == {"holds"}:
            return "holds"
        if labs == {"fails"}:
            return "fails"
        return "unresolved"

    def dump(self, outdir):
        lat = self.lat
        write_csv(os.path.join(outdir, "%s_nodes.csv" % lat.family),
                  [self.rows[k] for k in sorted(self.rows)])
        rows = []
        for L in range(lat.lmax + 1):
            for cell in sorted(self.cells[L]):
                _, ci, cj = cell
                s = lat.cell_size(L)
                rows.append(dict(level=L, ci=ci, cj=cj, i0=ci * s, j0=cj * s, size=s,
                                 x0=repr(lat.coord(ci * s)), x1=repr(lat.coord((ci + 1) * s)),
                                 y0=repr(lat.coord(cj * s)), y1=repr(lat.coord((cj + 1) * s)),
                                 leaf=int(cell not in self.subdivided),
                                 cls=self.cell_class(cell)))
        write_csv(os.path.join(outdir, "%s_cells.csv" % lat.family), rows,
                  meta=["level", "ci", "cj"])

    @classmethod
    def load(cls, lat, outdir):
        tr = cls(lat)
        with open(os.path.join(outdir, "%s_nodes.csv" % lat.family), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = (int(r["i"]), int(r["j"]))
                tr.rows[k] = r
                tr.lab[k] = r["label"]
        with open(os.path.join(outdir, "%s_cells.csv" % lat.family), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                cell = (int(r["level"]), int(r["ci"]), int(r["cj"]))
                tr.cells[cell[0]].add(cell)
                if r["leaf"] == "0":
                    tr.subdivided.add(cell)
        return tr


def stage_grid(pool, family, outdir, smoke):
    lat = Lattice(family, smoke)
    tr = Tree(lat)
    s0 = lat.cell_size(0)
    nodes = [(i * s0, j * s0) for i in range(lat.nx + 1) for j in range(lat.ny + 1)]
    log("grid %s: level-0 nodes %d (spacing %g)" % (family, len(nodes), lat.h0 * lat.stride))
    tr.classify_nodes(pool, nodes, "level0")
    tr.dump(outdir)
    tr.refine(pool)
    tr.dump(outdir)
    leaves = [c for L in tr.cells for c in tr.cells[L] if c not in tr.subdivided]
    cnt = {}
    for c in leaves:
        cnt[tr.cell_class(c)] = cnt.get(tr.cell_class(c), 0) + 1
    log("grid %s done: %d nodes, %d leaves %s, %d refinement passes"
        % (family, len(tr.rows), len(leaves), cnt, tr.passes))


# ------------------------------------------------------------------------- probes
def stage_probes(pool, outdir, smoke):
    for family in ("two", "aba"):
        lat = Lattice(family, smoke)
        tr = Tree.load(lat, outdir)
        s0 = lat.cell_size(0)
        xlo, xhi = lat.coord(0), lat.coord(lat.nx * s0)
        ylo, yhi = lat.coord(0), lat.coord(lat.ny * s0)
        allrows, mism = [], []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            npts = 30 if smoke else 1000
            P = np.column_stack([rng.uniform(xlo, xhi, npts), rng.uniform(ylo, yhi, npts)])
            tasks = [((seed, k), steps_of(family, float(x), float(y)), False)
                     for k, (x, y) in enumerate(P)]
            res = run_batch(pool, tasks, "%s/probe_seed%d" % (family, seed))
            for k, (x, y) in enumerate(P):
                row = res[(seed, k)]
                fi, fj = (x * lat.den - lat.base), (y * lat.den - lat.base)
                cell = tr.leaf_of(fi, fj)
                ccls = tr.cell_class(cell)
                row.update(family=family, kind="probe", tag="seed%d" % seed, i="", j="",
                           x=repr(float(x)), y=repr(float(y)), leaf_level=cell[0],
                           leaf_ci=cell[1], leaf_cj=cell[2], leaf_class=ccls,
                           mismatch=int(ccls != "unresolved" and row["label"] != ccls))
                allrows.append(row)
                if row["mismatch"]:
                    mism.append((fi, fj))
        write_csv(os.path.join(outdir, "%s_probes.csv" % family), allrows)
        log("probes %s: %d points, %d mismatches with homogeneous leaves"
            % (family, len(allrows), len(mism)))
        if mism:
            need_cells = set()
            for fi, fj in mism:
                ci, cj = int(fi // s0), int(fj // s0)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if lat.inside(0, ci + di, cj + dj):
                            need_cells.add((0, ci + di, cj + dj))
            for L in range(lat.lmax):
                cur = {c for c in tr.cells[L]
                       if (0, c[1] >> L, c[2] >> L) in need_cells and c not in tr.subdivided}
                tr.subdivide(pool, cur, "probe_refine_L%d" % (L + 1))
            tr.refine(pool)
            tr.dump(outdir)
            log("probes %s: refined around mismatches; nodes now %d" % (family, len(tr.rows)))


# ------------------------------------------------------------------------- slices
SLICES = {
    "two": [("x", v) for v in (0.25, 0.75, 1.25, 1.5, 2.0, 2.5)] +
           [("y", v) for v in (0.5, 1.0, 1.5)],
    "aba": [("x", v) for v in (0.5, 1.0, SQ2, 1.5, 1.8)] + [("y", v) for v in (1.0, 2.0, 2.4)],
}


def stage_slices(pool, outdir, smoke):
    for family in ("two", "aba"):
        lat = Lattice(family, False)
        lo = {"x": lat.coord(0), "y": lat.coord(0)}
        hi = {"x": lat.coord(8 * lat.nx), "y": lat.coord(8 * lat.ny)}
        fine = lat.h0 / 32
        rows = []
        slices = SLICES[family][:2] if smoke else SLICES[family]
        for fixed, val in slices:
            sweep = "y" if fixed == "x" else "x"
            npts = int(round((hi[sweep] - lo[sweep]) / 5e-3)) + 1
            ts = [round(lo[sweep] + 5e-3 * k, 10) for k in range(npts)]
            if smoke:
                ts = ts[::10]

            def mk(t):
                return steps_of(family, val, t) if fixed == "x" else steps_of(family, t, val)

            tag = "%s=%.6f" % (fixed, val)
            res = run_batch(pool, [(t, mk(t), family == "aba") for t in ts],
                            "%s/slice %s" % (family, tag))
            extra = []
            for t0, t1 in zip(ts[:-1], ts[1:]):
                l0, l1 = res[t0]["label"], res[t1]["label"]
                if l0 != l1 or "undetermined" in (l0, l1):
                    k0 = int(np.floor((t0 - lo[sweep]) / fine)) + 1
                    t = lo[sweep] + k0 * fine
                    while t < t1 - 1e-12:
                        if abs(t - t0) > 1e-12:
                            extra.append(round(t, 10))
                        t += fine
            extra = sorted(set(extra) - set(ts))
            res2 = run_batch(pool, [(t, mk(t), family == "aba") for t in extra],
                             "%s/slice %s fine" % (family, tag))
            for t, row in list(res.items()) + list(res2.items()):
                x, y = (val, t) if fixed == "x" else (t, val)
                row.update(family=family, kind="slice" if t in res else "slice_fine", tag=tag,
                           i="", j="", x=repr(float(x)), y=repr(float(y)), sweep=sweep,
                           t=repr(float(t)))
                rows.append(row)
        rows.sort(key=lambda r: (r["tag"], float(r["t"])))
        write_csv(os.path.join(outdir, "%s_slices.csv" % family), rows)


# ------------------------------------------------------------------------- asymmetric
def stage_asym(pool, outdir, smoke):
    rows = []
    rng_box = range(-2, 3) if not smoke else (-1, 1)
    tasks = []
    for i in rng_box:
        for j in rng_box:
            for l in rng_box:
                st = [SQ2 + 0.05 * i, 2.0 + 0.05 * j, SQ2 + 0.05 * l]
                tasks.append((("box", i, j, l), st, True))
    for seed in (0, 1, 2):
        rng = np.random.default_rng(1000 + seed)
        T = rng.uniform(0.05, 2.2, size=(10 if smoke else 200, 3))
        for k, st in enumerate(T):
            tasks.append((("rand", seed, k, 0), [float(a) for a in st], True))
    res = run_batch(pool, tasks, "asym")
    for key, st, _ in tasks:
        row = res[key]
        row.update(family="asym", kind=key[0],
                   tag=("i=%d,j=%d,l=%d" % key[1:]) if key[0] == "box" else "seed%d" % key[1],
                   i="", j="", x="", y="")
        rows.append(row)
    write_csv(os.path.join(outdir, "asym.csv"), rows)


# ------------------------------------------------------------------------- order checks
ORDER_TWO = [(0.5, 1.0), (1.0, 1.4), (1.2, 1.5), (1.7, 1.4), (1.6, 0.8),      # satisfy (5)
             (1.2, 1.8), (1.6, 1.6), (2.0, 1.0), (2.2, 0.5), (1.0, 2.0)]      # violate (5)
ORDER_ABA = [(SQ2, 2.0), (1.0, 1.8), (1.2, 2.0), (1.4, 2.2), (1.5, 1.0), (1.0, 0.5)]
ORDER_GEN = [(0.8, 1.4, 2.0), (1.1, 1.7, 1.3)]


def stage_order(pool, outdir, smoke):
    import itertools
    tasks = []
    for g, (a, b) in enumerate(ORDER_TWO):
        tasks.append((("two_pair%d" % g, "orig"), [a, b], False))
        tasks.append((("two_pair%d" % g, "reversed"), [b, a], False))
    for g, (a, b) in enumerate(ORDER_ABA):
        tasks.append((("three_group%d" % g, "(a,b,a)"), [a, b, a], True))
        tasks.append((("three_group%d" % g, "(a,a,b)"), [a, a, b], True))
        tasks.append((("three_group%d" % g, "(b,a,a)"), [b, a, a], True))
    for g, tri in enumerate(ORDER_GEN):
        for perm in itertools.permutations(range(3)):
            tasks.append((("general%d" % g, "perm%s" % "".join(map(str, perm))),
                          [tri[p] for p in perm], True))
    res = run_batch(pool, tasks, "order")
    rows = []
    for key, st, _ in tasks:
        row = res[key]
        row.update(family="order", kind=key[0], tag=key[1], i="", j="", x="", y="")
        rows.append(row)
    write_csv(os.path.join(outdir, "order.csv"), rows)


# ------------------------------------------------------------------------- first round
def stage_firstround(pool, outdir, smoke):
    src = os.path.join(ROOT, "experiments", "results", "sumrule_aba", "grid.csv")
    with open(src, encoding="utf-8") as fh:
        old = list(csv.DictReader(fh))
    if smoke:
        old = old[::40]
    tasks = [(k, [float(r["a"]), float(r["b"]), float(r["a"])], True) for k, r in enumerate(old)]
    res = run_batch(pool, tasks, "firstround")
    rows = []
    for k, r in enumerate(old):
        row = res[k]
        row.update(family="aba", kind="firstround", tag="", i="", j="", x=r["a"], y=r["b"],
                   first_holds=r["sumrule_holds"], first_rel_diff=r["rel_diff"],
                   first_status=r["solver_status"],
                   first_support_attains=r["thmB_support_attains_sumrule"],
                   label_changed=int((r["sumrule_holds"] == "1") != (row["label"] == "holds")))
        rows.append(row)
    write_csv(os.path.join(outdir, "firstround_resolved.csv"), rows)
    log("firstround: %d points, %d with label != first-round class"
        % (len(rows), sum(r["label_changed"] for r in rows)))


# ------------------------------------------------------------------------- Thm B support
def stage_support(pool, outdir, smoke):
    """Support-restricted dual on a uniform lattice of spacing h0/4 = 0.0125 over D3."""
    lat = Lattice("aba", False)
    stride = 16 if smoke else 2
    tasks = [((i, j), (lat.coord(i), lat.coord(j)))
             for i in range(0, 8 * lat.nx + 1, stride) for j in range(0, 8 * lat.ny + 1, stride)]
    t0 = time.time()
    rows = []
    for (i, j), row in pool.imap_unordered(core.support_task, tasks, chunksize=32):
        row.update(i=i, j=j)
        rows.append(row)
    rows.sort(key=lambda r: (r["i"], r["j"]))
    write_csv(os.path.join(outdir, "aba_support_grid.csv"), rows, meta=["i", "j", "a", "b"])
    log("support grid: %d points %.1fs, attains at %d" % (len(rows), time.time() - t0,
                                                          sum(r["sup_attains"] for r in rows)))


# ------------------------------------------------------------------------- special points
def stage_special(pool, outdir, smoke):
    pts = [("two", "(3/2,3/2)", [1.5, 1.5]), ("two", "(sqrt2,sqrt2)", [SQ2, SQ2]),
           ("aba", "silver (sqrt2,2,sqrt2)", [SQ2, 2.0, SQ2]),
           ("two", "(sqrt2,2)", [SQ2, 2.0]),
           ("aba", "(1.5,1.5,1.5)", [1.5, 1.5, 1.5])]
    res = run_batch(pool, [(k, p[2], True) for k, p in enumerate(pts)], "special")
    rows = []
    for k, (fam, tag, st) in enumerate(pts):
        row = res[k]
        row.update(family=fam, kind="special", tag=tag, i="", j="", x=repr(st[0]), y=repr(st[1]))
        rows.append(row)
    write_csv(os.path.join(outdir, "special.csv"), rows)


STAGES = ["grid_two", "grid_aba", "probes", "slices", "asym", "order", "firstround", "support",
          "special"]


def main():
    global _LOG
    smoke = "--smoke" in sys.argv
    stages = STAGES
    if "--stages" in sys.argv:
        stages = sys.argv[sys.argv.index("--stages") + 1].split(",")
    outdir = os.path.join(ROOT, "experiments", "results", os.environ.get("PEP_RESULTS_VERSION", ""), "E3_sumrule")
    if smoke:
        outdir = os.path.join(outdir, "smoke")
    os.makedirs(outdir, exist_ok=True)
    _LOG = os.path.join(outdir, "log.txt")
    import clarabel
    import scipy
    log("=== E3 run start; smoke=%s; stages=%s; python %s; numpy %s; scipy %s; clarabel %s; "
        "nproc=%d ===" % (smoke, stages, sys.version.split()[0], np.__version__,
                          scipy.__version__, clarabel.__version__, NPROC))
    log("settings: default=%s tight=%s; TOL_HOLD=%g TOL_FAIL=%g TOL_RES=%g"
        % (core.pep.SETTINGS["default"], core.pep.SETTINGS["tight"], core.TOL_HOLD,
           core.TOL_FAIL, core.TOL_RES))
    t00 = time.time()
    with mp.Pool(NPROC) as pool:
        for st in stages:
            t0 = time.time()
            log("--- stage %s ---" % st)
            if st == "grid_two":
                stage_grid(pool, "two", outdir, smoke)
            elif st == "grid_aba":
                stage_grid(pool, "aba", outdir, smoke)
            else:
                globals()["stage_" + st](pool, outdir, smoke)
            log("--- stage %s finished in %.1fs ---" % (st, time.time() - t0))
    log("=== E3 run end; total %.1fs ===" % (time.time() - t00))


if __name__ == "__main__":
    main()
