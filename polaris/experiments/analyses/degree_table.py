"""LaTeX rows of Supp. Table S25 (per-node degree analysis, POLARIS vs POLARIS-U);
p: paired sign-flip permutation test with the split as the unit (paired_split_test.py).

    python -m polaris.experiments.analyses.degree_table <out_dir> > degree_table.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # repository root
from polaris.experiments.analyses.paired_split_test import split_sign_flip_p  # noqa: E402

ROOT = Path(sys.argv[1])
DATASETS = ["Texas", "Wisconsin", "Cornell", "Actor", "Cora",
            "Roman-empire", "Amazon-ratings", "Minesweeper"]
SHORT = {"Roman-empire": "Roman-emp.", "Amazon-ratings": "Amazon-rat."}
DEG = [("$d=0$", 0, 0), ("$1\\le d\\le2$", 1, 2), ("$3\\le d\\le4$", 3, 4), ("$d\\ge5$", 5, 10**9)]
HL = [("$h_i=0$", "zero"), ("$0<h_i<\\tfrac12$", "low"), ("$h_i\\ge\\tfrac12$", "high")]


def load(d, m):
    recs = {}
    for f in (ROOT / d / m).glob("split*.json"):
        r = json.loads(f.read_text()); recs[r["split"]] = r
    return recs if len(recs) == 10 else None


def fmt_p(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


rows = []
for d in DATASETS:
    S, U = load(d, "polaris"), load(d, "polaris_u")
    if S is None or U is None:
        continue
    deg = np.concatenate([S[s]["degree"] for s in range(10)])
    hl = np.concatenate([[np.nan if v is None else v for v in S[s]["local_h"]] for s in range(10)])
    cs = np.concatenate([S[s]["correct"] for s in range(10)])
    cu = np.concatenate([U[s]["correct"] for s in range(10)])
    ids = np.concatenate([np.full(len(S[s]["test_nodes"]), s) for s in range(10)])   # split of each prediction
    for s in range(10):
        assert S[s]["test_nodes"] == U[s]["test_nodes"]
    bins = [(lab, (deg >= lo) & (deg <= hi)) for lab, lo, hi in DEG]
    with np.errstate(invalid="ignore"):
        bins += [(HL[0][0], (deg > 0) & (hl == 0)), (HL[1][0], (deg > 0) & (hl > 0) & (hl < 0.5)),
                 (HL[2][0], (deg > 0) & (hl >= 0.5))]
    first = True
    for lab, m in bins:
        n = int(m.sum())
        if n == 0:
            continue
        a, b = 100 * cs[m].mean(), 100 * cu[m].mean()
        name = SHORT.get(d, d) if first else ""
        first = False
        rows.append(f"{name} & {lab} & {n} & {a:.1f} & {b:.1f} & ${float(f'{a:.1f}') - float(f'{b:.1f}'):+.1f}$ & {fmt_p(split_sign_flip_p(ids[m], cs[m], cu[m]))} \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
print("\n".join(rows))
