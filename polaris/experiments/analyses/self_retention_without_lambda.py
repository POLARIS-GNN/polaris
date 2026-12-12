"""Self-retention without lambda (supplement, selectivity diagnostics): with the convex self-term
removed (lambda = 0, gate kept), does learned attention beat uniform attention, i.e.
does attention take over self-retention? Per graph and family: accuracy of the full
model, of lambda = 0 with learned and with uniform attention (paired Wilcoxon), and
the self-loop attention mass.

    python -m polaris.experiments.analyses.self_retention_without_lambda <out_root>/results
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1])
G = ["Roman-empire", "Amazon-ratings", "Minesweeper", "Texas", "Wisconsin", "Cornell", "Actor", "Cora"]


def runs(d, c):
    return {int(f.stem[5:]): json.loads(f.read_text())
            for f in (ROOT / d / c / "L4").glob("split*.json")
            if f.name.count(".") == 1}


def acc(r):
    return 100 * np.mean([x["acc"] for x in r.values()]) if r else np.nan


def self_mass(r):
    return np.mean([np.mean([l["self_mass"] for l in x["diag"]["layers"]]) for x in r.values()]) if r else np.nan


def p(a, b):
    s = sorted(set(a) & set(b))
    if len(s) < 5:
        return "–"
    x, y = [a[i]["acc"] for i in s], [b[i]["acc"] for i in s]
    return "1.000" if np.allclose(x, y) else f"{wilcoxon(x, y).pvalue:.3f}"


print("# Self-retention without lambda (lambda = 0, gate kept): learned vs uniform attention\n")
print("Accuracy in % (10 splits; Cora: 10 seeds), paired Wilcoxon p over the splits.\n")
print("| family | graph | full model | λ=0, learned | λ=0, uniform | learned − uniform (p) | self mass learned / uniform |")
print("|---|---|---|---|---|---|---|")
for fam, full, lrn, uni in [("S", "polaris", "lam0_s", "lam0_unif_s"), ("U", "polaris_u", "lam0_u", "lam0_unif_u")]:
    for d in G:
        F, A, B = runs(d, full), runs(d, lrn), runs(d, uni)
        n = "" if len(A) == len(B) == 10 else f" (n={len(A)}/{len(B)})"
        print(f"| {fam} | {d} | {acc(F):.1f} | {acc(A):.1f} | {acc(B):.1f} | "
              f"{acc(A) - acc(B):+.1f} ({p(A, B)}){n} | {self_mass(A):.3f} / {self_mass(B):.3f} |")
