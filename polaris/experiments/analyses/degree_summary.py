"""Summary of the per-node degree analysis (degree_analysis.py).

For each dataset and bin (degree, or local homophily), pools the test nodes of
the ten splits and reports the number of nodes, the accuracy of each model, and
the difference POLARIS - POLARIS-U of the printed accuracies, with a paired sign-flip
permutation test whose unit is the split (paired_split_test.py).

    python -m polaris.experiments.analyses.degree_summary <out_dir> > results/analyses/degree_summary.md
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
MODELS = ["polaris", "polaris_u"]
DEG_BINS = [("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), (">=5", 5, 10**9)]
H_BINS = [("h_i=0", -1, 0.0), ("0<h_i<0.5", 0.0, 0.5), ("h_i>=0.5", 0.5, 1.01)]


def load(d):
    out = {}
    for m in MODELS:
        recs = {}
        for f in sorted((ROOT / d / m).glob("split*.json")):
            r = json.loads(f.read_text())
            recs[r["split"]] = r
        if len(recs) == 10:
            out[m] = recs
    return out


def table(d, res, kind):
    ref = res["polaris"]
    rows = []
    bins = DEG_BINS if kind == "deg" else H_BINS
    for name, lo, hi in bins:
        sel = {m: [] for m in res}
        ids = []
        for s in range(10):
            deg = np.array(ref[s]["degree"])
            hl = np.array([np.nan if v is None else v for v in ref[s]["local_h"]])
            if kind == "deg":
                mask = (deg >= lo) & (deg <= hi)
            else:
                with np.errstate(invalid="ignore"):
                    if name == "h_i=0":
                        hm = hl == 0
                    elif name == "0<h_i<0.5":
                        hm = (hl > 0) & (hl < 0.5)
                    else:
                        hm = hl >= 0.5
                mask = (deg > 0) & hm
            for m in res:
                assert res[m][s]["test_nodes"] == ref[s]["test_nodes"]
                sel[m].append(np.array(res[m][s]["correct"])[mask])
            ids.append(np.full(int(mask.sum()), s))   # split of each prediction
        c = {m: np.concatenate(v) for m, v in sel.items()}
        n = len(c["polaris"])
        if n == 0:
            continue
        acc = {m: 100 * c[m].mean() for m in c}
        row = [name, str(n)] + [f"{acc[m]:.1f}" for m in MODELS if m in acc]
        diff = float(f"{acc['polaris']:.1f}") - float(f"{acc['polaris_u']:.1f}")   # difference of the printed accuracies
        row += [f"{diff:+.1f}", f"{split_sign_flip_p(np.concatenate(ids), c['polaris'], c['polaris_u']):.3f}"]
        rows.append(row)
    head = ["bin", "n", "POLARIS", "POLARIS-U", "POLARIS - POLARIS-U", "p (split permutation)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


print("# POLARIS vs POLARIS-U by degree and local homophily (Supp. Table S25)\n")
print("Test nodes pooled over the 10 splits (Cora: 10 seeds on the public split); a node can be predicted in several splits. Accuracy in %; p: paired sign-flip permutation test with the split as the unit (exact).\n")
for d in DATASETS:
    res = load(d)
    if not {"polaris", "polaris_u"} <= set(res):
        print(f"## {d}: incomplete ({sorted(res)})\n")
        continue
    deg = np.concatenate([np.array(res["polaris"][s]["degree"]) for s in range(10)])
    print(f"## {d} (test nodes: mean degree {deg.mean():.1f}, median {np.median(deg):.0f})\n")
    print("By degree:\n")
    print(table(d, res, "deg") + "\n")
    print("By local homophily (degree >= 1):\n")
    print(table(d, res, "h") + "\n")
