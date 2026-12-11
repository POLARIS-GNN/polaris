"""Tuned protocol (Supp. Table S4): each method with its own tuned settings, 3 seeds
(seed = split + 1000 r, r = 0, 1, 2) over the 10 Geom-GCN splits; per seed the mean
over splits, then mean +- sd over the 3 seeds (np.std, ddof 0). The POLARIS, GGCN
and GloGNN rows are those of Supp. Table S4; the ACM-GCN+ and LRGNN rows are
computed from the runs (configs acmgcnp_own and lrgnn_own, with _r1 and _r2).

    python -m polaris.experiments.analyses.tuned_protocol_table <out_root>/results
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
SUPP_T4 = {  # (acc, sd, ece, sd) in %, Supp. Table S4
    "POLARIS": {"Texas": (83.2, 1.6, 12.3, 1.0), "Wisconsin": (86.3, 0.8, 11.3, 1.0)},
    "GGCN": {"Texas": (83.9, 0.7, 13.5, 0.0), "Wisconsin": (86.0, None, 10.6, 1.0)},
    "GloGNN": {"Texas": (81.3, 1.6, 14.3, 2.0), "Wisconsin": (85.8, 1.2, 11.0, 1.0)},
}
NEW = {"ACM-GCN+ (authors' settings)": "acmgcnp_own", "LRGNN (authors' settings)": "lrgnn_own"}


def seed_means(cfg, d, key):
    out, missing = [], []
    for r, name in enumerate([cfg, f"{cfg}_r1", f"{cfg}_r2"]):
        vals = []
        for s in range(10):
            f = ROOT / d / name / "L4" / f"split{s}.json"
            if f.exists():
                vals.append(100 * json.loads(f.read_text())[key])
            else:
                missing.append((r, s))
        if len(vals) == 10:
            out.append(np.mean(vals))
    return out, missing


def cell(m, sd):
    return f"{m:.1f}" + ("" if sd is None else f" ± {sd:.1f}")


rows = []
for name, t in SUPP_T4.items():
    rows.append([name] + [x for d in ("Texas", "Wisconsin")
                          for x in (cell(t[d][0], t[d][1]), cell(t[d][2], t[d][3]))])
notes = []
for name, cfg in NEW.items():
    row = [name]
    for d in ("Texas", "Wisconsin"):
        for key in ("acc", "ece"):
            means, missing = seed_means(cfg, d, key)
            row.append(cell(np.mean(means), np.std(means)) + ("" if len(means) == 3 else f" ({len(means)}/3 seeds)")
                       if means else "–")
            if missing and key == "acc":
                notes.append(f"{name} {d}: missing (seed, split) {missing}")
    rows.append(row)

print("| Tuned (3 seeds × 10 splits) | Texas acc | Texas ECE ↓ | Wisconsin acc | Wisconsin ECE ↓ |")
print("|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(r) + " |")
for n in notes:
    print(f"\n{n}")
