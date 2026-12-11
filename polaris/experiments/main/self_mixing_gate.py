#!/usr/bin/env python
"""Self-mixing and gate ablation (Table 6), signed POLARIS, 10 Geom-GCN splits:
  full             learned lambda and gate (the model)
  fix-lam-0.5      lambda fixed at 0.5, gate on
  fix-lam-0.0      lambda fixed at 0, gate on
  no-gate          learned lambda, no gate
  lam-half-no-gate lambda fixed at 0.5, no gate
  lam0-no-gate     lambda fixed at 0, no gate

    python -m polaris.experiments.main.self_mixing_gate   # -> results/main/self_mixing_gate.txt
"""
from __future__ import annotations
import argparse
import numpy as np
import torch

from polaris.data import load_dataset
from polaris.models import POLARIS
from polaris.training import train_polaris, TrainConfig

HETERO = ["Texas", "Wisconsin", "Cornell", "Actor"]
VARIANTS = {
    "full":           dict(signed=True),
    "fix-lam-0.5":    dict(signed=True, fixed_lam=0.5),
    "fix-lam-0.0":    dict(signed=True, fixed_lam=0.0),
    "no-gate":        dict(signed=True, use_gate=False),
    "lam-half-no-gate": dict(signed=True, fixed_lam=0.5, use_gate=False),
    "lam0-no-gate":     dict(signed=True, fixed_lam=0.0, use_gate=False),
}


def acc_over_splits(kw, dname, splits, epochs, H, L):
    accs = []
    for sp in range(splits):
        data, nf, ncls = load_dataset(dname, split=sp)
        torch.manual_seed(sp); np.random.seed(sp)
        m = POLARIS(nf, H, ncls, L, agg="sum", **kw)
        r = train_polaris(m, data, ncls, TrainConfig(epochs=epochs, beta=0.0))
        accs.append(r["acc"])
    return 100.0 * np.mean(accs), 100.0 * np.std(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--out", default="results/main/self_mixing_gate.txt")
    args = ap.parse_args()
    torch.set_num_threads(4)

    names = list(VARIANTS)
    with open(args.out, "w") as f:
        f.write(f"lambda / gate ablation (signed POLARIS) | depth {args.depth}, "
                f"hidden {args.hidden}, {args.splits} Geom-GCN splits\n\n")
        f.write(f"{'variant':>16}" + "".join(f"{d:>11}" for d in HETERO) + "\n")
        f.flush()
        for v in names:
            row = f"{v:>16}"
            for dn in HETERO:
                mean, std = acc_over_splits(VARIANTS[v], dn, args.splits,
                                            args.epochs, args.hidden, args.depth)
                row += f"{mean:>7.1f}±{std:>3.1f}"
            f.write(row + "\n"); f.flush()
            print(row, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
