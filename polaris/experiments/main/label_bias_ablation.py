"""Training-only label bias (main paper, effect of the label-safe bias; Supp. Table S8):
POLARIS with and without it (use_disc_bias) on the same 10 Geom-GCN splits.

    python -m polaris.experiments.main.label_bias_ablation > results/main/label_bias_ablation.txt
"""
from __future__ import annotations

import argparse
import numpy as np
import torch

from polaris.data import load_dataset
from polaris.models import POLARIS
from polaris.training import train_polaris, TrainConfig

HETERO = ["Texas", "Wisconsin", "Cornell", "Actor"]


def acc_per_split(make, dname, splits, epochs, beta=0.0):
    accs = []
    for sp in range(splits):
        data, nf, ncls = load_dataset(dname, split=sp)
        torch.manual_seed(sp); np.random.seed(sp)
        m = make(nf, ncls)
        r = train_polaris(m, data, ncls, TrainConfig(epochs=epochs, beta=beta))
        accs.append(r["acc"])
    return np.array(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(4)
    H, L = args.hidden, args.depth

    print("=== Training-only label bias: ablation (POLARIS) ===", flush=True)
    print(f"{'dataset':<10}{'with bias':>14}{'no bias':>14}{'delta':>9}", flush=True)
    for dn in HETERO:
        with_b = acc_per_split(
            lambda nf, nc: POLARIS(nf, H, nc, L, agg="sum", signed=True, use_disc_bias=True),
            dn, args.splits, args.epochs)
        no_b = acc_per_split(
            lambda nf, nc: POLARIS(nf, H, nc, L, agg="sum", signed=True, use_disc_bias=False),
            dn, args.splits, args.epochs)
        d = with_b.mean() - no_b.mean()
        print(f"{dn:<10}{with_b.mean()*100:>9.1f}±{with_b.std()*100:.1f}"
              f"{no_b.mean()*100:>9.1f}±{no_b.std()*100:.1f}{d*100:>+9.1f}", flush=True)


if __name__ == "__main__":
    main()
