#!/usr/bin/env python
"""Attention entropy against edge homophily (Figure 2). For each graph, trains POLARIS
with a free temperature and reports the edge homophily h, the mean attention entropy
H_i at inference, H_i normalised by log|N~(i)|, the learned temperature (mean over
layers) and the accuracy. The figure itself is drawn by plot_entropy_vs_homophily.py.

    python -m polaris.experiments.main.entropy_vs_homophily > results/main/entropy_vs_homophily.txt
"""
from __future__ import annotations

import argparse
import numpy as np
import torch

from polaris.data import load_dataset, entropy_ceiling, edge_homophily
from polaris.models import POLARIS
from polaris.training import train_polaris, TrainConfig

DATASETS = ["Texas", "Cornell", "Wisconsin", "Actor", "Citeseer", "Pubmed", "Cora"]


def n_splits(dname, requested):
    return 1 if dname in ("Cora", "Citeseer", "Pubmed") else requested


def mean_tau(model):
    return float(np.mean([l.tau.item() for l in model.layers]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.0, help="0=POLARIS free temp")
    args = ap.parse_args()
    torch.set_num_threads(4)

    print(f"Mechanism probe | depth {args.depth}, hidden {args.hidden}, "
          f"beta {args.beta}\n", flush=True)
    print(f"{'dataset':<10}{'h':>7}{'ceil':>7}{'H_i':>9}{'H_i/ceil':>10}"
          f"{'tau':>7}{'acc':>8}", flush=True)

    rows = []
    for dname in DATASETS:
        data0, nf, ncls = load_dataset(dname, split=0)
        h = edge_homophily(data0)
        ceil = entropy_ceiling(data0)
        Hs, taus, accs = [], [], []
        for sp in range(n_splits(dname, args.splits)):
            data, nf, ncls = load_dataset(dname, split=sp)
            torch.manual_seed(sp); np.random.seed(sp)
            model = POLARIS(nf, args.hidden, ncls, args.depth, agg="sum")
            r = train_polaris(model, data, ncls,
                          TrainConfig(epochs=args.epochs, beta=args.beta))
            Hs.append(r["agg_entropy"]); accs.append(r["acc"])
            taus.append(mean_tau(model))
        H, tau, acc = np.mean(Hs), np.mean(taus), np.mean(accs)
        rows.append((dname, h, ceil, H, H / ceil, tau, acc))
        print(f"{dname:<10}{h:>7.3f}{ceil:>7.3f}{H:>9.3f}{H/ceil:>10.3f}"
              f"{tau:>7.3f}{acc:>8.3f}", flush=True)

    # correlation: does normalised entropy rise with homophily?
    hs = np.array([r[1] for r in rows])
    norm_H = np.array([r[4] for r in rows])
    if len(hs) > 2:
        c = np.corrcoef(hs, norm_H)[0, 1]
        print(f"\nPearson corr( homophily h , normalised H_i/ceil ) = {c:+.3f}",
              flush=True)
        print("(positive => more homophilous graphs use higher-entropy / less "
              "selective attention, as the theory predicts)", flush=True)


if __name__ == "__main__":
    main()
