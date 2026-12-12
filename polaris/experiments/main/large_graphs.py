#!/usr/bin/env python
"""Large heterophilous graphs (Table 4; Platonov et al., 2023): Roman-empire,
Amazon-ratings and Minesweeper, 10 splits, accuracy, ROC-AUC, ECE, NLL and Brier
score, with paired Wilcoxon tests of POLARIS against the baselines.

    python -m polaris.experiments.main.large_graphs > results/main/large_graphs.txt
"""
from __future__ import annotations

import argparse
import numpy as np
import torch
from scipy.stats import wilcoxon

from polaris.data import load_dataset, edge_homophily
from polaris.models import POLARIS, GCN, GCNII, FAGCN, LINKX
from polaris.training import train_polaris, TrainConfig

DATASETS = ["Roman-empire", "Amazon-ratings", "Minesweeper"]
MODELS = ["GCN-1hop", "GCNII", "FAGCN", "LINKX", "POLARIS-U", "POLARIS"]
# GGCN/GloGNN omitted: dense O(n^2) adjacency OOMs on these 10-25k-node graphs.
METRICS = ["acc", "auc", "ece", "nll", "brier"]


def build(name, nf, hid, ncls, L, n_nodes):
    if name == "GCN-1hop": return GCN(nf, hid, ncls, 1), 0.0   # one GCN layer (1-hop)
    if name == "GCNII":  return GCNII(nf, hid, ncls, layers=L), 0.0
    if name == "FAGCN":  return FAGCN(nf, hid, ncls, layers=L), 0.0
    if name == "LINKX":  return LINKX(nf, hid, ncls, n_nodes, dropout=0.5), 0.0
    if name == "POLARIS-U":    return POLARIS(nf, hid, ncls, L, agg="sum"), 0.0
    if name == "POLARIS":  return POLARIS(nf, hid, ncls, L, agg="sum", signed=True), 0.0
    raise ValueError(name)


def run_one(name, dname, nf, ncls, hid, L, epochs, splits):
    """Return dict metric -> array over splits."""
    rows = {m: [] for m in METRICS}
    for sp in range(splits):
        data, nf2, ncls2 = load_dataset(dname, split=sp)
        torch.manual_seed(sp); np.random.seed(sp)
        m, beta = build(name, nf2, hid, ncls2, L, data.num_nodes)
        r = train_polaris(m, data, ncls2, TrainConfig(epochs=epochs, beta=beta))
        for k in METRICS:
            rows[k].append(r[k])
    return {k: np.array(v) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--splits", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(4)

    for dname in DATASETS:
        data, nf, ncls = load_dataset(dname, split=0)
        h = edge_homophily(data)
        print(f"\n=== {dname} | {data.num_nodes} nodes, {ncls} classes, "
              f"h={h:.3f} | {args.splits} splits ===", flush=True)
        print(f"{'model':<10}" + "".join(f"{m:>9}" for m in METRICS), flush=True)
        results = {}
        for name in MODELS:
            res = run_one(name, dname, nf, ncls, args.hidden, args.depth,
                          args.epochs, args.splits)
            results[name] = res
            cells = "".join(f"{res[k].mean():>9.3f}" for k in METRICS)
            print(f"{name:<10}{cells}", flush=True)
        # significance (Table 4, last column): POLARIS vs the strongest baseline,
        # on accuracy (AUC on the binary Minesweeper), paired over the splits
        key = "auc" if ncls == 2 else "acc"
        base = max((m for m in MODELS if not m.startswith("POLARIS")),
                   key=lambda m: results[m][key].mean())
        a, b = results["POLARIS"][key], results[base][key]
        try:
            p = wilcoxon(a, b).pvalue
        except ValueError:
            p = float("nan")
        diff = f"{a.mean() - b.mean():+.3f}" if key == "auc" else f"{100 * (a.mean() - b.mean()):+.1f}"
        name = "accuracy" if key == "acc" else "AUC"
        print(f"  -> POLARIS vs {base} (strongest baseline), {name}: mean diff {diff}, "
              f"Wilcoxon p={p:.4f}", flush=True)
    print("\nGGCN and GloGNN (dense O(n^2) adjacency) run out of memory on these graphs.", flush=True)


if __name__ == "__main__":
    main()
