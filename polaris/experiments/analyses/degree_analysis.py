"""Per-node analysis of POLARIS by degree and local homophily (Supp. Table S25).

For one dataset, trains each configuration on the ten splits with the shared
protocol of the paper (load/build of run_analysis, hidden 64, depth 4, 120
epochs, validation-selected checkpoint, seed = split index) and stores, for every
test node, its degree (number of distinct neighbours, self excluded), its local
homophily (fraction of neighbours with its label) and whether each model
classifies it correctly.

    python -m polaris.experiments.analyses.degree_analysis <out_dir> <dataset> polaris:polaris_u [splits]

Writes <out_dir>/<dataset>/<cfg>/split<k>.json; existing files are skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import remove_self_loops, to_undirected

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # repository root
from polaris.experiments.analyses import run_analysis as R  # noqa: E402  (shared protocol)


def node_stats(data):
    ei, _ = remove_self_loops(data.edge_index)
    ei = to_undirected(ei, num_nodes=data.num_nodes)
    src, dst = ei.cpu().numpy()
    n = data.num_nodes
    deg = np.bincount(dst, minlength=n)
    y = data.y.cpu().numpy()
    same = np.bincount(dst, weights=(y[src] == y[dst]).astype(float), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        h_loc = np.where(deg > 0, same / np.maximum(deg, 1), np.nan)
    return deg, h_loc


def run(out_root: Path, dname: str, cfg: str, split: int, depth: int = 4):
    out = out_root / dname / cfg / f"split{split}.json"
    if out.exists():
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = R.device()
    data, nf, ncls = R.load(dname, split)
    data = data.to(dev)
    torch.manual_seed(split); np.random.seed(split)
    model, runner = R.build(cfg, dname, data, nf, ncls, depth, dev)
    model = model.to(dev)
    res = runner(model)                       # trains; keeps the val-selected checkpoint
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(-1)
    test = data.test_mask.cpu().numpy().astype(bool)
    correct = (pred.cpu().numpy() == data.y.cpu().numpy())[test]
    deg, h_loc = node_stats(data)
    rec = dict(dataset=dname, config=cfg, split=split, seed=split,
               acc=float(res["acc"]), test_nodes=np.flatnonzero(test).tolist(),
               correct=correct.astype(int).tolist(),
               degree=deg[test].astype(int).tolist(),
               local_h=[None if np.isnan(v) else float(v) for v in h_loc[test]])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(out)
    return f"acc={rec['acc']:.4f}"


def main():
    out_root = Path(sys.argv[1]); dname = sys.argv[2]
    cfgs = sys.argv[3].replace(":", ",").split(",")
    splits = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(10))
    for cfg in cfgs:
        for s in splits:
            try:
                print(dname, cfg, s, run(out_root, dname, cfg, s), flush=True)
            except Exception as e:                      # keep the other runs going
                print(dname, cfg, s, "FAILED", repr(e), flush=True)


if __name__ == "__main__":
    main()
