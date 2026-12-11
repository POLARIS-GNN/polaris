#!/usr/bin/env python
"""Sparse attention and attention heads.
  1. POLARIS-U with softmax, POLARIS-U with sparsemax (some weights exactly 0) and
     signed POLARIS: accuracy, ECE and realised normalised entropy. Sparsemax
     sharpens attention but stays non-negative.
  2. Signed POLARIS with 1, 2 and 4 heads: accuracy and realised entropy.

Shared protocol: hidden 64, depth 4, 120 epochs, Adam lr 0.01 / wd 5e-4, label
smoothing 0.1, dropout 0.5, validation-selected checkpoint, 10 Geom-GCN splits
(Cora: public split), seed = split index.

    python -m polaris.experiments.supplement.sparsemax_heads   # -> results/supplement/sparsemax_heads.txt
"""
from __future__ import annotations
import os, numpy as np, torch, torch.nn.functional as F
from polaris.data import load_dataset
from polaris.models import POLARIS
from polaris.training import train_polaris, TrainConfig

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                   "results", "supplement", "sparsemax_heads.txt")
EPOCHS, HID, DEPTH, SPLITS = 120, 64, 4, 10


def log(m=""):
    print(m, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        f.write(m + "\n")


@torch.no_grad()
def realised_H(model, data):
    model.eval(); x = data.x; vals = []
    for i, L in enumerate(model.layers):
        x2, aux = L(x, data.edge_index, return_aux=True)
        vals.append((aux["entropy"] / aux["log_deg"].clamp(min=1e-6)).mean().item())
        x = F.elu(x2) if i < len(model.layers) - 1 else x2
    return float(np.mean(vals))


def main():
    torch.set_num_threads(4)
    log("\n##### Sparse attention vs entropy control and sign #####")
    variants = {
        "POLARIS-U (softmax)":   dict(signed=False),
        "POLARIS-U (sparsemax)": dict(signed=False, attn_norm="sparsemax"),
        "POLARIS (signed)":      dict(signed=True),
    }
    log(f"{'dataset':<10}{'variant':<20}{'acc':>8}{'ECE':>8}{'realised H':>12}")
    for d in ["Texas", "Wisconsin", "Cornell", "Cora"]:
        n_sp = 1 if d == "Cora" else SPLITS
        for name, kw in variants.items():
            a, e, h = [], [], []
            for sp in range(n_sp):
                data, nf, ncls = load_dataset(d, split=sp)
                torch.manual_seed(sp); np.random.seed(sp)
                m = POLARIS(nf, HID, ncls, DEPTH, agg="sum", **kw)
                r = train_polaris(m, data, ncls, TrainConfig(epochs=EPOCHS))
                a.append(r["acc"]); e.append(r["ece"]); h.append(realised_H(m, data))
            log(f"{d:<10}{name:<20}{np.mean(a)*100:>7.1f} {np.mean(e):>7.3f}"
                f"{np.mean(h):>12.3f}")

    log("\n##### Multi-head POLARIS (signed); acc%, realised entropy #####")
    log(f"{'dataset':<10}" + "".join(f"{'h='+str(k):>16}" for k in (1, 2, 4)))
    for d in ["Texas", "Wisconsin", "Cornell"]:
        cells = []
        for k in (1, 2, 4):
            a, h = [], []
            for sp in range(SPLITS):
                data, nf, ncls = load_dataset(d, split=sp)
                torch.manual_seed(sp); np.random.seed(sp)
                m = POLARIS(nf, HID, ncls, DEPTH, agg="sum", signed=True, n_heads=k)
                r = train_polaris(m, data, ncls, TrainConfig(epochs=EPOCHS))
                a.append(r["acc"]); h.append(realised_H(m, data))
            cells.append(f"{np.mean(a)*100:5.1f}|H={np.mean(h):.2f}")
        log(f"{d:<10}" + "".join(f"{c:>16}" for c in cells))
    log("\n##### DONE #####")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
