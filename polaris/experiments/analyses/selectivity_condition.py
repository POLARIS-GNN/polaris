"""Selectivity condition of Proposition 3, measured on the trained models.

Sharper attention raises the same-class mass p iff Cov_alpha(1[same class],
z_ij) > 0. Since z_ij / tau = log alpha_ij + const_i, the covariance follows from
the attention weights alone: Cov_alpha(1_S, z) = tau Cov_alpha(1_S, log alpha).
For every saved checkpoint of the configs below this writes, per layer:
  cov_all   mean over nodes of Cov_alpha(1_S, log alpha) over N~(i) (self = same class)
  cov_real  the same over real neighbours only (alpha renormalised)
  pos_*     fraction of nodes with a positive covariance
  rank_auc  over nodes with both same- and different-class neighbours, the
            probability that a same-class neighbour gets more attention than a
            different-class one (0.5 = attention carries no class information)
No training: models are loaded from the .pt files written by run_analysis.

    python -m polaris.experiments.analyses.selectivity_condition <out_root>/results
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import scatter

from polaris.experiments.analyses import run_analysis as R  # shared protocol
from polaris.models import POLARIS

CFGS = ["polaris", "polaris_u", "dyn_s", "dyn_u"]


@torch.no_grad()
def layer_stats(rec, y, n):
    a, src, dst = rec["alpha"], rec["src"], rec["dst"]
    la = (a + 1e-30).log()
    same = (y[src] == y[dst]).float()
    selfe = src == dst
    sm = lambda v: scatter(v, dst, 0, dim_size=n, reduce="sum")
    cov_all = sm(a * same * la) - sm(a * same) * sm(a * la)
    ar = torch.where(selfe, torch.zeros_like(a), a)
    zr = sm(ar)
    ok = zr > 1e-12
    ar = ar / zr[dst].clamp(min=1e-12)
    cov_real = sm(ar * same * la) - sm(ar * same) * sm(ar * la)
    # pairwise ranking AUC among real neighbours, through within-node ranks
    keep = ~selfe
    d_, a_, s_ = dst[keep].cpu().numpy(), a[keep].cpu().numpy(), same[keep].cpu().numpy()
    order = np.lexsort((a_, d_))
    d_, s_ = d_[order], s_[order]
    start = np.searchsorted(d_, d_, side="left")
    rank = np.arange(len(d_)) - start + 1
    ns = np.bincount(d_, weights=s_, minlength=n)
    nt = np.bincount(d_, minlength=n)
    rs = np.bincount(d_, weights=rank * s_, minlength=n)
    nd = nt - ns
    elig = (ns > 0) & (nd > 0)
    auc = (rs[elig] - ns[elig] * (ns[elig] + 1) / 2) / (ns[elig] * nd[elig])
    return {"cov_all": cov_all.mean().item(), "pos_all": (cov_all > 0).float().mean().item(),
            "cov_real": cov_real[ok].mean().item(),
            "pos_real": (cov_real[ok] > 0).float().mean().item(),
            "rank_auc": float(auc.mean()) if elig.any() else float("nan"),
            "n_rank_nodes": int(elig.sum()), "mean_degree": float(nt.mean())}


def main():
    root = Path(sys.argv[1])
    dev = R.device()
    for cfg in CFGS:
        kw, _ = R.POLARIS_CFGS[cfg]
        for pt in sorted(root.glob(f"*/{cfg}/L*/split*.pt")):
            out = pt.with_suffix(".cov.json")
            if out.exists():
                continue
            d, L, s = pt.parts[-4], int(pt.parts[-2][1:]), int(pt.stem[5:])
            data, nf, ncls = R.load(d, s)
            data = data.to(dev)
            model = POLARIS(nf, R.HID, ncls, L, agg="sum", **kw).to(dev)
            model.load_state_dict(torch.load(pt, map_location=dev))
            model.eval()
            h, layers = data.x, []
            for i, layer in enumerate(model.layers):
                layer.record = True
                h = layer(h, data.edge_index)
                layer.record = False
                st = layer_stats(layer._rec, data.y, data.num_nodes)
                st["tau"] = float(layer.tau)
                layers.append(st)
                if i < L - 1:
                    h = torch.nn.functional.elu(h)
            out.write_text(json.dumps({"layers": layers}))
            print(d, cfg, f"L{L}", f"split{s}",
                  " ".join(f"{k}={np.mean([l[k] for l in layers]):.3f}"
                           for k in ("cov_real", "pos_real", "rank_auc")), flush=True)


if __name__ == "__main__":
    main()
