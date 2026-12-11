"""Shared runner of the mechanism analyses, the per-split baselines and the synthetic
graphs.

Every run trains one (config, dataset, depth, split) under the protocol of the
paper (hidden 64, Adam lr 0.01 / wd 5e-4, label smoothing 0.1, dropout 0.5,
120 epochs, checkpoint on validation accuracy), unless the config states its own
protocol (ACM-GCN / LRGNN "own" settings). Each run writes
    <out>/<dataset>/<config>/L<depth>/split<k>.json   (val/test metrics, diagnostics)
    <out>/<dataset>/<config>/L<depth>/split<k>.pt     (trained weights)
and is skipped if the json exists, so task files can be resubmitted.

Datasets: the 8 graphs of the paper (Cora uses its public split; the 10
"splits" are 10 seeds there) and synthetic contextual SBMs named
csbm_d<deg>_h<h>[_m<scale>], the split index being the seed.

    python -m polaris.experiments.analyses.run_analysis <out> <config> <dataset> <depth> <split>[,<split>...]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import (add_self_loops, add_remaining_self_loops,
                                   remove_self_loops, scatter, to_undirected,
                                   coalesce)

ROOT = Path(__file__).resolve().parents[3]   # repository root
sys.path.insert(0, str(ROOT))
from polaris.data import load_dataset, edge_homophily          # noqa: E402
from polaris.models import POLARIS, GCN, GAT, GCNII, FAGCN, LINKX, SADEGCN  # noqa: E402
from polaris.training import train_polaris, TrainConfig         # noqa: E402
from polaris.training.trainer import evaluate                   # noqa: E402

EXT = Path(os.environ.get("POLARIS_EXTERNAL_DIR", ROOT / "external_baselines"))
DATA_ROOT = os.environ.get("POLARIS_DATA_ROOT", "/tmp/pyg_data")
HID, EPOCHS = 64, 120
PLATONOV = {"Roman-empire", "Amazon-ratings", "Minesweeper"}


def device():
    if torch.cuda.is_available():
        frac = float(os.environ.get("GPU_MEM_FRACTION", "0"))
        if frac > 0:
            torch.cuda.set_per_process_memory_fraction(frac)
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- configs
# POLARIS family: layer kwargs + entropy-regulariser strength beta.
POLARIS_CFGS = {
    "polaris":       (dict(signed=True), 0.0),
    "polaris_u":     (dict(), 0.0),
    # selectivity ablations
    "uniform_s":     (dict(signed=True, attn_mode="uniform"), 0.0),
    "uniform_u":     (dict(attn_mode="uniform"), 0.0),
    "tau1_s":        (dict(signed=True, fixed_tau=1.0), 0.0),
    "tau1_u":        (dict(fixed_tau=1.0), 0.0),
    "lam0_nogate_s": (dict(signed=True, fixed_lam=0.0, use_gate=False), 0.0),
    "nobias_s":      (dict(signed=True, use_disc_bias=False), 0.0),
    "nobias_u":      (dict(use_disc_bias=False), 0.0),
    # norm bound made unconditional (kappa_l <= 1 for l >= 2, b = 0)
    "c_s":           (dict(signed=True, proj_l1_cap=1.0, use_bias=False), 0.0),
    "c_u":           (dict(proj_l1_cap=1.0, use_bias=False), 0.0),
    # no convex self-term (lambda = 0, gate kept), learned vs uniform attention:
    # can attention's own weight on the self-loop take over the self-retention?
    "lam0_s":        (dict(signed=True, fixed_lam=0.0), 0.0),
    "lam0_u":        (dict(fixed_lam=0.0), 0.0),
    "lam0_unif_s":   (dict(signed=True, fixed_lam=0.0, attn_mode="uniform"), 0.0),
    "lam0_unif_u":   (dict(fixed_lam=0.0, attn_mode="uniform"), 0.0),
    # dynamic (GATv2) attention score instead of the static GAT score
    "dyn_s":         (dict(signed=True, attn_score="dynamic"), 0.0),
    "dyn_u":         (dict(attn_score="dynamic"), 0.0),
}
for _rho in (0.3, 0.5, 0.7, 0.9):          # entropy target, picked on validation
    POLARIS_CFGS[f"rho{_rho}_s"] = (dict(signed=True, fixed_rho=_rho), 1.0)
    POLARIS_CFGS[f"rho{_rho}_u"] = (dict(fixed_rho=_rho), 1.0)

BASELINES = {"mlp", "mlp2", "gcn", "gat", "gcnii", "fagcn", "linkx",
             "acmgcn_shared", "acmgcnp_shared", "acmgcnp_own",
             "lrgnn_shared", "lrgnn_own", "glognn", "ggcn", "sadegcn"}


# ---------------------------------------------------------------- data
def csbm(name: str, seed: int):
    """Contextual SBM with K=5 classes, n=3000, ETF class means (||mu||=1) in a
    random 16-d subspace plus N(0, I) noise; each edge joins a uniform node to a
    same-class node with probability h, else to a uniform node of another class.
    48/32/20 random split. Name: csbm_d<mean degree>_h<h>[_m<signal>], the
    optional signal scaling the class means (default 1); the split index is the
    seed of graph, features and split."""
    tok = {t[0]: float(t[1:]) for t in name.split("_")[1:]}
    deg, h, signal = tok["d"], tok["h"], tok.get("m", 1.0)
    K, n, F_ = 5, 3000, 16
    g = np.random.default_rng(1000 + seed)
    y = np.repeat(np.arange(K), n // K)
    etf = math.sqrt(K / (K - 1)) * (np.eye(K) - 1.0 / K)       # rows: unit-norm ETF
    Q, _ = np.linalg.qr(g.standard_normal((F_, K)))             # random embedding
    mu = signal * (etf @ Q.T)                                   # (K, F_)
    x = mu[y] + g.standard_normal((n, F_))
    m = int(round(n * deg / 2))
    u = g.integers(0, n, m)
    same = g.random(m) < h
    by_cls = [np.flatnonzero(y == k) for k in range(K)]
    other = (y[u] + g.integers(1, K, m)) % K                    # uniform other class
    tgt_cls = np.where(same, y[u], other)
    v = np.array([g.choice(by_cls[c]) for c in tgt_cls])
    keep = u != v
    ei = torch.tensor(np.stack([u[keep], v[keep]]), dtype=torch.long)
    ei = coalesce(to_undirected(ei, num_nodes=n), num_nodes=n)
    perm = g.permutation(n)
    tr, va = perm[:int(.48 * n)], perm[int(.48 * n):int(.80 * n)]
    masks = [torch.zeros(n, dtype=torch.bool) for _ in range(3)]
    masks[0][tr] = True; masks[1][va] = True; masks[2][perm[int(.80 * n):]] = True
    data = Data(x=torch.tensor(x, dtype=torch.float), edge_index=ei,
                y=torch.tensor(y), train_mask=masks[0], val_mask=masks[1],
                test_mask=masks[2])
    return data, F_, K


def load(name: str, split: int):
    if name.startswith("csbm_"):
        return csbm(name, split)
    return load_dataset(name, root=DATA_ROOT, split=split)


@torch.no_grad()
def csbm_diag(data, K: int) -> dict:
    """Projection of the neighbour average onto the node's own centred class mean
    (as in Supp. T17), with and without the node itself, plus the predictions
    gamma_K(h) and (1 + d gamma_K(h)) / (d + 1) for uniform averaging."""
    x, y, ei = data.x, data.y, data.edge_index
    n = x.size(0)
    mu = torch.stack([x[y == k].mean(0) for k in range(K)])
    mu = mu - mu.mean(0, keepdim=True)
    src, dst = ei
    deg = scatter(torch.ones_like(dst, dtype=x.dtype), dst, 0, dim_size=n, reduce="sum")
    nbr = scatter(x[src], dst, 0, dim_size=n, reduce="sum")
    has = deg > 0
    m_nb = nbr[has] / deg[has, None]
    m_aug = (nbr[has] + x[has]) / (deg[has, None] + 1)
    xc = x.mean(0, keepdim=True)
    t = mu[y[has]]
    proj = lambda m: (((m - xc) * t).sum(1) / (t * t).sum(1)).mean().item()
    h = edge_homophily(data)
    gam = (K * h - 1) / (K - 1)
    dbar = deg[has].mean().item()
    return {"h": h, "mean_degree": dbar, "rho_neighbour": proj(m_nb),
            "rho_augmented": proj(m_aug), "gamma_K": gam,
            "gamma_aug": (1 + dbar * gam) / (dbar + 1),
            "h_star_augmented": (1 - (K - 1) / dbar) / K}


# ---------------------------------------------------------------- baselines
class MLP2(nn.Module):
    """Two-layer feature-only MLP (graph ignored), for the synthetic study."""

    def __init__(self, in_dim, hid, ncls, dropout=0.5):
        super().__init__()
        self.l1, self.l2, self.p = nn.Linear(in_dim, hid), nn.Linear(hid, ncls), dropout

    def forward(self, x, edge_index=None, **kw):
        x = F.dropout(F.relu(self.l1(x)), self.p, training=self.training)
        return self.l2(x)


def _acm_module():
    path = str(EXT / "ACM-GNN" / "ACM-Pytorch")
    if path not in sys.path:
        sys.path.insert(0, path)
    from models.models import GCN as ACMNet                     # official class
    return ACMNet


class ACMAdapter(nn.Module):
    """Official ACM-GCN / ACM-GCN+ (Luan et al., NeurIPS 2022) in our harness.
    Filters built as in the repo's train_prep: low = row-normalised (A + I),
    high = I - low, unnormalised A for structure_info; stored sparse here (the
    repo densifies `low`, same values)."""

    def __init__(self, in_dim, hid, ncls, n, model_type, dropout, structure_info=0,
                 variant=0):
        super().__init__()
        ACMNet = _acm_module()
        self.net = ACMNet(nfeat=in_dim, nhid=hid, nclass=ncls, nlayers=1, nnodes=n,
                          dropout=dropout, model_type=model_type,
                          structure_info=structure_info, variant=bool(variant))
        self.si = structure_info
        self._adj = None

    def _build(self, edge_index, n, dev):
        ei, _ = remove_self_loops(edge_index)
        ei = coalesce(ei, num_nodes=n)
        A = torch.sparse_coo_tensor(ei, torch.ones(ei.size(1), device=dev), (n, n))
        loops = torch.arange(n, device=dev)
        ai = torch.cat([ei, torch.stack([loops, loops])], 1)
        av = torch.ones(ai.size(1), device=dev)
        rs = scatter(av, ai[0], 0, dim_size=n, reduce="sum")
        lv = av / rs[ai[0]]
        low = torch.sparse_coo_tensor(ai, lv, (n, n)).coalesce()
        eye = torch.sparse_coo_tensor(torch.stack([loops, loops]),
                                      torch.ones(n, device=dev), (n, n))
        high = (eye - low).coalesce()
        self._adj = (low, high, A.coalesce() if self.si else None)

    def forward(self, x, edge_index, **kw):
        if self._adj is None or self._adj[0].device != x.device:
            self._build(edge_index, x.size(0), x.device)
        return self.net(x, *self._adj)


# ACM-GCN+ hyperparameters for the Geom-GCN fixed splits, copied from the repo's
# experiment/acmgcnp_reproduce_fixed_splits.sh (variant 0; film = Actor). Graphs
# without published settings use the repo's argparse defaults.
ACM_OWN = {
    "Cornell":   dict(lr=0.05, structure_info=0, weight_decay=1e-3, dropout=0.1),
    "Wisconsin": dict(lr=0.01, structure_info=1, weight_decay=1e-3, dropout=0.1),
    "Texas":     dict(lr=0.01, structure_info=1, weight_decay=5e-4, dropout=0.2),
    "Actor":     dict(lr=0.05, structure_info=0, weight_decay=5e-3, dropout=0.0),
    "Cora":      dict(lr=0.002, structure_info=0, weight_decay=0.0, dropout=0.6),
}
ACM_DEFAULT = dict(lr=0.05, structure_info=0, weight_decay=1e-3, dropout=0.0)


def _row_normalise(x):
    rs = x.sum(1, keepdim=True)
    inv = torch.where(rs != 0, 1.0 / rs, torch.zeros_like(rs))
    return x * inv


def train_own(model, data, ncls, lr, weight_decay, max_epochs, patience,
              stop_rule):
    """Authors' protocols: no label smoothing, checkpoint on the lowest
    validation loss. stop_rule 'acm': stop once the validation loss exceeds its
    mean over the previous `patience` epochs (ACM repo); 'lrgnn': stop after
    `patience` epochs without improvement (LRGNN repo)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, best_val_acc, count, hist, ep = float("inf"), None, 0.0, 0, [], 0
    for ep in range(max_epochs):
        model.train(); opt.zero_grad()
        out = model(data.x, data.edge_index)
        F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            vl = F.cross_entropy(out[data.val_mask], data.y[data.val_mask]).item()
            va = out.argmax(-1)[data.val_mask].eq(data.y[data.val_mask]).float().mean().item()
        if vl < best:
            best, best_val_acc, count = vl, va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            count += 1
        hist.append(vl)
        if stop_rule == "acm" and ep > patience and vl > np.mean(hist[ep - patience:ep]):
            break
        if stop_rule == "lrgnn" and count == patience:
            break
    model.load_state_dict(best_state)
    res = evaluate(model, data, ncls, "test_mask")
    res.update(val_acc=best_val_acc, val_loss=best, epochs_run=ep + 1)
    return res


def _lrgnn_module():
    spec = importlib.util.spec_from_file_location("lrgnn_models",
                                                  str(EXT / "LRGNN" / "models.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# LRGNN settings from the repo's repoduce_lrgnn.sh; graphs without published
# settings use the argparse defaults of train.py, with large_scale=1 as the repo
# does for every graph above ~3k nodes.
LRGNN_DEFAULT = dict(lr=0.01, weight_decay=5e-4, nlayers=1, hidden=512, dropout=0.7,
                     gamma=1, alpha=0.9, k=10, delta=0.9, beta=0.5, eps=0.1,
                     estimator="mlp", large_scale=1, lamda=0.5, r=0.5, patience=200)
LRGNN_OWN = {
    "Texas": dict(lr=0.01, nlayers=1, hidden=128, dropout=0.7, gamma=1, alpha=0.9,
                  k=3, delta=0.9, beta=0.01, estimator="mlp", large_scale=0,
                  eps=0.01, r=0.3, patience=200, lamda=0.5),
    "Wisconsin": dict(lr=0.01, nlayers=1, hidden=128, dropout=0.0, gamma=1, alpha=0.9,
                      k=10, delta=0.5, beta=0.01, estimator="mlp", large_scale=0,
                      eps=0.01, r=0.5, patience=200, lamda=0.3),
    "Cornell": dict(lr=0.01, hidden=64, dropout=0.2, gamma=1, alpha=0.9, k=10,
                    delta=0.3, beta=0.01, estimator="mlp", large_scale=0, eps=0.01,
                    r=0.3, patience=200, lamda=0.7),
    "Cora": dict(lr=0.01, nlayers=1, hidden=64, dropout=0.7, gamma=1, alpha=0.8, k=32,
                 delta=-0.5, beta=0.01, estimator="gcn", large_scale=0, eps=0.001,
                 lamda=0.2, patience=40),
    "Actor": dict(lr=0.005, weight_decay=0.005, nlayers=1, hidden=128, dropout=0.1,
                  gamma=1, alpha=0.5, k=10, delta=0.3, beta=0.01, estimator="mlp",
                  large_scale=1, r=0.3, eps=0.001, patience=40, lamda=0.1),
}


class LRGNNAdapter(nn.Module):
    """Official LRNet (Liang et al., NeurIPS 2023) with the inputs its train.py
    builds: signed edge weights from estimator pseudo-labels (training labels
    where known), confidences, optional row normalisation, node-id adjacency."""

    def __init__(self, net, adj, edge_index, edge_weight, connect, confidence):
        super().__init__()
        self.net = net
        self.cache = (adj, edge_index, edge_weight, connect, confidence)

    def forward(self, x, edge_index=None, **kw):
        return self.net(x, *self.cache)


def build_lrgnn(data, ncls, dname, own: bool, dev):
    mod = _lrgnn_module()
    p = dict(LRGNN_DEFAULT)
    if own:
        p.update(LRGNN_OWN.get(dname, {}))
    else:   # shared protocol: our width / dropout / optimiser, repo defaults otherwise
        p.update(hidden=HID, dropout=0.5, lr=0.01, weight_decay=5e-4,
                 large_scale=int(data.num_nodes > 3000))
    n, nf = data.num_nodes, data.num_features
    y1 = F.one_hot(data.y, ncls).float()
    ei_full = add_remaining_self_loops(data.edge_index)[0]
    # estimator (pseudo-labels)
    if p["estimator"] == "gcn":
        dense = torch.zeros(n, n, device=dev)
        dense[ei_full[0], ei_full[1]] = 1.0
        dg = dense.sum(1).pow(-0.5)
        sp_adj = (dg[:, None] * dense * dg[None, :]).to_sparse()
        est = mod.GCN(nf, 64, ncls, p["dropout"]).to(dev)
        est_fwd = lambda: est(data.x, sp_adj)
    else:
        est = mod.MLP(nf, 64, ncls, p["dropout"]).to(dev)
        est_fwd = lambda: est(data.x)
    opt = torch.optim.Adam(est.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    best, best_state, count = float("inf"), None, 0
    for _ in range(1000 if own else EPOCHS):
        est.train(); opt.zero_grad()
        F.cross_entropy(est_fwd()[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()
        est.eval()
        with torch.no_grad():
            vl = F.cross_entropy(est_fwd()[data.val_mask], data.y[data.val_mask]).item()
        if vl < best:
            best, count = vl, 0
            best_state = {k: v.clone() for k, v in est.state_dict().items()}
        else:
            count += 1
            if own and count == p["patience"]:
                break
    est.load_state_dict(best_state); est.eval()
    with torch.no_grad():
        pl = est_fwd().softmax(1)
    mask = data.train_mask.float().unsqueeze(-1)
    pl = mask * y1 + (1 - mask) * pl
    ei, _ = remove_self_loops(ei_full)
    row, col = ei
    ew = (pl[row] * pl[col]).sum(1) - p["delta"]
    conf = torch.linalg.vector_norm(pl, dim=1) - 1.0 / ncls
    conf = conf[row] * conf[col]
    conf = torch.stack([conf, torch.log(math.e - 1 + torch.abs(ew))], 0)
    if p["large_scale"] == 1:
        dgc = scatter(torch.ones_like(col, dtype=torch.float), col, 0, dim_size=n,
                      reduce="sum")
        ew = ew / dgc[col]
        ew[ew < -5] = -5
    adj = torch.sparse_coo_tensor(ei, ew, size=[n, n])
    connect = torch.sparse_coo_tensor(ei, torch.ones_like(ei[0]), size=[n, n]).float()
    init_v = "gcn" if dname in ("Cora", "Citeseer", "Pubmed") else "mlp"
    net = mod.LRNet(nf, p["hidden"], ncls, dropout=p["dropout"], k=p["k"],
                    nlayers=p["nlayers"], gamma=p["gamma"], alpha=p["alpha"],
                    beta=p["beta"], eps=p["eps"], lamda=p["lamda"], num_nodes=n,
                    r=p["r"], init_v=init_v).to(dev)
    return LRGNNAdapter(net, adj, ei, ew, connect, conf), p


# ---------------------------------------------------------------- builders
def build(cfg, dname, data, nf, ncls, depth, dev):
    """Return (model, runner) where runner(model) -> result dict."""
    n = data.num_nodes
    harness = lambda beta=0.0: (lambda m: train_polaris(m, data, ncls,
                                                        TrainConfig(epochs=EPOCHS, beta=beta)))
    if cfg in POLARIS_CFGS:
        kw, beta = POLARIS_CFGS[cfg]
        return POLARIS(nf, HID, ncls, depth, agg="sum", **kw), harness(beta)
    if cfg == "mlp":          # GCN^1-hop of the paper: one GCN layer
        return GCN(nf, HID, ncls, 1), harness()
    if cfg == "mlp2":
        return MLP2(nf, HID, ncls), harness()
    if cfg == "gcn":
        return GCN(nf, HID, ncls, depth), harness()
    if cfg == "gat":
        return GAT(nf, HID, ncls, depth, heads=4), harness()
    if cfg == "gcnii":
        return GCNII(nf, HID, ncls, layers=depth), harness()
    if cfg == "fagcn":
        return FAGCN(nf, HID, ncls, layers=depth), harness()
    if cfg == "linkx":
        return LINKX(nf, HID, ncls, n, dropout=0.5), harness()
    if cfg == "glognn":       # official GloGNN through the adapter of Table 3
        from polaris.models.external_adapters import GloGNNAdapter
        return GloGNNAdapter(nf, HID, ncls, n, layers=depth), harness()
    if cfg == "ggcn":         # official GGCN (dense) through the adapter of Table 3
        from polaris.models.external_adapters import GGCNAdapter
        return GGCNAdapter(nf, HID, ncls, layers=depth, dropout=0.5), harness()
    if cfg == "sadegcn":
        return SADEGCN(nf, HID, ncls, n, layers=2), harness()
    if cfg in ("acmgcn_shared", "acmgcnp_shared"):
        mt = cfg.split("_")[0]
        return ACMAdapter(nf, HID, ncls, n, mt, dropout=0.5), harness()
    if cfg == "acmgcnp_own":
        p = ACM_OWN.get(dname, ACM_DEFAULT)
        if p["structure_info"] == 0 and dname not in PLATONOV:
            data.x = _row_normalise(data.x)       # repo: normalise unless acmgcnp+si
        m = ACMAdapter(nf, HID, ncls, n, "acmgcnp", dropout=p["dropout"],
                       structure_info=p["structure_info"])
        return m, (lambda mm: train_own(mm, data, ncls, p["lr"], p["weight_decay"],
                                        5000, 200, "acm"))
    if cfg in ("lrgnn_shared", "lrgnn_own"):
        own = cfg.endswith("own")
        m, p = build_lrgnn(data, ncls, dname, own, dev)
        if own:
            return m, (lambda mm: train_own(mm, data, ncls, p["lr"], p["weight_decay"],
                                            1000, p["patience"], "lrgnn"))
        return m, harness()
    raise ValueError(cfg)


# ---------------------------------------------------------------- diagnostics
@torch.no_grad()
def polaris_diag(model, data) -> dict:
    """Per layer, at inference: kappa_l, ||b||_inf, input/output inf-norms (the
    full-layer bound ||H'||_inf <= kappa ||H||_inf + ||b||_inf), attention masses
    (self, same-class over real neighbours), normalised entropy, psi by edge type,
    learned scalars."""
    model.eval()
    y, n = data.y, data.num_nodes
    h_in, layers = data.x, []
    for i, layer in enumerate(model.layers):
        layer.record = True
        h_out = layer(h_in, data.edge_index)
        layer.record = False
        rec = layer._rec
        a, src, dst = rec["alpha"], rec["src"], rec["dst"]
        selfe = src == dst
        same = y[src] == y[dst]
        kappa = rec["w_proj"].abs().sum(1).max().item()
        b_inf = layer.b.abs().max().item() if layer.use_bias else 0.0
        in_inf, out_inf = h_in.abs().max().item(), h_out.abs().max().item()
        sm = lambda v: scatter(v, dst, 0, dim_size=n, reduce="sum")
        self_mass = sm(a * selfe)
        same_real = sm(a * (same & ~selfe))
        real = 1.0 - self_mass
        deg_real = sm((~selfe).float())
        has = deg_real > 0
        h_node = sm((same & ~selfe).float())[has] / deg_real[has]
        logk = sm(torch.ones_like(a)).log()
        ent = sm(-a * (a + 1e-12).log())
        okk = logk > 0
        st = {"kappa": kappa, "b_inf": b_inf, "in_inf": in_inf, "out_inf": out_inf,
              "bound": kappa * in_inf + b_inf,
              "self_mass": self_mass.mean().item(),
              "p_incl": (self_mass + same_real).mean().item(),
              "same_real_abs": same_real.mean().item(),
              "p_excl": (same_real[has] / real[has].clamp(min=1e-12)).mean().item(),
              "h_node": h_node.mean().item(),
              "H_norm": (ent[okk] / logk[okk]).mean().item(),
              "tau": float(layer.tau), "lam": rec["lam"],
              "lam_disc": float(layer.lambda_disc)}
        if rec["psi"] is not None:
            psi = rec["psi"]
            st.update(psi_self=psi[selfe].mean().item(),
                      psi_same=psi[same & ~selfe].mean().item() if (same & ~selfe).any() else float("nan"),
                      psi_diff=psi[~same].mean().item() if (~same).any() else float("nan"))
        layers.append(st)
        h_in = F.elu(h_out) if i < len(model.layers) - 1 else h_out
    return {"layers": layers, "x_inf": data.x.abs().max().item(),
            "bound_holds": all(l["out_inf"] <= l["bound"] * (1 + 1e-5) + 1e-6 for l in layers)}


# ---------------------------------------------------------------- runner
def run(cfg, dname, depth, split, out_root):
    out = Path(out_root) / dname / cfg / f"L{depth}" / f"split{split}.json"
    if out.exists():
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = device()
    data, nf, ncls = load(dname, split)
    data = data.to(dev)
    # "<cfg>_r<k>": repeat k of a config, seed = split + 1000 k (seed rule of the
    # tuned protocol); plain "<cfg>" is repeat 0, seed = split
    base, rep = cfg, 0
    if "_r" in cfg and cfg.rsplit("_r", 1)[1].isdigit():
        base, rep = cfg.rsplit("_r", 1)[0], int(cfg.rsplit("_r", 1)[1])
    seed = split + 1000 * rep
    torch.manual_seed(seed); np.random.seed(seed)
    model, runner = build(base, dname, data, nf, ncls, depth, dev)
    model = model.to(dev)
    t0 = time.time()
    res = runner(model)
    res = {k: (float(v) if isinstance(v, (np.floating, float, int)) else v)
           for k, v in res.items()}
    res.update(config=cfg, dataset=dname, depth=depth, split=split, seed=seed,
               time_s=time.time() - t0, device=str(dev),
               n_params=sum(p.numel() for p in model.parameters()),
               edge_homophily=edge_homophily(data))
    if isinstance(model, POLARIS):
        res["diag"] = polaris_diag(model, data)
    if dname.startswith("csbm_"):
        res["graph"] = csbm_diag(data, ncls)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(out)
    return f"acc={res['acc']:.4f} val={res['val_acc']:.4f} t={res['time_s']:.1f}s"


def main():
    """run_analysis <out_root> <cfg> <dataset> <depth> <split>[,<split>...]"""
    out_root, cfg, dname, depth, splits = sys.argv[1:6]
    for s in splits.split(","):
        t = time.time()
        try:
            msg = run(cfg, dname, int(depth), int(s), out_root)
        except Exception as e:          # keep the other splits of the line going
            msg = f"FAILED {type(e).__name__}: {e}"
            err = Path(out_root) / dname / cfg / f"L{depth}" / f"split{s}.failed.json"
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        print(f"{time.strftime('%F %T')} {cfg} {dname} L{depth} split{s}: {msg} "
              f"({time.time() - t:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
