"""Summary of all the runs of run_analysis (per-split json files) as Markdown tables:
large graphs per split, selectivity ablations, selectivity condition, learned vs
uniform and dynamic attention on the contextual SBMs, norm bound, ACM-GCN(+) and
LRGNN, dense baselines, contextual SBM sweep. results/analyses/summary.md keeps the
parts reported in the paper.

    python -m polaris.experiments.analyses.summarize_runs <out_root>/results > full_summary.md
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1])
LARGE = ["Roman-empire", "Amazon-ratings", "Minesweeper"]
SMALL = ["Texas", "Wisconsin", "Cornell", "Actor", "Cora"]
ALL = LARGE + SMALL
RES = defaultdict(dict)          # (dataset, cfg, depth) -> split -> json
COV = defaultdict(dict)          # same keys -> split -> cov_analysis json
FAILED = []
for f in ROOT.glob("*/*/L*/split*.json"):
    d, c, L = f.parts[-4], f.parts[-3], int(f.parts[-2][1:])
    s = int(f.name.split(".")[0][5:])
    if f.name.endswith(".failed.json"):
        FAILED.append((d, c, L, f.name, json.loads(f.read_text())["error"]))
    elif f.name.endswith(".cov.json"):
        COV[(d, c, L)][s] = json.loads(f.read_text())
    else:
        RES[(d, c, L)][s] = json.loads(f.read_text())


def vec(d, c, L=4, key="acc"):
    r = RES.get((d, c, L), {})
    return {s: r[s][key] for s in r}


def mean(d, c, L=4, key="acc"):
    v = vec(d, c, L, key)
    return (np.mean(list(v.values())), np.std(list(v.values())), len(v)) if v else None


def fmt(d, c, L=4, key="acc", pct=True):
    m = mean(d, c, L, key)
    if m is None:
        return "–"
    s = f"{100 * m[0]:.1f}±{100 * m[1]:.1f}" if pct else f"{m[0]:.3f}±{m[1]:.3f}"
    return s + ("" if m[2] == 10 else f" (n={m[2]})")


def pval(d, a, b, L=4, key="acc", La=None, Lb=None):
    va, vb = vec(d, a, La or L, key), vec(d, b, Lb or L, key)
    s = sorted(set(va) & set(vb))
    if len(s) < 5:
        return None, len(s)
    x, y = np.array([va[i] for i in s]), np.array([vb[i] for i in s])
    if np.allclose(x, y):
        return 1.0, len(s)
    return wilcoxon(x, y).pvalue, len(s)


def p_str(d, a, b, **kw):
    p, n = pval(d, a, b, **kw)
    return "–" if p is None else f"{p:.3f}" + ("" if n == 10 else f" (n={n})")


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


print("# POLARIS mechanism analyses: summary\n")
print(f"{sum(len(v) for v in RES.values())} runs, {len(FAILED)} failed.\n")
if FAILED:
    print(table([f[:4] + (f[4].replace("\n", " ")[:120],) for f in sorted(FAILED)],
                ["dataset", "config", "L", "split", "error"]) + "\n")

# ------------------------------------------------------------------ large graphs
print("## Large graphs, per split (accuracy; AUC for Minesweeper)\n")
LARGE_MODELS = ["mlp", "gcnii", "fagcn", "linkx", "polaris_u", "polaris"]
for d in LARGE:
    rows = [[c, fmt(d, c), fmt(d, c, key="auc", pct=False), fmt(d, c, key="ece", pct=False),
             fmt(d, c, key="nll", pct=False), p_str(d, "polaris", c),
             p_str(d, "polaris", c, key="auc"), p_str(d, "polaris_u", c)] for c in LARGE_MODELS]
    print(f"**{d}**\n")
    print(table(rows, ["model", "acc", "AUC", "ECE", "NLL", "p POLARIS vs (acc)",
                       "p POLARIS vs (AUC)", "p POLARIS-U vs (acc)"]) + "\n")

# ------------------------------------------------------------------ selectivity ablations
print("## Selectivity ablations (accuracy, depth 4)\n")


def rho_selected(d, v):
    """Per split, the entropy target with the best validation accuracy."""
    cfgs = [f"rho{r}_{v}" for r in (0.3, 0.5, 0.7, 0.9)]
    out, picks = {}, []
    for s in range(10):
        cand = [(RES[(d, c, 4)][s]["val_acc"], -i, c) for i, c in enumerate(cfgs)
                if s in RES.get((d, c, 4), {})]
        if len(cand) == len(cfgs):
            _, _, best = max(cand)
            out[s] = RES[(d, best, 4)][s]["acc"]
            picks.append(best.split("_")[0][3:])
    return out, picks


for d in ALL:
    for v in "su":
        sel, picks = rho_selected(d, v)
        RES[(d, f"rhosel_{v}", 4)] = {s: {"acc": a} for s, a in sel.items()}
        RES[(d, f"rhosel_{v}", 4)]["picks"] = picks
SEL_VARIANTS = [("polaris", "POLARIS (ref)"), ("uniform_s", "uniform attention"), ("tau1_s", "τ fixed = 1"),
      ("rhosel_s", "entropy target, ρ on val."), ("nobias_s", "no label bias"),
      ("lam0_nogate_s", "λ = 0, no gate"),
      ("polaris_u", "POLARIS-U (ref)"), ("uniform_u", "uniform attention (U)"),
      ("tau1_u", "τ fixed = 1 (U)"), ("rhosel_u", "entropy target, ρ on val. (U)"),
      ("nobias_u", "no label bias (U)")]


def fmt2(d, c):
    r = {k: v for k, v in RES.get((d, c, 4), {}).items() if k != "picks"}
    if not r:
        return "–"
    a = np.array([x["acc"] for x in r.values()])
    return f"{100 * a.mean():.1f}" + ("" if len(a) == 10 else f" (n={len(a)})")


rows = []
for c, name in SEL_VARIANTS:
    ref = "polaris" if c.endswith("_s") or c == "polaris" else "polaris_u"
    row = [name]
    for d in ALL:
        cell = fmt2(d, c)
        if c not in ("polaris", "polaris_u") and cell != "–":
            va = {k: v["acc"] for k, v in RES[(d, c, 4)].items() if k != "picks"}
            vb = vec(d, ref)
            s = sorted(set(va) & set(vb))
            p = None
            if len(s) >= 5 and not np.allclose([va[i] for i in s], [vb[i] for i in s]):
                p = wilcoxon([va[i] for i in s], [vb[i] for i in s]).pvalue
            if p is not None and p < 0.05:
                cell += "*"
        row.append(cell)
    rows.append(row)
print(table(rows, ["variant"] + ALL))
print("\n\\* paired Wilcoxon p < 0.05 vs the reference of the same family.\n")
print("Entropy targets picked on validation (signed / unsigned):\n")
print(table([[d, " ".join(RES[(d, 'rhosel_s', 4)].get('picks', [])),
              " ".join(RES[(d, 'rhosel_u', 4)].get('picks', []))] for d in ALL],
            ["dataset", "signed", "unsigned"]) + "\n")
print("Fixed targets (accuracy / realised normalised entropy, layer mean):\n")
rows = []
for v in "su":
    for r in (0.3, 0.5, 0.7, 0.9):
        c = f"rho{r}_{v}"
        row = [c]
        for d in ALL:
            runs = RES.get((d, c, 4), {})
            if runs:
                H = np.mean([np.mean([l["H_norm"] for l in x["diag"]["layers"]]) for x in runs.values()])
                row.append(f"{100 * np.mean([x['acc'] for x in runs.values()]):.1f} / {H:.2f}")
            else:
                row.append("–")
        rows.append(row)
print(table(rows, ["config"] + ALL) + "\n")

print("Attention diagnostics at inference (mean over layers and splits): self-loop mass, "
      "same-class mass over real neighbours minus node homophily, normalised entropy, ψ:\n")
rows = []
for c in ["polaris", "polaris_u", "uniform_s", "uniform_u", "nobias_s"]:
    for d in ALL:
        runs = RES.get((d, c, 4), {})
        if not runs:
            continue
        L = [l for x in runs.values() for l in x["diag"]["layers"]]
        g = lambda k: np.nanmean([l.get(k, np.nan) for l in L])
        rows.append([c, d, f"{g('self_mass'):.3f}", f"{g('p_excl') - g('h_node'):+.3f}",
                     f"{g('H_norm'):.3f}", f"{g('tau'):.2f}", f"{g('lam'):.2f}",
                     f"{g('psi_self'):+.2f}" if "psi_self" in L[0] else "–",
                     f"{g('psi_same'):+.2f}" if "psi_same" in L[0] else "–",
                     f"{g('psi_diff'):+.2f}" if "psi_diff" in L[0] else "–"])
print(table(rows, ["config", "dataset", "self mass", "p_excl − h", "normalised H", "τ", "λ",
                   "ψ_self", "ψ_same", "ψ_diff"]) + "\n")

# ------------------------------------------------------------------ selectivity condition
def cov_mean(d, c, L, key):
    r = COV.get((d, c, L), {})
    v = [np.nanmean([l[key] for l in x["layers"]]) for x in r.values()]
    return np.nanmean(v) if v else np.nan


def gap(d, a, b, L=4):
    va, vb = vec(d, a, L), vec(d, b, L)
    s = sorted(set(va) & set(vb))
    if not s:
        return "–"
    g = 100 * np.mean([va[i] - vb[i] for i in s])
    p, _ = pval(d, a, b, L)
    return f"{g:+.1f}" + ("" if p is None else f" (p={p:.3f})")


print("## Selectivity condition (Proposition 3) on the real graphs\n")
print("Gain of learned over uniform attention, and the measured condition on the "
      "trained models: Cov_α(same class, logit) over real neighbours (sign), fraction "
      "of nodes where it is positive, and the probability that attention ranks a "
      "same-class neighbour above a different-class one (0.5 = no class information).\n")
rows = []
for d in ALL:
    rows.append([d, f"{cov_mean(d, 'polaris', 4, 'mean_degree'):.1f}",
                 gap(d, "polaris", "uniform_s"), gap(d, "polaris_u", "uniform_u"),
                 f"{cov_mean(d, 'polaris', 4, 'cov_real'):+.4f}",
                 f"{cov_mean(d, 'polaris', 4, 'pos_real'):.2f}",
                 f"{cov_mean(d, 'polaris', 4, 'rank_auc'):.3f}",
                 f"{cov_mean(d, 'polaris_u', 4, 'cov_real'):+.4f}",
                 f"{cov_mean(d, 'polaris_u', 4, 'rank_auc'):.3f}"])
print(table(rows, ["dataset", "mean degree", "learned − uniform (S)", "learned − uniform (U)",
                   "cov (S)", "pos (S)", "rank AUC (S)", "cov (U)", "rank AUC (U)"]) + "\n")

# ------------------------------------------------------------------ uniform attention, SBMs
print("## Learned vs uniform attention on contextual SBMs\n")
hs17 = [f"{k * 0.05:.2f}" for k in range(17)]
for deg in (5, 20):
    for L in (2, 4):
        rows = []
        for a, b in [("polaris", "uniform_s"), ("polaris_u", "uniform_u")]:
            row = [f"{a} − {b}"]
            for h in hs17:
                g = f"csbm_d{deg}_h{h}"
                va, vb = vec(g, a, L), vec(g, b, L)
                s = sorted(set(va) & set(vb))
                row.append(f"{100 * np.mean([va[i] - vb[i] for i in s]):+.1f}" if s else "–")
            rows.append(row)
        row = ["rank AUC (U)"] + [f"{cov_mean(f'csbm_d{deg}_h{h}', 'polaris_u', L, 'rank_auc'):.2f}"
                                  for h in hs17]
        rows.append(row)
        print(f"**mean degree {deg}, depth {L}** (accuracy points)\n")
        print(table(rows, ["gap"] + hs17) + "\n")
print("Feature signal (class means scaled by m; m = 1 is the grid above), depth 2, "
      "accuracy:\n")
for deg in (5, 20):
    rows = []
    for m in ("0.5", "1", "2.0"):
        for h in ("0.00", "0.10", "0.20", "0.30", "0.50", "0.70"):
            g = f"csbm_d{deg}_h{h}" + ("" if m == "1" else f"_m{m}")
            rows.append([m, h] + [fmt(g, c, 2).split("±")[0] for c in
                                  ["mlp2", "uniform_u", "polaris_u", "uniform_s", "polaris"]]
                        + [f"{cov_mean(g, 'polaris_u', 2, 'rank_auc'):.2f}"])
    print(f"**mean degree {deg}**\n")
    print(table(rows, ["m", "h", "MLP", "uniform (U)", "POLARIS-U", "uniform (S)", "POLARIS",
                       "rank AUC (U)"]) + "\n")

# ------------------------------------------------------------------ dynamic score
print("## Dynamic (GATv2) attention score vs the static GAT score\n")
print("Accuracy (AUC for Minesweeper), depth 4; p = paired Wilcoxon of the dynamic "
      "score vs the static one and vs uniform attention; rank AUC = probability that "
      "attention ranks a same-class neighbour above a different-class one.\n")
rows = []
for v, stat, dyn, uni in [("S", "polaris", "dyn_s", "uniform_s"), ("U", "polaris_u", "dyn_u", "uniform_u")]:
    for d in ALL:
        key = "auc" if d == "Minesweeper" else "acc"
        pct = key == "acc"
        rows.append([v, d, fmt(d, stat, key=key, pct=pct), fmt(d, dyn, key=key, pct=pct),
                     fmt(d, uni, key=key, pct=pct), p_str(d, dyn, stat, key=key),
                     p_str(d, dyn, uni, key=key),
                     f"{cov_mean(d, stat, 4, 'rank_auc'):.3f}",
                     f"{cov_mean(d, dyn, 4, 'rank_auc'):.3f}"])
print(table(rows, ["family", "dataset", "static", "dynamic", "uniform", "p dyn vs static",
                   "p dyn vs uniform", "rank AUC static", "rank AUC dynamic"]) + "\n")
for deg in (5, 20):
    for L in (2, 4):
        rows = []
        for a, b in [("dyn_s", "uniform_s"), ("dyn_u", "uniform_u"), ("dyn_s", "polaris"),
                     ("dyn_u", "polaris_u")]:
            row = [f"{a} − {b}"]
            for h in hs17:
                g = f"csbm_d{deg}_h{h}"
                va, vb = vec(g, a, L), vec(g, b, L)
                s = sorted(set(va) & set(vb))
                row.append(f"{100 * np.mean([va[i] - vb[i] for i in s]):+.1f}" if s else "–")
            rows.append(row)
        for c in ("dyn_s", "dyn_u"):
            rows.append([f"rank AUC {c}"] + [f"{cov_mean(f'csbm_d{deg}_h{h}', c, L, 'rank_auc'):.2f}"
                                            for h in hs17])
        print(f"**contextual SBM, mean degree {deg}, depth {L}** (accuracy points)\n")
        print(table(rows, ["gap"] + hs17) + "\n")
for deg in (5, 20):
    rows = []
    for m in ("0.5", "1", "2.0"):
        for h in ("0.00", "0.10", "0.20", "0.30", "0.50", "0.70"):
            g = f"csbm_d{deg}_h{h}" + ("" if m == "1" else f"_m{m}")
            rows.append([m, h] + [fmt(g, c, 2).split("±")[0] for c in
                                  ["uniform_u", "polaris_u", "dyn_u", "uniform_s", "polaris", "dyn_s"]]
                        + [f"{cov_mean(g, 'dyn_u', 2, 'rank_auc'):.2f}",
                           f"{cov_mean(g, 'dyn_s', 2, 'rank_auc'):.2f}"])
    print(f"**feature signal, mean degree {deg}, depth 2** (accuracy)\n")
    print(table(rows, ["m", "h", "uniform (U)", "static (U)", "dynamic (U)", "uniform (S)",
                       "static (S)", "dynamic (S)", "rank AUC dyn (U)", "rank AUC dyn (S)"]) + "\n")

# ------------------------------------------------------------------ norm bound
print("## Norm bound of the complete layer: κ_l ≤ 1 (l ≥ 2) and b = 0\n")
rows = []
for d in ALL:
    rows.append([d, fmt(d, "polaris"), fmt(d, "c_s"), p_str(d, "c_s", "polaris"),
                 fmt(d, "polaris_u"), fmt(d, "c_u"), p_str(d, "c_u", "polaris_u")])
print(table(rows, ["dataset", "POLARIS", "POLARIS-c", "p", "POLARIS-U", "POLARIS-U-c", "p"]) + "\n")
print("Depth sweep (accuracy):\n")
for d, depths in [("Wisconsin", [2, 4, 8, 16, 32, 64]), ("Actor", [2, 4, 8, 16])]:
    rows = [[c] + [fmt(d, c, L) for L in depths] for c in ["polaris", "c_s", "polaris_u", "c_u"]]
    print(f"**{d}**\n")
    print(table(rows, ["config"] + [f"L={L}" for L in depths]) + "\n")
print("Layer norms, Wisconsin (mean over splits): max over layers of ||H^(l)||_inf, "
      "max κ_l (l ≥ 2), max ||b^(l)||_inf, fraction of runs where the bound holds in every layer:\n")
rows = []
for c in ["polaris", "c_s", "polaris_u", "c_u"]:
    for L in [2, 4, 8, 16, 32, 64]:
        runs = RES.get(("Wisconsin", c, L), {})
        if not runs:
            continue
        D = [x["diag"] for x in runs.values()]
        rows.append([c, L, f"{np.mean([max(l['out_inf'] for l in x['layers']) for x in D]):.3g}",
                     f"{np.mean([max([l['kappa'] for l in x['layers'][1:]] or [0]) for x in D]):.3g}",
                     f"{np.mean([max(l['b_inf'] for l in x['layers']) for x in D]):.3g}",
                     f"{np.mean([x['bound_holds'] for x in D]):.2f}",
                     f"{np.mean([x['layers'][-1]['out_inf'] for x in D]):.3g}"])
print(table(rows, ["config", "L", "max_l ‖H‖∞", "max κ_l (l≥2)", "max ‖b‖∞", "bound holds",
                   "last-layer ‖H‖∞"]) + "\n")

# ------------------------------------------------------------------ ACM-GCN, LRGNN
print("## ACM-GCN(+) and LRGNN (accuracy; AUC for Minesweeper in parentheses)\n")
ACM_LRGNN = ["acmgcn_shared", "acmgcnp_shared", "acmgcnp_own", "lrgnn_shared", "lrgnn_own",
      "polaris", "polaris_u"]
rows = []
for c in ACM_LRGNN:
    row = [c]
    for d in ALL:
        cell = fmt(d, c)
        if d == "Minesweeper":
            cell += f" ({fmt(d, c, key='auc', pct=False)})"
        if c not in ("polaris", "polaris_u"):
            cell += f" p={p_str(d, 'polaris', c)}"
        row.append(cell)
    rows.append(row)
print(table(rows, ["model"] + ALL) + "\n")
print("Epochs actually run by the authors' protocols (mean):\n")
print(table([[c] + [f"{np.mean(list(vec(d, c, 4, 'epochs_run').values())):.0f}"
                    if vec(d, c, 4, 'epochs_run') else "–" for d in ALL]
             for c in ["acmgcnp_own", "lrgnn_own"]], ["model"] + ALL) + "\n")

# ------------------------------------------------------------------ dense baselines
print("## Dense baselines that run out of memory in the paper\n")
print("GloGNN and GGCN: official code through the adapters of Table 3 (depth 4); "
      "SADE-GCN: our reimplementation (2 layers). Accuracy (AUC for Minesweeper); "
      "p = paired Wilcoxon vs POLARIS; '–' = out of memory.\n")
rows = []
for c in ["glognn", "ggcn", "sadegcn", "polaris", "polaris_u"]:
    row = [c]
    for d in ["Actor"] + LARGE:
        nfail = sum(1 for f in FAILED if f[0] == d and f[1] == c)
        cell = fmt(d, c)
        if d == "Minesweeper" and cell != "–":
            cell += f" ({fmt(d, c, key='auc', pct=False)})"
        if c not in ("polaris", "polaris_u") and cell != "–":
            cell += f" p={p_str(d, 'polaris', c)}"
        if nfail:
            cell += f" [{nfail} failed]"
        row.append(cell)
    rows.append(row)
print(table(rows, ["model", "Actor"] + LARGE) + "\n")

# ------------------------------------------------------------------ contextual SBMs
print("## Contextual SBM sweep (K = 5, n = 3000; mean test accuracy over 5 seeds)\n")
hs = [f"{k * 0.05:.2f}" for k in range(17)]
for deg in (5, 20):
    for L in (2, 4):
        rows = []
        for c in ["mlp2", "gcn", "gat", "polaris_u", "polaris"]:
            LL = 2 if c == "mlp2" else L
            rows.append([c] + [fmt(f"csbm_d{deg}_h{h}", c, LL) .split("±")[0] for h in hs])
        print(f"**mean degree {deg}, depth {L}**\n")
        print(table(rows, ["model"] + hs) + "\n")
    rows = []
    for key in ["h", "mean_degree", "rho_neighbour", "gamma_K", "rho_augmented", "gamma_aug",
                "h_star_augmented"]:
        row = [key]
        for h in hs:
            r = RES.get((f"csbm_d{deg}_h{h}", "polaris", 2), {})
            row.append(f"{np.mean([x['graph'][key] for x in r.values()]):.3f}" if r else "–")
        rows.append(row)
    print(f"**graph diagnostics, mean degree {deg}** (neighbour-average projection on the own "
          "class mean vs γ_K(h); with the node itself vs (1 + dγ)/(d + 1))\n")
    print(table(rows, ["quantity"] + hs) + "\n")
