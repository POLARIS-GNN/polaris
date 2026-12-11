# POLARIS: Polarity and Selectivity-Controlled Graph Attention

Code of the AAAI-27 paper *POLARIS: Polarity and Selectivity-Controlled Graph
Attention for Heterophilous Graph Neural Networks*, by Lamine Diop and Idir
Benouaret (EPITA Research Laboratory (LRE), Le Kremlin-Bicêtre, France).

- Paper with the supplementary material: [`paper/POLARIS_arxiv.pdf`](paper/POLARIS_arxiv.pdf)
- Repository: https://github.com/POLARIS-GNN/polaris

## The model

POLARIS factorises every edge weight as `w_ij = alpha_ij * psi_ij`:

- `alpha_ij`: a softmax with a bounded, learned temperature over the neighbours and
  the node itself; its entropy (the selectivity of the aggregation) is explicit and
  can be steered by an optional regulariser;
- `psi_ij = tanh(c . [h_i || h_j])` in (-1, 1): a signed coefficient, learned from
  the node-classification loss without edge supervision, that lets a neighbour
  attract or repel.

A convex self-neighbour mix `u_i = lambda h_i + (1 - lambda) m_i + b` and a gate keep
the node's own features. Since `|w_ij| <= alpha_ij`, every layer satisfies, at
inference, `||H^(l+1)||_inf <= kappa_l ||H^(l)||_inf + ||b^(l)||_inf`, with `kappa_l`
the largest column l1 norm of the projection (Theorem 1). A training-only bias uses
the training labels to guide the attention and is exactly zero at inference.

Variants: **POLARIS** (signed), **POLARIS-U** (unsigned), **POLARIS-E** and
**POLARIS-SE** (unsigned and signed, with the entropy regulariser; the ablation of Table 5 compares all four). The signed or
unsigned family is chosen on validation accuracy.

What the paper finds: the accuracy comes from self-retention (`lambda` with the gate)
and, on the most heterophilous graphs, from the sign; the learned attention ranks
same-class neighbours at chance level, and the entropy serves as a calibration
control and a diagnostic of the homophily regime. Per node, the gain of the sign is
largest at higher degree and on nodes without same-class neighbours, as the
self-loop threshold of the analysis predicts (Supp. Table S25).

## Install
```bash
git clone https://github.com/POLARIS-GNN/polaris.git && cd polaris
pip install -e .            # or: pip install -r requirements.txt
```
All commands below are run from the repository root (without `pip install -e .`,
prefix them with `PYTHONPATH=.`). Datasets are downloaded by PyTorch Geometric
into `POLARIS_DATA_ROOT`.

## Layout
```
polaris/
  models/        POLARIS layer and model (polaris.py); GCN, GAT; GCNII, APPNP,
                 GPR-GNN, FAGCN; LINKX; H2GCN, MixHop, LSGNN; SADE-GCN and SIMGA;
                 adapters for the official GGCN and GloGNN code
  data/          dataset loading (WebKB, Actor, Planetoid, Platonov et al. graphs)
  metrics/       calibration (ECE, NLL, Brier) and attention entropy
  training/      training loop: validation-selected checkpoint, entropy regulariser
  experiments/
    main/        experiments of the main text
    supplement/  experiments of the supplementary material
    analyses/    shared runner, task list and summaries of the per-split analyses
  tests/         property tests (label safety of the training bias, permutation
                 equivariance, gradient of the entropy regulariser)
results/
  main/          outputs of experiments/main
  supplement/    outputs of experiments/supplement
  analyses/      summaries of experiments/analyses
paper/           the paper with its supplementary material
```

`POLARIS(...)` options used by the analyses (the defaults give the model of the
paper): `attn_mode="uniform"` (uniform attention over the augmented neighbourhood),
`fixed_tau`, `fixed_lam`, `use_gate`, `use_disc_bias`, `use_bias`, `proj_l1_cap`
(enforces `kappa_l <= cap` from the second layer on) and `attn_score="dynamic"`
(GATv2 score).

## Shared protocol
Hidden 64, depth 4, 120 epochs, Adam lr 0.01 / wd 5e-4, label smoothing 0.1,
dropout 0.5, checkpoint selected on validation accuracy, the 10 Geom-GCN splits
(Cora: public split), seed = split index; only the operator changes between rows.
`polaris.utils.set_determinism(seed)` makes a run bit-identical on a fixed device.
The baseline named `MLP` in the result files (config `mlp`) is one GCN layer,
reported as GCN^1-hop in the paper; `mlp2` is a true MLP (synthetic graphs only).

## Main text (`polaris/experiments/main`)

| command (`python -m polaris.experiments.main.<name>`) | output | paper |
|---|---|---|
| `small_graphs --with-cora > results/main/small_graphs.txt` | `results/main/small_graphs.txt` | Table 3; Table 5 (POLARIS-U, POLARIS-E, POLARIS) |
| `polaris_se_runtime polarisse --with-cora` (in `experiments/supplement`) | `results/supplement/polaris_se.txt`, `results/supplement/polaris_se_cora.txt` | Table 5 (POLARIS-SE row) |
| `recent_baselines` | `results/main/recent_baselines.txt` | Table 3 (GGCN, GloGNN) |
| `wilcoxon_glognn` | `results/main/wilcoxon_glognn.txt` | paired tests vs GloGNN |
| `large_graphs > results/main/large_graphs.txt` | `results/main/large_graphs.txt` | Table 4 |
| `self_mixing_gate` | `results/main/self_mixing_gate.txt` | Table 6 |
| `depth --dataset Wisconsin > results/main/depth.txt` | `results/main/depth.txt` | Table 7 |
| `entropy_vs_homophily > results/main/entropy_vs_homophily.txt` | `results/main/entropy_vs_homophily.txt` | Figure 2 (values) |
| `plot_entropy_vs_homophily figure2.pdf` | `figure2.pdf` | Figure 2 (from the values, no training; drawn at the printed column size, text set by LaTeX when `latex` is installed) |
| `label_bias_ablation > results/main/label_bias_ablation.txt` | `results/main/label_bias_ablation.txt` | training-only label bias |

The LINKX and SADE-GCN rows of Table 3 and the LINKX rows of Table 4 come from the
shared runner below (`results/analyses/summary.md`), with the current `LINKX` and
`SADEGCN` classes; the columns of these two models in `results/main/*.txt` are not
the ones reported.

## Supplementary material (`polaris/experiments/supplement`)

Each script appends to `results/supplement/<name>.txt`; scripts with groups accept
`--only <group> ...`.

| `python -m polaris.experiments.supplement.<name>` | content |
|---|---|
| `baselines_variants_calibration_bias` | H2GCN, MixHop, LSGNN; per-node temperature and per-edge sign gate; calibration and temperature scaling; label-bias weight |
| `selection_attention_mass_entropy_gate` | signed vs unsigned selection on validation; same-class attention mass per class; fixed entropy targets; scope of a signed/unsigned gate |
| `temperature_bounds_scaling_target` | temperature bounds; temperature scaling of the baselines; per-node vs global entropy target |
| `signed_coefficient_depth_actor` | signed coefficient on same- and different-class edges; depth on Actor |
| `sparsemax_heads` | sparsemax attention; number of heads |
| `polaris_e` | POLARIS-E vs POLARIS-U |
| `polaris_se_runtime polarisse [--with-cora]` / `timing` | POLARIS-SE (signed, entropy regulariser) next to POLARIS-U, POLARIS-E and POLARIS: main-paper Table 5; parameters and running time |
| `beta_sweep_signed` | regulariser strength on signed POLARIS |
| `beta_sweep_homophilous` | regulariser strength on POLARIS-U, citation graphs |
| `class_threshold_real` | K-class threshold measured on the real graphs (no training) |

## Analyses with the shared runner (`polaris/experiments/analyses`)

One run trains one (config, dataset, depth, split) and writes its metrics,
diagnostics and weights under `<out>/results`; existing runs are skipped.
```bash
A=polaris.experiments.analyses
python -m $A.make_task_list <out> > tasks.txt            # main group: one shell line per run
python -m $A.make_task_list <out> uniform >> tasks.txt   # learned vs uniform attention, synthetic graphs
python -m $A.make_task_list <out> dynamic >> tasks.txt   # GATv2 score (Supp. Table S24)
python -m $A.make_task_list <out> no_self >> tasks.txt   # lambda = 0, gate kept (supplement)
# each line runs: python -m $A.run_analysis <out>/results <config> <dataset> <depth> <splits>

python -m $A.selectivity_condition <out>/results          # covariance and rank AUC (Supp. Table S26)
python -m $A.summarize_runs <out>/results > full_summary.md
python -m $A.self_retention_without_lambda <out>/results  # lambda = 0: learned vs uniform
python -m $A.tuned_protocol_table <out>/results           # Supp. Table S4 (ACM-GCN+, LRGNN)

# per-node analysis (Supp. Table S25), one call per dataset
python -m $A.degree_analysis <deg_out> <dataset> polaris:polaris_u
python -m $A.degree_summary <deg_out> > results/analyses/degree_summary.md
python -m $A.degree_table <deg_out>                       # LaTeX rows
```
`results/analyses/summary.md` keeps the parts of the summary reported in the paper:
LINKX and SADE-GCN rows of Table 3, LINKX rows and p-values of Table 4, last row of
Table 6, Supp. Tables S4 (ACM-GCN+, LRGNN), S8, S24, S26 and S27.

ACM-GCN(+) and LRGNN run from the authors' official repositories, GGCN and GloGNN
from theirs; place them under `external_baselines/` (or set `POLARIS_EXTERNAL_DIR`).

## Tests
```bash
python -m pytest -q
```

## Citation
```bibtex
@inproceedings{diop2027polaris,
  title     = {{POLARIS}: Polarity and Selectivity-Controlled Graph Attention for Heterophilous Graph Neural Networks},
  author    = {Diop, Lamine and Benouaret, Idir},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Acknowledgments
This work was jointly supported by the French National Research Agency (ANR)
through the projects PANDORA (ANR-24-CE23-0950) and DECIDON (ANR-25-CE38-4063).
