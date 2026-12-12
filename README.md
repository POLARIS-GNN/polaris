# POLARIS: Polarity and Selectivity-Controlled Graph Attention

Code of the AAAI-27 paper *POLARIS: Polarity and Selectivity-Controlled Graph
Attention for Heterophilous Graph Neural Networks*, by Lamine Diop and Idir
Benouaret (EPITA Research Laboratory (LRE), Le Kremlin-Bicêtre, France).

- Paper with the supplementary material: [`paper/POLARIS_arxiv.pdf`](paper/POLARIS_arxiv.pdf)
- Repository: https://github.com/POLARIS-GNN/polaris

Contents of this README:
[the model](#the-model) ·
[installation](#installation) ·
[quick start](#quick-start) ·
[repository layout](#repository-layout) ·
[shared protocol](#shared-protocol) ·
[paper → code map](#paper--code-map) ·
[analyses with the shared runner](#analyses-with-the-shared-runner) ·
[names in the code and in the paper](#names-in-the-code-and-in-the-paper) ·
[reproducibility](#reproducibility) ·
[tests](#tests) · [citation](#citation)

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

| variant | signed coefficient `psi` | entropy regulariser | in the code |
|---|---|---|---|
| **POLARIS-U** | no | no | `POLARIS(..., agg="sum")`, `beta = 0` |
| **POLARIS-E** | no | yes | `POLARIS(..., agg="sum")`, `beta = 1` |
| **POLARIS** | yes | no | `POLARIS(..., agg="sum", signed=True)`, `beta = 0` |
| **POLARIS-SE** | yes | yes | `POLARIS(..., agg="sum", signed=True)`, `beta = 1` |

The ablation of Table 5 compares the four variants. The signed or unsigned family
is chosen on validation accuracy.

What the paper finds: the accuracy comes from self-retention (`lambda` with the gate)
and, on WebKB, from the sign; the learned attention ranks same-class neighbours at
chance level, and the entropy serves as a calibration control and a diagnostic of
the homophily regime. Per node, the gain of the sign is largest at higher degree and
on nodes without same-class neighbours, as the self-loop threshold of the analysis
predicts (Supp. Table S25).

## Installation

Python ≥ 3.10, PyTorch ≥ 2.0 and PyTorch Geometric ≥ 2.4 (CPU is enough for every
experiment).
```bash
git clone https://github.com/POLARIS-GNN/polaris.git && cd polaris
python -m venv .venv && source .venv/bin/activate
pip install torch                # pick the build for your platform: https://pytorch.org
pip install -e .                 # or: pip install -r requirements.txt
pip install -e ".[viz,dev]"      # optional: matplotlib (Figure 2) and pytest
python -m pytest -q              # checks the installation (a few seconds)
```
All commands below are run from the repository root. Without `pip install -e .`,
prefix them with `PYTHONPATH=.`.

Datasets are downloaded by PyTorch Geometric on first use: WebKB (Texas, Wisconsin,
Cornell), Actor, Planetoid (Cora, Citeseer, Pubmed) and the graphs of Platonov et al.
(Roman-empire, Amazon-ratings, Minesweeper). The scripts of `experiments/main` and
`experiments/supplement` store them under `/tmp/pyg_data`; the shared runner of
`experiments/analyses` uses `POLARIS_DATA_ROOT` (default `/tmp/pyg_data`, or
`./data` in the generated task lists).

## Quick start

Train signed POLARIS on the first Geom-GCN split of Texas with the protocol of the
paper:
```python
from polaris import POLARIS, train_polaris, TrainConfig
from polaris.data import load_dataset
from polaris.utils import set_determinism

set_determinism(0)                                   # seed = split index
data, nf, ncls = load_dataset("Texas", root="/tmp/pyg_data", split=0)
model = POLARIS(nf, 64, ncls, num_layers=4, agg="sum", signed=True)
res = train_polaris(model, data, ncls, TrainConfig(epochs=120))   # beta=0: POLARIS
print(f"test acc {res['acc']:.3f}  ECE {res['ece']:.3f}  "
      f"attention entropy {res['agg_entropy']:.3f} nats")
```
`train_polaris` keeps the checkpoint with the best validation accuracy and returns
its test metrics: `acc`, `f1`, `auc`, `nll`, `brier`, `ece`, `pred_entropy`,
`val_acc`, and the mean per-node attention entropy in nats (`agg_entropy`, per
layer in `agg_entropy_layers`; the paper reports it normalised by the log of the
neighbourhood size). `TrainConfig(beta=1.0)` turns on the entropy regulariser
(POLARIS-E or POLARIS-SE).

## Repository layout
```
polaris/
  models/        POLARIS layer and model (polaris.py); GCN, GAT; GCNII, APPNP,
                 GPR-GNN, FAGCN; LINKX; H2GCN, MixHop, LSGNN; SADE-GCN and SIGMA
                 (class SIMGA); adapters for the official GGCN and GloGNN code
  data/          dataset loading (WebKB, Actor, Planetoid, Platonov et al. graphs)
  metrics/       calibration (ECE, NLL, Brier) and attention entropy
  training/      training loop: validation-selected checkpoint, entropy regulariser
  utils.py       set_determinism(seed)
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
(enforces `kappa_l <= cap` from the second layer on), `attn_score="dynamic"`
(GATv2 score) and `sign_gate` (learned signed/unsigned gate).

## Shared protocol

Hidden 64, depth 4, 120 epochs, Adam lr 0.01 / wd 5e-4, label smoothing 0.1,
dropout 0.5, checkpoint selected on validation accuracy, the 10 Geom-GCN splits
(Cora: the public split, run with 10 seeds), seed = split index. Only the operator changes between rows.
The values in the tables are the mean ± standard deviation over the 10 splits;
paired tests use the split as the unit.

## Paper → code map

Each script prints its table; the commands below write it where the repository keeps
it. Scripts of `experiments/supplement` append to `results/supplement/<name>.txt`
themselves, and those with groups accept `--only <group> ...`.

### Main text (`python -m polaris.experiments.main.<name>`)

| paper | command | output |
|---|---|---|
| Table 3; Table 5 (POLARIS-U, POLARIS-E, POLARIS) | `small_graphs --with-cora > results/main/small_graphs.txt` | `results/main/small_graphs.txt` |
| Table 3 (GGCN, GloGNN, LINKX, SADE-GCN, SIGMA) | `recent_baselines` | `results/main/recent_baselines.txt` |
| paired tests vs GloGNN (text, Sec. Results) | `wilcoxon_glognn` | `results/main/wilcoxon_glognn.txt` |
| Table 4 and its p-values | `large_graphs > results/main/large_graphs.txt` | `results/main/large_graphs.txt` |
| Table 5 (POLARIS-SE row) | `python -m polaris.experiments.supplement.polaris_se_runtime polarisse --with-cora` | `results/supplement/polaris_se.txt`, `polaris_se_cora.txt` |
| Table 6 | `self_mixing_gate` | `results/main/self_mixing_gate.txt` |
| Table 7 | `depth --dataset Wisconsin > results/main/depth.txt` | `results/main/depth.txt` |
| Figure 2 (values) | `entropy_vs_homophily > results/main/entropy_vs_homophily.txt` | `results/main/entropy_vs_homophily.txt` |
| Figure 2 (drawing) | `plot_entropy_vs_homophily figure2.pdf` | `figure2.pdf` (no training; text set by LaTeX when `latex` is installed) |
| training-only label bias (text; Supp. Table S8) | `label_bias_ablation > results/main/label_bias_ablation.txt` | `results/main/label_bias_ablation.txt` |

Table 1 (properties of the operators) and Table 2 (variants) are descriptive. The
LINKX and SADE-GCN rows of Table 3 and the LINKX rows of Table 4 come from the shared
runner (`results/analyses/summary.md`), with the current `LINKX` (adjacency layer
trained) and `SADEGCN` (topology layer trained) classes; `results/main/large_graphs.txt`
and `results/main/recent_baselines.txt` carry these values. GGCN and GloGNN run out of
memory on the large graphs (Table 4), as stated in the paper.

### Supplementary material (`python -m polaris.experiments.supplement.<name>`)

| Supp. table | command | group (`--only`) |
|---|---|---|
| S1, S2, S3 (settings) | — (descriptive: shared, POLARIS and baseline settings) | |
| S4 (tuned protocol) | `python -m polaris.experiments.analyses.tuned_protocol_table <out>/results` | |
| S5 (parameters, time) | `polaris_se_runtime timing` → `results/supplement/runtime.txt` | |
| S6 (adaptive variants) | `baselines_variants_calibration_bias` | `variants` |
| S7 (calibration detail) | `baselines_variants_calibration_bias` | `calib` |
| S8 (label bias) | `baselines_variants_calibration_bias`; `results/analyses/summary.md` (large graphs) | `bias` |
| S9 (signed vs unsigned on validation) | `selection_attention_mass_entropy_gate` | `selection` |
| S10 (same-class attention mass) | `selection_attention_mass_entropy_gate` | `class_mass` |
| S11 (entropy targets) | `selection_attention_mass_entropy_gate` | `entropy_targets` |
| S12 (POLARIS-E vs POLARIS-U) | `polaris_e` | |
| S13 (scope of the sign gate) | `selection_attention_mass_entropy_gate` | `gate_scope` |
| S14 (temperature bounds) | `temperature_bounds_scaling_target` | `tau_bounds` |
| S15 (temperature scaling of the baselines) | `temperature_bounds_scaling_target` | `baseline_scaling` |
| S16 (per-node entropy target) | `temperature_bounds_scaling_target` | `pernode_target` |
| S17 (K-class threshold on the real graphs) | `class_threshold_real` (no training) | |
| S18 (signed coefficient) | `signed_coefficient_depth_actor` → `results/supplement/signed_coefficient_depth_actor.txt` | `psi` |
| S19 (sparsemax) | `sparsemax_heads` → `results/supplement/sparsemax_heads.txt` | |
| S20 (depth on Actor) | `signed_coefficient_depth_actor` → `results/supplement/signed_coefficient_depth_actor.txt` | `depth` |
| S21 (heads) | `sparsemax_heads` → `results/supplement/sparsemax_heads.txt` | |
| S22 (beta, signed) | `beta_sweep_signed` | |
| S23 (beta, citation graphs) | `beta_sweep_homophilous` | |
| S24 (GATv2 score) | shared runner, group `dynamic` → `results/analyses/summary.md` | |
| S25 (degree, local homophily) | `degree_analysis`, `degree_summary` → `results/analyses/degree_summary.md` | |
| S26 (contextual SBMs) | shared runner, groups `main` and `uniform` → `results/analyses/summary.md` | |
| S27 (selectivity diagnostics) | `python -m polaris.experiments.analyses.selectivity_condition <out>/results` → `results/analyses/summary.md` | |
| λ = 0 with the gate (text of the supplement) | shared runner, group `no_self` → `results/analyses/self_retention_without_lambda.md` | |

The repository ships the outputs listed with `→`; the other scripts write
`results/supplement/<name>.txt` when they are run.

## Analyses with the shared runner

One run trains one (config, dataset, depth, split) and writes its metrics,
diagnostics and weights under `<out>/results`; existing runs are skipped, so an
interrupted job can be restarted with the same line.
```bash
A=polaris.experiments.analyses
python -m $A.make_task_list <out> > tasks.txt            # main group: one shell line per run
python -m $A.make_task_list <out> uniform >> tasks.txt   # learned vs uniform attention, synthetic graphs
python -m $A.make_task_list <out> dynamic >> tasks.txt   # GATv2 score (Supp. Table S24)
python -m $A.make_task_list <out> no_self >> tasks.txt   # lambda = 0, gate kept (supplement)
# each line runs: python -m $A.run_analysis <out>/results <config> <dataset> <depth> <splits>
# e.g. one line per array task on Slurm:  sed -n "${SLURM_ARRAY_TASK_ID}p" tasks.txt | bash

python -m $A.selectivity_condition <out>/results          # covariance and rank AUC (Supp. Table S27)
python -m $A.summarize_runs <out>/results > full_summary.md
python -m $A.self_retention_without_lambda <out>/results > results/analyses/self_retention_without_lambda.md
python -m $A.tuned_protocol_table <out>/results           # Supp. Table S4 (ACM-GCN+, LRGNN)

# per-node analysis (Supp. Table S25), one call per dataset
python -m $A.degree_analysis <deg_out> <dataset> polaris:polaris_u
python -m $A.degree_summary <deg_out> > results/analyses/degree_summary.md
python -m $A.degree_table <deg_out>                       # LaTeX rows
```
Configs of the runner: `polaris` (signed) and `polaris_u` (unsigned), and, each in a
signed (`_s`) and an unsigned (`_u`) version: `uniform` (uniform attention), `tau1`
(temperature fixed at 1), `nobias` (no training-only bias), `c` (norm cap
`kappa_l <= 1`, `b = 0`), `lam0` (lambda = 0, gate kept), `lam0_unif` (lambda = 0,
uniform attention), `dyn` (GATv2 score); `lam0_nogate_s` (lambda = 0, no gate).

`results/analyses/summary.md` keeps the parts of the summary reported in the paper:
LINKX and SADE-GCN rows of Table 3, LINKX rows and p-values of Table 4, last row of
Table 6, Supp. Tables S4 (ACM-GCN+, LRGNN), S8, S24, S26 and S27.

External baselines: ACM-GCN(+) and LRGNN run from the authors' official repositories,
GGCN and GloGNN from theirs. Clone them under `external_baselines/` (or set
`POLARIS_EXTERNAL_DIR`); `polaris/models/external_adapters.py` loads them.

## Names in the code and in the paper

| code | paper |
|---|---|
| config `mlp`, row `MLP` in the result files | GCN^1-hop (one GCN layer, `GCN(nf, hid, ncls, 1)`) |
| config `mlp2` (synthetic graphs only) | MLP (feature-only reference of Supp. Table S26) |
| class `SIMGA` | SIGMA (Liu et al., ICDE 2025; earlier preprint name SIMGA) |
| class `SADEGCN` | SADE-GCN |
| `lam-half-no-gate`, `lam0-no-gate` (`self_mixing_gate`) | Table 6, rows lambda = ½ and lambda = 0 without the gate |
| `beta` in `TrainConfig` | strength of the entropy regulariser |
| `rho` (entropy target) | normalised target entropy, Supp. Tables S11 and S16 |

## Reproducibility

- `polaris.utils.set_determinism(seed)` makes a run bit-identical on a fixed device
  and library version. Across platforms (CPU or GPU, PyTorch and PyG versions,
  BLAS library), the floating-point order differs and a few test predictions can
  change. On the small WebKB test sets one node weighs a lot (37 test nodes per
  split on Texas and Cornell: 2.7 points of split accuracy per node).
- The files in `results/` hold the values reported in the paper. As the
  supplementary section *Mechanism and Robustness Analyses* states, its runs were
  made on GPU and the other runs on CPU (Texas, signed POLARIS: 0.781 vs 0.808);
  that section therefore reports differences to POLARIS and POLARIS-U references
  trained in the same runs.
- The scripts of `experiments/main` accept `--epochs` and `--splits` (see `--help`)
  for shorter runs; the defaults (120 epochs, 10 splits) are those of the paper.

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

## License
MIT (see `pyproject.toml`).

## Acknowledgments
This work was jointly supported by the French National Research Agency (ANR)
through the projects PANDORA (ANR-24-CE23-0950) and DECIDON (ANR-25-CE38-4063).
