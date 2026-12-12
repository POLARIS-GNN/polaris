"""Write the task list of the analyses: one shell line per (config, dataset, depth),
looping over its splits (seeds for the synthetic graphs). Lines on the large graphs
come first so that they spread over all array tasks.

    python -m polaris.experiments.analyses.make_task_list <out_root> [group] > tasks.txt

group (default "main"):
  main     per-split large-graph baselines, LINKX and SADE-GCN (Tables 3 and 4);
           selectivity ablations (Supp. Table S8); norm bound with kappa_l <= 1
           and b = 0, and depth sweeps; ACM-GCN(+) and LRGNN (Supp. Table S4);
           contextual SBM sweep (Supp. Table S26)
  uniform  learned vs uniform attention on the contextual SBMs, and two levels of
           feature signal
  dynamic  dynamic (GATv2) attention score on the real and synthetic graphs
           (Supp. Table S24)
  no_self  lambda = 0 with the gate kept, learned vs uniform attention (supplement,
           selectivity diagnostics)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = sys.argv[1]                                   # output root
GROUP = sys.argv[2] if len(sys.argv) > 2 else "main"
OUT, LOGS = f"{R}/results", f"{R}/logs"
ENV = (f"cd {ROOT} && env OMP_NUM_THREADS=1 "
       f"POLARIS_DATA_ROOT=${{POLARIS_DATA_ROOT:-./data}} "
       f"POLARIS_EXTERNAL_DIR=${{POLARIS_EXTERNAL_DIR:-./external_baselines}}")
LARGE = ["Roman-empire", "Amazon-ratings", "Minesweeper"]
SMALL = ["Texas", "Wisconsin", "Cornell", "Actor", "Cora"]
ALL = LARGE + SMALL
S10 = ",".join(map(str, range(10)))
S5 = "0,1,2,3,4"
CSBM = [f"csbm_d{deg}_h{k * 0.05:.2f}" for deg in (5, 20) for k in range(17)]
CSBM_M = [f"csbm_d{deg}_h{h:.2f}_m{m}" for m in (0.5, 2.0) for deg in (5, 20)
          for h in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)]

jobs = []                                          # (tag, cfg, dataset, depth, splits)
if GROUP == "main":
    for d in LARGE:                                # large graphs, per split
        for c in ["mlp", "gcnii", "fagcn", "linkx", "polaris_u", "polaris"]:
            jobs.append(("large", c, d, 4, S10))
    for d in SMALL:
        jobs.append(("linkx", "linkx", d, 4, S10))
    for d in ["Texas", "Wisconsin", "Cornell", "Cora"]:   # Actor: out of memory
        jobs.append(("sadegcn", "sadegcn", d, 4, S10))
    SEL = ["uniform_s", "uniform_u", "tau1_s", "tau1_u", "lam0_nogate_s", "nobias_s",
           "nobias_u"] + [f"rho{r}_{v}" for r in (0.3, 0.5, 0.7, 0.9) for v in "su"]
    for d in ALL:                                  # selectivity ablations
        for c in SEL:
            jobs.append(("selectivity", c, d, 4, S10))
    for d in SMALL:
        for c in ["polaris", "polaris_u"]:
            jobs.append(("selectivity", c, d, 4, S10))
    for d in ALL:                                  # norm bound: kappa_l <= 1, b = 0
        for c in ["c_s", "c_u"]:
            jobs.append(("normbound", c, d, 4, S10))
    for d, depths in [("Wisconsin", [2, 8, 16, 32, 64]), ("Actor", [2, 8, 16])]:
        for L in depths:
            for c in ["polaris", "polaris_u", "c_s", "c_u"]:
                jobs.append(("normbound", c, d, L, S10))
    for d in ALL:                                  # ACM-GCN(+) and LRGNN
        for c in ["acmgcn_shared", "acmgcnp_shared", "acmgcnp_own", "lrgnn_shared",
                  "lrgnn_own"]:
            jobs.append(("acm_lrgnn", c, d, 4, S10))
    for g in CSBM:                                 # contextual SBM sweep
        jobs.append(("csbm", "mlp2", g, 2, S5))
        for L in (2, 4):
            for c in ["gcn", "gat", "polaris_u", "polaris"]:
                jobs.append(("csbm", c, g, L, S5))
elif GROUP == "uniform":
    for g in CSBM:
        for L in (2, 4):
            for c in ["uniform_s", "uniform_u"]:
                jobs.append(("csbm_uniform", c, g, L, S5))
    for g in CSBM_M:
        for c in ["mlp2", "polaris", "polaris_u", "uniform_s", "uniform_u"]:
            jobs.append(("csbm_uniform", c, g, 2, S5))
elif GROUP == "dynamic":
    jobs = [("dynamic", c, d, 4, S10) for d in ALL for c in ["dyn_s", "dyn_u"]]
    for g in CSBM:
        for L in (2, 4):
            for c in ["dyn_s", "dyn_u"]:
                jobs.append(("dynamic", c, g, L, S5))
    for g in CSBM_M:
        for c in ["dyn_s", "dyn_u"]:
            jobs.append(("dynamic", c, g, 2, S5))
elif GROUP == "no_self":
    for d in ALL:
        for c in ["lam0_s", "lam0_u", "lam0_unif_s", "lam0_unif_u"]:
            jobs.append(("no_self", c, d, 4, S10))
else:
    sys.exit(f"unknown group {GROUP!r}: main, uniform, dynamic or no_self")

seen = set()
for tag, c, d, L, s in sorted(jobs, key=lambda j: (j[2] not in LARGE, j[0])):
    if (c, d, L) in seen:
        continue
    seen.add((c, d, L))
    name = f"{tag}-{c}-{d}-L{L}"
    print(f"{ENV} python -u -m polaris.experiments.analyses.run_analysis {OUT} {c} {d} {L} {s} "
          f">> {LOGS}/{name}.log 2>&1; echo \"$(date +%F_%T) exit $? {name}\"")
