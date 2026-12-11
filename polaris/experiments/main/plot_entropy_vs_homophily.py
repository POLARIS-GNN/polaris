#!/usr/bin/env python
"""Draw Figure 2 (normalised attention entropy against edge homophily) from the means
of results/main/entropy_vs_homophily.txt, without training.

    python -m polaris.experiments.main.plot_entropy_vs_homophily figure2.pdf
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Text set by LaTeX (Times-like text, Computer Modern math): the PDF then embeds
# Type 1 fonts only. The AAAI-27 kit rejects Type 3 fonts and CID/Identity-H
# fonts, which the default Type 42 output of matplotlib produces.
import shutil
USETEX = shutil.which("latex") is not None
if USETEX:
    matplotlib.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{amssymb}",
    })
else:  # no LaTeX: same figure with matplotlib's own text (TrueType fonts)
    print("latex not found: drawing without usetex (fonts not Type 1)")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "cm",
                                "font.family": "serif"})

# (dataset, edge homophily eta, normalised aggregation entropy H_i/log|N~(i)|)
# means from results/main/entropy_vs_homophily.txt
DATA = [
    ("Texas",     0.108, 0.904),
    ("Cornell",   0.131, 0.843),
    ("Wisconsin", 0.196, 0.933),
    ("Actor",     0.219, 0.993),
    ("Citeseer",  0.736, 0.996),
    ("Pubmed",    0.802, 1.000),
    ("Cora",      0.810, 0.996),
]
# The figure is drawn at its printed size (one AAAI column, 3.31 in wide) and
# included without scaling, so every text element is printed at 9 pt.
COLUMN_IN = 3.31
FS = 9
# per-point label placement (dx, dy in points; ha) to avoid collisions
LABELS = {
    "Texas":     (5, -3, "left"),
    "Cornell":   (5, -2, "left"),
    "Wisconsin": (-5, 2, "right"),
    "Actor":     (5, 0, "left"),
    "Citeseer":  (-8, 13, "right"),
    "Pubmed":    (-3, 13, "center"),
    "Cora":      (0, -13, "center"),
}
# datasets whose label needs a thin leader line to its point
LEADER = {"Citeseer", "Pubmed", "Cora"}
HET = "#c0392b"     # heterophilous points
HOM = "#2471a3"     # homophilous points


def main():
    hs = np.array([d[1] for d in DATA])
    nH = np.array([d[2] for d in DATA])
    r = np.corrcoef(hs, nH)[0, 1]

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.8))

    # regime shading
    ax.axvspan(0.0, 0.5, color=HET, alpha=0.05, zorder=0)
    ax.axvspan(0.5, 1.0, color=HOM, alpha=0.05, zorder=0)
    ax.axvline(0.5, color="grey", ls=":", lw=0.8, zorder=1)
    italic = (lambda s: r"\textit{%s}" % s) if USETEX else (lambda s: s)
    style = {} if USETEX else {"fontstyle": "italic"}
    ax.text(0.25, 0.815, italic("heterophilous"), color=HET, ha="center",
            fontsize=FS, **style)
    ax.text(0.69, 0.815, italic("homophilous"), color=HOM, ha="center",
            fontsize=FS, **style)

    # trend line
    a, b = np.polyfit(hs, nH, 1)
    xx = np.array([0.05, 0.87])
    ax.plot(xx, a * xx + b, color="grey", lw=1.0, ls="--", zorder=2)
    ax.text(0.62, a * 0.62 + b - 0.028, f"fit, $r={r:.2f}$", color="dimgrey",
            ha="center", fontsize=FS, rotation=0)

    for (dn, h, y) in DATA:
        c = HET if h < 0.5 else HOM
        ax.scatter(h, y, s=24, color=c, edgecolor="black", linewidth=0.5,
                   zorder=3)
        dx, dy, ha = LABELS[dn]
        arrow = dict(arrowstyle="-", color="grey", lw=0.5,
                     shrinkA=1, shrinkB=2.5) if dn in LEADER else None
        ax.annotate(dn, (h, y), fontsize=FS, ha=ha, va="center", zorder=4,
                    xytext=(dx, dy), textcoords="offset points",
                    arrowprops=arrow)

    ax.set_xlabel(r"edge homophily $\eta$", fontsize=FS, labelpad=1)
    ax.set_ylabel(r"$H_i/\log|\tilde{\mathcal{N}}(i)|$", fontsize=FS, labelpad=2)
    ax.set_xlim(0.0, 0.88)
    ax.set_ylim(0.80, 1.045)
    ax.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax.tick_params(labelsize=FS, length=2.5, pad=2)
    ax.grid(alpha=0.25, lw=0.5, zorder=0)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.2, top=0.98)

    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "entropy_vs_homophily.pdf"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)          # exact printed size: no tight bbox, no scaling
    print(f"Pearson r = {r:.3f};  saved -> {out}")


if __name__ == "__main__":
    main()
