"""Paired sign-flip permutation test with the split as the unit.

The test sets of the ten splits overlap, and within a split every prediction comes
from the same trained model, so neither predictions nor nodes are independent. The
splits are: each one is an independent random partition with its own seed. For
each split k, d_k is the accuracy of model A minus that of model B on the nodes of
the bin; the statistic is T = sum_k d_k. Under the null hypothesis the two models
are exchangeable within each split, so the sign of every d_k is flipped
independently; the two-sided p-value is exact (2^K sign patterns, K <= 10 splits
with nodes in the bin; smallest attainable value 2 / 2^K).
"""
from __future__ import annotations

import itertools

import numpy as np


def split_sign_flip_p(splits, a, b):
    splits, a, b = np.asarray(splits), np.asarray(a, float), np.asarray(b, float)
    d = np.array([a[splits == k].mean() - b[splits == k].mean() for k in np.unique(splits)])
    if d.size == 0 or np.allclose(d, 0):
        return 1.0
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=d.size)))
    stat = (signs * d).sum(1)
    return float(np.mean(np.abs(stat) >= abs(d.sum()) - 1e-12))
