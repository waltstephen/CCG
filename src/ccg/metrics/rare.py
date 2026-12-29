"""Rare-Label F1@p% (paper §4.1): F1 over the labels whose training frequency is in the
bottom p% — the floor(p * L) least frequent labels (ties broken by label index) —
macro-averaged over those labels."""
from __future__ import annotations

import numpy as np

from ccg.metrics.multilabel import per_label_f1


def bottom_fraction_labels(train_counts: np.ndarray, fraction: float) -> np.ndarray:
    """Boolean mask of the ``floor(fraction * L)`` (at least 1) least frequent labels."""
    L = len(train_counts)
    k = max(1, int(np.floor(fraction * L + 1e-9)))
    order = np.lexsort((np.arange(L), np.asarray(train_counts)))
    mask = np.zeros(L, dtype=bool)
    mask[order[:k]] = True
    return mask


def rare_f1_at(pred: np.ndarray, Y: np.ndarray, train_counts: np.ndarray, fraction: float) -> float:
    """Macro F1 over the bottom-``fraction`` labels. Labels with neither a positive nor a
    prediction in the evaluation set have undefined F1 and are skipped."""
    f1, defined = per_label_f1(pred, Y)
    rare = bottom_fraction_labels(train_counts, fraction) & defined
    return float(f1[rare].mean()) if rare.any() else 0.0
