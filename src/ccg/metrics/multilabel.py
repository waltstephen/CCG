"""Multi-label metrics: decisions, per-label F1, micro/macro F1 and mAP."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def decide(probs: np.ndarray, single_label: bool, threshold: float = 0.5) -> np.ndarray:
    """Binary predictions: arg-max label for single-label datasets, ``p >= threshold`` otherwise."""
    if single_label:
        pred = np.zeros(probs.shape, dtype=np.int64)
        pred[np.arange(len(probs)), probs.argmax(axis=1)] = 1
        return pred
    return (probs >= threshold).astype(np.int64)


def _counts(pred: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y = Y.astype(np.int64)
    tp = (pred & Y).sum(axis=0)
    fp = (pred & (1 - Y)).sum(axis=0)
    fn = ((1 - pred) & Y).sum(axis=0)
    return tp, fp, fn


def per_label_f1(pred: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-label F1 and a mask of labels where it is defined (tp + fp + fn > 0)."""
    tp, fp, fn = _counts(pred, Y)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1, denom > 0


def micro_f1(pred: np.ndarray, Y: np.ndarray) -> float:
    tp, fp, fn = (c.sum() for c in _counts(pred, Y))
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def macro_f1(pred: np.ndarray, Y: np.ndarray) -> float:
    f1, defined = per_label_f1(pred, Y)
    return float(f1[defined].mean()) if defined.any() else 0.0


def mean_average_precision(probs: np.ndarray, Y: np.ndarray) -> float:
    """Macro mean over labels (with >= 1 positive) of average precision."""
    from sklearn.metrics import average_precision_score

    aps = [average_precision_score(Y[:, j], probs[:, j]) for j in range(Y.shape[1]) if Y[:, j].any()]
    return float(np.mean(aps)) if aps else 0.0
