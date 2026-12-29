from typing import Dict, Sequence

import numpy as np

from ccg.metrics.multilabel import decide, macro_f1, mean_average_precision, micro_f1, per_label_f1
from ccg.metrics.rare import bottom_fraction_labels, rare_f1_at


def evaluate_predictions(
    probs: np.ndarray,
    Y: np.ndarray,
    train_counts: np.ndarray,
    *,
    single_label: bool,
    rare_fractions: Sequence[float] = (0.2, 0.3, 0.4, 0.5),
) -> Dict[str, float]:
    """All reported metrics (as percentages): mAP, Rare-F1@p%, micro/macro F1. Decisions: arg-max for single-label
    datasets, threshold 0.5 otherwise."""
    pred = decide(probs, single_label)
    out = {
        "map": 100 * mean_average_precision(probs, Y),
        "micro_f1": 100 * micro_f1(pred, Y),
        "macro_f1": 100 * macro_f1(pred, Y),
    }
    for p in rare_fractions:
        out[f"rare_f1@{round(100 * p)}"] = 100 * rare_f1_at(pred, Y, train_counts, p)
    return out


__all__ = [
    "bottom_fraction_labels",
    "decide",
    "evaluate_predictions",
    "macro_f1",
    "mean_average_precision",
    "micro_f1",
    "per_label_f1",
    "rare_f1_at",
]
