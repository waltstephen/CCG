"""Causal invariance loss (§3.7 (1)): sum over environment pairs of the squared distance between a
player's causal features, averaged over batch / dims, measured on batch-standardised features
(W-MSE, Ermolov et al. 2021). Without the standardisation the loss is minimised by mapping every
document to the same feature vector, which collapses the player features."""
from __future__ import annotations

from typing import Sequence

import torch


def contrastive_invariance(features: Sequence[torch.Tensor], *, eps: float = 1e-6) -> torch.Tensor:
    """``features``: one tensor per environment, each (..., B, D) with identical shape.

    Every feature dimension is centred and scaled by its mean / std over the batch (dim -2, all
    environments pooled) before taking distances, so views must be close *relative to the spread
    between documents*; shrinking that spread does not lower the loss.
    """
    x = torch.stack(list(features))                                        # (E, ..., B, D)
    mu = x.mean(dim=(0, -2), keepdim=True)
    sd = x.std(dim=(0, -2), keepdim=True)
    features = list((x - mu) / (sd + eps))
    total = features[0].new_zeros(())
    for m in range(len(features)):
        for n in range(m + 1, len(features)):
            total = total + (features[m] - features[n]).pow(2).mean()
    return total
