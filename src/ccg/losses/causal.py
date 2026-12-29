"""Causal-graph learning objective and the (rare-label weighted) classification loss.

* :func:`causal_graph_loss` — §3.4:
  ``L_causal = sum_{i != j} Psi(eta)_ij (w_ij - w~_ij)^2 + lambda * sum_i |w_ii|_0``, averaged:
  the pair term is divided by L(L-1) and the self-loop term by L, so the pull towards w~ does not
  grow with L^2 against the per-example data loss. The l0 count is not differentiable; it is
  replaced by the smooth surrogate ``1 - exp(-w^2 / (2 s^2))`` (s = 0.01), which equals the l0
  norm in the limit s -> 0.
* :func:`label_weights` / :func:`classification_loss` — §3.8: the positive term of
  label l is weighted by alpha(l) ∝ freq(l)^-0.25, normalised to mean 1 (Appendix A);
  softmax cross-entropy for single-label datasets.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def causal_graph_loss(
    W: torch.Tensor,
    ideal: torch.Tensor,
    psi: torch.Tensor,
    *,
    lambda_selfloop: float,
    l0_scale: float = 0.01,
) -> torch.Tensor:
    L = W.size(0)
    off = ~torch.eye(L, dtype=torch.bool, device=W.device)
    fit = (psi * (W - ideal).pow(2))[off].sum()
    diag = torch.diagonal(W)
    selfloop = (1.0 - torch.exp(-diag.pow(2) / (2 * l0_scale ** 2))).sum()
    fit, selfloop = fit / max(1, L * (L - 1)), selfloop / L
    return fit + lambda_selfloop * selfloop


def label_weights(train_counts: np.ndarray, power: float) -> np.ndarray:
    a = np.maximum(train_counts.astype(np.float64), 1.0) ** (-power)
    return (a / a.mean()).astype(np.float32)


def prior_offset(train_counts: np.ndarray, n_train: int) -> np.ndarray:
    """Per-label prior log-odds log(pi / (1 - pi)), pi = document frequency (initial bias of the label SEM)."""
    c = np.maximum(train_counts.astype(np.float64), 1.0)
    pi = np.clip(c / n_train, 1.0 / (n_train + 1), 1.0 - 1.0 / (n_train + 1))
    return np.log(pi / (1.0 - pi)).astype(np.float32)


def classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    kind: str = "bce",
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``bce``: mean over (batch, labels) of -[alpha_l y log s(z) + (1 - y) log(1 - s(z))];
    ``ce``: softmax cross-entropy against the single positive label, class weights alpha
    (weighted mean)."""
    z = logits.float()
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(z, targets, pos_weight=alpha)
    if kind == "ce":
        return F.cross_entropy(z, targets.argmax(dim=-1), weight=alpha)
    raise ValueError(f"unknown loss {kind!r}")
