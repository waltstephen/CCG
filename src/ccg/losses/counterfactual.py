"""Counterfactual curiosity (§3.6).

x_cf perturbs 10–15 % of the input tokens (mask / random-vocabulary
replacement), preferring tokens with low gradient saliency (Appendix A); the
counterfactual-consistency reward is C^cf_k(x) = -JS(pi_k(x) || pi_k(x_cf)) and the
diversity term is a KL divergence between a player's prediction and the mean
prediction of the other players. Per-label predictions are Bernoulli distributions.
"""
from __future__ import annotations

from typing import Optional

import torch

_EPS = 1e-4


def bernoulli_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Element-wise KL(Bern(p) || Bern(q))."""
    p = p.clamp(_EPS, 1 - _EPS)
    q = q.clamp(_EPS, 1 - _EPS)
    return p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()


def bernoulli_js(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Element-wise Jensen-Shannon divergence between Bern(p) and Bern(q), in [0, log 2]."""
    m = 0.5 * (p + q)
    return 0.5 * bernoulli_kl(p, m) + 0.5 * bernoulli_kl(q, m)


def low_saliency_perturbation(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    saliency: torch.Tensor,
    *,
    special_ids: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    ratio_min: float,
    ratio_max: float,
    low_pool: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Return x_cf: ``ratio ~ U(ratio_min, ratio_max)`` of each sequence's real tokens are
    replaced — half by ``<mask>``, half by uniformly random non-special vocabulary ids —
    sampled uniformly among the ``low_pool`` fraction of tokens with the lowest saliency.
    """
    B, T = input_ids.shape
    dev = input_ids.device
    real = attention_mask.bool() & ~torch.isin(input_ids, special_ids)
    n_real = real.sum(dim=1)                                                    # (B,)
    ratio = ratio_min + (ratio_max - ratio_min) * torch.rand(B, device=dev, generator=generator)
    n_pert = torch.clamp((ratio * n_real).round().long(), min=1) * (n_real > 0)
    n_pool = torch.maximum(torch.ceil(low_pool * n_real).long(), n_pert)
    # Rank real tokens by saliency (ascending); others are pushed to the end.
    sal = saliency.float().masked_fill(~real, float("inf"))
    rank = sal.argsort(dim=1).argsort(dim=1)                                    # rank of each position
    in_pool = real & (rank < n_pool[:, None])
    # Pick n_pert random positions inside the pool.
    noise = torch.rand(B, T, device=dev, generator=generator).masked_fill(~in_pool, 2.0)
    pick_rank = noise.argsort(dim=1).argsort(dim=1)
    chosen = in_pool & (pick_rank < n_pert[:, None])
    use_mask = torch.rand(B, T, device=dev, generator=generator) < 0.5
    rand_ids = torch.randint(0, vocab_size, (B, T), device=dev, generator=generator)
    bad = torch.isin(rand_ids, special_ids)
    rand_ids = torch.where(bad, torch.full_like(rand_ids, mask_token_id), rand_ids)
    replacement = torch.where(use_mask, torch.full_like(input_ids, mask_token_id), rand_ids)
    return torch.where(chosen, replacement, input_ids)
