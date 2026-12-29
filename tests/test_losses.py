import math

import numpy as np
import torch
import torch.nn.functional as F

from ccg.losses import (
    bernoulli_js,
    causal_graph_loss,
    classification_loss,
    label_weights,
    low_saliency_perturbation,
    prior_offset,
)


def test_label_weights_upweight_rare_labels_and_have_unit_mean():
    a = label_weights(np.array([10000, 100, 1]), 0.25)
    assert abs(a.mean() - 1.0) < 1e-6
    assert a[2] > a[1] > a[0]
    assert abs(a[2] / a[1] - 100 ** 0.25) < 1e-4


def test_bce_alpha_only_scales_positive_term():
    logits = torch.tensor([[0.3, -1.2]])
    y = torch.tensor([[1.0, 0.0]])
    plain = F.binary_cross_entropy_with_logits(logits, y)
    assert torch.allclose(classification_loss(logits, y, alpha=torch.ones(2)), plain)
    # weighting label 1 (a negative here) changes nothing; weighting label 0 (positive) does
    assert torch.allclose(classification_loss(logits, y, alpha=torch.tensor([1.0, 3.0])), plain)
    assert classification_loss(logits, y, alpha=torch.tensor([3.0, 1.0])) > plain


def test_prior_offset_is_the_prior_log_odds():
    assert np.allclose(prior_offset(np.array([900, 100]), 1000), np.log([0.9 / 0.1, 0.1 / 0.9]))
    # a label without training documents counts as one document; one on every document is clipped (finite)
    off = prior_offset(np.array([0, 1000]), 1000)
    assert np.isclose(off[0], np.log(0.001 / 0.999)) and np.isfinite(off[1]) and off[1] > 0


def test_causal_graph_loss_fits_ideal_weights_with_rare_enhancement():
    ideal = torch.tensor([[0.0, 0.5], [0.2, 0.0]])
    psi = torch.tensor([[1.0, 1.5], [1.5, 1.5]])
    assert causal_graph_loss(ideal.clone(), ideal, psi, lambda_selfloop=0.1).item() == 0.0
    W = ideal + torch.tensor([[0.0, 0.1], [0.0, 0.0]])
    # pair term averaged over the L(L-1) = 2 off-diagonal pairs
    assert abs(causal_graph_loss(W, ideal, psi, lambda_selfloop=0.1).item() - 1.5 * 0.01 / 2) < 1e-6


def test_causal_graph_loss_counts_self_loops_like_l0():
    ideal = torch.zeros(2, 2)
    W = torch.tensor([[0.7, 0.0], [0.0, -2.0]])
    # each non-zero diagonal entry costs ~lambda / L, independent of its magnitude
    assert abs(causal_graph_loss(W, ideal, torch.ones(2, 2), lambda_selfloop=0.1).item() - 0.1) < 1e-4


def test_bernoulli_js_is_symmetric_and_bounded():
    p = torch.tensor([0.0, 0.3, 1.0])
    q = torch.tensor([1.0, 0.3, 0.0])
    js = bernoulli_js(p, q)
    assert torch.allclose(js, bernoulli_js(q, p))
    assert js[1].item() < 1e-6
    assert (js <= math.log(2) + 1e-6).all()


def test_low_saliency_perturbation_changes_10_to_15_percent_of_real_low_saliency_tokens():
    torch.manual_seed(0)
    B, T = 4, 82
    special = torch.tensor([0, 1, 2])          # bos, pad, eos
    ids = torch.randint(10, 100, (B, T))
    ids[:, 0], ids[:, 81] = 0, 2
    mask = torch.ones(B, T, dtype=torch.long)
    ids[3, 41:] = 1                            # one padded sequence (40 real tokens)
    mask[3, 41:] = 0
    saliency = torch.arange(T, dtype=torch.float).repeat(B, 1)   # earlier tokens = lower saliency
    gen = torch.Generator().manual_seed(0)
    cf = low_saliency_perturbation(
        ids, mask, saliency, special_ids=special, mask_token_id=3, vocab_size=100,
        ratio_min=0.10, ratio_max=0.15, low_pool=0.5, generator=gen,
    )
    changed = cf != ids
    assert not changed[:, 0].any() and not changed[:, 81].any() and not changed[3, 41:].any()
    n_real = torch.tensor([80, 80, 80, 40])
    for b in range(B):
        # positions replaced by an identical random id are not visible; allow a slack of 1
        assert int(0.10 * n_real[b]) - 1 <= int(changed[b].sum()) <= round(0.15 * n_real[b].item())
        pos = changed[b].nonzero().flatten()
        assert (pos <= n_real[b] // 2 + 1).all()   # inside the lowest-saliency half
