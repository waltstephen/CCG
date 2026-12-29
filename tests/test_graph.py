import numpy as np
import torch

from ccg.modeling.graph import (
    cooccurrence_prior,
    edge_mask,
    ideal_weights,
    partition_labels,
    random_partition,
    rare_edge_weights,
)


def test_cooccurrence_prior_is_conditional_probability_of_target_given_source():
    Y = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 1]], dtype=np.float32)
    f = cooccurrence_prior(Y)
    assert abs(f[1, 0] - 2 / 3) < 1e-6      # P(l1 | l0)
    assert abs(f[0, 1] - 1.0) < 1e-6        # P(l0 | l1)
    assert np.all(np.diag(f) == 0)


def test_ideal_weights_mix_and_zero_diagonal():
    f_co = np.array([[0.3, 1.0], [0.0, 0.2]], dtype=np.float32)
    f_sem = np.array([[1.0, 0.0], [0.4, 1.0]], dtype=np.float32)
    w = ideal_weights(f_co, f_sem, 0.5)
    assert np.allclose(w, [[0.0, 0.5], [0.2, 0.0]])


def test_rare_edge_weights_amplify_edges_touching_a_rare_label():
    psi = rare_edge_weights(np.array([False, True, False]), 1.5)
    assert psi[0, 2] == 1.0 and psi[0, 1] == 1.5 and psi[1, 2] == 1.5


def test_edge_mask_keeps_topk_outgoing_per_source_and_never_self_loops():
    W = torch.tensor([[9.0, 0.1, 0.5], [0.2, 9.0, 0.4], [0.3, 0.9, 9.0]])
    E = edge_mask(W, topk=1)
    # source 0 -> strongest target is 2 (0.3), source 1 -> 2 (0.9), source 2 -> 0 (0.5)
    assert E.tolist() == [[False, False, True], [False, False, False], [True, True, False]]


def test_edge_mask_percentile_adds_strong_edges():
    W = torch.tensor([[0.0, 0.1, 0.8], [0.2, 0.0, 0.7], [0.3, 0.9, 0.0]])
    E = edge_mask(W, topk=1, percentile=50.0)
    assert E[1, 2] and E[0, 2]   # 0.7 and 0.8 exceed the median of positive weights
    assert not E.diagonal().any()


def test_partition_separates_disconnected_causal_subgraphs():
    W = np.zeros((6, 6), dtype=np.float32)
    for block in ([0, 1, 2], [3, 4, 5]):
        for i in block:
            for j in block:
                if i != j:
                    W[i, j] = 0.9
    E = edge_mask(torch.as_tensor(W), topk=2).numpy()
    owner = partition_labels(W, E, 2, seed=0)
    assert len(set(owner[:3])) == 1 and len(set(owner[3:])) == 1 and owner[0] != owner[3]


def test_partition_gives_every_player_a_label():
    rng = np.random.default_rng(0)
    W = rng.random((20, 20)).astype(np.float32)
    E = edge_mask(torch.as_tensor(W), topk=3).numpy()
    owner = partition_labels(W, E, 10, seed=0)
    assert set(owner.tolist()) == set(range(10))
    assert sorted(np.bincount(random_partition(10, 3, seed=1)).tolist()) == [3, 3, 4]
