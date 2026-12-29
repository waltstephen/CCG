"""Label causal graph: ideal weights, rare-edge enhancement Psi(eta), edge sets, player partition.

Convention: ``W[i, j]`` is the causal strength of the edge ``l_j -> l_i`` (paper §3.1–3.2).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def cooccurrence_prior(Y: np.ndarray) -> np.ndarray:
    """f_co-occur(i, j) = P(l_i | l_j) estimated on the training labels (diagonal 0)."""
    Y = Y.astype(np.float64)
    co = Y.T @ Y                                   # co[i, j] = #docs with both i and j
    count = np.diag(co).copy()
    f = co / np.maximum(count[None, :], 1.0)
    np.fill_diagonal(f, 0.0)
    return f.astype(np.float32)


def ideal_weights(f_co: np.ndarray, f_sem: np.ndarray, gamma: float) -> np.ndarray:
    """w~_ij = gamma * f_co(i, j) + (1 - gamma) * f_sem(i, j)  (paper §3.4)."""
    w = gamma * f_co + (1.0 - gamma) * f_sem
    np.fill_diagonal(w, 0.0)
    return w.astype(np.float32)


def rare_edge_weights(rare: np.ndarray, eta: float) -> np.ndarray:
    """Psi(eta)_ij = eta ** I_rare(i, j), I_rare = 1 iff l_i or l_j is rare (paper §3.3)."""
    either = rare[:, None] | rare[None, :]
    return np.where(either, eta, 1.0).astype(np.float32)


def edge_mask(W: torch.Tensor, topk: int, percentile: Optional[float] = None) -> torch.Tensor:
    """Edge set E as a bool (L, L) matrix, ``E[i, j]`` == edge ``l_j -> l_i``.

    Strength = |W[i, j]|. An edge is kept if its strength is among the top-K outgoing strengths
    of ``l_j`` (column j, self-loops excluded) or — when ``percentile`` is given — if it exceeds
    that percentile of all non-zero off-diagonal strengths (Appendix A). With W >= 0 (W at its
    non-negative prior) this is the rule of Appendix A; learned negative (inhibitory) edges keep their place.
    """
    L = W.size(0)
    off = ~torch.eye(L, dtype=torch.bool, device=W.device)
    S = W.abs()
    scores = S.masked_fill(~off, float("-inf"))
    k = min(topk, L - 1)
    E = torch.zeros(L, L, dtype=torch.bool, device=W.device)
    if k > 0:
        idx = scores.topk(k, dim=0).indices                    # (k, L): targets i for each source j
        E.scatter_(0, idx, True)
    if percentile is not None:
        pos = S[off & (S > 0)]
        if pos.numel() > 0:
            thr = torch.quantile(pos.float(), percentile / 100.0)
            E |= off & (S > thr)
    return E & off


def graph_drift(W: np.ndarray, ideal: np.ndarray, edges: np.ndarray, initial_edges: np.ndarray) -> dict:
    """How far the learned W^(1) moved from its prior w~ (off-diagonal), and how much the edge set changed."""
    from scipy.stats import spearmanr

    off = ~np.eye(W.shape[0], dtype=bool)
    d = np.abs(W - ideal)
    E, E0 = edges.astype(bool) & off, initial_edges.astype(bool) & off
    union = (E | E0).sum()
    return {
        "drift_mean": float(d[off].mean()),
        "drift_max": float(d[off].max()),
        "drift_mean_edges": float(d[E].mean()) if E.any() else 0.0,
        "ideal_mean_edges": float(np.abs(ideal[E]).mean()) if E.any() else 0.0,
        "rank_corr_with_prior": float(spearmanr(W[off], ideal[off]).correlation),
        "edge_jaccard_with_initial": float((E & E0).sum() / union) if union else 1.0,
        "n_edges": int(E.sum()),
    }


def partition_labels(W: np.ndarray, E: np.ndarray, n_players: int, seed: int) -> np.ndarray:
    """Causally-driven partition of the labels into ``n_players`` disjoint subsets.

    Spectral clustering of the symmetrised edge-weight graph ``A = W*E + (W*E)^T``,
    i.e. players own densely connected causal subgraphs (paper §3.5).
    """
    L = W.shape[0]
    if n_players <= 1:
        return np.zeros(L, dtype=np.int64)
    if n_players >= L:
        return np.arange(L, dtype=np.int64) % n_players
    from sklearn.cluster import SpectralClustering

    A = np.clip(W, 0.0, None) * E
    A = A + A.T
    A = A + 1e-6 * (1.0 - np.eye(L))   # keep the affinity graph connected
    sc = SpectralClustering(
        n_clusters=n_players, affinity="precomputed", assign_labels="cluster_qr", random_state=seed
    )
    owner = sc.fit_predict(A).astype(np.int64)
    # Guarantee every player owns at least one label.
    for k in range(n_players):
        if not (owner == k).any():
            sizes = np.bincount(owner, minlength=n_players)
            donor = int(np.argmax(sizes))
            owner[np.flatnonzero(owner == donor)[0]] = k
    return owner


def random_partition(L: int, n_players: int, seed: int) -> np.ndarray:
    """Balanced random partition (used when there is no causal graph, i.e. w/o CGM)."""
    rng = np.random.default_rng(seed)
    owner = np.arange(L, dtype=np.int64) % max(1, n_players)
    rng.shuffle(owner)
    return owner
