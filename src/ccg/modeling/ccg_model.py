"""CCG model: RoBERTa encoder + N cooperative players + Neural SEM, and the RoBERTa baseline.

* Each player P_k has a causal feature encoder h_k (§3.7) and a linear label
  classifier W_l (the h_n^T W_l term of L_base, §3.8) over *all* labels; the
  prediction for label l is taken from its owner player (labels are partitioned into
  disjoint subsets L_k, §3.5).
* Neural SEM (§3.1): the owner adds sum_{j != i} M_ij * w_ij * h_ij(x). ``w`` = W^(1) is the
  learned causal weight matrix and M the causal mask: edge l_j -> l_i in E and both labels
  owned by the same player (M = sum_k M_k). Two choices of h_ij (``model.sem_input``):
  - ``features``: h_ij(x) = theta_ij^T ReLU(U h_k(x)), a 2-layer MLP (hidden ``sem_hidden``,
    ReLU) whose second layer is factorised per pair, theta_ij = p_i ⊙ q_j, so the sum costs
    O(L^2 S) instead of materialising L^2 MLPs. W is not identifiable here (theta absorbs it).
  - ``parents``: h_ij(x) = s_j(x), the player's (detached) predicted probability of the parent
    label l_j, so w_ij is how much evidence for l_j moves the logit of l_i.

Everything the forward pass needs is a parameter or a persistent buffer (player of every label
``owner`` / ``own`` / ``same_player``, active edges ``edges``), so ``state_dict`` alone restores
a trained model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ccg.config import ModelArgs
from ccg.modeling.backbone import Backbone


@dataclass
class CCGOutput:
    logits: torch.Tensor          # (B, L) owner predictions
    player_logits: torch.Tensor   # (N, B, L) every player's prediction for every label
    features: torch.Tensor        # (N, B, D) h_k(x)


class PlayerEncoder(nn.Module):
    def __init__(self, hidden: int, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CCGModel(nn.Module):
    def __init__(self, args: ModelArgs, num_labels: int, *, owner: np.ndarray, ideal: Optional[np.ndarray] = None):
        super().__init__()
        self.backbone = Backbone(args.backbone, pooling=args.pooling)
        H, D, L = self.backbone.hidden_size, args.player_dim, num_labels
        N = int(owner.max()) + 1
        self.num_labels, self.n_players = L, N
        self.players = nn.ModuleList([PlayerEncoder(H, D, args.dropout) for _ in range(N)])
        self.cls_weight = nn.Parameter(torch.randn(N, L, D) * 0.02)
        self.cls_bias = nn.Parameter(torch.zeros(N, L))
        owner_t = torch.as_tensor(owner, dtype=torch.long)
        self.register_buffer("owner", owner_t)
        self.register_buffer("own", nn.functional.one_hot(owner_t, N).T.bool())   # (N, L)
        self.register_buffer("same_player", owner_t[:, None] == owner_t[None, :])
        self.use_sem = ideal is not None
        self.sem_input = args.sem_input
        self.softmax_parents = args.loss == "ce"
        if self.use_sem:
            S = args.sem_hidden
            if self.sem_input == "features":
                self.sem_in = nn.Linear(D, S)
                self.sem_p = nn.Parameter(torch.randn(L, S) * args.sem_init)
                self.sem_q = nn.Parameter(torch.randn(L, S) * args.sem_init)
            elif self.sem_input != "parents":
                raise ValueError(f"unknown sem_input {self.sem_input!r}")
            self.causal_w = nn.Parameter(torch.as_tensor(ideal, dtype=torch.float32).clone())
            self.register_buffer("edges", torch.zeros(L, L, dtype=torch.bool))
            if args.sem_fit_weight > 0:
                self.sem_bias = nn.Parameter(torch.zeros(L))

    def label_sem_logits(self, Y: torch.Tensor) -> torch.Tensor:
        """Structural equations on observed label vectors: logit_i = sum_{j != i} w_ij y_j + b_i (B, L)."""
        off = 1.0 - torch.eye(self.num_labels, device=Y.device)
        return Y @ (self.causal_w * off).T + self.sem_bias

    def set_edges(self, E: torch.Tensor) -> None:
        self.edges.copy_(E)

    def causal_mask(self) -> torch.Tensor:
        """M = E ∩ (same player), as a float (L, L) matrix."""
        return (self.edges & self.same_player).float()

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> CCGOutput:
        pooled = self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooled.float()
        feats = torch.stack([p(pooled) for p in self.players])                       # (N, B, D)
        logits = torch.einsum("nbd,nld->nbl", feats, self.cls_weight) + self.cls_bias[:, None, :]
        if self.use_sem:
            WM = self.causal_w * self.causal_mask()                                   # (L, L): M_ij w_ij
            if self.sem_input == "parents":
                z = logits.detach().float()
                s = torch.softmax(z, dim=-1) if self.softmax_parents else torch.sigmoid(z)   # (N, B, L) parents
                sem = torch.einsum("nbj,ij->nbi", s, WM)                              # sum_j M_ij w_ij s_j(x)
            else:
                z = torch.relu(self.sem_in(feats))                                    # (N, B, S)
                sem = torch.einsum("nbs,ls->nbl", z, self.sem_p * (WM @ self.sem_q))  # sum_j M_ij w_ij h_ij(x)
            logits = logits + sem * self.own[:, None, :]                              # only the owner uses SEM
        final = logits.gather(0, self.owner.view(1, 1, -1).expand(1, logits.size(1), -1)).squeeze(0)
        return CCGOutput(logits=final, player_logits=logits, features=feats)


class EncoderClassifier(nn.Module):
    """RoBERTa baseline: pooled encoder output -> dropout -> linear (one logit per label)."""

    def __init__(self, args: ModelArgs, num_labels: int):
        super().__init__()
        self.backbone = Backbone(args.backbone, pooling=args.pooling)
        self.drop = nn.Dropout(args.dropout)
        self.fc = nn.Linear(self.backbone.hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooled = self.backbone(input_ids=input_ids, attention_mask=attention_mask).pooled.float()
        return self.fc(self.drop(pooled))
