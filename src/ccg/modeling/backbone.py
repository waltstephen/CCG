"""HuggingFace encoder wrapper with mean / CLS pooling.

Weights are loaded in fp32 so AdamW keeps full-precision master weights; the trainer runs
the forward pass under bf16 autocast on CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel


@dataclass
class BackboneOutput:
    pooled: torch.Tensor           # (B, H)
    hidden_states: torch.Tensor    # (B, T, H)
    attention_mask: torch.Tensor   # (B, T)


class Backbone(nn.Module):
    def __init__(self, name_or_path: str, *, pooling: str = "mean"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            name_or_path, dtype=torch.float32, attn_implementation="sdpa", add_pooling_layer=False
        )
        self.hidden_size = self.encoder.config.hidden_size
        self.pooling = pooling

    def input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()

    def _pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return hidden[:, 0]
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> BackboneOutput:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self._pool(hidden, attention_mask)
        return BackboneOutput(pooled=pooled, hidden_states=hidden, attention_mask=attention_mask)
