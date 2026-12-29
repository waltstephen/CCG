"""Batch collation: tokenises the original text and (for CIL) its augmented views."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class MLCCollator:
    tokenizer: Any
    num_labels: int
    max_length: int = 256
    n_views: int = 0                  # >0: also tokenise ex["views"][:n_views] (view-major order)

    def _encode(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        return self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        enc = self._encode([f["text"] for f in features])
        labels = torch.zeros(len(features), self.num_labels, dtype=torch.float32)
        for row, f in enumerate(features):
            labels[row, f["labels"]] = 1.0
        batch: Dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }
        if self.n_views:
            texts = [f["views"][m] for m in range(self.n_views) for f in features]
            venc = self._encode(texts)
            batch["view_input_ids"] = venc["input_ids"]
            batch["view_attention_mask"] = venc["attention_mask"]
        return batch
