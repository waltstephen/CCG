"""Precision helpers."""
from __future__ import annotations

import torch


def detect_bf16() -> bool:
    """True iff the current CUDA device supports bf16 (A100 / H100 / Ada)."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False
