"""Rebuild a trained run from its directory and evaluate it with the trainer's own evaluation code.

A run directory holds ``config.json`` and ``model.safetensors`` (written by :meth:`Trainer.fit`). The model is rebuilt
by the :class:`Trainer` constructor from the config and the prepared dataset (train labels -> label prior w~,
player partition, initial edges; ``label_semantic.npy`` for w~; the CIL views file is not needed), then every
parameter and buffer — including the active edges and the player of every label — is loaded from the weights file
(strict ``load_state_dict``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from safetensors.torch import load_file

from ccg.config import load_config
from ccg.data import load_prepared
from ccg.training.trainer import WEIGHTS, Trainer


def load_trained(run_dir: str, data_dir: str, *, max_examples: int = 0, device: Optional[str] = None) -> Trainer:
    """Trainer of ``<run_dir>/config.json`` (``data.dataset_dir`` replaced by ``data_dir``) on the prepared dataset
    ``data_dir`` (first ``max_examples`` rows of every split but train if > 0), with ``<run_dir>/model.safetensors``
    loaded."""
    run = Path(run_dir)
    cfg = load_config(str(run / "config.json"), [f"data.dataset_dir={data_dir}"])
    data = load_prepared(cfg.data.dataset_dir, max_eval_examples=max_examples)
    trainer = Trainer(cfg, data, device=device)
    trainer.model.load_state_dict(load_file(str(run / WEIGHTS)))
    return trainer


def _probs_file(run: Path, split: str) -> Path:
    return run / ("val_probs.npy" if split == "validation" else f"{split}_probs.npy")


def evaluate_run(
    run_dir: str, data_dir: str, *, splits: Optional[Sequence[str]] = None, max_examples: int = 0,
    device: Optional[str] = None,
) -> dict:
    """Metrics of the trained run on ``splits`` (default: validation, test and every test_* split of the dataset),
    keyed like results.json. Against what the run logged: with full splits (``max_examples`` 0) the logged metrics
    of results.json and their max abs difference; on the evaluated rows the max abs difference between the
    probabilities, rounded to the precision they were saved in, and ``<split>_probs.npy``."""
    run = Path(run_dir)
    trainer = load_trained(str(run), data_dir, max_examples=max_examples, device=device)
    available = trainer.data.splits
    splits = list(splits or ["validation", "test", *sorted(s for s in available if s.startswith("test_"))])
    missing = [s for s in splits if s not in available or s == "train"]
    if missing:
        raise ValueError(f"{data_dir} has no evaluation split {missing} (available: {sorted(available)})")
    logged = json.loads((run / "results.json").read_text()) if (run / "results.json").exists() else {}
    out = {"run": str(run), "data_dir": str(data_dir), "device": trainer.device.type, "max_examples": max_examples,
           "splits": {}}
    for split in splits:
        metrics, probs = trainer.evaluate(split)
        rec = {"n": int(len(probs)), "metrics": metrics}
        key = "val" if split == "validation" else split
        if not max_examples and isinstance(logged.get(key), dict):
            ref = logged[key]
            rec["logged"] = ref
            rec["metrics_max_abs_diff"] = max(abs(v - ref[k]) for k, v in metrics.items() if k in ref)
        path = _probs_file(run, split)
        if path.exists():
            saved = np.load(path)[: len(probs)]
            rec["probs_max_abs_diff"] = float(
                np.abs(probs.astype(saved.dtype).astype(np.float32) - saved.astype(np.float32)).max()
            )
        out["splits"][split] = rec
    return out
