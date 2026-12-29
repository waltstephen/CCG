"""Prepared-dataset loader.

``scripts/prepare_data.py`` writes one directory per dataset::

    meta.json            name, label_names, label_descriptions, single_label, source, sizes
    train.jsonl          {"text": str, "labels": [int, ...]}
    validation.jsonl
    test.jsonl
    test_<name>.jsonl    optional extra test sets (rcv1: test_50k.jsonl, a fixed 50,000-document subset of test.jsonl),
                         scored with the best-validation weights like test.jsonl, never used for selection
    train_views.jsonl    {"views": [str, ...]}  — augmented environments, aligned with train.jsonl
    label_semantic.npy   (L, L) cosine similarity of label descriptions (f_semantic)

:func:`load_prepared` reads it back; :func:`label_matrix` turns label-index lists into
a multi-hot matrix.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class PreparedData:
    name: str
    label_names: List[str]
    label_descriptions: List[str]
    single_label: bool
    splits: Dict[str, List[dict]]
    label_semantic: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    @property
    def num_labels(self) -> int:
        return len(self.label_names)

    def labels(self, split: str) -> np.ndarray:
        return label_matrix(self.splits[split], self.num_labels)

    def train_counts(self) -> np.ndarray:
        return self.labels("train").sum(axis=0)


def _read_jsonl(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def label_matrix(examples: List[dict], num_labels: int) -> np.ndarray:
    Y = np.zeros((len(examples), num_labels), dtype=np.float32)
    for row, ex in enumerate(examples):
        Y[row, ex["labels"]] = 1.0
    return Y


def load_prepared(dataset_dir: str, *, max_eval_examples: int = 0) -> PreparedData:
    """``max_eval_examples`` > 0 keeps only the first that many rows of every split except train."""
    root = Path(dataset_dir)
    with open(root / "meta.json") as fh:
        meta = json.load(fh)
    splits = {s: _read_jsonl(root / f"{s}.jsonl") for s in ("train", "validation", "test")}
    for path in sorted(root.glob("test_*.jsonl")):
        splits[path.stem] = _read_jsonl(path)
    views_path = root / "train_views.jsonl"
    if views_path.exists():
        views = _read_jsonl(views_path)
        if len(views) != len(splits["train"]):
            raise ValueError(f"{views_path}: {len(views)} rows but train has {len(splits['train'])}")
        for ex, v in zip(splits["train"], views):
            ex["views"] = v["views"]
    if max_eval_examples:
        for s in splits:
            if s != "train":
                splits[s] = splits[s][:max_eval_examples]
    sem_path = root / "label_semantic.npy"
    return PreparedData(
        name=meta["name"],
        label_names=meta["label_names"],
        label_descriptions=meta["label_descriptions"],
        single_label=bool(meta["single_label"]),
        splits=splits,
        label_semantic=np.load(sem_path) if sem_path.exists() else None,
        meta=meta,
    )
