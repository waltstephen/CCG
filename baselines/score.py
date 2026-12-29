"""results.json of one graph-baseline run from its saved probabilities (main environment: ccg.metrics + sklearn).

Same metric code and decision rule as the CCG / RoBERTa runs (ccg.metrics.evaluate_predictions: arg-max on
single-label data, p >= 0.5 on multi-label data; Rare-F1@p over the floor(p*L) least frequent training labels).

``test_idx`` (RCV1: data_splits/rcv1_test50k.txt, the 50,000-document test subset shared with RoBERTa / CCG):
"test" = metrics on those documents. Models that process the whole corpus at once (``probs_on_subset``) saved
probabilities for the subset rows only; the inductive models saved the full test split, scored on the subset rows
("test") and on all rows ("test_full").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from ccg.data import load_prepared  # noqa: E402
from ccg.metrics import evaluate_predictions  # noqa: E402

from common import read_indices  # noqa: E402

OFFICIAL = json.loads((HERE / "official.json").read_text())


def score_run(run_dir: Path, data_dir: Path, *, method: str, setting: str, model_name: str, seed: int,
              test_idx: Optional[str] = None, probs_on_subset: bool = False, max_docs: int = 0) -> dict:
    """Write ``run_dir/results.json`` and return it. ``test_idx`` is a repo-relative path (recorded as given)."""
    data = load_prepared(str(data_dir))
    sel = json.loads((run_dir / "selection.json").read_text())
    counts = data.train_counts()
    idx = np.asarray(read_indices(REPO / test_idx), dtype=np.int64) if test_idx else None
    out = {"dataset": data.name, "method": method, "setting": setting, "model": model_name, "seed": seed}
    for split, key in (("validation", "val"), ("test", "test")):
        probs = np.load(run_dir / f"{key}_probs.npy").astype(np.float32)
        Y = data.labels(split)
        sub = idx if split == "test" else None
        if sub is not None and probs_on_subset:
            Y = Y[sub]
        if max_docs:
            Y = Y[:max_docs]
        if probs.shape != Y.shape:
            raise SystemExit(f"{run_dir}: {key}_probs {probs.shape} vs {split} labels {Y.shape}")
        if sub is not None and not probs_on_subset and not max_docs:
            out["test_full"] = evaluate_predictions(probs, Y, counts, single_label=data.single_label)
            probs, Y = probs[sub], Y[sub]
        out[key] = evaluate_predictions(probs, Y, counts, single_label=data.single_label)
    out.update(
        best_epoch=sel.get("best_epoch"),
        epochs_run=sel.get("epochs_run"),
        train_seconds=sel.get("train_seconds"),
        sizes={s: len(v) for s, v in data.splits.items()},
        num_labels=data.num_labels,
        single_label=data.single_label,
        selection=sel,
        official=OFFICIAL[method],
        test_subset=(Path(test_idx).stem + (" (probabilities on the subset only)" if probs_on_subset
                                            else " (full test also scored: test_full)"))
        if test_idx and not max_docs else "",
    )
    if test_idx and not max_docs:
        out["test_source"] = {"indices": str(test_idx), "n": int(len(idx))}
    if max_docs:
        out["max_docs"] = max_docs
    tmp = run_dir / "results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(run_dir / "results.json")
    return out
