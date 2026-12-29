#!/usr/bin/env python
"""Score a run's saved probabilities against a prepared dataset (no model, no GPU).

    python scripts/score_predictions.py --run runs/rcv1/ccg/s1 --split test_50k --data-dir data/rcv1 \
        [--rare 0.2 0.3 0.4 0.5]

Reads ``<run>/<split>_probs.npy`` (``val_probs.npy`` for validation) and prints mAP, micro / macro F1 and Rare-F1 at
the given fractions. ``--data-dir`` defaults to ``data.dataset_dir`` of ``<run>/config.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from ccg.data import load_prepared
from ccg.metrics import evaluate_predictions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", help="validation, test or a test_* split (e.g. test_50k)")
    ap.add_argument("--data-dir", default=None, help="default: data.dataset_dir of <run>/config.json")
    ap.add_argument("--rare", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    args = ap.parse_args()

    run = Path(args.run)
    data_dir = args.data_dir or json.loads((run / "config.json").read_text())["data"]["dataset_dir"]
    data = load_prepared(data_dir)
    if args.split not in data.splits or args.split == "train":
        raise SystemExit(f"{data_dir} has no evaluation split {args.split!r} (available: {sorted(data.splits)})")
    probs = np.load(run / ("val_probs.npy" if args.split == "validation" else f"{args.split}_probs.npy"))
    Y = data.labels(args.split)
    if probs.shape != Y.shape:
        raise SystemExit(f"probabilities {probs.shape} vs labels {Y.shape} of {data_dir}:{args.split}")
    metrics = evaluate_predictions(
        probs.astype(np.float32), Y, data.train_counts(), single_label=data.single_label, rare_fractions=args.rare
    )
    print(json.dumps({"run": str(run), "data_dir": str(data_dir), "split": args.split, **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
