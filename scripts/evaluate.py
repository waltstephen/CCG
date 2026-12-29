#!/usr/bin/env python
"""Rebuild a trained model from its run directory and evaluate it.

    python scripts/evaluate.py --run <dir with config.json + model.safetensors> --data-dir data/ohsumed_ml \
        [--splits validation test ...] [--max-examples N] [--device cpu|cuda] [--out eval.json]

The model is built from ``<run>/config.json`` (``data.dataset_dir`` replaced by ``--data-dir``: the prepared dataset
the run was trained on; its train split fixes the label prior, player partition and initial edges) and loaded with
``<run>/model.safetensors``; the splits (default: validation, test and every test_* split of the dataset) are scored
with the trainer's own evaluation code (same metric keys as results.json). If the run directory has results.json, the
logged metrics of every full split and the max abs difference are reported too; if it has ``<split>_probs.npy``
(``val_probs.npy`` for validation), the max |p - logged p| on the evaluated rows (``--max-examples N``: the first N
rows of every split). bf16 autocast is used on CUDA only, so CPU scores differ from logged GPU scores in the last
digits.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ccg.training import evaluate_run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="directory with config.json and model.safetensors")
    ap.add_argument("--data-dir", required=True, help="prepared dataset, e.g. data/ohsumed_ml")
    ap.add_argument("--splits", nargs="+", default=None, help="default: validation, test and every test_* split")
    ap.add_argument("--max-examples", type=int, default=0, help="evaluate the first N rows of every split (0 = all)")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--out", default=None, help="also write the JSON report here")
    args = ap.parse_args()

    report = evaluate_run(args.run, args.data_dir, splits=args.splits, max_examples=args.max_examples,
                          device=args.device)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
