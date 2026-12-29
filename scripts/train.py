#!/usr/bin/env python
"""Train + evaluate one run (one process, one device).

    python scripts/train.py --config configs/ccg.json \
        --set data.dataset_dir=data/ohsumed_ml train.seed=1 train.output_dir=runs/ohsumed_ml/ccg/s1

Writes to ``train.output_dir``: config.json, train_log.jsonl, results.json, model.safetensors (best-validation
weights), val_probs.npy / test_probs.npy (+ <test_*>_probs.npy) and, for CCG, graph.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ccg.config import load_config
from ccg.data import load_prepared
from ccg.training import Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    data = load_prepared(cfg.data.dataset_dir)
    result = Trainer(cfg, data, device=args.device).fit()
    print(json.dumps({"RESULT": result}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
