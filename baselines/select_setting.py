#!/usr/bin/env python
"""Training setting of a tuned baseline (TextING, Text GCN) on one dataset: the member of its setting family
(run.SETTINGS) with the best seed-1 validation macro-F1; ties keep the earlier member (the official default first).

    python baselines/select_setting.py --model texting --dataset 20ng [--root runs/settings]

Reads ``<root>/<setting>/<dataset>/<model>/s1/results.json`` of every member, i.e. the seed-1 runs of
``python baselines/run.py --model M --dataset D --seed 1 --setting S --out <root>/S``. Prints the member table to
stderr and the selected setting to stdout. Test metrics are never read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DATASETS, SETTINGS  # noqa: E402


def select(root: Path, model: str, dataset: str) -> str:
    scored = []
    for k, setting in enumerate(SETTINGS[model]):
        path = root / setting / dataset / model / "s1" / "results.json"
        if not path.exists():
            raise SystemExit(f"{path} missing: every member's seed-1 run is needed")
        res = json.loads(path.read_text())
        if (res["method"], res["setting"], res["dataset"], res["seed"]) != (model, setting, dataset, 1):
            raise SystemExit(f"{path} holds {res['method']} / {res['setting']} / {res['dataset']} / s{res['seed']}")
        f1 = res["val"]["macro_f1"]
        print(f"{model} {dataset} {setting:>10}: validation macro-F1 {f1:.2f}", file=sys.stderr)
        scored.append((f1, -k, setting))
    return max(scored)[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=[m for m, s in SETTINGS.items() if len(s) > 1])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--root", default="runs/settings", help="<root>/<setting>/<dataset>/<model>/s1/results.json")
    args = ap.parse_args()
    print(select(Path(args.root), args.model, args.dataset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
