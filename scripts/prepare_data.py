#!/usr/bin/env python
"""Download and prepare the four datasets (+ f_semantic + CIL views) into data/<name>.

    python scripts/prepare_data.py                               # 20ng dbpedia_lt ohsumed_ml rcv1, 3 CIL views each
    python scripts/prepare_data.py --datasets dbpedia_lt --n-views 5     # data/dbpedia_lt_m5 (Table 4, M = 5)
    python scripts/prepare_data.py --no-views                    # evaluation only: no train_views.jsonl

20ng: Text-GCN split, validation 10 % of each class. dbpedia_lt: long-tailed training subset of DBpedia (l3 class sizes
500 * 100^(-r/218), i.e. 500 .. 5 documents), 5,000 validation documents, the full test split. ohsumed_ml: Joachims'
multi-label Ohsumed. rcv1: RCV1-v2 / LYRL2004 (stemmed token text), test = all 781,265 LYRL2004 test documents,
test_50k = the subset listed in data_splits/rcv1_test50k.txt.

CIL views (train_views.jsonl): two WordNet synonym replacements and one en->de->en back-translation (stemmed rcv1:
stem-space synonyms and one EDA deletion/swap instead); --n-views N > 3 appends N - 3 synonym-replacement views and
writes the dataset as <name>_m<N>. Back-translation runs in fp16 on CUDA.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from ccg.data.prepare import (
    build_20ng,
    build_dbpedia_lt,
    build_ohsumed_ml,
    build_rcv1,
    label_semantic_similarity,
    write_dataset,
)

DATASETS = ("20ng", "dbpedia_lt", "ohsumed_ml", "rcv1")


def _default_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--raw", default=None, help="download cache (default: <out>/raw)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dbpedia-validation", type=int, default=5000, help="dbpedia_lt validation documents (0 = all)")
    ap.add_argument("--lt-ratio", type=float, default=100.0, help="dbpedia_lt: largest / smallest l3 class size")
    ap.add_argument("--lt-max", type=int, default=500, help="dbpedia_lt: documents of the largest l3 class")
    ap.add_argument("--rcv1-test50k", default=str(ROOT / "data_splits" / "rcv1_test50k.txt"),
                    help="0-based test row indices of rcv1's test_50k split")
    ap.add_argument("--semantic-encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--no-views", action="store_true", help="skip train_views.jsonl (enough for evaluation)")
    ap.add_argument("--n-views", type=int, default=3, help="CIL views per train document (> 3: dataset <name>_m<N>)")
    ap.add_argument("--bt-batch-size", type=int, default=128)
    ap.add_argument("--device", default=None, help="default: cuda:0 if available, else cpu")
    ap.add_argument("--bt-forward", default="Helsinki-NLP/opus-mt-en-de")
    ap.add_argument("--bt-backward", default="Helsinki-NLP/opus-mt-de-en")
    args = ap.parse_args()
    if args.n_views < 3:
        raise SystemExit("--n-views must be >= 3 (model.n_aug_views selects how many views a run uses)")
    if args.no_views and args.n_views != 3:
        raise SystemExit("--n-views needs the views (drop --no-views)")
    device = args.device or _default_device()

    out = Path(args.out)
    raw = Path(args.raw) if args.raw else out / "raw"
    for name in args.datasets:
        t0 = time.time()
        if name == "dbpedia_lt":
            meta, splits = build_dbpedia_lt(
                raw, max_validation=args.dbpedia_validation, seed=args.seed,
                long_tail_ratio=args.lt_ratio, long_tail_max=args.lt_max,
            )
        elif name == "ohsumed_ml":
            meta, splits = build_ohsumed_ml(raw, val_frac=args.val_frac, seed=args.seed)
        elif name == "rcv1":
            meta, splits = build_rcv1(raw, val_frac=args.val_frac, seed=args.seed, test50k_index=Path(args.rcv1_test50k))
        else:
            meta, splits = build_20ng(raw, val_frac=args.val_frac, seed=args.seed)
        if args.n_views > 3:
            meta["name"] = f"{name}_m{args.n_views}"
            meta["views"] = (f"{args.n_views} per train document: views[:3] = those of {name}, views[3:] = synonym "
                             f"replacement with rng seeds {', '.join(str(args.seed + 3 + k) for k in range(args.n_views - 3))}")
        meta["semantic_encoder"] = args.semantic_encoder
        d = out / meta["name"]
        write_dataset(d, meta, splits)
        sem = label_semantic_similarity(meta["label_descriptions"], args.semantic_encoder, device=device)
        np.save(d / "label_semantic.npy", sem)
        counts = np.zeros(len(meta["label_names"]), dtype=np.int64)
        for ex in splits["train"]:
            counts[ex["labels"]] += 1
        print(json.dumps({
            "dataset": meta["name"],
            "sizes": {s: len(v) for s, v in splits.items()},
            "num_labels": len(meta["label_names"]),
            "train_count_min/median/max": [int(counts.min()), int(np.median(counts)), int(counts.max())],
            "seconds": round(time.time() - t0, 1),
        }), flush=True)

        if not args.no_views:
            import nltk

            for pkg in ("wordnet", "omw-1.4", "stopwords"):
                if not nltk.download(pkg, quiet=True):
                    raise RuntimeError(f"nltk.download({pkg!r}) failed (behind a proxy set NLTK_ALLOW_PROXIED_URLOPEN=1)")
            from ccg.data.augment import BackTranslator, cil_views, wordnet_stem_synonyms

            t0 = time.time()
            texts = [ex["text"] for ex in splits["train"]]
            if meta.get("stemmed"):
                table = wordnet_stem_synonyms({w for t in texts for w in t.split()})
                print(json.dumps({"dataset": meta["name"], "stem_synonym_table": len(table)}), flush=True)
                views = cil_views(texts, seed=args.seed, n_views=args.n_views, table=table)
            else:
                bt = BackTranslator(device, forward_model=args.bt_forward, backward_model=args.bt_backward,
                                    batch_size=args.bt_batch_size)
                views = cil_views(texts, seed=args.seed, n_views=args.n_views, paraphrase=bt)
            with open(d / "train_views.jsonl", "w") as fh:
                for v in views:
                    fh.write(json.dumps({"views": v}) + "\n")
            print(json.dumps({"dataset": meta["name"], "views": args.n_views, "seconds": round(time.time() - t0, 1)}),
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
