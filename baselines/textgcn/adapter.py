#!/usr/bin/env python
"""Text GCN (Yao et al., AAAI 2019) on one prepared dataset, official code + official.patch (called by run.py).

    <tf1-env>/bin/python adapter.py --data-dir data/20ng --out-dir <run> --seed 1 --work-dir <work> \
        --repo-dir <env>/repos/textgcn [--window 20] [--hidden 200] [--max-docs N] [--test-idx FILE]

Pre-processing (official remove_words.py + build_graph.py: one heterogeneous graph over all train / validation /
test documents and the vocabulary, PMI word-word edges with window 20, TF-IDF document-word edges) runs once per
dataset and window in --work-dir; training (official train.py: featureless 2-layer GCN, hidden 200, lr 0.02,
dropout 0.5, no weight decay, <= 200 epochs, early stopping 10) runs per seed.
Multi-label data: the official early-stopping rule (stop once the validation loss exceeds the mean of the previous
10 epochs) is switched off and all 200 epochs run (selection stays on validation macro-F1). With sigmoid + BCE the
validation loss first falls to the all-negative solution (p < 0.5 for every label, macro-F1 0) and plateaus there,
which fires the rule after about 20 epochs, before any label is predicted.
"""
import argparse
import os
import sys
from pathlib import Path

COMMON = os.environ.get("GNN_COMMON_DIR") or str(Path(__file__).resolve().parents[1])
os.environ["GNN_COMMON_DIR"] = COMMON
sys.path.insert(0, COMMON)

from common import Dataset, FileLock, export_textgcn_corpus, fresh_copy, run_logged  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    ap.add_argument("--test-idx", help="keep only these test rows (one 0-based index per line)")
    ap.add_argument("--window", type=int, default=20, help="PMI window (official 20; pre-processing)")
    ap.add_argument("--hidden", type=int, default=200, help="first-layer size (official 200)")
    args = ap.parse_args()

    ds = Dataset(args.data_dir, max_docs=args.max_docs, test_idx=args.test_idx)
    name = "ds"  # file stem inside the work dir (the work dir itself is per dataset)
    py = sys.executable
    env = {"PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    W = args.work_dir
    with FileLock(W.rstrip("/") + ".lock"):
        if not os.path.exists(os.path.join(W, ".prepared")):
            fresh_copy(args.repo_dir, W)
            n = export_textgcn_corpus(ds, W, name)
            run_logged([py, "remove_words.py", name], W, env)
            with open(os.path.join(W, "data", "corpus", name + ".clean.txt")) as fh:
                n_clean = len(fh.readlines())
            if n_clean != n:
                raise SystemExit("clean corpus has %d lines for %d documents" % (n_clean, n))
            run_logged([py, "build_graph.py", name, str(args.window)], W, env)
            open(os.path.join(W, ".prepared"), "w").close()
    epochs = 200  # official FLAGS.epochs
    run_logged([py, "train.py", name, "--seed=%d" % args.seed, "--out_dir=%s" % args.out_dir,
                "--multilabel=%s" % (not ds.single_label), "--hidden1=%d" % args.hidden,
                "--epochs=%d" % epochs, "--early_stopping=%d" % (10 if ds.single_label else epochs)], W, env)
    if not os.path.exists(os.path.join(args.out_dir, "selection.json")):
        raise SystemExit("train.py finished without selection.json")


if __name__ == "__main__":
    main()
