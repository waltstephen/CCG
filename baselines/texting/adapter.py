#!/usr/bin/env python
"""TextING (Zhang et al., ACL 2020) on one prepared dataset, official code + official.patch (called by run.py).

    <tf1-env>/bin/python adapter.py --data-dir data/20ng --out-dir <run> --seed 1 --work-dir <work> \
        --repo-dir <env>/repos/texting [--lr 0.01] [--hidden 96] [--steps 2] [--max-docs N]

Pre-processing (official remove_words.py + build_graph.py, window 3, GloVe 6B-300d with U(-0.01, 0.01) OOV vectors)
runs once per dataset in --work-dir; training (official train.py defaults: 200 epochs, batch 4096, hidden 96,
2 graph steps, dropout 0.5, no weight decay, no early stopping) runs per seed. Learning rate 0.01 ("Empirically,
we set the learning rate as 0.01 with Adam", Zhang et al., 2020, §3) by default; the repo default is 0.005.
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
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--steps", type=int, default=2, help="graph layers (gated GNN steps)")
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    ap.add_argument("--test-idx", help="keep only these test rows (one 0-based index per line)")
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
            glove = os.path.join(os.environ["GNN_ASSETS"], "glove.6B.300d.txt")
            os.symlink(glove, os.path.join(W, "glove.6B.300d.txt"))
            run_logged([py, "remove_words.py", name], W, env)
            with open(os.path.join(W, "data", "corpus", name + ".clean.txt")) as fh:
                n_clean = len(fh.readlines())
            if n_clean != n:
                raise SystemExit("clean corpus has %d lines for %d documents" % (n_clean, n))
            run_logged([py, "build_graph.py", name], W, env)
            open(os.path.join(W, ".prepared"), "w").close()
    run_logged([py, "train.py", "--dataset", name, "--seed", str(args.seed), "--out_dir", args.out_dir,
                "--learning_rate", repr(args.lr), "--hidden", str(args.hidden), "--steps", str(args.steps),
                "--multilabel=%s" % (not ds.single_label)], W, env)
    if not os.path.exists(os.path.join(args.out_dir, "selection.json")):
        raise SystemExit("train.py finished without selection.json")


if __name__ == "__main__":
    main()
