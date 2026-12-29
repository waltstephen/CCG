#!/usr/bin/env python
"""HGAT (Yang et al., ACM TOIS 2021; Hu et al., EMNLP 2019) on one prepared dataset without entity nodes, official
code + official.patch (called by run.py).

    <torch-env>/bin/python adapter.py --data-dir data/20ng --out-dir <run> --seed 1 --work-dir <work> \
        --repo-dir <env>/repos/hgat [--max-docs N] [--test-idx FILE]

Entity nodes need TagMe entity linking, i.e. a personal D4Science token, so HGAT runs with text and topic nodes only
(the 'w/o entity' variant of the HGAT papers): every document gets an empty annotation list and the official
entity steps are skipped (the authors' word2vec entity vectors and Wikipedia abstracts are not needed).
Pre-processing runs once per work dir (official build_network.py -> build_features.py -> build_data.py, official
constants: text TF-IDF with min_df 10, sklearn LDA with 20 topics / 1200 iterations / alpha = beta = 0.1
(random_state 0), 2 topics per text, edge filters SIM 0.5, LP 0.75, RHO 0.3), then <work-dir>/.prepared. Training
(official model/code/train.py: transductive full-batch HGAT, 300 epochs, hidden 512, node- and type-level attention,
gamma 0.1, Adam; official dataset branches: single-label LR 0.005 / dropout 0.8 / WD 5e-6 + NLL, multi-label
('multi' in the name) LR 0.05 / dropout 0.5 / WD 0 + margin loss) runs per seed.
HGAT is transductive: every train / validation / test document is a node (rcv1: --test-idx, the 50,000-document
test subset shared with RoBERTa / CCG).
"""
import argparse
import json
import os
import sys
from pathlib import Path

COMMON = os.environ.get("GNN_COMMON_DIR") or str(Path(__file__).resolve().parents[1])
os.environ["GNN_COMMON_DIR"] = COMMON
sys.path.insert(0, COMMON)

from common import Dataset, FileLock, fresh_copy, one_line, run_logged  # noqa: E402

# Document ids in the official files: digit strings (build_data.py tells text nodes from entities by str.isdigit()),
# offset by 10^9 so that they stay disjoint from digit-only Wikipedia entity titles (years such as '1993'). The ids
# also fix the node order (sets of ids are iterated under PYTHONHASHSEED=0).
DOC_ID0 = 10 ** 9


def make_writable(root):
    for d, _, files in os.walk(root):
        os.chmod(d, os.stat(d).st_mode | 0o700)
        for f in files:
            p = os.path.join(d, f)
            os.chmod(p, os.stat(p).st_mode | 0o600)


def documents(ds):
    """(id, 0/1 label string in our label order, one-line text) for train, then validation, then test (jsonl order)."""
    docs = []
    for split in ("train", "validation", "test"):
        for text, labels in zip(ds.texts(split), ds.labels(split)):
            if ds.single_label and len(labels) != 1:
                raise SystemExit("single-label dataset with %d labels in a %s document" % (len(labels), split))
            on = set(labels)
            cat = " ".join("1" if j in on else "0" for j in range(ds.L))
            docs.append((str(DOC_ID0 + len(docs)), cat, one_line(text)))
    return docs


def export(docs, W, name, split_sizes):
    """Official raw-data layout: data/<name>/<name>.txt ('id\\tcategory\\ttext'), <name>2entity.txt ('id\\t[]': no
    entity annotations, tagMe.py's output format) and train.list / vali.list / test.list (our split, read by
    sample(resample=False))."""
    d = os.path.join(W, "data", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".txt"), "w", encoding="utf-8") as ft, \
            open(os.path.join(d, name + "2entity.txt"), "w", encoding="utf-8") as fe:
        for i, cat, text in docs:
            ft.write("%s\t%s\t%s\n" % (i, cat, text))
            fe.write("%s\t%s\n" % (i, json.dumps([])))
    start = 0
    for f, n in zip(("train.list", "vali.list", "test.list"), split_sizes):
        with open(os.path.join(d, f), "w") as fh:
            fh.write("\n".join(i for i, _, _ in docs[start:start + n]))
        start += n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    ap.add_argument("--test-idx", help="keep only these test rows (one 0-based index per line; transductive graph)")
    args = ap.parse_args()

    ds = Dataset(args.data_dir, max_docs=args.max_docs, test_idx=args.test_idx)
    # File stem of the official scripts; 'multi' in the name selects the official multi-label path of train.py.
    name = "ccg" if ds.single_label else "ccg_multi"
    out_dir = os.path.abspath(args.out_dir)
    W = os.path.abspath(args.work_dir)
    py = sys.executable
    # PYTHONHASHSEED: build_network / build_data iterate sets of strings (node ids);
    # PYTHONUTF8: the official scripts open text files with the locale encoding.
    env = {"HGAT_DATASET": name, "HGAT_ENTITIES": "none", "PYTHONHASHSEED": "0", "PYTHONUTF8": "1",
           "GNN_COMMON_DIR": COMMON, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    with FileLock(W.rstrip("/") + ".lock"):
        fresh = not os.path.exists(os.path.join(W, ".prepared"))
        if fresh:
            fresh_copy(args.repo_dir, W)
            make_writable(W)
            docs = documents(ds)
            export(docs, W, name, [len(ds.splits[s]) for s in ("train", "validation", "test")])
            print("[hgat] exported %d documents (%d labels, %s), no entity nodes"
                  % (len(docs), ds.L, "single-label" if ds.single_label else "multi-label"), flush=True)
            for script in ("build_network.py", "build_features.py", "build_data.py"):
                run_logged([py, script], W, env)
        for split, f in (("train", "train.map"), ("validation", "vali.map"), ("test", "test.map")):
            with open(os.path.join(W, "model", "data", name, f)) as fh:
                n = sum(1 for line in fh if line.strip())
            if n != len(ds.splits[split]):  # every document is a node; also catches a work dir of other options
                raise SystemExit("%s has %d nodes for %d %s documents" % (f, n, len(ds.splits[split]), split))
        if fresh:
            open(os.path.join(W, ".prepared"), "w").close()
    os.makedirs(out_dir, exist_ok=True)
    run_logged([py, "train.py", "--seed", str(args.seed), "--out_dir", out_dir, "--types", "text,topic"],
               os.path.join(W, "model", "code"), env)
    if not os.path.exists(os.path.join(out_dir, "selection.json")):
        raise SystemExit("train.py finished without selection.json")


if __name__ == "__main__":
    main()
