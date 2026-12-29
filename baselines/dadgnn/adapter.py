#!/usr/bin/env python
"""DADGNN (Liu et al., EMNLP 2021) on one prepared dataset, official code + official.patch (called by run.py).

    <torch-env>/bin/python adapter.py --data-dir data/20ng --out-dir <run> --seed 1 --work-dir <work> \
        --repo-dir <env>/repos/dadgnn [--max-docs N] [--test-idx FILE]

Pre-processing (once per dataset, seed-independent) exports our splits in the official input format
data/ds/{ds-train.txt, ds-dev.txt (= OUR validation split), ds-test.txt, label.txt, ds-vocab.txt}:
  * one '<label>\\t<text>' line per document, no trailing newline (the official get_content() splits on '\\n'
    and cannot parse an empty last line); text = Kim / Text GCN clean_str(), the tokenisation of the released
    data/mr files (lower-cased, punctuation split off, "'s" / "n't" detached, parentheses kept as '\\(' '\\)');
  * label field = label name on single-label data, comma-separated label names on multi-label data; label.txt
    lists our label names in meta order (= probability columns), without a trailing newline (the released
    label.txt files end with one, which adds an empty extra class);
  * train documents in a random order fixed by seed 0 for every run (the official loop never shuffles; the
    released files are pre-shuffled); dev / test documents in validation.jsonl / test.jsonl order;
  * vocabulary = every token of train + dev + test, first-occurrence order, min_count 1: the convention of the
    released data/mr and data/SST2 vocab files (exactly the union of their three splits' tokens; the repo has no
    build_vocab method). Transductive vocabulary: test-only words keep their GloVe (or OOV random) vector, which
    only Adam's weight-decay term changes. No 'UNK' entry is added: word2id() never misses a token of the union.
Training (per seed): official train_pre.py defaults (ngram 4, num_hidden 64, num_layers 5, num_heads 2, k 5,
alpha 0.5, dropout 0.5, weight decay 1e-6, Adam lr 1e-3, batch 64, 100 epochs, max_length 350, evaluation every
100 iterations, early stop after 10 epochs without improvement), selection on our validation macro-F1; the test
split is scored once, after training, with the best-validation weights (kept in memory).
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

COMMON = os.environ.get("GNN_COMMON_DIR") or str(Path(__file__).resolve().parents[1])
os.environ["GNN_COMMON_DIR"] = COMMON
sys.path.insert(0, COMMON)

from common import Dataset, FileLock, fresh_copy, run_logged  # noqa: E402

NAME = "ds"  # file stem inside the work dir (the work dir itself is per dataset)
TRAIN_ORDER_SEED = 0


def clean_str(string):
    """Kim (2014) / Text GCN clean_str with its exact replacement values (the released DADGNN data/mr text is its
    output; the parenthesis replacements keep their backslash, as in the non-raw string literals of clean_str)."""
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " 's", string)
    string = re.sub(r"\'ve", " 've", string)
    string = re.sub(r"n\'t", " n't", string)
    string = re.sub(r"\'re", " 're", string)
    string = re.sub(r"\'d", " 'd", string)
    string = re.sub(r"\'ll", " 'll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", r" \( ", string)
    string = re.sub(r"\)", r" \) ", string)
    string = re.sub(r"\?", r" \? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower()


def label_tokens(names):
    """Label names usable in the '<label>\\t<text>' field (no whitespace or ','); indices if that is not injective."""
    toks = [re.sub(r"[\s,]+", "_", n.strip()) or "_" for n in names]
    if len(set(toks)) != len(toks):
        toks = [str(i) for i in range(len(names))]
    return toks


def export(ds, work_dir, max_docs):
    out = os.path.join(work_dir, "data", NAME)
    os.makedirs(out, exist_ok=True)
    toks = label_tokens(ds.label_names)
    order = {"train": list(range(len(ds.splits["train"])))}
    random.Random(TRAIN_ORDER_SEED).shuffle(order["train"])
    vocab, seen = [], set()
    counts = {}
    for split, mode in (("train", "train"), ("validation", "dev"), ("test", "test")):
        rows = ds.splits[split]
        idx = order.get(split, range(len(rows)))
        with open(os.path.join(out, "%s-%s.txt" % (NAME, mode)), "w") as fh:
            for k, i in enumerate(idx):  # streamed; '\n' between lines, none after the last
                labels = rows[i]["labels"]
                if ds.single_label and len(labels) != 1:
                    raise SystemExit("single-label dataset with %d labels in %s row %d" % (len(labels), split, i))
                doc = clean_str(rows[i]["text"])
                for w in doc.split(" "):  # exactly the tokens DataHelper looks up
                    if w not in seen:
                        seen.add(w)
                        vocab.append(w)
                fh.write(("\n" if k else "") + ",".join(toks[l] for l in labels) + "\t" + doc)
        counts[mode] = len(rows)
    with open(os.path.join(out, "label.txt"), "w") as fh:
        fh.write("\n".join(toks))
    with open(os.path.join(out, NAME + "-vocab.txt"), "w") as fh:
        fh.write("\n".join(vocab))
    counts.update(vocab=len(vocab), labels=len(toks), train_order_seed=TRAIN_ORDER_SEED, max_docs=max_docs,
                  test_subset=ds.test_subset)
    with open(os.path.join(out, "export.json"), "w") as fh:
        json.dump(counts, fh, indent=1)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    ap.add_argument("--test-idx", help="keep only these test rows (one 0-based index per line)")
    args = ap.parse_args()

    ds = Dataset(args.data_dir, max_docs=args.max_docs, test_idx=args.test_idx)
    W = os.path.abspath(args.work_dir)
    out_dir = os.path.abspath(args.out_dir)  # train_pre.py runs with cwd = W
    env = {"DGLBACKEND": "pytorch", "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    with FileLock(W + ".lock"):
        if not os.path.exists(os.path.join(W, ".prepared")):
            fresh_copy(args.repo_dir, W)
            print("[export] %s" % json.dumps(export(ds, W, args.max_docs)), flush=True)
            open(os.path.join(W, ".prepared"), "w").close()
    with open(os.path.join(W, "data", NAME, "export.json")) as fh:
        exported = json.load(fh)
    if (exported["max_docs"], exported["test_subset"], exported["test"]) != (args.max_docs, ds.test_subset,
                                                                             len(ds.splits["test"])):
        raise SystemExit("work dir %s was prepared for another dataset / --max-docs / --test-idx: %s" % (W, exported))
    multilabel = "0" if ds.single_label else "1"
    del ds  # the training process reads the exported files (RCV1: ~800k documents not kept twice in memory)
    run_logged([sys.executable, "train_pre.py", "--dataset", NAME, "--rand", str(args.seed), "--bar", "0",
                "--out_dir", out_dir, "--multilabel", multilabel], W, env)
    if not os.path.exists(os.path.join(out_dir, "selection.json")):
        raise SystemExit("train_pre.py finished without selection.json")


if __name__ == "__main__":
    main()
