#!/usr/bin/env python
"""HyperGAT (Ding et al., EMNLP 2020) on one prepared dataset, official code + official.patch (called by run.py).

    <torch-env>/bin/python adapter.py --data-dir data/20ng --out-dir <run> --seed 1 --work-dir <work> \
        --repo-dir <env>/repos/hypergat [--max-docs N] [--test-idx FILE]

Pre-processing runs once per dataset in --work-dir: official generate_lda.py (--topics = number of labels, as
run.py's hyperedge layout requires; default --topn 10; LDA random_state=0 is official) and the official read_file
(cleaning, vocabulary, class weights), cached by the patched run.py. Training (official run.py defaults = README
example: batch 8, hidden 100, initial features 300, 10 epochs, lr 0.001 with StepLR(3, 0.1), dropout 0.3,
l2 1e-6, --use_LDA, no --normalization, random-init embeddings) runs per seed (--rand); the weights of the
best-validation epoch are scored on the test split once at the end. The official LDA is fitted on every document of
the corpus, test included, so on RCV1 (804k documents) HyperGAT gets the 50,000-document test subset (--test-idx)
like the transductive models, and its probabilities cover those rows only.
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

OFFICIAL_ARGS = ["--use_LDA", "--batchSize", "8", "--hiddenSize", "100", "--initialFeatureSize", "300",
                 "--epoch", "10", "--lr", "0.001", "--dropout", "0.3", "--lr_dc", "0.1", "--lr_dc_step", "3",
                 "--l2", "1e-6"]
TOPN = 10  # generate_lda.py default


def encode_doc(text):
    """One document per line. The official readers split on b'\\n' and decode latin1: texts that fit latin1 (the
    Text GCN / OHSUMED sources are decoded from latin1) get their source bytes back; other texts are written as
    utf-8, whose non-ASCII bytes clean_str() turns into spaces exactly like any non-ASCII character."""
    text = one_line(text)
    try:
        return text.encode("latin1")
    except UnicodeEncodeError:
        return text.encode("utf-8")


def export(ds, work_dir, name):
    """data/<name>_corpus.txt (raw text, one document per line) + data/<name>_labels.txt
    ('<idx>\\t<train|val|test>\\t<label name>[\\t<label name> ...]'): our train split, then validation, then test,
    each in jsonl order (the patched read_file keeps this order per split)."""
    for n in ds.label_names:  # read_file reads the labels file in the locale's text encoding and splits on tabs
        if n != n.strip() or not n.isascii() or any(c in n for c in "\t\r\n"):
            raise SystemExit("label name %r cannot be written to the tab-separated labels file" % n)
    os.makedirs(os.path.join(work_dir, "data"), exist_ok=True)
    n_docs = 0
    with open(os.path.join(work_dir, "data", name + "_corpus.txt"), "wb") as fc, \
            open(os.path.join(work_dir, "data", name + "_labels.txt"), "w") as fl:
        for split, tag in (("train", "train"), ("validation", "val"), ("test", "test")):
            for text, labels in zip(ds.texts(split), ds.labels(split)):
                if ds.single_label and len(labels) != 1:
                    raise SystemExit("single-label dataset with %d labels in a %s document" % (len(labels), split))
                fc.write(encode_doc(text) + b"\n")
                fl.write("\t".join([str(n_docs), tag] + [ds.label_names[k] for k in labels]) + "\n")
                n_docs += 1
    return n_docs


def make_writable(root):
    for d, _, files in os.walk(root):
        os.chmod(d, os.stat(d).st_mode | 0o700)
        for f in files:
            p = os.path.join(d, f)
            os.chmod(p, os.stat(p).st_mode | 0o600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    ap.add_argument("--test-idx", help="keep only these test rows (one 0-based index per line; the official LDA is "
                    "fitted on every document, so the corpus is restricted like the transductive models')")
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    with open(os.path.join(data_dir, "meta.json")) as fh:
        meta = json.load(fh)
    # The official code branches on the dataset name ('20ng': documents truncated after 2,000 kept words; 'mr':
    # GloVe + stop-word-only filtering), so the file stem is our dataset name.
    name = meta["name"]
    if name == "mr":
        raise SystemExit("dataset name 'mr' would switch on the official MR-only code paths")
    out_dir = os.path.abspath(args.out_dir)
    py = sys.executable
    # PYTHONHASHSEED: read_file numbers the vocabulary by iterating a set of strings (hash order)
    env = {"PYTHONHASHSEED": "0", "GNN_COMMON_DIR": COMMON,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    W = os.path.abspath(args.work_dir)
    common_args = ["--dataset", name, "--ccg_data_dir", data_dir, "--ccg_max_docs", str(args.max_docs)] + \
        (["--ccg_test_idx", os.path.abspath(args.test_idx)] if args.test_idx else [])
    with FileLock(W.rstrip("/") + ".lock"):
        if not os.path.exists(os.path.join(W, ".prepared")):
            ds = Dataset(data_dir, max_docs=args.max_docs, test_idx=args.test_idx)
            fresh_copy(args.repo_dir, W)
            make_writable(W)
            n = export(ds, W, name)
            print("[hypergat] exported %d documents, %d labels" % (n, ds.L), flush=True)
            topics = str(ds.L)
            del ds
            run_logged([py, "generate_lda.py", "--dataset", name, "--topics", topics, "--topn", str(TOPN)], W, env)
            run_logged([py, "run.py"] + common_args + ["--use_LDA", "--ccg_prep_only"], W, env)
            open(os.path.join(W, ".prepared"), "w").close()
    os.makedirs(out_dir, exist_ok=True)
    run_logged([py, "run.py"] + common_args + OFFICIAL_ARGS + ["--rand", str(args.seed), "--ccg_out_dir", out_dir],
               W, env)
    if not os.path.exists(os.path.join(out_dir, "selection.json")):
        raise SystemExit("run.py finished without selection.json")


if __name__ == "__main__":
    main()
