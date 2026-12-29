"""Shared helpers of the graph baselines (HGAT, HyperGAT, Text GCN, DADGNN, TextING).

Imported by the adapters and by the patched official training scripts, i.e. inside each baseline's own environment
(Python >= 3.7, numpy only; the metric code is ccg.metrics.multilabel, which needs numpy alone for macro-F1):

    sys.path.insert(0, os.environ["GNN_COMMON_DIR"]); from common import ...

Contract of one run directory (``<out>/<dataset>/<model>/s<seed>/``):
    val_probs.npy / test_probs.npy  float16, rows = validation.jsonl / test.jsonl order, columns = meta label order
                                    (softmax probabilities on single-label data, sigmoid on multi-label data)
    train_log.jsonl                 one line per evaluation (epoch, validation macro-F1, losses, ...)
    selection.json                  written last by the training script: selected epoch, criteria, timings
    results.json                    written by score.py (main environment) from the files above
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ccg.metrics.multilabel import decide, macro_f1  # noqa: E402  (numpy-only module)


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_indices(path):
    """0-based row indices, one per line (e.g. data_splits/rcv1_test50k.txt)."""
    with open(path) as fh:
        return [int(line) for line in fh if line.strip()]


class Dataset:
    """A prepared dataset (scripts/prepare_data.py output), splits untouched.

    ``test_idx`` = path of a file of sorted 0-based test row indices (one per line): keeps only those test rows
    (data_splits/rcv1_test50k.txt for the models that process the whole corpus at once). ``test_subset`` names the
    subset ("" = full test split). ``max_docs`` > 0 keeps the first N documents of every split (code-path checks)."""

    def __init__(self, data_dir, max_docs=0, test_idx=None):
        self.dir = data_dir
        with open(os.path.join(data_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        self.name = self.meta["name"]
        self.label_names = list(self.meta["label_names"])
        self.L = len(self.label_names)
        self.single_label = bool(self.meta["single_label"])
        self.test_subset = os.path.splitext(os.path.basename(test_idx))[0] if test_idx else ""
        self.splits = {}
        for s in ("train", "validation", "test"):
            rows = read_jsonl(os.path.join(data_dir, s + ".jsonl"))
            if s == "test" and test_idx:
                rows = [rows[i] for i in read_indices(test_idx)]
            if max_docs:
                rows = rows[:max_docs]
            self.splits[s] = rows

    def texts(self, split):
        return [r["text"] for r in self.splits[split]]

    def labels(self, split):
        return [list(r["labels"]) for r in self.splits[split]]

    def Y(self, split):
        Y = np.zeros((len(self.splits[split]), self.L), dtype=np.float32)
        for i, r in enumerate(self.splits[split]):
            Y[i, r["labels"]] = 1.0
        return Y


def val_macro_f1(probs, Y, single_label):
    """Validation macro-F1 (%) with the decision rule of ccg.metrics (arg-max / p >= 0.5)."""
    return 100.0 * macro_f1(decide(np.asarray(probs, dtype=np.float32), single_label), Y.astype(np.int64))


def _save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, np.asarray(arr, dtype=np.float16))
    os.replace(tmp, path)


class Selector:
    """Keeps the evaluation with the best validation macro-F1 (strict improvement: ties keep the earlier epoch) and
    the validation / test probabilities of that evaluation. The official stopping rule of each code base keeps
    running on our validation split; only the checkpoint choice is ours (``official_selection`` records theirs)."""

    def __init__(self, out_dir, Y_val, single_label, official_selection, n_test, extra=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.Y_val = Y_val
        self.single_label = single_label
        self.n_test = n_test
        self.best = -1.0
        self.best_epoch = None
        self.best_val = None
        self.best_test = None
        self.n_eval = 0
        self.t0 = time.time()
        self.info = {"criterion": "validation macro-F1 (ties keep the earlier epoch)",
                     "official_selection": official_selection}
        if extra:
            self.info.update(extra)
        self._log = open(os.path.join(out_dir, "train_log.jsonl"), "w")

    def update(self, epoch, val_probs, test_probs=None, **log):
        """``test_probs``: array or zero-argument callable (only evaluated when the epoch is the new best), or None
        when the caller keeps the best weights itself and calls ``set_test()`` once before ``finish()`` (large test
        sets). Returns True for a new best evaluation."""
        val_probs = np.asarray(val_probs, dtype=np.float32)
        if val_probs.shape != self.Y_val.shape:
            raise ValueError("val probs %s vs labels %s" % (val_probs.shape, self.Y_val.shape))
        f1 = val_macro_f1(val_probs, self.Y_val, self.single_label)
        self.n_eval += 1
        improved = f1 > self.best
        if improved:
            self.best, self.best_epoch, self.best_val, self.best_test = f1, epoch, val_probs, None
            if test_probs is not None:
                self.set_test(test_probs() if callable(test_probs) else test_probs)
        rec = {"epoch": epoch, "val_macro_f1": round(f1, 4), "best": bool(improved),
               "sec": round(time.time() - self.t0, 1)}
        rec.update({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in log.items()})
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()
        print("[select] " + json.dumps(rec), flush=True)
        return improved

    def set_test(self, test_probs):
        """Test probabilities of the current best evaluation."""
        tp = np.asarray(test_probs, dtype=np.float32)
        if tp.shape != (self.n_test, self.Y_val.shape[1]):
            raise ValueError("test probs %s, expected (%d, %d)" % (tp.shape, self.n_test, self.Y_val.shape[1]))
        self.best_test = tp

    def finish(self, **extra):
        if self.best_val is None or self.best_test is None:
            raise RuntimeError("no evaluation recorded, or set_test() missing for the best one")
        _save_npy(os.path.join(self.out_dir, "val_probs.npy"), self.best_val)
        _save_npy(os.path.join(self.out_dir, "test_probs.npy"), self.best_test)
        self.info.update(best_epoch=self.best_epoch, best_val_macro_f1=round(self.best, 4),
                         evaluations=self.n_eval, train_seconds=round(time.time() - self.t0, 1))
        self.info.update(extra)
        self._log.close()
        tmp = os.path.join(self.out_dir, "selection.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(self.info, fh, indent=2)
        os.replace(tmp, os.path.join(self.out_dir, "selection.json"))


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def scores_to_probs(logits, single_label):
    return softmax(logits) if single_label else sigmoid(logits)


class FileLock:
    """Exclusive lock (fcntl) so that concurrent seeds of one (model, dataset) build its pre-processed data once."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        import fcntl

        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "w")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def one_line(text):
    """A document on one line (corpus files hold one document per line): every whitespace run -> one space."""
    return " ".join(text.split())


def export_textgcn_corpus(ds, work_dir, name):
    """Text GCN / TextING input layout (both read it the same way):
        data/<name>.txt         '<doc id>\\t<train|val|test>\\t<comma-separated label indices>' per document
        data/corpus/<name>.txt  raw text, one document per line (utf-8; the official readers decode bytes as latin1
                                and clean_str() then drops every non-ASCII character either way)
        data/<name>_labels.txt  label names in meta order (= label column order of the patched builders)
    Documents: our train split, then our validation split, then test, each in jsonl order."""
    os.makedirs(os.path.join(work_dir, "data", "corpus"), exist_ok=True)
    meta_lines, docs = [], []
    for split, tag in (("train", "train"), ("validation", "val"), ("test", "test")):
        for text, labels in zip(ds.texts(split), ds.labels(split)):
            meta_lines.append("%d\t%s\t%s" % (len(meta_lines), tag, ",".join(str(l) for l in labels)))
            docs.append(one_line(text))
    with open(os.path.join(work_dir, "data", name + ".txt"), "w") as fh:
        fh.write("\n".join(meta_lines) + "\n")
    with open(os.path.join(work_dir, "data", "corpus", name + ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(docs) + "\n")
    with open(os.path.join(work_dir, "data", name + "_labels.txt"), "w") as fh:
        fh.write("\n".join(ds.label_names) + "\n")
    return len(docs)


def run_logged(cmd, cwd, env=None):
    """Run an official script, its output going to ours; raise on a non-zero exit code."""
    import subprocess

    print("[run] (cwd %s) %s" % (cwd, " ".join(cmd)), flush=True)
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    rc = subprocess.call(cmd, cwd=cwd, env=full_env)
    if rc != 0:
        raise SystemExit("command failed (%d): %s" % (rc, " ".join(cmd)))


def fresh_copy(repo_dir, work_dir):
    """Copy the patched official files into a clean work dir."""
    import shutil

    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    shutil.copytree(repo_dir, work_dir)
