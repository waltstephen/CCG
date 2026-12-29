#!/usr/bin/env python
"""One graph-baseline run: environment check, adapter pre-processing, official training (+ official.patch), scoring.

    python baselines/run.py --model {hgat,hypergat,textgcn,dadgnn,texting} \
        --dataset {20ng,dbpedia_lt,ohsumed_ml,rcv1} --seed K [--setting NAME] [--data-root data] [--out runs] \
        [--work-root work/baselines] [--env-root work/baselines_env] [--gpu 0] [--max-docs N]

Writes ``<out>/<dataset>/<model>/s<K>/``: results.json, val_probs.npy, test_probs.npy, train_log.jsonl,
selection.json. A run whose results.json exists is skipped (delete the run directory to train it again).

Run with the main environment (ccg.metrics, sklearn): it calls ``setup_envs.sh <model>`` (idempotent: builds the
model's environment, assets and patched official code on first use, checks them afterwards), then the model's
adapter with that environment's interpreter, then score.py. Pre-processed data is cached per (model, dataset,
pre-processing setting, test subset, patch) under ``--work-root`` and shared by the seeds and training settings.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

MODELS = ("texting", "textgcn", "hypergat", "dadgnn", "hgat")
DATASETS = ("20ng", "dbpedia_lt", "ohsumed_ml", "rcv1")
NAMES = {"texting": "TextING", "textgcn": "Text GCN", "hypergat": "HyperGAT", "dadgnn": "DADGNN",
         "hgat": "HGAT (no entity nodes)"}
# Training settings per model: name -> (adapter arguments, pre-processing key). TextING and Text GCN have a
# validation-only family (one change at a time from the official default, values from the models' papers and repos);
# the first entry is the official default and wins ties (select_setting.py).
SETTINGS = {
    "texting": {
        "default": ([], ""),  # repo defaults with learning rate 0.01 (Zhang et al., 2020, §3)
        "lr0.005": (["--lr", "0.005"], ""),  # repo default learning rate
        "hidden128": (["--hidden", "128"], ""),  # repo: hidden 32-128, larger is better
        "steps3": (["--steps", "3"], ""),  # graph steps (TextING sensitivity study)
    },
    "textgcn": {
        "default": ([], ""),  # window 20, hidden 200; Text GCN sensitivity study: window 5-30, hidden 50-500
        "hidden300": (["--hidden", "300"], ""),
        "window15": (["--window", "15"], "window15"),  # the PMI window is part of the graph construction
        "window25": (["--window", "25"], "window25"),
    },
    "hypergat": {"default": ([], "")},
    "dadgnn": {"default": ([], "")},
    "hgat": {"default": ([], "")},  # text + topic nodes, no entity nodes
}
TF1 = {"texting", "textgcn"}
# RCV1 (781,265 test documents): "test" of every model = the 50,000-document test subset shared with RoBERTa / CCG
# (numpy default_rng(0).choice(781265, 50000, replace=False), sorted). Models whose official pipeline processes the
# whole corpus at once only get those test documents: the transductive ones (one graph over all documents) and
# HyperGAT (its official LDA topic hyperedges are fitted on every document). The inductive models predict the full
# test split, scored on the subset ("test") and in full ("test_full").
TEST_SUBSETS = {"rcv1": "data_splits/rcv1_test50k.txt"}
CORPUS_LEVEL = {"textgcn", "hgat", "hypergat"}


def log(msg: str) -> None:
    print(f"[baselines] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--setting", default="default", help="training setting (SETTINGS); default: official")
    ap.add_argument("--data-root", default="data", help="prepared datasets (scripts/prepare_data.py)")
    ap.add_argument("--out", default="runs", help="run directories: <out>/<dataset>/<model>/s<seed>")
    ap.add_argument("--work-root", default="work/baselines", help="pre-processed data (exported corpora, graphs)")
    ap.add_argument("--env-root", default="work/baselines_env",
                    help="environments, assets and patched official code (setup_envs.sh)")
    ap.add_argument("--gpu", default="0", help="CUDA device index; -1 = CPU")
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per split (code-path checks only)")
    args = ap.parse_args()
    if args.setting not in SETTINGS[args.model]:
        ap.error(f"--setting for {args.model}: one of {', '.join(SETTINGS[args.model])}")

    data_dir = Path(args.data_root).resolve() / args.dataset
    run_dir = Path(args.out).resolve() / args.dataset / args.model / f"s{args.seed}"
    env_root = Path(args.env_root).resolve()
    if (run_dir / "results.json").exists():
        log(f"{run_dir}/results.json exists: skipped")
        return 0
    if not (data_dir / "test.jsonl").exists():
        raise SystemExit(f"{data_dir}: no prepared dataset (scripts/prepare_data.py)")
    test_idx = TEST_SUBSETS.get(args.dataset)
    if test_idx and not (REPO / test_idx).exists():
        raise SystemExit(f"{REPO / test_idx} missing")
    subset = test_idx if args.model in CORPUS_LEVEL else None

    # environment check: (re)builds only what is missing or outdated
    rc = subprocess.call(["bash", str(HERE / "setup_envs.sh"), args.model],
                         env=dict(os.environ, GNN_ENV_ROOT=str(env_root)))
    if rc != 0:
        raise SystemExit(f"setup_envs.sh {args.model} failed ({rc})")
    if args.model in TF1:
        python = (env_root / "tf1.python").read_text().strip()
    else:
        python = str(env_root / "torch" / "bin" / "python")

    extra, prep = SETTINGS[args.model][args.setting]
    patch_sha = hashlib.sha1((HERE / args.model / "official.patch").read_bytes()).hexdigest()[:12]
    parts = [args.dataset, prep, Path(subset).stem if subset else "", f"max{args.max_docs}" if args.max_docs else ""]
    work_name = "-".join([p for p in parts if p] + [patch_sha])
    work_dir = Path(args.work_root).resolve() / args.model / work_name

    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("selection.json", "val_probs.npy", "test_probs.npy", "train_log.jsonl"):
        (run_dir / stale).unlink(missing_ok=True)
    cmd = [python, str(HERE / args.model / "adapter.py"), "--data-dir", str(data_dir), "--out-dir", str(run_dir),
           "--seed", str(args.seed), "--work-dir", str(work_dir), "--repo-dir", str(env_root / "repos" / args.model)]
    cmd += extra
    if subset:
        cmd += ["--test-idx", str(REPO / subset)]
    if args.max_docs:
        cmd += ["--max-docs", str(args.max_docs)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if args.gpu == "-1" else args.gpu, GNN_COMMON_DIR=str(HERE),
               GNN_ASSETS=str(env_root / "assets"), NLTK_DATA=str(env_root / "nltk_data"), PYTHONUNBUFFERED="1",
               TF_CPP_MIN_LOG_LEVEL="1")
    log(f"{args.model} ({args.setting}) on {args.dataset}, seed {args.seed}: {' '.join(cmd)}")
    rc = subprocess.call(cmd, env=env, cwd=str(REPO))
    if rc != 0 or not (run_dir / "selection.json").exists():
        raise SystemExit(f"adapter failed ({rc}); run directory {run_dir}")

    from score import score_run

    res = score_run(run_dir, data_dir, method=args.model, setting=args.setting, model_name=NAMES[args.model],
                    seed=args.seed, test_idx=test_idx, probs_on_subset=bool(subset), max_docs=args.max_docs)
    log(f"done: {run_dir}/results.json (validation macro-F1 {res['val']['macro_f1']:.2f}, "
        f"best epoch {res['best_epoch']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
