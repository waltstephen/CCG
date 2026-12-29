#!/usr/bin/env bash
# The 60 graph-baseline runs of Table 1 (TextING, Text GCN, HyperGAT, DADGNN, HGAT x 20ng, dbpedia_lt, ohsumed_ml,
# rcv1 x seeds 1-3), one baselines/run.py job each, run one after the other from the repo root. TextING and Text GCN
# use the setting with the best seed-1 validation macro-F1 per dataset (baselines/select_setting.py over the setting
# family of run.py); the other models have one setting. Arguments are passed to every run, e.g.
#   bash baselines/runs.sh --gpu 1 --data-root data --out runs
# A run whose results.json exists is skipped. $PYTHON: interpreter of the main environment (default python).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
EXTRA=("$@")
run() { "$PY" baselines/run.py "$@" ${EXTRA[@]+"${EXTRA[@]}"}; }

# 20ng
run --model texting --dataset 20ng --seed 1 --setting steps3
run --model texting --dataset 20ng --seed 2 --setting steps3
run --model texting --dataset 20ng --seed 3 --setting steps3
run --model textgcn --dataset 20ng --seed 1 --setting window25
run --model textgcn --dataset 20ng --seed 2 --setting window25
run --model textgcn --dataset 20ng --seed 3 --setting window25
run --model hypergat --dataset 20ng --seed 1 --setting default
run --model hypergat --dataset 20ng --seed 2 --setting default
run --model hypergat --dataset 20ng --seed 3 --setting default
run --model dadgnn --dataset 20ng --seed 1 --setting default
run --model dadgnn --dataset 20ng --seed 2 --setting default
run --model dadgnn --dataset 20ng --seed 3 --setting default
run --model hgat --dataset 20ng --seed 1 --setting default
run --model hgat --dataset 20ng --seed 2 --setting default
run --model hgat --dataset 20ng --seed 3 --setting default

# dbpedia_lt
run --model texting --dataset dbpedia_lt --seed 1 --setting hidden128
run --model texting --dataset dbpedia_lt --seed 2 --setting hidden128
run --model texting --dataset dbpedia_lt --seed 3 --setting hidden128
run --model textgcn --dataset dbpedia_lt --seed 1 --setting hidden300
run --model textgcn --dataset dbpedia_lt --seed 2 --setting hidden300
run --model textgcn --dataset dbpedia_lt --seed 3 --setting hidden300
run --model hypergat --dataset dbpedia_lt --seed 1 --setting default
run --model hypergat --dataset dbpedia_lt --seed 2 --setting default
run --model hypergat --dataset dbpedia_lt --seed 3 --setting default
run --model dadgnn --dataset dbpedia_lt --seed 1 --setting default
run --model dadgnn --dataset dbpedia_lt --seed 2 --setting default
run --model dadgnn --dataset dbpedia_lt --seed 3 --setting default
run --model hgat --dataset dbpedia_lt --seed 1 --setting default
run --model hgat --dataset dbpedia_lt --seed 2 --setting default
run --model hgat --dataset dbpedia_lt --seed 3 --setting default

# ohsumed_ml
run --model texting --dataset ohsumed_ml --seed 1 --setting hidden128
run --model texting --dataset ohsumed_ml --seed 2 --setting hidden128
run --model texting --dataset ohsumed_ml --seed 3 --setting hidden128
run --model textgcn --dataset ohsumed_ml --seed 1 --setting hidden300
run --model textgcn --dataset ohsumed_ml --seed 2 --setting hidden300
run --model textgcn --dataset ohsumed_ml --seed 3 --setting hidden300
run --model hypergat --dataset ohsumed_ml --seed 1 --setting default
run --model hypergat --dataset ohsumed_ml --seed 2 --setting default
run --model hypergat --dataset ohsumed_ml --seed 3 --setting default
run --model dadgnn --dataset ohsumed_ml --seed 1 --setting default
run --model dadgnn --dataset ohsumed_ml --seed 2 --setting default
run --model dadgnn --dataset ohsumed_ml --seed 3 --setting default
run --model hgat --dataset ohsumed_ml --seed 1 --setting default
run --model hgat --dataset ohsumed_ml --seed 2 --setting default
run --model hgat --dataset ohsumed_ml --seed 3 --setting default

# rcv1
run --model texting --dataset rcv1 --seed 1 --setting hidden128
run --model texting --dataset rcv1 --seed 2 --setting hidden128
run --model texting --dataset rcv1 --seed 3 --setting hidden128
run --model textgcn --dataset rcv1 --seed 1 --setting hidden300
run --model textgcn --dataset rcv1 --seed 2 --setting hidden300
run --model textgcn --dataset rcv1 --seed 3 --setting hidden300
run --model hypergat --dataset rcv1 --seed 1 --setting default
run --model hypergat --dataset rcv1 --seed 2 --setting default
run --model hypergat --dataset rcv1 --seed 3 --setting default
run --model dadgnn --dataset rcv1 --seed 1 --setting default
run --model dadgnn --dataset rcv1 --seed 2 --setting default
run --model dadgnn --dataset rcv1 --seed 3 --setting default
run --model hgat --dataset rcv1 --seed 1 --setting default
run --model hgat --dataset rcv1 --seed 2 --setting default
run --model hgat --dataset rcv1 --seed 3 --setting default
