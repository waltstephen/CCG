# CCG · Causal Cooperative Game for Rare-Label Multi-Label Classification

> Code for ***Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification***,
> Findings of ACL 2026.

[![Findings of ACL 2026](https://img.shields.io/badge/Findings%20of%20ACL-2026-ED1C24?style=plastic)](https://arxiv.org/abs/2512.00812)
[![License](https://img.shields.io/badge/license-MIT-blue?style=plastic)](LICENSE)
[![Run artifacts](https://img.shields.io/badge/run%20artifacts-Hugging%20Face-FF9D00?style=plastic&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/YijiaFan/CCG-artifacts)
[![arXiv](https://img.shields.io/badge/arXiv-2512.00812-B31B1B?style=plastic&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.00812)

**Rare labels in multi-label text classification.** CCG trains label players that share one encoder and one learned
causal graph over the labels, and gives the best Rare-F1 in 7 of 8 columns over 20NG, DBpedia-LT, Ohsumed-ML and
RCV1-v2 (RCV1-v2 @50: **50.67** vs 45.44 for RoBERTa).

## Approach

CCG (Causal Cooperative Game) treats multi-label classification as a cooperative game between N label players on top
of a shared text encoder (roberta-base, mean pooling over the first 256 tokens):

- **Causal graph module (CGM).** A learnable matrix W<sup>(1)</sup> holds one weight per label pair, initialised at
  w̃ = γ f<sub>co</sub> + (1 − γ) f<sub>sem</sub> (label co-occurrence P(ℓ<sub>i</sub> | ℓ<sub>j</sub>) and the
  cosine similarity of all-MiniLM-L6-v2 embeddings of the label descriptions, γ = 0.5). Each label is predicted by a
  neural structural equation over its active causal parents (top-K = 3 outgoing weights per label, plus every weight
  above the 95th percentile after 5 warm-up epochs). W<sup>(1)</sup> is trained through the structural equations, by
  L<sub>causal</sub> (distance to w̃, rare edges weighted η = 1.5, self-loop penalty λ = 0.1) and by a label-level
  structural fit on the observed label vectors.
- **Multi-player decomposition (MPD).** N = 5 players share the encoder; spectral clustering of the initial graph
  gives every player a densely connected set of labels. Players also predict the labels they do not own, which
  defines the joint prediction π<sub>−k</sub> of the other players.
- **Counterfactual curiosity reward (CCR).** Player k maximises C<sub>k</sub> = A<sub>k</sub> + β D(π<sub>k</sub>,
  π<sub>−k</sub>) + γ<sub>R</sub> C<sup>cf</sup><sub>k</sub>: rare-weighted accuracy on its labels, divergence from
  the other players, and consistency under counterfactual inputs that mask or replace 10–15 % of the low-saliency
  tokens (β 1 → 0.2, γ<sub>R</sub> 0.2 → 1 over training).
- **Causal invariance learning (CIL).** M = 3 augmented views per training document (two WordNet synonym
  replacements and one en→de→en back-translation; on RCV1-v2's stemmed tokens, two stem-space synonym replacements and
  one random deletion / swap) form environments; an invariance term on batch-standardised player features and a
  cross-environment classification loss make the players stable across them.
- **Rare-label enhancement (RLE).** Class weights α(ℓ) ∝ freq(ℓ)<sup>−0.25</sup> in every classification loss, the
  rare-edge factor η and the 1 / (1 + frequency) weight of the accuracy reward.

The checkpoint is selected on validation macro-F1 (patience 5, at most 30 epochs). Decision rule: σ ≥ 0.5 per label on
multi-label data, arg-max on single-label data (20NG, softmax cross-entropy).

## Release

- **[2026/12]** 🔥 Code, the configuration, training log and results of every run, and the scripts that rebuild every
  table and figure are released.
- **[2025/11]** 📄 The paper is on [arXiv](https://arxiv.org/abs/2512.00812), accepted at **Findings of ACL 2026**.

## Results

All numbers are percentages on the test split, scored once with the checkpoint selected on validation macro-F1.
**Rare-F1@p** is the macro-F1 over the ⌊p · L⌋ least frequent training labels (ties by label index; labels with no
true and no predicted positive are skipped).

Every run behind the tables and figures ships its logs in [`runs/`](runs): `config.json`, `train_log.jsonl` (per-epoch
losses and validation metrics), `results.json` (validation and test metrics of the selected checkpoint) and, for CCG,
`graph.npz` (learned causal graph); the graph baselines ship their `results.json`. `paper/make_tables.py` and
`paper/make_figures.py` rebuild every table and figure below from these files (`paper_outputs/`), and training any of
the models takes one command (`python scripts/train.py --config configs/runs/<run>.json`).

| Dataset | Labels | Train / validation / test | Source |
|---|:-:|:-:|---|
| 20NG | 20, single-label | 10,191 / 1,123 / 7,532 | Text-GCN release of 20news-bydate |
| DBpedia-LT | 298 (9 + 70 + 219 hierarchy levels) | 23,575 / 5,000 / 60,794 | DBpedia classes, long-tailed training subset (level-3 classes keep 500 … 5 documents) |
| Ohsumed-ML | 23 MeSH disease categories | 5,639 / 647 / 7,643 | Ohsumed, first 20,000 abstracts of 1991 |
| RCV1-v2 | 101 topics | 20,904 / 2,245 / 781,265 | LYRL2004 split; Table 1 scores a fixed 50,000-document test subset ([`data_splits/rcv1_test50k.txt`](data_splits/rcv1_test50k.txt)) |

**Table 1: Rare-F1@p** (mean ± std over seeds 1–3; best mean per column in bold). RoBERTa fine-tunes the same encoder
with the same inputs, optimiser, epochs and checkpoint selection; the graph baselines run their official code with a
sigmoid output on multi-label data and validation macro-F1 epoch selection ([`baselines/`](baselines)).

| Method | 20NG @30 | 20NG @50 | DBpedia-LT @30 | DBpedia-LT @40 | Ohsumed-ML @40 | Ohsumed-ML @50 | RCV1-v2 @40 | RCV1-v2 @50 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| RoBERTa | 77.11 ± 0.73 | 78.57 ± 0.87 | 92.01 ± 0.54 | 91.74 ± 0.49 | 55.58 ± 1.40 | 58.28 ± 1.14 | 42.47 ± 1.52 | 45.44 ± 1.17 |
| HGAT | 79.61 ± 0.38 | 78.27 ± 0.36 | 22.22 ± 19.28 | 25.70 ± 22.26 | 26.36 ± 17.18 | 30.07 ± 16.96 | 18.11 ± 13.75 | 20.98 ± 15.34 |
| HyperGAT | 77.85 ± 0.21 | 77.34 ± 0.81 | 44.70 ± 0.79 | 52.06 ± 0.72 | 47.34 ± 1.27 | 49.69 ± 1.35 | 27.25 ± 0.69 | 31.52 ± 0.52 |
| TextGCN | **82.66 ± 0.03** | 80.63 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 41.73 ± 1.60 | 44.26 ± 1.40 | 2.30 ± 0.06 | 4.01 ± 0.10 |
| DADGNN | 74.00 ± 1.18 | 74.81 ± 1.18 | 47.13 ± 3.13 | 52.11 ± 2.71 | 39.57 ± 1.01 | 41.65 ± 0.36 | 18.33 ± 1.08 | 21.77 ± 1.21 |
| TextING | 75.60 ± 0.15 | 77.00 ± 0.23 | 10.33 ± 1.48 | 18.19 ± 1.35 | 46.14 ± 0.28 | 49.77 ± 0.25 | 10.26 ± 1.60 | 12.88 ± 1.56 |
| **CCG** | 78.75 ± 0.25 | **80.74 ± 0.30** | **92.90 ± 0.48** | **92.59 ± 0.45** | **60.92 ± 0.53** | **62.89 ± 0.34** | **47.94 ± 1.30** | **50.67 ± 1.12** |

**Table 2: ablation** (DBpedia-LT, seed 1; Rare-F1@20 = the 59 rarest of 298 labels):

| Variant | What is removed | mAP | Rare-F1@20 |
|---|---|:-:|:-:|
| **CCG** (full) | – | 95.49 | **92.70** |
| w/o CGM | structural-equation term, L<sub>causal</sub>, structural fit; random balanced player partition | 95.03 | 92.10 |
| w/o CCR | reward and counterfactual inputs | 95.49 | 91.60 |
| w/o CIL | augmented views (invariance and cross-environment terms) | 95.09 | 88.91 |
| w/o MPD | N = 1 | 95.64 | 89.52 |
| w/o RLE | α ≡ 1, η = 1, reward weight 1 | **95.93** | 91.50 |

**Table 4: sensitivity** (DBpedia-LT, seed 1; one setting changed at a time; bold value = default, bold score = best
Rare-F1@20 of the setting):

| Setting | Value | mAP | Rare-F1@20 |
|---|:-:|:-:|:-:|
| γ (prior mix of co-occurrence and label semantics in w̃) | 0.2 | 95.77 | 91.86 |
| | **0.5** | 95.49 | **92.70** |
| | 0.8 | 95.89 | 90.71 |
| η (rare-edge factor in L<sub>causal</sub>) | 1.0 | 95.77 | 92.28 |
| | **1.5** | 95.49 | 92.70 |
| | 2.0 | 95.58 | **92.80** |
| | 2.5 | 95.24 | 92.41 |
| γ<sub>R</sub> (final counterfactual-reward weight) | 0.5 | 95.88 | 91.59 |
| | **1.0** | 95.49 | **92.70** |
| | 1.5 | 95.89 | 92.13 |
| M (CIL views per document) | 1 | 95.34 | 91.71 |
| | **3** | 95.49 | **92.70** |
| | 5 | 95.65 | 92.29 |

**Figure 2: number of players N** (20NG, seed 1; every other setting as in Table 1):

<div align="center"><img src="paper_outputs/fig2.png" width="60%" alt="Micro-F1 and macro-F1 on 20NG for N = 1 to 10 players"></div>

| N | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| mAP | **88.43** | 88.17 | 88.37 | 87.87 | 86.76 | 87.87 | 88.30 | 88.10 |
| Micro-F1 | 86.43 | 86.52 | 86.98 | 86.64 | **87.33** | 87.24 | 86.98 | 86.58 |
| Macro-F1 | 85.77 | 85.88 | 86.30 | 85.99 | **86.66** | 86.53 | 86.20 | 85.86 |

**Figure 1: learned causal subgraph** (Ohsumed-ML, CCG seed 1): the 12 strongest learned edges among the ten labels
closest to *cardiovascular diseases*; arrows point from cause to effect, width and label give the learned weight.

<div align="center"><img src="paper_outputs/fig1.png" width="75%" alt="Learned causal subgraph of CCG on Ohsumed-ML around cardiovascular diseases"></div>

**Inference cost** (Table 1 configuration, N = 5, L = 101; one A100-SXM4-80GB, FP16, batches of 32 documents × 256
tokens): 127.4 M parameters, 0.44 GB peak allocated GPU memory, 14.60 ms median latency per batch (encoder alone
14.37 ms), 2,192 documents / s (`paper_outputs/inference_cost.md`, `scripts/bench_inference.py`).

## Installation

```bash
git clone https://github.com/waltstephen/CCG.git && cd CCG
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10
pip install -r requirements.txt && pip install -e .     # torch, transformers, safetensors, nltk, scikit-learn, ...
```

## Quick Start

**1. Rebuild the tables and figures** from the logs in `runs/` (no data, no GPU):

```bash
python paper/make_tables.py      # Tables 1, 2, 4, Figure 2 numbers, inference cost -> paper_outputs/*.{md,tex,json}
python paper/make_figures.py     # Figures 1 and 2 -> paper_outputs/fig{1,2}.{png,pdf}
```

**2. Prepare the data.** The builders download every corpus from its public source and write
`data/<dataset>/{meta.json, train.jsonl, validation.jsonl, test.jsonl, train_views.jsonl, label_semantic.npy}`
(RCV1-v2 also `test_50k.jsonl`). Raw texts are not redistributed with this repository.

```bash
python scripts/prepare_data.py --datasets 20ng dbpedia_lt ohsumed_ml rcv1
python scripts/prepare_data.py --datasets dbpedia_lt --n-views 5      # data/dbpedia_lt_m5 (Table 4, M = 5)
```

Every training document gets its M = 3 CIL views (two WordNet synonym replacements and one en→de→en
back-translation with the Helsinki-NLP opus-mt models, on a GPU when one is visible; RCV1-v2's stemmed tokens get two
synonym replacements in stem space and one random deletion / swap view). `nltk`'s `wordnet`, `omw-1.4` and
`stopwords` are downloaded on first use. `--no-views` skips the views (enough for evaluation).

**3. Train.** One command per model; every run of the tables and figures has its launch configuration in
`configs/runs/` (same path as its log directory):

```bash
python scripts/train.py --config configs/runs/ohsumed_ml/ccg/s1.json          # -> runs/ohsumed_ml/ccg/s1/
python scripts/train.py --config configs/runs/20ng/roberta/s2.json
python scripts/train.py --config configs/runs/dbpedia_lt/ablation/wo_cil/s1.json
python scripts/train.py --config configs/ccg.json --set data.dataset_dir=data/my_dataset train.seed=1 \
    train.output_dir=runs/my_dataset/ccg/s1                                    # any prepared dataset
```

A run writes `config.json`, `train_log.jsonl` (per-epoch losses and validation metrics), `results.json` (validation
and test metrics of the selected checkpoint), `{val,test}_probs.npy`, `graph.npz` (CCG: learned W<sup>(1)</sup>,
active edges, w̃, player partition) and `model.safetensors` (weights of the selected checkpoint). It checkpoints every
10 minutes to `<output_dir>/ckpt` and resumes from there when started again. The graph baselines:
[`baselines/README.md`](baselines/README.md).

**4. Evaluate.** `scripts/evaluate.py` rebuilds a trained model from its run directory and the prepared dataset and
prints the metrics of every split (`map`, `micro_f1`, `macro_f1`, `rare_f1@{20,30,40,50}`) next to the ones in its
`results.json`; `scripts/score_predictions.py` scores saved predictions, e.g. the `*_probs.npy` files of the
[artifacts dataset](https://huggingface.co/datasets/YijiaFan/CCG-artifacts):

```bash
python scripts/evaluate.py --run runs/ohsumed_ml/ccg/s1 --data-dir data/ohsumed_ml                # a run trained in step 3
huggingface-cli download YijiaFan/CCG-artifacts --repo-type dataset --local-dir .    # predictions of every run
python scripts/score_predictions.py --run runs/rcv1/ccg/s1 --split test_50k --data-dir data/rcv1
```

## Repository layout

| Path | What it is |
|---|---|
| `src/ccg/` | the `ccg` package: configuration (`config.py`), dataset builders, CIL views and loaders (`data/`), encoder, players and neural SEM (`modeling/`), causal-graph, reward and invariance losses (`losses/`), Rare-F1 and the other metrics (`metrics/`), the trainer (`training/`) |
| `scripts/` | entry points: `prepare_data.py`, `train.py`, `evaluate.py`, `score_predictions.py`, `bench_inference.py` |
| `configs/` | base configurations (`ccg.json` multi-label, `ccg_20ng.json` single-label, `roberta*.json`) and `runs/`: the launch configuration of every released run |
| `data_splits/` | `rcv1_test50k.txt`: the 50,000 RCV1-v2 test indices of Table 1 |
| `baselines/` | HGAT, HyperGAT, TextGCN, DADGNN, TextING: environments, official code at pinned commits with our patches, one runner |
| `runs/` | logs of every released run: `<dataset>/{ccg,roberta,hgat,hypergat,textgcn,dadgnn,texting}/s{1,2,3}` (Table 1), `20ng/players/n<N>/s1` (Figure 2), `dbpedia_lt/ablation/<variant>/s1` (Table 2), `dbpedia_lt/sensitivity/<setting>/s1` (Table 4); `<dataset>/labels.json` (label names and training counts) |
| `results/` | `inference_cost.json` (inference benchmark) |
| `paper/` | table and figure scripts |
| `paper_outputs/` | the generated tables and figures |
| `tests/` | CPU tests (tiny RoBERTa, synthetic datasets; no downloads) |

## Working with coding agents

> Read this before letting an AI coding assistant change code or results here.

- **Entry points.** Data: `scripts/prepare_data.py`. Train: `python scripts/train.py --config configs/runs/<run>.json`.
  Evaluate a trained run: `scripts/evaluate.py --run <dir> --data-dir data/<dataset>`. Tables and figures:
  `paper/make_tables.py`, `paper/make_figures.py`. Baselines: `baselines/run.py`.
- **Invariants you must keep.**
  1. `config.json` + `model.safetensors` of a training run + the prepared dataset rebuild that model exactly;
     renaming config fields breaks the released configs (`configs/runs/`, `runs/*/config.json`).
  2. Rows of `*_probs.npy` follow the prepared split files; columns follow the label order of `meta.json`. Do not
     reorder labels or documents in the builders.
  3. Rare-F1@p ranks labels by training frequency with ties broken by label index (`ccg.metrics`); RCV1-v2 Table 1
     cells use the `test_50k` split / results key.
  4. Paths are repo-relative (`data/`, `runs/`, `work/`); never hard-code machine paths.
- **Checks before you finish.** `python -m pytest -q tests` (CPU, a few minutes).

## License

The code is released under the [MIT License](LICENSE). Models are fine-tuned from roberta-base (MIT). The
datasets are downloaded from their sources and follow their own terms (20 Newsgroups, DBpedia, Ohsumed, RCV1-v2 /
LYRL2004).

## Citation

```bibtex
@inproceedings{fan2026ccg,
  title     = {Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label
               Classification},
  author    = {Fan, Yijia and Zhang, Jusheng and Cai, Kaitong and Yang, Jing and Wang, Keze},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year      = {2026},
  eprint    = {2512.00812},
  archivePrefix = {arXiv}
}
```

Bug reports and questions go to the GitHub issue tracker.
