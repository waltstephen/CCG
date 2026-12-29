# Graph baselines (Table 1)

TextING, Text GCN, HyperGAT, DADGNN and HGAT on the four Table 1 datasets (`20ng`, `dbpedia_lt`, `ohsumed_ml`,
`rcv1`), seeds 1-3. Every model runs its authors' code at a pinned commit (`official.json`) with a small patch
(`<model>/official.patch`) that connects it to our data splits, our checkpoint selection and our metrics; an adapter
(`<model>/adapter.py`) exports our prepared dataset into the model's input format and calls its scripts.

| file | role |
|---|---|
| `run.py` | one run: environment check, pre-processing, training, scoring |
| `runs.sh` | the 60 runs of Table 1 (exact commands) |
| `select_setting.py` | setting of TextING / Text GCN per dataset (best seed-1 validation macro-F1) |
| `setup_envs.sh` | environments, GloVe, NLTK data, official code at the pinned commit + `official.patch` |
| `official.json` | paper, repository, commit and fetched files of each model |
| `common.py` | helpers shared by the adapters and the patched scripts (dataset reader, checkpoint selector) |
| `score.py` | `results.json` from the selected probabilities (`ccg.metrics`, as for CCG and RoBERTa) |

## Protocol (all models)

- **Data**: the prepared splits of `scripts/prepare_data.py`, untouched. Each official code base receives our
  validation split as its validation set (all of them otherwise split their own 10 % off the training set) and
  keeps the document order, so that every probability row maps back to `validation.jsonl` / `test.jsonl`.
- **Selection**: every evaluation (epoch; DADGNN: every 100 training iterations) is scored by validation macro-F1
  with the decision rule of our metrics (arg-max on single-label `20ng`, p >= 0.5 on the multi-label datasets);
  the best one (strict improvement, ties keep the earlier epoch) provides `val_probs.npy` / `test_probs.npy`. The
  official stopping rule (number of epochs, patience) keeps running on our validation split;
  `selection.official_selection` in `results.json` records the official checkpoint rule. Test metrics are computed
  once, from the selected probabilities, and never used for any choice.
- **Multi-label output**: sigmoid outputs with binary cross-entropy (mean over labels and documents) on the
  multi-label datasets, with every other official hyper-parameter unchanged; single-label `20ng` keeps the official
  softmax cross-entropy. HGAT keeps its official multi-label margin loss (see below).
- **Metrics**: `ccg.metrics.evaluate_predictions` (mAP, micro-/macro-F1, Rare-F1@20/30/40/50), as for CCG.
- **RCV1 test subset**: "test" of every model is the subset of 50,000 of the 781,265 RCV1 test documents shared
  with RoBERTa and CCG (`data_splits/rcv1_test50k.txt`, one 0-based test index per line; numpy
  `default_rng(0).choice(781265, 50000, replace=False)`, sorted). Text GCN and HGAT (one transductive graph over all
  documents) and HyperGAT (its official LDA hyperedges are fitted on every document) process the corpus with only
  those test documents. TextING and DADGNN are inductive: they predict the full test split, which is scored on the
  subset (`test`) and in full (`test_full`).

## Models

### TextING
Zhang et al., *Every Document Owns Its Structure: Inductive Text Classification via Graph Neural Networks*, ACL 2020.
https://github.com/CRIPAC-DIG/TextING @ `afbeca7b6e35606c0973c5619e7a21680213ef73`.

Official `train.py` defaults (200 epochs, batch 4096, hidden 96, 2 graph steps, dropout 0.5, no weight decay, no
early stopping, window 3, GloVe 6B-300d) with learning rate 0.01 (Zhang et al., 2020, §3; repo default 0.005).
Settings: `default`, `lr0.005`, `hidden128`, `steps3`. The patch:
- protocol: our validation split instead of a random 10 % of the shuffled training list, no shuffling of the
  document order, selection on validation macro-F1 (official: best validation accuracy, ties to the later epoch),
  seed from `--seed` (the official seeding is commented out), OOV vectors drawn once per dataset with seed 0;
- multi-label: multi-hot labels in our label order (official: `set()` order), sigmoid + BCE;
- memory: documents stay unpadded (sparse adjacency + row ids into one embedding table holding exactly the GloVe /
  OOV vectors the official code copies per node) and are padded per micro-batch; one official mini-batch of 4096
  documents is fed as micro-batches whose gradients are accumulated (weights n_micro / n_batch) before the single
  Adam step, the same update as the official step (the official code pads every split to its largest graph, which
  does not fit in memory on 20NG); evaluation in micro-batches; a document emptied by pre-processing gets one inert
  zero node;
- I/O: no dataset whitelist; test logits only for the selected epoch; GPU memory growth under a per-process cap.

### Text GCN
Yao et al., *Graph Convolutional Networks for Text Classification*, AAAI 2019.
https://github.com/yao8839836/text_gcn @ `962223652e9bb164ac2d83cd09fc7b8845ce860b`.

Official hyper-parameters (lr 0.02, <= 200 epochs, hidden 200, dropout 0.5, no weight decay, early stopping 10,
PMI window 20, featureless one-hot inputs, PMI + TF-IDF edges, words with frequency < 5 and stop words removed).
Settings: `default`, `hidden300`, `window15`, `window25` (Text GCN's sensitivity study covers windows 5-30 and
hidden sizes 50-500). The patch:
- protocol: our validation documents as the validation nodes (official: the last 10 % of the shuffled training
  list), no shuffling; the official early-stopping rule (validation loss above the mean of the previous 10 epochs)
  runs on our validation split on `20ng`; selection on validation macro-F1 over the trained epochs (official: the
  last epoch); seed from `--seed` (official: `random.randint`);
- multi-label: multi-hot labels in our label order, masked sigmoid + BCE. On multi-label data the early-stopping
  rule is off (all 200 epochs): with sigmoid + BCE the validation loss first reaches the all-negative solution
  (macro-F1 0) and plateaus there, which fires the rule before any label is predicted;
- I/O: optional PMI window argument of `build_graph.py`, no dataset whitelist, a name -> index dict instead of the
  quadratic `list.index`, no official test report / embedding dumps (test metrics come from `score.py`); the device
  follows `CUDA_VISIBLE_DEVICES` (the official script hides every GPU).

### HyperGAT
Ding et al., *Be More with Less: Hypergraph Attention Networks for Inductive Text Classification*, EMNLP 2020.
https://github.com/kaize0409/HyperGAT_TextClassification @ `9af29b6837b95344bbc5a567e0673b41c616c88f`.

Repo defaults (README example): batch 8, hidden 100, feature size 300, 10 epochs, lr 1e-3 with StepLR(3, 0.1),
dropout 0.3, l2 1e-6, `--use_LDA` with the official `generate_lda.py --topics <number of labels> --topn 10`. The
patch:
- protocol: our train / validation split (official: a random 10 % of train as validation); selection on validation
  macro-F1 per epoch, the test split scored once with the selected weights (official: no selection, validation and
  test accuracy printed after each of the 10 epochs); label columns in our label order; the output of the official
  `read_file` cached once per dataset (`PYTHONHASHSEED=0` fixes its vocabulary order);
- multi-label: sigmoid + BCE, each document weighted by the mean official "balanced" class weight of its labels
  (the official loss is the class-weighted cross-entropy; both coincide on single-label documents);
- compatibility: scikit-learn / SciPy / NumPy API updates, a document left without words yields a zero mean instead
  of NaN, evaluation under `no_grad`.

### DADGNN
Liu et al., *Deep Attention Diffusion Graph Neural Networks for Text Classification*, EMNLP 2021.
https://github.com/KEAML-JLU/DADGNN @ `b0360ffa4db65953c7ca276338b3aefc7713e7cd`.

Official `train_pre.py` defaults (ngram 4, hidden 64, 5 layers, 2 heads, k 5, alpha 0.5, dropout 0.5, weight decay
1e-6, Adam 1e-3, batch 64, <= 100 epochs, evaluation every 100 iterations, early stop after 10 epochs without
improvement), GloVe 6B-300d. The adapter writes the official text format (`clean_str` tokens, our validation split
as `dev`, training order fixed by seed 0, vocabulary = union of the three splits as in the released data files).
The patch:
- protocol: the official checkpoint choice and early stopping use the test accuracy; both use our validation
  macro-F1 instead; evaluation covers every document (the official `dev()` / `test()` drop the last partial batch);
  the test split is scored once with the selected weights;
- multi-label: multi-hot labels, sigmoid + BCE;
- memory: attention logits computed per node instead of materialising the E x 2C concatenation (same math and
  parameters);
- I/O / compatibility: data and GloVe paths relative to the work dir / `$GNN_ASSETS` instead of hard-coded absolute
  paths, CPU fallback instead of `.cuda()`, no dataset whitelist.

### HGAT
Yang et al., *HGAT: Heterogeneous Graph Attention Networks for Semi-supervised Short Text Classification*, ACM TOIS
2021 (Hu et al., EMNLP 2019). https://github.com/BUPT-GAMMA/HGAT @ `292ce1a8ec85e8c71258368767f98d98c4f94849`.

Runs **without entity nodes** (text and LDA topic nodes, the "w/o entity" variant of the HGAT papers). Repo
hyper-parameters: 300 epochs, hidden
512, 20 LDA topics; `20ng` uses the single-label path (lr 0.005, dropout 0.8, weight decay 5e-6, NLL), the
multi-label datasets the official `multi` path (lr 0.05, dropout 0.5, no weight decay, margin loss 0.9 / 0.1,
lambda 0.25) with sigmoid outputs (the official path thresholds `log_softmax` outputs at 0.5, which they never
reach). The patch:
- protocol: our train / validation / test lists instead of the official resampling; 0/1 label columns in our label
  order (official: `set()` order of the labels present); selection on validation macro-F1 every epoch (official:
  best validation accuracy, recorded in `selection.official_rule_epoch`); LDA `random_state=0`;
- entity-free mode: dataset and node types from environment variables / `--types` instead of edited source lines;
  entity features are skipped when there are no entities;
- memory / runtime: edge-wise attention, sparse adjacency and sparse features (numerically identical up to float
  rounding), vectorised entity similarities;
- compatibility / I/O: networkx / scikit-learn API updates, no hard-coded `CUDA_VISIBLE_DEVICES`, no log / model /
  embedding files in the shared work dir, URL-encoded TagMe requests with an overridable token.

## Environments

`bash baselines/setup_envs.sh [models...]` (called by `run.py`; idempotent) builds under `$GNN_ENV_ROOT`
(default `work/baselines_env`):

- `tf1/`: Python 3.8 + `nvidia-tensorflow==1.15.5+nv22.12` (TextING, Text GCN). If that build is not installable or
  sees no GPU, `tf1cpu/`: Python 3.7 + `tensorflow==1.15.5` on the CPU (the official Text GCN script runs on the CPU
  as well). `tf1.python` names the interpreter in use. The released TextING and Text GCN runs used the CPU build.
- `torch/`: Python 3.8 + torch 1.12.1+cu113 + dgl-cuda11.3 0.9.1post1 + gensim 3.8.3 (HyperGAT, DADGNN, HGAT).
- `nltk_data/`, `assets/glove.6B.300d.txt` (+ word2vec text format for DADGNN), `repos/<model>/` = the files listed
  in `official.json` at the pinned commit with `official.patch` applied.

It needs `curl`, `patch`, `bzip2` and `python3`; `uv` is taken from the PATH or installed under `$GNN_ENV_ROOT`.

## Running

One run (from the repo root, with the main environment of `requirements.txt`):

```bash
python baselines/run.py --model textgcn --dataset 20ng --seed 1 --setting window25 [--gpu 0] \
    [--data-root data] [--out runs] [--work-root work/baselines] [--env-root work/baselines_env]
```

`--gpu -1` runs on the CPU; `--max-docs N` keeps the first N documents of every split (code-path checks; use a
separate `--out`). Pre-processed data (exported corpora, graphs, LDA) is cached under `--work-root` per model,
dataset, pre-processing setting, test subset and patch, and shared by seeds and training settings. A run whose
`results.json` exists is skipped.

All 60 runs of Table 1: `bash baselines/runs.sh [run.py arguments]`. The settings in `runs.sh` are the ones selected
on validation; to select them again, run seed 1 of every member and pick the winner:

```bash
for s in default lr0.005 hidden128 steps3; do
  python baselines/run.py --model texting --dataset 20ng --seed 1 --setting $s --out runs/settings/$s
done
python baselines/select_setting.py --model texting --dataset 20ng --root runs/settings   # prints the setting
```

(Text GCN: `default hidden300 window15 window25`.) Ties keep the earlier member, i.e. the official default.

## Output

`<out>/<dataset>/<model>/s<seed>/`:

| file | content |
|---|---|
| `results.json` | metrics and run information (below) |
| `val_probs.npy`, `test_probs.npy` | float16 probabilities of the selected evaluation; rows = `validation.jsonl` / `test.jsonl` order (RCV1 with Text GCN, HGAT, HyperGAT: the subset rows), columns = label order of `meta.json`; softmax on single-label data, sigmoid on multi-label data |
| `train_log.jsonl` | one line per evaluation: epoch, validation macro-F1, losses, accuracy |
| `selection.json` | selected evaluation, official checkpoint rule, hyper-parameters, timings |

### `results.json`

| field | meaning |
|---|---|
| `dataset`, `seed` | dataset name and training seed |
| `method`, `setting`, `model` | model key (`--model`), training setting (`--setting`), display name |
| `val`, `test` | metrics in %: `map`, `micro_f1`, `macro_f1`, `rare_f1@20/30/40/50` (Rare-F1 over the 20/30/40/50 % least frequent training labels); `test` on RCV1 = the 50,000-document subset |
| `test_full` | RCV1, TextING and DADGNN only: metrics on all 781,265 test documents |
| `best_epoch` | epoch of the selected evaluation (DADGNN: training iteration) |
| `epochs_run`, `train_seconds` | epochs trained (DADGNN: `null`, see `selection.iterations`), training time |
| `sizes`, `num_labels`, `single_label` | split sizes, number of labels, single-label dataset |
| `selection` | `selection.json`: `criterion`, `official_selection`, `best_val_macro_f1`, `evaluations`, hyper-parameters and model-specific fields (Text GCN: graph `nodes`; HyperGAT: `loss`; DADGNN: `iterations`, `last_epoch`, `stopped_early`; HGAT: `types`, `loss`, `official_rule_epoch` / `official_rule_val_acc` = epoch and accuracy of the official rule) |
| `official` | entry of `official.json` (paper, repo, commit, files) |
| `test_subset` | `""`, or the RCV1 subset name and whether the probabilities cover the subset only or the full test split |
| `test_source` | RCV1 only: `{"indices": "data_splits/rcv1_test50k.txt", "n": 50000}` |
| `max_docs` | only with `--max-docs` |
