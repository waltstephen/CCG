"""A trained run is rebuilt from config.json + model.safetensors + the prepared dataset (scripts/evaluate.py's code
path, :func:`ccg.training.evaluate_run`) and gives back exactly the validation / test metrics and probabilities it
logged, also from a dataset prepared without CIL views."""
import json
import shutil

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaModel

from ccg.config import load_config
from ccg.data import load_prepared
from ccg.training import Trainer, evaluate_run

WORDS = [f"w{i}" for i in range(40)]
L = 6


@pytest.fixture(scope="module")
def backbone(tmp_path_factory) -> str:
    """1-layer RoBERTa + word-level tokenizer in one directory (what Trainer loads)."""
    path = tmp_path_factory.mktemp("backbone")
    torch.manual_seed(0)
    RobertaModel(RobertaConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=40,
    )).save_pretrained(path)
    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", "<mask>"] + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", cls_token="<s>", sep_token="</s>",
        pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
    ).save_pretrained(path)
    return str(path)


def _dataset(path, single_label: bool) -> None:
    """Prepared-dataset layout; labels depend on cue words, label frequencies are long-tailed."""
    rng = np.random.default_rng(1)
    p = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04])

    def doc():
        words = list(rng.choice(WORDS, size=int(rng.integers(4, 12))))
        k = 1 if single_label else int(rng.integers(1, 3))
        labels = sorted({int(x) for x in rng.choice(L, size=k, p=p)})
        for l in labels:
            words.insert(int(rng.integers(0, len(words) + 1)), f"w{l}")
        return {"text": " ".join(words), "labels": labels}

    path.mkdir(parents=True)
    splits = {"train": [doc() for _ in range(24)], "validation": [doc() for _ in range(10)],
              "test": [doc() for _ in range(10)]}
    for split, rows in splits.items():
        (path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "train_views.jsonl").write_text("".join(
        json.dumps({"views": [" ".join(rng.permutation(r["text"].split())) for _ in range(3)]}) + "\n"
        for r in splits["train"]))
    sem = rng.uniform(0, 1, (L, L)).astype(np.float32)
    np.save(path / "label_semantic.npy", (sem + sem.T) / 2)
    meta = {"name": "tiny", "label_names": [f"l{i}" for i in range(L)], "label_descriptions": WORDS[:L],
            "single_label": single_label}
    (path / "meta.json").write_text(json.dumps(meta))


CASES = {
    "ccg_multilabel": (False, ["model.method=ccg", "model.sem_input=parents"]),
    "ccg_single_label": (True, ["model.method=ccg", "model.loss=ce", "model.sem_input=features"]),
    "roberta": (False, ["model.method=roberta"]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_weights_rebuild_the_logged_predictions(tmp_path, backbone, case):
    single_label, overrides = CASES[case]
    data_dir, run = tmp_path / "data", tmp_path / "run"
    _dataset(data_dir, single_label)
    cfg = load_config(None, overrides + [
        f"model.backbone={backbone}", "model.player_dim=8", "model.sem_hidden=4", "model.edge_topk=2",
        "model.edge_warmup_epochs=1", "model.n_players=2", f"data.dataset_dir={data_dir}", "data.max_seq_length=16",
        "train.batch_size=4", "train.eval_batch_size=4", "train.num_workers=0", "train.max_epochs=3",
        "train.log_every=0", "train.checkpoint_minutes=0", "train.seed=1", f"train.output_dir={run}",
    ])
    Trainer(cfg, load_prepared(str(data_dir)), device="cpu").fit()
    assert (run / "model.safetensors").exists() and not (run / "ckpt").exists()

    report = evaluate_run(str(run), str(data_dir), device="cpu")
    assert sorted(report["splits"]) == ["test", "validation"]
    logged = json.loads((run / "results.json").read_text())
    for split, key in (("validation", "val"), ("test", "test")):
        rec = report["splits"][split]
        assert rec["metrics"] == logged[key]
        assert rec["metrics_max_abs_diff"] == 0.0 and rec["probs_max_abs_diff"] == 0.0

    # first rows only; a dataset without CIL views is enough to rebuild the model
    no_views = tmp_path / "data_no_views"
    shutil.copytree(data_dir, no_views)
    (no_views / "train_views.jsonl").unlink()
    part = evaluate_run(str(run), str(no_views), splits=["test"], max_examples=3, device="cpu")
    assert part["splits"]["test"]["n"] == 3 and part["splits"]["test"]["probs_max_abs_diff"] == 0.0
    assert "logged" not in part["splits"]["test"]
