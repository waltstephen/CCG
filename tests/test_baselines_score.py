"""Graph-baseline selection and scoring (baselines/common.py, baselines/score.py) on toy data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines"))

from common import Selector, read_indices  # noqa: E402
from score import score_run  # noqa: E402

# 4 labels, training counts 4 / 3 / 2 / 1 (label 3 is the rarest, then label 2)
TRAIN = [[0], [0], [0], [0, 1], [1], [1, 2], [2, 3]]
VALID = [[0], [1], [2], [3]]
TEST = [[0], [1, 3], [2], [3]]
TEST_PROBS = np.array([[0.9, 0.1, 0.1, 0.1],   # {0}: correct
                       [0.2, 0.8, 0.1, 0.7],   # {1, 3}: correct
                       [0.1, 0.1, 0.4, 0.1],   # {}: misses label 2
                       [0.1, 0.1, 0.1, 0.2]])  # {}: misses label 3


def _dataset(root: Path) -> Path:
    d = root / "toy"
    d.mkdir()
    meta = {"name": "toy", "label_names": ["a", "b", "c", "d"], "label_descriptions": ["a", "b", "c", "d"],
            "single_label": False}
    (d / "meta.json").write_text(json.dumps(meta))
    for split, rows in (("train", TRAIN), ("validation", VALID), ("test", TEST)):
        (d / f"{split}.jsonl").write_text("".join(json.dumps({"text": f"doc {i}", "labels": y}) + "\n"
                                                  for i, y in enumerate(rows)))
    return d


def _run_dir(root: Path, test_probs: np.ndarray) -> Path:
    run = root / "run"
    Y_val = np.eye(4, dtype=np.float32)
    sel = Selector(str(run), Y_val, False, "official rule", n_test=len(test_probs))
    sel.update(1, np.full((4, 4), 0.1), test_probs)
    sel.update(2, Y_val * 0.9, test_probs)
    sel.finish(epochs_run=2)
    return run


def test_selector_keeps_best_validation_epoch(tmp_path):
    Y_val = np.eye(3, dtype=np.float32)
    sel = Selector(str(tmp_path), Y_val, False, "official rule", n_test=2)
    tests = [np.full((2, 3), k / 10.0) for k in range(4)]
    half = np.where(np.eye(3) * np.array([1, 1, 0]) > 0, 0.9, 0.1)  # labels 0, 1 right: macro-F1 2/3 over 3 labels
    assert sel.update(1, np.full((3, 3), 0.1), tests[0])  # nothing predicted: macro-F1 0, first evaluation
    assert sel.update(2, half, tests[1])
    assert not sel.update(3, half, lambda: pytest.fail("test probabilities of a tie must not be computed"))
    assert not sel.update(4, np.full((3, 3), 0.9), tests[3])  # everything predicted: precision 1/3, F1 1/2
    sel.finish(epochs_run=4)
    info = json.loads((tmp_path / "selection.json").read_text())
    assert info["best_epoch"] == 2  # the tie at epoch 3 keeps the earlier epoch
    assert info["best_val_macro_f1"] == pytest.approx(100 * 2 / 3, abs=1e-3)
    assert info["criterion"] == "validation macro-F1 (ties keep the earlier epoch)"
    assert info["evaluations"] == 4 and info["epochs_run"] == 4
    np.testing.assert_allclose(np.load(tmp_path / "val_probs.npy"), half, atol=1e-3)
    np.testing.assert_allclose(np.load(tmp_path / "test_probs.npy"), tests[1], atol=1e-3)
    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert [r["best"] for r in log] == [True, True, False, False]


def test_score_full_test_split(tmp_path):
    data = _dataset(tmp_path)
    run = _run_dir(tmp_path, TEST_PROBS)
    res = score_run(run, data, method="texting", setting="default", model_name="TextING", seed=1)
    assert res["best_epoch"] == 2 and res["epochs_run"] == 2
    assert res["val"]["macro_f1"] == pytest.approx(100.0)
    test = res["test"]
    assert test["rare_f1@20"] == pytest.approx(100 * 2 / 3)  # label 3: tp 1, fn 1
    assert test["rare_f1@50"] == pytest.approx(100 * 1 / 3)  # labels 2 (F1 0) and 3
    assert test["macro_f1"] == pytest.approx(100 * (1 + 1 + 0 + 2 / 3) / 4)
    assert res["test_subset"] == "" and "test_full" not in res and "test_source" not in res
    assert res["official"]["repo"] == "https://github.com/CRIPAC-DIG/TextING"
    assert json.loads((run / "results.json").read_text()) == res


def test_score_test_subset_routing(tmp_path):
    data = _dataset(tmp_path)
    idx_file = tmp_path / "subset.txt"
    idx_file.write_text("1\n3\n")
    assert read_indices(idx_file) == [1, 3]

    # inductive model: probabilities of the full test split, "test" = the subset rows, "test_full" = all rows
    run = _run_dir(tmp_path / "inductive", TEST_PROBS)
    res = score_run(run, data, method="dadgnn", setting="default", model_name="DADGNN", seed=1,
                    test_idx=str(idx_file))
    assert res["test_full"]["rare_f1@50"] == pytest.approx(100 * 1 / 3)
    assert res["test"]["rare_f1@50"] == pytest.approx(100 * 2 / 3)  # label 2 absent from the subset: skipped
    assert res["test"]["macro_f1"] == pytest.approx(100 * (1 + 2 / 3) / 2)
    assert res["test_subset"] == "subset (full test also scored: test_full)"
    assert res["test_source"] == {"indices": str(idx_file), "n": 2}

    # corpus-level model: probabilities for the subset rows only, same "test" metrics, no "test_full"
    run = _run_dir(tmp_path / "corpus", TEST_PROBS[[1, 3]])
    sub = score_run(run, data, method="textgcn", setting="hidden300", model_name="Text GCN", seed=1,
                    test_idx=str(idx_file), probs_on_subset=True)
    assert sub["test"] == pytest.approx(res["test"])
    assert "test_full" not in sub and sub["test_subset"] == "subset (probabilities on the subset only)"
