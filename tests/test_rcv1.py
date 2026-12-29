"""rcv1 builder on a tiny synthetic sample in the LYRL2004 appendix formats (no download: the files are placed in
the raw cache, which :func:`fetch_any` reuses)."""
import gzip
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from ccg.data import load_prepared
from ccg.data.augment import cil_views, delete_swap, stem_synonym_table, synonym_replace
from ccg.data.prepare import _rare_first_validation, build_rcv1, read_lyrl_tokens, write_dataset

HIER = """parent: None     child: Root      child-description: Root
parent: Root     child: CCAT      child-description: CORPORATE/INDUSTRIAL
parent: CCAT     child: C11       child-description: STRATEGY/PLANS
parent: CCAT     child: C12       child-description: LEGAL/JUDICIAL
parent: Root     child: GCAT      child-description: GOVERNMENT/SOCIAL
parent: GCAT     child: GSPO      child-description: SPORTS
parent: GCAT     child: GMIL      child-description: MILLENNIUM ISSUES
"""


def _train_topics(i: int):
    t = []
    if i < 30:
        t += ["CCAT"]
    if i < 20:
        t += ["C11"]
    if 20 <= i < 23:
        t += ["C12"]
    if i >= 30:
        t += ["GCAT"]
    if i >= 38:
        t += ["GSPO"]
    return t


def _tokens_file(path, docs):
    with gzip.open(path, "wt", encoding="latin1") as fh:
        for doc_id, lines in docs:
            fh.write(f".I {doc_id}\n.W\n" + "\n".join(lines) + "\n\n")


def _write_raw(raw):
    d = raw / "rcv1"
    d.mkdir(parents=True)
    (d / "rcv1.topics.hier.orig").write_text(HIER)
    train = [(2286 + i, [f"tok{i} compani report", f"profit rose {i}"]) for i in range(40)]
    _tokens_file(d / "lyrl2004_tokens_train.dat.gz", train)
    test_ids = {0: [30000, 30001, 30002], 1: [40000, 40001], 2: [50000], 3: [60000]}
    for part, ids in test_ids.items():
        _tokens_file(d / f"lyrl2004_tokens_test_pt{part}.dat.gz", [(i, [f"test doc {i}"]) for i in ids])
    qrels = [f"{t} {2286 + i} 1" for i in range(40) for t in _train_topics(i)]
    qrels += ["CCAT 30000 1", "C11 30000 1", "GMIL 30001 1", "GCAT 40000 1", "GSPO 40000 1", "C12 60000 1"]
    with gzip.open(d / "rcv1-v2.topics.qrels.gz", "wt") as fh:
        fh.write("\n".join(qrels) + "\n")
    return d


def test_read_lyrl_tokens_joins_lines_in_file_order(tmp_path):
    p = tmp_path / "t.dat.gz"
    _tokens_file(p, [(7, ["a b", "c"]), (3, ["d"])])
    assert read_lyrl_tokens(p) == {"7": "a b c", "3": "d"}
    assert list(read_lyrl_tokens(p)) == ["7", "3"]


def test_build_rcv1_on_lyrl_format_sample(tmp_path):
    d = _write_raw(tmp_path / "raw")
    meta, splits = build_rcv1(tmp_path / "raw", val_frac=0.1, seed=0)

    # labels: topics with >= 1 training document, sorted; GMIL (test only) is dropped everywhere
    assert meta["label_names"] == ["C11", "C12", "CCAT", "GCAT", "GSPO"]
    assert meta["topics_without_train_documents"] == ["GMIL"]
    assert meta["label_descriptions"][0] == "strategy/plans"
    assert meta["label_parents"] == ["CCAT", "CCAT", "Root", "Root", "GCAT"]
    assert meta["stemmed"] and not meta["single_label"]
    for name, rec in meta["source_files"].items():
        assert rec["url"] == "cached"
        assert rec["sha256"] == hashlib.sha256((d / name).read_bytes()).hexdigest()

    # train + validation = the LYRL train set, test = all test parts in order
    assert len(splits["train"]) + len(splits["validation"]) == 40
    assert [ex["id"] for ex in splits["test"]] == ["30000", "30001", "30002", "40000", "40001", "50000", "60000"]
    test = {ex["id"]: ex["labels"] for ex in splits["test"]}
    assert test["30000"] == [0, 2] and test["30001"] == [] and test["40000"] == [3, 4] and test["60000"] == [1]
    first = next(ex for ex in splits["train"] + splits["validation"] if ex["id"] == "2286")
    assert first["text"] == "tok0 compani report profit rose 0"

    # rare-first hold-out: every label with >= 2 docs has a validation doc and keeps a training doc
    tr = Counter(l for ex in splits["train"] for l in ex["labels"])
    va = Counter(l for ex in splits["validation"] for l in ex["labels"])
    for lab in range(5):
        assert va[lab] >= 1 and tr[lab] >= 1, (lab, tr, va)

    write_dataset(tmp_path / "out", meta, splits)
    row = json.loads((tmp_path / "out" / "test.jsonl").read_text().splitlines()[0])
    assert row == {"text": "test doc 30000", "labels": [0, 2], "id": "30000"}
    data = load_prepared(str(tmp_path / "out"))
    assert data.num_labels == 5 and len(data.splits["test"]) == 7


def test_rare_first_validation_respects_caps():
    rng = np.random.default_rng(1)
    L = 30
    freq = np.geomspace(0.3, 0.0005, L)
    label_sets = [sorted(np.flatnonzero(rng.random(L) < freq).tolist()) or [0] for _ in range(3000)]
    is_val = _rare_first_validation(label_sets, 0.1, seed=0)
    n = Counter(l for ls in label_sets for l in ls)
    v = Counter(l for ls, x in zip(label_sets, is_val) if x for l in ls)
    for lab, c in n.items():
        assert n[lab] - v[lab] >= 1                       # a training document is always kept
        if c >= 2:
            assert v[lab] >= 1                            # rare labels are covered
        assert v[lab] <= max(max(1, round(0.1 * c)), int(np.floor(0.2 * c)))
    assert 0.05 < is_val.mean() < 0.15
    assert (is_val == _rare_first_validation(label_sets, 0.1, seed=0)).all()


def test_stem_space_views():
    stems = {"company": "compani", "firm": "firm", "house": "hous", "profit": "profit", "gain": "gain"}
    table = stem_synonym_table(
        {"compani", "firm", "profit", "gain", "report"},
        [["Company", "firm", "house"], ["profit", "gain"], ["New_York"]],
        lambda w: stems.get(w, w),
    )
    assert table == {"compani": ("firm",), "firm": ("compani",), "profit": ("gain",), "gain": ("profit",)}
    text = " ".join(["compani", "report", "profit"] * 10)
    out = synonym_replace(text, np.random.default_rng(0), table=table)
    assert len(out.split()) == 30 and out != text
    assert set(out.split()) <= {"compani", "firm", "report", "profit", "gain"}
    assert sum(a != b for a, b in zip(out.split(), text.split())) == int(0.15 * 30)

    out = delete_swap(text, np.random.default_rng(0))
    assert 1 <= len(out.split()) <= 30 and not Counter(out.split()) - Counter(text.split())
    assert out == delete_swap(text, np.random.default_rng(0))


def test_test_50k_is_the_indexed_subset_of_test(tmp_path):
    _write_raw(tmp_path / "raw")
    index = tmp_path / "test50k.txt"
    index.write_text("0\n3\n6\n")
    meta, splits = build_rcv1(tmp_path / "raw", val_frac=0.1, seed=0, test50k_index=index)
    assert [ex["id"] for ex in splits["test_50k"]] == ["30000", "40000", "60000"]
    write_dataset(tmp_path / "out", meta, splits)
    data = load_prepared(str(tmp_path / "out"))
    test = data.splits["test"]
    assert data.splits["test_50k"] == [test[0], test[3], test[6]]
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["sizes"]["test_50k"] == 3

    index.write_text("0\n7\n")                                          # 7 test documents: index 7 is out of range
    with pytest.raises(ValueError):
        build_rcv1(tmp_path / "raw", val_frac=0.1, seed=0, test50k_index=index)


def test_more_views_keep_the_first_three():
    table = {"compani": ("firm",), "firm": ("compani",), "profit": ("gain",), "gain": ("profit",)}
    texts = [" ".join(["compani", "report", "profit", f"tok{i}"] * 8) for i in range(6)]
    m3 = cil_views(texts, seed=0, n_views=3, table=table)
    m5 = cil_views(texts, seed=0, n_views=5, table=table)
    assert [v[:3] for v in m5] == m3 and all(len(v) == 5 for v in m5)
    # the appended views are synonym-replacement draws with rng seeds seed + 3, seed + 4
    for k in (3, 4):
        rng = np.random.default_rng(k)
        assert [v[k] for v in m5] == [synonym_replace(t, rng, table=table) for t in texts]
