"""Builders of the four benchmarks (Table 1).

* ``20ng`` — 20 Newsgroups as released with Text-GCN (Yao et al., 2019; github.com/yao8839836/text_gcn,
  pinned commit), the split the GNN baselines (TextGCN, TextING, HyperGAT, DADGNN) are evaluated on:
  bydate 11,314 / 7,532 train / test documents, 20 classes (single-label). Raw (uncleaned) corpus.
* ``dbpedia_lt`` — DBpedia hierarchical classes (HF ``DeveloperOats/DBPedia_Classes``, pinned commit),
  multi-label over the 9 + 70 + 219 = 298 l1/l2/l3 classes; the training split is a long-tailed subset of
  the official one (:func:`long_tail_indices`), validation a 5,000-document subsample of the official one.
* ``ohsumed_ml`` — the multi-label Ohsumed of Joachims (1998) as distributed by Moschitti
  (first 20,000 abstracts of 1991, 23 cardiovascular MeSH categories): 6,286 / 7,643 unique
  train / test documents, a document belongs to every category folder it appears in.
* ``rcv1`` — RCV1-v2 (Lewis, Yang, Rose & Li, JMLR 2004), "Reuters news (Lewis et al., 2004)",
  from the public LYRL2004 appendices (the raw text is NIST-licensed): Porter-stemmed, stop-worded
  token streams of the LYRL2004 split (23,149 train / 781,265 test documents), multi-label over the
  RCV1-v2 topics with >= 1 LYRL2004 training document, descriptions from the topic hierarchy.
  ``test_50k``: the fixed 50,000-document subset of the test split listed in ``data_splits/rcv1_test50k.txt``.

Validation sets: 10 % of each class of the Text-GCN train split (as Text-GCN does); for ``ohsumed_ml``
at most floor(10 %) of every label's training documents (:func:`_multilabel_validation`), for ``rcv1``
the rare-first stratified hold-out of :func:`_rare_first_validation`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TEXTGCN_COMMIT = "962223652e9bb164ac2d83cd09fc7b8845ce860b"
TEXTGCN_RAW = f"https://raw.githubusercontent.com/yao8839836/text_gcn/{TEXTGCN_COMMIT}/data"

DBPEDIA_REPO = "DeveloperOats/DBPedia_Classes"
DBPEDIA_COMMIT = "4d0aa96069f24063697e4df63b95be78d3f7fb7d"

# Label descriptions used for f_semantic (§3.4): 20NG newsgroup topics, Ohsumed MeSH C-tree disease categories.
LABEL_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "20ng": {
        "alt.atheism": "atheism",
        "comp.graphics": "computer graphics",
        "comp.os.ms-windows.misc": "microsoft windows operating system",
        "comp.sys.ibm.pc.hardware": "ibm pc computer hardware",
        "comp.sys.mac.hardware": "apple macintosh computer hardware",
        "comp.windows.x": "x window system",
        "misc.forsale": "items for sale",
        "rec.autos": "automobiles and cars",
        "rec.motorcycles": "motorcycles",
        "rec.sport.baseball": "baseball",
        "rec.sport.hockey": "ice hockey",
        "sci.crypt": "cryptography and encryption",
        "sci.electronics": "electronics",
        "sci.med": "medicine",
        "sci.space": "space and astronomy",
        "soc.religion.christian": "christianity",
        "talk.politics.guns": "gun politics",
        "talk.politics.mideast": "middle east politics",
        "talk.politics.misc": "politics",
        "talk.religion.misc": "religion",
    },
    "ohsumed_ml": {
        "C01": "bacterial infections and mycoses",
        "C02": "virus diseases",
        "C03": "parasitic diseases",
        "C04": "neoplasms",
        "C05": "musculoskeletal diseases",
        "C06": "digestive system diseases",
        "C07": "stomatognathic diseases",
        "C08": "respiratory tract diseases",
        "C09": "otorhinolaryngologic diseases",
        "C10": "nervous system diseases",
        "C11": "eye diseases",
        "C12": "urologic and male genital diseases",
        "C13": "female genital diseases and pregnancy complications",
        "C14": "cardiovascular diseases",
        "C15": "hemic and lymphatic diseases",
        "C16": "neonatal diseases and abnormalities",
        "C17": "skin and connective tissue diseases",
        "C18": "nutritional and metabolic diseases",
        "C19": "endocrine diseases",
        "C20": "immunologic diseases",
        "C21": "disorders of environmental origin",
        "C22": "animal diseases",
        "C23": "pathological conditions, signs and symptoms",
    },
}
OHSUMED_ML_URL = "http://disi.unitn.it/moschitti/corpora/ohsumed-first-20000-docs.tar.gz"
# LYRL2004 online appendices (JMLR 5:361-397, 2004), tried in this order.
LYRL_BASES = (
    "https://www.jmlr.org/papers/volume5/lewis04a",
    "https://jmlr.csail.mit.edu/papers/volume5/lewis04a",
    "http://www.ai.mit.edu/projects/jmlr/papers/volume5/lewis04a",
)
LYRL_TEST_PARTS = (0, 1, 2, 3)
LYRL_FILES = {
    "hier": "a02-orig-topics-hierarchy/rcv1.topics.hier.orig",
    "qrels": "a08-topic-qrels/rcv1-v2.topics.qrels.gz",
    "train": "a12-token-files/lyrl2004_tokens_train.dat.gz",
    **{f"test_pt{i}": f"a12-token-files/lyrl2004_tokens_test_pt{i}.dat.gz" for i in LYRL_TEST_PARTS},
}


def fetch(url: str, dest: Path, retries: int = 5) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.part")   # concurrent builders share the cache
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                fh.write(resp.read())
            tmp.rename(dest)
            return dest
        except Exception as exc:  # network hiccup: retry with backoff
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {url}: {last}")


def fetch_any(urls: Sequence[str], dest: Path) -> Tuple[Path, str]:
    """:func:`fetch` from the first URL that works -> (path, url used; "cached" if dest already existed)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest, "cached"
    errors = []
    for url in urls:
        try:
            return fetch(url, dest, retries=2), url
        except RuntimeError as exc:
            errors.append(str(exc))
    raise RuntimeError("; ".join(errors))


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _per_class_validation(labels: Sequence[int], val_frac: float, seed: int) -> np.ndarray:
    """Boolean mask: ``floor(val_frac * n_c)`` random examples of every class c."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    is_val = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n_val = int(np.floor(val_frac * len(idx)))
        if n_val:
            is_val[rng.choice(idx, size=n_val, replace=False)] = True
    return is_val


def _multilabel_validation(label_sets: Sequence[Sequence[int]], val_frac: float, seed: int) -> np.ndarray:
    """Multi-label analogue of :func:`_per_class_validation`: documents are visited in random order and moved
    to validation while every one of their labels has fewer than ``floor(val_frac * n_l)`` validation documents
    (so labels with < 1/val_frac training documents keep all of them)."""
    counts = Counter(l for ls in label_sets for l in ls)
    cap = {l: int(np.floor(val_frac * c)) for l, c in counts.items()}
    used: Counter = Counter()
    is_val = np.zeros(len(label_sets), dtype=bool)
    for i in np.random.default_rng(seed).permutation(len(label_sets)):
        ls = label_sets[i]
        if ls and all(used[l] < cap[l] for l in ls):
            is_val[i] = True
            used.update(ls)
    return is_val


def _rare_first_validation(label_sets: Sequence[Sequence[int]], val_frac: float, seed: int) -> np.ndarray:
    """Rare-first stratified hold-out (for long tails where floor(val_frac * n) leaves rare labels without any
    validation document). Labels are visited from least to most frequent (ties by index); label l with n_l >= 2
    training documents gets t_l = max(1, round(val_frac * n_l)) validation documents, drawn at random among its
    documents not yet held out. A document is only moved if every label m it carries stays within
    cap_m = min(n_m - 1, max(t_m, floor(2 * val_frac * n_m))) validation documents, so every label keeps >= 1
    (and >= ~80 %) of its training documents; labels with a single document stay in training."""
    counts = Counter(l for ls in label_sets for l in ls)
    target = {l: (max(1, int(round(val_frac * n))) if n >= 2 else 0) for l, n in counts.items()}
    cap = {l: min(n - 1, max(target[l], int(np.floor(2 * val_frac * n)))) for l, n in counts.items()}
    docs_of: Dict[int, List[int]] = {}
    for i, ls in enumerate(label_sets):
        for l in ls:
            docs_of.setdefault(l, []).append(i)
    rng = np.random.default_rng(seed)
    used: Counter = Counter()
    is_val = np.zeros(len(label_sets), dtype=bool)
    for l in sorted(counts, key=lambda l: (counts[l], l)):
        for i in rng.permutation(docs_of[l]):
            if used[l] >= target[l]:
                break
            ls = label_sets[i]
            if not is_val[i] and all(used[m] < cap[m] for m in ls):
                is_val[i] = True
                used.update(ls)
    return is_val


def _multilabel_splits(
    name: str, docs: Dict[str, List[Tuple[str, List[str]]]], descriptions: Dict[str, str], source: str,
    val_frac: float, seed: int,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """``docs[split]`` = [(text, [label names])] for split in train/test -> meta + train/validation/test."""
    label_names = sorted({l for _, ls in docs["train"] + docs["test"] for l in ls})
    lid = {n: i for i, n in enumerate(label_names)}
    train = [{"text": t, "labels": sorted(lid[l] for l in ls)} for t, ls in docs["train"]]
    test = [{"text": t, "labels": sorted(lid[l] for l in ls)} for t, ls in docs["test"]]
    is_val = _multilabel_validation([ex["labels"] for ex in train], val_frac, seed)
    splits = {
        "train": [ex for ex, v in zip(train, is_val) if not v],
        "validation": [ex for ex, v in zip(train, is_val) if v],
        "test": test,
    }
    meta = {
        "name": name,
        "label_names": label_names,
        "label_descriptions": [descriptions[n] for n in label_names],
        "single_label": False,
        "source": source,
        "validation": f"<= floor({val_frac:.0%}) of every label's train documents, seed {seed}",
    }
    return meta, splits


def _clean(text: str) -> str:
    return " ".join(text.split())


def build_ohsumed_ml(raw_dir: Path, *, val_frac: float = 0.1, seed: int = 0) -> Tuple[dict, Dict[str, List[dict]]]:
    path = fetch(OHSUMED_ML_URL, raw_dir / "ohsumed-first-20000-docs.tar.gz")
    labels: Dict[str, Dict[str, List[str]]] = {"train": {}, "test": {}}
    texts: Dict[str, Dict[str, str]] = {"train": {}, "test": {}}
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")      # ohsumed-first-20000-docs/{training,test}/Cxx/<doc id>
            if not member.isfile() or len(parts) != 4:
                continue
            split = "train" if parts[1] == "training" else "test"
            labels[split].setdefault(parts[3], []).append(parts[2])
            texts[split].setdefault(parts[3], _clean(tar.extractfile(member).read().decode("latin1")))
    docs = {s: [(texts[s][d], sorted(labels[s][d])) for d in sorted(labels[s])] for s in ("train", "test")}
    return _multilabel_splits("ohsumed_ml", docs, LABEL_DESCRIPTIONS["ohsumed_ml"], OHSUMED_ML_URL, val_frac, seed)


def build_20ng(raw_dir: Path, *, val_frac: float = 0.1, seed: int = 0) -> Tuple[dict, Dict[str, List[dict]]]:
    stem = "20ng"
    meta_path = fetch(f"{TEXTGCN_RAW}/{stem}.txt", raw_dir / f"{stem}.meta.txt")
    corpus_path = fetch(f"{TEXTGCN_RAW}/corpus/{stem}.txt", raw_dir / f"{stem}.corpus.txt")
    meta_lines = [l.strip() for l in meta_path.read_bytes().decode("latin1").split("\n") if l.strip()]
    # Text-GCN reads its corpus as latin1 bytes, one document per line.
    docs = [l.strip() for l in corpus_path.read_bytes().decode("latin1").split("\n")]
    if docs and docs[-1] == "":
        docs = docs[:-1]
    if len(docs) != len(meta_lines):
        raise ValueError(f"{stem}: {len(docs)} docs vs {len(meta_lines)} meta lines")
    label_names = sorted({l.split("\t")[2] for l in meta_lines})
    lid = {n: i for i, n in enumerate(label_names)}
    train, test = [], []
    for line, text in zip(meta_lines, docs):
        _, split, label = line.split("\t")
        ex = {"text": text, "labels": [lid[label]]}
        (train if "train" in split else test).append(ex)
    is_val = _per_class_validation([ex["labels"][0] for ex in train], val_frac, seed)
    splits = {
        "train": [ex for ex, v in zip(train, is_val) if not v],
        "validation": [ex for ex, v in zip(train, is_val) if v],
        "test": test,
    }
    descs = LABEL_DESCRIPTIONS["20ng"]
    meta = {
        "name": "20ng",
        "label_names": label_names,
        "label_descriptions": [descs[n] for n in label_names],
        "single_label": True,
        "source": f"{TEXTGCN_RAW}/{{{stem}.txt, corpus/{stem}.txt}}",
        "validation": f"{val_frac:.0%} of each train class, seed {seed}",
    }
    return meta, splits


def _camel_to_words(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower()


def long_tail_indices(l3: Sequence[str], ratio: float, n_max: int, rng: np.random.Generator) -> np.ndarray:
    """Exponential long-tail profile (Cui et al., 2019): the l3 classes, ordered by natural frequency (most
    frequent first, ties by name), keep n_r = floor(n_max * ratio^(-r / (C - 1))) random documents each
    (r = 0 .. C-1; at least 1, at most what the class has)."""
    l3 = np.asarray(l3)
    names, counts = np.unique(l3, return_counts=True)
    order = sorted(range(len(names)), key=lambda i: (-counts[i], names[i]))
    C = len(names)
    keep = []
    for r, i in enumerate(order):
        n = max(1, int(np.floor(n_max * ratio ** (-r / max(1, C - 1)))))
        idx = np.flatnonzero(l3 == names[i])
        keep.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def build_dbpedia_lt(
    raw_dir: Path, *, max_validation: int = 5000, seed: int = 0, long_tail_ratio: float = 100.0,
    long_tail_max: int = 500,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Training split: the long-tailed subset of :func:`long_tail_indices` of the official training split (imbalance
    ratio ``long_tail_ratio`` between the largest and smallest l3 class, ``long_tail_max`` documents in the largest);
    validation: ``max_validation`` random documents of the official validation split (0 = all); test: the official
    test split."""
    base = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/datasets/{DBPEDIA_REPO}/resolve/{DBPEDIA_COMMIT}"
    rows: Dict[str, List[dict]] = {}
    for split, fname in (("train", "DBPEDIA_train.csv"), ("validation", "DBPEDIA_val.csv"), ("test", "DBPEDIA_test.csv")):
        path = fetch(f"{base}/{fname}", raw_dir / "dbpedia" / fname)
        with open(path, newline="", encoding="utf-8") as fh:
            rows[split] = list(csv.DictReader(fh))
    levels = ("l1", "l2", "l3")
    label_names = [f"{lv}:{n}" for lv in levels for n in sorted({r[lv] for r in rows["train"]})]
    lid = {n: i for i, n in enumerate(label_names)}
    rng = np.random.default_rng(seed)
    splits: Dict[str, List[dict]] = {}
    for split in ("train", "validation", "test"):
        data = rows[split]
        if split == "train":
            keep = long_tail_indices([r["l3"] for r in data], long_tail_ratio, long_tail_max, rng)
            data = [data[i] for i in keep]
        elif split == "validation" and max_validation and max_validation < len(data):
            keep = np.sort(rng.choice(len(data), size=max_validation, replace=False))
            data = [data[i] for i in keep]
        splits[split] = [
            {"text": r["text"].strip(), "labels": sorted(lid[f"{lv}:{r[lv]}"] for lv in levels)} for r in data
        ]
    meta = {
        "name": "dbpedia_lt",
        "label_names": label_names,
        "label_descriptions": [_camel_to_words(n.split(":", 1)[1]) for n in label_names],
        "single_label": False,
        "source": f"hf://datasets/{DBPEDIA_REPO}@{DBPEDIA_COMMIT}",
        "subsample": {
            "train": f"long-tail over l3 classes: ratio {long_tail_ratio:g}, largest {long_tail_max}",
            "validation": max_validation or "all",
            "seed": seed,
        },
    }
    return meta, splits


def read_lyrl_tokens(path: Path) -> Dict[str, str]:
    """LYRL2004 token file (gzip): records ``.I <docid>`` / ``.W`` / token lines, separated by blank lines ->
    {docid: space-joined tokens} in file order."""
    docs: Dict[str, str] = {}
    doc_id, parts = None, []
    with gzip.open(path, "rt", encoding="latin1") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(".I"):
                if doc_id is not None:
                    docs[doc_id] = " ".join(parts)
                doc_id, parts = line.split()[1], []
            elif line and line != ".W":
                parts.append(line)
    if doc_id is not None:
        docs[doc_id] = " ".join(parts)
    return docs


def read_topic_hierarchy(path: Path) -> Dict[str, Tuple[str, str]]:
    """rcv1.topics.hier.orig lines ``parent: P child: C child-description: D`` -> {C: (P, D)} (the Root entry
    is dropped)."""
    out: Dict[str, Tuple[str, str]] = {}
    pat = re.compile(r"parent:\s*(\S+)\s+child:\s*(\S+)\s+child-description:\s*(.+?)\s*$")
    for line in path.read_text(encoding="latin1").splitlines():
        m = pat.match(line.strip())
        if m and m.group(2) != "Root":
            out[m.group(2)] = (m.group(1), m.group(3))
    return out


def _load_lyrl(raw_dir: Path):
    """Download (or reuse) the LYRL2004 files -> (source_files {name: url, sha256}, hierarchy {topic: (parent,
    description)}, topics {docid: [topic, ...]}, texts {"train"/"test": {docid: tokens}} (file order))."""
    paths, sources = {}, {}
    for key in ("hier", "qrels", "train", *(f"test_pt{i}" for i in LYRL_TEST_PARTS)):
        rel = LYRL_FILES[key]
        paths[key], url = fetch_any([f"{b}/{rel}" for b in LYRL_BASES], raw_dir / "rcv1" / Path(rel).name)
        sources[Path(rel).name] = {"url": url, "sha256": sha256sum(paths[key])}
    hier = read_topic_hierarchy(paths["hier"])
    topics: Dict[str, List[str]] = {}
    with gzip.open(paths["qrels"], "rt", encoding="latin1") as fh:
        for line in fh:
            fields = line.split()
            if len(fields) >= 2:
                topics.setdefault(fields[1], []).append(fields[0])
    texts = {"train": read_lyrl_tokens(paths["train"]), "test": {}}
    for i in LYRL_TEST_PARTS:
        texts["test"].update(read_lyrl_tokens(paths[f"test_pt{i}"]))
    return sources, hier, topics, texts


def _rcv1_splits(
    name: str, train_ids: Sequence[str], tests: Dict[str, Sequence[str]], texts: Dict[str, str],
    topics: Dict[str, List[str]], hier: Dict[str, Tuple[str, str]], sources: dict, val_frac: float, seed: int,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """Labels = topics with >= 1 document in ``train_ids`` (others are dropped from every split); validation =
    :func:`_rare_first_validation` of the ``train_ids`` documents; ``tests`` = {split: doc ids}."""
    label_names = sorted({t for d in train_ids for t in topics.get(d, [])})
    unknown = sorted(set(label_names) - set(hier))
    if unknown:
        raise ValueError(f"{name}: topics without a hierarchy entry: {unknown}")
    lid = {n: i for i, n in enumerate(label_names)}

    def rows(ids: Sequence[str]) -> List[dict]:
        return [{"text": texts[d], "labels": sorted({lid[t] for t in topics.get(d, []) if t in lid}), "id": d} for d in ids]

    train = rows(train_ids)
    is_val = _rare_first_validation([ex["labels"] for ex in train], val_frac, seed)
    splits = {
        "train": [ex for ex, v in zip(train, is_val) if not v],
        "validation": [ex for ex, v in zip(train, is_val) if v],
        **{split: rows(ids) for split, ids in tests.items()},
    }
    meta = {
        "name": name,
        "label_names": label_names,
        "label_descriptions": [hier[n][1].lower() for n in label_names],
        "label_parents": [hier[n][0] for n in label_names],
        "single_label": False,
        "stemmed": True,
        "source": "LYRL2004 appendices (Lewis et al., JMLR 5:361-397, 2004): token files, topic qrels, hierarchy",
        "source_files": sources,
        "topics_without_train_documents": sorted(set(hier) - set(label_names)),
        "validation": (
            f"rare-first stratified hold-out of the training documents: label with n >= 2 docs gets "
            f"max(1, round({val_frac:g} n)) validation docs, at most min(n - 1, max(target, floor({2 * val_frac:g} n))); "
            f"seed {seed}"
        ),
    }
    return meta, splits


def read_index_file(path: Path) -> np.ndarray:
    """One 0-based row index per line, strictly increasing."""
    idx = np.loadtxt(path, dtype=np.int64, ndmin=1)
    if idx.size and (idx[0] < 0 or np.any(np.diff(idx) <= 0)):
        raise ValueError(f"{path}: indices must be >= 0 and strictly increasing")
    return idx


def build_rcv1(
    raw_dir: Path, *, val_frac: float = 0.1, seed: int = 0, test50k_index: Optional[Path] = None,
) -> Tuple[dict, Dict[str, List[dict]]]:
    """RCV1-v2 / LYRL2004: train = the 23,149 LYRL2004 training documents minus the rare-first validation
    hold-out (:func:`_rare_first_validation`), test = the 781,265 LYRL2004 test documents (all four parts) in file
    order. Labels: the RCV1-v2 topics with >= 1 training document (topics absent from the training set are dropped
    from every split); descriptions = lower-cased topic descriptions of rcv1.topics.hier.orig. Texts are the
    stemmed, stop-worded LYRL2004 token streams. ``test50k_index`` (``data_splits/rcv1_test50k.txt``): also the
    split ``test_50k`` = the test rows at the listed 0-based indices."""
    sources, hier, topics, texts = _load_lyrl(raw_dir)
    meta, splits = _rcv1_splits(
        "rcv1", list(texts["train"]), {"test": list(texts["test"])}, {**texts["train"], **texts["test"]},
        topics, hier, sources, val_frac, seed,
    )
    meta["lyrl2004_documents"] = {"train": len(texts["train"]), "test": len(texts["test"]),
                                  "test_parts": list(LYRL_TEST_PARTS)}
    if test50k_index is not None:
        idx = read_index_file(Path(test50k_index))
        if idx.size and idx[-1] >= len(splits["test"]):
            raise ValueError(f"{test50k_index}: index {idx[-1]} beyond the {len(splits['test'])} test documents")
        splits["test_50k"] = [splits["test"][i] for i in idx]
        meta["test_50k"] = (f"the {len(idx):,} test rows at the 0-based indices of {Path(test50k_index).name} "
                            f"(sha256 {sha256sum(Path(test50k_index))})")
    return meta, splits


def label_semantic_similarity(descriptions: List[str], encoder: str, device: str = "cpu") -> np.ndarray:
    """f_semantic: cosine similarity of mean-pooled sentence embeddings, clipped to [0, 1]."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).to(device).eval()
    with torch.no_grad():
        enc = tok(descriptions, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        hidden = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        emb = (hidden * m).sum(1) / m.sum(1)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        sim = (emb @ emb.T).clamp(min=0.0).cpu().numpy().astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def write_dataset(out_dir: Path, meta: dict, splits: Dict[str, List[dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["sizes"] = {s: len(v) for s, v in splits.items()}
    with open(out_dir / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    for split, rows in splits.items():
        with open(out_dir / f"{split}.jsonl", "w") as fh:
            for r in rows:
                rec = {"text": r["text"], "labels": r["labels"]}
                if "id" in r:   # source document id (rcv1)
                    rec["id"] = r["id"]
                fh.write(json.dumps(rec) + "\n")
