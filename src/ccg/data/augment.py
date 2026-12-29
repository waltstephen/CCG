"""Augmented environments for the causal invariance loss (paper §3.7, Appendix A).

Appendix A: M = 3 augmented views per training document, built from synonym
replacement (up to 15 % of eligible words) and sentence-level paraphrasing by
back-translation through a pivot language. Views here: two independent WordNet
synonym-replacement draws and one en→de→en back-translation (Marian opus-mt).
Views only need to cover what the encoder sees, so documents are cut to their first
``max_words`` words before augmentation.

Stemmed corpora (``rcv1``: LYRL2004 Porter stems, stop words removed) cannot be
back-translated or looked up in WordNet directly. Their views are two synonym-replacement
draws in stem space (:func:`stem_synonym_table`: WordNet synonyms whose Porter stems occur in
the training vocabulary) and one EDA random deletion + random swap draw (:func:`delete_swap`)
in place of the paraphrase.

More than three views (Table 4, M = 5) append further synonym-replacement draws
(:func:`cil_views`), so the first three views are those of the three-view dataset.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=None)
def _stopwords() -> frozenset:
    from nltk.corpus import stopwords

    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=200_000)
def _synonyms(word: str) -> Tuple[str, ...]:
    from nltk.corpus import wordnet

    out = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if name.lower() != word and name.isascii():
                out.add(name)
    return tuple(sorted(out))


def synonym_replace(
    text: str, rng: np.random.Generator, *, ratio: float = 0.15, max_words: int = 300,
    table: Optional[Mapping[str, Sequence[str]]] = None,
) -> str:
    """Replace up to ``ratio`` of the eligible words by a random synonym (WordNet lookup; or ``table``, a fixed
    synonym table for already stop-worded stemmed text, see :func:`stem_synonym_table`)."""
    words = text.split()[:max_words]
    stop = _stopwords() if table is None else frozenset()
    lookup = _synonyms if table is None else (lambda w: table.get(w, ()))
    eligible = [i for i, w in enumerate(words) if w.isalpha() and len(w) > 2 and w.lower() not in stop]
    budget = int(ratio * len(eligible))
    if budget == 0:
        return " ".join(words)
    replaced = 0
    for i in rng.permutation(eligible):
        syns = lookup(words[i].lower())
        if not syns:
            continue
        syn = syns[int(rng.integers(len(syns)))]
        words[i] = syn.capitalize() if words[i][0].isupper() else syn
        replaced += 1
        if replaced >= budget:
            break
    return " ".join(words)


def stem_synonym_table(
    vocab: Iterable[str], synsets: Iterable[Iterable[str]], stem: Callable[[str], str],
) -> Dict[str, Tuple[str, ...]]:
    """Synonyms in a stemmed vocabulary: two vocabulary stems are synonyms if single-word lemmas of a common
    synset stem to them. Only stems of ``vocab`` are produced, so replacements stay in the corpus' token space."""
    vocab = set(vocab)
    cache: Dict[str, str] = {}
    table: Dict[str, set] = {}
    for lemmas in synsets:
        stems = set()
        for w in lemmas:
            w = w.lower()
            if not w.isalpha():
                continue
            if w not in cache:
                cache[w] = stem(w)
            if cache[w] in vocab:
                stems.add(cache[w])
        if len(stems) > 1:
            for s in stems:
                table.setdefault(s, set()).update(stems - {s})
    return {s: tuple(sorted(v)) for s, v in table.items()}


def wordnet_stem_synonyms(vocab: Iterable[str]) -> Dict[str, Tuple[str, ...]]:
    """:func:`stem_synonym_table` over all WordNet synsets with the original Porter (1980) stemmer (LYRL2004)."""
    from nltk.corpus import wordnet
    from nltk.stem.porter import PorterStemmer

    stemmer = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
    synsets = ([lemma.name() for lemma in syn.lemmas()] for syn in wordnet.all_synsets())
    return stem_synonym_table(vocab, synsets, stemmer.stem)


def delete_swap(
    text: str, rng: np.random.Generator, *, p_delete: float = 0.1, swap_ratio: float = 0.1, max_words: int = 300,
) -> str:
    """EDA random deletion + random swap (Wei & Zou, 2019): drop every word with probability ``p_delete`` (at least
    one word is kept), then swap int(swap_ratio * n) random word pairs."""
    words = text.split()[:max_words]
    kept = [w for w, u in zip(words, rng.random(len(words))) if u >= p_delete] or words[:1]
    for _ in range(int(swap_ratio * len(kept))):
        i, j = rng.integers(len(kept), size=2)
        kept[i], kept[j] = kept[j], kept[i]
    return " ".join(kept)


def _segments(text: str, max_words: int, chunk: int = 50) -> List[str]:
    words = text.split()[:max_words]
    out: List[str] = []
    for sent in _SENT_SPLIT.split(" ".join(words)):
        toks = sent.split()
        for start in range(0, len(toks), chunk):
            piece = " ".join(toks[start:start + chunk])
            if piece:
                out.append(piece)
    return out


class BackTranslator:
    """en → pivot → en paraphrasing with two Marian MT models (greedy decoding)."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        forward_model: str = "Helsinki-NLP/opus-mt-en-de",
        backward_model: str = "Helsinki-NLP/opus-mt-de-en",
        batch_size: int = 128,
    ):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.device = device
        self.batch_size = batch_size
        self.fwd_tok = MarianTokenizer.from_pretrained(forward_model)
        self.fwd = MarianMTModel.from_pretrained(forward_model, dtype=dtype).to(device).eval()
        self.bwd_tok = MarianTokenizer.from_pretrained(backward_model)
        self.bwd = MarianMTModel.from_pretrained(backward_model, dtype=dtype).to(device).eval()

    def _translate(self, texts: Sequence[str], tok, model) -> List[str]:
        import torch

        order = np.argsort([len(t) for t in texts])[::-1]
        out: List[str] = [""] * len(texts)
        limit = min(256, model.config.max_position_embeddings)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=limit)
            with torch.no_grad():
                gen = model.generate(**enc.to(self.device), num_beams=1, do_sample=False, max_length=limit)
            for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = t
        return out

    def __call__(self, docs: Sequence[str], *, max_words: int = 200) -> List[str]:
        segs: List[str] = []
        owner: List[int] = []
        for d, text in enumerate(docs):
            for s in _segments(text, max_words):
                segs.append(s)
                owner.append(d)
        pivot = self._translate(segs, self.fwd_tok, self.fwd)
        back = self._translate(pivot, self.bwd_tok, self.bwd)
        parts: List[List[str]] = [[] for _ in docs]
        for d, t in zip(owner, back):
            parts[d].append(t)
        return [" ".join(p) if p else text for p, text in zip(parts, docs)]


def cil_views(
    texts: Sequence[str], *, seed: int, n_views: int = 3, table: Optional[Mapping[str, Sequence[str]]] = None,
    paraphrase: Optional[Callable[[Sequence[str]], List[str]]] = None,
) -> List[List[str]]:
    """``n_views`` (>= 3) CIL views of every text, [text][view]: synonym replacement with rng seeds ``seed`` + 1 and
    ``seed`` + 2, the third view, then (``n_views`` > 3) further synonym-replacement draws with rng seeds ``seed`` + 3,
    ``seed`` + 4, ..., so the first three views do not depend on ``n_views``. Plain text: WordNet synonyms and
    ``paraphrase(texts)`` (back-translation) as the third view; stemmed text: synonyms from ``table``
    (:func:`wordnet_stem_synonyms`) and :func:`delete_swap` with rng seed ``seed`` + 3 as the third view."""
    if n_views < 3:
        raise ValueError(f"n_views={n_views}: datasets carry >= 3 views (model.n_aug_views selects how many are used)")
    if (table is None) == (paraphrase is None):
        raise ValueError("give the paraphraser (plain text) or the stem synonym table (stemmed text)")
    rng1, rng2 = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    sr1 = [synonym_replace(t, rng1, table=table) for t in texts]
    sr2 = [synonym_replace(t, rng2, table=table) for t in texts]
    if table is None:
        third = paraphrase(texts)
    else:
        rng3 = np.random.default_rng(seed + 3)
        third = [delete_swap(t, rng3) for t in texts]
    extra = [[synonym_replace(t, rng, table=table) for t in texts]
             for rng in (np.random.default_rng(seed + 3 + k) for k in range(n_views - 3))]
    return [[a, b, c, *(e[i] for e in extra)] for i, (a, b, c) in enumerate(zip(sr1, sr2, third))]
