"""Dependency-free Okapi BM25 lexical index.

Why BM25 alongside dense vectors: small bi-encoders are good at
paraphrase ("how long is parental leave" -> "18 weeks of leave for new
parents") but routinely miss exact tokens that carry the whole meaning
of a query -- error codes (E07), part numbers, acronyms, people's names,
numeric values. BM25 catches those. Hybrid (BM25 + dense, fused with
RRF) is consistently better than either alone; see eval/results.md.

The index is a plain Python object (term -> postings, doc lengths), so
it pickles alongside the FAISS metadata with no extra dependency.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# A short English stopword list. Kept small on purpose: aggressive
# stopwording hurts queries like "what is it".
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its
    of on or that the their there these this those to was were what when where
    which who why will with you your do does did can could should would about
    me my we our they them he she his her than then so such""".split()
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    out = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        # Light plural stemming: "policies" -> "policy", "zones" -> "zone".
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings.setdefault(term, []).append((doc_id, tf))
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            term: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Returns [(doc_id, score), ...] best-first, only docs with score > 0."""
        if not self.n_docs:
            return []
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_id, tf in plist:
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
