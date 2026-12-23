"""Reciprocal Rank Fusion.

RRF merges ranked lists by rank position rather than raw score, which
sidesteps the fact that BM25 scores, cosine similarities and CLIP
similarities live on incomparable scales:

    rrf(d) = sum over lists L containing d of 1 / (k + rank_L(d))
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence

RRF_K = 60  # standard default from Cormack et al. (2009)


def rrf(ranked_lists: Sequence[Sequence[Hashable]], k: int = RRF_K) -> dict[Hashable, float]:
    """Fuse any number of best-first key lists. Returns {key: rrf_score}."""
    scores: dict[Hashable, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores
