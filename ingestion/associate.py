"""Attach descriptive text to each extracted figure.

The LLM never sees pixels, so a figure is only as useful as the text
attached to it. For each figure we collect, from the same page:
  1. explicit caption sentences ("Figure 2: ...", "Fig. 3 ...", "Table 1 ...")
  2. sentences that reference figures/charts/tables
  3. the rest of the page text, as context
capped at ~1500 characters, captions first. This text is used both to
score figure relevance (cross-encoder) and to describe the figure to
the LLM.
"""
from __future__ import annotations

import re

from ingestion.extract_text import split_sentences

CAPTION_START = re.compile(r"^(figure|fig\.?|table|chart|diagram)\s*\d+\s*[:.\-]", re.IGNORECASE)
MENTION = re.compile(r"\b(figure|fig\.?|table|chart|diagram|graph|plot)\b", re.IGNORECASE)
MAX_CAPTION_CHARS = 1500


def associate_captions(chunks: list[dict], figures: list[dict]) -> list[dict]:
    by_page: dict[int, list[str]] = {}
    for c in chunks:
        by_page.setdefault(c["page_number"], []).append(c["text"])

    for fig in figures:
        sentences: list[str] = []
        for text in by_page.get(fig["page_number"], []):
            for s in split_sentences(text):
                if s not in sentences:
                    sentences.append(s)
        captions = [s for s in sentences if CAPTION_START.search(s)]
        mentions = [s for s in sentences if s not in captions and MENTION.search(s)]
        rest = [s for s in sentences if s not in captions and s not in mentions]
        fig["caption"] = captions[0] if captions else ""
        fig["caption_text"] = " ".join(captions + mentions + rest)[:MAX_CAPTION_CHARS]
    return figures
