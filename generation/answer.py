"""Grounded answer generation with numbered, verifiable citations.

* Context is presented to the LLM as numbered sources ([1], [2], ...),
  and the model is required to cite them inline. The frontend renders
  each [n] as a chip linked to the exact passage, page and document.
* Follow-up questions ("what about the second one?") are rewritten into
  standalone queries before retrieval, using recent conversation turns.
* Without any LLM configured, an extractive fallback picks the most
  query-relevant sentences from the retrieved passages and cites them,
  instead of dumping raw chunks.
"""
from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np

from generation import llm

NOT_FOUND_MESSAGE = (
    "I couldn't find anything in the selected documents that answers this. "
    "Try rephrasing, or select a different document."
)

SYSTEM_PROMPT = """You are a meticulous research assistant answering questions about the user's documents.

Rules:
1. Use ONLY the numbered sources provided. Never use outside knowledge.
2. Cite every factual statement with its source number in square brackets immediately after the claim, e.g. "Parental leave is 18 weeks [2]." Combine as [1][3] when several support it. Only cite numbers that appear in the sources.
3. Start with a direct answer in one or two sentences. Then add supporting detail only if it helps: short bullet points, or a markdown table for comparisons.
4. If the sources do not contain the answer, say so plainly and mention what they do cover. Do not guess, and do not conclude that something is absent or unsupported just because the sources never mention it: say they don't mention it.
5. When sources come from different documents, make clear which document each point comes from.
6. Use **bold** for key terms and numbers. Write math with $...$. No preamble, no restating the question.
7. Figure sources are displayed to the user as images next to your answer. When asked to show or explain a chart or diagram, refer to it by name (e.g. "Figure 1 shows ..."), summarise what the text around it says, and cite it. Never write markdown images or links."""

# The prompt before answer-quality evaluation (kept for the prompt ablation in
# eval/run_answer_eval.py). The eval showed it denied that charts it was given
# existed, wrote broken markdown images, and inferred "not supported" from silence.
SYSTEM_PROMPT_V1 = (
    SYSTEM_PROMPT.split("\n7. Figure")[0]
    .replace(" Do not guess, and do not conclude that something is absent or unsupported just because"
             " the sources never mention it: say they don't mention it.", " Do not guess.")
)

CONDENSE_PROMPT = """Rewrite the user's latest message into a single standalone search query that can be understood without the conversation. Resolve pronouns and references ("it", "that one", "the second") using the conversation. Keep names, numbers and codes exactly. If it is already standalone, return it unchanged. Output only the query."""

_FOLLOWUP = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|him|her|the (first|second|third|last|former|latter)( one)?|above|previous|same)\b"
    r"|^(and|but|also|what about|how about|why|more|elaborate|explain|continue|go on)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Query rewriting
# ---------------------------------------------------------------------------
def needs_condensing(query: str, history: list[dict]) -> bool:
    return bool(history) and (len(query.split()) <= 6 or bool(_FOLLOWUP.search(query)))


def condense_query(query: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone query. Falls back to prefixing
    the previous user question when no LLM is available."""
    if not needs_condensing(query, history):
        return query
    convo = "\n".join(
        f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['content'][:400]}" for h in history[-4:]
    )
    out = llm.complete(
        [
            {"role": "system", "content": CONDENSE_PROMPT},
            {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest message: {query}"},
        ],
        max_tokens=80,
    )
    if out and 3 <= len(out) <= 400:
        return out.strip().strip('"')
    last_user = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
    return f"{last_user} {query}".strip()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_sources(context: list[dict], figures: list[dict]) -> list[dict]:
    """Assign 1-based citation ids. Text passages first, then figures."""
    sources = []
    for item in context:
        sources.append({**item, "source_id": len(sources) + 1})
    for fig in figures:
        sources.append({**fig, "source_id": len(sources) + 1})
    return sources


def _format_sources(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        where = f"{s.get('doc_name', 'document')}, page {s.get('page_number', '?')}"
        if s["modality"] == "text":
            blocks.append(f"[{s['source_id']}] ({where})\n{s['text']}")
        else:
            caption = (s.get("caption_text") or s.get("caption") or "").strip()[:600]
            blocks.append(
                f"[{s['source_id']}] (Figure on {where}; shown to the user as an image)\n"
                f"Text printed around the figure: {caption or '(none)'}"
            )
    return "\n\n".join(blocks)


def build_messages(query: str, sources: list[dict], history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history[-4:]:  # last two exchanges keep follow-ups coherent
        messages.append({"role": h["role"], "content": h["content"][:1200]})
    messages.append(
        {"role": "user", "content": f"Sources:\n\n{_format_sources(sources)}\n\nQuestion: {query}"}
    )
    return messages


# ---------------------------------------------------------------------------
# Extractive fallback (no LLM available)
# ---------------------------------------------------------------------------
def _extractive_answer(query: str, sources: list[dict]) -> str:
    from indexing.bm25 import tokenize
    from indexing.embed_text import embed_passages, embed_text_query
    from ingestion.extract_text import split_sentences

    cands: list[tuple[str, int]] = []
    for s in sources:
        if s["modality"] != "text":
            continue
        for sent in split_sentences(s["text"]):
            if 5 <= len(sent.split()) <= 80:
                cands.append((sent, s["source_id"]))
    if not cands:
        return NOT_FOUND_MESSAGE

    qv = embed_text_query(query)[0]
    sv = embed_passages([c[0] for c in cands])
    q_terms = set(tokenize(query))
    scores = []
    for (sent, _), v in zip(cands, sv):
        overlap = len(q_terms & set(tokenize(sent))) / (len(q_terms) or 1)
        scores.append(float(np.dot(qv, v)) + 0.3 * overlap)

    picked, seen = [], set()
    for i in np.argsort(scores)[::-1]:
        sent, sid = cands[i]
        if sent in seen:
            continue
        seen.add(sent)
        picked.append(f"- {sent} [{sid}]")
        if len(picked) == 4:
            break
    return (
        "**Most relevant passages** (extractive mode: no LLM is configured):\n\n"
        + "\n".join(picked)
        + "\n\n> Add a `GROQ_API_KEY` to `.env` or run Ollama locally for synthesized answers."
    )


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------
def strip_reasoning(tokens: Iterator[str]) -> Iterator[str]:
    """Drop <think>...</think> blocks that reasoning models (DeepSeek-R1,
    Qwen3 via Ollama) emit before the answer, even when the tags are split
    across streamed tokens."""
    buf, inside = "", False
    for tok in tokens:
        buf += tok
        while True:
            if inside:
                end = buf.find("</think>")
                if end == -1:
                    buf = buf[-8:]  # keep a tail in case the tag is split
                    break
                buf, inside = buf[end + 8 :].lstrip(), False
            else:
                start = buf.find("<think>")
                if start == -1:
                    # emit everything except a possible partial "<think" tail
                    cut = max(buf.rfind("<"), 0) if "<" in buf[-7:] else len(buf)
                    if cut:
                        yield buf[:cut]
                    buf = buf[cut:]
                    break
                if start:
                    yield buf[:start]
                buf, inside = buf[start + 7 :], True
    if buf and not inside:
        yield buf


_ALT_CITATION = re.compile(r"【\s*(\d{1,2})[^】]{0,40}】")


def normalize_citations(tokens: Iterator[str]) -> Iterator[str]:
    """Some models (gpt-oss) cite as 【1】 or 【1†L3-L5】 instead of [1].
    Rewrite those to [n] while streaming: text after an unclosed 【 is
    held back until the bracket closes (or is clearly not a citation)."""
    buf = ""
    for tok in tokens:
        buf += tok
        open_at = buf.rfind("【")
        if open_at != -1 and "】" not in buf[open_at:] and len(buf) - open_at < 48:
            ready, buf = buf[:open_at], buf[open_at:]
        else:
            ready, buf = buf, ""
        if ready:
            yield _ALT_CITATION.sub(r"[\1]", ready)
    if buf:
        yield _ALT_CITATION.sub(r"[\1]", buf)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def stream_answer(
    query: str, sources: list[dict], history: list[dict] | None = None
) -> tuple[str, Iterator[str]]:
    """Returns (provider_label, token_iterator)."""
    history = history or []
    if not sources:
        return "guard", iter([NOT_FOUND_MESSAGE])
    result = llm.stream_chat(build_messages(query, sources, history))
    if result is not None:
        provider, tokens = result
        return provider, normalize_citations(strip_reasoning(tokens))

    def gen():
        text = _extractive_answer(query, sources)
        for piece in re.split(r"(\s+)", text):
            yield piece

    return "extractive", gen()


def generate_answer(query: str, sources: list[dict], history: list[dict] | None = None) -> tuple[str, str]:
    """Non-streaming convenience wrapper: (answer, provider_label)."""
    provider, tokens = stream_answer(query, sources, history)
    return "".join(tokens), provider
