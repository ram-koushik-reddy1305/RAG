"""Page-aware, sentence-aware PDF text extraction and chunking.

Design notes
------------
* **Single pass, PyMuPDF.** The previous implementation opened the PDF
  twice with pdfplumber (once to count characters, once to chunk).
  PyMuPDF's text extraction is roughly an order of magnitude faster and
  we now get the scanned-document character count from the same pass.
* **Sentence-aware chunks.** Chunks are packed from whole sentences up
  to a word budget instead of cutting mid-sentence at a fixed word
  count. Cutting mid-sentence produces chunks whose embeddings straddle
  two ideas and whose cross-encoder scores are noisy.
* **Overlap within a page only.** The last sentence(s) of a chunk are
  carried into the next chunk so a fact spanning a boundary is retrievable
  from either side. Overlap is never carried across a page boundary so
  page_number attribution (used for citations and figure-caption
  association) stays exact.
"""
from __future__ import annotations

import re

import fitz  # PyMuPDF

# Split after ., !, ? (optionally followed by a closing quote/bracket)
# when the next token starts like a new sentence.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[•\-])")


def _clean_page_text(text: str) -> str:
    """De-hyphenate words broken across lines and collapse whitespace."""
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Newlines that end a short heading-like
    line are treated as sentence boundaries too, so headings don't get
    glued onto the first sentence of the following paragraph."""
    pieces: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        pieces.append(line)

    # Re-join lines that are simply wrapped mid-sentence.
    paragraphs: list[str] = []
    buf = ""
    for line in pieces:
        if not buf:
            buf = line
            continue
        ends_sentence = buf.endswith((".", "!", "?", ":", ";"))
        looks_like_heading = len(buf.split()) <= 8 and not buf.endswith((",",))
        if ends_sentence or looks_like_heading or line.startswith(("•", "- ", "* ")):
            paragraphs.append(buf)
            buf = line
        else:
            buf = f"{buf} {line}"
    if buf:
        paragraphs.append(buf)

    sentences: list[str] = []
    for para in paragraphs:
        sentences.extend(s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip())
    return sentences


def extract_pdf(
    pdf_path: str,
    words_per_chunk: int = 180,
    overlap_sentences: int = 1,
    max_pages: int = 100,
) -> tuple[list[dict], int]:
    """Extract chunks and the total character count in a single pass.

    Returns (chunks, char_count). Each chunk dict has:
        chunk_id, text, page_number (1-indexed), chunk_index
    """
    chunks: list[dict] = []
    total_chars = 0

    with fitz.open(pdf_path) as doc:
        n_pages = min(len(doc), max_pages)
        for page_index in range(n_pages):
            page_number = page_index + 1
            raw = doc[page_index].get_text("text") or ""
            total_chars += len(raw.strip())
            page_text = _clean_page_text(raw)
            if not page_text:
                continue

            sentences = split_sentences(page_text)
            buf: list[str] = []
            buf_words = 0

            def flush(carry: bool) -> None:
                nonlocal buf, buf_words
                if not buf:
                    return
                chunks.append(
                    {
                        "chunk_id": f"chunk_{len(chunks) + 1}",
                        "chunk_index": len(chunks),
                        "text": " ".join(buf),
                        "page_number": page_number,
                    }
                )
                if carry and overlap_sentences > 0:
                    buf = buf[-overlap_sentences:]
                    buf_words = sum(len(s.split()) for s in buf)
                else:
                    buf, buf_words = [], 0

            for sent in sentences:
                n = len(sent.split())
                # A single very long "sentence" (tables, run-on text) is
                # hard-split so no chunk blows far past the budget.
                if n > words_per_chunk * 1.5:
                    flush(carry=False)
                    words = sent.split()
                    for i in range(0, len(words), words_per_chunk):
                        buf = [" ".join(words[i : i + words_per_chunk])]
                        buf_words = len(buf[0].split())
                        flush(carry=False)
                    continue
                if buf_words + n > words_per_chunk and buf_words > 0:
                    flush(carry=True)
                    # Don't let the overlap alone start a chunk that is
                    # already over budget.
                    if buf_words + n > words_per_chunk:
                        buf, buf_words = [], 0
                buf.append(sent)
                buf_words += n
            flush(carry=False)

    return chunks, total_chars


# ---------------------------------------------------------------------------
# Backwards-compatible wrappers (used by eval scripts and older callers)
# ---------------------------------------------------------------------------
def extract_text_from_pdf(
    pdf_path: str,
    words_per_chunk: int = 180,
    overlap_words: int | None = None,  # kept for signature compatibility
    max_pages: int = 100,
) -> list[dict]:
    chunks, _ = extract_pdf(pdf_path, words_per_chunk=words_per_chunk, max_pages=max_pages)
    return chunks


def total_extracted_char_count(pdf_path: str, max_pages: int = 100) -> int:
    total = 0
    with fitz.open(pdf_path) as doc:
        for page in list(doc)[:max_pages]:
            total += len((page.get_text("text") or "").strip())
    return total
