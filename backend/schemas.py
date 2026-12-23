from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    doc_name: str
    kind: str = "pdf"
    pages: int | None = None
    chunk_count: int
    figure_count: int
    has_text: bool  # False signals a scanned/low-text PDF
    scanned_warning: bool = False
    ingest_ms: float = 0.0


class DocumentInfo(BaseModel):
    doc_name: str
    scanned_warning: bool = False
    kind: str = "pdf"
    pages: int | None = None
    chunk_count: int = 0
    figure_count: int = 0


class DocumentListResponse(BaseModel):
    session_id: str
    documents: list[DocumentInfo]


class AskRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=1, max_length=4000)
    selected_docs: list[str]


class Source(BaseModel):
    id: int
    doc_name: str
    page_number: int | None = None
    modality: str
    text: str | None = None
    caption: str | None = None
    figure_url: str | None = None
    relevance: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    figure_urls: list[str]
    guarded: bool
    error: str | None = None
    routed_docs: list[str]
    selected_docs: list[str]
    standalone_query: str | None = None
    provider: str | None = None
    timings: dict[str, float] = {}
