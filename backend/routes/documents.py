"""Document upload, listing and deletion (PDFs and images)."""
from __future__ import annotations

import base64
import os
import re
import shutil
import tempfile
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from backend.config import FIGURES_ROOT, SAMPLES_DIR
from backend.demo import charge, check_doc_count, require_owner, visitor_id
from backend.schemas import DocumentInfo, DocumentListResponse, UploadResponse
from backend.session_store import add_document, get_session, list_documents, remove_document
from indexing.bm25 import BM25Index
from indexing.embed_images import embed_and_index_images
from indexing.embed_text import embed_and_index_text
from ingestion.associate import associate_captions
from ingestion.extract_figures import extract_figures_from_pdf
from ingestion.extract_text import extract_pdf

router = APIRouter()

MAX_PAGES = int(os.environ.get("MAX_PAGES", "300"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))
MIN_TEXT_CHARS_FOR_VALID_DOC = 200
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"}


def _safe_filename(name: str) -> str:
    name = os.path.basename((name or "").replace("\\", "/"))
    name = re.sub(r"[^\w.\- ()]+", "_", name).strip(" .")
    return name or "upload"


def _describe_image(path: str) -> str:
    """Best-effort OCR + description of an uploaded image with a Groq
    vision model, so image documents become searchable by their content.
    Returns "" when no key is configured or the call fails."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    if not key or key == "your_groq_api_key_here":
        return ""
    try:
        from PIL import Image
        import io

        img = Image.open(path).convert("RGB")
        img.thumbnail((1024, 1024))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        from generation.llm import _groq

        out = _groq().chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image for a search index. Transcribe all visible text verbatim, then describe charts (axes, values, trends), diagrams (components and connections) or scenes. Plain prose, no preamble."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
        )
        return (out.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"[upload] image description skipped: {e}")
        return ""


def _process_pdf(session_id: str, filename: str, path: str) -> UploadResponse:
    t0 = time.perf_counter()
    chunks, char_count = extract_pdf(path, max_pages=MAX_PAGES)
    import fitz

    with fitz.open(path) as d:
        pages = min(len(d), MAX_PAGES)
    figures_dir = os.path.join(FIGURES_ROOT, session_id, filename)
    figures = extract_figures_from_pdf(path, figures_dir, max_pages=MAX_PAGES)
    figures = associate_captions(chunks, figures)
    for item in chunks + figures:
        item["doc_name"] = filename

    text_index, text_meta = embed_and_index_text(chunks)
    image_index, image_meta = embed_and_index_images(figures)
    scanned = char_count < MIN_TEXT_CHARS_FOR_VALID_DOC
    add_document(session_id, filename, {
        "kind": "pdf",
        "text_index": text_index,
        "text_meta": text_meta,
        "bm25": BM25Index([c["text"] for c in text_meta]) if text_meta else None,
        "image_index": image_index,
        "image_meta": image_meta,
        "scanned_warning": scanned,
        "stats": {"pages": pages, "chars": char_count},
    })
    return UploadResponse(
        doc_name=filename, kind="pdf", pages=pages, chunk_count=len(text_meta),
        figure_count=len(image_meta), has_text=bool(text_meta), scanned_warning=scanned,
        ingest_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def _process_image(session_id: str, filename: str, path: str) -> UploadResponse:
    t0 = time.perf_counter()
    figures_dir = os.path.join(FIGURES_ROOT, session_id, filename)
    os.makedirs(figures_dir, exist_ok=True)
    target = os.path.join(figures_dir, filename)
    shutil.copyfile(path, target)

    description = _describe_image(target)
    chunks = []
    if description:
        chunks = [{
            "chunk_id": "chunk_1", "chunk_index": 0, "page_number": 1, "doc_name": filename,
            "text": f"Image '{filename}': {description}",
        }]
    figure = {
        "figure_id": "figure_1", "image_path": target, "page_number": 1, "doc_name": filename,
        "caption": f"Uploaded image: {filename}", "caption_text": description, "source": "upload",
    }
    text_index, text_meta = embed_and_index_text(chunks)
    image_index, image_meta = embed_and_index_images([figure])
    add_document(session_id, filename, {
        "kind": "image",
        "text_index": text_index,
        "text_meta": text_meta,
        "bm25": BM25Index([c["text"] for c in text_meta]) if text_meta else None,
        "image_index": image_index,
        "image_meta": image_meta,
        "scanned_warning": False,
        "stats": {"pages": 1},
    })
    return UploadResponse(
        doc_name=filename, kind="image", pages=1, chunk_count=len(text_meta), figure_count=len(image_meta),
        has_text=bool(text_meta), ingest_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def process_single_file(session_id: str, file: UploadFile) -> UploadResponse:
    filename = _safe_filename(file.filename or "upload")
    ext = os.path.splitext(filename)[1].lower()
    if ext != ".pdf" and ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Upload PDFs or images (PNG, JPG, WEBP, ...).")

    tmp = tempfile.mkdtemp(prefix="mmrag_")
    path = os.path.join(tmp, filename)
    try:
        size = 0
        with open(path, "wb") as f:
            while block := file.file.read(1 << 20):
                size += len(block)
                if size > MAX_UPLOAD_MB << 20:
                    raise HTTPException(413, f"{filename} is larger than {MAX_UPLOAD_MB} MB.")
                f.write(block)
        if ext == ".pdf":
            return _process_pdf(session_id, filename, path)
        return _process_image(session_id, filename, path)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, f"Could not process {filename}: {e}") from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@router.post("/upload", response_model=list[UploadResponse])
def upload_documents(request: Request, session_id: str = Form(...), files: list[UploadFile] = File(...),
                     owner: str = Depends(visitor_id)):
    require_owner(session_id, owner)
    if not files:
        raise HTTPException(400, "No files uploaded.")
    check_doc_count(len(get_session(session_id)), len(files))
    charge(request, owner, "upload", len(files))
    return [process_single_file(session_id, f) for f in files]


def sample_files() -> list[str]:
    if not os.path.isdir(SAMPLES_DIR):
        return []
    return sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith(".pdf"))


@router.get("/samples")
def list_samples():
    """Sample PDFs a visitor can load with one click (the evaluation benchmark)."""
    return sample_files()


@router.post("/samples", response_model=list[UploadResponse])
def load_samples(session_id: str = Form(...), owner: str = Depends(visitor_id)):
    require_owner(session_id, owner)
    names = [n for n in sample_files() if n not in get_session(session_id)]
    if not names:
        raise HTTPException(404, "No sample documents available.")
    check_doc_count(len(get_session(session_id)), len(names))
    return [_process_pdf(session_id, n, os.path.join(SAMPLES_DIR, n)) for n in names]


@router.get("", response_model=DocumentListResponse)
def get_documents(session_id: str, owner: str = Depends(visitor_id)):
    require_owner(session_id, owner)
    return DocumentListResponse(
        session_id=session_id, documents=[DocumentInfo(**d) for d in list_documents(session_id)]
    )


@router.delete("/{doc_name}")
def delete_document(doc_name: str, session_id: str, owner: str = Depends(visitor_id)):
    require_owner(session_id, owner)
    if doc_name not in get_session(session_id):
        raise HTTPException(404, f"{doc_name} not found in this session.")
    remove_document(session_id, doc_name)
    return {"removed": doc_name}
