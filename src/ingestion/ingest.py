"""
ingest.py
─────────
Financial document ingestion pipeline.

Workflow
────────
1. Load a PDF / TXT / DOCX financial document
2. Clean & chunk the text (with overlap)
3. Embed each chunk via Sentence-Transformers
4. Upsert vectors + metadata into Endee

Supported document types
────────────────────────
* Annual reports / 10-K filings (PDF)
* Earnings call transcripts (TXT / PDF)
* Loan agreements / term sheets (PDF / DOCX)
* RBI / SEBI regulatory circulars (PDF / TXT)
* Any plain-text financial narrative
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
logger = logging.getLogger(__name__)

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", 64))
DEFAULT_INDEX = "finsight_docs"


# ──────────────────────────────────────────────────────────────────────────────
# Text extraction helpers
# ──────────────────────────────────────────────────────────────────────────────

def _extract_pdf(path: Path) -> str:
    """Extract raw text from a PDF using pdfplumber (best for financial tables)."""
    try:
        import pdfplumber

        pages: list[str] = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                txt = page.extract_text()
                if txt:
                    pages.append(txt)
        return "\n".join(pages)
    except ImportError:
        import PyPDF2  # fallback

        text_parts: list[str] = []
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)


def _extract_docx(path: Path) -> str:
    from docx import Document

    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_text(path: Path) -> str:
    """Dispatch to the correct extractor based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in {".docx", ".doc"}:
        return _extract_docx(path)
    if suffix in {".txt", ".md"}:
        return _extract_txt(path)
    raise ValueError(f"Unsupported file type: {suffix}")


# ──────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ──────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Basic cleanup for financial documents."""
    # Collapse excessive whitespace / page breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    # Remove common PDF artefacts
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────────────────────────────────────

def _word_chunks(text: str, size: int, overlap: int) -> Iterator[str]:
    words = text.split()
    start = 0
    while start < len(words):
        chunk = " ".join(words[start : start + size])
        if chunk.strip():
            yield chunk
        start += size - overlap


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    return list(_word_chunks(text, chunk_size, overlap))


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def ingest_document(
    file_path: str | Path,
    doc_type: str = "general",
    index_name: str = DEFAULT_INDEX,
    metadata_extra: dict | None = None,
) -> int:
    """
    Full ingestion pipeline for a single financial document.

    Parameters
    ----------
    file_path      : path to the document
    doc_type       : label – e.g. "annual_report", "earnings_call",
                     "loan_agreement", "rbi_circular"
    index_name     : Endee index to upsert into
    metadata_extra : additional key/value pairs stored with each chunk

    Returns
    -------
    int  – number of chunks ingested
    """
    from src.utils.embedder import get_embedder
    from src.utils.endee_client import EndeeClient

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    logger.info("Ingesting '%s' (type=%s)", path.name, doc_type)

    # 1. Extract & clean
    raw = extract_text(path)
    text = clean_text(raw)
    logger.info("Extracted %d characters", len(text))

    # 2. Chunk
    chunks = chunk_text(text)
    logger.info("Split into %d chunks", len(chunks))

    # 3. Embed
    embedder = get_embedder()
    vectors_raw = embedder.embed_batch(chunks)

    # 4. Build Endee payload
    doc_id = hashlib.md5(path.name.encode()).hexdigest()[:8]
    records = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors_raw)):
        record_id = f"{doc_id}_chunk_{i:05d}"
        meta = {
            "text": chunk,
            "source": path.name,
            "doc_type": doc_type,
            "chunk_index": i,
            "total_chunks": len(chunks),
        }
        if metadata_extra:
            meta.update(metadata_extra)
        records.append({"id": record_id, "vector": vec, "metadata": meta})

    # 5. Ensure index exists
    client = EndeeClient()
    if not client.index_exists(index_name):
        client.create_index(index_name, dim=embedder.dim, distance="cosine")

    # 6. Upsert in batches of 256
    batch_size = 256
    for start in tqdm(range(0, len(records), batch_size), desc="Upserting to Endee"):
        client.upsert(index_name, records[start : start + batch_size])

    logger.info("Ingestion complete – %d vectors stored in index '%s'", len(records), index_name)
    return len(records)


def ingest_directory(
    dir_path: str | Path,
    doc_type: str = "general",
    index_name: str = DEFAULT_INDEX,
) -> dict[str, int]:
    """Ingest all supported documents in a directory."""
    dir_path = Path(dir_path)
    supported = {".pdf", ".txt", ".docx", ".md"}
    results: dict[str, int] = {}

    for f in dir_path.iterdir():
        if f.suffix.lower() in supported:
            try:
                n = ingest_document(f, doc_type=doc_type, index_name=index_name)
                results[f.name] = n
            except Exception as exc:
                logger.error("Failed to ingest '%s': %s", f.name, exc)
                results[f.name] = 0

    return results
