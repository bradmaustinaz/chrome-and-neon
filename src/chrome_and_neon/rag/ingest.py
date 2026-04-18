"""The ingest pipeline: PDF → chunks → embeddings → Chroma upsert.

Chunk IDs are deterministic `sha256(book|page|chunk_idx_in_page)[:16]`,
so re-ingesting the same book is idempotent (upsert replaces same-ID
rows). `replace=True` drops all chunks for the book before ingesting —
useful when the PDF content changed and you want to flush stale rows.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel

from chrome_and_neon.rag.chunker import chunk_pdf
from chrome_and_neon.rag.embedder import Embedder
from chrome_and_neon.rag.store import RulebookStore

__all__ = ["ChunkMetadata", "ChunkType", "IngestReport", "ingest_pdf"]

ChunkType = Literal["rules", "lore", "adventure", "npc_dossier", "solo_rules"]


class ChunkMetadata(TypedDict):
    """Shape of the metadata dict stored alongside every Chroma chunk."""

    book: str
    page: int
    section: str
    chunk_type: ChunkType
    source_path: str


class IngestReport(BaseModel):
    """Summary returned by `ingest_pdf`."""

    book: str
    chunks_upserted: int
    pages: int
    elapsed_s: float


def _chunk_id(book: str, page: int, chunk_idx_in_page: int) -> str:
    key = f"{book}|{page}|{chunk_idx_in_page}".encode()
    return hashlib.sha256(key).hexdigest()[:16]


def ingest_pdf(
    pdf_path: Path,
    *,
    book: str,
    chunk_type: ChunkType,
    embedder: Embedder,
    store: RulebookStore,
    replace: bool = False,
) -> IngestReport:
    """Chunk → embed → upsert one PDF into the rulebook store.

    Args:
        pdf_path: Local PDF path; must exist.
        book: Label preserved on every chunk's metadata. Also used as the
            delete key when `replace=True`.
        chunk_type: One of the five `ChunkType` literals.
        embedder: Any `Embedder` (production `OllamaEmbedder` or test stub).
        store: A `RulebookStore` instance.
        replace: If True, delete all existing chunks with `metadata.book == book`
            before ingesting.

    Returns:
        `IngestReport` with counts and elapsed time.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    start = time.monotonic()

    if replace:
        store.delete_by_book(book)

    raw_chunks = chunk_pdf(pdf_path)
    if not raw_chunks:
        return IngestReport(
            book=book,
            chunks_upserted=0,
            pages=0,
            elapsed_s=time.monotonic() - start,
        )

    pages = len({c.page for c in raw_chunks})
    ids = [_chunk_id(book, c.page, c.chunk_index_in_page) for c in raw_chunks]
    texts = [c.text for c in raw_chunks]
    metadatas: list[ChunkMetadata] = [
        ChunkMetadata(
            book=book,
            page=c.page,
            section=c.section,
            chunk_type=chunk_type,
            source_path=str(pdf_path),
        )
        for c in raw_chunks
    ]

    vectors = embedder.embed_batch(texts)
    store.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)

    return IngestReport(
        book=book,
        chunks_upserted=len(raw_chunks),
        pages=pages,
        elapsed_s=time.monotonic() - start,
    )
