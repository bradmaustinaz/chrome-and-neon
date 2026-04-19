"""The ingest pipeline: PDF → chunks → embeddings → Chroma upsert.

Chunk IDs are deterministic `sha256(book|page|chunk_idx_in_page)[:16]`,
so re-ingesting the same book is idempotent (upsert replaces same-ID
rows). `replace=True` drops all chunks for the book before ingesting —
useful when the PDF content changed and you want to flush stale rows.

File-hash short-circuit: every chunk carries a `file_hash` in its
metadata (sha256 of the PDF bytes, first 16 hex chars). On re-ingest,
we compare the current PDF's hash against what's already stored for
the book — matching means skip entirely, differing means abort with
an error pointing at `--replace`. Prevents silent re-work on unchanged
PDFs and silent clobbering of a different version.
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

__all__ = [
    "BookContentChangedError",
    "ChunkMetadata",
    "ChunkType",
    "IngestReport",
    "ingest_pdf",
]

ChunkType = Literal["rules", "lore", "adventure", "npc_dossier", "solo_rules"]


class ChunkMetadata(TypedDict):
    """Shape of the metadata dict stored alongside every Chroma chunk."""

    book: str
    page: int
    section: str
    chunk_type: ChunkType
    source_path: str
    file_hash: str


class IngestReport(BaseModel):
    """Summary returned by `ingest_pdf`."""

    book: str
    chunks_upserted: int
    pages: int
    elapsed_s: float
    skipped: bool = False


class BookContentChangedError(Exception):
    """Raised when a PDF's hash differs from what's already ingested.

    Prevents accidental clobbering of one version with another. Pass
    `replace=True` (CLI: `--replace`) to explicitly overwrite.
    """


def _chunk_id(book: str, page: int, chunk_idx_in_page: int) -> str:
    key = f"{book}|{page}|{chunk_idx_in_page}".encode()
    return hashlib.sha256(key).hexdigest()[:16]


def _file_hash(pdf_path: Path) -> str:
    """sha256 of the PDF bytes, first 16 hex chars. Short but collision-safe
    for a rulebook library measured in tens of files."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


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
            delete key when `replace=True` and as the hash-lookup key.
        chunk_type: One of the five `ChunkType` literals.
        embedder: Any `Embedder` (production `OllamaEmbedder` or test stub).
        store: A `RulebookStore` instance.
        replace: If True, delete all existing chunks with `metadata.book == book`
            before ingesting AND skip the file-hash check (authoritative
            "yes overwrite this"). If False (default), compare the current
            PDF's hash to what's stored — matching → skipped, differing →
            raise `BookContentChangedError`.

    Returns:
        `IngestReport` with counts and elapsed time. `skipped=True` means
        the book was already ingested from the same file and no work was done.

    Raises:
        FileNotFoundError: `pdf_path` does not exist.
        BookContentChangedError: `replace=False` and the stored hash for
            `book` differs from the current PDF's hash.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    start = time.monotonic()
    current_hash = _file_hash(pdf_path)

    if replace:
        store.delete_by_book(book)
    else:
        stored_hash = store.get_book_file_hash(book)
        if stored_hash is not None:
            if stored_hash == current_hash:
                # Same PDF, nothing to do.
                return IngestReport(
                    book=book,
                    chunks_upserted=0,
                    pages=0,
                    elapsed_s=time.monotonic() - start,
                    skipped=True,
                )
            raise BookContentChangedError(
                f"Book {book!r} was ingested from a PDF with hash "
                f"{stored_hash!r}; current file is {current_hash!r}. "
                f"Pass --replace to overwrite."
            )
        # stored_hash is None: either new book or legacy chunks without hash.
        # Either way, proceed with ingest (and stamp the hash on the new chunks).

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
            file_hash=current_hash,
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
