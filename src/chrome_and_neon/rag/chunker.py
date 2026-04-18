"""PDF parsing + chunking.

Uses `unstructured.partition.pdf.partition_pdf` to get typed elements
(Title / NarrativeText / ListItem / Table / ...), then groups them into
approximate-token-sized chunks within each page. Headings are tracked
across pages so a chunk on page 48 knows it's still inside "Combat".

`partition_pdf` is lazy-imported via `_load_partition_pdf()` so tests
can monkeypatch it without installing `unstructured`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["RawChunk", "chunk_pdf"]


@dataclass(frozen=True)
class RawChunk:
    """One pre-embedding chunk of text from a PDF."""

    text: str
    page: int
    section: str
    chunk_index_in_page: int


def _load_partition_pdf() -> Callable[..., list[Any]]:
    """Indirection point so tests can swap in a fake `partition_pdf`."""
    from unstructured.partition.pdf import partition_pdf

    return partition_pdf


def _element_fields(el: Any) -> tuple[str, str, int]:
    """Extract (text, category, page_number) from an unstructured Element.

    Both `.category` and `.metadata.category` get checked — different
    element subclasses expose one or the other.
    """
    text = getattr(el, "text", "") or ""
    category = getattr(el, "category", None)
    if not category:
        category = getattr(getattr(el, "metadata", None), "category", None) or ""
    page = getattr(getattr(el, "metadata", None), "page_number", None) or 1
    return text, str(category), int(page)


def _approx_tokens(text: str) -> int:
    """Rough English token count — ~4 chars per token."""
    return max(1, len(text) // 4)


def chunk_pdf(
    pdf_path: Path,
    *,
    max_tokens: int = 800,
    overlap: int = 100,
) -> list[RawChunk]:
    """Parse + chunk a PDF. Chunks do not span pages.

    Args:
        pdf_path: Path to a local PDF file.
        max_tokens: Approx target chunk size (in ~4-char tokens).
        overlap: Approx tokens of tail text carried into the next chunk
            for cross-chunk context. Set to 0 to disable.

    Returns:
        List of `RawChunk` in document order.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    partition_pdf = _load_partition_pdf()
    elements = partition_pdf(filename=str(pdf_path), strategy="fast")

    # Group elements by page, preserving order within a page.
    by_page: dict[int, list[Any]] = {}
    for el in elements:
        _, _, page = _element_fields(el)
        by_page.setdefault(page, []).append(el)

    chunks: list[RawChunk] = []
    current_section = ""  # persists across pages

    def _flush(
        buffer: list[str],
        page: int,
        section: str,
        chunk_idx: int,
    ) -> RawChunk | None:
        if not buffer:
            return None
        joined = "\n".join(buffer).strip()
        if not joined:
            return None
        return RawChunk(text=joined, page=page, section=section, chunk_index_in_page=chunk_idx)

    for page in sorted(by_page.keys()):
        buffer: list[str] = []
        buffer_tokens = 0
        chunk_idx = 0

        for el in by_page[page]:
            text, category, _ = _element_fields(el)
            if not text.strip():
                continue

            if category == "Title":
                # Flush pending body (keeping current section), then update section.
                flushed = _flush(buffer, page, current_section, chunk_idx)
                if flushed is not None:
                    chunks.append(flushed)
                    chunk_idx += 1
                buffer = []
                buffer_tokens = 0
                current_section = text.strip()
                continue

            tokens = _approx_tokens(text)
            if buffer_tokens + tokens > max_tokens and buffer:
                flushed = _flush(buffer, page, current_section, chunk_idx)
                if flushed is not None:
                    chunks.append(flushed)
                    chunk_idx += 1
                # Overlap: carry the last `overlap` tokens' worth of the flushed text.
                if overlap > 0 and flushed is not None:
                    overlap_chars = overlap * 4
                    tail = flushed.text[-overlap_chars:]
                    buffer = [tail]
                    buffer_tokens = _approx_tokens(tail)
                else:
                    buffer = []
                    buffer_tokens = 0

            buffer.append(text)
            buffer_tokens += tokens

        flushed = _flush(buffer, page, current_section, chunk_idx)
        if flushed is not None:
            chunks.append(flushed)

    return chunks
