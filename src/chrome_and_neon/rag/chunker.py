"""PDF parsing + chunking via marker-pdf.

`marker-pdf` runs a layout-detection + OCR pipeline to produce a structured
JSON tree: pages → typed blocks (Text, SectionHeader, Table, ListGroup, ...)
with reading order preserved and cross-page section ancestry tracked by
`section_hierarchy`. That fixes the garbled multi-column / rotated text
output the old `unstructured[pdf]` `strategy="fast"` path produced on
layout-heavy rulebooks (Hardened Mooks, Night City 2045, etc.).

We keep `chunk_pdf`'s signature and `RawChunk` shape stable — callers
(`ingest.py`, tests) don't need to change. The marker converter loads
~1GB of ML models on first run; for tests, `_load_marker_converter`
is the monkeypatch seam.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

__all__ = ["RawChunk", "chunk_pdf"]


# Block types whose text gets emitted into chunks. Layout-only blocks
# (Page, PageHeader, PageFooter, Picture, Figure) are dropped.
_CONTENT_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "Text",
        "Caption",
        "ListGroup",
        "ListItem",
        "Table",
        "TableCell",
        "TableOfContents",
        "Code",
        "Equation",
        "Form",
        "Handwriting",
        "TextInlineMath",
    }
)

# Strip any `<tag ...>` or `</tag>` leaving inner text.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Collapse HTML entities we actually see from marker output.
_HTML_ENTITIES = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#39;": "'",
    "&nbsp;": " ",
}


@dataclass(frozen=True)
class RawChunk:
    """One pre-embedding chunk of text from a PDF."""

    text: str
    page: int
    section: str
    chunk_index_in_page: int


def _load_marker_converter() -> Callable[[str], Any]:
    """Return a ready-to-call PdfConverter. Models load eagerly on first call.

    Indirection point so tests can swap in a fake converter without
    instantiating marker's ML stack.
    """
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict

    converter = PdfConverter(
        artifact_dict=create_model_dict(),
        renderer="marker.renderers.json.JSONRenderer",
    )
    # PdfConverter is callable via __call__(filepath); mypy can't see that
    # through marker's untyped surface, hence the cast.
    return cast(Callable[[str], Any], converter)


def _html_to_text(html: str) -> str:
    """Strip HTML tags and decode the handful of entities marker emits."""
    if not html:
        return ""
    text = _HTML_TAG_RE.sub("", html)
    for entity, replacement in _HTML_ENTITIES.items():
        text = text.replace(entity, replacement)
    return text.strip()


def _approx_tokens(text: str) -> int:
    """Rough English token count — ~4 chars per token."""
    return max(1, len(text) // 4)


def _page_number_from_id(block_id: str | None) -> int:
    """Extract the 1-indexed page number from a marker block id like '/page/3/...'."""
    if not block_id:
        return 1
    parts = block_id.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "page":
        try:
            return int(parts[1]) + 1
        except ValueError:
            return 1
    return 1


def _block_attrs(block: Any) -> tuple[str, str, dict[int, str] | None, str]:
    """Pull (block_type, html, section_hierarchy, id) out of a marker block.

    Marker blocks are pydantic models, but tests use plain stand-in objects —
    so read via getattr for structural compatibility.
    """
    return (
        str(getattr(block, "block_type", "") or ""),
        str(getattr(block, "html", "") or ""),
        getattr(block, "section_hierarchy", None),
        str(getattr(block, "id", "") or ""),
    )


def _index_headers(pages: list[Any]) -> dict[str, str]:
    """Build a global {header_block_id → header_plain_text} lookup.

    `section_hierarchy` on any block cites header block ids that may live on
    another page — flatten every header first so we can resolve cross-page.
    """
    headers: dict[str, str] = {}
    for page in pages:
        for block in getattr(page, "children", None) or []:
            btype, html, _, block_id = _block_attrs(block)
            if btype == "SectionHeader" and block_id:
                headers[block_id] = _html_to_text(html)
    return headers


def _resolve_section(
    section_hierarchy: dict[int, str] | None,
    headers: dict[str, str],
    fallback: str,
) -> str:
    """Return the deepest section label for a block, or `fallback` if absent."""
    if not section_hierarchy:
        return fallback
    deepest_level = max(section_hierarchy.keys())
    header_id = section_hierarchy[deepest_level]
    return headers.get(header_id, fallback)


def chunk_pdf(
    pdf_path: Path,
    *,
    max_tokens: int = 300,
    overlap: int = 50,
) -> list[RawChunk]:
    """Parse + chunk a PDF. Chunks do not span pages.

    Args:
        pdf_path: Path to a local PDF file.
        max_tokens: Approx target chunk size (in ~4-char tokens). Default 300
            is conservative for BERT-class embedders like `mxbai-embed-large`
            (512-token hard cap). Our estimate undercounts on dense prose,
            so we leave a safety margin — a chunk of "~300 tokens" by our
            estimate may be ~400 real tokens after the embedder's tokenizer.
        overlap: Approx tokens of tail text carried into the next chunk
            for cross-chunk context. Set to 0 to disable.

    Returns:
        List of `RawChunk` in document order.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    converter = _load_marker_converter()
    rendered = converter(str(pdf_path))

    pages: list[Any] = list(getattr(rendered, "children", None) or [])
    headers = _index_headers(pages)

    chunks: list[RawChunk] = []

    for page in pages:
        page_blocks = list(getattr(page, "children", None) or [])
        if not page_blocks:
            continue

        page_num = _page_number_from_id(getattr(page, "id", None))
        buffer: list[str] = []
        buffer_tokens = 0
        chunk_idx = 0
        current_section = ""

        for block in page_blocks:
            btype, html, sh, _block_id = _block_attrs(block)

            if btype == "SectionHeader":
                # Emit pending body under the previous section, then advance.
                if buffer:
                    joined = "\n".join(buffer).strip()
                    if joined:
                        chunks.append(
                            RawChunk(
                                text=joined,
                                page=page_num,
                                section=current_section,
                                chunk_index_in_page=chunk_idx,
                            )
                        )
                        chunk_idx += 1
                    buffer = []
                    buffer_tokens = 0
                current_section = _html_to_text(html)
                continue

            if btype not in _CONTENT_BLOCK_TYPES:
                continue

            text = _html_to_text(html)
            if not text:
                continue

            # Marker's section_hierarchy is authoritative when present —
            # it survives cross-page ancestry that per-page iteration can't.
            current_section = _resolve_section(sh, headers, current_section)

            tokens = _approx_tokens(text)
            if buffer_tokens + tokens > max_tokens and buffer:
                text_joined = "\n".join(buffer)
                chunks.append(
                    RawChunk(
                        text=text_joined.strip(),
                        page=page_num,
                        section=current_section,
                        chunk_index_in_page=chunk_idx,
                    )
                )
                chunk_idx += 1
                if overlap > 0:
                    overlap_chars = overlap * 4
                    tail = (
                        text_joined[-overlap_chars:]
                        if overlap_chars < len(text_joined)
                        else text_joined
                    )
                    buffer = [tail]
                    buffer_tokens = _approx_tokens(tail)
                else:
                    buffer = []
                    buffer_tokens = 0

            buffer.append(text)
            buffer_tokens += tokens

        # Flush any trailing buffer at end-of-page.
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                chunks.append(
                    RawChunk(
                        text=joined,
                        page=page_num,
                        section=current_section,
                        chunk_index_in_page=chunk_idx,
                    )
                )

    return chunks
