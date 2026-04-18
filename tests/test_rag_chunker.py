"""Tests for chrome_and_neon.rag.chunker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chrome_and_neon.rag.chunker import chunk_pdf


def _block(
    block_type: str,
    html: str,
    *,
    page: int,
    idx: int,
    section_hierarchy: dict[int, str] | None = None,
) -> Any:
    """Build a fake marker block object with the attrs chunker reads.

    Page is 1-indexed in `RawChunk` but 0-indexed in marker ids — this
    helper takes the 1-indexed page and subtracts 1 for the id.
    """
    return SimpleNamespace(
        block_type=block_type,
        html=html,
        section_hierarchy=section_hierarchy,
        id=f"/page/{page - 1}/{block_type}/{idx}",
    )


def _page(page: int, blocks: list[Any]) -> Any:
    """Build a fake marker page object containing the given blocks."""
    return SimpleNamespace(
        block_type="Page",
        html="",
        section_hierarchy=None,
        id=f"/page/{page - 1}/Page/{page}",
        children=blocks,
    )


def _rendered(pages: list[Any]) -> Any:
    """Build a fake JSONOutput-like top-level object with these pages."""
    return SimpleNamespace(children=pages)


def _patch_marker(monkeypatch: pytest.MonkeyPatch, rendered: Any) -> None:
    """Swap `_load_marker_converter` for a stub returning a converter that
    always produces `rendered`. No marker models get instantiated."""
    from chrome_and_neon.rag import chunker

    def _fake_converter(filepath: str) -> Any:
        return rendered

    monkeypatch.setattr(chunker, "_load_marker_converter", lambda: _fake_converter)


class TestChunkPdfStructure:
    def test_empty_pdf_returns_empty_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(monkeypatch, _rendered([]))
        p = tmp_path / "empty.pdf"
        p.write_bytes(b"fake")
        assert chunk_pdf(p) == []

    def test_page_with_no_blocks_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(monkeypatch, _rendered([_page(1, [])]))
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        assert chunk_pdf(p) == []

    def test_single_text_block_returns_one_chunk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [_block("Text", "<p>Short body text.</p>", page=1, idx=0)],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].text == "Short body text."
        assert chunks[0].page == 1
        assert chunks[0].section == ""
        assert chunks[0].chunk_index_in_page == 0

    def test_section_header_sets_section_for_following_blocks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("SectionHeader", "<h1>Combat</h1>", page=1, idx=0),
                            _block(
                                "Text",
                                "<p>Body text about combat.</p>",
                                page=1,
                                idx=1,
                            ),
                            _block("Text", "<p>More combat text.</p>", page=1, idx=2),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].section == "Combat"
        assert "Body text" in chunks[0].text

    def test_new_header_ends_previous_chunk_and_opens_new_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("SectionHeader", "<h1>Combat</h1>", page=1, idx=0),
                            _block("Text", "<p>Body of combat.</p>", page=1, idx=1),
                            _block("SectionHeader", "<h1>Netrun</h1>", page=1, idx=2),
                            _block("Text", "<p>Body of netrun.</p>", page=1, idx=3),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 2
        assert chunks[0].section == "Combat"
        assert "Body of combat" in chunks[0].text
        assert chunks[1].section == "Netrun"
        assert "Body of netrun" in chunks[1].text

    def test_section_hierarchy_carries_across_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A block on page 2 whose section_hierarchy references a page-1 header
        should inherit that header's text as its `section`."""
        header_id = "/page/0/SectionHeader/0"
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("SectionHeader", "<h1>Combat</h1>", page=1, idx=0),
                            _block(
                                "Text",
                                "<p>Page 1 body.</p>",
                                page=1,
                                idx=1,
                                section_hierarchy={1: header_id},
                            ),
                        ],
                    ),
                    _page(
                        2,
                        [
                            _block(
                                "Text",
                                "<p>Page 2 body.</p>",
                                page=2,
                                idx=0,
                                section_hierarchy={1: header_id},
                            ),
                        ],
                    ),
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 2
        assert chunks[0].page == 1 and chunks[0].section == "Combat"
        assert chunks[1].page == 2 and chunks[1].section == "Combat"

    def test_deepest_section_hierarchy_level_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When a block sits under multiple nested headers, use the deepest."""
        chapter_id = "/page/0/SectionHeader/0"
        section_id = "/page/0/SectionHeader/1"
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("SectionHeader", "<h1>Chapter: Combat</h1>", page=1, idx=0),
                            _block("SectionHeader", "<h3>Critical Injuries</h3>", page=1, idx=1),
                            _block(
                                "Text",
                                "<p>A critical injury happens when...</p>",
                                page=1,
                                idx=2,
                                section_hierarchy={1: chapter_id, 3: section_id},
                            ),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].section == "Critical Injuries"

    def test_chunks_do_not_span_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(1, [_block("Text", "<p>Page 1 body.</p>", page=1, idx=0)]),
                    _page(2, [_block("Text", "<p>Page 2 body.</p>", page=2, idx=0)]),
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert {c.page for c in chunks} == {1, 2}
        for c in chunks:
            assert ("Page 1" in c.text) ^ ("Page 2" in c.text)

    def test_layout_only_blocks_are_dropped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Page/PageHeader/PageFooter/Picture/Figure don't emit chunks."""
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("PageHeader", "<p>top</p>", page=1, idx=0),
                            _block("Picture", "", page=1, idx=1),
                            _block("Figure", "", page=1, idx=2),
                            _block("Text", "<p>real content</p>", page=1, idx=3),
                            _block("PageFooter", "<p>footer</p>", page=1, idx=4),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].text == "real content"


class TestChunkPdfSizing:
    def test_splits_at_token_limit(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Each block ~375 tokens (~1500 chars); 3 blocks → split with max_tokens=500.
        body_html = f"<p>{'word ' * 300}</p>"
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("Text", body_html, page=1, idx=0),
                            _block("Text", body_html, page=1, idx=1),
                            _block("Text", body_html, page=1, idx=2),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p, max_tokens=500, overlap=50)
        assert len(chunks) >= 2
        assert all(c.page == 1 for c in chunks)
        assert [c.chunk_index_in_page for c in chunks] == list(range(len(chunks)))

    def test_empty_or_whitespace_blocks_are_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_marker(
            monkeypatch,
            _rendered(
                [
                    _page(
                        1,
                        [
                            _block("Text", "", page=1, idx=0),
                            _block("Text", "<p>   </p>", page=1, idx=1),
                            _block("Text", "<p>Real text.</p>", page=1, idx=2),
                        ],
                    )
                ]
            ),
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].text == "Real text."


class TestChunkPdfErrors:
    def test_missing_pdf_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            chunk_pdf(tmp_path / "nope.pdf")
