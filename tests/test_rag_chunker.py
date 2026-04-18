"""Tests for chrome_and_neon.rag.chunker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chrome_and_neon.rag.chunker import RawChunk, chunk_pdf


class _FakeElement:
    """Stand-in for an unstructured element — has `.text`, `.category`, `.metadata.page_number`."""

    def __init__(self, text: str, category: str, page: int) -> None:
        self.text = text
        self.category = category
        self.metadata = SimpleNamespace(page_number=page, category=category)


def _patch_partition(monkeypatch: pytest.MonkeyPatch, elements: list[_FakeElement]) -> None:
    from chrome_and_neon.rag import chunker

    def _fake(filename: str, strategy: str = "fast") -> list[_FakeElement]:
        return elements

    monkeypatch.setattr(chunker, "_load_partition_pdf", lambda: _fake)


class TestChunkPdfStructure:
    def test_empty_pdf_returns_empty_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(monkeypatch, [])
        p = tmp_path / "empty.pdf"
        p.write_bytes(b"fake")
        assert chunk_pdf(p) == []

    def test_single_short_element_returns_one_chunk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [_FakeElement("Short body text.", "NarrativeText", page=1)],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].text == "Short body text."
        assert chunks[0].page == 1
        assert chunks[0].section == ""
        assert chunks[0].chunk_index_in_page == 0

    def test_title_sets_section_for_subsequent_chunks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [
                _FakeElement("Combat", "Title", page=1),
                _FakeElement("Body text about combat.", "NarrativeText", page=1),
                _FakeElement("More combat text.", "NarrativeText", page=1),
            ],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 1
        assert chunks[0].section == "Combat"
        assert "Body text" in chunks[0].text

    def test_title_ends_previous_chunk_and_opens_new_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [
                _FakeElement("Combat", "Title", page=1),
                _FakeElement("Body of combat.", "NarrativeText", page=1),
                _FakeElement("Netrun", "Title", page=1),
                _FakeElement("Body of netrun.", "NarrativeText", page=1),
            ],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 2
        assert chunks[0].section == "Combat"
        assert "Body of combat" in chunks[0].text
        assert chunks[1].section == "Netrun"
        assert "Body of netrun" in chunks[1].text

    def test_section_carries_across_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [
                _FakeElement("Combat", "Title", page=1),
                _FakeElement("Page 1 body.", "NarrativeText", page=1),
                _FakeElement("Page 2 body.", "NarrativeText", page=2),
            ],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert len(chunks) == 2
        assert chunks[0].page == 1 and chunks[0].section == "Combat"
        assert chunks[1].page == 2 and chunks[1].section == "Combat"

    def test_chunks_do_not_span_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [
                _FakeElement("Page 1 body.", "NarrativeText", page=1),
                _FakeElement("Page 2 body.", "NarrativeText", page=2),
            ],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p)
        assert {c.page for c in chunks} == {1, 2}
        for c in chunks:
            assert ("Page 1" in c.text) ^ ("Page 2" in c.text)


class TestChunkPdfSizing:
    def test_splits_at_token_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Each element ~300 tokens (~1200 chars) → 3 elements = 900 tokens.
        # With max_tokens=500, should split across 2+ chunks.
        body = "word " * 300  # 1500 chars ≈ 375 tokens
        _patch_partition(
            monkeypatch,
            [_FakeElement(body, "NarrativeText", page=1) for _ in range(3)],
        )
        p = tmp_path / "t.pdf"
        p.write_bytes(b"fake")
        chunks = chunk_pdf(p, max_tokens=500, overlap=50)
        assert len(chunks) >= 2
        # All chunks on same page; ordinals ascending
        assert all(c.page == 1 for c in chunks)
        assert [c.chunk_index_in_page for c in chunks] == list(range(len(chunks)))

    def test_empty_text_elements_are_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_partition(
            monkeypatch,
            [
                _FakeElement("", "NarrativeText", page=1),
                _FakeElement("   ", "NarrativeText", page=1),
                _FakeElement("Real text.", "NarrativeText", page=1),
            ],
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
