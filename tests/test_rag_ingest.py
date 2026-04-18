"""Tests for chrome_and_neon.rag.ingest."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrome_and_neon.rag.chunker import RawChunk
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.rag.ingest import IngestReport, ingest_pdf
from chrome_and_neon.rag.store import RulebookStore


def _fake_chunks() -> list[RawChunk]:
    return [
        RawChunk(text="rules A", page=1, section="Combat", chunk_index_in_page=0),
        RawChunk(text="rules B", page=1, section="Combat", chunk_index_in_page=1),
        RawChunk(text="rules C", page=2, section="Netrun", chunk_index_in_page=0),
    ]


def _patch_chunker(monkeypatch: pytest.MonkeyPatch, chunks: list[RawChunk]) -> None:
    from chrome_and_neon.rag import ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "chunk_pdf", lambda path, **kwargs: chunks)


def _make_pdf(tmp_path: Path, name: str = "fake.pdf") -> Path:
    p = tmp_path / name
    p.write_bytes(b"fake pdf bytes")
    return p


class TestIngestHappyPath:
    def test_returns_report_with_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        report = ingest_pdf(
            pdf_path=_make_pdf(tmp_path),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert isinstance(report, IngestReport)
        assert report.book == "Core"
        assert report.chunks_upserted == 3
        assert report.pages == 2
        assert report.elapsed_s >= 0.0

    def test_chunks_land_in_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert store.count() == 3

    def test_metadata_has_all_required_fields(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks()[:1])
        store = RulebookStore.open(tmp_path)
        pdf = _make_pdf(tmp_path)
        ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=StubEmbedder(dim=16),
            store=store,
        )
        raw = store.query(
            embedding=StubEmbedder(dim=16).embed_batch(["rules A"])[0],
            top_k=1,
        )
        meta = raw["metadatas"][0][0]
        assert meta["book"] == "Core"
        assert meta["page"] == 1
        assert meta["section"] == "Combat"
        assert meta["chunk_type"] == "rules"
        assert meta["source_path"] == str(pdf)


class TestIngestIdempotency:
    def test_re_ingest_same_file_upserts_same_ids(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert store.count() == 3
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        # Same IDs → no duplicates.
        assert store.count() == 3


class TestIngestReplace:
    def test_replace_deletes_old_book_chunks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path, "a.pdf"),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert store.count() == 3
        # Now "replace" with only 1 chunk.
        _patch_chunker(
            monkeypatch,
            [RawChunk(text="new", page=1, section="", chunk_index_in_page=0)],
        )
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path, "b.pdf"),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
            replace=True,
        )
        assert store.count() == 1

    def test_replace_leaves_other_books_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path, "core.pdf"),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        _patch_chunker(
            monkeypatch,
            [RawChunk(text="night city", page=1, section="", chunk_index_in_page=0)],
        )
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path, "nc.pdf"),
            book="Night City",
            chunk_type="lore",
            embedder=embedder,
            store=store,
        )
        assert store.count() == 4

        # Replace Core only.
        _patch_chunker(monkeypatch, [_fake_chunks()[0]])
        ingest_pdf(
            pdf_path=_make_pdf(tmp_path, "core2.pdf"),
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
            replace=True,
        )
        assert store.count() == 2  # 1 Core + 1 Night City


class TestIngestErrors:
    def test_missing_pdf_raises(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        with pytest.raises(FileNotFoundError):
            ingest_pdf(
                pdf_path=tmp_path / "nope.pdf",
                book="X",
                chunk_type="rules",
                embedder=StubEmbedder(dim=16),
                store=store,
            )

    def test_empty_chunks_returns_zero_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, [])
        store = RulebookStore.open(tmp_path)
        report = ingest_pdf(
            pdf_path=_make_pdf(tmp_path),
            book="Empty",
            chunk_type="rules",
            embedder=StubEmbedder(dim=16),
            store=store,
        )
        assert report.chunks_upserted == 0
        assert report.pages == 0
        assert store.count() == 0
