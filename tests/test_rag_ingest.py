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

    def test_chunks_land_in_store(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


class TestFileHashCaching:
    """File-hash short-circuit: don't re-do work for unchanged PDFs."""

    def test_first_ingest_stamps_file_hash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        pdf = _make_pdf(tmp_path)
        ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=StubEmbedder(dim=16),
            store=store,
        )
        stored_hash = store.get_book_file_hash("Core")
        assert stored_hash is not None
        assert len(stored_hash) >= 16  # sha256 prefix

    def test_re_ingest_same_file_skips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        pdf = _make_pdf(tmp_path)

        r1 = ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert r1.skipped is False
        assert r1.chunks_upserted == 3

        # Second call, identical PDF bytes → skipped
        r2 = ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert r2.skipped is True
        assert r2.chunks_upserted == 0
        # Store unchanged (still 3 chunks)
        assert store.count() == 3

    def test_changed_pdf_raises_without_replace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from chrome_and_neon.rag.ingest import BookContentChangedError

        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        pdf = _make_pdf(tmp_path, "core.pdf")
        pdf.write_bytes(b"version 1 content")

        ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )

        # Same path, different bytes → different hash → raise
        pdf.write_bytes(b"version 2 content, totally different")
        with pytest.raises(BookContentChangedError, match="--replace"):
            ingest_pdf(
                pdf_path=pdf,
                book="Core",
                chunk_type="rules",
                embedder=embedder,
                store=store,
            )

    def test_replace_bypasses_hash_check_on_content_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)
        pdf = _make_pdf(tmp_path, "core.pdf")
        pdf.write_bytes(b"v1")
        ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )

        pdf.write_bytes(b"v2 completely different content now")
        r = ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
            replace=True,
        )
        assert r.skipped is False
        assert r.chunks_upserted == 3

    def test_legacy_chunks_without_hash_re_ingest_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chunks ingested before this feature (no file_hash in metadata)
        should re-ingest without error — the hash check falls through when
        no prior hash is known."""
        _patch_chunker(monkeypatch, _fake_chunks())
        store = RulebookStore.open(tmp_path)
        embedder = StubEmbedder(dim=16)

        # Simulate legacy chunks: upsert directly without file_hash
        store.upsert(
            ids=["legacy-1"],
            embeddings=embedder.embed_batch(["old content"]),
            documents=["old content"],
            metadatas=[
                {"book": "Core", "page": 1, "chunk_type": "rules"},
            ],
        )
        assert store.get_book_file_hash("Core") is None

        # ingest_pdf should proceed (no skip, no error)
        pdf = _make_pdf(tmp_path)
        r = ingest_pdf(
            pdf_path=pdf,
            book="Core",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )
        assert r.skipped is False
        assert r.chunks_upserted == 3
        # After this run, the hash IS stamped
        assert store.get_book_file_hash("Core") is not None
