"""Tests for chrome_and_neon.rag.query."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrome_and_neon.rag.chunker import RawChunk
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.rag.ingest import ingest_pdf
from chrome_and_neon.rag.query import Citation, query
from chrome_and_neon.rag.store import RulebookStore


def _seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[RawChunk],
    *,
    book: str,
    chunk_type: str,
) -> tuple[RulebookStore, StubEmbedder]:
    """Helper: seed the store with the given raw chunks under one book/type."""
    from chrome_and_neon.rag import ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "chunk_pdf", lambda path, **kwargs: chunks)

    store = RulebookStore.open(tmp_path)
    embedder = StubEmbedder(dim=16)
    pdf = tmp_path / f"{book}.pdf"
    pdf.write_bytes(b"fake")
    ingest_pdf(
        pdf_path=pdf,
        book=book,
        chunk_type=chunk_type,  # type: ignore[arg-type]
        embedder=embedder,
        store=store,
    )
    return store, embedder


class TestQueryHappyPath:
    def test_returns_list_of_citations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [
                RawChunk(
                    text="combat rules apply here",
                    page=1,
                    section="Combat",
                    chunk_index_in_page=0,
                ),
                RawChunk(
                    text="critical hits deal 5",
                    page=2,
                    section="Combat",
                    chunk_index_in_page=0,
                ),
            ],
            book="Core",
            chunk_type="rules",
        )
        cites = query(
            "critical hits",
            chunk_types=["rules"],
            top_k=2,
            embedder=embedder,
            store=store,
        )
        assert len(cites) >= 1
        assert all(isinstance(c, Citation) for c in cites)
        assert all(c.book == "Core" for c in cites)
        assert all(c.chunk_type == "rules" for c in cites)

    def test_sorted_by_score_descending(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [
                RawChunk(text="alpha beta gamma", page=1, section="", chunk_index_in_page=0),
                RawChunk(text="delta epsilon zeta", page=2, section="", chunk_index_in_page=0),
                RawChunk(text="eta theta iota", page=3, section="", chunk_index_in_page=0),
            ],
            book="Core",
            chunk_type="rules",
        )
        cites = query(
            "alpha beta gamma",
            chunk_types=["rules"],
            top_k=3,
            embedder=embedder,
            store=store,
        )
        scores = [c.score for c in cites]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_respected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [
                RawChunk(text=f"text {i}", page=i, section="", chunk_index_in_page=0)
                for i in range(1, 6)
            ],
            book="Core",
            chunk_type="rules",
        )
        cites = query(
            "text",
            chunk_types=["rules"],
            top_k=2,
            embedder=embedder,
            store=store,
        )
        assert len(cites) == 2


class TestQueryFilters:
    def test_chunk_type_filter_restricts_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [RawChunk(text="rules text", page=1, section="", chunk_index_in_page=0)],
            book="Core",
            chunk_type="rules",
        )
        # Also seed some lore.
        from chrome_and_neon.rag import ingest as ingest_mod

        monkeypatch.setattr(
            ingest_mod,
            "chunk_pdf",
            lambda path, **kwargs: [
                RawChunk(text="lore text", page=1, section="", chunk_index_in_page=0)
            ],
        )
        pdf2 = tmp_path / "lore.pdf"
        pdf2.write_bytes(b"fake")
        ingest_pdf(
            pdf_path=pdf2,
            book="Night City",
            chunk_type="lore",
            embedder=embedder,
            store=store,
        )

        rules_cites = query("text", chunk_types=["rules"], top_k=10, embedder=embedder, store=store)
        lore_cites = query("text", chunk_types=["lore"], top_k=10, embedder=embedder, store=store)
        assert all(c.chunk_type == "rules" for c in rules_cites)
        assert all(c.chunk_type == "lore" for c in lore_cites)
        assert len(rules_cites) + len(lore_cites) == 2

    def test_book_filter_restricts_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [RawChunk(text="core text", page=1, section="", chunk_index_in_page=0)],
            book="Core",
            chunk_type="rules",
        )
        from chrome_and_neon.rag import ingest as ingest_mod

        monkeypatch.setattr(
            ingest_mod,
            "chunk_pdf",
            lambda path, **kwargs: [
                RawChunk(text="errata text", page=1, section="", chunk_index_in_page=0)
            ],
        )
        pdf2 = tmp_path / "errata.pdf"
        pdf2.write_bytes(b"fake")
        ingest_pdf(
            pdf_path=pdf2,
            book="Errata",
            chunk_type="rules",
            embedder=embedder,
            store=store,
        )

        core_only = query(
            "text",
            chunk_types=["rules"],
            top_k=10,
            book="Core",
            embedder=embedder,
            store=store,
        )
        both = query(
            "text",
            chunk_types=["rules"],
            top_k=10,
            book=["Core", "Errata"],
            embedder=embedder,
            store=store,
        )
        assert all(c.book == "Core" for c in core_only)
        assert {c.book for c in both} == {"Core", "Errata"}


class TestQueryEdgeCases:
    def test_empty_text_returns_empty_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [RawChunk(text="something", page=1, section="", chunk_index_in_page=0)],
            book="Core",
            chunk_type="rules",
        )
        assert query("   ", chunk_types=["rules"], embedder=embedder, store=store) == []

    def test_empty_chunk_types_raises(self, tmp_path: Path) -> None:
        store = RulebookStore.open(tmp_path)
        with pytest.raises(ValueError, match="chunk_types"):
            query("hi", chunk_types=[], embedder=StubEmbedder(dim=16), store=store)

    def test_no_matches_returns_empty_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, embedder = _seed(
            tmp_path,
            monkeypatch,
            [RawChunk(text="rules thing", page=1, section="", chunk_index_in_page=0)],
            book="Core",
            chunk_type="rules",
        )
        # Query for a chunk_type we never ingested.
        assert (
            query(
                "anything",
                chunk_types=["npc_dossier"],
                embedder=embedder,
                store=store,
            )
            == []
        )
