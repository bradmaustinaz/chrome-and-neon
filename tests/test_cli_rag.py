"""Tests for the RAG CLI commands.

All tests set CHROME_NEON_DATA_DIR to a tmp_path so ingested chunks
land outside the real `./data/` dir, and monkeypatch the embedder
class so no Ollama daemon is needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chrome_and_neon.cli import app
from chrome_and_neon.rag.chunker import RawChunk
from chrome_and_neon.rag.embedder import StubEmbedder

runner = CliRunner()


@pytest.fixture()
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CHROME_NEON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-used")
    return tmp_path


@pytest.fixture()
def stub_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap OllamaEmbedder for a StubEmbedder using the configured dim."""

    def _factory(*, base_url: str, model: str, dim: int, **kwargs: object) -> StubEmbedder:
        return StubEmbedder(dim=dim)

    monkeypatch.setattr("chrome_and_neon.rag.embedder.OllamaEmbedder", _factory)


@pytest.fixture()
def stub_chunker(monkeypatch: pytest.MonkeyPatch) -> list[RawChunk]:
    """Swap chunk_pdf for a fixed list; return the list so tests can mutate it."""
    chunks = [
        RawChunk(text="combat rules a", page=1, section="Combat", chunk_index_in_page=0),
        RawChunk(text="combat rules b", page=1, section="Combat", chunk_index_in_page=1),
        RawChunk(text="netrun rules", page=2, section="Netrun", chunk_index_in_page=0),
    ]
    monkeypatch.setattr("chrome_and_neon.rag.ingest.chunk_pdf", lambda path, **kwargs: chunks)
    return chunks


class TestIngestCli:
    def test_happy_path_creates_chroma_and_reports(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"fake")
        result = runner.invoke(
            app,
            ["ingest", str(pdf), "--book", "Core", "--type", "rules"],
        )
        assert result.exit_code == 0, result.output
        assert "Ingested 3 chunks" in result.output
        assert "Core" in result.output
        assert (data_env / "chroma" / "rulebooks").is_dir()

    def test_rejects_invalid_type(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"fake")
        result = runner.invoke(
            app,
            ["ingest", str(pdf), "--book", "Core", "--type", "bogus"],
        )
        assert result.exit_code != 0
        assert "Invalid --type" in result.output

    def test_missing_pdf_is_nonzero_exit(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        result = runner.invoke(
            app,
            ["ingest", str(data_env / "nope.pdf"), "--book", "Core", "--type", "rules"],
        )
        assert result.exit_code != 0

    def test_replace_flag_is_honored(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"fake")
        # First ingest: 3 chunks.
        r1 = runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])
        assert r1.exit_code == 0
        # Mutate chunker return to 1 chunk, re-ingest with --replace.
        stub_chunker.clear()
        stub_chunker.append(RawChunk(text="new only", page=1, section="", chunk_index_in_page=0))
        r2 = runner.invoke(
            app,
            ["ingest", str(pdf), "--book", "Core", "--type", "rules", "--replace"],
        )
        assert r2.exit_code == 0
        assert "Ingested 1 chunks" in r2.output

        # Verify store has exactly 1 chunk.
        from chrome_and_neon.rag.store import RulebookStore

        store = RulebookStore.open(data_env)
        assert store.count() == 1

    def test_skip_prints_already_ingested_on_same_bytes(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"unchanged content")
        runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])

        r2 = runner.invoke(
            app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"]
        )
        assert r2.exit_code == 0, r2.output
        assert "already ingested" in r2.output.lower()

    def test_changed_pdf_without_replace_errors_with_hint(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"v1 content")
        runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])

        pdf.write_bytes(b"v2 different content entirely")
        r = runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])
        assert r.exit_code != 0
        assert "--replace" in r.output


class TestRagQueryCli:
    def test_prints_citations_with_book_page_section(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"fake")
        # Seed first.
        runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])

        result = runner.invoke(
            app,
            ["rag-query", "combat rules a", "--type", "rules", "--top-k", "1"],
        )
        assert result.exit_code == 0, result.output
        # Header line: "[score] Core p.1 §Combat"
        assert "Core p.1" in result.output
        assert "§Combat" in result.output

    def test_no_results_prints_message(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        # Empty store.
        result = runner.invoke(
            app,
            ["rag-query", "anything", "--type", "rules"],
        )
        assert result.exit_code == 0
        assert "no results" in result.output.lower()

    def test_rejects_invalid_type(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        result = runner.invoke(
            app,
            ["rag-query", "q", "--type", "bogus"],
        )
        assert result.exit_code != 0
        assert "Invalid --type" in result.output

    def test_book_filter_is_honored(
        self,
        data_env: Path,
        stub_embedder: None,
        stub_chunker: list[RawChunk],
    ) -> None:
        pdf = data_env / "fake.pdf"
        pdf.write_bytes(b"fake")
        runner.invoke(app, ["ingest", str(pdf), "--book", "Core", "--type", "rules"])

        # Seed another book with different text.
        stub_chunker.clear()
        stub_chunker.append(RawChunk(text="errata text", page=1, section="", chunk_index_in_page=0))
        runner.invoke(app, ["ingest", str(pdf), "--book", "Errata", "--type", "rules"])

        result = runner.invoke(
            app,
            ["rag-query", "text", "--type", "rules", "--book", "Errata"],
        )
        assert result.exit_code == 0, result.output
        assert "Errata" in result.output
        assert "Core p." not in result.output
