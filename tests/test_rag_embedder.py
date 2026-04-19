"""Tests for chrome_and_neon.rag.embedder."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from chrome_and_neon.rag.embedder import Embedder, OllamaEmbedder, StubEmbedder


class TestStubEmbedder:
    def test_returns_correct_dim(self) -> None:
        e = StubEmbedder(dim=16)
        out = e.embed_batch(["hello"])
        assert len(out) == 1
        assert len(out[0]) == 16

    def test_deterministic_same_text(self) -> None:
        e = StubEmbedder(dim=16)
        assert e.embed_batch(["same"]) == e.embed_batch(["same"])

    def test_different_text_different_vectors(self) -> None:
        e = StubEmbedder(dim=16)
        [v1] = e.embed_batch(["a"])
        [v2] = e.embed_batch(["b"])
        assert v1 != v2

    def test_empty_input_is_empty_output(self) -> None:
        e = StubEmbedder(dim=8)
        assert e.embed_batch([]) == []

    def test_dim_of_one_works(self) -> None:
        e = StubEmbedder(dim=1)
        out = e.embed_batch(["x"])
        assert out == [[pytest.approx(out[0][0])]]  # single-element vector

    def test_values_in_unit_range(self) -> None:
        e = StubEmbedder(dim=32)
        [vec] = e.embed_batch(["deterministic"])
        for v in vec:
            assert -1.0 <= v <= 1.0


class TestEmbedderProtocol:
    def test_stub_embedder_satisfies_protocol(self) -> None:
        e: Embedder = StubEmbedder(dim=16)
        assert isinstance(e, Embedder)

    def test_custom_class_satisfies_protocol_structurally(self) -> None:
        class _Custom:
            dim = 8

            def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] * 8 for _ in texts]

        e: Embedder = _Custom()
        assert e.embed_batch(["x"]) == [[0.0] * 8]
        assert isinstance(e, Embedder)


def _fake_embeddings_response(dim: int, count: int) -> SimpleNamespace:
    """Build a response object shaped like openai's embeddings response."""
    return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * dim) for _ in range(count)])


class TestOllamaEmbedder:
    def test_wires_base_url_and_dummy_key(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            MockOpenAI.return_value = MagicMock()
            OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="mxbai-embed-large",
                dim=1024,
            )
            MockOpenAI.assert_called_once_with(
                api_key="ollama", base_url="http://localhost:11434/v1"
            )

    def test_custom_api_key_honored(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            MockOpenAI.return_value = MagicMock()
            OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="m",
                dim=1024,
                api_key="custom-key",
            )
            MockOpenAI.assert_called_once_with(
                api_key="custom-key", base_url="http://localhost:11434/v1"
            )

    def test_embed_batch_single_call_when_under_batch_size(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()
            inner.embeddings.create.return_value = _fake_embeddings_response(1024, 3)
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="mxbai-embed-large",
                dim=1024,
                batch_size=64,
            )
            out = emb.embed_batch(["a", "b", "c"])

            assert len(out) == 3
            assert all(len(v) == 1024 for v in out)
            assert inner.embeddings.create.call_count == 1
            call = inner.embeddings.create.call_args
            assert call.kwargs["model"] == "mxbai-embed-large"
            assert call.kwargs["input"] == ["a", "b", "c"]

    def test_embed_batch_slices_into_sub_batches(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()

            def _side_effect(*, model: str, input: list[str]) -> SimpleNamespace:
                return _fake_embeddings_response(1024, len(input))

            inner.embeddings.create.side_effect = _side_effect
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="m",
                dim=1024,
                batch_size=2,
            )
            out = emb.embed_batch(["a", "b", "c", "d", "e"])

            assert len(out) == 5
            assert inner.embeddings.create.call_count == 3
            calls = inner.embeddings.create.call_args_list
            assert calls[0].kwargs["input"] == ["a", "b"]
            assert calls[1].kwargs["input"] == ["c", "d"]
            assert calls[2].kwargs["input"] == ["e"]

    def test_empty_input_does_no_api_call(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(base_url="http://localhost:11434/v1", model="m", dim=1024)
            assert emb.embed_batch([]) == []
            inner.embeddings.create.assert_not_called()

    def test_rejects_dim_mismatch(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()
            # model returns 512-dim but we expected 1024
            inner.embeddings.create.return_value = _fake_embeddings_response(512, 1)
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(base_url="http://localhost:11434/v1", model="m", dim=1024)
            with pytest.raises(ValueError, match="dim mismatch"):
                emb.embed_batch(["text"])

    def test_truncates_oversize_inputs_by_default(self) -> None:
        """Safety net: oversize chunks get truncated character-wise before
        hitting the API, so one rogue chunk can't fail a whole book's batch."""
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()
            inner.embeddings.create.return_value = _fake_embeddings_response(1024, 2)
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="m",
                dim=1024,
                max_input_chars=100,
            )
            short = "x" * 50
            long = "y" * 500
            emb.embed_batch([short, long])

            sent = inner.embeddings.create.call_args.kwargs["input"]
            assert sent[0] == short  # unchanged, under the limit
            assert len(sent[1]) == 100  # truncated to the cap
            assert sent[1] == "y" * 100

    def test_max_input_chars_zero_disables_truncation(self) -> None:
        with patch("chrome_and_neon.rag.embedder.OpenAI") as MockOpenAI:
            inner = MagicMock()
            inner.embeddings.create.return_value = _fake_embeddings_response(1024, 1)
            MockOpenAI.return_value = inner

            emb = OllamaEmbedder(
                base_url="http://localhost:11434/v1",
                model="m",
                dim=1024,
                max_input_chars=0,
            )
            long = "z" * 10000
            emb.embed_batch([long])
            sent = inner.embeddings.create.call_args.kwargs["input"]
            assert sent[0] == long  # not truncated when disabled
