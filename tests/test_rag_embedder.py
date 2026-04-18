"""Tests for chrome_and_neon.rag.embedder."""

from __future__ import annotations

import pytest

from chrome_and_neon.rag.embedder import Embedder, StubEmbedder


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
