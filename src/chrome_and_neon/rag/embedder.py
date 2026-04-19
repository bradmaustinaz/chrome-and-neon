"""Embedder protocol + implementations.

Two impls live in this module:
- `OllamaEmbedder` — production; wraps the `openai` SDK with `base_url`
  pointing at Ollama's OpenAI-compatible endpoint.
- `StubEmbedder` — test-only; returns deterministic pseudo-random vectors
  derived from SHA-256 of the input text. Zero-network tests.

`Embedder` is a runtime-checkable `Protocol` so tests can substitute either
impl (or a custom one) without explicit inheritance.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

from openai import OpenAI

__all__ = ["Embedder", "OllamaEmbedder", "StubEmbedder"]


@runtime_checkable
class Embedder(Protocol):
    """Structural type for anything that turns text into float vectors.

    Implementations expose a fixed `dim` (the vector dimensionality they
    produce) and a `embed_batch` that accepts any number of texts.
    """

    dim: int

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class StubEmbedder:
    """Deterministic fake embedder for tests.

    Uses SHA-256 of the text, tiled to the requested `dim`, then maps each
    byte in [0, 255] to a float in [-1.0, 1.0]. Same text → same vector,
    across runs and machines. No RNG.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def _embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        needed = (self.dim + len(h) - 1) // len(h)
        tiled = (h * needed)[: self.dim]
        return [(b / 127.5) - 1.0 for b in tiled]


class OllamaEmbedder:
    """Production embedder backed by Ollama's OpenAI-compatible endpoint.

    Ollama exposes `/v1/embeddings` when given any non-empty API key
    (the default `"ollama"` sentinel works). We reuse the `openai` SDK
    so the whole codebase routes through one HTTP client pattern.

    `max_input_chars` is a safety net for BERT-class embedders with a
    fixed context limit (mxbai-embed-large: 512 tokens). Chunker aims
    to respect the limit, but PDF corner cases occasionally produce a
    chunk whose real tokenizer-count exceeds the model's cap. Rather
    than letting one rogue chunk fail an entire book's embed batch,
    we truncate inputs character-wise before the API call. Default
    1800 chars ≈ 450 tokens for English prose, safely under 512.
    Set to 0 to disable truncation.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        dim: int,
        batch_size: int = 64,
        api_key: str = "ollama",
        max_input_chars: int = 1800,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.max_input_chars = max_input_chars
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.max_input_chars > 0:
            texts = [
                t if len(t) <= self.max_input_chars else t[: self.max_input_chars]
                for t in texts
            ]
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=chunk)
            vectors = [list(d.embedding) for d in resp.data]
            if vectors and len(vectors[0]) != self.dim:
                raise ValueError(
                    f"OllamaEmbedder dim mismatch: expected {self.dim}, "
                    f"got {len(vectors[0])} from model {self.model!r}"
                )
            out.extend(vectors)
        return out
