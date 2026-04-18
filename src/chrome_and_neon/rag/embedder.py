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

__all__ = ["Embedder", "StubEmbedder"]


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
