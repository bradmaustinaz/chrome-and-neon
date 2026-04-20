"""CLI tests for narrate's memory + summarizer integration (M6/E14).

Mirrors `test_cli_narrate.py`: monkeypatch `_rag_query_fn` and
`_memory_query_fn` at module scope so tests don't reach Chroma/Ollama,
and mock `OpenRouterClient.chat` with a scripted stub.

The summarize-threshold tests rely on the fact that the token threshold
check happens BEFORE any memory work — setting the per-turn tokens via
`ChatResponse(prompt_tokens=N, completion_tokens=N)` is enough to control
whether the summarizer runs.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select
from typer.testing import CliRunner

from chrome_and_neon.cli import app
from chrome_and_neon.openrouter import ChatResponse, OpenRouterClient
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import MemoryRecord, Turn

runner = CliRunner()


class _StubOllamaEmbedder(StubEmbedder):
    """Deterministic stand-in for OllamaEmbedder.

    Inherits StubEmbedder's SHA-256-derived vectors. Accepts the same kwargs
    as the real OllamaEmbedder so the CLI can instantiate it blind. The
    `dim=1024` default matches config/models.toml so the Chroma collections
    (which were created earlier with whatever embeddings) don't choke on
    dim mismatches within a single test run.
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
        super().__init__(dim=dim)
        self.base_url = base_url
        self.model = model
        self.batch_size = batch_size
        self.max_input_chars = max_input_chars


@pytest.fixture()
def data_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CHROME_NEON_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-used")
    # Default: stub RAG to empty results. Tests override `_memory_query_fn`
    # individually via spies.
    monkeypatch.setattr(
        "chrome_and_neon.cli._rag_query_fn",
        lambda text, *, chunk_types, top_k: [],
        raising=False,
    )
    # Replace OllamaEmbedder with a deterministic stub so memory writes
    # (which call embed_batch directly inside maybe_summarize_scene) don't
    # require a running Ollama instance. The CLI imports it locally inside
    # `narrate`, so we patch at its definition site.
    monkeypatch.setattr(
        "chrome_and_neon.rag.embedder.OllamaEmbedder",
        _StubOllamaEmbedder,
    )
    return tmp_path


def _chat_response(content: str, *, model: str, tokens: int = 1) -> ChatResponse:
    return ChatResponse(
        content=content,
        model=model,
        prompt_tokens=tokens,
        completion_tokens=tokens,
        finish_reason="stop",
    )


def _simple_chat_script(
    *,
    dm_narration: str,
    validator_pass: bool,
    summarizer_json: str | None,
    dm_tokens: int,
):
    """Build a fake for OpenRouterClient.chat that routes by system prompt.

    M7 D7: DM now emits JSON too (envelope with `narration` + `delegated_lines`),
    so the pre-M7 "no response_format = DM" router no longer disambiguates.
    All three agents (DM, validator, summarizer) have distinctive system
    prompts — route on that.

    - "Game Master" -> DM (wrap narration in JSON envelope).
    - "silent referee" -> validator.
    - anything else -> summarizer.
    """
    import json as _json

    from chrome_and_neon.openrouter import ChatMessage

    verdict = (
        '{"reasoning":"ok","verdict":{"kind":"pass"}}'
        if validator_pass
        else (
            '{"reasoning":"meta break",'
            '"verdict":{"kind":"fail","category":"meta_break",'
            '"reason":"x","citation":null}}'
        )
    )
    dm_envelope = _json.dumps({"narration": dm_narration, "delegated_lines": []})
    call_state = {"dm_calls": 0, "validator_calls": 0, "summarizer_calls": 0}

    def _fake(**kwargs: object) -> ChatResponse:
        model = str(kwargs["model"])
        messages: list[ChatMessage] = kwargs.get("messages", [])  # type: ignore[assignment]
        system_content = next((m.content for m in messages if m.role == "system"), "")
        if "Game Master" in system_content:
            call_state["dm_calls"] += 1
            return _chat_response(dm_envelope, model=model, tokens=dm_tokens)
        if "silent referee" in system_content:
            call_state["validator_calls"] += 1
            return _chat_response(verdict, model=model)
        # Summarizer.
        call_state["summarizer_calls"] += 1
        if summarizer_json is None:
            raise AssertionError("summarizer was called but no summarizer_json provided")
        return _chat_response(summarizer_json, model=model)

    _fake.call_state = call_state  # type: ignore[attr-defined]
    return _fake


def test_narrate_wires_memory_query_fn(data_env: Path) -> None:
    """The memory-query closure is called exactly once per turn, seeded with the scene."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    spy_calls: list[tuple[str, int]] = []

    def _spy(text: str, *, top_k: int) -> tuple[list, list]:
        spy_calls.append((text, top_k))
        return ([], [])

    # Low token DM + passing validator so we don't trip the summarizer path.
    fake = _simple_chat_script(
        dm_narration="A flicker of neon.",
        validator_pass=True,
        summarizer_json=None,
        dm_tokens=1,
    )

    with (
        patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)),
        patch("chrome_and_neon.cli._memory_query_fn", new=_spy),
    ):
        result = runner.invoke(app, ["narrate", "An alley.", "--campaign", "neon-dreams"])

    assert result.exit_code == 0, result.output
    assert len(spy_calls) == 1
    seed_text, top_k = spy_calls[0]
    assert "An alley." in seed_text
    assert top_k > 0


def test_narrate_crosses_threshold_creates_memory_records(
    data_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With tokens above threshold, the summarizer runs and writes memory rows."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # Stub memory query to empty so the summarizer's candidate query also returns [].
    monkeypatch.setattr(
        "chrome_and_neon.cli._memory_query_fn",
        lambda text, *, top_k: ([], []),
        raising=False,
    )

    # Shrink the threshold so one DM turn (with tokens=100 prompt + 100 completion = 200)
    # exceeds it.
    from chrome_and_neon.config import Settings as _Settings

    original_load = _Settings.load

    def _patched_load(**kwargs: object) -> _Settings:
        s = original_load(**kwargs)  # type: ignore[arg-type]
        s.campaign.memory.summarize_scene_after_tokens = 10
        return s

    monkeypatch.setattr(_Settings, "load", classmethod(lambda cls, **kw: _patched_load(**kw)))

    # Summarizer returns a minimal valid response: one episodic summary, no
    # facts, no NPC obs. Keeps the write path simple.
    summarizer_json = (
        '{"episodic_summary":"The PC walked down an alley.",'
        '"semantic_facts":[],'
        '"npc_observations":[]}'
    )

    fake = _simple_chat_script(
        dm_narration="You walk down the alley.",
        validator_pass=True,
        summarizer_json=summarizer_json,
        dm_tokens=100,  # prompt=100 + completion=100 = 200 > threshold(10)
    )

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene.", "--campaign", "neon-dreams"])

    assert result.exit_code == 0, result.output

    # Validator ran once (pass) + summarizer ran once. The semantic-candidates
    # query inside maybe_summarize_scene is a vector lookup against the empty
    # Chroma store, not an LLM call.
    assert fake.call_state["validator_calls"] == 1  # type: ignore[attr-defined]
    assert fake.call_state["summarizer_calls"] == 1  # type: ignore[attr-defined]

    # One MemoryRecord row (the episodic scene summary) must exist.
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            records = list(db.scalars(select(MemoryRecord)))
            turns = list(db.scalars(select(Turn)))
    finally:
        engine.dispose()

    assert len(turns) == 1
    assert len(records) >= 1
    assert any(r.memory_type == "episodic" for r in records)

    # Chroma episodic collection also has at least one record.
    from chrome_and_neon.memory.store import CampaignMemoryStore

    store = CampaignMemoryStore.open(data_env, "neon-dreams")
    assert store.count_episodic() >= 1


def test_narrate_summarizer_protocol_error_exits_nonzero(
    data_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garbage summarizer output triggers SummarizerProtocolError -> exit 1."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    monkeypatch.setattr(
        "chrome_and_neon.cli._memory_query_fn",
        lambda text, *, top_k: ([], []),
        raising=False,
    )

    # Shrink threshold so one turn triggers summarizer.
    from chrome_and_neon.config import Settings as _Settings

    original_load = _Settings.load

    def _patched_load(**kwargs: object) -> _Settings:
        s = original_load(**kwargs)  # type: ignore[arg-type]
        s.campaign.memory.summarize_scene_after_tokens = 10
        return s

    monkeypatch.setattr(_Settings, "load", classmethod(lambda cls, **kw: _patched_load(**kw)))

    fake = _simple_chat_script(
        dm_narration="Some narration.",
        validator_pass=True,
        summarizer_json="not valid json at all",
        dm_tokens=100,
    )

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene.", "--campaign", "neon-dreams"])

    assert result.exit_code != 0
    combined = result.output + (result.stderr or "")
    assert "summarizer protocol error" in combined.lower()


def test_narrate_below_threshold_skips_summarizer(
    data_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When tokens < threshold, no MemoryRecord is written and summarizer is never called."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    monkeypatch.setattr(
        "chrome_and_neon.cli._memory_query_fn",
        lambda text, *, top_k: ([], []),
        raising=False,
    )

    # Default threshold (4000) >> dm_tokens*2 (2). Summarizer should not fire.
    fake = _simple_chat_script(
        dm_narration="A quick beat.",
        validator_pass=True,
        summarizer_json=None,  # would AssertionError if summarizer fires
        dm_tokens=1,
    )

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene.", "--campaign", "neon-dreams"])

    assert result.exit_code == 0, result.output

    # Only the validator fired; summarizer did NOT (below threshold).
    assert fake.call_state["validator_calls"] == 1  # type: ignore[attr-defined]
    assert fake.call_state["summarizer_calls"] == 0  # type: ignore[attr-defined]

    # No memory rows.
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            records = list(db.scalars(select(MemoryRecord)))
            turns = list(db.scalars(select(Turn)))
    finally:
        engine.dispose()
    assert len(turns) == 1
    assert records == []
