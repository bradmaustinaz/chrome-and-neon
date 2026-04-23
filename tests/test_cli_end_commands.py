"""CLI tests for `end-scene` and `end-session` (M6/E15).

Mirrors `test_cli_memory.py`:
- Patch `_rag_query_fn` and `_memory_query_fn` at module scope so tests don't
  reach Chroma/Ollama directly.
- Replace `OllamaEmbedder` with a deterministic stub so memory writes don't
  need a running Ollama instance.
- Mock `OpenRouterClient.chat` with a scripted stub that routes by
  `response_format` (DM prose vs JSON validator vs JSON summarizer).

Important ordering notes:
- `narrate` invokes: DM (prose) -> Validator (JSON) -> [Summarizer (JSON)
  if above threshold].
- `end-scene` / `end-session` invoke: Summarizer (JSON) ONLY (force-flush,
  threshold=0), provided there are unsummarized turns.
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
from chrome_and_neon.state.models import MemoryRecord, Scene, Turn
from chrome_and_neon.state.models import Session as StateSession

runner = CliRunner()


class _StubOllamaEmbedder(StubEmbedder):
    """Deterministic stand-in for OllamaEmbedder — mirrors test_cli_memory.py."""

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
    monkeypatch.setattr(
        "chrome_and_neon.cli._rag_query_fn",
        lambda text, *, chunk_types, top_k: [],
        raising=False,
    )
    monkeypatch.setattr(
        "chrome_and_neon.cli._memory_query_fn",
        lambda text, *, top_k: ([], []),
        raising=False,
    )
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


def _build_chat_fake(
    *,
    dm_narration: str,
    validator_pass: bool,
    summarizer_json: str | None,
    dm_tokens: int,
):
    """Route by system-prompt content (M7 D7 — DM moved to JSON mode).

    - "Game Master" -> DM (JSON envelope with narration + empty delegated_lines).
    - "silent referee" -> validator.
    - anything else -> summarizer.
    """
    import json as _json

    from chrome_and_neon.openrouter import ChatMessage

    call_state = {
        "dm_calls": 0,
        "validator_calls": 0,
        "summarizer_calls": 0,
    }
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
        call_state["summarizer_calls"] += 1
        if summarizer_json is None:
            raise AssertionError("summarizer was called but no summarizer_json provided")
        return _chat_response(summarizer_json, model=model)

    _fake.call_state = call_state  # type: ignore[attr-defined]
    return _fake


def _build_summarizer_only_fake(summarizer_json: str):
    """Fake for end-scene / end-session when no DM call happens.

    Every JSON-mode call returns the summarizer output; any non-JSON call
    (DM) is an error — these commands never invoke the DM agent.
    """
    call_state = {"json_calls": 0}

    def _fake(**kwargs: object) -> ChatResponse:
        model = str(kwargs["model"])
        response_format = kwargs.get("response_format")
        if response_format == {"type": "json_object"}:
            call_state["json_calls"] += 1
            return _chat_response(summarizer_json, model=model)
        raise AssertionError("DM chat was called during an end-* command")

    _fake.call_state = call_state  # type: ignore[attr-defined]
    return _fake


_VALID_SUMMARIZER_JSON = (
    '{"episodic_summary":"The PC walked down an alley.","semantic_facts":[],"npc_observations":[]}'
)


# ---------------------------------------------------------------------------
# end-scene
# ---------------------------------------------------------------------------


def test_end_scene_with_no_open_scene(data_env: Path) -> None:
    """Fresh campaign, nothing ever opened -> 'No open scene to end.'

    `new-campaign` does NOT create a session/scene (that happens lazily on
    the first narrate call). So end-scene here has nothing to do.
    """
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    with patch.object(OpenRouterClient, "chat"):  # should never be called
        result = runner.invoke(app, ["end-scene", "--campaign", "neon-dreams"])

    assert result.exit_code == 0, result.output
    assert "No open scene to end" in result.output


def test_end_scene_flushes_below_threshold_turns(data_env: Path) -> None:
    """A below-threshold narrate leaves unsummarized turns; end-scene flushes them."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # Phase 1: narrate once, tokens below default threshold so summarizer
    # does NOT fire during narrate.
    narrate_fake = _build_chat_fake(
        dm_narration="You walk down the alley.",
        validator_pass=True,
        summarizer_json=None,  # would AssertionError if summarizer fires
        dm_tokens=1,
    )
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: narrate_fake(**kw)):
        result = runner.invoke(app, ["narrate", "An alley.", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    assert narrate_fake.call_state["validator_calls"] == 1
    assert narrate_fake.call_state["summarizer_calls"] == 0  # below threshold

    # Sanity: one turn exists, unsummarized.
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
            records_pre = list(db.scalars(select(MemoryRecord)))
        assert len(turns) == 1
        assert turns[0].summarized_at is None
        assert records_pre == []
    finally:
        engine.dispose()

    # Phase 2: end-scene should force-flush the single turn.
    end_fake = _build_summarizer_only_fake(_VALID_SUMMARIZER_JSON)
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: end_fake(**kw)):
        result = runner.invoke(app, ["end-scene", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    assert end_fake.call_state["json_calls"] == 1  # one summarizer call
    assert "Scene" in result.output and "closed" in result.output

    # Scene closed, turn stamped summarized, one MemoryRecord written.
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            scene = db.scalars(select(Scene)).one()
            assert scene.ended_at is not None
            turn = db.scalars(select(Turn)).one()
            assert turn.summarized_at is not None
            records = list(db.scalars(select(MemoryRecord)))
            assert any(r.memory_type == "episodic" for r in records)
    finally:
        engine.dispose()


def test_end_scene_with_no_unsummarized_turns_just_closes(data_env: Path) -> None:
    """If every turn was already summarized, end-scene closes without calling the summarizer."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # Phase 1: narrate with high tokens to fire summarizer during narrate.
    # Shrink threshold so one DM turn triggers summarization.
    from chrome_and_neon.config import Settings as _Settings

    original_load = _Settings.load

    def _patched_load(**kwargs: object) -> _Settings:
        s = original_load(**kwargs)  # type: ignore[arg-type]
        s.campaign.memory.summarize_scene_after_tokens = 10
        return s

    narrate_fake = _build_chat_fake(
        dm_narration="You walk down the alley.",
        validator_pass=True,
        summarizer_json=_VALID_SUMMARIZER_JSON,
        dm_tokens=100,  # > threshold(10)
    )
    with (
        patch.object(_Settings, "load", classmethod(lambda cls, **kw: _patched_load(**kw))),
        patch.object(OpenRouterClient, "chat", new=lambda self, **kw: narrate_fake(**kw)),
    ):
        result = runner.invoke(app, ["narrate", "An alley.", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    # One validator call + one summarizer call.
    assert narrate_fake.call_state["validator_calls"] == 1
    assert narrate_fake.call_state["summarizer_calls"] == 1

    # Phase 2: end-scene — no turns to flush, should close without LLM calls.
    def _fail_on_any_chat(**kwargs: object) -> ChatResponse:
        raise AssertionError("end-scene should not call chat when no turns to flush")

    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: _fail_on_any_chat(**kw)):
        result = runner.invoke(app, ["end-scene", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    assert "No unsummarized turns to flush" in result.output


# ---------------------------------------------------------------------------
# end-session
# ---------------------------------------------------------------------------


def test_end_session_with_no_open_session(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    with patch.object(OpenRouterClient, "chat"):
        result = runner.invoke(app, ["end-session", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    assert "No open session to end" in result.output


def test_end_session_cascades_end_scene(data_env: Path) -> None:
    """end-session flushes + closes any open scene THEN closes the session."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    # Narrate below threshold -> leaves an unsummarized turn on an open scene.
    narrate_fake = _build_chat_fake(
        dm_narration="A quick beat.",
        validator_pass=True,
        summarizer_json=None,
        dm_tokens=1,
    )
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: narrate_fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene.", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output

    # end-session with consolidate_on_end=True (default) should:
    # - call summarizer once to flush the turn,
    # - close the scene,
    # - close the session.
    end_fake = _build_summarizer_only_fake(_VALID_SUMMARIZER_JSON)
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: end_fake(**kw)):
        result = runner.invoke(app, ["end-session", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output
    assert end_fake.call_state["json_calls"] == 1
    assert "Session" in result.output and "closed" in result.output

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            scene = db.scalars(select(Scene)).one()
            sess = db.scalars(select(StateSession)).one()
            records = list(db.scalars(select(MemoryRecord)))
        assert scene.ended_at is not None
        assert sess.ended_at is not None
        # summarizer flush wrote at least the episodic summary.
        assert any(r.memory_type == "episodic" for r in records)
    finally:
        engine.dispose()


def test_end_session_respects_consolidate_on_end_false(data_env: Path) -> None:
    """When consolidate_on_end=False, end-session does NOT run the summarizer."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    narrate_fake = _build_chat_fake(
        dm_narration="A quick beat.",
        validator_pass=True,
        summarizer_json=None,
        dm_tokens=1,
    )
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: narrate_fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene.", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output

    # Patch Settings.load to flip consolidate_on_end=False.
    from chrome_and_neon.config import Settings as _Settings

    original_load = _Settings.load

    def _patched_load(**kwargs: object) -> _Settings:
        s = original_load(**kwargs)  # type: ignore[arg-type]
        s.campaign.session.consolidate_on_end = False
        return s

    # If summarizer is called, this will AssertionError.
    def _fail_on_any_chat(**kwargs: object) -> ChatResponse:
        raise AssertionError("end-session with consolidate_on_end=False should not call chat")

    with (
        patch.object(_Settings, "load", classmethod(lambda cls, **kw: _patched_load(**kw))),
        patch.object(OpenRouterClient, "chat", new=lambda self, **kw: _fail_on_any_chat(**kw)),
    ):
        result = runner.invoke(app, ["end-session", "--campaign", "neon-dreams"])
    assert result.exit_code == 0, result.output

    # Session + scene closed, but NO memory records written and turn stays
    # un-stamped.
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            scene = db.scalars(select(Scene)).one()
            sess = db.scalars(select(StateSession)).one()
            turn = db.scalars(select(Turn)).one()
            records = list(db.scalars(select(MemoryRecord)))
        assert scene.ended_at is not None
        assert sess.ended_at is not None
        assert turn.summarized_at is None
        assert records == []
    finally:
        engine.dispose()
