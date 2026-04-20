"""CLI tests for seed-npc, list-npcs, and narrate-with-delegation (M7 H14-H16).

M7.5 update: `seed-npc` now runs a dossier_extractor LLM call + writes
semantic facts to memory. The `data_env` fixture patches both
OpenRouterClient.chat (so extractor calls are deterministic) and
OllamaEmbedder (so fact-writes don't need a running Ollama instance).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlmodel import Session as SASession
from sqlmodel import select
from typer.testing import CliRunner

from chrome_and_neon.cli import app
from chrome_and_neon.openrouter import ChatMessage, ChatResponse, OpenRouterClient
from chrome_and_neon.rag.embedder import StubEmbedder
from chrome_and_neon.state.db import open_engine
from chrome_and_neon.state.models import NPC, MemoryRecord, Turn

runner = CliRunner()


class _StubOllamaEmbedder(StubEmbedder):
    """Stand-in for OllamaEmbedder that doesn't need a running Ollama."""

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


def _default_chat_fake(
    **kwargs: object,
) -> ChatResponse:
    """Default OpenRouterClient.chat stub for seed-npc tests.

    Routes by system prompt. Dossier extractor gets a "no facts" response
    (tests that want extracted facts override this via patch). Other
    JSON-mode callers (DM/validator/summarizer) aren't exercised by
    seed-npc, but the fallback pass-verdict / dm-envelope is there for
    narrate tests in this file.
    """
    messages: list[ChatMessage] = kwargs.get("messages", [])  # type: ignore[assignment]
    system = next((m.content for m in messages if m.role == "system"), "")
    model = str(kwargs["model"])

    if "dossier extractor" in system:
        return ChatResponse(content='{"facts": [], "personality_notes": ""}', model=model)
    if "Game Master" in system:
        return ChatResponse(
            content='{"narration": "A quiet street.", "delegated_lines": []}', model=model
        )
    if "silent referee" in system:
        return ChatResponse(content='{"reasoning":"ok","verdict":{"kind":"pass"}}', model=model)
    raise AssertionError(f"unexpected chat call in seed-npc test; system prompt: {system[:80]!r}")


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
    # Stub the embedder at import site so seed-npc's fact writes don't
    # reach out to Ollama.
    monkeypatch.setattr(
        "chrome_and_neon.rag.embedder.OllamaEmbedder",
        _StubOllamaEmbedder,
    )
    # Stub OpenRouterClient.chat at the class level so every seed-npc
    # call in this module's tests gets deterministic extractor output.
    # Individual tests override via `with patch.object(OpenRouterClient,
    # "chat", ...)` for their specific cases.
    monkeypatch.setattr(
        OpenRouterClient,
        "chat",
        lambda self, **kw: _default_chat_fake(**kw),
    )
    return tmp_path


# ---------------------------------------------------------------------------
# seed-npc
# ---------------------------------------------------------------------------


def test_seed_npc_creates_row(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    result = runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Maya Luxembourg",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier",
            "Runs a shop out of The Afterlife.",
        ],
    )
    assert result.exit_code == 0, result.output + (result.stderr or "")

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            rows = list(db.scalars(select(NPC)))
    finally:
        engine.dispose()
    assert len(rows) == 1
    assert rows[0].slug == "maya"
    assert rows[0].name == "Maya Luxembourg"
    assert rows[0].role == "fixer"
    assert "Afterlife" in rows[0].dossier_text


def test_seed_npc_dossier_file(data_env: Path, tmp_path: Path) -> None:
    dossier_path = tmp_path / "maya-dossier.txt"
    dossier_path.write_text(
        "Maya runs a fixer shop out of The Afterlife.\nCyberarm, gruff, loyal to paying clients.\n",
        encoding="utf-8",
    )
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    result = runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Maya",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier-file",
            str(dossier_path),
        ],
    )
    assert result.exit_code == 0, result.output

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            row = db.scalars(select(NPC).where(NPC.slug == "maya")).one()
    finally:
        engine.dispose()
    assert "fixer shop" in row.dossier_text
    assert "gruff" in row.dossier_text


def test_seed_npc_rejects_duplicate_slug(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    first = runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Maya",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier",
            "x",
        ],
    )
    assert first.exit_code == 0
    second = runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Other Maya",
            "--role",
            "tech",
            "--pronouns",
            "she/her",
            "--dossier",
            "y",
        ],
    )
    assert second.exit_code != 0


def test_seed_npc_rejects_invalid_slug(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    result = runner.invoke(
        app,
        [
            "seed-npc",
            "Maya",
            "--name",
            "Maya",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier",
            "x",
        ],
    )
    assert result.exit_code != 0


def test_seed_npc_writes_canonical_facts_to_semantic_memory(data_env: Path) -> None:
    """The dossier extractor's output is persisted to semantic memory under
    the NPC's display name. From that point the facts are canon for every
    subsequent validator / DM call."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])

    extractor_payload = json.dumps(
        {
            "facts": [
                {
                    "fact_text": "Maya Luxembourg uses she/her pronouns.",
                    "subject": "Maya Luxembourg",
                    "fact_category": "npc",
                    "supersedes_ids": [],
                },
                {
                    "fact_text": "Maya Luxembourg has a Militech cyberarm on her left side.",
                    "subject": "Maya Luxembourg",
                    "fact_category": "npc",
                    "supersedes_ids": [],
                },
                {
                    "fact_text": "Maya Luxembourg operates out of The Afterlife in Watson.",
                    "subject": "Maya Luxembourg",
                    "fact_category": "npc",
                    "supersedes_ids": [],
                },
            ],
            "personality_notes": "Gruff and wary of strangers; loyal to repeat clients.",
        }
    )

    def _chat(self, **kwargs: object) -> ChatResponse:
        messages: list[ChatMessage] = kwargs.get("messages", [])  # type: ignore[assignment]
        system = next((m.content for m in messages if m.role == "system"), "")
        model = str(kwargs["model"])
        if "dossier extractor" in system:
            return ChatResponse(content=extractor_payload, model=model)
        raise AssertionError(f"seed-npc shouldn't call other agents; got: {system[:80]!r}")

    with patch.object(OpenRouterClient, "chat", new=_chat):
        result = runner.invoke(
            app,
            [
                "seed-npc",
                "maya",
                "--name",
                "Maya Luxembourg",
                "--role",
                "fixer",
                "--pronouns",
                "she/her",
                "--dossier",
                "Maya runs a fixer shop out of The Afterlife. Her left arm "
                "is a Militech cyberarm, lost in the 4th Corp War.",
            ],
        )
    assert result.exit_code == 0, result.output
    assert "3 canon fact" in result.output

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            sem = list(
                db.scalars(
                    select(MemoryRecord).where(
                        MemoryRecord.memory_type == "semantic",
                        MemoryRecord.subject == "Maya Luxembourg",
                    )
                )
            )
    finally:
        engine.dispose()
    assert len(sem) == 3
    texts = {r.text for r in sem}
    assert "Maya Luxembourg uses she/her pronouns." in texts
    assert any("Militech cyberarm" in t for t in texts)
    assert any("Afterlife" in t for t in texts)

    # personality_notes is stored on the NPC row (not in semantic memory --
    # that would be canon-enforced, defeating the two-tier design).
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            maya = db.scalars(select(NPC).where(NPC.slug == "maya")).one()
    finally:
        engine.dispose()
    assert "Gruff" in maya.personality_notes
    assert "repeat clients" in maya.personality_notes


def test_seed_npc_accepts_model_and_temperature_overrides(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    result = runner.invoke(
        app,
        [
            "seed-npc",
            "rex",
            "--name",
            "Rex",
            "--role",
            "solo",
            "--pronouns",
            "he/him",
            "--dossier",
            "x",
            "--model",
            "anthropic/claude-opus-4-7",
            "--temperature",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.output

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            row = db.scalars(select(NPC).where(NPC.slug == "rex")).one()
    finally:
        engine.dispose()
    assert row.model_override == "anthropic/claude-opus-4-7"
    assert row.temperature_override == 0.5


# ---------------------------------------------------------------------------
# list-npcs
# ---------------------------------------------------------------------------


def test_list_npcs_prints_empty_message_when_none(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    result = runner.invoke(app, ["list-npcs"])
    assert result.exit_code == 0, result.output
    assert "no npcs" in result.output.lower() or "none" in result.output.lower()


def test_list_npcs_prints_seeded(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Maya",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier",
            "x",
        ],
    )
    runner.invoke(
        app,
        [
            "seed-npc",
            "rex",
            "--name",
            "Rex",
            "--role",
            "solo",
            "--pronouns",
            "he/him",
            "--dossier",
            "x",
        ],
    )
    result = runner.invoke(app, ["list-npcs"])
    assert result.exit_code == 0
    assert "maya" in result.output
    assert "Maya" in result.output
    assert "fixer" in result.output
    assert "rex" in result.output
    assert "Rex" in result.output
    assert "solo" in result.output


# ---------------------------------------------------------------------------
# narrate with delegation
# ---------------------------------------------------------------------------


def _chat_router(
    dm_narration: str,
    *,
    delegations: list[dict[str, str]] | None = None,
    npc_lines: dict[str, str] | None = None,
):
    """Route by system prompt: DM -> JSON envelope, validator -> pass, NPC -> line.

    `npc_lines` maps npc_name (e.g. "Maya Luxembourg") to the dialog the NPC
    should return. The system prompt for NPC agents starts "You are <name>,"
    so we route by name match.
    """
    dm_envelope = json.dumps({"narration": dm_narration, "delegated_lines": delegations or []})
    npc_lines = npc_lines or {}

    def _fake(**kwargs: object) -> ChatResponse:
        model = str(kwargs["model"])
        messages: list[ChatMessage] = kwargs.get("messages", [])  # type: ignore[assignment]
        system = next((m.content for m in messages if m.role == "system"), "")
        if "Game Master" in system:
            return ChatResponse(
                content=dm_envelope, model=model, prompt_tokens=1, completion_tokens=1
            )
        if "silent referee" in system:
            return ChatResponse(
                content='{"reasoning":"ok","verdict":{"kind":"pass"}}',
                model=model,
                prompt_tokens=1,
                completion_tokens=1,
            )
        # NPC agent -- match on "You are <name>,"
        for name, line in npc_lines.items():
            if f"You are {name}," in system:
                envelope = json.dumps(
                    {"dialog": line, "stage_direction": None, "self_observation": None}
                )
                return ChatResponse(
                    content=envelope, model=model, prompt_tokens=1, completion_tokens=1
                )
        raise AssertionError(
            f"unknown agent system prompt; NPC lines configured: {list(npc_lines)}"
        )

    return _fake


def test_narrate_without_npcs_works_as_before(data_env: Path) -> None:
    """No NPCs seeded -> narrate runs like pre-M7: just DM + validator."""
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    fake = _chat_router("A rainy alley.")
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene."])
    assert result.exit_code == 0, result.output
    assert "rainy alley" in result.output

    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn)))
    finally:
        engine.dispose()
    assert len(turns) == 1
    assert turns[0].speaker_npc_slug is None


def test_narrate_with_delegation_prints_dm_then_npc_line(data_env: Path) -> None:
    runner.invoke(app, ["new-campaign", "Neon Dreams"])
    runner.invoke(
        app,
        [
            "seed-npc",
            "maya",
            "--name",
            "Maya Luxembourg",
            "--role",
            "fixer",
            "--pronouns",
            "she/her",
            "--dossier",
            "Runs a shop out of The Afterlife.",
        ],
    )

    fake = _chat_router(
        dm_narration="You step into the rain-slick alley.",
        delegations=[{"npc_slug": "maya", "context": "Maya greets the PC."}],
        npc_lines={"Maya Luxembourg": '"Took you long enough, choom."'},
    )
    with patch.object(OpenRouterClient, "chat", new=lambda self, **kw: fake(**kw)):
        result = runner.invoke(app, ["narrate", "A scene."])
    assert result.exit_code == 0, result.output

    # Both the DM narration and the NPC line appear in output.
    assert "rain-slick alley" in result.output
    assert "Maya Luxembourg" in result.output  # NPC name labels the line
    assert "Took you long enough" in result.output

    # Two Turn rows: DM (speaker=None) then NPC (speaker=maya).
    engine = open_engine(data_env, "neon-dreams")
    try:
        with SASession(engine) as db:
            turns = list(db.scalars(select(Turn).order_by(Turn.ordinal)))
    finally:
        engine.dispose()
    assert [t.speaker_npc_slug for t in turns] == [None, "maya"]
