"""SQLModel schema for campaign state.

One SQLite DB per campaign lives at `data/campaigns/<slug>/state.db`.
Tables: campaign (one row), session (many), scene (many), turn (many).

Invariants (enforced by SQLite partial unique indices added in db.py):
- At most one session per DB with `ended_at IS NULL` (the "open" session).
- At most one scene per session with `ended_at IS NULL` (the "open" scene).
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime

from pydantic import ConfigDict
from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel

NPC_SLUG_RE = re.compile(r"^[a-z0-9-]+$")
"""Slug shape for NPC rows. Enforced at repo.create_npc time, not at model
instantiation — SQLModel table classes don't run Pydantic @field_validator at
__init__. Keep this regex in sync with NpcObservationProposal.npc_id's pattern
(agents/summarizer.py) so summarizer-emitted slugs can later bind to real NPC
rows."""

__all__ = [
    "NPC",
    "Campaign",
    "MemoryRecord",
    "Scene",
    "Session",
    "Turn",
    "ValidationAttempt",
    "slugify",
    "utcnow",
]


def slugify(name: str) -> str:
    """Turn a human name into a filesystem-safe slug.

    Lowercase ASCII, words separated by `-`. Apostrophes are dropped (so
    "Watson's" becomes "watsons", not "watson-s"). Rejects names that
    normalize to empty so callers get a clear failure instead of a silent
    empty dir.
    """
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    lowered = ascii_only.lower().replace("'", "")
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    if not cleaned:
        raise ValueError(f"slugify: {name!r} reduces to an empty slug")
    return cleaned


def utcnow() -> datetime:
    """Timezone-aware now() in UTC. Single source so tests can monkeypatch it."""
    return datetime.now(UTC)


class Campaign(SQLModel, table=True):
    """The single Campaign row for this SQLite file."""

    __tablename__ = "campaign"

    id: int | None = Field(default=None, primary_key=True)
    slug: str = Field(unique=True, index=True, max_length=100)
    name: str
    created_at: datetime = Field(default_factory=utcnow)


class Session(SQLModel, table=True):
    """A single play sitting. Multiple scenes can live in one session."""

    __tablename__ = "session"

    id: int | None = Field(default=None, primary_key=True)
    campaign_id: int = Field(foreign_key="campaign.id", index=True)
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = Field(default=None)


class Scene(SQLModel, table=True):
    """A location/beat within a session. Combat is a scene; a conversation is a scene."""

    __tablename__ = "scene"

    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="session.id", index=True)
    title: str
    description: str | None = Field(default=None)
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = Field(default=None)


class Turn(SQLModel, table=True):
    """One DM narration + the player input (if any) that preceded it."""

    __tablename__ = "turn"
    __table_args__ = (UniqueConstraint("scene_id", "ordinal", name="uq_turn_scene_ordinal"),)

    id: int | None = Field(default=None, primary_key=True)
    scene_id: int = Field(foreign_key="scene.id", index=True)
    ordinal: int = Field(ge=1)
    player_input: str | None = Field(default=None)
    narration: str
    model: str = Field(default="", max_length=200)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    finish_reason: str | None = Field(default=None, max_length=50)
    created_at: datetime = Field(default_factory=utcnow)
    summarized_at: datetime | None = Field(default=None, index=True)
    speaker_npc_slug: str | None = Field(default=None, index=True, max_length=100)
    # M7.5 N: relative path (from campaign dir) to the per-turn JSONL trace
    # file. Nullable because pre-N turns have no trace.
    trace_path: str | None = Field(default=None, max_length=500)


class ValidationAttempt(SQLModel, table=True):
    """One rejected DM narration attempt within a narrate turn.

    `turn_id IS NULL` means the rejection sequence that owned this row
    ultimately exhausted — there is no final Turn for the sequence. On pass,
    the orchestrator backfills `turn_id` so all rows in a completed sequence
    hang off the final `Turn`. Citation fields are flat (book/page/section)
    rather than a JSON blob so eval queries don't have to parse.
    """

    model_config = ConfigDict(validate_default=True, validate_assignment=True)  # type: ignore[assignment]

    __tablename__ = "validation_attempt"

    id: int | None = Field(default=None, primary_key=True)
    scene_id: int = Field(foreign_key="scene.id", index=True)
    turn_id: int | None = Field(default=None, foreign_key="turn.id", index=True)
    attempt_ordinal: int = Field(ge=1)
    rejected_narration: str
    category: str = Field(max_length=40)
    reason: str
    citation_book: str | None = Field(default=None, max_length=100)
    citation_page: int | None = Field(default=None)
    citation_section: str | None = Field(default=None, max_length=200)
    validator_model: str = Field(max_length=200)
    created_at: datetime = Field(default_factory=utcnow)
    # M7.5 N: validator's CoT reasoning (persisted alongside the verdict so
    # drift investigation does not require re-reading the trace JSONL).
    validator_reasoning: str | None = Field(default=None)
    # M7.5 N: raw LLM completion BEFORE strip_json_fences + parse. Captures
    # fence-wrapping, concatenated JSON, malformed-response cases for replay
    # without needing the trace file.
    raw_validator_completion: str | None = Field(default=None)


class NPC(SQLModel, table=True):
    """A named NPC the DM can delegate dialogue to.

    Added in M7. The `slug` pattern matches `NpcObservationProposal.npc_id` so
    summarizer-emitted observations can be bound to a real NPC row when/if the
    player later seeds one. `model_override` / `temperature_override` let the
    factory in `agents/npc.py` give a specific NPC a different voice than the
    `[roles.npc]` defaults in `config/models.toml`.
    """

    __tablename__ = "npc"

    id: int | None = Field(default=None, primary_key=True)
    slug: str = Field(unique=True, index=True, max_length=100)
    name: str = Field(max_length=200)
    role: str = Field(max_length=100)
    pronouns: str = Field(max_length=40)
    # personality_notes is DM-facing tone guidance. NOT canon-enforced by
    # the validator (that's intentional: personality fluctuates and scenes
    # need room for characters to surprise). The DM sees these in the
    # AVAILABLE NAMED NPCs block so it can narrate NPCs in-character.
    # Empty string is valid when a dossier has no personality hints.
    personality_notes: str = Field(default="", max_length=800)
    dossier_text: str
    model_override: str | None = Field(default=None, max_length=200)
    temperature_override: float | None = Field(default=None)
    created_at: datetime = Field(default_factory=utcnow)
    # M7.5 N+: soft-delete for NPCs who have died or left play. Set via
    # `state.repo.retire_npc(slug)`. Retired NPCs are excluded from
    # `list_npcs()` by default (and thus from DMRequest.seeded_npcs +
    # summarizer seeded_slug_set), but their semantic-memory canon stays
    # intact -- "Rex lost his arm in the 4th Corp War" is still true after
    # Rex dies, future narration may still reference him in past tense.
    # Use `unretire_npc(slug)` to reverse (clone, body-double, etc.).
    retired_at: datetime | None = Field(default=None, index=True)


class MemoryRecord(SQLModel, table=True):
    """SQLite mirror of a single Chroma memory vector.

    One row per Chroma vector across all three memory stores (episodic,
    semantic, npc). Chroma is the source of truth for vectors; this table
    is the relational mirror so we can rebuild a campaign's memory from the
    DB if Chroma corrupts, query memory by foreign key (e.g. all records
    summarizing turns in a given session), and audit/inspect without
    talking to a vector store.

    `chroma_id` is the deterministic sha256-prefix id used as the Chroma
    vector id; it is unique and indexed for O(log n) lookup. Nullable
    columns (`subject`, `fact_category`, `observation_kind`, `npc_id`,
    `session_id`, `scene_id`, `turn_id_first`, `turn_id_last`,
    `superseded_by_id`) are populated only for the memory_type that uses
    them — see field comments on the schema in the M6 plan.
    """

    __tablename__ = "memory_record"

    id: int | None = Field(default=None, primary_key=True)
    chroma_id: str = Field(unique=True, index=True, max_length=40)
    memory_type: str = Field(max_length=20)
    campaign_slug: str = Field(index=True, max_length=100)
    session_id: int | None = Field(default=None, foreign_key="session.id", index=True)
    scene_id: int | None = Field(default=None, foreign_key="scene.id", index=True)
    turn_id_first: int | None = Field(default=None, foreign_key="turn.id")
    turn_id_last: int | None = Field(default=None, foreign_key="turn.id")
    subject: str | None = Field(default=None, max_length=200)
    fact_category: str | None = Field(default=None, max_length=40)
    observation_kind: str | None = Field(default=None, max_length=40)
    npc_id: str | None = Field(default=None, index=True, max_length=100)
    superseded_by_id: str | None = Field(default=None, max_length=40)
    text: str
    embedding_model: str = Field(max_length=200)
    created_at: datetime = Field(default_factory=utcnow)
