"""Per-campaign SQLite engine, init_db, and partial-unique indices.

Layout: `<data_dir>/campaigns/<slug>/state.db`. One DB per campaign.

`init_db` creates tables via `SQLModel.metadata.create_all` AND adds two
partial unique indices that enforce "at most one open session/scene".
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, text
from sqlmodel import SQLModel, create_engine

from chrome_and_neon.state import models  # noqa: F401 — register tables with metadata

__all__ = [
    "campaign_db_path",
    "campaign_dir",
    "clear_active_slug",
    "get_active_slug",
    "init_db",
    "open_engine",
    "set_active_slug",
]


def campaign_dir(data_dir: Path, slug: str) -> Path:
    """The per-campaign directory under `<data_dir>/campaigns/<slug>/`."""
    return data_dir / "campaigns" / slug


def campaign_db_path(data_dir: Path, slug: str) -> Path:
    """Path to the SQLite file for a campaign."""
    return campaign_dir(data_dir, slug) / "state.db"


def open_engine(data_dir: Path, slug: str) -> Engine:
    """Create (if missing) the campaign dir and return a SQLAlchemy engine.

    The engine is lazy — no tables are created here. Call `init_db` after.
    """
    db_path = campaign_db_path(data_dir, slug)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{db_path.as_posix()}"
    return create_engine(url, connect_args={"check_same_thread": False})


def init_db(engine: Engine) -> None:
    """Idempotently create all tables, partial unique indices, and run lightweight migrations.

    Migrations handled here are additive-only — adding nullable columns to existing
    tables that ``SQLModel.metadata.create_all`` won't touch on an already-extant
    table. Anything destructive (renames, drops, type changes) does NOT belong here.
    """
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_session_open_per_campaign "
                "ON session(campaign_id) WHERE ended_at IS NULL"
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_scene_open_per_session "
                "ON scene(session_id) WHERE ended_at IS NULL"
            )
        )

        # M6 A2: backfill `turn.summarized_at` on DBs created before A1 added
        # summarized_at to the Turn model. `create_all` is a no-op for existing
        # tables, so a pre-A1 `state.db` file would be missing this column.
        # PRAGMA table_info row layout is (cid, name, type, notnull, dflt_value,
        # pk) — name is index 1. Use DATETIME (not TIMESTAMP) to match the
        # column type string that `SQLModel.metadata.create_all` emits for a
        # `datetime | None` field on SQLite.
        turn_columns = {row[1] for row in conn.execute(text("PRAGMA table_info(turn)"))}
        if "summarized_at" not in turn_columns:
            conn.execute(text("ALTER TABLE turn ADD COLUMN summarized_at DATETIME"))

        # M7 A2: backfill `turn.speaker_npc_slug` on DBs created before M7. Use
        # VARCHAR(100) to match what `create_all` emits for `str | None =
        # Field(default=None, max_length=100)` on SQLite (confirmed by the
        # fresh-vs-migrated column-type parity test).
        if "speaker_npc_slug" not in turn_columns:
            conn.execute(text("ALTER TABLE turn ADD COLUMN speaker_npc_slug VARCHAR(100)"))

        # M7.5: backfill `npc.pronouns` on DBs created before the
        # dossier-canon-drift fix. create_all won't touch an existing `npc`
        # table. VARCHAR(40) matches create_all's emission for
        # `str = Field(max_length=40)`. The column is NOT NULL in the model,
        # but ALTER TABLE can only add nullable columns on SQLite without a
        # rewrite -- we add it nullable here and let create_npc enforce the
        # value at write time (the model validation handles fresh inserts).
        # Existing pre-M7.5 NPC rows, if any, will read back with pronouns=None;
        # the application layer treats those as "unknown, needs backfill".
        npc_table_exists = bool(
            list(
                conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table' AND name='npc'")
                )
            )
        )
        if npc_table_exists:
            npc_columns = {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}
            if "pronouns" not in npc_columns:
                conn.execute(text("ALTER TABLE npc ADD COLUMN pronouns VARCHAR(40)"))
            # M7.5 K+: personality_notes column added when the extractor grew
            # its two-tier (identity canon vs personality guidance) output.
            # Same SQLite-ALTER-adds-nullable pattern; empty string is the
            # write-path default so there's no schema-layer NULL drift.
            if "personality_notes" not in npc_columns:
                conn.execute(text("ALTER TABLE npc ADD COLUMN personality_notes VARCHAR(800)"))
            # M7.5 N+: soft-delete column for NPCs who have died or left
            # play. DATETIME matches what create_all emits for a
            # `datetime | None = Field(default=None, index=True)` on SQLite.
            if "retired_at" not in npc_columns:
                conn.execute(text("ALTER TABLE npc ADD COLUMN retired_at DATETIME"))

        # M7.5 N: tracing + validator-reasoning columns.
        # Turn.trace_path records the per-turn JSONL trace file location.
        # VARCHAR(500) matches what create_all emits for a
        # `str | None = Field(default=None, max_length=500)` on SQLite.
        if "trace_path" not in turn_columns:
            conn.execute(text("ALTER TABLE turn ADD COLUMN trace_path VARCHAR(500)"))

        # ValidationAttempt gets two debug columns: the validator's CoT
        # reasoning field (N1 schema) and the raw LLM completion before
        # parse. Unbounded TEXT on both -- `str | None` with no max_length
        # maps to TEXT on SQLite via create_all, and we mirror that here.
        va_table_exists = bool(
            list(
                conn.execute(
                    text(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name='validation_attempt'"
                    )
                )
            )
        )
        if va_table_exists:
            va_columns = {
                row[1] for row in conn.execute(text("PRAGMA table_info(validation_attempt)"))
            }
            # SQLModel.create_all emits VARCHAR (not TEXT) for an unbounded
            # `str | None` field on SQLite. Match exactly so fresh-vs-migrated
            # parity tests pass.
            if "validator_reasoning" not in va_columns:
                conn.execute(
                    text("ALTER TABLE validation_attempt ADD COLUMN validator_reasoning VARCHAR")
                )
            if "raw_validator_completion" not in va_columns:
                conn.execute(
                    text(
                        "ALTER TABLE validation_attempt ADD COLUMN raw_validator_completion VARCHAR"
                    )
                )


def _active_pointer_path(data_dir: Path) -> Path:
    return data_dir / "campaigns" / ".active"


def get_active_slug(data_dir: Path) -> str | None:
    """Read the current active campaign slug, or None if no pointer is set."""
    p = _active_pointer_path(data_dir)
    if not p.exists():
        return None
    text_ = p.read_text(encoding="utf-8").strip()
    return text_ or None


def set_active_slug(data_dir: Path, slug: str) -> None:
    """Write/overwrite the active campaign pointer."""
    p = _active_pointer_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(slug, encoding="utf-8")


def clear_active_slug(data_dir: Path) -> None:
    """Remove the active pointer. No-op if missing."""
    p = _active_pointer_path(data_dir)
    p.unlink(missing_ok=True)
