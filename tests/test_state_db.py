"""Tests for chrome_and_neon.state.db."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlmodel import Session as SASession

from chrome_and_neon.state.db import (
    campaign_db_path,
    clear_active_slug,
    get_active_slug,
    init_db,
    open_engine,
    set_active_slug,
)


def test_campaign_db_path_resolves_under_data_dir(tmp_path: Path) -> None:
    p = campaign_db_path(tmp_path, "neon-dreams")
    assert p == tmp_path / "campaigns" / "neon-dreams" / "state.db"


def test_open_engine_creates_parent_dirs(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    db_path = campaign_db_path(tmp_path, "neon-dreams")
    assert db_path.parent.is_dir()
    engine.dispose()


def test_init_db_creates_tables(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ).all()
    table_names = {row[0] for row in rows}
    assert {"campaign", "session", "scene", "turn"}.issubset(table_names)
    engine.dispose()


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    init_db(engine)  # second call must not raise
    engine.dispose()


def test_open_session_partial_unique_index(tmp_path: Path) -> None:
    """At most one session row with ended_at IS NULL per campaign."""
    from chrome_and_neon.state.models import Campaign, Session, utcnow

    engine = open_engine(tmp_path, "neon-dreams")
    init_db(engine)
    with SASession(engine) as db:
        c = Campaign(slug="neon-dreams", name="Neon Dreams")
        db.add(c)
        db.commit()
        db.refresh(c)
        assert c.id is not None

        s1 = Session(campaign_id=c.id)
        db.add(s1)
        db.commit()

        # Attempting a second open session must violate the partial unique index.
        db.add(Session(campaign_id=c.id))
        with pytest.raises(Exception) as exc_info:
            db.commit()
        assert "unique" in str(exc_info.value).lower()
        db.rollback()

        # Close the first session, then a new open one is allowed.
        db.refresh(s1)
        s1.ended_at = utcnow()
        db.add(s1)
        db.commit()

        db.add(Session(campaign_id=c.id))
        db.commit()  # should succeed
    engine.dispose()


class TestActiveSlugPointer:
    def test_get_returns_none_when_missing(self, tmp_path: Path) -> None:
        assert get_active_slug(tmp_path) is None

    def test_set_then_get_roundtrips(self, tmp_path: Path) -> None:
        set_active_slug(tmp_path, "neon-dreams")
        assert get_active_slug(tmp_path) == "neon-dreams"

    def test_set_overwrites(self, tmp_path: Path) -> None:
        set_active_slug(tmp_path, "first")
        set_active_slug(tmp_path, "second")
        assert get_active_slug(tmp_path) == "second"

    def test_clear_removes_pointer(self, tmp_path: Path) -> None:
        set_active_slug(tmp_path, "neon-dreams")
        clear_active_slug(tmp_path)
        assert get_active_slug(tmp_path) is None

    def test_clear_is_idempotent(self, tmp_path: Path) -> None:
        clear_active_slug(tmp_path)  # no-op when missing
        clear_active_slug(tmp_path)  # still no-op

    def test_strips_whitespace_on_read(self, tmp_path: Path) -> None:
        (tmp_path / "campaigns").mkdir()
        (tmp_path / "campaigns" / ".active").write_text("  neon-dreams\n", encoding="utf-8")
        assert get_active_slug(tmp_path) == "neon-dreams"

    def test_empty_file_reads_as_none(self, tmp_path: Path) -> None:
        (tmp_path / "campaigns").mkdir()
        (tmp_path / "campaigns" / ".active").write_text("", encoding="utf-8")
        assert get_active_slug(tmp_path) is None


class TestInitDbM6Migrations:
    """init_db must seed M6 schema additions (memory_record table + turn.summarized_at).

    The critical case is an M5-era DB that already has a `turn` table without
    `summarized_at` — `create_all` won't backfill the column, so init_db has to.
    """

    def _turn_columns(self, engine: Engine) -> set[str]:
        """Return the column-name set of the live `turn` table."""
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(turn)"))}

    @staticmethod
    def _column_type(engine: Engine, table: str, column: str) -> str:
        with engine.connect() as conn:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).all()
        for _cid, name, type_, _notnull, _dflt, _pk in rows:
            if name == column:
                return str(type_)
        raise AssertionError(f"column {column!r} not found on table {table!r}")

    def test_init_db_creates_memory_record_table(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            ).all()
        assert "memory_record" in {row[0] for row in rows}
        engine.dispose()

    def test_init_db_creates_turn_summarized_at_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "summarized_at" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_adds_summarized_at_to_existing_m5_db(self, tmp_path: Path) -> None:
        """Critical migration test: simulate a pre-A1 `turn` table and migrate it."""
        engine = open_engine(tmp_path, "neon-dreams")
        # Hand-roll the legacy turn table BEFORE calling init_db, so the
        # subsequent create_all sees it as already-existing and leaves it alone.
        # Minimal schema — enough to make create_all skip the table; not faithful
        # M5 layout.
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn ("
                    "id INTEGER PRIMARY KEY, "
                    "scene_id INTEGER, "
                    "ordinal INTEGER, "
                    "narration TEXT"
                    ")"
                )
            )
        # Sanity: the legacy table has no summarized_at yet.
        assert "summarized_at" not in self._turn_columns(engine)

        init_db(engine)

        assert "summarized_at" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_summarized_at(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        # Second call must NOT attempt to re-add the column (would raise
        # "duplicate column name" from SQLite).
        init_db(engine)
        assert "summarized_at" in self._turn_columns(engine)
        engine.dispose()

    def test_fresh_and_migrated_summarized_at_have_same_column_type(self, tmp_path: Path) -> None:
        """Fresh-DB and migrated-DB must produce the same `summarized_at` type string.

        Protects against `ALTER TABLE ... TYPE` drifting from what SQLModel's
        `create_all(...)` emits for the same Python field annotation.
        """
        # Fresh DB
        fresh = open_engine(tmp_path, "fresh-camp")
        init_db(fresh)
        fresh_type = self._column_type(fresh, "turn", "summarized_at")
        fresh.dispose()

        # Migrated DB (simulate M5-era schema without summarized_at)
        legacy = open_engine(tmp_path, "legacy-camp")
        with legacy.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn (id INTEGER PRIMARY KEY, scene_id INTEGER, "
                    "ordinal INTEGER, narration TEXT)"
                )
            )
        init_db(legacy)
        migrated_type = self._column_type(legacy, "turn", "summarized_at")
        legacy.dispose()

        assert fresh_type == migrated_type


class TestInitDbM7Migrations:
    """init_db must seed M7 schema additions (npc table + turn.speaker_npc_slug).

    Critical case: an M6-era DB that already has a `turn` table without
    `speaker_npc_slug` — `create_all` won't backfill the column.
    """

    def _turn_columns(self, engine: Engine) -> set[str]:
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(turn)"))}

    @staticmethod
    def _column_type(engine: Engine, table: str, column: str) -> str:
        with engine.connect() as conn:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).all()
        for _cid, name, type_, _notnull, _dflt, _pk in rows:
            if name == column:
                return str(type_)
        raise AssertionError(f"column {column!r} not found on table {table!r}")

    def test_init_db_creates_npc_table(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            ).all()
        assert "npc" in {row[0] for row in rows}
        engine.dispose()

    def test_init_db_creates_turn_speaker_npc_slug_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "speaker_npc_slug" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_adds_speaker_npc_slug_to_existing_m6_db(self, tmp_path: Path) -> None:
        """Simulate an M6-era `turn` table (has summarized_at but no
        speaker_npc_slug) and confirm the migration backfills the column."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn ("
                    "id INTEGER PRIMARY KEY, "
                    "scene_id INTEGER, "
                    "ordinal INTEGER, "
                    "narration TEXT, "
                    "summarized_at DATETIME"
                    ")"
                )
            )
        assert "speaker_npc_slug" not in self._turn_columns(engine)

        init_db(engine)

        assert "speaker_npc_slug" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_speaker_npc_slug(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        # Second call must NOT attempt to re-add the column (duplicate column
        # name on SQLite would raise).
        init_db(engine)
        assert "speaker_npc_slug" in self._turn_columns(engine)
        engine.dispose()

    def test_fresh_and_migrated_speaker_npc_slug_have_same_column_type(
        self, tmp_path: Path
    ) -> None:
        fresh = open_engine(tmp_path, "fresh-camp")
        init_db(fresh)
        fresh_type = self._column_type(fresh, "turn", "speaker_npc_slug")
        fresh.dispose()

        legacy = open_engine(tmp_path, "legacy-camp")
        with legacy.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn (id INTEGER PRIMARY KEY, scene_id INTEGER, "
                    "ordinal INTEGER, narration TEXT, summarized_at DATETIME)"
                )
            )
        init_db(legacy)
        migrated_type = self._column_type(legacy, "turn", "speaker_npc_slug")
        legacy.dispose()

        assert fresh_type == migrated_type


class TestInitDbM7_5Migrations:
    """init_db must add NPC.pronouns on pre-M7.5 DBs that already had an npc table.

    Critical case: a campaign DB from the first weeks of M7 play has an npc
    table but no pronouns column. create_all leaves existing tables alone,
    so init_db has to backfill.
    """

    def _npc_columns(self, engine: Engine) -> set[str]:
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}

    @staticmethod
    def _column_type(engine: Engine, table: str, column: str) -> str:
        with engine.connect() as conn:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).all()
        for _cid, name, type_, _notnull, _dflt, _pk in rows:
            if name == column:
                return str(type_)
        raise AssertionError(f"column {column!r} not found on table {table!r}")

    def test_init_db_creates_npc_pronouns_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "pronouns" in self._npc_columns(engine)
        engine.dispose()

    def test_init_db_adds_pronouns_to_existing_m7_npc_table(self, tmp_path: Path) -> None:
        """Simulate an M7-era `npc` table without pronouns and confirm migration adds it."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE npc ("
                    "id INTEGER PRIMARY KEY, "
                    "slug VARCHAR(100) UNIQUE, "
                    "name VARCHAR(200), "
                    "role VARCHAR(100), "
                    "dossier_text TEXT, "
                    "model_override VARCHAR(200), "
                    "temperature_override FLOAT, "
                    "created_at DATETIME"
                    ")"
                )
            )
        assert "pronouns" not in self._npc_columns(engine)

        init_db(engine)

        assert "pronouns" in self._npc_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_npc_pronouns(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        # Second call must not try to re-add the column.
        init_db(engine)
        assert "pronouns" in self._npc_columns(engine)
        engine.dispose()

    def test_fresh_and_migrated_pronouns_have_same_column_type(self, tmp_path: Path) -> None:
        fresh = open_engine(tmp_path, "fresh-camp")
        init_db(fresh)
        fresh_type = self._column_type(fresh, "npc", "pronouns")
        fresh.dispose()

        legacy = open_engine(tmp_path, "legacy-camp")
        with legacy.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE npc ("
                    "id INTEGER PRIMARY KEY, slug VARCHAR(100), name VARCHAR(200), "
                    "role VARCHAR(100), dossier_text TEXT, "
                    "model_override VARCHAR(200), temperature_override FLOAT, "
                    "created_at DATETIME)"
                )
            )
        init_db(legacy)
        migrated_type = self._column_type(legacy, "npc", "pronouns")
        legacy.dispose()

        assert fresh_type == migrated_type

    def test_init_db_creates_npc_personality_notes_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "personality_notes" in self._npc_columns(engine)
        engine.dispose()

    def test_init_db_adds_personality_notes_to_existing_npc_table(self, tmp_path: Path) -> None:
        """Pre-M7.5-personality `npc` tables lack personality_notes; migrate."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE npc ("
                    "id INTEGER PRIMARY KEY, "
                    "slug VARCHAR(100) UNIQUE, "
                    "name VARCHAR(200), "
                    "role VARCHAR(100), "
                    "pronouns VARCHAR(40), "
                    "dossier_text TEXT, "
                    "model_override VARCHAR(200), "
                    "temperature_override FLOAT, "
                    "created_at DATETIME"
                    ")"
                )
            )
        assert "personality_notes" not in self._npc_columns(engine)
        init_db(engine)
        assert "personality_notes" in self._npc_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_personality_notes(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        init_db(engine)
        assert "personality_notes" in self._npc_columns(engine)
        engine.dispose()


class TestInitDbM7_5_N_Migrations:
    """init_db must add the tracing/debugging columns:

    - Turn.trace_path -- per-turn JSONL file location (nullable; pre-trace
      turns have None)
    - ValidationAttempt.validator_reasoning -- persist the N1 CoT field
      directly on the row so drift investigation doesn't require the
      trace file
    - ValidationAttempt.raw_validator_completion -- raw LLM output before
      strip_json_fences + parse, for debugging fence/parse failures

    Critical case: a campaign DB predating M7.5-N already has `turn` and
    `validation_attempt` tables; `create_all` leaves them alone, so init_db
    has to backfill.
    """

    def _turn_columns(self, engine: Engine) -> set[str]:
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(turn)"))}

    def _va_columns(self, engine: Engine) -> set[str]:
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(validation_attempt)"))}

    @staticmethod
    def _column_type(engine: Engine, table: str, column: str) -> str:
        with engine.connect() as conn:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).all()
        for _cid, name, type_, _notnull, _dflt, _pk in rows:
            if name == column:
                return str(type_)
        raise AssertionError(f"column {column!r} not found on table {table!r}")

    def test_init_db_creates_turn_trace_path_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "trace_path" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_adds_trace_path_to_existing_turn_table(self, tmp_path: Path) -> None:
        """Simulate a pre-N `turn` table (has M7 fields but no trace_path)."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn ("
                    "id INTEGER PRIMARY KEY, "
                    "scene_id INTEGER, "
                    "ordinal INTEGER, "
                    "narration TEXT, "
                    "summarized_at DATETIME, "
                    "speaker_npc_slug VARCHAR(100)"
                    ")"
                )
            )
        assert "trace_path" not in self._turn_columns(engine)
        init_db(engine)
        assert "trace_path" in self._turn_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_trace_path(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        init_db(engine)
        assert "trace_path" in self._turn_columns(engine)
        engine.dispose()

    def test_fresh_and_migrated_trace_path_have_same_column_type(self, tmp_path: Path) -> None:
        fresh = open_engine(tmp_path, "fresh-camp")
        init_db(fresh)
        fresh_type = self._column_type(fresh, "turn", "trace_path")
        fresh.dispose()

        legacy = open_engine(tmp_path, "legacy-camp")
        with legacy.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE turn (id INTEGER PRIMARY KEY, scene_id INTEGER, "
                    "ordinal INTEGER, narration TEXT, summarized_at DATETIME, "
                    "speaker_npc_slug VARCHAR(100))"
                )
            )
        init_db(legacy)
        migrated_type = self._column_type(legacy, "turn", "trace_path")
        legacy.dispose()
        assert fresh_type == migrated_type

    def test_init_db_creates_validator_reasoning_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "validator_reasoning" in self._va_columns(engine)
        engine.dispose()

    def test_init_db_creates_raw_validator_completion_on_fresh_db(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        assert "raw_validator_completion" in self._va_columns(engine)
        engine.dispose()

    def test_init_db_adds_new_va_columns_to_existing_table(self, tmp_path: Path) -> None:
        """Simulate a pre-N validation_attempt table and confirm both columns added."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE validation_attempt ("
                    "id INTEGER PRIMARY KEY, "
                    "scene_id INTEGER, "
                    "turn_id INTEGER, "
                    "attempt_ordinal INTEGER, "
                    "rejected_narration TEXT, "
                    "category VARCHAR(40), "
                    "reason TEXT, "
                    "citation_book VARCHAR(100), "
                    "citation_page INTEGER, "
                    "citation_section VARCHAR(200), "
                    "validator_model VARCHAR(200), "
                    "created_at DATETIME"
                    ")"
                )
            )
        assert "validator_reasoning" not in self._va_columns(engine)
        assert "raw_validator_completion" not in self._va_columns(engine)
        init_db(engine)
        assert "validator_reasoning" in self._va_columns(engine)
        assert "raw_validator_completion" in self._va_columns(engine)
        engine.dispose()

    def test_init_db_is_idempotent_for_va_columns(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        init_db(engine)
        assert "validator_reasoning" in self._va_columns(engine)
        assert "raw_validator_completion" in self._va_columns(engine)
        engine.dispose()

    def test_init_db_creates_npc_retired_at_on_fresh_db(self, tmp_path: Path) -> None:
        """NPC.retired_at column must exist on fresh DBs (soft-delete for NPCs)."""
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        with engine.connect() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}
        assert "retired_at" in cols
        engine.dispose()

    def test_init_db_adds_retired_at_to_existing_npc_table(self, tmp_path: Path) -> None:
        """Pre-N+ NPC tables (with pronouns + personality_notes but no
        retired_at) must be migrated in place."""
        engine = open_engine(tmp_path, "neon-dreams")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE npc ("
                    "id INTEGER PRIMARY KEY, "
                    "slug VARCHAR(100) UNIQUE, "
                    "name VARCHAR(200), "
                    "role VARCHAR(100), "
                    "pronouns VARCHAR(40), "
                    "personality_notes VARCHAR(800), "
                    "dossier_text TEXT, "
                    "model_override VARCHAR(200), "
                    "temperature_override FLOAT, "
                    "created_at DATETIME"
                    ")"
                )
            )
        with engine.connect() as conn:
            cols_before = {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}
        assert "retired_at" not in cols_before
        init_db(engine)
        with engine.connect() as conn:
            cols_after = {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}
        assert "retired_at" in cols_after
        engine.dispose()

    def test_init_db_is_idempotent_for_retired_at(self, tmp_path: Path) -> None:
        engine = open_engine(tmp_path, "neon-dreams")
        init_db(engine)
        init_db(engine)
        with engine.connect() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(npc)"))}
        assert "retired_at" in cols
        engine.dispose()

    def test_fresh_and_migrated_validator_reasoning_have_same_column_type(
        self, tmp_path: Path
    ) -> None:
        fresh = open_engine(tmp_path, "fresh-camp")
        init_db(fresh)
        fresh_type = self._column_type(fresh, "validation_attempt", "validator_reasoning")
        fresh.dispose()

        legacy = open_engine(tmp_path, "legacy-camp")
        with legacy.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE validation_attempt ("
                    "id INTEGER PRIMARY KEY, scene_id INTEGER, turn_id INTEGER, "
                    "attempt_ordinal INTEGER, rejected_narration TEXT, "
                    "category VARCHAR(40), reason TEXT, "
                    "citation_book VARCHAR(100), citation_page INTEGER, "
                    "citation_section VARCHAR(200), validator_model VARCHAR(200), "
                    "created_at DATETIME)"
                )
            )
        init_db(legacy)
        migrated_type = self._column_type(legacy, "validation_attempt", "validator_reasoning")
        legacy.dispose()
        assert fresh_type == migrated_type
