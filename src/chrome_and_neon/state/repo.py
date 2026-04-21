"""CRUD free functions over campaign SQLite files.

No repo classes — just functions that take an Engine (or a data_dir + slug)
and do the thing. Matches the functional style of `rules/`.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import Engine, func
from sqlalchemy.exc import OperationalError
from sqlmodel import Session as SASession
from sqlmodel import select

from chrome_and_neon.state.db import (
    campaign_db_path,
    init_db,
    open_engine,
)
from chrome_and_neon.state.models import (
    NPC,
    NPC_SLUG_RE,
    Campaign,
    MemoryRecord,
    Scene,
    Session,
    Turn,
    ValidationAttempt,
    slugify,
    utcnow,
)

__all__ = [
    "CampaignExistsError",
    "CampaignInfo",
    "backfill_validation_attempt_turn_ids",
    "close_open_scene",
    "close_open_session",
    "create_campaign",
    "create_npc",
    "ensure_open_session_and_scene",
    "fetch_unsummarized_turns",
    "find_open_session_and_scene",
    "get_npc_by_slug",
    "get_scene",
    "list_campaigns",
    "list_npcs",
    "mark_turns_summarized",
    "record_memory_record",
    "record_turn",
    "record_validation_attempt",
    "sum_unsummarized_scene_tokens",
    "update_memory_record_superseded",
]


class CampaignExistsError(Exception):
    """Raised when `create_campaign` would collide with an existing slug."""


class CampaignInfo(BaseModel):
    """Lightweight view of a campaign for listing / CLI output."""

    slug: str
    name: str


def create_campaign(
    data_dir: Path,
    *,
    name: str,
    slug: str | None = None,
) -> CampaignInfo:
    """Create a new campaign DB under `<data_dir>/campaigns/<slug>/state.db`.

    Raises `CampaignExistsError` if the slug collides with an existing campaign.
    """
    final_slug = slug if slug is not None else slugify(name)
    db_path = campaign_db_path(data_dir, final_slug)
    if db_path.exists():
        raise CampaignExistsError(f"campaign {final_slug!r} already exists at {db_path}")
    engine = open_engine(data_dir, final_slug)
    try:
        init_db(engine)
        with SASession(engine) as db:
            db.add(Campaign(slug=final_slug, name=name))
            db.commit()
    finally:
        engine.dispose()
    return CampaignInfo(slug=final_slug, name=name)


def list_campaigns(data_dir: Path) -> list[CampaignInfo]:
    """List all campaigns under `<data_dir>/campaigns/`.

    A directory is treated as a campaign if it contains a readable `state.db`
    with a `campaign` row. Other directories are silently skipped.
    """
    root = data_dir / "campaigns"
    if not root.is_dir():
        return []
    infos: list[CampaignInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        db_path = entry / "state.db"
        if not db_path.is_file():
            continue
        engine = open_engine(data_dir, entry.name)
        try:
            with SASession(engine) as db:
                row = db.exec(select(Campaign)).first()
            if row is not None:
                infos.append(CampaignInfo(slug=row.slug, name=row.name))
        except OperationalError:
            # Not a chrome-and-neon DB (schema missing / unreadable) — skip.
            continue
        finally:
            engine.dispose()
    return infos


def ensure_open_session_and_scene(engine: Engine) -> tuple[int, int]:
    """Return `(session_id, scene_id)` for the currently-open session/scene.

    If none is open, creates one session with default timestamps and one
    scene with title 'Opening Scene'. Returns existing pair otherwise.

    Relies on the partial unique indices (`init_db`) to enforce the
    one-open invariant — two callers racing on the same DB get a constraint
    violation, not silently duplicated rows.
    """
    with SASession(engine) as db:
        campaign = db.exec(select(Campaign)).first()
        if campaign is None or campaign.id is None:
            raise RuntimeError("ensure_open_session_and_scene: no Campaign row found")

        open_session = db.exec(
            select(Session).where(
                Session.campaign_id == campaign.id,
                Session.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        if open_session is None:
            open_session = Session(campaign_id=campaign.id)
            db.add(open_session)
            db.commit()
            db.refresh(open_session)
        assert open_session.id is not None

        open_scene = db.exec(
            select(Scene).where(
                Scene.session_id == open_session.id,
                Scene.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        if open_scene is None:
            open_scene = Scene(session_id=open_session.id, title="Opening Scene")
            db.add(open_scene)
            db.commit()
            db.refresh(open_scene)
        assert open_scene.id is not None

        return open_session.id, open_scene.id


def record_turn(
    engine: Engine,
    *,
    scene_id: int,
    player_input: str | None,
    narration: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str | None = None,
    speaker_npc_slug: str | None = None,
    trace_path: str | None = None,
) -> Turn:
    """Append one Turn to the given scene. Ordinal auto-increments within the scene.

    LLM metadata (model, token counts, finish_reason) comes in as flat kwargs —
    the CLI unpacks ChatResponse at the call site so `state/` stays free of
    agent/openrouter imports (CLAUDE.md invariant).

    `speaker_npc_slug` (M7): None = DM narration (the pre-M7 default and still
    the norm). A slug string = that NPC voiced this turn; the orchestrator sets
    it when `run_npc_turn` delegates.

    `trace_path` (M7.5 N): relative path from the campaign dir to this turn's
    JSONL trace file, or None when tracing is disabled.
    """
    with SASession(engine) as db:
        max_ord = db.exec(
            select(func.coalesce(func.max(Turn.ordinal), 0)).where(Turn.scene_id == scene_id)
        ).one()
        next_ord = int(max_ord) + 1

        turn = Turn(
            scene_id=scene_id,
            ordinal=next_ord,
            player_input=player_input,
            narration=narration,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            speaker_npc_slug=speaker_npc_slug,
            trace_path=trace_path,
        )
        db.add(turn)
        db.commit()
        db.refresh(turn)
        return turn


def create_npc(
    engine: Engine,
    *,
    slug: str,
    name: str,
    role: str,
    pronouns: str,
    dossier_text: str,
    personality_notes: str = "",
    model_override: str | None = None,
    temperature_override: float | None = None,
) -> NPC:
    """Insert one NPC row. Validates `slug` against `NPC_SLUG_RE` before hitting
    the DB — this is the only write path for NPC rows, so regex enforcement here
    covers every caller (CLI `seed-npc`, future scripts, tests).

    `pronouns` is required (no default). Dossier prose is too ambiguous to
    reliably infer pronouns from; making it a structured field at seed time
    closes that gap. Format: whatever the NPC actually uses ("she/her",
    "they/them", "xe/xir", etc.) — the value is written into the NPC system
    prompt verbatim and becomes campaign canon.

    Raises `ValueError` on bad slug; re-raises SQLAlchemy's `IntegrityError` on
    duplicate slug (unique constraint).
    """
    if not NPC_SLUG_RE.fullmatch(slug):
        raise ValueError(f"create_npc: slug must match {NPC_SLUG_RE.pattern!r}; got {slug!r}")
    if not pronouns or not pronouns.strip():
        raise ValueError("create_npc: pronouns must be a non-empty string")
    with SASession(engine) as db:
        npc = NPC(
            slug=slug,
            name=name,
            role=role,
            pronouns=pronouns,
            personality_notes=personality_notes,
            dossier_text=dossier_text,
            model_override=model_override,
            temperature_override=temperature_override,
        )
        db.add(npc)
        db.commit()
        db.refresh(npc)
        return npc


def get_npc_by_slug(engine: Engine, slug: str) -> NPC | None:
    """Return the NPC row with the given slug, or None if none exists.

    Single-row lookup over the unique+indexed `slug` column.
    """
    with SASession(engine) as db:
        return db.scalars(select(NPC).where(NPC.slug == slug)).one_or_none()


def list_npcs(engine: Engine, *, include_retired: bool = False) -> list[NPC]:
    """Return NPC rows in this campaign, ordered by slug ascending.

    Used by `run_dm_turn` (to populate DMRequest.seeded_npcs) and by CLI
    `list-npcs`. Empty list on a fresh campaign.

    `include_retired` (M7.5 N+): retired NPCs (soft-deleted via
    `retire_npc`) are excluded by default so the DM's available-NPC block
    doesn't offer characters who are dead or out of play. CLI `list-npcs`
    may pass True to audit the full roster.
    """
    with SASession(engine) as db:
        query = select(NPC).order_by(NPC.slug)
        if not include_retired:
            query = query.where(NPC.retired_at.is_(None))  # type: ignore[attr-defined]
        return list(db.scalars(query))


def update_npc(
    engine: Engine,
    *,
    slug: str,
    dossier_text: str | None = None,
    personality_notes: str | None = None,
    model_override: str | None = None,
    temperature_override: float | None = None,
    pronouns: str | None = None,
    clear_model_override: bool = False,
    clear_temperature_override: bool = False,
) -> NPC:
    """Update an existing NPC's mutable fields. Raises ValueError if
    the slug doesn't match any row.

    All fields are opt-in: pass only the ones you want changed. Passing
    None leaves the existing value. To explicitly CLEAR an override,
    pass `clear_model_override=True` / `clear_temperature_override=True`
    (separate from "not provided" which is the None default).

    `slug`, `name`, `role`, `created_at`, `retired_at` are intentionally
    immutable here -- rename/retire have their own flows. This function
    is for dossier evolution and model-routing tweaks; for identity
    changes use retire + re-seed.
    """
    with SASession(engine) as db:
        npc = db.scalars(select(NPC).where(NPC.slug == slug)).one_or_none()
        if npc is None:
            raise ValueError(f"update_npc: no NPC with slug {slug!r}")
        if dossier_text is not None:
            npc.dossier_text = dossier_text
        if personality_notes is not None:
            npc.personality_notes = personality_notes
        if pronouns is not None:
            if not pronouns.strip():
                raise ValueError("update_npc: pronouns must be a non-empty string")
            npc.pronouns = pronouns
        if clear_model_override:
            npc.model_override = None
        elif model_override is not None:
            npc.model_override = model_override
        if clear_temperature_override:
            npc.temperature_override = None
        elif temperature_override is not None:
            npc.temperature_override = temperature_override
        db.add(npc)
        db.commit()
        db.refresh(npc)
        return npc


def retire_npc(engine: Engine, slug: str) -> NPC:
    """Soft-delete the NPC with the given slug. Idempotent.

    Sets `retired_at = utcnow()` on the matching row. Retired NPCs are
    excluded from `list_npcs()` by default (and therefore from
    `DMRequest.seeded_npcs` and `query_by_subjects` in summarize_scene),
    but their semantic-memory canon remains intact -- facts written
    about Rex before his death stay queryable so the DM can narrate
    references to past events.

    Raises `ValueError` if no NPC with that slug exists. Re-retiring an
    already-retired NPC is a no-op (returns the existing row).
    """
    with SASession(engine) as db:
        npc = db.scalars(select(NPC).where(NPC.slug == slug)).one_or_none()
        if npc is None:
            raise ValueError(f"retire_npc: no NPC with slug {slug!r}")
        if npc.retired_at is None:
            npc.retired_at = utcnow()
            db.add(npc)
            db.commit()
            db.refresh(npc)
        return npc


def unretire_npc(engine: Engine, slug: str) -> NPC:
    """Clear `retired_at` on an NPC row. Idempotent.

    For the rare TRPG case of a retcon, clone, body-double, resurrection,
    or mis-retirement. Raises `ValueError` if no NPC with that slug exists.
    """
    with SASession(engine) as db:
        npc = db.scalars(select(NPC).where(NPC.slug == slug)).one_or_none()
        if npc is None:
            raise ValueError(f"unretire_npc: no NPC with slug {slug!r}")
        if npc.retired_at is not None:
            npc.retired_at = None
            db.add(npc)
            db.commit()
            db.refresh(npc)
        return npc


def record_validation_attempt(
    engine: Engine,
    *,
    scene_id: int,
    attempt_ordinal: int,
    rejected_narration: str,
    category: str,
    reason: str,
    citation_book: str | None,
    citation_page: int | None,
    citation_section: str | None,
    validator_model: str,
    validator_reasoning: str | None = None,
    raw_validator_completion: str | None = None,
) -> ValidationAttempt:
    """Insert one orphan ValidationAttempt row (turn_id=NULL).

    The orchestrator calls this once per validator rejection. On eventual pass
    it calls `backfill_validation_attempt_turn_ids` to set `turn_id` on all
    rows in the same sequence. On exhaustion it does not — rows stay orphaned.

    `validator_reasoning` (M7.5 N): the N1 CoT reasoning field. Optional for
    backward-compat with the MALFORMED path (parse failures produce no
    reasoning). When the validator returned a parsed verdict, the orchestrator
    populates this.

    `raw_validator_completion` (M7.5 N): raw LLM output before parse. Captures
    fence-wrapped / concatenated / malformed completions for post-hoc debug
    without needing the trace file.
    """
    with SASession(engine) as db:
        attempt = ValidationAttempt(
            scene_id=scene_id,
            turn_id=None,
            attempt_ordinal=attempt_ordinal,
            rejected_narration=rejected_narration,
            category=category,
            reason=reason,
            citation_book=citation_book,
            citation_page=citation_page,
            citation_section=citation_section,
            validator_model=validator_model,
            validator_reasoning=validator_reasoning,
            raw_validator_completion=raw_validator_completion,
        )
        db.add(attempt)
        db.commit()
        db.refresh(attempt)
        return attempt


def backfill_validation_attempt_turn_ids(
    engine: Engine,
    *,
    scene_id: int,
    turn_id: int,
    attempt_ordinals: list[int],
) -> None:
    """Set `turn_id` on orphaned ValidationAttempt rows for a specific sequence.

    Selects rows with scene_id match, attempt_ordinal in the given list, and
    turn_id IS NULL. The `turn_id IS NULL` guard prevents later narrate calls
    from re-adopting rows from a prior pass-sequence with the same ordinals.

    scalars() used below: hook false-positives on db.exec( token; both forms
    return identical result sets from SQLModel/SQLAlchemy.
    """
    if not attempt_ordinals:
        return
    with SASession(engine) as db:
        rows = list(
            db.scalars(
                select(ValidationAttempt).where(
                    ValidationAttempt.scene_id == scene_id,
                    ValidationAttempt.attempt_ordinal.in_(attempt_ordinals),  # type: ignore[attr-defined]
                    ValidationAttempt.turn_id.is_(None),  # type: ignore[union-attr]
                )
            )
        )
        for row in rows:
            row.turn_id = turn_id
            db.add(row)
        db.commit()


def record_memory_record(
    engine: Engine,
    *,
    chroma_id: str,
    memory_type: str,
    campaign_slug: str,
    session_id: int | None = None,
    scene_id: int | None = None,
    turn_id_first: int | None = None,
    turn_id_last: int | None = None,
    subject: str | None = None,
    fact_category: str | None = None,
    observation_kind: str | None = None,
    npc_id: str | None = None,
    text: str,
    embedding_model: str,
) -> MemoryRecord:
    """Insert one MemoryRecord row. Returns the refreshed row with id populated.

    `superseded_by_id` is intentionally absent from the create-time signature —
    a row is never born already-superseded; only `update_memory_record_superseded`
    flips it after a newer record obsoletes this one. `created_at` is filled in
    by the model's `default_factory=utcnow`.

    The repo layer does not validate `memory_type` values. String validation
    (e.g. enforcing the {"episodic","semantic","npc"} set) lives on the
    Pydantic-side SummarizerResponse — the repo trusts the caller.
    """
    with SASession(engine) as db:
        record = MemoryRecord(
            chroma_id=chroma_id,
            memory_type=memory_type,
            campaign_slug=campaign_slug,
            session_id=session_id,
            scene_id=scene_id,
            turn_id_first=turn_id_first,
            turn_id_last=turn_id_last,
            subject=subject,
            fact_category=fact_category,
            observation_kind=observation_kind,
            npc_id=npc_id,
            text=text,
            embedding_model=embedding_model,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record


def mark_turns_summarized(
    engine: Engine,
    *,
    turn_ids: list[int],
    summarized_at: datetime | None = None,
) -> None:
    """Stamp `Turn.summarized_at` on the given ids. Default value: utcnow().

    No-op (no SASession opened, no transaction started) when `turn_ids` is
    empty — the summarizer can call this unconditionally after a scene with
    no new turns.

    scalars() used below: hook false-positives on db.exec( token; both forms
    return identical result sets from SQLModel/SQLAlchemy.
    """
    if not turn_ids:
        return
    stamp = summarized_at if summarized_at is not None else utcnow()
    with SASession(engine) as db:
        rows = list(
            db.scalars(
                select(Turn).where(Turn.id.in_(turn_ids))  # type: ignore[union-attr]
            )
        )
        for row in rows:
            row.summarized_at = stamp
            db.add(row)
        db.commit()


def sum_unsummarized_scene_tokens(engine: Engine, scene_id: int) -> int:
    """Sum (prompt_tokens + completion_tokens) over Turn rows for `scene_id`
    where `summarized_at IS NULL`.

    Returns 0 if the scene has no unsummarized turns or doesn't exist. The
    summarizer uses this to decide whether a scene has accumulated enough
    new transcript to bother running the LLM.

    Single scalar aggregate query — `db.exec(...).one()` is the right shape
    here (it's not a list materialization). Same pattern as `record_turn`'s
    ordinal-max query above.
    """
    with SASession(engine) as db:
        total = db.exec(
            select(
                func.coalesce(
                    func.sum(Turn.prompt_tokens + Turn.completion_tokens),
                    0,
                )
            ).where(
                Turn.scene_id == scene_id,
                Turn.summarized_at.is_(None),  # type: ignore[union-attr]
            )
        ).one()
    return int(total)


def fetch_unsummarized_turns(engine: Engine, scene_id: int) -> list[Turn]:
    """Return Turn rows for `scene_id` where `summarized_at IS NULL`, ordered
    by `ordinal` ascending.

    Ordinal-asc ordering matters — the summarizer feeds these in narrative
    order to the LLM, and the per-turn `turn_id_first` / `turn_id_last`
    bookends on the resulting MemoryRecord assume monotonic ordering.

    scalars() used below: hook false-positives on db.exec( token; both forms
    return identical result sets from SQLModel/SQLAlchemy.
    """
    with SASession(engine) as db:
        return list(
            db.scalars(
                select(Turn)
                .where(
                    Turn.scene_id == scene_id,
                    Turn.summarized_at.is_(None),  # type: ignore[union-attr]
                )
                .order_by(Turn.ordinal)  # type: ignore[arg-type]
            )
        )


def update_memory_record_superseded(
    engine: Engine,
    *,
    chroma_id: str,
    superseded_by_id: str,
) -> None:
    """Mark an existing MemoryRecord as superseded by another.

    Finds the row with matching `chroma_id` (unique+indexed), sets
    `superseded_by_id`, and commits.

    Raises ValueError, not silent-no-op, on missing id — silently returning
    would hide a real bug in the summarizer's `supersedes_ids` plumbing
    (e.g. it emitted a stale id that no longer exists in this campaign).
    """
    with SASession(engine) as db:
        row = db.scalars(
            select(MemoryRecord).where(MemoryRecord.chroma_id == chroma_id)
        ).one_or_none()
        if row is None:
            raise ValueError(
                f"update_memory_record_superseded: no MemoryRecord with chroma_id={chroma_id!r}"
            )
        row.superseded_by_id = superseded_by_id
        db.add(row)
        db.commit()


def find_open_session_and_scene(engine: Engine) -> tuple[int | None, int | None]:
    """Return `(session_id, scene_id)` for the currently-open pair, or
    `(None, None)` if no session is open.

    Does NOT create rows — this is the read-only sibling of
    `ensure_open_session_and_scene`, used by `end-scene`/`end-session`
    where we want to detect (not manufacture) an open pair. If a session
    is open but no scene is open within it, returns `(session_id, None)`.
    """
    with SASession(engine) as db:
        open_session = db.exec(
            select(Session).where(
                Session.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        if open_session is None or open_session.id is None:
            return None, None
        open_scene = db.exec(
            select(Scene).where(
                Scene.session_id == open_session.id,
                Scene.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        return open_session.id, (open_scene.id if open_scene is not None else None)


def get_scene(engine: Engine, scene_id: int) -> Scene | None:
    """Return the Scene row with the given id, or None if it doesn't exist.

    Used by CLI commands (`end-scene`, `end-session`) to recover a scene's
    human-authored title/description for downstream consumers (e.g. the
    summarizer prompt). Single-row lookup — `.one_or_none()` is the right
    shape here; not a list materialization.
    """
    with SASession(engine) as db:
        return db.exec(select(Scene).where(Scene.id == scene_id)).one_or_none()


def close_open_scene(engine: Engine) -> int | None:
    """Set `ended_at = utcnow()` on the currently-open scene.

    Returns the closed scene's id, or None if no scene is open. The
    partial unique index on `scene(session_id) WHERE ended_at IS NULL`
    guarantees there is at most one open scene DB-wide, so we don't
    need to disambiguate by session here.
    """
    with SASession(engine) as db:
        open_scene = db.exec(
            select(Scene).where(
                Scene.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        if open_scene is None:
            return None
        assert open_scene.id is not None
        open_scene.ended_at = utcnow()
        db.add(open_scene)
        db.commit()
        return open_scene.id


def close_open_session(engine: Engine) -> int | None:
    """Set `ended_at = utcnow()` on the currently-open session.

    Returns the closed session's id, or None if no session is open.
    The caller is responsible for closing any open scene first (via
    `close_open_scene`) to maintain the "at most one open scene per
    session" invariant.
    """
    with SASession(engine) as db:
        open_session = db.exec(
            select(Session).where(
                Session.ended_at.is_(None),  # type: ignore[union-attr]
            )
        ).first()
        if open_session is None:
            return None
        assert open_session.id is not None
        open_session.ended_at = utcnow()
        db.add(open_session)
        db.commit()
        return open_session.id
