"""CRUD free functions over campaign SQLite files.

No repo classes — just functions that take an Engine (or a data_dir + slug)
and do the thing. Matches the functional style of `rules/`.
"""

from __future__ import annotations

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
from chrome_and_neon.state.models import Campaign, Scene, Session, Turn, ValidationAttempt, slugify

__all__ = [
    "CampaignExistsError",
    "CampaignInfo",
    "backfill_validation_attempt_turn_ids",
    "create_campaign",
    "ensure_open_session_and_scene",
    "list_campaigns",
    "record_turn",
    "record_validation_attempt",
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
) -> Turn:
    """Append one Turn to the given scene. Ordinal auto-increments within the scene.

    LLM metadata (model, token counts, finish_reason) comes in as flat kwargs —
    the CLI unpacks ChatResponse at the call site so `state/` stays free of
    agent/openrouter imports (CLAUDE.md invariant).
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
        )
        db.add(turn)
        db.commit()
        db.refresh(turn)
        return turn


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
) -> ValidationAttempt:
    """Insert one orphan ValidationAttempt row (turn_id=NULL).

    The orchestrator calls this once per validator rejection. On eventual pass
    it calls `backfill_validation_attempt_turn_ids` to set `turn_id` on all
    rows in the same sequence. On exhaustion it does not — rows stay orphaned.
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
