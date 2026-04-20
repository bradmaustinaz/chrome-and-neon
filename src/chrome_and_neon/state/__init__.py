"""Persistence layer. See models.py, db.py, repo.py."""

from chrome_and_neon.state.db import (
    campaign_db_path,
    campaign_dir,
    clear_active_slug,
    get_active_slug,
    init_db,
    open_engine,
    set_active_slug,
)
from chrome_and_neon.state.models import (
    Campaign,
    MemoryRecord,
    Scene,
    Session,
    Turn,
    ValidationAttempt,
    slugify,
    utcnow,
)
from chrome_and_neon.state.repo import (
    CampaignExistsError,
    CampaignInfo,
    backfill_validation_attempt_turn_ids,
    create_campaign,
    ensure_open_session_and_scene,
    list_campaigns,
    record_turn,
    record_validation_attempt,
)

__all__ = [
    "Campaign",
    "CampaignExistsError",
    "CampaignInfo",
    "MemoryRecord",
    "Scene",
    "Session",
    "Turn",
    "ValidationAttempt",
    "backfill_validation_attempt_turn_ids",
    "campaign_db_path",
    "campaign_dir",
    "clear_active_slug",
    "create_campaign",
    "ensure_open_session_and_scene",
    "get_active_slug",
    "init_db",
    "list_campaigns",
    "open_engine",
    "record_turn",
    "record_validation_attempt",
    "set_active_slug",
    "slugify",
    "utcnow",
]
