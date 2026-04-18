"""SQLModel schema for campaign state.

One SQLite DB per campaign lives at `data/campaigns/<slug>/state.db`.
Tables: campaign (one row), session (many), scene (many), turn (many).
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["slugify"]


def slugify(name: str) -> str:
    """Turn a human name into a filesystem-safe slug.

    Lowercase ASCII, words separated by `-`. Rejects names that normalize
    to empty so callers get a clear failure instead of a silent empty dir.
    """
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    lowered = ascii_only.lower()
    # Convert word separators (spaces, underscores, dashes) to a marker
    with_markers = re.sub(r"[\s_-]+", "-", lowered)
    # Remove all other non-alphanumeric (punctuation, apostrophes, etc)
    cleaned = re.sub(r"[^a-z0-9-]", "", with_markers)
    # Collapse consecutive dashes and strip edges
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    if not cleaned:
        raise ValueError(f"slugify: {name!r} reduces to an empty slug")
    return cleaned
