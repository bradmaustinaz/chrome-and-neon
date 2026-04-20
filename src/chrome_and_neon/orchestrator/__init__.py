"""Orchestrator package — coordinates typed agents + validator + state.

M5 shipped `run_dm_turn`. M6 adds `maybe_summarize_scene` — the scene-end
summarizer trigger. D13 will wire it into `run_dm_turn`'s post-pass hook.
"""

from chrome_and_neon.orchestrator.run_dm_turn import (
    DMTurnResult,
    ValidatorExhaustedError,
    run_dm_turn,
)
from chrome_and_neon.orchestrator.summarize_scene import maybe_summarize_scene

__all__ = [
    "DMTurnResult",
    "ValidatorExhaustedError",
    "maybe_summarize_scene",
    "run_dm_turn",
]
