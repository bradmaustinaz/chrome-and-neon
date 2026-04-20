"""Orchestrator package — coordinates typed agents + validator + state.

M5 has one entry: `run_dm_turn`. Future milestones add multi-agent
coordination (NPC delegation, summarization) here.
"""

from chrome_and_neon.orchestrator.run_dm_turn import (
    DMTurnResult,
    ValidatorExhaustedError,
    run_dm_turn,
)

__all__ = [
    "DMTurnResult",
    "ValidatorExhaustedError",
    "run_dm_turn",
]
