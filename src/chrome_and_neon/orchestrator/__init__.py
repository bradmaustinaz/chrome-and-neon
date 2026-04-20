"""Orchestrator package — coordinates typed agents + validator + state.

M5 shipped `run_dm_turn`. M6 added `maybe_summarize_scene` — the scene-end
summarizer trigger. M7 adds `run_npc_turn` — one NPC-voiced dialog turn,
called by `run_dm_turn` for each DelegatedLine the DM emitted.
"""

from chrome_and_neon.orchestrator.run_dm_turn import (
    DMTurnResult,
    ValidatorExhaustedError,
    run_dm_turn,
)
from chrome_and_neon.orchestrator.run_npc_turn import (
    NpcTurnResult,
    run_npc_turn,
)
from chrome_and_neon.orchestrator.summarize_scene import maybe_summarize_scene

# DMTurnResult forward-references NpcTurnResult (to avoid an import cycle).
# Resolve the forward ref once both classes are loaded.
DMTurnResult.model_rebuild()

__all__ = [
    "DMTurnResult",
    "NpcTurnResult",
    "ValidatorExhaustedError",
    "maybe_summarize_scene",
    "run_dm_turn",
    "run_npc_turn",
]
