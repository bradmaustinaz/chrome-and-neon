"""Opt-in smoke tests that hit the real OpenRouter API.

These are skipped by default. To run them:

    export CHROME_NEON_RUN_SMOKE=1
    export OPENROUTER_API_KEY=sk-or-...
    uv run pytest tests/test_smoke_openrouter.py -v

They spend real tokens — cheap models only.
"""

from __future__ import annotations

import os

import pytest

from chrome_and_neon.agents.dm import DMAgent, DMRequest
from chrome_and_neon.openrouter import ChatMessage, OpenRouterClient

pytestmark = pytest.mark.skipif(
    os.environ.get("CHROME_NEON_RUN_SMOKE") != "1"
    or not os.environ.get("OPENROUTER_API_KEY"),
    reason="Set CHROME_NEON_RUN_SMOKE=1 and OPENROUTER_API_KEY to run smoke tests.",
)


# A cheap, fast model for smoke tests. Override via SMOKE_MODEL if this one
# isn't available on your OpenRouter account.
_SMOKE_MODEL = os.environ.get("SMOKE_MODEL", "anthropic/claude-haiku-4.5")


@pytest.fixture(scope="module")
def client() -> OpenRouterClient:
    return OpenRouterClient(
        api_key=os.environ["OPENROUTER_API_KEY"],
        app_name="chrome-and-neon-smoke",
    )


def test_plain_chat_completes(client: OpenRouterClient) -> None:
    """One-shot completion: does the wrapper actually talk to OpenRouter."""
    response = client.chat(
        model=_SMOKE_MODEL,
        messages=[
            ChatMessage(role="system", content="Reply with exactly one word."),
            ChatMessage(role="user", content="Say 'ack'."),
        ],
        max_tokens=20,
    )
    assert response.content.strip(), "Expected non-empty completion"
    assert response.prompt_tokens > 0
    assert response.completion_tokens > 0


def test_dm_agent_produces_narration(client: OpenRouterClient) -> None:
    agent = DMAgent(chat_fn=client.chat, model=_SMOKE_MODEL, max_tokens=300)
    result = agent.invoke(
        DMRequest(
            scene_description=(
                "A rain-slick alley behind a ripperdoc on Watson's Kabuki Market. "
                "The neon sign stutters: 'CHROME DEN - OPEN'. The player stands at the door."
            ),
        )
    )
    assert len(result.narration) > 40, f"Short narration: {result.narration!r}"
    # Light heuristic: Cyberpunk-flavored prose should mention something evocative.
    narration = result.narration.lower()
    assert any(
        word in narration
        for word in ("neon", "rain", "door", "alley", "chrome", "light", "night", "smell")
    ), f"Narration doesn't feel CP-flavored: {result.narration!r}"
