"""Base class for all LLM agents.

Every agent has Pydantic-typed input and output schemas. The `ChatFn` is
injected at construction time so tests can pass a mock.

Transient-error retries (rate limits, network blips) are NOT handled here —
they're the `ChatFn` wrapper's responsibility (see `openrouter.with_transient_retries`).
This base class is only concerned with the agent's prompt assembly and
response parsing.

Validator-reject retries (a separate concept — the orchestrator re-prompts
with a rejection reason) live in the orchestrator, not here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from chrome_and_neon.openrouter import ChatFn, ChatMessage

__all__ = [
    "Agent",
    "AgentError",
    "strip_json_fences",
]


def strip_json_fences(text: str) -> str:
    """Extract the first JSON object/array from a model completion, ignoring
    any surrounding prose, markdown fences, or trailing content.

    Observed live failure modes this handles:
    - Clean JSON (pass-through).
    - Markdown fences: ``` ```json\\n{...}\\n``` ``` (Haiku).
    - Prose commentary before/after the JSON ("The narration is...```json...").
    - Two JSON objects concatenated, e.g. `{...fail...}{...pass...}` (Sonnet).

    Uses `json.JSONDecoder.raw_decode` which parses the first complete JSON
    value and reports where it ended -- everything after is discarded. Returns
    the extracted JSON substring ready for `model_validate_json`, or the
    original stripped text if no JSON-looking start brace is found (caller
    raises a clearer downstream error).

    Idempotent on clean JSON.
    """
    import json as _json

    stripped = text.strip()
    if not stripped:
        return stripped
    # Find the first `{` or `[` in the response. JSON-mode agents always
    # return objects, but we allow arrays for robustness.
    first = next((i for i, ch in enumerate(stripped) if ch in "{["), -1)
    if first < 0:
        return stripped
    try:
        _, end_offset = _json.JSONDecoder().raw_decode(stripped[first:])
    except _json.JSONDecodeError:
        return stripped
    return stripped[first : first + end_offset]


class AgentError(Exception):
    """Raised when an agent's response cannot be parsed into its schema."""


class Agent[Req: BaseModel, Resp: BaseModel](ABC):
    """Base class for typed agents.

    Subclasses implement:
    - `build_messages(request)` — turn a typed request into LLM messages.
    - `parse_response(text, request)` — parse the LLM completion back into a typed response.
    """

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> None:
        self._chat_fn = chat_fn
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._response_format = response_format

    @property
    def model(self) -> str:
        return self._model

    @property
    def chat_fn(self) -> ChatFn:
        """The injected ChatFn.

        Exposed so the orchestrator can call the chat_fn directly in multi-turn
        retry loops — specifically to retain the raw completion text when
        `parse_response` raises `AgentError` (needed for MALFORMED synthesis).
        """
        return self._chat_fn

    @property
    def temperature(self) -> float | None:
        return self._temperature

    @property
    def max_tokens(self) -> int | None:
        return self._max_tokens

    @property
    def response_format(self) -> dict[str, Any] | None:
        """The chat-API response_format the agent was constructed with.

        Exposed so orchestrator paths that call `chat_fn` directly (rather
        than through `invoke()`) can forward the agent's configured JSON-mode
        setting instead of hard-coding `response_format=None`.
        """
        return self._response_format

    @abstractmethod
    def build_messages(self, request: Req) -> list[ChatMessage]:
        """Assemble the message list for the LLM call."""

    @abstractmethod
    def parse_response(self, text: str, request: Req) -> Resp:
        """Parse the LLM's completion text into the typed response.

        Raise `AgentError` (or subclass) if the text is malformed.
        """

    def invoke_with_messages(self, messages: list[ChatMessage], request: Req) -> Resp:
        """Call chat_fn with caller-provided messages and parse the result.

        Used by the orchestrator when running multi-turn retry histories.
        Bypasses `build_messages()` entirely — the caller owns the full message
        list and is responsible for its contents.
        """
        response = self._chat_fn(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            response_format=self._response_format,
        )
        return self.parse_response(response.content, request)

    def invoke(self, request: Req) -> Resp:
        """Run one agent turn: build messages, call LLM, parse response."""
        return self.invoke_with_messages(self.build_messages(request), request)
