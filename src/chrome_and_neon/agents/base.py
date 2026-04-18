"""Base class for all LLM agents.

Every agent has Pydantic-typed input and output schemas. The `ChatFn` is
injected at construction time so tests can pass a mock.

Transient-error retries (rate limits, network blips) are NOT handled here —
they're the `ChatFn` wrapper's responsibility. This base class is only
concerned with the agent's prompt assembly and response parsing.

Validator-reject retries (a separate concept — the orchestrator re-prompts
with a rejection reason) live in the orchestrator, not here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from chrome_and_neon.openrouter import ChatFn, ChatMessage

__all__ = [
    "Agent",
    "AgentError",
]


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
    ) -> None:
        self._chat_fn = chat_fn
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def model(self) -> str:
        return self._model

    @abstractmethod
    def build_messages(self, request: Req) -> list[ChatMessage]:
        """Assemble the message list for the LLM call."""

    @abstractmethod
    def parse_response(self, text: str, request: Req) -> Resp:
        """Parse the LLM's completion text into the typed response.

        Raise `AgentError` (or subclass) if the text is malformed.
        """

    def invoke(self, request: Req) -> Resp:
        """Run one agent turn: build messages, call LLM, parse response."""
        messages = self.build_messages(request)
        response = self._chat_fn(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        return self.parse_response(response.content, request)
