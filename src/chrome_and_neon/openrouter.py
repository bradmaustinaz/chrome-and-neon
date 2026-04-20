"""OpenRouter client wrapper.

Thin wrapper around the openai SDK with `base_url` pointed at OpenRouter.
No per-provider SDKs anywhere in the codebase — every model goes through here.

Design principle: agents don't import this module directly. They accept a
`ChatFn` protocol matching `OpenRouterClient.chat`, so tests can pass a mock
and never touch the network.
"""

from __future__ import annotations

from typing import Any, Protocol

import openai
from openai import OpenAI
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

__all__ = [
    "ChatFn",
    "ChatMessage",
    "ChatResponse",
    "OpenRouterClient",
    "with_transient_retries",
]


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class ChatMessage(BaseModel):
    """Single message in a chat completion request."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str


class ChatResponse(BaseModel):
    """Normalized chat completion response."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None


class ChatFn(Protocol):
    """Protocol for something that does a single chat completion turn.

    `OpenRouterClient.chat` matches this shape. Tests pass a callable with
    the same signature to avoid real network calls.
    """

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse: ...


class OpenRouterClient(BaseModel):
    """OpenRouter HTTP client backed by the openai SDK."""

    api_key: str = Field(min_length=1)
    base_url: str = DEFAULT_BASE_URL
    app_name: str = "chrome-and-neon"
    referer: str | None = None  # OpenRouter dashboard attribution

    model_config = {"arbitrary_types_allowed": True}

    def _client(self) -> OpenAI:
        # openai.OpenAI auto-honors the `base_url` override for OpenRouter.
        return OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _extra_headers(self) -> dict[str, str]:
        headers = {"X-Title": self.app_name}
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        return headers

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """One chat completion turn. No retries (caller wraps)."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],  # type: ignore[misc]
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_headers": self._extra_headers(),
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        resp = self._client().chat.completions.create(**kwargs)
        choice = resp.choices[0]
        usage = resp.usage
        return ChatResponse(
            content=choice.message.content or "",
            model=resp.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )


# ---------------------------------------------------------------------------
# Transient-error retry wrapper
# ---------------------------------------------------------------------------

_TRANSIENT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


def with_transient_retries(
    chat_fn: ChatFn,
    *,
    max_attempts: int = 3,
    initial_wait: float = 1.0,
) -> ChatFn:
    """Wrap a ChatFn with tenacity retries for transient OpenRouter errors.

    Non-transient errors (ValueError, TypeError, parsing errors, etc.) are NOT
    retried. On exhaustion of `max_attempts`, the last exception propagates.
    The rejection-retry budget is a separate concept owned by the orchestrator —
    this wrapper does not touch it.
    """
    decorator = retry(
        retry=retry_if_exception_type(_TRANSIENT_EXCEPTIONS),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=initial_wait),
        reraise=True,
    )
    return decorator(chat_fn)  # type: ignore[return-value]
