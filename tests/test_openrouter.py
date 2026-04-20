"""Tests for chrome_and_neon.openrouter — the OpenRouter client wrapper.

Unit tests mock the openai SDK entirely. For an end-to-end real API
hit, see `tests/test_smoke_openrouter.py` (opt-in).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from chrome_and_neon.openrouter import (
    DEFAULT_BASE_URL,
    ChatMessage,
    ChatResponse,
    OpenRouterClient,
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def test_chat_message_basic_roundtrip() -> None:
    msg = ChatMessage(role="user", content="hi")
    assert msg.role == "user"
    assert msg.content == "hi"


def test_chat_response_defaults() -> None:
    resp = ChatResponse(content="hello", model="anthropic/claude-opus-4.7")
    assert resp.prompt_tokens == 0
    assert resp.completion_tokens == 0
    assert resp.finish_reason is None


# ---------------------------------------------------------------------------
# OpenRouterClient
# ---------------------------------------------------------------------------


def test_client_rejects_empty_api_key() -> None:
    with pytest.raises(ValidationError):
        OpenRouterClient(api_key="")


def test_client_defaults_base_url() -> None:
    client = OpenRouterClient(api_key="sk-test")
    assert client.base_url == DEFAULT_BASE_URL
    assert client.app_name == "chrome-and-neon"


def _fake_completion(content: str, *, model: str = "test-model") -> SimpleNamespace:
    """Build a minimal object shaped like an openai ChatCompletion."""
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=12, completion_tokens=34)
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


def test_chat_unpacks_openai_response() -> None:
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        inner.chat.completions.create.return_value = _fake_completion("ack")
        MockOpenAI.return_value = inner

        client = OpenRouterClient(api_key="sk-test")
        result = client.chat(
            model="anthropic/claude-haiku-4.5",
            messages=[ChatMessage(role="user", content="ping")],
            temperature=0.7,
            max_tokens=200,
        )

        assert isinstance(result, ChatResponse)
        assert result.content == "ack"
        assert result.model == "test-model"
        assert result.prompt_tokens == 12
        assert result.completion_tokens == 34
        assert result.finish_reason == "stop"

        MockOpenAI.assert_called_once_with(api_key="sk-test", base_url=DEFAULT_BASE_URL)


def test_chat_converts_messages_to_dicts() -> None:
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        inner.chat.completions.create.return_value = _fake_completion("ok")
        MockOpenAI.return_value = inner

        client = OpenRouterClient(api_key="sk-test")
        client.chat(
            model="m",
            messages=[
                ChatMessage(role="system", content="S"),
                ChatMessage(role="user", content="U"),
            ],
        )

        call = inner.chat.completions.create.call_args
        assert call.kwargs["messages"] == [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
        ]
        assert call.kwargs["model"] == "m"


def test_chat_passes_app_and_referer_headers() -> None:
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        inner.chat.completions.create.return_value = _fake_completion("ok")
        MockOpenAI.return_value = inner

        client = OpenRouterClient(
            api_key="sk-test", app_name="chrome-and-neon", referer="https://example.com"
        )
        client.chat(model="m", messages=[ChatMessage(role="user", content="hi")])

        headers = inner.chat.completions.create.call_args.kwargs["extra_headers"]
        assert headers["X-Title"] == "chrome-and-neon"
        assert headers["HTTP-Referer"] == "https://example.com"


def test_chat_handles_missing_content() -> None:
    """Some models can return null content on tool-call completions; treat as empty string."""
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        choice = SimpleNamespace(message=SimpleNamespace(content=None), finish_reason="tool_calls")
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=0)
        inner.chat.completions.create.return_value = SimpleNamespace(
            choices=[choice], model="m", usage=usage
        )
        MockOpenAI.return_value = inner

        client = OpenRouterClient(api_key="sk-test")
        result = client.chat(model="m", messages=[ChatMessage(role="user", content="x")])
        assert result.content == ""
        assert result.finish_reason == "tool_calls"


def test_chat_passes_response_format_when_provided() -> None:
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        inner.chat.completions.create.return_value = _fake_completion("{}")
        MockOpenAI.return_value = inner

        client = OpenRouterClient(api_key="sk-test")
        client.chat(
            model="m",
            messages=[ChatMessage(role="user", content="x")],
            response_format={"type": "json_object"},
        )

        call = inner.chat.completions.create.call_args
        assert call.kwargs["response_format"] == {"type": "json_object"}


def test_chat_omits_response_format_when_none() -> None:
    with patch("chrome_and_neon.openrouter.OpenAI") as MockOpenAI:
        inner = MagicMock()
        inner.chat.completions.create.return_value = _fake_completion("ok")
        MockOpenAI.return_value = inner

        client = OpenRouterClient(api_key="sk-test")
        client.chat(model="m", messages=[ChatMessage(role="user", content="x")])

        call = inner.chat.completions.create.call_args
        assert "response_format" not in call.kwargs
