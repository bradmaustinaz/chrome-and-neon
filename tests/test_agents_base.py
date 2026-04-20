"""Tests for chrome_and_neon.agents.base."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from chrome_and_neon.agents.base import Agent, AgentError
from chrome_and_neon.openrouter import ChatMessage, ChatResponse

# ---------------------------------------------------------------------------
# Minimal test agent
# ---------------------------------------------------------------------------


class _EchoReq(BaseModel):
    prompt: str


class _EchoResp(BaseModel):
    echo: str


class _EchoAgent(Agent[_EchoReq, _EchoResp]):
    def build_messages(self, request: _EchoReq) -> list[ChatMessage]:
        return [ChatMessage(role="user", content=request.prompt)]

    def parse_response(self, text: str, request: _EchoReq) -> _EchoResp:
        if not text:
            raise AgentError("empty")
        return _EchoResp(echo=text)


class _FakeChat:
    """Mock ChatFn capturing its inputs and returning a canned response."""

    def __init__(self, content: str = "pong") -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            }
        )
        return ChatResponse(content=self.content, model=model)


# ---------------------------------------------------------------------------
# Agent base contract
# ---------------------------------------------------------------------------


def test_agent_invoke_calls_chat_fn_with_built_messages() -> None:
    fake = _FakeChat(content="hello back")
    agent = _EchoAgent(chat_fn=fake, model="test/echo", temperature=0.5, max_tokens=100)

    result = agent.invoke(_EchoReq(prompt="say hello"))

    assert result.echo == "hello back"
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["model"] == "test/echo"
    assert call["temperature"] == 0.5
    assert call["max_tokens"] == 100
    msgs = call["messages"]
    assert isinstance(msgs, list)
    assert msgs[0].content == "say hello"


def test_agent_invoke_passes_text_through_parse_response() -> None:
    fake = _FakeChat(content="parsed")
    agent = _EchoAgent(chat_fn=fake, model="m")
    result = agent.invoke(_EchoReq(prompt="x"))
    assert result.echo == "parsed"


def test_agent_parse_response_can_raise_agent_error() -> None:
    fake = _FakeChat(content="")
    agent = _EchoAgent(chat_fn=fake, model="m")
    with pytest.raises(AgentError):
        agent.invoke(_EchoReq(prompt="x"))


def test_agent_model_property_exposes_model() -> None:
    fake = _FakeChat()
    agent = _EchoAgent(chat_fn=fake, model="anthropic/claude-sonnet-4.6")
    assert agent.model == "anthropic/claude-sonnet-4.6"


def test_agent_optional_sampling_params_default_to_none() -> None:
    fake = _FakeChat()
    agent = _EchoAgent(chat_fn=fake, model="m")
    agent.invoke(_EchoReq(prompt="x"))
    call = fake.calls[0]
    assert call["temperature"] is None
    assert call["max_tokens"] is None


def test_agent_passes_response_format_when_configured() -> None:
    fake = _FakeChat(content="ok")
    agent = _EchoAgent(
        chat_fn=fake,
        model="m",
        response_format={"type": "json_object"},
    )
    agent.invoke(_EchoReq(prompt="x"))
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


def test_agent_response_format_defaults_to_none() -> None:
    fake = _FakeChat(content="ok")
    agent = _EchoAgent(chat_fn=fake, model="m")
    agent.invoke(_EchoReq(prompt="x"))
    assert fake.calls[0]["response_format"] is None


def test_agent_invoke_with_messages_uses_provided_messages() -> None:
    fake = _FakeChat(content="multi-turn-ok")
    agent = _EchoAgent(chat_fn=fake, model="m")
    pre_built = [
        ChatMessage(role="system", content="S"),
        ChatMessage(role="user", content="U1"),
        ChatMessage(role="assistant", content="A1"),
        ChatMessage(role="user", content="U2"),
    ]
    result = agent.invoke_with_messages(pre_built, _EchoReq(prompt="ignored"))
    assert result.echo == "multi-turn-ok"
    assert fake.calls[0]["messages"] == pre_built


def test_agent_exposes_chat_fn_and_sampling_as_public_properties() -> None:
    fake = _FakeChat()
    agent = _EchoAgent(chat_fn=fake, model="m", temperature=0.2, max_tokens=64)
    assert agent.chat_fn is fake
    assert agent.temperature == 0.2
    assert agent.max_tokens == 64
