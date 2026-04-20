"""Validator agent — silent referee for DM/NPC output.

Emits `Pass` or `Fail(category, reason, citation?)` given the DM's narration,
the scene it narrates into, the player's last input, and retrieved rules
chunks (M5 canon sources). The orchestrator consumes the verdict and drives
retry on fail.

For M5 the validator checks four rule types:
- meta_break
- invented_outcome
- rule_contradiction   (citation required)
- scene_contradiction

`malformed` is reserved for the orchestrator to synthesize when the DM's own
output can't be parsed — the validator never emits it.

Tasks 7-8 add the `ValidatorAgent` class, `parse_response`, `build_messages`,
and the system prompt. Task 6 is types only.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from chrome_and_neon.agents.base import Agent
from chrome_and_neon.openrouter import ChatFn, ChatMessage
from chrome_and_neon.rag.query import Citation

__all__ = [
    "Fail",
    "Pass",
    "RejectionCategory",
    "ValidatorAgent",
    "ValidatorProtocolError",
    "ValidatorRequest",
    "ValidatorResponse",
]


class RejectionCategory(StrEnum):
    META_BREAK = "meta_break"
    INVENTED_OUTCOME = "invented_outcome"
    RULE_CONTRADICTION = "rule_contradiction"
    SCENE_CONTRADICTION = "scene_contradiction"
    MALFORMED = "malformed"


class Pass(BaseModel):
    kind: Literal["pass"] = "pass"


class Fail(BaseModel):
    kind: Literal["fail"] = "fail"
    category: RejectionCategory
    reason: str = Field(min_length=1)
    citation: Citation | None = None


class ValidatorResponse(BaseModel):
    verdict: Pass | Fail = Field(discriminator="kind")


class ValidatorRequest(BaseModel):
    scene_description: str
    player_input: str | None
    dm_narration: str
    rag_context: list[Citation]


class ValidatorProtocolError(Exception):
    """Raised when the validator's own JSON can't be parsed.

    Not retried — indicates a misconfiguration (wrong model, broken prompt,
    JSON mode unsupported by the model). The orchestrator propagates this
    to the CLI.
    """


class ValidatorAgent(Agent[ValidatorRequest, ValidatorResponse]):
    """Silent referee. Sonnet @ temperature=0, JSON mode, Pydantic-parsed.

    Task 7 provides __init__ + parse_response. build_messages is added in Task 8.
    """

    def __init__(
        self,
        *,
        chat_fn: ChatFn,
        model: str,
        temperature: float | None = 0.0,
        max_tokens: int | None = 1024,
    ) -> None:
        super().__init__(
            chat_fn=chat_fn,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def build_messages(self, request: ValidatorRequest) -> list[ChatMessage]:
        raise NotImplementedError("build_messages lands in Task 8.")

    def parse_response(self, text: str, request: ValidatorRequest) -> ValidatorResponse:
        try:
            parsed = ValidatorResponse.model_validate_json(text)
        except ValidationError as exc:
            raise ValidatorProtocolError(
                f"Validator returned JSON that did not match ValidatorResponse: {exc}"
            ) from exc
        except ValueError as exc:
            raise ValidatorProtocolError(f"Validator returned non-JSON content: {exc}") from exc

        if (
            isinstance(parsed.verdict, Fail)
            and parsed.verdict.category == RejectionCategory.RULE_CONTRADICTION
            and parsed.verdict.citation is None
        ):
            raise ValidatorProtocolError(
                "Validator emitted category=rule_contradiction without a citation; "
                "a citation is required for this category."
            )
        return parsed
