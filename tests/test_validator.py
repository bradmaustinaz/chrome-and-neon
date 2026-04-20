"""Tests for chrome_and_neon.agents.validator."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chrome_and_neon.agents.validator import (
    Fail,
    Pass,
    RejectionCategory,
    ValidatorRequest,
    ValidatorResponse,
)
from chrome_and_neon.rag.query import Citation


def test_rejection_category_values() -> None:
    assert RejectionCategory.META_BREAK == "meta_break"
    assert RejectionCategory.INVENTED_OUTCOME == "invented_outcome"
    assert RejectionCategory.RULE_CONTRADICTION == "rule_contradiction"
    assert RejectionCategory.SCENE_CONTRADICTION == "scene_contradiction"
    assert RejectionCategory.MALFORMED == "malformed"


def test_pass_verdict_has_kind_pass() -> None:
    assert Pass().kind == "pass"


def test_fail_verdict_has_kind_fail_and_required_fields() -> None:
    f = Fail(category=RejectionCategory.META_BREAK, reason="broke character")
    assert f.kind == "fail"
    assert f.category == RejectionCategory.META_BREAK
    assert f.reason == "broke character"
    assert f.citation is None


def test_fail_rejects_empty_reason() -> None:
    with pytest.raises(ValidationError):
        Fail(category=RejectionCategory.META_BREAK, reason="")


def test_validator_response_discriminates_pass() -> None:
    r = ValidatorResponse.model_validate({"verdict": {"kind": "pass"}})
    assert isinstance(r.verdict, Pass)


def test_validator_response_discriminates_fail() -> None:
    r = ValidatorResponse.model_validate(
        {
            "verdict": {
                "kind": "fail",
                "category": "meta_break",
                "reason": "Addressed the player as user.",
                "citation": None,
            }
        }
    )
    assert isinstance(r.verdict, Fail)
    assert r.verdict.category == RejectionCategory.META_BREAK


def test_validator_request_fields() -> None:
    req = ValidatorRequest(
        scene_description="A ripperdoc waiting room.",
        player_input="I ask for the Kerenzikov.",
        dm_narration="The doc nods.",
        rag_context=[
            Citation(
                text="chunk text",
                book="Core",
                page=1,
                section="Intro",
                chunk_type="rules",
                score=0.9,
            )
        ],
    )
    assert req.rag_context[0].book == "Core"
