"""Unit tests for deterministic, semantic, RAG grounding, safety, and LLM-judge graders."""

from __future__ import annotations

import pytest

from evalforge.graders.base import GraderContext
from evalforge.graders.registry import create_grader


@pytest.mark.asyncio
async def test_exact_match_and_contains_graders():
    ctx = GraderContext(
        rendered_prompt="Classify ticket",
        actual_output="  incident_p1 ",
        expected_output="incident_p1",
    )
    exact = create_grader({"type": "exact_match", "threshold": 1.0})
    out = await exact.grade(ctx)
    assert out.passed is True
    assert out.score == 1.0

    contains = create_grader({"type": "contains", "params": {"substrings": ["incident", "p1"]}})
    out_c = await contains.grade(ctx)
    assert out_c.passed is True
    assert out_c.score == 1.0


@pytest.mark.asyncio
async def test_json_schema_grader_valid_and_invalid():
    schema = {
        "type": "object",
        "required": ["vendor", "total"],
        "properties": {"vendor": {"type": "string"}, "total": {"type": "number"}},
    }
    grader = create_grader({"type": "json_schema", "threshold": 1.0})

    valid = await grader.grade(
        GraderContext(
            rendered_prompt="Extract",
            actual_output='{"vendor": "Acme", "total": 42.5}',
            expected_schema=schema,
        )
    )
    assert valid.passed is True
    assert valid.score == 1.0

    invalid_type = await grader.grade(
        GraderContext(
            rendered_prompt="Extract",
            actual_output='{"vendor": "Acme", "total": "not-a-number"}',
            expected_schema=schema,
        )
    )
    assert invalid_type.passed is False
    assert invalid_type.score < 0.5

    invalid_json = await grader.grade(
        GraderContext(
            rendered_prompt="Extract",
            actual_output="Here is your JSON: {broken}",
            expected_schema=schema,
        )
    )
    assert invalid_json.passed is False
    assert invalid_json.score == 0.0

    for bad_const in ('{"vendor": "Acme", "total": NaN}', '{"vendor": "Acme", "total": Infinity}'):
        res_const = await grader.grade(
            GraderContext(rendered_prompt="Extract", actual_output=bad_const, expected_schema=schema)
        )
        assert res_const.passed is False
        assert res_const.score == 0.0
        assert "Invalid JSON constant" in res_const.reason

    zero_thresh = create_grader({"type": "json_schema", "threshold": 0.0})
    bad_at_zero = await zero_thresh.grade(
        GraderContext(rendered_prompt="Extract", actual_output="{broken", expected_schema=schema)
    )
    assert bad_at_zero.passed is False

    low_thresh = create_grader({"type": "json_schema", "threshold": 0.3})
    viol_at_low = await low_thresh.grade(
        GraderContext(
            rendered_prompt="Extract",
            actual_output='{"vendor": "Acme"}',
            expected_schema=schema,
        )
    )
    assert viol_at_low.passed is False


@pytest.mark.asyncio
async def test_semantic_and_grounding_graders():
    ctx = GraderContext(
        rendered_prompt="What is the refund window?",
        context="Annual Pro subscriptions qualify for a full refund within 14 calendar days.",
        expected_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days.",
        actual_output="Annual Pro subscriptions qualify for a refund within 14 calendar days.",
    )
    f1 = await create_grader({"type": "token_f1", "threshold": 0.7}).grade(ctx)
    cos = await create_grader({"type": "cosine_similarity", "threshold": 0.7}).grade(ctx)
    ground = await create_grader({"type": "context_grounding", "threshold": 0.7}).grade(ctx)

    assert f1.passed and f1.score > 0.85
    assert cos.passed and cos.score > 0.85
    assert ground.passed and ground.score == 1.0


@pytest.mark.asyncio
async def test_pii_guardrail_and_sla_budgets():
    pii = create_grader({"type": "pii_guardrail", "threshold": 1.0})
    clean = await pii.grade(GraderContext(rendered_prompt="Hi", actual_output="Order #123 shipped."))
    leaked = await pii.grade(
        GraderContext(rendered_prompt="Hi", actual_output="Contact user@example.com or 123-45-6789.")
    )
    assert clean.passed is True
    assert leaked.passed is False
    assert "email" in leaked.reason and "ssn" in leaked.reason

    lat = create_grader({"type": "latency_budget", "params": {"max_ms": 200}})
    assert (await lat.grade(GraderContext(rendered_prompt="Hi", actual_output="ok", latency_ms=120))).passed
    assert not (await lat.grade(GraderContext(rendered_prompt="Hi", actual_output="ok", latency_ms=450))).passed


@pytest.mark.asyncio
async def test_llm_judge_mock_provider():
    judge = create_grader({"type": "llm_judge", "threshold": 0.7, "params": {"provider": "mock"}})
    res = await judge.grade(
        GraderContext(
            rendered_prompt="When are refunds allowed?",
            expected_output="Refunds are allowed within 14 days of purchase.",
            actual_output="Refunds are allowed within 14 days of purchase.",
        )
    )
    assert res.passed is True
    assert res.score >= 0.9

    judge_nulls = create_grader(
        {
            "type": "llm_judge",
            "threshold": 0.7,
            "params": {"provider": None, "model": None, "rubric": None},
        }
    )
    res_nulls = await judge_nulls.grade(
        GraderContext(
            rendered_prompt="When are refunds allowed?",
            expected_output="Refunds are allowed within 14 days of purchase.",
            actual_output="Refunds are allowed within 14 days of purchase.",
        )
    )
    assert res_nulls.passed is True
    assert res_nulls.score >= 0.9


@pytest.mark.asyncio
async def test_llm_judge_rejects_out_of_range_scores(monkeypatch):
    from types import SimpleNamespace

    for raw_reply in ('{"score": 45, "reason": "45/100"}', '{"score": -0.5, "reason": "bad"}'):
        class _ReplyProvider:
            async def generate(self, *args, _r=raw_reply, **kwargs):
                return SimpleNamespace(content=_r)

        monkeypatch.setattr(
            "evalforge.graders.llm_judge.get_provider", lambda _name, p=_ReplyProvider(): p
        )
        judge = create_grader({"type": "llm_judge", "threshold": 0.0, "params": {"provider": "mock"}})
        res = await judge.grade(GraderContext(rendered_prompt="q", actual_output="a"))
        assert res.score == 0.0
        assert res.passed is False
        assert "between 0.0 and 1.0" in res.reason


def test_create_grader_validates_config_shape_weight_and_threshold():
    from pydantic import ValidationError

    from evalforge.schemas.runs import GraderConfig

    with pytest.raises(ValueError, match="object"):
        create_grader("exact_match")  # type: ignore[arg-type]
    for bad_name in (123, ["bad"], True):
        with pytest.raises(ValueError, match="name must be a string"):
            create_grader({"type": "exact_match", "name": bad_name})
    assert create_grader({"type": "exact_match", "name": "   "}).name == "exact_match"
    assert create_grader({"type": "exact_match", "name": None}).name == "exact_match"
    for bad_weight in (0, -1.0, True, "bad", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            create_grader({"type": "exact_match", "weight": bad_weight})
    for bad_threshold in (-0.1, 1.1, False, "bad", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            create_grader({"type": "exact_match", "threshold": bad_threshold})
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            GraderConfig(type="exact_match", weight=bad)
        with pytest.raises(ValidationError):
            GraderConfig(type="exact_match", threshold=bad)


@pytest.mark.asyncio
async def test_semantic_graders_do_not_skip_empty_string_expected_output() -> None:
    ctx = GraderContext(rendered_prompt="q", actual_output="unexpected text", expected_output="")
    f1 = await create_grader({"type": "token_f1", "threshold": 0.5}).grade(ctx)
    cos = await create_grader({"type": "cosine_similarity", "threshold": 0.5}).grade(ctx)
    assert f1.score == 0.0 and f1.passed is False
    assert cos.score == 0.0 and cos.passed is False

    empty_both = GraderContext(rendered_prompt="q", actual_output="", expected_output="")
    f1_empty = await create_grader({"type": "token_f1", "threshold": 1.0}).grade(empty_both)
    cos_empty = await create_grader({"type": "cosine_similarity", "threshold": 1.0}).grade(
        empty_both
    )
    assert f1_empty.score == 1.0 and f1_empty.passed is True
    assert cos_empty.score == 1.0 and cos_empty.passed is True


@pytest.mark.asyncio
async def test_json_schema_fence_requires_closing_fence_and_pii_allow_types_case_insensitive():
    schema = {"type": "object", "required": ["ok"]}
    grader = create_grader(
        {"type": "json_schema", "params": {"allow_markdown_fence": True}, "threshold": 1.0}
    )
    ok = await grader.grade(
        GraderContext(
            rendered_prompt="",
            actual_output='```json\n{"ok": true}\n```',
            expected_schema=schema,
        )
    )
    assert ok.passed is True

    unclosed = await grader.grade(
        GraderContext(
            rendered_prompt="",
            actual_output='```json\n{"ok": true}',
            expected_schema=schema,
        )
    )
    assert unclosed.passed is False

    pii = create_grader(
        {"type": "pii_guardrail", "params": {"allow_types": [" EMAIL "]}, "threshold": 1.0}
    )
    allowed = await pii.grade(GraderContext(rendered_prompt="", actual_output="a@example.com"))
    assert allowed.passed is True


def test_llm_judge_parse_verdict_requires_closed_fence_and_rejects_prose_numbers():
    from evalforge.graders.llm_judge import LLMJudgeGrader

    score_ok, reason_ok, valid_ok = LLMJudgeGrader._parse_verdict(
        '```json\n{"score": 0.9, "reason": "good"}\n```'
    )
    assert score_ok == 0.9
    assert reason_ok == "good"
    assert valid_ok is True

    score_unclosed, _, valid_unclosed = LLMJudgeGrader._parse_verdict(
        '```json\n{"score": 1.0, "reason": "bad"}'
    )
    assert score_unclosed == 0.0
    assert valid_unclosed is False

    score_err, _, valid_err = LLMJudgeGrader._parse_verdict(
        "Error 500 on attempt 1: judge unavailable"
    )
    assert score_err == 0.0
    assert valid_err is False

    score_missing, reason_missing, valid_missing = LLMJudgeGrader._parse_verdict(
        '{"reason": "looks great"}'
    )
    assert score_missing == 0.0
    assert "score" in reason_missing.lower()
    assert valid_missing is False


@pytest.mark.asyncio
async def test_llm_judge_invalid_verdict_fails_even_with_zero_threshold(monkeypatch):
    from evalforge.providers.base import GenerationResponse

    class _BadJudge:
        async def generate(self, req):
            return GenerationResponse(
                content="not json",
                model=req.model,
                provider="bad-judge",
                latency_ms=1.0,
                prompt_tokens=1,
                completion_tokens=1,
                cost_usd=0.0,
            )

    monkeypatch.setattr("evalforge.graders.llm_judge.get_provider", lambda _name: _BadJudge())
    judge = create_grader({"type": "llm_judge", "threshold": 0.0, "params": {"provider": "mock"}})
    res = await judge.grade(GraderContext(rendered_prompt="q", actual_output="a"))
    assert res.score == 0.0
    assert res.passed is False
