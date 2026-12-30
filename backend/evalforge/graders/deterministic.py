"""Deterministic, schema, and SLA budget graders."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import jsonschema
from referencing.exceptions import Unresolvable

from evalforge.graders.base import BaseGrader, GraderContext, GraderOutput


class ExactMatchGrader(BaseGrader):
    """Checks exact equality against expected_output (with optional case/whitespace normalization)."""

    grader_type = "exact_match"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        if ctx.expected_output is None:
            return self._result(1.0, "No expected_output defined; skipped.")

        case_sensitive = bool(self.params.get("case_sensitive", False))
        strip_ws = bool(self.params.get("strip", True))

        actual = ctx.actual_output.strip() if strip_ws else ctx.actual_output
        expected = ctx.expected_output.strip() if strip_ws else ctx.expected_output
        if not case_sensitive:
            actual = actual.lower()
            expected = expected.lower()

        if actual == expected:
            return self._result(1.0, "Exact match with expected output.")
        return self._result(0.0, f"Mismatch: expected '{ctx.expected_output[:80]}'.")


class ContainsGrader(BaseGrader):
    """Verifies that the model output contains required keywords or substrings."""

    grader_type = "contains"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        raw = self.params.get("substrings")
        if raw is None or raw == [] or raw == "":
            raw = [ctx.expected_output] if ctx.expected_output else []

        normalized = _normalize_substrings(raw)
        if normalized is None:
            # Bad configuration is reported as a grader failure instead of
            # crashing the run (which used to leave the run marked failed).
            return self._result(
                0.0,
                "Contains grader 'substrings' must be a string or a list of strings/numbers.",
                passed=False,
            )
        substrings = normalized
        if not substrings:
            return self._result(1.0, "No required substrings configured.")

        case_sensitive = bool(self.params.get("case_sensitive", False))
        haystack = ctx.actual_output if case_sensitive else ctx.actual_output.lower()

        matched = []
        missing = []
        for needle in substrings:
            target = needle if case_sensitive else needle.lower()
            if target in haystack:
                matched.append(needle)
            else:
                missing.append(needle)

        score = len(matched) / len(substrings)
        if not missing:
            return self._result(score, f"Matched all {len(substrings)} required substring(s).")
        return self._result(score, f"Missing substring(s): {', '.join(missing[:5])}.")


def _normalize_substrings(raw: Any) -> list[str] | None:
    """Coerce the contains grader config into a list of strings.

    A bare string is one substring (not a sequence of characters), and numbers
    are compared by their string form. Returns None for unsupported shapes.
    """
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return None

    result: list[str] = []
    for item in items:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            result.append(str(item))
        else:
            return None
    return result


class RegexGrader(BaseGrader):
    """Checks whether the model output matches a configured regular expression."""

    grader_type = "regex"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        raw_pattern = self.params.get("pattern")
        if not isinstance(raw_pattern, str) or not raw_pattern:
            return self._result(
                0.0,
                "Regex grader requires a non-empty string 'pattern' parameter.",
                passed=False,
            )
        pattern = raw_pattern

        flags = 0 if self.params.get("case_sensitive", False) else re.IGNORECASE
        try:
            matched = re.search(pattern, ctx.actual_output, flags=flags)
        except re.error as exc:
            # A broken pattern is a configuration mistake, not a model failure.
            # Report it as a grader error instead of crashing the whole run.
            return self._result(0.0, f"Invalid regex pattern /{pattern}/: {exc}.", passed=False)
        if matched:
            return self._result(1.0, f"Output matched pattern /{pattern}/.")
        return self._result(0.0, f"Output did not match pattern /{pattern}/.")


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


class JsonSchemaGrader(BaseGrader):
    """Validates that the output is valid JSON conforming to expected_schema or param schema."""

    grader_type = "json_schema"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        raw = ctx.actual_output.strip()
        allow_markdown_fence = bool(self.params.get("allow_markdown_fence", False))

        if allow_markdown_fence and raw.startswith("```"):
            fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", raw, flags=re.IGNORECASE | re.DOTALL)
            if fence and "```" not in fence.group(1):
                raw = fence.group(1).strip()

        try:
            parsed: Any = json.loads(raw, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            msg = f"{exc.msg} (pos {exc.pos})" if isinstance(exc, json.JSONDecodeError) else str(exc)
            return self._result(0.0, f"Invalid JSON output: {msg}.", passed=False)

        schema = (
            self.params["schema"]
            if self.params.get("schema") is not None
            else ctx.expected_schema
        )
        if schema is None:
            return self._result(1.0, "Valid JSON output (no schema constraints specified).")

        try:
            jsonschema.validate(instance=parsed, schema=schema)
            return self._result(1.0, "Valid JSON conforming strictly to target JSON Schema.")
        except (jsonschema.SchemaError, Unresolvable) as exc:
            detail = getattr(exc, "message", str(exc))
            return self._result(
                0.0, f"Invalid JSON schema configuration: {detail}", passed=False
            )
        except jsonschema.ValidationError as exc:
            path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
            return self._result(
                0.35, f"JSON schema violation at '{path}': {exc.message}", passed=False
            )


class LatencyBudgetGrader(BaseGrader):
    """Scores response latency against an SLA budget in milliseconds."""

    grader_type = "latency_budget"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        max_ms = _parse_limit(self.params.get("max_ms", 1500.0))
        if max_ms is None:
            return self._result(
                0.0,
                f"Latency budget 'max_ms' must be a non-negative number, got {self.params.get('max_ms')!r}.",
                passed=False,
            )
        if ctx.latency_ms <= max_ms:
            return self._result(
                1.0, f"Latency {ctx.latency_ms:.1f}ms within {max_ms:.0f}ms SLA budget."
            )
        # Smooth linear decay up to 2x budget
        ratio = max(0.0, 1.0 - (ctx.latency_ms - max_ms) / max(1.0, max_ms))
        return self._result(
            ratio,
            f"Latency {ctx.latency_ms:.1f}ms exceeded {max_ms:.0f}ms SLA budget.",
            passed=False,
        )


class CostBudgetGrader(BaseGrader):
    """Enforces a maximum per-request USD cost ceiling."""

    grader_type = "cost_budget"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        max_usd = _parse_limit(self.params.get("max_usd", 0.01))
        if max_usd is None:
            return self._result(
                0.0,
                f"Cost budget 'max_usd' must be a non-negative number, got {self.params.get('max_usd')!r}.",
                passed=False,
            )
        if ctx.cost_usd <= max_usd:
            return self._result(
                1.0, f"Cost ${ctx.cost_usd:.6f} within ${max_usd:.6f} budget."
            )
        ratio = max(0.0, 1.0 - (ctx.cost_usd - max_usd) / max(1e-9, max_usd))
        return self._result(
            ratio,
            f"Cost ${ctx.cost_usd:.6f} exceeded ${max_usd:.6f} budget.",
            passed=False,
        )


def _parse_limit(value: Any) -> float | None:
    """Parse a budget limit; return None when it is not a finite, non-negative number."""


    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        limit = float(value)
    except ValueError:
        return None
    if not math.isfinite(limit) or limit < 0:
        return None
    return limit
