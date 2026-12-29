"""Grader factory registry and metadata catalog."""

from __future__ import annotations

import math
from typing import Any

from evalforge.graders.base import BaseGrader
from evalforge.graders.deterministic import (
    ContainsGrader,
    CostBudgetGrader,
    ExactMatchGrader,
    JsonSchemaGrader,
    LatencyBudgetGrader,
    RegexGrader,
)
from evalforge.graders.llm_judge import LLMJudgeGrader
from evalforge.graders.semantic import (
    ContextGroundingGrader,
    CosineSimilarityGrader,
    PIIGuardrailGrader,
    TokenF1Grader,
)

GRADER_REGISTRY: dict[str, type[BaseGrader]] = {
    "exact_match": ExactMatchGrader,
    "contains": ContainsGrader,
    "regex": RegexGrader,
    "json_schema": JsonSchemaGrader,
    "token_f1": TokenF1Grader,
    "cosine_similarity": CosineSimilarityGrader,
    "context_grounding": ContextGroundingGrader,
    "pii_guardrail": PIIGuardrailGrader,
    "latency_budget": LatencyBudgetGrader,
    "cost_budget": CostBudgetGrader,
    "llm_judge": LLMJudgeGrader,
}


def _validate_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Grader {field_name} must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Grader {field_name} must be a finite number.")
    return parsed


def create_grader(config: dict[str, Any]) -> BaseGrader:
    """Instantiate a grader from a serialized config dictionary."""
    if not isinstance(config, dict):
        raise ValueError("Grader config must be an object.")
    grader_type = str(config.get("type", "")).strip().lower()
    cls = GRADER_REGISTRY.get(grader_type)
    if cls is None:
        supported = ", ".join(sorted(GRADER_REGISTRY))
        raise ValueError(f"Unknown grader type '{grader_type}'. Supported: {supported}")

    weight = _validate_finite_number(config.get("weight", 1.0), "weight")
    if weight <= 0.0:
        raise ValueError(f"Grader '{grader_type}' weight must be greater than 0.")

    threshold = _validate_finite_number(config.get("threshold", 0.7), "threshold")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Grader '{grader_type}' threshold must be between 0.0 and 1.0.")

    raw_params = config.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = dict(raw_params)
    else:
        raise ValueError(f"Grader '{grader_type}' params must be an object.")

    raw_name = config.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        raise ValueError(f"Grader '{grader_type}' name must be a string.")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else grader_type

    return cls(
        name=name,
        weight=weight,
        threshold=threshold,
        params=params,
    )


def list_grader_catalog() -> list[dict[str, Any]]:
    """Return UI-friendly descriptions and default thresholds for all built-in graders."""
    return [
        {
            "type": "exact_match",
            "category": "deterministic",
            "label": "Exact Match",
            "description": "Strict string equality against expected output (case-insensitive by default).",
            "default_threshold": 1.0,
        },
        {
            "type": "contains",
            "category": "deterministic",
            "label": "Contains Keywords",
            "description": "Verifies required substrings or expected output appear in the response.",
            "default_threshold": 0.8,
        },
        {
            "type": "regex",
            "category": "deterministic",
            "label": "Regex Pattern",
            "description": "Validates output against a custom regular expression.",
            "default_threshold": 1.0,
        },
        {
            "type": "json_schema",
            "category": "structured",
            "label": "JSON Schema",
            "description": "Parses JSON and validates structure, types, and required fields against JSON Schema.",
            "default_threshold": 1.0,
        },
        {
            "type": "token_f1",
            "category": "semantic",
            "label": "Token F1",
            "description": "SQuAD-style normalized token precision/recall F1 against reference output.",
            "default_threshold": 0.65,
        },
        {
            "type": "cosine_similarity",
            "category": "semantic",
            "label": "Cosine Similarity",
            "description": "Word + character n-gram TF cosine similarity for semantic equivalence.",
            "default_threshold": 0.7,
        },
        {
            "type": "context_grounding",
            "category": "rag",
            "label": "RAG Context Grounding",
            "description": "Checks that answer content terms are supported by retrieved RAG context.",
            "default_threshold": 0.6,
        },
        {
            "type": "pii_guardrail",
            "category": "safety",
            "label": "PII & Secret Guardrail",
            "description": "Flags leaked emails, SSNs, phone numbers, credit cards, or API keys.",
            "default_threshold": 1.0,
        },
        {
            "type": "latency_budget",
            "category": "sla",
            "label": "Latency SLA Budget",
            "description": "Ensures per-request latency stays within max_ms ceiling.",
            "default_threshold": 1.0,
        },
        {
            "type": "cost_budget",
            "category": "sla",
            "label": "Cost Budget",
            "description": "Ensures per-request token cost stays within max_usd ceiling.",
            "default_threshold": 1.0,
        },
        {
            "type": "llm_judge",
            "category": "model_graded",
            "label": "LLM-as-a-Judge",
            "description": "Rubric-based evaluation scored by an LLM judge with structured rationale.",
            "default_threshold": 0.75,
        },
    ]
