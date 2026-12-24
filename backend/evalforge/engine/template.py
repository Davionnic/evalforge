"""Safe Mustache-style prompt template variable extraction and rendering."""

from __future__ import annotations

import json
import re
from typing import Any

_VAR_PATTERN = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def extract_variables(*templates: str) -> list[str]:
    """Return sorted unique variable names referenced with `{{ var }}` syntax."""
    found: set[str] = set()
    for tmpl in templates:
        if tmpl:
            found.update(_VAR_PATTERN.findall(tmpl))
    return sorted(found)


def render_template(template: str, variables: dict[str, Any]) -> tuple[str, list[str]]:
    """Substitute `{{ var }}` placeholders without interfering with single JSON braces.

    Returns ``(rendered_text, missing_variables)``.
    """
    if not template:
        return "", []
    vars_map = variables or {}
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in vars_map:
            if key not in missing:
                missing.append(key)
            return match.group(0)
        value = vars_map[key]
        if isinstance(value, (dict, list)):
            return json.dumps(value, indent=2)
        return str(value)

    rendered = _VAR_PATTERN.sub(_replace, template)
    return rendered, sorted(missing)
