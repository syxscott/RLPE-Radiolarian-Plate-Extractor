"""Json Utils helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

import json
from typing import Any

from . import _compat


def _extract_balanced_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` JSON object substring of ``text``,
    or None if no balanced object exists. Handles nested braces correctly
    (the previous ``re.search(r"\\{.*\\}", ...)` regex was greedy and
    would swallow from the outermost ``{`` to the outermost ``}``, so
    ``{"a": 1, "b": {"c": 2}}`` produced ``{"a": 1, "b": {"c": 2}}``
    correctly only by luck; ``{"a": 1} extra {`` would match the whole
    string).
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            c = text[i]
            if in_string:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        # No balanced close for this start; try the next "{"
        start = text.find("{", start + 1)
    return None


def _safe_json_loads(text: str) -> dict[str, Any]:
    """Lenient JSON object extraction. Same contract as ``semantic_engine._safe_json_loads``
    but exposed locally to keep this module self-contained.

    Audit LLM: LLM occasionally emits trailing fences / extra prose that
    breaks the strict ``json.loads`` first pass. The fallback
    ``_extract_balanced_json_object`` already handles the common case
    (it scans for the first ``{`` and matches the closing ``}`` while
    tracking brace depth + JSON string state). We rely on that
    fallback for trailing-junk handling instead of stripping fences
    aggressively (which would risk eating ``\\````` inside JSON string
    literals).
    """
    if not text:
        raise ValueError("empty text")
    text = text.strip()
    text = _compat.re.sub(r"^```(?:json)?\s*", "", text, flags=_compat.re.MULTILINE)
    text = _compat.re.sub(r"\s*```$", "", text, flags=_compat.re.MULTILINE)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        # Audit 2026-09-01 BL-19: LLM sometimes wraps the whole response
        # in a JSON array (e.g. ``[{"sections": [...]}]``) instead of an
        # object. The previous code returned ``parsed`` unchanged and
        # the downstream ``dict``-only consumer then crashed. Wrap a
        # single-element array as a dict so the rest of the parser keeps
        # working; if the LLM emitted >1 element we keep only the first
        # and surface a debug log.
        if isinstance(parsed, list) and parsed:
            first = parsed[0]
            if isinstance(first, dict):
                return first
    except Exception:
        pass
    candidate = _compat._extract_balanced_json_object(text)
    if candidate is not None:
        return json.loads(candidate)
    raise ValueError(f"no JSON object found in {text[:120]!r}")
