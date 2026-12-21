from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

import re
from typing import Any

# ---------------------------------------------------------------------------
# JSON parsing helpers (more lenient than the backend's default)
# ---------------------------------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)



_TELEMETRY_KEYS = (
    "llm_request_id",
    "llm_model_version",
    "llm_usage",
)



def _safe_json_loads(text: str) -> Any:
    """Parse JSON from text, tolerating ```json fences and preamble.

    Tries the whole text first, then a JSON array, then a JSON object. If
    parsing fails on a top-level array (e.g. LLM produced a syntax error
    inside), falls back to extracting *individual* balanced objects from
    the text so we can recover as much structure as possible.

    2026-10-21 (audit H5): a single TRAILING COMMA in an otherwise
    valid object (``{"label": "1", "species": "Genus sp.",}``) made the
    whole answer unrecoverable — the object-regex fallback below also
    failed to parse it, so the function raised and the panel's LLM
    identification was lost entirely.  The array path already recovered
    trailing commas (via the balanced-object recovery), so the object
    path was the inconsistent one.  ``_json_loads_lenient`` is now used
    for every parse attempt here.
    """
    if not text:
        raise ValueError("empty text")
    text = text.strip()
    # Strip common code fences
    text = _compat.re.sub(r"^```(?:json)?\s*", "", text, flags=_compat.re.MULTILINE)
    text = _compat.re.sub(r"\s*```$", "", text, flags=_compat.re.MULTILINE)
    # 1) Whole text
    try:
        parsed = _compat._json_loads_lenient(text)
        # Audit 2026-09-04 (CI regression fix): do NOT unwrap a
        # top-level array to its first element. ``parse_caption``
        # expects a list of items and iterates ``for item in data``;
        # unwrapping the array to a single dict causes the iteration
        # to never enter the loop and the function returns 0 pairs
        # (e.g. ``TestB8ParseCaptionNormalizes::test_llm_cf_no_period
        # _passes_through_normalize`` fails with ``len(pairs) == 0``).
        # The audit 2026-09-01 unwrap was for the range-chart
        # extractor; ``range_chart_extractor._safe_json_loads`` has
        # its own local copy that does the unwrap, so removing it
        # here doesn't regress that consumer.
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass
    # 2) First array match
    arr_match = _compat._JSON_ARRAY_RE.search(text)
    # Track whether step 2 actually *attempted* a parse (i.e. the regex
    # matched a [...] substring) so step 4 (balanced-object recovery)
    # only runs as a recovery for a *broken array*. Without this gate,
    # M20 made step 4 run for every non-array input too, which turned
    # a single-object preamble like ``"Here is the result: {\"a\": 1}
    # Done."`` into a list ``[{"a": 1}]`` and broke the
    # ``_safe_json_loads_with_preamble`` regression test.
    arr_attempted_and_failed = False
    if arr_match:
        try:
            return _compat._json_loads_lenient(arr_match.group(0))
        except Exception:
            arr_attempted_and_failed = True
    # M20: when the array regex matched but failed to parse (typical
    # for LLM output like "[obj, obj, obj]" missing a comma or with
    # trailing junk), try the balanced-objects recovery *before*
    # falling back to the first-object regex. The first-object regex
    # often grabs an *interior* object of the broken array (e.g. the
    # second element), hiding the rest of the data. The balanced-
    # objects pass returns every valid object and lets the caller
    # decide which is the "real" answer.
    # 4) Best-effort: find every balanced {...} block in the text and
    #    parse them individually. Useful when the LLM emits a malformed
    #    array (missing comma, extra brace) but each object is valid.
    if arr_attempted_and_failed:
        items = _compat._extract_balanced_objects(text)
        if items:
            return items
    # 3) First object match. audit 2026-07-31: the greedy
    # ``_JSON_OBJECT_RE`` (``\{.*\}``) spans MULTIPLE concatenated
    # objects ("{"a": 1} {"b": 2}") and fails to parse the whole
    # span, discarding valid output. Try each balanced object
    # non-greedily and return the first that parses.
    for obj_match in _compat.re.finditer(r"\{.*?\}", text, _compat.re.DOTALL):
        try:
            return _compat._json_loads_lenient(obj_match.group(0))
        except Exception:
            continue
    raise ValueError(f"No JSON object/array found in text: {text[:200]!r}")



def _extract_balanced_objects(text: str) -> list[Any]:
    """Find every balanced ``{...}`` substring in ``text`` and parse each."""
    out: list[Any] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c != "{":
            i += 1
            continue
        # Try to find the matching closing brace, tracking nesting.
        depth = 0
        j = i
        in_str = False
        escape = False
        while j < n:
            ch = text[j]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
            j += 1
        # Check bounds BEFORE using j: when j >= n the loop exited
        # because we ran off the end without finding a closing brace
        # (depth != 0). In that case text[i:j+1] would be text[i:n+1]
        # which Python slices gracefully but produces garbage.
        if j >= n:
            break
        if depth != 0:
            break
        snippet = text[i : j + 1]
        try:
            out.append(_compat._json_loads_lenient(snippet))
        except Exception:
            # Try the "balanced to the closest closing brace" approach.
            # If this also fails, skip and continue.
            pass
        i = j + 1
    return out



def _telemetry_subset(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Pick LLM telemetry fields from a backend raw result.

    LLM stage callers propagate ``raw`` into ``PanelMatch.raw``; pipeline
    stage-4 then copies these into MatchResult metadata (request id,
    model version, token usage — cost accounting was removed in F17).
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    rid = raw.get("request_id")
    if rid:
        out["llm_request_id"] = str(rid)
    mv = raw.get("model_version")
    if mv:
        out["llm_model_version"] = str(mv)
    usage = raw.get("usage")
    if isinstance(usage, dict):
        # M12: whitelist only safe usage fields. The raw ``usage`` dict from
        # the provider can contain PII or internal fields (cache TTL,
        # invocation id, organization id, routing data, etc.). We only
        # forward the well-known token accounting fields.
        safe_usage: dict[str, Any] = {}
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            if key in usage:
                safe_usage[key] = usage[key]
        if safe_usage:
            out["llm_usage"] = safe_usage
    return out
