"""Lenient JSON parsing and panel/geology schema normalization."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

logger = logging.getLogger("rlpe.llm_backends")

_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
_JSON_ARR_RE = re.compile(r"\[.*?\]", re.DOTALL)


def _last_balanced_json_array(text: str) -> str | None:
    """Return the LAST balanced JSON array substring, or None.

    2026-10-25 (round-6 P2): the non-greedy ``_JSON_ARR_RE`` matches the
    FIRST bracket group — a prose aside like ``"Sure — [see below]"``
    before the real array made the first-match parse fail, and the
    fallback then returned only the LAST OBJECT of the real array (the
    multi-panel answer collapsed to a single panel). Same string-aware
    scan as :func:`_last_balanced_json_object`, counting ``[``/``]``
    and skipping brackets inside string literals. The candidate must
    contain a ``{`` so ``[see below]``-style prose brackets never win.
    """
    if not text:
        return None
    last: str | None = None
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == "[":
            depth = 1
            j = i + 1
            in_string = False
            escape_next = False
            while j < n and depth > 0:
                cj = text[j]
                if in_string:
                    if escape_next:
                        escape_next = False
                    elif cj == "\\":
                        escape_next = True
                    elif cj == '"':
                        in_string = False
                else:
                    if cj == '"':
                        in_string = True
                    elif cj == "[":
                        depth += 1
                    elif cj == "]":
                        depth -= 1
                        if depth == 0:
                            candidate = text[i : j + 1]
                            if "{" in candidate:
                                last = candidate
                            break
                j += 1
            i = j
        else:
            i += 1
    return last


def _last_balanced_json_object(text: str) -> str | None:
    """Return the LAST balanced JSON object substring, or None.

    Uses a brace counter that respects string boundaries so that braces
    inside a string literal (e.g. ``"key": "{not really json}"``) do
    not throw the counter off. Audit 2026-08-17: when a thinking block
    contains an EXAMPLE JSON object (e.g. ``{"species": "species name"}``)
    and the real answer comes after ``</think>`` as a SECOND JSON
    object, ``parse_json_from_text``'s "load whole text" path used to
    pick the FIRST one. By returning the LAST balanced object we let
    callers default to the real answer.

    Returns ``None`` if no balanced object is found.
    """
    if not text:
        return None
    last: str | None = None
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == "{":
            depth = 1
            j = i + 1
            in_string = False
            escape_next = False
            while j < n and depth > 0:
                cj = text[j]
                if in_string:
                    if escape_next:
                        escape_next = False
                    elif cj == "\\":
                        escape_next = True
                    elif cj == '"':
                        in_string = False
                else:
                    if cj == '"':
                        in_string = True
                    elif cj == "{":
                        depth += 1
                    elif cj == "}":
                        depth -= 1
                        if depth == 0:
                            candidate = text[i : j + 1]
                            # Must contain at least one colon to be
                            # plausibly a JSON object (not a Python set
                            # literal or empty ``{}``).
                            if ":" in candidate:
                                last = candidate
                            break
                j += 1
            i = j
        else:
            i += 1
    return last


# ----------------------------------------------------------------------


# Lenient JSON loading (audit 2026-10-21, bug H5)
# ---------------------------------------------------------------------------
# A single trailing comma in an otherwise-valid JSON object
# (``{"label": "1", "species": "Genus sp.",}``) is one of the most
# common LLM output defects.  Before this repair pass the whole answer
# was discarded: ``parse_json_from_text`` raised ValueError and the
# panel fell back to the rule-based matcher, silently losing an
# otherwise perfectly good identification.  Note the sibling parser in
# ``semantic_engine._safe_json_loads`` already recovered trailing commas
# inside ARRAYS — the object case was the inconsistent one.
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _json_loads_lenient(raw: str) -> Any:
    """``json.loads`` with a trailing-comma repair pass.

    Tries the input verbatim first; on ``JSONDecodeError`` strips trailing
    commas before ``}`` / ``]`` and retries once.  Any other error
    propagates unchanged.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        repaired = _TRAILING_COMMA_RE.sub(r"\1", raw)
        if repaired == raw:
            raise
        return json.loads(repaired)


def parse_json_from_text(text: str) -> dict[str, Any]:
    """Parse the JSON answer out of an LLM response.

    Tries, in order: the whole text (after stripping code fences), then the
    first ``[...]`` array element, then the LAST balanced ``{...}`` object,
    then the FIRST ``{...}`` object.  This is robust to LLMs that emit a
    JSON array when asked for one, and to responses that carry a prose
    preamble containing a schema EXAMPLE before the real answer.

    2026-10-21 (audit H4): the "last balanced object" scan used to be the
    LAST path, so the "first ``{...}`` match" path short-circuited it
    whenever the first match happened to carry a ``species`` / ``label``
    key — which is exactly what a prompt EXAMPLE looks like.  The result
    was that the example shadowed the real answer
    (``<think>The schema is {"species": "species name"}.</think>`` +
    the real answer → the example was returned).  The last-balanced scan
    now runs FIRST, matching the documented intent ("the model puts prose
    first and JSON last").

    Returns a normalized dict with at minimum: ``label``, ``species``,
    ``confidence``, ``reasoning``.  Raises ``ValueError`` if no parseable
    JSON object can be found.
    """
    if not text:
        raise ValueError("empty text")
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    # 1) Try the whole cleaned text first
    try:
        obj = _json_loads_lenient(cleaned)
        if isinstance(obj, list):
            # Audit 2026-09-01 (live end-to-end test on Bandini_2011
            # via the cloud LLM): LLM returns the FULL multi-panel output
            # as a top-level JSON array — e.g. ``[{"label":"1",
            # "species":"Genus species A"}, {"label":"2", ...}, ...]``.
            # The previous implementation normalised only the FIRST
            # element of the array (line "Use the first object in the
            # array" below), discarding all subsequent panels. That
            # silently capped the LLM-first pipeline at exactly 1 row
            # per figure — collapsing the F1 ceiling to the proportion
            # of plates that contain a Fig. 1 species. Detect the array
            # path FIRST and normalise every element so the multi-
            # panel contract flows through.
            norm: list[dict[str, Any]] = []
            for item in obj:
                if isinstance(item, dict):
                    norm.append(_normalize_panel_dict(item))
            if norm:
                return {"_is_multi_panel": True, "panels": norm}
        elif isinstance(obj, dict):
            # Audit 2026-09-04 (llm-1): the LLM-first system prompt
            # demands exactly this shape — ``{"panels": [...]}`` — so a
            # fully prompt-compliant answer must unwrap to the multi-
            # panel contract instead of being fed to
            # ``_normalize_panel_dict`` (whose whitelist drops the
            # "panels" key and collapses the answer to one empty row).
            unwrapped = _unwrap_panels_object(obj)
            if unwrapped is not None:
                return unwrapped
            return _normalize_panel_dict(obj)
    except Exception:
        pass

    # 2) Try first JSON array element (when the LLM emits a list)
    arr_match = _JSON_ARR_RE.search(cleaned)
    if arr_match:
        try:
            arr = _json_loads_lenient(arr_match.group(0))
            if isinstance(arr, list) and arr:
                # Audit 2026-09-01 (live Bandini test): the previous
                # implementation normalised only the FIRST element of
                # the array (line "Use the first object in the array")
                # — silently dropping every subsequent panel. Now
                # normalise every element so a 31-panel Bandini_2011
                # caption round-trips as 31 MatchResults rather than 1.
                items = [x for x in arr if isinstance(x, dict)]
                if items:
                    if len(items) == 1:
                        return _normalize_panel_dict(items[0])
                    norm = [_normalize_panel_dict(it) for it in items]
                    return {"_is_multi_panel": True, "panels": norm}
        except Exception:
            pass

    # 2b) 2026-10-25 (round-6 P2): prose bracket before the array. The
    # non-greedy first match above grabbed the PROSE bracket group
    # ("Sure — [see below].\n[{...},{...}]") and failed to parse; the
    # next fallback would then return only the LAST OBJECT of the real
    # array — collapsing the multi-panel answer to one panel. Scan for
    # the last BALANCED array instead (string-aware, must contain "{").
    arr_tail = _last_balanced_json_array(cleaned)
    if arr_tail and (arr_match is None or arr_tail != arr_match.group(0)):
        try:
            arr = _json_loads_lenient(arr_tail)
            if isinstance(arr, list) and arr:
                items = [x for x in arr if isinstance(x, dict)]
                if items:
                    if len(items) == 1:
                        return _normalize_panel_dict(items[0])
                    norm2 = [_normalize_panel_dict(it) for it in items]
                    return {"_is_multi_panel": True, "panels": norm2}
        except Exception:
            pass

    # 3) Audit 2026-08-17: brace-balanced scan. Real LLM / Qwen3
    #    responses sometimes emit a prose preamble that itself
    #    contains ``{...}`` placeholders (e.g. "The relevant context is
    #    {locality: Tunisia, age: Late Cretaceous}") followed by a
    #    JSON object inside a ```json``` fence but the fence is
    #    unclosed (truncated output, max_tokens hit). The non-greedy
    #    ``_JSON_RE`` matches the FIRST prose block — which is
    #    NOT valid JSON — and json.loads raises. ``_last_balanced_json_object``
    #    scans for balanced braces and returns the LAST one, which is
    #    almost always the real JSON answer (the model puts prose
    #    first and JSON last).
    #
    #    2026-10-21 (audit H4): this path used to run AFTER the
    #    first-match path, which made it effectively unreachable: the
    #    first-match path accepts any object carrying a ``species`` /
    #    ``label`` key, and a prompt EXAMPLE carries exactly those
    #    keys.  Measured before the fix:
    #      '<think>The schema is {"species": "species name"}.</think>'
    #      + the real answer  ->  species = 'species name'   (EXAMPLE)
    #      'Example: {...}\nAnswer: {...}'  ->  the EXAMPLE
    #    The last-balanced scan now runs FIRST, which is what the
    #    docstring of ``_last_balanced_json_object`` always promised.
    last_obj = _last_balanced_json_object(cleaned)
    if last_obj is not None:
        try:
            obj = _json_loads_lenient(last_obj)
            if isinstance(obj, dict):
                unwrapped = _unwrap_panels_object(obj)
                if unwrapped is not None:
                    return unwrapped
                return _normalize_panel_dict(obj)
        except Exception:
            pass
    # 4) Fall back to first {...} match (non-greedy to avoid swallowing).
    #    Audit 2026-08-17 BUG-C: when prose preamble contains inline
    #    JSON-like placeholders (e.g. ``{foo: bar}`` quoting a dictionary
    #    shape), the non-greedy ``_JSON_RE`` matches the FIRST object
    #    — which is not the real answer. We accept the match only if
    #    it carries at least one of the schema's expected keys
    #    (``species`` / ``label``); otherwise give up.
    obj_match = _JSON_RE.search(cleaned)
    if obj_match:
        try:
            obj = _json_loads_lenient(obj_match.group(0))
            if isinstance(obj, dict):
                unwrapped = _unwrap_panels_object(obj)
                if unwrapped is not None:
                    return unwrapped
                if any(k in obj for k in ("species", "label")):
                    return _normalize_panel_dict(obj)
                # else: not a panel-shape JSON, keep looking
        except Exception:
            pass
    raise ValueError("No parseable JSON object found in LLM output.")


# ---------------------------------------------------------------------------
# Schema whitelist for ``_normalize_panel_dict`` (audit 2026-08-19
# Phase 4B M-21). The species-identification vision prompt declares a
# JSON contract with a fixed set of canonical keys plus a handful of
# optional structured extras (see ``_MATCH_PANEL_SYSTEM`` in
# ``semantic_engine.py``). Without an explicit whitelist, the LLM occasionally
# emits hallucinated fields ("ocr_confidence", "valid_name",
# "fake_field", ...) which — even when filtered by the canonical-key
# loop below — pollute log output, downstream record schemas, and the
# export pipeline. The whitelist enumerates every key that downstream
# code is allowed to see; anything else is dropped with a debug log so
# audit can spot prompt drift.
# ---------------------------------------------------------------------------
_ALLOWED_PANEL_FIELDS = frozenset(
    {
        # Canonical output schema (the four fields the function
        # always emits).
        "label",
        "species",
        "confidence",
        "reasoning",
        # Optional structured fields documented in LLM match-panel
        # prompts (``_MATCH_PANEL_SYSTEM``); the LLM may emit any
        # subset of these per response.
        "open_nomenclature_strength",
        "alternative",
        "is_radiolarian",
        "extraction_method",
        "notes",
        # Caller-managed structural extras forwarded to downstream
        # code (added by ``infer_panel`` / ``infer_text`` after the
        # raw JSON is parsed).
        "raw_text",
        "fallback_used",
        "multimodal_degraded",
        "extra_image_unsupported",
        "error",
        # Lists / nested dicts occasionally emitted when the prompt
        # explicitly asks for them (e.g. ``species_list`` for
        # "list every species in this plate").
        "species_list",
        # Arbitrary structured extras preserved for downstream consumers
        # that understand them (e.g. ``morphology`` shell descriptors,
        # ``stratigraphy`` age/formation dicts).
        "morphology",
        "stratigraphy",
    }
)


def _unwrap_panels_object(obj: dict[str, Any]) -> dict[str, Any] | None:
    """Return the multi-panel contract for a prompt-compliant
    ``{"panels": [...]}`` answer, or ``None`` when ``obj`` is not that
    shape.

    audit 2026-09-04 (llm-1): the LLM-first system prompt requires the
    model to answer ``{"panels": [...]}`` — but the per-panel whitelist
    in ``_normalize_panel_dict`` drops the "panels" key, so a compliant
    answer collapsed to a single empty row. Unwrapping happens at the
    parse layer, before the whitelist ever sees a panel dict.
    """
    panels_val = obj.get("panels")
    if not isinstance(panels_val, list):
        return None
    items = [p for p in panels_val if isinstance(p, dict)]
    if not items:
        # Placeholder contract ("{"panels": []}" for auto captions) —
        # return an explicitly empty multi-panel result rather than a
        # fabricated empty row.
        return {"_is_multi_panel": True, "panels": []}
    return {
        "_is_multi_panel": True,
        "panels": [_normalize_panel_dict(p) for p in items],
    }


def _normalize_panel_dict(obj: dict[str, Any]) -> dict[str, Any]:
    # Audit M-21 (Phase 4B 2026-08-19): schema whitelist post-filter.
    # The LLM occasionally emits hallucinated extras ("ocr_confidence",
    # "valid_name", "fake_field", ...) which, without filtering, would
    # either leak through as canonical fields or be preserved as
    # "structural extras" (list/dict values) downstream. The whitelist
    # explicitly enumerates every key that downstream code is allowed
    # to see — anything else is dropped with a debug log so audit can
    # spot prompt drift.
    if obj:
        dropped = [k for k in list(obj.keys()) if k not in _ALLOWED_PANEL_FIELDS]
        if dropped:
            logger.debug("Dropped hallucinated panel fields: %s", sorted(dropped))
            for k in dropped:
                obj.pop(k, None)

    # Audit M12: the LLM may return ``confidence`` as a string like
    # ``"high"`` / ``"medium"`` / ``"0.8"`` / ``"low"`` instead of a
    # number. The previous code unconditionally called
    # ``float(obj.get("confidence", 0.0))`` which raised ValueError
    # on those non-numeric strings and broke the whole parse. We
    # now coerce safely: numeric types pass through, numeric
    # strings are parsed, anything else (including None) defaults
    # to 0.0.
    raw_conf = obj.get("confidence", 0.0)
    if isinstance(raw_conf, bool):
        # ``bool`` is a subclass of ``int`` in Python — treat True as
        # 1.0 and False as 0.0 so ``True`` doesn't leak through.
        conf_value = 1.0 if raw_conf else 0.0
    elif isinstance(raw_conf, (int, float)):
        conf_value = float(raw_conf)
    elif isinstance(raw_conf, str):
        try:
            conf_value = float(raw_conf.strip())
        except (TypeError, ValueError):
            conf_value = 0.0
    else:
        # None, list, dict, object — none are sensible confidence
        # values, so default to 0.0 instead of crashing.
        conf_value = 0.0
    # 2026-10-25 (round-6 P1): Python's json accepts the bare NaN /
    # Infinity literals and CPython's min(1.0, nan) returns 1.0 (the
    # comparison is False, so the FIRST argument survives) — the clamp
    # below upgraded a garbage verdict to PERFECT confidence, sailing
    # through every downstream threshold gate. Non-finite values are
    # meaningless as confidences: zero them here, the clamp stays
    # behaviour-preserving for finite inputs.
    if not math.isfinite(conf_value):
        conf_value = 0.0
    # 2026-09-15 (batch_2020 audit): str(None) minted the literal string
    # "None" when the model returned JSON null — a truthy value that
    # slipped past the ``or None`` fallback and reached matches.jsonl as
    # a species. Coerce None to None BEFORE stringifying (label too).
    _raw_species = obj.get("species")
    _raw_label = obj.get("label")
    out: dict[str, Any] = {
        "label": (str(_raw_label).strip() or None) if _raw_label is not None else None,
        "species": (str(_raw_species).strip() or None) if _raw_species is not None else None,
        "confidence": conf_value,
        "reasoning": str(obj.get("reasoning", "")).strip() or "No reasoning provided.",
    }
    out["confidence"] = max(0.0, min(1.0, round(out["confidence"], 2)))
    # Audit 2026-08-17 BUG-E: preserve structural extras (e.g.
    # ``species_list`` returned when the prompt asks for "list every
    # species in this plate"). The previous implementation returned
    # only the 4 normalized keys, silently dropping any list/dict
    # fields the caller explicitly asked for. We keep any list-typed
    # or dict-typed values verbatim so callers can consume them
    # downstream (e.g. for per-panel species matching against gold).
    #
    # Audit 2026-08-19 Phase 4B M-21: extend the preservation rule
    # to cover ALL whitelisted keys (scalar + structural). The
    # pre-filter above already drops everything that isn't in
    # ``_ALLOWED_PANEL_FIELDS``; the structural-extras loop below
    # was previously limited to ``list``/``dict`` only. With the
    # whitelist authoritative, any whitelisted value (including
    # ``notes: "..."`` or ``alternative: "X"``) is preserved
    # verbatim — the only remaining drops are the hallucinated
    # fields the pre-filter already removed.
    for k, v in obj.items():
        if k in out:
            continue
        if k in _ALLOWED_PANEL_FIELDS:
            out[k] = v
    # audit 2026-08-19 Phase 1d (B-7): open-nomenclature discount.
    # ICZN open-nomenclature markers (cf./aff./?/ex gr.) mean the
    # identification is *not* at species level. Previously the LLM
    # could return confidence=0.9 for "Triactoma cf. kamoensis" and
    # the F1 would credit a gold match against "Triactoma kamoensis"
    # as a true positive even though the LLM explicitly said
    # "compare-with" the species. Discount the confidence here so
    # downstream scoring treats open-nomenclature rows as lower-trust.
    if isinstance(out.get("species"), str) and out["species"]:
        _apply_open_nomen_discount(out)
    return out


# Confidence caps for open-nomenclature markers. Mirrors the
# ``open_nomenclature_strength`` field we ask the LLM to emit on
# match_panel output (audit 2026-08-19 Phase 1d). The discount is
# applied as a *post-filter* on the normalized species string so it
# works regardless of whether the LLM returns the
# ``open_nomenclature_strength`` field or not.
_OPEN_NOMEN_CF_AFF_CAP = 0.55  # cf. / aff. / ?
_OPEN_NOMEN_EX_GR_CAP = 0.50  # ex gr. (group)


def _apply_open_nomen_discount(out: dict[str, Any]) -> None:
    """Discount ``out['confidence']`` when the species carries ICZN
    open-nomenclature markers.

    audit 2026-08-19 Phase 1d (B-7): cf./aff./? -> cap at 0.55,
    ex gr. -> cap at 0.50. Detection is regex-based on the
    already-normalized species string (catches both with-period
    and bare-word forms). Detection runs *after* the species has
    been str-stripped but *before* any further normalization, so a
    literal "cf" / "aff" without trailing period still triggers.

    Mutates ``out`` in place; no return value.
    """
    species = out.get("species") or ""
    if not species:
        return
    # "cf." / "aff." / "cf" / "aff" as standalone tokens. The
    # leading/trailing boundary guard avoids matching the
    # substring inside longer words (e.g. "pacificus" doesn't
    # match "cf"). Case-insensitive — gold uses lowercase but
    # OCR-derived text sometimes uppercases.
    has_cf_aff = bool(re.search(r"\b(?:cf|aff)\.?\b", species, flags=re.IGNORECASE))
    # "?" literal — gold/caption convention is "(?)" before sp.
    # but raw LLM output may emit "?" anywhere. Only treat as
    # open-nomen when "?" appears between the genus and the
    # epithet/sp. marker (i.e. the question-mark-in-binomial
    # convention). A bare "?" at end of "Genus?" without sp. is
    # also valid (genus uncertain).
    has_question = "?" in species
    # "ex gr." — ICZN group marker. Match "ex gr." with optional
    # whitespace; also catch the rarer "ex.gr." abbreviation.
    has_ex_gr = bool(re.search(r"\bex\.?\s*gr\.?\b", species, flags=re.IGNORECASE))
    if has_ex_gr:
        out["confidence"] = min(out["confidence"], _OPEN_NOMEN_EX_GR_CAP)
    elif has_cf_aff or has_question:
        out["confidence"] = min(out["confidence"], _OPEN_NOMEN_CF_AFF_CAP)


# ---------------------------------------------------------------------------
# Schema whitelist for ``extract_geology`` vision outputs (audit 2026-08-19
# M-12). The geology vision prompt declares a JSON contract with ~14
# well-known keys (age/formation/ma_top/...). Without a whitelist, the LLM
# occasionally emits hallucinated extras ("habitat", "depositional_environment",
# "paleoclimate", ...) which become formal fields in panel.metadata.geology_links
# and pollute downstream filtering/scoring. Whitelist filters the dict
# *in place* and logs a warning listing the dropped keys so audit can spot
# prompt drift.
# ---------------------------------------------------------------------------
_GEO_KEY_WHITELIST = frozenset(
    {
        # Identification / chronostratigraphy
        "age",
        "chronostratigraphy",
        "chronostratigraphy_rank",
        "ma_top",
        "ma_base",
        "ma_mid",
        "biozone",
        "stage",
        # Lithostratigraphy
        "formation",
        "member",
        "group",
        "lithology",
        "thickness",
        "thickness_m",
        # Geography / locality
        "locality",
        "country",
        "latitude",
        "longitude",
        "paleo_latitude",
        "paleo_longitude",
        # Species linkage
        "species",
        # Provenance / quality
        "confidence",
        "source",
        "notes",
        "evidence",
        "evidence_text",
        "section_type",
        "link_source",
        "figure_id",
        # Layer index fields (for strat_column / litholog_column)
        "layer_index",
        "y_top_normalized",
        "y_base_normalized",
        # Internal markers stamped by extract_geology post-processing
        "_layer_index",
        "_y_top_normalized",
        "_y_base_normalized",
        "_thickness_m",
    }
)


def _validate_ma_range(ma_top: Any, ma_base: Any) -> tuple[Any, Any]:
    """Validate (and auto-swap) an inverted Ma-range pair.

    Audit 2026-08-19 Phase 4B M-22: ICZN / stratigraphic convention is
    ``ma_top < ma_base`` (younger = smaller Ma, top of section is the
    younger boundary). The vision LLM occasionally emits the inverted
    range — e.g. reads a stratigraphic column with old-at-top axis
    convention and reports ``ma_top > ma_base``.

    This helper AUTO-SWAPS an inverted pair with a WARNING log so the
    caller still has *some* usable range to work with (better than
    dropping both values when one of them is plausibly correct).

    Returns ``(ma_top, ma_base)`` — either the input unchanged or the
    swapped pair. Non-numeric values are passed through unchanged
    (the strict null-on-violation path lives in
    ``semantic_engine._validate_ma_range``; this helper just fixes the
    ordering when both numbers are present and comparable).

    This helper is intentionally DIFFERENT from
    ``rlpe.semantic_engine._validate_ma_range``: the engine helper enforces
    the schema contract (null on violation); the llm_backends helper
    fixes the value (swap on violation). Both helpers coexist — the
    engine one runs in the strict ``extract_geology`` pipeline, this
    one is exposed here for callers who prefer auto-fix over rejection.
    Note: ``_apply_geo_whitelist`` does NOT auto-call this helper; that
    pipeline relies on the strict engine helper downstream, so a
    swap here would mask bad ranges from the engine's null branch.
    Callers that want lenient swap-on-violation behavior should call
    this helper explicitly.
    """
    if ma_top is None or ma_base is None:
        return ma_top, ma_base
    try:
        top_f = float(ma_top)
        base_f = float(ma_base)
    except (TypeError, ValueError):
        return ma_top, ma_base
    if top_f > base_f:
        logger.warning(
            "Ma range reversed (ma_top=%r > ma_base=%r); swapping",
            ma_top,
            ma_base,
        )
        return ma_base, ma_top
    return ma_top, ma_base


def _apply_geo_whitelist(item: dict[str, Any]) -> dict[str, Any]:
    """Filter ``item`` to keys in :data:`_GEO_KEY_WHITELIST`.

    Audit 2026-08-19 M-12: the geology vision prompt asks for a fixed
    schema, but LLMs occasionally invent extras ("habitat",
    "depositional_environment", "paleoclimate", ...). Those extras were
    being persisted as first-class fields in
    ``panel.metadata.geology_links`` and silently breaking downstream
    filtering. This helper strips them, logging a warning so audit can
    catch prompt drift.

    Note: ``_apply_geo_whitelist`` does NOT call
    :func:`_validate_ma_range` — the strict null-on-violation policy
    is owned by ``semantic_engine._validate_ma_range``, which runs downstream
    of this helper inside ``extract_geology``. Adding a swap here
    would mask bad ranges from the engine's null branch and silently
    break the M-13 regression tests in
    ``tests/test_audit_2026_08_19_phase2b_llm_prompts.py``. Callers
    wanting lenient swap-on-violation should call
    ``_validate_ma_range`` explicitly.

    Returns the filtered dict (same object, mutated in place for
    convenience). Returns ``item`` unchanged if it is not a dict.
    """
    if not isinstance(item, dict):
        return item
    extras = set(item.keys()) - _GEO_KEY_WHITELIST
    if extras:
        logger.warning(
            "LLM output dropped non-whitelisted geology fields: %s",
            sorted(extras),
        )
        for k in extras:
            item.pop(k, None)
    return item
