"""Sample Units helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

import re

from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat

_SAMPLE_CODE_ALNUM_RE = re.compile(r"^([A-Z]+)(\d.*)$")


def sample_code_aliases(code: str | None) -> set[str]:
    """Alias keys for matching a caption sample code against prose
    variants ("CH4" ↔ "CHA4" — the caption drops the section-name
    vowel). Case/punctuation-insensitive; the alpha prefix also matches
    with trailing vowels stripped."""
    c = _compat.re.sub(r"[^A-Za-z0-9]", "", str(code or "")).upper()
    if not c:
        return set()
    out = {c}
    m = _compat._SAMPLE_CODE_ALNUM_RE.match(c)
    if m:
        prefix, rest = m.groups()
        stripped = prefix.rstrip("AEIOU")
        if stripped:
            out.add(stripped + rest)
    return out


def sample_codes_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return bool(_compat.sample_code_aliases(a) & _compat.sample_code_aliases(b))


_SAMPLE_UNIT_RE = re.compile(
    r"\bSample\s+([A-Z]{1,4}\d[A-Za-z0-9]*)"  # 1: sample code
    # gaps cross sentence-internal dots AND PDF line breaks (OD section
    # text wraps mid-sentence: "sample CHA4 released\nan association
    # attributed to UAZ 5-7 of …") but not semicolons — the next sample
    # clause starts there
    r"[^;]{0,160}?"
    r"(?:correspond\w* to|correlativ\w* with|attributed to)"
    r"[^;]{0,60}?"
    # 2: unit — vocabulary-constrained like the unit regexes above
    r"\b((?:UAZ|Subzone|Zone|Unit|Assemblage|Bed)\s?\d(?:\s?[–—-]\s?\d)?[A-Za-z]?)"
    # 3/4: optional verbatim age tail — "of late Bathonian or early
    # Callovian age" / "(middle Bathonian–early Callovian age)"
    r"(?:\s+(?:of\s+)?([^;]{3,90}?\bage)|\s*\(([^();]{3,90}?\s+age)\))?",
    re.IGNORECASE,
)


def _norm_sample_unit_key(raw: str | None) -> str:
    """Normalize a unit reference to the ``NAME SUB`` resolution-map key
    shape ("uaz 5 – 6" → "UAZ 5-6")."""
    unit = _compat.re.sub(r"\s+", " ", str(raw or "").strip()).upper()
    return _compat.re.sub(r"\s*[–—-]\s*", "-", unit)


def extract_sample_unit_map_regex(
    sections: list[dict[str, _compat.Any]] | None,
    wanted_samples: set[str] | None = None,
) -> dict[str, dict[str, _compat.Any]]:
    """Regex fallback for the sample→unit map, from the paper prose.

    Shapes seen in Boughdiri 2007:
      * "Sample MB4 … contained an association corresponding to UAZ 6"
      * "sample OTA1 … correlative with UAZ 7 of late Bathonian or
        early Callovian age"
      * "Sample CHA2 corresponds to UAZ 5-6 of latest Bajocian–middle
        Bathonian age"

    Only samples matching ``wanted_samples`` (alias-matched — the
    caption may abbreviate) are returned; ``age_text`` stays VERBATIM.
    Keys are the wanted-sample spelling so the row-level lookup needs
    no fuzzy matching.
    """
    out: dict[str, dict[str, _compat.Any]] = {}
    if wanted_samples is not None and not wanted_samples:
        return out
    for sec in sections or []:
        text = sec.get("text") or ""
        if not text:
            continue
        for m in _compat._SAMPLE_UNIT_RE.finditer(text):
            code = m.group(1).upper()
            key = next(
                (w for w in (wanted_samples or []) if _compat.sample_codes_match(code, w)),
                code,
            )
            if wanted_samples is not None and key not in wanted_samples:
                continue
            if key in out:
                continue
            entry: dict[str, _compat.Any] = {"unit": _compat._norm_sample_unit_key(m.group(2))}
            age = (m.group(3) or m.group(4) or "").strip()
            if age:
                entry["age_text"] = age
            out[key] = entry
    return out


def parse_sample_resolution_response(
    out: dict[str, _compat.Any] | None, wanted_samples: set[str] | None
) -> dict[str, dict[str, _compat.Any]]:
    """Tolerantly parse the LLM's ``sample_codes`` map (same response
    object as :func:`parse_unit_resolution_response`). Keys are the
    wanted-sample spelling; units not resolvable to a wanted sample are
    dropped so a chatty model cannot invent samples the captions never
    cite."""
    samples = (out or {}).get("sample_codes")
    if not isinstance(samples, dict):
        return {}
    parsed: dict[str, dict[str, _compat.Any]] = {}
    for name, val in samples.items():
        if not isinstance(val, dict):
            continue
        unit = _compat._norm_sample_unit_key(val.get("unit"))
        if not unit:
            continue
        key = next(
            (w for w in (wanted_samples or []) if _compat.sample_codes_match(str(name), w)),
            None,
        )
        if key is None:
            continue
        if key in parsed:
            continue
        entry: dict[str, _compat.Any] = {"unit": unit}
        age = str(val.get("age_text")).strip() if val.get("age_text") else ""
        if age:
            entry["age_text"] = age
        sec = str(val.get("section")).strip() if val.get("section") else ""
        if sec:
            entry["section"] = sec
        parsed[key] = entry
    return parsed
