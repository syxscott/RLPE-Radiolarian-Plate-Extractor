"""Unit Age helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

import re

from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat

# ---------------------------------------------------------------------------
# 2026-09-14: caption-item sample/stratigraphic-unit capture + paper-level
# unit→age resolution (Beccaro 2006 age-mismatch root cause).
#
# Many radiolarian papers attach PER-SPECIMEN stratigraphy to each plate
# item — "1 – Species AUTHOR, CV 60, UAZ A, x250" — where the sample code
# and the local biozone unit (UAZ A) live in the CAPTION, while the
# unit's AGE lives in the prose ("UAZ A is assigned to early?–mid
# Bathonian – early Callovian pars", "UAZ B (early Callovian pars –
# early Oxfordian)"). The proximity geology linker cannot see this chain:
# it matched a geological-setting record wholesale and stamped
# "Early Jurassic 174.7-201.4" onto Middle-Jurassic panels.
#
# These helpers are generic: the unit-token vocabulary (UAZ / Zone /
# Subzone / Unit / Assemblage / Bed) and the section-code shape
# (1-3 capitals + number) cover the common biostratigraphy conventions
# without any paper-specific rule.
# ---------------------------------------------------------------------------

_ITEM_SAMPLE_RE = re.compile(r"\b([A-Z]{1,3})\s?(\d+(?:\.\d+)?)\b")
# 2026-10-24 (live validation, Tekin 2020 "… Orbuk-15"): caption items
# often cite hyphenated field-sample codes ("A, Betraccium kennecottense
# Carter, 1993, Orbuk-15") and deep-sea "Site NNNN[H]" codes that the
# letter+digit pattern cannot see — the caption-item context then
# reported "sample None" while the sample code sat inside the item text.
# The hyphenated form requires a capitalised word (2+ letters); within a
# caption-item context the sample reading is the overwhelmingly probable
# one, and candidates stay visible to operators via sample_ids.
_ITEM_HYPHEN_SAMPLE_RE = re.compile(r"\b([A-Z][A-Za-z]{2,7})-(\d{1,3})\b")
_ITEM_SITE_SAMPLE_RE = re.compile(r"\bSite\s+(U?\d{2,4})([A-Z]?)", re.IGNORECASE)
_ITEM_UNIT_RE = re.compile(
    r"\b(UAZ|Subzone|Zone|Unit|Assemblage|Bed)\s+([A-Z]|\d+|[IVX]+)\b",
    re.IGNORECASE,
)
# Item start: "1 – …" (Beccaro, any dash kind), "1) …" / "1. …" at line
# start, "; 2) …" — Boughdiri 2007 writes plate items as
# "…; 2) Palinandromeda podbielensis (OZVOLDOVA), MB4, …" with the
# previous item ending in ";" on the SAME line — and "scale. 1) …"
# (same-line sentence end). The item text must start with a CAPITAL
# (genus) so prose like "in Fig. 3) rare" or "550 µm; 7 of these"
# cannot split.
_ITEM_SPLIT_RE = re.compile(
    # 2026-10-24 (live validation, Tekin 2020): letter item labels split
    # too — Geodiversitas-style plate captions label specimens
    # "A, <Species> …; B, …" rather than "1 – <Species> …". Adds (a) the
    # single capital letter as a label, (b) the comma as a separator,
    # (c) ": " as an item-start anchor (captions run "…section: A, …").
    # The "(?=[A-Z])" lookahead still requires a capital after the
    # separator, so prose like "7 of these" or "12, 550 µm" cannot split.
    r"(?:^|[\n;]|\.\s|:\s)\s*(\d{1,3}|[A-Z])\s*(?:[-–—),]|\.\s)\s*(?=[A-Z])",
    re.MULTILINE,
)

# 2026-09-14 (tightened): the unit name must come from the KNOWN
# vocabulary in _ITEM_UNIT_RE, and the name/number junction must stay
# on one line. The previous "any 2+ capitals" shape flooded matches on
# PDF line-wrapped words ("BAUMGARTNE R", "PLATEA U"), and the
# unbounded \s+ before "assigned to" let sentence-distance matches
# swallow the real "UAZ A is assigned to …".
_UNIT_NAME_RE = r"((?:UAZ|Subzone|Zone|Unit|Assemblage|Bed))"
_UNIT_AGE_ASSIGNED_RE = re.compile(
    _UNIT_NAME_RE + r"\s+([A-Z]|\d+|[IVX]+)\s+(?:is|was)\s+assigned to\s+([^(.]{3,160})",
    re.IGNORECASE,
)
_UNIT_AGE_HEADING_RE = re.compile(
    _UNIT_NAME_RE + r"\s+([A-Z]|\d+|[IVX]+)\s*\(\s*([^)]{3,200}?)\s*\)",
    re.IGNORECASE,
)
# Third prose shape (Beccaro 2006 biozones + conclusions): the AGE comes
# first with the unit cited in parentheses after it —
#   "… deposition began in the early?-mid Bathonian-early Callovian
#    pars (UAZ A) at the Coston delle Vette section"
_UNIT_AGE_BEFORE_RE = re.compile(
    r"([^(.\n]{10,160}?)\s*\(\s*" + _UNIT_NAME_RE + r"\s+([A-Z]|\d+|[IVX]+)\s*\)",
    re.IGNORECASE,
)
# Fourth prose shape (2026-09-15, Ozkan 2020 Erzincan): "dated ... as
# <stage phrase> (UNIT N to M; <age>)" — the unit carries a RANGE sub
# number ("UAZ 9 to 11e12") and the age sits in the parens after a
# semicolon. Neither the assigned/heading shapes (single sub token, no
# range) nor the before-shape (age before the parens, unit sub is a
# single token) match it. Groups: 1 = pre-paren window (may hold a
# stage phrase like "middle Oxfordian–Tithonian"), 2 = unit name,
# 3 = first sub number (the map key), 4 = paren age tail.
_UNIT_AGE_DATED_RE = re.compile(
    r"\bdated\b[^.;()]{0,120}?([A-Za-z][^.;()]{0,100}?)\s*\(\s*"
    + _UNIT_NAME_RE
    + r"\s+([A-Z]|\d+|[IVX]+)"
    + r"(?:\s*(?:to|[–—-])\s*[A-Za-z0-9]+)*"
    + r"\s*[;,]\s*([^)]{3,90}?)\s*\)",
    re.IGNORECASE,
)
_STAGE_WORDS = (
    "Bathonian|Bajocian|Callovian|Oxfordian|Kimmeridgian|Tithonian|"
    "Pliensbachian|Toarcian|Sinemurian|Hettangian|Aalenian|Valanginian|"
    "Hauterivian|Barremian|Aptian|Albian|Cenomanian|Turonian|Coniacian|"
    "Santonian|Campanian|Maastrichtian|Norian|Rhaetian|Carnian|Anisian|"
    "Ladinian|Sakmarian|Artinskian|Darriwilian|Telychian|Sheinwoodian|"
    "Jurassic|Triassic|Cretaceous|Permian|Ordovician|Silurian"
)
_STAGE_TAIL_RE = re.compile(
    r"(?:^|[;,]|\b(?:in the|of the|from the|began|started|spans)\b)([^;]{0,160}?("
    + _STAGE_WORDS
    + r")[^;]{0,80})$",
    re.IGNORECASE,
)
# Standard age phrase: optional early/late/mid/middle qualifiers joined by
# dashes, one or more stage words, optional "pars" qualifier —
# "early?-mid Bathonian-early Callovian pars", "mid?-late? Oxfordian",
# "middle Oxfordian–Tithonian" (2026-09-15: "middle" added — Ozkan 2020).
_STAGE_PHRASE_RE = re.compile(
    r"(?:(?:early|late|mid|middle)\??\s*[-–—]\s*)?(?:(?:early|late|mid|middle)\??\s*)?(?:"
    + _STAGE_WORDS
    + r")(?:\s+pars\b)?(?:(?:\s*[-–—]\s*|\s+to\s+)(?:(?:early|late|mid|middle)\??\s*)?(?:"
    + _STAGE_WORDS
    + r")(?:\s+pars\b)?)*",
    re.IGNORECASE,
)
# Fifth shape (2026-09-15, verb-independent bracket rule): ANY sentence
# that puts a unit (with an optional range sub number) in parentheses
# followed by a well-formed stage phrase —
#   "… (UAZ 9 to 11–12; Late Jurassic)" without the word "dated",
#   "… (UAZ 7; late Middle Jurassic)",
# covers the same class as the dated shape regardless of the verb used
# ("indicates", "correlates with", "assigned an age of", …). The tail is
# the _STAGE_PHRASE_RE itself, so a non-age tail ("see Baumgartner")
# cannot match. Groups: 1 = unit name, 2 = first sub (map key),
# 3 = age phrase. Registered in extract_unit_age_map_regex's table.
_UNIT_PAREN_AGE_RE = re.compile(
    r"\(\s*"
    + _UNIT_NAME_RE
    + r"\s+([A-Z]|\d+|[IVX]+)"
    + r"(?:\s*(?:to|[–—-])\s*[A-Za-z0-9]+)*"
    + r"\s*[;,]\s*("
    + _STAGE_PHRASE_RE.pattern
    + r")\s*\)",
    re.IGNORECASE,
)


def _trim_age_before_unit(text: str) -> str:
    """Reduce the age-before-unit capture to the standard age phrase.

    The window before "(UAZ A)" sweeps in leading prose ("the siliceous
    deposition began in the …"); the age itself is a well-formed stage
    phrase ("early?-mid Bathonian-early Callovian pars"), so extract the
    LAST such phrase from the window.
    """
    matches = list(_compat._STAGE_PHRASE_RE.finditer(text))
    if matches:
        return matches[-1].group(0).strip(" ;,-")
    return text.strip(" ;,")


def _trim_unit_age_text(text: str) -> str:
    """Cut justification tails the capture sweeps up ('… pars thanks to
    the presence of …' -> '… pars') and collapse PDF line breaks."""
    text = _compat.re.sub(r"\s+", " ", text)
    return _compat.re.split(r"\s+(?:thanks|due|by|based on|owing)\b", text, maxsplit=1)[0].strip()


def extract_caption_item_context(
    caption_text: str | None, label: str | int | None
) -> dict[str, str | None]:
    """Sample code + stratigraphic unit mentioned in ONE caption item.

    Splits the plate caption on its numbered items (``1 – …`` / ``12 –``
    etc., any dash kind) and inspects the item whose number matches
    ``label``. Returns ``{"sample_code": "CV 60", "section_code": "CV",
    "unit_token": "UAZ A"}`` with ``None`` for anything absent.
    """
    out: dict[str, str | None] = {
        "sample_code": None,
        "section_code": None,
        "unit_token": None,
    }
    if not caption_text or label is None:
        return out
    label_s = str(label).strip()
    matches = list(_compat._ITEM_SPLIT_RE.finditer(caption_text))
    if not matches:
        return out
    item_text = ""
    for i, m in enumerate(matches):
        if m.group(1) == label_s:
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(caption_text)
            item_text = caption_text[start:end]
            break
    if not item_text:
        return out
    sm = _compat._ITEM_SAMPLE_RE.search(item_text)
    if sm:
        out["sample_code"] = f"{sm.group(1)} {sm.group(2)}"
        out["section_code"] = sm.group(1)
    if not out["sample_code"]:
        hm = _compat._ITEM_HYPHEN_SAMPLE_RE.search(item_text)
        if hm:
            out["sample_code"] = f"{hm.group(1)}-{hm.group(2)}"
            out["section_code"] = hm.group(1)
    if not out["sample_code"]:
        sm_site = _compat._ITEM_SITE_SAMPLE_RE.search(item_text)
        if sm_site:
            out["sample_code"] = f"{sm_site.group(1)}{sm_site.group(2)}"
            out["section_code"] = "Site"
    um = _compat._ITEM_UNIT_RE.search(item_text)
    if um:
        out["unit_token"] = f"{um.group(1).upper()} {um.group(2).upper()}"
    return out


def _norm_unit_key(name: str, sub: str) -> str:
    return f"{name.upper()} {sub.upper()}"


def extract_unit_age_map_regex(
    sections: list[dict[str, _compat.Any]] | None,
    wanted_units: set[str] | None = None,
) -> dict[str, dict[str, _compat.Any]]:
    """Regex fallback for the unit→age map, from the paper prose.

    Two prose shapes are recognised (both appear in Beccaro 2006):
      * "UAZ A is assigned to early?–mid Bathonian – early Callovian pars …"
      * heading form "UAZ B (early Callovian pars – early Oxfordian)"
    Only units in ``wanted_units`` (the ones the captions actually cite)
    are returned; the age text is kept VERBATIM (no Ma fabrication —
    numeric bounds require either the LLM's reading of calibrated
    anchors or an operator).
    """
    out: dict[str, dict[str, _compat.Any]] = {}
    for sec in sections or []:
        text = sec.get("text") or ""
        if not text:
            continue
        for pat, key_group, before_unit in (
            (_compat._UNIT_AGE_ASSIGNED_RE, "assigned", False),
            (_compat._UNIT_AGE_HEADING_RE, "heading", False),
            (_compat._UNIT_AGE_BEFORE_RE, "before", True),
            (_compat._UNIT_AGE_DATED_RE, "dated", False),
            (_compat._UNIT_PAREN_AGE_RE, "paren", False),
        ):
            for m in pat.finditer(text):
                if key_group == "dated":
                    # groups: 1=pre-paren window, 2=name, 3=first sub, 4=paren age
                    unit = _compat._norm_unit_key(m.group(2), m.group(3))
                    stage_hit = _compat._trim_age_before_unit(m.group(1) or "")
                    if stage_hit and _compat._STAGE_PHRASE_RE.search(stage_hit):
                        age_raw = stage_hit
                    else:
                        age_raw = (m.group(4) or "").strip()
                elif key_group == "paren":
                    # groups: 1=name, 2=first sub, 3=validated age phrase
                    unit = _compat._norm_unit_key(m.group(1), m.group(2))
                    age_raw = m.group(3)
                elif before_unit:
                    unit = _compat._norm_unit_key(m.group(2), m.group(3))
                    age_raw = m.group(1)
                else:
                    unit = _compat._norm_unit_key(m.group(1), m.group(2))
                    age_raw = m.group(3)
                if wanted_units is not None and unit not in wanted_units:
                    continue
                if unit in out:
                    continue
                age_text = _compat._trim_unit_age_text(age_raw.strip())
                if before_unit:
                    age_text = _compat._trim_age_before_unit(age_text)
                # 2026-09-15 (audit): a window with NO stage word can't be
                # a valid age — "The section spans (UAZ 9)" used to emit
                # the prose fragment "The section spans" as age_text.
                if not age_text or not _compat._STAGE_PHRASE_RE.search(age_text):
                    continue
                out[unit] = {
                    "age_text": age_text,
                    "evidence": f"{key_group}: …{text[max(0, m.start() - 40) : m.end() + 20]}…",
                }
    return out


def build_unit_resolution_prompt(
    sections: list[dict[str, _compat.Any]] | None,
    wanted_units: set[str] | None,
    wanted_samples: set[str] | None = None,
) -> tuple[str, str]:
    """System + user prompt for the one-shot LLM unit→age resolution.

    The LLM reads the paper's own prose (geological setting / biozonation
    sections) and returns a strict-JSON map. Keeping it ONE call per
    paper (not per panel) bounds the cost regardless of plate count.

    2026-09-14 (P1): the same call may also resolve the sample→unit
    chain ("Sample CHA4 … attributed to UAZ 5-7") — captions cite the
    sample code, the prose assigns the unit to it, so the response
    gains a ``sample_codes`` map alongside ``units``.
    """
    sample_schema = (
        ', "sample_codes": {"<CODE>": {"unit": "<UNIT NAME>", "section": '
        '"<section code or empty>"}}'
    )
    sample_rule = (
        " sample_codes maps each plate-caption sample code to the "
        "biostratigraphic unit the paper's prose assigns to that sample "
        "(caption codes may be abbreviated — match CH4 to prose CHA4)."
    )
    system_prompt = (
        "You are a stratigraphy assistant. Given paper prose describing "
        "biostratigraphic units and their ages, return STRICT JSON only: "
        '{"units": {"<UNIT NAME>": {"age_text": "...", '
        '"chronostratigraphy": "...", "ma_top": number|null, "ma_base": '
        'number|null}}, "section_codes": {"<CODE>": "full locality '
        'description"' + sample_schema + "}. age_text must be quoted "
        "VERBATIM from the paper (no translation, no invented Ma "
        "numbers — use null when the paper gives none). "
        "chronostratigraphy is the standard epoch/period (e.g. 'Middle "
        "Jurassic'). section_codes maps the paper's short section codes "
        "to their full locality names."
        + sample_rule
        + " Units may also be dated inside a 'dated ... as' clause with a "
        "range — e.g. 'dated this as middle Oxfordian–Tithonian (UAZ 9 to "
        "11–12; Late Jurassic)' — resolve unit UAZ 9's age_text to the "
        "paper's verbatim age wording there."
    )
    wanted_line = (
        "Units cited by the plate captions: "
        + (", ".join(sorted(wanted_units)) if wanted_units else "(detect all)")
        + ".\n"
    )
    if wanted_samples:
        wanted_line += (
            "Sample codes cited by the plate captions (resolve these in "
            "sample_codes): " + ", ".join(sorted(wanted_samples)) + ".\n"
        )
    wanted_line += "\n"

    # 2026-09-14: stratigraphy-bearing sections first (the LLM read was
    # losing every unit past the char cap when front-matter sections
    # consumed the budget), and raise the cap — modern cloud models
    # handle this size without trouble.
    def _prio(sec: dict[str, _compat.Any]) -> int:
        hay = f"{sec.get('title') or ''} {sec.get('section_type') or ''}".lower()
        if "geological" in hay or "biozone" in hay or "uaz" in hay or "strat" in hay:
            return 0
        if sec.get("section_type") in ("references", "systematic_paleontology"):
            return 2
        return 1

    ordered = sorted((s for s in (sections or []) if s.get("text")), key=_prio)
    prose = "\n\n".join(
        f"[{s.get('title') or s.get('section_type') or 'section'}]\n" + (s.get("text") or "")[:6000]
        for s in ordered
    )[:24000]
    user_prompt = wanted_line + prose
    return system_prompt, user_prompt


def parse_unit_resolution_response(
    out: dict[str, _compat.Any] | None, wanted_units: set[str] | None
) -> dict[str, dict[str, _compat.Any]]:
    """Tolerantly parse the LLM's unit-resolution JSON.

    Accepts the parsed dict and keeps only well-formed unit entries;
    units not in ``wanted_units`` are dropped so a chatty model cannot
    invent units the captions never cite.
    """
    units = (out or {}).get("units")
    if not isinstance(units, dict):
        return {}
    parsed: dict[str, dict[str, _compat.Any]] = {}
    for name, val in units.items():
        if not isinstance(val, dict):
            continue
        unit = str(name).strip().upper()
        if wanted_units is not None and unit not in wanted_units:
            continue
        entry: dict[str, _compat.Any] = {
            "age_text": (str(val.get("age_text")).strip() or None) if val.get("age_text") else None,
            "chronostratigraphy": (str(val.get("chronostratigraphy")).strip() or None)
            if val.get("chronostratigraphy")
            else None,
        }
        for k in ("ma_top", "ma_base"):
            v = val.get(k)
            if isinstance(v, (int, float)):
                entry[k] = float(v)
        # 2026-10-25 (round-6 P2): the two other Ma paths enforce
        # ma_top <= ma_base (semantic_engine nulls inverted ranges,
        # llm_backends swaps them); this parser accepted any pair, so
        # an inverted/hallucinated unit response flowed into caption-
        # unit links and from there into reconstruction ages. Null the
        # inverted pair (don't swap — we don't know which side the
        # model meant).
        if (
            isinstance(entry.get("ma_top"), float)
            and isinstance(entry.get("ma_base"), float)
            and entry["ma_top"] > entry["ma_base"]
        ):
            entry.pop("ma_top")
            entry.pop("ma_base")
        if entry["age_text"] or entry["chronostratigraphy"]:
            parsed[unit] = entry
    return parsed
