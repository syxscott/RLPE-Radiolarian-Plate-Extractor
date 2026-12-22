"""Age Classification helpers for ``rlpe.stratigraphy``."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import _compat

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AgeClassification:
    """Result of classifying a free-form age string."""

    raw: str
    period: str | None = None  # e.g. "Permian"
    epoch: str | None = None  # e.g. None (or "Late Permian" if applicable)
    age: str | None = None  # e.g. "Changhsingian"  (most specific)
    rank: str | None = None  # "period" | "epoch" | "age"
    confidence: float = 0.0  # 0..1
    # Numeric Ma bounds taken from the matched ICS row, when available.
    # These were previously dropped on the floor by _build_classification
    # so the exported GeologyLinkRecord.ma_top / ma_base / ma_mid were
    # always None — the converter faithfully read them, but the
    # producer never wrote them.
    ma_top: float | None = None
    ma_base: float | None = None
    ma_mid: float | None = None

    def to_dict(self) -> dict[str, _compat.Any]:
        return _compat.asdict(self)


# Phase 60 Plan 3 (Bug 3.10): the previous pattern required
# whitespace between the modifier and the period / epoch name. Real
# captions use ``Late-Permian`` (hyphen), ``Late.Permian`` (period),
# ``Late—Permian`` (em-dash), ``Late–Permian`` (en-dash), and
# ``Late_Permian`` (underscore in italicised names). The fix
# normalises ``-`` / ``.`` / ``_`` / ``—`` / ``–`` to a single
# whitespace before applying the modifier pattern.
#
# We rewrite the input rather than the regex because the regex would
# need a complex alternation of separator characters and the
# normalisation is cheaper + reusable by other consumers of the age
# classifier.
_MODIFIER_SEP_RE = re.compile(r"[-._—–]")


def _normalise_modifier_sep(text: str) -> str:
    """Replace ``-`` / ``.`` / ``_`` / ``—`` / ``–`` with whitespace.

    Only operates on the FIRST separator occurrence (after the leading
    whitespace + modifier word), so we don't accidentally rewrite a
    hyphen inside a multi-word name like ``Late Permian-aged``.
    """
    s = text.strip()
    if not s:
        return s
    # Find the modifier word and only rewrite the separator immediately
    # after it. We split into at most 3 parts: modifier / sep / body.
    m = _compat.re.match(
        r"^(\s*)(Early|Middle|Late|Lower|Upper|E\.|M\.|L\.|上|中|下)\s*([-._—–])\s*(.+)$",
        s,
        _compat.re.IGNORECASE,
    )
    if m:
        leading, modifier, _, body = m.groups()
        return f"{leading}{modifier} {body}"
    return s


_MODIFIER_PATTERN = re.compile(
    r"^\s*(Early|Middle|Late|Lower|Upper|E\.|M\.|L\.|上|中|下)\s+",
    re.IGNORECASE,
)

# audit 2026-07-31: common-language age names that do not equal any
# ICS row name but map onto a known epoch / series. "Late Permian" is
# Lopingian, "上二叠统" is the Chinese lithostratigraphic name for
# Lopingian, etc. Keys are lower-cased.
_ICS_ALIASES: dict[str, str] = {
    # Permian: Late/Middle/Early → series names
    "late permian": "Lopingian",
    "middle permian": "Guadalupian",
    "early permian": "Cisuralian",
    # 2026-09-17: Upper/Lower Permian (ICS series are Cisuralian etc., so
    # the generic "Upper {period}" epoch lookup has no row for Permian)
    "upper permian": "Lopingian",
    "lower permian": "Cisuralian",
    # Carboniferous
    "late carboniferous": "Pennsylvanian",
    "early carboniferous": "Mississippian",
    "upper carboniferous": "Pennsylvanian",
    "lower carboniferous": "Mississippian",
    # Cretaceous: Late/Early are the common English usage for the
    # Lower/Upper series
    "late cretaceous": "Upper Cretaceous",
    "early cretaceous": "Lower Cretaceous",
    # Chinese lithostratigraphic series names (统)
    "上二叠统": "Lopingian",
    "中二叠统": "Guadalupian",
    "下二叠统": "Cisuralian",
    "上石炭统": "Pennsylvanian",
    "下石炭统": "Mississippian",
    "上白垩统": "Upper Cretaceous",
    "下白垩统": "Lower Cretaceous",
    "上侏罗统": "Late Jurassic",
    "中侏罗统": "Middle Jurassic",
    "下侏罗统": "Early Jurassic",
    "上三叠统": "Late Triassic",
    "中三叠统": "Middle Triassic",
    "下三叠统": "Early Triassic",
}

# Range form: "Late Jurassic to Early Cretaceous", "Middle to Late
# Jurassic", "late Valanginian to early Hauterivian" — the most common
# way radiolarian papers express a stratigraphic span.
_AGE_RANGE_RE = re.compile(r"^(.+?)\s+(?:to|and|until)\s+(.+)$", re.IGNORECASE)


def _classify_age_range(raw: str) -> _compat.AgeClassification | None:
    """Classify "X to Y" spans as the union interval of both ends."""
    m = _compat._AGE_RANGE_RE.match(raw)
    if not m:
        return None
    left_raw = m.group(1).strip()
    right_raw = m.group(2).strip()
    left = _compat.classify_age_string(left_raw)
    right = _compat.classify_age_string(right_raw)
    # "Middle to Late Jurassic" — the left end is a BARE modifier
    # ("Middle"), not a full name; fold it onto the right end's
    # period so it resolves to "Middle Jurassic".
    if (
        left.confidence <= 0
        and right.confidence > 0
        and left_raw.lower() in {"early", "middle", "late", "lower", "upper"}
    ):
        anchor = right.period or right.epoch or right.age
        if anchor:
            folded = _compat.classify_age_string(f"{left_raw} {anchor}")
            if folded.confidence > 0:
                left = folded
    if left.confidence <= 0 or right.confidence <= 0:
        return None
    tops = [v for v in (left.ma_top, right.ma_top) if v is not None]
    bases = [v for v in (left.ma_base, right.ma_base) if v is not None]
    if not tops or not bases:
        # no numeric bounds → keep the raw string with the endpoints'
        # names but no Ma (better than a misleading empty confidence=0)
        return _compat.AgeClassification(
            raw=raw,
            period=left.period or right.period,
            rank="range",
            confidence=min(left.confidence, right.confidence),
        )
    period = left.period if left.period == right.period else None
    return _compat.AgeClassification(
        raw=raw,
        period=period,
        rank="range",
        confidence=min(left.confidence, right.confidence),
        ma_top=min(tops),
        ma_base=max(bases),
        ma_mid=(min(tops) + max(bases)) / 2.0,
    )


def classify_age_string(text: str) -> _compat.AgeClassification:
    """Map a free-form age string to ``(period, epoch, age)``.

    Examples
    --------
    >>> classify_age_string("Changhsingian").age
    'Changhsingian'
    >>> classify_age_string("Late Permian").epoch
    'Lopingian'
    >>> classify_age_string("上二叠统").period
    'Permian'
    >>> classify_age_string("Late Jurassic to Early Cretaceous").ma_base > 150
    True
    """
    if not text or not text.strip():
        return _compat.AgeClassification(raw="", confidence=0.0)
    raw = text.strip()
    # Phase 60 Plan 3 (Bug 3.10): normalise ``-`` / ``.`` / ``_`` /
    # em-dash / en-dash separators between the modifier and the name
    # to whitespace, so ``Late-Permian`` is classified the same as
    # ``Late Permian``. Without this the modifier would be eaten but
    # the body would be ``-Permian`` which fails the ICS_INDEX lookup.
    raw = _compat._normalise_modifier_sep(raw)
    # 1) Full-string hit first: epoch entries are named "Late Triassic"
    #    etc., so the modifier must NOT be stripped before this lookup.
    hit = (
        _compat.ICS_INDEX.get(raw)
        or _compat.ICS_INDEX.get(raw.lower())
        or _compat.ICS_INDEX.get(raw.capitalize())
    )
    if hit:
        return _compat._build_classification(raw, hit, raw)
    # 2) Common-language aliases ("Late Permian" → Lopingian, Chinese
    #    统 names, …).
    alias = _compat._ICS_ALIASES.get(raw) or _compat._ICS_ALIASES.get(raw.lower())
    if alias:
        target = _compat.ICS_INDEX.get(alias) or _compat.ICS_INDEX.get(alias.lower())
        if target:
            return _compat._build_classification(raw, target, alias)
    # 3) Range form "X to Y" — must run BEFORE modifier stripping so
    #    "Late Jurassic to Early Cretaceous" isn't eaten by the
    #    leading-modifier rule.
    range_cls = _compat._classify_age_range(raw)
    if range_cls is not None:
        return range_cls
    # 3.5) "Modifier + period" — resolve to the EPOCH, not the whole
    # period. 2026-09-17 (geology review): "Upper Jurassic" fell through
    # to the bare period row (145–201.4 Ma, rank="period") because only
    # "late permian"/"late cretaceous" had aliases. "Upper/Lower +
    # period" is the dominant phrasing in radiolarian papers, and the
    # over-wide range blinded ages_consistent ("Upper Triassic" vs
    # "Middle Triassic" compared equal).
    m_mp = _compat.re.match(
        r"^\s*(upper|lower|late|early|middle)\s+([a-z]+)\s*$", raw, _compat.re.IGNORECASE
    )
    if m_mp:
        mod, period = m_mp.group(1).lower(), m_mp.group(2).capitalize()
        epoch_names = {
            "upper": (f"Upper {period}", f"Late {period}"),
            "late": (f"Late {period}", f"Upper {period}"),
            "lower": (f"Lower {period}", f"Early {period}"),
            "early": (f"Early {period}", f"Lower {period}"),
            "middle": (f"Middle {period}",),
        }.get(mod, ())
        for cand in epoch_names:
            hit = _compat.ICS_INDEX.get(cand) or _compat.ICS_INDEX.get(cand.lower())
            if hit:
                return _compat._build_classification(raw, hit, cand)
    # 4) Strip the leading modifier and look up the bare name.
    body = _compat._MODIFIER_PATTERN.sub("", raw).strip()
    hit = (
        _compat.ICS_INDEX.get(body)
        or _compat.ICS_INDEX.get(body.lower())
        or _compat.ICS_INDEX.get(body.capitalize())
    )
    if hit:
        return _compat._build_classification(raw, hit, body)
    # Try PBDB fallback for unusual names
    pbdb = _compat._pbdb_lookup(body or raw)
    if pbdb:
        return _compat._build_classification(raw, pbdb, body or raw, confidence=0.85)
    return _compat.AgeClassification(raw=raw, confidence=0.0)


def _build_classification(
    raw: str,
    hit: dict[str, _compat.Any],
    body: str,
    confidence: float = 0.95,
) -> _compat.AgeClassification:
    rank = hit["rank"]
    period = epoch = age = None
    # Phase 3B 2026-08-19: ICS 2023 formally designates the
    # Permian / Silurian subdivisions as "series" (not "epoch") and
    # the Carboniferous sub-periods as "subsystem" (not "epoch").
    # All three ranks are middle-rank chronostratigraphic divisions
    # sitting between "period" and "age" — treat them all as epoch
    # for downstream classification so the public API surface
    # (cls.epoch / cls.period) is unchanged for existing callers and
    # tests.
    _MIDDLE_RANKS = {"epoch", "series", "subsystem"}
    if rank in {"eon", "era"}:
        # audit 2026-07-31: era/eon names ("Mesozoic", "Phanerozoic")
        # used to fall through every branch and return a
        # confidence=0.95 classification with period/epoch/age all
        # None — a "high-confidence empty result" that polluted
        # GeologyLinkRecords and find_ages_in_text. The era/eon name
        # itself is the answer: map it onto the period slot so
        # downstream code sees a non-empty, meaningful result.
        period = hit["name"]
    elif rank == "period":
        period = hit["name"]
    elif rank in _MIDDLE_RANKS:
        epoch = hit["name"]
        period = hit["parent"]
    elif rank == "age":
        age = hit["name"]
        # Walk up to find period
        parent = hit["parent"]
        if parent in {r["name"] for r in _compat._ICS_ROWS if r["rank"] == "period"}:
            period = parent
        else:
            # find period by walking grandparents — accept any
            # middle-rank parent (epoch / series / subsystem) so the
            # rank-type expansion above doesn't break Tournaisian
            # (parent = Mississippian, rank = subsystem) etc.
            for r in _compat._ICS_ROWS:
                if r["name"] == parent and r["rank"] in _MIDDLE_RANKS:
                    period = r["parent"]
                    epoch = parent
                    break
    return _compat.AgeClassification(
        raw=raw,
        period=period,
        epoch=epoch,
        age=age,
        rank=rank,
        confidence=confidence,
        # Carry Ma values from the matched ICS row. ma_mid is the
        # midpoint of the age range; useful for stratigraphic column
        # plots and the Web UI geology panel.
        ma_top=_compat._opt_float(hit.get("ma_top")),
        ma_base=_compat._opt_float(hit.get("ma_base")),
        ma_mid=_compat._midpoint(
            _compat._opt_float(hit.get("ma_top")), _compat._opt_float(hit.get("ma_base"))
        ),
    )


def _opt_float(v: _compat.Any) -> float | None:
    """Best-effort cast to float, returning None for missing / bad values."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _midpoint(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return (a + b) / 2.0
