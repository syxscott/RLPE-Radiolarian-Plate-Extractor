"""Biozones helpers for ``rlpe.stratigraphy``."""

from __future__ import annotations

import re
from typing import NamedTuple

from ..biozone_patterns import NUMBERED_ZONE_CORE, SAME_LINE_JOIN
from . import _compat

# ---------------------------------------------------------------------------
# High-level convenience: classify_all_in_text
# ---------------------------------------------------------------------------


# Phase 60 Plan 3 (Bug 3.11): curated biozone → Ma lookup table.
#
# Real radiolarian biostratigraphy uses named biozones that do not
# correspond 1:1 with ICS chronostratigraphic ages. The most common
# standard is the Baumgartner 1984 Unitary Association Zones
# (UAZ 1-21) covering Bathonian (mid-Jurassic) through Hauterivian
# (mid-Cretaceous); older papers use the Hollis 1997 / O'Dogherty
# 1994 zonation for Cretaceous–Paleogene material. Each entry maps a
# canonical zone name (case-insensitive lookup via the helper) to a
# ``(ma_top, ma_base)`` tuple where ``ma_top`` is the young (top)
# boundary and ``ma_base`` is the old (base) boundary.
#
# Reference values are taken from:
#   - Baumgartner et al. (1984), "A Middle Jurassic to Early
#     Cretaceous radiolarian zonation based on Unitary Associations
#     and Rhabdocyclus costatus", Micropaleontology 30(2)
#   - Hollis (1997), "Radiolarian faunal change through the
#     Cretaceous–Tertiary transition at Flaxbourne River and
#     Woodside Creek, New Zealand", IGNS Science Report 97/17
#   - O'Dogherty (1994), "Biochronology and paleontology of
#     mid-Cretaceous radiolarians from Northern Apennines (Italy)
#     and Betic Cordillera (Spain)", Mémoires de Géologie (Lausanne) 21
#
# The table is INTENTIONALLY CURATED (not auto-generated from PBDB)
# because (a) the standard radiolarian zones pre-date PBDB's
# chronostratigraphic chart and (b) the Ma bounds are a paper-table
# scientific fact that must not be silently re-derived from a noisy
# occurrence aggregation. Unknown zones return ``None`` from the
# lookup helper — the operator sees the unmatched zone name + a
# ``biozone_unknown`` warning instead of invented bounds.
#
# Audit 2026-09-03 (BLOCKER-#7): each entry now carries a
# ``confidence`` value (0.0-1.0) so downstream consumers
# (AgeClassification, PBDB exporter, find_ages_in_text) can
# distinguish between well-anchored UAZ 1-12 (Baumgartner et al.
# 1995 table, confidence=0.95) and the evenly-interpolated UAZ
# 13-21 (confidence=0.5, marked "(approx.)" in the comments). The
# 0.5 confidence lets the PBDB exporter use a section-based
# fallback (which carries the actual measured age) instead of the
# zone midpoint when the operator submits the occurrence.
class BiozoneMa(NamedTuple):
    """Ma bounds + calibration confidence for a biozone entry.

    ``confidence`` reflects how well the (top, base) Ma values are
    anchored in the published chronostratigraphic literature:

      * 0.95: zones whose boundaries are tabulated against a stage
        (e.g. Baumgartner et al. 1995 UAZ 1-12 against ICS stages).
      * 0.85: zones whose stage assignment is widely accepted but
        boundary Ma is calibrated against a different reference
        (e.g. Pessagno Zones A/B/C from O'Dogherty 1994).
      * 0.50: zones whose Ma is interpolated rather than calibrated
        (e.g. UAZ 13-21 — "(approx.)" in the source comments).
    """

    top_ma: float
    base_ma: float
    confidence: float = 0.85


_BIOZONE_TO_MA: dict[str, BiozoneMa] = {
    # Baumgartner et al. 1995 Unitary Association Zones (UAZones95,
    # UAZ 1-21), Middle Jurassic to Lower Cretaceous radiolarian
    # biochronology of Tethys (Mém. Géol. Lausanne 23).
    #
    # audit 2026-07-31: the previous table placed UAZ 7-11 in the
    # Albian–Maastrichtian (66-113 Ma). The published scheme covers
    # Aalenian → Hauterivian/Barremian (~175-123 Ma) and NEVER enters
    # the Late Cretaceous; the old values are younger by 40-80 Myr.
    #
    # Calibration anchors (stage assignments from published usage of
    # the zonation, e.g. Slovak Geol. Mag. 1998 calibration table of
    # Baumgartner et al. 1995; Austrian Geol. Survey charts; Kaizara
    # Fm. study, Japan):
    #   UAZ 1-2  Aalenian;  UAZ 3-4  Bajocian;  UAZ 5-6  Bathonian;
    #   UAZ 7    late Bathonian–early Callovian;
    #   UAZ 8    middle Callovian–early Oxfordian;
    #   UAZ 9    middle–late Oxfordian;
    #   UAZ 10   late Oxfordian–early Kimmeridgian;
    #   UAZ 11   late Kimmeridgian–early Tithonian;
    #   UAZ 12   early Tithonian.
    # UAZ 13-21 (Tithonian → Barremian) are spaced evenly over the
    # remaining interval (145-123 Ma) — APPROXIMATE; consult the
    # original UAZones95 chart for zone-level boundaries.
    # Ma bounds follow the ICS 2023 stage boundaries used in
    # ``_ICS_ROWS`` above.
    "UAZ 1": BiozoneMa(172.0, 174.7, confidence=0.95),  # early–middle Aalenian
    "UAZ 2": BiozoneMa(170.9, 172.0, confidence=0.95),  # late Aalenian
    "UAZ 3": BiozoneMa(169.3, 170.9, confidence=0.95),  # early–middle Bajocian
    "UAZ 4": BiozoneMa(167.7, 169.3, confidence=0.95),  # late Bajocian
    "UAZ 5": BiozoneMa(166.2, 167.7, confidence=0.95),  # latest Bajocian–early Bathonian
    "UAZ 6": BiozoneMa(165.0, 166.2, confidence=0.95),  # middle Bathonian
    "UAZ 7": BiozoneMa(163.0, 165.3, confidence=0.95),  # late Bathonian–early Callovian
    "UAZ 8": BiozoneMa(158.0, 163.0, confidence=0.95),  # middle Callovian–early Oxfordian
    "UAZ 9": BiozoneMa(156.0, 158.5, confidence=0.95),  # middle–late Oxfordian
    "UAZ 10": BiozoneMa(152.0, 156.0, confidence=0.95),  # late Oxfordian–early Kimmeridgian
    "UAZ 11": BiozoneMa(147.5, 152.0, confidence=0.95),  # late Kimmeridgian–early Tithonian
    # 2026-10-25: anchored to the refreshed Tithonian 143.1-149.2
    "UAZ 12": BiozoneMa(143.1, 145.6, confidence=0.95),  # early Tithonian
    # UAZ 13-21 (Tithonian → Barremian) are calibrated to UAZones95
    # but the Ma bounds are evenly interpolated over the 145-123 Ma
    # interval — confidence=0.5 flags them as "use the section-based
    # age in PBDB submissions, NOT the zone midpoint" (BLOCKER-#7).
    "UAZ 13": BiozoneMa(140.7, 143.1, confidence=0.5),  # late Tithonian (approx.)
    "UAZ 14": BiozoneMa(
        140.2, 142.6, confidence=0.5
    ),  # latest Tithonian–early Berriasian (approx.)
    "UAZ 15": BiozoneMa(137.8, 140.2, confidence=0.5),  # Berriasian (approx.)
    "UAZ 16": BiozoneMa(
        135.4, 137.8, confidence=0.5
    ),  # late Berriasian–early Valanginian (approx.)
    "UAZ 17": BiozoneMa(133.0, 135.4, confidence=0.5),  # Valanginian (approx.)
    "UAZ 18": BiozoneMa(
        130.6, 133.0, confidence=0.5
    ),  # late Valanginian–early Hauterivian (approx.)
    "UAZ 19": BiozoneMa(128.2, 130.6, confidence=0.5),  # Hauterivian (approx.)
    "UAZ 20": BiozoneMa(125.8, 128.2, confidence=0.5),  # late Hauterivian (approx.)
    "UAZ 21": BiozoneMa(123.4, 125.8, confidence=0.5),  # Hauterivian–Barremian boundary (approx.)
    # Hollis 1997 NZ Late Cretaceous radiolarian zones
    # Buryella clinata Zone: Thanetian (late Paleocene), ~56-59 Ma
    # (corrected: was incorrectly set to Wuchiapingian ~254-259 Ma)
    "Buryella clinata Zone": BiozoneMa(56.0, 59.0, confidence=0.85),  # Thanetian
    "Cryptocephalus nigricae Zone": BiozoneMa(83.6, 86.3, confidence=0.85),  # Coniacian–Santonian
    # O'Dogherty 1994 Betic Cordillera zones (mid-Cretaceous subset)
    # P1-7 fix: corrected to ICS 2023 stage boundaries.
    # Valanginian: 139.8-132.6 Ma; Hauterivian: 132.6-125.77 Ma
    # Barremian: 125.77-121.4 Ma; Aptian: 121.4-113.2 Ma; Albian: 113.2-100.5 Ma
    # (2026-10-25 ICS refresh: Aptian top 113.2)
    "Pessagno Zone A": BiozoneMa(125.77, 132.6, confidence=0.85),  # Hauterivian
    "Pessagno Zone B": BiozoneMa(
        121.4, 125.77, confidence=0.85
    ),  # Barremian (lower Aptian boundary at 125.77)
    "Pessagno Zone C": BiozoneMa(113.2, 121.4, confidence=0.85),  # Aptian
    # Legacy radiolarian zonation (Riedel & Sanfilippo 1978)
    # — commonly cited in older bandini / pouille papers.
    # Buryella tetradica Zone: Coniacian-Santonian (Late Cretaceous), ~83-89 Ma
    # (corrected: was incorrectly set to Olenekian-Anisian ~247-251 Ma)
    "Buryella tetradica Zone": BiozoneMa(83.6, 89.0, confidence=0.85),  # Coniacian–Santonian
    "Triassocampe deweveri Zone": BiozoneMa(208.5, 227.0, confidence=0.85),  # Carnian–Norian
    # Bare-name aliases (no trailing "Zone") so callers that already
    # stripped the suffix don't pay an extra re-lookup cost. Both
    # forms resolve to the same (ma_top, ma_base) tuple.
    "Buryella clinata": BiozoneMa(56.0, 59.0, confidence=0.85),  # Thanetian (corrected)
    "Cryptocephalus nigricae": BiozoneMa(83.6, 86.3, confidence=0.85),
    "Buryella tetradica": BiozoneMa(83.6, 89.0, confidence=0.85),  # Coniacian–Santonian (corrected)
    "Triassocampe deweveri": BiozoneMa(208.5, 227.0, confidence=0.85),
    # ------------------------------------------------------------------
    # RP zones (Radiolarian Paleogene, Sanfilippo & Nigrini 1998,
    # Marine Micropaleontology 33: 109-156) — 2026-10-23 REBUILD.
    #
    # Audit 2026-10-23 (scientific review A1): the previous RP1-RP21
    # table had the numbering DIRECTION inverted (RP1 = Early
    # Oligocene, RP21 = Holocene) and spanned 0-34 Ma. The published
    # code-number scheme runs OLD TO YOUNG and the RP series covers
    # the PALEOGENE only: RP1 = base of the Cenozoic (Danian, 66 Ma)
    # through RP22 = latest Oligocene (~23 Ma). Corroborated by ODP
    # Leg 199 usage (RP17-RP19 = "middle-upper Eocene"; RP20 =
    # Theocyrtis tuberosa Interval Zone = Oligocene) and the Leg 199
    # datum table (RP2/RP3 boundary ~63.9 Ma; RP8 base ~52.9 Ma).
    #
    # The published zone-level GPTS conversion tables are NOT embedded
    # (they live in the paywalled primary source), so each entry below
    # carries the STAGE BRACKET of its stage assignment — the age span
    # of the stage(s) the zone belongs to — not a zone boundary, at
    # confidence=0.35, deliberately below the 0.7 threshold so
    # downstream consumers (PBDB exporter) prefer a section-measured
    # age over these bounds. Do NOT cite these numbers as zone ages;
    # consult the Sanfilippo & Nigrini 1998 conversion tables for
    # zone-level calibration. Coarse-but-honest beats fabricated
    # precision (same principle as the Indo-Australian Euler-pole
    # removal in paleo_reconstruction).
    #
    # Stage brackets reuse the ICS 2023 values in ``_ICS_ROWS`` above.
    # "RPn Biozone" alias rows are intentionally absent:
    # ``lookup_biozone_ma`` strips a trailing "Zone"/"Biozone"/
    # "Subzone" before lookup, so both written forms resolve here.
    "RP1": BiozoneMa(56.0, 66.0, confidence=0.35),  # RP1-RP5: Paleocene
    "RP2": BiozoneMa(56.0, 66.0, confidence=0.35),
    "RP3": BiozoneMa(56.0, 66.0, confidence=0.35),  # RP2/RP3 base ~63.9 Ma (Leg 199 datum)
    "RP4": BiozoneMa(56.0, 66.0, confidence=0.35),
    "RP5": BiozoneMa(56.0, 66.0, confidence=0.35),
    "RP6": BiozoneMa(
        47.8, 56.0, confidence=0.35
    ),  # RP6-RP8: early Eocene (Ypresian); RP6 base ~55.6 (PETM)
    "RP7": BiozoneMa(47.8, 56.0, confidence=0.35),
    "RP8": BiozoneMa(47.8, 56.0, confidence=0.35),  # RP8 base ~52.9 Ma (S&N 1998 calibration)
    "RP9": BiozoneMa(33.9, 47.8, confidence=0.35),  # RP9-RP19: middle-late Eocene
    "RP10": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP11": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP12": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP13": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP14": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP15": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP16": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP17": BiozoneMa(33.9, 47.8, confidence=0.35),  # Leg 199: RP17-RP19 middle-upper Eocene
    "RP18": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP19": BiozoneMa(33.9, 47.8, confidence=0.35),
    "RP20": BiozoneMa(
        23.04, 33.9, confidence=0.35
    ),  # RP20-RP22: Oligocene (RP20 = T. tuberosa Zone)
    "RP21": BiozoneMa(23.04, 33.9, confidence=0.35),
    "RP22": BiozoneMa(23.04, 33.9, confidence=0.35),
    # ------------------------------------------------------------------
    # RN zones (Radiolarian Neogene, Sanfilippo & Nigrini 1998,
    # Marine Micropaleontology 33: 109-156) — 2026-10-23 REBUILD.
    #
    # Audit 2026-10-23 (scientific review A1): the previous RN1-RN17
    # table ran YOUNG-TO-OLD (RN1 = Holocene) and extended into the
    # Cretaceous (RN17 = Aptian, 118-127 Ma) — the low-latitude
    # radiolarian code-number scheme does NOT cover the Cretaceous.
    # The RN series covers the NEOGENE only and runs old to young:
    # RN1 = base Neogene (~23 Ma) through RN17 = Pleistocene-Holocene.
    # Same stage-bracket + confidence=0.35 contract as the RP block
    # above (see that comment for the rationale and sources).
    "RN1": BiozoneMa(
        15.98, 23.04, confidence=0.35
    ),  # RN1-RN4: early Miocene (Aquitanian-Burdigalian)
    "RN2": BiozoneMa(15.98, 23.04, confidence=0.35),
    "RN3": BiozoneMa(15.98, 23.04, confidence=0.35),
    "RN4": BiozoneMa(15.98, 23.04, confidence=0.35),
    "RN5": BiozoneMa(
        11.63, 15.98, confidence=0.35
    ),  # RN5-RN7: middle Miocene (Langhian-Serravallian)
    "RN6": BiozoneMa(11.63, 15.98, confidence=0.35),
    "RN7": BiozoneMa(11.63, 15.98, confidence=0.35),
    "RN8": BiozoneMa(5.333, 11.63, confidence=0.35),  # RN8-RN10: late Miocene (Tortonian-Messinian)
    "RN9": BiozoneMa(5.333, 11.63, confidence=0.35),
    "RN10": BiozoneMa(5.333, 11.63, confidence=0.35),
    "RN11": BiozoneMa(2.58, 5.333, confidence=0.35),  # RN11-RN13: Pliocene (Zanclean-Piacenzian)
    "RN12": BiozoneMa(2.58, 5.333, confidence=0.35),
    "RN13": BiozoneMa(2.58, 5.333, confidence=0.35),
    "RN14": BiozoneMa(
        0.0, 2.58, confidence=0.35
    ),  # RN14-RN17: Pleistocene-Holocene (Gelasian-Recent)
    "RN15": BiozoneMa(0.0, 2.58, confidence=0.35),
    "RN16": BiozoneMa(0.0, 2.58, confidence=0.35),
    "RN17": BiozoneMa(0.0, 2.58, confidence=0.35),
}


# Phase 3E audit 2026-08-19 (Bug M-8): shared regex that matches all
# of the Cenozoic numbered-zone notations used in this file (UAZ,
# RP, RN). UAZ was the only numbered pattern recognised before; RP
# and RN (Sanfilippo & Nigrini 1998 + Riedel & Sanfilippo 1978) were
# dropped on the floor of find_ages_in_text / mining helpers, even
# though the lookup table now contains them.
#
# Forms accepted:
#   "RP6 Biozone", "RP 6", "RP6", "RP6-RP7" / "RP6-RP7 Biozone"
#   "RN4",        "RN 4",        "RN4-RN5"  / "RN4-RN5 Biozone"
#   "UAZ 5",      "UAZ5",        "UAZ 4-7"  (audit 2026-07-31)
#
# The pattern is case-insensitive and tolerant of optional whitespace
# between prefix and digits, with an optional range expression
# ``-N`` / ``- N`` and an optional trailing ``Biozone`` / ``Zone`` /
# ``Subzone`` word. The "5" in "RN5-5" is tolerated (regex doesn't
# range-check the right-hand number) — the lookup helper returns
# ``None`` for genuinely unknown right-hand members, which is the
# correct conservative behaviour.
#
# Audit 2026-10-24 (live validation): whitespace joins are same-line
# only — the geology layer fabricated a phantom "Zone 40" when ``\s+``
# spanned a layout-element newline ("...Zone" | "40 ..."); the same
# class applies here ("RP" ending one element, "6" starting the next).
# The join constants and the numbered-zone core live in
# biozone_patterns (shared with geology_extraction._BIOZONE_RE) so the
# convention cannot diverge between the two files again.
_BIOZONE_RE = re.compile(
    rf"\b{NUMBERED_ZONE_CORE}{SAME_LINE_JOIN}"
    rf"(?:Biozone|Zone|Subzone|Sub-biozone)?\b",
    re.IGNORECASE,
)


def lookup_biozone_ma(name: str | None) -> _compat.BiozoneMa | None:
    """Look up the (ma_top, ma_base, confidence) for a named biozone.

    Returns a :class:`BiozoneMa` (top_ma, base_ma, confidence) if the
    name resolves, or ``None`` if it is missing, empty, or not in
    the curated table. The helper is case-insensitive and tolerates
    a trailing ``Zone`` / ``Subzone`` so ``"Buryella clinata"`` and
    ``"Buryella clinata Zone"`` resolve to the same bounds.

    The ``confidence`` value (audit 2026-09-03 BLOCKER-#7) lets
    downstream consumers distinguish well-anchored zones (0.95 for
    UAZ 1-12 against ICS 2023 stages) from interpolated zones (0.5
    for UAZ 13-21, marked "(approx.)" in the source comments). The
    PBDB exporter uses a confidence < 0.7 as the signal to fall
    back to the section-measured age rather than the zone midpoint.

    Unknown zones are intentionally returned as ``None`` rather than
    inventing bounds — the caller is expected to surface the
    unmatched zone name as a ``biozone_unknown`` warning so the
    operator can update the table without contaminating the dataset
    with fabricated ages.
    """
    if not name:
        return None
    raw = str(name).strip()
    if not raw:
        return None
    # audit 2026-07-31: range form "UAZ 4-7" — the union interval
    # (youngest top, oldest base). Papers routinely cite UAZ ranges;
    # they used to resolve to None.
    # Phase 3E audit 2026-08-19 (Bug M-8): extended to also handle
    # RP and RN range expressions like "RP6-RP7" / "RN4-RN5" /
    # "RP 4 - RP 5" / "RP6-Biozone" etc. The single-prefix regex
    # below matches any of the three notations with or without the
    # space between prefix and digits.
    m = _compat.re.match(
        r"^(UAZ|RP|RN)\s*(\d+)\s*[-–—]\s*(?:(?:UAZ|RP|RN)\s*)?(\d+)\s*$",
        raw,
        _compat.re.IGNORECASE,
    )
    if m:
        prefix = m.group(1).upper()
        lo, hi = int(m.group(2)), int(m.group(3))
        if lo > hi:
            lo, hi = hi, lo
        tops, bases, confs = [], [], []
        for i in range(lo, hi + 1):
            bounds = _compat._BIOZONE_TO_MA.get(f"{prefix} {i}")
            if bounds is None:
                # Some papers write the digits without an intervening
                # space ("RP6-RP7"); try the no-space form too.
                bounds = _compat._BIOZONE_TO_MA.get(f"{prefix}{i}")
            if bounds is None:
                return None  # unknown zone in range → conservative None
            tops.append(bounds.top_ma)
            bases.append(bounds.base_ma)
            confs.append(bounds.confidence)
        # For a range, the union interval uses the most conservative
        # confidence (minimum) so a span that includes an UAZ 13-21
        # zone is flagged as approximate.
        return _compat.BiozoneMa(
            top_ma=min(tops),
            base_ma=max(bases),
            confidence=min(confs),
        )
    # Phase 3E audit 2026-08-19 (Bug M-8): normalise the single-zone
    # form so ``RP 6`` and ``RP6`` both resolve to the same bounds.
    # The table is heterogeneous:
    #   * UAZ keys use a space ("UAZ 5")
    #   * RP / RN keys have no space ("RP6", "RN4")
    # Real papers write every variant. We try the direct hit FIRST,
    # then fall back to the alternate spacing if needed. This
    # preserves backward-compat with all Phase 60 entries.
    raw_loose = (
        _compat.re.sub(
            r"^([UAZRPNrpnuaz]+)\s+(\d+)$",
            r"\1\2",
            raw,
        )
        if _compat.re.match(r"^(?:UAZ|RP|RN)\s+\d+$", raw, _compat.re.IGNORECASE)
        else raw
    )
    if raw_loose != raw and raw_loose in _compat._BIOZONE_TO_MA:
        raw = raw_loose
    # Direct hit.
    if raw in _compat._BIOZONE_TO_MA:
        return _compat._BIOZONE_TO_MA[raw]
    # Strip a trailing "Zone" / "Subzone" / "Sub-biozone" / "Biozone".
    stripped = _compat.re.sub(
        r"\s+(Zone|Subzone|Biozone|Sub-biozone)\s*$",
        "",
        raw,
        flags=_compat.re.IGNORECASE,
    ).strip()
    if stripped and stripped != raw and stripped in _compat._BIOZONE_TO_MA:
        return _compat._BIOZONE_TO_MA[stripped]
    # Case-insensitive fallback — the keys above are canonical, but
    # some papers write them as ``Buryella Clinata Zone``.
    lower = raw.lower()
    for key, val in _compat._BIOZONE_TO_MA.items():
        if key.lower() == lower:
            return val
    return None


def lookup_biozone_ma_legacy(name: str | None) -> tuple[float, float] | None:
    """Backward-compat shim: returns ``(ma_top, ma_base)`` as a plain
    2-tuple instead of a :class:`BiozoneMa` NamedTuple.

    Added 2026-09-03 (BLOCKER-#7) so older call sites that do
    ``top, base = lookup_biozone_ma(name)`` continue to work without
    source changes — the new function returns a 3-element
    ``BiozoneMa(top_ma, base_ma, confidence)`` which would unpack
    differently and break those callers. New code should call
    :func:`lookup_biozone_ma` directly and use the NamedTuple's
    ``.confidence`` attribute.
    """
    bm = _compat.lookup_biozone_ma(name)
    if bm is None:
        return None
    return (bm.top_ma, bm.base_ma)


def find_ages_in_text(text: str) -> list[_compat.AgeClassification]:
    """Find and classify every age / stage name in ``text``.

    Returns a list of :class:`AgeClassification` (one per match).
    """
    if not text:
        return []
    seen: set[str] = set()
    out: list[_compat.AgeClassification] = []
    # Sort by length desc so longer matches (Changhsingian) win over shorter (Permian)
    candidates = sorted(
        ((r["name"], r["cn"]) for r in _compat._ICS_ROWS),
        key=lambda x: -len(x[0]),
    )
    # Modifier prefix regex (e.g. "Late Permian" → modifier "Late", name "Permian")
    mod = r"(?:Early|Middle|Late|Lower|Upper)\s+"
    for en, cn in candidates:
        for variant in (en, en.lower(), cn):
            if not variant or variant in seen:
                continue
            # Phase 60 Plan 3 (Bug 3.9): the previous regex was a
            # substring match with a comment promising "a small negative
            # lookahead to prevent matching a longer superset" — the
            # lookahead was never actually present, so ``Cambrian``
            # matched inside ``Cambrianian`` and ``Permian`` matched
            # inside ``Permianian``. The fix adds ``(?<![A-Za-z])``
            # before the match and ``(?![A-Za-z])`` after so the age
            # name must start/end at a word boundary. We use explicit
            # ASCII letter classes rather than ``\\b`` because
            # ``\\b`` triggers on every non-word character (digits,
            # punctuation, Chinese characters) and we want the
            # boundary to be specifically a non-LETTER boundary —
            # e.g. ``Late-Cambrian`` and ``Late.Cambrian`` are valid
            # but ``Cambrianian`` is not.
            m = _compat.re.search(
                rf"(?<![A-Za-z])(?:{mod})?{_compat.re.escape(variant)}(?![A-Za-z])",
                text,
                _compat.re.IGNORECASE,
            )
            if m:
                cls = _compat.classify_age_string(m.group(0).strip())
                if cls.confidence > 0:
                    cls.raw = m.group(0).strip()
                    out.append(cls)
                seen.add(variant)
                break
    # Phase 3E audit 2026-08-19 (Bug M-8): extend find_ages_in_text to
    # also recognise numbered biozone notations (UAZ, RP, RN). The
    # numbered zones are NOT ICS stages — they have their own
    # letter/digit notation — so the strict above ICS-name search
    # misses them entirely. We use the shared :data:`_BIOZONE_RE`
    # pattern and convert each match into a synthetic
    # AgeClassification whose Ma bounds come from
    # :func:`lookup_biozone_ma`. ``period`` is left as ``None`` and
    # ``age`` carries the canonical zone name (with the "Biozone"
    # suffix stripped), so downstream consumers that walk the
    # ``age`` slot see the biozone label without conflating it with
    # an ICS stage.
    if text:
        for m in _compat._BIOZONE_RE.finditer(text):
            tag = m.group(0).strip()
            bounds = _compat.lookup_biozone_ma(tag)
            if bounds is None:
                continue
            ma_top, ma_base = bounds.top_ma, bounds.base_ma
            # Canonicalise the zone name: strip trailing "Biozone"
            # / "Zone" / "Subzone" so downstream code can compare
            # ``age`` strings without worrying about that suffix.
            canonical = _compat.re.sub(
                r"\s+(Biozone|Zone|Subzone|Sub-biozone)\s*$",
                "",
                tag,
                flags=_compat.re.IGNORECASE,
            ).strip()
            out.append(
                _compat.AgeClassification(
                    raw=tag,
                    period=None,
                    epoch=None,
                    age=f"biozone:{canonical}",
                    rank="biozone",
                    # Audit 2026-09-03 (BLOCKER-#7): carry the
                    # biozone's calibration confidence so a PBDB
                    # exporter can use a section-measured age as
                    # fallback when this drops below 0.7 (e.g. UAZ
                    # 13-21 entries). The previous hardcoded 0.85
                    # silently treated UAZ 13-21 as well-anchored
                    # when the source comments explicitly flag them
                    # as "(approx.)".
                    confidence=bounds.confidence,
                    ma_top=ma_top,
                    ma_base=ma_base,
                    ma_mid=(ma_top + ma_base) / 2.0,
                )
            )
    # Deduplicate by (period, epoch, age) but keep the most specific
    dedup: dict[tuple[str | None, str | None, str | None], _compat.AgeClassification] = {}
    for c in out:
        key = (c.period, c.epoch, c.age)
        if key not in dedup or c.confidence > dedup[key].confidence:
            dedup[key] = c
    return list(dedup.values())
