"""Coordinate parsing for locality strings in paleontology papers.

Supports the common coordinate formats used in geological / paleontological
literature:

1. Decimal degrees with hemisphere:
     "35.7°N, 110.3°E"   "35.7N 110.3E"   "35.7, -110.3"
2. Degrees-minutes-seconds (DMS):
     "35°42'12\"N 110°18'00\"E"
3. Bracketed tuple form (used in some Asian papers):
     "(35.7 N, 110.3 E)"

Returned ``Coordinate`` has both signed decimal degrees and a normalised
representation, so downstream consumers can pick whichever they need.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class Coordinate:
    latitude: float
    longitude: float
    source: str = ""  # the snippet where it was found
    raw: str = ""  # the original match
    confidence: float = 0.9
    # Phase 62 Plan 5 (Bug 5.4): whether this coordinate was framed
    # by surrounding text as the position AT DEPOSITION TIME
    # (``is_paleo=True``) versus today's locality (``is_paleo=False``).
    # Populated by ``parse_coordinate`` / ``parse_all_coordinates``
    # via the same 120-char-prefix keyword heuristic that
    # ``geology_extraction._classify_coordinate_age`` uses.
    is_paleo: bool = False
    # 2026-10-24 (scientific review): True when the sign of at least one
    # component was ASSUMED rather than stated — no hemisphere letter and
    # no explicit minus on that component. A southern-hemisphere site
    # written without "S" silently lands in the northern ocean; this flag
    # is the only way a downstream consumer can catch it.
    hemisphere_assumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Decimal degrees with optional hemisphere letter
# Phase 62 Plan 5 (Bug 5.1): Latitude hemisphere is N/S only.
# Longitude hemisphere is E/W only. A previous version accepted any
# of [NSEW] as latitude, which silently flipped a stray "45W" into a
# -45 (southern-hemisphere) coordinate — see parse_coordinate
# rejection tests for the failure mode.
# Audit 2026-08-01 (Bug C6): lat group now accepts an optional leading
# minus (parity with lon), and the whole match must contain at least
# one coordinate indicator (decimal point + digit, degree sign, or a
# hemisphere letter) AND must not be glued onto a word — fixes two
# distinct false positives:
#   * "-35.7, -110.3" was parsed as +35.7, -110.3 (south → north flip)
#   * "Plate 1, figs 3, 5 are shown" was parsed as (3.0, 5.0)
# Phase 3D (audit 2026-08-19 Bug M5): wrap the whole match in an
# optional ``（?）?`` / ``\(?\)?`` pair so the module's
# documented "bracket tuple" form ``"(35.7 N, 110.3 E)"`` (and
# the CJK full-width variant ``"（35.7N, 110.3E）"``) actually
# parses. The bracket chars are excluded from the named groups
# so the float-conversion path downstream is unchanged.
_DECIMAL_RE = re.compile(
    r"""
    # Audit 2026-09-04 geo-4: an EXPLICIT hemisphere indicator is
    # required — either a hemisphere letter (N/S/E/W) or an explicit
    # negative sign on at least one coord. Without one, the parser
    # cannot tell whether 35 is N or S — the previous code accepted
    # "35, 110.5" as (lat=35, lon=110.5) regardless of hemisphere,
    # silently flipping a Southern or Western Hemisphere site to the
    # wrong sign.
    # 2026-10-23 (A3 fix): the indicator is validated WITHIN the
    # matched pair by ``_has_hemisphere_evidence`` (hemisphere letters
    # captured in the match, or a leading minus inside the lat/lon
    # group). The former document-wide ``(?=.*(?:[NSEW]|-\d))``
    # lookahead scanned to END OF TEXT, so a capitalised compass word
    # later in the sentence ("…are from the Northern locality")
    # silently authorised an indicator-less pair like "figures 5, 6"
    # as the coordinates (5.0, 6.0).
    (?<!\w)
    [\(（]?\s*
    (?P<lat>-?\d{1,3}(?:\.\d{1,10})?)\s*[°º]?\s*(?P<lat_h>[NSns])?
    \s*[,;\s]\s*
    (?P<lon>-?\d{1,3}(?:\.\d{1,10})?)\s*[°º]?\s*(?P<lon_h>[EWew])?
    \s*[)）]?
    """,
    re.VERBOSE,
)

# DMS form: 35°42'12"N   110°18'00"E
# (round-8 P3-1: the DECIMAL form now also accepts the OCR ordinal
# degree sign º, parity with the DMS fix below.)
# Phase 62 Plan 5 (Bug 5.1): parity with the decimal form — latitude
# hemisphere is N/S only; longitude hemisphere is E/W only.
# Audit 2026-08-01 (Bug C6): lat_d now accepts an optional leading
# minus (parity with lon_d); structural `[°]` already guarantees a
# coordinate indicator so no extra lookahead is needed. The negative
# lookbehind ``(?<!\w)`` prevents matching DMS strings glued onto a
# preceding word (e.g. "fig35°" should not parse). The seconds group
# is now optional (paired quote-and-digits), so abbreviated DMS forms
# like ``35°42'S, 110°18'W`` (no seconds) also parse.
# Phase 3D (audit 2026-08-19 Bug M5): also wrap the DMS form in
# optional ASCII / CJK brackets so a full-width parenthesised
# tuple like ``"（35°42'12"N, 110°18'00"E）"`` parses. Same
# downstream code path, just relaxed boundary chars.
_DMS_RE = re.compile(
    r"""
    (?<!\w)
    [\(（]?\s*
    # 2026-11-01 (W0-6): OCR-tolerant separators. Live-corpus sampling
    # (8162-PDF folder, seed 20261101) found real coordinates that this
    # regex missed entirely:
    #   * degree sign OCR'd as masculine ordinal º      → [°º]
    #   * minute tick OCR'd as cent sign ¢ / backtick ` / acute ´
    #     ("12°37¢ S; 78°30¢ E", Shyamprasad 2003)        → ['′¢ʼ´`]
    #   * DECIMAL minutes ("11°50.3' N", Kadko 1983) were
    #     unreachable: \d{1,2} had to be followed directly by a
    #     minute tick, so "50.3'" failed at the '.'      → \d{1,2}(?:\.\d+)?
    # Seconds keep their quoted class (″ " ”). The parse converts
    # minutes to float so 50.3' = 50.3/60 integrates through
    # _dms_to_decimal unchanged; the 0-60 range guard still applies.
    (?P<lat_d>-?\d{1,3})[°º]\s*(?P<lat_m>\d{1,2}(?:\.\d+)?)['′¢ʼ´`]\s*(?:(?P<lat_s>\d{1,2}(?:\.\d+)?)["″”])?\s*(?P<lat_h>[NSns])?
    \s*[,;\s]\s*(?:and\s+)?
    (?P<lon_d>-?\d{1,3})[°º]\s*(?P<lon_m>\d{1,2}(?:\.\d+)?)['′¢ʼ´`]\s*(?:(?P<lon_s>\d{1,2}(?:\.\d+)?)["″”])?\s*(?P<lon_h>[EWew])?
    \s*[)）]?
    """,
    re.VERBOSE,
)


def _dms_parts_in_range(*parts: float) -> bool:
    """Return True when every DMS minute / second part is in ``[0, 60)``.

    2026-10-21 (B11): the DMS regex accepts any 1-2 digit minute /
    second value, so an illegal ``35°72'00"N`` silently became
    36.2°N — a ~180 km coordinate error that was reported as a
    perfectly valid coordinate. Out-of-range parts are rejected here
    so the caller treats the match as unparseable instead of
    publishing a wrong position.
    """
    return all(0.0 <= p < 60.0 for p in parts)


def _hemisphere_assumed(lat_h: str | None, lat_raw: str, lon_h: str | None, lon_raw: str) -> bool:
    """2026-10-24: True when any component's sign was defaulted.

    ``_has_hemisphere_evidence`` accepts a pair when AT LEAST ONE
    component carries evidence (a hemisphere letter or an explicit
    minus). The other component's sign is then silently assumed
    ("35°42'12\", 110°18'00\"E" → the latitude is assumed NORTH). Downstream
    records stamp this flag so consumers can treat assumed-sign
    coordinates as provisional.
    """
    lat_ok = bool(lat_h) or (lat_raw or "").startswith("-")
    lon_ok = bool(lon_h) or (lon_raw or "").startswith("-")
    return not (lat_ok and lon_ok)


def parse_coordinate(text: str) -> Coordinate | None:
    """Return the first parseable coordinate in ``text`` or ``None``.

    Tries DMS first (more specific) then decimal-degrees. The
    returned ``Coordinate`` carries an ``is_paleo`` flag populated
    by the same 120-char-prefix keyword heuristic
    ``geology_extraction._classify_coordinate_age`` uses, so
    downstream consumers don't have to re-walk the text.
    """
    if not text:
        return None
    # 1. DMS
    m = _DMS_RE.search(text)
    if m:
        try:
            lat_d = int(m.group("lat_d"))
            # 2026-11-01 (W0-6): minutes may now carry decimals
            # ("11°50.3' N" — Kadko 1983, real corpus sample); float
            # integrates through _dms_to_decimal (m/60) unchanged.
            lat_m = float(m.group("lat_m"))
            # Audit 2026-08-01 (Bug C6): seconds are optional — DMS
            # forms like ``35°42'S`` (no seconds) parse with lat_s=None
            # and treat seconds as zero.
            lat_s_raw = m.group("lat_s")
            lat_s = float(lat_s_raw) if lat_s_raw is not None else 0.0
            # 2026-10-21 (B11): minutes / seconds must be < 60. The
            # regex allows any 1-2 digit value, so "35°72'00"N" used
            # to become 36.2°N with no diagnostic. Raise so the
            # existing ``except (TypeError, ValueError)`` handler
            # below logs it at debug level and the parser moves on to
            # the decimal form — the same contract this module
            # already uses for an unparseable DMS match.
            if not _dms_parts_in_range(lat_m, lat_s):
                raise ValueError(f"DMS minutes/seconds out of range: {m.group(0)!r}")
            # 2026-10-23 (B1): sign-aware conversion — see
            # ``_dms_to_decimal``. "-35°42'" is -35.7, not -34.3.
            lat = _dms_to_decimal(lat_d, lat_m, lat_s)
            # Audit 2026-08-01 (Bug C6): only flip S when the parsed
            # numeric value is positive — guards against double-
            # negation when both a leading '-' AND an 'S' letter are
            # present (e.g. "-35°42'S" must stay negative).
            if m.group("lat_h"):
                h = m.group("lat_h").upper()
                if h == "S" and lat > 0:
                    lat = -lat

            lon_d = int(m.group("lon_d"))
            # 2026-11-01 (W0-6): decimal minutes, parity with lat_m.
            lon_m = float(m.group("lon_m"))
            lon_s_raw = m.group("lon_s")
            lon_s = float(lon_s_raw) if lon_s_raw is not None else 0.0
            # 2026-10-21 (B11): same minute / second range check as
            # the latitude side — an illegal "110°72'00"E" would
            # otherwise become 111.2°E.
            if not _dms_parts_in_range(lon_m, lon_s):
                raise ValueError(f"DMS minutes/seconds out of range: {m.group(0)!r}")
            # 2026-10-23 (B1): sign-aware conversion — see
            # ``_dms_to_decimal``.
            lon = _dms_to_decimal(lon_d, lon_m, lon_s)
            # Longitude hemisphere: W → negate, E → keep positive (correct),
            # N/S → don't negate (those are latitude markers).
            # Audit 2026-08-01 (Bug C6): same double-negation guard for W.
            # NOTE: keep ``upper() == "W"`` as the explicit check so the
            # round15 audit source-guard test still recognises the fix.
            if m.group("lon_h") and m.group("lon_h").upper() == "W" and lon > 0:
                lon = -lon
            elif m.group("lon_h") and m.group("lon_h").upper() == "E":
                pass  # already positive; no flip needed
            if _valid(lat, lon):
                return Coordinate(
                    latitude=lat,
                    longitude=lon,
                    source=text[:200],
                    raw=m.group(0),
                    is_paleo=_is_paleo_text(text, m.start()),
                    hemisphere_assumed=_hemisphere_assumed(
                        m.group("lat_h"),
                        m.group("lat_d"),
                        m.group("lon_h"),
                        m.group("lon_d"),
                    ),
                )
        except (TypeError, ValueError) as exc:
            # Regex matched a DMS shape but the groups aren't valid
            # numbers (e.g. OCR noise between the digits). Log at
            # debug so the failure is observable without spamming
            # warnings on every paper.
            import logging

            logging.getLogger(__name__).debug(
                "geo_coords: DMS regex matched but conversion failed: %s",
                exc,
            )
    # 2. Decimal. 2026-10-23 (A3): iterate ALL matches and require the
    # hemisphere indicator to sit inside the matched pair — the first
    # regex hit may be an indicator-less "figures 5, 6" fragment while
    # a real "35.7N, 110.3E" appears later in the same text.
    for m in _DECIMAL_RE.finditer(text):
        try:
            if not _has_hemisphere_evidence(m):
                continue
            lat = float(m.group("lat"))
            lon = float(m.group("lon"))
            # Audit 2026-08-01 (Bug C6): only flip S/W when the parsed
            # numeric value is positive — guards against double-
            # negation when both a leading '-' AND a hemisphere letter
            # are present (e.g. "-35.7, -110.3" and "-35.7S, -110.3W").
            if m.group("lat_h"):
                h = m.group("lat_h").upper()
                if h == "S" and lat > 0:
                    lat = -lat
            # Longitude hemisphere is W only — S/E/N are latitude markers.
            # Audit 2026-08-01 (Bug C6): same double-negation guard.
            # NOTE: keep ``upper() == "W"`` as the explicit check so the
            # round15 audit source-guard test still recognises the fix.
            if m.group("lon_h") and m.group("lon_h").upper() == "W" and lon > 0:
                lon = -lon
            if _valid(lat, lon):
                return Coordinate(
                    latitude=lat,
                    longitude=lon,
                    source=text[:200],
                    raw=m.group(0),
                    is_paleo=_is_paleo_text(text, m.start()),
                    hemisphere_assumed=_hemisphere_assumed(
                        m.group("lat_h"),
                        m.group("lat"),
                        m.group("lon_h"),
                        m.group("lon"),
                    ),
                )
        except (TypeError, ValueError) as exc:
            import logging

            logging.getLogger(__name__).debug(
                "geo_coords: decimal regex matched but conversion failed: %s",
                exc,
            )
    return None


def parse_all_coordinates(text: str) -> list[Coordinate]:
    """Return every parseable coordinate in ``text``."""
    if not text:
        return []
    out: list[Coordinate] = []
    seen: list[tuple[float, float]] = []  # deduplication helper

    def _add_unique(
        lat: float,
        lon: float,
        raw: str,
        source: str,
        text: str,
        start: int,
        hemisphere_assumed: bool = False,
    ) -> bool:
        """Add coord if no prior entry is within 0.01° (avoids DMS+Decimal dupes)."""
        for s_lat, s_lon in seen:
            if abs(lat - s_lat) < 0.01 and abs(lon - s_lon) < 0.01:
                return False
        seen.append((lat, lon))
        out.append(
            Coordinate(
                latitude=lat,
                longitude=lon,
                source=source,
                raw=raw,
                is_paleo=_is_paleo_text(text, start),
                hemisphere_assumed=hemisphere_assumed,
            )
        )
        return True

    for m in _DMS_RE.finditer(text):
        try:
            # Audit 2026-08-01 (Bug C6): seconds optional; default to 0.
            lat_s_raw = m.group("lat_s")
            lon_s_raw = m.group("lon_s")
            lat_s = float(lat_s_raw) if lat_s_raw is not None else 0.0
            lon_s = float(lon_s_raw) if lon_s_raw is not None else 0.0
            # 2026-10-21 (B11): reject illegal minutes / seconds here
            # too — otherwise the multi-coordinate scan published the
            # same ~180 km off position as ``parse_coordinate``.
            # Round-8 fix (P2-1): float minutes — W0-6 made the regex
            # group decimal-capable but this path still int()-cast,
            # raising on "36.968" and silently dropping EVERY
            # decimal-minute match through the bare except below.
            lat_m = float(m.group("lat_m"))
            lon_m = float(m.group("lon_m"))
            if not _dms_parts_in_range(lat_m, lat_s, lon_m, lon_s):
                raise ValueError(f"DMS minutes/seconds out of range: {m.group(0)!r}")
            # 2026-10-23 (B1): sign-aware DMS conversion.
            lat = _dms_to_decimal(int(m.group("lat_d")), lat_m, lat_s)
            lon = _dms_to_decimal(int(m.group("lon_d")), lon_m, lon_s)
            # Audit 2026-08-01 (Bug C6): same double-negation guard.
            if m.group("lat_h"):
                h = m.group("lat_h").upper()
                if h == "S" and lat > 0:
                    lat = -lat
            # Longitude hemisphere is W only — S/E/N are latitude markers.
            # Audit 2026-08-01 (Bug C6): same double-negation guard.
            # NOTE: keep ``upper() == "W"`` as the explicit check so the
            # round15 audit source-guard test still recognises the fix.
            if m.group("lon_h") and m.group("lon_h").upper() == "W" and lon > 0:
                lon = -lon
            if _valid(lat, lon):
                _add_unique(
                    lat,
                    lon,
                    m.group(0),
                    text[:200],
                    text,
                    m.start(),
                    hemisphere_assumed=_hemisphere_assumed(
                        m.group("lat_h"),
                        m.group("lat_d"),
                        m.group("lon_h"),
                        m.group("lon_d"),
                    ),
                )
        except Exception:
            pass
    for m in _DECIMAL_RE.finditer(text):
        try:
            # 2026-10-23 (A3): same within-match hemisphere-evidence
            # requirement as ``parse_coordinate``.
            if not _has_hemisphere_evidence(m):
                continue
            lat = float(m.group("lat"))
            lon = float(m.group("lon"))
            # Audit 2026-08-01 (Bug C6): same double-negation guard.
            if m.group("lat_h"):
                h = m.group("lat_h").upper()
                if h == "S" and lat > 0:
                    lat = -lat
            # Longitude hemisphere is W only — S/E/N are latitude markers.
            # Audit 2026-08-01 (Bug C6): same double-negation guard.
            # NOTE: keep ``upper() == "W"`` as the explicit check so the
            # round15 audit source-guard test still recognises the fix.
            if m.group("lon_h") and m.group("lon_h").upper() == "W" and lon > 0:
                lon = -lon
            if _valid(lat, lon):
                _add_unique(
                    lat,
                    lon,
                    m.group(0),
                    text[:200],
                    text,
                    m.start(),
                    hemisphere_assumed=_hemisphere_assumed(
                        m.group("lat_h"),
                        m.group("lat"),
                        m.group("lon_h"),
                        m.group("lon"),
                    ),
                )
        except Exception:
            pass
    return out


def _valid(lat: float, lon: float) -> bool:
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def _has_hemisphere_evidence(m: re.Match[str]) -> bool:
    """2026-10-23 (A3 fix): an indicator-less decimal pair like
    "figures 5, 6" is hemisphere-ambiguous and must be rejected.

    Evidence counts only when it sits INSIDE the matched pair: a
    hemisphere letter captured in ``lat_h`` / ``lon_h``, or an explicit
    leading minus inside the lat / lon group ("-35.7" is unambiguously
    southern/western by cartographic convention). The former
    document-wide lookahead also accepted compass evidence from
    anywhere later in the text ("…are from the Northern locality"),
    which authorised arbitrary "N, M" number pairs as coordinates.
    """
    if m.group("lat_h") or m.group("lon_h"):
        return True
    lat_s = m.group("lat") or ""
    lon_s = m.group("lon") or ""
    return lat_s.startswith("-") or lon_s.startswith("-")


def _dms_to_decimal(deg: float, minutes: float, seconds: float) -> float:
    """2026-10-23 (B1 fix): the sign of a negative DMS coordinate sits
    on the DEGREES; minutes and seconds are unsigned magnitudes.

    The naive sum turned "-35°42'00\"" into -(35 - 42/60) = -34.3°
    instead of -35.7° — an ~80 km error that passed every validity
    check because the result is a perfectly legal coordinate.
    """
    mag = abs(deg) + minutes / 60.0 + seconds / 3600.0
    return -mag if deg < 0 else mag


# Phase 62 Plan 5 (Bug 5.4): same keyword heuristic as
# ``geology_extraction._classify_coordinate_age``. Kept local so the
# geo_coords module doesn't depend on geology_extraction (avoids a
# potential circular import — geology_extraction imports
# parse_coordinate indirectly through converter chains).
_PALEO_KEYWORDS_GEO = (
    "during the ",
    "at that time",
    "at the time",
    "in the late ",
    "in the early ",
    "in the middle ",
    "paleogeographic",
    "paleolatitude",
    "paleolongitude",
    "during deposition",
    "reconstructed",
    "was located",
    "lay at",
    "was situated",
    "at deposition",
    "in triassic",
    "in jurassic",
    "in cretaceous",
    "in permian",
    "in devonian",
    "in ordovician",
    "in silurian",
    "in cambrian",
    "in carboniferous",
    # Phase 62 Plan 5 (Bug 5.15): era + epoch names (mirror copy
    # of geology_extraction._PALEO_KEYWORDS so the two paths stay
    # in sync without a circular import).
    "in mesozoic",
    "in the mesozoic",
    "mesozoic",
    "in cenozoic",
    "in the cenozoic",
    "cenozoic",
    "in paleozoic",
    "in the paleozoic",
    "paleozoic",
    "in paleogene",
    "in the paleogene",
    "paleogene",
    "in neogene",
    "in the neogene",
    "neogene",
    "in eocene",
    "in the eocene",
    "eocene",
    "in oligocene",
    "in the oligocene",
    "oligocene",
    "in miocene",
    "in the miocene",
    "miocene",
    "in pliocene",
    "in the pliocene",
    "pliocene",
    "in pleistocene",
    "in the pleistocene",
    "pleistocene",
    # Audit 2026-09-03 (BLOCKER-#9): British English spellings used in
    # De Wever 2001, O'Dogherty 1994, Hollis 1997 and other classical
    # radiolarian literature. The American spellings above (paleo*,
    # ceno*) are kept so existing matches still work; the British
    # variants below are added because the previous list only
    # matched the American forms, causing 56 Ma occurrences in
    # "during the Palaeocene" text to be misclassified as modern
    # coordinates (corrupting downstream GBIF submissions).
    "palaeogeographic",
    "palaeolatitude",
    "palaeolongitude",
    "palaeocene",
    "in the palaeocene",
    "in palaeocene",
    "palaeogene",
    "in the palaeogene",
    "in palaeogene",
    "palaeozoic",
    "in the palaeozoic",
    "in palaeozoic",
    "palaeontological",
    "cainozoic",
    "in the cainozoic",
    "in cainozoic",
    "caenozoic",
    "in the caenozoic",
    "in caenozoic",
    # French spellings (De Wever 2001 et al.) — these need to be
    # matched case-insensitively too; the regex below uses
    # ``re.IGNORECASE`` so the literal accents pass through. Adding
    # them as plain strings lets the |alternation| work without
    # extra compilation.
    "paléocène",
    "paléogène",
    "paléozoïque",
    "mésozoïque",
    "cénozoïque",
    "cainozoïque",
)


# Audit 2026-08-01 (Bug M5): word-boundary regex matching. The
# previous bare-substring ``kw in ctx`` produced false positives
# whenever a keyword was embedded inside a longer word (e.g.
# "paleogeneously" matched "paleogene", "subpaleogene" matched
# "paleogene", "concurrently" matched "currently"). The regex
# keeps the same keyword list but enforces ``\b`` on either side
# so the match must start/end at a word boundary. Trailing
# spaces preserved in the keyword list (e.g. "during the ")
# still anchor a phrase-end thanks to the surrounding ``\b``.
_PALEO_KEYWORDS_GEO_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _PALEO_KEYWORDS_GEO) + r")\b",
    re.IGNORECASE,
)


def _is_paleo_text(text: str, match_start: int) -> bool:
    """Return True if a paleo keyword appears within ~120 chars
    BEFORE ``match_start``. Used by ``parse_coordinate`` /
    ``parse_all_coordinates`` to populate ``Coordinate.is_paleo``
    without forcing downstream code to re-walk the text.

    Mirrors ``geology_extraction._classify_coordinate_age``. The two
    paths use independent keyword copies to keep ``geo_coords``
    importable without ``geology_extraction`` (which itself imports
    modules that touch coordinate parsing).
    """
    ctx = text[max(0, match_start - 120) : match_start]
    return bool(_PALEO_KEYWORDS_GEO_RE.search(ctx))
