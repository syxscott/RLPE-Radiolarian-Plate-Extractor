"""Patterns helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

import re

from ..biozone_patterns import RANGE_DASH, SAME_LINE_JOIN, SAME_LINE_WORD_GAP
from ..paleo_keywords import QUALIFIED_PALEO_KEYWORDS
from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat

AGE_PATTERN = re.compile(
    r"\b(?:Early|Middle|Late|Lower|Upper)\s+[A-Z][a-z]+|"
    r"\b(?:Precambrian|Cambrian|Ordovician|Silurian|Devonian|Carboniferous|Permian|"
    r"Triassic|Jurassic|Cretaceous|Paleocene|Eocene|Oligocene|Miocene|Pliocene|"
    r"Pleistocene|Holocene)\b",
    re.IGNORECASE,
)
# Preserve interval phrasing before AGE_PATTERN splits it into independent
# endpoint records. Bare coordination such as "Triassic and Jurassic periods"
# stays as two ages; "and" is a range connector only for qualified endpoints
# ("Late Jurassic and Early Cretaceous") or a shared-parent modifier phrase
# ("Middle and Upper Jurassic"). Candidates are validated through the ICS
# classifier below, so non-age "X to Y" phrases are discarded.
_AGE_RANGE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:(?:Early|Middle|Late|Lower|Upper)\s+)?[A-Z][a-z]+"
    r"\s+(?:to|until|[-–—])\s+"
    r"(?:(?:Early|Middle|Late|Lower|Upper)\s+)?[A-Z][a-z]+"
    r"|"
    r"(?:Early|Middle|Late|Lower|Upper)\s+[A-Z][a-z]+"
    r"\s+and\s+"
    r"(?:Early|Middle|Late|Lower|Upper)\s+[A-Z][a-z]+"
    r"|"
    r"(?:Early|Middle|Late|Lower|Upper)\s+and\s+"
    r"(?:Early|Middle|Late|Lower|Upper)\s+[A-Z][a-z]+"
    r")\b",
    re.IGNORECASE,
)
FORMATION_PATTERN = re.compile(
    # 2026-09-17 (external review): the old pattern `[A-Z][A-Za-z\-\s]+`
    # between the first capital and the rank word was sentence-greedy —
    # "The species Podobursa vannae is linked to the Rosso Ammonitic
    # Formation" matched IN FULL and landed in the formation field.
    # Now: a proper-noun phrase (1-4 capitalised tokens, optional
    # connectives) immediately followed by the rank word; any lowercase
    # word other than a connective stops the match.
    r"\b([A-Z][A-Za-z\-]+(?:\s+(?:of|the|de|del|la)\s+[A-Z][A-Za-z\-]+|\s+[A-Z][A-Za-z\-]+){0,3}\s*"
    r"(?:Formation|Member|Group|Fm\.|Mb\.|Gp\.))\b"
)
# Locality phrase: "from/at/in <Capitalised name>" — bounded so the
# match doesn't run past the immediate locality token. The previous
# pattern ``[A-Za-z\-\s]{2,80}`` was too permissive: ``\s`` allowed
# arbitrary cross-sentence runs (e.g. "from California is the type"
# matched "California is the type"). Now: capture a Capitalised word
# optionally followed by 1-3 more Capitalised tokens (proper-noun
# locality phrase like "Southwest Japan", "New South Wales"); bail
# out at the first lowercase word, end-of-sentence punctuation, or
# numeric token.
LOCALITY_PATTERN = re.compile(
    r"\b(?:from|at|in)\s+"
    r"([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,3})"
    # Phase 62 Plan 5 (Bug 5.17): expanded the lookahead stop-word
    # set so common sentence patterns like "from Italy, in Sicily"
    # and "from New York, the section" all match. Added: "we", "is",
    # "are", "was", "were" (verbs), "to", "by", "for", "on", "as"
    # (prepositions/connectors). These are the words that most
    # commonly follow a locality phrase in radiolarian-paper text.
    r"(?=\s*[,.;:()]|\s+(?:and|the|of|a|an|is|are|was|were|in|at|"
    r"we|to|by|for|on|as|which|that|where)\b|$)"
)
# Round 18 audit: split the FORMATION_PATTERN output into the three
# stratigraphic ranks it actually covers (Group / Formation / Member)
# and add lithology / biozone / country extraction so the published
# GeologyLinkRecord fills more of its 25 declared fields.

# Match the three ranks independently so a single string like
# "Sicanian Group → Rosso Ammonitico Formation → Lower Member" parses
# into {group, formation, member} in one pass.
#
# Round 18 audit: the previous regex used ``[A-Z][A-Za-z\-]+``
# (greedy, 0-3 more words) which matched across sentence boundaries
# and produced garbage like "RAM is the Fonzaso Formation" — the
# regex would start matching at "Rosso" or "Medio" and walk forward
# to "Formation" while eating every word in between. The fix uses a
# much narrower ``[A-Z][A-Za-z\-]{0,30}`` with a non-greedy ``?``
# quantifier and explicit word boundaries so the match terminates at
# the first lowercase word or sentence end.
# 2026-10-21 (B8): the Round-18 narrowing above went one step too
# far — the name part captured exactly ONE capitalised token, so a
# multi-word unit name lost its leading word: "Rosso Ammonitico
# Formation" matched as "Ammonitico Formation" (and "Scaglia Rossa
# Formation" as "Rossa Formation"). The three rank patterns now
# accept a chain of 1-3 consecutive capitalised tokens — the same
# "proper-noun phrase" shape ``FORMATION_PATTERN`` above uses — while
# keeping the two properties the Round-18/19 audits required:
#   * any lowercase word still terminates the chain, so
#     "RAM is the Fonzaso Formation" cannot match;
#   * the chain may not START on an article / stopword, so
#     "The Fonzaso Formation" still matches as "Fonzaso Formation".
_GROUP_RE = re.compile(
    r"\b((?!(?:The|A|An|In|Of|And|From|Near|By)\b)(?:[A-Z][A-Za-z\-]{0,30}?\s+){1,3}(?:Group|Gp\.))\b"
)
_FORMATION_RE = re.compile(
    r"\b((?!(?:The|A|An|In|Of|And|From|Near|By)\b)(?:[A-Z][A-Za-z\-]{0,30}?\s+){1,3}(?:Formation|Fm\.))\b"
)
_MEMBER_RE = re.compile(
    r"\b((?!(?:The|A|An|In|Of|And|From|Near|By)\b)(?:[A-Z][A-Za-z\-]{0,30}?\s+){1,3}(?:Member|Mb\.))\b"
)

# Lithology dictionary: lowercase match against a curated set of
# sedimentary / volcanic / biogenic rock names that appear in
# radiolarian-paper captions. ``\b`` boundaries prevent
# "siliceous" matching inside "siliceously".
_LITHOLOGY_TERMS = (
    "siliceous limestone",
    "limestone",
    "chert",
    "radiolarian chert",
    "bedded chert",
    "ribbon chert",
    "cherty limestone",
    "marl",
    "marlstone",
    "shale",
    "mudstone",
    "claystone",
    "sandstone",
    "siltstone",
    "conglomerate",
    "breccia",
    "dolomite",
    "dolostone",
    "micrite",
    "biomicrite",
    "calcarenite",
    "calcilutite",
    "tuff",
    "tuffaceous",
    "basalt",
    "basaltic",
    "andesite",
    "rhyolite",
    "ophiolite",
    "serpentinite",
    "chalk",
    "glauconitic sandstone",
    "phosphorite",
    "ironstone",
    "black shale",
    "organic-rich shale",
)
LITHOLOGY_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _LITHOLOGY_TERMS) + r")\b",
    re.IGNORECASE,
)

# Round 24 (user audit): paleoenvironment / redox / chemostrat /
# facies dictionaries. Each is a curated vocabulary of 20-30
# terms chosen to be cross-referenced against standard
# sedimentology literature. The regex matches case-insensitive
# whole-word. The first match wins (we keep the operator focused
# on the dominant signal, not every mention).
#
# ``paleoenvironment`` answers "how oxygenated was the water
# column?"  e.g. ``anoxic``, ``euxinic``, ``oxic``, ``suboxic``,
# ``dysoxic``, ``upwelling zone``, ``restricted basin``.
# Critical for P/T boundary research: anoxia / euxinia is one of
# the leading kill mechanisms for radiolarians.
_PALEOENV_VOCAB = (
    "anoxic",
    "euxinic",
    "oxic",
    "suboxic",
    "dysoxic",
    "suboxic-anoxic",
    "oxygen minimum zone",
    "OMZ",
    "upwelling",
    "upwelling zone",
    "restricted basin",
    "open marine",
    "pelagic",
    "hemipelagic",
    "neritic",
    "littoral",
    "shallow marine",
    "deep marine",
    "near-shore",
    "slope",
    "basinal",
    "abyssal",
    "photic zone",
    "aphotic zone",
    "dysoxic bottom water",
)
PALEOENV_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _PALEOENV_VOCAB) + r")\b",
    re.IGNORECASE,
)

# ``redox`` uses the Algeo & Tribovillard (2009) classification:
# oxic / dysoxic / suboxic / anoxic / euxinic.
_REDOX_VOCAB = (
    "oxic",
    "dysoxic",
    "suboxic",
    "anoxic",
    "euxinic",
    "ferruginous",
    "sulfidic",
    "anoxic-ferruginous",
    "anoxic-sulfidic",
    "non-sulfidic anoxic",
)
REDOX_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _REDOX_VOCAB) + r")\b",
    re.IGNORECASE,
)

# ``chemostrat`` covers carbon-isotope excursions, mass
# extinctions, and other named chemostratigraphic events.
# Critical for P/T boundary: a δ¹³C negative excursion marks
# the extinction horizon.
_CHEMOSTRAT_VOCAB = (
    "CIE",
    "carbon isotope excursion",
    "δ13C excursion",
    "delta 13C excursion",
    "delta-13C excursion",
    "C-isotope excursion",
    "mass extinction",
    "biocalcification crisis",
    "LIP",
    "large igneous province",
    "Siberian Traps",
    "TE disaster",
    "oceanic anoxic event",
    "OAE",
    "bonarelli event",
    "toarcian OAE",
    "cenomanian-turonian OAE",
    "Frasnian-Famennian boundary",
    "Hangenberg event",
    "P/T boundary",
    "end-Triassic extinction",
    "end-Permian extinction",
    "end-Guadalupian extinction",
    "Permian-Triassic boundary",
    "carbon isotope negative excursion",
    "δ13C negative excursion",
    "strontium isotope excursion",
    "osmium isotope excursion",
    "mercury anomaly",
)

# Round 25 (user audit follow-up): the user asked specifically
# for "geochemistry & paleoenvironment proxies" and highlighted
# that for P/T boundary research the core data points are
# the δ¹³C values themselves (not just the EVENT name). Round 25
# adds a regex that captures the numeric value of a stable
# isotope measurement: ``δ13C = -3.2 ‰`` or ``δ18O = +5.1 ‰`` or
# ``87Sr/86Sr = 0.70712``. These are stored as additional
# chemostrat proxies so the operator can run numeric comparisons
# without re-parsing the paper.
#
# Patterns:
#   - δ13C = -3.2 ‰ / δ13C: -3.2 / δ13C -3.2 permil
#   - δ18O = +5.1 ‰
#   - 87Sr/86Sr = 0.70712 (isotope ratio)
#   - TOC = 4.5 wt% (total organic carbon)
#   - 13C isotope excursion of -2 ‰
#
# Each pattern is captured into the geology link's
# ``evidence_text`` so the operator can see the exact sentence
# from which the value was extracted. We don't try to store
# the value itself as a separate field because that would
# require schema changes (multiple values per record); the
# operator can grep the evidence_text instead.
_ISOTOPE_PATTERN = re.compile(
    r"(?:"
    # δ13C / δ18O / δ34S — with optional sign, value, permil
    r"\b[δd](?:13C|18O|34S|15N|8[78]Sr)\s*"
    r"(?:=|:)?\s*[-+]?\d+(?:\.\d+)?\s*[‰%]*"
    r"|"  # 87Sr/86Sr (or 86/86, 87/87, 88/86) ratio
    r"\b8[67]Sr/8[67]Sr\s*(?:=|:)?\s*0\.\d{3,6}"
    r"|"  # TOC = 4.5 wt%
    r"\bTOC\s*(?:=|:)?\s*\d+(?:\.\d+)?\s*(?:wt%|%)"
    r"|"  # Hg anomaly (mercury, ppb)
    r"\bHg(?:\s+anomaly)?\s*(?:=|:)?\s*\d+(?:\.\d+)?\s*ppb"
    r")",
    re.IGNORECASE,
)
# audit 2026-07-31: the vocabulary contains three-letter acronyms
# (CIE / LIP / OAE) whose bare substrings appear inside ordinary
# English words — "species" contains "cie", "slip"/"eclipse" contain
# "lip", and a "lip of the aperture" is a real morphological term in
# foraminiferal/radiolarian descriptions. Matching them case-
# insensitively without word boundaries stamped a bogus chemostrat
# record ("cie" / "LIP") onto nearly every SEM plate caption (they
# all contain the word "species"). The acronyms now match ONLY in
# full upper case at letter boundaries; the longer phrases keep
# their case-insensitive matching.
_CHEMOSTRAT_ACRONYMS = ("CIE", "LIP", "OAE")
_CHEMOSTRAT_PHRASES = tuple(t for t in _CHEMOSTRAT_VOCAB if t not in _CHEMOSTRAT_ACRONYMS)
CHEMOSTRAT_PATTERN = re.compile(
    # Acronyms: case-SENSITIVE (full upper case only) at letter
    # boundaries — "species" contains "cie", "lip of the aperture"
    # is a real morphology term. Sorted longest-first so e.g. "OAE"
    # doesn't shadow nothing (kept explicit for clarity).
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(t) for t in _CHEMOSTRAT_ACRONYMS) + r")(?![A-Za-z])"
    # Longer phrases: case-insensitive as before.
    r"|(?i:" + "|".join(re.escape(t) for t in _CHEMOSTRAT_PHRASES) + r")"
)

# ``facies`` is the standard sedimentological facies vocabulary.
# We support both descriptive terms and named lithofacies.
_FACIES_VOCAB = (
    "turbidite",
    "turbiditic",
    "calciturbidite",
    "debrites",
    "pelagic",
    "hemipelagic",
    "neritic",
    "littoral",
    "shallow water",
    "deep water",
    "deep-sea",
    "abyssal",
    "slope",
    "shelf",
    "platform",
    "carbonate platform",
    "rimmed platform",
    "isolated platform",
    "basinal",
    "basin",
    "back-arc basin",
    "fore-arc basin",
    "intra-arc basin",
    "rift basin",
    "passive margin",
    "active margin",
    "subduction zone",
    "accretionary wedge",
    "foreshore",
    "shoreface",
    "offshore",
    "deep-water",
    "basin plain",
    "distal turbidite",
    "proximal turbidite",
)
FACIES_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in _FACIES_VOCAB) + r")\b",
    re.IGNORECASE,
)

# Biozone patterns:
#   - "N. optima Zone" / "P. uvus Zone" (radiolarian first-letter abbrev.)
#   - "Zone 5" / "Subzone 5a" / "Zone 5a" (numbered biozones — the
#     existing pattern required an uppercase-letter-then-optional-
#     lowercase suffix, so "Zone 5" without a trailing letter did
#     NOT match. Fixed below.)
#   - "Morozovella aragonensis Zone" (full taxon-named zone)
#   - "UAZ 1" / "UAZ 1-7" / "UAZ 12" — Unitary Association Zones
#     (Baumgartner et al. 1995 standard for Mesozoic radiolarians).
#   - "Pessagno Zone A" / "Pessagno Zone 1" — Pessagno's
#     Jurassic-Cretaceous zonation (Pessagno 1977).
#   - "Pessagno Zones A-B" — range form of Pessagno zones.
# Audit 2026-10-24 (live validation, Tekin 2020 phantom "Zone 40"): every
# whitespace join inside this pattern is restricted to SAME-LINE blanks.
# The join constants live in biozone_patterns (shared with
# stratigraphy._BIOZONE_RE) so the convention cannot diverge between the
# two files again — the full rationale for same-line-only joins is there.
_BIOZONE_RE = re.compile(
    r"\b(?:"
    # First-letter abbrev.: "N. optima Zone"
    rf"[A-Z]\.{SAME_LINE_JOIN}[a-z]+{SAME_LINE_WORD_GAP}[Zz]ones?"
    r"|"
    # Numbered zone: "Zone 5", "Subzone 5a", "Zone 5a". The trailing
    # [a-z]? is OPTIONAL — "Zone 5" must match.
    rf"(?:Sub)?[Zz]one{SAME_LINE_WORD_GAP}\d+[a-z]?"
    r"|"
    # Full taxon-named zone: "Morozovella aragonensis Zone" (plural
    # "…Zones" too — 2026-10-25 round-6 P2: "N. optima Zones" failed
    # the trailing \b).
    rf"[A-Z][a-z]+{SAME_LINE_WORD_GAP}[a-z]+{SAME_LINE_WORD_GAP}[Zz]ones?"
    r"|"
    # UAZ-numbered zones: "UAZ 1", "UAZ 12", "UAZ 1-7". (Mandatory
    # blank after "UAZ" — this branch's behaviour is pinned; do not
    # swap in biozone_patterns.NUMBERED_ZONE_CORE, which is
    # deliberately looser. 2026-10-25 round-6 P2: the RANGE DASH
    # class now accepts en/em dashes — PDF text renders "UAZ 4–7"
    # with an en dash and the ASCII-only class truncated it to
    # "UAZ 4".)
    rf"UAZ{SAME_LINE_WORD_GAP}\d+(?:{RANGE_DASH}{SAME_LINE_JOIN}\d+)?"
    r"|"
    # 2026-10-25 round-6 P2: Cenozoic radiolarian zone codes
    # (Sanfilippo & Nigrini RP/RN series) — "RP6", "RP 6", "RN4",
    # "RP6-RP8". Unlike UAZ the blank is OPTIONAL here (both spellings
    # occur in the corpus) and the dash class covers en/em dashes.
    # Ma resolution for these codes lives in stratigraphy's
    # _BIOZONE_TO_MA (RP1-RP22 / RN1-RN17) and already works — this
    # branch only fixes the GEOLOGY-layer capture.
    rf"(?:RP|RN){SAME_LINE_JOIN}\d+(?:{RANGE_DASH}{SAME_LINE_JOIN}(?:RP|RN)?{SAME_LINE_JOIN}\d+)?"
    r"|"
    # Pessagno zones: "Pessagno Zone A", "Pessagno Zone 1",
    # "Pessagno Zones A-B".
    rf"Pessagno{SAME_LINE_WORD_GAP}[Zz]ones?{SAME_LINE_WORD_GAP}[A-Z\d](?:-\d|[a-z])?"
    r")\b"
)

# Country list: ISO 3166-1 shortlist of countries that appear in
# radiolarian-paper locality phrases. The list is intentionally
# short — matches against a curated set beat a fuzzy geo-lookup for
# "Italy" vs "Italian" (the regex boundary handles the difference).
# ``Sicily`` etc. are deliberately excluded: they're regions, not
# countries, and including them caused "Sicily" to wrongly match
# before "Italy" in the Beccaro paper.
_COUNTRIES = (
    "Italy",
    "Japan",
    "China",
    "Turkey",
    "Greece",
    "Oman",
    "New Zealand",
    "Australia",
    "Austria",
    "France",
    "Germany",
    "Spain",
    "Portugal",
    "Swiss",
    "Switzerland",
    "Russia",
    "Canada",
    "USA",
    "United States",
    "United Kingdom",  # Phase 3B 2026-08-19 — added for radiolarian papers from Scotland/England/Wales
    "Mexico",
    "Argentina",
    "Chile",
    "Brazil",
    "India",
    "Pakistan",
    "Philippines",
    "Indonesia",
    "Iran",
    "Iraq",
    "Saudi Arabia",
    "South Africa",
    "Egypt",
    "Tunisia",
    "Morocco",
    "Algeria",
    "Norway",
    "Sweden",
    "Finland",
    "Denmark",
    "Poland",
    "Czech Republic",
    "Hungary",
    "Romania",
    "Bulgaria",
    "Slovenia",  # Phase 3B 2026-08-19 — added (Tethyan radiolarian localities)
    "Croatia",  # Phase 3B 2026-08-19 — added (Dinaric / Adriatic papers)
    "Cyprus",
    "Tibet",  # Phase 3B 2026-08-19 — added (common in Chinese radiolarian papers)
)

# Round 21: country centroid fallback table. When a paper mentions
# only a country name (e.g. "Greece", "Tunisia") without explicit
# coordinates, the older pipeline returned ``modern_latitude=None``
# because ``_extract_first_coord`` requires hemisphere or degree
# symbol. We now look up the country centroid as a low-confidence
# fallback. Centroid coordinates are approximate (a single point
# representing the country), so they're tagged with
# ``confidence=0.3`` and ``coordinate_source="country_centroid"`` so
# the operator can tell centroid-derived coords from regex-derived
# ones.
#
# This is intentionally a SHORT list — only countries that appear in
# radiolarian papers. For countries NOT in this table the older
# behaviour (None coords) applies. A future round could swap this
# for a GeoNames / OpenStreetMap gazetteer lookup.
_COUNTRY_CENTROIDS: dict[str, tuple[float, float]] = {
    "Italy": (41.5, 12.5),
    "Japan": (36.0, 138.0),
    "China": (35.0, 105.0),
    "Turkey": (39.0, 35.0),
    "Greece": (39.0, 22.0),
    "Oman": (21.0, 57.0),
    "New Zealand": (-41.0, 174.0),
    "Australia": (-25.0, 133.0),
    "Austria": (47.5, 14.5),
    "France": (46.0, 2.0),
    "Germany": (51.0, 9.0),
    "Spain": (40.0, -4.0),
    "Portugal": (39.5, -8.0),
    "Switzerland": (46.8, 8.2),
    "Russia": (60.0, 100.0),
    "Canada": (60.0, -95.0),
    "USA": (40.0, -100.0),
    "United States": (40.0, -100.0),
    "United Kingdom": (54.0, -2.0),  # Phase 3B 2026-08-19 — UK centroid
    "Mexico": (23.0, -102.0),
    "Argentina": (-34.0, -64.0),
    "Chile": (-35.0, -71.0),
    "Brazil": (-14.0, -51.0),
    "India": (20.0, 77.0),
    "Pakistan": (30.0, 70.0),
    "Philippines": (13.0, 122.0),
    "Indonesia": (-0.8, 113.0),
    "Iran": (32.0, 53.0),
    "Iraq": (33.0, 44.0),
    "Saudi Arabia": (25.0, 45.0),
    "South Africa": (-29.0, 24.0),
    "Egypt": (27.0, 30.0),
    "Tunisia": (33.5, 9.0),
    "Morocco": (32.0, -5.0),
    "Algeria": (28.0, 1.0),
    "Norway": (62.0, 10.0),
    "Sweden": (60.0, 15.0),
    "Finland": (64.0, 26.0),
    "Denmark": (56.0, 10.0),
    "Poland": (52.0, 19.0),
    "Czech Republic": (49.7, 15.5),
    "Hungary": (47.0, 19.5),
    "Romania": (46.0, 25.0),
    "Bulgaria": (43.0, 25.0),
    "Slovenia": (46.15, 14.995),  # Phase 3B 2026-08-19 — Slovenia centroid
    "Croatia": (45.1, 16.0),  # Phase 3B 2026-08-19 — Croatia centroid
    "Cyprus": (35.0, 33.0),
    "Tibet": (29.0, 88.0),  # Phase 3B 2026-08-19 — Tibet (Xizang) centroid
}
# Region -> country override. Lets "Western Sicily" or "Sicilian
# sections" map to "Italy" without listing Sicily (a region, not a
# country) in the main country list. Add new region->country pairs
# here when papers consistently use a regional name.
_REGION_TO_COUNTRY = (
    ("sicily", "Italy"),
    ("sicilian", "Italy"),
    ("tuscany", "Italy"),
    ("sardinia", "Italy"),
    ("calabria", "Italy"),
    ("andalusia", "Spain"),
    ("bohemia", "Czech Republic"),
    ("scotland", "United Kingdom"),
    ("england", "United Kingdom"),
    ("wales", "United Kingdom"),
    ("hokkaido", "Japan"),
    ("honshu", "Japan"),
    ("shikoku", "Japan"),
    ("kyushu", "Japan"),
)
_COUNTRY_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COUNTRIES) + r")\b")

# Modern vs paleo coordinate heuristic. A "paleo" coordinate appears
# in a sentence that frames it as the position AT DEPOSITION TIME
# (e.g. "the basin was located at 23°S, 47°W in the Late Triassic").
# A "modern" coordinate appears in a present-day framing ("today
# the locality is at 38°N, 14°E"). Keywords that flip the assignment.
_PALEO_KEYWORDS = QUALIFIED_PALEO_KEYWORDS
_MODERN_KEYWORDS = (
    "today",
    "present-day",
    "present day",
    "currently",
    "now ",
    "modern coordinates",
    "modern position",
    "modern locality",
)


def _strip_leading_article(name: str | None) -> str | None:
    """Strip leading English articles ("The ", "A ", "An ") from a
    stratigraphic unit name so "The Lower Member" becomes "Lower
    Member". Returns the original value if ``None``.
    """
    if not name:
        return name
    for art in ("The ", "the ", "A ", "a ", "An ", "an "):
        if name.startswith(art):
            return name[len(art) :]
    return name


# Phase 62 Plan 5 (Bug 5.5): stopword prefixes the article-strip
# helper above does NOT handle. Real formation/group/member names
# never begin with these; a match that does is almost always the
# regex catching a sentence-spanning phrase ("In Group we infer
# age" → "In Group") rather than a real unit name. Used by
# ``_formation_name_ok`` to reject the match.
_FORMATION_STOPWORD_PREFIXES = (
    "the ",
    "The ",
    "a ",
    "A ",
    "an ",
    "An ",
    "of ",
    "Of ",
    "in ",
    "In ",
    "and ",
    "And ",
    "from ",
    "From ",
    "near ",
    "Near ",
    "by ",
    "By ",
)


def _starts_with_stopword(name: str | None) -> bool:
    """Return True if ``name`` (after the trailing formation/group/member
    keyword has been stripped) begins with a stopword prefix.

    Checks both forms:
      * ``"In " + space`` — the prefix is followed by other words.
      * ``"In"`` alone — the prefix is the entire stripped name
        (e.g. "In Group" stripped → "In").
    """
    if not name:
        return False
    # Match with trailing space (multi-word name starting with a
    # stopword: "In Sicanian Group" stripped → "In Sicanian").
    if any(name.startswith(p) for p in _compat._FORMATION_STOPWORD_PREFIXES):
        return True
    # Match when the entire stripped name IS the stopword.
    first_word = name.split(" ", 1)[0].lower()
    stopwords = {p.strip().lower() for p in _compat._FORMATION_STOPWORD_PREFIXES}
    return first_word in stopwords


# Audit 2026-08-01 (Bug M5): pre-compile keyword matchers with word
# boundaries so e.g. "paleogeneously" does not match the bare
# substring "paleogene", and "subpaleogene" / "concurrently" don't
# silently flip the classification. The previous bare-substring
# ``kw in ctx`` produced false positives whenever a keyword was
# embedded inside a longer word (adverbs, prefixes, multi-word
# compounds). The trailing space that some keywords already carry
# (e.g. "during the ") keeps the regex matching phrase-end; the
# surrounding ``\b`` keeps compound-NEIGHBOUR words like
# "Neogene-bearing" or "paleogene-rich" (still legitimate
# matches) but rejects "paleogeneously" / "subpaleogene".
_PALEO_KEYWORDS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _PALEO_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_MODERN_KEYWORDS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _MODERN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
