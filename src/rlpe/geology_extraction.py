from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from .biozone_patterns import RANGE_DASH, SAME_LINE_JOIN, SAME_LINE_WORD_GAP
from .geo_coords import parse_coordinate

logger = logging.getLogger(__name__)


def _age_classification_has_name(classification: Any) -> bool:
    """Return whether a classifier result carries a usable age name."""
    return bool(
        classification.period
        or classification.epoch
        or classification.age
        or classification.rank == "range"
    )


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
_PALEO_KEYWORDS = (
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
    # Phase 62 Plan 5 (Bug 5.15): era + epoch names. The original
    # list covered periods only, so a sentence framed "in the
    # Eocene" / "in the Mesozoic" was mis-classified as modern.
    # Both "in the X" and bare "X" framings are covered — real
    # sentences use both forms interchangeably.
    "in mesozoic",
    "in the mesozoic",
    "in cenozoic",
    "in the cenozoic",
    "in paleozoic",
    "in the paleozoic",
    "in paleogene",
    "in the paleogene",
    "in neogene",
    "in the neogene",
    "in eocene",
    "in the eocene",
    "in oligocene",
    "in the oligocene",
    "in miocene",
    "in the miocene",
    "in pliocene",
    "in the pliocene",
    "in pleistocene",
    "in the pleistocene",
)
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
    if any(name.startswith(p) for p in _FORMATION_STOPWORD_PREFIXES):
        return True
    # Match when the entire stripped name IS the stopword.
    first_word = name.split(" ", 1)[0].lower()
    stopwords = {p.strip().lower() for p in _FORMATION_STOPWORD_PREFIXES}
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


def _classify_coordinate_age(text: str, match_start: int, match_end: int) -> str | None:
    """Return ``"paleo"``, ``"modern"``, or ``None`` based on
    keywords within ~400 chars BEFORE OR AFTER the coordinate
    match (line-level scan of the lines overlapping the windows).

    Audit 2026-08-01 (Bug M4 / M5):
      * Window widened from 120 to 400 chars so an age label
        in the plate header (often 200+ chars before the
        coordinate) is still detected.
      * Line-level scan (split on ``\n``) so headers like
        "Tertiary" or "Pleistocene" are searched regardless of
        position within the 400-char window.
      * When neither paleo nor modern keyword appears, returns
        ``None`` instead of silently defaulting to ``"modern"``.
        A wrong default would cause paleo-reconstruction to
        seed off modern coordinates, producing meaningless
        paleo maps. Downstream callers leave both
        ``modern_latitude`` and ``paleo_latitude`` unset in
        the ambiguous case.
      * Keyword matching uses pre-compiled word-boundary
        regexes so ``paleogeneously`` / ``subpaleogene``
        don't match the bare substring ``paleogene``.

    Audit 2026-08-19 (Phase 3D Bug M4): the previous version
    only looked at the 400 chars BEFORE the coord. Real captions
    frequently put the age AFTER the coord — e.g. "at 38°N, 14°E
    during the Late Triassic" or "Locality 35.7 N, 110.3 E
    (Middle Jurassic)" — so the post-coord tail is now also
    scanned with the same 400-char window + line-level split.
    Both windows are checked; paleo from either side wins.
    """
    before = text[max(0, match_start - 400) : match_start]
    after = text[match_end : min(len(text), match_end + 400)]
    # Line-level scan: search each line separately so header lines
    # like "Tertiary" or "Pleistocene" are searchable regardless of
    # their position within the 400-char window. Phase 3D
    # (audit 2026-08-19 Bug M4): both the BEFORE window and the
    # AFTER window are scanned so an age label sitting AFTER the
    # coord ("at 38°N, 14°E during the Late Triassic") is
    # detected.
    #
    # 2026-10-25 (round-6 P3): paleo wins REGARDLESS of line order —
    # the previous single pass returned the FIRST keyword hit, so a
    # modern keyword early in the window ("present-day coordinates
    # ... reconstructed to Middle Jurassic positions") beat a paleo
    # keyword on a later line, contradicting the docstring.
    lines = (before + "\n" + after).split("\n")
    if any(_PALEO_KEYWORDS_RE.search(line) for line in lines):
        return "paleo"
    if any(_MODERN_KEYWORDS_RE.search(line) for line in lines):
        return "modern"
    # Neither keyword found — return None so the caller can flag
    # the record for manual review rather than silently classifying
    # as "modern" (which would feed modern coords into a paleo
    # reconstruction seed).
    return None


@dataclass(slots=True)
class GeologyRecord:
    age: str | None = None  # period name (e.g. "Permian")
    chronostratigraphy: str | None = None  # most specific stage (e.g. "Changhsingian")
    chronostratigraphy_rank: str | None = None  # "period" | "epoch" | "age"
    # Numeric Ma bounds (top = younger, base = older; ICS convention).
    # Populated from AgeClassification.ma_top / ma_base / ma_mid which
    # is itself derived from the matched ICS row. Until this commit
    # these fields were always None because the producer chain dropped
    # the Ma values; the converter faithfully read them, so wiring
    # this up at the source end of the chain lights them up in the
    # exported GeologyLinkRecord / GeologyContextRecord automatically.
    ma_top: float | None = None
    ma_base: float | None = None
    ma_mid: float | None = None
    formation: str | None = None
    # Round 18 audit: split the formation regex output so a paper
    # that mentions all three ranks (Group → Formation → Member)
    # emits three separate fields. Previously everything landed in
    # ``formation`` only.
    group: str | None = None
    member: str | None = None
    lithology: str | None = None  # e.g. "siliceous limestone"
    locality: str | None = None
    country: str | None = None
    biozone: str | None = None  # e.g. "N. optima Zone"
    latitude: float | None = None
    longitude: float | None = None
    # Round 18 audit: split lat/lon into modern vs paleo so the
    # converter downstream can keep them distinct. The plain
    # ``latitude``/``longitude`` keep the first coord found (which
    # is usually modern for radiolarian locality tables).
    modern_latitude: float | None = None
    modern_longitude: float | None = None
    paleo_latitude: float | None = None
    paleo_longitude: float | None = None
    section_type: str | None = None
    section_title: str | None = None
    evidence_text: str | None = None
    confidence: float = 0.0
    # Round 21: how the coordinate was derived. Empty for regex-
    # extracted coords (the default path), ``"country_centroid"``
    # when the country-centroid fallback table supplied the
    # latitude/longitude. The ``converters`` path doesn't currently
    # surface this field, but it's available for downstream
    # inspection (e.g. UI badge "derived from country centroid").
    coord_source: str = ""
    # Round 24: environment / geochem proxies. See the schema
    # docstrings for the field semantics. Populated by
    # ``extract_geology_from_sections`` from the curated
    # vocabularies.
    paleoenvironment: str | None = None
    redox: str | None = None
    chemostrat: str | None = None
    facies: str | None = None
    # 2026-10-24 (scientific review): a coordinate accepted with a
    # hemisphere letter on only ONE component (or an explicit minus on
    # one) silently defaults the other component to N/E. True means the
    # sign of at least one component was ASSUMED, not stated — southern-
    # hemisphere sites written without "S" land in the northern ocean
    # and the flag is the only way a consumer can catch it.
    hemisphere_assumed: bool = False
    # 2026-10-24 (scientific review): the scalar ``locality`` keeps the
    # FIRST match (contract unchanged); ``localities_all`` carries every
    # locality keyword match in the section so secondary localities are
    # no longer silently dropped (a section naming three localities
    # previously lost two with no diagnostic).
    localities_all: list[str] | None = None

    def has_geology_content(self) -> bool:
        """True if the record carries at least one substantive geology
        field. Used to drop records that are all-None except for
        bookkeeping fields (section_title / evidence_text) — those are
        noise, not geology links (audit 2026-07-31)."""
        return any(
            v not in (None, "", [])
            for v in (
                self.age,
                self.chronostratigraphy,
                self.ma_top,
                self.ma_base,
                self.ma_mid,
                self.formation,
                self.group,
                self.member,
                self.lithology,
                self.locality,
                self.country,
                self.biozone,
                self.latitude,
                self.longitude,
                self.paleoenvironment,
                self.redox,
                self.chemostrat,
                self.facies,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# "M.", "M.S", "M.S." — dotted initials, with or without spaces between.
_AUTHOR_INITIALS_TOKEN_RE = re.compile(r"^[A-Z](?:\.[A-Z])*\.?$")


def _is_author_line_title(title: str) -> bool:
    """True when *title* looks like an author/affiliation line rather
    than a section heading.

    Observed artifact (afanasieva2020c): OD promoted the byline
    ``"M. S. Afanasieva*"`` to a section; its text yielded
    ``locality="Isakova"`` (a cited author) plus the Russia
    country-centroid coordinate — a fabricated locality at the centre
    of a continent. Multi-signal and conservative: dotted-initial
    leading tokens, or a footnote marker on a name-shaped line. Real
    section headings ("Kondurovka Section", "Geological Setting",
    "Materials and Methods") never match. Long titles are exempt
    (bylines are short).
    """
    t = (title or "").strip()
    if not t or len(t) > 80:
        return False
    has_footnote = t.rstrip().endswith(("*", "†"))
    tokens = t.rstrip("*† .,").split()
    if len(tokens) < 2:
        return False
    leading_initials = sum(1 for tok in tokens[:-1] if _AUTHOR_INITIALS_TOKEN_RE.match(tok))
    surname_shaped = re.fullmatch(r"[A-Z][a-z]{2,}", tokens[-1]) is not None
    if leading_initials >= 1 and surname_shaped:
        return True
    if has_footnote and len(tokens) == 2 and all(tok.isalpha() for tok in tokens):
        # "Corresponding author*" style footnote lines — the footnote
        # marker is the discriminating signal (real section headings
        # do not end in author-footnote asterisks).
        return True
    return False


def extract_geology_from_sections(sections: list[dict[str, str]]) -> list[GeologyRecord]:
    out: list[GeologyRecord] = []
    # Lazy import to avoid circular
    try:
        from .stratigraphy import classify_age_string, find_ages_in_text
    except Exception:
        find_ages_in_text = None
        classify_age_string = None
    for sec in sections:
        text = sec.get("text", "")
        if not text:
            continue
        # Round 20: skip references / bibliography sections entirely.
        # Citation paragraphs mention formation names, countries, and
        # localities as part of bibliographic titles — they are
        # NOT geology facts of THIS paper. The Danelian 2006 paper
        # leak (country=Japan, formation="Fonzaso Formation") was
        # traced to a Beccaro 2002 reference being extracted as if
        # it were Danelian's own geology. References must be
        # filtered out at this point so no downstream code can
        # confuse them with the paper's actual stratigraphy.
        sec_type = (sec.get("section_type") or "").lower()
        sec_title = (sec.get("title") or "").lower()
        if sec_type == "references" or any(
            kw in sec_title for kw in ("reference", "bibliograph", "cited work", "literature cited")
        ):
            logger.debug(
                "Skipping section %r (type=%r): bibliography / references section "
                "cannot be a source of geology facts",
                sec.get("title"),
                sec_type,
            )
            continue
        # 2026-09-12 (locality quality): author-line-shaped sections.
        # OD turns heading-like lines into sections; an author/affiliation
        # line ("M. S. Afanasieva*") became a section whose text yielded
        # locality="Isakova" (a cited author) + the Russia country
        # centroid (60N/100E, conf 0.3) — a fabricated "locality" at the
        # centre of a continent. Author-shaped titles (dotted-initial
        # patterns, trailing affiliation markers) carry no geology facts
        # of THIS paper.
        if _is_author_line_title(sec.get("title") or ""):
            logger.debug(
                "Skipping section %r: author/affiliation line, not a geology source",
                sec.get("title"),
            )
            continue
        # Round 20: validate each AGE_PATTERN match against the ICS
        # stratigraphy lexicon. The raw regex would match anything
        # that looks like "Late <Capitalized>" or a period name; in
        # real text, phrases like "lower part of the section",
        # "upper reaches of the formation", or "Late effects of
        # diagenesis" all match the first alternative and were
        # leaking into the ``age`` column of GeologyLinkRecord. We
        # classify each match through ``classify_age_string`` and
        # keep only those that the lexicon recognises (confidence
        # > 0). Empty / unrecognised ages are dropped, not stored
        # as literal strings — geologists cannot interpret
        # ``age="lower part"`` meaningfully.
        age_matches: list[tuple[int, str]] = []
        valid_range_spans: list[tuple[int, int]] = []
        if classify_age_string is not None:
            for m in _AGE_RANGE_PATTERN.finditer(text):
                raw = m.group(0).strip()
                cls = classify_age_string(raw)
                if cls.confidence > 0 and cls.rank == "range":
                    age_matches.append((m.start(), raw))
                    valid_range_spans.append(m.span())
        for m in AGE_PATTERN.finditer(text):
            if any(start <= m.start() and m.end() <= end for start, end in valid_range_spans):
                continue
            age_matches.append((m.start(), m.group(0).strip()))
        raw_age_matches = [raw for _, raw in sorted(age_matches, key=lambda item: item[0])]
        if classify_age_string is not None:
            ages: list[str] = []
            for raw in raw_age_matches:
                cls = classify_age_string(raw)
                if cls.confidence > 0 and _age_classification_has_name(cls):
                    ages.append(raw)
                else:
                    logger.debug(
                        "AGE_PATTERN matched %r but stratigraphy lexicon "
                        "rejected it (confidence=%.2f); dropping",
                        raw,
                        cls.confidence,
                    )
        else:
            ages = raw_age_matches
        # Round 20: filter locality matches against the stratigraphy
        # lexicon. ``LOCALITY_PATTERN`` (e.g. ``from <Capitalized>``)
        # over-matches when the preposition "from" / "in" / "at"
        # precedes a known stratigraphic term. The Bandini 2006
        # SPECIES LIST section starts with "Acaeniotyle ... from
        # Upper Cretaceous formations" — the phrase "from Upper
        # Cretaceous" was captured as locality=``"Upper Cretaceous"``
        # even though it's a stratigraphic age, not a place. We
        # reject any locality that the ICS lexicon recognises as a
        # real period / epoch / age.
        locs: list[str] = []
        for _loc_m in LOCALITY_PATTERN.finditer(text):
            loc = _loc_m.group(1).strip(" .,;")
            if classify_age_string is not None:
                cls = classify_age_string(loc)
                if cls.confidence > 0 and (cls.period or cls.epoch or cls.age):
                    logger.debug(
                        "LOCALITY_PATTERN matched %r but stratigraphy "
                        "lexicon recognised it as %s; treating as age, "
                        "not locality",
                        loc,
                        cls.rank,
                    )
                    continue
            # 2026-10-24 (live validation, Tekin 2020): a locality
            # candidate immediately followed by an author-year citation
            # ("… kennecottense Carter, 1993, …") is an AUTHOR NAME, not
            # a place — the ICZN authorship tail is unambiguous evidence.
            # Same false-positive class as the "Isakova" byline case
            # (audit 2026-07-31) but inside running text.
            _tail = text[_loc_m.end() : _loc_m.end() + 16]
            # 2026-10-24 (self-review hardening): the year must be
            # introduced by punctuation (comma / semicolon / colon /
            # opening paren) — an ICZN authorship tail is always
            # punctuated ("Carter, 1993", "Carter (1993)"). A bare
            # space means the number is something else and must NOT
            # reject the locality. Year span 1800-2049.
            if re.match(r"\s*(?:[,;:]|\()\s*\(?(?:1[89]\d{2}|20[0-4]\d)\b", _tail):
                logger.debug(
                    "LOCALITY_PATTERN matched %r but it is followed by an "
                    "author-year citation; rejecting as author name",
                    loc,
                )
                continue
            locs.append(loc)

        # Round 18: split the formation regex into rank-specific
        # matches so a single text span yields separate
        # ``group`` / ``formation`` / ``member`` fields instead of
        # collapsing all three into ``formation``. The legacy greedy
        # FORMATION_PATTERN was retired — it matched across sentence
        # boundaries (e.g. "The Sicanian Group contains the Lower
        # Member which is siliceous limestone" swallowed the whole
        # sentence as ``formation``).
        #
        # Round 20 hardening: post-filter to drop any match whose
        # name prefix contains digits. The regex uses
        # ``[A-Z][A-Za-z\-]{0,30}?`` which can absorb tokens like
        # "19" / "20" in page references or sample IDs
        # ("Karnezeika-19 Formation", "Bed 5 Formation"). Real
        # formation names never start with a digit in the first
        # capitalised token, so a digit anywhere in the prefix is a
        # strong signal that the match is misaligned with the
        # "Formation/Fm." keyword that follows.
        def _formation_name_ok(name: str) -> bool:
            # Strip the trailing "Formation"/"Fm." and check the
            # remaining name. The trailing keyword is removed first
            # so its presence doesn't pollute the digit check.
            stripped = name
            for kw in ("Formation", "Fm.", "Group", "Gp.", "Member", "Mb."):
                if stripped.endswith(kw):
                    stripped = stripped[: -len(kw)].rstrip()
                    break
            # Phase 62 Plan 5 (Bug 5.5): reject stopword prefixes
            # (The, A, An, Of, In, And, From, Near, By). Real
            # formation/group/member names never begin with these;
            # a match that does is almost always the regex catching
            # a sentence-spanning phrase.
            if _starts_with_stopword(stripped):
                return False
            return not any(ch.isdigit() for ch in stripped)

        groups = [
            m.group(1).strip() for m in _GROUP_RE.finditer(text) if _formation_name_ok(m.group(1))
        ]
        formations = [
            m.group(1).strip()
            for m in _FORMATION_RE.finditer(text)
            if _formation_name_ok(m.group(1))
        ]
        members = [
            m.group(1).strip() for m in _MEMBER_RE.finditer(text) if _formation_name_ok(m.group(1))
        ]
        # ``forms`` is only used as a "did we find ANY formation
        # keyword at all" gate in the skip-check below. We use the
        # union of the three rank lists so we don't drop records that
        # only mentioned "Group" or "Member".
        forms = formations or groups or members
        # Lithology: pick the first match (dedup case-insensitive).
        lithology = None
        seen_litho: set[str] = set()
        for m in LITHOLOGY_PATTERN.finditer(text):
            lit = m.group(0).strip()
            # Round 23 fix: rename ``key`` → ``lit_key`` so mypy can
            # disambiguate from the later ``key`` tuple used for
            # ``rec not in out`` dedup. The previous name shadowed
            # the outer-scope tuple and tripped the
            # ``assignment has type tuple / variable has type str``
            # error on line 622.
            lit_key = lit.lower()
            if lit_key in seen_litho:
                continue
            seen_litho.add(lit_key)
            lithology = lit
            break
        # Biozone: pick first match
        bio_match = _BIOZONE_RE.search(text)
        biozone = bio_match.group(0).strip() if bio_match else None
        # Round 24: paleoenvironment / redox / chemostrat / facies
        # proxies. Each is matched case-insensitive whole-word.
        # First match wins (the operator cares about the dominant
        # signal, not every mention). All four are optional — the
        # section is not penalised for missing these.
        paleoenv_match = PALEOENV_PATTERN.search(text)
        paleoenvironment = paleoenv_match.group(0).strip() if paleoenv_match else None
        redox_match = REDOX_PATTERN.search(text)
        redox = redox_match.group(0).strip() if redox_match else None
        chemostrat_match = CHEMOSTRAT_PATTERN.search(text)
        chemostrat = chemostrat_match.group(0).strip() if chemostrat_match else None
        facies_match = FACIES_PATTERN.search(text)
        facies = facies_match.group(0).strip() if facies_match else None
        # Round 25: isotope values (δ13C / δ18O / 87Sr/86Sr / TOC
        # / Hg). The user audit specifically called out "geochem
        # values" as a missing data point for P/T boundary
        # research. We capture the FIRST match per section and
        # append it to evidence_text so the operator can see the
        # exact value without re-parsing the paper.
        iso_match = _ISOTOPE_PATTERN.search(text)
        isotope_value = iso_match.group(0).strip() if iso_match else None
        # Country: search anywhere in the section text. Order
        # matters only when a paper names both a country and a
        # sub-region locality — we keep the first match in the text.
        country_match = _COUNTRY_RE.search(text)
        country = country_match.group(1) if country_match else None
        # Round 18: if a region name (e.g. "Sicily") is mentioned
        # but no country, fall back to the region->country override
        # table so the operator still gets a country on a Sicily /
        # Tuscany / Bohemia paper. The check is whole-word and
        # case-insensitive on the lowercased text.
        if country is None:
            text_l = text.lower()
            for region, fallback_country in _REGION_TO_COUNTRY:
                # 2026-09-17 (geology review): \b regex — the padded-
                # substring check missed sentence-final mentions
                # ("…western Sicily." has no trailing space).
                if re.search(rf"\b{re.escape(region)}\b", text_l):
                    country = fallback_country
                    break

        # Stratigraphy enrichment — resolve chronostratigraphy + Ma from the
        # SAME age mention that becomes the record's ``age`` field.
        # 2026-09-15 (field-consistency): the previous "most specific mention
        # anywhere in the section" heuristic let a stage-rank mention from one
        # sentence ("Campanian–Maastrichtian" in a Fig. 1 map legend) outrank
        # the section headline age ("upper Albian radiolarians"), baking
        # contradictions like age="upper Albian" + chronostratigraphy=
        # "Maastrichtian" + ma 66–72.1 into a SINGLE record. When the AGE regex
        # already produced hits, chrono/Ma are now classified from ages[0];
        # the whole-text scan only runs when no AGE mention exists.
        chrono = None
        chrono_rank = None
        ma_top = ma_base = ma_mid = None
        if find_ages_in_text is not None and classify_age_string is not None:
            try:
                cls_list = find_ages_in_text(text)
                if ages:
                    best = classify_age_string(ages[0])
                    if best.confidence <= 0:
                        best = None
                    elif best.rank == "period":
                        # AGE_PATTERN sees the parent period first in text
                        # such as "Permian Cisuralian". Promote only a
                        # same-parent middle-rank division; unrelated ages
                        # elsewhere in the section must not override it.
                        specific = [
                            c
                            for c in cls_list
                            if c.confidence > 0
                            and c.rank in {"series", "subsystem"}
                            and c.period == best.period
                        ]
                        if specific:
                            best = max(specific, key=lambda c: c.confidence)
                            ages[0] = best.raw
                else:
                    # Pick the most specific one. Series/subsystem are
                    # middle-rank divisions just like epochs and must not
                    # lose to their parent period.
                    rank_order = {
                        "age": 3,
                        "epoch": 2,
                        "series": 2,
                        "subsystem": 2,
                        "period": 1,
                    }
                    best = max(
                        [c for c in cls_list if c.confidence > 0],
                        key=lambda c: rank_order.get(c.rank or "", 0),
                        default=None,
                    )
                if best is not None:
                    # audit 2026-07-31: ``best.age or best.period``
                    # downgraded epoch-level hits to their parent
                    # period — "Miocene radiolarians from Cyprus"
                    # produced chronostratigraphy="Neogene"
                    # (rank="epoch"). Keep the most specific name for
                    # every rank; the rank field tells consumers the
                    # resolution.
                    chrono = (
                        best.raw
                        if best.rank == "range"
                        else (best.age or best.epoch or best.period)
                    )
                    chrono_rank = best.rank
                    # Carry numeric Ma values from the matched ICS row.
                    # These flow through to_dict() -> converters and
                    # reach the published GeologyLinkRecord.ma_* fields.
                    ma_top = best.ma_top
                    ma_base = best.ma_base
                    ma_mid = best.ma_mid
            except Exception:
                # 2026-10-24 (code audit): a resolver crash here silently
                # dropped ma_top/ma_base/ma_mid from published
                # GeologyLinkRecord rows — consumers cannot distinguish
                # "the paper gives no numeric ages" from "the resolver
                # died". Surface it.
                logger.warning(
                    "Chrono rank resolution failed; ma_top/ma_base/ma_mid will be missing for text: %r",
                    (text or "")[:120],
                    exc_info=True,
                )
        # Coordinate parsing. ``_extract_first_coord`` already validates
        # the latitude/longitude ranges (rejects e.g. lat=200, lon=400)
        # and applies hemisphere flips. The previous code re-ran the
        # regex and overwrote lat/lon with values that BYPASSED the
        # range check, which let invalid coordinates leak into
        # GeologyRecord.latitude/longitude.
        lat, lon, coord_start, coord_end, coord_hemisphere_assumed = _extract_first_coord(text)
        # 2026-09-15 (honest coordinates): the country-centroid fallback
        # (Russia → 60,100; Cyprus → 35,33) emitted national centre points as
        # if they were section coordinates — unusable and misleading for
        # palaeogeographic analysis (external review 2026-09-15 flagged 6
        # papers where every row carried Russia's centroid). The fallback now
        # leaves lat/lon empty; the section's country is still recorded and
        # ``coord_source`` stays empty so consumers can distinguish "no
        # coordinates in source" from real extracted coordinates.
        centroid_source = ""
        # Round 18: classify the coordinate as paleo vs modern based
        # on surrounding keywords ("at deposition time" → paleo,
        # "today / present-day" → modern). Without this, both
        # modern_latitude and paleo_latitude hold the same value
        # and the user can't tell which is which.
        if lat is not None and lon is not None:
            if coord_start is not None and coord_end is not None:
                coord_age = _classify_coordinate_age(text, coord_start, coord_end)
            else:
                coord_age = "modern"
        else:
            coord_age = "modern"

        if (
            not ages
            and not forms
            and not locs
            and chrono is None
            and lat is None
            and not groups
            and not formations
            and not members
            and lithology is None
            and biozone is None
            and country is None
            # Round 24+25: also pass the skip-check if the new
            # proxies are populated. Otherwise a record with ONLY
            # chemostrat / paleoenvironment / redox / facies would
            # be silently dropped. The proxies are the entire point
            # of the new extraction so a record with no other
            # fields but a useful proxy is still valuable.
            and paleoenvironment is None
            and redox is None
            and chemostrat is None
            and facies is None
        ):
            continue

        # 以句子级片段做证据，先走规则抽取。
        # If we have chrono from stratigraphy, use that as age.
        primary_age = chrono if chrono else (ages[0] if ages else None)
        for age in ages or [None]:
            # 2026-10-25 (round-6 P1): every record used to share the
            # FIRST age mention's chronostratigraphy + Ma — "Triassic
            # and Jurassic" emitted a row with age='Jurassic' +
            # chrono='Triassic' + ma 201.4–251.9, internally
            # contradictory and unflagged. Each record now classifies
            # its OWN age; when that age does not classify, the shared
            # first-mention values stay ONLY for the record that owns
            # them (ages[0]) — other records get honest blanks.
            rec_chrono, rec_chrono_rank = chrono, chrono_rank
            rec_ma_top, rec_ma_base, rec_ma_mid = ma_top, ma_base, ma_mid
            if ages and age and age != ages[0] and classify_age_string is not None:
                best_i = classify_age_string(age)
                if best_i is not None and best_i.confidence > 0:
                    rec_chrono = (
                        best_i.raw
                        if best_i.rank == "range"
                        else (best_i.age or best_i.epoch or best_i.period)
                    )
                    rec_chrono_rank = best_i.rank
                    rec_ma_top = best_i.ma_top
                    rec_ma_base = best_i.ma_base
                    rec_ma_mid = best_i.ma_mid
                else:
                    rec_chrono = rec_chrono_rank = None
                    rec_ma_top = rec_ma_base = rec_ma_mid = None
            rec = GeologyRecord(
                age=age or primary_age,
                chronostratigraphy=rec_chrono,
                chronostratigraphy_rank=rec_chrono_rank,
                ma_top=rec_ma_top,
                ma_base=rec_ma_base,
                ma_mid=rec_ma_mid,
                group=_strip_leading_article(groups[0]) if groups else None,
                formation=_strip_leading_article(formations[0]) if formations else None,
                member=_strip_leading_article(members[0]) if members else None,
                lithology=lithology,
                # Round 24: environment / geochem proxies.
                paleoenvironment=paleoenvironment,
                redox=redox,
                chemostrat=chemostrat,
                facies=facies,
                locality=locs[0] if locs else None,
                # 2026-10-24: every locality keyword match, not just the
                # first — a section naming three localities previously
                # lost two with no diagnostic.
                localities_all=list(locs) if len(locs or []) > 1 else None,
                country=country,
                biozone=biozone,
                latitude=lat,
                longitude=lon,
                # 2026-10-24: sign-assumed coordinate flag (see
                # geo_coords._hemisphere_assumed).
                hemisphere_assumed=bool(coord_hemisphere_assumed),
                modern_latitude=lat if coord_age == "modern" else None,
                modern_longitude=lon if coord_age == "modern" else None,
                paleo_latitude=lat if coord_age == "paleo" else None,
                paleo_longitude=lon if coord_age == "paleo" else None,
                section_type=sec.get("section_type"),
                section_title=sec.get("title"),
                # Round 25: append the captured isotope value to
                # the evidence text so the operator can see
                # "δ13C = -3.2 ‰" without re-parsing the paper.
                # Truncated to 600 chars (2026-10-24 audit: the
                # previous 300-char cap often cut the verbatim
                # locality/age sentence off before it started,
                # defeating the evidence purpose).
                evidence_text=(
                    (text + (f"  [isotope: {isotope_value}]" if isotope_value else ""))[:600]
                ),
                # Round 21: country-centroid fallback coords are
                # tagged with lower confidence (0.3) so the
                # downstream UI / consumers can distinguish them
                # from regex-extracted coords. Regex-extracted
                # values stay at 0.7 / 0.55.
                confidence=0.3 if centroid_source else (0.7 if rec_chrono else 0.55),
                coord_source=centroid_source,
            )
            out.append(rec)
        # If no ages were found but chrono was, still emit a record.
        # Build the dedup key first to avoid creating a record that
        # duplicates the one already emitted by the loop above.
        if not ages and chrono:
            key = (
                primary_age,
                chrono,
                formations[0] if formations else None,
                locs[0] if locs else None,
                sec.get("title"),
            )
            existing_keys = {
                (r.age, r.chronostratigraphy, r.formation, r.locality, r.section_title) for r in out
            }
            if key not in existing_keys:
                rec = GeologyRecord(
                    age=primary_age,
                    chronostratigraphy=chrono,
                    chronostratigraphy_rank=chrono_rank,
                    ma_top=ma_top,
                    ma_base=ma_base,
                    ma_mid=ma_mid,
                    group=_strip_leading_article(groups[0]) if groups else None,
                    formation=_strip_leading_article(formations[0]) if formations else None,
                    member=_strip_leading_article(members[0]) if members else None,
                    lithology=lithology,
                    # Round 24: environment / geochem proxies.
                    paleoenvironment=paleoenvironment,
                    redox=redox,
                    chemostrat=chemostrat,
                    facies=facies,
                    locality=locs[0] if locs else None,
                    # 2026-10-24: keep in sync with the with-ages record
                    # construction above (secondary localities + the
                    # assumed-sign coordinate flag).
                    localities_all=list(locs) if len(locs or []) > 1 else None,
                    country=country,
                    biozone=biozone,
                    latitude=lat,
                    longitude=lon,
                    hemisphere_assumed=bool(coord_hemisphere_assumed),
                    modern_latitude=lat if coord_age == "modern" else None,
                    modern_longitude=lon if coord_age == "modern" else None,
                    paleo_latitude=lat if coord_age == "paleo" else None,
                    paleo_longitude=lon if coord_age == "paleo" else None,
                    section_type=sec.get("section_type"),
                    section_title=sec.get("title"),
                    # Round 25: append the captured isotope value to
                    # the evidence text so the operator can see
                    # "δ13C = -3.2 ‰" without re-parsing the paper.
                    # Truncated to 600 chars (2026-10-24 audit: the
                    # previous 300-char cap often cut the verbatim
                    # locality/age sentence off before it started).
                    evidence_text=(
                        (text + (f"  [isotope: {isotope_value}]" if isotope_value else ""))[:600]
                    ),
                    confidence=0.3 if centroid_source else 0.7,
                    coord_source=centroid_source,
                )
                out.append(rec)
    return dedup_geology_records(out)


def _extract_first_coord(
    text: str,
) -> tuple[float | None, float | None, int | None, int | None, bool]:
    """Best-effort coordinate extraction.

    Returns ``(lat, lon, start, end, hemisphere_assumed)`` or
    ``(None, None, None, None, False)``.  ``start`` and ``end`` are the
    character offsets of the matched coordinate in ``text`` so callers
    can pass them directly to ``_classify_coordinate_age`` without
    re-searching.  ``hemisphere_assumed`` is True when the hemisphere
    was inferred from context rather than an explicit N/S/E/W letter or
    sign (audit 2026-10-24).

    Audit 2026-08-16 (Plan B): previously this function held its own
    ``COORDINATE_PATTERN`` regex inline (lines 39-41) that duplicated
    the DMS + decimal-degrees parsing already implemented in
    ``rlpe.geo_coords.parse_coordinate``. The two paths had
    already drifted once (audit 2026-08-01 Bug C6 had to be fixed
    in both). Now we delegate to ``parse_coordinate`` and re-locate
    the match in the source text for the offset pair that
    ``_classify_coordinate_age`` expects.

    The hemisphere/degree-symbol guard (rejects bare number pairs
    like "45, 90" page numbers) is preserved by re-validating the
    raw match string from ``parse_coordinate`` — if it contains no
    hemisphere letter AND no ``°`` / OCR ``º`` character, we reject it. In
    practice this branch is rarely hit because ``parse_coordinate``
    itself requires a hemisphere letter for DMS, and decimal-degrees
    coordinates almost always include ``°`` in radiolarian papers.
    """
    if not text:
        return None, None, None, None, False
    coord = parse_coordinate(text)
    if coord is None:
        return None, None, None, None, False
    # Hemisphere/degree-symbol guard: bare decimal pairs without
    # either signal get rejected to avoid mis-parsing page numbers,
    # specimen dimensions, or figure counts. ``parse_coordinate``
    # already enforces valid ranges, but does NOT enforce this
    # specific signal requirement.
    raw = coord.raw or ""
    # Audit 2026-09-04 geo-5: the previous ``\b[NSEWnsew]\b`` regex
    # required word boundaries on BOTH sides of the hemisphere
    # letter. The standard cartographic form ``"35.7N, 110.3E"``
    # glues the letter to the digit; between ``7`` (word char) and
    # ``N`` (word char) there is no word boundary, so the regex
    # never matched and the coordinate was rejected as "no
    # hemisphere, no degree sign". The bare-space form ``"35.7 N"``
    # worked. Allow the digit-glued form by requiring only that the
    # letter NOT be surrounded by alphabetic chars (so "Northeast"
    # still doesn't count). The cartographic convention permits
    # ``5N`` glued to the digit.
    has_hemisphere = bool(re.search(r"(?<![A-Za-z])[NSEWnsew](?![A-Za-z])", raw))
    has_degree = any(sign in raw for sign in ("°", "º"))
    if not has_hemisphere and not has_degree:
        return None, None, None, None, False
    # Locate the match in the source text so callers can pass
    # ``start`` to ``_classify_coordinate_age`` for the keyword
    # look-back scan. ``text.find`` returns the first occurrence,
    # which matches the "first parseable coordinate" contract.
    start = text.find(raw)
    if start < 0:
        return None, None, None, None, False
    # 2026-10-24: 5th element — whether any component's sign was
    # assumed (no hemisphere letter / no explicit minus). See
    # ``geo_coords.Coordinate.hemisphere_assumed``.
    return (
        coord.latitude,
        coord.longitude,
        start,
        start + len(raw),
        bool(getattr(coord, "hemisphere_assumed", False)),
    )


def ages_consistent(age_a: str | None, age_b: str | None, tol_ma: float = 1.0) -> bool:
    """True when two free-form age strings can describe the same interval.

    Classifies both strings via the ICS lexicon and checks Ma-range overlap.
    Unclassifiable strings (confidence 0) are treated as consistent — the
    gate only rejects when BOTH sides resolve AND their [base, top] ranges
    are disjoint by more than ``tol_ma``. This is what lets "upper Albian"
    and "late Albian" coexist while "Upper Triassic" on an "Upper Santonian"
    caption is rejected.
    """
    if not age_a or not age_b:
        return True
    try:
        from .stratigraphy import classify_age_string as _cas
    except Exception:  # pragma: no cover - lexicon unavailable
        return True
    try:
        ca, cb = _cas(str(age_a)), _cas(str(age_b))
    except Exception:
        return True
    if ca.confidence <= 0 or cb.confidence <= 0:
        return True
    a_lo, a_hi = sorted((ca.ma_base, ca.ma_top))
    b_lo, b_hi = sorted((cb.ma_base, cb.ma_top))
    if a_lo is None or a_hi is None or b_lo is None or b_hi is None:
        return True
    # Ma intervals are [younger, older]; disjoint when one ends before the
    # other starts (allowing a small tolerance for boundary rounding).
    return (a_hi + tol_ma >= b_lo) and (b_hi + tol_ma >= a_lo)


def filter_links_consistent_with_anchor(
    links: list[dict[str, Any]] | None,
    anchor_age: str | None,
    dropped_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Drop geology links whose age contradicts the anchor age.

    Used to keep species-comparison material (``"similar to specimens from
    the Perapedhi Formation (Upper Triassic, Cyprus)"``) out of rows whose
    own plate caption states a different period. Links without an age are
    kept — only age-bearing links can contradict.

    2026-10-24 (scientific review): every conflict resolution in this
    layer used to be SILENT — a scientist reading the CSV could not see
    that a contradiction was suppressed. Pass ``dropped_out`` (a list) to
    collect the rejected links; the caller stamps them onto row metadata
    (``age_conflicts_dropped``) so the suppression is operator-visible.
    """
    out: list[dict[str, Any]] = []
    for gl in links or []:
        if isinstance(gl, dict) and not ages_consistent(gl.get("age"), anchor_age):
            if dropped_out is not None:
                dropped_out.append(gl)
            continue
        out.append(gl)
    return out


def link_species_to_geology(
    species_names: list[str],
    sections: list[dict[str, str]],
    llm_runtime: Any | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Link species to geology records.
    If llm_runtime is provided, use LLM for relation refinement; else use proximity heuristics.

    Round 20 sampling: Danelian 2006 panel 6 leaked
    country=Japan / formation="Fonzaso Formation" through this
    function. The "Systematic Palaeontology" section discusses
    individual species and frequently cites other papers' type
    localities / formations in synonymy lists — those citations
    are NOT Danelian's own geology. To prevent the leak, this
    function filters ``sections`` to only those typed as
    ``geological_setting`` (or any non-excluded type if no
    ``geological_setting`` section exists). The same filtering
    was applied to ``link_panels_to_geology`` in Round 20.
    """
    # Filter sections to trust-worthy geology sources. Same logic
    # as ``link_panels_to_geology``: ``geological_setting`` first,
    # then everything except ``references`` and
    # ``systematic_paleontology`` as a fallback for papers that
    # don't use typed sections.
    geology_section_types = {"geological_setting"}
    geo_sections = [
        sec for sec in sections if (sec.get("section_type") or "").lower() in geology_section_types
    ]
    if not geo_sections:
        geo_sections = [
            sec
            for sec in sections
            if (sec.get("section_type") or "").lower()
            not in {"references", "systematic_paleontology"}
        ]
    geology = extract_geology_from_sections(geo_sections)
    links: dict[str, list[dict[str, Any]]] = {s: [] for s in species_names}
    if not species_names:
        return links

    if llm_runtime is None:
        # Heuristic linking: a species is linked to a geology record
        # ONLY when the species name actually appears in the same
        # section as the record. The previous implementation also
        # appended a fallback record to every unmatched species,
        # which produced the same 5-record dump for every panel of
        # a paper that uses generic any-age captions. The new
        # behaviour is honest: if the operator has no LLM and no
        # OCR, a panel with no detectable species ends up with NO
        # geology links rather than fabricated ones.
        for s in species_names:
            s_lower = s.lower()
            for sec in sections:
                text = (sec.get("text") or "").lower()
                if s_lower in text:
                    for rec in geology:
                        if rec.section_title == sec.get("title"):
                            links[s].append(rec.to_dict())
        return links

    # 使用 LLM 关系链接。
    from .gemma_postprocess import gemma_extract_text_json

    system_prompt = (
        "You are a scientific IE assistant. Given species name and section text, "
        "extract linked geology fields as strict JSON with keys: label,species,confidence,reasoning."
    )
    for s in species_names:
        best_records: list[dict[str, Any]] = []
        for sec in geo_sections:
            text = sec.get("text", "")
            if not text:
                continue
            user_prompt = (
                f"Species: {s}\nSection title: {sec.get('title')}\n"
                f"Section type: {sec.get('section_type')}\n"
                f"Text: {text[:1500]}\n"
                'Return JSON: {"label":"geo_link","species":"...","confidence":0-1,"reasoning":"age=...,formation=...,locality=..."}'
            )
            out = gemma_extract_text_json(llm_runtime, system_prompt, user_prompt)
            conf = float(out.get("confidence", 0.0))
            if conf < 0.4:
                continue
            reasoning = str(out.get("reasoning", ""))
            # Round 25: the LLM path doesn't run the isotope
            # regex on the LLM response (the regex runs on the
            # raw section text in the regex path). Default to
            # None so the f-string is well-formed.
            iso_match = _ISOTOPE_PATTERN.search(reasoning)
            isotope_value = iso_match.group(0).strip() if iso_match else None
            rec = GeologyRecord(
                age=_extract_first(AGE_PATTERN, reasoning),
                formation=_extract_first(FORMATION_PATTERN, reasoning),
                locality=_extract_first(LOCALITY_PATTERN, reasoning),
                section_type=sec.get("section_type"),
                section_title=sec.get("title"),
                # Round 25: append the captured isotope value to
                # the evidence text so the operator can see
                # "δ13C = -3.2 ‰" without re-parsing the paper.
                # Truncated to 300 chars to keep the cell small.
                evidence_text=(
                    (text + (f"  [isotope: {isotope_value}]" if isotope_value else ""))[:300]
                ),
                confidence=conf,
            )
            best_records.append(rec.to_dict())
        links[s] = best_records[:5]
    return links


def link_panels_to_geology(
    captions: dict[str, str],
    fallback_sections: list[dict[str, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Link each panel to the geology facts MENTIONED IN ITS OWN CAPTION.

    This is the panel-scoped counterpart of
    :func:`link_species_to_geology`. Where the species-level version
    asks "which species lives in which section", this function asks
    "which age/formation/locality does THIS panel's caption mention".

    Parameters
    ----------
    captions : dict[str, str]
        Mapping ``panel_id -> caption_text``. The panel_id is free-form
        (e.g. ``"auto_fig_p004_r01:panel_01"``) and is preserved in the
        returned dict so the caller can wire it back into PanelRecord.
    fallback_sections : list[dict[str, str]] | None
        Optional list of fulltext sections, used as a SOURCE of geology
        records (NOT as the search text). The previous implementation
        searched fulltext for the panel's caption; this version keeps
        the search local to the caption and only pulls the candidate
        records (with their proper evidence_text) from the fulltext.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        ``{panel_id: [geology_record_dict, ...]}``. Panels whose
        caption does not mention any age/formation/locality get an
        empty list -- this is intentional and is the fix for the
        "every panel inherits the whole paper's geology" bug.
    """
    # Build the candidate record pool from the fulltext once. The
    # fulltext is used to populate `evidence_text` and the section
    # metadata, but the AGE/FORMATION/LOCALITY facts must appear in
    # the panel's own caption -- not in some other paragraph of
    # the body text.
    #
    # Round 20 sampling: Danelian 2006 panel 6 was getting
    # country=Japan / formation="Fonzaso Formation" from the
    # "Systematic Palaeontology" section. That section discusses
    # individual species and frequently cites OTHER papers' type
    # localities / formations in synonymy lists ("previously
    # reported from Japan", "Beccaro 2002 on Fonzaso Formation").
    # Those citations are NOT the paper's own geology. To prevent
    # the leak, only pull candidates from sections that actually
    # describe the paper's own stratigraphy / locality / age.
    candidates: list[GeologyRecord] = []
    if fallback_sections:
        # Section types we trust as geology sources for the
        # candidate pool. ``systematic_paleontology`` /
        # ``materials_methods`` / ``other`` are excluded because
        # they discuss individual species (with citation leakage)
        # or methods, not the paper's own geology.
        geology_section_types = {"geological_setting"}
        geo_sections = [
            sec
            for sec in fallback_sections
            if (sec.get("section_type") or "").lower() in geology_section_types
        ]
        # If no explicit geological_setting section exists, fall
        # back to the union of all sections EXCEPT references and
        # systematic_paleontology — preserving the Round 19
        # behaviour for papers that don't use the typed sections.
        if not geo_sections:
            geo_sections = [
                sec
                for sec in fallback_sections
                if (sec.get("section_type") or "").lower()
                not in {"references", "systematic_paleontology"}
            ]
        candidates = extract_geology_from_sections(geo_sections)
    out: dict[str, list[dict[str, Any]]] = {}
    # Memoise extraction results per unique caption text. In the
    # typical case (all panels in one figure), every panel_id maps
    # to the same caption string, so we only need to run the regex
    # pipeline once rather than N times (once per panel). The
    # cache key is the raw caption string; panel_id is not used
    # inside ``extract_geology_from_sections`` so two calls with
    # the same caption always produce the same records.
    _cap_cache: dict[str, list[GeologyRecord]] = {}
    for panel_id, caption in captions.items():
        if not caption:
            out[panel_id] = []
            continue
        records: list[GeologyRecord] = []
        # 1) Always try to extract FROM the caption first -- the
        # panel's own text is the authoritative source.
        # Use a per-caption cache so the regex pipeline runs once
        # per unique caption string rather than once per panel
        # (panels in the same figure share the same caption text;
        # the panel_id is cosmetic and does not affect extraction).
        if caption not in _cap_cache:
            _cap_cache[caption] = extract_geology_from_sections(
                [{"title": f"panel:{panel_id}", "text": caption, "section_type": "panel_caption"}]
            )
        # Deep-copy so per-panel metadata tweaks (confidence,
        # evidence_text) don't pollute the cached originals.
        for r in _cap_cache[caption]:
            r2 = replace(r)
            # audit 2026-07-31: drop records that carry NO geology
            # fields at all. Previously a regex hit on a peripheral
            # field (e.g. chemostrat="cie" from the word "species")
            # produced an otherwise-empty record that was kept and
            # shipped to every panel of the figure.
            if not r2.has_geology_content():
                continue
            # audit 2026-07-31: do NOT unconditionally raise the
            # confidence to 0.6. That made empty/weak records look
            # trustworthy (real runs shipped "all fields None,
            # confidence 0.6" links) and destroyed the
            # country-centroid 0.3 low-confidence signal. The
            # extractor's own confidence (0.3 / 0.55 / 0.7) is the
            # honest value; per-panel caption context is not
            # evidence of geology.
            r2.evidence_text = caption[:300]
            records.append(r2)
        # 2) If the caption is short ("Auto-generated figure for
        # page 1") or matches nothing, fall back to the
        # fulltext-derived candidates BUT only for facts the
        # caption actually mentions. This is the safety net
        # for papers where the caption is non-informative but
        # the body text mentions the same age the plate is
        # illustrating.
        if not records and candidates:
            cap_l = caption.lower()
            for c in candidates:
                # A candidate is "echoed in the caption" only when
                # at least one of its key fields is a substring.
                keys = (c.age, c.formation, c.locality, c.chronostratigraphy)
                if any(k and k.lower() in cap_l for k in keys):
                    records.append(c)
        # 3) If the caption is a known placeholder string (very
        # short, contains "auto-generated" / "placeholder" /
        # "page N") AND we have fulltext sections, attach the
        # most relevant fulltext geology record by section
        # title. We pick the FIRST section (typically the
        # "Geological setting" or "Introduction" section that
        # discusses the paper's stratigraphy and locality) --
        # this gives the operator a sensible per-paper default
        # without dumping every age in the paper onto every
        # panel.
        if not records and candidates and _is_placeholder_caption(caption):
            # Pick candidates whose section_title is the FIRST
            # one in the fulltext. This anchors all panels in
            # the paper to the same introductory stratigraphy
            # context, which is the most common real-world case.
            first_title = fallback_sections[0].get("title") if fallback_sections else None
            for c in candidates:
                if first_title and c.section_title == first_title:
                    records.append(c)
            # If no candidates matched the first section (e.g.
            # the fulltext had no usable age mentions), fall
            # back to the first candidate. This is the only
            # path that uses a "global default" -- the previous
            # implementation applied this to every panel, the
            # new code applies it only to placeholders.
            if not records and candidates:
                records.append(candidates[0])
        out[panel_id] = [r.to_dict() for r in records]
    return out


def build_knowledge_graph(links: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    seen_nodes: set[tuple[str, str]] = set()
    for species, records in links.items():
        species_node = ("species", species)
        if species_node not in seen_nodes:
            seen_nodes.add(species_node)
            nodes.append({"id": f"species:{species}", "type": "species", "name": species})

        for idx, rec in enumerate(records):
            for field in ("age", "formation", "locality"):
                value = rec.get(field)
                if not value:
                    continue
                node_key = (field, value)
                if node_key not in seen_nodes:
                    seen_nodes.add(node_key)
                    nodes.append({"id": f"{field}:{value}", "type": field, "name": value})
                edges.append(
                    {
                        "source": f"species:{species}",
                        "target": f"{field}:{value}",
                        "relation": f"has_{field}",
                        "confidence": rec.get("confidence", 0.0),
                    }
                )
    return {"nodes": nodes, "edges": edges}


def dedup_geology_records(records: list[GeologyRecord]) -> list[GeologyRecord]:
    out: dict[tuple[Any, ...], GeologyRecord] = {}
    for rec in records:
        key = (rec.age, rec.chronostratigraphy, rec.formation, rec.locality, rec.section_title)
        old = out.get(key)
        if old is None or rec.confidence > old.confidence:
            out[key] = rec
    return list(out.values())


def _extract_first(pattern: re.Pattern, text: str) -> str | None:
    m = pattern.search(text or "")
    if not m:
        return None
    if m.lastindex:
        return str(m.group(1)).strip()
    return str(m.group(0)).strip()


# Inline placeholder-caption detector. Mirrors
# rlpe.text_filters.looks_like_placeholder_caption. We delegate to
# text_filters as the single source of truth so the two paths cannot
# drift (the previous local regex required a digit after "page" while
# text_filters did not, so a caption like "page auto-generated"
# matched here but not there). Keep the local function name so
# existing callers don't change.
from .text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)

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
    matches = list(_STAGE_PHRASE_RE.finditer(text))
    if matches:
        return matches[-1].group(0).strip(" ;,-")
    return text.strip(" ;,")


def _trim_unit_age_text(text: str) -> str:
    """Cut justification tails the capture sweeps up ('… pars thanks to
    the presence of …' -> '… pars') and collapse PDF line breaks."""
    text = re.sub(r"\s+", " ", text)
    return re.split(r"\s+(?:thanks|due|by|based on|owing)\b", text, maxsplit=1)[0].strip()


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
    matches = list(_ITEM_SPLIT_RE.finditer(caption_text))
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
    sm = _ITEM_SAMPLE_RE.search(item_text)
    if sm:
        out["sample_code"] = f"{sm.group(1)} {sm.group(2)}"
        out["section_code"] = sm.group(1)
    if not out["sample_code"]:
        hm = _ITEM_HYPHEN_SAMPLE_RE.search(item_text)
        if hm:
            out["sample_code"] = f"{hm.group(1)}-{hm.group(2)}"
            out["section_code"] = hm.group(1)
    if not out["sample_code"]:
        sm_site = _ITEM_SITE_SAMPLE_RE.search(item_text)
        if sm_site:
            out["sample_code"] = f"{sm_site.group(1)}{sm_site.group(2)}"
            out["section_code"] = "Site"
    um = _ITEM_UNIT_RE.search(item_text)
    if um:
        out["unit_token"] = f"{um.group(1).upper()} {um.group(2).upper()}"
    return out


def _norm_unit_key(name: str, sub: str) -> str:
    return f"{name.upper()} {sub.upper()}"


def extract_unit_age_map_regex(
    sections: list[dict[str, Any]] | None,
    wanted_units: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Regex fallback for the unit→age map, from the paper prose.

    Two prose shapes are recognised (both appear in Beccaro 2006):
      * "UAZ A is assigned to early?–mid Bathonian – early Callovian pars …"
      * heading form "UAZ B (early Callovian pars – early Oxfordian)"
    Only units in ``wanted_units`` (the ones the captions actually cite)
    are returned; the age text is kept VERBATIM (no Ma fabrication —
    numeric bounds require either the LLM's reading of calibrated
    anchors or an operator).
    """
    out: dict[str, dict[str, Any]] = {}
    for sec in sections or []:
        text = sec.get("text") or ""
        if not text:
            continue
        for pat, key_group, before_unit in (
            (_UNIT_AGE_ASSIGNED_RE, "assigned", False),
            (_UNIT_AGE_HEADING_RE, "heading", False),
            (_UNIT_AGE_BEFORE_RE, "before", True),
            (_UNIT_AGE_DATED_RE, "dated", False),
            (_UNIT_PAREN_AGE_RE, "paren", False),
        ):
            for m in pat.finditer(text):
                if key_group == "dated":
                    # groups: 1=pre-paren window, 2=name, 3=first sub, 4=paren age
                    unit = _norm_unit_key(m.group(2), m.group(3))
                    stage_hit = _trim_age_before_unit(m.group(1) or "")
                    if stage_hit and _STAGE_PHRASE_RE.search(stage_hit):
                        age_raw = stage_hit
                    else:
                        age_raw = (m.group(4) or "").strip()
                elif key_group == "paren":
                    # groups: 1=name, 2=first sub, 3=validated age phrase
                    unit = _norm_unit_key(m.group(1), m.group(2))
                    age_raw = m.group(3)
                elif before_unit:
                    unit = _norm_unit_key(m.group(2), m.group(3))
                    age_raw = m.group(1)
                else:
                    unit = _norm_unit_key(m.group(1), m.group(2))
                    age_raw = m.group(3)
                if wanted_units is not None and unit not in wanted_units:
                    continue
                if unit in out:
                    continue
                age_text = _trim_unit_age_text(age_raw.strip())
                if before_unit:
                    age_text = _trim_age_before_unit(age_text)
                # 2026-09-15 (audit): a window with NO stage word can't be
                # a valid age — "The section spans (UAZ 9)" used to emit
                # the prose fragment "The section spans" as age_text.
                if not age_text or not _STAGE_PHRASE_RE.search(age_text):
                    continue
                out[unit] = {
                    "age_text": age_text,
                    "evidence": f"{key_group}: …{text[max(0, m.start() - 40) : m.end() + 20]}…",
                }
    return out


def build_unit_resolution_prompt(
    sections: list[dict[str, Any]] | None,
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
    def _prio(sec: dict[str, Any]) -> int:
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
    out: dict[str, Any] | None, wanted_units: set[str] | None
) -> dict[str, dict[str, Any]]:
    """Tolerantly parse the LLM's unit-resolution JSON.

    Accepts the parsed dict and keeps only well-formed unit entries;
    units not in ``wanted_units`` are dropped so a chatty model cannot
    invent units the captions never cite.
    """
    units = (out or {}).get("units")
    if not isinstance(units, dict):
        return {}
    parsed: dict[str, dict[str, Any]] = {}
    for name, val in units.items():
        if not isinstance(val, dict):
            continue
        unit = str(name).strip().upper()
        if wanted_units is not None and unit not in wanted_units:
            continue
        entry: dict[str, Any] = {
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


# ============================================================
# 2026-09-14 (P1): sample→unit chain (Boughdiri 2007 shape)
# ============================================================
# The caption carries the SAMPLE code ("1) Ristola altissima
# altissima (RÜST), CH4, specimen 7, 550 µm") while the prose assigns
# the UNIT — and its age — to the sample: "Sample CHA4 released an
# association attributed to UAZ 5-7 of latest Bajocian–early
# Callovian age". The proximity linker cannot see this two-hop chain
# (sample → unit → age), so rows resolved only through it stayed
# ageless. Vocabulary-constrained like the unit regexes above so a
# chatty match cannot invent stratigraphy.
_SAMPLE_CODE_ALNUM_RE = re.compile(r"^([A-Z]+)(\d.*)$")


def sample_code_aliases(code: str | None) -> set[str]:
    """Alias keys for matching a caption sample code against prose
    variants ("CH4" ↔ "CHA4" — the caption drops the section-name
    vowel). Case/punctuation-insensitive; the alpha prefix also matches
    with trailing vowels stripped."""
    c = re.sub(r"[^A-Za-z0-9]", "", str(code or "")).upper()
    if not c:
        return set()
    out = {c}
    m = _SAMPLE_CODE_ALNUM_RE.match(c)
    if m:
        prefix, rest = m.groups()
        stripped = prefix.rstrip("AEIOU")
        if stripped:
            out.add(stripped + rest)
    return out


def sample_codes_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return bool(sample_code_aliases(a) & sample_code_aliases(b))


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
    unit = re.sub(r"\s+", " ", str(raw or "").strip()).upper()
    return re.sub(r"\s*[–—-]\s*", "-", unit)


def extract_sample_unit_map_regex(
    sections: list[dict[str, Any]] | None,
    wanted_samples: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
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
    out: dict[str, dict[str, Any]] = {}
    if wanted_samples is not None and not wanted_samples:
        return out
    for sec in sections or []:
        text = sec.get("text") or ""
        if not text:
            continue
        for m in _SAMPLE_UNIT_RE.finditer(text):
            code = m.group(1).upper()
            key = next(
                (w for w in (wanted_samples or []) if sample_codes_match(code, w)),
                code,
            )
            if wanted_samples is not None and key not in wanted_samples:
                continue
            if key in out:
                continue
            entry: dict[str, Any] = {"unit": _norm_sample_unit_key(m.group(2))}
            age = (m.group(3) or m.group(4) or "").strip()
            if age:
                entry["age_text"] = age
            out[key] = entry
    return out


def parse_sample_resolution_response(
    out: dict[str, Any] | None, wanted_samples: set[str] | None
) -> dict[str, dict[str, Any]]:
    """Tolerantly parse the LLM's ``sample_codes`` map (same response
    object as :func:`parse_unit_resolution_response`). Keys are the
    wanted-sample spelling; units not resolvable to a wanted sample are
    dropped so a chatty model cannot invent samples the captions never
    cite."""
    samples = (out or {}).get("sample_codes")
    if not isinstance(samples, dict):
        return {}
    parsed: dict[str, dict[str, Any]] = {}
    for name, val in samples.items():
        if not isinstance(val, dict):
            continue
        unit = _norm_sample_unit_key(val.get("unit"))
        if not unit:
            continue
        key = next(
            (w for w in (wanted_samples or []) if sample_codes_match(str(name), w)),
            None,
        )
        if key is None:
            continue
        if key in parsed:
            continue
        entry: dict[str, Any] = {"unit": unit}
        age = str(val.get("age_text")).strip() if val.get("age_text") else ""
        if age:
            entry["age_text"] = age
        sec = str(val.get("section")).strip() if val.get("section") else ""
        if sec:
            entry["section"] = sec
        parsed[key] = entry
    return parsed
