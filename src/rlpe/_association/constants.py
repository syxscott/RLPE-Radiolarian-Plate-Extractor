"""Constants helpers for ``rlpe.association``."""

from __future__ import annotations

import re

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


# Bug #10 fix: require labels to be wrapped in () or [] OR followed immediately
# by '.' or ':' to reduce false positives on normal sentence-initial capitals.
# Two alternatives: group 1 = parenthesised/bracketed; group 2 = separator-style.
SUBPANEL_LABEL_PATTERN = re.compile(
    r"(?:\(|\[)([A-Z]|[0-9]{1,2})(?:\)|\])"
    r"|(?<!\w)([A-Z]|[0-9]{1,2})(?=\.|\:)\s*"
)
# 2026-12-20 live-test fix (Zhang 2021 Fig. 5): letter-labelled plates use
# ranges ("A-P: Radiolarians") and compound labels ("Q1, Q2:", "K3").
# Strip the leading figure header first so "Fig. 5." is never read as panel 5.
_FIG_CAPTION_HEADER_RE = re.compile(
    r"^\s*(?:fig(?:ure)?s?\.?\s*[0-9]{1,3}(?:\s*[–—-]\s*[0-9]{1,3})?[A-Za-z]?\.?\s*)",
    re.IGNORECASE,
)
_PANEL_LETTER_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z])\s*[–—-]\s*([A-Z])(?![A-Za-z0-9])\s*(?=[:;,])"
)
_COMPOUND_PANEL_LABEL_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z][0-9]{1,2})(?![A-Za-z0-9])")
# Phase 60 Plan 3 (Bug 3.1): the previous pattern only allowed the
# ``cf./aff.`` qualifier AFTER the species epithet (``Genus sp. cf.``),
# but real radiolarian captions (Bandini 2011 pl08 / pl09) use the
# inverted shape where the qualifier + compared species come AFTER the
# epithet: ``Genus species cf. S. excelsa``. The canonical binomial is
# matched by group 1; a SEPARATE pattern ``TAXON_CF_COMPARE_PATTERN``
# below picks up the trailing comparison reference so the compared
# species epithet is not silently dropped.
# audit 2026-07-31: both tokens now require ≥3 letters so English
# phrase fragments like "An attempt of" / "Explanation of" can never
# match (2-letter words are never epithets; ICZN epithets are ≥3
# letters). The word filter in ``extract_taxa_from_caption`` applies
# the stopword / phrase-word lists on top.
TAXON_LIKE_PATTERN = re.compile(
    r"\b([A-Z][a-zA-Z-]{2,}\s+[a-z][a-zA-Z-]{2,}(?:\s+(?:sp\.|spp\.|cf\.|aff\.))?)\b"
)
# audit 2026-07-31: English function / phrase words that must never be
# accepted as genus or epithet tokens. "attempt", "explanation",
# "plateau", "figure" etc. are the real false positives seen in
# production output ("An attempt of" was shipped as a species).
_TAXON_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "are",
        "was",
        "were",
        "for",
        "with",
        "from",
        "this",
        "that",
        "their",
        "which",
        "shows",
        "show",
        "showing",
        "attempt",
        "attempts",
        "scale",
        "scanning",
        "electron",
        "micrograph",
        "micrographs",
        "figure",
        "figures",
        "fig",
        "plate",
        "plates",
        "explanation",
        "explanationof",
        "specimen",
        "specimens",
        "upper",
        "lower",
        "middle",
        "early",
        "late",
        "part",
        "parts",
        "view",
        "views",
        "section",
        "sections",
        "sample",
        "samples",
        # 2026-09-12: figure-prose and section words observed leaking as
        # species on batch_2020 (After/Dimensions/Material from caption
        # prose; Clay/Bodrak from geological-setting text; Sel truncated;
        # GIN from specimen-catalogue clauses "4 - GIN, no. 4870/269").
        "after",
        "acid",
        "treatment",
        "dimensions",
        "dimension",
        "material",
        "materials",
        "sel",
        "clay",
        "bodrak",
        "gin",
        "locality",
        "localities",
        "age",
        "ages",
        "stage",
        "stages",
        "formation",
        "units",
        "unit",
        "sequence",
        "area",
        "areas",
        "time",
        "times",
        "reconstruction",
        "domain",
        "region",
        "regions",
        "basin",
        "basins",
        "succession",
        "interval",
        "intervals",
        "belt",
        "zone",
        "zones",
        # 2026-12-20 live-test fix (Liang 2021): geological-caption prose
        # that matched the genus+epithet shape and leaked into the
        # knowledge graph as pseudo-species ("Jinsha suture",
        # "Detrital zircon", "Triassic forearc", ...).
        "suture",
        "sutures",
        "zircon",
        "detrital",
        "relief",
        "continental",
        "metamorphic",
        "forearc",
        "schematic",
        "cartoon",
        "cartoons",
        "simplified",
        "geological",
        "tectonic",
        "suites",
        "suite",
        "blocks",
        "block",
        "buckle",
        "trending",
        "mainly",
        "three",
        "two",
        "trench",
        "sandstones",
        "palaeozoic",
        "carboniferous",
        "triassic",
        "permian",
        "jurassic",
        "cretaceous",
        "ordovician",
        "silurian",
        "devonian",
    }
)
# Phase 60 Plan 3 (Bug 3.1): ``cf. <Author>. <epithet>`` / ``aff. <Author>. <epithet>``
# — separate scan so the trailing comparison reference is preserved
# as a taxon epithet. Two shapes are common in radiolarian captions:
#
#   * ``cf. S. excelsa``     — single-letter author initial + epithet
#   * ``cf. Stichocapsa excelsa`` — full compared genus + epithet
#
# We capture the epithet only (group 2) so the ``S.`` author initial
# doesn't pollute the taxon list downstream — the epithet alone is
# the canonical ICZN signature of the compared species.
TAXON_CF_COMPARE_PATTERN = re.compile(
    r"\b(?:cf\.|aff\.)\s+"
    # either an author initial token (``S.``) OR a real genus name
    r"(?:[A-Z]\.|([A-Z][a-zA-Z-]+))\s+"
    r"([a-z][a-zA-Z-]+)"
)
_AUTHOR_INITIAL_RE = re.compile(r"\b([A-Z])\.")


_SINGLE_UPPER = re.compile(r"[A-Z]")
_SINGLE_DIGITS = re.compile(r"\d{1,2}")
_SPECIES_QUAL = re.compile(r"\b(sp\.|spp\.|cf\.|aff\.)\b", re.IGNORECASE)

# Captions that are clearly pipeline placeholders, not real figure
# descriptions. The fallback path in pipeline.py emits strings like
# "Auto-generated figure for page 17" when OpenDataLoader / GROBID
# can't extract a real caption; ``extract_taxa_from_caption`` used to
# match "Auto-generated figure" as a binomial and tag every panel with
# that bogus species. Reject these at the boundary.
#
# Patterns local to the association matcher: these are strict prefix
# matches (anchored with ^) because the matcher needs to know whether
# the caption STARTS with a placeholder pattern. The richer detector in
# ``text_filters.looks_like_placeholder_caption`` (which also catches
# "Page 5 auto-generated image" anywhere in the string) is used by the
# pipeline / stage-4 skip logic — see ``is_placeholder_caption`` below
# which now also ORs in the text_filters predicate so the two stay in
# sync for the cases the association matcher used to miss.
# Strict-prefix placeholder patterns LOCAL to the association matcher.
# These are intentionally narrower than ``text_filters._PLACEHOLDER_CAPTION_PATTERNS``
# (note the different name — the previous shared-name made it easy to
# import the wrong one by mistake).  Both are OR'd together inside
# ``is_placeholder_caption`` below.
_ASSOC_PLACEHOLDER_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^auto[-_ ]generated\b",
        r"^auto[-_ ]generated\s+figure\b",
        r"^placeholder\b",
        r"^n/?a\b",
        r"^undefined\b",
        r"^missing\s+caption\b",
        r"^no\s+caption\b",
    )
)
