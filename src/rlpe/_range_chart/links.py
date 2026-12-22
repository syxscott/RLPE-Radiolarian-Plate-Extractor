"""Links helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

import re

from . import _compat

_QUALIFIER_RE = re.compile(r"\b(cf|aff)\b\.?", re.IGNORECASE)


def _norm(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = _compat.re.sub(r"\s+sp\.?$", "", s, flags=_compat.re.IGNORECASE).strip()
    # Audit 2026-09-04 taxon-4: cf. and aff. are now PRESERVED in the
    # normalised form so ``_species_match`` can distinguish them. The
    # previous deletion collapsed "cf. jamesi" onto "jamesi" and made
    # the range-chart linker attribute a panel's uncertain
    # determination to the definite chart species — corrupting the
    # biozone/age metadata and downstream PBDB/GBIF submissions.
    return s.lower()


def _qualifier(s: str) -> str | None:
    """Return "cf" | "aff" | None from a normalised species string.

    The qualifier is what differentiates ICZN's two open-nomenclature
    assertions — cf. (tentative identification) and aff. (similar but
    distinct species) — from a definite determination. Range-chart
    linkage must never fuse one qualifier into another.
    """
    m = _compat._QUALIFIER_RE.search(s)
    if not m:
        return None
    return m.group(1).lower()


def _species_match(rc_species: str, panel_species: str) -> bool:
    """Loose match: same genus (first word) + compatible epithet.

    Audit 2026-09-04 taxon-4: the qualifier (cf./aff./none) on each
    side must agree. cf./aff. are different ICZN assertions and must
    not collapse onto the definite species — see the BLOCKER audit
    note on biozone attribution below.
    """
    a = _compat._norm(rc_species)
    b = _compat._norm(panel_species)
    if not a or not b:
        return False
    # Qualifier must match (or both be absent). cf vs aff is a
    # mismatch; either vs definite is a mismatch.
    a_q = _compat._qualifier(a)
    b_q = _compat._qualifier(b)
    if a_q != b_q:
        return False
    # Strip the qualifier for the rest of the comparison.
    a_clean = _compat._QUALIFIER_RE.sub("", a).strip()
    b_clean = _compat._QUALIFIER_RE.sub("", b).strip()
    if a_clean == b_clean:
        return True
    a_parts = a_clean.split()
    b_parts = b_clean.split()
    if not a_parts or not b_parts:
        return False
    if a_parts[0] != b_parts[0]:
        return False
    # Same genus. If one is just the genus name, accept.
    if len(a_parts) == 1 or len(b_parts) == 1:
        return True
    # If epithets are very close (allow OCR 1-char typos), accept.
    if len(a_parts) >= 2 and len(b_parts) >= 2:
        e1, e2 = a_parts[1], b_parts[1]
        if e1 == e2:
            return True
        # Audit 2026-09-03 (BLOCKER-#8): the previous 1-char tolerance
        # (``diffs <= 1``) silently mis-paired sibling species that
        # differ by exactly one letter, e.g. ``Cryptocapsa tecta``
        # vs. ``Cryptocapsa texta`` (De Wever 2001 separates these
        # as distinct species) and ``Parvicingula jamesi`` vs.
        # ``Parvicingula jonesi`` (Bandini 2011). When range-chart
        # noise created a "link" between the chart species and the
        # wrong sibling on the panel, the wrong occurrence was
        # attributed to the chart species' sample — corrupting
        # downstream PBDB / GBIF submissions.
        # The same-genus disambiguation in
        # ``build_geology_links_for_panels`` already handles the
        # case where the panel is a bare genus with >=2 chart
        # siblings, so removing this tolerance does NOT regress
        # the bare-genus case. Tightened to exact epithet match.
        # (If OCR noise dominates, the upstream
        # ``_normalize_ocr_chars`` in ocr_corrections handles
        # the l/1 / I/l / long-vowel class of confusions before
        # the string ever reaches here.)
    return False


def build_geology_links_for_panels(
    chart: _compat.RangeChartResult,
    panel_records: list[dict[str, _compat.Any]],
) -> list[dict[str, _compat.Any]]:
    """Build ``GeologyLinkRecord`` dicts to attach to per-panel records.

    For each (panel, range-chart species) pair where ``_species_match``
    is True, emit a link carrying the chart's section, age_range, biozone,
    formation_top/base, and the range-chart's confidence. The link's
    ``evidence_text`` includes the raw range/bed strings so an operator
    can audit the linkage.
    """
    if not chart.species_ranges:
        return []

    links: list[dict[str, _compat.Any]] = []
    # Index by (section, species) for faster lookup, with a fallback to
    # (section, None) so a panel that has no section info can still link
    # to a species-wide range.
    by_section_species: dict[tuple[str, str], _compat.SpeciesRange] = {}
    by_species: dict[str, list[_compat.SpeciesRange]] = {}
    for sr in chart.species_ranges:
        by_section_species[(sr.section.strip().lower(), _compat._norm(sr.species))] = sr
        by_species.setdefault(_compat._norm(sr.species), []).append(sr)

    # Section metadata lookup
    section_meta: dict[str, _compat.RangeChartSection] = {}
    for s in chart.sections:
        section_meta[s.name.strip().lower()] = s

    for pr in panel_records:
        pspecies = str(pr.get("species") or "").strip()
        if not pspecies:
            continue
        ps_norm = _compat._norm(pspecies)
        # Direct hit: panel species exact-matches a range species
        candidates = by_species.get(ps_norm, [])
        if not candidates and len(ps_norm.split()) == 1:
            # Panel has only a genus name — collect ALL range-chart
            # species in that genus. Audit 2026-08-01 (LLM): previously
            # we took the FIRST genus-prefix match silently, which
            # linked bare-genus panels to whichever species happened
            # to be encountered first in the chart (e.g. Bandini 2006
            # ``Archaeodictyomitra`` → ``A. rigida`` when the chart
            # actually carries 5 species of the genus). Disambiguation
            # requires species-level matching: if the chart has ≥ 2
            # distinct species under this genus, we cannot pick one
            # without guessing, so we skip the link entirely.
            genus_candidates: list[_compat.SpeciesRange] = []
            for sp_key, sp_list in by_species.items():
                if sp_key.startswith(ps_norm + " "):
                    genus_candidates.extend(sp_list)
            distinct_species = {sr.species for sr in genus_candidates}
            if len(distinct_species) >= 2:
                _compat.logger.info(
                    "range_chart: panel species %r is bare genus with "
                    "%d distinct species in chart %s — skipping ambiguous link",
                    pspecies,
                    len(distinct_species),
                    chart.figure_id,
                )
                continue
            candidates = genus_candidates
        for sr in candidates:
            if not _compat._species_match(sr.species, pspecies):
                continue
            sec_meta = section_meta.get(sr.section.strip().lower())
            link = {
                "age": sec_meta.age_range if sec_meta else None,
                "chronostratigraphy": sr.biozone or None,
                "chronostratigraphy_rank": "biozone" if sr.biozone else None,
                "formation": (
                    ", ".join(sec_meta.formations) if sec_meta and sec_meta.formations else None
                ),
                "locality": sr.section or None,
                "latitude": None,
                "longitude": None,
                "section_type": "stratigraphic_column",
                # P1-5 fix: use actual section name, not figure ID
                "section_title": sr.section or chart.figure_id,
                "evidence_text": (
                    f"range_chart_vision[{chart.figure_id}]: {sr.species} "
                    f"in section {sr.section or '?'}, range {sr.range_base} → {sr.range_top}, "
                    f"biozone={sr.biozone or '?'}"
                ),
                # Phase 62 Plan 5 (Bug 5.7): per-species confidence.
                # Previously this stamped chart-wide confidence on
                # every link; now each species carries its own row
                # confidence (or inherits the chart-wide value when
                # the LLM omitted it). The species name is included
                # so downstream consumers can join species records
                # back to panels.
                "confidence": sr.confidence,
                "species": sr.species,
                # 2026-10-25 (round-6 P2): the chart's parsed numeric Ma
                # (range_top_ma / range_base_ma) previously died here —
                # parsed at SpeciesRange build but never written onto
                # the link, and the pipeline stub rebuild dropped them
                # again. They are the only numeric ages a chart's Ma
                # axis can supply; consumers (reconstruction age, PBDB
                # aggregation medians) read link ma_top/ma_base.
                "ma_top": sr.range_top_ma,
                "ma_base": sr.range_base_ma,
            }
            links.append(link)
    return links
