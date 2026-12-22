"""Models helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import _compat


@dataclass(slots=True)
class RangeChartSection:
    """A stratigraphic section in the chart."""

    name: str = ""
    age_range: str = ""
    formations: list[str] = field(default_factory=list)
    formation_thickness_m: str = ""
    coordinates: str = ""

    def to_dict(self) -> dict[str, _compat.Any]:
        return _compat.asdict(self)


@dataclass(slots=True)
class SpeciesRange:
    """One species' stratigraphic range within a section."""

    species: str = ""
    section: str = ""
    range_top: str = ""  # free-text bed/level name (e.g. "Bed 9")
    range_base: str = ""
    # Phase 3E audit 2026-08-19 (Bug M-11): the previous fields were
    # both free-text strings like "Bed 9" — unreadable for
    # biostratigraphy FAD/LAD analysis without a section-specific
    # legend. The new ``range_top_ma`` / ``range_base_ma`` carry the
    # numeric Ma values derived from a chart's Ma axis (if any);
    # ``None`` when the chart has no Ma axis or the model could not
    # read it. These are populated from the LLM prompt JSON
    # ``"range_top_ma"`` / ``"range_base_ma"`` fields (see the
    # extract_range_chart PROMPT) and never re-derived from bed
    # numbers.
    range_top_ma: float | None = None
    range_base_ma: float | None = None
    biozone: str = ""
    # Phase 62 Plan 5 (Bug 5.7): per-species confidence (0..1).
    # Distinct from the chart-wide ``RangeChartResult.confidence``:
    # a species can have a confident identity but an uncertain
    # chart-position reading (or vice versa). ``0.0`` is the
    # dataclass default and is also the sentinel used by the parser
    # to mean "JSON omitted this field — inherit chart-wide".
    confidence: float = 0.0

    def to_dict(self) -> dict[str, _compat.Any]:
        return _compat.asdict(self)


@dataclass(slots=True)
class BiozoneRecord:
    """A biozone identified in the chart."""

    name: str = ""
    age: str = ""
    thickness_m: str = ""
    # Phase 3E audit 2026-08-19 (Bug M-10): the previous fields were
    # zone-name-only. Real biostratigraphy distinguishes zone TYPES:
    #   * taxon-range zone ("N. optima Range Zone") — total range of
    #     a single marker taxon
    #   * concurrent-range zone ("N. optima – F. prisca Concurrent
    #     Range Zone") — overlap of two marker taxa
    #   * interval zone — bounded by two FAD/LAD events
    #   * assemblage zone — defined by an assemblage of species, no
    #     strict FAD/LAD
    # These four types govern how the zone is plotted on the Ma axis
    # (range zones plot at the FAD–LAD span; interval zones plot at
    # the boundary FADs; assemblage zones plot at the assemblage
    # span). The free-text ``name`` already encodes the type via
    # the "Range Zone" / "Concurrent Range Zone" / "Interval Zone" /
    # "Assemblage Zone" suffix, but downstream consumers want a
    # structured field. ``None`` when the chart label is ambiguous
    # or the model cannot determine the type.
    zone_type: str | None = None
    # Phase 6D audit 2026-08-19 NIT-2: structured citation for the
    # zone definition. Many published biozone names are ambiguous
    # without provenance — e.g. "N. optima Zone" was first defined
    # by Ishiga & Imoto (1982) but has been re-defined (and re-used
    # for different FAD/LAD pairs) by at least 4 subsequent authors.
    # Embed an optional ``zone_authority`` (surname string, e.g.
    # "Ishiga & Imoto") and ``zone_publication_year`` (4-digit int)
    # so downstream consumers can disambiguate when the same zone
    # name appears in two papers with different Ma bounds. Both
    # default to ``None`` for backward compatibility with existing
    # callers and gold-annotation files that only carry the name.
    zone_authority: str | None = None
    zone_publication_year: int | None = None

    def to_dict(self) -> dict[str, _compat.Any]:
        return _compat.asdict(self)


@dataclass(slots=True)
class RangeChartResult:
    """Full extraction result for a single range-chart figure."""

    figure_id: str = ""
    paper_id: str = ""
    image_path: str = ""
    caption: str = ""
    sections: list[RangeChartSection] = field(default_factory=list)
    species_ranges: list[SpeciesRange] = field(default_factory=list)
    biozones: list[BiozoneRecord] = field(default_factory=list)
    other_fossils: list[str] = field(default_factory=list)
    confidence: float = 0.0
    raw_response: str = ""
    # M21: surface API/parse failures to callers. Previously the
    # function returned an empty ``RangeChartResult`` for any HTTP
    # error, JSON parse error, or transport error — downstream code
    # couldn't distinguish "the API said no range data here" from
    # "we never got a response". ``status`` is ``"ok"`` on success
    # and ``"error"`` on any failure; ``error`` carries the human-
    # readable reason; ``error_message`` carries exception class +
    # message for programmatic consumption (audit 2026-08-01 M21).
    status: str = "ok"
    error: str | None = None
    error_message: str | None = None
    # 2026-12-20 (A1): structured error classification so callers can
    # distinguish ThinkingTruncated / HTTP429 / JSONParseError / Timeout.
    error_type: str | None = None

    def to_dict(self) -> dict[str, _compat.Any]:
        return {
            "figure_id": self.figure_id,
            "paper_id": self.paper_id,
            "image_path": self.image_path,
            "caption": self.caption,
            "sections": [s.to_dict() for s in self.sections],
            "species_ranges": [r.to_dict() for r in self.species_ranges],
            "biozones": [b.to_dict() for b in self.biozones],
            "other_fossils": list(self.other_fossils),
            "confidence": self.confidence,
            # Phase 55 audit: M21 — status and error were added to the dataclass
            # but to_dict() was hand-written and missed them. Without these,
            # callers cannot distinguish 'API returned 200 with no data' from
            # 'HTTP 500 / JSON decode error'.
            "status": self.status,
            "error": self.error,
            # Audit 2026-08-01 M21: programmatic error_message (exception
            # class + message) for callers that need structured failure
            # context (e.g. UI banners, log aggregators).
            "error_message": self.error_message,
            "error_type": self.error_type,
        }
