"""Models helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

from dataclasses import dataclass

from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat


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

    def to_dict(self) -> dict[str, _compat.Any]:
        return _compat.asdict(self)
