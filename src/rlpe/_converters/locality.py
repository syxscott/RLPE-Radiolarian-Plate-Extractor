"""Locality identifier and record conversion."""

from __future__ import annotations

from . import _compat


def _locality_id(geo: dict[str, _compat.Any], paper_id: str) -> str:
    """Build a stable ``locality_id`` from a geology-link dict.

    Round 22 audit: ``geology_contexts_from_matches`` and
    ``locality_records_from_geology`` previously each built the
    locality_id inline with the same fields but slightly different
    orderings, which could diverge on edge cases. This helper
    centralises the schema to ``(paper_id, locality, lat, lon)`` so
    the two lists always join.

    Phase 63 Plan 6.14 (Bug 6.14): use modern_latitude / modern_longitude
    when present (Round 25+ convention), falling back to legacy
    latitude / longitude. The previous formula relied solely on the
    legacy ``latitude/longitude`` fields, which Round 25+ leaves as
    ``None`` for derived (centroid, paleo-reconstructed) coords —
    so two physically distinct localities at the same name with
    different modern coords collapsed onto the SAME hash and the
    export silently dropped one.
    """
    lat = _compat._resolve_modern_coord(geo.get("modern_latitude"), geo.get("latitude"))
    lon = _compat._resolve_modern_coord(geo.get("modern_longitude"), geo.get("longitude"))
    return _compat._stable_id(
        "loc",
        paper_id,
        geo.get("locality"),
        lat,
        lon,
    )


def locality_records_from_geology(
    matches: list[_compat.MatchResult],
) -> list[dict[str, _compat.Any]]:
    seen: dict[tuple[str, str, object, object], dict[str, _compat.Any]] = {}
    for m in matches:
        geos = (m.metadata or {}).get("geology_links") or []
        if not isinstance(geos, list):
            continue
        for g in geos:
            if not isinstance(g, dict):
                continue
            locality = g.get("locality")
            if not locality:
                continue
            # Phase 63 Plan 6.14 (Bug 6.14): the dedup key now uses
            # modern_latitude / modern_longitude (Round 25+ convention)
            # so two distinct localities with the same name but
            # different coords are kept separate. ``_resolve_modern_coord``
            # picks the modern field when present, falling back to legacy.
            lat = _compat._resolve_modern_coord(g.get("modern_latitude"), g.get("latitude"))
            lon = _compat._resolve_modern_coord(g.get("modern_longitude"), g.get("longitude"))
            key = (
                m.paper_id,
                locality,
                lat,
                lon,
            )
            if key in seen:
                continue
            loc_id = _compat._locality_id(g, m.paper_id)
            rec = _compat.LocalityRecord(
                locality_id=loc_id,
                # audit 2026-08-17 (EXP-1): stamp paper_id so xlsx's
                # "论文ID" column isn't blank. Previously the
                # LocalityRecord schema didn't declare paper_id at all
                # and xlsx fell back to "".
                paper_id=m.paper_id or "",
                name=locality,
                country=g.get("country"),
                region=None,
                section_name=g.get("section_title"),
                modern_latitude=_compat._resolve_modern_coord(
                    g.get("modern_latitude"), g.get("latitude")
                ),
                modern_longitude=_compat._resolve_modern_coord(
                    g.get("modern_longitude"), g.get("longitude")
                ),
                # Round 22 audit: read the actual coord_source from
                # the geology link. The previous code hardcoded
                # ``"caption"`` regardless of whether the coordinate
                # came from regex extraction or the country-centroid
                # fallback (Round 21). The fallback signal is
                # preserved here so the operator can distinguish.
                coordinate_source=(
                    g.get("coord_source") or ("caption" if g.get("latitude") is not None else None)
                ),
                geocoding_source=None,
                confidence=float(g.get("confidence", 0.0) or 0.0),
                # Phase 63 Plan 6.15 (Bug 6.15)
                coordinate_uncertainty_in_meters=_compat._coordinate_uncertainty_for(
                    g.get("coord_source", "") or ""
                ),
            )
            seen[key] = rec.model_dump()
    return list(seen.values())
