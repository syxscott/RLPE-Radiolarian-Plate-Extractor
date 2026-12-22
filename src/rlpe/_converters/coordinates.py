"""Coordinate normalization and uncertainty helpers."""

from __future__ import annotations

from . import _compat


def _resolve_modern_coord(modern: _compat.Any, legacy: _compat.Any) -> _compat.Any:
    """Pick the modern coordinate value with explicit None handling.

    The earlier ``modern or legacy`` chain silently collapsed legacy
    ``0.0`` or ``None`` to ``None`` while the dedup key still used
    the legacy field — leaving the key and the record disagreeing
    for the same physical locality. This helper picks the first
    present numeric value, preferring the modern field when both
    are non-null.
    """
    if modern is not None:
        return modern
    if legacy is not None:
        return legacy
    return None


def _coordinate_uncertainty_for(coord_source: str | None) -> float | None:
    """Map ``coord_source`` to a GBIF-compatible
    ``coordinateUncertaintyInMeters`` value.

    GBIF guidelines:
      * ``regex`` / ``caption``: textual, ~1000m uncertainty
      * ``paleodb``: derived from PBDB centroid, ~5000m
      * ``country_centroid``: large fallback, ~25000m
      * ``paleo_reconstructed``: paleocoord, ~10000m
      * None: missing
    """
    if not coord_source:
        return None
    coord_source = coord_source.strip()
    if not coord_source:
        return None
    table = {
        "regex": 1000.0,
        "caption": 1000.0,
        "paleodb": 5000.0,
        "country_centroid": 25000.0,
        "paleo_reconstructed": 10000.0,
    }
    return table.get(coord_source)
