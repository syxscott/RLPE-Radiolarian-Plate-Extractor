"""Paleocoordinate reconstruction and record conversion."""

from __future__ import annotations

from . import _compat


def paleo_coordinates_from_localities(
    localities: list[dict[str, _compat.Any]],
    geology_contexts: list[dict[str, _compat.Any]],
) -> tuple[list[dict[str, _compat.Any]], list[dict[str, _compat.Any]]]:
    """Build PaleoCoordinateRecords by pairing localities with their
    associated geology context and running GPlates-style reconstruction.

    Round 20 wiring: ``run_output_from_provenance`` calls this
    helper to populate the previously-empty ``paleo_coordinates``
    view. For each locality that has a non-None
    ``modern_latitude`` / ``modern_longitude`` we look up its
    geology context (by ``locality_id``), take the context's
    ``ma_mid`` as the reconstruction age, and call
    ``reconstruct_paleo_position`` from ``rlpe.paleo_reconstruction``
    to compute the rotated paleo coordinate. The plate is inferred
    from the locality's country via ``infer_plate_id``.

    Localities without coordinates are skipped silently — no fake
    records are emitted, matching the no-fabrication policy used
    throughout Round 18-20.

    Round 23 audit: returns ``(records, warnings)`` so the caller
    can surface backend-import failures or per-locality
    reconstruction failures as ``WarningRecord`` entries in the
    run output. Previously the import-failure was logged-only
    (no UI surface); now the warning reaches the operator.

    Returns a 2-tuple ``(records, warnings)``:
      * ``records`` — list of dicts ready to be JSON-serialised
        into ``RunOutput.paleo_coordinates``.
      * ``warnings`` — list of WarningRecord dicts (already in
        ``WarningRecord.model_dump()`` shape) to merge into
        ``RunOutput.warnings``.
    """
    warnings_out: list[dict[str, _compat.Any]] = []
    if not localities:
        return [], warnings_out
    # Build a locality_id → geology-context lookup so we can find the
    # ma_mid for each locality in O(1).
    geo_by_loc: dict[str, dict[str, _compat.Any]] = {}
    for g in geology_contexts:
        loc_id = g.get("locality_id")
        if loc_id:
            geo_by_loc[loc_id] = g
    out: list[dict[str, _compat.Any]] = []
    # Local import keeps converters.py free of paleo_reconstruction at
    # import time (avoids circular imports and keeps the unit-test
    # dependency surface small).
    try:
        from ..paleo_reconstruction import (
            ensure_rotation_source,
            explain_paleo_status,
            infer_plate_id,
            reconstruct_paleo_position,
            reconstruction_model_label,
        )

        # audit 2026-09-04 (geo-1): give the operator-supplied rotation
        # file (RLPE_SETON2012_ROT) a chance to load before any
        # reconstruction, so "Seton 2012" labels reflect real data.
        ensure_rotation_source()
    except Exception as exc:
        # Round 23 audit: surface this as a WarningRecord so the
        # operator sees the backend is unavailable (was previously
        # only a server-log warning). The paleocoordinates view will
        # be empty for this run, which is the correct degraded
        # behaviour.
        _compat.logger.warning(
            "paleo_reconstruction import failed; paleo_coordinates will be empty",
            exc_info=True,
        )
        warnings_out.append(
            _compat._warning_record(
                code="paleo_reconstruction_unavailable",
                message=(
                    "Paleocoordinate reconstruction backend "
                    "(paleo_reconstruction.py) failed to import. "
                    "paleo_coordinates will be empty for this run."
                ),
                entity_type="run",
                evidence_text=str(exc)[:300],
            )
        )
        return [], warnings_out
    for loc in localities:
        mod_lat = loc.get("modern_latitude")
        mod_lon = loc.get("modern_longitude")
        if mod_lat is None or mod_lon is None:
            continue
        # Find the geology context (by locality_id) and read its ma_mid.
        loc_id = loc.get("locality_id")
        geo = geo_by_loc.get(loc_id or "")
        age_ma: float | None = None
        if geo is not None:
            age_ma = geo.get("ma_mid")
            # ma_mid is optional in the schema; fall back to ma_top
            # if ma_mid is missing.
            if age_ma is None:
                age_ma = geo.get("ma_top")
        # Infer the plate from country / locality name. The fallback
        # order in ``infer_plate_id`` is country > locality > coords.
        plate_id = infer_plate_id(
            country=loc.get("country"),
            locality=loc.get("name"),
            modern_lat=float(mod_lat),
            modern_lon=float(mod_lon),
        )
        paleo_lat, paleo_lon = reconstruct_paleo_position(
            modern_lat=float(mod_lat),
            modern_lon=float(mod_lon),
            age_ma=age_ma,
            plate_id=plate_id,
        )
        rec = _compat.PaleoCoordinateRecord(
            paleo_coordinate_id=_compat._stable_id(
                "paleo",
                loc_id,
                mod_lat,
                mod_lon,
                age_ma,
                plate_id,
            ),
            # audit 2026-08-17 (EXP-1): stamp paper_id so xlsx's
            # "论文ID" column isn't blank for paleo rows. The parent
            # locality came from this same paper.
            paper_id=(loc.get("paper_id") or "") if isinstance(loc, dict) else "",
            locality_id=loc_id,
            modern_latitude=float(mod_lat),
            modern_longitude=float(mod_lon),
            reconstruction_age_ma=float(age_ma) if age_ma is not None else None,
            paleo_latitude=float(paleo_lat) if paleo_lat is not None else None,
            paleo_longitude=float(paleo_lon) if paleo_lon is not None else None,
            plate_id=plate_id,
            # audit 2026-09-04 (geo-1): honest provenance — "Seton 2012"
            # only for plates loaded from a real rotation file.
            reconstruction_model=reconstruction_model_label(plate_id),
            method="euler_pole_rotation",
            confidence=0.7 if paleo_lat is not None else 0.0,
            # 2026-09-12: precise failure status (stable plate vs age
            # unknown vs plate unknown) instead of one generic bucket.
            backend_status=(
                "ok" if paleo_lat is not None else explain_paleo_status(plate_id, age_ma)
            ),
            # Phase 63 Plan 6.20 (Bug 6.20) + audit 2026-09-04 (geo-8):
            # the 50 km figure is only meaningful for the published
            # rotation file; embedded approximations must not claim it.
            coordinate_uncertainty_in_meters=(
                50000.0 if reconstruction_model_label(plate_id) == "Seton 2012" else None
            ),
        )
        out.append(rec.model_dump())
    return out, warnings_out
