"""Euler-pole interpolation and finite point rotation."""

from __future__ import annotations

import logging
import math

from . import _compat

logger = logging.getLogger("rlpe.paleo_reconstruction")


def _interpolate_euler(plate: str, age_ma: float):
    """Return (euler_lat, euler_lon, rotation_deg) for ``plate`` at the
    requested age. Linearly interpolates between the two adjacent
    timesteps bracketing ``age_ma``. Returns None when ``plate`` has
    no table or ``age_ma`` is outside the table's age range.

    Phase 62 Plan 5 (Bug 5.16): plates with very short / sparse
    Euler pole tables (Sundaland, Siberia, Iran) are flagged as
    "stable" — their most-recent pole is ~(0,0,0,0) and their
    oldest entry is < 200 Ma. Reconstructing these plates at
    age > 100 Ma silently returned the modern coords via the
    (0,0,0,0) identity pole. We now return None for such requests
    so downstream consumers see "we don't have a reliable
    reconstruction for this plate at this age" rather than a
    fabricated "no motion" answer.

    Phase 3C (audit 2026-08-19) M-7 fix: the previous
    ``_interpolate_euler`` had a silent fallback that returned the
    modern identity pole when the bracketing loop didn't find a
    match (lines 392-409 of the pre-Phase-3C file). Callers could
    receive ``paleo_lat == modern_lat`` with no signal that the
    table was unable to reconstruct the requested age. The new
    code raises ``ValueError`` for the unreachable case (1-entry
    table falls through, multi-entry table didn't bracket — both
    indicate a corrupted or out-of-range age). Out-of-range ages
    (> table_max_age) and stable-plate rejections still return
    ``None`` so callers can keep using the optional API.
    """
    poles = _compat.EULER_POLES.get(plate)
    if not poles:
        return None
    # audit 2026-09-04 (geo-1): refuse LARGE spin-axis rotations for
    # non-polar plates — they cannot move latitude, so a table built
    # from them fabricates paleo-latitudes. (Small spin-axis rows are
    # a legitimate idiom for plates that genuinely barely move.)
    if plate not in _compat._POLAR_PLATES and any(
        abs(abs(e_lat) - 90.0) < _compat._SPIN_AXIS_TOLERANCE_DEG
        and abs(_rot) > _compat._SPIN_AXIS_MAX_ROTATION_DEG
        for (_age, e_lat, _e_lon, _rot) in poles
    ):
        logger.warning(
            "paleo_reconstruction: plate %r has spin-axis Euler poles "
            "(|lat| within %s° of 90) — latitude-unmoving rotations; "
            "refusing to fabricate paleo-coordinates. Supply a real "
            "rotation file via RLPE_SETON2012_ROT.",
            plate,
            _compat._SPIN_AXIS_TOLERANCE_DEG,
        )
        return None
    # poles is sorted by age descending (younger -> older).
    ages = [p[0] for p in poles]
    age_min, age_max = min(ages), max(ages)
    # Out-of-range ages are a documented "we don't have this far
    # back" answer; return None so ``reconstruct_paleo_position``
    # can degrade gracefully.
    if age_ma < age_min or age_ma > age_max:
        return None
    # Phase 62 Plan 5 (Bug 5.16): refuse to reconstruct known-stable
    # plates far in the past. The heuristic for "stable" is:
    #   * <= 3 reconstruction timesteps in the table, AND
    #   * oldest timestep <= 250 Ma, AND
    #   * BOTH the most-recent AND the oldest pole are identity
    #     rotations (abs(rotation) <= 1.0°). Either end being a real
    #     rotation means the plate has measurable motion in the
    #     table and we should interpolate rather than refuse.
    if (
        len(poles) <= 3
        and age_max <= 250.0
        and abs(poles[0][3]) <= 1.0
        and abs(poles[-1][3]) <= 1.0
    ):
        if age_ma > 50.0:
            return None
    # Single-entry table (rare, but legal): the only pole IS the
    # answer. Returning it here avoids the unreachable-loop fallback.
    if len(poles) == 1:
        return poles[0][1:]
    # Find the two adjacent timesteps bracketing age_ma. Note poles[i]
    # is the YOUNGER end (smaller age) and poles[i+1] is the OLDER
    # end (larger age). The bracket condition is
    # ``age_old >= age_ma >= age_young``.
    for i in range(len(poles) - 1):
        age_y, lat_y, lon_y, rot_y = poles[i]
        age_o, lat_o, lon_o, rot_o = poles[i + 1]
        if age_y <= age_ma <= age_o:
            # audit 2026-07-31: t was computed as
            # ``(age_o - age_ma)/(age_o - age_y)`` — INVERTED. A query
            # exactly on a timestep (age_ma == age_y) got t=1, i.e.
            # the OLDER adjacent pole, so every exact-timestep
            # reconstruction (e.g. Adria at 200 Ma) silently used the
            # 250 Ma pole. t=0 must mean "the younger pole" (the
            # timestep the query sits on), t=1 the older one.
            t = (age_ma - age_y) / (age_o - age_y) if age_o != age_y else 0.0
            return (
                lat_y * (1 - t) + lat_o * t,
                _compat._interp_lon(lon_y, lon_o, t),
                rot_y * (1 - t) + rot_o * t,
            )
    # Phase 3C M-7 fix: if the loop above didn't bracket age_ma,
    # the table is corrupted or the caller passed an age outside
    # [age_min, age_max] that escaped the guard at the top.
    # Raise rather than silently returning the modern pole.
    raise ValueError(
        f"_interpolate_euler invariant violated for plate={plate!r}, "
        f"age_ma={age_ma}: table has {len(poles)} entries with "
        f"age range [{age_min}, {age_max}] but age_ma={age_ma} did not "
        "match any bracket. This should be unreachable — please file a "
        "bug at the M-7 silent-fallback regression."
    )


def _interp_lon(lon_a: float, lon_b: float, t: float) -> float:
    """Linear interpolation of longitudes, taking the shorter arc."""
    diff = ((lon_b - lon_a + 540) % 360) - 180
    return (lon_a + diff * t + 540) % 360 - 180


def _rotate_point(
    lat: float, lon: float, euler_lat: float, euler_lon: float, rot_deg: float
) -> tuple[float, float]:
    """Apply a finite rotation to a (lat, lon) point around an Euler pole.

    Standard 3-D vector rotation: convert the point to a unit vector,
    rotate it around the axis vector of the Euler pole by ``rot_deg``
    using the vector form of Rodrigues' formula, then convert back to
    (lat, lon).

    audit 2026-07-31: the previous "spherical" implementation was not
    a valid rotation — it did not preserve vector length (rotating
    (0°N,0°E) by 30° around the north pole returned latitude -63.4°
    instead of 0°) so EVERY paleo-coordinate produced by
    ``reconstruct_paleo_position`` was wrong. The vector form below is
    the standard finite rotation (see e.g. Cox & Hart, Plate
    Tectonics, ch. 5).
    """
    if rot_deg == 0.0:
        return lat, lon
    phi = math.radians(lat)
    lam = math.radians(lon)
    phi_p = math.radians(euler_lat)
    lam_p = math.radians(euler_lon)
    omega = math.radians(rot_deg)

    # Point on the unit sphere (x = cos(lat)cos(lon), y = cos(lat)sin(lon), z = sin(lat)).
    p = (
        math.cos(phi) * math.cos(lam),
        math.cos(phi) * math.sin(lam),
        math.sin(phi),
    )
    # Rotation axis: unit vector pointing at the Euler pole.
    k = (
        math.cos(phi_p) * math.cos(lam_p),
        math.cos(phi_p) * math.sin(lam_p),
        math.sin(phi_p),
    )
    # Rodrigues' rotation formula (vector form):
    #   p' = p cos ω + (k × p) sin ω + k (k·p)(1 − cos ω)
    c = math.cos(omega)
    s = math.sin(omega)
    kd = 1.0 - c
    kx, ky, kz = k
    px, py, pz = p
    dot = kx * px + ky * py + kz * pz
    cross = (ky * pz - kz * py, kz * px - kx * pz, kx * py - ky * px)
    rx = px * c + cross[0] * s + kx * dot * kd
    ry = py * c + cross[1] * s + ky * dot * kd
    rz = pz * c + cross[2] * s + kz * dot * kd

    lat_new = math.degrees(math.atan2(rz, math.sqrt(rx * rx + ry * ry)))
    lon_new = math.degrees(math.atan2(ry, rx))
    return lat_new, lon_new
