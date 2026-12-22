"""Paleo plate inference, rotation-source loading, and record enrichment."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from . import _compat

logger = logging.getLogger("rlpe.paleo_reconstruction")


def reconstruction_model_label(plate_id: str | None) -> str:
    """Honest provenance label for a paleo-coordinate produced for
    ``plate_id``: "Seton 2012" only when that plate's table was loaded
    from a real rotation file; "embedded-approximate" otherwise."""
    if plate_id and plate_id in _compat._EXTERNAL_MODEL_PLATES:
        return _compat._MODEL_LABEL_SETON
    return _compat._MODEL_LABEL_EMBEDDED


def ensure_rotation_source() -> int:
    """Load an operator-supplied Seton 2012 rotation file if configured.

    Reads ``RLPE_SETON2012_ROT`` (path to a GPlates ``.rot`` file).
    No-op when unset. When a path is explicitly configured but cannot
    load any plates, approximate reconstruction is disabled instead of
    silently falling back. Idempotent after a successful load.
    Returns the number of plates merged.
    """
    path = os.environ.get("RLPE_SETON2012_ROT")
    if not path:
        _compat._facade()._FAILED_ROTATION_SOURCE_PATH = None
        return 0
    if _compat._EXTERNAL_MODEL_PLATES:
        _compat._facade()._FAILED_ROTATION_SOURCE_PATH = None
        return 0
    merged = _compat._load_seton2012_from_external(path)
    if merged:
        _compat._facade()._FAILED_ROTATION_SOURCE_PATH = None
        logger.info(
            "paleo_reconstruction: %d plate(s) now use real Seton 2012 "
            "rotations from RLPE_SETON2012_ROT",
            merged,
        )
    else:
        _compat._facade()._FAILED_ROTATION_SOURCE_PATH = path
        logger.warning(
            "paleo_reconstruction: configured rotation source %s loaded "
            "0 plates; approximate reconstruction is disabled",
            path,
        )
    return merged


def _configured_rotation_failure() -> str | None:
    """Return the configured path when no usable rotation source exists."""
    path = os.environ.get("RLPE_SETON2012_ROT")
    if not path:
        return None
    if _compat._FAILED_ROTATION_SOURCE_PATH == path:
        return path
    if not _compat._EXTERNAL_MODEL_PLATES and not Path(path).is_file():
        return path
    return None


def _resolve_deprecated_plate(plate_id: str) -> str:
    """Resolve a deprecated plate id (``"Mokoiwi"``, ``"East Gondwana"``)
    to its standard GPlates replacement. Returns ``plate_id`` unchanged
    when it isn't deprecated. Logs at INFO level when a rename happens
    so operators can clean up stale references.
    """
    if plate_id in _compat._DEPRECATED_PLATE_ALIASES:
        replacement = _compat._DEPRECATED_PLATE_ALIASES[plate_id]
        logger.info(
            "paleo_reconstruction: deprecated plate %r -> %r "
            "(Phase 3C B-12 fix: use the standard plate name)",
            plate_id,
            replacement,
        )
        return replacement
    return plate_id


def infer_plate_id(
    country: str | None = None,
    locality: str | None = None,
    modern_lat: float | None = None,
    modern_lon: float | None = None,
) -> str | None:
    """Best-effort plate ID from country/locality/coords.

    Country lookup is the most reliable signal (small curated table
    matches common paper phrases). Locality lookup falls back to
    substring scan when the locality name itself contains the
    country name (e.g. "Favignana, Sicily").
    """
    # 0) Operator extension point — _compat.PLATE_OVERRIDES wins over every
    #    other lookup. Documented as the canonical way for operators
    #    to remap a country to a plate without patching the table.
    #    audit 2026-08-01 (Bug D16): previously this dict was only a
    #    "documentation stub" — infer_plate_id never read it, so
    #    operator additions had no effect on the pipeline.
    if country:
        override = _compat.PLATE_OVERRIDES.get(country)
        if override is not None:
            return override
        # Also honour case-insensitive / whitespace-tolerant overrides
        # so operators can write "Testland" or "testland" interchangeably.
        c_norm = country.strip()
        for k, v in _compat.PLATE_OVERRIDES.items():
            if k.lower() == c_norm.lower():
                return v

    # 0.5) Russia special case — 2026-10-23 (B4 fix). Russia spans two
    # plates: European Russia (Volga basin, Urals — classic Jurassic
    # radiolarian localities) sits on the EURASIA plate, while the
    # Siberian craton localities (Nordvik, Omolon, Viluy, Verkhoyansk,
    # Yakutia) sit on the SIBERIA plate. The old blanket
    # "Russia → Siberia" country mapping rotated every European-Russian
    # paper onto the wrong plate. Route by locality keywords; when no
    # keyword matches, fall through to the coordinate heuristic (which
    # resolves European Russia to the Eurasia bucket) or return None —
    # unknown beats wrong.
    if country and "russia" in country.lower():
        loc_l = (locality or "").lower()
        if re.search(
            r"\b(siberia|siberian|nordvik|omolon|viluy|yakutia"
            r"|verkhoyansk|koryak|kolyma|omulevka)\b",
            loc_l,
        ):
            return "Siberia"

    # 0.6) Japan special case — 2026-10-24 (scientific review). The old
    # "Japan → North China" bucket routing was geologically wrong: most
    # Mesozoic Japanese radiolarian localities are accreted Panthalassa
    # terranes (Mino, Chichibu, Shimanto belts) that were mid-ocean at
    # deposition time, and Cenozoic localities sit on the Japan arc —
    # neither is "North China", and no single embedded-table plate fits
    # both. Like the Russia case: unknown beats wrong — return None so
    # the reconstruction is skipped (modern coordinates are preserved on
    # the record either way). Operators with a real rotation model can
    # still map Japan explicitly via _compat.PLATE_OVERRIDES, which is consulted
    # above.
    if country and country.strip().lower() in {"japan", "japanese"}:
        return None

    # 1) Try country name directly (case-insensitive whole-word)
    if country:
        c_lower = country.strip().lower()
        if c_lower in _compat.COUNTRY_PLATE:
            return _compat.COUNTRY_PLATE[c_lower]
        # Allow CamelCase match: "Italy" in _compat.COUNTRY_PLATE as "italy"
        for k, v in _compat.COUNTRY_PLATE.items():
            if k.lower() == c_lower:
                return v

    # 2) Try locality substring scan for any country keyword
    if locality:
        loc_lower = locality.lower()
        for k, v in _compat.COUNTRY_PLATE.items():
            # Audit 2026-09-04 geo-6: the previous ``k in loc_lower``
            # substring match mis-fired on embedded tokens — e.g.
            # "oman" is a substring of "Romania" so any Romanian
            # locality (Bucovina, Carpathians) was mis-routed to
            # the Arabia plate. Require a word boundary on BOTH
            # sides of the keyword so "Sultanate of Oman" still
            # matches (the keyword is a standalone token) but
            # "Romania" does NOT.
            if re.search(rf"\b{re.escape(k)}\b", loc_lower):
                return v

    # 3) Modern-coord heuristic — very rough bucket assignment
    #    based on approximate modern plate outlines. Only used when
    #    neither country nor locality produced a match.
    #
    #    audit 2026-08-01 (Bug C7): the original bucket order put
    #    Eurasia (lat 25..75, lon -15..60) before Africa (lat
    #    -40..40, lon -25..55), so Mediterranean coordinates such as
    #    Tunisia (35, 10) and Cairo (30, 31) were misassigned to
    #    Eurasia. N. Africa is now extracted FIRST and Eurasia is
    #    tightened to start at lat 40 so the buckets never overlap.
    #
    #    Phase 3C (audit 2026-08-19) B-12 fix: the Pacific basin
    #    bucket now returns "New_Zealand" (was "Mokoiwi"), and the
    #    Indian Ocean bucket returns "Indo-Australian" (was
    #    "East Gondwana").
    if modern_lat is not None and modern_lon is not None:
        # N. Africa (Mediterranean margin) — MUST come before the
        # Eurasia bucket so Tunisia, Egypt, Libya, Algeria coastal
        # sites resolve to Africa rather than Eurasia.
        if -15 <= modern_lon <= 30 and 25 <= modern_lat <= 40:
            return "Africa"
        # Phase 3D (audit 2026-08-19 Bug LLM): fill the lat
        # 25..40 / lon 30..60 gap that previously had no dedicated
        # bucket. Cyprus (35, 33), Israel (32, 35), Jordan (31, 36)
        # and parts of southern Turkey fell through to the broad
        # ``lat -40..40, lon -25..55`` Africa bucket below and were
        # mis-labelled "Africa" when they sit on the Anatolia
        # microplate. The bucket is intentionally tight (lat 35..40,
        # lon 30..45) so it doesn't claim sites on the Levant
        # margin (which still resolve via the country lookup or the
        # N. Africa bucket). Order: AFTER N. Africa (the two
        # buckets don't overlap — N. Africa ends at lon 30,
        # Anatolia starts there) and BEFORE Eurasia (so Anatolia
        # isn't swallowed by the Eurasian bucket once we widen
        # that bucket to lat 35..75 below).
        if 30 <= modern_lon <= 45 and 35 <= modern_lat <= 40:
            return "Anatolia"
        if -130 <= modern_lon <= -60 and 10 <= modern_lat <= 75:
            return "North America"
        # 2026-10-25 (round-6 P1): the 2026-10-24 "Japan → None" fix
        # only guarded the ``country`` special case at the top of this
        # function — coordinate-only records (Mino/Chichibu belt
        # sections, common in radiolarian papers) still fell into the
        # North China bucket below and were rotated onto North China,
        # fabricating paleo-coordinates the 10-24 fix promised never to
        # produce. Same rule, coordinate form: the modern Japanese arc
        # (mainland Hokkaido–Kyushu, lon 130–146, lat 30.5–46) returns
        # None — unknown beats wrong. The range deliberately starts at
        # lon 130 so the Korean peninsula (east coast ~129–130.5E) is
        # not swallowed; Tsushima-strait edge islands may still slip
        # through, which is the conservative direction. _compat.PLATE_OVERRIDES
        # remains the explicit escape hatch.
        if 130 <= modern_lon <= 146 and 30.5 <= modern_lat <= 46:
            return None
        if 100 <= modern_lon <= 160 and 20 <= modern_lat <= 60:
            return "North China"
        if 100 <= modern_lon <= 130 and -20 <= modern_lat <= 30:
            return "South China"
        # Eurasia: tightened to start at lat 40 (i.e. "the southern
        # edge of Europe") so it does NOT overlap with the N. Africa
        # bucket above. Northern Europe (Paris, London, Berlin, etc.)
        # at lat >= 40 still resolves here.
        if -15 <= modern_lon <= 60 and 40 <= modern_lat <= 75:
            return "Eurasia"
        if -25 <= modern_lon <= 55 and -40 <= modern_lat <= 40:
            return "Africa"
        # Phase 3C B-12 fix: was "Mokoiwi".
        if -180 <= modern_lon <= -150 and -60 <= modern_lat <= -30:
            return "New_Zealand"
        # Phase 3C B-12 fix: was "East Gondwana".
        if 110 <= modern_lon <= 160 and -45 <= modern_lat <= -10:
            return "Indo-Australian"
    return None


def explain_paleo_status(plate_id: str | None, age_ma: float | None) -> str:
    """Precise ``backend_status`` for a FAILED paleo reconstruction.

    ``reconstruct_paleo_position`` collapses every failure to
    ``(None, None)``; callers previously reported the generic
    ``"plate_or_age_unknown"`` for all of them. This helper
    distinguishes the actionable cases:

    - ``"age_unknown"``             -- the geology context carried no age
    - ``"plate_unknown"``           -- country/locality did not map to a plate
    - ``"stable_plate_no_rotation"`` -- identity/sparse plate table with no
      published rotations for this age (e.g. Siberia > 50 Ma); real
      rotations can be supplied via ``RLPE_SETON2012_ROT``
    - ``"age_out_of_range"``        -- plate has a table but age exceeds it
    - ``"plate_or_age_unknown"``    -- fallback
    """
    if age_ma is None or age_ma < 0:
        return "age_unknown"
    if not plate_id:
        return "plate_unknown"
    if _compat._configured_rotation_failure() is not None:
        return "rotation_source_unavailable"
    plate = _compat._PLATE_ALIAS.get(plate_id, plate_id)
    plate = _compat._resolve_deprecated_plate(plate)
    poles = _compat.EULER_POLES.get(plate or "")
    if not poles:
        return "plate_unknown"
    ages = [p[0] for p in poles]
    sparse_identity = (
        len(poles) <= 3 and max(ages) <= 250.0 and all(abs(p[3]) <= 1.0 for p in poles)
    )
    if sparse_identity and age_ma > 50.0:
        return "stable_plate_no_rotation"
    if age_ma > max(ages) or age_ma < min(ages):
        return "age_out_of_range"
    return "plate_or_age_unknown"


def reconstruct_paleo_position(
    modern_lat: float | None,
    modern_lon: float | None,
    age_ma: float | None,
    plate_id: str | None = None,
) -> tuple[float | None, float | None]:
    """Reconstruct paleo (lat, lon) for the given age.

    If ``plate_id`` is None, ``infer_plate_id`` is used (which itself
    needs at least one of country/locality/modern coords — call with
    ``modern_lat``/``modern_lon`` to fall back to the coord heuristic).
    Returns (None, None) when plate or age is unsupported.
    """
    if modern_lat is None or modern_lon is None:
        return None, None
    if age_ma is None or age_ma < 0:
        return None, None
    if _compat._configured_rotation_failure() is not None:
        return None, None
    # 2026-10-25 (round-6 P1): the docstring promised plate inference
    # when ``plate_id`` is None, but the code passed ``plate_id or ""``
    # straight to the pole table — direct API callers always got
    # (None, None). Infer from the modern coordinates as documented.
    if not plate_id:
        plate_id = _compat.infer_plate_id(modern_lat=modern_lat, modern_lon=modern_lon)
    # Resolve plate_id via short-form aliasing, then check the
    # Phase 3C back-compat map for "Mokoiwi" / "East Gondwana".
    if plate_id:
        plate_id = _compat._PLATE_ALIAS.get(plate_id, plate_id)
        plate_id = _compat._resolve_deprecated_plate(plate_id)
    euler = _compat._interpolate_euler(plate_id or "", age_ma)
    if euler is None:
        return None, None
    e_lat, e_lon, rot = euler
    return _compat._rotate_point(modern_lat, modern_lon, e_lat, e_lon, rot)


def _load_seton2012_from_external(path: str | os.PathLike) -> int:
    """Load Euler poles from a GPlates ``Seton_etal_2012.rot`` file
    and merge them into ``_compat.EULER_POLES``.

    The function is the optional override path for operators who
    have downloaded the official EarthByte rotation file. When
    the file is missing, the embedded ``_SETON2012_POLES`` are
    used (see Phase 3C B-11 fix — those values are the verified
    EarthByte Seton 2012 poles for the 8 plates we ship absolute
    rotations for). The override here lets an operator drop in a
    different rotation file (e.g. a more recent Seton 2012
    revision or a domain-specific customised file) without
    patching this module.

    The GPlates .rot format is whitespace-separated with one
    reconstruction row per line::

        PlateID AgeMa EulerLat EulerLon Angle(deg)
        101 0.0 0.0 0.0 0.0
        101 10.0 90.0 80.0 0.5
        ...

    Lines starting with ``#`` and blank lines are ignored. Only
    the plates listed in ``_GPLATES_PLATE_IDS`` are merged — any
    other PlateIDs in the file are skipped silently. Returns the
    number of plates merged.
    """
    p = Path(path)
    if not p.exists():
        return 0
    # Mapping from GPlates PlateID to our internal plate name.
    # Only the plates whose Seton 2012 rotation file uses the
    # absolute reference frame are listed here; the relative
    # rotations (Adria, Iberia, Anatolia, etc.) keep their
    # embedded values.
    gplates_plate_ids: dict[int, str] = {
        101: "Africa",
        201: "North America",
        301: "Eurasia",
        501: "India",
        701: "South America",
        801: "Indo-Australian",
        802: "Antarctica",
        901: "New_Zealand",
    }
    by_plate: dict[str, list[tuple[float, float, float, float]]] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            # 2026-10-25 (round-6 P3): GPlates .rot files in the wild
            # often carry float plate ids ("101.0") — int("101.0")
            # raised and the row was skipped silently, so an
            # operator-supplied official Seton2012 file could load
            # ZERO rows and we'd keep the embedded approximation with
            # no signal.
            plate_id = int(float(parts[0]))
            age = float(parts[1])
            e_lat = float(parts[2])
            e_lon = float(parts[3])
            rot = float(parts[4])
        except ValueError:
            continue
        name = gplates_plate_ids.get(plate_id)
        if name is None:
            continue
        by_plate.setdefault(name, []).append((age, e_lat, e_lon, rot))

    merged = 0
    for name, rows in by_plate.items():
        # ``_interpolate_euler`` walks the table in ascending age
        # order (youngest -> oldest). GPlates .rot files store rows
        # in either order, so we sort here to be safe.
        #
        # Audit 2026-09-01 BL-18: an external .rot file with no
        # recognised plate IDs would have produced ``by_plate == {}``
        # and the previous code simply didn't iterate; but if a
        # partially-matched file (e.g. only plate 901) is loaded, the
        # ``for name, rows in by_plate.items()`` loop reaches ``name``
        # whose original ``_compat.EULER_POLES[name]`` had the curated
        # Seton-2012 data — and ``rows=[]`` would *clobber* the curated
        # data with an empty list. All downstream
        # ``reconstruct_paleo_position`` calls for that plate then
        # silently return None and ``enrich_geology_record`` only logs
        # a WARNING. Guard with ``if not rows: continue`` so the
        # curated data is preserved unless the operator supplied real
        # rows.
        if not rows:
            logger.warning(
                "paleo_reconstruction: %r file matched no rotation rows "
                "for plate %r — leaving curated Seton-2012 table intact.",
                p,
                name,
            )
            continue
        _compat.EULER_POLES[name] = sorted(rows, key=lambda r: r[0])
        _compat._EXTERNAL_MODEL_PLATES.add(name)
        merged += 1
        logger.info(
            "paleo_reconstruction: loaded %d rotation rows for plate=%r from %s",
            len(rows),
            name,
            p,
        )
    if merged == 0:
        # 2026-10-25 (round-6 P3): an operator who configured a rotation
        # file that loads ZERO plates (unrecognised ids, parsing drift)
        # silently keeps the embedded approximation — surface it so the
        # configuration problem is diagnosable.
        logger.warning(
            "paleo_reconstruction: %s loaded but merged 0 plates — "
            "keeping embedded Seton-2012 approximation. Check the file "
            "format / plate id column.",
            p,
        )
    return merged


def enrich_geology_record(record: dict[str, Any]) -> None:
    """In-place fill of paleo_* + plate_id + reconstruction_* fields.

    The dict is expected to look like the producer output from
    ``geology_extraction.GeologyRecord.to_dict()`` — latitude /
    longitude / age / country / locality keys present.

    No-op when modern coords or age are missing (we don't guess).
    """
    try:
        # Audit 2026-09-05 (tier3-D4): idempotency guard. The call site
        # moved to ``_finalize_rows`` (both extraction paths); a record
        # already carrying a paleo position must not be re-anchored and
        # double-rotated.
        if record.get("paleo_latitude") is not None:
            return
        # 2026-10-24 (scientific review): embedded-approximate
        # reconstruction is now OPT-IN. The embedded Euler tables mix
        # RELATIVE frames (Adria/Iberia/Anatolia/... are documented
        # "relative to Eurasia/Africa") with absolute ones, route plates
        # by coarse country buckets, and step 10-70 Ma in age — the
        # "embedded-approximate" model label cannot warn a downstream
        # consumer who never reads it. Default OFF: rows keep their
        # modern coordinates (always preserved) and carry NO paleo
        # position, unless the operator supplies a real rotation file
        # (RLPE_SETON2012_ROT — research-grade input) or explicitly
        # opts in (RLPE_PALEO_RECONSTRUCTION=1 — screening-level use).
        _has_real_rot = bool(os.environ.get("RLPE_SETON2012_ROT"))
        _opt_in = os.environ.get("RLPE_PALEO_RECONSTRUCTION", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not _has_real_rot and not _opt_in:
            return
        # Audit 2026-09-04 geo-2: prefer the producer-classified
        # ``modern_latitude`` / ``modern_longitude`` when present.
        # The bare ``latitude`` / ``longitude`` fields hold the
        # FIRST coord found (may be paleo if the section opened with
        # a paleo coordinate) — using them as the Rodrigues rotation
        # anchor would rotate the paleo value AGAIN, producing a
        # "double-rotated" paleo_latitude. Read the classified pair
        # first; fall back to the bare pair only when the producer
        # didn't classify.
        lat = record.get("modern_latitude")
        if lat is None:
            lat = record.get("latitude")
        lon = record.get("modern_longitude")
        if lon is None:
            lon = record.get("longitude")
        age_str = record.get("chronostratigraphy") or record.get("age") or ""
        # Convert age to numeric Ma via the same ICS table used in
        # ``stratigraphy.find_ages_in_text``. We import lazily so this
        # module stays cheap to load.
        from ..stratigraphy import find_ages_in_text

        classifications = find_ages_in_text(age_str)
        if not classifications and record.get("ma_mid") is not None:
            age_ma = float(record["ma_mid"])
        elif not classifications and record.get("ma_top") is not None:
            age_ma = float(record["ma_top"])
        elif classifications:
            # 2026-09-17 (geology review): the oldest match (max ma_mid)
            # let the coarser parent row win on compound ages ("early
            # Albian, Lower Cretaceous" → 120 Ma, outside the stage). Pick
            # the NARROWEST interval instead.
            best = min(
                classifications,
                key=lambda c: abs((getattr(c, "ma_top", 0) or 0) - (getattr(c, "ma_base", 0) or 0)),
            )
            age_ma = best.ma_mid or best.ma_top
        else:
            age_ma = None
        if lat is None or lon is None or age_ma is None:
            return
        plate = _compat.infer_plate_id(
            country=record.get("country"),
            locality=record.get("locality"),
            modern_lat=float(lat),
            modern_lon=float(lon),
        )
        if plate is None:
            return
        # Phase 3C B-12 fix: also route deprecated "Mokoiwi" /
        # "East Gondwana" through the resolver so callers using
        # the old plate name still get a paleo coordinate.
        plate = _compat._resolve_deprecated_plate(plate)
        paleo_lat, paleo_lon = _compat.reconstruct_paleo_position(
            float(lat), float(lon), age_ma, plate_id=plate
        )
        if paleo_lat is None:
            return
        record["plate_id"] = plate
        record["paleo_latitude"] = round(paleo_lat, 4)
        record["paleo_longitude"] = round(paleo_lon, 4)
        record["modern_latitude"] = round(float(lat), 4)
        record["modern_longitude"] = round(float(lon), 4)
        # audit 2026-09-04 (geo-1): honest provenance. "Seton 2012" is
        # only claimed for plates loaded from a real rotation file; the
        # embedded tables are coarse approximations and are labelled as
        # such so downstream consumers can audit (or exclude) them.
        record["reconstruction_model"] = _compat.reconstruction_model_label(plate)
        record["reconstruction_age_ma"] = round(float(age_ma), 2)
    except (TypeError, ValueError, AttributeError, KeyError, ImportError) as exc:
        # Phase 55 audit CRITICAL-3/HIGH-5 fix: narrow to the exceptions
        # that a data-access bug (wrong key name, bad type coercion, missing
        # field) would raise. ImportError from the lazy stratigraphy import
        # is also suppressed here — a missing optional dependency is a
        # deployment issue, not a data bug, and should not crash the per-row
        # enrichment loop. Arithmetic errors (e.g. math domain from Rodrigues
        # rotation, ZeroDivisionError from degenerate Euler poles) raise
        # ValueError which IS in the tuple and is therefore suppressed with
        # a WARNING — this is intentional; the telemetry pipeline degrades
        # them to log-level rather than killing the job. NOT bare Exception:
        # RecursionError and MemoryError propagate so a real crash does not
        # silently produce wrong coordinates.
        #
        # NOTE: Phase 3C (audit 2026-08-19) M-7 fix changes the contract:
        # ``_interpolate_euler`` now raises ValueError for the previously
        # silent "unreachable bracket" case. That ValueError lands here
        # too — we log a WARNING so operators notice but keep the row
        # moving through the pipeline.
        logger.warning(
            "enrich_geology_record failed for record %s: %s — "
            "check Euler pole table / coordinate values",
            record.get("paper_id", "?"),
            exc,
        )
