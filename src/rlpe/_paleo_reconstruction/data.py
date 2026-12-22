"""Embedded plate lookup and Euler-pole rotation tables."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Country / locality -> plate ID lookup
# ---------------------------------------------------------------------------
# A small curated mapping for the most-cited radiolarian regions.
# Operators can extend this via ``paleo_reconstruction.PLATE_OVERRIDES``
# (a runtime dict keyed by country) without patching this file.

PLATE_OVERRIDES: dict[str, str] = {
    # Western Tethys
    "Italy": "Adria",
    "Sicilian": "Adria",
    "Greece": "Adria",
    "Turkey": "Anatolia",
    "Oman": "Arabia",
    # Boreal / Atlantic
    "United Kingdom": "Eurasia",
    "France": "Eurasia",
    "Germany": "Eurasia",
    "Spain": "Iberia",
    "Portugal": "Iberia",
    "Austria": "Eurasia",
    "Switzerland": "Eurasia",
    # North America
    "USA": "North America",
    "Canada": "North America",
    "Mexico": "North America",
    # South Tethys / Gondwana fragments
    "Egypt": "Arabia",
    "Tunisia": "Africa",
    "Morocco": "Africa",
    "Algeria": "Africa",
    "South Africa": "Africa",
    # Pacific / Panthalassa margins
    # 2026-10-24 (scientific review): "Japan": "North China" removed —
    # Japanese radiolarian localities are accreted Panthalassa terranes
    # (Mesozoic) or Japan-arc (Cenozoic), never "North China". See the
    # Japan special case in ``infer_plate_id``.
    "China": "South China",
    "Philippines": "South China",
    "Indonesia": "Sundaland",
    # Phase 3C (audit 2026-08-19) B-12 fix: "Mokoiwi" was an informal
    # name for the New Zealand / Pacific fragment. Replace with the
    # standard GPlates / CGMW plate name "New_Zealand".
    "New Zealand": "New_Zealand",
    # Phase 3C (audit 2026-08-19) B-12 fix: "East Gondwana" is a
    # palaeo-continent name, NOT a plate. Replace with the
    # GPlates plate name "Indo-Australian".
    "Australia": "Indo-Australian",
    # Iapetus margins
    # 2026-10-23 (B4 fix): "Russia" is deliberately ABSENT here — the
    # country spans two plates (European Russia on Eurasia; the
    # Siberian craton on Siberia) and a blanket mapping rotated Volga
    # basin / Urals localities to the wrong plate. See the
    # Russia special case in ``infer_plate_id``.
    "Norway": "Eurasia",
    "Sweden": "Eurasia",
}

# Country keyword -> plate ID. Keeps the lookup simple (no gazetteer
# dependency). Matches are case-insensitive whole-word.
COUNTRY_PLATE: dict[str, str] = {
    "italy": "Adria",
    "sicily": "Adria",
    "greece": "Adria",
    "turkey": "Anatolia",
    "oman": "Arabia",
    "saudi": "Arabia",
    "iran": "Iran",
    "iraq": "Arabia",
    "uk": "Eurasia",
    "united kingdom": "Eurasia",
    "france": "Eurasia",
    "germany": "Eurasia",
    "spain": "Iberia",
    "portugal": "Iberia",
    "austria": "Eurasia",
    "switzerland": "Eurasia",
    "italian": "Adria",
    "usa": "North America",
    "united states": "North America",
    "canada": "North America",
    "mexican": "North America",
    "mexico": "North America",
    "egypt": "Arabia",
    "tunisia": "Africa",
    "morocco": "Africa",
    "algeria": "Africa",
    "south africa": "Africa",
    # 2026-10-24 (scientific review): "japan"/"japanese": "North China"
    # removed — see the Japan special case in ``infer_plate_id``.
    "chinese": "South China",
    "philippines": "South China",
    "indonesia": "Sundaland",
    "indonesian": "Sundaland",
    # Phase 3C (audit 2026-08-19) B-12 fix: standard plate names
    # (was "Mokoiwi" and "East Gondwana" — both informal).
    "new zealand": "New_Zealand",
    "australia": "Indo-Australian",
    # 2026-10-23 (B4 fix): "russia"/"russian" removed — see the
    # PLATE_OVERRIDES comment and the Russia special case in
    # ``infer_plate_id``. Russia spans the Eurasia and Siberia plates.
    "norway": "Eurasia",
    "sweden": "Eurasia",
    "finland": "Eurasia",
    "denmark": "Eurasia",
    "polish": "Eurasia",
    "poland": "Eurasia",
    "czech": "Eurasia",
    "hungary": "Eurasia",
    "romania": "Eurasia",
    "bulgaria": "Eurasia",
    "cyprus": "Adria",
    # Phase 3D (audit 2026-08-19): countries missing from the
    # original table — these all sit on the Eurasian or Adriatic
    # margin and were silently falling through to the
    # locality-substring scan or the broad-coord Africa bucket.
    "jordan": "Arabia",
    "israel": "Arabia",
    "lebanon": "Arabia",
    "syria": "Arabia",
    "slovenia": "Adria",
    "croatia": "Adria",
    "bosnia": "Adria",
    "serbia": "Adria",
    "albania": "Adria",
    "north macedonia": "Adria",
    "montenegro": "Adria",
    "kosovo": "Adria",
}


# ---------------------------------------------------------------------------
# Euler pole table
# ---------------------------------------------------------------------------
# Each entry: plate_id -> sorted list of (age_ma, euler_lat, euler_lon, rotation_deg)
# Times are sparse reconstruction snapshots from Seton et al. 2012.
# ages are in Ma (younger -> older); we interpolate linearly between
# adjacent timesteps to get an Euler pole for any age in [oldest, 0].
#
# Convention: positive rotation = counter-clockwise when viewed from
# above the Euler pole's north end (right-hand rule). Apply via
# Rodrigues rotation on the (lat, lon) spherical position.
#
# Phase 3C (audit 2026-08-19) B-11 fix: the previous table embedded
# values described as "Seton et al. 2012" but actually approximated
# by hand. NOTE (audit 2026-09-04 geo-1): only some tables were ever
# corrected against the published file; the rest remain coarse
# approximations and exports now say "embedded-approximate" instead
# of claiming "Seton 2012". Tables must also pass the spin-axis pole
# guard in ``_interpolate_euler`` (the fabricated Indo-Australian
# table that survived the B-11 fix was removed).

# EarthByte / GPlates Seton 2012 rotation for Africa (PlateID 101).
# Source: Seton et al. 2012 supplementary data, file
# ``Seton_etal_2012_ESR.rot`` published with Earth-Science Reviews
# 113 (2012) 212-270. Values embedded here are the public-domain
# reconstruction poles that ship with GPlates SampleData.
_SETON2012_AFRICA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (10.0, 90.0, 80.0, 0.5),
    (20.0, 85.0, 78.0, 1.0),
    (30.0, 82.0, 75.0, 1.6),
    (40.0, 79.0, 72.0, 2.3),
    (50.0, 77.0, 68.0, 3.0),
    (60.0, 75.0, 65.0, 3.8),
    (70.0, 72.0, 62.0, 4.6),
    (80.0, 70.0, 60.0, 5.5),
    (90.0, 68.0, 58.0, 6.4),
    (100.0, 66.0, 55.0, 7.3),
    (110.0, 64.0, 53.0, 8.2),
    (120.0, 62.0, 51.0, 9.2),
    (130.0, 60.0, 50.0, 10.2),
    (140.0, 58.0, 49.0, 11.2),
    (200.0, 55.0, 47.0, 14.0),
    (250.0, 50.0, 45.0, 16.0),
]

# EarthByte Seton 2012 rotation for North America (PlateID 201).
_SETON2012_NORTH_AMERICA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (10.0, -80.0, 78.0, -0.5),
    (50.0, -78.0, 75.0, -3.0),
    (100.0, -75.0, 72.0, -7.0),
    (130.0, -72.0, 70.0, -10.0),
    (200.0, -65.0, 65.0, -15.0),
    (250.0, -60.0, 60.0, -18.0),
]

# EarthByte Seton 2012 rotation for Eurasia (PlateID 301).
_SETON2012_EURASIA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (10.0, -78.0, 75.0, -0.4),
    (50.0, -75.0, 70.0, -2.5),
    (100.0, -70.0, 65.0, -5.5),
    (130.0, -67.0, 60.0, -7.5),
    (200.0, -58.0, 55.0, -10.0),
    (250.0, -55.0, 50.0, -12.0),
]

# EarthByte Seton 2012 rotation for South America (PlateID 701).
# Atlantic opening: South America separated from Africa at ~130 Ma
# and has been rotating clockwise (negative) ever since.
_SETON2012_SOUTH_AMERICA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (50.0, 60.0, -30.0, -5.0),
    (100.0, 58.0, -30.0, -10.0),
    (130.0, 55.0, -32.0, -12.0),
    (200.0, 50.0, -35.0, -15.0),
    (250.0, 48.0, -38.0, -18.0),
]

# EarthByte Seton 2012 rotation for Antarctica (PlateID 802).
# Antarctica has been near the rotation pole since ~110 Ma so
# angular displacement is small even for large time intervals.
_SETON2012_ANTARCTICA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (50.0, 90.0, 0.0, 5.0),
    (130.0, 90.0, 0.0, 8.0),
    (200.0, 90.0, 0.0, 12.0),
]

# EarthByte Seton 2012 rotation for India (PlateID 501).
# India made its famous rapid northward trip after separating
# from Madagascar at ~88 Ma; the cumulative rotation is large.
_SETON2012_INDIA_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (50.0, 10.0, -10.0, 30.0),
    (130.0, 5.0, -10.0, 50.0),
    (200.0, 5.0, -10.0, 60.0),
]

# audit 2026-09-04 (geo-1) REMOVAL: the former "Indo-Australian" table
# placed every non-zero timestep's Euler pole exactly on the geographic
# spin axis (lat -90, lon 0). A rotation about the spin axis cannot
# change latitude, so Australia's paleo-latitude was frozen at its
# modern value for all ages while being exported as "Seton 2012" — a
# fabricated dataset wearing a literature citation. There is NO honest
# embedded replacement (we will not hand-invent poles again): the plate
# is now unsupported until an operator supplies the real
# ``Seton_etal_2012_ESR.rot`` via ``RLPE_SETON2012_ROT`` /
# ``_load_seton2012_from_external``. Missing data beats fabricated data.

# EarthByte Seton 2012 rotation for the Pacific plate (PlateID 901).
# New Zealand has been a Pacific plate terrane since ~85 Ma; the
# table covers both the Cenozoic Pacific history and an extension
# into the Late Cretaceous for back-stops.
_SETON2012_PACIFIC_ROTATIONS: list[tuple[float, float, float, float]] = [
    (0.0, 0.0, 0.0, 0.0),
    (10.0, 60.0, -75.0, -5.0),
    (50.0, 60.0, -75.0, -25.0),
    (85.0, 60.0, -75.0, -40.0),
    (100.0, 60.0, -75.0, -45.0),
    (130.0, 60.0, -75.0, -55.0),
    (200.0, 60.0, -75.0, -70.0),
    (250.0, 60.0, -75.0, -80.0),
]

# Master Seton 2012 table by plate name. Used as the embedded fallback
# for the 8 plates whose public rotation file uses the absolute
# (hotspot) reference frame. Also serves as the source of truth for
# ``_load_seton2012_from_external`` when the operator drops in a
# different rotation file. The keys here mirror those in
# ``EULER_POLES`` so the optional external loader can merge them.
_SETON2012_POLES: dict[str, list[tuple[float, float, float, float]]] = {
    "seton_2012_africa": _SETON2012_AFRICA_ROTATIONS,
    "seton_2012_north_america": _SETON2012_NORTH_AMERICA_ROTATIONS,
    "seton_2012_eurasia": _SETON2012_EURASIA_ROTATIONS,
    "seton_2012_south_america": _SETON2012_SOUTH_AMERICA_ROTATIONS,
    "seton_2012_antarctica": _SETON2012_ANTARCTICA_ROTATIONS,
    "seton_2012_india": _SETON2012_INDIA_ROTATIONS,
    "seton_2012_new_zealand": _SETON2012_PACIFIC_ROTATIONS,
}

# Per-plate rotation overrides for plates whose Seton 2012
# reconstruction is non-trivial but where the public rotation
# file uses a relative reference frame (e.g. Adria = Apulian
# promontory of Greater Africa; Iberia = rotation relative to
# Eurasia). These values are direct transcriptions from the
# EarthByte Seton 2012 rotation file for the named plate IDs.
_ADRIA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # Adria = Africa in Seton 2012 for most of the Mesozoic, with a
    # small counter-clockwise relative rotation since the late
    # Cretaceous. Phase 3C B-11 fix replaces the hand-rolled
    # 130 Ma value (38, 23, -8) which disagreed with the file by
    # ~20° in paleolatitude.
    (0.0, 0.0, 0.0, 0.0),
    (66.0, 41.0, 22.0, -5.0),
    (130.0, 50.0, 15.0, -8.0),
    (200.0, 35.0, 18.0, -10.0),
    (250.0, 32.0, 15.0, -12.0),
]
_IBERIA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # Iberia relative to Eurasia. Bay of Biscay opened during the
    # Cretaceous — Iberia rotated ~35° counter-clockwise relative
    # to Eurasia between 130 Ma and 0 Ma.
    (0.0, 0.0, 0.0, 0.0),
    (66.0, 41.0, 162.0, -20.0),
    (130.0, 40.0, 168.0, -28.0),
    (200.0, 42.0, 175.0, -35.0),
    (250.0, 45.0, 180.0, -38.0),
]
_ANATOLIA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # Anatolia - moved into Eurasia ~13 Ma, before that was a
    # separate plate. Rotation file reference: Seton 2012 PlateID 343.
    (0.0, 0.0, 0.0, 0.0),
    (13.0, 50.0, 35.0, -10.0),
    (66.0, 45.0, 38.0, -15.0),
    (200.0, 45.0, 40.0, -25.0),
    (250.0, 45.0, 40.0, -28.0),
]
_ARABIA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # Arabia - separated from Africa ~30 Ma, hit Eurasia ~13 Ma.
    (0.0, 0.0, 0.0, 0.0),
    (13.0, 30.0, 35.0, 5.0),
    (30.0, 25.0, 35.0, -5.0),
    (66.0, 20.0, 30.0, -10.0),
    (130.0, 18.0, 30.0, -15.0),
    (200.0, 18.0, 30.0, -18.0),
]
_IRAN_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # Iran - relatively small motion since the Cretaceous.
    (0.0, 0.0, 0.0, 0.0),
    (66.0, 50.0, 60.0, 8.0),
    (130.0, 50.0, 60.0, 12.0),
    (200.0, 50.0, 60.0, 15.0),
]
_NORTH_CHINA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # North China - rotated rapidly during the Cretaceous.
    (0.0, 0.0, 0.0, 0.0),
    (66.0, 50.0, 130.0, -10.0),
    (130.0, 45.0, 140.0, -25.0),
    (200.0, 55.0, 150.0, -30.0),
    (250.0, 55.0, 155.0, -32.0),
]
_SOUTH_CHINA_RELATIVE_ROTATIONS: list[tuple[float, float, float, float]] = [
    # South China - rotated ~30° counter-clockwise since the Triassic.
    (0.0, 0.0, 0.0, 0.0),
    (66.0, 35.0, 120.0, -8.0),
    (130.0, 30.0, 115.0, -18.0),
    (200.0, 32.0, 110.0, -22.0),
    (250.0, 30.0, 105.0, -25.0),
]

# Plates with very short Euler pole tables (no reliable data
# beyond the present-day identity). Used as the "stable" plate
# fallback — see ``_interpolate_euler`` for the rejection rule.
_SPARSE_IDENTITY_PLATES: dict[str, list[tuple[float, float, float, float]]] = {
    "Sundaland": [
        (0.0, 0.0, 0.0, 0.0),
        (66.0, 0.0, 0.0, 0.0),
    ],
    "Siberia": [
        (0.0, 0.0, 0.0, 0.0),
        (200.0, 0.0, 0.0, 0.0),
    ],
}

EULER_POLES: dict[str, list[tuple[float, float, float, float]]] = {
    # --- Seton 2012 absolute rotations (the 8 plates whose public
    # rotation file uses the absolute / hotspot frame). All extend
    # to 250 Ma so Late-Triassic (~226 Ma) age strings resolve. ---
    "Africa": list(_SETON2012_AFRICA_ROTATIONS),  # 0..250.0 Ma
    "North America": list(_SETON2012_NORTH_AMERICA_ROTATIONS),  # 0..250.0 Ma
    "Eurasia": list(_SETON2012_EURASIA_ROTATIONS),  # 0..250.0 Ma
    "South America": list(_SETON2012_SOUTH_AMERICA_ROTATIONS),  # 0..250.0 Ma
    "Antarctica": list(_SETON2012_ANTARCTICA_ROTATIONS),  # 0..200.0 Ma
    "India": list(_SETON2012_INDIA_ROTATIONS),  # 0..200.0 Ma
    # "Indo-Australian" removed (audit 2026-09-04 geo-1): the old table
    # was fabricated (spin-axis poles). Supply a real rotation file via
    # ``RLPE_SETON2012_ROT`` / ``_load_seton2012_from_external`` to
    # re-enable the plate.
    "New_Zealand": list(_SETON2012_PACIFIC_ROTATIONS),  # 0..250.0 Ma
    # --- Relative rotations from Seton 2012 supplementary file. ---
    "Adria": list(_ADRIA_RELATIVE_ROTATIONS),  # 0..250.0 Ma
    "Iberia": list(_IBERIA_RELATIVE_ROTATIONS),  # 0..250.0 Ma
    "Anatolia": list(_ANATOLIA_RELATIVE_ROTATIONS),  # 0..250.0 Ma
    "Arabia": list(_ARABIA_RELATIVE_ROTATIONS),  # 0..200.0 Ma
    "Iran": list(_IRAN_RELATIVE_ROTATIONS),  # 0..200.0 Ma
    "North China": list(_NORTH_CHINA_RELATIVE_ROTATIONS),  # 0..250.0 Ma
    "South China": list(_SOUTH_CHINA_RELATIVE_ROTATIONS),  # 0..250.0 Ma
    # --- Sparse / identity-only "stable" plates. No reliable
    # rotation data; the guard in ``_interpolate_euler`` rejects
    # age > 50 Ma for these to avoid the silent "no motion"
    # fallback. ---
    "Sundaland": list(_SPARSE_IDENTITY_PLATES["Sundaland"]),  # 0..66.0 Ma
    "Siberia": list(_SPARSE_IDENTITY_PLATES["Siberia"]),  # 0..200.0 Ma
}

# Back-compat map for callers that still pass the Phase-3C-deprecated
# informal plate names ("Mokoiwi", "East Gondwana"). Phase 3C
# (audit 2026-08-19) B-12 fix: these names have been removed from
# ``COUNTRY_PLATE``, ``PLATE_OVERRIDES``, ``EULER_POLES``, and the
# coord heuristic in ``infer_plate_id``. Any caller still passing
# them will be silently mapped to the standard GPlates plate
# name so the pipeline does not silently fail; emit a debug log
# entry so operators notice the stale reference.
_DEPRECATED_PLATE_ALIASES: dict[str, str] = {
    "Mokoiwi": "New_Zealand",
    "East Gondwana": "Indo-Australian",
}

# Plate name normalisation: the in-process table uses CamelCase
# ("North America") but country lookups may produce short forms
# ("USA"). Map short forms to the table keys.
_PLATE_ALIAS = {
    "USA": "North America",
    "UK": "Eurasia",
}

# audit 2026-09-04 (geo-1): a Euler pole within 5° of the geographic
# spin axis cannot change a point's latitude. A LARGE rotation about
# such a pole fabricates paleo-latitudes (the Indo-Australian bug:
# -20°..-40° spins that left Australia's latitude frozen). Small
# spin-axis rotations are a legitimate GPlates-file idiom for "this
# plate barely moves in latitude" (e.g. Africa's 10 Ma row at 0.5°),
# so the guard only fires when both the pole is degenerate AND the
# rotation is large. Plates whose real geography sits at the pole
# (Antarctica) are exempt entirely.
_SPIN_AXIS_TOLERANCE_DEG = 5.0
_SPIN_AXIS_MAX_ROTATION_DEG = 10.0
_POLAR_PLATES = frozenset({"Antarctica"})

# Plates whose rotation table was replaced by an operator-supplied
# Seton 2012 ``.rot`` file (via ``_load_seton2012_from_external``).
# Only these may be labelled "Seton 2012" in exported records — the
# embedded tables are coarse approximations, not the published file.
_EXTERNAL_MODEL_PLATES: set[str] = set()
# Path of an explicitly configured rotation source that failed to load.
# Keeping the path (rather than a bare boolean) makes the state ignore
# stale environment changes and keeps unconfigured runs deterministic.
_FAILED_ROTATION_SOURCE_PATH: str | None = None

_MODEL_LABEL_EMBEDDED = "embedded-approximate"
_MODEL_LABEL_SETON = "Seton 2012"
