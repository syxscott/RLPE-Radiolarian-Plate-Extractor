"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gbdb import Any, Counter, Path


def build_index(
    fossils_csv: str | Path,
    sections_csv: str | Path | None,
    db_path: str | Path,
) -> dict[str, Any]:
    """Build the SQLite index from the two snapshot CSV exports.

    Returns a small report dict (row counts, alias hits, duration) and
    logs progress. The database is rebuilt from scratch each call.
    """
    from .gbdb import (
        _FORMATION_ROMANISATION_ALIASES,
        _FOSSIL_COLUMNS,
        LICENSE,
        SOURCE_DOI,
        SOURCE_NAME,
        SOURCE_URL,
        SOURCE_VERSION,
        Counter,
        Path,
        _canonical_province,
        _iter_csv,
        _to_float,
        fold_formation,
        json,
        logger,
        normalize_species_key,
        re,
        sqlite3,
    )

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    # 2026-10-25 (round-7 P2): build into a temp file and atomically
    # replace — an in-place build that crashed left a truncated index
    # at the final path (exists() passed, every later run failed).
    build_path = db_path.with_name(db_path.name + ".build-tmp")

    # formation fold-key accumulator: display counter, provinces, coords,
    # ref years (from fossils) + interval/section stats (from sections).
    # NOTE: form_display keys are (fold_key, display_spelling) tuples so
    # each fold can rank its own spelling variants — CI mypy caught the
    # Counter[str] annotation mismatch (round: CI 40163790344).
    form_display: Counter[tuple[str, str]] = Counter()
    form_prov: dict[str, Counter[str]] = {}
    form_lat: dict[str, list[float]] = {}
    form_lon: dict[str, list[float]] = {}
    form_years: dict[str, Counter[str]] = {}
    form_sections: Counter[str] = Counter()
    # 2026-10-25 (round-7 P2): best raw spelling per fold from the
    # sections table — folds appearing ONLY there previously surfaced
    # their lowercase fold key as the display name.
    sec_display: dict[str, Counter[str]] = {}
    form_intervals: dict[str, Counter[str]] = {}
    alias_hits: Counter[str] = Counter()

    if build_path.exists():
        build_path.unlink()
    conn = sqlite3.connect(build_path)
    try:
        conn.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE fossils (
                id INTEGER PRIMARY KEY,
                species TEXT NOT NULL,
                genus TEXT NOT NULL,
                epithet TEXT,
                species_raw TEXT,
                fossil_group TEXT,
                section_name TEXT,
                country TEXT,
                province TEXT,
                county TEXT,
                latitude REAL,
                longitude REAL,
                formation TEXT,
                lithology TEXT,
                ref_year TEXT,
                ref_title TEXT,
                ref_journal TEXT
            );
            CREATE TABLE formations (
                fold_key TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                aliases TEXT NOT NULL,
                occurrence_count INTEGER NOT NULL,
                section_count INTEGER NOT NULL,
                provinces TEXT NOT NULL,
                lat_mean REAL,
                lon_mean REAL,
                early_intervals TEXT NOT NULL,
                ref_years TEXT NOT NULL
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )

        n_fossil = 0
        batch: list[tuple] = []
        # 2026-10-25 self-review P2: province case variants ("Jiangxi" /
        # "jiangxi" / "JiangXi") must not surface as duplicate list
        # entries. Accumulate observed spellings per case-folded key,
        # then rewrite every variant to the most frequent spelling.
        prov_case: dict[str, Counter[str]] = {}
        for row in _iter_csv(fossils_csv, _FOSSIL_COLUMNS):
            raw_species = (row.get("fossil species") or "").strip()
            genus, epithet, key = normalize_species_key(raw_species)
            if genus is None:
                continue
            formation_raw = (row.get("Formation") or "").strip()
            fold = fold_formation(formation_raw)
            raw_letters = re.sub(r"[^a-z]", "", formation_raw.lower())
            # 2026-10-25 (round-7 P2): count only rows an ALIAS TABLE
            # entry remapped — the old inequality check also counted
            # every "Xxx Formation" suffix strip, inflating the report.
            if fold is not None and _FORMATION_ROMANISATION_ALIASES.get(raw_letters) == fold:
                alias_hits[fold] += 1
            province = _canonical_province(row.get("Province"))
            if province:
                prov_case.setdefault(province.lower(), Counter())[province] += 1
            lat = _to_float(row.get("LatitudeDecimal"))
            lon = _to_float(row.get("LongitudeDecimal"))
            year = (row.get("RefPublicationYear") or "").strip()
            batch.append(
                (
                    key,
                    genus,
                    epithet,
                    raw_species,
                    (row.get("FossilGroup") or "").strip() or None,
                    (row.get("SectionName") or "").strip() or None,
                    (row.get("Country") or "").strip() or None,
                    province,
                    (row.get("County") or "").strip() or None,
                    lat,
                    lon,
                    fold,
                    (row.get("Lithology") or "").strip() or None,
                    year or None,
                    (row.get("RefTitle") or "").strip() or None,
                    (row.get("RefJournalOrBookTitle") or "").strip() or None,
                )
            )
            n_fossil += 1
            if fold is not None:
                display = formation_raw.strip().strip('"').strip()
                form_display[(fold, display)] += 1
                pc = form_prov.setdefault(fold, Counter())
                if province:
                    pc[province] += 1
                # 2026-12-14 (audit import_norm P1-7): the index averaged
                # every row, including the (0, 0) placeholders the snapshot
                # carries, so a formation's lat_mean/lon_mean was dragged
                # toward the Gulf of Guinea. admin_resolver.resolve_admin
                # already excludes (0, 0) explicitly; the index now uses the
                # same rule (plus a range check on the raw values).
                if (
                    lat is not None
                    and lon is not None
                    and -90.0 <= lat <= 90.0
                    and -180.0 <= lon <= 180.0
                    and not (abs(lat) < 1e-9 and abs(lon) < 1e-9)
                ):
                    form_lat.setdefault(fold, []).append(lat)
                    form_lon.setdefault(fold, []).append(lon)
                if year:
                    form_years.setdefault(fold, Counter())[year] += 1
            if len(batch) >= 5000:
                conn.executemany(
                    "INSERT INTO fossils (species, genus, epithet, species_raw,"
                    " fossil_group, section_name, country, province, county,"
                    " latitude, longitude, formation, lithology, ref_year,"
                    " ref_title, ref_journal) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                batch = []
        if batch:
            conn.executemany(
                "INSERT INTO fossils (species, genus, epithet, species_raw,"
                " fossil_group, section_name, country, province, county,"
                " latitude, longitude, formation, lithology, ref_year,"
                " ref_title, ref_journal) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
        logger.info("GBDB index: %d fossil rows ingested", n_fossil)

        # Province case canonicalisation: rewrite every variant spelling
        # in the fossils table to the most frequent form of its
        # case-folded key (e.g. 'jiangxi'/'JiangXi' -> 'Jiangxi').
        province_case_remapped = 0
        for _lower, variants in prov_case.items():
            if len(variants) < 2:
                continue
            canonical = variants.most_common(1)[0][0]
            for variant, cnt in variants.items():
                if variant != canonical:
                    cur = conn.execute(
                        "UPDATE fossils SET province = ? WHERE province = ?",
                        (canonical, variant),
                    )
                    province_case_remapped += cur.rowcount
        if province_case_remapped:
            logger.info(
                "GBDB index: remapped %d rows of case-variant provinces",
                province_case_remapped,
            )
            # The formation-level province aggregates were collected
            # with raw spellings — remap them through the same
            # case-fold canonical rule.
            for fold, pc in form_prov.items():
                mapped: Counter[str] = Counter()
                for prov, cnt in pc.items():
                    variants = prov_case.get(prov.lower())
                    canonical = variants.most_common(1)[0][0] if variants else prov
                    mapped[canonical] += cnt
                form_prov[fold] = mapped

        n_section = 0
        n_formations = 0
        if sections_csv is not None:
            for row in _iter_csv(
                sections_csv,
                ["Formation_name", "early_interval"],
            ):
                n_section += 1
                fold = fold_formation(row.get("Formation_name"))
                if fold is None:
                    continue
                form_sections[fold] += 1
                display_raw = (row.get("Formation_name") or "").strip().strip('"').strip()
                if display_raw:
                    sec_display.setdefault(fold, Counter())[display_raw] += 1
                interval = (row.get("early_interval") or "").strip()
                if interval and not interval.lower().startswith("unknown"):
                    form_intervals.setdefault(fold, Counter())[interval] += 1
            logger.info("GBDB index: %d section rows scanned", n_section)

        # Collapse (fold, display) counts to per-fold display counters.
        best_display: dict[str, Counter[str]] = {}
        for (fold, display), cnt in form_display.items():
            best_display.setdefault(fold, Counter())[display] = cnt

        formation_rows = []
        for fold in sorted(
            set(best_display) | set(form_sections),
        ):
            displays = best_display.get(fold, Counter())
            sec_displays = sec_display.get(fold, Counter())
            if displays:
                canonical = displays.most_common(1)[0][0]
            elif sec_displays:
                canonical = sec_displays.most_common(1)[0][0]
            else:
                canonical = fold
            aliases = [d for d, _ in (displays + sec_displays).most_common() if d != canonical]
            lats = form_lat.get(fold) or []
            lons = form_lon.get(fold) or []
            provinces = [p for p, _ in form_prov.get(fold, Counter()).most_common(8)]
            intervals = [i for i, _ in form_intervals.get(fold, Counter()).most_common(5)]
            years = [y for y, _ in form_years.get(fold, Counter()).most_common(5)]
            formation_rows.append(
                (
                    fold,
                    canonical,
                    json.dumps(aliases, ensure_ascii=False),
                    sum(displays.values()),
                    int(form_sections.get(fold, 0)),
                    json.dumps(provinces, ensure_ascii=False),
                    (sum(lats) / len(lats)) if lats else None,
                    (sum(lons) / len(lons)) if lons else None,
                    json.dumps(intervals, ensure_ascii=False),
                    json.dumps(years, ensure_ascii=False),
                )
            )
        n_formations = len(formation_rows)
        conn.executemany(
            "INSERT INTO formations (fold_key, name, aliases, occurrence_count,"
            " section_count, provinces, lat_mean, lon_mean, early_intervals,"
            " ref_years) VALUES (?,?,?,?,?,?,?,?,?,?)",
            formation_rows,
        )

        meta_rows = [
            ("source", SOURCE_NAME),
            ("url", SOURCE_URL),
            ("doi", SOURCE_DOI),
            ("snapshot_version", SOURCE_VERSION),
            ("license", LICENSE),
            ("fossil_rows", str(n_fossil)),
            ("section_rows", str(n_section)),
            ("formation_rows", str(len(formation_rows))),
            ("built_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
        ]
        conn.executemany("INSERT INTO meta (key, value) VALUES (?,?)", meta_rows)
        conn.commit()
        conn.executescript(
            """
            CREATE INDEX idx_fossils_species ON fossils(species);
            CREATE INDEX idx_fossils_genus ON fossils(genus);
            CREATE INDEX idx_fossils_formation ON fossils(formation);
            """
        )
        conn.commit()
    finally:
        conn.close()
    os.replace(build_path, db_path)

    report = {
        "fossil_rows": n_fossil,
        "section_rows": n_section,
        "formation_rows": n_formations,
        "romanisation_alias_rows": dict(alias_hits),
        "db_path": str(db_path),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    logger.info("GBDB index built: %s", report)
    return report
