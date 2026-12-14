"""Geobiodiversity Database (GBDB) integration — offline reference index.

GBDB (https://geobiodiversity.com, Nanjing Institute of Geology and
Palaeontology, CAS) is a section-based stratigraphic and palaeontological
database built from Chinese literature since the 1920s. It is the formal
database of the ICS and is complementary to PBDB for Chinese-locality data
(PBDB barely indexes Chinese-language literature).

Unlike PBDB, GBDB exposes **no public API** and its website is
registration-only. The supported programmatic access path is the official
static snapshot published on Zenodo under **CC BY 4.0**:

    "Data of fossils and sections of the Geobiodiversity Database (GBDB)"
    https://zenodo.org/records/4245604   (version 5-Nov-2020)
    doi:10.5281/zenodo.4245604, md5 d8ab936d309bb9bdeacb029deade1f11
    → ``GBDB fossils and sections.zip`` (``GBDB_fossils.xlsx`` T_Fossil
      sheet, 422,949 rows; ``GBDB_all sections.xlsx``, 764,544 rows)

This module turns that snapshot into a local SQLite index and serves
lookup queries against it. Everything is offline: the pipeline wiring
(``use_gbdb``) never touches the network.

Build the index once (the CSVs are produced from the xlsx sheets by any
spreadsheet tool; the builder streams them with the stdlib csv module):

    python -m rlpe.gbdb build \
        --fossils fossils.csv --sections sections.csv \
        --out ~/.cache/rlpe/gbdb/gbdb.sqlite3

Then enable per-run enrichment:

    rlpe ... --use-gbdb --gbdb-db-path ~/.cache/rlpe/gbdb/gbdb.sqlite3

Attribution (CC BY 4.0): any exported data derived from this index must
credit GBDB. Every attached payload carries the attribution string.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SOURCE_NAME = "GBDB (Geobiodiversity Database)"
SOURCE_URL = "https://geobiodiversity.com"
SOURCE_DOI = "doi:10.5281/zenodo.4245604"
SOURCE_VERSION = "5-Nov-2020"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = f"{SOURCE_NAME}, {SOURCE_URL} — snapshot {SOURCE_VERSION} ({SOURCE_DOI}), {LICENSE}"

# ---------------------------------------------------------------------------
# Normalisation tables
# ---------------------------------------------------------------------------

# Lowercased fold keys for the "no formation assigned" spellings observed
# in the snapshot ("Unknown" 88,637 / "unknow" 4,345 / "unknwon" 9 /
# "unknonw" 5 / "unknwown" 3 / 'unknown(∈3)' 4). ``startswith("unknown")``
# in :func:`fold_formation` covers future near-misses.
_UNKNOWN_FORMATION_KEYS: frozenset[str] = frozenset(
    # "formation" alone is a header artefact, not a formation name.
    {"unknown", "unknow", "unknwon", "unknonw", "unknwown", "formation"}
)

# Unspaced-pinyin province spellings observed in the snapshot
# ("Guangxizhuangzuzizhiqu" 1,166 rows) mapped to the short canonical
# form used elsewhere in the column. Keys are fold keys.
_PROVINCE_ALIASES: dict[str, str] = {
    "guangxizhuangzuzizhiqu": "Guangxi",
    "neimengguzizhiqu": "Inner Mongolia",
    "xizangzizhiqu": "Tibet",
    "xinjiangweiwuerzizhiqu": "Xinjiang",
    "ningxiahuizuzizhiqu": "Ningxia",
    "guangdongsheng": "Guangdong",
    "sichuansheng": "Sichuan",
    "yunnansheng": "Yunnan",
    "guizhousheng": "Guizhou",
}

# Same-formation romanisation variants where BOTH spellings coexist in the
# snapshot (verified 2026-10-25 against the Formation column):
#   changhsing 82  ↔ changxing 11,152   (长兴组)
#   ningkuo 2,698  ↔ ningguo 6,842      (宁国组)
#   wuchiaping 24  ↔ wujiaping 2,122    (吴家坪组)
# Deliberately NOT aliased: Maping (马平组, Upper Carboniferous–Lower
# Permian) vs Maokou (茅口组, Middle Permian) — similar strings but
# DISTINCT formations; merging them would corrupt the stratigraphy.
_FORMATION_ROMANISATION_ALIASES: dict[str, str] = {
    "changhsing": "changxing",
    "ningkuo": "ningguo",
    "wuchiaping": "wujiaping",
}

# Open-nomenclature / rank markers that must not be treated as epithets
# when splitting a name ("Entactinia spp.", "Cenosphaera sp.",
# "Glyptograptus cf. teretiusculus" keeps "teretiusculus").
_OPEN_NOM_TOKENS: frozenset[str] = frozenset(
    {
        "sp",
        "spp",
        "sp.",
        "spp.",
        "cf",
        "cf.",
        "aff",
        "aff.",
        "n",
        "n.",
        "sp.nov",
        "sp.nov.",
        "nov",
        "indet",
        "ind",
        "gen",
        "gen.",
        "et",
        "ex",
        "gr",
        "sensu",
        "lato",
        "lata",
        "s",
        "sl",
        "l",
        "var",
        "subsp",
    }
)


def normalize_species_key(name: str | None) -> tuple[str | None, str | None, str]:
    """Split a taxon string into ``(genus, epithet, match_key)``.

    The match key is the lowercase ``"genus"`` or ``"genus epithet"``
    actually stored in the index. Open-nomenclature tokens, stray
    punctuation and author-year tails are ignored, so "Pseudoalbaillella
    scalprata", "Pseudoalbaillella scalprata (Holdsworth & Jones)" and
    "Pseudoalbaillella sp." resolve to keys "pseudoalbaillella scalprata"
    (first two) and "pseudoalbaillella" (last one) respectively.
    """
    if not name:
        return None, None, ""
    s = re.sub(r"\s+", " ", str(name).strip())
    # 2026-10-25 (round-7 P1): strip ALL parenthesised groups before
    # tokenising. The previous trailing-author-year-only strip let a
    # subgeneric citation ("Cyrtocapsa (Cryptocapsa) elongata") make
    # the SUBGENUS the epithet — distinct species then merged into one
    # index key at build time — and "(fig. 3)" tails minted fake
    # epithets. Full removal subsumes the author-year rule.
    s = re.sub(r"\([^)]*\)", " ", s).strip()
    tokens = re.findall(r"[A-Za-zæøåäöüßæœéèë\-]+|\d+", s)
    genus: str | None = None
    epithet: str | None = None
    for tok in tokens:
        t = tok.lower().strip(".-")
        if not t:
            continue
        if t.isdigit():
            # Figure/list numbers glued to the name ("fig 3") — skip.
            continue
        if genus is None:
            if t in _OPEN_NOM_TOKENS:
                # 2026-10-25 self-review P1: leading open-nomenclature
                # markers ("cf. Canoptum", "aff. Follicucullus", "sp.
                # indet.") qualify the identification — they are not
                # the genus. The GBDB snapshot itself carries 1,044
                # such rows; without this guard they ingest under a
                # garbage genus "cf" and later queries return that
                # aggregate as a wrong match.
                continue
            genus = t
            continue
        if t in _OPEN_NOM_TOKENS or t == genus:
            continue
        if epithet is None:
            epithet = t
    if genus is None:
        return None, None, ""
    key = genus if epithet is None else f"{genus} {epithet}"
    return genus, epithet, key


def fold_formation(name: str | None) -> str | None:
    """Fold a formation string to its match key, or ``None`` when blank /
    unknown-valued. Case variants and stray quotes fold together
    ('"Changxing"', 'dawan', 'Dawan' → one key each)."""
    if not name:
        return None
    s = str(name).strip().strip('"').strip()
    if not s:
        return None
    letters = re.sub(r"[^a-z]", "", s.lower())
    # 2026-10-25 self-review P3: strip a trailing "Formation" rank word
    # so "Brae Formation" (7 rows) folds with "Brae" (364 rows). Only
    # the full word — "Fm"/"Shale" abbreviations are too collision-prone.
    if letters.endswith("formation") and len(letters) > len("formation"):
        letters = letters[: -len("formation")]
    if not letters or letters.startswith("unknown") or letters in _UNKNOWN_FORMATION_KEYS:
        return None
    return _FORMATION_ROMANISATION_ALIASES.get(letters, letters)


def _canonical_province(raw: str | None) -> str | None:
    if not raw:
        return None
    s = re.sub(r"\s+", " ", str(raw).strip())
    if not s:
        return None
    folded = re.sub(r"[^a-z]", "", s.lower())
    alias = _PROVINCE_ALIASES.get(folded)
    return alias or s


def _display_genus(species_raw: str, genus: str) -> str:
    """Case-preserving display form of a genus match key: the first
    verbatim token that lowercases to ``genus`` ("Entactinia spp." for
    key "entactinia"), falling back to simple capitalisation."""
    for tok in re.findall(r"[A-Za-zæøåäöüßœéèë\-]+", species_raw):
        if tok.lower().strip(".-") == genus:
            return tok.strip(".-")
    return genus.capitalize()


def _to_float(v: Any) -> float | None:
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _to_int(v: Any) -> int | None:
    f = _to_float(v)
    return None if f is None else int(f)


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GBDBTaxonomy:
    """Aggregate taxonomy record for one GBDB name match."""

    name: str
    rank: str  # "species" | "genus"
    fossil_group: str | None = None
    occurrence_count: int = 0
    formation_count: int = 0
    formations: list[str] = field(default_factory=list)
    provinces: list[str] = field(default_factory=list)
    ref_years: list[str] = field(default_factory=list)
    source: str = "gbdb"
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attribution"] = ATTRIBUTION
        return d


@dataclass(slots=True)
class GBDBOccurrence:
    """One fossil-occurrence row from the GBDB snapshot."""

    species_name: str
    section_name: str | None = None
    country: str | None = None
    province: str | None = None
    county: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    formation: str | None = None
    lithology: str | None = None
    ref_year: str | None = None
    ref_title: str | None = None
    ref_journal: str | None = None
    source: str = "gbdb"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attribution"] = ATTRIBUTION
        return d


@dataclass(slots=True)
class GBDBFormationInfo:
    """Aggregate formation reference record (the locality gazetteer)."""

    name: str
    aliases: list[str] = field(default_factory=list)
    occurrence_count: int = 0
    section_count: int = 0
    provinces: list[str] = field(default_factory=list)
    lat_mean: float | None = None
    lon_mean: float | None = None
    early_intervals: list[str] = field(default_factory=list)
    ref_years: list[str] = field(default_factory=list)
    source: str = "gbdb"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attribution"] = ATTRIBUTION
        return d


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

_FOSSIL_COLUMNS = [
    "ID",
    "fossil species",
    "FossilGroup",
    "SectionName",
    "Collection",
    "Country",
    "Province",
    "County",
    "Village",
    "LongitudeDecimal",
    "LatitudeDecimal",
    "Formation",
    "Lithology",
    "Depth",
    "RefAuthorInfo",
    "RefPublicationYear",
    "RefTitle",
    "RefJournalOrBookTitle",
]


def _iter_csv(path: str | Path, required: list[str]) -> Iterator[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty CSV (no header row)")
        header = {h.strip() if h else "": h for h in reader.fieldnames}
        missing = [c for c in required if c not in header]
        if missing:
            raise ValueError(
                f"{path}: missing expected column(s) {missing}; found {reader.fieldnames[:20]}"
            )
        for row in reader:
            yield {(k or "").strip(): (v if v is not None else "") for k, v in row.items()}


def build_index(
    fossils_csv: str | Path,
    sections_csv: str | Path | None,
    db_path: str | Path,
) -> dict[str, Any]:
    """Build the SQLite index from the two snapshot CSV exports.

    Returns a small report dict (row counts, alias hits, duration) and
    logs progress. The database is rebuilt from scratch each call.
    """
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


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class GBDBError(RuntimeError):
    """Raised when the GBDB index is missing or unreadable."""


class GBDB:
    """Read-only lookup client over the local GBDB SQLite index.

    Mirrors the shape of :class:`rlpe.paleodb.PaleoDB` (lookup_species /
    lookup_occurrences) so pipeline wiring stays symmetric, but serves
    everything from SQLite — no network, no rate limits.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        default = Path.home() / ".cache" / "rlpe" / "gbdb" / "gbdb.sqlite3"
        path = Path(db_path) if db_path else default
        if not path.exists():
            raise GBDBError(
                f"GBDB index not found at {path}. Build it once from the "
                f"Zenodo snapshot (see rlpe.gbdb module docstring): "
                f"python -m rlpe.gbdb build --fossils ... --sections ... "
                f"--out {path}"
            )
        try:
            self.conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
            self.conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            raise GBDBError(f"GBDB index unreadable at {path}: {exc}") from exc
        self.db_path = path
        try:
            meta = {r["key"]: r["value"] for r in self.conn.execute("SELECT key, value FROM meta")}
        except sqlite3.Error as exc:
            # 2026-10-25 (round-7 P2): a valid SQLite file that is not
            # a GBDB index raised a bare sqlite3.Error with the
            # connection leaked — the pipeline's `except GBDBError`
            # missed it and every paper logged a generic failure.
            self.conn.close()
            raise GBDBError(f"file at {path} is not a valid GBDB index: {exc}") from exc
        if not meta.get("license", "").startswith("CC-BY"):
            logger.warning(
                "GBDB index at %s carries unexpected license %r",
                path,
                meta.get("license"),
            )
        self.meta = meta

    # -- helpers ----------------------------------------------------------

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> GBDB:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @staticmethod
    def _top(values: list[Any], n: int = 8) -> list[Any]:
        return [v for v, _ in Counter(values).most_common(n)]

    # -- API ---------------------------------------------------------------

    def lookup_species(self, name: str) -> GBDBTaxonomy | None:
        """Match a taxon string against the index (exact binomial first,
        then genus-level aggregate). Returns ``None`` when nothing matches."""
        genus, epithet, key = normalize_species_key(name)
        if genus is None:
            return None
        rows = self.conn.execute(
            "SELECT species_raw, species, genus, fossil_group, formation, province,"
            " ref_year FROM fossils WHERE species = ?",
            (key,),
        ).fetchall()
        exact_match = bool(rows)
        if not rows:
            rows = self.conn.execute(
                "SELECT species_raw, species, genus, fossil_group, formation,"
                " province, ref_year FROM fossils WHERE genus = ?",
                (genus,),
            ).fetchall()
            if not rows:
                return None
        if exact_match:
            # Rank reflects the matched key's resolution: "Albaillella
            # sp." stores under the genus-rank key "albaillella" in the
            # species column — still a genus-level statement.
            rank = "species" if epithet else "genus"
        else:
            # Genus-column aggregate: whatever the query's rank, the
            # records backing this answer are genus-level (PBDB Phase 31
            # fallback semantics).
            rank = "genus"
        if rank == "species":
            display = rows[0]["species_raw"] or rows[0]["species"]
        else:
            # The stored genus is the lowercase match key — recover the
            # original capitalisation from the verbatim species string
            # ("entactinia" -> "Entactinia").
            display = _display_genus(rows[0]["species_raw"] or "", genus)
        formations = self._top([r["formation"] for r in rows if r["formation"]])
        # Resolve fold keys back to canonical display names.
        canonical = self._canonical_names(formations)
        return GBDBTaxonomy(
            name=display,
            rank=rank,
            fossil_group=self._top([r["fossil_group"] for r in rows if r["fossil_group"]], 1)[0]
            if any(r["fossil_group"] for r in rows)
            else None,
            occurrence_count=len(rows),
            formation_count=len(canonical),
            formations=canonical,
            provinces=self._top([r["province"] for r in rows if r["province"]]),
            ref_years=sorted({r["ref_year"] for r in rows if r["ref_year"]}),
            # "gbdb" = the queried rank hit stored records of that rank;
            # "gbdb_genus_fallback" = a binomial query missed and the
            # genus aggregate was used instead (mirrors PBDB Phase 31).
            source="gbdb" if exact_match else "gbdb_genus_fallback",
            raw={"match_key": key, "exact_match": exact_match},
        )

    def _canonical_names(self, fold_keys: list[str]) -> list[str]:
        if not fold_keys:
            return []
        qmarks = ",".join("?" * len(fold_keys))
        rows = self.conn.execute(
            # "?" placeholders only; the values are bound parameters
            f"SELECT fold_key, name FROM formations WHERE fold_key IN ({qmarks})",  # nosec B608
            fold_keys,
        ).fetchall()
        by_fold = {r["fold_key"]: r["name"] for r in rows}
        return [by_fold.get(k, k) for k in fold_keys]

    def lookup_occurrences(
        self, name: str, max_n: int = 25, genus_fallback: bool = True
    ) -> list[GBDBOccurrence]:
        """Return up to ``max_n`` occurrence rows for a taxon."""
        genus, epithet, key = normalize_species_key(name)
        if genus is None:
            return []
        rows = self.conn.execute(
            "SELECT species_raw, section_name, country, province, county,"
            " latitude, longitude, formation, lithology, ref_year, ref_title,"
            " ref_journal FROM fossils WHERE species = ?"
            " ORDER BY ref_year, section_name LIMIT ?",
            (key, max(int(max_n), 0)),
        ).fetchall()
        if not rows and genus_fallback:
            rows = self.conn.execute(
                "SELECT species_raw, section_name, country, province, county,"
                " latitude, longitude, formation, lithology, ref_year, ref_title,"
                " ref_journal FROM fossils WHERE genus = ?"
                " ORDER BY ref_year, section_name LIMIT ?",
                (genus, max(int(max_n), 0)),
            ).fetchall()
        canonical = self._canonical_names([r["formation"] for r in rows if r["formation"]])
        canon_by_fold = dict(
            zip(
                [r["formation"] for r in rows if r["formation"]],
                canonical,
            )
        )
        out: list[GBDBOccurrence] = []
        for r in rows:
            out.append(
                GBDBOccurrence(
                    species_name=r["species_raw"] or "",
                    section_name=r["section_name"],
                    country=r["country"],
                    province=r["province"],
                    county=r["county"],
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    formation=canon_by_fold.get(r["formation"]) or r["formation"],
                    lithology=r["lithology"],
                    ref_year=r["ref_year"],
                    ref_title=(r["ref_title"] or "")[:200] or None,
                    ref_journal=r["ref_journal"],
                )
            )
        return out

    def lookup_formation(self, name: str) -> GBDBFormationInfo | None:
        """Look up a formation by any of its observed spellings; serves the
        canonical name, provinces, mean coordinates and dominant ICS
        intervals. This is the locality-gazetteer service for the deferred
        P3 locality/stratigraphy normalisation work."""
        fold = fold_formation(name)
        if fold is None:
            return None
        row = self.conn.execute(
            "SELECT fold_key, name, aliases, occurrence_count, section_count,"
            " provinces, lat_mean, lon_mean, early_intervals, ref_years"
            " FROM formations WHERE fold_key = ?",
            (fold,),
        ).fetchone()
        if row is None:
            return None
        return GBDBFormationInfo(
            name=row["name"],
            aliases=json.loads(row["aliases"]),
            occurrence_count=row["occurrence_count"],
            section_count=row["section_count"],
            provinces=json.loads(row["provinces"]),
            lat_mean=row["lat_mean"],
            lon_mean=row["lon_mean"],
            early_intervals=json.loads(row["early_intervals"]),
            ref_years=json.loads(row["ref_years"]),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rlpe.gbdb",
        description="Build and query the local GBDB snapshot index.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build the SQLite index from CSVs.")
    p_build.add_argument("--fossils", required=True, help="T_Fossil CSV export")
    p_build.add_argument("--sections", default=None, help="all-sections CSV export (optional)")
    p_build.add_argument("--out", required=True, help="SQLite output path")

    p_lookup = sub.add_parser("lookup", help="Query a built index.")
    p_lookup.add_argument("--db", default=None, help="index path")
    p_lookup.add_argument("--species", default=None)
    p_lookup.add_argument("--formation", default=None)
    p_lookup.add_argument("--max", type=int, default=5)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "build":
        report = build_index(args.fossils, args.sections, args.out)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    with GBDB(args.db) as client:
        print("meta:", json.dumps(client.meta, ensure_ascii=False))
        if args.species:
            tax = client.lookup_species(args.species)
            print("taxonomy:", json.dumps(tax.to_dict() if tax else None, ensure_ascii=False))
            for occ in client.lookup_occurrences(args.species, max_n=args.max):
                print(
                    "occ:",
                    json.dumps(occ.to_dict(), ensure_ascii=False),
                )
        if args.formation:
            info = client.lookup_formation(args.formation)
            print("formation:", json.dumps(info.to_dict() if info else None, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
