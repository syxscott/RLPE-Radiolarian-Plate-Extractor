#!/usr/bin/env python3
"""Administrative-division resolver from the GBDB gazetteer (W3 A13).

GBDB's fossil table requires Province/County/Village — fields RLPE's
extraction model structurally lacks (the field-mapping audit scored
them MISSING). But RLPE's local GBDB index (422k fossil rows) carries
country/province/county + decimal coordinates for every occurrence:
a nearest-neighbour lookup against that gazetteer fills the Chinese
administrative hierarchy for any extracted coordinate, with an honest
distance cap and provenance.

Resolution is ANNOTATIVE here (stamps ``metadata.admin_resolution``);
``gbdb_export.py``/``to_gbdb_shape`` consumers copy the values into
the submission's Province/County/Country cells with the resolution
distance attached — a 3 km borrow is fine, a 140 km borrow is flagged
``coarse`` for the GBDB editor to review.

Usage:
    python production/gbdb_prep/admin_resolver.py matches.jsonl \
        --db ~/.cache/rlpe/gbdb/gbdb.sqlite3 [--max-km 150] \
        [--out matches_admin.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def resolve_admin(
    conn: sqlite3.Connection, lat: float, lon: float, max_km: float = 150.0
) -> dict | None:
    """Nearest GBDB gazetteer locality with coordinates.

    Bounding-box prefilter (+-2 deg ~ 220 km) then haversine; the
    winner must be within ``max_km`` or the resolution is refused
    (None) — a wrong province is worse than an empty one.
    """
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        return None
    cur = conn.cursor()
    # Round-8 fix (P3-4/P3-5): (a) the ±2 deg longitude box is only
    # ~220 km at the EQUATOR — above lat ≈ 47.7°N it shrinks below the
    # 150 km cap, so derive dlon from cos(lat); (b) exclude the 6
    # (0,0)-placeholder rows found in the real index (they sit inside
    # any query box near the Gulf of Guinea).
    dlat = 2.0
    dlon = max(2.0 / max(0.2, math.cos(math.radians(abs(lat)))), 0.5)
    rows = cur.execute(
        """
        SELECT country, province, county, latitude, longitude
        FROM fossils
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
          AND latitude BETWEEN ? AND ?
          AND longitude BETWEEN ? AND ?
          AND NOT (latitude = 0.0 AND longitude = 0.0)
          AND (province IS NOT NULL AND province != ''
               OR county IS NOT NULL AND county != '')
        """,
        (lat - dlat, lat + dlat, lon - dlon, lon + dlon),
    ).fetchall()
    best = None
    best_km = None
    for country, province, county, glat, glon in rows:
        try:
            km = _haversine_km(lat, lon, float(glat), float(glon))
        except (TypeError, ValueError):
            continue
        if best_km is None or km < best_km:
            best = (country or "", province or "", county or "")
            best_km = km
    if best is None or best_km is None or best_km > max_km:
        return None
    country, province, county = best
    return {
        "country": country,
        "province": province,
        "county": county,
        "village": "",
        "distance_km": round(best_km, 1),
        "source": "gbdb_gazetteer",
        "precision": "near" if best_km <= 30.0 else "coarse",
    }


def _row_coords(row: dict) -> tuple[float, float] | None:
    md = row.get("metadata") or {}
    summary = md.get("geology_summary") or {}
    try:
        lat = float(summary.get("modern_latitude"))
        lon = float(summary.get("modern_longitude"))
    except (TypeError, ValueError):
        return None
    return (lat, lon)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument(
        "--db", type=Path, default=Path.home() / ".cache" / "rlpe" / "gbdb" / "gbdb.sqlite3"
    )
    parser.add_argument("--max-km", type=float, default=150.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.db.exists():
        print(
            f"GBDB index not found: {args.db} — build it first (docs/guides/UBUNTU_DEPLOY.md §13)",
            file=sys.stderr,
        )
        return 2
    out_path = args.out or args.src.with_name(args.src.stem + "_admin" + args.src.suffix)

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    n = n_resolved = 0
    with args.src.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n += 1
            md = row.setdefault("metadata", {})
            # never overwrite an existing resolution
            if not md.get("admin_resolution"):
                coords = _row_coords(row)
                if coords is not None:
                    res = resolve_admin(conn, coords[0], coords[1], max_km=args.max_km)
                    if res is not None:
                        md["admin_resolution"] = res
                        n_resolved += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    conn.close()
    print(f"rows {n}, admin-resolved {n_resolved} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
