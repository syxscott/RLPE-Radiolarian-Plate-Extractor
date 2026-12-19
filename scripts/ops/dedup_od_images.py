#!/usr/bin/env python3
"""Hard-link identical extracted images across jobs under ``service_work``.

Re-running the same paper regenerates the same OpenDataLoader images and the
same panel crops. Measured on the dev box (2026-12-19): ``output/od_output``
held 135.3 MiB in 196 files, of which 12 copies of one 4.1 MB plate PNG were
byte-identical; ``output/panels`` held another 116.0 MiB in 1118 files.

This script groups every image under ``<job>/output/<root>/**`` by content
hash and replaces duplicates with hard links to the first copy. Hard links
cost no extra bytes and are indistinguishable from a copy to every reader;
deleting one job (``_purge_job`` rmtree) removes only that link, so the
remaining jobs keep their data.

Dry-run by default. ``--apply`` performs the migration.

    python scripts/ops/dedup_od_images.py --work-dir service_work
    python scripts/ops/dedup_od_images.py --work-dir service_work --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from rlpe import file_store  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
DEFAULT_ROOTS = ("od_output", "panels")


def find_images(work_dir: Path, roots: tuple[str, ...]) -> list[Path]:
    """Every image under ``<job>/output/<root>/**`` for each root."""
    found: list[Path] = []
    for root in roots:
        for path in work_dir.glob(f"*/output/{root}/**/*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                found.append(path)
    return sorted(found)


def plan_dedup(work_dir: Path, roots: tuple[str, ...]) -> list[dict[str, Any]]:
    """Hash every image and mark duplicates of an earlier path."""
    by_digest: dict[str, Path] = {}
    plan: list[dict[str, Any]] = []
    for image in find_images(work_dir, roots):
        digest = file_store.sha256_file(image)
        first = by_digest.get(digest)
        plan.append({"path": image, "digest": digest, "duplicate_of": first})
        if first is None:
            by_digest[digest] = image
    return plan


def apply_dedup(plan: list[dict[str, Any]]) -> dict[str, int]:
    """Replace duplicate images with hard links to their first copy."""
    linked = 0
    copied = 0
    freed = 0
    for entry in plan:
        if entry["duplicate_of"] is None:
            continue
        path: Path = entry["path"]
        source: Path = entry["duplicate_of"]
        if path.stat().st_ino == source.stat().st_ino:
            # Already a hard link (re-run): nothing to free.
            linked += 1
            continue
        size = path.stat().st_size
        try:
            path.unlink()
        except OSError:
            continue
        mode = file_store.link_or_copy(source, path)
        if mode == "link":
            linked += 1
            freed += size
        else:
            copied += 1
    return {"linked": linked, "copied": copied, "freed_bytes": freed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO / "service_work",
        help="Directory holding <job>/output/** (default: <repo>/service_work)",
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(DEFAULT_ROOTS),
        help=f"output sub-directories to scan (default: {list(DEFAULT_ROOTS)})",
    )
    parser.add_argument("--apply", action="store_true", help="Perform the migration")
    args = parser.parse_args(argv)

    work_dir: Path = args.work_dir
    if not work_dir.is_dir():
        print(f"work dir not found: {work_dir}", file=sys.stderr)
        return 2
    roots = tuple(args.roots)

    plan = plan_dedup(work_dir, roots)
    duplicates = [e for e in plan if e["duplicate_of"] is not None]
    # 2026-12-19 (P0.4): count each inode once. Summing per path double-counts
    # hard links, so a re-run after --apply still reported the pre-migration
    # "reclaimable" number instead of 0.
    seen_inodes: dict[int, int] = {}
    for e in plan:
        st = e["path"].stat()
        seen_inodes.setdefault(st.st_ino, st.st_size)
    total_bytes = sum(seen_inodes.values())
    unique_bytes = sum(
        next(e["path"].stat().st_size for e in plan if e["digest"] == d)
        for d in {e["digest"] for e in plan}
    )
    print(
        f"images={len(plan)} unique={len({e['digest'] for e in plan})} "
        f"duplicates={len(duplicates)} stored={total_bytes / 1048576:.1f} MiB "
        f"unique={unique_bytes / 1048576:.1f} MiB "
        f"reclaimable={(total_bytes - unique_bytes) / 1048576:.1f} MiB"
    )
    if not args.apply:
        print("dry run; pass --apply to migrate")
        return 0
    if not duplicates:
        return 0
    stats = apply_dedup(plan)
    print(
        f"applied: linked={stats['linked']} copied={stats['copied']} "
        f"freed={stats['freed_bytes'] / 1048576:.1f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
