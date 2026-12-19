#!/usr/bin/env python3
"""Content-address the PDFs stored under ``service_work/<job>/pdfs/``.

Re-uploading the same paper used to write another full copy of the file.
Measured on the dev box (2026-12-19): 489.8 MiB of ``service_work`` held
49 distinct PDF blobs but 49 separate inodes -- one 16.6 MB paper was stored
12 times and one 1.18 MB paper 34 times, about 211 MiB of pure duplicate
bytes. The API upload path already content-addresses new uploads through
``rlpe.file_store`` (``PDF_BLOB_DIR``), but the jobs created before that
fix still hold private copies and ``_pdf_blobs`` was never created.

This script is the one-time migration: every job PDF becomes a hard link to
a single blob under ``service_work/_pdf_blobs/<xx>/<digest>.pdf``. Hard links
cost no extra bytes and are indistinguishable from a copy to every reader,
so ``_purge_job`` deleting one job can never damage another job PDF.

Dry-run by default. ``--apply`` performs the migration.

    python scripts/ops/dedup_job_pdfs.py --work-dir service_work
    python scripts/ops/dedup_job_pdfs.py --work-dir service_work --apply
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


def find_job_pdfs(work_dir: Path) -> list[Path]:
    """Every ``<job>/pdfs/*.pdf`` under *work_dir*, sorted for determinism."""
    return sorted(p for p in work_dir.glob("*/pdfs/*.pdf") if p.is_file())


def plan_dedup(work_dir: Path) -> list[dict[str, Any]]:
    """Hash every job PDF and mark which ones duplicate an earlier one.

    Returns one entry per PDF: ``path``, ``digest``, ``duplicate_of`` (the
    first path with the same content, or ``None``).
    """
    by_digest: dict[str, Path] = {}
    plan: list[dict[str, Any]] = []
    for pdf in find_job_pdfs(work_dir):
        digest = file_store.sha256_file(pdf)
        first = by_digest.get(digest)
        plan.append({"path": pdf, "digest": digest, "duplicate_of": first})
        if first is None:
            by_digest[digest] = pdf
    return plan


def apply_dedup(plan: list[dict[str, Any]], blob_dir: Path) -> dict[str, int]:
    """Move every PDF into the blob store and re-link the job path.

    Returns ``{"linked": n, "copied": n, "freed_bytes": n}``. ``freed_bytes``
    only counts duplicates that actually became hard links -- on a volume
    without hard-link support the file is copied back and no bytes are saved.
    """
    linked = 0
    copied = 0
    freed = 0
    for entry in plan:
        path: Path = entry["path"]
        digest: str = entry["digest"]
        existing = file_store.blob_path(blob_dir, digest)
        if existing.exists() and path.stat().st_ino == existing.stat().st_ino:
            # Already a hard link to the blob (re-run): nothing to free.
            linked += 1
            continue
        size = path.stat().st_size
        blob, _digest = file_store.adopt(path, blob_dir)
        mode = file_store.link_or_copy(blob, path)
        if mode == "link":
            linked += 1
            if entry["duplicate_of"] is not None:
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
        help="Directory holding <job>/pdfs/*.pdf (default: <repo>/service_work)",
    )
    parser.add_argument(
        "--blob-dir",
        type=Path,
        default=None,
        help="Blob root (default: <work-dir>/_pdf_blobs)",
    )
    parser.add_argument("--apply", action="store_true", help="Perform the migration")
    args = parser.parse_args(argv)

    work_dir: Path = args.work_dir
    if not work_dir.is_dir():
        print(f"work dir not found: {work_dir}", file=sys.stderr)
        return 2
    blob_dir: Path = args.blob_dir or (work_dir / "_pdf_blobs")

    plan = plan_dedup(work_dir)
    duplicates = [e for e in plan if e["duplicate_of"] is not None]
    unique = len({e["digest"] for e in plan})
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
        f"PDFs={len(plan)} unique={unique} duplicates={len(duplicates)} "
        f"stored={total_bytes / 1048576:.1f} MiB unique={unique_bytes / 1048576:.1f} MiB "
        f"reclaimable={(total_bytes - unique_bytes) / 1048576:.1f} MiB"
    )
    for entry in duplicates:
        print(f"  dup {entry['path']} == {entry['duplicate_of']}")

    if not args.apply:
        print("dry run; pass --apply to migrate")
        return 0
    if not plan:
        return 0
    stats = apply_dedup(plan, blob_dir)
    print(
        f"applied: linked={stats['linked']} copied={stats['copied']} "
        f"freed={stats['freed_bytes'] / 1048576:.1f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
