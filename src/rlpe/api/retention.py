"""Age-based retention for server job directories.

The API has always supported deleting one job on demand, but nothing bounded
the pile: the dev box reached 489.8 MB / 1739 files across 51 jobs with no
automatic reclamation. This module supplies the missing retention pass.

OPT-IN BY DESIGN. Retention deletes finished results, which is irreversible
and cannot be undone by re-running, so it stays disabled until an operator
sets RLPE_JOB_RETENTION_DAYS to a positive number of days. Nothing here runs
on a default install, and the environment variable is the only switch.

What it never touches:

* a job whose status is running / queued / awaiting_user_decision -- the
  caller passes those ids in, so an in-flight job is never a candidate;
* WORK_DIR/_pdf_blobs and any other underscore-prefixed helper directory;
* WORK_DIR/corrections, the correction log shared by every job. A directory
  is only a candidate when it has a job shape (a pdfs/ or output/manifests/
  child), which those shared directories do not.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

RETENTION_ENV = "RLPE_JOB_RETENTION_DAYS"

# Files whose mtime marks the moment the job finished. A directory mtime only
# moves when entries are added or removed, so a job that wrote 1000 panels
# keeps an old directory mtime while its completion flag stays fresh.
_COMPLETION_MARKERS = (
    "output/manifests/complete.flag",
    "output/manifests/matches.jsonl",
    "output/run_output.json",
)


def ttl_days_from_env(environ: dict[str, str] | None = None) -> int:
    """Days to keep a finished job; 0 (the default) means keep forever."""
    source = environ if environ is not None else os.environ
    raw = source.get(RETENTION_ENV)
    if raw is None or not str(raw).strip():
        return 0
    try:
        days = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    return days if days > 0 else 0


def looks_like_job(root: Path) -> bool:
    """True when the directory has a job shape, not a shared helper dir."""
    try:
        return (root / "pdfs").is_dir() or (root / "output" / "manifests").is_dir()
    except OSError:
        return False


def completion_mtime(root: Path) -> float:
    """Newest mtime that can stand for "this job finished at"."""
    try:
        newest = root.stat().st_mtime
    except OSError:
        return 0.0
    for rel in _COMPLETION_MARKERS:
        try:
            marker = root / rel
            if marker.is_file():
                newest = max(newest, marker.stat().st_mtime)
        except OSError:
            continue
    return newest


def plan(
    work_dir: str | os.PathLike[str],
    ttl_days: int,
    *,
    now: float | None = None,
    active_ids: Iterable[str] = (),
) -> list[Path]:
    """Job directories older than ttl_days, in a stable order."""
    if ttl_days <= 0:
        return []
    base = Path(work_dir)
    if not base.is_dir():
        return []
    active = {str(job_id) for job_id in active_ids}
    cutoff = (time.time() if now is None else now) - ttl_days * 86400.0
    victims: list[Path] = []
    for child in sorted(base.iterdir()):
        try:
            if not child.is_dir() or child.name.startswith("_"):
                continue
            if child.name in active or not looks_like_job(child):
                continue
            if completion_mtime(child) > cutoff:
                continue
            victims.append(child)
        except OSError:
            continue
    return victims


def _walk_size(root: Path) -> tuple[int, int]:
    """(file count, bytes this delete would actually free)."""
    files = 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                stat = os.stat(os.path.join(dirpath, name))
            except OSError:
                continue
            files += 1
            if stat.st_nlink > 1:
                # A hard-linked PDF shares its bytes with the blob store, so
                # deleting this job does not free them.
                continue
            total += stat.st_size
    return files, total


def remove(root: str | os.PathLike[str]) -> tuple[int, int]:
    """Delete one job directory; return (files removed, bytes freed)."""
    path = Path(root)
    files, freed = _walk_size(path)
    shutil.rmtree(path)
    return files, freed
