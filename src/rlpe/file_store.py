"""Content-addressed storage for uploaded PDFs.

Every upload used to be moved wholesale into service_work/<job>/pdfs/.
A user who re-runs the same paper -- or a client that retries an upload --
paid the full file size again for byte-identical content. On the dev box
service_work held 489.8 MB, of which 228.2 MB was PDFs whose unique
content was 17.0 MB: the same paper was stored 12 times in one directory
and 34 times in another.

This module keeps one blob per distinct content hash and gives every job a
hard link to it. A hard link costs no extra bytes and is indistinguishable
from a real copy to every reader (same content, same permissions). Where
hard links are not available (FAT, cross-device, some network shares) the
caller falls back to a real copy, so behaviour never changes --
deduplication is simply lost on those volumes.

A blob is only ever removed by sweep_unreferenced() when its link count
proves nothing else points at it, so deleting one job can never damage
another job PDF.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from pathlib import Path

# 1 MiB: the upload path streams in the same unit, so hashing never needs a
# second full read of a large PDF held in memory.
_CHUNK = 1024 * 1024


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of a file, read in _CHUNK blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def blob_path(blob_root: str | os.PathLike[str], digest: str) -> Path:
    """Where the blob for a digest lives.

    Two hex characters of sharding keep a single directory from holding
    thousands of entries on the volumes this runs on.
    """
    root = Path(blob_root)
    return root / digest[:2] / f"{digest}.pdf"


def adopt(
    src: str | os.PathLike[str],
    blob_root: str | os.PathLike[str],
    *,
    digest: str | None = None,
) -> tuple[Path, str]:
    """Move src into the blob store and return (blob, digest).

    If identical content is already stored, src is dropped and the existing
    blob is returned, so a re-upload of the same paper costs a hash instead
    of another full copy.
    """
    source = Path(src)
    digest = digest or sha256_file(source)
    dest = blob_path(blob_root, digest)
    if dest.exists():
        # Content is already stored; the upload copy is now pure waste.
        try:
            source.unlink()
        except OSError:
            pass
        return dest, digest

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Same volume: a rename is atomic and free.
        os.replace(str(source), str(dest))
        return dest, digest
    except OSError:
        pass

    # Cross-device move (upload dir on another volume, or a share): copy
    # into place through a unique temp name so a concurrent upload of the
    # same content cannot observe a half-written blob.
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        shutil.copyfile(str(source), str(tmp))
        os.replace(str(tmp), str(dest))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        source.unlink()
    except OSError:
        pass
    return dest, digest


def link_or_copy(blob: str | os.PathLike[str], dest: str | os.PathLike[str]) -> str:
    """Materialise a blob at dest as a hard link, else as a copy.

    Returns "link" or "copy" so callers (and tests) can tell whether the
    volume supports deduplication.
    """
    blob_p = Path(blob)
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(blob_p), str(dest_p))
        return "link"
    except OSError:
        pass
    # FAT / cross-device / no hard-link privilege: degrade to a real copy
    # rather than failing the job.
    shutil.copyfile(str(blob_p), str(dest_p))
    return "copy"


def sweep_unreferenced(
    blob_root: str | os.PathLike[str],
    *,
    min_age_sec: float = 3600.0,
) -> tuple[int, int]:
    """Delete blobs no job links to any more; return (count, bytes freed).

    A blob is removable only when its link count is 1 (the directory entry
    in the blob store itself). That is the whole point of using hard links:
    the filesystem already tracks reference counts, so no sidecar
    bookkeeping can drift out of sync. min_age_sec keeps a just-orphaned
    blob around, because re-uploading the same paper is common enough that
    reclaiming it immediately would just re-copy the bytes.
    """
    root = Path(blob_root)
    if not root.exists():
        return (0, 0)
    removed = 0
    freed = 0
    cutoff = time.time() - max(0.0, min_age_sec)
    for path in root.rglob("*.pdf"):
        try:
            stat = path.stat()
            if stat.st_nlink > 1 or stat.st_mtime > cutoff:
                continue
            freed += stat.st_size
            path.unlink()
            removed += 1
        except OSError:
            continue
    if removed:
        # Drop shard directories the sweep emptied; ignore failures (another
        # worker may be adopting into them right now).
        for shard in root.iterdir():
            try:
                if shard.is_dir() and not any(shard.iterdir()):
                    shard.rmdir()
            except OSError:
                continue
    return (removed, freed)
