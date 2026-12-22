from __future__ import annotations

from pathlib import Path
from typing import Any

from . import _compat


# Audit 2026-08-20: ``write_json`` is imported from ``rlpe.utils``
# at module top. Under pytest-cov 7.x + Python 3.11 the
# specialising adaptive interpreter (PEP 659) caches the bare-name
# reference inside this module's bytecode; ``monkeypatch.setattr(
# "rlpe.pipeline.write_json", ...)`` lands on the module attribute
# but the cached LOAD_GLOBAL bytecode keeps calling the original
# function object. The dispatch in the call sites therefore goes through
# the ``_compat`` bridge, whose module-level ``__getattr__`` re-fetches
# the facade attribute on every call (PEP 659 cannot specialise an
# attribute load on a module that defines ``__getattr__``). Tests patch
# ``rlpe.pipeline._safe_write_json`` (the module attribute) and the call
# sites re-fetch it through the bridge on every call.
def _safe_write_json(path, payload):
    # Pass-through normal write_json.
    return _compat.write_json(path, payload)


def _short_sha256_file(path: Path) -> str:
    """Cheap content hash for image reproducibility audit (first 16 hex chars).

    Phase F-3 NIT: the previous name ``_sha256_file`` collided with
    the longer-digest ``_sha256_file`` in ``provenance/stamp.py`` —
    both functions exist in the same import graph (via the API
    worker), and a careless ``from .pipeline import _sha256_file``
    followed by an indirect import of ``provenance.stamp`` could
    silently mask the longer version. Renamed this one to
    ``_short_sha256_file`` to make the truncation length obvious from
    the name and to eliminate the cross-module name collision.

    Returns the first 16 hex chars (64 bits) — enough entropy to
    disambiguate real-world crops without comparing MBs of image data.
    Distinct from ``provenance.stamp._sha256_file`` which returns the
    full digest for content-addressable caching.
    """
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()[:16]


def _pdf_title_fingerprint(pdf_path: Path | str) -> str | None:
    """Fingerprint a PDF's first pages' text for duplicate-article detection.

    Two scans of the same paper differ byte-wise (so ``stable_id`` yields
    two paper_ids) but share their body text. The hash samples the first
    300 normalised characters of EACH of the first three pages (after
    stripping cover boilerplate) and hashes the concatenation — a shared
    publisher/ResearchGate cover sheet can no longer collide, because the
    papers' own pages 2-3 differ.

    Returns ``None`` when the text cannot be extracted — the caller must
    treat that as "no opinion" and process the PDF.
    """
    import hashlib as _hashlib

    try:
        import pymupdf as _fitz
    except Exception:
        return None
    try:
        with _fitz.open(str(pdf_path)) as doc:
            chunks: list[str] = []
            for i in range(min(3, len(doc))):
                raw = doc[i].get_text() or ""
                low = raw.lower()
                for mark in _compat._PDF_COVER_BOILERPLATE:
                    low = low.replace(mark, " ")
                norm = "".join(c for c in low if c.isalnum())
                if norm:
                    chunks.append(norm[:300])
    except Exception:
        return None
    if not chunks:
        return None  # scanned image-only PDF — no text layer, cannot judge
    return _hashlib.sha1("|".join(chunks).encode("utf-8"), usedforsecurity=False).hexdigest()


def _pdf_page_count(pdf_path: Path | str) -> int | None:
    """Page count via pymupdf, or ``None`` when the PDF cannot be opened.

    Cheap (metadata only — no text extraction), used for the adaptive
    worker timeout.
    """
    try:
        import pymupdf as _fitz
    except Exception:
        return None
    try:
        with _fitz.open(str(pdf_path)) as doc:
            return len(doc)
    except Exception:
        return None


def _figure_checkpoint_path(work_dir: _compat.Path | str, paper_id: str) -> _compat.Path:
    """Path of the per-paper per-figure checkpoint JSONL."""
    return _compat.Path(work_dir) / "_checkpoints" / f"{paper_id}.figures.jsonl"


def _json_safe_payload(value: Any) -> Any:
    """Best-effort conversion of row payloads into JSON-serialisable data.

    Figure rows are plain dicts by the time they leave ``_process_region``,
    but they can carry numpy scalars/arrays from the classical matcher or
    bbox tuples. Tuples become lists and numpy scalars their Python
    equivalents; anything else unknown is stringified rather than losing
    the whole checkpoint line.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _compat._json_safe_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_compat._json_safe_payload(v) for v in value]
    if isinstance(value, _compat.np.generic):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, _compat.np.ndarray):
        return _compat._json_safe_payload(value.tolist())
    if isinstance(value, _compat.Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _load_figure_checkpoint(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read a figures checkpoint JSONL into ``{figure_id: rows}``.

    Later lines win (a figure that completed twice after a torn retry
    keeps its latest rows). Malformed / truncated lines are skipped with
    a warning — a crash mid-append must not poison the whole replay.
    """
    cached: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return cached
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        _compat.logger.debug("figure checkpoint unreadable: %s", path, exc_info=True)
        return cached
    for lineno, line in enumerate(raw_lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = _compat.json.loads(line)
        except ValueError:
            _compat.logger.warning(
                "figure checkpoint %s line %d is corrupt (likely a crash mid-write); skipping",
                path.name,
                lineno,
            )
            continue
        if not isinstance(rec, dict):
            continue
        fid = rec.get("figure_id")
        rows = rec.get("rows")
        if not fid or not isinstance(rows, list):
            continue
        cached[str(fid)] = [r for r in rows if isinstance(r, dict)]
    return cached


def _append_figure_checkpoint(path: Path, figure_id: str, rows: list[dict[str, Any]]) -> None:
    """Append one completed figure's rows to the checkpoint JSONL.

    Serialized under a module lock (figure workers run in threads) and
    fsync'ed so the record survives the crash it exists for. Best effort:
    a write failure is logged at debug level and never fails the figure.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = _compat.json.dumps(
            {"figure_id": str(figure_id), "rows": _compat._json_safe_payload(list(rows))},
            ensure_ascii=False,
            default=str,
        )
        with _compat._FIGURE_CHECKPOINT_WRITE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                try:
                    _compat.os.fsync(fh.fileno())
                except OSError:
                    pass
    except Exception:
        _compat.logger.debug(
            "figure checkpoint append failed for %s (%s); continuing without checkpoint",
            figure_id,
            path,
            exc_info=True,
        )
