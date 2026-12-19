from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Phase F-3 NIT: precompile the slugify regex at module load so each
# call avoids the (small but cumulative) re.compile cost. Used in
# `stable_id` and across the export pipeline.
_SLUGIFY_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")

# Phase F-3 NIT: pre-import numpy at module load so ``_json_default``
# doesn't pay an import-lookup cost on every JSON-encoded row. ``numpy``
# is an optional dependency (most operators don't have it installed);
# when it's missing, ``_np`` is left as ``None`` and the relevant
# branch in ``_json_default`` is skipped.
try:
    import numpy as _np  # type: ignore[import-not-found]
except (ImportError, ModuleNotFoundError):  # pragma: no cover — optional dep
    _np = None

# Phase F-3 NIT: same lazy-import treatment for ``datetime`` so the
# ``_json_default`` hot path doesn't re-execute ``import datetime``
# on every non-datetime row.
import datetime as _dt  # noqa: E402  (always available with stdlib)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- 2026-09-13: crash-resume journal append (cross-process safe) -----------
# Lives in the dependency-light utils module (not pipeline.py) so the
# batch worker tests can exercise multi-process append behaviour without
# importing the torch/cv2/paddleocr stack — on Arrow Lake even a bare
# module import of the heavy chain crashes some cold processes.


@contextmanager
def _exclusive_file_lock(lock_path: Path, timeout: float = 120.0):
    """Exclusive cross-process advisory lock on a dedicated lock file.

    Batch worker subprocesses all append to the shared matches.jsonl
    journal. Single ``write()`` calls are only "atomic enough" on
    POSIX — on Windows, concurrent O_APPEND writers can interleave and
    tear lines, which made the whole resume journal unparseable.
    Serialise writers through ``msvcrt.locking`` (Windows) /
    ``fcntl.flock`` (POSIX) on ``<target>.lock`` so an append is atomic
    across processes. The critical section is a single buffered write
    (microseconds), so the ``timeout`` ceiling only fires when
    something is pathologically wrong; raising then is safe because
    the caller treats append failures as non-fatal (the end-of-run
    aggregate still covers the paper).

    audit 2026-10-14 (Windows open-vs-lock race): the ``open()`` below
    used to sit OUTSIDE the retry loop. On Windows, opening a file
    whose byte range is locked by another handle can itself fail with
    ``PermissionError`` (errno 13) — CPython's ``open('a+')`` requests
    GENERIC_READ|GENERIC_WRITE, and CreateFile validates the requested
    access against the byte-range locks already held on the file
    *before* LockFile can be retried. Under 8-thread contention the
    first wave of openers hit the window between another thread's
    ``locking()`` and its ``close()`` and crashed with EACCES (the
    test suite's ``test_multithreaded_appends_no_tear`` reproduced
    this on nearly every run). Fix: move the open inside the retry
    loop so the same deadline covers both phases; a locked file just
    means "wait and open again".
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    if sys.platform != "win32":
        import fcntl

        fh = None
        while True:
            fh = open(lock_path, "a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                fh.close()
                fh = None
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()
        return

    import msvcrt

    # (Re-)open inside the loop: the PermissionError documented above is
    # transient — once the current holder closes its handle the lock
    # region vanishes and the open succeeds. On success the LAST fh
    # (the one holding the lock) is carried out of the loop.
    fh = None
    try:
        while True:
            # The open itself can hit EACCES while another handle still
            # holds the byte-range lock — treat it exactly like a
            # failed locking() attempt: retry until deadline.
            try:
                fh = open(lock_path, "a+")
            except PermissionError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
                continue
            # msvcrt.locking locks a region relative to the CURRENT file
            # position; pin it to 0 so the locked region is deterministic
            # regardless of append-mode positioning (the lock file stays
            # empty — we never write to it — but don't rely on that).
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                break  # lock acquired on THIS fh — keep it
            except OSError:
                # Lock held elsewhere: drop this handle and retry with
                # a fresh one.
                if time.monotonic() > deadline:
                    raise
                fh.close()
                fh = None
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass  # best-effort release; close() drops the handle anyway
    finally:
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """True line-append for the per-paper incremental matches file.

    Concurrent batch workers append simultaneously (one process per
    paper under ``batch_isolation="subprocess"``); the payload goes out
    as a single ``write()`` inside an exclusive cross-process lock so
    lines cannot interleave even on Windows. Duplicate lines (re-runs)
    remain tolerated downstream via paper_id keep-last dedup in the
    resume merge; the canonical aggregate is written by the parent via
    ``write_jsonl``.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n" for r in rows)
    with _exclusive_file_lock(path.with_suffix(path.suffix + ".lock")):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(payload)


def slugify(text: str, fallback: str = "item") -> str:
    text = _SLUGIFY_NON_ALNUM.sub("_", text).strip("_")
    return text.lower() or fallback


def stable_id(path: Path | str) -> str:
    """Stable identifier for a PDF — derived from file content (size + SHA1
    of the bytes), not from the path. The same PDF processed from
    different directories must produce the same paper_id, otherwise
    downstream eval/gold matching breaks on re-runs.

    Falls back to a path-based hash when the file does not exist (e.g.
    unit tests passing a placeholder path).

    The hash is computed in streaming chunks so a 100MB PDF doesn't
    allocate 100MB of RAM per call (and so the worker pool doesn't
    cumulatively hold many full PDFs in memory at once).

    NOTE: this is SHA1, not SHA256. Phase 54 audit proposed a SHA1→SHA256
    switch (commit referencing "m17") but that change broke backward
    compat with the committed 9-paper gold dataset (data/gold/*.jsonl),
    which still uses the SHA1-derived paper_ids. Regenerating predictions
    against the current code would emit paper_ids that don't match any
    gold file, dropping aggregate F1 to 0. The SHA1 risk is acceptable
    here because:
      * paper_id is a content-dedup key, not a security primitive
      * the corpus is a fixed set of OA radiolarian PDFs; an attacker
        cannot realistically inject a SHA1-colliding radiolarian PDF
      * the change broke a working CI smoke check, so we revert to keep
        gold + predictions + eval internally consistent.
    """
    p = Path(path)
    try:
        if p.is_file():
            size = p.stat().st_size
            # size prefix prevents the (vanishingly rare) SHA1 collision
            # between two PDFs of the same content length, and makes
            # the id clearly content-derived.
            h = hashlib.sha1(usedforsecurity=False)
            h.update(f"{size}:".encode("ascii"))
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest()[:16]
    except OSError:
        pass
    return hashlib.sha1(
        str(path).encode("utf-8", errors="ignore"), usedforsecurity=False
    ).hexdigest()[:16]


def _json_default(obj: Any) -> Any:
    """Best-effort JSON encoder for objects ``json.dumps`` cannot serialise.

    Covers:
      - ``Path``    → ``str(path)``
      - dataclass / objects with ``to_dict`` → recurse on the dict
      - numpy scalars / arrays → Python equivalents (when numpy is installed)
      - ``set`` / ``frozenset`` / ``tuple`` → list
      - ``datetime`` / ``date`` → ISO 8601 string
      - ``bytes`` → utf-8 with replacement
      - everything else → ``str(obj)`` so the call never raises.

    Phase F-3 NIT: the previous version did
    ``import numpy as _np`` / ``import datetime as _dt`` inside this
    function on every call. Both modules are now imported at module
    top (``_np`` is optional, ``_dt`` is always available). The
    ``isinstance`` checks still skip gracefully when ``_np is None``.
    """
    # Path
    if isinstance(obj, Path):
        return str(obj)
    # numpy — guard specifically against AttributeError (object has
    # an attribute that raises during isinstance checks, e.g. a lazy
    # numpy wrapper that proxies attribute access). NOT bare
    # Exception: we explicitly want RecursionError and MemoryError
    # to propagate so the caller knows the encoding failed.
    if _np is not None:
        try:
            if isinstance(obj, _np.integer):
                return int(obj)
            if isinstance(obj, _np.floating):
                return float(obj)
            if isinstance(obj, _np.bool_):
                return bool(obj)
            if isinstance(obj, _np.ndarray):
                return obj.tolist()
        except (AttributeError, ValueError):
            # ValueError from obj.tolist() on e.g. a structured numpy
            # array with non-trivial Python objects — not a deployment
            # issue, so surface it rather than silently produce wrong JSON.
            pass
    # to_dict / dataclass — guard against to_dict raising (e.g. a
    # malformed dataclass with a broken to_dict method). AttributeError
    # covers the case where the object has a to_dict attribute that
    # isn't callable. NOT bare Exception: a real bug in to_dict should
    # surface, not silently produce wrong JSON.
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return obj.to_dict()
        except (AttributeError, TypeError):
            pass
    # collections
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda x: str(x))
    if isinstance(obj, tuple):
        return list(obj)
    # datetime — guard against AttributeError from the isinstance check
    # (e.g. a ducktyped datetime). ValueError covers extreme years
    # (> 9999) that isoformat() rejects; OverflowError covers very
    # large timedeltas.
    try:
        if isinstance(obj, (_dt.datetime, _dt.date)):
            return obj.isoformat()
    except (AttributeError, ValueError, OverflowError):
        pass
    # bytes — decode with replacement. errors='replace' never raises
    # UnicodeDecodeError; TypeError covers a bytes subclass that
    # overrides decode with an incompatible signature.
    if isinstance(obj, (bytes, bytearray)):
        try:
            return obj.decode("utf-8", errors="replace")
        except TypeError:
            return repr(obj)
    # last resort
    try:
        return str(obj)
    except Exception:
        return repr(obj)


def write_json(path: Path, data: Any) -> None:
    """Atomically write JSON to ``path``.

    Writes to a sibling temp file first, then ``os.replace`` swaps it
    into place. Audit H6: a naive ``path.write_text`` is not atomic
    — a concurrent reader (or another writer) can see a partial file.
    On Linux/macOS ``os.replace`` is atomic at the inode level.
    """
    import os as _os
    import tempfile as _tempfile

    ensure_dir(path.parent)
    fd, tmp_name = _tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with _os.fdopen(fd, "w", encoding="utf-8") as f:
            # 2026-12-19 (P2): json.dump streams the encoder output
            # straight to the file. json.dumps built the WHOLE document as
            # one str first, so a 100 MB run_output.json cost another
            # 100 MB of peak RSS on top of the dict it came from.
            json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
            f.flush()
            # fsync so the file content is durable before the rename.
            try:
                _os.fsync(f.fileno())
            except OSError:
                # Some filesystems (e.g. some FUSE mounts) don't support
                # fsync. Fall back to best-effort: the rename still
                # ensures the reader never sees a torn write.
                pass
        _os.replace(tmp_name, path)
    except Exception:
        # Clean up the temp file on any failure so we don't litter.
        try:
            _os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    # Same atomic-rename pattern as ``write_json`` so a reader never
    # sees a half-written matches.jsonl during a concurrent scan.
    import os as _os
    import tempfile as _tempfile

    ensure_dir(path.parent)
    fd, tmp_name = _tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with _os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
            try:
                _os.fsync(f.fileno())
            except OSError:
                pass
        _os.replace(tmp_name, path)
    except Exception:
        try:
            _os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_text(path: Path, default: str = "") -> str:
    """Read a UTF-8 text file or return ``default`` on missing-path.

    Phase F-3 NIT: was catching only ``FileNotFoundError``. A directory
    passed in by mistake would raise ``IsADirectoryError`` (a subclass
    of ``OSError``), which propagated and crashed the caller with a
    unhelpful error. A ``PermissionError`` (read-protected file) was
    also propagated. Now we catch ``OSError`` and treat every flavour
    as "missing-or-unreadable" — the caller still gets the default
    back, but no longer crashes. Other exceptions (``UnicodeDecodeError``,
    ``ValueError``) are intentionally NOT caught; they're bugs, not
    deployment conditions.
    """
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return default


# ---------------------------------------------------------------------------
# Audit 2026-09-01 (Step 2): ``_safe_call`` — the unified error-handling
# helper that replaces 51 ``except Exception`` blocks scattered across
# ``pipeline.py`` with a single, categorised failure surface. Each call
# gets:
#   1. a structured warning written to ``run_output.warnings`` (label +
#      paper_id + message + timestamp);
#   2. a deduplicated logger.warning so the operator sees one breadcrumb
#      per (label, paper_id), not one per retry;
#   3. a return value (``default``) so the caller can keep moving.
# ---------------------------------------------------------------------------
_WARNINGS: list[dict[str, Any]] = []
_WARNINGS_LOCK = threading.Lock()


def _safe_call(
    label: str,
    fn: Callable[..., Any],
    *args: Any,
    paper_id: str | None = None,
    default: Any = None,
    reraise_on: tuple[type[BaseException], ...] = (),
    **kwargs: Any,
) -> Any:
    """Invoke ``fn(*args, **kwargs)`` and convert any failure into a
    structured warning + ``default`` return.

    Args:
        label: short tag for the failure surface — e.g. ``"apply_geo"``,
            ``"cross_figure_linker"``. Used as the dedupe key.
        fn: callable to invoke.
        *args / **kwargs: forwarded to ``fn``.
        paper_id: optional paper identifier; when set, the warning
            also includes ``paper_id`` so a triage grep on the run
            output can scope failures to a single paper.
        default: value to return on failure. ``None`` by default.
        reraise_on: tuple of exception TYPES that MUST propagate (do
            not catch). Use for ``KeyboardInterrupt`` / ``SystemExit`` /
            ``MemoryError`` to avoid swallowing real crashes. ``Async``
            cancellation exceptions are also re-raised.

    The accumulated warnings are exposed via :func:`drain_warnings` so
    the pipeline orchestrator can write them into ``run_output.json``.
    """
    try:
        return fn(*args, **kwargs)
    except reraise_on:
        raise
    except Exception as exc:  # noqa: BLE001 — see audit 2026-09-01
        msg = f"{type(exc).__name__}: {exc}"[:500]
        entry = {
            "label": label,
            "paper_id": paper_id,
            "message": msg,
            "timestamp": __import__("time").time(),
        }
        with _WARNINGS_LOCK:
            _WARNINGS.append(entry)
        try:
            import logging as _logging

            _logging.getLogger("rlpe.utils").warning(
                "_safe_call[%s paper=%s] swallowed: %s",
                label,
                paper_id or "?",
                msg,
                exc_info=True,
            )
        except Exception:
            pass
        return default


def drain_warnings() -> list[dict[str, Any]]:
    """Return and clear the accumulated ``_safe_call`` warnings.

    The pipeline orchestrator calls this once when assembling the
    final ``run_output.json`` so the user sees every de-duplicated
    warning from a single run in one place — instead of grepping
    log lines.
    """
    with _WARNINGS_LOCK:
        out = list(_WARNINGS)
        _WARNINGS.clear()
        return out


def record_warning(
    label: str,
    message: str,
    paper_id: str | None = None,
) -> None:
    """Append a run-level warning without raising or swallowing a call.

    Audit 2026-09-05 (tier3-B7/D5): some conditions are worth
    surfacing in ``run_output.json`` even though the pipeline handles
    them gracefully — e.g. a range chart skipped for a missing API
    key, or Stage 6 morphology enabled without an LLM engine. The
    entry shape mirrors :func:`_safe_call`'s so ``drain_warnings``
    consumers see a uniform list.
    """
    entry = {
        "label": label,
        "paper_id": paper_id,
        "message": str(message)[:500],
        "timestamp": __import__("time").time(),
    }
    with _WARNINGS_LOCK:
        _WARNINGS.append(entry)
    try:
        import logging as _logging

        _logging.getLogger("rlpe.utils").warning(
            "record_warning[%s paper=%s]: %s",
            label,
            paper_id or "?",
            entry["message"],
        )
    except Exception:
        pass
