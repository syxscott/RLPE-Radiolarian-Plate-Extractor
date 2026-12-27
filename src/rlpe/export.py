from __future__ import annotations

import csv
import filecmp
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .utils import ensure_dir

# ---------------------------------------------------------------------------
# Atomic text-write helper — audit 2026-08-01 W1 / D6
# ---------------------------------------------------------------------------

# Round 15 audit + audit 2026-08-17 (EXP-4): formula-injection
# sanitiser (CWE-1236). The same prefixes are dangerous in both CSV
# (Excel/LibreOffice) and Excel-cell (xlsx) contexts, so the sanitiser
# lives here in ``export`` and is re-used by both ``export._csv_cell``
# and ``exporters.analysis._sanitise_csv_cell``.
_CSV_DANGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _atomic_write_binary(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (tmp file + fsync + replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` atomically (tmp file + fsync + os.replace).

    A crash or signal mid-write leaves the previous good ``path`` untouched
    and only a ``.tmp`` scratch file behind, which we clean up on error.
    This mirrors the pattern already used by ``exporters/xlsx.py`` (Phase 38).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# JSON sanitiser — make rows safe for json.dumps and pd.read_json
# ---------------------------------------------------------------------------


def _sanitize(obj: Any) -> Any:
    """Recursively coerce ``obj`` into a JSON-encodable value.

    - ``float('nan')`` / ``float('inf')``  → ``None``
    - ``numpy`` scalars (float32/int64/...) → ``float()`` / ``int()``
    - ``pathlib.Path`` → ``str(path)``
    - ``set`` / ``frozenset`` → ``sorted(list(...))`` (stable order)
    - unknown objects → ``repr(obj)`` (best-effort string fallback)
    """
    # None / bool / int / str — already JSON-safe
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    # NaN / Inf — must be checked BEFORE float, because isinstance(float('nan'), float) is True
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    # numpy scalars (optional dep)
    try:
        import numpy as np  # type: ignore

        if isinstance(obj, np.floating):
            v = float(obj)
            if math.isnan(v) or math.isinf(v):
                return None
            return v
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return _sanitize(obj.tolist())
    except ImportError:
        pass
    # pathlib
    try:
        from pathlib import Path as _Path

        if isinstance(obj, _Path):
            return str(obj)
    except ImportError:
        pass
    # dict / list / tuple — recurse
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return _sanitize(sorted(obj, key=lambda x: str(x)))
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8", errors="replace")
        except Exception:
            return repr(obj)
    # Dataclass with to_dict / asdict
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return _sanitize(obj.to_dict())
        except Exception as exc:
            # The to_dict method is the contract for "I know how to
            # serialise myself". A failure here usually means the
            # object's internal state is broken (a malformed metadata
            # field, a numpy scalar in a non-numpy-aware path, etc.).
            # Logging at debug means operators investigating a bad
            # export can see which object tripped, without spamming
            # warnings on the happy path.
            import logging

            logging.getLogger(__name__).debug(
                "export._sanitize: to_dict() failed for %s: %s; falling back to vars()",
                type(obj).__name__,
                exc,
            )
    if hasattr(obj, "__dict__"):
        try:
            return _sanitize({k: v for k, v in vars(obj).items()})
        except Exception as exc:
            import logging

            logging.getLogger(__name__).debug(
                "export._sanitize: vars() failed for %s: %s; falling back to repr()",
                type(obj).__name__,
                exc,
            )
    return repr(obj)


# ---------------------------------------------------------------------------
# Flatten — lift commonly-used metadata.* keys to top-level CSV columns
# ---------------------------------------------------------------------------

# Internal bookkeeping flag stamped by ``flatten_for_csv`` so the
# metadata lift is idempotent. 2026-10-21 (B10): the flag used to be
# written straight into the delivered files — it appeared as an extra
# ``__rlpe_flattened__`` column in the CSV header and as a key in
# every JSON / JSONL object. It is an implementation detail, not a
# column of the results table, so it is stripped before writing.
_FLATTEN_SENTINEL = "__rlpe_flattened__"


def _strip_flatten_sentinel(row: dict[str, Any]) -> dict[str, Any]:
    """Return ``row`` without the internal ``__rlpe_flattened__`` flag.

    Used by every writer that flattens rows so the sentinel never
    reaches a delivered CSV / JSON / JSONL file.
    """
    if _FLATTEN_SENTINEL not in row:
        return row
    out = dict(row)
    out.pop(_FLATTEN_SENTINEL, None)
    return out


# Mapping: metadata key → top-level column name. If a top-level field with
# this name already exists, the metadata value is merged under "_md__{name}"
# to avoid collision.
_MD_LIFT_KEYS: tuple[tuple[str, str], ...] = (
    ("knowledge_graph", "knowledge_graph"),
    ("cross_refs", "cross_refs"),
    ("coordinates", "coordinates"),
    ("paleodb", "paleodb"),
    ("stratigraphy", "stratigraphy"),
    ("chronostratigraphy", "chronostratigraphy"),
    ("chronostratigraphy_rank", "chronostratigraphy_rank"),
    ("latitude", "latitude"),
    ("longitude", "longitude"),
    ("paper_metadata", "paper_metadata"),
    # 2026-12-20 (C): review tier + calibrated confidence lifted to CSV.
    ("review_tier", "review_tier"),
)


def flatten_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    """Lift selected ``metadata.*`` keys to top-level CSV columns.

    - Primitive lifts (str/int/float/bool) become native columns.
    - Compound lifts (dict/list) are JSON-encoded as strings (so csv.DictWriter
      can write them without repr-truncation).
    - The original ``metadata`` dict is preserved untouched.
    - The function is idempotent: calling it twice on the same row
      produces the same dict, with no ``_md__*`` overflow keys.

    audit 2026-08-17 (EXP-6): the previous implementation decided
    "this key would clobber an existing top-level value" by checking
    ``out[dst] not in (None, "", [])``. On the FIRST call, that was a
    valid primitive (``out[dst] = 5``), so the second call saw a
    non-empty primitive and pushed the metadata value into
    ``_md__<dst>`` as a JSON string. Downstream CSV consumers got
    mixed types (some rows had ``int`` in ``chronostratigraphy_rank``
    and others had a JSON-encoded string). The fix stamps a
    ``__rlpe_flattened__`` sentinel so the second pass is a no-op.
    """
    md = row.get("metadata")
    if not isinstance(md, dict) or not md:
        return row
    # Idempotency: a row that has already been flattened carries the
    # sentinel. Skip the metadata lift entirely so a second pass
    # cannot push the row into ``_md__*`` overflow keys with
    # JSON-encoded strings (different downstream type than the
    # original primitive).
    if row.get(_FLATTEN_SENTINEL):
        return row
    out = dict(row)
    for src, dst in _MD_LIFT_KEYS:
        if src not in md:
            continue
        val = md[src]
        if dst in out and out[dst] not in (None, "", []):
            # Don't clobber an existing top-level value
            out[f"_md__{dst}"] = _jsonify(val)
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            out[dst] = val
        else:
            out[dst] = _jsonify(val)
    out[_FLATTEN_SENTINEL] = True
    return out


def _jsonify(val: Any) -> str:
    """Sanitize then json.dumps a compound value into a compact string."""
    return json.dumps(_sanitize(val), ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Public export API
# ---------------------------------------------------------------------------


def export_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    lines = [
        json.dumps(_sanitize(_strip_flatten_sentinel(flatten_for_csv(row))), ensure_ascii=False)
        for row in rows
    ]
    _atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def export_json(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    sanitized = [_sanitize(_strip_flatten_sentinel(flatten_for_csv(r))) for r in rows]
    _atomic_write_text(
        path,
        json.dumps(sanitized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def export_csv(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    if not rows:
        # Phase 63 Plan 6.10 (Bug 6.10): still emit a 3-byte UTF-8 BOM
        # so the empty file isn't misinterpreted as ANSI when the
        # operator opens it later in Excel. Route through the atomic
        # helper so the BOM-only file is also written via tmp + os.replace.
        _atomic_write_text(path, "﻿", encoding="utf-8")
        return
    flat = [_strip_flatten_sentinel(flatten_for_csv(r)) for r in rows]
    fieldnames = sorted({k for row in flat for k in row.keys()})
    # Build the CSV in memory so we can hand the whole string to the
    # atomic helper. utf-8-sig adds a single BOM at file start.
    # audit 2026-10-13 (Windows CSV blank-line bug): csv.DictWriter
    # defaults to lineterminator="\r\n". StringIO(newline="") passes
    # it through verbatim, then the atomic helper's text-mode write
    # translates the "\n" to os.linesep ("\r\n" on Windows) again —
    # producing "\r\r\n" in the file, which readers show as a blank
    # line after every row (Linux was unaffected because its
    # os.linesep is already "\n"). Pin lineterminator="\n" so the
    # final bytes are identical on every platform.
    import io

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in flat:
        writer.writerow({k: _csv_cell(v) for k, v in row.items()})
    _atomic_write_text(path, buf.getvalue(), encoding="utf-8-sig")


def _csv_cell(v: Any) -> str:
    """Convert a Python value into a string cell that csv.DictWriter accepts.

    audit 2026-08-17 (EXP-4): previously this just ``str(v)``'d the
    value, bypassing the formula-injection sanitiser that lived in
    ``exporters.analysis._sanitise_csv_cell``. The CLI ``--export-csv``
    path went through here and a paper species like ``=cmd|'/c
    calc'!A1`` would land verbatim in the CSV. We now route every
    string through :func:`_sanitise_csv_cell` so both code paths use
    the same CWE-1236 defence.
    """
    return _sanitise_csv_cell(v)


def sanitise_csv_cell(value: Any) -> Any:  # public alias for shared use
    """Public alias of :func:`_sanitise_csv_cell` — keep behaviour in
    sync. Use this from callers that want to defend a single value
    without going through :func:`_csv_cell`.
    """
    return _sanitise_csv_cell(value)


def _sanitise_csv_cell(value: Any) -> Any:
    """Sanitise a single CSV cell value.

    Two concerns are addressed here:

    1. Formula-injection (CWE-1236, Round 15 audit). A leading
       ``=``/``+``/``-``/``@``/TAB makes Excel/LibreOffice treat
       the cell as a formula; a paper caption like ``=cmd|'/c
       calc'!A1`` would execute on open. Prefixing with a single
       quote neutralises the formula.
    2. NaN/Inf / non-finite floats (Phase 63 Plan 6.8, Bug 6.8).
       Scale-bar / coordinate parsing paths occasionally emit
       ``float('nan')`` or ``float('inf')``. CSV writers wrote
       these as the Python repr ("nan"/"inf"), which Excel
       rendered as ``#NAME?`` and which GBIF/PBDB ingest
       rejected. We coerce them to ``""`` so the exported CSV
       has the same shape as a missing value.

    Numeric values that are finite and not bool pass through; None
    becomes the empty string.

    audit 2026-08-17 (EXP-4): lifted out of ``exporters.analysis`` so
    both the analysis export (``write_csv``) and the CLI
    ``--export-csv`` path (``export.export_csv`` → ``_csv_cell``) use
    the same sanitiser. Previously the CLI path bypassed this
    defence entirely.
    """
    if value is None:
        return ""
    # NB: bool subclasses int; check it first so ``True`` and
    # ``False`` keep their literal rendering (Excel doesn't treat
    # ``True`` as a formula).
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        # NaN / Inf — Excel/pandas/most CSV readers render the Python
        # repr as ``nan`` / ``inf``, which downstream consumers
        # treat as a parse error. Drop these to the same shape as
        # a missing value.
        if math.isnan(value) or math.isinf(value):
            return ""
        return value
    if isinstance(value, int):
        return value
    s = str(value)
    if s and s[0] in _CSV_DANGER_PREFIXES:
        return "'" + s
    return s


def copy_assets(
    rows: list[dict[str, Any]], dst_dir: Path, key: str = "panel_path"
) -> list[dict[str, Any]]:
    ensure_dir(dst_dir)
    # filecmp caches by (size, mtime); a same-second rewrite of a source
    # file can otherwise look identical to the previous export.
    filecmp.clear_cache()
    copied: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        src = row.get(key)
        if src:
            src_path = Path(src)
            if src_path.exists():
                dst_path = dst_dir / src_path.name
                if dst_path.exists():
                    # Re-exporting identical assets is idempotent. Different
                    # content with the same name still gets a suffix so an
                    # existing export is never silently overwritten. Reuse a
                    # matching suffixed copy on later exports as well.
                    reuse_existing = filecmp.cmp(src_path, dst_path, shallow=False)
                    if not reuse_existing:
                        index = 2
                        while True:
                            candidate = dst_path.with_name(
                                f"{dst_path.stem}_{index}{dst_path.suffix}"
                            )
                            if not candidate.exists():
                                dst_path = candidate
                                break
                            if filecmp.cmp(src_path, candidate, shallow=False):
                                dst_path = candidate
                                reuse_existing = True
                                break
                            index += 1
                    if reuse_existing:
                        new_row[key] = str(dst_path)
                        copied.append(new_row)
                        continue
                shutil.copy2(src_path, dst_path)
                new_row[key] = str(dst_path)
        copied.append(new_row)
    return copied


# ---------------------------------------------------------------------------
# 2026-09-12: flat species×geology×image summary table.
# One row per matches.jsonl result row, with the geology fields flattened
# from metadata.geology_summary (best geology link per row, stamped by
# _finalize_rows) plus the stable join ids. This is the operator-facing
# deliverable: a species-panel table that can go straight into a
# database, without opening run_output.json.
# ---------------------------------------------------------------------------

_SUMMARY_COLUMNS: tuple[str, ...] = (
    "paper_id",
    "figure_id",
    "panel_id",
    "species",
    "confidence",
    "label_text",
    "figure_type",
    "image_path",
    "page_index",
    # geology (from metadata.geology_summary)
    "age",
    "chronostratigraphy",
    "ma_top",
    "ma_base",
    "formation",
    "member",
    "group",
    "lithology",
    "locality",
    "country",
    "region",
    "modern_latitude",
    "modern_longitude",
    "paleo_latitude",
    "paleo_longitude",
    "plate_id",
    "coord_source",
    "reconstruction_model",
    "biozone",
    # join ids
    "locality_id",
    "geology_context_id",
    "sample_id",
    # 2026-09-12: same-species panels collapse into one row; this count
    # preserves how many specimen images the row actually represents.
    "panel_image_count",
)


def build_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten matches rows into the summary-table shape (see
    ``_SUMMARY_COLUMNS``). Rows without a geology summary still appear —
    their geology columns are simply empty, so the table shows the
    coverage gap instead of hiding it."""
    out: list[dict[str, Any]] = []
    for r in rows or []:
        md = r.get("metadata") or {}
        gs = md.get("geology_summary") or {}
        rec: dict[str, Any] = {
            "paper_id": r.get("paper_id"),
            "figure_id": r.get("figure_id"),
            "panel_id": r.get("panel_id"),
            "species": r.get("species"),
            "confidence": r.get("confidence"),
            "label_text": r.get("label_text"),
            "figure_type": md.get("figure_type"),
            "image_path": r.get("panel_path"),
            "page_index": md.get("page_index"),
            "locality_id": md.get("locality_id"),
            "geology_context_id": md.get("geology_context_id"),
            "sample_id": md.get("sample_id"),
            "panel_image_count": 1 + len(md.get("additional_panel_paths") or []),
        }
        for k in _SUMMARY_COLUMNS:
            if k not in rec:
                rec[k] = gs.get(k)
        out.append(rec)
    return out


def export_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the flat summary table as CSV (utf-8-sig, atomic write)."""
    ensure_dir(path.parent)
    flat = build_summary_rows(rows)
    import io

    buf = io.StringIO(newline="")
    # audit 2026-10-13: same Windows blank-line bug as export_csv —
    # pin lineterminator="\n" (csv default "\r\n" + text-mode atomic
    # write re-translates "\n" on Windows -> "\r\r\n" in the file).
    writer = csv.DictWriter(
        buf, fieldnames=list(_SUMMARY_COLUMNS), extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in flat:
        writer.writerow({k: _csv_cell(row.get(k)) for k in _SUMMARY_COLUMNS})
    _atomic_write_text(path, buf.getvalue(), encoding="utf-8-sig")


def export_summary_xlsx(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the flat summary table as XLSX (openpyxl, atomic tmp+replace).

    2026-10-21 (B5): the CSV path runs every string cell through
    :func:`_csv_cell` (the shared CWE-1236 formula-injection
    sanitiser), but this XLSX path wrote the raw value — a species or
    formation name starting with ``=`` / ``+`` / ``-`` / ``@`` was
    stored as an Excel formula and executed on open. Route every cell
    through the SAME sanitiser so both paths share one defence.
    """
    ensure_dir(path.parent)
    from openpyxl import Workbook

    flat = build_summary_rows(rows)
    wb = Workbook()
    ws = wb.active
    ws.title = "species_geology_summary"
    ws.append(list(_SUMMARY_COLUMNS))
    for row in flat:
        ws.append([_csv_cell(row.get(k)) for k in _SUMMARY_COLUMNS])
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)  # Windows: the open fd blocks the final os.replace
    try:
        wb.save(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
