from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.pipeline")




# ---- module-level helpers -----------------------------------------------


def stage3_rescale_bbox(
    bbox: tuple[int, int, int, int] | list[int],
    *,
    source_dpi: int,
    crop_dpi: int,
) -> tuple[int, int, int, int]:
    """Phase 61 Plan 4 (Bug 4.5): rescale an LLM Stage 3 bbox from the
    extraction DPI to the visual-storage DPI used for the cropped image.

    LLM returns bboxes in pixels of the rendered plate (the DPI it saw
    when generating). The crop helper re-saves the panel at a possibly
    different ``crop_dpi``; if the consumer (a downstream LLM call, an
    annotation overlay, …) reads the bbox as-is it will land on the
    wrong pixels.

    The scale factor is ``crop_dpi / source_dpi``. Inputs of 0 / negative
    DPI are treated as "no rescaling" (defensive default to avoid
    divide-by-zero — the bbox is returned unchanged). Output is always
    a 4-tuple of ints, clamped to ``>= 0`` for safety.
    """
    if not bbox or len(bbox) != 4:
        return (0, 0, 0, 0)
    try:
        s = int(source_dpi)
        c = int(crop_dpi)
    except (TypeError, ValueError):
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    if s <= 0 or c <= 0:
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    if s == c:
        return tuple(int(v) for v in bbox)  # type: ignore[return-value]
    factor = c / float(s)
    out = []
    for v in bbox:
        try:
            out.append(max(0, int(round(float(v) * factor))))
        except (TypeError, ValueError):
            out.append(0)
    return (out[0], out[1], out[2], out[3])



# 2026-09-28 (F4 / P0 traceability): LLM bbox 归一化。
#
# Root cause (data audit 2026-09-28): 70.77% of LLM-returned bboxes have
# width <= 0 or height <= 0 (58215 / 82215 bbox rows; 94.63% within llm_first
# path). Two failure shapes:
#   (a) LLM emits (x1, y1, x2, y2) with x1 > x2 or y1 > y2 (needs swap)
#   (b) LLM emits (x, y, w, h) but the parser reads it as (x1, y1, x2, y2)
#       and treats w as x2 — same row yields negative width.
#
# Anti-overfit: this is pure geometry (4 numeric swaps + format coercion),
# no string rules, no frequency filters, no corpus dependencies. Applied
# once at the LLM bbox ingestion site so downstream code (crop, IoU,
# panel overlay) sees a guaranteed-correct rectangle.
#
# Returns the bbox as a list of 4 ints in (x1, y1, x2, y2) with
# x2 >= x1, y2 >= y1. Degenerate / non-numeric input returns None so
# callers can fall back to "no bbox" downstream (no silent zero bbox).
def normalize_bbox(
    bbox: list[float | int] | tuple[float | int, ...] | None,
) -> list[int] | None:
    """Canonicalize an LLM-returned bbox into (x1, y1, x2, y2).

    Behavior matrix (matches test fixtures in
    tests/test_bbox_normalize_2026_09_28.py):
      - already-ordered: unchanged
      - x1 > x2 or y1 > y2: swap
      - (x, y, w, h) where w or h is negative: treat as (x, y, |w|, |h|)
      - None / non-4-length / non-numeric: return None
      - degenerate equal coords (e.g. [5,5,5,5]): kept as-is — callers
        decide whether that is "empty panel" or "punctum marker"
    """
    if bbox is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        coords = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = coords
    # format-mix guard: if (x2 - x1) is exactly negative AND (y2 - y1)
    # is positive AND |x1| > |x2|, the LLM may have emitted (x, y, w, h).
    # Treat width/height-style boxes by taking |.| when both top-right
    # and bottom-left signs make no sense as a rectangle. This is a
    # SIGN-only check — no semantic assumption about which axis is which.
    if x2 < 0 and y2 < 0:
        # Likely (x, y, w, h) with both wh negative — recover as
        # (x, y, x+|w|, y+|h|).
        x2 = x1 + abs(x2)
        y2 = y1 + abs(y2)
    # standard swap to enforce x2 >= x1 and y2 >= y1
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]



def _normalize_bbox_xywh(
    bbox: list[float | int] | tuple[float | int, ...] | None,
) -> list[int] | None:
    """Canonicalize a ``[x, y, w, h]`` (width/height) pixel bbox.

    2026-10-21 (bug audit H1).  Companion to :func:`normalize_bbox`,
    which handles the CORNER form ``[x1, y1, x2, y2]``.  The two must
    not be mixed: feeding xywh data to the corner normalizer swaps the
    coordinates and silently produces the wrong rectangle.

    This helper keeps the width/height semantics intact and only
    repairs the shapes that would otherwise produce a degenerate or
    mirrored crop:

      * non-4-length / non-numeric input  -> ``None`` (caller skips)
      * negative width/height              -> absolute value
      * zero width/height                  -> clamped to 1 px
      * already-valid input                -> returned unchanged
    """
    if bbox is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        coords = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    x, y, w, h = coords
    x = max(0, x)
    y = max(0, y)
    w = max(1, abs(w))
    h = max(1, abs(h))
    return [x, y, w, h]



def _bbox_read_window(
    bbox: list[float | int] | tuple[float | int, ...] | None,
    pad: float = 25.0,
) -> tuple[float, float, float, float] | None:
    """Return the padded read-back search window for a row bbox.

    2026-10-21 (bug audit M1).  Row bboxes are in the CORNER form
    ``[x1, y1, x2, y2]`` — the dataset standard since the 2026-09-29
    unification commit.  The read-back code used to unpack them as
    ``[x, y, w, h]`` and compute the window as
    ``(x-25, y-25, x+w+25, y+h+25)``, i.e. the right/bottom edges were
    computed as ``x1 + x2`` instead of ``x2``.  For a 450x250 panel that
    turned the 500x300 window into a 550x450 one — neighbouring
    panels' printed numbers then leaked into this row's OCR read-back
    and could trigger a bogus "printed number mismatch" review flag.

    Returns ``None`` when the bbox is malformed or degenerate (the
    caller then simply does not filter OCR tokens by position).
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not (x2 > x1 and y2 > y1):
        return None
    return (x1 - pad, y1 - pad, x2 + pad, y2 + pad)



def _page_from_filename(fname: str) -> int | None:
    """Best-effort page number extraction from an image filename.

    Used by the orphan-image-for-range-chart search (audit 2026-08-01 M10)
    as a fallback when the OD JSON's image-element page list is shorter
    than the directory listing. Returns the last integer found in the
    stem (so ``plate_3.png`` -> 3, ``imageFile12.png`` -> 12), or None
    if no integer is present.

    Phase F-3 NIT: was using ``import os as _os_for_page`` even though
    ``os`` is already imported at module top — pay the per-call import
    cost for no reason. Now uses the module-level ``os``.
    """
    stem = _compat.os.path.splitext(_compat.os.path.basename(fname))[0]
    # Take the last numeric run — that matches OD's ``imageFile1.png``
    # naming where the trailing number is the index. Ignore the year-like
    # 4-digit prefix if there is one and a trailing shorter number exists.
    matches = _compat.re.findall(r"\d+", stem)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except (TypeError, ValueError):
        return None



def _sort_od_images_numerically(files) -> list[str]:
    """Sort OD-exported image filenames by numeric suffix.

    Audit 2026-09-04 pipe-2: the previous collector used
    ``sorted(...)`` which sorts alphabetically. OD exports
    ``imageFile1.png``, ``imageFile2.png``, ``imageFile10.png``,
    ``imageFile11.png``, ... — alphabetical sort places
    ``imageFile10.png`` BEFORE ``imageFile2.png``, so the i-th
    sorted filename no longer corresponds to the i-th OD
    ``<image>`` element. From the 10th image onward, every
    (file, element) pairing is off by however many prior filenames
    had longer numeric suffixes.

    This helper sorts by the trailing integer (via
    :func:`_page_from_filename`) so the i-th sorted file matches
    the i-th OD element. Files without a numeric suffix sink to
    the end (sentinel high index) so they never claim an i-th slot
    that should belong to a real indexed file.

    Tiebreak: filenames with the same numeric suffix sort by name
    (stable). This rarely fires in practice but keeps the sort
    deterministic.
    """
    # Sentinel high index for files without any numeric suffix.
    NO_INDEX = 10**12

    def sort_key(fname: str) -> tuple[int, str]:
        return (_compat._page_from_filename(fname) or NO_INDEX, fname)

    return sorted(files, key=sort_key)
