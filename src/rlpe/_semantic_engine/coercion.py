from __future__ import annotations

import math
import re
from typing import Any

from . import _compat

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_LABEL_RANGE_RE = re.compile(r"^\s*([A-Za-z0-9]+)\s*[-–~]\s*([A-Za-z0-9]+)\s*$")


def _expand_label_range(s: str) -> list[str]:
    """Expand 'A-D' / '3-5' to ['A','B','C','D']; pass through if not a range.

    Audit 2026-09-01 BL-21: the previous implementation used
    ``range(int(a), int(b) + 1)`` which returns an empty list when
    ``int(a) > int(b)`` — silently dropping the entire panel's species
    association. The LLM sometimes emits "Z-A" / "9-3" (reverse order).
    Normalise to ascending order before iterating.
    """
    m = _compat._LABEL_RANGE_RE.match(s)
    if not m:
        return [s.strip()] if s.strip() else []
    a, b = m.group(1), m.group(2)
    # Letters
    if len(a) == 1 and len(b) == 1 and a.isalpha() and b.isalpha():
        if a.isupper() and b.isupper():
            lo, hi = sorted([ord(a), ord(b)])
            return [chr(c) for c in range(lo, hi + 1)]
        if a.islower() and b.islower():
            lo, hi = sorted([ord(a), ord(b)])
            return [chr(c) for c in range(lo, hi + 1)]
    # Digits
    if a.isdigit() and b.isdigit():
        ia, ib = int(a), int(b)
        lo, hi = sorted([ia, ib])
        return [str(i) for i in range(lo, hi + 1)]
    return [s]


def _safe_int(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return None


def _safe_float(v: Any, default: float = 0.0) -> float:
    """Parse a numeric confidence the LLM may have emitted as a string
    ("0.8") or as a non-numeric label ("high"). Returns ``default`` on
    anything unparseable (audit 2026-07-31: a bare ``float()`` here
    crashed match_panel and voided the paid LLM judgement)."""
    if isinstance(v, (int, float)):
        return float(v)
    if v is None:
        return default
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return default


def _safe_conf(value: Any, default: float = 0.0, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a model-supplied confidence to ``[lo, hi]``.

    2026-10-25 (round-6 P1): Python's ``json`` accepts the bare
    ``NaN``/``Infinity`` literals, and CPython's ``min(1.0, nan)``
    returns ``1.0`` (the comparison is False so the FIRST argument
    survives) — the previous ``max(0.0, min(1.0, conf))`` clamp
    upgraded a garbage verdict to PERFECT confidence, sailing through
    every downstream threshold gate. Non-finite values return the
    default instead.
    """
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _safe_bool(v: Any, default: bool = False) -> bool:
    """Parse a JSON boolean that the LLM may have emitted as a STRING.

    audit 2026-07-31: ``bool("false")`` is True in Python — LLM
    returning ``"is_radiolarian_plate": "false"`` used to pass the
    stage-2 gate as a real radiolarian plate (and vice versa). Accepts
    real bools and the common string spellings.
    """
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in {"true", "yes", "1", "y", "t"}:
        return True
    if s in {"false", "no", "0", "n", "f", ""}:
        return False
    return default


def _coerce_label(value: Any) -> str | None:
    """Phase 38: LLM sometimes returns visible_label as a list (e.g.
    ``["A", "B"]``) when it sees two labels on the same panel. The
    old code did ``str(value).strip()`` which produced the Python
    repr ``"['A', 'B']"`` and broke downstream panel_id assignment.
    Join list values; coerce numbers / None to a clean string."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s or None
    if isinstance(value, (list, tuple)):
        parts = [_compat._coerce_label(v) for v in value]
        joined = ", ".join(p for p in parts if p)
        return joined or None
    if isinstance(value, (int, float)):
        s = str(value).strip()
        return s or None
    # Last resort: stringify but avoid the "['x', 'y']" repr trap.
    s = str(value).strip()
    return s or None


def _coerce_bbox(
    v: Any,
    img_w: int,
    img_h: int,
    *,
    bbox_format: str = "xywh",
) -> tuple[int, int, int, int] | None:
    """Coerce LLM bbox output (often normalized 0-1) to absolute pixel coords.

    ``bbox_format`` selects the pixel-coordinate convention of the raw
    four numbers.  ``"xywh"`` (the prompt's requested format) treats them
    as ``[x, y, w, h]``; ``"xyxy"`` treats them as ``[x1, y1, x2, y2]``
    corner coordinates and converts them to ``xywh`` before clamping.
    Some vision models ignore the prompt and answer in corner form; see
    :func:`_resolve_bbox_formats` for the batch-level detection.

    Detection rule: ``max(nums) <= 1.01`` (1.0 + 0.01 float tolerance) means
    normalized, regardless of image size. The previous code additionally
    required ``img_w > 100 or img_h > 100`` — when LLM returned normalized
    coordinates for a thumbnail-sized figure (e.g. a 80x80 plate image),
    the size guard silently routed the bbox through the pixel path, which
    truncated the four values to ``(0, 0, 1, 1)`` and broke Stage 3 /
    multi-plate enrichment crops. Real pixel values ≤ 1 are exceedingly
    rare in any meaningful figure (a 1x1 bbox is useless to the
    segmenter), so the 1.01 tolerance alone is sufficient to disambiguate.

    Phase 6D audit 2026-08-19 NIT-1: enforce strict ``[0.0, 1.0]`` range
    on normalized bboxes. The previous code silently clamped negative
    values to 0 and values > 1.0 to ``img_w / img_h`` in the pixel path,
    which masked malformed LLM output (e.g. ``[-0.5, 0.3, 0.4, 0.2]``
    or ``[0.5, 0.3, 1.5, 0.2]``). We now raise :class:`ValueError` so
    the caller can log the source figure / caption and decide whether
    to skip the panel or retry the LLM call.

    2026-10-21 (bug audit M4): the "normalized coordinate > 1.0" guard
    used to be ``max(nums) <= 1.01 and any(n > 1.0)`` — which could only
    ever fire inside the razor-thin ``(1.0, 1.01]`` sliver, so the
    example cited in the docstring above (``[0.5, 0.3, 1.5, 0.2]``)
    did NOT raise; it was silently clamped to the degenerate
    ``(0, 0, 1, 1)`` box.  The classification now also treats a box
    whose ORIGIN is fractional-normalized (``x <= 1.0 and y <= 1.0``
    with at least one non-integral) as normalized, so mixed
    coordinate-system boxes are rejected as intended.
    """
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    try:
        nums = [float(x) for x in v]
    except Exception:
        return None
    # NIT-1: reject any negative coordinate. Negative values are
    # meaningless for both normalized (axis convention) and pixel
    # (image-origin) interpretations — no clamping can recover them.
    if any(n < 0.0 for n in nums):
        raise ValueError(
            f"_coerce_bbox: negative coordinate in {v!r} (img_w={img_w}, img_h={img_h})"
        )
    # NIT-1: for normalized bbox, every value must be in [0.0, 1.0].
    # Silently clamping > 1.0 to the image edge would collapse a
    # malformed bbox into a full-image rectangle, which then poisons
    # the segmenter with a panel that spans the whole figure.
    #
    # 2026-10-21 (bug audit): the ORIGINAL condition was
    # ``max(nums) <= 1.01 and any(n > 1.0)`` — a tautology in disguise.
    # ``max(nums) <= 1.01`` is what CLASSIFIES a box as normalized, so
    # the guard could only ever fire for values inside the razor-thin
    # (1.0, 1.01] sliver.  The docstring's own example
    # ``[0.5, 0.3, 1.5, 0.2]`` (max = 1.5 > 1.01) therefore never
    # raised at all — it fell through to the pixel path and was
    # silently clamped to the degenerate ``(0, 0, 1, 1)`` box.
    #
    # Fixed classification: a box is NORMALIZED when EITHER
    #   (a) max(nums) <= 1.01                      (the historical rule), OR
    #   (b) the ORIGIN is fractional-normalized: x <= 1.0 and y <= 1.0
    #       and at least one of them is non-integral.
    # Case (b) catches the mixed box the docstring describes: the
    # origin says "normalized", the extent says "pixel", so the box
    # mixes coordinate systems and must be rejected rather than
    # clamped.  A genuine pixel box is unaffected because pixel
    # coordinates are integers — ``[0, 0, 100, 80]`` keeps the pixel
    # path, and ``[10, 20, 100, 200]`` is plainly pixel.
    origin_is_fractional = (
        nums[0] <= 1.0 and nums[1] <= 1.0 and (nums[0] != int(nums[0]) or nums[1] != int(nums[1]))
    )
    looks_normalized = max(nums) <= 1.01 or origin_is_fractional
    if looks_normalized and any(n > 1.0 for n in nums):
        raise ValueError(
            f"_coerce_bbox: normalized coordinate > 1.0 in {v!r} (img_w={img_w}, img_h={img_h})"
        )
    # P4-9 fix: require at least one value > 1.0 to classify as
    # pixel coords. A 1x1 pixel bbox at the origin has max=1.0, which
    # would incorrectly match the normalized threshold and get scaled
    # by image dimensions (e.g. 4000x3000 → 40x30, wrong).
    if max(nums) <= 1.01 and min(nums) >= 0:
        x, y, w, h = nums
        x_px = max(0, int(x * img_w))
        y_px = max(0, int(y * img_h))
        # Width: pixel value, minimum 1, capped at available distance to right edge
        w_px = max(1, min(int(w * img_w), img_w - x_px))
        h_px = max(1, min(int(h * img_h), img_h - y_px))
        return (x_px, y_px, w_px, h_px)
    # Pixel path: clamp each coord to image bounds (Phase 55 audit fix)
    w_raw = nums[2]
    h_raw = nums[3]
    if bbox_format == "xyxy":
        # Corner coordinates: only valid when the far corner is past the
        # origin.  A malformed corner box falls back to the size form so
        # one bad panel cannot collapse into a zero-area rectangle.
        if nums[2] > nums[0] and nums[3] > nums[1]:
            w_raw = nums[2] - nums[0]
            h_raw = nums[3] - nums[1]
    x = max(0, min(int(nums[0]), img_w))
    y = max(0, min(int(nums[1]), img_h))
    w = max(1, min(int(w_raw), img_w - x))
    h = max(1, min(int(h_raw), img_h - y))
    return (x, y, w, h)


def _bbox_rect(nums: list[float], fmt: str) -> tuple[tuple[float, float, float, float], float] | None:
    """Return ``(rect, overflow)`` for one raw pixel box under ``fmt``."""
    x, y = nums[0], nums[1]
    if fmt == "xyxy":
        x2, y2 = nums[2], nums[3]
        if x2 <= x or y2 <= y:
            return None
        w, h = x2 - x, y2 - y
    else:
        w, h = nums[2], nums[3]
        if w <= 0 or h <= 0:
            return None
    return (x, y, w, h), 0.0


def _bbox_batch_cost(
    bboxes: list[Any],
    formats: list[str],
    img_w: int,
    img_h: int,
) -> float:
    """Lower is better: penalise invalid boxes, out-of-bounds and overlap.

    Overlap is the main signal separating ``[x1,y1,x2,y2]`` from
    ``[x,y,w,h]``: a corner-coded answer read as width/height stretches
    every box into its neighbour.  Out-of-bounds catches the rightmost
    column whose width equals the plate width.
    """
    invalid = 0
    overflow = 0.0
    rects: list[tuple[float, float, float, float]] = []
    for nums, fmt in zip(bboxes, formats):
        res = _bbox_rect(nums, fmt)
        if res is None:
            invalid += 1
            continue
        (x, y, w, h), _ = res
        rects.append((x, y, w, h))
        overflow += (
            max(0.0, x + w - img_w)
            + max(0.0, y + h - img_h)
            + max(0.0, -x)
            + max(0.0, -y)
        )
    overlap = 0.0
    for i in range(len(rects)):
        ax, ay, aw, ah = rects[i]
        for j in range(i + 1, len(rects)):
            bx, by, bw, bh = rects[j]
            ix = min(ax + aw, bx + bw) - max(ax, bx)
            iy = min(ay + ah, by + bh) - max(ay, by)
            if ix <= 0 or iy <= 0:
                continue
            denom = min(aw * ah, bw * bh)
            if denom > 0:
                overlap += (ix * iy) / denom
    scale = max(1.0, float(img_w + img_h))
    return invalid * 100.0 + overlap * 10.0 + (overflow / scale) * 0.1


def _pixel_bbox_candidates(raw_values: list[Any]) -> dict[int, list[float]]:
    """Extract raw pixel-form bbox numbers (skip normalized / malformed)."""
    out: dict[int, list[float]] = {}
    for idx, v in enumerate(raw_values):
        if not isinstance(v, (list, tuple)) or len(v) != 4:
            continue
        try:
            nums = [float(x) for x in v]
        except Exception:
            continue
        if any(n < 0.0 for n in nums):
            continue
        if max(nums) <= 1.01:
            # Normalized box — always interpreted as xywh and scaled by
            # _coerce_bbox; it carries no signal about the pixel
            # convention used by the rest of the response.
            continue
        if any(n != n or math.isinf(n) for n in nums):
            continue
        out[idx] = nums
    return out


def _resolve_bbox_format(
    raw_values: list[Any], img_w: int, img_h: int
) -> str:
    """Pick the batch-level pixel convention: ``"xyxy"`` or ``"xywh"``."""
    candidates = _pixel_bbox_candidates(raw_values)
    if not candidates:
        return "xywh"
    idxs = list(candidates)
    boxes = [candidates[i] for i in idxs]
    cost_xywh = _bbox_batch_cost(boxes, ["xywh"] * len(boxes), img_w, img_h)
    cost_xyxy = _bbox_batch_cost(boxes, ["xyxy"] * len(boxes), img_w, img_h)
    return "xyxy" if cost_xyxy + 0.05 < cost_xywh else "xywh"


def _resolve_bbox_formats(
    raw_values: list[Any], img_w: int, img_h: int
) -> list[str]:
    """Per-box pixel convention: batch vote followed by local repairs.

    Clean responses use one convention throughout; a single stray box
    (e.g. the model switches style halfway) is repaired by flipping its
    convention whenever that strictly lowers the batch cost.
    """
    default = _resolve_bbox_format(raw_values, img_w, img_h)
    formats = [default] * len(raw_values)
    candidates = _pixel_bbox_candidates(raw_values)
    if not candidates:
        return formats
    idxs = list(candidates)
    boxes = [candidates[i] for i in idxs]
    local = [formats[i] for i in idxs]
    for _ in range(3):
        changed = False
        base = _bbox_batch_cost(boxes, local, img_w, img_h)
        for pos in range(len(boxes)):
            alt = "xywh" if local[pos] == "xyxy" else "xyxy"
            trial = list(local)
            trial[pos] = alt
            if _bbox_batch_cost(boxes, trial, img_w, img_h) + 0.02 < base:
                local = trial
                base = _bbox_batch_cost(boxes, local, img_w, img_h)
                changed = True
        if not changed:
            break
    for pos, idx in enumerate(idxs):
        formats[idx] = local[pos]
    return formats
