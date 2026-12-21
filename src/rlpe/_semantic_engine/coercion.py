from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

import re
from typing import Any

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
    if not _compat.math.isfinite(f):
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



def _coerce_bbox(v: Any, img_w: int, img_h: int) -> tuple[int, int, int, int] | None:
    """Coerce LLM bbox output (often normalized 0-1) to absolute pixel coords.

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
    x = max(0, min(int(nums[0]), img_w))
    y = max(0, min(int(nums[1]), img_h))
    w = max(1, min(int(nums[2]), img_w - x))
    h = max(1, min(int(nums[3]), img_h - y))
    return (x, y, w, h)
