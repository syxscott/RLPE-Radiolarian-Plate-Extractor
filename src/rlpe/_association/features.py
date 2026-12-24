"""Features helpers for ``rlpe.association``."""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import _compat


def _panel_bbox_corners(bbox):
    """2026-09-29 (bbox format unification): PanelCandidate.bbox is
    (x, y, w, h) per segmentation.py; the dataset standard is corner
    coordinates [x1, y1, x2, y2]. Convert once at the MatchResult
    boundary so every persisted row is corner-form."""
    try:
        x, y, w, h = bbox
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w > 0 and h > 0:
            return [x, y, x + w, y + h]
    except (TypeError, ValueError):
        pass
    return list(bbox)


def _token_in_panel(token: _compat.OCRToken, panel: _compat.PanelCandidate) -> bool:
    x, y, w, h = panel.bbox
    tx, ty, tw, th = token.bbox
    center_x = tx + tw / 2
    center_y = ty + th / 2
    return x <= center_x <= x + w and y <= center_y <= y + h


def _panel_features(panel: _compat.PanelCandidate, img_w: int, img_h: int, idx: int) -> list[float]:
    x, y, w, h = panel.bbox
    cx, cy = x + w * 0.5, y + h * 0.5
    area = max(1.0, w * h)
    return [
        x / max(1, img_w),
        y / max(1, img_h),
        w / max(1, img_w),
        h / max(1, img_h),
        cx / max(1, img_w),
        cy / max(1, img_h),
        area / max(1.0, img_w * img_h),
        # 2026-10-23 (P3): the per-index feature used to carry idx/100,
        # which let an untrained/under-trained matcher learn a
        # "i-th panel ↔ i-th species" positional shortcut instead of
        # geometric compatibility. Zeroed (slot kept so existing
        # checkpoints keep their input shape).
        0.0,
        float(panel.score),
        1.0,
        0.0,
        0.0,
    ]


def _label_features(token: _compat.OCRToken, img_w: int, img_h: int, idx: int) -> list[float]:
    x, y, w, h = token.bbox
    cx, cy = x + w * 0.5, y + h * 0.5
    area = max(1.0, w * h)
    val = _compat._label_to_scalar(token.text)
    return [
        x / max(1, img_w),
        y / max(1, img_h),
        w / max(1, img_w),
        h / max(1, img_h),
        cx / max(1, img_w),
        cy / max(1, img_h),
        area / max(1.0, img_w * img_h),
        # 2026-10-23 (P3): positional feature zeroed — see
        # _panel_features for the shortcut-learning rationale.
        0.0,
        float(token.confidence),
        val,
        1.0,
        0.0,
    ]


def _species_features(name: str, idx: int) -> list[float]:
    genus_len = len(name.split(" ")[0]) if name else 0
    words = len(name.split()) if name else 0
    has_qual = 1.0 if _compat._SPECIES_QUAL.search(name or "") else 0.0
    return [
        float(genus_len) / 30.0,
        float(words) / 6.0,
        has_qual,
        # 2026-10-23 (P3): positional feature zeroed — see
        # _panel_features for the shortcut-learning rationale.
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]


def _label_to_scalar(text: str) -> float:
    t = (text or "").strip()
    if _compat._SINGLE_UPPER.fullmatch(t):
        return (ord(t) - ord("A") + 1) / 26.0
    if _compat._SINGLE_DIGITS.fullmatch(t):
        return min(1.0, int(t) / 20.0)
    return 0.0


def _bipartite_assign(
    prob_matrix: np.ndarray, items: list[str], min_assign_prob: float = 0.3
) -> list[str | None]:
    if prob_matrix.size == 0 or not items:
        return [None] * (prob_matrix.shape[0] if prob_matrix.ndim > 0 else 0)
    n_panels, n_items = prob_matrix.shape
    assigned: list[str | None] = [None] * n_panels

    # 优先使用Hungarian最优匹配；缺失scipy时回退贪心。
    try:
        from scipy.optimize import linear_sum_assignment

        cost = -prob_matrix
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if r < n_panels and c < n_items:
                # 2026-10-25 (round-6 P2): the Hungarian solution
                # forces an assignment for every panel even when the
                # evidence is ~zero — and the consumer then masks the
                # panel-detector score over neural_conf, making a
                # p≈0.01 assignment indistinguishable from a good one.
                # Refuse pairings below the probability floor.
                if prob_matrix[r, c] >= min_assign_prob:
                    assigned[r] = items[c]
        return assigned
    except Exception:
        used = set()
        for r in range(n_panels):
            order = np.argsort(-prob_matrix[r])
            for c in order:
                if int(c) not in used:
                    if prob_matrix[r, int(c)] >= min_assign_prob:
                        assigned[r] = items[int(c)]
                        used.add(int(c))
                    break
        return assigned
