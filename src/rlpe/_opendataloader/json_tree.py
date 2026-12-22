from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._compat import compat


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _iter_all_elements(kids: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Recursively yield every element in the content tree."""
    for kid in kids:
        yield kid
        children = (
            kid.get("kids") or kid.get("rows") or kid.get("list items") or kid.get("cells") or []
        )
        if isinstance(children, list):
            yield from compat._iter_all_elements(children)


def _collect_images(kids: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recursively gather every image element from the content tree."""
    out: list[dict[str, Any]] = []
    for el in compat._iter_all_elements(kids):
        if isinstance(el, dict) and el.get("type") == "image":
            out.append(el)
    return out


def _images_page_index(images: list[dict[str, Any]]) -> set[int]:
    """Return the set of page numbers that contain at least one image."""
    return {
        int(img.get("page number", 0) or 0)
        for img in images
        if int(img.get("page number", 0) or 0) > 0
    }


def _merge_nearby_images(
    images: list[dict[str, Any]], gap_pt: float = 72.0
) -> list[list[dict[str, Any]]]:
    """Group images on the same page into plate groups by spatial proximity."""
    # Group by page
    by_page: dict[int, list[dict[str, Any]]] = {}
    for img in images:
        page = img.get("page number", 1)
        by_page.setdefault(page, []).append(img)

    plates: list[list[dict[str, Any]]] = []
    for page_imgs in by_page.values():
        # Sort top-to-bottom, left-to-right
        page_imgs.sort(key=lambda el: compat._bbox_top(el) * 10000 + compat._bbox_left(el))

        current: list[dict[str, Any]] = []
        for img in page_imgs:
            if not current:
                current.append(img)
                continue
            # Check distance to the *union* of current group
            if (
                compat._bbox_distance(compat._union_bbox(current), img.get("bounding box"))
                <= gap_pt
            ):
                current.append(img)
            else:
                plates.append(current)
                current = [img]
        if current:
            plates.append(current)

    return plates


def _bbox_distance(
    bbox_a: tuple[float, float, float, float] | None,
    bbox_b: list[float] | None,
) -> float:
    """Minimum euclidean distance between two bounding boxes (PDF points)."""
    if bbox_a is None or bbox_b is None or len(bbox_b) < 4:
        return float("inf")
    a_left, a_bottom, a_right, a_top = bbox_a
    b_left, b_bottom, b_right, b_top = bbox_b

    # If boxes overlap or touch, distance is zero
    if a_right >= b_left and b_right >= a_left and a_top >= b_bottom and b_top >= a_bottom:
        return 0.0

    # Horizontal gap
    dx = max(0.0, b_left - a_right, a_left - b_right)
    # Vertical gap
    dy = max(0.0, b_bottom - a_top, a_bottom - b_top)
    return (dx * dx + dy * dy) ** 0.5


def _union_bbox(images: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    """Return the bounding box spanning all given images."""
    if not images:
        return None
    left = float("inf")
    bottom = float("inf")
    right = float("-inf")
    top = float("-inf")
    for img in images:
        bb = img.get("bounding box")
        if not bb or len(bb) < 4:
            continue
        left = min(left, bb[0])
        bottom = min(bottom, bb[1])
        right = max(right, bb[2])
        top = max(top, bb[3])
    if left == float("inf"):
        return None
    return (left, bottom, right, top)


def _bbox_left(el: dict[str, Any]) -> float:
    bb = el.get("bounding box")
    return float(bb[0]) if bb and len(bb) >= 4 else 0.0


def _bbox_top(el: dict[str, Any]) -> float:
    bb = el.get("bounding box")
    return float(bb[3]) if bb and len(bb) >= 4 else 0.0
