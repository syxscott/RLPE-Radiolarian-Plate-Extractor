"""Human-readable names for paper and figure output directories."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _safe_component(value: Any, fallback: str) -> str:
    raw = str(value or "").replace("&", " ")
    raw = re.sub(r"[^\w.-]+", "_", raw, flags=re.UNICODE)
    raw = re.sub(r"_+", "_", raw).strip("._-")
    return raw or fallback


def paper_slug(pdf_path: Path | None, paper_metadata: dict[str, Any] | None) -> str:
    metadata = paper_metadata or {}
    raw = pdf_path.stem if pdf_path is not None else ""
    if not raw:
        raw = str(metadata.get("title") or "").strip()
    return _safe_component(raw, str(metadata.get("paper_id") or "paper"))


def rewrite_path_strings(value: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        for old, new in replacements:
            if old and old != new:
                value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [rewrite_path_strings(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(rewrite_path_strings(item, replacements) for item in value)
    if isinstance(value, dict):
        return {key: rewrite_path_strings(item, replacements) for key, item in value.items()}
    return value


def figure_slug(
    figure_id: str,
    caption: str | None = None,
    figure_number: str | None = None,
) -> str:
    text = str(caption or "").strip()
    match = re.match(
        r"^\s*(figure|fig\.?|plate|table)\s*(\d+[a-z]?)",
        text,
        re.IGNORECASE,
    )
    if match:
        kind = match.group(1).lower()
        prefix = "Fig" if kind.startswith("fig") else ("Plate" if kind == "plate" else "Table")
        return _safe_component(f"{prefix}_{match.group(2)}", "Figure")

    plate = re.search(r"_pl(\d+)", str(figure_id or ""), re.IGNORECASE)
    if plate:
        return f"Plate_{int(plate.group(1)):02d}"

    page_fig = re.search(r"_p(\d+)_(\d+)", str(figure_id or ""), re.IGNORECASE)
    if page_fig:
        return f"Page_{int(page_fig.group(1)):03d}_Fig_{int(page_fig.group(2)):02d}"

    if figure_number:
        return _safe_component(f"Fig_{figure_number}", "Figure")
    return _safe_component(figure_id, "Figure")
