from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import PaperMetadata


@dataclass(slots=True)
class FigureCaptionPair:
    """A figure image (or merged image group) paired with its caption."""

    figure_id: str
    page_number: int
    image_paths: list[str]  # one or more exported image files
    caption_text: str | None
    merged_bbox: tuple[float, float, float, float] | None  # [left, bottom, right, top] in PDF pts
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OpenDataLoaderResult:
    paper_id: str
    json_data: dict[str, Any] | None
    output_dir: Path
    figures: list[FigureCaptionPair]
    fulltext_sections: list[dict[str, str]]
    success: bool
    error: str | None = None
    paper_metadata: PaperMetadata | None = None
