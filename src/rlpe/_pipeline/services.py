from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PipelineServices:
    """Long-lived services and runtimes owned by one pipeline instance."""

    config: Any
    semantic_engine: Any = None
    gemma_runtime: Any = None
    grobid_client: Any = None
    ocr_backend: Any = None
    taxon_recognizer: Any = None
    panel_segmenter: Any = None
    od_extractor: Any = None
