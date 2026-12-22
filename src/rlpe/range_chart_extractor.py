# ruff: noqa: F401
"""
Range chart (stratigraphic distribution diagram) extractor.

A range chart is a figure type that shows the stratigraphic distribution of
species across measured sections — it pairs with a radiolarian paper's
plate figures and is the single richest source of geological context for
each extracted panel.

Pipeline integration
--------------------
This module runs AFTER ``OpenDataLoaderExtractor`` (which gives us figure
images + captions) and AFTER ``panel detection`` (which gives us per-figure
panel records with species). The role here is:

  1. Classify each figure as ``plate`` (SEM images) / ``range_chart`` /
     ``map`` / ``photo`` / ``other`` — a range chart gets special handling.
  2. Send the range-chart image + caption to LLM LLM vision and extract
     sections, species ranges, biozones, and other fossil occurrences as
     a strict JSON contract.
  3. Link the extracted geology back to the per-panel records: each panel
     that has a species matching a ``species_ranges`` entry inherits that
     entry's section, age_range, biozone, and range_top/range_base as a
     new ``GeologyLinkRecord`` attached to the panel's ``geology_links``.

The extraction prompt in ``rlpe._range_chart.extraction`` includes
``zone_authority`` and ``zone_publication_year`` so the model can emit structured
biozone provenance.

The linking step is what makes this useful in practice: the panel records
already drive the downstream DwC export (see ``exporters/analysis.py``),
and a per-panel geology_links entry now carries stratigraphic context
that was previously only available in the raw text via the regex-based
``geology_extraction.extract_geology_from_sections``.

Design constraints
-----------------
  - Pure-vision: we rely on the LLM to read the chart, not on a brittle
    rule-based parser of the chart's column layout. Range-chart layouts
    vary wildly between papers (sections side-by-side vs stacked, with or
    without a lithology column, with or without numeric depth scales) and
    a layout parser would overfit to one paper's style.
  - Honest confidence: every record carries a ``confidence`` (0..1). The
    downstream merge step records the provenance of the link
    (``extraction_source="range_chart_vision"``) so an operator can
    filter out low-confidence links without losing the data.
  - Best-effort OCR: LLM's text reading on low-resolution charts is noisy;
    we accept spelling errors in species names and recover via the
    existing ``_normalize_species`` against gold/caption-parser output.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

from .taxon import non_taxon_reason

logger = logging.getLogger(__name__)

from ._range_chart.classify import (
    _looks_like_core_chart,
    classify_figure_type,
)
from ._range_chart.constants import (
    _CORE_SITE_RE,
    _FIGURE_TYPE_PROMPT_KEYWORDS,
    _PLATE_SUBSTRING_VETO_WORDS,
    _PLATE_WORD_RE,
)
from ._range_chart.extraction import (
    _RANGE_CHART_SYSTEM_PROMPT,
    _coerce_formation_list,
    _parse_extraction_response,
    extract_range_chart,
)
from ._range_chart.json_utils import (
    _extract_balanced_json_object,
    _safe_json_loads,
)
from ._range_chart.links import (
    _QUALIFIER_RE,
    _norm,
    _qualifier,
    _species_match,
    build_geology_links_for_panels,
)
from ._range_chart.models import (
    BiozoneRecord,
    RangeChartResult,
    RangeChartSection,
    SpeciesRange,
)

RangeChartSection.__module__ = __name__
SpeciesRange.__module__ = __name__
BiozoneRecord.__module__ = __name__
RangeChartResult.__module__ = __name__
