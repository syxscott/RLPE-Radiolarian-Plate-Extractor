# ruff: noqa: F401
"""
Stratigraphy helpers: ICS chronostratigraphic chart lookup + PBDB fallback.

Two-tier age classification:

  1. **Local ICS table** — period / epoch / age (≈100 entries, EN+CN) loaded
     eagerly.  Fast, deterministic, no network.

  2. **PBDB ``/intervals/list.json`` fallback** — fetched on first miss, cached
     to disk under ``~/.cache/rlpe/paleodb/intervals.json``.  Used when the
     local table does not contain the input string.

The lookup is case-insensitive and matches modifiers ("Early/Middle/Late" and
"Lower/Middle/Upper" / "上/中/下" in Chinese).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple

from .biozone_patterns import NUMBERED_ZONE_CORE, SAME_LINE_JOIN

logger = logging.getLogger(__name__)

from ._stratigraphy.age_classification import (
    _AGE_RANGE_RE,
    _ICS_ALIASES,
    _MODIFIER_PATTERN,
    _MODIFIER_SEP_RE,
    AgeClassification,
    _build_classification,
    _classify_age_range,
    _midpoint,
    _normalise_modifier_sep,
    _opt_float,
    classify_age_string,
)
from ._stratigraphy.biozones import (
    _BIOZONE_RE,
    _BIOZONE_TO_MA,
    BiozoneMa,
    find_ages_in_text,
    lookup_biozone_ma,
    lookup_biozone_ma_legacy,
)
from ._stratigraphy.ics_data import (
    _ICS_ROWS,
    ICS_BY_PARENT,
    ICS_INDEX,
    _build_index,
)
from ._stratigraphy.pbdb import (
    _PBDB_CACHE_TTL_SECONDS,
    _PBDB_ENDPOINT_URL,
    _PBDB_INTERVALS_CACHE,
    _PBDB_INTERVALS_LOCK,
    _PBDB_INTERVALS_NEG_CACHE,
    _PBDB_LAST_FETCH,
    _PBDB_NEG_TTL_SECONDS,
    _pbdb_lookup,
    fetch_pbdb_intervals,
)

AgeClassification.__module__ = __name__
BiozoneMa.__module__ = __name__
