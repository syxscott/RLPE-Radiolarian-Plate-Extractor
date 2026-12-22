# ruff: noqa: F401
"""
Compatibility facade for focused geology extraction modules.

Implementation lives in ``rlpe._geology``. The historical source guards remain
valid: ``_classify_coordinate_age`` keeps its ``match_start - 400`` window and
performs ``return None`` on ambiguous context; ``_PALEO_KEYWORDS_RE`` replaces bare
substring checks. ``extract_geology_from_sections`` still validates ages with
``classify_age_string`` and applies ``_formation_name_ok``; panel linking still
excludes ``systematic_paleontology`` sections.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from .biozone_patterns import RANGE_DASH, SAME_LINE_JOIN, SAME_LINE_WORD_GAP
from .geo_coords import parse_coordinate
from .paleo_keywords import QUALIFIED_PALEO_KEYWORDS
from .text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)

logger = logging.getLogger(__name__)

from ._geology.linking import (
    _extract_first,
    ages_consistent,
    build_knowledge_graph,
    dedup_geology_records,
    filter_links_consistent_with_anchor,
    link_panels_to_geology,
    link_species_to_geology,
)
from ._geology.models import (
    GeologyRecord,
)
from ._geology.patterns import (
    _AGE_RANGE_PATTERN,
    _BIOZONE_RE,
    _CHEMOSTRAT_ACRONYMS,
    _CHEMOSTRAT_PHRASES,
    _CHEMOSTRAT_VOCAB,
    _COUNTRIES,
    _COUNTRY_CENTROIDS,
    _COUNTRY_RE,
    _FACIES_VOCAB,
    _FORMATION_RE,
    _FORMATION_STOPWORD_PREFIXES,
    _GROUP_RE,
    _ISOTOPE_PATTERN,
    _LITHOLOGY_TERMS,
    _MEMBER_RE,
    _MODERN_KEYWORDS,
    _MODERN_KEYWORDS_RE,
    _PALEO_KEYWORDS,
    _PALEO_KEYWORDS_RE,
    _PALEOENV_VOCAB,
    _REDOX_VOCAB,
    _REGION_TO_COUNTRY,
    AGE_PATTERN,
    CHEMOSTRAT_PATTERN,
    FACIES_PATTERN,
    FORMATION_PATTERN,
    LITHOLOGY_PATTERN,
    LOCALITY_PATTERN,
    PALEOENV_PATTERN,
    REDOX_PATTERN,
    _starts_with_stopword,
    _strip_leading_article,
)
from ._geology.sample_units import (
    _SAMPLE_CODE_ALNUM_RE,
    _SAMPLE_UNIT_RE,
    _norm_sample_unit_key,
    extract_sample_unit_map_regex,
    parse_sample_resolution_response,
    sample_code_aliases,
    sample_codes_match,
)
from ._geology.section_extraction import (
    _AUTHOR_INITIALS_TOKEN_RE,
    _age_classification_has_name,
    _classify_coordinate_age,
    _extract_first_coord,
    _is_author_line_title,
    extract_geology_from_sections,
)
from ._geology.unit_age import (
    _ITEM_HYPHEN_SAMPLE_RE,
    _ITEM_SAMPLE_RE,
    _ITEM_SITE_SAMPLE_RE,
    _ITEM_SPLIT_RE,
    _ITEM_UNIT_RE,
    _STAGE_PHRASE_RE,
    _STAGE_TAIL_RE,
    _STAGE_WORDS,
    _UNIT_AGE_ASSIGNED_RE,
    _UNIT_AGE_BEFORE_RE,
    _UNIT_AGE_DATED_RE,
    _UNIT_AGE_HEADING_RE,
    _UNIT_NAME_RE,
    _UNIT_PAREN_AGE_RE,
    _norm_unit_key,
    _trim_age_before_unit,
    _trim_unit_age_text,
    build_unit_resolution_prompt,
    extract_caption_item_context,
    extract_unit_age_map_regex,
    parse_unit_resolution_response,
)

GeologyRecord.__module__ = __name__
