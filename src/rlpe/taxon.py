# ruff: noqa: F401
"""
Compatibility facade for focused taxon modules.

Implementation lives in ``rlpe._taxon``. Moved helpers resolve symbols through
``rlpe._taxon._compat`` so patches such as ``rlpe.taxon._is_valid_species`` and
the historical ``rlpe.taxon`` logger remain effective.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

from ._taxon.patterns import (
    _HIGHER_RANK_SUFFIX_RE,
    _NON_LATIN_SCRIPT_RE,
    _OPEN_NOM_SPACING_RE,
    _PURE_NUMBER_RE,
    _UNIT_SHAPE_RE,
    _VERDICT_ECHO_RE,
)
from ._taxon.recognizer import (
    TaxonEntity,
    TaxonRecognizer,
)
from ._taxon.sanitizing import (
    SpeciesSanitizeResult,
    normalize_open_nomenclature_spacing,
    sanitize_species_for_writer,
    sanitize_species_value,
)
from ._taxon.validation import (
    _is_valid_species,
    non_taxon_reason,
)
from ._taxon.vocabulary import (
    _ARTICLE_INITIALS,
    _FORM_LABEL_PRECEDERS,
    _KNOWN_AUTHOR_SURNAMES,
    _NON_TAXON_FIRST_WORDS,
    _NON_TAXON_SECOND_WORDS,
    _OPEN_NOM_INITIALS,
    _TABLE_HEADER_VOCAB,
    _TRAILING_PREPOSITIONS,
    _URLISH_RE,
    _WATERMARK_TOKENS,
    HARD_NON_TAXON_TOKENS,
    HIGHER_RANK_NAMES,
    INFORMAL_DESCRIPTOR_TOKENS,
    OPEN_NOMENCLATURE_MARKERS,
    PROSE_NON_TAXON_TOKENS,
)

SpeciesSanitizeResult.__module__ = __name__
TaxonEntity.__module__ = __name__
TaxonRecognizer.__module__ = __name__
