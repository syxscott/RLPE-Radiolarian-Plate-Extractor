# ruff: noqa: F401
"""Compatibility facade for the focused converter implementation modules.

Public and private import paths remain available from ``rlpe.converters``;
moved helpers resolve patchable symbols through ``rlpe._converters._compat``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from ._converters.common import (
    _blank_to_none,
    _stable_id,
    match_result_from_dict,
)
from ._converters.coordinates import (
    _coordinate_uncertainty_for,
    _resolve_modern_coord,
)
from ._converters.figure import (
    figure_records_from_matches,
)
from ._converters.geology import (
    _geology_context_id,
    _geology_links_from_meta,
    _pbdb_enrich_geology,
    geology_contexts_from_matches,
)
from ._converters.locality import (
    _locality_id,
    locality_records_from_geology,
)
from ._converters.morphology import (
    _safe_morphology_record,
    morphology_records_from_matches,
)
from ._converters.paleo import (
    paleo_coordinates_from_localities,
)
from ._converters.panel import (
    _CRITICAL_REVIEW_REASONS,
    _panel_review_reasons,
    _review_priority_from_reasons,
    _scale_bar_from_meta,
    _validate_bbox,
    panel_metadata_from_match,
    panel_record_from_match,
)
from ._converters.paper import (
    paper_metadata_from_internal,
    paper_records_from_matches,
)
from ._converters.run_output import (
    _coerce_provenance,
    run_output_from_provenance,
    write_run_output_streaming,
)
from ._converters.sample import (
    sample_records_from_matches,
)
from ._converters.taxon import (
    _canonical_taxon_id,
    _extract_authorship,
    _normalise_species_name,
    _normalize_dwc_name,
    _taxon_parts,
    _verbatim_species_name,
    taxon_records_from_matches,
)
from ._converters.warnings import (
    _warning_record,
    warnings_from_matches,
)
from .evaluation.metrics import wilson_score_interval
from .gbdb import normalize_species_key
from .review import (
    REVIEW_TIERS,
    aggregate_review_tier,
    compute_confidence_profile,
    compute_review_tier,
)
from .schema_models import (
    FigureRecord,
    GeologyContextRecord,
    GeologyLinkRecord,
    LocalityRecord,
    MorphologyRecord,
    PaleoCoordinateRecord,
    PanelMetadata,
    PanelRecord,
    PaperMetadataRecord,
    PaperRecord,
    ProvenanceRecord,
    SampleRecord,
    ScaleBarRecord,
    TaxonRecord,
    WarningRecord,
)
from .taxon_groups import taxon_group_for_species
from .types import MatchResult
from .types import PaperMetadata as InternalPaperMetadata
from .utils import _json_default, ensure_dir

logger = logging.getLogger(__name__)
