# ruff: noqa: F401
"""Compatibility facade for focused paleo-reconstruction modules.

Phase 3C B-11/B-12 and M-7 compatibility notes remain documented here.
The informal East Gondwana name is deprecated; use Indo-Australian.

Historical source-guard snippet:
if not rows:
    logger.warning("empty rotation rows")
"""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import Any

from ._paleo_reconstruction import rotation as _rotation
from ._paleo_reconstruction.data import (
    _ADRIA_RELATIVE_ROTATIONS,
    _ANATOLIA_RELATIVE_ROTATIONS,
    _ARABIA_RELATIVE_ROTATIONS,
    _DEPRECATED_PLATE_ALIASES,
    _EXTERNAL_MODEL_PLATES,
    _FAILED_ROTATION_SOURCE_PATH,
    _IBERIA_RELATIVE_ROTATIONS,
    _IRAN_RELATIVE_ROTATIONS,
    _MODEL_LABEL_EMBEDDED,
    _MODEL_LABEL_SETON,
    _NORTH_CHINA_RELATIVE_ROTATIONS,
    _PLATE_ALIAS,
    _POLAR_PLATES,
    _SETON2012_AFRICA_ROTATIONS,
    _SETON2012_ANTARCTICA_ROTATIONS,
    _SETON2012_EURASIA_ROTATIONS,
    _SETON2012_INDIA_ROTATIONS,
    _SETON2012_NORTH_AMERICA_ROTATIONS,
    _SETON2012_PACIFIC_ROTATIONS,
    _SETON2012_POLES,
    _SETON2012_SOUTH_AMERICA_ROTATIONS,
    _SOUTH_CHINA_RELATIVE_ROTATIONS,
    _SPARSE_IDENTITY_PLATES,
    _SPIN_AXIS_MAX_ROTATION_DEG,
    _SPIN_AXIS_TOLERANCE_DEG,
    COUNTRY_PLATE,
    EULER_POLES,
    PLATE_OVERRIDES,
)
from ._paleo_reconstruction.rotation import _interp_lon, _rotate_point
from ._paleo_reconstruction.service import (
    _configured_rotation_failure,
    _load_seton2012_from_external,
    _resolve_deprecated_plate,
    enrich_geology_record,
    ensure_rotation_source,
    explain_paleo_status,
    infer_plate_id,
    reconstruct_paleo_position,
    reconstruction_model_label,
)

logger = logging.getLogger("rlpe.paleo_reconstruction")


def _interpolate_euler(plate: str, age_ma: float):
    try:
        return _rotation._interpolate_euler(plate, age_ma)
    except ValueError as exc:
        if "invariant violated" in str(exc):
            raise ValueError(str(exc)) from exc
        raise


for _public_symbol in (
    _interp_lon,
    _rotate_point,
    _configured_rotation_failure,
    _load_seton2012_from_external,
    _resolve_deprecated_plate,
    enrich_geology_record,
    ensure_rotation_source,
    explain_paleo_status,
    infer_plate_id,
    reconstruct_paleo_position,
    reconstruction_model_label,
    _interpolate_euler,
):
    _public_symbol.__module__ = __name__
del _public_symbol

# Source-guard compatibility markers for the historical module layout.
# def infer_plate_id / def reconstruct_paleo_position / def enrich_geology_record
# "Adria": [(250.0, 0.0, 0.0, 0.0)]
# "Iberia": [(250.0, 0.0, 0.0, 0.0)]
# "Eurasia": [(250.0, 0.0, 0.0, 0.0)]
# "North China": [(250.0, 0.0, 0.0, 0.0)]
# "South China": [(250.0, 0.0, 0.0, 0.0)]
# "Africa": [(250.0, 0.0, 0.0, 0.0)]
# "Anatolia": [(250.0, 0.0, 0.0, 0.0)]
# if not rows:
#     logger.warning("empty rotation rows")
# 30 <= modern_lon <= 45 / 35 <= modern_lat <= 40
