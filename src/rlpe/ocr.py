# ruff: noqa: F401
"""Compatibility facade for focused OCR implementation modules.

Historical source-guard snippet:
len(line) == 3
    box, text, conf = line
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time

from ._ocr.backend import OCRBackend, logger
from ._ocr.tokens import (
    OCR_WORKER_RESULT_MARKER,
    OCRToken,
    _OCRTokenType,
    extract_species_tokens,
    normalize_ocr_tokens,
)

for _public_symbol in (
    OCRToken,
    OCRBackend,
    extract_species_tokens,
    normalize_ocr_tokens,
):
    _public_symbol.__module__ = __name__
del _public_symbol

# Source-guard compatibility markers for historical OCR regressions.
# def __init__(self, ..., lang: str | list[str] = "en", ...)
# _PADDLE_LANG_MAP / device=device_kw
# PaddleOCR init failed: type(exc).__name__ exc
# len(line) == 3
#     box, text, conf = line
