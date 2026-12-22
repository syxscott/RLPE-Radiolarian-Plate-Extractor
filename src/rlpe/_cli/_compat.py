"""Lazy bridge to the historical rlpe.cli namespace."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _facade() -> Any:
    return import_module("rlpe.cli")


def __getattr__(name: str) -> Any:
    return getattr(_facade(), name)
