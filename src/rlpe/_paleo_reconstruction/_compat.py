"""Lazy bridge to the historical rlpe.paleo_reconstruction namespace."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _facade() -> Any:
    return import_module("rlpe.paleo_reconstruction")


def __getattr__(name: str) -> Any:
    return getattr(_facade(), name)
