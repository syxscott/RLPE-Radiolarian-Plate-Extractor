"""Runtime compatibility bridge for the converters facade.

Moved implementation resolves symbols through this module so existing
operators and tests that patch ``rlpe.converters`` keep working.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

_facade: ModuleType | None = None


def _get_facade() -> ModuleType:
    global _facade
    if _facade is None:
        _facade = import_module("rlpe.converters")
    return _facade


def __getattr__(name: str) -> Any:
    return getattr(_get_facade(), name)
