"""Runtime compatibility bridge for ``rlpe.range_chart_extractor``.

Moved implementation resolves symbols through this module so existing
operators and tests that patch the facade keep working.

The facade is bound ONCE, on first use, and never re-imported: re-binding
on every attribute access would jump to a newly reloaded module and make
patches applied to the original facade silently miss the moved
implementation. Binding lazily (instead of at import time) also keeps the
implementation modules free of an import-time cycle with the facade.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

_facade: ModuleType | None = None


def _get_facade() -> ModuleType:
    global _facade
    if _facade is None:
        _facade = import_module("rlpe.range_chart_extractor")
    return _facade


def __getattr__(name: str) -> Any:
    return getattr(_get_facade(), name)
