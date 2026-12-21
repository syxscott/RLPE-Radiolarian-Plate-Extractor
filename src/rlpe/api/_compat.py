"""Runtime compatibility bridge for the API facade.

Moved implementation resolves symbols through this module so existing
operators/tests that patch the facade keep working during the incremental
refactor.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# Bind once while the facade is initialising. Re-importing it on every
# attribute access would jump to a newly reloaded module and make patches
# applied to the original facade silently miss the moved implementation.
_facade = import_module("rlpe.api.app")


def __getattr__(name: str) -> Any:
    return getattr(_facade, name)
