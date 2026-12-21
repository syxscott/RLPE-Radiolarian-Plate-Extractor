from __future__ import annotations

from importlib import import_module
from typing import Any

_facade = import_module("rlpe.pipeline")


def __getattr__(name: str) -> Any:
    return getattr(_facade, name)
