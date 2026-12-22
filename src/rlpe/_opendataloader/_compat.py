from __future__ import annotations

from typing import Any


class _FacadeProxy:
    """Resolve legacy module globals at call time so facade monkeypatches work."""

    def __getattr__(self, name: str) -> Any:
        from .. import opendataloader_extractor

        return getattr(opendataloader_extractor, name)


compat = _FacadeProxy()
