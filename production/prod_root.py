"""Resolve the operator-machine data roots for the production scripts.

2026-12-14 (scripts P2-7): nine scripts in this directory hard-coded
``/home/user/shenyaxuan/Radiolaria_Production`` (and the sibling
``Radiolaria_Export_*`` tree). That absolute path exists on exactly one
machine, so on any other checkout those scripts could not run at all -- and
the same directory already had a SECOND convention (``dedup_panels.py`` read
``RLPE_PRODUCTION_ROOT``, ``apply_personal_verdicts.py`` read
``RLPE_PROD_ROOT`` / ``RLPE_EXPORT_ROOT``). Two conventions in one directory
meant a new script picked one at random.

This module is the single resolution point. Import it, do not re-derive paths::

    from prod_root import PROD_ROOT
    SRC = PROD_ROOT / "work" / "manifests" / "matches.jsonl"

The root must be configured. A silent fallback to the old absolute path is
exactly what made the failure mode "works on the author's machine only".
"""

from __future__ import annotations

import os
from pathlib import Path

#: Environment variables that may carry the production data root, in priority
#: order. ``RLPE_PROD_ROOT`` is the documented name; the other two are the
#: historical spellings that ``dedup_panels.py`` / ``export_stage_format.py``
#: / ``apply_personal_verdicts.py`` already honoured, kept so existing
#: operator environments keep working.
PROD_ROOT_ENV = ("RLPE_PROD_ROOT", "RLPE_PRODUCTION_ROOT")

#: Environment variables that may carry the delivery (export) root.
EXPORT_ROOT_ENV = ("RLPE_EXPORT_ROOT",)

#: The repository root (``production/`` sits directly under it).
REPO_ROOT = Path(__file__).resolve().parents[1]


def _first_env(names: tuple[str, ...]) -> Path | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return None


def require_root(names: tuple[str, ...], what: str) -> Path:
    """Return the configured root, or exit with an actionable message."""
    root = _first_env(names)
    if root is None:
        joined = " or ".join(names)
        raise SystemExit(
            f"{what} is not configured: set {joined} to the directory that "
            "holds work/manifests. These scripts used to assume "
            "/home/user/shenyaxuan, which only exists on one machine."
        )
    return root


#: Production data root (``work/manifests``, ``production/*.json``, ``pdfs``).
PROD_ROOT = require_root(PROD_ROOT_ENV, "the production data root")
