"""GBDB command-line arguments kept separate from the main parser builder."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path


def _add_gbdb_arguments(
    parser: argparse.ArgumentParser,
    expand_user_path: Callable[[str], Path],
) -> None:
    """Register the opt-in offline GBDB reference-index options."""
    parser.add_argument(
        "--use-gbdb",
        action="store_true",
        help="Attach offline GBDB (Geobiodiversity Database) reference data "
        "(taxonomy + Chinese-locality occurrences) to each row's metadata. "
        "Complements --use-paleodb. Requires a locally built index "
        "(python -m rlpe.gbdb build).",
    )
    parser.add_argument(
        "--gbdb-db-path",
        type=expand_user_path,
        default=None,
        help="Path to the GBDB SQLite index (default ~/.cache/rlpe/gbdb/gbdb.sqlite3).",
    )
    parser.add_argument(
        "--gbdb-max-occurrences",
        type=int,
        default=25,
        help="Max GBDB occurrence records per species (default 25).",
    )
