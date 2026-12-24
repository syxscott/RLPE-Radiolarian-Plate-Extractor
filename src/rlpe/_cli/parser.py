"""Command-line argument parsing for the historical rlpe.cli API."""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from pathlib import Path
from typing import Any

from .. import __version__ as _PKG_VERSION
from ._parser_build import build_parser as _impl_build_parser

VERSION = _PKG_VERSION


def FloatRange(lo: float, hi: float):
    """Return an argparse ``type=`` validator that rejects values
    outside ``[lo, hi]``.

    Used for ``--yolo-conf`` / ``--yolo-iou`` so a typo like
    ``--yolo-conf 2.0`` (above the legal YOLO range) fails at parse
    time with a clear message, instead of silently being clamped or
    forwarded to Ultralytics which then raises a much less helpful
    ``AssertionError``.
    """

    def _validator(s: str) -> float:
        try:
            v = float(s)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(
                f"expected a number, got {s!r} (must be between {lo} and {hi})"
            )
        if not (lo <= v <= hi):
            raise argparse.ArgumentTypeError(f"value {v} out of range [{lo}, {hi}]")
        return v

    return _validator


# -----------------------------------------------------------------------
# Audit 2026-08-19 Phase 6C (NIT-1): ``--work-dir`` / ``--pdf-dir`` and
# related export / output flags must ``expanduser`` the leading ``~``
# so a user-typed ``~/papers`` actually resolves to the home
# directory. The previous version forwarded the raw ``~`` string into
# :class:`pathlib.Path`, which silently treated it as a relative
# directory name (creating ``./~`` on disk) and only later blew up
# inside ``pdf_dir.exists()``. Wrapping the ``type=`` factory keeps
# the validation one-liner close to the add_argument call site.
# -----------------------------------------------------------------------


def ExpandUserPath(s: str) -> Path:
    """Argparse ``type=`` factory that runs ``os.path.expanduser`` on
    the input string and wraps the result in :class:`pathlib.Path`.

    A leading ``~`` / ``~user`` segment is replaced with the matching
    home directory (``/home/user`` on POSIX, ``C:\\Users\\user`` on
    Windows). ``$VAR`` style expansion is *not* performed here —
    callers wanting env-var substitution should set the env var first.
    """

    if not isinstance(s, str):
        if isinstance(s, Path):
            return s
        raise argparse.ArgumentTypeError(f"expected a path string, got {type(s).__name__}")
    return Path(os.path.expanduser(s))


class _CLIArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that records which options were explicitly supplied."""

    def parse_args(self, args=None, namespace=None) -> argparse.Namespace:  # type: ignore[override]
        parsed = super().parse_args(args, namespace)
        argv = sys.argv[1:] if args is None else list(args)

        # Seed every destination with a sentinel so argparse only replaces
        # values for options actually present in argv. This second pass is
        # side-effect-free for the current actions and avoids inferring
        # explicitness from whether a value equals the parser default.
        class _AppendSeed(list[Any]):
            supplied = False

            def append(self, value: Any) -> None:
                self.supplied = True
                super().append(value)

        unset = object()
        explicit = argparse.Namespace(
            **{
                action.dest: (
                    _AppendSeed(copy.deepcopy(action.default) or [])
                    if isinstance(action, argparse._AppendAction)
                    else unset
                )
                for action in self._actions
                if action.dest != argparse.SUPPRESS
            }
        )
        super().parse_args(argv, explicit)
        parsed._explicit_cli_args = {
            dest
            for dest, value in vars(explicit).items()
            if (value.supplied if isinstance(value, _AppendSeed) else value is not unset)
        }
        return parsed


def build_parser() -> argparse.ArgumentParser:
    return _impl_build_parser()


build_parser.__dict__["__wrapped__"] = _impl_build_parser


def _finite_float(value: str) -> float:
    """argparse type that rejects NaN/Inf before they reach time.sleep()."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed
