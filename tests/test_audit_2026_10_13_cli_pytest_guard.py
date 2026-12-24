"""Regression tests for audit 2026-10-13 (test-infra): the module-level
win32 stdout/stderr rewrap in ``rlpe.cli`` must be a no-op inside a
pytest process.

Root cause (2026-10-13): importing ``rlpe.cli`` replaced ``sys.stdout``
with a fresh ``io.TextIOWrapper`` around the *current* buffer. Under
pytest that buffer belongs to the capture manager; once a mid-suite
import stole it, capture teardown died with
``ValueError: I/O operation on closed file`` and cascaded into 1977
downstream fixture errors (first observed when
``test_audit_2026_08_19_phase5c_cli_exit`` triggered the first import
of the module). The guard ``"pytest" not in sys.modules`` keeps import
side-effect free; real CLI runs (``python -m rlpe``) still get the
UTF-8 wrap.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests._source_helpers import cli_source

# Capture the stream objects as they are at THIS module's import time
# (i.e. after pytest's capture manager installed them, before anything
# in rlpe.cli could touch them). The identity tests below assert the
# import does not swap these objects.
_STDOUT_AT_MODULE_IMPORT = sys.stdout
_STDERR_AT_MODULE_IMPORT = sys.stderr


def test_import_cli_does_not_rewrap_stdout_under_pytest():
    """Importing rlpe.cli in this (pytest) process must leave
    ``sys.stdout`` untouched — same object before and after import.

    NOTE: do NOT assert ``not isinstance(sys.stdout, TextIOWrapper)``:
    pytest's own capture manager legitimately wraps the streams in a
    TextIOWrapper. The invariant that matters is *identity* — the
    import must not swap in a new wrapper (that swap is what stole
    capture's buffer and caused the 1977-error cascade)."""
    import rlpe.cli  # noqa: F401 — import under test

    # If the module was already imported earlier in this session the
    # import is a no-op and the invariant holds trivially; the
    # subprocess test below covers the first-import case hermetically.
    assert sys.stdout is _STDOUT_AT_MODULE_IMPORT, (
        "rlpe.cli must not replace sys.stdout when imported inside pytest "
        "(capture-teardown ValueError cascade)"
    )


def test_import_cli_preserves_stderr_under_pytest():
    """Same identity invariant for stderr."""
    import rlpe.cli  # noqa: F401

    assert sys.stderr is _STDERR_AT_MODULE_IMPORT, (
        "rlpe.cli must not replace sys.stderr when imported inside pytest"
    )


def test_subprocess_import_with_fake_pytest_does_not_rewrap():
    """Out-of-pytest process with a *simulated* pytest module: the
    guard must still suppress the rewrap (proves the guard keys off
    ``sys.modules``, not off some pytest-only ambient state)."""
    code = (
        "import sys, types, io\n"
        "sys.modules['pytest'] = types.ModuleType('pytest')\n"
        "before_out, before_err = sys.stdout, sys.stderr\n"
        "import rlpe.cli\n"
        "assert sys.stdout is before_out, 'stdout was rewrapped despite pytest guard'\n"
        "assert sys.stderr is before_err, 'stderr was rewrapped despite pytest guard'\n"
        "print('GUARD_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
        },
        timeout=60,
    )
    assert result.returncode == 0, f"guard subprocess failed: {result.stderr}"
    assert "GUARD_OK" in result.stdout


def test_source_guard_pytest_guard_present():
    """Source guard: the win32 branch must be conditioned on pytest
    absence so a refactor cannot silently reintroduce the import
    side effect."""
    text = cli_source()
    assert (
        '"pytest" not in sys.modules' in text
        or '"pytest" not in _sys.modules' in text
    ), (
        "cli.py must skip the win32 stream rewrap when 'pytest' is in "
        "sys.modules (audit 2026-10-13 test-infra fix)"
    )
