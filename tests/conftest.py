"""Pytest config: make ``rlpe`` and ``tests`` sub-packages importable."""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

# Add the project's ``src`` directory to sys.path so ``import rlpe`` works
# whether tests are invoked as ``python3 -m pytest`` or via a build tool.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


# ---------------------------------------------------------------------------
# Sandbox the API service's work/upload roots BEFORE anything imports
# ``rlpe.api.app``.
# ---------------------------------------------------------------------------
# Audit 2026-10-22 — the test suite destroyed the operator's real data.
#
# ``rlpe.api.app`` reads ``RLPE_API_TEST_TMP`` **at import time** (see
# ``app.py``: ``_RLPE_API_TEST_TMP = Path(os.environ["RLPE_API_TEST_TMP"]) ...``)
# and uses it to redirect ``WORK_DIR`` / ``UPLOAD_DIR`` away from the
# project's real ``service_work/`` and ``uploads/``.
#
# ``tests/test_api_app.py`` set that variable from a *fixture* — i.e. AFTER
# ``rlpe.api.app`` had already been imported by an earlier test module, so
# the redirect never took effect and ``WORK_DIR`` kept pointing at the real
# ``service_work/``. ``tests/test_audit_2026_08_01_api_app.py:300`` then
# called ``client.delete("/results")``, and that endpoint **rewrites every
# job's ``output/manifests/matches.jsonl`` to empty** (so a restart does not
# resurrect the rows). One test run therefore wiped the operator's results:
# 26 of 36 jobs were left with zero rows, and the Web UI showed 9 jobs /
# 11 rows instead of 36 / 100+.
#
# Fix: set the variable here, at conftest import time, which pytest runs
# before it collects (and therefore before any test module — and thus
# ``rlpe.api.app`` — is imported). Every test process now gets its own
# throwaway sandbox, and the real data directory is unreachable from the
# suite.
#
# ``RLPE_API_TEST_TMP`` is only honoured when it is already set, so an
# operator who wants to point the suite at a specific directory can still
# export it before invoking pytest.
if not os.environ.get("RLPE_API_TEST_TMP"):
    _sandbox = Path(tempfile.gettempdir()) / "rlpe_pytest_sandbox"
    _sandbox.mkdir(parents=True, exist_ok=True)
    os.environ["RLPE_API_TEST_TMP"] = str(_sandbox)


# 2026-12-15 (repo layout pass 2): the production/ scripts import prod_root
# (scripts P2-7), which raises SystemExit when RLPE_PROD_ROOT is unset.
# Tests that load those modules by path monkeypatch SRC/OUT to tmp_path,
# but the import-time root still needs a value — and it must never point
# at the operator's real work/manifests. Sandbox it like RLPE_API_TEST_TMP.
if not os.environ.get("RLPE_PROD_ROOT"):
    _prod_sandbox = Path(tempfile.gettempdir()) / "rlpe_pytest_prod_sandbox"
    _prod_sandbox.mkdir(parents=True, exist_ok=True)
    os.environ["RLPE_PROD_ROOT"] = str(_prod_sandbox)


# Audit 2026-08-20 CI pytest 3.11 SIGSEGV guard.
# --------------------------------------------------------------
# PySide6 6.11.x + Python 3.11 has a known segfault inside Qt's
# C++ object lifetime management (e.g. ``app.allWidgets()`` walks
# over a parent QObject with a deleted C++ wrapper). When pytest
# 3.11 invokes a GUI runtime test that drives ``QEventLoop.exec()``
# against a freshly-constructed ``QThread`` worker, the SIGSEGV
# kills the whole pytest process (exit code 139), so the test
# report never finishes and the suite shows a misleading
# "0 tests collected" line followed by SIGSEGV.
#
# The existing module-level guards (``not _HAS_PYSIDE6``) skip
# the tests on machines without PySide6 installed at all, but on
# the project's CI runners (Ubuntu 24.04 + Python 3.11 + PySide6
# 6.11) PySide6 IS installed, so those tests run — and crash.
#
# Strategy: a session-scoped flag (``_PYSIDE6_SEGFAULT_ENV``) is
# computed at import time from the (PySide6 version, Python
# version) tuple. A per-test autouse fixture below uses the flag
# + the test's OWN module-level skip markers to selectively skip
# only the tests that actually drive the Qt event loop, while
# letting pure-source-guard tests (which only read .py source
# files and never instantiate QWidgets) keep running.
#
# The flag was originally scoped to the exact (PySide6 == 6.11,
# Python == 3.11) pair observed to SIGSEGV in CI run 32336497446,
# on the assumption that "Python 3.12+ pairs run the tests
# normally".  CI run 39564907727 disproved that: the Python 3.12
# job (PySide6 >= 6.11) segfaulted at the SAME place (GC phase,
# 128 extension modules, stack includes ``PySide6.QtTest``), so the
# original ``== (3, 11)`` guard let 3.12 crash the whole suite.
#
# The crash is a PySide6/Qt lifetime problem, not a Python-version
# problem, so the guard now covers every Python >= 3.11 that pairs
# with PySide6 >= 6.11.  ``RLPE_FORCE_QT_RUNTIME=1`` still opts back
# in for local debugging.
try:
    import PySide6 as _pyside6  # noqa: F401

    _PYSIDE6_VERSION = tuple(int(x) for x in _pyside6.__version__.split(".")[:2])
    _PYSIDE6_SEGFAULT_ENV = (
        _PYSIDE6_VERSION >= (6, 11)
        and sys.version_info[:2] >= (3, 11)
        and os.environ.get("RLPE_FORCE_QT_RUNTIME", "0") != "1"
    )
except ImportError:
    _PYSIDE6_SEGFAULT_ENV = False


# Tests whose own module-level pytest.mark.skipif only references
# ``not _HAS_PYSIDE6`` don't actually skip on CI (PySide6 IS
# installed). The fixture below adds the SIGSEGV-env check on top
# of the existing module-level skipif, so the runtime tests that
# actually instantiate QThread / drive QEventLoop are excluded
# under the (3.11, 6.11) combo without affecting other platforms.
_SKIP_REASON = (
    "PySide6 >= 6.11 + Python >= 3.11 SIGSEGV in QEventLoop "
    "(audit 2026-08-20 CI run 32336497446; same crash on 3.12 in "
    "CI run 39564907727); set RLPE_FORCE_QT_RUNTIME=1 to override."
)

# Test names that are KNOWN to be pure source-guard tests: they
# only read a .py file (e.g. ``src/rlpe/gui/styles.py``) and assert
# on string contents. These tests never instantiate QWidgets, so
# they are safe to run even on the SIGSEGV platform combo.
# Anything else inside a PySide6-importing module is treated as a
# Qt runtime test and skipped on the bad combo.
_SAFE_SOURCE_GUARD_TEST_NAME_RE = re.compile(
    r"(?:worker|workers|runtime|qthread|eventloop|flip_method|disk_scan|"
    r"json_export|export_worker_emits|context_menu|show_context|"
    r"source_guard|has_pyside6)",
    re.IGNORECASE,
)

# At conftest import time, walk tests/ and cache the paths of
# modules that ``import PySide6`` or call ``pytest.importorskip("PySide6")``.
# A test module that touches Qt at module level almost certainly
# also instantiates Qt widgets in its test bodies — and those are
# the tests that SIGSEGV on the (>=3.11, >=6.11) combo.
#
# NOTE: the read MUST be encoding-pinned.  ``Path.read_text()``
# without ``encoding`` uses the locale default, which on Windows is
# GBK — any test file containing a non-ASCII byte (a Chinese
# docstring, an emoji, a smart quote) then raises UnicodeDecodeError
# at conftest IMPORT time, which takes down the entire pytest run
# before a single test is collected.  ``errors="replace"`` keeps the
# guard robust even against a file that is not valid UTF-8; we only
# need to know whether the literal string "PySide6" appears.
_PYSIDE6_TEST_MODULES: frozenset[str] = frozenset(
    str(p.resolve())
    for p in Path(__file__).resolve().parent.glob("test_*.py")
    if re.search(
        r"^(?:from PySide6|import PySide6|.*pytest\.importorskip\([\"']PySide6)",
        p.read_text(encoding="utf-8", errors="replace"),
        re.MULTILINE,
    )
)


@pytest.fixture(autouse=True)
def _skip_qt_runtime_under_pyside6_311(request):
    """Autouse fixture: skip Qt runtime tests under the SIGSEGV
    PySide6 6.11 + Python 3.11 combo.

    Only triggers when ALL of the following hold:
      * PySide6 is importable (we got past _PYSIDE6_SEGFAULT_ENV).
      * Python is exactly 3.11 and PySide6 is >= 6.11.
      * The test function's *name* matches the Qt-runtime pattern
        AND the test file declares ``_HAS_PYSIDE6 = True`` (so we
        know the test would otherwise attempt to instantiate Qt
        objects rather than just source-guard).
    """
    if not _PYSIDE6_SEGFAULT_ENV:
        return  # not the SIGSEGV combo — let the test run.

    node_name = request.node.name

    # Anything inside a module that ``import PySide6`` at module
    # level is treated as a Qt runtime test. On the SIGSEVV combo,
    # most of those tests will crash. We carve out a small list of
    # KNOWN-safe test name patterns (those that only read .py files
    # and never instantiate QWidgets) — those stay alive.
    mod = getattr(request, "module", None)
    if mod is None:
        return
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        return
    if str(Path(mod_file).resolve()) not in _PYSIDE6_TEST_MODULES:
        return  # not a Qt-using module — leave it.

    # Safe source-guard tests stay alive on the SIGSEVV combo.
    if _SAFE_SOURCE_GUARD_TEST_NAME_RE.search(node_name):
        return

    pytest.skip(_SKIP_REASON)


# Add the ``tests/`` directory itself so ``import tests.fakes.fake_llm_backend``
# works in tests that need the FakeM3Backend stub. The ``tests`` package
# itself has an ``__init__.py`` so this is a regular import path.
_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))


# Audit 2026-08-19 Phase 4E: ``gemma_postprocess`` caches the LLM prompt
# registry in module-level globals (``_PROMPTS_CACHE`` /
# ``_PROMPTS_VERSION``). The Phase4c ``test_gemma_handles_tuple_and_
# legacy_dict_registries`` test stubs ``get_prompt_registry`` with a
# dict containing only ``match_panel`` and never restores the cache;
# subsequent tests then crash with ``NameError: GEMMA_SYSTEM_PROMPT_EN
# is not defined`` because the polluted cache is missing the
# ``match_panel_visual_only`` key that the EN pipeline asks for.
#
# The cleanest fix is to reset the cache before every test that touches
# ``gemma_postprocess`` — the autouse fixture below does exactly that.
# Performance cost is negligible (the cache is re-populated by the
# first call within each test). Tests that don't touch the cache
# pay no cost.
@pytest.fixture(autouse=True)
def _isolate_qsettings(tmp_path_factory, monkeypatch):
    """BUG-3 (audit 2026-09-04): redirect QSettings away from the user's
    real config file for every test.

    The GUI tests share the production QSettings scope (org "RLPE
    Contributors", app "RLPE - Radiolarian Plate Extractor" →
    ``~/.config/RLPE Contributors/…conf``). Any test that saves a tab,
    flushes settings, or instantiates QSettings wrote straight into the
    user's real config — empirically wiping ``io/last_pdf_dir`` /
    ``io/last_export_dir`` to empty strings and breaking the GUI's
    on-restart disk scan (Phase 49).

    We redirect the documented Qt path/environment hooks and normalize
    organization/application constructors to a per-test INI file. The latter
    is required on Windows, where ``QSettings(org, app)`` always selects the
    registry-backed NativeFormat and cannot be redirected with setPath().

    The redirect dir comes from ``tmp_path_factory`` (NOT the test's
    own ``tmp_path``): tests that enumerate their tmp_path contents
    (e.g. the atomic-write audit tests) must not see fixture dirs, and
    a factory-issued dir is still unique per test so tests stay
    isolated from each other. Autouse so no test can opt out.
    """
    try:
        from PySide6.QtCore import QCoreApplication, QSettings
    except ImportError:
        # No PySide6 → no QSettings anywhere in this run; nothing to
        # isolate.
        yield
        return

    qt_conf_dir = tmp_path_factory.mktemp("qsettings-redirect") / "qtconfig"
    xdg_dir = tmp_path_factory.mktemp("qsettings-redirect") / "xdgconfig"
    qt_conf_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    # Cover explicit scope/format constructors as well as the no-arg
    # default. Organization/application constructors are normalized below.
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(qt_conf_dir))
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(qt_conf_dir))
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)

    # QSettings(org, app) always selects NativeFormat, regardless of
    # setDefaultFormat(). On Windows NativeFormat is the real user registry
    # and setPath() cannot redirect it. Normalize organization/application
    # constructors to a per-test INI file so tests can never read or write
    # the operator's persisted language, paths, geometry, or API settings.
    import hashlib

    original_init = QSettings.__init__

    def _isolated_init(self, *args) -> None:
        parent = None
        if args and isinstance(args[0], QSettings.Format):
            # QSettings(format, scope, organization[, application][, parent])
            _, _, org = args[:3]
            app = args[3] if len(args) > 3 else ""
            parent = args[4] if len(args) > 4 else None
        elif args and isinstance(args[0], QSettings.Scope):
            # QSettings(scope[, organization[, application]][, parent])
            _, org = args[:2]
            app = args[2] if len(args) > 2 else ""
            parent = args[3] if len(args) > 3 else None
        elif args and isinstance(args[0], str):
            if len(args) > 1 and isinstance(args[1], QSettings.Format):
                # QSettings(fileName, format[, parent]): explicit INI paths
                # are already test-owned. NativeFormat still means registry.
                if args[1] != QSettings.Format.NativeFormat:
                    original_init(self, *args)
                    return
                org, app = "explicit-file", args[0]
                parent = args[2] if len(args) > 2 else None
            else:
                # QSettings(organization[, application][, parent])
                org = args[0]
                app = args[1] if len(args) > 1 else ""
                parent = args[2] if len(args) > 2 else None
        else:
            # QSettings([parent])
            parent = args[0] if args else None
            core_app = QCoreApplication.instance()
            org = core_app.organizationName() if core_app is not None else "pytest"
            app = core_app.applicationName() if core_app is not None else "rlpe-tests"

        digest = hashlib.sha1(f"{org}\0{app}".encode()).hexdigest()
        settings_file = qt_conf_dir / f"{digest}.ini"
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        if parent is None:
            original_init(self, str(settings_file), QSettings.Format.IniFormat)
        else:
            original_init(self, str(settings_file), QSettings.Format.IniFormat, parent)

    monkeypatch.setattr(QSettings, "__init__", _isolated_init)
    yield
    # No teardown restore: the NEXT test's fixture run re-points the
    # (process-global) path at its own tmp dir, and the real pytest
    # process never writes user settings outside a test.


def _valid_i18n_qt_object(obj) -> bool:
    """Return whether *obj* is safe to keep in an i18n global registry."""
    try:
        import shiboken6
        from PySide6.QtCore import QObject
    except ImportError:
        return True
    return not isinstance(obj, QObject) or shiboken6.isValid(obj)


def _valid_i18n_listener(fn) -> bool:
    """Check Qt objects captured by a listener's bound self or closure."""
    refs = [getattr(fn, "__self__", None)]
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            refs.append(cell.cell_contents)
        except ValueError:
            continue
    return all(_valid_i18n_qt_object(obj) for obj in refs)


def _prune_i18n_qt_state(i18n, i18n_widgets) -> None:
    """Drop listeners/menu actions whose C++ Qt objects were deleted."""
    i18n._LISTENERS[:] = [fn for fn in i18n._LISTENERS if _valid_i18n_listener(fn)]
    i18n_widgets._MENU_ACTIONS[:] = [
        item for item in i18n_widgets._MENU_ACTIONS if _valid_i18n_qt_object(item[0])
    ]


def _restore_i18n_baseline(i18n, i18n_widgets, registry, listeners, menu_actions) -> None:
    """Restore the valid baseline set and drop everything added by a test."""
    i18n._REGISTRY[:] = registry
    # Replace rather than merge: keeping non-baseline entries would strongly
    # retain MainWindow/RunTab/etc. instances across tests. Baseline entries
    # are filtered again because a module-scoped fixture may have deleted
    # their C++ objects after setup.
    i18n._LISTENERS[:] = [fn for fn in listeners if _valid_i18n_listener(fn)]
    i18n_widgets._MENU_ACTIONS[:] = [
        item for item in menu_actions if _valid_i18n_qt_object(item[0])
    ]


@pytest.fixture(autouse=True)
def _isolate_i18n_state():
    """Restore i18n registries after each test without stale Qt objects."""
    try:
        from rlpe.gui import i18n, i18n_widgets
    except ImportError:
        yield
        return

    # A prior module-scoped fixture may already have deleted its widgets.
    # Prune those before taking this test's baseline.
    _prune_i18n_qt_state(i18n, i18n_widgets)
    registry = list(i18n._REGISTRY)
    listeners = list(i18n._LISTENERS)
    menu_actions = list(i18n_widgets._MENU_ACTIONS)
    yield
    _restore_i18n_baseline(i18n, i18n_widgets, registry, listeners, menu_actions)


@pytest.fixture(autouse=True)
def _reset_gemma_prompt_cache():
    """Reset ``gemma_postprocess`` prompt cache state before each test.

    Runs for every test (autouse=True) so a buggy test that pollutes
    the cache can't cascade into a downstream test failure. The
    fixture is a no-op when the cache is already pristine.
    """
    yield
    try:
        import rlpe.gemma_postprocess as gemma

        # Reset module-level cache so the NEXT test sees a clean state.
        # We only touch the cache if it was actually populated to avoid
        # forcing the lazy load on every test.
        if getattr(gemma, "_PROMPTS_CACHE", None) is not None:
            # Detect a poisoned cache: if it's missing the canonical
            # 5+ stage keys we expect, treat it as a stub from a
            # previous test and reset.
            cache = gemma._PROMPTS_CACHE
            if not isinstance(cache, dict) or "match_panel" not in cache:
                gemma._PROMPTS_CACHE = None
                gemma._PROMPTS_VERSION = None
            else:
                expected = {
                    "match_panel",
                    "match_panel_visual_only",
                    "parse_caption",
                    "classify_plate",
                }
                if not expected.issubset(set(cache.keys())):
                    gemma._PROMPTS_CACHE = None
                    gemma._PROMPTS_VERSION = None
    except Exception:
        # Never let a fixture error mask a real test failure.
        pass


# --------------------------------------------------------------
# F19: isolate the persisted LLM presets file per-test.
# --------------------------------------------------------------
# ``~/.rlpe/llm_api.json`` is part of the F17/F18 resolution chain
# (per-run option > saved presets > env). Any developer machine that
# has saved a preset therefore has "a key", which silently flips every
# test that asserts a no-key posture (worker policy resolution,
# llm-status, backend-init guards). Redirect the presets store into the
# test's tmp dir by default; tests that need specific presets write
# them through ``rlpe.llm_settings`` and keep working (the patched
# binding below delegates to the real loader with the redirected path,
# and late-binding call sites see test-level patches too).
@pytest.fixture(autouse=True)
def _isolate_llm_presets(monkeypatch, tmp_path):
    import rlpe.llm_backends as _lb
    import rlpe.llm_settings as _ls

    target = tmp_path / "llm_api.json"
    monkeypatch.setattr(_ls, "settings_path", lambda home=None: target)
    # llm_backends binds ``load_llm_settings`` at import time; rebind it
    # to the REAL loader (captured before any test-level patch) resolved
    # against the redirected path, so an empty store is the default and
    # the binding stays argument-compatible with the real function.
    _real_load = _ls.load_llm_settings

    def _load_redirected():
        return _real_load(target)

    monkeypatch.setattr(_lb, "load_llm_settings", _load_redirected)
    yield
