import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Stdlib modules that a compatibility facade must not re-export.
#
# A facade's public namespace belongs to the project's own API surface.
# Leaking ``rlpe.pipeline.re`` or ``rlpe.taxon.json`` means the facade is
# still carrying the moved implementation's imports, so callers can reach
# stdlib through a module that is supposed to expose only project symbols.
# Derived from ``sys.stdlib_module_names`` rather than hand-written, so a
# facade cannot leak a module this list simply forgot: when the list had
# twelve entries, ``rlpe.pipeline.threading`` and ``rlpe.converters.hashlib``
# were both still reachable and the guard stayed silent.
STDLIB_MODULES = frozenset(sys.stdlib_module_names) - {"__future__"}

# Names that are not stdlib but still do not belong in a facade's namespace.
NON_STDLIB_LEAKS = {"np", "numpy", "cv2", "ThreadPoolExecutor", "as_completed"}

FORBIDDEN_REEXPORTS = STDLIB_MODULES | NON_STDLIB_LEAKS

# Typing aliases and dataclass helpers are a different story: a facade may
# legitimately need them for its own annotations (``dict[str, Any]``).
# Deleting such an import would break the mypy gate with an undefined name,
# so they are only reported when the facade does not read them at all.
TYPING_NAMES = {
    "Any",
    "Path",
    "Iterator",
    "Callable",
    "dataclass",
    "asdict",
    "field",
}

# Stdlib names that are part of a documented monkeypatch contract and
# therefore have to stay reachable through the facade.
#
# The list is derived from the tests that patch through a facade:
#
#   rlpe.pipeline.cv2            tests/test_llm_first.py,
#                                  tests/test_live_20261220_open_nomenclature.py
#   rlpe.pipeline.nullcontext    tests/test_module_boundary_behavior.py
#   rlpe.llm_backends.time       four LLM cache / sleep tests
#   rlpe.gui.run_tab.Path        tests/test_gui_run_tab_f2_phasef2.py
#
# ``requests`` and ``subprocess`` are patched the same way
# (``rlpe.llm_backends.requests``, ``rlpe.range_chart_extractor.requests``,
# ``rlpe.ocr.subprocess``) but they are third-party modules, not stdlib,
# so this guard does not police them.
ALLOWED_STDLIB_NAMES: dict[str, set[str]] = {
    "src/rlpe/pipeline.py": {"cv2", "nullcontext"},
    "src/rlpe/llm_backends.py": {"time"},
    "src/rlpe/gui/run_tab.py": {"Path"},
    # The four below are patched through the facade by the audit tests that
    # pin the range-chart, stratigraphy and OCR contracts. They are seams,
    # not leftovers, so they stay reachable and are listed here.
    "src/rlpe/range_chart_extractor.py": {"re", "time"},
    "src/rlpe/stratigraphy.py": {"os", "tempfile"},
    "src/rlpe/ocr.py": {"subprocess"},
    # The implementation package resolves these through ``_compat.<name>``,
    # which reads them off the facade at call time. Removing the facade import
    # turns a working bridge into an AttributeError, so they are seams too.
    "src/rlpe/semantic_engine.py": {"datetime", "threading", "unicodedata"},
    "src/rlpe/converters.py": {"hashlib", "tempfile"},
    "src/rlpe/taxon.py": {"threading"},
    "src/rlpe/geology_extraction.py": {"asdict", "dataclass"},
}

# Every compatibility facade, mapped to the implementation package that
# holds the real code. The mapping is explicit because the package name
# does not always follow the facade name (``gui/run_tab.py`` fronts
# ``gui/_run/``), and a guessed rule would silently skip half of them.
FACADES: dict[str, str] = {
    "src/rlpe/pipeline.py": "src/rlpe/_pipeline",
    "src/rlpe/semantic_engine.py": "src/rlpe/_semantic_engine",
    "src/rlpe/llm_backends.py": "src/rlpe/_llm_backends",
    "src/rlpe/opendataloader_extractor.py": "src/rlpe/_opendataloader",
    "src/rlpe/converters.py": "src/rlpe/_converters",
    "src/rlpe/geology_extraction.py": "src/rlpe/_geology",
    "src/rlpe/taxon.py": "src/rlpe/_taxon",
    "src/rlpe/stratigraphy.py": "src/rlpe/_stratigraphy",
    "src/rlpe/association.py": "src/rlpe/_association",
    "src/rlpe/range_chart_extractor.py": "src/rlpe/_range_chart",
    "src/rlpe/cli.py": "src/rlpe/_cli",
    "src/rlpe/segmentation.py": "src/rlpe/_segmentation",
    "src/rlpe/ocr.py": "src/rlpe/_ocr",
    "src/rlpe/paleo_reconstruction.py": "src/rlpe/_paleo_reconstruction",
    "src/rlpe/evaluation/metrics.py": "src/rlpe/evaluation/_metrics",
    "src/rlpe/gui/results_tab.py": "src/rlpe/gui/_results",
    "src/rlpe/gui/jobs_tab.py": "src/rlpe/gui/_jobs",
    "src/rlpe/gui/main_window.py": "src/rlpe/gui/_main_window",
    "src/rlpe/gui/settings_tab.py": "src/rlpe/gui/_settings",
    "src/rlpe/gui/run_tab.py": "src/rlpe/gui/_run",
    "src/rlpe/gui/styles.py": "src/rlpe/gui/_styles",
    "production/export/export_stage_format.py": "production/export/_stage_format",
}


def _public(name: str) -> str:
    """Map a facade's private alias back to the public name it stands for.

    A facade that keeps its own logging usage as ``import logging as _logging``
    hides the stdlib module from the facade's public namespace, which is the
    intent - but the guard has to look through the alias, otherwise an unused
    alias would slip past it.
    """
    if len(name) > 1 and name.startswith("_") and not name.startswith("__"):
        return name[1:]
    return name


def _imported_names(tree: ast.Module) -> set[str]:
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(_public((alias.asname or alias.name).split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    imported.add(_public(alias.asname or alias.name))
    return imported


def _loaded_names(tree: ast.Module) -> set[str]:
    """Every name the module actually reads (runtime use or annotation use)."""
    return {
        _public(node.id)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def test_facade_and_implementation_packages_line_up() -> None:
    """Every facade in the table must have its implementation package."""
    missing = [
        f"{facade} -> {package}"
        for facade, package in FACADES.items()
        if not (ROOT / package).is_dir()
    ]
    assert missing == [], missing


def test_facades_do_not_reexport_stdlib_they_do_not_use() -> None:
    """A compatibility facade must not carry stdlib imports it never reads.

    The implementation behind a facade imports its own stdlib; the facade
    only re-exports the project's symbols. An import the facade never reads
    means the two halves still share an import list, which is how
    ``rlpe.pipeline.re`` and friends leaked into the public namespace.

    A stdlib module the facade does use itself is fine - ``logging`` for its
    own logger, for example - so the check is "imported but never read", not
    "imported at all".

    The names in ``ALLOWED_STDLIB_NAMES`` are exempt: they are documented
    monkeypatch targets and are part of the public contract.
    """
    violations: list[str] = []
    for relative in sorted(FACADES):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        allowed = ALLOWED_STDLIB_NAMES.get(relative, set())
        leaked = sorted((_imported_names(tree) & FORBIDDEN_REEXPORTS) - _loaded_names(tree) - allowed)
        if leaked:
            violations.append(f"{relative}: {', '.join(leaked)}")
    assert violations == [], (
        "facades must not re-export stdlib modules they never use:" + "\n" + "\n".join(violations)
    )


def test_facades_do_not_carry_unused_typing_imports() -> None:
    """A facade must not import a typing helper it never reads.

    ``Any`` / ``Path`` / ``field`` and friends are allowed - a facade may
    annotate its own re-exported types - but an import that nothing reads
    is leftover from the moved implementation and should not linger.
    """
    violations: list[str] = []
    for relative in sorted(FACADES):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        allowed = ALLOWED_STDLIB_NAMES.get(relative, set())
        unused = sorted((_imported_names(tree) & TYPING_NAMES) - _loaded_names(tree) - allowed)
        if unused:
            violations.append(f"{relative}: {', '.join(unused)}")
    assert violations == [], (
        "facades must not carry unused typing imports:" + "\n" + "\n".join(violations)
    )
