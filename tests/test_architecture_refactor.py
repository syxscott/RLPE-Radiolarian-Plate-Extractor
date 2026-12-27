"""Architecture guards for the giant-file refactor.

These tests lock the public API surface while implementation moves behind
rlpe.api.app and rlpe.pipeline compatibility facades.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "src" / "rlpe" / "api"


def test_api_app_is_a_thin_facade() -> None:
    lines = (API / "app.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) < 600, f"api/app.py still has {len(lines)} lines"
    tree = ast.parse("\n".join(lines))
    long_functions = [
        (node.name, node.end_lineno - node.lineno + 1)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.end_lineno - node.lineno + 1 > 120
    ]
    assert long_functions == []


def test_api_routes_are_declared_in_router_modules() -> None:
    route_files = list((API / "routers").glob("*.py"))
    assert route_files
    for path in route_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "router" for t in node.targets)
            for node in tree.body
        ), f"{path.name} does not define an APIRouter"


def test_api_compatibility_exports_remain_available() -> None:
    import rlpe.api.app as app

    required = {
        "app",
        "RESULT_CACHE",
        "RESULT_LOCK",
        "WORK_DIR",
        "UPLOAD_DIR",
        "JOB_CONCURRENCY",
        "JobOptions",
        "JobStatus",
        "_run_job",
        "_persist_results_to_disk",
        "upload_pdf",
        "stream_job_progress",
        "get_results",
    }
    missing = sorted(name for name in required if not hasattr(app, name))
    assert missing == []


def test_api_reload_recreates_import_time_bindings() -> None:
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import os
        import tempfile
        from importlib import reload
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first"
            second = root / "second"
            os.environ["RLPE_API_TEST_TMP"] = str(first)
            os.environ["RLPE_MAX_UPLOAD_MB"] = "101"
            os.environ["RLPE_MAX_JOBS"] = "2"
            os.environ["RLPE_JOB_QUEUE_TIMEOUT"] = "7"
            os.environ["GROBID_URL"] = "http://first.example:8070"

            import rlpe.api.app as app
            import rlpe.api.state as state
            import rlpe.api.security as security
            import rlpe.api._compat as compat

            names = (
                "RESULT_CACHE",
                "RESULT_LOCK",
                "FALLBACK_PENDING",
                "JOB_CONCURRENCY",
                "_stream_request_ref",
            )
            old = {name: getattr(app, name) for name in names}
            app.RESULT_CACHE["sentinel"] = {}
            app.FALLBACK_PENDING["sentinel"] = {}

            os.environ["RLPE_API_TEST_TMP"] = str(second)
            os.environ["RLPE_MAX_UPLOAD_MB"] = "202"
            os.environ["RLPE_MAX_JOBS"] = "3"
            os.environ["RLPE_JOB_QUEUE_TIMEOUT"] = "9"
            os.environ["GROBID_URL"] = "http://second.example:8070"
            reload(app)

            assert app.WORK_DIR == second / "service_work"
            assert app.UPLOAD_DIR == second / "uploads"
            assert app.PDF_BLOB_DIR == second / "service_work" / "_pdf_blobs"
            assert app.MAX_UPLOAD_SIZE_MB == 202
            assert app._RLPE_MAX_JOBS == 3
            assert app._JOB_QUEUE_TIMEOUT == 9.0
            assert app.GROBID_URL == "http://second.example:8070"

            for name in names:
                assert getattr(app, name) is not old[name], name
            assert app.RESULT_CACHE == {}
            assert app.FALLBACK_PENDING == {}
            assert state.RESULT_CACHE is app.RESULT_CACHE
            assert state.RESULT_LOCK is app.RESULT_LOCK
            assert state.FALLBACK_PENDING is app.FALLBACK_PENDING
            assert state.JOB_CONCURRENCY is app.JOB_CONCURRENCY
            assert state._stream_request_ref is app._stream_request_ref
            assert compat.RESULT_CACHE is app.RESULT_CACHE
            assert compat.RESULT_LOCK is app.RESULT_LOCK
            assert compat.FALLBACK_PENDING is app.FALLBACK_PENDING
            assert compat.JOB_CONCURRENCY is app.JOB_CONCURRENCY
            assert compat.MAX_UPLOAD_SIZE_MB == 202
            assert security.MAX_UPLOAD_SIZE_MB == 202
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_api_submodule_reimport_keeps_runtime_owner() -> None:
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import os
        import sys
        import tempfile

        os.environ["RLPE_API_TEST_TMP"] = tempfile.mkdtemp()
        import rlpe.api.app as first_app
        import rlpe.api.state as first_state

        for name in list(sys.modules):
            if name == "rlpe.api.app" or name.startswith("rlpe.api."):
                sys.modules.pop(name, None)

        import rlpe.api.app as second_app
        import rlpe.api.state as second_state

        assert second_app._state is second_state
        assert second_app.app.state.rlpe_runtime is second_state.RUNTIME_STATE
        assert second_app.app.state.rlpe_runtime is not first_state.RUNTIME_STATE
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_committed_openapi_snapshot_matches_app() -> None:
    import json

    from fastapi.testclient import TestClient

    import rlpe.api.app as app_module

    snapshot = json.loads(
        (ROOT / "docs" / "api" / "openapi-1.1.0.json").read_text(encoding="utf-8")
    )
    response = TestClient(app_module.app).get("/openapi.json")
    assert response.status_code == 200
    generated = response.json()
    assert snapshot["paths"] == generated["paths"]
    assert snapshot["components"] == generated["components"]


def test_annotation_csp_meta_omits_frame_ancestors() -> None:
    import re

    from fastapi.testclient import TestClient

    import rlpe.api.app as app_module

    response = TestClient(app_module.app).get("/web/annotation.html")
    assert response.status_code == 200
    assert "frame-ancestors" in response.headers["content-security-policy"]
    meta = re.search(r'<meta[^>]+http-equiv=["\']Content-Security-Policy["\'][^>]*>', response.text)
    assert meta, "annotation.html must keep its CSP meta tag"
    assert "frame-ancestors" not in meta.group(0), (
        "frame-ancestors is ignored in meta CSP and must remain header-only"
    )


def test_annotation_download_responses_declare_binary_media_types() -> None:
    import rlpe.api.app as app_module

    paths = app_module.app.openapi()["paths"]
    binary = {"type": "string", "format": "binary"}
    expected = {
        "/annotations/documents/{document_id}/file": (
            "get",
            {"application/pdf": {"schema": binary}},
        ),
        "/annotations/export": (
            "get",
            {
                "application/x-ndjson": {"schema": binary},
                "application/zip": {"schema": binary},
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
                    "schema": binary
                },
            },
        ),
        "/annotations/export/rlpe": (
            "post",
            {"application/x-ndjson": {"schema": binary}},
        ),
    }
    for path, (method, content) in expected.items():
        response = paths[path][method]["responses"]["200"]
        assert response["content"] == content, path


def test_annotation_export_format_parameter_declares_supported_values() -> None:
    import rlpe.api.app as app_module

    operation = app_module.app.openapi()["paths"]["/annotations/export"]["get"]
    parameters = {parameter["name"]: parameter for parameter in operation["parameters"]}
    assert parameters["format"]["schema"]["enum"] == ["jsonl", "csv", "xlsx", "images", "full"]


def test_annotation_routes_keep_api_key_header_contract() -> None:
    import rlpe.api.app as app_module

    expected = {
        "/annotations/documents": {"post"},
        "/annotations/documents/{document_id}": {"get"},
        "/annotations/documents/{document_id}/file": {"get"},
        "/annotations/documents/{document_id}/pages/{page_no}": {"get"},
        "/annotations/documents/{document_id}/tables": {"get"},
        "/annotations/documents/{document_id}/validation": {"get"},
        "/annotations/documents/{document_id}/citation": {"get"},
        "/annotations/events": {"post"},
        "/annotations/import": {"post"},
        "/annotations/export": {"get"},
        "/annotations/export/rlpe": {"post"},
    }
    paths = app_module.app.openapi()["paths"]
    assert set(expected) <= set(paths), sorted(set(expected) - set(paths))
    for path, methods in expected.items():
        for method in methods:
            parameters = paths[path][method].get("parameters", [])
            assert any(
                parameter["in"] == "header" and parameter["name"] == "X-API-Key"
                for parameter in parameters
            ), f"{method.upper()} {path} is missing the X-API-Key header contract"


def test_api_route_paths_snapshot() -> None:
    import rlpe.api.app as app

    paths = {getattr(route, "path", None) for route in app.app.routes}
    expected = {
        "/",
        "/health",
        "/jobs/upload",
        "/jobs/{job_id}/status",
        "/jobs/{job_id}/stream",
        "/ws/jobs/{job_id}",
        "/jobs",
        "/jobs/{job_id}/files/{file_path:path}",
        "/jobs/{job_id}/result",
        "/jobs/{job_id}/export.xlsx",
        "/jobs/{job_id}/cancel",
        "/jobs/{job_id}",
        "/jobs/batch-delete",
        "/jobs/{job_id}/llm-fallback",
        "/jobs/{job_id}/MiniMax-fallback",
        "/review/correction",
        "/results",
        "/results/batch",
        "/system/info",
        "/system/llm-status",
        "/system/llm-config",
        "/system/llm-providers",
        "/system/llm-providers/{provider_id}/activate",
        "/system/test-llm",
    }
    assert expected <= paths, sorted(expected - paths)


def test_pipeline_is_a_thin_compatibility_facade() -> None:
    lines = (ROOT / "src" / "rlpe" / "pipeline.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) < 800, f"pipeline.py still has {len(lines)} lines"
    tree = ast.parse("\n".join(lines))
    long_functions = [
        (node.name, node.end_lineno - node.lineno + 1)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.end_lineno - node.lineno + 1 > 120
    ]
    assert long_functions == []


def test_pipeline_runtime_containers_remain_public() -> None:
    from rlpe.pipeline import PaperContext, PipelineServices, RadiolarianPipeline

    assert PaperContext.__module__ == "rlpe._pipeline.context"
    assert PipelineServices.__module__ == "rlpe._pipeline.services"

    pipeline = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipeline.config = object()
    grobid = object()
    ocr = object()
    pipeline.grobid = grobid
    pipeline.ocr = ocr
    assert pipeline.services.config is pipeline.config
    assert pipeline.services.grobid_client is grobid
    assert pipeline.services.ocr_backend is ocr
    assert pipeline.grobid is grobid
    assert pipeline.ocr is ocr


def test_paper_context_is_thread_local() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from rlpe.pipeline import RadiolarianPipeline

    pipeline = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipeline.config = type("Config", (), {"work_dir": Path(".")})()
    barrier = threading.Barrier(2)
    seen: list[str] = []

    def worker(paper_id: str) -> None:
        context = pipeline._new_paper_context(paper_id, Path(f"{paper_id}.pdf"))
        with pipeline._paper_context_scope(context):
            barrier.wait(timeout=5)
            seen.append(pipeline.current_paper_context.paper_id)
        assert pipeline.current_paper_context is None

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(worker, ("paper-a", "paper-b")))

    assert sorted(seen) == ["paper-a", "paper-b"]


def test_semantic_engine_is_a_thin_compatibility_facade() -> None:
    path = ROOT / "src" / "rlpe" / "semantic_engine.py"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 400, f"semantic_engine.py still has {len(lines)} lines"
    tree = ast.parse("\n".join(lines))
    long_functions = [
        (node.name, node.end_lineno - node.lineno + 1)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.end_lineno - node.lineno + 1 > 120
    ]
    assert long_functions == []


def test_semantic_engine_public_types_keep_facade_identity() -> None:
    from rlpe.semantic_engine import (
        CaptionPair,
        Critique,
        PanelBox,
        PanelMatch,
        PlateClassification,
        SemanticEngine,
    )

    for public_type in (
        CaptionPair,
        Critique,
        PanelBox,
        PanelMatch,
        PlateClassification,
        SemanticEngine,
    ):
        assert public_type.__module__ == "rlpe.semantic_engine"


def test_pipeline_implementation_modules_stay_focused() -> None:
    pipeline_dir = ROOT / "src" / "rlpe" / "_pipeline"
    oversized = []
    for path in pipeline_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if len(text.splitlines()) > 1200 or len(text.encode("utf-8")) > 64 * 1024:
            oversized.append((path.name, len(text.splitlines()), len(text.encode("utf-8"))))
    assert oversized == []


def test_all_refactored_facades_remain_thin() -> None:
    facades = {
        "src/rlpe/association.py": 500,
        "src/rlpe/cli.py": 500,
        "src/rlpe/converters.py": 500,
        "src/rlpe/geology_extraction.py": 500,
        "src/rlpe/llm_backends.py": 500,
        "src/rlpe/ocr.py": 500,
        "src/rlpe/opendataloader_extractor.py": 600,
        "src/rlpe/paleo_reconstruction.py": 500,
        "src/rlpe/range_chart_extractor.py": 500,
        "src/rlpe/segmentation.py": 500,
        "src/rlpe/stratigraphy.py": 500,
        "src/rlpe/taxon.py": 500,
        "src/rlpe/evaluation/metrics.py": 500,
        "src/rlpe/gui/results_tab.py": 500,
        "src/rlpe/gui/jobs_tab.py": 500,
        "src/rlpe/gui/main_window.py": 500,
        "src/rlpe/gui/settings_tab.py": 500,
        "src/rlpe/gui/run_tab.py": 500,
        "src/rlpe/gui/styles.py": 200,
        "production/export/export_stage_format.py": 600,
    }
    oversized = []
    for relative, limit in facades.items():
        lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
        if len(lines) > limit:
            oversized.append((relative, len(lines), limit))
    assert oversized == []


def test_all_refactored_implementation_modules_stay_focused() -> None:
    roots = [
        ROOT / "src" / "rlpe" / "_association",
        ROOT / "src" / "rlpe" / "_cli",
        ROOT / "src" / "rlpe" / "_converters",
        ROOT / "src" / "rlpe" / "_geology",
        ROOT / "src" / "rlpe" / "_llm_backends",
        ROOT / "src" / "rlpe" / "_ocr",
        ROOT / "src" / "rlpe" / "_opendataloader",
        ROOT / "src" / "rlpe" / "_paleo_reconstruction",
        ROOT / "src" / "rlpe" / "_range_chart",
        ROOT / "src" / "rlpe" / "_segmentation",
        ROOT / "src" / "rlpe" / "_stratigraphy",
        ROOT / "src" / "rlpe" / "_taxon",
        ROOT / "src" / "rlpe" / "evaluation" / "_metrics",
        ROOT / "src" / "rlpe" / "gui" / "_jobs",
        ROOT / "src" / "rlpe" / "gui" / "_main_window",
        ROOT / "src" / "rlpe" / "gui" / "_results",
        ROOT / "src" / "rlpe" / "gui" / "_run",
        ROOT / "src" / "rlpe" / "gui" / "_settings",
        ROOT / "production" / "export" / "_stage_format",
    ]
    oversized = []
    for root in roots:
        assert root.is_dir(), f"missing implementation package: {root}"
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            line_count = len(text.splitlines())
            byte_count = len(text.encode("utf-8"))
            # The ICS table is declarative data, not a behavioural module.
            line_limit = 1300 if path.name == "ics_data.py" else 1200
            if line_count > line_limit or byte_count > 64 * 1024:
                oversized.append((str(path.relative_to(ROOT)), line_count, byte_count))
    assert oversized == []


def test_api_modules_stay_focused() -> None:
    """Guard the API package so the 2026-12-21 split cannot silently regress.

    ``api/jobs_service.py`` used to be 51 KB because it carried the whole
    job runner. ``_run_job`` now lives in ``api/job_execution.py``; this
    guard keeps every API module inside the same 1200-line / 64 KiB bar
    that the other refactored packages are held to.
    """
    api_dir = ROOT / "src" / "rlpe" / "api"
    oversized = []
    for module_path in sorted(api_dir.rglob("*.py")):
        text = module_path.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        byte_count = len(text.encode("utf-8"))
        if line_count > 1200 or byte_count > 64 * 1024:
            oversized.append((str(module_path.relative_to(ROOT)), line_count, byte_count))
    assert oversized == []


def test_refactored_public_facades_import() -> None:
    import importlib

    modules = [
        "rlpe.association",
        "rlpe.cli",
        "rlpe.converters",
        "rlpe.geology_extraction",
        "rlpe.llm_backends",
        "rlpe.ocr",
        "rlpe.opendataloader_extractor",
        "rlpe.paleo_reconstruction",
        "rlpe.range_chart_extractor",
        "rlpe.segmentation",
        "rlpe.stratigraphy",
        "rlpe.taxon",
        "rlpe.evaluation.metrics",
        "rlpe.gui.results_tab",
        "rlpe.gui.jobs_tab",
        "rlpe.gui.main_window",
        "rlpe.gui.settings_tab",
        "rlpe.gui.run_tab",
    ]
    for module in modules:
        importlib.import_module(module)


def test_api_runtime_state_has_one_explicit_owner() -> None:
    import rlpe.api.app as app
    import rlpe.api.state as state

    runtime = app.app.state.rlpe_runtime
    assert runtime is state.RUNTIME_STATE
    assert runtime.result_cache is state.RESULT_CACHE is app.RESULT_CACHE
    assert runtime.result_lock is state.RESULT_LOCK is app.RESULT_LOCK
    assert runtime.fallback_pending is state.FALLBACK_PENDING is app.FALLBACK_PENDING


def test_api_worker_count_env_is_tolerant(monkeypatch) -> None:
    from rlpe.api.jobs_service import _configured_worker_count

    monkeypatch.setenv("WEB_CONCURRENCY", "auto")
    assert _configured_worker_count() == 1
    monkeypatch.setenv("WEB_CONCURRENCY", "3")
    assert _configured_worker_count() == 3


# ---------------------------------------------------------------------------
# Facade / implementation import-cycle guard
# ---------------------------------------------------------------------------

FACADE_PACKAGES: dict[str, str] = {
    "rlpe.pipeline": "rlpe/_pipeline",
    "rlpe.semantic_engine": "rlpe/_semantic_engine",
    "rlpe.llm_backends": "rlpe/_llm_backends",
    "rlpe.opendataloader_extractor": "rlpe/_opendataloader",
    "rlpe.converters": "rlpe/_converters",
    "rlpe.geology_extraction": "rlpe/_geology",
    "rlpe.taxon": "rlpe/_taxon",
    "rlpe.stratigraphy": "rlpe/_stratigraphy",
    "rlpe.association": "rlpe/_association",
    "rlpe.range_chart_extractor": "rlpe/_range_chart",
    "rlpe.cli": "rlpe/_cli",
    "rlpe.segmentation": "rlpe/_segmentation",
    "rlpe.ocr": "rlpe/_ocr",
    "rlpe.paleo_reconstruction": "rlpe/_paleo_reconstruction",
    "rlpe.evaluation.metrics": "rlpe/evaluation/_metrics",
    "rlpe.gui.results_tab": "rlpe/gui/_results",
    "rlpe.gui.jobs_tab": "rlpe/gui/_jobs",
    "rlpe.gui.main_window": "rlpe/gui/_main_window",
    "rlpe.gui.settings_tab": "rlpe/gui/_settings",
    "rlpe.gui.run_tab": "rlpe/gui/_run",
    "rlpe.gui.styles": "rlpe/gui/_styles",
    "rlpe.api.app": "rlpe/api",
}


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT / "src").with_suffix("")
    name = ".".join(rel.parts)
    return name[:-9] if name.endswith(".__init__") else name


def _resolve_relative(importer: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    package = (
        importer
        if (ROOT / "src" / Path(*importer.split("."))).is_dir()
        else importer.rsplit(".", 1)[0]
    )
    try:
        return importlib.util.resolve_name("." * node.level + (node.module or ""), package)
    except Exception:
        return ""


def _is_type_checking_block(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def test_implementation_modules_do_not_cycle_with_their_own_facade() -> None:
    """An implementation module must not import its own facade at import time.

    ``from ..semantic_engine import CaptionPair`` at module level, or an
    eager ``_compat = import_module("rlpe.pipeline")``, makes the
    implementation package unimportable on its own: importing it first pulls
    the facade in, the facade pulls the implementation back, and the partially
    initialised module no longer exposes the requested name.

    Facade symbols must be reached through the lazy ``_compat`` bridge, and
    annotation-only references may use a ``TYPE_CHECKING`` import.
    """
    violations: list[str] = []
    for facade, package_rel in FACADE_PACKAGES.items():
        package_root = ROOT / "src" / Path(*package_rel.split("/"))
        assert package_root.is_dir(), f"missing implementation package: {package_rel}"
        facade_file = ROOT / "src" / Path(*facade.split(".")).with_suffix(".py")
        for path in sorted(package_root.rglob("*.py")):
            if path.name == "__init__.py" or path.resolve() == facade_file.resolve():
                continue
            importer = _module_name(path)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.If) and _is_type_checking_block(node):
                    continue
                if isinstance(node, ast.ImportFrom):
                    if _resolve_relative(importer, node) == facade:
                        violations.append(f"{path.name}: imports its own facade {facade}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == facade:
                            violations.append(f"{path.name}: imports its own facade {facade}")
                elif isinstance(node, ast.Assign):
                    for call in ast.walk(node.value):
                        if (
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id == "import_module"
                            and call.args
                            and isinstance(call.args[0], ast.Constant)
                            and call.args[0].value == facade
                        ):
                            violations.append(
                                f"{path.name}: eagerly imports {facade} at module level"
                            )
    assert violations == [], "import-time cycles with the facade:\n" + "\n".join(violations)


def test_implementation_modules_do_not_treat_compat_as_a_module() -> None:
    """``_compat`` is a bridge, not the facade module itself.

    The bridge forwards attribute access to the facade, so ``_compat.foo``
    keeps working — but module dunders (``__file__``, ``__name__``,
    ``__dict__``) belong to the bridge and would silently mean something
    else: the bridge sits one directory deeper than the facade, and its
    ``__name__`` is the bridge module rather than the facade. Code that
    needs the facade module must fetch it explicitly.
    """
    offenders: list[str] = []
    for facade, package_rel in FACADE_PACKAGES.items():
        package_root = ROOT / "src" / Path(*package_rel.split("/"))
        for path in sorted(package_root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for dunder in ("__file__", "__name__", "__dict__", "__spec__", "__loader__"):
                if f"_compat.{dunder}" in text:
                    offenders.append(f"{path.name}: _compat.{dunder}")
    assert offenders == [], (
        "the _compat bridge is not the facade module; fetch the facade explicitly:\n"
        + "\n".join(offenders)
    )


def test_remaining_giant_modules_stay_below_800_lines() -> None:
    """Keep the 2026-12-24 giant-module cleanup from silently regressing."""

    modules = [
        "src/rlpe/verify.py",
        "production/export/verify_stage_format.py",
        "src/rlpe/cross_figure_linker.py",
        "src/rlpe/_opendataloader/captions.py",
        "src/rlpe/_ocr/backend.py",
        "src/rlpe/schema_models.py",
        "src/rlpe/_semantic_engine/engine_enrichment.py",
        "src/rlpe/_opendataloader/figures.py",
        "src/rlpe/gui/image_preview.py",
        "src/rlpe/api/routers/jobs.py",
        "src/rlpe/gbdb.py",
        "src/rlpe/_pipeline/semantic_region.py",
        "src/rlpe/_taxon/vocabulary.py",
        "src/rlpe/_cli/parser.py",
        "src/rlpe/_pipeline/geology.py",
        "src/rlpe/_pipeline/batch.py",
        "src/rlpe/_stratigraphy/ics_data.py",
        "src/rlpe/_verify_checks.py",
        "src/rlpe/_cross_figure_strategies.py",
        "src/rlpe/_opendataloader/_captions_plate.py",
        "src/rlpe/_ocr/_backend_helpers.py",
        "src/rlpe/_schema_models.py",
        "src/rlpe/_semantic_engine/_engine_enrichment_visual.py",
        "src/rlpe/_opendataloader/_figures_plate.py",
        "src/rlpe/gui/_image_preview_decode.py",
        "src/rlpe/api/_jobs_purge.py",
        "src/rlpe/_gbdb_index.py",
        "src/rlpe/_pipeline/_semantic_region_classical.py",
        "src/rlpe/_taxon/_vocabulary_data_a.py",
        "src/rlpe/_taxon/_vocabulary_data_b.py",
        "src/rlpe/_cli/_parser_build.py",
        "src/rlpe/_cli/_parser_gbdb.py",
        "src/rlpe/_pipeline/_geology_multi_plate.py",
        "src/rlpe/_pipeline/_batch_resume.py",
        "src/rlpe/_stratigraphy/_ics_rows_a.py",
        "src/rlpe/_stratigraphy/_ics_rows_b.py",
        "production/export/_rlpe_verify_stage_format_data.py",
    ]
    oversized = []
    for relative in modules:
        path = ROOT / relative
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > 800:
            oversized.append((relative, line_count))
    assert oversized == [], f"modules still above 800 lines: {oversized}"


def test_tests_do_not_import_the_duplicate_src_package() -> None:
    """Importing ``src.rlpe`` loads a second copy and breaks coverage."""

    offenders = []
    for path in (ROOT / "tests").rglob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src.rlpe"):
                offenders.append(str(path.relative_to(ROOT)))
                break
            if isinstance(node, ast.Import) and any(
                alias.name.startswith("src.rlpe") for alias in node.names
            ):
                offenders.append(str(path.relative_to(ROOT)))
                break
    assert offenders == [], f"duplicate src.rlpe imports: {offenders}"
