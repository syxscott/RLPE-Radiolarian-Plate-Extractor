"""Architecture guards for the giant-file refactor.

These tests lock the public API surface while implementation moves behind
rlpe.api.app and rlpe.pipeline compatibility facades.
"""

from __future__ import annotations

import ast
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
