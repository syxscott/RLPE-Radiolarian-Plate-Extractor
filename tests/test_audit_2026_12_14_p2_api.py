"""Regression tests for the 2026-12-14 audit, P2 group ``api``.

Covers: the job-scoped file endpoint refusing unknown ids (P2-4), the
startup sweep of orphan uploads (P2-5), path redaction in client-visible
errors and ``saved_to`` (P2-6), the completion flags no longer being written
under the global result lock (P2-7), cancellation propagating out of the LLM
fallback popup (P2-8), the declarative option routes (P2-9) and the shared
correction-match predicate (P2-10).
"""

from __future__ import annotations

import ast
import os
import sys
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe.review_match import (  # noqa: E402
    correction_basename,
    job_id_from_files_url,
    row_matches_correction,
)


@pytest.fixture
def app_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Freshly imported ``rlpe.api.app`` rooted in ``tmp_path``."""
    monkeypatch.setenv("RLPE_API_TEST_TMP", str(tmp_path))
    monkeypatch.delenv("RLPE_API_KEY", raising=False)
    for mod_name in list(sys.modules):
        if mod_name == "rlpe.api.app" or mod_name.startswith("rlpe.api."):
            sys.modules.pop(mod_name, None)
    import rlpe.api.app as app_mod  # noqa: E402

    return app_mod


@pytest.fixture
def client(app_module) -> TestClient:
    return TestClient(app_module.app)


# --- P2-4: job-scoped reads require a KNOWN job -----------------------------


def test_job_file_refuses_the_global_corrections_dir(app_module, client: TestClient) -> None:
    """``corrections`` passes the id whitelist but is not a job."""
    corrections = app_module.WORK_DIR / "corrections"
    corrections.mkdir(parents=True, exist_ok=True)
    (corrections / "corrections.jsonl").write_text('{"paper_id": "p"}\n', encoding="utf-8")

    r = client.get("/jobs/corrections/files/corrections.jsonl")

    assert r.status_code == 404, f"{r.status_code} {r.text}"
    assert "paper_id" not in r.text


def test_is_known_job_accepts_a_job_artefact(app_module) -> None:
    job_dir = app_module.WORK_DIR / "abc123" / "output" / "manifests"
    job_dir.mkdir(parents=True, exist_ok=True)

    assert app_module._is_known_job("abc123") is True
    assert app_module._is_known_job("not-a-job") is False


def test_is_known_job_accepts_a_cached_job(app_module) -> None:
    app_module.RESULT_CACHE["cached-job"] = {"status": "done"}

    assert app_module._is_known_job("cached-job") is True


# --- P2-5: orphan uploads are reclaimed at startup --------------------------


def test_orphan_upload_sweep_removes_only_unknown_and_old(app_module) -> None:
    uploads = app_module.UPLOAD_DIR
    uploads.mkdir(parents=True, exist_ok=True)
    orphan = uploads / "11111111-1111-1111-1111-111111111111_paper.pdf"
    orphan.write_bytes(b"x" * 10)
    young = uploads / "22222222-2222-2222-2222-222222222222_paper.pdf"
    young.write_bytes(b"y" * 10)
    known = uploads / "known-job_paper.pdf"
    known.write_bytes(b"z" * 10)
    app_module.RESULT_CACHE["known-job"] = {"status": "done"}

    stale = time.time() - 48 * 3600
    os.utime(orphan, (stale, stale))
    os.utime(known, (stale, stale))

    removed, freed = app_module._sweep_orphan_uploads()

    assert (removed, freed) == (1, 10)
    assert not orphan.exists()
    assert young.exists(), "a fresh upload may still be queued behind the restart"
    assert known.exists(), "a known job must keep its upload"


def test_orphan_upload_sweep_honours_the_age_threshold(app_module) -> None:
    uploads = app_module.UPLOAD_DIR
    uploads.mkdir(parents=True, exist_ok=True)
    orphan = uploads / "33333333-3333-3333-3333-333333333333_paper.pdf"
    orphan.write_bytes(b"x")
    two_hours_ago = time.time() - 2 * 3600
    os.utime(orphan, (two_hours_ago, two_hours_ago))

    assert app_module._sweep_orphan_uploads(max_age_sec=3600) == (1, 1)


# --- P2-6: no deployment paths in client-visible strings --------------------


def test_strip_host_paths_hides_windows_and_posix_paths(app_module) -> None:
    message = (
        "FileNotFoundError: C:\\Users\\bob\\models\\yolo.pt not found "
        "(fallback /home/bob/models/yolo.pt)"
    )

    cleaned = app_module._strip_host_paths(message)

    assert "<path>" in cleaned
    assert "bob" not in cleaned
    assert "FileNotFoundError" in cleaned


def test_saved_to_is_a_bare_file_name(app_module, client: TestClient) -> None:
    r = client.post(
        "/review/correction",
        json={"paper_id": "p1", "figure_id": "f1", "corrected_species": "Genus species"},
    )

    assert r.status_code == 200, f"{r.status_code} {r.text}"
    assert r.json()["saved_to"] == "corrections.jsonl"


# --- P2-7: the completion flags are written outside RESULT_LOCK -------------


def test_run_job_does_no_disk_write_under_the_result_lock(app_module) -> None:
    """``RESULT_LOCK`` is process-wide; a ``write_text`` under it stalls every
    endpoint. Parse ``_run_job`` and assert no lock block writes to disk."""
    source = Path(app_module._run_job.__code__.co_filename).read_text(encoding="utf-8")
    tree = ast.parse(source)
    run_job = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_job"
    )

    offenders: list[int] = []
    for node in ast.walk(run_job):
        if not isinstance(node, ast.With):
            continue
        if not any("RESULT_LOCK" in ast.unparse(item.context_expr) for item in node.items):
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr in {"write_text", "write_bytes"}
            ):
                offenders.append(inner.lineno)

    assert not offenders, f"disk write inside RESULT_LOCK at line(s) {offenders}"


# --- P2-8: cancellation must not be downgraded to default_action ------------


def test_job_cancelled_error_is_not_an_exception(app_module) -> None:
    from rlpe.llm_backends import FallbackCancelled

    assert issubclass(app_module._JobCancelledError, FallbackCancelled)
    assert not issubclass(app_module._JobCancelledError, Exception), (
        "a broad ``except Exception`` (fallback handler, pipeline retry blocks) "
        "would swallow the cancellation and continue with default_action"
    )


# --- P2-9: one declarative table owns the twice-mapped options --------------


def test_apply_job_option_routes_coerces_and_skips_false_flags(app_module) -> None:
    extra: dict[str, object] = {}
    kwargs: dict[str, object] = {}

    app_module._apply_job_option_routes(
        {
            "grobid_max_retries": "3",
            "grobid_timeout": 20,
            "disable_od_fallback": False,
            "num_workers": "2",
            "min_panel_score": "0.4",
            "caption_window": "7",
            "llm_morphology_max_context_chars": "1200",
        },
        extra,
        kwargs,
    )

    assert extra == {"grobid_max_retries": 3, "grobid_timeout": 20}
    assert kwargs == {
        "num_workers": 2,
        "min_panel_score": 0.4,
        "caption_window": 7,
        "llm_morphology_max_context_chars": 1200,
    }
    assert isinstance(extra["grobid_max_retries"], int)


def test_yolo_knobs_are_not_routed_twice(app_module) -> None:
    routed = {name for name, _dest, _kind in app_module._JOB_OPTION_ROUTES}

    assert not routed & {
        "use_yolo_figures",
        "yolo_model_path",
        "yolo_conf_threshold",
        "yolo_iou_threshold",
        "yolo_device",
    }, "the YOLO block already forwards these when detection is enabled"


# --- P2-10: shared correction-match predicate -------------------------------


def test_correction_basename_handles_urls_and_windows_paths() -> None:
    assert correction_basename("/jobs/abc/files/panels/x%20y.png") == "x y.png"
    assert correction_basename(r"C:\\work\\abc\\panels\\panel_01.png") == "panel_01.png"
    assert correction_basename("") == ""


def test_job_id_from_files_url() -> None:
    assert job_id_from_files_url("/jobs/abc123/files/panels/x.png") == "abc123"
    assert job_id_from_files_url("C:/work/abc123/panels/x.png") == ""


def test_row_match_prefers_panel_id() -> None:
    correction = {"paper_id": "p", "figure_id": "f", "panel_id": "2"}

    assert row_matches_correction(
        correction, paper_id="p", figure_id="f", panel_id="2", panel_name="panel_02.png"
    )
    assert not row_matches_correction(
        correction, paper_id="p", figure_id="f", panel_id="3", panel_name="panel_03.png"
    )


def test_row_match_compares_bare_file_names() -> None:
    correction = {"paper_id": "p", "figure_id": "f", "panel_path": "/jobs/j1/files/panel_01.png"}

    assert row_matches_correction(
        correction,
        paper_id="p",
        figure_id="f",
        panel_id="1",
        panel_name="panel_01.png",
    )
    assert not row_matches_correction(
        correction,
        paper_id="p",
        figure_id="f",
        panel_id="2",
        panel_name="panel_02.png",
    )


def test_row_match_suffix_fallback_is_opt_in() -> None:
    correction = {"paper_id": "p", "figure_id": "f", "panel_path": "panel_01.png"}
    renamed = "Bandini_2011_Archaeodictyomitra_patricki_panel_01.png"

    assert not row_matches_correction(
        correction, paper_id="p", figure_id="f", panel_id="1", panel_name=renamed
    ), "the live API must not match on a suffix"
    assert row_matches_correction(
        correction,
        paper_id="p",
        figure_id="f",
        panel_id="1",
        panel_name=renamed,
        allow_suffix=True,
    ), "the replay tolerates the exporter rename"


def test_row_match_requires_the_paper() -> None:
    correction = {"paper_id": "p", "figure_id": "f"}

    assert not row_matches_correction(
        correction, paper_id="other", figure_id="f", panel_id="1", panel_name="x.png"
    )


def test_row_match_keeps_legacy_figure_wide_semantics() -> None:
    """A correction with neither panel id nor path covers the whole figure."""
    correction = {"paper_id": "p", "figure_id": "f"}

    assert row_matches_correction(
        correction, paper_id="p", figure_id="f", panel_id="9", panel_name="z.png"
    )
