"""Regression tests for the 2026-12-13 frontend/backend data-chain audit.

The audit of 'web/js/app.js' + 'src/rlpe/api/app.py' found that the
extraction results survived neither a browser round trip nor a server
restart. Each test below pins one broken link so a refactor cannot
silently reopen it:

* results written to disk carried browser URLs (/jobs/<id>/files/...)
  instead of filesystem paths, so the local readers could not open them;
* the startup loader dropped the paper-level collections, so three xlsx
  sheets came out empty after a restart;
* a human correction posted from the web was stored against a URL panel
  path and never matched a row on replay;
* a job interrupted mid-run (partial) could be neither read nor exported;
* "Needs Review" read the schema field but the pipeline writes
  metadata.needs_review, so the column was always empty;
* two rows without a panel id collided on one row_id, so deleting one
  deleted both;
* expert options accepted by JobOptions never reached the pipeline.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient  # noqa: E402

api_app = importlib.import_module("rlpe.api.app")  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _text(relative: str) -> str:
    """Read a repo file with normalised newlines (the tree mixes CRLF/LF)."""

    raw = (REPO / relative).read_text(encoding="utf-8")
    return raw.replace("\r\n", "\n")


def _client() -> TestClient:
    return TestClient(api_app.app)


def _row(**extra: object) -> dict:
    row = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": "1",
        "species": "Unuma echinatus",
        "confidence": 0.9,
    }
    row.update(extra)
    return row


def _job(rows: list[dict], status: str = "done") -> dict:
    return {
        "status": status,
        "result": rows,
        "error": None,
        "detail": "interrupted" if status == "partial" else "loaded from disk",
        "created_at": "2026-12-13T00:00:00",
        "filename": "paper.pdf",
        "progress": 60 if status == "partial" else 100,
        "elapsed_sec": 12,
    }


def _pipeline(tmp_path: Path, corrections: list[dict]):
    """A pipeline whose only usable state is config.work_dir.

    _apply_review_corrections touches nothing else on self, so skipping
    __init__ keeps the test free of GROBID / OCR / Qt setup.
    """

    corr_dir = tmp_path / "corrections"
    corr_dir.mkdir(parents=True, exist_ok=True)
    (corr_dir / "corrections.jsonl").write_text(
        "\n".join(json.dumps(c) for c in corrections) + "\n", encoding="utf-8"
    )
    from rlpe.pipeline import RadiolarianPipeline

    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(work_dir=str(tmp_path))
    return pipe


def _write_job(
    work: Path,
    job_id: str,
    rows: list[dict],
    run_output: dict | None = None,
    *,
    complete: bool = True,
) -> None:
    manifests = work / job_id / "output" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "matches.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    if run_output is not None:
        (manifests / "run_output.json").write_text(json.dumps(run_output), encoding="utf-8")
    if complete:
        (manifests / "complete.flag").write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) panel-path handling: URL <-> filesystem
# ---------------------------------------------------------------------------


def test_panel_basename_decodes_url_and_windows_forms() -> None:
    assert api_app._panel_basename("/jobs/j1/files/panels/panel%20A.png?t=1") == "panel A.png"
    assert api_app._panel_basename(r"C:\work\out\panel_A.png") == "panel_A.png"
    assert api_app._panel_basename(None) == ""
    assert api_app._panel_basename("  ") == ""


def test_restore_panel_paths_maps_urls_back_to_disk(tmp_path: Path) -> None:
    rows = [
        {"panel_path": "/jobs/j1/files/panels/panel%20A.png"},
        {"panel_path": "/jobs/j1/files/panels/b.png", "panel_local_path": r"D:\abs\b.png"},
        {"panel_path": "/elsewhere/c.png"},
    ]
    out = api_app._restore_panel_paths("j1", tmp_path, rows)

    assert out[0]["panel_path"] == str((tmp_path / "panels" / "panel A.png").resolve())
    # A recorded absolute path wins over rebuilding one from the job root.
    assert out[1]["panel_path"] == r"D:\abs\b.png"
    # Values that are not browser URLs are left untouched.
    assert out[2]["panel_path"] == "/elsewhere/c.png"


def test_persist_results_writes_filesystem_paths_not_urls(tmp_path: Path) -> None:
    manifests = tmp_path / "output" / "manifests"
    manifests.mkdir(parents=True)

    assert api_app._persist_results_to_disk(
        "j1", str(tmp_path), [_row(panel_path="/jobs/j1/files/panels/p%201.png")]
    )

    written = (manifests / "matches.jsonl").read_text(encoding="utf-8")
    assert "/jobs/j1/files/" not in written, (
        "matches.jsonl is a filesystem artefact; writing the browser URL back "
        "made every remaining row of that job unreadable on disk."
    )
    payload = json.loads(written.strip())
    assert payload["panel_path"] == str((tmp_path / "panels" / "p 1.png").resolve())


# ---------------------------------------------------------------------------
# 2) startup loader: paper-level views, partial status, tombstones
# ---------------------------------------------------------------------------


def test_startup_loader_restores_paper_level_views(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "service_work"
    panel = work / "j1" / "panels" / "panel 1.png"
    panel.parent.mkdir(parents=True)
    panel.write_bytes(b"x")
    views = {
        "geology_contexts": [{"paper_id": "p1", "formation": "Fm"}],
        "localities": [{"paper_id": "p1", "locality": "Loc"}],
        "paleo_coordinates": [{"paper_id": "p1", "paleo_lat": 1.0}],
    }
    _write_job(work, "j1", [_row(panel_path=str(panel))], views)

    monkeypatch.setattr(api_app, "WORK_DIR", work)
    monkeypatch.setattr(api_app, "APP_ROOT", tmp_path)
    monkeypatch.setattr(api_app, "RESULT_CACHE", {})
    monkeypatch.setattr(api_app, "_load_deleted_job_ids", lambda: set())

    assert api_app._load_existing_jobs_from_disk() == 1

    entry = api_app.RESULT_CACHE["j1"]
    # Without these three keys the exporter geology / locality / paleo
    # sheets stayed empty on every restart.
    assert entry.get("geology_contexts") == views["geology_contexts"], (
        "the startup loader dropped geology_contexts, so the xlsx geology sheet "
        "loaded empty rows after a restart"
    )
    assert entry.get("localities") == views["localities"]
    assert entry.get("paleo_coordinates") == views["paleo_coordinates"]
    # The cached path must be a URL the browser can fetch, URL-encoded.
    assert entry["result"][0]["panel_path"] == "/jobs/j1/files/panels/panel%201.png"


def test_startup_loader_marks_unfinished_job_partial(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "service_work"
    _write_job(work, "j2", [_row()], None, complete=False)

    monkeypatch.setattr(api_app, "WORK_DIR", work)
    monkeypatch.setattr(api_app, "APP_ROOT", tmp_path)
    monkeypatch.setattr(api_app, "RESULT_CACHE", {})
    monkeypatch.setattr(api_app, "_load_deleted_job_ids", lambda: set())

    assert api_app._load_existing_jobs_from_disk() == 1
    assert api_app.RESULT_CACHE["j2"]["status"] == "partial"


def test_startup_loader_skips_tombstoned_job(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "service_work"
    _write_job(work, "j3", [_row()])

    monkeypatch.setattr(api_app, "WORK_DIR", work)
    monkeypatch.setattr(api_app, "APP_ROOT", tmp_path)
    monkeypatch.setattr(api_app, "RESULT_CACHE", {})
    monkeypatch.setattr(api_app, "_load_deleted_job_ids", lambda: {"j3"})

    assert api_app._load_existing_jobs_from_disk() == 0
    assert "j3" not in api_app.RESULT_CACHE


def test_deleted_job_tombstone_round_trip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(api_app, "_deleted_jobs_path", lambda: tmp_path / ".deleted_jobs.json")

    api_app._remember_deleted_job("job-a")
    api_app._remember_deleted_job("job-b")

    assert api_app._load_deleted_job_ids() == {"job-a", "job-b"}
    # A damaged file must not resurrect every deleted job: the ids that
    # are still readable are salvaged instead of dropped wholesale.
    (tmp_path / ".deleted_jobs.json").write_text('["job-a", "job-b"] }', encoding="utf-8")
    assert api_app._load_deleted_job_ids() == {"job-a", "job-b"}
    # A truncated write only keeps the ids whose closing quote survived.
    (tmp_path / ".deleted_jobs.json").write_text('["job-a", "job-b', encoding="utf-8")
    assert api_app._load_deleted_job_ids() == {"job-a"}
    # Garbage with no id left to recover degrades to an empty set.
    (tmp_path / ".deleted_jobs.json").write_text("{not json", encoding="utf-8")
    assert api_app._load_deleted_job_ids() == set()


# ---------------------------------------------------------------------------
# 3) partial jobs: readable and exportable
# ---------------------------------------------------------------------------


def test_partial_job_is_readable(monkeypatch) -> None:
    rows = [_row()]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows, "partial")})
    client = _client()

    result = client.get("/jobs/j1/result")
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "partial"
    assert len(result.json()["result"]) == 1

    listing = client.get("/results")
    assert listing.status_code == 200, listing.text
    assert [r["paper_id"] for r in listing.json()] == ["p1"]


def test_partial_job_exports_workbook(monkeypatch) -> None:
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job([_row()], "partial")})

    response = _client().get("/jobs/j1/export.xlsx")

    assert response.status_code == 200, response.text
    assert response.content[:2] == b"PK"


# ---------------------------------------------------------------------------
# 4) xlsx: paper-level fallback + needs_review source
# ---------------------------------------------------------------------------


def test_write_xlsx_falls_back_to_panel_geology_links() -> None:
    from openpyxl import load_workbook

    from rlpe.exporters.xlsx import write_xlsx

    rows = [_row(metadata={"geology_links": [{"formation": "Fm-1", "locality": "Loc-1"}]})]
    # No geology_contexts key: exactly what a disk-loaded job looks like
    # when run_output.json carried no paper-level views.
    data = write_xlsx({"panels": rows})
    assert data is not None

    wb = load_workbook(BytesIO(data))
    values = [cell.value for cell in wb["geology_contexts"][2]]
    assert "Fm-1" in values, (
        "the exporter must still fall back to metadata.geology_links when the "
        "paper-level collection is absent"
    )

    # A job that does carry the canonical collection must use it, not the
    # potentially stale per-panel links.
    data2 = write_xlsx(
        {"panels": rows, "geology_contexts": [{"paper_id": "p1", "formation": "Fm-2"}]}
    )
    values2 = [cell.value for cell in load_workbook(BytesIO(data2))["geology_contexts"][2]]
    assert "Fm-2" in values2
    assert "Fm-1" not in values2


def test_panel_row_reads_needs_review_from_metadata() -> None:
    from rlpe.exporters.xlsx import _PANEL_HEADERS, _row_for_panel

    needs_review = _PANEL_HEADERS.index("Needs Review")
    reasons = _PANEL_HEADERS.index("Review Reasons")

    row = _row_for_panel(
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "species": "Unuma echinatus",
            "metadata": {"needs_review": True, "review_reasons": ["no_panel_id"]},
        }
    )
    assert row[needs_review] is True
    assert row[reasons] == "no_panel_id"

    # 2026-12-14: ``metadata.needs_review`` is a bool that defaults to False,
    # so "metadata has no opinion" never happens -- the old ``is not None``
    # test was always true and the row flag lost. It must still win: 37 of
    # 70 rows in the real data carry metadata False + row True.
    legacy = _row_for_panel(
        {"paper_id": "p1", "figure_id": "f1", "species": "Unuma echinatus", "needs_review": True}
    )
    assert legacy[needs_review] is True

    both = _row_for_panel(
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "species": "Unuma echinatus",
            "needs_review": True,
            "metadata": {"needs_review": False},
        }
    )
    assert both[needs_review] is True, (
        "a row the pipeline flagged must not be downgraded by the metadata default"
    )


# ---------------------------------------------------------------------------
# 5) review-correction replay
# ---------------------------------------------------------------------------


def test_review_replay_prefers_panel_id(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "2",
                "corrected_species": "Unuma echinatus",
                "image_verified": True,
            }
        ],
    )
    rows = [
        _row(panel_id="1", species="Pseudostylosphaera sp."),
        _row(panel_id="2", species="Pseudostylosphaera sp."),
    ]

    out = pipe._apply_review_corrections(rows)

    assert out[0]["species"] == "Pseudostylosphaera sp."
    assert (out[0].get("metadata") or {}).get("review_corrected") is None
    assert out[1]["species"] == "Unuma echinatus"
    assert out[1]["metadata"]["review_corrected"] is True
    assert out[1]["metadata"]["image_verified"] is True


def test_review_replay_matches_url_panel_path_by_basename(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_path": "/jobs/j1/files/panels/panel%202.png",
                "corrected_species": "Unuma echinatus",
            }
        ],
    )
    rows = [
        _row(panel_id="1", panel_path=r"C:\work\j1\panels\panel_1.png"),
        _row(panel_id="2", panel_path=r"C:\work\j1\panels\panel 2.png"),
    ]

    out = pipe._apply_review_corrections(rows)

    # The web stores a /jobs/<id>/files/... URL while the row carries an
    # absolute path; a raw startswith() never matched, so every web
    # correction was silently dropped on re-run.
    assert (out[0].get("metadata") or {}).get("review_corrected") is None
    assert out[1]["species"] == "Unuma echinatus"


def test_review_replay_without_identifier_keeps_figure_wide_semantics(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_path": None,
                "corrected_species": "Unuma echinatus",
            }
        ],
    )
    rows = [
        _row(panel_id="1", species="Pseudostylosphaera sp."),
        _row(panel_id="2", species="Pseudostylosphaera sp."),
    ]

    out = pipe._apply_review_corrections(rows)

    # The CLI corrections file addresses a whole figure; that contract is
    # unchanged (tests/test_audit_2026_07_31_batch5.py relies on it).
    assert [r["species"] for r in out] == ["Unuma echinatus", "Unuma echinatus"]


# ---------------------------------------------------------------------------
# 6) image_verified flip
# ---------------------------------------------------------------------------


def test_flip_image_verified_requires_an_identifier(monkeypatch) -> None:
    rows = [_row(panel_id="1", metadata={}), _row(panel_id="2", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})

    payload = api_app.ReviewCorrection(paper_id="p1", figure_id="f1", image_verified=True)
    assert api_app._flip_image_verified_in_cache(payload) == 0
    assert all("image_verified" not in r["metadata"] for r in rows), (
        "with no panel id and no path the operator intent is unknown; the old "
        "code verified every panel of the figure instead"
    )


def test_flip_image_verified_targets_one_panel(monkeypatch) -> None:
    rows = [_row(panel_id="1", metadata={}), _row(panel_id="2", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})

    # 2026-12-14 (audit api P1-1): the flip now requires a job scope, so the
    # fixture names the cache key it lives under instead of relying on the
    # unscoped scan that also flipped unrelated jobs.
    payload = api_app.ReviewCorrection(
        paper_id="p1", figure_id="f1", panel_id="2", job_id="j1", image_verified=True
    )
    assert api_app._flip_image_verified_in_cache(payload) == 1
    assert "image_verified" not in rows[0]["metadata"]
    assert rows[1]["metadata"]["image_verified"] is True


def test_flip_image_verified_matches_url_panel_path(monkeypatch) -> None:
    rows = [
        _row(panel_id="1", panel_path="/jobs/j1/files/panels/panel_1.png", metadata={}),
        _row(panel_id="2", panel_path="/jobs/j1/files/panels/panel_2.png", metadata={}),
    ]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})

    payload = api_app.ReviewCorrection(
        paper_id="p1", figure_id="f1", panel_path="/jobs/j1/files/panels/panel_2.png"
    )
    payload.image_verified = True
    assert api_app._flip_image_verified_in_cache(payload) == 1
    assert rows[1]["metadata"]["image_verified"] is True


# ---------------------------------------------------------------------------
# 7) row ids and bulk delete
# ---------------------------------------------------------------------------


def test_row_id_position_fallback_keeps_duplicates_distinct() -> None:
    row = {"paper_id": "p1", "figure_id": "f1"}
    ids = [api_app._row_id("job", dict(row), index) for index in range(3)]
    assert len(set(ids)) == 3, (
        "rows with neither panel_id nor bbox used to collapse onto one hash id, "
        "so selecting one row deleted every copy"
    )
    # bbox still wins over position.
    boxed = {"paper_id": "p1", "figure_id": "f1", "bbox": [1, 2, 3, 4]}
    assert "bbox:1,2,3,4" in api_app._row_id("job", boxed, 9)
    # Two-argument callers keep working.
    two = {"paper_id": "p1", "figure_id": "f1", "panel_id": "7"}
    assert api_app._row_id("job", two).endswith(":7")


def test_delete_all_results_leaves_running_job_rows(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app,
        "RESULT_CACHE",
        {
            "running": {"status": "running", "result": [_row()]},
            "done": {"status": "done", "result": [_row(), _row()]},
        },
    )
    monkeypatch.setattr(api_app, "_persist_results_to_disk", lambda *a, **k: False)

    response = _client().delete("/results")

    assert response.status_code == 200, response.text
    assert response.json()["removed"] == 2
    # A running job rows were never on screen; wiping them deleted data
    # the operator never saw.
    assert len(api_app.RESULT_CACHE["running"]["result"]) == 1
    assert api_app.RESULT_CACHE["done"]["result"] == []


# ---------------------------------------------------------------------------
# 8) upload -> pipeline option forwarding and worker guards (source guards)
# ---------------------------------------------------------------------------


def test_upload_forwards_expert_options_to_the_pipeline() -> None:
    src = _text("src/rlpe/api/jobs_service.py") + "\n" + _text("src/rlpe/api/job_execution.py")

    # Scope the assertions to the kwargs-construction block. A plain
    # substring search over the whole file would still pass if the
    # forwarding code were deleted, because the field names also appear
    # in the JobOptions model.
    start = src.index("pipeline_kwargs: dict[str, Any] = {")
    # 2026-12-24: ``_run_job`` moved to ``api/job_execution.py`` and now
    # builds the config through the ``_compat`` bridge, so tests can keep
    # patching ``rlpe.api.app.PipelineConfig``. Accept the optional module
    # qualifier instead of pinning the bare name.
    config_call = re.search(
        r"cfg = (?:_compat\.)?PipelineConfig\(\*\*pipeline_kwargs\)", src[start:]
    )
    assert config_call is not None, "PipelineConfig(**pipeline_kwargs) not found"
    end = start + config_call.start()
    block = src[start:end]

    # 2026-12-14 (P2-9): the options that used to be copied TWICE (a blanket
    # `extra` loop / `_top_key` tuple plus a per-field special case) are now
    # declared once in the module-level route table, and this block only
    # applies it. The assertion below therefore has to look at both places:
    # the call here, and the declaration in the table.
    assert "_apply_job_option_routes(options, extra, pipeline_kwargs)" in block, (
        "the per-field option routes are no longer applied before PipelineConfig"
    )

    tree = ast.parse(src)
    route_table = next(
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_JOB_OPTION_ROUTES"
    )
    table = ast.get_source_segment(src, route_table) or ""
    for key in (
        "caption_window",
        "od_caption_window",
        "llm_morphology_max_species_per_paper",
        "llm_morphology_max_context_chars",
        "llm_morphology_min_caption_chars",
    ):
        assert f'("{key}", "top",' in table, (
            f"JobOptions.{key} is validated but never copied into the "
            "PipelineConfig kwargs, so an API caller's value is silently dropped"
        )

    for key in ("grobid_max_retries", "grobid_timeout", "disable_od_fallback"):
        assert f'("{key}", "extra",' in table, f"JobOptions.{key} never reaches the pipeline extras"

    # YOLO knobs are forwarded as one block and only when detection is enabled,
    # so they must NOT also be routed by the table (one option, one writer).
    for key in (
        "use_yolo_figures",
        "yolo_model_path",
        "yolo_conf_threshold",
        "yolo_iou_threshold",
        "yolo_device",
    ):
        forwarded = f'pipeline_kwargs["{key}"] = ' in block
        assert forwarded, (
            f"JobOptions.{key} is validated but never copied into the "
            "PipelineConfig kwargs, so an API caller's value is silently dropped"
        )
        assert f'("{key}",' not in table, f"{key} would be written twice (route table + YOLO block)"


def test_run_job_tolerates_a_purged_cache_entry() -> None:
    src = _text("src/rlpe/api/jobs_service.py") + "\n" + _text("src/rlpe/api/job_execution.py")

    assert 'entry is not None and entry.get("status") not in {"cancelled"}' in src, (
        "deleting a job while its worker finishes raised AttributeError on the missing cache entry"
    )


# ---------------------------------------------------------------------------
# 9) frontend wiring (source guards)
# ---------------------------------------------------------------------------


def test_frontend_handles_partial_jobs() -> None:
    js = _text("web/js/app.js")

    assert "'partial': '部分完成（中断）'" in js, "the UI would show an unknown status"
    assert js.count("job.status === 'partial'") >= 2, (
        "partial jobs must expose the 查看结果 and 删除 buttons"
    )


def test_frontend_correction_payload_carries_panel_id() -> None:
    js = _text("web/js/app.js")

    assert "panel_id: speciesInput.dataset.panelId || null" in js, (
        "without panel_id the backend cannot tell which panel the operator meant"
    )
    assert "if (!speciesInput.dataset.panelPath && !speciesInput.dataset.panelId)" in js, (
        "a row with neither identifier must be refused client-side"
    )


def test_frontend_upload_polls_after_a_partial_failure() -> None:
    js = _text("web/js/app.js")

    marker = "} finally {\n        if (uploadedCount > 0) {\n            startJobPolling();"
    assert marker in js, "a batch that failed halfway left its already-created jobs unpolled"
    assert "timeoutMs <= 0" in js, "the upload request needs a way to disable the 60s timeout"


def test_frontend_export_flags_approximate_filters() -> None:
    js = _text("web/js/app.js")

    assert "let exportApproximate = false;" in js
    assert "if (exportApproximate)" in js, (
        "dropping an unrepresentable filter must be announced, not silent"
    )
