"""Regression tests for the 2026-12-14 review of the data-chain fixes.

The 2026-12-13 series (commits 7c5a940 / c5d673a / 859b928) pinned the
web -> API -> disk chain, but a full read of that diff found ten defects
in the new code itself. Each test below fails on that revision and
passes after the 2026-12-14 fixes:

1. a human corrections POST from job A also wrote ``image_verified``
   into job B, which shares the same (paper, figure, panel) triple;
2. a cached ``row_id`` addressed a row by POSITION, so deleting one row
   shifted every later id and the next delete removed the wrong row;
3. ``corrected_label`` overwrote ``row["panel_id"]``, which is also the
   replay match key, so a later correction hit the wrong row;
4. the xlsx "Needs Review" column tested ``metadata.needs_review is not
   None`` on a bool that is never None, so the row-level flag never won;
5. a ``cli_<md5(path)>`` tombstone hid every FUTURE CLI run, because that
   id names the shared work/ directory rather than one run;
6. an ``image_verified`` POST with no panel identifier answered 200 and
   changed nothing;
7. a failed upload batch left the file list DOM out of step with the
   array, so a remove button deleted the wrong file;
8. the correction modal held a ``__rlpeRecords`` index that a background
   refresh invalidated;
9. the replay docstring still promised a ``startswith`` path prefix;
10. the three paper-level xlsx sheets stayed empty for 34 of 36 real
    jobs, because an empty list counted as data and suppressed the
    per-panel geology fallback.
"""

from __future__ import annotations

import hashlib
import importlib
import json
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

    return (REPO / relative).read_text(encoding="utf-8").replace("\r\n", "\n")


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


def _bare_row(species: str, **extra: object) -> dict:
    """A row with no panel_id and no bbox -- the fingerprint fallback case."""

    row = {"paper_id": "p1", "figure_id": "f1", "species": species, "confidence": 0.5}
    row.update(extra)
    return row


def _job(rows: list[dict], status: str = "done") -> dict:
    return {
        "status": status,
        "result": rows,
        "error": None,
        "detail": "loaded from disk",
        "created_at": "2026-12-14T00:00:00",
        "filename": "paper.pdf",
        "progress": 100,
        "elapsed_sec": 12,
    }


def _pipeline(tmp_path: Path, corrections: list[dict]):
    """A pipeline whose only usable state is ``config.work_dir``."""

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
    root: Path,
    job_id: str,
    rows: list[dict],
    run_output: dict | None = None,
    *,
    complete: bool = True,
) -> None:
    manifests = root / job_id / "output" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "matches.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    if run_output is not None:
        (manifests / "run_output.json").write_text(json.dumps(run_output), encoding="utf-8")
    if complete:
        (manifests / "complete.flag").write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) a corrections POST must not leak into another job
# ---------------------------------------------------------------------------


def test_correction_flip_is_scoped_to_the_posting_job(tmp_path: Path, monkeypatch) -> None:
    rows_a = [_row(panel_id="1", metadata={})]
    rows_b = [_row(panel_id="1", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"jobA": _job(rows_a), "jobB": _job(rows_b)})
    monkeypatch.setattr(api_app, "WORK_DIR", tmp_path / "service_work")
    persisted: list[str] = []
    monkeypatch.setattr(
        api_app, "_persist_results_to_disk", lambda job_id, root, rows: persisted.append(job_id)
    )

    body = api_app.submit_correction(
        api_app.ReviewCorrection(
            paper_id="p1", figure_id="f1", panel_id="1", job_id="jobA", image_verified=True
        ),
        _auth=None,
    )

    assert body["image_verified_applied"] == 1
    assert rows_a[0]["metadata"]["image_verified"] is True
    assert "image_verified" not in rows_b[0]["metadata"], (
        "a panel id is unique only inside one job; the unscoped scan verified a second job"
    )
    assert persisted == ["jobA"], "only the posting job may be written back to disk"


def test_correction_flip_infers_the_job_from_a_files_url(tmp_path: Path, monkeypatch) -> None:
    rows_a = [_row(panel_id="2", panel_path="/jobs/jobA/files/panels/panel_2.png", metadata={})]
    rows_b = [_row(panel_id="2", panel_path="/jobs/jobB/files/panels/panel_2.png", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"jobA": _job(rows_a), "jobB": _job(rows_b)})
    monkeypatch.setattr(api_app, "WORK_DIR", tmp_path / "service_work")
    persisted: list[str] = []
    monkeypatch.setattr(
        api_app, "_persist_results_to_disk", lambda job_id, root, rows: persisted.append(job_id)
    )

    body = api_app.submit_correction(
        api_app.ReviewCorrection(
            paper_id="p1",
            figure_id="f1",
            panel_path="/jobs/jobB/files/panels/panel_2.png",
            image_verified=True,
        ),
        _auth=None,
    )

    assert body["image_verified_applied"] == 1
    assert "image_verified" not in rows_a[0]["metadata"]
    assert rows_b[0]["metadata"]["image_verified"] is True
    assert persisted == ["jobB"]


def test_correction_flip_without_a_scope_is_refused(monkeypatch) -> None:
    rows_a = [_row(panel_id="1", metadata={})]
    rows_b = [_row(panel_id="1", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"jobA": _job(rows_a), "jobB": _job(rows_b)})
    persisted: list[str] = []
    monkeypatch.setattr(
        api_app, "_persist_results_to_disk", lambda job_id, root, rows: persisted.append(job_id)
    )

    payload = api_app.ReviewCorrection(
        paper_id="p1", figure_id="f1", panel_id="1", image_verified=True
    )
    flipped = api_app._flip_image_verified_in_cache(payload)

    # 2026-12-14 (audit api P1-1): the unscoped scan itself is the bug, not
    # just the write. It flipped every job holding the same
    # (paper, figure, panel) in memory and left the pollution to whichever
    # unrelated delete/persist ran next on those jobs.
    assert flipped == 0, (
        "without a job id the row owner is unproven; flipping every match is a guess"
    )
    assert "image_verified" not in rows_a[0]["metadata"]
    assert "image_verified" not in rows_b[0]["metadata"]
    assert persisted == [], (
        "without a job id the row owner is unproven, so writing would corrupt an unrelated job"
    )


# ---------------------------------------------------------------------------
# 2) row ids must not move when a sibling row is deleted
# ---------------------------------------------------------------------------


def _result_ids(client: TestClient, **params: object) -> list[str]:
    response = client.get("/results", params={"limit": 5000, **params})
    assert response.status_code == 200, response.text
    return [row["row_id"] for row in response.json()]


def test_deleting_a_row_leaves_the_other_row_ids_usable(monkeypatch) -> None:
    rows = [_bare_row("first"), _bare_row("second"), _bare_row("third")]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})
    monkeypatch.setattr(api_app, "_persist_results_to_disk", lambda *a, **k: False)
    client = _client()

    first_id, _second_id, third_id = _result_ids(client)

    response = client.request("DELETE", "/results/batch", json={"row_ids": [first_id]})
    assert response.status_code == 200, response.text
    assert response.json()["removed"] == 1

    # The id captured BEFORE the first delete must still address the third row.
    response = client.request("DELETE", "/results/batch", json={"row_ids": [third_id]})
    assert response.json() == {"removed": 1, "not_found": 0}, (
        "a positional row id shifted after the first delete, so this request missed its row"
    )
    assert [r["species"] for r in api_app.RESULT_CACHE["j1"]["result"]] == ["second"]


def test_row_ids_do_not_depend_on_the_page_offset(monkeypatch) -> None:
    rows = [_bare_row("same"), _bare_row("same"), _bare_row("same")]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})
    client = _client()

    whole = _result_ids(client)
    second_page = _result_ids(client, offset=1)

    assert whole[1:] == second_page, (
        "the occurrence counter restarted at the page boundary, so a row changed id"
    )


# ---------------------------------------------------------------------------
# 3) corrected_label must not retarget a later correction
# ---------------------------------------------------------------------------


def test_relabelling_a_row_does_not_retarget_the_next_correction(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "corrected_label": "2"},
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "2",
                "corrected_species": "Unuma echinatus",
            },
        ],
    )
    rows = [
        _row(panel_id="1", species="Pseudostylosphaera sp."),
        _row(panel_id="2", species="Pseudostylosphaera sp."),
    ]

    out = pipe._apply_review_corrections(rows)

    assert out[0]["panel_id"] == "2"
    assert out[0]["species"] == "Pseudostylosphaera sp.", (
        "row 1 was relabelled to 2 and then matched the 2 correction as well"
    )
    assert out[1]["species"] == "Unuma echinatus"
    assert out[1]["panel_id"] == "2"
    assert (out[0].get("metadata") or {}).get("review_corrected") is True
    assert (out[1].get("metadata") or {}).get("review_corrected") is True


def test_species_correction_still_applies_after_a_label_rewrite(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {"paper_id": "p1", "figure_id": "f1", "panel_id": "9", "corrected_label": "10"},
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_id": "9",
                "corrected_species": "Unuma echinatus",
            },
        ],
    )
    rows = [_row(panel_id="9", species="Pseudostylosphaera sp.")]

    out = pipe._apply_review_corrections(rows)

    assert out[0]["species"] == "Unuma echinatus", (
        "the second correction compared against the label the first one had rewritten"
    )
    assert out[0]["panel_id"] == "10"


# ---------------------------------------------------------------------------
# 9) the replay docstring and a directory-style entry
# ---------------------------------------------------------------------------


def test_review_docstring_no_longer_promises_a_path_prefix() -> None:
    from rlpe.pipeline import RadiolarianPipeline

    doc = RadiolarianPipeline._apply_review_corrections.__doc__ or ""
    assert "starts with the" not in doc, (
        "the docstring described a startswith prefix match that no longer exists"
    )
    assert "must name the same panel file" in doc


def test_a_directory_style_panel_path_matches_no_row(tmp_path: Path) -> None:
    pipe = _pipeline(
        tmp_path,
        [
            {
                "paper_id": "p1",
                "figure_id": "f1",
                "panel_path": "panels/",
                "corrected_species": "Unuma echinatus",
            }
        ],
    )
    rows = [
        _row(panel_id="1", panel_path="panels/panel_1.png", species="Pseudostylosphaera sp."),
        _row(panel_id="2", panel_path="panels/panel_2.png", species="Pseudostylosphaera sp."),
    ]

    out = pipe._apply_review_corrections(rows)

    assert [r["species"] for r in out] == ["Pseudostylosphaera sp.", "Pseudostylosphaera sp."], (
        "a directory entry used to prefix-match every panel under it"
    )


# ---------------------------------------------------------------------------
# 4) xlsx Needs Review / Review Reasons
# ---------------------------------------------------------------------------


def test_needs_review_column_does_not_downgrade_the_row_flag() -> None:
    from rlpe.exporters.xlsx import _PANEL_HEADERS, _row_for_panel

    index = _PANEL_HEADERS.index("Needs Review")

    only_metadata = _row_for_panel(
        {"paper_id": "p1", "figure_id": "f1", "species": "x", "metadata": {"needs_review": True}}
    )
    assert only_metadata[index] is True

    both = _row_for_panel(
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "species": "x",
            "needs_review": True,
            "metadata": {"needs_review": False},
        }
    )
    assert both[index] is True, (
        "metadata.needs_review defaults to False, so is-not-None always chose metadata"
    )

    neither = _row_for_panel(
        {"paper_id": "p1", "figure_id": "f1", "species": "x", "metadata": {"needs_review": False}}
    )
    assert neither[index] is False


def test_review_reasons_merge_both_sources() -> None:
    from rlpe.exporters.xlsx import _PANEL_HEADERS, _row_for_panel

    index = _PANEL_HEADERS.index("Review Reasons")
    row = _row_for_panel(
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "species": "x",
            "review_reasons": ["row_only", "shared"],
            "metadata": {"review_reasons": ["shared", "meta_only"]},
        }
    )

    assert row[index] == "shared|meta_only|row_only"


# ---------------------------------------------------------------------------
# 10) empty paper-level collections must fall back to panel geology links
# ---------------------------------------------------------------------------


def test_empty_paper_level_collections_are_not_treated_as_data(tmp_path: Path) -> None:
    _write_job(
        tmp_path,
        "j1",
        [_row(metadata={"geology_links": [{"formation": "Fm-1"}]})],
        {
            "geology_contexts": [],
            "localities": [{"paper_id": "p1", "locality": "Loc-1"}],
            "paleo_coordinates": [],
        },
    )

    views = api_app._load_paper_views_from_disk(tmp_path / "j1")

    assert views == {"localities": [{"paper_id": "p1", "locality": "Loc-1"}]}, (
        "run_output.json always carries the three keys, so key-present suppressed fallback"
    )


def test_export_falls_back_when_geology_contexts_is_empty() -> None:
    from openpyxl import load_workbook

    from rlpe.exporters.xlsx import write_xlsx

    rows = [_row(metadata={"geology_links": [{"formation": "Fm-1", "locality": "Loc-1"}]})]
    data = write_xlsx({"panels": rows, "geology_contexts": []})
    assert data is not None

    values = [cell.value for cell in load_workbook(BytesIO(data))["geology_contexts"][2]]
    assert "Fm-1" in values


# ---------------------------------------------------------------------------
# 5) a CLI-derived id must not be tombstoned
# ---------------------------------------------------------------------------


def _cli_job_id(work: Path) -> str:
    digest = hashlib.md5(str(work.resolve()).encode(), usedforsecurity=False).hexdigest()[:12]
    return "cli_" + digest


def test_cli_tombstone_does_not_hide_a_new_run(tmp_path: Path, monkeypatch) -> None:
    service_work = tmp_path / "service_work"
    service_work.mkdir()
    _write_job(tmp_path, "work", [_row()])
    jid = _cli_job_id(tmp_path / "work")

    monkeypatch.setattr(api_app, "WORK_DIR", service_work)
    monkeypatch.setattr(api_app, "APP_ROOT", tmp_path)
    monkeypatch.setattr(api_app, "RESULT_CACHE", {})
    monkeypatch.setattr(api_app, "_load_deleted_job_ids", lambda: {jid})

    assert api_app._load_existing_jobs_from_disk() == 1, (
        "the cli id names the shared work directory, so its tombstone hid every new run"
    )
    assert jid in api_app.RESULT_CACHE


def test_purging_a_cli_job_writes_no_tombstone(monkeypatch) -> None:
    remembered: list[str] = []
    monkeypatch.setattr(api_app, "_remember_deleted_job", remembered.append)
    monkeypatch.setattr(
        api_app, "RESULT_CACHE", {"cli_abc": _job([_row()]), "job-a": _job([_row()])}
    )

    api_app._purge_job("cli_abc", False)
    assert remembered == [], "a CLI id must never be written to the tombstone"

    api_app._purge_job("job-a", False)
    assert remembered == ["job-a"], "real job ids still persist their deletion"


# ---------------------------------------------------------------------------
# 6) an unidentifiable image_verified POST must not report success
# ---------------------------------------------------------------------------


def test_unidentified_image_verified_reports_that_it_applied_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    rows = [_row(panel_id="1", metadata={}), _row(panel_id="2", metadata={})]
    monkeypatch.setattr(api_app, "RESULT_CACHE", {"j1": _job(rows)})
    monkeypatch.setattr(api_app, "WORK_DIR", tmp_path / "service_work")

    response = _client().post(
        "/review/correction",
        json={"paper_id": "p1", "figure_id": "f1", "image_verified": True},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image_verified_applied"] == 0
    assert body["status"] == "saved_only"
    assert "warning" in body
    assert all("image_verified" not in r["metadata"] for r in rows)


# ---------------------------------------------------------------------------
# 7) and 8) frontend: file list DOM and correction-row identity
# ---------------------------------------------------------------------------


def test_upload_finally_block_rerenders_the_file_list() -> None:
    src = _text("web/js/app.js")

    assert "        renderFileList();\n        _processing = false;" in src, (
        "the upload loop only re-rendered the list on the success path"
    )


def test_correction_submit_sends_the_job_id() -> None:
    src = _text("web/js/app.js")

    assert "job_id: speciesInput.dataset.jobId || null" in src
    assert "speciesInput.dataset.jobId = (record && record.job_id)" in src


def test_correction_row_is_resolved_by_identity_not_by_index() -> None:
    src = _text("web/js/app.js")

    assert "function _resolveCorrectionRecord(" in src
    assert "const _rec = _resolveCorrectionRecord(" in src
    assert "if (Number.isFinite(_idx) && __rlpeRecords[_idx])" not in src, (
        "the submit handler still trusted the index captured when the modal opened"
    )


def test_correction_submit_surfaces_an_unapplied_verification_flag() -> None:
    src = _text("web/js/app.js")

    assert "image_verified_applied" in src
    assert "没有匹配到当前结果行" in src
