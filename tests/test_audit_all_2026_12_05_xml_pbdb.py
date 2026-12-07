from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from types import ModuleType, SimpleNamespace

import pytest
import requests
from defusedxml.common import EntitiesForbidden
from defusedxml.ElementTree import fromstring as defused_fromstring

from rlpe.grobid import (
    GrobidClient,
    GrobidParseError,
    parse_captions_from_tei,
    parse_fulltext_sections_from_tei,
    parse_paper_metadata_from_tei,
)
from rlpe.opendataloader_extractor import OpenDataLoaderExtractor
from rlpe.paleodb import PaleoDB
from rlpe.tei import parse_tei
from rlpe.utils import stable_id

_ENTITY_XML = '<!DOCTYPE TEI [<!ENTITY xxe "boom">]><TEI><text><body>&xxe;</body></text></TEI>'
_EXTERNAL_ENTITY_XML = (
    '<!DOCTYPE TEI [<!ENTITY xxe SYSTEM "file:///should-not-be-read">]>'
    "<TEI><text><body>&xxe;</body></text></TEI>"
)


@pytest.mark.parametrize("xml_text", [_ENTITY_XML, _EXTERNAL_ENTITY_XML])
def test_parse_tei_treats_defusedxml_rejection_as_parse_failure(xml_text: str) -> None:
    assert parse_tei(xml_text) is None


@pytest.mark.parametrize(
    "parser",
    [
        pytest.param(lambda xml: parse_captions_from_tei(xml, paper_id="p1"), id="captions"),
        pytest.param(parse_fulltext_sections_from_tei, id="fulltext"),
    ],
)
def test_grobid_parse_helpers_wrap_defusedxml_rejection(parser) -> None:
    with pytest.raises(GrobidParseError):
        parser(_ENTITY_XML)


def test_grobid_paper_metadata_returns_empty_on_defusedxml_rejection() -> None:
    meta = parse_paper_metadata_from_tei(_ENTITY_XML)
    assert meta.source == "none"
    assert meta.title is None


def test_grobid_classifies_defusedxml_rejection_as_parse_error() -> None:
    with pytest.raises(EntitiesForbidden) as caught:
        defused_fromstring(_ENTITY_XML)
    assert GrobidClient._classify_exception(caught.value) == "parse_error"


def test_grobid_process_pdf_reports_entity_rejection_as_parse_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%EOF\n")

    def fake_post(*args, **kwargs):
        return SimpleNamespace(text=_ENTITY_XML, raise_for_status=lambda: None)

    monkeypatch.setattr("rlpe.grobid.requests.post", fake_post)
    client = GrobidClient(max_retries=1, retry_backoff=0.0)
    result = client.process_pdf(pdf_path, tmp_path / "out")

    assert result.success is False
    assert result.error_type == "parse_error"


def test_grobid_connect_timeout_is_classified_as_timeout() -> None:
    assert (
        GrobidClient._classify_exception(requests.ConnectTimeout("connect timed out")) == "timeout"
    )


def _write_stale_od_report(tmp_path, pdf_path):
    output_dir = tmp_path / "work"
    report_dir = output_dir / "od_output" / stable_id(pdf_path)
    report_dir.mkdir(parents=True)
    (report_dir / "old.json").write_text(
        json.dumps({"title": "stale", "kids": []}), encoding="utf-8"
    )
    return output_dir


def test_od_timeout_does_not_load_stale_json_report(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%EOF\n")
    output_dir = _write_stale_od_report(tmp_path, pdf_path)
    extractor = OpenDataLoaderExtractor(rescue_ocr=False)
    monkeypatch.setattr(extractor, "is_available", lambda: True)

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=300)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = extractor.extract(pdf_path, output_dir)

    assert result.success is False
    assert result.json_data is None
    assert "timed out" in (result.error or "").lower()


def test_od_nonzero_exit_does_not_load_stale_json_report(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%EOF\n")
    output_dir = _write_stale_od_report(tmp_path, pdf_path)
    extractor = OpenDataLoaderExtractor(rescue_ocr=False)
    monkeypatch.setattr(extractor, "is_available", lambda: True)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 7, stdout="", stderr="boom")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = extractor.extract(pdf_path, output_dir)

    assert result.success is False
    assert result.json_data is None
    assert "exited 7" in (result.error or "").lower()


def test_od_subprocess_worker_safely_embeds_paths_with_apostrophes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "input's paper.pdf"
    output_dir = tmp_path / "output's dir"
    extractor = OpenDataLoaderExtractor(image_format="png")
    captured: dict[str, object] = {}
    errors: list[Exception] = []
    fake_module = ModuleType("opendataloader_pdf")

    def fake_convert(**kwargs):
        captured.update(kwargs)

    fake_module.convert = fake_convert
    monkeypatch.setitem(sys.modules, "opendataloader_pdf", fake_module)

    def fake_run(cmd, **kwargs):
        try:
            exec(compile(cmd[2], "<opendataloader-worker>", "exec"), {})
        except Exception as exc:
            errors.append(exc)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    extractor._run_opendataloader(pdf_path, output_dir)

    assert not errors
    assert captured == {
        "input_path": str(pdf_path),
        "output_dir": str(output_dir),
        "format": "json",
        "image_output": "external",
        "image_format": "png",
        "quiet": True,
    }


def test_pbdb_pagination_midfailure_returns_no_partial_occurrences(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = PaleoDB(cache_dir=tmp_path / "cache", min_interval=0.0)
    first_page = {"records": [{"oid": f"occ-{i}"} for i in range(25)]}
    responses = iter([first_page, None])
    monkeypatch.setattr(client, "_fetch_json", lambda url, params: next(responses))

    result = client.lookup_occurrences("Example species", max_n=30)

    assert result == []
    assert client.last_meta["source"] == "error"
    assert "offset 25" in client.last_meta["error"]


@pytest.mark.parametrize("payload", [[], "broken", 7])
def test_pbdb_non_dict_cache_is_treated_as_corrupt(tmp_path, payload) -> None:
    client = PaleoDB(cache_dir=tmp_path / "cache", min_interval=0.0)
    client._cache_path("broken").write_text(json.dumps(payload), encoding="utf-8")

    assert client._read_cache("broken") is None


def test_pbdb_non_dict_cache_falls_through_to_live_request(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = PaleoDB(cache_dir=tmp_path / "cache", min_interval=0.0)
    client._cache_path("broken").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(client, "_fetch_json", lambda url, params: {"records": []})

    assert client._read_cache("broken") is None
    result = client._http_get_json("https://example.test/occs/list.json", {}, "broken")
    assert result is not None
    assert result["_source"] == "paleodb"


class _JsonResponse:
    def __init__(self, payload) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def read(self) -> bytes:
        return self._raw


@pytest.mark.parametrize("payload", [[], "broken", 7])
def test_pbdb_non_dict_http_json_is_treated_as_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch, payload
) -> None:
    client = PaleoDB(cache_dir=tmp_path / "cache", min_interval=0.0)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: _JsonResponse(payload))

    assert client._fetch_json("https://example.test/occs/list.json", {}) is None
