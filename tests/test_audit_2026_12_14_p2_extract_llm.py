"""Regression tests for the 2026-12-14 audit, P2 group ``extract_llm``.

Covers: the attempt/success counters being one property-backed number
(P2-7 metering), ``local_pdf_parser`` reporting failure instead of
``success=True, captions=[]`` for a scanned PDF and the removed
``detect_pdf_extraction_source`` router (P2-5), and unreadable page images
no longer being silently dropped by ``PanelSegmenter.segment`` /
``render_pdf_pages`` (P2-6).
"""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest

from tests._source_helpers import llm_backends_source

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rlpe import layout, local_pdf_parser, segmentation  # noqa: E402
from rlpe.llm_backends import AnthropicCompatBackend  # noqa: E402
from rlpe.segmentation import PlateImageReadError  # noqa: E402


def _bare_backend():
    """Build a backend without ``__init__`` (no SDK client, no network).

    This mirrors the audit fixtures that only assign ``total_calls``.
    """
    return object.__new__(AnthropicCompatBackend)


class TestAttemptCounterAlias:
    """P2-7: ``total_calls`` is a true alias of ``total_attempts``."""

    def test_reads_zero_before_any_assignment(self) -> None:
        backend = _bare_backend()
        assert backend.total_calls == 0
        assert backend.total_attempts == 0
        assert backend.total_successful_calls == 0

    def test_alias_shares_one_backing_field(self) -> None:
        backend = _bare_backend()
        backend.total_calls = 0
        assert backend.total_attempts == 0, "assignment through the alias must be visible"
        backend.total_attempts = 7
        assert backend.total_calls == 7
        backend.total_calls += 1
        assert backend.total_attempts == 8

    def test_single_increment_statement_in_source(self) -> None:
        src = llm_backends_source()
        statements = [line.strip() for line in src.splitlines()]
        assert statements.count("self.total_calls += 1") == 1
        assert "self.total_attempts += 1" not in statements, (
            "attempts must advance through the total_calls alias, not a second statement"
        )

    def test_cost_summary_separates_attempts_from_successes(self) -> None:
        backend = _bare_backend()
        backend._lock = threading.Lock()
        for attr in (
            "total_input_tokens",
            "total_output_tokens",
            "total_errors",
            "failed_with_thinking",
        ):
            setattr(backend, attr, 0)
        backend.total_calls = 4
        backend.total_successful_calls = 1
        summary = backend.cost_summary()
        assert summary["attempts"] == 4
        assert summary["successful_calls"] == 1
        assert summary["calls"] == 4, "deprecated alias keeps the historical attempt semantics"


class _StubPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self):
        return self._text


class _StubPdf:
    def __init__(self, texts: list[str]) -> None:
        self.pages = [_StubPage(t) for t in texts]

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False


def _install_fake_pdfplumber(monkeypatch, texts: list[str]) -> None:
    module = types.ModuleType("pdfplumber")
    module.open = lambda _path: _StubPdf(texts)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pdfplumber", module)


class TestLocalPdfParserFailureSemantics:
    """P2-5: a failed parse must not look like a paper without plates."""

    def test_scanned_pdf_reports_failure(self, monkeypatch, tmp_path) -> None:
        _install_fake_pdfplumber(monkeypatch, ["", "   ", ""])
        result = local_pdf_parser.parse_pdf(tmp_path / "scan.pdf")
        assert result.success is False
        assert result.captions == []
        assert "no extractable text" in (result.error or "")
        assert "3 page(s)" in (result.error or "")
        assert result.confidence == 0.0

    def test_text_pdf_still_succeeds(self, monkeypatch, tmp_path) -> None:
        _install_fake_pdfplumber(monkeypatch, ["Plate 1. Genus species", "body text"])
        result = local_pdf_parser.parse_pdf(tmp_path / "paper.pdf")
        assert result.success is True
        assert result.error is None

    def test_unowned_router_is_gone(self) -> None:
        assert not hasattr(local_pdf_parser, "detect_pdf_extraction_source"), (
            "the router had no consumer and would import the empty-parse bug"
        )


class TestUnreadablePlateImage:
    """P2-6: an undecodable page image must not become zero panels."""

    def test_missing_file_raises(self, tmp_path) -> None:
        segmenter = segmentation.PanelSegmenter()
        with pytest.raises(PlateImageReadError, match="missing file"):
            segmenter.segment(tmp_path / "absent.png")

    def test_zero_byte_file_raises(self, tmp_path) -> None:
        empty = tmp_path / "page_001.png"
        empty.write_bytes(b"")
        segmenter = segmentation.PanelSegmenter()
        with pytest.raises(PlateImageReadError, match="zero-byte"):
            segmenter.segment(empty)

    def test_error_message_does_not_leak_the_directory(self, tmp_path) -> None:
        empty = tmp_path / "page_001.png"
        empty.write_bytes(b"")
        segmenter = segmentation.PanelSegmenter()
        with pytest.raises(PlateImageReadError) as info:
            segmenter.segment(empty)
        assert str(tmp_path) not in str(info.value)
        assert "page_001.png" in str(info.value)


class _FakePix:
    width = 8
    height = 8

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"partial-png-bytes")


class _FakePage:
    def __init__(self, fail: bool) -> None:
        self._fail = fail

    def get_pixmap(self, dpi: int = 200, alpha: bool = False):
        if self._fail:
            raise RuntimeError("render blew up")
        return _FakePix()

    def get_text(self, mode: str = "text") -> str:
        return "page body"


class _FakeDoc:
    def __init__(self, pages: int, fail_at: int) -> None:
        self._pages = pages
        self._fail_at = fail_at
        self.closed = False

    def __iter__(self):
        for idx in range(1, self._pages + 1):
            yield _FakePage(idx == self._fail_at)

    def close(self) -> None:
        self.closed = True


class TestRenderPdfPagesCleanup:
    """P2-6: a failed render must not leave truncated page images behind."""

    def _install_fake_fitz(self, monkeypatch, pages: int, fail_at: int) -> _FakeDoc:
        doc = _FakeDoc(pages, fail_at)
        fake = types.SimpleNamespace(open=lambda _path: doc)
        monkeypatch.setattr(layout, "_import_pymupdf", lambda: fake)
        return doc

    def test_failure_removes_pages_written_so_far(self, monkeypatch, tmp_path) -> None:
        doc = self._install_fake_fitz(monkeypatch, pages=3, fail_at=2)
        out_dir = tmp_path / "pages"
        with pytest.raises(RuntimeError, match="render blew up"):
            layout.render_pdf_pages(Path("dummy.pdf"), out_dir, dpi=72)
        assert sorted(p.name for p in out_dir.glob("page_*.png")) == []
        assert doc.closed is True

    def test_success_keeps_every_page(self, monkeypatch, tmp_path) -> None:
        self._install_fake_fitz(monkeypatch, pages=2, fail_at=-1)
        out_dir = tmp_path / "pages"
        pages = layout.render_pdf_pages(Path("dummy.pdf"), out_dir, dpi=72)
        assert [p.page_index for p in pages] == [1, 2]
        assert sorted(p.name for p in out_dir.glob("page_*.png")) == [
            "page_001.png",
            "page_002.png",
        ]
