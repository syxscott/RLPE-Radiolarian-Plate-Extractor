"""Regression tests for the 2026-12-05 GUI audit fixes.

Each test exercises the production method directly.  Qt widgets are only
constructed where the RunTab start contract itself is under test; worker and
thread lifecycle tests use deterministic doubles.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class _FakeSignal:
    def __init__(self) -> None:
        self._slots = []

    def connect(self, slot) -> None:
        self._slots.append(slot)

    def emit(self, *args) -> None:
        for slot in tuple(self._slots):
            slot(*args)


class _FakeExportWorker:
    def __init__(self, fmt: str, run_output: dict, path: str) -> None:
        self.fmt = fmt
        self.run_output = run_output
        self.path = path
        self.finished_ok = _FakeSignal()
        self.failed = _FakeSignal()
        self.finished = _FakeSignal()
        self.started = False
        self.deleted = False
        self.cancelled = False
        self.running = True

    def start(self) -> None:
        self.started = True

    def deleteLater(self) -> None:
        self.deleted = True

    def isRunning(self) -> bool:
        return self.running

    def cancel(self) -> None:
        self.cancelled = True


def _make_pipeline_worker(tmp_path: Path, settings: dict, *, source_in_input: bool = False):
    from rlpe.gui.pipeline_worker import PipelineWorker

    work = tmp_path / "work"
    source = work / "input" / "paper.pdf" if source_in_input else tmp_path / "paper.pdf"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"%PDF-1.4\n%regression\n")
    worker = PipelineWorker.__new__(PipelineWorker)
    worker._settings = dict(settings)
    worker._work_dir = work
    worker._pdf_path = source
    return worker, source, work


def test_jobs_export_keeps_every_concurrent_worker(monkeypatch) -> None:
    from rlpe.gui import jobs_tab as jobs_module

    created: list[_FakeExportWorker] = []

    def factory(fmt: str, run_output: dict, path: str):
        worker = _FakeExportWorker(fmt, run_output, path)
        created.append(worker)
        return worker

    monkeypatch.setattr(jobs_module, "_JobsExportWorker", factory)
    tab = SimpleNamespace(_export_workers=[], _export_worker=None, _log=MagicMock())

    jobs_module.JobsTab._run_export_worker(tab, "json", {}, "first.json")
    jobs_module.JobsTab._run_export_worker(tab, "json", {}, "second.json")

    assert getattr(tab, "_export_workers", []) == created
    assert tab._export_worker is created[1]

    # Finishing the older export must not drop the newer worker's strong ref.
    created[0].finished_ok.emit("first.json")
    assert tab._export_worker is created[1]
    assert created[1] in getattr(tab, "_export_workers", [])
    assert created[0].deleted


def test_jobs_export_cleans_worker_that_finishes_without_terminal_signal(monkeypatch) -> None:
    from rlpe.gui import jobs_tab as jobs_module

    created: list[_FakeExportWorker] = []

    def factory(fmt: str, run_output: dict, path: str):
        worker = _FakeExportWorker(fmt, run_output, path)
        created.append(worker)
        return worker

    monkeypatch.setattr(jobs_module, "_JobsExportWorker", factory)
    tab = SimpleNamespace(_export_workers=[], _export_worker=None, _log=MagicMock())

    jobs_module.JobsTab._run_export_worker(tab, "json", {}, "cancelled.json")
    # _JobsExportWorker.run() returns without finished_ok/failed when it is
    # cancelled before the write starts; QThread still emits finished.
    created[0].finished.emit()

    assert tab._export_workers == []
    assert tab._export_worker is None
    assert created[0].deleted


def test_jobs_shutdown_cancels_all_export_workers(monkeypatch) -> None:
    from rlpe.gui import jobs_tab as jobs_module

    first = _FakeExportWorker("json", {}, "first.json")
    second = _FakeExportWorker("json", {}, "second.json")
    tab = SimpleNamespace(
        _export_workers=[first, second],
        _export_worker=second,
        _log=MagicMock(),
    )
    monkeypatch.setattr(jobs_module, "wait_for_thread", lambda *args, **kwargs: True)

    jobs_module.JobsTab._shutdown_export_worker(tab)

    assert first.cancelled
    assert second.cancelled
    assert tab._export_workers == []
    assert tab._export_worker is None


def test_build_config_preserves_source_pdf_already_in_work_input(tmp_path: Path) -> None:
    worker, source, work = _make_pipeline_worker(
        tmp_path,
        {"use_gpu": False, "data_outbound_policy": "local_only"},
        source_in_input=True,
    )
    stale = work / "input" / "stale.pdf"
    stale.write_bytes(b"%PDF-1.4\n%stale\n")
    original = source.read_bytes()

    cfg = worker._build_config()

    assert source.exists(), "cleaning work/input deleted the selected source PDF"
    assert source.read_bytes() == original
    assert not stale.exists(), "stale input files should still be removed"
    assert cfg.pdf_dir == work / "input"


def test_build_config_forwards_llm_max_output_tokens(tmp_path: Path) -> None:
    worker, _source, _work = _make_pipeline_worker(
        tmp_path,
        {
            "use_gpu": False,
            "data_outbound_policy": "local_only",
            "llm_max_output_tokens": 4096,
        },
    )

    cfg = worker._build_config()

    assert cfg.extra["llm_max_output_tokens"] == 4096


def test_batch_rejected_start_does_not_advance_index(tmp_path: Path) -> None:
    from rlpe.gui.main_window import MainWindow

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    run_tab = SimpleNamespace(
        _set_pdf_path=MagicMock(),
        _out_edit=SimpleNamespace(setText=MagicMock()),
        apply_settings=MagicMock(),
        _on_start=MagicMock(return_value=False),
    )
    window = SimpleNamespace(
        _batch_pdfs=[pdf],
        _batch_settings={"last_export_dir": str(tmp_path / "out")},
        _batch_index=0,
        _run_tab=run_tab,
    )

    MainWindow._start_next_batch_job(window)

    assert window._batch_index == 0
    assert window._batch_pdfs == [pdf]


def test_batch_accepted_start_advances_index(tmp_path: Path) -> None:
    from rlpe.gui.main_window import MainWindow

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    run_tab = SimpleNamespace(
        _set_pdf_path=MagicMock(),
        _out_edit=SimpleNamespace(setText=MagicMock()),
        apply_settings=MagicMock(),
        _on_start=MagicMock(return_value=True),
    )
    window = SimpleNamespace(
        _batch_pdfs=[pdf],
        _batch_settings={"last_export_dir": str(tmp_path / "out")},
        _batch_index=0,
        _run_tab=run_tab,
    )

    MainWindow._start_next_batch_job(window)

    assert window._batch_index == 1


def test_run_tab_start_returns_false_when_pdf_is_rejected(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from rlpe.gui.run_tab import RunTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    tab = RunTab(settings={})
    tab._path_edit.setText(str(tmp_path / "missing.pdf"))
    tab._out_edit.setText(str(tmp_path / "out"))
    monkeypatch.setattr("rlpe.gui.run_tab.QMessageBox.critical", lambda *args, **kwargs: None)

    assert tab._on_start() is False
    tab.deleteLater()


def test_run_tab_start_returns_true_after_worker_starts(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from rlpe.gui.run_tab import RunTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    tab = RunTab(settings={})
    tab._path_edit.setText(str(pdf))
    tab._out_edit.setText(str(tmp_path / "out"))
    worker = MagicMock()
    monkeypatch.setattr("rlpe.gui.run_tab.PipelineWorker", lambda *args, **kwargs: worker)

    assert tab._on_start() is True
    worker.start.assert_called_once_with()
    tab.deleteLater()


def test_api_migration_removes_legacy_keys_when_provider_exists(monkeypatch) -> None:
    import rlpe.llm_settings as llm_settings
    from rlpe.gui.api_tab import ApiTab

    monkeypatch.setattr(llm_settings, "list_providers", lambda: [object()])
    tab = SimpleNamespace(
        LEGACY_QSETTINGS_KEYS=ApiTab.LEGACY_QSETTINGS_KEYS,
        _qsettings_legacy_remove=MagicMock(),
        _qsettings_legacy_value=MagicMock(side_effect=AssertionError("legacy values not needed")),
        _log=MagicMock(),
    )

    ApiTab._migrate_legacy_qsettings(tab)

    tab._qsettings_legacy_remove.assert_called_once_with(ApiTab.LEGACY_QSETTINGS_KEYS)


def test_wait_for_thread_uses_one_bounded_wait_and_honors_result() -> None:
    from rlpe.gui.thread_lifecycle import wait_for_thread

    class OneShotThread:
        def __init__(self) -> None:
            self.calls: list[int] = []
            self.running = True

        def wait(self, timeout_ms: int) -> bool:
            self.calls.append(timeout_ms)
            self.running = False
            return True

        def isRunning(self) -> bool:
            return self.running

    thread = OneShotThread()

    assert wait_for_thread(thread, 30000) is True
    assert thread.calls == [30000]


def test_atexit_drain_never_reports_success_for_stuck_worker(monkeypatch) -> None:
    import rlpe.gui.thread_lifecycle as lifecycle

    class StuckWorker:
        def wait(self, timeout_ms: int) -> bool:
            return False

        def isRunning(self) -> bool:
            return True

    captured: list[int] = []
    monkeypatch.setattr(lifecycle, "_DETACHED", [StuckWorker()])
    monkeypatch.setattr(lifecycle, "_DRAIN_FROM_ATEXIT", False)
    monkeypatch.setattr(lifecycle, "_leave_without_teardown", lambda code: captured.append(code))

    lifecycle._atexit_drain()

    assert captured == [1]


class _FakeStatusLabel:
    def __init__(self) -> None:
        self._properties: dict[str, object] = {}
        self.text = ""

    def setProperty(self, key: str, value) -> None:
        self._properties[key] = value

    def property(self, key: str):
        return self._properties.get(key)

    def setText(self, text: str) -> None:
        self.text = text

    def style(self):
        return self

    def unpolish(self, widget) -> None:
        return None

    def polish(self, widget) -> None:
        return None


def _make_failed_run_tab(*, cancelled: bool | None):
    worker = None if cancelled is None else SimpleNamespace(was_cancelled=lambda: cancelled)
    return SimpleNamespace(
        _worker=worker,
        _current_job_id="job-1",
        _pending_outcome=None,
        _log=MagicMock(),
        job_failed=SimpleNamespace(emit=MagicMock()),
        _status_label=_FakeStatusLabel(),
    )


def test_run_tab_does_not_treat_cannot_cancel_text_as_cancellation() -> None:
    from rlpe.gui.run_tab import RunTab

    tab = _make_failed_run_tab(cancelled=False)

    RunTab._on_failed(tab, "无法取消: worker still running")

    assert tab._pending_outcome == "failed"
    assert tab._status_label.property("status") == "failed"


def test_run_tab_uses_worker_cancel_flag_even_when_text_is_unrelated() -> None:
    from rlpe.gui.run_tab import RunTab

    tab = _make_failed_run_tab(cancelled=True)

    RunTab._on_failed(tab, "worker stopped before writing output")

    assert tab._pending_outcome == "cancelled"
    assert tab._status_label.property("status") == "cancelled"


def test_i18n_fixture_restores_valid_listener_after_clear() -> None:
    from rlpe.gui import i18n, i18n_widgets
    from tests import conftest

    saved_registry = list(i18n._REGISTRY)
    saved_listeners = list(i18n._LISTENERS)
    saved_actions = list(i18n_widgets._MENU_ACTIONS)

    def baseline_listener(_lang: str) -> None:
        pass

    def transient_listener(_lang: str) -> None:
        pass

    try:
        i18n._REGISTRY[:] = []
        i18n._LISTENERS[:] = [baseline_listener]
        i18n_widgets._MENU_ACTIONS[:] = []

        cycle = conftest._isolate_i18n_state.__wrapped__()
        next(cycle)
        i18n._LISTENERS.clear()
        i18n._LISTENERS.append(transient_listener)
        with pytest.raises(StopIteration):
            next(cycle)

        assert baseline_listener in i18n._LISTENERS
        assert transient_listener not in i18n._LISTENERS
    finally:
        i18n._REGISTRY[:] = saved_registry
        i18n._LISTENERS[:] = saved_listeners
        i18n_widgets._MENU_ACTIONS[:] = saved_actions


def test_i18n_fixture_prunes_deleted_qt_objects_and_keeps_live_baseline() -> None:
    pytest.importorskip("PySide6.QtWidgets")
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QApplication, QWidget

    from rlpe.gui import i18n, i18n_widgets
    from tests import conftest

    app = QApplication.instance() or QApplication([])
    assert app is not None
    saved_registry = list(i18n._REGISTRY)
    saved_listeners = list(i18n._LISTENERS)
    saved_actions = list(i18n_widgets._MENU_ACTIONS)
    live_action = QAction("live", app)
    dead_action = QAction("dead", app)
    transient_action = QAction("transient", app)
    widget = QWidget()

    def live_listener(_lang: str) -> None:
        pass

    def make_dead_closure(target):
        def listener(_lang: str) -> None:
            target.objectName()

        return listener

    dead_closure = make_dead_closure(widget)
    dead_bound = widget.deleteLater
    try:
        i18n._REGISTRY[:] = []
        i18n._LISTENERS[:] = [live_listener]
        i18n_widgets._MENU_ACTIONS[:] = [(live_action, "live"), (dead_action, "dead")]

        cycle = conftest._isolate_i18n_state.__wrapped__()
        next(cycle)
        i18n._LISTENERS.remove(live_listener)
        i18n._LISTENERS.extend([dead_bound, dead_closure])
        i18n_widgets._MENU_ACTIONS.append((transient_action, "transient"))

        widget.deleteLater()
        dead_action.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        assert not shiboken6.isValid(widget)
        assert not shiboken6.isValid(dead_action)

        with pytest.raises(StopIteration):
            next(cycle)

        assert live_listener in i18n._LISTENERS
        assert all(fn is not dead_bound for fn in i18n._LISTENERS)
        assert dead_closure not in i18n._LISTENERS
        assert (live_action, "live") in i18n_widgets._MENU_ACTIONS
        assert all(item[0] is not dead_action for item in i18n_widgets._MENU_ACTIONS)
        assert all(item[0] is not transient_action for item in i18n_widgets._MENU_ACTIONS)
    finally:
        i18n._REGISTRY[:] = saved_registry
        i18n._LISTENERS[:] = saved_listeners
        i18n_widgets._MENU_ACTIONS[:] = saved_actions
        live_action.deleteLater()
        transient_action.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
