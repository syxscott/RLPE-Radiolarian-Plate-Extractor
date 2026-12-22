"""Disk behavior for JobsTab."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import i18n
from . import _compat
from .models import (
    JobRecord,
)


class _JobsDiskMixin:
    if TYPE_CHECKING:
        _ctx_actions: Any
        _jobs: Any
        _log: Any
        _qsettings: Any
        _table: Any
        _update_summary: Any
        add_or_update_job: Any

    def load_recent_jobs_from_disk(self) -> int:
        """Scan disk for completed jobs and populate ``_jobs``.

        Mirrors what the Web API does at startup (``_load_existing_jobs_from_disk``
        in ``api/app.py``): walks ``service_work/<job_id>/output/manifests/matches.jsonl``
        and ``work/output/manifests/matches.jsonl`` (CLI runs), and turns each
        ``matches.jsonl`` into a ``JobRecord(status=STATUS_DONE)`` with the rows
        loaded from disk.

        Before Phase 49, the GUI kept jobs purely in-memory in ``_jobs`` —
        restarting the GUI (or running an extraction via the CLI / web) made
        the results invisible until the user re-ran the same PDF inside the
        GUI session. This scan fixes that.

        Audit 2026-08-19 (B-15): the synchronous scan blocked the GUI
        thread for 3–10 s on a workstation with 150+ cached jobs. The
        function now does only the *fast* directory walk synchronously
        (typical <100 ms) and defers the JSONL parse to a
        :class:`_compat._DiskScanWorker` running on a ``QThread``. The
        ``returned count`` is the number of *candidate* jobs scheduled
        for the async path; the actual rows arrive via the worker's
        ``job_loaded`` signal. The GUI thread stays interactive.

        Returns the number of jobs scheduled for async load.

        2026-10-24 (frontend audit F5): an in-flight guard. Three
        callers reach this method (the startup scan, the Show-Hidden
        toggle and "Delete permanently"), and the startup scan can run
        for seconds with 150 cached jobs. Re-entering while a previous
        ``_compat._DiskScanWorker`` is still parsing overwrote
        ``self._disk_scan_worker`` — the running QThread lost its only
        Python reference, was destroyed mid-run, and aborted the
        process (``QThread: Destroyed while thread is still running``,
        0xC0000409 — the exact failure mode defects 2/15 of the
        2026-10-22 round were about). A busy scan now short-circuits:
        the caller's request is dropped with a log line rather than
        racing the previous scan.
        """
        existing = getattr(self, "_disk_scan_worker", None)
        if existing is not None:
            try:
                if existing.isRunning():
                    self._log.info(
                        "load_recent_jobs: a disk scan is already running; "
                        "skipping the re-scan request"
                    )
                    return 0
            except RuntimeError:
                # C++ object already deleted (finished + deleteLater
                # processed) — safe to start a fresh scan below.
                self._disk_scan_worker = None
        from ..constants import PROJECT_ROOT

        # Candidate roots: <root>/service_work/<job_id>/output/manifests/matches.jsonl
        # and the dev work/ directory at project root.
        pending: list[_compat._PendingDiskScan] = []
        service_work = PROJECT_ROOT / "service_work"
        if service_work.exists():
            for child in sorted(service_work.iterdir()):
                if child.is_dir():
                    mp = child / "output" / "manifests" / "matches.jsonl"
                    if mp.exists():
                        pending.append(
                            _compat._PendingDiskScan(
                                jid=child.name,
                                root=child,
                                matches_path=mp,
                                complete_flag=child / "output" / "manifests" / "complete.flag",
                            )
                        )
        # Also scan project root work/ for ad-hoc CLI runs.
        cli_work = PROJECT_ROOT / "work"
        if cli_work.exists() and cli_work.resolve() != service_work.resolve():
            import hashlib

            jid = (
                "cli_"
                + hashlib.md5(str(cli_work.resolve()).encode(), usedforsecurity=False).hexdigest()[
                    :12
                ]
            )
            mp = cli_work / "output" / "manifests" / "matches.jsonl"
            if mp.exists():
                pending.append(
                    _compat._PendingDiskScan(
                        jid=jid,
                        root=cli_work,
                        matches_path=mp,
                        complete_flag=cli_work / "output" / "manifests" / "complete.flag",
                    )
                )
        # Audit 2026-09-03 (user-reported, "Clear all" not sticky):
        # apply the soft-hide filter so jobs the operator hid via
        # "Clear all" stay hidden across restarts. ``show_hidden``
        # is the explicit override to peek back at them.
        from ..constants import (
            QS_KEY_HIDDEN_JOB_IDS as _QS_HIDDEN_SCAN,
        )

        raw_hidden = getattr(self, "_qsettings", None)
        show_hidden = getattr(self, "_show_hidden", False)
        if raw_hidden is None:
            # Test / bypass-init paths may not have wired up
            # ``_qsettings``. Treat that as the empty hidden set
            # so the disk scan still completes.
            hidden_set: set[str] = set()
            self._hidden_jids = hidden_set
            if not show_hidden:
                pending = [p for p in pending if p.jid not in hidden_set]
        else:
            raw_hidden = raw_hidden.value(_QS_HIDDEN_SCAN, [])
            if isinstance(raw_hidden, str) and raw_hidden:
                try:
                    import json as _json_h

                    hidden_set = {str(j) for j in _json_h.loads(raw_hidden) if j}
                except Exception:
                    hidden_set = set()
            elif isinstance(raw_hidden, list):
                hidden_set = {str(j) for j in raw_hidden if j}
            else:
                hidden_set = set()
            # Refresh the in-memory cache so subsequent ``Clear all``
            # operations see exactly what was on disk.
            self._hidden_jids = hidden_set
            # Filter: drop hidden unless operator opted into Show-Hidden.
            if not show_hidden:
                pending = [p for p in pending if p.jid not in hidden_set]
        # The PySide6 GUI writes to ``<pdf_dir>/<stem>/work/manifests/``
        # AND ``<last_export_dir>/<stem>_rlpe_out/work/output/`` —
        # neither of which the legacy service_work/ or project root
        # work/ scan would find. Without this, every PySide6 run
        # against a user-specified output_dir is invisible to the
        # Jobs tab until the operator re-opens the run inside the
        # same GUI session — exactly the "I ran it but the Results
        # tab is empty" failure mode reported on 2026-09-03.
        try:
            from PySide6.QtCore import QSettings

            from ..constants import (
                APP_AUTHOR,
                APP_NAME,
                QS_KEY_LAST_DIR,
                QS_KEY_LAST_EXPORT_DIR,
            )

            _qsettings = QSettings(APP_AUTHOR, APP_NAME)
            # Collect the set of PDF-side and export-side roots to
            # scan. We dedupe via a resolved path set so the same
            # subdir isn't loaded twice when last_pdf_dir and
            # last_export_dir coincide (common for ad-hoc tests).
            user_roots: set[Path] = set()
            for _key in (QS_KEY_LAST_DIR, QS_KEY_LAST_EXPORT_DIR):
                _raw = str(_qsettings.value(_key, "") or "").strip()
                if not _raw:
                    continue
                _p = Path(_raw)
                if _p.exists() and _p.is_dir():
                    user_roots.add(_p.resolve())
            # The PySide6 GUI writes single-PDF runs to
            # ``<last_pdf_dir>/<stem>/work/manifests/matches.jsonl``
            # so scan each immediate child of last_pdf_dir.
            # Batch runs write to
            # ``<last_export_dir>/<stem>_rlpe_out/work/output/manifests/matches.jsonl``
            # so scan each ``*_rlpe_out`` child of last_export_dir.
            # We also walk one level deeper (children of children)
            # so a paper staged in ``<last_pdf_dir>/<author>/<stem>/``
            # still gets picked up.
            for _root in user_roots:
                try:
                    _children = list(_root.iterdir())
                except OSError:
                    continue
                # Single-PDF outputs (<root>/<stem>/work/manifests/...)
                for _child in _children:
                    if not _child.is_dir():
                        continue
                    _mp = _child / "work" / "manifests" / "matches.jsonl"
                    if _mp.exists():
                        # Stable jid derived from the absolute path
                        # so re-running the same PDF twice produces the
                        # same jid (and the JobsTab dedupes rows).
                        import hashlib as _hl

                        _jid = (
                            "user_"
                            + _hl.md5(
                                str(_mp.resolve()).encode(), usedforsecurity=False
                            ).hexdigest()[:12]
                        )
                        pending.append(
                            _compat._PendingDiskScan(
                                jid=_jid,
                                root=_child,
                                matches_path=_mp,
                                complete_flag=_child / "work" / "manifests" / "complete.flag",
                            )
                        )
                    # Batch outputs (<root>/<stem>_rlpe_out/work/output/...)
                    _batch = _child / "work" / "output" / "manifests" / "matches.jsonl"
                    if _batch.exists():
                        import hashlib as _hl

                        _jid = (
                            "user_batch_"
                            + _hl.md5(
                                str(_batch.resolve()).encode(), usedforsecurity=False
                            ).hexdigest()[:12]
                        )
                        pending.append(
                            _compat._PendingDiskScan(
                                jid=_jid,
                                root=_child / "work",
                                matches_path=_batch,
                                complete_flag=_child
                                / "work"
                                / "output"
                                / "manifests"
                                / "complete.flag",
                            )
                        )
        except ImportError:
            # PySide6 not installed (running tests headless) — skip
            # the user-root scan rather than crash the test suite.
            pass

        if not pending:
            # Phase F-1 (B-3): emit scan_finished([]) so callers
            # awaiting the async load know the scan truly finished
            # with zero results (and not just "hasn't started yet").
            # We use ``QTimer.singleShot(0, ...)`` so the emit happens
            # after the current synchronous setup round returns,
            # matching the async-worker scheduling below.
            from PySide6.QtCore import QTimer

            QTimer.singleShot(
                0,
                lambda: self._emit_scan_signal("scan_finished", []),
            )
            return 0

        # Capture the worker on the instance so the QThread isn't
        # garbage-collected mid-flight (a known PySide6 footgun).
        worker = _compat._DiskScanWorker(pending)
        self._disk_scan_worker = worker

        def _on_job(job: JobRecord) -> None:
            try:
                self.add_or_update_job(job)
            except Exception as exc:
                log = getattr(self, "_log", None)
                if log is not None:
                    log.warning(
                        "load_recent_jobs: add_or_update_job failed for %s: %s",
                        job.job_id,
                        exc,
                    )

        def _on_completed(records: list[JobRecord]) -> None:
            # Re-show the welcome state now that the async load is in.
            try:
                self._update_summary()
            except Exception:
                pass
            # Phase F-1 (B-3): forward the worker's completion
            # notification to the public ``scan_finished`` signal so
            # external callers (MainWindow auto-open-on-startup,
            # tests) can await the real loaded set.
            self._emit_scan_signal("scan_finished", records)

        def _on_failed(reason: str) -> None:
            log = getattr(self, "_log", None)
            if log is not None:
                log.warning(
                    "load_recent_jobs: async scan failed: %s",
                    reason,
                )
            self._emit_scan_signal("scan_failed", reason)

        worker.job_loaded.connect(_on_job)
        worker.completed.connect(_on_completed)
        worker.failed.connect(_on_failed)
        worker.finished.connect(worker.deleteLater)
        # Audit 2026-08-19 (B-15): kick the worker off via a 0-delay
        # timer so the caller (MainWindow.__init__) finishes its own
        # setup round before the thread starts issuing signals.
        worker.start()

        return len(pending)

    def _emit_scan_signal(self, name: str, payload: Any) -> None:
        """Emit a scan signal without letting a dead widget abort the loop.

        The disk scan is asynchronous: the tab can be closed (or torn
        down) between the synchronous directory walk and the queued
        callback. Emitting a signal on a deleted Qt object raises
        ``RuntimeError: Signal source has been deleted`` INSIDE the Qt
        event loop, and that exception propagates straight out of
        ``QApplication.processEvents()`` — taking unrelated GUI work
        (and, in the test-suite, the next test) down with it. The scan
        result is advisory once the widget is gone, so the failure is
        swallowed here on purpose.
        """
        try:
            getattr(self, name).emit(payload)
        except RuntimeError:
            pass

    def _load_hidden_jids(self) -> set[str]:
        """Read ``io/hidden_job_ids`` from QSettings as a set of
        strings. ``QSettings.value`` returns whatever type the
        underlying engine stored — for ``list[str]`` keys that
        round-trip is fine on Linux/macOS but Windows REG_SZ
        stores them as ``str`` (a JSON-encoded list). Handle both.
        """
        from ..constants import QS_KEY_HIDDEN_JOB_IDS as _K

        raw = self._qsettings.value(_K, [])
        if raw is None or raw == "":
            return set()
        if isinstance(raw, str):
            try:
                import json as _json

                parsed = _json.loads(raw)
            except Exception:
                parsed = []
        else:
            parsed = list(raw)
        return {str(j) for j in parsed if j}

    def _save_hidden_jids(self, hidden: set[str]) -> None:
        """Persist hidden_jids as a JSON-encoded list so QSettings's
        REG_SZ backend (Windows) round-trips correctly. ``list[str]``
        also round-trips on Linux/macOS so we use the same format
        everywhere.
        """
        import json as _json

        from ..constants import QS_KEY_HIDDEN_JOB_IDS as _K

        self._qsettings.setValue(_K, _json.dumps(sorted(hidden), ensure_ascii=False))

    def _on_show_hidden_toggled(self, checked: bool) -> None:
        """Show / hide the rows the operator previously soft-deleted
        via ``Clear all``. The toggle persists across restarts so
        the operator doesn't have to re-enable it every session.

        audit 2026-10-22 (defect 6): the disk scan is ADD-ONLY — a
        hit calls ``add_or_update_job`` and never deletes a row that
        is already in the table. Un-checking the toggle therefore only
        re-ran the scan, so the previously-shown hidden jobs STAYED
        visible: the operator could reveal hidden jobs but never hide
        them again. Un-checking now reverse-filters the hidden jobs
        back out of the table (and out of ``_jobs``, so the
        ``len(_jobs) == rowCount()`` invariant keeps holding).
        """
        from ..constants import QS_KEY_SHOW_HIDDEN_JOBS as _K

        self._show_hidden = bool(checked)
        self._qsettings.setValue(_K, "1" if checked else "0")
        # Re-run the disk scan which now applies the ``show_hidden``
        # flag (the scan itself skips the hidden ids when the flag is
        # off, so the async pass cannot resurrect them).
        self.load_recent_jobs_from_disk()
        if not checked:
            self._remove_hidden_jobs_from_view()

    def _remove_hidden_jobs_from_view(self) -> None:
        """Drop every soft-hidden job from the table and ``_jobs``.

        Reverses the effect of "Show hidden": the jobs listed in
        ``QS_KEY_HIDDEN_JOB_IDS`` are removed from the visible table
        again. Rows are removed bottom-to-top so the row indices stay
        valid while removing.
        """
        hidden = set(getattr(self, "_hidden_jids", set()) or set())
        if not hidden:
            return
        rows_to_remove: list[int] = []
        for r in range(self._table.rowCount()):
            item = self._table.item(r, 0)
            if item is not None and item.text() in hidden:
                rows_to_remove.append(r)
        for r in sorted(rows_to_remove, reverse=True):
            self._table.removeRow(r)
        for jid in list(self._jobs.keys()):
            if jid in hidden:
                self._jobs.pop(jid, None)
        self._ctx_actions.clear()
        self._update_summary()

    def _delete_permanently(self) -> None:
        """Wipe the on-disk data for ALL jobs currently in
        ``self._jobs`` (visible ones — hidden ones are filtered
        out by the soft-hide filter). Confirmation dialog
        prevents the one-click data loss the audit identified as
        a Phase 49 audit-blocking risk.
        """
        if not self._jobs:
            return
        n = len(self._jobs)
        msg = i18n._tr("jobstab.delete_permanently_confirm").format(n=n)
        # Audit 2026-08-19 (F-1): keep the confirm dialog
        # buttons in English even when the rest of the UI is
        # Chinese, because the destructive action labels are
        # muscle-memory for power users. (The dialog text itself
        # is still i18n'd.)
        confirm = _compat.QMessageBox.question(
            self,
            i18n._tr("jobstab.delete_permanently"),
            msg,
            _compat.QMessageBox.Yes | _compat.QMessageBox.No,
            _compat.QMessageBox.No,
        )
        if confirm != _compat.QMessageBox.Yes:
            return
        # Walk every visible job's root dir and shutil.rmtree it.
        # We use ``root`` from the disk-scan record when available,
        # else fall back to ``service_work/<jid>/``.
        deleted_jids: list[str] = []
        unresolved_jids: list[str] = []

        for jid, job in list(self._jobs.items()):
            target = self._resolve_job_disk_root(jid, job)
            if target is None:
                unresolved_jids.append(jid)
                continue
            try:
                import shutil

                if target.exists():
                    shutil.rmtree(target)
                deleted_jids.append(jid)
            except Exception as exc:  # pragma: no cover - defensive
                import logging as _logging

                _logging.getLogger("rlpe.gui.jobs_tab").warning(
                    "permanent delete failed for %s (%s): %s",
                    jid,
                    target,
                    exc,
                )
        # audit 2026-10-22 (defect 5): log the jobs whose on-disk
        # root could not be located. Without this the confirmation
        # dialog promised "N jobs" while the disk kept every file —
        # the operator had no way to tell that nothing was deleted.
        if unresolved_jids:
            self._log.warning(
                "permanent delete: could not locate the on-disk root of %d job(s): %s",
                len(unresolved_jids),
                ", ".join(unresolved_jids),
            )
        # Refresh in-memory + re-scan
        # audit 2026-10-24 (frontend audit F12): ``setRowCount(0)``
        # below clears EVERY table row, so the jobs whose on-disk root
        # could not be resolved must leave ``_jobs`` as well — leaving
        # them behind broke the ``len(_jobs) == rowCount()`` invariant
        # and the "N jobs" summary kept counting invisible rows.
        for jid in (*deleted_jids, *unresolved_jids):
            self._jobs.pop(jid, None)
        self._ctx_actions.clear()
        self._table.setRowCount(0)
        self.load_recent_jobs_from_disk()

    def _resolve_job_disk_root(self, jid: str, job: JobRecord | None) -> Path | None:
        """Best-effort: where on disk does this job's data live?

        We support these layouts:

          1. Web server jobs: ``service_work/<jid>/``
          2. PySide6 GUI runs (single PDF + batch): the directory the
             pipeline actually wrote to. ``JobRecord.output_dir`` is
             ``<out_path>/work`` (single run) or ``<out_path>/work/
             output`` (batch), so its PARENT is the run root we want
             to wipe.
          3. Disk-scanned jobs (``user_<md5>`` / ``user_batch_<md5>``):
             ``job.settings`` is EMPTY for these (the scanner does not
             know the run settings), but ``job.output_dir`` is
             ``<root>/output`` → the parent is the scan root.
          4. Legacy / settings-driven layouts: ``<pdf_dir>/<jid>`` and
             ``<pdf_dir>/<stem>`` where ``<stem>`` is the jid without
             the ``-HHMMSS`` suffix the Run tab appends, plus
             ``<export_dir>/<stem>_rlpe_out``.

        audit 2026-10-22 (defect 5): the previous implementation only
        knew layouts 1 and a broken variant of 4 — it looked for
        ``Path(settings["last_pdf_dir"]) / jid``, but the GUI's job id
        is ``<stem>-HHMMSS`` (so that path never existed) and
        ``collect_settings()`` does not even carry ``last_pdf_dir``.
        Disk-scanned jobs were skipped outright because their
        ``settings`` dict is empty. Net effect: "Delete permanently…"
        confirmed "N jobs" and deleted NOTHING.
        """
        from ..constants import PROJECT_ROOT as _PR

        sw = _PR / "service_work" / jid
        if sw.exists():
            return sw

        if job is not None:
            # (2) + (3): the JobRecord knows exactly where the
            # pipeline wrote. We deliberately delete the pipeline's own
            # ``work/`` directory — NOT the parent of it — because the
            # parent is the directory the OPERATOR picked in the Run
            # tab (it can be any folder on disk, e.g. their Documents
            # folder) and wiping that would destroy unrelated files.
            out_dir = str(getattr(job, "output_dir", "") or "").strip()
            if out_dir:
                out_path = Path(out_dir)
                if out_path.name == "work":
                    # GUI single run: output_dir == <out_path>/work
                    root = out_path
                elif out_path.name == "output":
                    # GUI batch  : <out_path>/work/output
                    # disk scan  : <scan_root>/output  (synthetic —
                    #               the real data sits in
                    #               <scan_root>/work)
                    candidate = out_path.parent / "work"
                    root = candidate if candidate.exists() else out_path.parent
                else:
                    root = None
                if root is not None and self._is_safe_delete_root(root):
                    return root

            # (4): settings-driven layouts. ``settings`` is empty for
            # disk-scanned jobs, hence the ``or {}`` guard.
            settings = getattr(job, "settings", None) or {}
            pdf_dir = str(settings.get("last_pdf_dir") or "").strip()
            if pdf_dir:
                stem = self._strip_run_suffix(jid)
                for candidate in (Path(pdf_dir) / jid, Path(pdf_dir) / stem):
                    if self._is_safe_delete_root(candidate):
                        return candidate
            export_dir = str(settings.get("last_export_dir") or "").strip()
            if export_dir:
                stem = self._strip_run_suffix(jid)
                candidate = Path(export_dir) / f"{stem}_rlpe_out"
                if self._is_safe_delete_root(candidate):
                    return candidate

        # (4b): fall back to the persisted "last used" directories —
        # they are in QSettings, not in ``job.settings``.
        try:
            from PySide6.QtCore import QSettings

            from ..constants import (
                APP_AUTHOR,
                APP_NAME,
                QS_KEY_LAST_DIR,
                QS_KEY_LAST_EXPORT_DIR,
            )

            qs = QSettings(APP_AUTHOR, APP_NAME)
            stem = self._strip_run_suffix(jid)
            for key, suffix in ((QS_KEY_LAST_DIR, ""), (QS_KEY_LAST_EXPORT_DIR, "_rlpe_out")):
                raw = str(qs.value(key, "") or "").strip()
                if not raw:
                    continue
                name = f"{stem}{suffix}" if suffix else stem
                candidate = Path(raw) / name
                if self._is_safe_delete_root(candidate):
                    return candidate
        except Exception as exc:  # pragma: no cover - defensive
            self._log.debug("resolve_job_disk_root: QSettings lookup failed: %s", exc)
        return None

    @staticmethod
    def _strip_run_suffix(jid: str) -> str:
        """Strip the ``-HHMMSS`` suffix the Run tab appends to a job id.

        ``RunTab._make_job_id`` builds ``<pdf-stem>-<HHMMSS>`` while the
        on-disk directory is named after the plain PDF stem, so the
        directory lookup has to drop the timestamp suffix.
        """
        head, sep, tail = jid.rpartition("-")
        if sep and len(tail) == 6 and tail.isdigit():
            return head
        return jid

    @staticmethod
    def _is_safe_delete_root(path: Path) -> bool:
        """Guard the destructive "Delete permanently" path.

        The candidate must be an existing directory that is NOT a
        filesystem / drive root — wiping ``C:\\`` because a job's
        ``output_dir`` was empty would be catastrophic.
        """
        try:
            if not path.exists() or not path.is_dir():
                return False
            resolved = path.resolve()
        except OSError:
            return False
        anchor = Path(resolved.anchor) if resolved.anchor else None
        if anchor is not None and resolved == anchor:
            return False
        # Also refuse the user's home directory itself.
        try:
            if resolved == Path.home().resolve():
                return False
        except OSError:
            pass
        return True
