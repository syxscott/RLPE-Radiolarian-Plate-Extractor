"""Export behavior for ResultsTab.

Exports — Audit 2026-08-19 (M-15) initialised this section with
the minimum viable log-and-warn patch. Audit 2026-08-19 (Phase
5A, M-15) supersedes that with the proper QThread worker rewrite
(mirroring B-14 ``_FlipVerifiedWorker``). See ``_ExportWorker``
below and ``_run_export_worker`` for the async path.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
)

from .. import i18n
from . import _compat


class _ResultsExportMixin:
    if TYPE_CHECKING:
        _current_job_dir: Any
        _current_job_id: Any
        _extract_column: Any
        _filtered_rows: Any
        _log: Any
        _set_status: Any

    def _export_xlsx(self) -> None:
        if not self._filtered_rows:
            QMessageBox.information(
                self,
                i18n._tr("restab.export.xlsx"),
                i18n._tr("jobstab.export.no_rows"),
            )
            return
        default_path = str(
            Path(self._current_job_dir or ".") / f"{self._current_job_id or 'results'}.xlsx"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("restab.export.xlsx_title"),
            default_path,
            "Excel files (*.xlsx)",
        )
        if not path:
            return
        try:
            run_output = self._build_run_output()
            self._run_export_worker("xlsx", run_output, path)
        except Exception as exc:
            # Defensive net: if worker construction / dispatch fails
            # synchronously (e.g. unknown fmt from a future refactor),
            # we still want the operator to see a stack trace in the
            # troubleshooting log. The async path's failure is
            # handled separately in ``_run_export_worker._on_error``.
            self._log.error(
                "Export failed (xlsx → %s): %s",
                path,
                exc,
                exc_info=True,
            )

    def _export_json(self) -> None:
        if not self._filtered_rows:
            QMessageBox.information(
                self, i18n._tr("restab.export.json"), i18n._tr("jobstab.export.no_rows")
            )
            return
        default_path = str(
            Path(self._current_job_dir or ".") / f"{self._current_job_id or 'results'}.json"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("restab.export.json_title"),
            default_path,
            "JSON files (*.json)",
        )
        if not path:
            return
        try:
            run_output = self._build_run_output()
            self._run_export_worker("json", run_output, path)
        except Exception as exc:
            self._log.error(
                "Export failed (json → %s): %s",
                path,
                exc,
                exc_info=True,
            )

    def _export_csv(self) -> None:
        if not self._filtered_rows:
            QMessageBox.information(
                self, i18n._tr("restab.export.csv"), i18n._tr("jobstab.export.no_rows")
            )
            return
        default_path = str(
            Path(self._current_job_dir or ".") / f"{self._current_job_id or 'results'}.csv"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("restab.export.csv_title"),
            default_path,
            "CSV files (*.csv)",
        )
        if not path:
            return
        # Audit 2026-08-19 (Phase 5A, M-15): snapshot the row list
        # before handing it off to the worker. The worker can't safely
        # call ``_extract_column`` on the live ``self._filtered_rows``
        # because the GUI thread may mutate the list as the operator
        # edits the search / filter box. We snapshot the *visible*
        # column values into a plain list of dicts so the worker is
        # decoupled from any subsequent GUI mutations.
        #
        # We also do the Phase 63 Plan 6.5 / 6.8 / 6.10 sanitisation
        # HERE (formula-injection, NaN/Inf, ``_csv_cell`` wrapper) so
        # the worker only does the disk IO. The sanitiser code path
        # stays in the slot — Phase 63's source-guard tests on
        # ``_export_csv`` keep passing without the worker re-implementing
        # the sanitiser.
        from math import isinf, isnan

        from ...export import _csv_cell
        from ...exporters.analysis import _sanitise_csv_cell
        from ..constants import RESULT_COLUMNS

        column_keys = [c.key for c in RESULT_COLUMNS]
        snapshot: list[dict[str, Any]] = []
        for r in self._filtered_rows:
            out: dict[str, Any] = {}
            for k in column_keys:
                v = self._extract_column(r, k)
                # NaN/Inf → empty string first (Phase 63 Plan 6.8)
                if isinstance(v, float) and (isnan(v) or isinf(v)):
                    v = ""
                # Then formula-injection sanitisation (Phase 63 Plan 6.5)
                v = _csv_cell(_sanitise_csv_cell(v))
                out[k] = v
            snapshot.append(out)
        # Worker writes the file with utf-8-sig BOM (Phase 63 Plan 6.10).
        # The sanitised snapshot above is already safe to write.
        try:
            run_output = self._build_run_output()
            self._run_export_worker(
                "csv",
                run_output,
                path,
                rows=snapshot,
                use_utf8_sig=True,
            )
        except Exception as exc:
            self._log.error(
                "Export failed (csv → %s): %s",
                path,
                exc,
                exc_info=True,
            )

    def _export_dwca(self) -> None:
        if not self._filtered_rows:
            QMessageBox.information(
                self, i18n._tr("restab.export.dwca"), i18n._tr("jobstab.export.no_rows")
            )
            return
        default_path = str(
            Path(self._current_job_dir or ".") / f"{self._current_job_id or 'results'}.zip"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            i18n._tr("restab.export.dwca_title"),
            default_path,
            "Zip files (*.zip)",
        )
        if not path:
            return
        try:
            run_output = self._build_run_output()
            self._run_export_worker("dwca", run_output, path)
        except Exception as exc:
            self._log.error(
                "Export failed (dwca → %s): %s",
                path,
                exc,
                exc_info=True,
            )

    def _run_export_worker(
        self,
        fmt: str,
        run_output: dict[str, Any],
        path: str,
        rows: list[dict[str, Any]] | None = None,
        use_utf8_sig: bool = False,
    ) -> None:
        """Spin up an :class:`_compat._ExportWorker` for ``fmt`` and wire it up.

        The ``fmt`` argument picks one of ``"xlsx"``, ``"json"``,
        ``"csv"`` or ``"dwca"``. ``run_output`` is the snapshot of
        :meth:`_build_run_output` taken on the GUI thread (so the
        worker doesn't race with subsequent filter edits). ``rows`` is
        optional; only the CSV export uses it (the worker reads
        ``r.get(k, "")`` directly, so the GUI thread pre-extracts the
        column values into a plain dict for each row). ``use_utf8_sig``
        is the Phase 63 Plan 6.10 BOM flag — CSV passes it as
        ``True``, other formats pass ``False``.

        Audit 2026-08-19 (Phase 5A, M-15): the export buttons are
        disabled while the worker is in flight (double-click guard,
        same idea as B-14 mark-verified) and re-enabled from a
        single helper so success / failure paths agree.
        """
        if rows is None:
            rows = self._filtered_rows
        worker = _compat._ExportWorker(fmt, run_output, path, rows, use_utf8_sig=use_utf8_sig)
        # Capture the worker on the instance so the QThread isn't
        # garbage-collected mid-flight (a known PySide6 footgun).
        self._export_worker = worker

        # Disable every export button so a single click can't kick
        # off two concurrent writers to the same destination path.
        self._disable_export_buttons()

        def _on_success(saved_path: str) -> None:
            self._re_enable_export_buttons()
            # Friendly status message — match the previous sync
            # implementation's wording so the user's muscle memory
            # still works.
            count = len(self._filtered_rows)
            basename = Path(saved_path).name
            if fmt == "xlsx":
                self._set_status(
                    i18n._tr("jobstab.export.saved").format(count=count, path=basename)
                )
            else:
                self._set_status(i18n._tr("jobstab.export.saved_short").format(path=basename))

        def _on_error(msg: str) -> None:
            self._re_enable_export_buttons()
            # Audit 2026-08-19 (Phase 5A, M-15): log the failure at
            # ERROR with exc_info-style detail so a missing module or
            # disk-full still shows up in the troubleshooting log.
            # The worker already formatted the exception as
            # ``{Type}: {msg}``; we keep it as-is for the log but
            # also surface a popup so the operator knows immediately.
            self._log.error(
                "Export failed (%s → %s): %s",
                fmt,
                path,
                msg,
            )
            label_key = f"restab.export.{fmt}"
            QMessageBox.warning(
                self,
                i18n._tr(label_key),
                i18n._tr("jobstab.export.failed").format(error=msg),
            )

        worker.finished_with_success.connect(_on_success)
        worker.error.connect(_on_error)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _disable_export_buttons(self) -> None:
        """Disable every export button while a worker is in flight.

        Audit 2026-08-19 (Phase 5A, M-15): extracted helper so the
        success and error callbacks agree on the disable / re-enable
        policy. Failures re-enable so the operator can retry; the
        success path re-enables so the next export works immediately.
        """
        for attr in (
            "_btn_export_xlsx",
            "_btn_export_json",
            "_btn_export_csv",
            "_btn_export_dwca",
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                try:
                    btn.setEnabled(False)
                except Exception:
                    pass

    def _re_enable_export_buttons(self) -> None:
        """Re-enable the export buttons after a worker finishes.

        Audit 2026-08-19 (Phase 5A, M-15): companion to
        :meth:`_disable_export_buttons`. Called from both the success
        and error callbacks so a network / IO failure still leaves the
        buttons clickable for the next attempt.
        """
        for attr in (
            "_btn_export_xlsx",
            "_btn_export_json",
            "_btn_export_csv",
            "_btn_export_dwca",
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                try:
                    btn.setEnabled(True)
                except Exception:
                    pass

    def _build_run_output(self) -> dict[str, Any]:
        panels = self._filtered_rows
        return {
            "schema_version": "1.0.0",
            "provenance": {"job_id": self._current_job_id, "source": "rlpe-gui"},
            "papers": [],
            "figures": [],
            "panels": panels,
            "taxa": [],
            "samples": [],
            "geology_contexts": [
                g for r in panels for g in ((r.get("metadata") or {}).get("geology_links") or [])
            ],
            "localities": [
                {"country": g.get("country"), "locality": g.get("locality")}
                for r in panels
                for g in ((r.get("metadata") or {}).get("geology_links") or [])
                if g.get("country") or g.get("locality")
            ],
            "paleo_coordinates": [],
            "warnings": [],
        }
