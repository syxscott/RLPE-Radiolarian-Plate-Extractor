"""Verification behavior for ResultsTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QMessageBox,
)

from .. import i18n
from ..constants import (
    DEFAULT_API_URL,
)
from . import _compat
from .helpers import (
    _validate_api_url,
)


class _ResultsVerificationMixin:
    if TYPE_CHECKING:
        _all_rows: Any
        _filtered_rows: Any
        _log: Any
        _render_detail: Any
        _set_status: Any
        _table: Any

    def _set_api_url(self, url: str) -> bool:
        """Validate ``url`` and persist to QSettings on success.

        Audit 2026-08-20 (M-5). This is the single write path for
        ``io/api_url`` so any future caller (Settings tab, command-line
        flag, etc.) can update the override safely:

        * ``file:///...``, ``javascript:...``, ``data:...`` and
          missing-scheme URLs are rejected at the door.
        * Loopback hosts (``localhost`` / ``127.0.0.1`` / ``0.0.0.0``
          / ``::1``) are rejected when ``allow_local=False`` (the
          default) because a hostile override would otherwise be
          able to redirect the POST to the operator's machine. The
          dev default uses :data:`constants.DEFAULT_API_URL` which
          is itself loopback — that's fine because the default
          bypasses QSettings entirely.
        * On rejection the QSettings key is left untouched, the
          status bar surfaces a translated error, and the bearer
          token is never logged.

        Returns ``True`` iff the URL was accepted and persisted.
        """
        validated = _validate_api_url(url)
        if validated is None:
            self._log.warning("ResultsTab._set_api_url rejected %r (M-5)", url)
            self._set_status(
                i18n._tr(
                    "restab.api_url.invalid",
                    "Invalid API URL; using default",
                )
            )
            return False
        try:
            from PySide6.QtCore import QSettings

            from ..constants import APP_AUTHOR, APP_NAME, QS_KEY_API_URL

            settings = QSettings(APP_AUTHOR, APP_NAME)
            settings.setValue(QS_KEY_API_URL, validated)
        except Exception as exc:
            self._log.warning(
                "ResultsTab._set_api_url could not persist %r: %s",
                validated,
                exc,
            )
            return False
        return True

    def _flip_image_verified(self, verified: bool) -> None:
        """POST the selected row's identity to /review/correction.

        The endpoint (:func:`api.app.submit_correction`) flips
        ``PanelRecord.image_verified`` on every (paper_id, figure_id,
        panel_path) tuple in the API's ``RESULT_CACHE`` AND appends a
        corrections.jsonl row for replay. After a successful POST we
        update the in-memory row in ``self._all_rows`` /
        ``self._filtered_rows`` so the detail panel + table row
        reflect the new state without needing a full reload.

        Audit 2026-08-19 (B-14): the POST used to run SYNCHRONOUSLY on
        the GUI thread, blocking the event loop for up to the full
        request timeout (10 s). We now spin up a
        :class:`_compat._FlipVerifiedWorker` ``QThread`` to do the POST off
        the main thread and emit success / failure back to the GUI
        via Qt signals. The triggering button is disabled while the
        request is in flight so the operator can never double-fire a
        flip.

        Errors are surfaced via ``QMessageBox.warning``; we never
        crash the GUI on a network failure.
        """
        # Pull the currently selected row's identity triple. Without
        # at least one selected row the action is a no-op so the
        # button never accidentally flips an unrelated panel.
        items = self._table.selectedItems()
        if not items:
            QMessageBox.information(
                self,
                i18n._tr("restab.detail.mark_verified"),
                i18n._tr("restab.detail.verify_failed").format(
                    error=i18n._tr("restab.detail.no_selection"),
                ),
            )
            return
        # audit 2026-10-24 (frontend audit F4): the row dict is stored
        # via setData(Qt.UserRole, row) ONLY on the column-0 item (see
        # ``_do_refresh_view``), and ``selectedItems()`` does not
        # guarantee column order — the same defect class the
        # 2026-10-22 defect-4 fix addressed in ``_on_row_selected``.
        # Pick the column-0 item explicitly so a reordered items list
        # cannot turn the flip into a spurious "missing paper_id".
        item = next((i for i in items if i.column() == 0), items[0])
        row = item.data(Qt.UserRole) or {}
        paper_id = row.get("paper_id")
        figure_id = row.get("figure_id")
        # The API matches on the trailing path component of
        # panel_path, so the basename is sufficient and avoids
        # any platform-specific absolute-path mismatch.
        panel_path = row.get("panel_path") or ""
        if not (paper_id and figure_id):
            QMessageBox.warning(
                self,
                i18n._tr("restab.detail.mark_verified"),
                i18n._tr("restab.detail.verify_failed").format(
                    error="missing paper_id / figure_id on the selected row",
                ),
            )
            return

        # Resolve the API URL. We honour a QSettings override at
        # ``io/api_url`` (settable from the Settings tab) and fall
        # back to the local-loopback default. Using QSettings keeps
        # operators on a remote API box happy without us needing to
        # add a new GUI tab.
        #
        # Audit 2026-08-20 (M-5): validate the URL via
        # :func:`_validate_api_url` before using it. The previous
        # code accepted any string from QSettings, so a hostile /
        # corrupt override (``file:///etc/passwd``,
        # ``javascript:...``, etc.) could redirect the POST and
        # leak the request body. On rejection we fall back to the
        # default and surface a status-bar warning so the operator
        # can fix the override.
        api_url = DEFAULT_API_URL
        try:
            from PySide6.QtCore import QSettings

            from ..constants import APP_AUTHOR, APP_NAME, QS_KEY_API_URL

            settings = QSettings(APP_AUTHOR, APP_NAME)
            v = settings.value(QS_KEY_API_URL, DEFAULT_API_URL)
            if isinstance(v, str) and v.strip():
                validated = _validate_api_url(v, allow_local=True)
                if validated is not None:
                    api_url = validated
                else:
                    self._log.warning(
                        "ignoring invalid API URL override %r (M-5); falling back to %s",
                        v,
                        DEFAULT_API_URL,
                    )
                    self._set_status(
                        i18n._tr(
                            "restab.api_url.invalid",
                            "Invalid API URL; using default",
                        )
                    )
        except Exception:
            pass
        endpoint = f"{api_url.rstrip('/')}/review/correction"

        payload = {
            "paper_id": str(paper_id),
            "figure_id": str(figure_id),
            "panel_path": panel_path or None,
            "image_verified": bool(verified),
        }

        # Audit 2026-08-19 (B-14): disable the mark-verified buttons
        # while the worker is in flight so the operator can never
        # double-click a flip, and the UI stays responsive.
        for btn in (
            getattr(self, "_mark_verified_btn", None),
            getattr(self, "_mark_unverified_btn", None),
        ):
            if btn is not None:
                try:
                    btn.setEnabled(False)
                except Exception:
                    pass

        # Capture the worker on the instance so the QThread isn't
        # garbage-collected mid-flight (a known PySide6 footgun).
        worker = _compat._FlipVerifiedWorker(endpoint, payload)
        self._flip_worker = worker

        def _on_success(_ok: bool) -> None:
            # Mutate the in-memory rows so the table + detail panel
            # refresh without a full reload.
            n = 0
            for r in self._all_rows:
                if (
                    r.get("paper_id") == paper_id
                    and r.get("figure_id") == figure_id
                    and (not panel_path or r.get("panel_path") == panel_path)
                ):
                    r["image_verified"] = bool(verified)
                    n += 1
            for r in self._filtered_rows:
                if (
                    r.get("paper_id") == paper_id
                    and r.get("figure_id") == figure_id
                    and (not panel_path or r.get("panel_path") == panel_path)
                ):
                    r["image_verified"] = bool(verified)
            # Re-render the detail panel so the badge updates.
            try:
                self._render_detail(row)
            except Exception:
                pass
            state_label = (
                i18n._tr("restab.detail.image_verified")
                if verified
                else i18n._tr("restab.detail.image_unverified")
            )
            self._set_status(
                i18n._tr("restab.detail.verify_success").format(
                    n=n,
                    state=state_label,
                )
            )
            self._re_enable_flip_buttons()

        def _on_error(msg: str) -> None:
            self._log.error("image_verified flip failed: %s", msg, exc_info=True)
            QMessageBox.warning(
                self,
                i18n._tr("restab.detail.mark_verified"),
                i18n._tr("restab.detail.verify_failed").format(
                    error=msg,
                ),
            )
            self._re_enable_flip_buttons()

        worker.finished_with_success.connect(_on_success)
        worker.error.connect(_on_error)
        # Make sure the worker is released once it finishes.
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _re_enable_flip_buttons(self) -> None:
        """Re-enable the mark-verified buttons after a flip completes.

        Audit 2026-08-19 (B-14): helper extracted from the worker
        callbacks so success / failure paths agree on the re-enable
        policy. Failures (network errors) must also re-enable so the
        operator can retry.
        """
        for btn in (
            getattr(self, "_mark_verified_btn", None),
            getattr(self, "_mark_unverified_btn", None),
        ):
            if btn is not None:
                try:
                    btn.setEnabled(True)
                except Exception:
                    pass
