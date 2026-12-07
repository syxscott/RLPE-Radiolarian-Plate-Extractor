"""API 配置 tab (F18) — multi-provider LLM API presets.

The cc-switch model inside the desktop GUI: save several named
Anthropic-compatible provider presets (MiniMax / DeepSeek / Kimi /
...) and switch the active one at any time. Presets live in the shared
``~/.rlpe/llm_api.json`` (see :mod:`rlpe.llm_settings`) so the Web UI
and the CLI resolve the same active configuration.

The raw API key is never displayed after it is saved — the list shows
only that a key exists; an empty key field on save means "keep the
stored key".
"""

from __future__ import annotations

import threading
from typing import Any, NamedTuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from .i18n import _tr
from .i18n_widgets import tr_button, tr_checkbox, tr_groupbox, tr_label
from .styles import SPACE_L, SPACE_M, SPACE_S
from .utils import get_gui_logger


class _TestTarget(NamedTuple):
    """Which preset a connection test targets.

    ``label`` is the already-translated line shown in the result
    dialog ("Preset: <name>" / "Active preset: <name>" / ...) so the
    user can see WHICH preset was actually pinged.
    """

    label: str
    api_key: str
    base_url: str
    model: str


class ApiTab(QWidget):
    """Provider preset management — the GUI half of the F18 feature."""

    # audit 2026-10-15: ``providers_changed`` was REMOVED. It was
    # declared with the intent "other tabs may refresh", but no tab
    # ever connected to it, and — verified in the same audit — no
    # consumer *needs* it: the resolver chain
    # (llm_backends.resolve_llm_api_key -> llm_settings.
    # load_llm_settings -> _load_v2 -> _read_raw) re-reads
    # ~/.rlpe/llm_api.json on every call with no caching layer, so a
    # preset switch/delete is picked up by the next pipeline run
    # automatically. If a future UI element needs a change hook, add
    # it together with the receiver (never a receiver-less signal).
    #
    # Emitted by the connection-test worker thread; queued into the GUI
    # thread so the QMessageBox calls stay on the main thread.
    _test_finished = Signal(dict, str)

    # Legacy (pre-F18) QSettings keys. They are migrated into the
    # presets file once and then deleted — see
    # :meth:`_migrate_legacy_qsettings`.
    LEGACY_QSETTINGS_KEYS = (
        "MiniMax_api_key",
        "llm_api_key",
        "m3_model",
        "llm_model",
        "llm_base_url",
    )

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._editing_id: str | None = None  # None = form creates a new preset
        # Label of the preset the running connection test targets
        # (shown in the result dialog).
        self._test_target_label: str = ""
        self._log = get_gui_logger()
        self._build_ui()
        self._migrate_legacy_qsettings()
        self._reload()

    def _migrate_legacy_qsettings(self) -> None:
        """One-time migration: pre-F18 GUI versions stored the provider
        key/model in QSettings ("MiniMax_api_key" / "llm_api_key" /
        "m3_model" / "llm_model"). If the presets file has no presets
        yet, promote those values into an initial preset so an upgrade
        never strands the user's key (F18 review fix).

        audit 2026-10-22: the legacy values used to be COPIED and
        then left behind — on Windows the plaintext key stayed in
        ``HKCU\\Software\\RLPE Contributors\\...`` forever, even
        though the presets file is written with mode 0600. The legacy
        keys are now REMOVED once the preset is safely persisted.
        """
        from ..llm_settings import ProviderConfig, list_providers, upsert_provider

        try:
            if list_providers():
                # A provider already exists, so there is nothing to
                # migrate.  Still remove stale plaintext credentials from
                # QSettings; otherwise upgrades from pre-F18 builds leave
                # the old API key in the Windows registry forever.
                self._qsettings_legacy_remove(self.LEGACY_QSETTINGS_KEYS)
                return
            key = str(
                self._qsettings_legacy_value("MiniMax_api_key")
                or self._qsettings_legacy_value("llm_api_key")
                or ""
            )
            model = str(
                self._qsettings_legacy_value("m3_model")
                or self._qsettings_legacy_value("llm_model")
                or ""
            )
            base_url = str(self._qsettings_legacy_value("llm_base_url") or "")
            if not (key or model or base_url):
                return
            upsert_provider(
                ProviderConfig(
                    name=self._tr_default_name(),
                    base_url=base_url,
                    api_key=key,
                    model=model,
                )
            )
        except Exception:
            self._log.debug("legacy API-config migration failed", exc_info=True)
            return
        # The preset is persisted (0600 file) — drop the plaintext
        # copies from QSettings so no clear-text key survives in the
        # Windows registry.
        self._qsettings_legacy_remove(self.LEGACY_QSETTINGS_KEYS)
        self._log.info("api_tab: migrated legacy QSettings API config into presets file")

    @staticmethod
    def _qsettings_legacy_value(key: str) -> Any:
        from PySide6.QtCore import QSettings

        from .constants import APP_AUTHOR, APP_NAME

        return QSettings(APP_AUTHOR, APP_NAME).value(key, "") or ""

    @staticmethod
    def _qsettings_legacy_remove(keys: tuple[str, ...]) -> None:
        """Delete the given legacy keys from QSettings.

        audit 2026-10-22: the migration copied the plaintext API key
        into the presets file but left the original in QSettings — on
        Windows that is ``HKCU\\Software\\RLPE Contributors\\RLPE - ...
        \\...`` and the key stayed there in clear text. Only keys that
        actually exist are removed, so the registry is not touched
        for stores that never held a legacy value.
        """
        from PySide6.QtCore import QSettings

        from .constants import APP_AUTHOR, APP_NAME

        settings = QSettings(APP_AUTHOR, APP_NAME)
        removed = False
        for key in keys:
            if settings.contains(key):
                settings.remove(key)
                removed = True
        if removed:
            settings.sync()

    @staticmethod
    def _tr_default_name() -> str:
        return _tr("apitab.default_name")

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SPACE_L, SPACE_L, SPACE_L, SPACE_L)
        outer.setSpacing(SPACE_M)

        hint = QLabel(_tr("apitab.hint"))
        hint.setWordWrap(True)
        outer.addWidget(hint)

        # ---- preset list ----
        list_group = tr_groupbox("apitab.list_group")
        list_layout = QVBoxLayout(list_group)
        list_layout.setSpacing(SPACE_S)

        self._provider_list = QListWidget()
        self._provider_list.setMinimumHeight(140)
        self._provider_list.itemDoubleClicked.connect(lambda _item: self._load_selected_into_form())
        self._provider_list.itemSelectionChanged.connect(self._update_button_states)
        list_layout.addWidget(self._provider_list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(SPACE_S)
        self._activate_btn = tr_button("apitab.activate")
        self._activate_btn.clicked.connect(self._on_activate)
        self._edit_btn = tr_button("apitab.edit")
        self._edit_btn.clicked.connect(self._load_selected_into_form)
        self._delete_btn = tr_button("apitab.delete")
        self._delete_btn.clicked.connect(self._on_delete)
        self._test_btn = tr_button("apitab.test")
        self._test_btn.clicked.connect(self._on_test_connection)
        self._test_finished.connect(self._on_test_finished)
        for btn in (self._activate_btn, self._edit_btn, self._delete_btn, self._test_btn):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        list_layout.addLayout(btn_row)
        outer.addWidget(list_group)
        self._update_button_states()

        # ---- editor form ----
        form_group = tr_groupbox("apitab.form_group")
        form_layout = QFormLayout(form_group)
        form_layout.setHorizontalSpacing(SPACE_L)
        form_layout.setVerticalSpacing(SPACE_S)

        self._form_title = QLabel(_tr("apitab.form.new"))
        form_layout.addRow(self._form_title)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText(_tr("apitab.name.hint"))
        form_layout.addRow(tr_label("apitab.name"), self._name_edit)

        self._base_url_edit = QLineEdit()
        self._base_url_edit.setPlaceholderText(_tr("apitab.base_url.hint"))
        form_layout.addRow(tr_label("apitab.base_url"), self._base_url_edit)

        self._key_edit = QLineEdit()
        self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_edit.setPlaceholderText(_tr("apitab.key.hint"))
        self._show_key = tr_checkbox("apitab.key.show")
        self._show_key.toggled.connect(
            lambda checked: self._key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        form_layout.addRow(tr_label("apitab.key"), self._key_edit)
        form_layout.addRow(QLabel(""), self._show_key)

        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText(_tr("apitab.model.hint"))
        form_layout.addRow(tr_label("apitab.model"), self._model_edit)

        save_row = QHBoxLayout()
        save_row.setSpacing(SPACE_S)
        self._save_btn = tr_button("apitab.save")
        self._save_btn.clicked.connect(self._on_save)
        self._new_btn = tr_button("apitab.new")
        self._new_btn.clicked.connect(self._reset_form)
        save_row.addWidget(self._save_btn)
        save_row.addWidget(self._new_btn)
        save_row.addStretch(1)
        form_layout.addRow(save_row)

        outer.addWidget(form_group)
        outer.addStretch(1)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def _update_button_states(self) -> None:
        """Row-scoped actions need a selected preset; the connection test
        does not — it targets the SELECTED preset and falls back to the
        ACTIVE one (and finally to the environment) when nothing is
        selected, so it always has something to ping. The dialog names
        the preset it hit."""
        has_selection = self._selected_provider_id() is not None
        for btn in (self._activate_btn, self._edit_btn, self._delete_btn):
            btn.setEnabled(has_selection)

    def _selected_provider_id(self) -> str | None:
        item = self._provider_list.currentItem()
        return item.data(0x0100) if item is not None else None  # Qt.UserRole

    def _reload(self) -> None:
        """Refresh the list from the shared presets file."""
        from ..llm_settings import current_provider_id, list_providers, load_llm_settings

        self._provider_list.clear()
        current = current_provider_id()
        for p in list_providers():
            marker = f"  {_tr('apitab.active_marker')}" if p.id == current else ""
            key_state = _tr("apitab.key.saved") if p.api_key else _tr("apitab.key.missing")
            item = QListWidgetItem(
                f"{p.name}  ·  {p.model or '?'}  ·  {p.base_url or '?'}  ·  {key_state}{marker}"
            )
            item.setData(0x0100, p.id)  # Qt.UserRole
            self._provider_list.addItem(item)
        # Summary line for the currently active preset.
        flat = load_llm_settings()
        summary = (
            f"{_tr('apitab.current')}: {flat.profile_name or '—'}"
            f"  ·  {flat.model or '—'}  ·  {flat.base_url or '—'}"
        )
        self._form_title.setToolTip(summary)
        self._update_button_states()
        # Mirror the active preset into the shared settings cache so the
        # Run tab's summary (if it displays one) stays current. The run
        # itself resolves via the file — see pipeline_worker.
        self._settings["llm_profile_name"] = flat.profile_name
        self._settings["llm_base_url"] = flat.base_url
        self._settings["llm_model"] = flat.model
        self._settings["llm_api_key"] = flat.api_key

    def _reset_form(self) -> None:
        self._editing_id = None
        self._form_title.setText(_tr("apitab.form.new"))
        self._name_edit.clear()
        self._base_url_edit.clear()
        self._key_edit.clear()
        self._key_edit.setPlaceholderText(_tr("apitab.key.hint"))
        self._model_edit.clear()

    def _load_selected_into_form(self) -> None:
        from ..llm_settings import get_provider

        pid = self._selected_provider_id()
        if pid is None:
            return
        p = get_provider(pid)
        if p is None:
            return
        self._editing_id = p.id
        self._form_title.setText(f"{_tr('apitab.form.edit')}: {p.name}")
        self._name_edit.setText(p.name)
        self._base_url_edit.setText(p.base_url)
        self._key_edit.clear()
        self._key_edit.setPlaceholderText(
            f"{_tr('apitab.key.saved_hint')}" if p.api_key else _tr("apitab.key.hint")
        )
        self._model_edit.setText(p.model)

    def _on_save(self) -> None:
        from ..llm_settings import ProviderConfig, upsert_provider

        base_url = self._base_url_edit.text().strip()
        if not base_url:
            QMessageBox.warning(self, _tr("apitab.save"), _tr("apitab.error.base_url"))
            return
        # F19 review: catch a scheme-less address at save time instead of
        # letting the run fail later with the SSRF-guard error.
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            QMessageBox.warning(self, _tr("apitab.save"), _tr("apitab.error.scheme"))
            return
        key_val = self._key_edit.text().strip()
        stored_key = key_val
        if self._editing_id and not key_val:
            # Empty field on edit = keep the stored key.
            from ..llm_settings import get_provider

            existing = get_provider(self._editing_id)
            stored_key = existing.api_key if existing else ""
        upsert_provider(
            ProviderConfig(
                name=self._name_edit.text().strip() or _tr("apitab.default_name"),
                base_url=base_url,
                api_key=stored_key,
                model=self._model_edit.text().strip(),
                id=self._editing_id or "",
            ),
            activate=self._editing_id is None and self._is_first_preset(),
        )
        self._reset_form()
        self._reload()

    @staticmethod
    def _is_first_preset() -> bool:
        from ..llm_settings import list_providers

        return not list_providers()

    def _on_delete(self) -> None:
        from ..llm_settings import delete_provider

        pid = self._selected_provider_id()
        if pid is None:
            return
        answer = QMessageBox.question(
            self,
            _tr("apitab.delete"),
            _tr("apitab.delete.confirm"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        delete_provider(pid)
        if self._editing_id == pid:
            self._reset_form()
        self._reload()

    def _on_activate(self) -> None:
        from ..llm_settings import set_current_provider

        pid = self._selected_provider_id()
        if pid is None:
            return
        set_current_provider(pid)
        self._reload()

    def _on_test_connection(self) -> None:
        """Ping the SELECTED preset on a worker thread.

        The HTTP call must NOT run on the GUI thread — a slow or hung
        endpoint would freeze the whole window for up to the backend
        timeout (F18 review fix). Config resolution happens here (fast,
        local); the request runs in a daemon thread and reports back
        through a queued Qt signal so the dialogs stay on the main
        thread.

        audit 2026-10-22: the request used to go to the ACTIVE preset
        (``resolve_llm_api_key()`` / ``resolve_llm_base_url()`` /
        ``resolve_llm_model()``) while the dialog reported "connection
        OK" — a user who selected (or was editing) another preset was
        told that the wrong preset worked. The test now targets the
        SELECTED preset, falls back to the ACTIVE one when nothing is
        selected, and always names the preset it actually hit.
        """
        from ..llm_backends import AnthropicCompatBackend

        target = self._test_target()
        if not target.api_key:
            QMessageBox.warning(
                self,
                _tr("apitab.test"),
                f"{target.label}\n\n{_tr('apitab.test.no_key')}",
            )
            return
        if not target.base_url or not target.model:
            QMessageBox.warning(
                self,
                _tr("apitab.test"),
                f"{target.label}\n\n{_tr('apitab.test.no_config')}",
            )
            return
        try:
            backend = AnthropicCompatBackend(
                api_key=target.api_key,
                base_url=target.base_url,
                model=target.model,
                max_output_tokens=64,
                thinking_budget_tokens=0,
                enable_thinking=False,
                timeout_sec=15,
                max_retries=1,
                max_concurrent=1,
            )
        except Exception as exc:
            QMessageBox.warning(self, _tr("apitab.test"), f"{target.label}\n\n{exc}")
            return

        # Remembered for the result dialog (rendered on the GUI thread
        # when the queued signal arrives).
        self._test_target_label = target.label
        self._test_btn.setEnabled(False)
        self._test_btn.setText(_tr("apitab.test.running"))
        threading.Thread(
            target=self._test_connection_worker,
            args=(backend, target.model),
            daemon=True,
        ).start()

    def _test_target(self) -> _TestTarget:
        """Resolve WHICH preset the connection test should hit.

        The SELECTED preset wins — it is the one the user is looking
        at in the list. With no selection the ACTIVE preset is tested.
        Only when no preset is saved at all does the flat resolution
        chain (environment variables) apply.
        """
        from ..llm_settings import current_provider_id, get_provider

        pid = self._selected_provider_id()
        provider = get_provider(pid) if pid else None
        if provider is not None:
            return _TestTarget(
                label=_tr("apitab.test.target.selected", default="Preset: {name}").format(
                    name=provider.name
                ),
                api_key=provider.api_key,
                base_url=provider.base_url,
                model=provider.model,
            )
        pid = current_provider_id()
        provider = get_provider(pid) if pid else None
        if provider is not None:
            return _TestTarget(
                label=_tr("apitab.test.target.active", default="Active preset: {name}").format(
                    name=provider.name
                ),
                api_key=provider.api_key,
                base_url=provider.base_url,
                model=provider.model,
            )
        # No preset saved at all → environment / flat settings.
        from ..llm_backends import (
            resolve_llm_api_key,
            resolve_llm_base_url,
            resolve_llm_model,
        )

        return _TestTarget(
            label=_tr(
                "apitab.test.target.env",
                default="Environment settings (no preset saved)",
            ),
            api_key=resolve_llm_api_key() or "",
            base_url=resolve_llm_base_url(),
            model=resolve_llm_model(),
        )

    def _test_connection_worker(self, backend: Any, fallback_model: str) -> None:
        """Blocking ping; runs on a daemon thread. The result is
        marshalled back to the GUI thread through a queued signal."""
        try:
            result = backend.infer_text(
                system_prompt="You are a connection test. Reply with exactly: OK",
                user_prompt="ping",
            )
        except Exception as exc:
            result = {
                "fallback_used": True,
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
        self._test_finished.emit(result, fallback_model)

    def _on_test_finished(self, result: dict[str, Any], fallback_model: str) -> None:
        """Back on the GUI thread: render the ping outcome."""
        self._test_btn.setEnabled(True)
        self._test_btn.setText(_tr("apitab.test"))
        # audit 2026-10-22: name the preset that was actually tested,
        # otherwise "connection OK" is ambiguous (the user may have
        # been looking at a different preset).
        target = self._test_target_label
        if result.get("fallback_used") and result.get("error_type", "").lower() not in {
            "jsonparseerror",
            "valueerror",
        }:
            error = str(result.get("error") or "API error")
            QMessageBox.warning(
                self,
                _tr("apitab.test"),
                f"{target}\n\n{error}" if target else error,
            )
        else:
            usage = result.get("usage") or {}
            QMessageBox.information(
                self,
                _tr("apitab.test"),
                _tr(
                    "apitab.test.ok.named",
                    default="✅ Connection OK\n\n{target}\nModel: {model}\nInput tokens: {tokens}",
                ).format(
                    target=target,
                    model=result.get("model_version") or fallback_model,
                    tokens=usage.get("input_tokens"),
                ),
            )
