"""Persistence behavior for SettingsTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QMessageBox,
)

from .. import i18n
from ..constants import (
    DEFAULT_GROBID_MAX_RETRIES,
    DEFAULT_GROBID_TIMEOUT,
    DEFAULT_GROBID_URL,
    DEFAULT_HARDWARE_PROFILE,
    DEFAULT_LLM_BACKEND,
    DEFAULT_LLM_BUDGET,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_PROMPT_LANG,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_OCR_LANG,
    DEFAULT_PALEO_MAX_OCC,
    DEFAULT_RENDER_DPI,
    DEFAULT_THEME,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IOU,
    HARDWARE_PROFILES,
    QS_KEY_LAST_DIR,
    QS_KEY_LAST_EXPORT_DIR,
    QS_KEY_THEME,
    RANGE_CAPTION_WINDOW,
    RANGE_OD_CAPTION_WINDOW,
    THEME_DARK,
    THEME_LIGHT,
    THEME_SYSTEM,
)
from . import _compat
from .validators import (
    _DEFAULT_YOLO_MODEL_PATH,
    _validate_api_url,
    _validate_ocr_lang,
    _validate_yolo_model_path,
)


class _SettingsPersistenceMixin:
    if TYPE_CHECKING:
        _OWNED_QSETTINGS_KEYS: Any
        _caption_window: Any
        _data_outbound: Any
        _dpi: Any
        _grobid_retries: Any
        _grobid_timeout: Any
        _grobid_url: Any
        _hardware_profile: Any
        _lang_combo: Any
        _llm_backend: Any
        _llm_budget: Any
        _llm_max_retries: Any
        _llm_output: Any
        _llm_prompt_lang: Any
        _llm_timeout: Any
        _log: Any
        _ocr_backend: Any
        _ocr_lang: Any
        _od_caption_window: Any
        _out_dir_edit: Any
        _pbdb_endpoint: Any
        _pbdb_max_occ: Any
        _pdf_dir_edit: Any
        _qsettings: Any
        _save_intermediate: Any
        _settings: Any
        _sync_yolo_children_enabled: Any
        _theme_combo: Any
        _use_pbdb: Any
        _yolo_conf: Any
        _yolo_enable: Any
        _yolo_iou: Any
        _yolo_model_path: Any
        settings_changed: Any

    def _load(self) -> None:
        """Load settings from QSettings + in-memory cache."""
        # Theme — Phase 47: the combo stores friendly names as text
        # and ISO codes ("light", "dark", "system") in userData.
        theme = self._qsettings.value(QS_KEY_THEME, DEFAULT_THEME)
        if theme not in (THEME_LIGHT, THEME_DARK, THEME_SYSTEM):
            theme = DEFAULT_THEME
        # Find the row whose userData == theme
        theme_ix = -1
        for i in range(self._theme_combo.count()):
            if self._theme_combo.itemData(i) == theme:
                theme_ix = i
                break
        if theme_ix >= 0:
            self._theme_combo.setCurrentIndex(theme_ix)

        # Default directories
        self._pdf_dir_edit.setText(self._qsettings.value(QS_KEY_LAST_DIR, ""))
        self._out_dir_edit.setText(self._qsettings.value(QS_KEY_LAST_EXPORT_DIR, ""))
        # audit 2026-10-22 (defect 11): remember the loaded values —
        # only a field the operator actually changes is written back.
        self._pdf_dir_snapshot = self._pdf_dir_edit.text()
        self._out_dir_snapshot = self._out_dir_edit.text()

        # Phase 55 audit M6 — wrap every ``int(qsettings.value(...))`` in
        # a helper that falls back to the supplied default on parse
        # failure. On Linux the INI backend returns stored ints as
        # strings; if a stray empty / corrupted value slips in,
        # ``int("")`` raises ValueError and the spinbox would crash
        # the whole ``_load`` path. The helper also clamps to the
        # spinbox range to handle hand-edited INI files.
        def _qint(key: str, default: int, valid_range: tuple[int, int] | None = None) -> int:
            raw = self._qsettings.value(key, default)
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return default
            # Phase 56 audit: clamp to valid range if provided
            if valid_range is not None:
                val = max(valid_range[0], min(val, valid_range[1]))
            return val

        def _qfloat(
            key: str, default: float, valid_range: tuple[float, float] | None = None
        ) -> float:
            raw = self._qsettings.value(key, default)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return default
            if valid_range is not None:
                val = max(valid_range[0], min(val, valid_range[1]))
            return val

        # GROBID
        self._grobid_url.setText(self._qsettings.value("grobid_url", DEFAULT_GROBID_URL))
        self._grobid_retries.setValue(_qint("grobid_max_retries", DEFAULT_GROBID_MAX_RETRIES))
        self._grobid_timeout.setValue(_qint("grobid_timeout", DEFAULT_GROBID_TIMEOUT))

        # OCR — Phase 47: the combo stores ISO codes in userData.
        ocr_backend = self._qsettings.value("ocr_backend", "paddleocr")
        ocr_ix = self._ocr_backend.findData(ocr_backend)
        if ocr_ix >= 0:
            self._ocr_backend.setCurrentIndex(ocr_ix)
        self._ocr_lang.setText(self._qsettings.value("ocr_lang", DEFAULT_OCR_LANG))
        self._caption_window.setValue(_qint("caption_window", 2, RANGE_CAPTION_WINDOW))
        self._od_caption_window.setValue(_qint("od_caption_window", 5, RANGE_OD_CAPTION_WINDOW))

        # Hardware profile — raw codes live in userData, friendly labels are display-only.
        hardware_profile = str(
            self._qsettings.value("hardware_profile", DEFAULT_HARDWARE_PROFILE)
            or DEFAULT_HARDWARE_PROFILE
        )
        if hardware_profile not in HARDWARE_PROFILES:
            hardware_profile = DEFAULT_HARDWARE_PROFILE
        hardware_ix = self._hardware_profile.findData(hardware_profile)
        if hardware_ix >= 0:
            self._hardware_profile.setCurrentIndex(hardware_ix)

        # LLM
        llm_backend = str(self._qsettings.value("llm_backend", DEFAULT_LLM_BACKEND) or "")
        # F17: legacy vendor alias values map onto "anthropic".
        if llm_backend in {
            "minimax",
            "minimax-m3",
            "minimax_api",
            "MiniMax",
            "MiniMax-m3",
            "MiniMax_api",
        }:
            llm_backend = "anthropic"
        ix = self._llm_backend.findData(llm_backend)
        if ix >= 0:
            self._llm_backend.setCurrentIndex(ix)
        # F17 migration: pre-F17 GUI stored the model under "m3_model"
        # and never had an endpoint field; migrate them once.
        # F18: provider presets (base URL / key / model) live in the API
        # tab and the shared ~/.rlpe/llm_api.json — nothing to load here.
        outbound = self._qsettings.value("data_outbound_policy", "auto")
        outbound_ix = self._data_outbound.findData(outbound)
        if outbound_ix >= 0:
            self._data_outbound.setCurrentIndex(outbound_ix)
        # the friendly display.
        llm_lang = self._qsettings.value("llm_prompt_lang", DEFAULT_LLM_PROMPT_LANG)
        llm_lang_ix = self._llm_prompt_lang.findData(llm_lang)
        if llm_lang_ix >= 0:
            self._llm_prompt_lang.setCurrentIndex(llm_lang_ix)
        self._llm_budget.setValue(
            _qint("llm_thinking_budget", _qint("MiniMax_thinking_budget", DEFAULT_LLM_BUDGET))
        )
        self._llm_output.setValue(_qint("llm_max_output_tokens", 2048))
        self._llm_timeout.setValue(_qint("llm_timeout_sec", DEFAULT_LLM_TIMEOUT))
        self._llm_max_retries.setValue(_qint("llm_max_retries", DEFAULT_LLM_MAX_RETRIES))

        # PBDB
        self._use_pbdb.setChecked(self._qsettings.value("use_paleodb", True, type=bool))
        self._pbdb_max_occ.setValue(_qint("paleodb_max_occurrences", DEFAULT_PALEO_MAX_OCC))
        self._pbdb_endpoint.setText(
            self._qsettings.value("paleodb_endpoint", "https://paleobiodb.org/data1.2")
        )

        # Diagnostics
        self._dpi.setValue(_qint("render_dpi", DEFAULT_RENDER_DPI))
        self._save_intermediate.setChecked(
            self._qsettings.value("save_intermediate", False, type=bool)
        )

        # YOLO
        self._yolo_enable.setChecked(self._qsettings.value("use_yolo_figures", False, type=bool))
        self._yolo_model_path.setText(
            self._qsettings.value("yolo_model_path", _DEFAULT_YOLO_MODEL_PATH)
        )
        self._yolo_conf.setValue(_qfloat("yolo_conf_threshold", DEFAULT_YOLO_CONF))
        self._yolo_iou.setValue(_qfloat("yolo_iou_threshold", DEFAULT_YOLO_IOU))
        # Audit 2026-07-26 M4: sync child-widget enabled state to the
        # checkbox (setChecked may not fire ``toggled`` when the value
        # is unchanged, leaving children editable while YOLO is off).
        self._sync_yolo_children_enabled(self._yolo_enable.isChecked())

    def _save(self) -> None:
        """Write the current settings to QSettings + in-memory cache."""
        # audit 2026-07-31: validate EVERYTHING before the first
        # setValue — the YOLO check used to sit mid-sequence, so a
        # failed validation left 20+ already-written keys un-synced
        # (looked saved, wasn't).
        #
        # Phase F-1 (audit 2026-08-20): the URL/text validators only
        # type-check on keystroke. Save() used to persist without
        # re-checking, so a user could type ``"not-a-url"`` in the
        # GROBID field, hit Save, and it stuck. Now we re-validate
        # every text-validated field here and refuse to persist on
        # failure (with a warning popup + a GUI logger entry so the
        # failure is diagnosable in the wild).
        # audit 2026-10-22 (defect 1): the YOLO model path is validated
        # ONLY when the YOLO checkbox is ON. The old code validated it
        # unconditionally, and the shipped default
        # ("models/yolo11x.pt") does not exist in the repository — so
        # the *default* state of the page could never be saved and
        # EVERY setting on the page (grobid timeout, OCR backend, LLM
        # keys, render DPI …) was silently dropped. With YOLO off the
        # field is simply ignored.
        use_yolo = self._yolo_enable.isChecked()
        yolo_text = self._yolo_model_path.text().strip()
        yolo_validated = ""
        if use_yolo:
            # YOLO: enable-without-path is the original pre-audit check.
            if not yolo_text:
                QMessageBox.warning(
                    self,
                    i18n._tr("settab.yolo.warn.title", "YOLO Model Required"),
                    i18n._tr(
                        "settab.yolo.warn.body",
                        "Please select a YOLO model file (.pt) before enabling YOLO detection.",
                    ),
                )
                return
            # YOLO: if the user *does* supply a path, it must point at an
            # existing file with a supported extension (.pt/.pth/.onnx/
            # .weights). Saving ``/tmp/foo.abc`` would later trigger a
            # ``torch.load`` on an attacker-controlled pickle (RCE risk).
            yolo_validated = _validate_yolo_model_path(yolo_text) or ""
            if not yolo_validated:
                msg = (
                    "YOLO model path is invalid. The path must point to "
                    "an existing file with one of these extensions: "
                    ".pt, .pth, .onnx, .weights. "
                    f"Got: {yolo_text!r}"
                )
                self._log.warning(msg)
                QMessageBox.warning(
                    self,
                    i18n._tr("settab.yolo.warn.title", "YOLO Model Required"),
                    msg,
                )
                return
        # GROBID URL: must be a parseable http(s) URL.
        if not self._grobid_url.hasAcceptableInput():
            msg = "GROBID URL is invalid. Expected an http(s) URL like 'http://localhost:8070'."
            self._log.warning(msg)
            QMessageBox.warning(
                self,
                i18n._tr("settab.save"),
                msg,
            )
            return
        # Defence in depth: even though the regex validator passes,
        # run the strict urlparse-based check.
        if _validate_api_url(self._grobid_url.text(), allow_empty=False) is None:
            msg = f"GROBID URL failed structural validation: {self._grobid_url.text()!r}"
            self._log.warning(msg)
            QMessageBox.warning(self, i18n._tr("settab.save"), msg)
            return
        # PBDB endpoint: empty is allowed (uses built-in default); a
        # non-empty value must be a valid http(s) URL. Same regex as
        # GROBID, but allow_empty is True.
        pbdb_text = self._pbdb_endpoint.text().strip()
        if pbdb_text:
            # ``hasAcceptableInput`` returns True for empty too — we
            # already checked empty above, so this only fires for the
            # non-empty branch.
            if (
                not self._pbdb_endpoint.hasAcceptableInput()
                or _validate_api_url(pbdb_text, allow_empty=True) is None
            ):
                msg = (
                    "PBDB endpoint is invalid. Expected an empty value "
                    "(uses default) or an http(s) URL like "
                    "'https://paleobiodb.org/data1.2'."
                )
                self._log.warning(msg)
                QMessageBox.warning(
                    self,
                    i18n._tr("settab.save"),
                    msg,
                )
                return
        # OCR lang: regex enforces shape (``en,ja,fr``); we additionally
        # require each token to be in OCR_LANGUAGE_OPTIONS so the OCR
        # backend never receives a typo.
        if _validate_ocr_lang(self._ocr_lang.text()) is None:
            msg = (
                "OCR language list is invalid. Expected a comma-separated "
                "list of ISO codes drawn from the supported set "
                "(en, ch_sim, ch_tra, ja, ko, fr, de, ru)."
            )
            self._log.warning(msg)
            QMessageBox.warning(
                self,
                i18n._tr("settab.save"),
                msg,
            )
            return
        # Theme — Phase 47: use the ISO code, not the friendly name.
        theme = self._theme_combo.currentData() or self._theme_combo.currentText()
        self._qsettings.setValue(QS_KEY_THEME, theme)
        self._settings["theme"] = theme

        # Default directories
        # audit 2026-10-22 (defect 11): the two "last used directory"
        # fields are a SNAPSHOT taken when this tab was built. The Run
        # tab keeps them up to date (browsing a PDF / starting a job
        # writes ``io/last_pdf_dir`` / ``io/last_export_dir``), so
        # writing the stale snapshot back on every Save wiped the
        # directory the operator had just used — and, because the key
        # then existed with an EMPTY value, the Run tab's default
        # fallback no longer kicked in either. Only push a value the
        # operator actually changed in THIS tab.
        self._sync_last_dirs(persist=True)

        # GROBID
        self._qsettings.setValue("grobid_url", self._grobid_url.text())
        self._qsettings.setValue("grobid_max_retries", self._grobid_retries.value())
        self._qsettings.setValue("grobid_timeout", self._grobid_timeout.value())

        # OCR — Phase 47: use the ISO code (userData), not the
        # friendly name (currentText).
        ocr_backend_code = self._ocr_backend.currentData() or self._ocr_backend.currentText()
        self._qsettings.setValue("ocr_backend", ocr_backend_code)
        self._qsettings.setValue("ocr_lang", self._ocr_lang.text())
        self._qsettings.setValue("caption_window", self._caption_window.value())
        self._qsettings.setValue("od_caption_window", self._od_caption_window.value())

        # Hardware profile
        hardware_code = self._hardware_profile.currentData() or self._hardware_profile.currentText()
        self._qsettings.setValue("hardware_profile", hardware_code)

        # LLM (provider presets live in the API tab / shared file, F18)
        llm_backend_code = self._llm_backend.currentData() or self._llm_backend.currentText()
        self._qsettings.setValue("llm_backend", llm_backend_code)
        outbound_code = self._data_outbound.currentData() or self._data_outbound.currentText()
        self._qsettings.setValue("data_outbound_policy", outbound_code)
        llm_lang_code = self._llm_prompt_lang.currentData() or self._llm_prompt_lang.currentText()
        self._qsettings.setValue("llm_prompt_lang", llm_lang_code)
        self._qsettings.setValue("llm_thinking_budget", self._llm_budget.value())
        self._qsettings.setValue("llm_max_output_tokens", self._llm_output.value())
        self._qsettings.setValue("llm_timeout_sec", self._llm_timeout.value())
        self._qsettings.setValue("llm_max_retries", self._llm_max_retries.value())

        # PBDB
        self._qsettings.setValue("use_paleodb", self._use_pbdb.isChecked())
        self._qsettings.setValue("paleodb_max_occurrences", self._pbdb_max_occ.value())
        self._qsettings.setValue("paleodb_endpoint", self._pbdb_endpoint.text())

        # Diagnostics
        self._qsettings.setValue("render_dpi", self._dpi.value())
        self._qsettings.setValue("save_intermediate", self._save_intermediate.isChecked())

        # YOLO (validation moved to the top of _save — see above).
        # Persist the *validated absolute* path when YOLO is enabled so
        # the worker never sees the raw user-typed text (relative paths
        # could resolve differently between GUI and CLI). With YOLO
        # OFF the field is not validated at all, but the operator's
        # edit is still kept verbatim (they may be preparing a path for
        # a later run) — an empty field clears the stored value.
        self._qsettings.setValue("use_yolo_figures", use_yolo)
        if use_yolo:
            self._qsettings.setValue("yolo_model_path", yolo_validated)
        else:
            self._qsettings.setValue("yolo_model_path", yolo_text)
        self._qsettings.setValue("yolo_conf_threshold", self._yolo_conf.value())
        self._qsettings.setValue("yolo_iou_threshold", self._yolo_iou.value())

        self._qsettings.sync()

        # F18: provider presets are owned by the API tab (which writes
        # ~/.rlpe/llm_api.json in the multi-preset layout). Settings no
        # longer touch that file — writing the F17 flat shape here would
        # corrupt the preset list.

        # Phase 37 audit fix: refresh in-memory cache so Run tab
        # picks up the saved values immediately (was: cache stale
        # until app restart).
        self.apply_to_run_settings()
        # Apply theme live
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            _compat.apply_theme(app, theme)
        # Phase 56 audit: emit settings_changed so listening tabs refresh.
        self.settings_changed.emit()
        QMessageBox.information(
            self,
            i18n._tr("settab.save"),
            i18n._tr("settab.save.done"),
        )

    def _reset_defaults(self) -> None:
        if (
            QMessageBox.question(
                self,
                i18n._tr("settab.reset.confirm.title"),
                i18n._tr("settab.reset.confirm.body"),
            )
            != QMessageBox.Yes
        ):
            return
        # audit 2026-10-22 (defect 14): the old code called
        # ``self._qsettings.clear()`` — that wiped EVERY key of the
        # whole application, including the ones other modules own
        # (``ui/main_window_geometry``, ``ui/main_window_state``,
        # ``io/hidden_job_ids``, ``io/api_url``) and ``ui/language``.
        # The language one was actively wrong: the key was deleted
        # while the running session kept the old language, so the next
        # start came up in a different language than the one on
        # screen. Only the keys THIS tab owns are reset now.
        for key in self._OWNED_QSETTINGS_KEYS:
            self._qsettings.remove(key)
        # Phase 37 audit fix: block theme/lang combos from firing
        # _on_theme_change / _on_lang_change while we programmatically
        # load defaults — otherwise the user sees a "Settings reset"
        # dialog on top of a momentarily-repainted window.
        from PySide6.QtCore import QSignalBlocker

        with QSignalBlocker(self._theme_combo), QSignalBlocker(self._lang_combo):
            self._load()
        # up the freshly-reset defaults immediately (was: only QSettings
        # was reset, Run tab kept stale values until app restart).
        self.apply_to_run_settings()
        # Re-apply default theme now that signals are unblocked.
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            _compat.apply_theme(app, DEFAULT_THEME)
        self.settings_changed.emit()
        QMessageBox.information(
            self,
            i18n._tr("settab.reset.confirm.title"),
            i18n._tr("settab.reset.done"),
        )

    def _sync_last_dirs(self, persist: bool) -> None:
        """Push the two "last used directory" fields into the shared cache.

        audit 2026-10-22 (defect 11): the Run tab owns these two keys.
        Browsing a PDF writes ``io/last_pdf_dir``, starting a job writes
        ``io/last_export_dir`` — and both update the shared in-memory
        ``_settings`` dict. The Settings tab shows a *read-only
        snapshot* of the same two fields, taken when the tab was built.
        Writing that snapshot back on every Save therefore ERASED the
        directory the operator had just used (and, because the key then
        existed with an empty value, the Run tab's default fallback
        stopped working too).

        Only a field that differs from the loaded snapshot — i.e. one
        the operator changed in THIS tab — is written back.

        ``persist`` is False for the in-memory-only refresh path
        (``apply_to_run_settings``); True when QSettings is written too.
        """
        pdf_dir = self._pdf_dir_edit.text()
        if pdf_dir != self._pdf_dir_snapshot:
            if persist:
                self._qsettings.setValue(QS_KEY_LAST_DIR, pdf_dir)
            self._settings["last_pdf_dir"] = pdf_dir
            self._pdf_dir_snapshot = pdf_dir
        out_dir = self._out_dir_edit.text()
        if out_dir != self._out_dir_snapshot:
            if persist:
                self._qsettings.setValue(QS_KEY_LAST_EXPORT_DIR, out_dir)
            self._settings["last_export_dir"] = out_dir
            self._out_dir_snapshot = out_dir

    def apply_to_run_settings(self) -> None:
        """When the Run tab starts, push current Settings-tab values
        into the in-memory run defaults so new jobs use them.

        Phase 37 audit fix: was missing ``last_pdf_dir``,
        ``last_export_dir``, ``theme``, and ``llm_multi_plate_enrich``,
        so a fresh Run tab would still read the values the user had
        at first launch even after Settings changed them.
        """
        self._settings.update(
            {
                # (friendly name) so the Run tab receives the right value.
                "theme": self._theme_combo.currentData() or self._theme_combo.currentText(),
                # audit 2026-10-22 (defect 11): ``last_pdf_dir`` /
                # ``last_export_dir`` are NOT overwritten here — they
                # belong to the Run tab (it updates them while the
                # operator works) and this tab only holds a start-up
                # snapshot. See ``_sync_last_dirs``.
                "grobid_url": self._grobid_url.text(),
                "grobid_max_retries": self._grobid_retries.value(),
                "grobid_timeout": self._grobid_timeout.value(),
                "ocr_backend": self._ocr_backend.currentData() or self._ocr_backend.currentText(),
                # Phase 56 audit fix: use if-else instead of `or` to avoid
                # TypeError if text() returns None (C++ integration edge case).
                "ocr_lang": self._ocr_lang.text() if self._ocr_lang.text() else DEFAULT_OCR_LANG,
                "caption_window": self._caption_window.value(),
                "od_caption_window": self._od_caption_window.value(),
                "hardware_profile": self._hardware_profile.currentData()
                or self._hardware_profile.currentText(),
                "llm_backend": self._llm_backend.currentData() or self._llm_backend.currentText(),
                "llm_prompt_lang": self._llm_prompt_lang.currentData()
                or self._llm_prompt_lang.currentText(),
                # F18: llm_model / llm_api_key / llm_base_url are no
                # longer cached here — runs resolve the ACTIVE preset
                # from the shared file at pipeline-build time, so a
                # provider switch is never shadowed by a stale key.
                "data_outbound_policy": self._data_outbound.currentData()
                or self._data_outbound.currentText(),
                "llm_thinking_budget": self._llm_budget.value(),
                "llm_max_output_tokens": self._llm_output.value(),
                "llm_timeout_sec": self._llm_timeout.value(),
                "llm_max_retries": self._llm_max_retries.value(),
                "use_paleodb": self._use_pbdb.isChecked(),
                "paleodb_max_occurrences": self._pbdb_max_occ.value(),
                "paleodb_endpoint": self._pbdb_endpoint.text(),
                "render_dpi": self._dpi.value(),
                "save_intermediate": self._save_intermediate.isChecked(),
                "use_yolo_figures": self._yolo_enable.isChecked(),
                "yolo_model_path": self._yolo_model_path.text(),
                "yolo_conf_threshold": self._yolo_conf.value(),
                "yolo_iou_threshold": self._yolo_iou.value(),
            }
        )
        # audit 2026-10-22 (defect 11): the two "last used directory"
        # keys are only refreshed when the operator changed them here.
        self._sync_last_dirs(persist=False)
