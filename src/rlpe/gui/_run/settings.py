"""Settings behavior for RunTab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..constants import (
    DEFAULT_OCR_LANG,
)


class _RunSettingsMixin:
    if TYPE_CHECKING:
        _caption_window: Any
        _dpi: Any
        _geo_vision: Any
        _gpu_check: Any
        _grobid_edit: Any
        _grobid_retries: Any
        _grobid_timeout: Any
        _llm_budget: Any
        _llm_combo: Any
        _llm_lang: Any
        _llm_max_retries: Any
        _llm_multi_plate: Any
        _llm_output: Any
        _llm_stage3: Any
        _llm_timeout: Any
        _ocr_combo: Any
        _ocr_lang_edit: Any
        _od_caption_window: Any
        _od_fallback: Any
        _paleodb_check: Any
        _paleodb_occ: Any
        _panel_score: Any
        _save_intermediate: Any
        _settings: Any
        _workers: Any

    def collect_settings(self) -> dict[str, Any]:
        """Return the current settings as a flat dict (worker-ready)."""
        # audit 2026-10-22 (defect 5): Qt6's editable
        # ``QComboBox.setCurrentText()`` writes ONLY the line edit —
        # ``currentIndex()`` (and therefore ``currentData()``) keeps
        # pointing at the previous item. Typing ``en,ja`` into the combo
        # therefore left ``currentData() == "en"`` and
        # ``currentIndex() == 0``, so the old ``currentData() or
        # currentText()`` chain silently dropped the user's custom value
        # and the run did ENGLISH-ONLY OCR on a Japanese plate — no
        # error, no warning, just missing rows.
        #
        # The combo holds friendly names in ``itemText`` and the ISO
        # codes in ``userData``. A selection therefore has
        # ``currentText() == itemText(currentIndex())``; a hand-typed
        # value does not. Comparing the two tells the cases apart.
        ocr_combo = self._ocr_lang_edit
        ocr_index = ocr_combo.currentIndex()
        ocr_item_text = ocr_combo.itemText(ocr_index) if ocr_index >= 0 else ""
        ocr_text = (ocr_combo.currentText() or "").strip()
        if ocr_text and ocr_text != ocr_item_text:
            # The user typed / pasted a value that is not one of the
            # offered items (e.g. "en,ja") — honour it verbatim.
            ocr_lang = ocr_text
        else:
            ocr_lang = str(ocr_combo.currentData() or ocr_text or DEFAULT_OCR_LANG)
        return {
            "ocr_backend": self._ocr_combo.currentData() or self._ocr_combo.currentText(),
            "ocr_lang": ocr_lang,
            "grobid_url": self._grobid_edit.text().strip(),
            "grobid_max_retries": self._grobid_retries.value(),
            "grobid_timeout": self._grobid_timeout.value(),
            "caption_window": self._caption_window.value(),
            "od_caption_window": self._od_caption_window.value(),
            # Audit 2026-07-26 M5: forward YOLO config from the shared
            # Settings-tab dict. YOLO controls live in SettingsTab, not
            # here, so read from self._settings (populated by
            # SettingsTab.apply_to_run_settings + MainWindow.
            # _load_settings_cache). Without this the worker received
            # use_yolo_figures=False regardless of GUI state.
            "use_yolo_figures": bool(self._settings.get("use_yolo_figures", False)),
            "yolo_model_path": str(self._settings.get("yolo_model_path", "")),
            "yolo_conf_threshold": float(self._settings.get("yolo_conf_threshold", 0.25)),
            "yolo_iou_threshold": float(self._settings.get("yolo_iou_threshold", 0.45)),
            # audit 2026-12-26 (review fix, defect 1): forward the
            # Settings-tab hardware profile. The combo lives in the
            # Settings tab, but this dict is the ONLY channel to the
            # worker - the key was never emitted, so the worker's
            # s.get("hardware_profile") was always None and every GUI
            # run fell back to RLPE_HARDWARE_PROFILE / "auto". The combo
            # was a dead control: picking GPU / CPU / Off changed nothing
            # for a GUI-started run. Forward it like the other
            # Settings-tab keys above.
            "hardware_profile": str(self._settings.get("hardware_profile", "auto") or "auto"),
            "num_workers": self._workers.value(),
            "min_panel_score": self._panel_score.value(),
            "use_gpu": self._gpu_check.isChecked(),
            "llm_backend": self._llm_combo.currentData() or self._llm_combo.currentText(),
            # F18: the API key / base URL / model are NOT collected
            # here any more — runs resolve the ACTIVE provider preset
            # from ~/.rlpe/llm_api.json at pipeline-build time (managed
            # in the API tab), so a provider switch is never shadowed by
            # a stale cached key. The outbound policy still rides along.
            "data_outbound_policy": str(
                self._settings.get("data_outbound_policy", "auto") or "auto"
            ),
            "llm_prompt_lang": self._llm_lang.currentData() or self._llm_lang.currentText(),
            "llm_thinking_budget": self._llm_budget.value(),
            "llm_max_output_tokens": self._llm_output.value(),
            "llm_timeout_sec": self._llm_timeout.value(),
            "llm_max_retries": self._llm_max_retries.value(),
            "use_paleodb": self._paleodb_check.isChecked(),
            "paleodb_max_occurrences": self._paleodb_occ.value(),
            # audit 2026-10-22 (defect 10): the Settings tab persists a
            # custom PBDB endpoint (``paleodb_endpoint``) and echoes it
            # back, but the key never reached the pipeline — the worker
            # fell back to the built-in default and the user's endpoint
            # was silently ignored. Forward it; the worker applies the
            # default when the value is empty.
            "paleodb_endpoint": str(self._settings.get("paleodb_endpoint", "") or ""),
            "use_geo_vision": self._geo_vision.isChecked(),
            "use_llm_stage3": self._llm_stage3.isChecked(),
            "llm_multi_plate_enrich": self._llm_multi_plate.isChecked(),
            # NOTE: _od_fallback checkbox is "use OD fallback" (positive),
            # but the pipeline config key is "disable_od_fallback" (negative).
            # Invert here; matched by apply_settings below.
            "disable_od_fallback": not self._od_fallback.isChecked(),
            "save_intermediate": self._save_intermediate.isChecked(),
            "render_dpi": self._dpi.value(),
        }

    def apply_settings(self, settings: dict[str, Any]) -> None:
        """Restore settings from the QSettings tab on startup."""
        s = dict(settings)
        if "ocr_backend" in s:
            # and ISO codes ("paddleocr" / "easyocr") in userData.
            # Use findData first, fall back to findText for legacy
            # configs that stored the friendly name.
            backend = str(s["ocr_backend"])
            ix = self._ocr_combo.findData(backend)
            if ix < 0:
                ix = self._ocr_combo.findText(backend)
            if ix >= 0:
                self._ocr_combo.setCurrentIndex(ix)
        if "ocr_lang" in s:
            # userData first (e.g. "en", "ch_sim"). If not found
            # (e.g. legacy config with comma-separated "en,ja"),
            # setText so the user sees their custom string.
            lang_str = str(s["ocr_lang"])
            ix = self._ocr_lang_edit.findData(lang_str)
            if ix >= 0:
                self._ocr_lang_edit.setCurrentIndex(ix)
            else:
                self._ocr_lang_edit.setCurrentText(lang_str)
        if "grobid_url" in s:
            self._grobid_edit.setText(str(s["grobid_url"]))
        if "grobid_max_retries" in s:
            self._grobid_retries.setValue(int(s["grobid_max_retries"]))
        if "grobid_timeout" in s:
            self._grobid_timeout.setValue(int(s["grobid_timeout"]))
        if "caption_window" in s:
            self._caption_window.setValue(int(s["caption_window"]))
        if "od_caption_window" in s:
            self._od_caption_window.setValue(int(s["od_caption_window"]))
        if "num_workers" in s:
            self._workers.setValue(int(s["num_workers"]))
        if "min_panel_score" in s:
            self._panel_score.setValue(float(s["min_panel_score"]))
        if "use_gpu" in s:
            self._gpu_check.setChecked(bool(s["use_gpu"]))
        if "llm_backend" in s:
            # findData (the ISO code) instead of findText, otherwise
            # settings saved with a pre-F17 alias value ("minimax")
            # don't match the new friendly label mapping below.
            backend = str(s["llm_backend"])
            ix = self._llm_combo.findData(backend)
            if ix < 0:
                ix = self._llm_combo.findText(backend)
            if ix >= 0:
                self._llm_combo.setCurrentIndex(ix)
        if "llm_prompt_lang" in s:
            # uses friendly names in itemText + ISO codes in userData.
            lang = str(s["llm_prompt_lang"])
            ix = self._llm_lang.findData(lang)
            if ix < 0:
                ix = self._llm_lang.findText(lang)
            if ix >= 0:
                self._llm_lang.setCurrentIndex(ix)
        for k, sb in (
            ("llm_thinking_budget", self._llm_budget),
            ("llm_max_output_tokens", self._llm_output),
            ("llm_timeout_sec", self._llm_timeout),
            ("llm_max_retries", self._llm_max_retries),
            ("paleodb_max_occurrences", self._paleodb_occ),
            ("render_dpi", self._dpi),
        ):
            if k in s:
                sb.setValue(int(s[k]))
        for k, cb in (
            ("use_paleodb", self._paleodb_check),
            ("use_geo_vision", self._geo_vision),
            ("use_llm_stage3", self._llm_stage3),
            ("llm_multi_plate_enrich", self._llm_multi_plate),
            ("save_intermediate", self._save_intermediate),
        ):
            if k in s:
                cb.setChecked(bool(s[k]))
        # OD fallback checkbox is inverse-named (it's "allow")
        if "disable_od_fallback" in s:
            self._od_fallback.setChecked(not bool(s["disable_od_fallback"]))
