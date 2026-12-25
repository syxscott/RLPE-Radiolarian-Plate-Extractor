"""Settings behavior for MainWindow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QSettings,
)

from ..constants import (
    QS_KEY_LAST_DIR,
    QS_KEY_LAST_EXPORT_DIR,
)


class _MainWindowSettingsMixin:
    if TYPE_CHECKING:
        _qsettings: Any
        _settings: Any

    def _qint(self, qsettings: QSettings, key: str, default: int) -> int:
        """audit 2026-07-31: safe int read — a corrupted QSettings
        value ("abc", a float "3.0") used to crash the whole GUI at
        startup via bare int(). Mirrors settings_tab._qint."""
        val = qsettings.value(key, default)
        try:
            return int(float(str(val)))
        except (TypeError, ValueError):
            return default

    def _qfloat(self, qsettings: QSettings, key: str, default: float) -> float:
        """audit 2026-07-31: safe float read (same corruption guard)."""
        val = qsettings.value(key, default)
        try:
            return float(str(val))
        except (TypeError, ValueError):
            return default

    def _qbool(self, qsettings: QSettings, key: str, default: bool) -> bool:
        """Phase 55 audit: correctly parse QSettings-stored booleans.

        QSettings stores bools as strings ("true"/"false"). Wrapping in
        bool() is wrong because bool("false") == True (non-empty string).

        Phase 6A (NIT-1): DO NOT use ``type=bool`` as the converter —
        Qt's QVariant-to-bool coerces every non-empty string (including
        ``"no"``, ``"off"``, ``"false"``) to ``True`` (the
        "any-non-empty-string-is-truthy" pitfall wrapped in Qt). Read
        the raw value, lower-case + strip it, and accept the standard
        truthy spellings (``true``, ``yes``, ``1``, ``on``) and the
        standard falsy ones (``false``, ``no``, ``0``, ``off``).
        Anything else falls back to ``default``.
        """
        val = qsettings.value(key, default)
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        s = str(val).strip().lower()
        if s in ("true", "1", "yes", "on", "y", "t"):
            return True
        if s in ("false", "0", "no", "off", "n", "f", ""):
            return False
        return default

    def _load_settings_cache(self) -> dict[str, Any]:
        """In-memory mirror of the QSettings keys the Run tab reads.

        The Run tab reads ``self._settings[key]`` for last-used
        directories + defaults. We populate from QSettings so the
        Run tab doesn't have to read QSettings directly.
        """
        return {
            # Phase 54 audit m6: default was str(__file__) which
            # pointed at main_window.py inside the source tree. On
            # first run this caused the file dialog to open inside
            # src/rlpe/gui, which is rarely where a user's PDFs
            # actually live. Fall back to the user's home directory.
            "last_pdf_dir": str(self._qsettings.value(QS_KEY_LAST_DIR, str(Path.home()))),
            "last_export_dir": str(self._qsettings.value(QS_KEY_LAST_EXPORT_DIR, str(Path.home()))),
            "grobid_url": self._qsettings.value("grobid_url", "http://localhost:8070"),
            "grobid_max_retries": self._qint(self._qsettings, "grobid_max_retries", 3),
            "grobid_timeout": self._qint(self._qsettings, "grobid_timeout", 300),
            "ocr_backend": self._qsettings.value("ocr_backend", "paddleocr"),
            "ocr_lang": self._qsettings.value("ocr_lang", "en"),
            "caption_window": self._qint(self._qsettings, "caption_window", 2),
            "od_caption_window": self._qint(self._qsettings, "od_caption_window", 5),
            # Audit 2026-07-26 M5: load YOLO keys from QSettings so the
            # Run tab's collect_settings() can forward them to the
            # worker. Previously only the Settings tab read these;
            # _load_settings_cache omitted them, so the in-memory
            # default (use_yolo_figures=False) silently won.
            "use_yolo_figures": self._qbool(self._qsettings, "use_yolo_figures", False),
            "yolo_model_path": str(self._qsettings.value("yolo_model_path", "")),
            "yolo_conf_threshold": self._qfloat(self._qsettings, "yolo_conf_threshold", 0.25),
            "yolo_iou_threshold": self._qfloat(self._qsettings, "yolo_iou_threshold", 0.45),
            # audit 2026-12-26 (review fix, defect 3): mirror the hardware
            # profile as well. _load_settings_cache omitted it, so the
            # in-memory default ("auto") silently won and an explicit
            # profile picked in the Settings tab was lost on restart - the
            # same leak the YOLO keys above had.
            "hardware_profile": str(self._qsettings.value("hardware_profile", "auto")),
            "llm_backend": self._qsettings.value("llm_backend", "anthropic"),
            "llm_prompt_lang": self._qsettings.value("llm_prompt_lang", "auto"),
            # F18: llm_model / llm_api_key / llm_base_url are no longer
            # mirrored here — runs resolve the ACTIVE preset from the
            # shared ~/.rlpe/llm_api.json at pipeline-build time, and the
            # worker's outbound-policy resolver falls through to the same
            # file/env chain when the cache has no key.
            "data_outbound_policy": str(self._qsettings.value("data_outbound_policy", "auto")),
            "llm_thinking_budget": self._qint(self._qsettings, "llm_thinking_budget", 1024),
            "llm_max_output_tokens": self._qint(self._qsettings, "llm_max_output_tokens", 2048),
            "llm_timeout_sec": self._qint(self._qsettings, "llm_timeout_sec", 60),
            "llm_max_retries": self._qint(self._qsettings, "llm_max_retries", 3),
            "use_paleodb": self._qbool(self._qsettings, "use_paleodb", True),
            "paleodb_max_occurrences": self._qint(self._qsettings, "paleodb_max_occurrences", 25),
            "paleodb_endpoint": self._qsettings.value(
                "paleodb_endpoint", "https://paleobiodb.org/data1.2"
            ),
            "render_dpi": self._qint(self._qsettings, "render_dpi", 200),
            "save_intermediate": self._qbool(self._qsettings, "save_intermediate", False),
        }

    def _flush_settings(self) -> None:
        """Flush QSettings to persistent storage on shutdown.

        Phase 56 audit fix: write back in-memory _settings changes to QSettings
        before syncing. Without this, last_pdf_dir and last_export_dir changes
        made via the Run tab are lost on restart.

        On Windows QSettings is registry-backed; changes are only
        flushed on process exit, not on every setValue.

        BUG-3 (audit 2026-09-04): the previous implementation bulk-wrote
        EVERY in-memory ``_settings`` entry under its bare name, which
        dumped ``last_pdf_dir`` / ``llm_backend`` / ``theme`` / … into
        the ``[General]`` section where no reader ever looks (the
        canonical keys are the ``io/``-prefixed ones). Only the two
        directory keys have a canonical QSettings home, so only they
        are flushed — and under their canonical ``io/`` names.
        """
        if "last_pdf_dir" in self._settings:
            self._qsettings.setValue(QS_KEY_LAST_DIR, self._settings["last_pdf_dir"])
        if "last_export_dir" in self._settings:
            self._qsettings.setValue(QS_KEY_LAST_EXPORT_DIR, self._settings["last_export_dir"])
        self._qsettings.sync()
