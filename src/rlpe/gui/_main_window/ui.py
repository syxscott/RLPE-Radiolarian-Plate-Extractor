"""Ui behavior for MainWindow."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QSettings,
    QTimer,
)
from PySide6.QtGui import (
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QWidget,
)

from .. import i18n
from ..constants import (
    APP_AUTHOR,
    APP_NAME,
    APP_VERSION,
    MAIN_WINDOW_DEFAULT_SIZE,
    MAIN_WINDOW_MIN_SIZE,
    QS_KEY_GEOMETRY,
    QS_KEY_LAST_DIR,
    QS_KEY_STATE,
    QS_KEY_THEME,
    TAB_API,
    TAB_JOBS,
    TAB_RESULTS,
    TAB_RUN,
    TAB_SETTINGS,
    THEME_LIGHT,
)
from ..utils import get_gui_logger, is_macos, is_windows
from . import _compat
from .helpers import _make_app_icon


class _MainWindowUiMixin:
    if TYPE_CHECKING:
        _load_recent_jobs: Any
        _load_settings_cache: Any
        _on_batch_started: Any
        _on_disk_scan_done: Any
        _on_disk_scan_failed: Any
        _on_job_cancelled: Any
        _on_job_failed: Any
        _on_job_finished: Any
        _on_job_progress: Any
        _on_job_started: Any
        _on_retry: Any
        addToolBar: Any
        close: Any
        menuBar: Any
        resize: Any
        restoreGeometry: Any
        restoreState: Any
        saveGeometry: Any
        saveState: Any
        setCentralWidget: Any
        setMinimumSize: Any
        setStatusBar: Any
        setWindowIcon: Any
        setWindowTitle: Any

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)  # type: ignore[call-arg]
        # Type-annotated initialisations (mypy: prevents dynamic-attr
        # errors when these attrs are read before assignment).
        self._mini_progress_timer: QTimer | None = None
        self._batch_pdfs: list[Path] = []
        self._batch_index: int = 0
        self._batch_settings: dict[str, Any] = {}
        # audit 2026-10-22 (defect 9): the job ids that belong to the
        # CURRENT batch. The consolidated .xlsx used to be built from
        # ``_jobs_tab._jobs`` — i.e. EVERY job the GUI ever knew about,
        # including the historical ones the disk scan loaded at
        # startup — so the workbook mixed old jobs into the batch.
        self._batch_job_ids: list[str] = []
        # audit 2026-10-22 (defect 15): EVERY export worker that was
        # started, kept alive until it finished. A single attribute
        # loses the last Python reference to a still-running worker as
        # soon as a second export starts — the garbage collector then
        # destroys the C++ QThread while its thread is alive →
        # "QThread: Destroyed while thread is still running" → process
        # abort (0xC0000409).
        self._batch_export_workers: list[_compat._BatchExportWorker] = []
        self._log = get_gui_logger()
        self._qsettings = QSettings(APP_AUTHOR, APP_NAME)
        self._settings = self._load_settings_cache()
        # Phase 56 audit: build the full UI (was stuck after _qbool return)
        self._build_ui()
        self._build_menu()
        self._build_toolbar()
        self._build_statusbar()
        self._wire_signals()
        self._restore_window_state()
        # Phase 49: load completed jobs from disk so the Jobs tab
        # shows historical results even after a GUI restart.
        self._load_recent_jobs()

    def _build_ui(self) -> None:
        # The i18n module defaults to zh_CN at import time; the user's
        # last choice overrides it here.
        saved_lang = self._qsettings.value("ui/language", "zh_CN")
        if saved_lang in ("en", "zh_CN"):
            i18n.set_language(saved_lang)

        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")
        self.setWindowIcon(_make_app_icon())
        self.resize(*MAIN_WINDOW_DEFAULT_SIZE)
        self.setMinimumSize(*MAIN_WINDOW_MIN_SIZE)

        # Central tab widget
        self._tabs = QTabWidget()
        self._tabs.setTabPosition(QTabWidget.North)
        self._tabs.setDocumentMode(True)

        # Tab 0: Run
        self._run_tab = _compat.RunTab(self._settings)
        self._tabs.addTab(self._run_tab, "▶  Run")

        # Tab 1: Jobs
        self._jobs_tab = _compat.JobsTab()
        self._tabs.addTab(self._jobs_tab, "📋  Jobs")

        # Tab 2: Results
        self._results_tab = _compat.ResultsTab()
        self._tabs.addTab(self._results_tab, "📊  Results")

        # Tab 3: API 配置 (F18 — multi-provider presets)
        self._api_tab = _compat.ApiTab(self._settings)
        self._tabs.addTab(self._api_tab, "🗄️  API")

        # Tab 4: Settings
        self._settings_tab = _compat.SettingsTab(self._settings)
        self._tabs.addTab(self._settings_tab, "⚙️  Settings")

        # Pre-populate the Run tab's quick config from persisted defaults
        self._run_tab.apply_settings(self._settings)

        self.setCentralWidget(self._tabs)

        # Register _refresh_texts as an i18n listener so tab labels and
        # the window title translate on language switch. Using a bound
        # method (not a lambda) lets closeEvent remove the listener
        # by identity without accumulating stale references.
        self._i18n_listener = self._on_language_changed
        i18n.add_listener(self._i18n_listener)
        self._refresh_texts()

    def _build_menu(self) -> None:
        menubar = self.menuBar()

        # translate on language switch. The QAction objects are
        # registered in the i18n._MENU_ACTIONS list (i18n_widgets)
        # because they aren't QWidgets, so the registry's
        # allWidgets() sweep can't find them.
        from ..i18n_widgets import tr_action, tr_menu

        # File menu
        file_menu = tr_menu("menu.file", parent=menubar)
        menubar.addAction(file_menu.menuAction())

        open_act = tr_action("menu.file.open", parent=self)
        open_act.setShortcut(QKeySequence.Open)
        open_act.triggered.connect(self._on_open_pdf)
        file_menu.addAction(open_act)

        batch_act = tr_action("menu.file.batch", parent=self)
        batch_act.setShortcut(QKeySequence("Ctrl+B"))
        batch_act.triggered.connect(self._on_open_batch)
        file_menu.addAction(batch_act)

        file_menu.addSeparator()

        out_act = tr_action("menu.file.outdir", parent=self)
        out_act.triggered.connect(self._on_open_outdir)
        file_menu.addAction(out_act)

        file_menu.addSeparator()

        quit_act = tr_action("menu.file.quit", parent=self)
        quit_act.setShortcut(QKeySequence.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        # View menu
        view_menu = tr_menu("menu.view", parent=menubar)
        menubar.addAction(view_menu.menuAction())

        for key, tab_idx in (
            ("menu.view.run", TAB_RUN),
            ("menu.view.jobs", TAB_JOBS),
            ("menu.view.results", TAB_RESULTS),
            ("menu.view.api", TAB_API),
            ("menu.view.settings", TAB_SETTINGS),
        ):
            act = tr_action(key, parent=self)
            act.setShortcut(QKeySequence(f"Ctrl+{tab_idx + 1}"))
            act.triggered.connect(lambda _=False, i=tab_idx: self._tabs.setCurrentIndex(i))
            view_menu.addAction(act)

        view_menu.addSeparator()

        # Theme switcher
        theme_menu = tr_menu("menu.theme", parent=view_menu)
        view_menu.addAction(theme_menu.menuAction())
        for theme_key, theme in (
            ("menu.theme.light", THEME_LIGHT),
            ("menu.theme.dark", "dark"),
            ("menu.theme.system", "system"),
        ):
            act = tr_action(theme_key, parent=self)
            act.triggered.connect(lambda _=False, t=theme: self._apply_theme(t))
            theme_menu.addAction(act)

        # Tools menu
        tools_menu = tr_menu("menu.tools", parent=menubar)
        menubar.addAction(tools_menu.menuAction())

        # Open log file
        log_act = tr_action("menu.tools.log", parent=self)
        log_act.triggered.connect(self._open_log_file)
        tools_menu.addAction(log_act)

        # Help menu
        help_menu = tr_menu("menu.help", parent=menubar)
        menubar.addAction(help_menu.menuAction())

        about_act = tr_action("menu.help.about", parent=self)
        about_act.triggered.connect(self._on_about)
        help_menu.addAction(about_act)

    def _build_toolbar(self) -> None:
        # language switch. The QToolBar widget itself is a QWidget
        # so its title can be retexted via the i18n registry.
        from ..i18n_widgets import tr_action

        toolbar = QToolBar(i18n._tr("toolbar.title"))
        toolbar.setObjectName("mainToolBar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)
        i18n.register_widget_text("mainToolBar", "windowTitle", "toolbar.title")

        # Quick actions
        open_act = tr_action("toolbar.open", parent=self)
        open_act.triggered.connect(self._on_open_pdf)
        toolbar.addAction(open_act)

        batch_act = tr_action("toolbar.batch", parent=self)
        batch_act.triggered.connect(self._on_open_batch)
        toolbar.addAction(batch_act)

        toolbar.addSeparator()

        # audit 2026-10-22 (defect 3): the toolbar buttons used to
        # register ``Ctrl+1``..``Ctrl+4`` as well — the SAME key
        # sequences the View menu already owned (the menu generates
        # ``Ctrl+{tab_idx + 1}`` for its five entries). Two QActions
        # in the same window with the same shortcut make the shortcut
        # AMBIGUOUS, and Qt then triggers NEITHER of them: ``Ctrl+1``
        # .. ``Ctrl+4`` were completely dead, only ``Ctrl+5``
        # (menu-only) worked. The toolbar is a *duplicate* of the
        # menu, so it must not claim the same key sequences — the
        # View menu owns ``Ctrl+1``..``Ctrl+5``.
        for key, tab_idx in (
            ("toolbar.run", TAB_RUN),
            ("toolbar.jobs", TAB_JOBS),
            ("toolbar.results", TAB_RESULTS),
            ("toolbar.settings", TAB_SETTINGS),
        ):
            act = tr_action(key, parent=self)
            act.triggered.connect(lambda _=False, i=tab_idx: self._tabs.setCurrentIndex(i))
            toolbar.addAction(act)

        toolbar.addSeparator()
        about_act = tr_action("toolbar.about", parent=self)
        about_act.triggered.connect(self._on_about)
        toolbar.addAction(about_act)

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)

        # text translates on language switch. We track which i18n key
        # the status bar is currently displaying in ``_status_key``
        # so a language switch can re-render the right key.
        self._status_perm = QLabel()
        self._status_perm.setObjectName("statusBar.main")
        self._status_key = "main.idle"
        # audit 2026-10-22: English fallback for the current key (used
        # when the key is not in the string tables yet).
        self._status_default: str | None = None
        self._status_kwargs: dict = {}
        self._status_perm.setText(i18n._tr(self._status_key))
        i18n.register_widget_text("statusBar.main", "text", "main.idle")
        # Phase 55 audit B4: store as bound method attribute so
        # closeEvent can remove the same listener by identity.
        self._status_i18n_listener = self._refresh_status_text
        i18n.add_listener(self._status_i18n_listener)
        sb.addPermanentWidget(self._status_perm, 1)

        # Mini progress bar
        self._mini_progress = QProgressBar()
        self._mini_progress.setMaximumWidth(200)
        self._mini_progress.setRange(0, 1)
        self._mini_progress.setValue(0)
        self._mini_progress.setVisible(False)
        sb.addPermanentWidget(self._mini_progress)

        # Settings version
        ver = QLabel(f"v{APP_VERSION}")
        ver.setObjectName("metricLabel")
        sb.addPermanentWidget(ver)

    def _refresh_status_text(self, _lang: str) -> None:
        """Re-render the status bar with the current i18n key."""
        try:
            self._status_perm.setText(
                i18n._tr(self._status_key, self._status_default).format(**self._status_kwargs)
            )
        except Exception:
            pass

    def _on_language_changed(self, _lang: str) -> None:
        """Rebuild menu/tab labels on language switch (i18n listener)."""
        self._refresh_texts()

    def _set_status(self, key: str, default: str | None = None, **kwargs) -> None:
        """Set the status bar text via an i18n key + kwargs.

        audit 2026-10-22: ``default`` is the English fallback used when
        the key is not (yet) in the string tables — new keys can be
        shipped without rendering the "⟦key⟧" sentinel. The fallback is
        remembered so a language switch re-renders the same text.
        """
        self._status_key = key
        self._status_default = default
        self._status_kwargs = kwargs
        try:
            self._status_perm.setText(i18n._tr(key, default).format(**kwargs))
        except Exception:
            # Fallback: set without format if template has unexpected keys
            self._status_perm.setText(i18n._tr(key, default))

    def _wire_signals(self) -> None:
        # Run tab → Jobs tab + Results tab + status bar
        # Phase F-2 (M-10/M-16): job_started now carries output_dir
        self._run_tab.job_started.connect(self._on_job_started)
        self._run_tab.job_progress.connect(self._on_job_progress)
        self._run_tab.job_finished.connect(self._on_job_finished)
        self._run_tab.job_failed.connect(self._on_job_failed)
        # audit 2026-10-22 (defect 4): the partial result of a
        # cancelled job — the pipeline returns the rows it had already
        # extracted, so they are shown instead of being dropped.
        self._run_tab.job_cancelled.connect(self._on_job_cancelled)

        # Jobs tab → Results tab (open in results, retry, etc.)
        self._jobs_tab.open_results_requested.connect(self._open_results)
        self._jobs_tab.retry_requested.connect(self._on_retry)
        # Phase F-1 (B-3): the asynchronous disk scan completes off
        # the GUI thread; the synchronous auto-open-on-startup logic
        # in ``_load_recent_jobs`` used to read ``_jobs`` before the
        # worker had emitted anything, so the auto-open never fired.
        # Connect the new ``scan_finished(records)`` signal so we
        # auto-open the latest done job AFTER the real load completes.
        # ``scan_failed`` is logged but otherwise ignored — the GUI
        # still starts with whatever the in-memory ``_jobs`` state was.
        self._jobs_tab.scan_finished.connect(self._on_disk_scan_done)
        self._jobs_tab.scan_failed.connect(self._on_disk_scan_failed)

        # Settings tab → live apply to Run tab
        self._settings_tab.settings_changed.connect(self._on_settings_changed)

    def _restore_window_state(self) -> None:
        geometry = self._qsettings.value(QS_KEY_GEOMETRY)
        if geometry is not None:
            self.restoreGeometry(geometry)
        state = self._qsettings.value(QS_KEY_STATE)
        if state is not None:
            self.restoreState(state)
        # Apply theme
        theme = self._qsettings.value(QS_KEY_THEME, THEME_LIGHT)
        self._apply_theme(theme)

    def _save_window_state(self) -> None:
        self._qsettings.setValue(QS_KEY_GEOMETRY, self.saveGeometry())
        self._qsettings.setValue(QS_KEY_STATE, self.saveState())
        self._qsettings.sync()

    def _on_open_pdf(self) -> None:
        # audit 2026-08-17 (GUI-D1): use the i18n key instead of the
        # hardcoded English "Open PDF" so the dialog title
        # localises on language switch.
        path, _ = QFileDialog.getOpenFileName(
            self,
            i18n._tr("menu.file.open"),
            self._settings.get("last_pdf_dir", str(Path.home())),
            i18n._tr("filter.pdf"),
        )
        if not path:
            return
        self._run_tab._set_pdf_path(Path(path))
        self._settings["last_pdf_dir"] = str(Path(path).parent)
        # audit 2026-07-31: the choice was only written to the
        # in-memory cache; the Settings tab persisted "io/last_pdf_dir"
        # on ITS save, but selecting a PDF here never did — the
        # directory memory was lost on restart. Persist immediately
        # under the same key the loader reads.
        self._qsettings.setValue(QS_KEY_LAST_DIR, self._settings["last_pdf_dir"])
        self._tabs.setCurrentIndex(TAB_RUN)

    def _on_open_batch(self) -> None:
        dlg = _compat.BatchDialog(self._settings, parent=self)
        dlg.batch_started.connect(self._on_batch_started)
        dlg.exec()

    def _on_open_outdir(self) -> None:
        # audit 2026-08-17 (GUI-D1): use the i18n key instead of the
        # hardcoded English "Open output directory".
        path = QFileDialog.getExistingDirectory(
            self,
            i18n._tr("menu.file.outdir"),
            self._settings.get("last_export_dir", str(Path.home())),
        )
        if path:
            self._settings["last_export_dir"] = path
            # audit 2026-10-22 (defect 7): the pipeline does NOT read
            # ``_settings["last_export_dir"]`` — ``_compat.RunTab._on_start``
            # uses the ``_out_edit`` text field. The old code updated
            # only the settings cache, so the menu action changed a
            # global setting that nothing consumed while the field the
            # pipeline actually uses kept its old value. Push the path
            # into the Run tab as well (same as ``_on_pick_outdir``).
            try:
                self._run_tab._out_edit.setText(path)
            except Exception as exc:  # pragma: no cover — defensive
                self._log.warning("Could not sync the Run tab output dir: %s", exc)
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _on_about(self) -> None:
        # translates on language switch. The body uses {fmt} placeholders
        # for the version / author / app name.
        QMessageBox.about(
            self,
            i18n._tr("app.about.title"),
            i18n._tr("app.about.body").format(
                version=APP_VERSION,
                author=APP_AUTHOR,
            ),
        )

    def _apply_theme(self, theme: str) -> None:
        _compat.apply_theme(QApplication.instance(), theme)
        self._qsettings.setValue(QS_KEY_THEME, theme)
        # Phase 6A (NIT-3): explicitly sync() so the theme choice
        # survives a hard GUI close. Without sync(), QSettings may
        # defer the platform-level write (registry / plist / INI) to
        # process exit, and a kill -9 / power loss would lose the
        # choice. A explicit flush is cheap (single small write).
        self._qsettings.sync()
        self._log.info("Theme applied: %s", theme)

    def _open_log_file(self) -> None:
        import os
        import subprocess

        from ..utils import LOG_FILE_NAME

        log_path = Path(os.path.expanduser(f"~/.cache/rlpe/gui/{LOG_FILE_NAME}"))
        # Phase 55 audit — on a fresh install the log file does not
        # exist yet, so the previous ``xdg-open``/``open`` call would
        # raise FileNotFoundError and pop a confusing yellow warning.
        # Show a friendly info dialog instead — the file will appear
        # after the first pipeline run.
        if not log_path.exists():
            QMessageBox.information(
                self,
                i18n._tr("settab.log.title"),
                i18n._tr("settab.log.not_yet").format(path=str(log_path)),
            )
            return
        try:
            if is_macos():
                # Phase F-3 NIT: start_new_session=True detaches the
                # viewer from the GUI process group so killing the
                # GUI doesn't orphan the viewer.
                subprocess.Popen(["open", str(log_path)], start_new_session=True)
            elif is_windows():
                os.startfile(str(log_path))  # type: ignore[attr-defined]
            else:
                # Linux: xdg-open + start_new_session (setsid) to avoid
                # orphaned viewer if the GUI is killed.
                subprocess.Popen(["xdg-open", str(log_path)], start_new_session=True)
        except Exception as exc:
            QMessageBox.warning(
                self,
                i18n._tr("settab.log.title"),
                i18n._tr("settab.log.open_fail").format(
                    error=f"{type(exc).__name__}: {exc}",
                    path=str(log_path),
                ),
            )

    def _open_results(self, job_id: str) -> None:
        # Find the job in the jobs tab

        jobs = getattr(self._jobs_tab, "_jobs", {})
        if job_id not in jobs:
            return
        job = jobs[job_id]
        self._results_tab.load_job(job.job_id, job.rows, job.output_dir)
        self._tabs.setCurrentIndex(TAB_RESULTS)

    def _refresh_texts(self) -> None:
        """Re-apply all menu / tab labels after a language switch."""
        for i in range(self._tabs.count()):
            key = ("tab.run", "tab.jobs", "tab.results", "tab.api", "tab.settings")[i]
            self._tabs.setTabText(i, i18n._tr(key))
        self.setWindowTitle(f"{i18n._tr('app.title')}  v{APP_VERSION}")

    def _on_settings_changed(self) -> None:
        # Re-apply settings to Run tab
        self._settings_tab.apply_to_run_settings()
        self._run_tab.apply_settings(self._settings)
