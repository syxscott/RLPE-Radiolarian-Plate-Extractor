"""QThread wrapper around ``RadiolarianPipeline.run()``.

Phase 32 of the GUI plan: the GUI must never block on the pipeline.
The pipeline can take minutes per paper; running it on the Qt main
thread would freeze the UI. We use a ``QThread`` subclass that:

1. Builds a ``PipelineConfig`` from a settings dict (mirrors what
   the CLI does in ``src/rlpe/cli.py``).
2. Constructs a ``RadiolarianPipeline`` with ``progress_callback``
   wired to a Qt signal.
3. Emits signals for progress, log messages, per-region results,
   and final outcome.
4. Supports graceful cancellation via ``requestInterruption``.

We deliberately do NOT use ``multiprocessing.Process`` for the GUI
worker — the Qt main loop + cv2/torch + ProcessPoolExecutor can
deadlock on fork-after-thread. The pipeline's own internal
``ThreadPoolExecutor`` (for OCR) is cv2-safe.
"""

from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..config import PipelineConfig
from ..hardware import apply_hardware_profile
from ..pipeline import RadiolarianPipeline
from ..utils import stable_id
from .constants import DEFAULT_LLM_BACKEND, DEFAULT_NUM_WORKERS
from .utils import get_gui_logger


class PipelineWorker(QThread):
    """Background worker that runs a single ``RadiolarianPipeline.run()``.

    Signals
    -------
    progress(int, int, str) — current, total, message
        Matches the callback signature already accepted by
        ``RadiolarianPipeline(progress_callback=...)`` (see
        ``src/rlpe/pipeline.py:66``).
    status_changed(str) — short status string for the Jobs tab
    log_line(str) — one line of internal log output
    result_row(dict) — one panel-level row, emitted as each region
        completes (so the Results tab can stream updates).
    finished_ok(list) — list of result rows when pipeline completes
    failed(str) — error message when pipeline raises
    cancelled_with_rows(str, list) — job_id + the rows that were
        already extracted when the run was cancelled. The pipeline
        returns the partial rows on the cancel path (``pipeline.run()``
        writes the jsonl *before* returning), but the old code threw
        them away (``return`` without emitting anything), so the
        Results table stayed empty after a cancellation.
    """

    # progress(current, total, message)
    progress = Signal(int, int, str)
    # status_changed(status_string)
    status_changed = Signal(str)
    # log_line(line)
    log_line = Signal(str)
    # result_row(row_dict)
    # ``result_row`` (one panel row) and ``finished_ok`` (whole
    # result list) carry Pydantic-v2 model_dump() output which
    # contains datetimes, Decimal, and other types that PySide6's
    # QVariant marshalling can refuse to marshal across QThread
    # boundaries. ``Signal(object)`` is the documented PySide6
    # fallback for "any Python object"; the original choice
    # ``Signal("PyVariant")`` triggers ``TypeError: Unknown
    # argument type #1 used in call of meta function (that may
    # be a signal): PyVariant`` when the wrapped object is a
    # complex pydantic dict (audit 2026-09-03 zhang2014 GUI run).
    #
    #
    # audit 2026-10-14: NOT WIRED — declared for future per-row
    # streaming updates (docstring below) but ``run()`` never emits
    # it and nothing connects to it. Rows currently arrive only via
    # the single ``finished_ok`` payload at job end.
    #
    # audit 2026-10-15: deliberately NOT deleted (unlike
    # ``api_tab.providers_changed`` / ``batch_dialog.batch_closed``):
    # this one is a documented, pending feature (per-row streaming to
    # the Results tab) that an operator may enable deliberately. Keeping
    # the declaration lets a future implementation emit and connect it
    # without touching the class surface. If per-row streaming is
    # dropped as a roadmap item, remove this line together with the
    # docstring bullet above.
    result_row = Signal(object)
    finished_ok = Signal(object)
    # failed(error_message)
    failed = Signal(str)
    # cancelled_with_rows(job_id, rows)
    #
    # audit 2026-10-22: ``failed`` is a ``Signal(str)`` — structurally
    # unable to carry the rows the pipeline already collected. The
    # class docstring used to claim "rows collected so far are emitted
    # via failed", which the signature could never honour. The cancel
    # path therefore dropped every extracted row on the floor and the
    # Results table stayed empty. This dedicated signal carries
    # (job_id, rows) so the GUI can show the partial result.
    cancelled_with_rows = Signal(str, list)

    def __init__(
        self,
        settings: dict[str, Any],
        pdf_path: Path,
        work_dir: Path,
        parent: QObject | None = None,
        job_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._pdf_path = Path(pdf_path)
        self._work_dir = Path(work_dir)
        self._logger = get_gui_logger()
        # Phase 42: cooperative cancellation. The GUI's Cancel
        # button sets this event; the pipeline polls it between
        # PDFs and short-circuits the run with the rows collected
        # so far. ``requestInterruption`` (the QThread method) is
        # still wired for callers that check ``isInterruptionRequested``,
        # but the cancel_event is the primary mechanism.
        self._cancel_event = threading.Event()
        # audit 2026-10-22: the GUI-side job id ("<stem>-HHMMSS"),
        # carried by the ``cancelled_with_rows`` signal so the caller
        # can attribute the partial rows to the right job.
        self._job_id = job_id or ""

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------
    def requestInterruption(self) -> None:  # noqa: N802
        """Ask the pipeline to stop — Qt-convention entry point.

        audit 2026-10-22: the inherited ``QThread.requestInterruption()``
        only sets Qt's interruption flag, and **nothing in the pipeline
        reads ``isInterruptionRequested()``** — ``RadiolarianPipeline``
        polls ``cancel_event`` exclusively (``pipeline.py`` checks it
        between PDFs / stages). Every caller that followed the Qt
        convention (``worker.requestInterruption()``) therefore
        silently failed to stop the pipeline: the GUI burned the full
        30 s shutdown timeout while the pipeline kept issuing GROBID /
        LLM / OCR calls whose results were then discarded.

        Overriding it to also set ``_cancel_event`` makes every
        Qt-conventional caller actually stop the pipeline.
        ``request_cancel()`` stays the explicit, self-documenting entry
        point and remains equivalent.
        """
        self._cancel_event.set()
        super().requestInterruption()

    def request_cancel(self) -> None:
        """Phase 42: cooperatively cancel the running pipeline.

        Sets the cancel event AND calls QThread.requestInterruption
        (for any code paths that still check the latter). The
        pipeline polls ``cancel_event`` between PDFs and short-
        circuits the run; the rows collected so far are emitted via
        ``cancelled_with_rows`` (job_id + rows)."""
        self._cancel_event.set()
        self.requestInterruption()

    def was_cancelled(self) -> bool:
        """Phase F-2 (M-7): return True if this worker was cancelled.

        Checks the cancel event set by ``request_cancel()`` so the
        GUI can distinguish a genuine user-initiated cancellation
        from a pipeline failure whose error message happens to
        contain the word "cancelled" (e.g. "cannot cancel: worker
        still running" — the substring check misclassified this as
        a user cancellation).
        """
        return self._cancel_event.is_set()

    # ------------------------------------------------------------------
    # Helpers exposed to the GUI
    # ------------------------------------------------------------------

    def paper_id(self) -> str:
        """Stable paper id, delegated to ``rlpe.utils.stable_id``."""
        return stable_id(self._pdf_path)

    # ------------------------------------------------------------------
    # QThread entry point
    # ------------------------------------------------------------------

    @Slot()
    def run(self) -> None:  # noqa: D401 — QThread override
        """Build the pipeline config, run it, emit results.

        Exceptions are caught and forwarded via the ``failed`` signal
        so the GUI thread can present a dialog without crashing.
        """
        try:
            self.status_changed.emit("starting")
            self._emit_log(f"Building pipeline config for {self._pdf_path.name}")

            cfg = self._build_config()
            self._emit_log(
                f"Pipeline config ready: OCR={cfg.extra.get('ocr_lang', 'en')} "
                f"GEMMA={cfg.extra.get('llm_backend', 'rules')} "
                f"caption_window={cfg.od_caption_window}"
            )
            # BUG-1 (audit 2026-09-04): make the effective LLM policy
            # visible. A silent local_only run used to look identical to
            # a normal run in the log while producing 0 rows.
            policy = str(cfg.extra.get("data_outbound_policy", ""))
            if policy == "local_only":
                self._emit_log(
                    "LLM outbound policy: local_only (LLM disabled — rule-based extraction only)"
                )
            else:
                self._emit_log(f"LLM outbound policy: {policy}")

            self.status_changed.emit("running")
            pipeline = RadiolarianPipeline(
                cfg,
                progress_callback=self._on_progress,
                cancel_event=self._cancel_event,  # Phase 42
            )
            self._emit_log("Pipeline instantiated; running on PDF...")
            results = pipeline.run()

            # Phase 42: distinguish "cancelled" from "failed" in the
            # status message. If the cancel event is set, treat the
            # run as cancelled (not failed).
            if self._cancel_event.is_set():
                # audit 2026-10-22 (defect 4): the pipeline RETURNS the
                # rows it already extracted on the cancel path — the
                # cancel branch writes the jsonl *before* it returns
                # (``pipeline.run()``: ``write_jsonl(...)`` then
                # ``return rows``). The old code threw them away and
                # emitted nothing, so cancelling a job after 30 min of
                # OCR / LLM work left the Results table EMPTY. Emit the
                # partial rows through the dedicated ``cancelled_with_rows``
                # signal so the GUI can show what was already extracted.
                out = [self._row_to_dict(r) for r in results]
                self._emit_log(f"Pipeline cancelled; {len(out)} row(s) collected")
                self.status_changed.emit("cancelled")
                self.cancelled_with_rows.emit(self._job_id, out)
                self.failed.emit(f"cancelled ({len(out)} rows collected so far)")
                return

            # Convert each result row to a plain dict (QVariant friendly).
            out = [self._row_to_dict(r) for r in results]
            self._emit_log(f"Pipeline finished: {len(out)} rows")
            if not out and policy == "local_only":
                # BUG-1 (audit 2026-09-04): a 0-row run under local_only
                # almost always means the LLM was never configured —
                # surface an actionable hint instead of a bare "0 rows".
                self._emit_log(
                    "WARNING: 0 rows extracted with the LLM disabled "
                    "(data_outbound_policy=local_only). Set a LLM API "
                    "key in Settings → LLM API (or the ANTHROPIC_API_KEY "
                    "environment variable) to enable LLM caption parsing, "
                    "then re-run."
                )
            self.status_changed.emit("done")
            self.finished_ok.emit(out)
        except Exception as exc:
            tb = traceback.format_exc()
            self._logger.exception("Pipeline worker failed: %s", exc)
            # Phase 55 audit M4 — if the user cancelled mid-run, the
            # pipeline may raise a cooperative exception (e.g. when
            # the cancel hook fires deep inside a stage). Without
            # this check the GUI would pop a red QMessageBox
            # "Pipeline error" even though the user intended to
            # cancel. Treat cancellation as the success-of-quit
            # outcome and emit a "cancelled" status instead.
            if self._cancel_event.is_set():
                self._emit_log("Pipeline cancelled (exception path)")
                self.status_changed.emit("cancelled")
                # audit 2026-10-22 (defect 4): keep the GUI's cancel
                # contract single-sourced — the exception path has no
                # rows to hand over (the pipeline raised before it could
                # return them), so the list is empty.
                self.cancelled_with_rows.emit(self._job_id, [])
                self.failed.emit(f"cancelled ({type(exc).__name__}: {exc})")
                return
            self.status_changed.emit("failed")
            # audit 2026-07-31: a full traceback (tens of KB) in the
            # error dialog overflowed the QMessageBox and interrupted
            # batch runs once per failed job. Truncate; the full
            # traceback stays in the GUI log.
            msg = f"{type(exc).__name__}: {exc}"
            if tb:
                tb_tail = tb.strip().splitlines()
                tail = tb_tail[-6:]
                msg = f"{msg}\n\n… (see log for full traceback)\n" + "\n".join(tail)
            self.failed.emit(msg)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_progress(self, current: int, total: int, message: str) -> None:
        """Forward the pipeline's progress_callback to the Qt signal.

        The callback signature (current, total, message) was added in
        pipeline.py:66 and matches the API of multiple existing
        callers (FastAPI app.py:1902, web UI). Reusing the same shape
        keeps the GUI, the web app, and the CLI on the same data path.

        Phase 55 audit M7 — the previous implementation checked
        ``isInterruptionRequested()`` and dropped the entire signal,
        including the FINAL message that tells the GUI the cancel
        succeeded. Now we only short-circuit progress values when the
        pipeline has actually been asked to stop **AND** we still
        forward the textual message so the user sees "cancelled".
        """
        # Always forward the textual message, even after cancel —
        # the user needs to see why the bar stopped moving.
        self.progress.emit(int(current), int(total), str(message))
        # Phase 55 audit M5 — keep ``isInterruptionRequested`` as a
        # hint for the pipeline-side dispatch. Previously this code
        # returned silently, which prevented the per-page cancel
        # check below from ever running. Now we just don't double-
        # emit progress here (the pipeline cooperatively stops
        # emitting once ``_cancel_event`` is set).
        if self._cancel_event.is_set() and current >= total and total > 0:
            # Final tick after cancel — nothing more to do.
            return

    def _emit_log(self, line: str) -> None:
        self._logger.info(line)
        self.log_line.emit(line)

    def _build_config(self) -> PipelineConfig:
        """Translate the GUI settings dict → ``PipelineConfig``.

        Mirrors ``src/rlpe/cli.py`` (lines 374–407). We keep the
        mapping local to the worker so the GUI can iterate on field
        names without touching the CLI.
        """
        s = dict(self._settings)
        hardware_raw = s.get("hardware_profile")
        hardware_mode = None if hardware_raw in (None, "auto") else hardware_raw
        # Numeric coercion w/ defaults
        num_workers = int(s.get("num_workers", DEFAULT_NUM_WORKERS))
        num_workers = max(1, min(num_workers, 32))
        min_panel_score = float(s.get("min_panel_score", 0.80))
        min_panel_score = max(0.0, min(min_panel_score, 1.0))
        render_dpi = int(s.get("render_dpi", 200))
        render_dpi = max(50, min(render_dpi, 600))
        grobid_max_retries = int(s.get("grobid_max_retries", 3))
        grobid_max_retries = max(1, min(grobid_max_retries, 10))
        grobid_timeout = int(s.get("grobid_timeout", 300))
        grobid_timeout = max(10, min(grobid_timeout, 3600))
        caption_window = int(s.get("caption_window", 2))
        caption_window = max(1, min(caption_window, 50))
        od_caption_window = int(s.get("od_caption_window", 5))
        od_caption_window = max(1, min(od_caption_window, 200))
        paleodb_max_occ = int(s.get("paleodb_max_occurrences", 25))
        paleodb_max_occ = max(1, min(paleodb_max_occ, 1000))

        # ``use_gpu`` is tri-state: True / False / None (auto-detect).
        # The CLI passes `default=None`; we do the same.
        use_gpu_raw = s.get("use_gpu", None)
        if use_gpu_raw is None:
            use_gpu = bool(_detect_gpu())
        else:
            use_gpu = bool(use_gpu_raw)

        extra: dict[str, Any] = {
            "use_opendataloader": bool(s.get("use_opendataloader", True)),
            "od_use_ocr": bool(s.get("od_use_ocr", False)),
            "od_ocr_lang": str(s.get("ocr_lang", "en")),
            "od_merge_gap_pt": float(s.get("od_merge_gap_pt", 72.0)),
            "ocr_lang": str(s.get("ocr_lang", "en")),
            "llm_prompt_lang": str(s.get("llm_prompt_lang", "auto")),
            # Phase 54 audit: M4 — forward the user's LLM backend +
            # model choice from the Run tab into the pipeline config.
            # The previous code collected these in ``RunTab.collect_settings``
            # and the worker log line at line 135 even READ
            # ``cfg.extra.get('llm_backend', 'rules')`` — but
            # ``_build_config`` here never put either key into ``extra``,
            # so the user's LLM choice was silently ignored. The CLI
            # path (cli.py:418) sets ``extra["llm_backend"]`` explicitly;
            # the GUI path missed it.
            "llm_backend": str(s.get("llm_backend", DEFAULT_LLM_BACKEND)),
            # F18: llm_model / llm_api_key / llm_base_url intentionally
            # omitted — the backend builder resolves the ACTIVE preset
            # from the shared settings file, so switching providers in
            # the API tab takes effect on the next run.
            "llm_enable_thinking": bool(s.get("llm_enable_thinking", False)),
            # F19: per-paper subprocess isolation — a native crash
            # (PaddleOCR SIGSEGV) must not take down the whole GUI.
            "batch_isolation": "subprocess",
            "grobid_max_retries": grobid_max_retries,
            "grobid_timeout": grobid_timeout,
            "disable_od_fallback": bool(s.get("disable_od_fallback", False)),
            "use_geology_llm": bool(s.get("use_geology_llm", False)),
            "use_geo_vision": bool(s.get("use_geo_vision", False)),
            "use_llm_stage3": bool(s.get("use_llm_stage3", True)),
            "llm_multi_plate_enrich": bool(s.get("llm_multi_plate_enrich", True)),
            "use_paleodb": bool(s.get("use_paleodb", True)),
            "paleodb_max_occurrences": paleodb_max_occ,
            # audit 2026-07-31: paleodb_endpoint was saved by the
            # Settings tab but never forwarded — a custom endpoint was
            # silently ignored.
            "paleodb_endpoint": str(s.get("paleodb_endpoint") or "https://paleobiodb.org/data1.2"),
            "llm_max_retries": int(s.get("llm_max_retries", 3)),
            "llm_timeout_sec": int(s.get("llm_timeout_sec", 60)),
            "llm_max_output_tokens": int(s.get("llm_max_output_tokens", 2048)),
            "llm_thinking_budget_tokens": int(
                s.get("llm_thinking_budget", s.get("MiniMax_thinking_budget", 1024))
            ),
            "llm_max_concurrent": int(s.get("llm_max_concurrent", 1)),
            # BUG-1 (audit 2026-09-04): resolve via _resolve_outbound_policy
            # instead of defaulting to local_only — the GUI settings dict
            # historically never carried the key, so the LLM was always
            # disabled and 0-row runs were invisible to the user.
            "data_outbound_policy": _resolve_outbound_policy(
                str(s.get("data_outbound_policy") or ""), s.get("llm_api_key")
            ),
            # SAM2 / model paths — pass through if set
            "sam2_checkpoint": s.get("sam2_checkpoint"),
            "sam2_model_cfg": s.get("sam2_model_cfg"),
            "taxon_hf_model_path": s.get("taxon_hf_model_path"),
            "taxon_lexicon_path": s.get("taxon_lexicon_path"),
            "llm_diagnostic_dir": s.get("llm_diagnostic_dir"),
        }

        cfg = PipelineConfig(
            pdf_dir=self._work_dir / "input",
            work_dir=self._work_dir,
            output_dir=self._work_dir,
            save_intermediate=bool(s.get("save_intermediate", False)),
            grobid_url=str(s.get("grobid_url", "http://localhost:8070")),
            ocr_backend=str(s.get("ocr_backend", "paddleocr")),
            taxon_model=str(s.get("taxon_model", "en_eco")),
            use_gpu=use_gpu,
            num_workers=num_workers,
            min_panel_score=min_panel_score,
            render_dpi=render_dpi,
            caption_window=caption_window,
            od_caption_window=od_caption_window,
            # Audit 2026-07-26 M5: forward YOLO config to PipelineConfig.
            # Previously _build_config never passed these, so the GUI's
            # YOLO settings were silently dropped (use_yolo_figures
            # defaulted to False -> OpenCV detection always used).
            use_yolo_figures=bool(s.get("use_yolo_figures", False)),
            yolo_model_path=str(s.get("yolo_model_path", "")),
            yolo_conf_threshold=float(s.get("yolo_conf_threshold", 0.25)),
            yolo_iou_threshold=float(s.get("yolo_iou_threshold", 0.45)),
            extra=extra,
        )
        # The hardware-profile selector is authoritative in the GUI; the
        # legacy Use-GPU checkbox must not create a contradictory profile.
        cfg._explicit_fields.discard("use_gpu")
        # audit 2026-12-26 (review fix, defect 2): "did the operator
        # touch the Workers spin box?" must be answered by the spin box
        # ALONE. The old condition ALSO required an "auto" profile, so
        # any explicit profile (gpu / cpu / off) promoted the untouched
        # default (1) to an explicit override: num_workers was pinned to
        # 1 and RLPE_NUM_WORKERS was shadowed - the very "env var
        # overwritten by the default" failure mode. An untouched spin box
        # now forwards None, so the auto-detected count (and the env
        # override) apply regardless of the selected profile.
        explicit_num_workers = None if num_workers == DEFAULT_NUM_WORKERS else num_workers
        apply_hardware_profile(
            cfg,
            mode=hardware_mode,
            explicit_num_workers=explicit_num_workers,
            gpu_workers=s.get("gpu_workers"),
            workers_per_gpu=s.get("workers_per_gpu"),
            torch_threads=s.get("torch_threads"),
            cv2_threads=s.get("cv2_threads"),
            decode_cache_mb=s.get("image_decode_cache_mb"),
        )
        # Ensure the single input PDF is in the work_dir's input/
        # so the pipeline's ``pdf_dir.glob("*.pdf")`` finds it.
        in_dir = self._work_dir / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        # audit 2026-07-31: CLEAR the input dir first. The pipeline
        # globs *.pdf and never cleans up; a work_dir reused across
        # batch jobs (the old flow shared one output dir for the whole
        # batch) accumulated every previous PDF and re-processed them
        # all. With per-job dirs this is belt-and-braces, but a stale
        # input dir must never silently add papers to a run.
        import shutil

        source_resolved = self._pdf_path.resolve()
        target = in_dir / self._pdf_path.name
        for stale in in_dir.iterdir():
            try:
                # The selected PDF may already live in work/input.  It is
                # the source, not a stale input, so never delete it before
                # the same-path check below skips the copy.
                if stale.resolve() == source_resolved:
                    continue
                if stale.is_file():
                    stale.unlink()
                elif stale.is_dir():
                    shutil.rmtree(stale)
            except OSError:
                pass
        if target.resolve() != source_resolved:
            shutil.copy2(self._pdf_path, target)
        return cfg

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        """Convert a pipeline result row to a JSON-friendly dict.

        ``row`` is a plain ``dict`` per the pipeline's run() return
        type. We coerce nested structures (paper_metadata, metadata)
        to plain dicts so ``QVariant`` marshalling works.

        audit 2026-08-17 (GUI-A3): a previous version only forwarded
        v1.0 fields (paper/figure/panel/species/bbox/...) and silently
        dropped every v1.1.0 / v1.2.0 field. Operators running the GUI
        could not see ``confidence_interval_low/high``, ``image_verified``,
        or ``review_priority`` even though every emitted row carried
        them; the GUI showed "—" for the CI column and no badge for
        image-verified, which made the v1.1.0 audit workflow impossible
        from the desktop client.

        Fix:
          * If the row is a Pydantic ``PanelRecord`` (or any object
            with ``model_dump`` / ``to_dict``) we round-trip through
            that — it preserves every declared field including the
            three new ones, and any future fields the schema adds
            (the ``extra="ignore"`` ConfigDict on the API ResultRecord
            means schema evolution reaches the GUI automatically).
          * If the row is a plain dict, we explicitly enumerate the
            v1.1.0 fields so the keys survive even when the producer
            is a hand-rolled dict that lacks ``model_dump``.
          * We also forward the metadata sub-fields the GUI's
            detail panel reads (``scale_bar``, ``llm_diagnostic``,
            ``page_index``) so the detail panel doesn't have to fall
            back to ``"—"`` for them.
        """
        # Pydantic v2 path: model_dump() captures every field the
        # schema declares, including v1.1.0 / v1.2.0 additions.
        if hasattr(row, "model_dump"):
            try:
                return row.model_dump()
            except AttributeError:
                # Phase F-3 NIT: was a bare ``except Exception: pass``
                # which would silently swallow genuine validation
                # errors. Only ``AttributeError`` (e.g. ``row`` is a
                # v1 BaseModel without ``model_dump``) is expected;
                # everything else surfaces and is logged below.
                pass
        # Pydantic v1 / dataclass path.
        if hasattr(row, "to_dict"):
            return row.to_dict()
        if isinstance(row, dict):
            md = _flatten_metadata(row.get("metadata") or {})
            # Forward metadata sub-fields the GUI's detail panel
            # surfaces (scale_bar, llm_diagnostic, page_index). These
            # are also exposed via the PanelRecord.metadata sub-object
            # so the keys appear under both paths.
            if row.get("metadata"):
                raw_md = row.get("metadata") or {}
                for sub_key in ("scale_bar", "llm_diagnostic", "page_index"):
                    if sub_key not in md and sub_key in raw_md:
                        md[sub_key] = raw_md.get(sub_key)
            return {
                # ---- v1.0 fields (legacy core) ----
                "paper_id": row.get("paper_id"),
                "figure_id": row.get("figure_id"),
                "panel_id": row.get("panel_id"),
                "caption_panel_id": row.get("caption_panel_id"),
                "printed_panel_id": row.get("printed_panel_id"),
                "pipeline_panel_index": row.get("pipeline_panel_index"),
                "canonical_panel_id": row.get("canonical_panel_id"),
                "panel_id_source": row.get("panel_id_source"),
                "species": row.get("species"),
                "taxon_id": row.get("taxon_id"),
                "sample_id": row.get("sample_id"),
                "geology_context_id": row.get("geology_context_id"),
                "panel_path": row.get("panel_path"),
                "figure_image_path": row.get("figure_image_path"),
                "bbox": row.get("bbox"),
                "confidence": row.get("confidence"),
                "label_text": row.get("label_text"),
                "caption_snippet": row.get("caption_snippet"),
                "ocr_text": row.get("ocr_text"),
                "extraction_method": row.get("extraction_method", ""),
                "needs_review": row.get("needs_review", False),
                "review_reasons": row.get("review_reasons", []),
                # ---- audit 2026-08-02 / v1.1.0 fields (GUI-A3) ----
                # All three are optional on the schema; None / False /
                # 0 are the legitimate "not computed" states.
                "confidence_interval_low": row.get("confidence_interval_low"),
                "confidence_interval_high": row.get("confidence_interval_high"),
                "image_verified": row.get("image_verified", False),
                "review_priority": row.get("review_priority", 0),
                # ---- metadata sub-block ----
                "metadata": md,
                "paper_metadata": _flatten_metadata(row.get("paper_metadata") or {}),
                "geology_links": row.get("geology_links", []),
            }
        return {"raw": str(row)}


def _flatten_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Convert nested dataclass-like metadata to a plain dict."""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if hasattr(v, "to_dict"):
            out[k] = v.to_dict()
        elif isinstance(v, dict):
            out[k] = _flatten_metadata(v)
        else:
            out[k] = v
    return out


def _detect_gpu() -> bool:
    """Best-effort GPU detection — returns True if torch + CUDA."""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# Valid values for the ``data_outbound_policy`` setting (mirrors the
# gate in ``AnthropicCompatBackend.__post_init__``, llm_backends.py:1592).
_VALID_OUTBOUND_POLICIES = frozenset({"auto", "api_redacted", "api_full", "local_only"})
# Same opt-in set the backend accepts for ``RLPE_DATA_OUTBOUND_OPT_IN``
# (llm_backends.py:1607).
_OPT_IN_VALUES = frozenset({"1", "true", "yes", "on"})


def _resolve_outbound_policy(policy_setting: str, settings_key: str | None) -> str:
    """Resolve the effective ``data_outbound_policy`` for a GUI run.

    BUG-1 (audit 2026-09-04): the settings dict flowing through the GUI
    never carried ``data_outbound_policy``, so ``_build_config`` silently
    fell back to ``local_only`` and ``AnthropicCompatBackend`` short-circuited
    every ``infer_*`` call. Stage-1 caption parsing then fell back to the
    regex parser, which produces garbage pairs for the "Explanation of
    Plate N" convention — the run finished with 0 rows and no warning.

    Resolution order:
      * an explicit, valid user choice (``api_redacted`` / ``api_full`` /
        ``local_only``) always wins;
      * ``auto`` (or unset / garbage) picks ``api_redacted`` when a
        LLM key is reachable — settings key or env via the shared
        ``resolve_llm_api_key`` helper (which includes the Round 18
        ``ANTHROPIC_API_KEY`` fallback that ``RadiolarianPipeline``
        injects into the config — BUG-4, audit 2026-09-04: the resolver
        previously ignored it and disabled the LLM while the pipeline
        would have had a key) — and ``local_only`` otherwise;
      * ``api_full`` is opt-in only (``RLPE_DATA_OUTBOUND_OPT_IN``, the
        same gate ``AnthropicCompatBackend`` enforces). Without it the backend
        would raise mid-run, so we downgrade to ``api_redacted`` here.
    """
    policy = (policy_setting or "").strip()
    if policy not in _VALID_OUTBOUND_POLICIES or policy == "auto":
        from ..llm_backends import resolve_llm_api_key

        has_key = resolve_llm_api_key({"llm_api_key": settings_key}) is not None
        policy = "api_redacted" if has_key else "local_only"
    if (
        policy == "api_full"
        and os.environ.get("RLPE_DATA_OUTBOUND_OPT_IN", "").strip().lower() not in _OPT_IN_VALUES
    ):
        policy = "api_redacted"
    return policy
