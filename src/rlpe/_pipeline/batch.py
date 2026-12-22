from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat

# The batch worker runs as a child process. It needs the directory that
# contains the ``rlpe`` package on PYTHONPATH (so the child can import it
# from a source checkout) and the repository root as its working directory.
# This module lives at ``<root>/src/rlpe/_pipeline/batch.py``.
_RLPE_PARENT_DIR = str(Path(__file__).resolve().parents[2])
_REPO_ROOT_DIR = str(Path(__file__).resolve().parents[3])


class BatchMixin:
    if TYPE_CHECKING:
        _attach_gbdb_metadata: Any
        _attach_paleodb_metadata: Any
        _cancel_event: Any
        _emit_progress: Any
        _new_paper_context: Any
        _od_abandoned_papers: Any
        _od_grobid_depth: Any
        _paper_content_flags: Any
        _paper_context_scope: Any
        _paper_knowledge_graphs: Any
        _paper_range_charts: Any
        _process_one_pdf_grobid: Any
        _process_one_pdf_od: Any
        _seen_range_chart_captions: Any
        config: Any
        _worker_llm_usages: list[Any]

    def _process_one_pdf(self, pdf_path: _compat.Path) -> list[dict[str, Any]]:
        paper_id = _compat.stable_id(pdf_path)
        context = self._new_paper_context(paper_id, pdf_path, self.config.work_dir)
        with self._paper_context_scope(context):
            rows = self._process_one_pdf_in_context(context, pdf_path)
            context.rows = list(rows)
            return rows

    def _process_one_pdf_in_context(
        self, context: _compat.PaperContext, pdf_path: _compat.Path
    ) -> list[dict[str, Any]]:
        paper_id = context.paper_id
        self._emit_progress(0, 1, f"Loading {pdf_path.name}…")

        # Audit 2026-09-06 (coverage-25 run): the OD↔GROBID recursion
        # depth counter is per-THREAD and previously persisted across
        # papers; combined with the rejection-path leak it snowballed
        # until every paper after the first few on each worker was
        # instantly rejected. Reset it at every paper boundary — the
        # recursion bound is per-paper by design.
        self._od_grobid_depth.depth = 0

        # F6 (audit 2026-09-07): reset THIS paper's range-chart caption
        # dedup bucket. 2026-12-14 (audit pipeline_a P1-3): never clear the
        # whole mapping — sibling worker threads are mid-paper.
        self._seen_range_chart_captions.pop(paper_id, None)

        # ------ OpenDataLoader path (opt-in) -----------------------------------
        if self.config.extra.get("use_opendataloader", False):
            rows = self._process_one_pdf_od(paper_id, pdf_path)
        else:
            # ------ GROBID + layout path (default) -----------------------------
            rows = self._process_one_pdf_grobid(paper_id, pdf_path)

        # Audit 2026-09-05 (completeness test, Soeka incident): a paper
        # that survives ingestion but yields ZERO rows used to vanish
        # silently — nothing in run_output.warnings, nothing in the
        # export, only a console line (with a wrong path hint), and the
        # checkpoint marker was still written so a resumed batch would
        # skip it forever. Emit an ingestion-warning stub row so the
        # failure is visible in run_output.warnings (P2-7 machinery
        # keeps it alive through _finalize_rows' stub filter via the
        # ``ingestion_warning`` metadata flag) and in every exporter.
        if not rows:
            _content_flags = self._paper_content_flags.get(paper_id) or {}
            _has_plate_content = bool(
                _content_flags.get("plate_figures") or _content_flags.get("range_chart_figures")
            )
            _is_no_content = bool(_content_flags) and not _has_plate_content
            if _is_no_content:
                # 2026-12-20 live-test fix (Lawler / Liang 2021): a paper
                # with no specimen-plate figures is "no_content", not a
                # processing failure. CLI exits 0 for these.
                _stub_fid = "_ingestion_no_content"
                _stub_source = "no_content"
                _stub_error = (
                    "No radiolarian specimen figure content detected "
                    f"({_content_flags.get('figures', 0)} figure(s), "
                    "0 plate/range-chart figures)"
                )
                _stub_meta = {
                    "extraction_source": _stub_source,
                    "paper_status": "no_content",
                    "ingestion_error": _stub_error,
                    "ingestion_warning": True,
                }
            else:
                _stub_fid = "_ingestion_zero_rows"
                _stub_source = "zero_rows"
                _stub_error = (
                    "0 rows after extraction + all fallbacks; "
                    "figure-caption pairing or panel matching "
                    "rejected every detected figure"
                )
                _stub_meta = {
                    "extraction_source": _stub_source,
                    "paper_status": "failed",
                    "ingestion_error": _stub_error,
                    "ingestion_warning": True,
                }
            rows = [
                {
                    "paper_id": paper_id,
                    "figure_id": _stub_fid,
                    "panel_id": None,
                    "species": None,
                    "panel_path": None,
                    "bbox": None,
                    "confidence": 0.0,
                    "label_text": None,
                    "caption_snippet": pdf_path.name,
                    "ocr_text": None,
                    "paper_metadata": None,
                    "metadata": _stub_meta,
                }
            ]
            _compat.logger.warning(
                "paper %s (%s) produced 0 result rows; emitting %s stub (%s)",
                paper_id,
                pdf_path.name,
                _stub_fid,
                _stub_source,
            )

        # Audit 2026-09-05 (tier3-B2): the cross-figure linker used to run
        # HERE, after both inner paths had already called
        # ``_finalize_rows``. That call site was removed: (a) on the OD
        # path the stub rows carrying the linker's figure index were
        # already stripped, so the linker degraded every panel to
        # "unlinked"; (b) on the GROBID path it ran a SECOND time after
        # the pre-finalize call at the end of
        # ``_process_one_pdf_grobid``, overwriting good link_source
        # values and appending duplicate geology_links entries. Both
        # paths now call the linker exactly once, inside their inner
        # functions, before ``_finalize_rows``.

        # Audit 2026-09-05 (tier3-D3): paper-level PBDB enrichment,
        # gated on ``use_paleodb`` (default off). Runs ONCE per paper
        # on the finalized rows (dicts) so LLM-first rows — which the
        # old per-figure classical-tail placement could never reach —
        # get PBDB taxonomy too. The PaleoDB client's disk cache and
        # the unique-species dedup inside ``_attach_paleodb_metadata``
        # keep this to one HTTP lookup per unique taxon.
        if self.config.extra.get("use_paleodb") and rows:
            try:
                self._attach_paleodb_metadata(rows)
            except Exception as exc:  # defensive — PBDB must never kill a run
                _compat.logger.warning(
                    "paper-level PBDB enrichment failed for %s: %s",
                    paper_id,
                    exc,
                )

        # GBDB offline reference index (2026-10-25): complements PBDB with
        # Chinese-literature occurrence data (PBDB barely indexes Chinese
        # journals). Purely local SQLite — no network. Attach-only by
        # design: no row fields are overwritten, so consumers always know
        # a value's origin (paper text vs. GBDB reference).
        if self.config.extra.get("use_gbdb") and rows:
            try:
                self._attach_gbdb_metadata(rows)
            except Exception as exc:  # defensive — GBDB must never kill a run
                _compat.logger.warning(
                    "paper-level GBDB enrichment failed for %s: %s",
                    paper_id,
                    exc,
                )

        self._emit_progress(1, 1, f"Finished {pdf_path.name} ({len(rows)} matches)")
        # Audit 2026-09-01 (P0 A3 / architectural P0 #4 follow-up):
        # append this paper's rows to the incremental matches file
        # IMMEDIATELY so a crashed batch (SIGKILL / OOM / Ctrl-C)
        # preserves the work done so far. F19 review: this MUST be a
        # true append — the previous implementation called
        # ``write_jsonl`` (atomic REPLACE) here, so with concurrent
        # batch workers each paper's write clobbered the previous
        # one and the "incremental" file only ever held the last
        # paper's rows. True line-append is atomic on POSIX and
        # duplicated lines (re-runs) are tolerated downstream via
        # paper_id grouping + keep-last dedup in the resume merge.
        _journal_persisted = True
        try:
            _matches_path = _compat.Path(self.config.work_dir) / "manifests" / "matches.jsonl"
            for _row in rows:
                _compat.stamp_row(_row)  # 2026-11-24: row-level provenance (see stamp_row)
            _compat._append_jsonl(_matches_path, rows)
            _compat.logger.debug(
                "_process_one_pdf: appended %d rows for %s to matches.jsonl "
                "(per-paper incremental persistence)",
                len(rows),
                pdf_path.name,
            )
        except Exception:
            _journal_persisted = False
            _compat.logger.debug(
                "_process_one_pdf: per-paper matches.jsonl append failed for %s; "
                "the end-of-run write will still cover this paper",
                pdf_path.name,
                exc_info=True,
            )
        if not _journal_persisted:
            _compat.logger.warning(
                "Paper %s was not journaled; no checkpoint marker written so "
                "--resume will retry it",
                paper_id,
            )
            return rows
        # Audit 2026-09-01 (architectural P0 #4): write a per-paper
        # done marker so a crashed batch (SIGKILL / OOM / Ctrl-C)
        # can be resumed with ``extra["resume"] = True``. The marker
        # is touched AFTER the cross_figure_linker stage so a
        # resume picks up only completed work — not partial figures.
        # Failures (rows == []) still write the marker so a paper
        # with no species isn't re-tried forever; the operator can
        # delete the marker to force a re-run.
        try:
            import time as _cp_time

            from ..utils import ensure_dir as _ensure_dir

            # 2026-09-17 (v4 audit): a worker CRASH returns stub rows
            # (figure_id="_ingestion_worker_crash"). Writing a .done marker
            # for those marked broken papers as COMPLETE, so every
            # subsequent --resume skipped them (14 falsely-complete papers
            # in the v4 run). Only the CRASH-stub kind blocks the marker —
            # a legitimate zero-rows paper (_ingestion_zero_rows) still
            # earns one, otherwise resume would retry it forever.
            _has_ingestion_stub = any(
                str(r.get("figure_id", ""))
                in {
                    "_ingestion_worker_crash",
                    "_ingestion_od_cycle",
                    "_ingestion_grobid_cycle",
                    "_ingestion_od_failed",
                    "_ingestion_grobid_failed",
                }
                for r in rows
            )
            # 2026-12-14 (audit pipeline_a P1-2): the stub-id list above
            # cannot see every abort, so two more conditions block the
            # marker:
            #   (a) a mid-paper Cancel leaves a PARTIAL figure set — rows are
            #       non-empty and carry no stub, yet the paper is unfinished;
            #   (b) the OD↔GROBID depth guard returns [] on purpose, which
            #       upstream becomes an _ingestion_zero_rows stub, i.e. an id
            #       that is explicitly allowed to write the marker.
            _aborted_now = bool(self._cancel_event is not None and self._cancel_event.is_set())
            _od_abandoned = paper_id in self._od_abandoned_papers
            self._od_abandoned_papers.discard(paper_id)
            if _has_ingestion_stub or _aborted_now or _od_abandoned:
                # 2026-09-17 (Nakae probe): cycle stubs used to earn a .done
                # marker too — the paper stayed hidden from --resume forever.
                _compat.logger.warning(
                    "Paper %s did not complete (stub=%s cancelled=%s "
                    "od_abandoned=%s) — no .done marker written, resume will "
                    "retry it",
                    paper_id,
                    _has_ingestion_stub,
                    _aborted_now,
                    _od_abandoned,
                )
                return rows
            _ensure_dir(self.config.work_dir / "_checkpoints")
            _marker = self.config.work_dir / "_checkpoints" / f"{paper_id}.done"
            context.checkpoint_path = _marker
            _marker.write_text(
                f"completed_at={_cp_time.time()}\nn_rows={len(rows)}\n",
                encoding="utf-8",
            )
            # 2026-12-20 (live-test fix Task 11): the paper is complete, so
            # its per-figure checkpoint is obsolete. Removing it here means
            # deleting the .done marker to force a re-run starts clean.
            try:
                _compat._figure_checkpoint_path(self.config.work_dir, paper_id).unlink(
                    missing_ok=True
                )
            except OSError:
                _compat.logger.debug("figure checkpoint cleanup failed", exc_info=True)
        except Exception:
            _compat.logger.debug(
                "Failed to write checkpoint marker for %s; resume will re-run it",
                paper_id,
                exc_info=True,
            )
        return rows

    # ----- F19: job timing metadata -----------------------------------------

    @staticmethod
    def _write_job_meta(manifests_dir: Path, started_at: float) -> None:
        """Persist wall-clock timing next to matches.jsonl.

        The GUI / web job lists read ``job_meta.json`` to show the real
        duration of historical runs (matches.jsonl itself carries no
        timing). Best-effort: a failure here must never fail the run.
        """
        try:
            import json as _json
            import time as _time

            finished = _time.time()
            manifests_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "started_at": started_at,
                "finished_at": finished,
                "elapsed_sec": round(max(0.0, finished - started_at), 1),
            }
            (manifests_dir / "job_meta.json").write_text(
                _json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception:
            _compat.logger.debug("job_meta.json write failed", exc_info=True)

    # ----- F19: batch subprocess isolation ---------------------------------

    def _dump_worker_config(self, effective_workers: int | None = None) -> _compat.Path:
        """Serialise this run's full config for the worker subprocesses.

        Written once per batch into the work dir with mode 0600; includes
        the resolved LLM credentials that ``save_config`` would strip
        (see ``config_io.dump_worker_config``).

        2026-09-13 (high-parallelism guardrail): when
        ``llm_global_max_concurrent`` is set, the per-worker
        ``llm_max_concurrent`` in the dumped config is rewritten to
        ``global // workers`` — without it, N workers × per-worker
        concurrency fire simultaneously (16 × 8 = 128 API calls, a
        429/limit storm). ``effective_workers`` is the memory-guard-
        capped pool size; division must use the concurrency that will
        actually run, not the raw ``num_workers``. Without a global
        cap, a combined workers × llm_max_concurrent above 32 gets a
        warning pointing at the knob.

        2026-09-15: an unset ``llm_global_max_concurrent`` now defaults
        the cap to 32 instead of warning-only (the v4 rerun diagnosis
        showed the warning path still rate-limit-crashed an 8×8 run).
        """
        from dataclasses import replace as _dc_replace

        from ..config_io import dump_worker_config

        dump_cfg = self.config
        num_w = max(1, int(effective_workers or self.config.num_workers))
        # 2026-09-15 (v4 rerun diagnosis): an unset global cap used to
        # mean "off + warning only", and the warning fired per-run while
        # the 8-worker × 8-concurrent run still smashed the API rate
        # limit. The cap now DEFAULTS to 32 (auto); an explicit
        # ``llm_global_max_concurrent`` stays authoritative, and a true
        # unbounded run can pass a large value (e.g. 999).
        global_cap = int(self.config.extra.get("llm_global_max_concurrent", 0) or 0)
        if global_cap <= 0:
            global_cap = 32
        per_worker_cfg = int(self.config.extra.get("llm_max_concurrent", 8) or 8)
        per_worker = max(1, global_cap // num_w)
        if per_worker < per_worker_cfg:
            _compat.logger.info(
                "run: llm_global_max_concurrent=%d across %d workers -> "
                "per-worker llm_max_concurrent=%d",
                global_cap,
                num_w,
                per_worker,
            )
            dump_cfg = _dc_replace(
                self.config,
                extra={**self.config.extra, "llm_max_concurrent": per_worker},
            )
        # Keep resolved credentials out of shared work directories. A
        # mkstemp file in the user temp directory inherits the user's ACL on
        # Windows and mode 0600 on POSIX; run() unlinks it after workers exit.
        import tempfile

        fd, path_str = tempfile.mkstemp(prefix="rlpe_worker_", suffix=".json")
        _compat.os.close(fd)
        path = _compat.Path(path_str)
        self._worker_config_path = path
        try:
            dump_worker_config(dump_cfg, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path

    def _process_one_pdf_in_subprocess(
        self, pdf_path: _compat.Path, worker_config_path: _compat.Path
    ) -> list[dict[str, Any]]:
        """Process one PDF in a dedicated worker subprocess.

        A native crash (PaddleOCR SIGSEGV, CUDA abort, ...) takes down
        only this paper: the parent records an
        ``_ingestion_worker_crash`` stub row (visible in the web UI and
        warnings) and the batch continues. A slow/hung worker is killed
        after ``extra["batch_worker_timeout_sec"]`` (default 3600s).
        """
        import json as _json
        import subprocess as _subprocess

        from ..utils import stable_id as _stable_id

        stem = _stable_id(pdf_path)
        out_path = self.config.work_dir / "manifests" / f".worker_rows_{stem}.json"
        # 2026-09-17 (IO review): the child runs with cwd=<repo root>, so
        # any relative path handed to it resolves against the WRONG
        # directory — a relative --work-dir made every worker die with
        # FileNotFoundError on wk/manifests/.batch_worker_config.json (the
        # Ubuntu 2019 failure). Absolutize all three paths in the parent.
        cmd = [
            _compat.sys.executable,
            "-m",
            "rlpe.worker",
            "--config",
            str(_compat.Path(worker_config_path).resolve()),
            "--pdf",
            str(_compat.Path(pdf_path).resolve()),
            "--out",
            str(out_path.resolve()),
        ]
        env = _compat.os.environ.copy()
        # Make the CURRENT rlpe importable in the child (dev checkouts
        # run from src/ without an installed package).
        rlpe_parent = _RLPE_PARENT_DIR
        env["PYTHONPATH"] = rlpe_parent + _compat.os.pathsep + env.get("PYTHONPATH", "")
        # 2026-09-15 (v4 rerun diagnosis): the default timeout adapts to
        # the paper's page count (see _worker_timeout_for); an explicit
        # ``batch_worker_timeout_sec`` stays authoritative.
        _configured_timeout = self.config.extra.get("batch_worker_timeout_sec")
        timeout = _compat._worker_timeout_for(pdf_path, _configured_timeout)
        if _configured_timeout is None:
            _compat.logger.info(
                "worker timeout for %s: adaptive %ss (no explicit batch_worker_timeout_sec set)",
                pdf_path.name,
                timeout,
            )
        _worker_log_dir = _compat.Path(self.config.work_dir) / "logs"

        def _persist_worker_log(proc_obj: Any) -> None:
            """Keep the worker's stdout/stderr so LLM failures are diagnosable.

            2026-12-20 live-test fix: the subprocess output was captured and
            thrown away, so a paper's 26/44 failed LLM calls left no trace
            anywhere. Persist the last run's output under <work>/logs/.
            """
            try:
                _worker_log_dir.mkdir(parents=True, exist_ok=True)
                _txt = (proc_obj.stdout or "") + "\n" + (proc_obj.stderr or "")
                (_worker_log_dir / f"{stem}.worker.log").write_text(
                    _txt[-2_000_000:], encoding="utf-8", errors="replace"
                )
            except Exception:
                _compat.logger.debug("worker log persist failed", exc_info=True)

        try:
            proc = _compat._run_worker_process(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                cwd=_REPO_ROOT_DIR,
            )
        except _subprocess.TimeoutExpired:
            _compat.logger.error(
                "worker subprocess timed out after %ss for %s — recording crash stub",
                timeout,
                pdf_path.name,
            )
            return self._worker_crash_stub(pdf_path, stem, f"timeout after {timeout}s")
        _persist_worker_log(proc)
        if proc.returncode != 0 or not out_path.exists():
            tail = (proc.stderr or proc.stdout or "")[-400:]
            # 2026-09-12 (crash retry): a worker killed by a NATIVE crash
            # (0xC0000005 / 0xC0000139-class on Windows, SIGSEGV on POSIX)
            # is a probabilistic event — the same paper succeeds in a
            # FRESH worker process (new memory layout; observed on
            # Arrow Lake where EasyOCR/torch conv crashes ~50% of runs
            # while another LLM's timing sails through). Retry in a new
            # process up to extra["batch_worker_crash_retries"] (default
            # 3). Deterministic failures burn the same budget but are
            # capped, never looped.
            _NATIVE_CODES = {-1073741819, -11, 11, 139, 3221225477, 0xC0000139}
            retries_left = int(self.config.extra.get("batch_worker_crash_retries", 3))
            attempt = 1
            while (
                proc.returncode != 0
                and (proc.returncode in _NATIVE_CODES or -proc.returncode in _NATIVE_CODES)
                and retries_left > 0
            ):
                retries_left -= 1
                attempt += 1
                _compat.logger.warning(
                    "worker native crash for %s (exit=%s); retrying in a fresh "
                    "worker process (attempt %d, %d retries left)",
                    pdf_path.name,
                    proc.returncode,
                    attempt,
                    retries_left,
                )
                out_path.unlink(missing_ok=True)
                try:
                    proc = _compat._run_worker_process(
                        cmd,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout,
                        env=env,
                        cwd=_REPO_ROOT_DIR,
                    )
                except _subprocess.TimeoutExpired:
                    break  # timeout → fall through to the stub below
                _persist_worker_log(proc)
                if proc.returncode == 0 and out_path.exists():
                    break
            if proc.returncode != 0 or not out_path.exists():
                tail = (proc.stderr or proc.stdout or "")[-400:]
                _compat.logger.error(
                    "worker subprocess crashed (exit=%s) for %s — recording crash stub; stderr tail: %s",
                    proc.returncode,
                    pdf_path.name,
                    tail,
                )
                return self._worker_crash_stub(pdf_path, stem, f"worker exit={proc.returncode}")
        try:
            rows = _json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _compat.logger.error("worker rows unreadable for %s: %s", pdf_path.name, exc)
            return self._worker_crash_stub(pdf_path, stem, f"unreadable rows: {exc}")
        finally:
            # 2026-09-11 usage-reporting fix: the worker persists THIS
            # paper's LLM counters to a sidecar next to the rows file.
            # Merge it into the run-level accumulator so llm_usage.json
            # reflects the calls that actually happened in the child —
            # the parent's own backend is never called under
            # batch_isolation="subprocess".
            try:
                usage_path = out_path.with_suffix(".llm_usage.json")
                if usage_path.exists():
                    usage = _json.loads(usage_path.read_text(encoding="utf-8"))
                    usages = getattr(self, "_worker_llm_usages", None)
                    if usages is None:
                        self._worker_llm_usages = []
                        usages = self._worker_llm_usages
                    if isinstance(usage, dict):
                        usages.append(usage)
                    usage_path.unlink(missing_ok=True)
            except (OSError, ValueError):
                _compat.logger.debug("worker llm-usage sidecar unreadable for %s", pdf_path.name)
            # 2026-12-20 live-test fix (Liang 2021 Fig. 9): the worker now
            # writes its paper-level range-chart / knowledge-graph captures
            # to a sidecar; merge them into the parent accumulators so
            # run_output.range_charts can be populated in subprocess mode.
            try:
                art_path = out_path.with_suffix(".artifacts.json")
                if art_path.exists():
                    try:
                        _art = _json.loads(art_path.read_text(encoding="utf-8"))
                    finally:
                        art_path.unlink(missing_ok=True)
                    if isinstance(_art, dict):
                        for _pid, _charts in (_art.get("range_charts") or {}).items():
                            if isinstance(_charts, list) and _charts:
                                self._paper_range_charts.setdefault(_pid, []).extend(_charts)
                        for _pid, _kg in (_art.get("knowledge_graphs") or {}).items():
                            if _kg:
                                self._paper_knowledge_graphs[_pid] = _kg
                        # Forward worker-recorded warnings into the parent's
                        # run journal (they used to die with the process).
                        try:
                            from ..utils import record_warning as _record_worker_warning

                            for _w in _art.get("warnings") or []:
                                if not isinstance(_w, dict):
                                    continue
                                _record_worker_warning(
                                    str(_w.get("label") or "worker_warning"),
                                    str(_w.get("message") or ""),
                                    paper_id=_w.get("paper_id"),
                                )
                        except Exception:
                            _compat.logger.debug("worker warning merge failed", exc_info=True)
            except (OSError, ValueError):
                _compat.logger.debug("worker artifacts sidecar unreadable for %s", pdf_path.name)
            out_path.unlink(missing_ok=True)
        _compat.logger.info("worker subprocess OK for %s (%s rows)", pdf_path.name, len(rows))
        return rows

    @staticmethod
    def _worker_crash_stub(pdf_path: Path, stem: str, reason: str) -> list[dict[str, Any]]:
        """Ingestion-style stub so a subprocess-crashed paper stays
        visible in matches.jsonl / warnings instead of vanishing."""
        return [
            {
                "paper_id": stem,
                "figure_id": "_ingestion_worker_crash",
                "panel_id": "_WORKER_CRASH",
                "species": None,
                "panel_path": None,
                "bbox": None,
                "confidence": 0.0,
                "label_text": None,
                "caption_snippet": None,
                "metadata": {
                    "ingestion_warning": True,
                    "ingestion_error": (
                        f"worker subprocess crashed while processing {pdf_path.name}: "
                        f"{reason} (native-layer instability — re-run this paper)"
                    ),
                },
            }
        ]

    def _load_prior_rows(self, manifest_path: Path) -> list[dict[str, Any]]:
        """Load rows from a previous run's matches.jsonl (resume merge).

        2026-09-13: parsed line-by-line instead of via the
        ``"}\\n" → "},\\n"`` whole-file splice. One torn line (a
        pre-lock concurrent append, or a crash mid-write) used to make
        the whole-file JSON parse fail and silently drop EVERY prior
        row from the resume merge; bad lines are now skipped with a
        warning naming the line numbers and the good rows survive.
        """
        import json as _json

        if not manifest_path.exists():
            return []
        prior: list[dict[str, Any]] = []
        bad_lines: list[tuple[int, str]] = []
        try:
            # Strict per-line decoding prevents invalid bytes from becoming
            # U+FFFD inside otherwise valid JSON strings.
            with open(manifest_path, "rb") as fh:
                for lineno, raw_line in enumerate(fh, 1):
                    try:
                        line = raw_line.decode("utf-8").strip()
                    except UnicodeDecodeError as exc:
                        bad_lines.append(
                            (lineno, f"invalid UTF-8 at byte {exc.start}: {exc.reason}")
                        )
                        continue
                    if not line:
                        continue
                    try:
                        obj = _json.loads(line)
                    except ValueError as exc:
                        bad_lines.append((lineno, f"invalid JSON: {exc}"))
                        continue
                    if isinstance(obj, dict):
                        prior.append(obj)
        except OSError:
            _compat.logger.warning(
                "run: could not read prior %s for resume merge", manifest_path.name
            )
            return []
        if bad_lines:
            first_line, first_detail = bad_lines[0]
            _compat.logger.warning(
                "run: %s has %d unparseable line(s) (first: line %d, %s) — "
                "skipped; rows only on those lines are not carried into the merge",
                manifest_path.name,
                len(bad_lines),
                first_line,
                first_detail,
            )
        return prior

    @staticmethod
    def _is_stub_row(r: dict[str, Any]) -> bool:
        """True for ingestion-stub rows (crash/grobid/od/zero-rows
        placeholders). Mirrors ``production.export_common.is_stub_row``
        so the pipeline-level merge and the export layer agree on what
        a stub is (the export docstring documents the contract)."""
        fid = str(r.get("figure_id") or "")
        if fid.startswith("_ingestion"):
            return True
        md = r.get("metadata")
        return isinstance(md, dict) and bool(md.get("ingestion_warning"))

    def _merge_resume_rows(
        self, manifest_path: _compat.Path, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """F19: carry prior-run rows for papers NOT reprocessed this run.

        Without this, a crash + ``--resume`` chain loses every earlier
        attempt's rows from the aggregate (each attempt rewrote
        matches.jsonl with only its own papers).

        2026-10-25 (round-6 P1): stub-vs-real precedence. The export
        layer gained this in the 2026-09-26 P0 fixes, but the canonical
        aggregate did not — a crash-stub block could erase a paper's
        earlier REAL block from matches.jsonl / run_output.json (the
        web UI, DwC-A and ML exporters consume those). Rules now:
        within a paper block, stub rows never survive next to real
        rows; an all-stub block never replaces a stored real block;
        and a paper whose CURRENT run produced only stubs keeps its
        prior real rows instead of being erased.
        """
        if not bool(self.config.extra.get("resume", False)):
            return rows
        prior = self._load_prior_rows(manifest_path)
        # F19: also recover the per-paper incremental journal the
        # workers append to — it survives a parent crash between
        # papers, which the canonical file (written once, at the end
        # of a full run) does not. Keep-last per paper_id.
        incremental = self._load_prior_rows(
            _compat.Path(self.config.work_dir) / "manifests" / "matches.jsonl"
        )
        if incremental:
            # 2026-09-26 (P0 audit): the journal appends one contiguous
            # block of rows per paper execution.  Carry the LAST block
            # per paper — the previous per-LINE keep-last collapsed a
            # journal-only paper (parent crashed before the canonical
            # file was ever written) down to its single last row.
            _sentinel = object()
            # 2026-10-25 (round-7 P2): collect ALL blocks per paper, then
            # keep-last with a real-block preference. The plain keep-last
            # map let run 2's crash-stub block overwrite run 1's real
            # block BEFORE the cleaning pass below could help — the real
            # rows silently vanished from the canonical aggregate.
            blocks_all: dict[Any, list[list[dict[str, Any]]]] = {}
            order: list[Any] = []
            cur_pid: Any = _sentinel
            cur_block: list[dict[str, Any]] = []
            for r in incremental:
                pid = r.get("paper_id")
                if pid != cur_pid:
                    if cur_pid is not _sentinel and cur_block:
                        blocks_all.setdefault(cur_pid, []).append(cur_block)
                    if pid not in blocks_all:
                        order.append(pid)
                    cur_pid, cur_block = pid, []
                cur_block.append(r)
            if cur_pid is not _sentinel and cur_block:
                blocks_all.setdefault(cur_pid, []).append(cur_block)

            def _block_is_real(block: list[dict[str, Any]]) -> bool:
                return any(not _compat.RadiolarianPipeline._is_stub_row(r) for r in block)

            def _clean_block(block: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return [r for r in block if not _compat.RadiolarianPipeline._is_stub_row(r)]

            blocks: dict[Any, list[dict[str, Any]]] = {}
            for pid, blks in blocks_all.items():
                real = [b for b in blks if _block_is_real(b)]
                chosen = real[-1] if real else blks[-1]
                blocks[pid] = _clean_block(chosen)
            seen_pids = {r.get("paper_id") for r in prior}
            prior = prior + [
                r for pid in order if pid not in seen_pids for r in blocks.get(pid, [])
            ]
        if not prior:
            return rows
        current_pids = {r.get("paper_id") for r in rows}
        # Round-6 P1: papers whose current-run rows are ALL stubs (the
        # reprocess crashed) keep their prior real rows — the stub
        # block routes to failures.csv at export time.
        # Round-7 P2: only recover when a prior row set EXISTS — a
        # genuinely new stub-only paper (journal append failed, so no
        # prior copy) must KEEP its stub rows or the failure would
        # vanish from run_output / failures.csv entirely.
        prior_pids = {r.get("paper_id") for r in prior}
        current_stub_only = {
            pid
            for pid in current_pids
            if pid in prior_pids
            and all(
                _compat.RadiolarianPipeline._is_stub_row(r)
                for r in rows
                if r.get("paper_id") == pid
            )
        }
        carried = [
            r
            for r in prior
            if r.get("paper_id") not in current_pids or r.get("paper_id") in current_stub_only
        ]
        if current_stub_only:
            rows = [r for r in rows if r.get("paper_id") not in current_stub_only]
        if carried:
            carried_papers = len({r.get("paper_id") for r in carried})
            _compat.logger.info(
                "run: resume merge — carrying %d prior rows (%d papers) into the aggregate",
                len(carried),
                carried_papers,
            )
            rows = carried + rows
        return rows
