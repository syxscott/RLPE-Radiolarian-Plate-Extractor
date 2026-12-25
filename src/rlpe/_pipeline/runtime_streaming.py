from __future__ import annotations

import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat
from .gpu_scheduler import GpuSlotCancelled, shared_gpu_slot_pool

if TYPE_CHECKING:
    pass


class RuntimeStreamingMixin:
    if TYPE_CHECKING:
        _cancel_event: Any
        _collect_llm_usage: Any
        _dump_worker_config: Any
        _emit_progress: Any
        _merge_resume_rows: Any
        _paper_knowledge_graphs: Any
        _paper_morphologies: Any
        _paper_range_charts: Any
        _process_one_pdf: Any
        _process_one_pdf_in_subprocess: Any
        _write_job_meta: Any
        config: Any
        prepare_dirs: Any

    def run_streaming(self) -> Iterator[dict[str, Any]]:
        """Yield the pipeline result rows one at a time.

        Task 2.1 of the 2026-12-19 backend-extraction plan: the former
        ``run()`` body lives here and yields each row as soon as its paper
        finishes, so a caller that only persists rows (the web API, task
        2.2) never has to hold the whole batch in memory. ``run()`` stays
        the list-returning wrapper.

        The resume merge, the ``matches.jsonl`` write and the
        ``run_output.json`` / ``llm_usage.json`` / ``manifest.json``
        sidecars all still run exactly once, after every row has been
        yielded. ``seen`` tracks the rows already handed to the caller so
        the resume merge only re-yields the prior-run rows it carries in
        (never a row the caller has already seen). The generator's raw
        yields are the streamed rows; the final merged aggregate that
        ``run()`` returns is recorded on ``self._last_run_rows``.
        """
        # Task 2.1 (fix): the final merged row list. ``run()`` returns this
        # aggregate (stub-only exclusion + carried-first ordering) while this
        # generator still streams rows incrementally to streaming callers.
        self._last_run_rows: list[dict[str, Any]] = []
        self.prepare_dirs()
        pdf_files = sorted(self.config.pdf_dir.glob("*.pdf"))
        if not pdf_files:  # empty batch: nothing to stream
            return

        # Phase 42: cooperative cancellation. If the caller passes
        # a ``cancel_event`` (threading.Event), we check it between
        # PDFs. Setting the event causes us to cancel all in-flight
        # futures and return the rows processed so far — much
        # friendlier than raising KeyboardInterrupt.
        cancel_event = self._cancel_event

        rows: list[dict[str, Any]] = []
        # Task 2.1: ids of the rows already yielded to the caller, so the
        # resume merge at the end never re-yields a row it has seen.
        seen: set[int] = set()
        total = len(pdf_files)
        completed = 0
        # F19: wall-clock timing for job_meta.json (the GUI / web job
        # lists read this to show the real duration of historical runs).
        run_started_at = time.time()
        # Fire one initial tick so the UI can show "started" before the first
        # PDF actually finishes.
        self._emit_progress(0, total, f"Starting pipeline ({total} PDF(s))")
        # Phase 59 (Bug 2.3): pool lifecycle is now manual so the
        # cancel branch can call ``pool.shutdown(wait=False,
        # cancel_futures=True)``. The previous ``with ThreadPoolExecutor(...)``
        # form called ``shutdown(wait=True)`` on exit, which blocked
        # until every running worker (especially long LLM API calls)
        # had finished — a 30s sleep per PDF meant 4 PDFs blocked for
        # 2 minutes after the user clicked Cancel.
        cancelled_fast = False  # audit 2026-07-26 M6: set by the cancel branch
        # 2026-09-13 (high-parallelism guardrails): isolation is read
        # BEFORE pool creation so the memory guard can cap the pool —
        # under subprocess isolation each paper is a full python
        # process (torch + OCR + SAM2), and a worker count beyond what
        # RAM supports just thrashes the page file. inprocess mode
        # shares one process, so the guard does not apply there.
        isolation = str(self.config.extra.get("batch_isolation", "inprocess"))
        pool_workers = max(1, int(self.config.num_workers))
        if isolation == "subprocess":
            mem_raw = self.config.extra.get("batch_worker_memory_mb", 2048)
            try:
                per_worker_mb = int(mem_raw or 0)
            except (TypeError, ValueError):
                _compat.logger.debug(
                    "run: bad batch_worker_memory_mb=%r — falling back to 2048",
                    mem_raw,
                )
                per_worker_mb = 2048
            total_mb = None
            effective_raw = self.config.extra.get("effective_memory_mb")
            if effective_raw is not None:
                try:
                    effective_mb = int(effective_raw)
                except (TypeError, ValueError):
                    _compat.logger.debug(
                        "run: bad effective_memory_mb=%r — falling back to host RAM",
                        effective_raw,
                    )
                else:
                    if effective_mb > 0:
                        total_mb = effective_mb
            if total_mb is None:
                total_mb = _compat._total_physical_memory_mb()
            capped = _compat._memory_capped_workers(pool_workers, total_mb, per_worker_mb)
            if capped < pool_workers:
                _compat.logger.warning(
                    "run: memory guard reduced batch workers %d -> %d "
                    "(total RAM %s MB, per-worker estimate %d MB; "
                    "set batch_worker_memory_mb=0 to disable the guard)",
                    pool_workers,
                    capped,
                    total_mb,
                    per_worker_mb,
                )
                pool_workers = capped
        pool = ThreadPoolExecutor(max_workers=pool_workers)
        gpu_pool = None
        try:
            # Audit 2026-09-01 (architectural P0 #4): per-paper
            # checkpoint + --resume. Read each ``_checkpoints/<stem>.done``
            # marker BEFORE submitting the future so an interrupted
            # previous run can pick up where it left off. Use
            # ``extra[\"resume\"] = False`` (default) to opt out for
            # clean reruns. The marker is written by
            # ``_process_one_pdf`` after a successful PDF completion.
            checkpoint_dir = self.config.work_dir / "_checkpoints"
            done_markers: dict[str, Path] = {}
            for p in pdf_files:
                stem = _compat.stable_id(p)
                marker = checkpoint_dir / f"{stem}.done"
                done_markers[stem] = marker
            resume = bool(self.config.extra.get("resume", False))
            pending_pdfs = []
            # 2026-09-15 (external review): the same paper uploaded twice
            # under different filenames ("… Omolon Massif [Rev Micropal
            # 67].pdf" vs "… boreal radiolarians.pdf") hashes to two
            # paper_ids (stable_id is a content hash of the FILE, and the
            # scans differ byte-wise) and produced two identical extraction
            # sets. Pre-flight each pending PDF's first pages and skip one
            # of a title-fingerprint collision. The fingerprint store is
            # persisted next to the manifests so per-paper worker runs
            # (one PDF per invocation) still see earlier papers.
            _fp_store_path = self.config.work_dir / "manifests" / ".title_fingerprints.json"
            _title_fps: dict[str, str] = {}
            try:
                if _fp_store_path.exists():
                    _title_fps = json.loads(_fp_store_path.read_text(encoding="utf-8"))
            except Exception:
                _title_fps = {}
            _fps_dirty = False
            for p in pdf_files:
                stem = _compat.stable_id(p)
                if resume and done_markers[stem].exists():
                    _compat.logger.info(
                        "run: skipping %s — checkpoint exists at %s (resume=True)",
                        p.name,
                        done_markers[stem],
                    )
                    continue
                # F19 perf: papers already checkpointed were skipped
                # ABOVE, so this fingerprint read only runs for pending
                # PDFs (a restart used to re-hash every completed PDF
                # — thousands of parses — before any new work).
                _fp = _compat._pdf_title_fingerprint(p)
                if _fp:
                    _prior = _title_fps.get(_fp)
                    if _prior and _prior != stem:
                        _compat.logger.warning(
                            "run: skipping %s — title fingerprint matches already-"
                            "processed paper %s (duplicate upload of the same article)",
                            p.name,
                            _prior,
                        )
                        from ..utils import _WARNINGS, _WARNINGS_LOCK  # noqa: PLC0415

                        with _WARNINGS_LOCK:
                            _WARNINGS.append(
                                {
                                    "label": "duplicate_paper_skipped",
                                    "paper_id": stem,
                                    "message": (
                                        f"{p.name} is a duplicate upload of paper {_prior} "
                                        "(same title fingerprint); skipped"
                                    ),
                                    "timestamp": time.time(),
                                }
                            )
                        # Mark done so --resume doesn't retry it.
                        try:
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            done_markers[stem].write_text("duplicate", encoding="utf-8")
                        except Exception:
                            _compat.logger.debug("duplicate checkpoint write failed", exc_info=True)
                        continue
                    if _prior != stem:
                        _title_fps[_fp] = stem
                        _fps_dirty = True
                pending_pdfs.append(p)
            if _fps_dirty:
                try:
                    _fp_store_path.parent.mkdir(parents=True, exist_ok=True)
                    _fp_store_path.write_text(
                        json.dumps(_title_fps, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except Exception:
                    _compat.logger.debug("title fingerprint store write failed", exc_info=True)
            if not pending_pdfs:
                _compat.logger.info("run: all PDFs already checkpointed; nothing new to process")
            # F19: batch isolation. "subprocess" runs each paper in a
            # dedicated ``python -m rlpe.worker`` process so a native
            # crash (the recurring PaddleOCR SIGSEGV) kills at most ONE
            # paper instead of the whole batch; the parent collects rows
            # from every paper and writes the aggregate once.
            # (2026-09-13: ``isolation`` is now read before pool creation
            # for the memory guard; reused here.)
            gpu_ids = tuple(int(item) for item in self.config.extra.get("gpu_ids", []))
            workers_per_gpu = int(self.config.extra.get("workers_per_gpu", 1))
            if gpu_ids and isolation != "subprocess":
                # 2026-12-26 (review fix 1): judge ONLY the GPUs THIS run
                # was assigned. extra["gpu_count"] is the number of cards
                # DETECTED on the host (4 on the reference box), not the
                # number of cards this run uses, so consulting it rejected
                # a legitimate single-GPU-0 in-process run.
                if len(gpu_ids) > 1 or gpu_ids[0] != 0:
                    raise ValueError(
                        "in-process GPU execution supports exactly one physical "
                        f"GPU (GPU 0); this run was assigned {list(gpu_ids)} — "
                        "use batch_isolation='subprocess' for multi-GPU or "
                        "nonzero GPU ids"
                    )
                if self.config.yolo_device == "auto":
                    self.config.yolo_device = "0"
                if self.config.sam2_device == "auto":
                    self.config.sam2_device = "cuda"
                    # 2026-12-26 (review fix 6): the segmenter was built
                    # in RuntimeInitMixin.__init__ with its OWN copy of
                    # sam2_device, so updating PipelineConfig alone never
                    # reached the live segmenter. Sync it here, before any
                    # segmentation call can lazy-init SAM2.
                    segmenter = getattr(self, "segmenter", None)
                    seg_config = getattr(segmenter, "config", None)
                    if seg_config is not None and hasattr(seg_config, "sam2_device"):
                        seg_config.sam2_device = "cuda"
            gpu_pool = shared_gpu_slot_pool(gpu_ids, workers_per_gpu)
            if isolation == "subprocess":
                worker_config_path = self._dump_worker_config(effective_workers=pool_workers)

            def _submit_with_gpu(pdf_path: Path) -> list[dict[str, Any]]:
                if cancel_event is not None and cancel_event.is_set():
                    raise _compat.PipelineCancelledError("cancelled before GPU slot acquisition")
                try:
                    gpu_id = gpu_pool.acquire(cancel_event=cancel_event)
                except GpuSlotCancelled as exc:
                    raise _compat.PipelineCancelledError(
                        "cancelled while waiting for GPU slot"
                    ) from exc
                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _compat.PipelineCancelledError("cancelled after GPU slot acquisition")
                    if isolation == "subprocess":
                        return self._process_one_pdf_in_subprocess(
                            pdf_path,
                            worker_config_path,
                            gpu_id=gpu_id,
                            runtime_profile=self.config.extra,
                        )
                    return self._process_one_pdf(pdf_path)
                finally:
                    gpu_pool.release(gpu_id)

            submit_fn = _submit_with_gpu
            # 2026-09-13 (high-parallelism): stagger the initial wave of
            # subprocess spawns (auto: 15s at 8+ workers) so N workers
            # don't import torch / load OCR+SAM2 checkpoints at the same
            # instant. cancel_event is polled between spawns so a cancel
            # during the ramp stops submitting immediately.
            stagger_raw = self.config.extra.get("batch_spawn_stagger_sec", -1)
            try:
                stagger = _compat._effective_spawn_stagger(
                    float(stagger_raw), isolation, pool_workers
                )
            except (TypeError, ValueError):
                _compat.logger.debug(
                    "run: bad batch_spawn_stagger_sec=%r — falling back to auto",
                    stagger_raw,
                )
                stagger = _compat._effective_spawn_stagger(-1.0, isolation, pool_workers)
            futures: dict = {}
            if stagger > 0 and isolation == "subprocess":
                _compat.logger.info(
                    "run: staggering subprocess spawns by %.0fs (ramping up %d workers)",
                    stagger,
                    len(pending_pdfs),
                )
                for i, p in enumerate(pending_pdfs):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    # Stagger only the INITIAL wave: submissions beyond
                    # pool_workers just sit in the queue anyway, and
                    # sleeping between them would delay queueing (and
                    # cancel responsiveness) by stagger × (pending-pool)
                    # for large batches — ~22 min at 88 papers / N=16.
                    if 0 < i < pool_workers:
                        time.sleep(stagger)
                    futures[pool.submit(submit_fn, p)] = p
            else:
                futures = {pool.submit(submit_fn, p): p for p in pending_pdfs}
            try:
                # Phase 42: also check cancel_event at the top of the
                # loop so a Cancel that arrives BEFORE any PDF
                # completes still short-circuits the run.
                for fut in as_completed(futures):
                    if cancel_event is not None and cancel_event.is_set():
                        # Phase 59 (Bug 2.3): fast shutdown. Cancel
                        # any futures that haven't started yet and
                        # return immediately — don't wait for running
                        # workers (they may be stuck in an LLM API
                        # call with a 30s+ timeout).
                        self._emit_progress(
                            completed,
                            total,
                            f"Cancelled by user after {completed}/{total} PDFs",
                        )
                        # Audit 2026-07-26 M6+M7: mark fast-shutdown so
                        # the finally block does NOT call shutdown(wait=True).
                        # Do NOT replace matches.jsonl here: running workers may
                        # still hold append handles, and late appends would land
                        # in the old inode on POSIX or fail replacement on
                        # Windows. The per-paper journal is the durable handoff
                        # for the next --resume merge.
                        cancelled_fast = True
                        pool.shutdown(wait=False, cancel_futures=True)
                        for done_fut in list(futures):
                            if not done_fut.done() or done_fut.cancelled():
                                continue
                            try:
                                for _r in done_fut.result():
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                            except Exception:
                                _compat.logger.debug(
                                    "cancelled worker result discarded", exc_info=True
                                )
                        # 2026-12-14 (audit pipeline_a P1-1): the old code
                        # returned right here, so nothing was merged, stamped
                        # or written: the returned rows were not the rows on
                        # disk, yet both gui/pipeline_worker.py and
                        # gui/main_window.py document this path as having
                        # written matches.jsonl already. Workers append their
                        # own rows to matches.jsonl as they finish, so give
                        # in-flight appenders a bounded grace period and then
                        # fall through to the SAME tail as a normal run -
                        # matches.jsonl, the manifest and run_output.json then
                        # describe exactly the rows we hand back. Workers that
                        # outlive the grace period keep the old behaviour (the
                        # per-paper journal is the durable --resume handoff).
                        if _compat._drain_pool_writers(futures, _compat._CANCEL_DRAIN_TIMEOUT):
                            break
                        _compat.logger.warning(
                            "cancel: %d paper(s) still running after %.0fs; "
                            "leaving the aggregate to the per-paper journal",
                            _compat._pending_futures(futures),
                            _compat._CANCEL_DRAIN_TIMEOUT,
                        )
                        # Generator: the rows above were already yielded; ending
                        # the generator here skips the aggregate tail exactly as
                        # the old early ``return rows`` did. ``run()`` returns
                        # these rows, so record them.
                        self._last_run_rows = rows
                        return
                    pdf = futures[fut]
                    if fut.cancelled():
                        # Future was cancelled (e.g. the API sent a cancel
                        # request and the executor pre-empted the worker).
                        # Don't try to extract a result and don't log a
                        # spurious "PDF processing failed" line.
                        completed += 1
                        continue
                    try:
                        result_rows = fut.result()
                    except (KeyboardInterrupt, SystemExit, _compat.PipelineCancelledError):
                        # User-initiated cancellation or PipelineCancelledError.
                        # Cancel in-flight workers and propagate so the CLI exits
                        # with a proper traceback and the API can flip the job
                        # to ``cancelled`` (the API's own cancel path doesn't
                        # go through ``run()``, but the API may also be
                        # wrapping this method).
                        cancelled_fast = True  # audit M6: don't let finally wait=True
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    except Exception:
                        _compat.logger.exception(
                            "PDF processing failed; continuing with remaining PDFs"
                        )
                        # 2026-10-24 (code audit D1): a failed PDF used to be
                        # log-and-skip — the only recovery was a manual
                        # --resume. Transient failures (LLM network blip,
                        # GROBID warm-up OOM) are the common case, so retry
                        # each failed paper exactly once, synchronously, and
                        # only while the run is not being cancelled. A
                        # deterministic failure (corrupt PDF) just pays one
                        # extra attempt before the stub/`--resume` path.
                        if not (cancel_event is not None and cancel_event.is_set()):
                            try:
                                retry_rows = submit_fn(pdf)
                            except Exception:
                                _compat.logger.exception(
                                    "retry also failed for %s; giving up (use --resume)",
                                    pdf.name,
                                )
                            else:
                                for _r in retry_rows:
                                    rows.append(_r)
                                    seen.add(id(_r))
                                    yield _r
                    else:
                        for _r in result_rows:
                            rows.append(_r)
                            seen.add(id(_r))
                            yield _r
                    completed += 1
                    self._emit_progress(
                        completed,
                        total,
                        f"Processed {pdf.name} ({len(rows)} matches so far)",
                    )
            except (KeyboardInterrupt, SystemExit):
                # Same handling if the cancel happens between ``as_completed``
                # yields (e.g. signal handler fires while we're idle waiting
                # for the next future).
                cancelled_fast = True  # audit M6: don't let finally wait=True
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        finally:
            # Audit 2026-07-26 M6: honour the cancel branch's
            # fast-shutdown intent - use wait=False when cancelled so
            # we don't block on in-flight LLM calls; otherwise wait=True
            # so remaining futures drain cleanly.
            try:
                pool.shutdown(wait=not cancelled_fast)
            except Exception:
                # shutdown may already have been called from the cancel
                # branch — ignore the resulting RuntimeError.
                pass
            if gpu_pool is not None:
                gpu_pool.close()
            if isolation == "subprocess":
                # The worker config contains resolved credentials. It is
                # only needed while child processes are running.
                try:
                    worker_config_path = getattr(self, "_worker_config_path", None)
                    if worker_config_path is not None:
                        worker_config_path.unlink(missing_ok=True)
                except OSError:
                    _compat.logger.debug("worker config cleanup failed", exc_info=True)

        manifest_path = self.config.manifests_dir() / "matches.jsonl"
        # F19: resume merge FIRST so the aggregate (matches.jsonl AND
        # run_output.json, built from ``rows`` below) carries prior
        # attempts' papers too.
        rows = self._merge_resume_rows(manifest_path, rows)
        # Task 2.1 (fix): ``run()`` returns the merged aggregate, not the raw
        # stream — the merge drops stub-only current rows and prepends carried
        # prior rows, which the pre-change ``run()`` also did.
        self._last_run_rows = rows
        # Task 2.1: the merge may carry prior-run rows for papers this run
        # did not reprocess. Those were never yielded, so hand them to the
        # caller now; the rows this run produced were already streamed.
        for _row in rows:
            if id(_row) not in seen:
                yield _row
        # 2026-11-24: a row published or merged on its own must say which
        # code produced it — run_output.json records that only once per run,
        # and matches.jsonl is what the production exports consume.
        # ``setdefault`` keeps the stamps of the run that produced a
        # resumed row.
        for _row in rows:
            _compat.stamp_row(_row)
        _compat.write_jsonl(manifest_path, rows)
        self._write_job_meta(manifest_path.parent, run_started_at)
        # Canonical data package (matches.jsonl is raw per-row; run_output.json
        # is the validated, deduped, schema-shaped bundle that downstream
        # consumers — web UI, CSV/DwC-A exporters, ML splits — read from).
        # We swallow any error here so a broken ``run_output.json`` never
        # invalidates the row-level ``matches.jsonl`` that other tooling
        # already depends on.
        run_output_path = manifest_path.parent / "run_output.json"
        if rows:
            try:
                match_results = [_compat.match_result_from_dict(d) for d in rows]
                provenance_internal = _compat.build_provenance(self.config, pdf_files)
                # 2026-12-20 live-test fix (Liang 2021): manifest.json read
                # self._git_commit which nothing ever assigned, so every
                # manifest said git_commit=null while run_output.provenance
                # carried the commit. Mirror the provenance values.
                self._git_commit = getattr(provenance_internal, "git_commit", None)
                self._git_dirty = getattr(provenance_internal, "git_dirty", None)
                provenance_record = _compat.ProvenanceRecord(**provenance_internal.to_dict())
                # Audit 2026-08-02: forward Stage-6 morphology records
                # collected by ``_apply_morphology_enrichment`` into
                # the canonical RunOutput. ``_paper_morphologies`` is
                # keyed by paper_id; flatten into a single list. An
                # empty list is the no-op path (Stage 6 off / no
                # paper-level work fired).
                paper_morphologies: list[dict[str, Any]] = []
                for recs in self._paper_morphologies.values():
                    paper_morphologies.extend(recs)
                # 2026-12-19 (P2): the per-paper dicts are drained into the
                # lists above; drop them so a large batch does not hold both.
                self._paper_morphologies.clear()
                # Audit 2026-09-05 (tier3-C4): drain the knowledge-graph
                # and range-chart captures into the canonical RunOutput.
                paper_knowledge_graphs: list[dict[str, Any]] = [
                    kg for kg in self._paper_knowledge_graphs.values() if kg
                ]
                paper_range_charts: list[dict[str, Any]] = []
                for charts in self._paper_range_charts.values():
                    paper_range_charts.extend(charts)
                self._paper_knowledge_graphs.clear()
                self._paper_range_charts.clear()
                # 2026-12-19 (P2): stream the panels array instead of
                # materialising the whole RunOutput dict + its serialised
                # string. The writer returns the data-inventory counts the
                # manifest needs, so nothing is lost.
                from ..converters import write_run_output_streaming

                _run_output_inventory = write_run_output_streaming(
                    run_output_path,
                    provenance_record,
                    match_results,
                    paper_morphologies=paper_morphologies,
                    paper_knowledge_graphs=paper_knowledge_graphs,
                    paper_range_charts=paper_range_charts,
                    # 2026-11-24: batch-level engine composition — an LLM
                    # outage degrades rows to the classical engine with only
                    # a per-row label; this makes "mostly fallback" visible.
                    engine_mix=_compat.engine_mix(rows),
                )
                del match_results
            except Exception:
                # Never leave a previous run's bundle behind after the
                # current bundle failed: downstream readers would otherwise
                # present stale results as if they belonged to this run.
                try:
                    run_output_path.unlink(missing_ok=True)
                except OSError:
                    _compat.logger.warning("Failed to remove stale run_output.json", exc_info=True)
                _compat.logger.exception(
                    "Failed to write run_output.json; matches.jsonl is unaffected"
                )
            # Run-level LLM usage sidecar. Independent of RunOutput schema
            # so /system/llm-status and the audit trail can see the actual
            # LLM call / token / cost totals even before the per-row
            # propagation lands. Failures here must NEVER invalidate
            # matches.jsonl / run_output.json.
            try:
                from ..llm_usage import merge_llm_usage

                summary = self._collect_llm_usage()
                # 2026-09-11 usage-reporting fix: under
                # batch_isolation="subprocess" the real LLM calls (and
                # their counters) live in the worker children; merge the
                # per-paper sidecars the parent collected so the
                # sidecar reflects the true run totals instead of an
                # all-zeros record from the parent's untouched backend.
                worker_usages = getattr(self, "_worker_llm_usages", None) or []
                if worker_usages:
                    summary = merge_llm_usage([summary, *worker_usages])
                if summary:
                    _compat._safe_write_json(manifest_path.parent / "llm_usage.json", summary)
            except Exception:
                _compat.logger.exception(
                    "Failed to write llm_usage.json; matches.jsonl is unaffected"
                )
        # Audit 2026-09-01 (Step 2): drain the _safe_call warnings
        # accumulated during this run and (a) write a top-level
        # ``manifest.json`` next to ``run_output.json`` so a triage
        # grep can spot the failure surface without loading the
        # whole run, and (b) merge the warning list into the
        # in-memory RunOutput so the manifest.json warnings block
        # reflects the same data the export scripts would see. The
        # manifest is intentionally small and
        # HUMAN-READABLE — it complements ``run_output.json`` which is
        # machine-readable schema.
        try:
            import time as _t

            # Audit 2026-09-03 (BLOCKER-#2 follow-up #2): the
            # operator's 21:39 zhang2014 re-run had ``n_rows=0`` but
            # ``warnings=[]`` because OpenDataLoader *did* extract 6
            # images and 2 captions — the bug was downstream in the
            # figure-caption pairing or panel-matching stage where
            # no row survived. The OD-only check we added earlier
            # (`if not figures: emit warning`) is insufficient when
            # figures exist but every downstream stage rejects them.
            # Emit a catch-all warning here whenever we processed
            # papers yet produced 0 rows — that covers the pairing,
            # matching, species-name-resolution, and OD-FIGURE-
            # EMPTY failure modes in one place. The operator will see
            # ``pipeline_finished_zero_rows`` in ``manifest.warnings``
            # and immediately know that the run did NOT fail at the
            # ``finished_ok.emit`` layer (PySide6 GUI sees status=done)
            # but also did NOT produce usable data.
            if total > 0 and not rows:
                try:
                    from ..utils import _WARNINGS as _W
                    from ..utils import _WARNINGS_LOCK as _L

                    _w_msg = (
                        f"Pipeline processed {total} PDF(s) but produced "
                        f"0 result rows. Downstream figure-caption pairing, "
                        f"panel-matching, or species-name resolution may "
                        f"have rejected every detected figure. Check "
                        f"{self.config.resolved_output_dir() / 'od_output'} "
                        f"for the structural tree and "
                        f"``matches.jsonl`` (likely empty) for the actual "
                        f"stage that produced zero output."
                    )
                    with _L:
                        _W.append(
                            {
                                "label": "pipeline_finished_zero_rows",
                                "paper_id": None,
                                "message": _w_msg,
                                "timestamp": _t.time(),
                            }
                        )
                    _compat.logger.warning(_w_msg)
                except Exception:
                    # 2026-10-24 (code audit): failing to RECORD a warning
                    # must not itself be silent — the run would otherwise
                    # look clean while a diagnostic was lost.
                    _compat.logger.warning(
                        "Failed to append pipeline_finished_zero_rows warning to the run journal",
                        exc_info=True,
                    )

            import platform as _platform

            from .. import __version__ as _rlpe_version
            from ..utils import drain_warnings as _drain_warnings

            _run_warnings = _drain_warnings()
            _manifest = {
                "schema_version": "1.0",
                "n_papers": total,
                "n_rows": len(rows),
                "completed_at": _t.time(),
                "warnings": _run_warnings,
                # 2026-11-24: this read a ``_config_hash`` attribute that
                # nothing ever defined, so every manifest said None.
                "config_hash": _compat.config_hash(self.config),
                "engine_mix": _compat.engine_mix(rows),
                # Git commit + ( snapshot — the previous ``run_output.json``
                # carried these via the ProvenanceRecord but the
                # manifest didn't, so a 5-paper batch run looked
                # identical in the manifest regardless of which
                # commit produced it. Pulled here from
                # ``build_provenance`` so the manifest is
                # self-describing for audit purposes.
                "git_commit": getattr(self, "_git_commit", None),
                "git_dirty": getattr(self, "_git_dirty", None),
                # 2026-12-20 (D): self-describing provenance — package
                # version, interpreter, prompt registry, OCR/LLM settings
                # and determinism knobs. Never records credentials.
                "rlpe_version": _rlpe_version,
                "python_version": _platform.python_version(),
                "prompt_registry_version": _compat.get_prompt_registry_version(),
                "ocr_backend": getattr(self.config, "ocr_backend", None),
                "ocr_lang": self.config.extra.get("ocr_lang"),
                "llm_backend": self.config.extra.get("llm_backend"),
                "llm_model": self.config.extra.get("llm_model"),
                "llm_max_output_tokens": self.config.extra.get("llm_max_output_tokens"),
                "deterministic": self.config.extra.get("deterministic"),
                "deterministic_seed": self.config.extra.get("deterministic_seed"),
            }
            # 2026-09-12 (data inventory): count EVERY output dimension,
            # not just matches rows — a run whose matches.jsonl is thin
            # may still have produced taxa / geology contexts /
            # localities / paleo coordinates / knowledge-graph edges /
            # range charts. Previously "how much data did I get" could
            # only be answered by opening run_output.json and counting
            # by hand.
            try:
                # 2026-12-19 (P2): the streaming writer returns the same
                # counts, so the manifest no longer needs the document.
                _inv = locals().get("_run_output_inventory")
                if not isinstance(_inv, dict):
                    _inv = {"matches_rows": len(rows)}
                _manifest["data_inventory"] = _inv
                # 2026-09-14 (ruff F821): this used to call cli.py's
                # ``_flush_print`` without importing it — a latent
                # NameError silently eaten by the except below.
                _compat.logger.info(
                    "data_inventory: " + ", ".join(f"{k}={v}" for k, v in _inv.items() if v)
                )
            except Exception:
                _compat.logger.debug("data_inventory build failed", exc_info=True)
            _compat._safe_write_json(manifest_path.parent / "manifest.json", _manifest)
        except Exception:
            _compat.logger.exception("Failed to write manifest.json; run_output.json is unaffected")
        self._emit_progress(total, total, f"Done — {len(rows)} matches")
