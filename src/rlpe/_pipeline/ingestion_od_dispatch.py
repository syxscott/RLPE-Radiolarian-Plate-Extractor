from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

from . import _compat


class IngestionOdDispatchMixin:
    if TYPE_CHECKING:
        _cancel_event: Any
        _process_region: Any
        config: Any

    def _od_dispatch_plate_work(
        self,
        paper_id: str,
        results: list[dict[str, Any]],
        plate_work_items: list[dict[str, Any]],
        section_links: dict[str, list[dict[str, Any]]],
        knowledge_graph: dict[str, Any] | None,
        prefetched_caption_pairs: dict[str, list],
        od_result: Any,
        skip_reasons: dict[str, int],
    ) -> list[dict[str, Any]]:
        """Run plate work items sequentially or in a bounded thread pool."""
        # 2026-12-20 live-test fix (Liang 2021): figures skipped as non-plate
        # (photo / other / unreadable) were only visible in DEBUG logs. Record
        # one run-level warning so the export shows WHICH figures were skipped
        # and why, instead of silently omitting them from figures[].
        if skip_reasons:
            try:
                from ..utils import record_warning as _record_skip_warning

                _record_skip_warning(
                    "non_plate_figures_skipped",
                    "skipped figures: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(skip_reasons.items())),
                    paper_id=paper_id,
                )
            except Exception:
                _compat.logger.debug("skip_reasons warning failed", exc_info=True)

        # ---- speed fix A: parallel dispatch of plate work items ----------
        # Each figure's LLM chain (batch-parsed caption consumption,
        # LLM-first extraction, classical matching) is independent of the
        # other figures'. Concurrency is bounded by llm_max_concurrent —
        # the shared backend semaphore absorbs the fan-out.
        def _plate_region_img(item: dict[str, Any]) -> Any:
            """Decode a plate figure on demand.

            2026-12-14 (pipeline_a P2-6): the work item used to carry the
            decoded array (``region_img``) for EVERY figure until the parallel
            dispatch ran, so peak memory grew with the plate count - a
            4000x3000 plate is ~36 MB, so a 40-plate paper held ~1.4 GB per
            worker before the first LLM call. ``region_img`` is exactly
            ``imread_unicode(primary_path)`` (see the candidate loop above), so
            the item now carries the path and the array is decoded inside the
            worker and released when that figure is done.

            Returns ``None`` when the file is gone or unreadable; the caller
            skips that figure instead of crashing on ``None.shape``.
            """
            path = item.get("primary_path")
            if not path:
                return None
            return _compat.imread_unicode(path)

        def _stamp_plate_match(
            m: dict[str, Any], item: dict[str, Any], fm: list[dict[str, Any]]
        ) -> None:
            meta = m.get("metadata", {})
            meta["extraction_source"] = "opendataloader"
            meta["figure_type"] = item["fig_type"]
            if item["primary_path"] is not None:
                meta["image_path"] = item["primary_path"]
                meta["figure_image_path"] = item["primary_path"]
            meta["panel_ids"] = [other.get("panel_id") for other in fm if other.get("panel_id")]
            if not meta.get("extraction_method"):
                meta["extraction_method"] = "heuristic"
            m["metadata"] = meta

        # 2026-12-20 (live-test fix Task 11): per-figure checkpoint replay.
        # A crashed/retried paper (same work_dir, no .done marker yet) replays
        # figures whose rows were already checkpointed instead of re-paying
        # their LLM calls. If the .done marker already exists, this is a
        # deliberate re-run of a completed paper -> drop the stale checkpoint.
        _fig_ckpt_path = _compat._figure_checkpoint_path(self.config.work_dir, paper_id)
        _fig_done_marker = self.config.work_dir / "_checkpoints" / f"{paper_id}.done"
        if _fig_done_marker.exists() and _fig_ckpt_path.exists():
            try:
                _fig_ckpt_path.unlink()
            except OSError:
                _compat.logger.debug("stale figure checkpoint unlink failed", exc_info=True)
        _figure_ckpt = _compat._load_figure_checkpoint(_fig_ckpt_path)
        if _figure_ckpt:
            _compat.logger.info(
                "figure checkpoint %s: replaying %d cached figure(s)",
                paper_id,
                len(_figure_ckpt),
            )
        if (
            plate_work_items
            and not (self._cancel_event is not None and self._cancel_event.is_set())
            and self.config.extra.get("parallel_figures", True)
            and len(plate_work_items) > 1
        ):
            max_conc = 8
            _raw_conc = self.config.extra.get("llm_max_concurrent", 8)
            if isinstance(_raw_conc, int) and _raw_conc > 0:
                max_conc = _raw_conc
            _executor = ThreadPoolExecutor(max_workers=min(max_conc, len(plate_work_items)))

            def _run_plate(item: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    return item["fig_idx"], []
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    # Task 11: replay a figure finished before the crash.
                    return item["fig_idx"], _figure_ckpt[_fid]
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    _compat.logger.warning(
                        "parallel figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    return item["fig_idx"], []
                try:
                    fm = self._process_region(
                        paper_id=paper_id,
                        figure_id=item["pair"].figure_id,
                        caption=item["caption"],
                        region_img=_item_img,
                        region=item["region"],
                        figure_index=item["fig_idx"],
                        section_links=section_links,
                        grobid_sections=od_result.fulltext_sections,
                        knowledge_graph=knowledge_graph,
                        best_page_index=item["pair"].page_number,
                        paper_metadata=od_result.paper_metadata,
                        prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                    )
                except Exception:
                    _compat.logger.warning(
                        "parallel figure %s failed; skipping",
                        item["pair"].figure_id,
                        exc_info=True,
                    )
                    return item["fig_idx"], []
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                # Task 11: persist the finished figure before releasing it
                # so a mid-paper crash cannot lose its LLM work.
                _compat._append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                return item["fig_idx"], fm

            try:
                # Task 11: cached figures are filled in before submitting,
                # so only uncached figures are dispatched to the pool.
                _by_idx: dict[int, list[dict[str, Any]]] = {}
                _to_submit: list[dict[str, Any]] = []
                for item in plate_work_items:
                    _fid = str(item["pair"].figure_id)
                    if _fid in _figure_ckpt:
                        _by_idx[item["fig_idx"]] = _figure_ckpt[_fid]
                    else:
                        _to_submit.append(item)
                _futures = {
                    _executor.submit(_run_plate, item): item["fig_idx"] for item in _to_submit
                }
                # 2026-09-17 (self-review): collect then extend in FIGURE
                # order — as_completed order is nondeterministic, and
                # downstream passes (_cross_figure_reassign) are
                # order-sensitive.
                for _fut in as_completed(_futures):
                    _idx, _matches = _fut.result()
                    _by_idx[_idx] = _matches
                for _idx in sorted(_by_idx):
                    results.extend(_by_idx[_idx])
                _compat.logger.info(
                    "parallel figure dispatch %s: %d figures on %d workers",
                    paper_id,
                    len(plate_work_items),
                    min(max_conc, len(plate_work_items)),
                )
            finally:
                _executor.shutdown(wait=True)
        else:
            for item in plate_work_items:
                _fid = str(item["pair"].figure_id)
                if _fid in _figure_ckpt:
                    results.extend(_figure_ckpt[_fid])
                    continue
                _item_img = _plate_region_img(item)
                if _item_img is None:
                    _compat.logger.warning(
                        "figure %s: image no longer readable; skipping",
                        item["pair"].figure_id,
                    )
                    continue
                fm = self._process_region(
                    paper_id=paper_id,
                    figure_id=item["pair"].figure_id,
                    caption=item["caption"],
                    region_img=_item_img,
                    region=item["region"],
                    figure_index=item["fig_idx"],
                    section_links=section_links,
                    grobid_sections=od_result.fulltext_sections,
                    knowledge_graph=knowledge_graph,
                    best_page_index=item["pair"].page_number,
                    paper_metadata=od_result.paper_metadata,
                    prefetched_pairs=prefetched_caption_pairs.get(str(item["pair"].figure_id)),
                )
                for m in fm:
                    _stamp_plate_match(m, item, fm)
                _compat._append_figure_checkpoint(_fig_ckpt_path, _fid, fm)
                results.extend(fm)
        return results
