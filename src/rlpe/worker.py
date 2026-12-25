"""Single-paper batch worker — subprocess isolation for the batch runner.

The batch runner (``RadiolarianPipeline.run``) historically processed
every PDF inside the parent process. That means a hard crash in a
native layer (the recurring PaddleOCR ``SIGSEGV`` on odd caption-band
shapes is the documented example) killed the ENTIRE batch, and every
``--resume`` attempt rewrote ``matches.jsonl`` / ``run_output.json``
with only its own papers — losing earlier papers' rows from the
aggregate.

With ``batch_isolation="subprocess"`` the parent instead spawns one
``python -m rlpe.worker`` process per PDF (see
``RadiolarianPipeline._process_one_pdf_in_subprocess``):

* a native crash takes down at most that ONE paper (the parent records
  an ``_ingestion_worker_crash`` stub row and keeps going);
* the parent collects every paper's rows in memory and writes the
  aggregate once, so ``--resume`` chains stay complete.

The full pipeline configuration is handed over through a 0600 config
JSON inside the work dir (written by the parent via
:func:`dump_worker_config`), including the resolved LLM credentials
that ``save_config`` would normally strip.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


def _apply_gpu_id(config: Any, gpu_id: int | None) -> None:
    """Place this worker on a single physical GPU.

    The child process sees exactly ONE GPU through CUDA_VISIBLE_DEVICES,
    so that card is logical device 0 inside the worker. Every yolo_device
    value except an explicit "cpu" is therefore normalised to "0" — an
    explicit CPU choice stays CPU, the same rule sam2_device already
    follows (see also hardware.py: explicit CPU device choices remain
    CPU).
    """
    if gpu_id is None:
        return
    if config.yolo_device != "cpu":
        config.yolo_device = "0"
    if config.sam2_device == "auto":
        config.sam2_device = "cuda"
    config.extra["gpu_id"] = gpu_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rlpe.worker",
        description="Process exactly ONE PDF with a fresh pipeline "
        "(batch subprocess isolation, F19). Internal entry point.",
    )
    parser.add_argument("--config", required=True, help="Path to the worker config JSON")
    parser.add_argument("--pdf", required=True, help="Path to the PDF to process")
    parser.add_argument("--out", required=True, help="Path to write the rows JSON array")
    parser.add_argument("--gpu-id", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from rlpe.config_io import load_worker_config
    from rlpe.llm_usage import collect_llm_usage, merge_llm_usage
    from rlpe.pipeline import RadiolarianPipeline

    config = load_worker_config(Path(args.config))
    _apply_gpu_id(config, args.gpu_id)
    logging.getLogger(__name__).info(
        "worker placement: physical_gpu_id=%s CUDA_VISIBLE_DEVICES=%r",
        args.gpu_id,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    pipe = RadiolarianPipeline(config)
    rows = pipe._process_one_pdf(Path(args.pdf))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 2026-09-17 (IO review): rows can carry numpy scalars/Paths — a bare
    # json.dumps raised TypeError and discarded a fully extracted paper.
    from .utils import _json_default

    out_path.write_text(
        json.dumps(rows, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    # 2026-09-11 usage-reporting fix: with batch_isolation="subprocess"
    # every LLM call happens inside THIS worker process, and the
    # counters die with it — the parent's own backend stays untouched
    # and used to write an all-zeros llm_usage.json. Persist this
    # paper's usage to a sidecar next to the rows file; the parent
    # aggregates the sidecars (see
    # RadiolarianPipeline._process_one_pdf_in_subprocess).
    try:
        summaries = [collect_llm_usage(getattr(pipe, "gemma_runtime", None))]
        engine = getattr(pipe, "semantic_engine", None)
        if engine is not None:
            summaries.append(collect_llm_usage(engine))
        usage = merge_llm_usage(summaries)
        if usage:
            usage_path = out_path.with_suffix(".llm_usage.json")
            usage_path.write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")
    except Exception:  # usage reporting must never fail the worker
        logging.getLogger(__name__).debug("worker llm-usage sidecar write failed", exc_info=True)
    # 2026-12-20 live-test fix (Liang 2021 Fig. 9): the worker's paper-level
    # range-chart and knowledge-graph captures live on the pipeline instance
    # and died with the process, so run_output.range_charts was always [] in
    # subprocess isolation. Persist them next to the rows file; the parent
    # merges them into its own accumulators before writing run_output.json.
    try:
        from .utils import _json_default, drain_warnings

        artifacts = {
            "range_charts": getattr(pipe, "_paper_range_charts", {}) or {},
            "knowledge_graphs": getattr(pipe, "_paper_knowledge_graphs", {}) or {},
            # 2026-12-20: warnings are accumulated in process-global state and
            # died with the worker, so records like non_plate_figures_skipped
            # never reached manifest.warnings / run_output.warnings.
            "warnings": drain_warnings(),
        }
        if artifacts["range_charts"] or artifacts["knowledge_graphs"] or artifacts["warnings"]:
            art_path = out_path.with_suffix(".artifacts.json")
            art_path.write_text(
                json.dumps(artifacts, ensure_ascii=False, default=_json_default),
                encoding="utf-8",
            )
    except Exception:  # artifact sidecar must never fail the worker
        logging.getLogger(__name__).debug("worker artifacts sidecar write failed", exc_info=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
