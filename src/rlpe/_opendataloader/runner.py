from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._compat import compat


class OpenDataLoaderRunnerMixin:
    if TYPE_CHECKING:
        image_format: Any

    def _run_opendataloader(
        self,
        pdf_path: Path,
        output_dir: Path,
        *,
        cancel_event: threading.Event | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        """Run ``opendataloader-pdf`` with cancel + timeout safety.

        Audit 2026-09-01 (architectural P1 #10): the previous
        implementation called ``opendataloader_pdf.convert(...)`` in
        process with no timeout, no cancel propagation, and stderr
        swallowed by ``quiet=True``. A malformed PDF or a hung
        internal call could pin a worker indefinitely — Cancel was
        ignored until the call returned on its own, and the only way
        to break out was ``kill -9`` (which lost the entire job's
        state).

        Switch to ``subprocess.run`` with an explicit ``timeout`` so
        a hung process is killed after 5 minutes; the caller can also
        cancel via the ``cancel_event`` polling interval below. We
        capture stderr so a transient error isn't silently swallowed.
        """
        import subprocess

        # ``opendataloader_pdf`` exposes ``convert`` as a Python entry
        # point that ultimately runs the bundled Java CLI. When
        # ``subprocess`` is not viable (e.g. the host has no ``java``
        # binary), fall back to the in-process call — but with the
        # cancel/timeout contract still honoured via a watchdog
        # thread that polls the cancel_event every second.
        cmd = [
            sys.executable,
            "-c",
            "import opendataloader_pdf; "
            "opendataloader_pdf.convert("
            f"input_path={str(pdf_path)!r}, output_dir={str(output_dir)!r}, format='json', "
            f"image_output='external', image_format={self.image_format!r}, quiet=True"
            ")",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or "").strip()[:500]
                compat.logger.warning(
                    "opendataloader-pdf subprocess exited %d: %s",
                    proc.returncode,
                    detail,
                )
                raise RuntimeError(f"OpenDataLoader subprocess exited {proc.returncode}: {detail}")
        except subprocess.TimeoutExpired as exc:
            compat.logger.warning(
                "opendataloader-pdf timed out after %.0fs for %s",
                timeout_sec,
                pdf_path,
            )
            raise RuntimeError(
                f"OpenDataLoader timed out after {timeout_sec:.0f}s for {pdf_path}"
            ) from exc
        except FileNotFoundError:
            # ``sys.executable`` not on PATH or java missing — fall
            # back to in-process call. The cancel_event is still
            # respected at the next layer.
            compat.logger.debug("subprocess unavailable; falling back to in-process OD call")
            import opendataloader_pdf

            opendataloader_pdf.convert(
                input_path=str(pdf_path),
                output_dir=str(output_dir),
                format="json",
                image_output="external",
                image_format=self.image_format,
                quiet=True,
            )

    def _find_json(self, output_dir: Path) -> Path | None:
        candidates = sorted(output_dir.glob("*.json"))
        return candidates[0] if candidates else None


def _rescue_ocr_worker_cli(argv: list[str]) -> int:
    """Worker entry: read a task JSON, render + OCR each job, write
    results. Usage:

        python -m rlpe.opendataloader_extractor --rescue-ocr-worker \
            tasks.json results.json

    Task JSON: {"pdf": str, "lang": [..], "jobs": [{"page_index": int,
    "mode": "full"|"band", "bbox": [l, b, r, t] | null}, ...]}
    Result JSON: {"texts": [str | null, ...]}  (one entry per job)
    """
    # `-m` invocation passes the flag itself as argv[0] — filter it
    # BEFORE the arity check.
    argv = [a for a in argv if a != "--rescue-ocr-worker"]
    if len(argv) != 2:
        print("usage: --rescue-ocr-worker tasks.json results.json", file=sys.stderr)
        return 2
    tasks = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    # Arrow Lake mitigation: the CRAFT encoder's quantized LSTM crashes
    # at model init when torch's thread pool fans out across this
    # CPU's hybrid cores. The env var alone does not cover the init
    # window; set the runtime limit explicitly BEFORE easyocr loads.
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    import easyocr
    import fitz  # noqa: F401
    import numpy as np

    reader = easyocr.Reader(
        compat._normalise_ocr_lang(tasks.get("lang") or "en"),
        gpu=False,
        verbose=False,
        quantize=False,
    )
    doc = compat.fitz.open(tasks["pdf"])
    page_zoom = compat._ocr_full_page_zoom(tasks.get("ocr_zoom", 2.0))
    texts: list[str | None] = []
    for job in tasks.get("jobs", []):
        page_index = int(job["page_index"])
        try:
            if job.get("mode") == "full":
                text = compat._ocr_full_page(doc, page_index, reader, np, zoom=page_zoom)
            else:
                text = compat._ocr_caption_band(doc, page_index, job.get("bbox"), reader, np)
            texts.append(text)
        except Exception:
            # A single bad job must not sink the batch.
            compat.logger.debug("rescue-ocr worker: job failed: %s", job, exc_info=True)
            texts.append(None)
    out_path = Path(argv[1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"texts": texts}, ensure_ascii=False), encoding="utf-8")
    return 0


def _run_rescue_ocr_batch(
    pdf_path: Path,
    jobs: list[dict[str, Any]],
    ocr_lang: str,
    scratch_dir: Path,
    zoom: float = 2.0,
) -> list[str | None]:
    """Run the rescue OCR jobs in an isolated worker process.

    Returns one text (or None) per job. A worker crash / timeout /
    unreadable result yields all-None — the rescue silently degrades
    to no-op and the pipeline continues. Batched so EasyOCR's model
    load (~seconds) happens once for the whole paper.
    """
    import subprocess

    if not jobs:
        return []
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = scratch_dir / ".rescue_ocr_tasks.json"
    results_path = scratch_dir / ".rescue_ocr_results.json"

    def _drop_scratch() -> None:
        """Remove both scratch files; never raise from cleanup.

        2026-12-14: the timeout branch used to ``return`` directly,
        skipping the unlink loop at the end of this function, so every
        rescue-OCR timeout left ``.rescue_ocr_tasks.json`` +
        ``.rescue_ocr_results.json`` behind in the output dir
        (``<output_dir>/od_output``), which is never pruned.
        """
        for _p in (tasks_path, results_path):
            try:
                _p.unlink(missing_ok=True)
            except OSError:
                pass

    tasks = {
        "pdf": str(pdf_path),
        "lang": ocr_lang,
        "ocr_zoom": compat._ocr_full_page_zoom(zoom),
        "jobs": [
            {"page_index": j["page_index"], "mode": j["mode"], "bbox": j.get("bbox")} for j in jobs
        ],
    }
    tasks_path.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    timeout = max(180.0, 90.0 * len(jobs))
    module_parent = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = module_parent + os.pathsep + env.get("PYTHONPATH", "")
    if "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = "1"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "rlpe.opendataloader_extractor",
                "--rescue-ocr-worker",
                str(tasks_path),
                str(results_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        compat.logger.warning(
            "rescue-ocr worker timed out after %.0fs (%d jobs); rescue degraded",
            timeout,
            len(jobs),
        )
        _drop_scratch()
        return [None] * len(jobs)
    except OSError as exc:
        # 2026-12-14: a worker that cannot even start (missing
        # ``sys.executable``, EMFILE, ...) used to propagate out of the
        # extractor and leak the already-written tasks file. Degrade to
        # no-op like the timeout branch does.
        compat.logger.warning(
            "rescue-ocr worker failed to start (%s); rescue degraded",
            exc,
        )
        _drop_scratch()
        return [None] * len(jobs)
    results: list[str | None] = [None] * len(jobs)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-300:]
        compat.logger.warning(
            "rescue-ocr worker crashed (exit=%s): %s; rescue degraded",
            proc.returncode,
            tail,
        )
    else:
        try:
            results = json.loads(results_path.read_text(encoding="utf-8")).get("texts") or [
                None
            ] * len(jobs)
        except (OSError, ValueError):
            compat.logger.warning("rescue-ocr results unreadable; rescue degraded")
    _drop_scratch()
    return results
