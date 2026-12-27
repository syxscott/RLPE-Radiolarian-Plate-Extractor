"""Persistent subprocess pool for OCR inference.

Each worker loads the OCR engine once and serves many JSON-lines requests.
The pool keeps crash isolation while avoiding per-panel process startup and
model reloads.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .tokens import OCR_WORKER_READY_MARKER, OCRToken


class _Worker:
    def __init__(
        self,
        *,
        command: list[str],
        env: dict[str, str],
        ready_timeout_sec: float,
    ) -> None:
        self._command = command
        self._env = env
        self._lines: queue.Queue[str] = queue.Queue()
        self._ready = threading.Event()
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        if not self._ready.wait(timeout=ready_timeout_sec):
            self.close()
            raise RuntimeError("OCR worker did not become ready")

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if line == OCR_WORKER_READY_MARKER:
                self._ready.set()
            elif line.startswith("{"):
                self._lines.put(line)

    @property
    def pid(self) -> int:
        return self._proc.pid

    def request(self, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError("OCR worker is not running")
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self._proc.stdin.flush()
        try:
            line = self._lines.get(timeout=timeout_sec)
        except queue.Empty as exc:
            raise TimeoutError("OCR worker request timed out") from exc
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "OCR worker request failed"))
        return response

    def close(self) -> None:
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass


class OCRWorkerPool:
    def __init__(
        self,
        *,
        backend: str,
        lang: list[str],
        use_gpu: bool,
        ocr_max_side_px: int,
        timeout_sec: int,
        pool_size: int = 2,
        gpu_id: int = 0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.backend = backend
        self.lang = list(lang)
        self.use_gpu = bool(use_gpu)
        self.ocr_max_side_px = int(ocr_max_side_px)
        self.timeout_sec = max(1, int(timeout_sec))
        self.pool_size = max(1, int(pool_size))
        self.gpu_id = int(gpu_id)
        self.env = dict(env or os.environ)
        if self.use_gpu:
            self.env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        self._available: queue.Queue[_Worker] = queue.Queue()
        self._workers: set[_Worker] = set()
        self._lock = threading.Lock()
        self._closed = False
        self.crash_count = 0
        self._start_initial_workers()

    def _command(self) -> list[str]:
        return [
            sys.executable,
            "-m",
            "rlpe.ocr_worker",
            "--serve",
            "--backend",
            self.backend,
            "--lang",
            ",".join(self.lang),
            "--max-side",
            str(self.ocr_max_side_px),
            "--gpu",
            "1" if self.use_gpu else "0",
        ]

    def _new_worker(self) -> _Worker:
        return _Worker(
            command=self._command(),
            env=self.env,
            ready_timeout_sec=max(30.0, float(self.timeout_sec)),
        )

    def _start_initial_workers(self) -> None:
        for _ in range(self.pool_size):
            worker = self._new_worker()
            self._workers.add(worker)
            self._available.put(worker)

    def _replace_worker(self, worker: _Worker) -> None:
        with self._lock:
            self._workers.discard(worker)
        worker.close()
        if self._closed:
            return
        replacement = self._new_worker()
        with self._lock:
            self._workers.add(replacement)
        self._available.put(replacement)

    def recognize(
        self,
        image: np.ndarray,
        *,
        method: str,
        bbox: tuple[int, int, int, int] | None = None,
        label_corner: str | None = None,
    ) -> list[OCRToken]:
        if self._closed:
            return []
        worker = self._available.get()
        fd, tmp_path = tempfile.mkstemp(prefix="rlpe_ocr_pool_", suffix=".npy")
        os.close(fd)
        try:
            np.save(tmp_path, image)
            payload: dict[str, Any] = {"image_path": tmp_path, "method": method}
            if bbox is not None:
                payload["bbox"] = [int(v) for v in bbox]
            if label_corner is not None:
                payload["corner"] = label_corner
            response = worker.request(payload, self.timeout_sec)
            return [OCRToken(**self._token_kwargs(item)) for item in response.get("tokens", [])]
        except Exception:
            self.crash_count += 1
            self._replace_worker(worker)
            return []
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if worker in self._workers:
                self._available.put(worker)

    @staticmethod
    def _token_kwargs(item: dict[str, Any]) -> dict[str, Any]:
        bbox = item.get("bbox") or [0, 0, 0, 0]
        return {
            "text": item.get("text", ""),
            "confidence": float(item.get("confidence", 0.0)),
            "bbox": tuple(int(v) for v in bbox),
            "metadata": item.get("metadata"),
            "token_type": item.get("token_type", "other"),
        }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = list(self._workers)
            self._workers.clear()
        for worker in workers:
            worker.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
