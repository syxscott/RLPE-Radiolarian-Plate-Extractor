#!/usr/bin/env python3
"""Paddle/PaddleOCR health probe (W5 D4 spike, 2026-11-01).

The 3 flaky native-crash tests (RLPE_SKIP_NATIVE_E2E) trace to the
paddle 2.6.x stack (two majors behind). This probe is the pre-upgrade
diagnostic the GPU machine runs BEFORE and AFTER any paddle bump:

  1. import + version report (paddle, paddleocr, easyocr)
  2. tiny-engine init (CPU, minimal) with crash capture
  3. one-line OCR round-trip on a synthetic image

Exit code 0 = healthy; 1 = init/inference failure (prints the native
crash signature when present); 2 = imports missing. Run it under the
conda env the pipeline uses, NOT the dev python:

    conda run -n RLPE python scripts/ops/paddle_health.py
"""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import numpy as np


def main() -> int:
    report: dict = {"probe": "paddle_health", "checks": []}

    # 1) imports + versions
    versions: dict = {}
    for mod in ("paddle", "paddleocr", "easyocr"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001 — diagnostics must not raise
            versions[mod] = f"IMPORT FAILED: {type(exc).__name__}: {exc}"
    report["checks"].append({"check": "imports", "versions": versions})
    if versions.get("paddle", "").startswith("IMPORT FAILED"):
        print(json.dumps(report, indent=2))
        return 2

    # 2) engine init (paddleocr path only — easyocr init is torch-slow)
    engine = None
    try:
        from paddleocr import PaddleOCR

        try:
            engine = PaddleOCR(lang="en", show_log=False)  # 2.x
        except TypeError:
            engine = PaddleOCR(lang="en")  # 3.x signature
        report["checks"].append({"check": "engine_init", "ok": True})
    except Exception as exc:
        report["checks"].append(
            {
                "check": "engine_init",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
            }
        )
        print(json.dumps(report, indent=2))
        return 1

    # 3) one-line OCR round-trip
    try:
        import cv2

        img = np.full((64, 320, 3), 255, dtype=np.uint8)
        cv2.putText(img, "RLPE", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        # Round-8 P3: CWD-relative path created a stray work/ dir when
        # run outside the repo; use a temp file instead.
        import tempfile

        # 2026-12-14 (scripts P2-12): a FIXED temp name meant two concurrent
        # health checks shared one file (and whichever finished first deleted the
        # other's input). mkstemp gives each run its own file; the finally below
        # removes it on both the success and the failure path.
        fd, tmp_name = tempfile.mkstemp(prefix="_rlpe_paddle_health_", suffix=".png")
        os.close(fd)
        tmp = Path(tmp_name)
        cv2.imwrite(str(tmp), img)
        try:
            result = engine.ocr(str(tmp))  # type: ignore[union-attr]
        except TypeError:
            result = engine.ocr(str(tmp), cls=True)  # type: ignore[union-attr]
        finally:
            tmp.unlink(missing_ok=True)
        n_texts = 0
        if isinstance(result, list) and result:
            first = result[0]
            if isinstance(first, list):
                n_texts = len(first)
            elif isinstance(first, dict):
                n_texts = len(first.get("rec_texts") or [])
        report["checks"].append({"check": "ocr_roundtrip", "ok": True, "n_texts": n_texts})
        tmp.unlink(missing_ok=True)
    except Exception as exc:
        report["checks"].append(
            {
                "check": "ocr_roundtrip",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                # native crashes (0xC0000005) die before Python can print;
                # a traceback here means a Python-level failure instead
                "traceback": traceback.format_exc(limit=6),
            }
        )
        print(json.dumps(report, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
