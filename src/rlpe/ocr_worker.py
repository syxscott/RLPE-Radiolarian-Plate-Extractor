"""One-shot OCR worker process.

Usage::

    python -m rlpe.ocr_worker <image.npy> [--backend easyocr] [--lang en]
        [--max-side 2000] [--gpu 1]
        [--method recognize|recognize_panel|recognize_panel_label]
        [--bbox x,y,w,h] [--corner adaptive]

The parent (``OCRBackend(..., isolated=True)``) writes the image array to
a temp `.npy` and spawns this module. Running the native OCR engine
(EasyOCR CRAFT -> torch conv, PaddleOCR onednn) in a disposable child
means a hard native crash — e.g. Windows exit 3221225477 — or a hang
only loses that ONE image instead of killing the pipeline worker.

Output protocol: a single stdout line prefixed with
``OCR_WORKER_RESULT_MARKER`` followed by a JSON list of token dicts
(``OCRToken.to_dict()``). The sentinel keeps the payload parseable even
when the native engine prints banners to stdout first. Exit code 0 means
"the OCR call completed" (an empty token list is a normal outcome);
anything else means the caller should treat the image as dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from ._ocr.tokens import OCR_WORKER_READY_MARKER
from .ocr import OCR_WORKER_RESULT_MARKER, OCRBackend


def _parse_bbox(value: str | None) -> tuple[int, int, int, int]:
    if not value:
        raise ValueError("--bbox is required for recognize_panel / recognize_panel_label")
    parts = [int(float(p)) for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError(f"bbox must have 4 comma-separated ints, got {value!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rlpe.ocr_worker", description=__doc__)
    parser.add_argument("image", nargs="?", help="path to a .npy array written by the parent")
    parser.add_argument("--serve", action="store_true", help="run as a persistent JSON-lines worker")
    parser.add_argument("--backend", default="easyocr")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--max-side", type=int, default=2000)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument(
        "--method",
        default="recognize",
        choices=["recognize", "recognize_panel", "recognize_panel_label"],
    )
    parser.add_argument("--bbox", default=None)
    parser.add_argument("--corner", default="tl")
    return parser


def _serve(ns: argparse.Namespace) -> int:
    """Long-lived worker: one OCR engine, many JSON-lines requests."""
    backend = OCRBackend(
        backend=ns.backend,
        use_gpu=bool(ns.gpu),
        lang=ns.lang,
        ocr_max_side_px=ns.max_side,
        isolated=False,
    )
    sys.stdout.write(OCR_WORKER_READY_MARKER + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            image = np.load(request["image_path"], allow_pickle=False)
            method = request.get("method", "recognize")
            if method == "recognize":
                tokens = backend.recognize(image)
            elif method == "recognize_panel":
                tokens = backend.recognize_panel(image, _parse_bbox(request.get("bbox")))
            else:
                tokens = backend.recognize_panel_label(
                    image,
                    _parse_bbox(request.get("bbox")),
                    label_corner=request.get("corner") or "tl",
                )
            response = {
                "ok": True,
                "pid": os.getpid(),
                "tokens": [token.to_dict() for token in tokens],
            }
        except Exception as exc:
            response = {
                "ok": False,
                "pid": os.getpid(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(response, ensure_ascii=True, default=str) + "\n")
        sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may default to a legacy codepage; make sure the
    # marker line + JSON (ASCII-escaped) always round-trip cleanly.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass
    ns = _build_parser().parse_args(argv)
    if ns.serve:
        return _serve(ns)
    if not ns.image:
        _build_parser().error("image is required unless --serve is used")
    image = np.load(ns.image, allow_pickle=False)
    backend = OCRBackend(
        backend=ns.backend,
        use_gpu=bool(ns.gpu),
        lang=ns.lang,
        ocr_max_side_px=ns.max_side,
        isolated=False,
    )
    if ns.method == "recognize":
        tokens = backend.recognize(image)
    elif ns.method == "recognize_panel":
        tokens = backend.recognize_panel(image, _parse_bbox(ns.bbox))
    else:
        tokens = backend.recognize_panel_label(image, _parse_bbox(ns.bbox), label_corner=ns.corner)
    payload = [tok.to_dict() for tok in tokens]
    sys.stdout.write(
        OCR_WORKER_RESULT_MARKER + json.dumps(payload, ensure_ascii=True, default=str) + "\n"
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
