"""Workers objects for ResultsTab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal


class _FlipVerifiedWorker(QThread):
    """Background worker that POSTs a single ``/review/correction`` flip.

    The previous implementation blocked the main event loop for the
    full ``timeout=10`` s on a slow / unreachable API. Operators clicking
    "Mark verified" saw a frozen UI with no way to cancel. The worker
    pattern lets the UI stay responsive: the button is disabled, the
    employee can read other panels, and a single signal reports the
    outcome once the request (or its timeout) finishes.

    Audit 2026-08-20 (B-2): the worker now honours a ``_cancelled``
    flag set by :meth:`cancel`. ``ResultsTab.shutdown`` flips the flag
    before ``wait(30000)`` so the GUI close path doesn't segfault on
    a still-running POST.
    """

    finished_with_success = Signal(bool)
    error = Signal(str)

    def __init__(self, url: str, body: dict[str, Any]) -> None:
        super().__init__()
        self._url = url
        self._body = body
        # Audit 2026-08-20 (B-2): cancellation flag. ``run()`` checks
        # this before issuing the POST and exits early if set. The
        # flag is plain Python (not a Qt signal) so the assignment
        # from the GUI thread is safe as long as it's set *before*
        # ``wait()`` is called — ``run()`` reads it once per request.
        self._cancelled: bool = False

    def cancel(self) -> None:
        """Ask :meth:`run` to bail out at the next checkpoint.

        Audit 2026-08-20 (B-2). Called from :meth:`ResultsTab.shutdown`
        before ``QThread.wait``. The flag is sticky: once set it stays
        set so even if the QThread was about to retry, it exits.
        """
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 - QThread contract
        try:
            if self._cancelled:
                return
            # Prefer requests (the rest of the project already uses it)
            # but fall back to urllib so the button still works on a slim
            # install that lacks requests. We rebuild the import inside
            # ``run()`` to keep the worker self-contained — the GUI
            # thread already verified the import path during the prep
            # step, so the secondary copy is a no-op in practice.
            try:
                import requests  # type: ignore

            except Exception:
                requests = None  # type: ignore
            if self._cancelled:
                return
            if requests is not None:
                resp = requests.post(self._url, json=self._body, timeout=10)
                resp.raise_for_status()
            else:
                import json as _json
                import urllib.request

                req = urllib.request.Request(
                    self._url,
                    data=_json.dumps(self._body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as fh:  # noqa: S310  # nosec B310 - localhost POST to the operator's own backend
                    fh.read()
            if self._cancelled:
                return
            self.finished_with_success.emit(True)
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")


class _ExportWorker(QThread):
    """Background worker that writes one export file.

    Four formats share this worker (xlsx, json, csv, dwca). The format
    is selected via ``fmt`` which routes to the right exporter inside
    ``run()``. ``run_output`` is captured by ``_build_run_output()``
    *on the GUI thread before the worker starts* — this keeps the
    worker side-effect-free and ensures any future row mutations on
    the GUI thread (filter typing, search-as-you-type) are not racy
    with the write.

    Signals
    -------
    finished_with_success(str) — destination path on success.
    error(str) — ``{Type}: {message}`` on failure; the worker NEVER
        re-raises because a Qt slot that lets an exception bubble out
        of ``run()`` will crash the host process.

    Audit 2026-08-20 (B-2): the worker now honours a ``_cancelled``
    flag set by :meth:`cancel`. :meth:`ResultsTab.shutdown` flips the
    flag before ``QThread.wait(30000)`` so the GUI close path doesn't
    segfault on a 50k-row xlsx export still being written.
    """

    finished_with_success = Signal(str)
    error = Signal(str)

    _VALID_FMTS: frozenset[str] = frozenset({"xlsx", "json", "csv", "dwca"})

    def __init__(
        self,
        fmt: str,
        run_output: dict[str, Any],
        path: str,
        rows: list[dict[str, Any]],
        use_utf8_sig: bool = False,
    ) -> None:
        super().__init__()
        if fmt not in self._VALID_FMTS:
            raise ValueError(
                f"unknown export format {fmt!r} (must be one of {sorted(self._VALID_FMTS)})"
            )
        self._fmt = fmt
        self._run_output = run_output
        self._path = path
        self._rows = rows
        # Phase 63 Plan 6.10: GUI CSV must be written with a UTF-8 BOM
        # so Excel on Windows doesn't mangle Greek / CJK. Other formats
        # (xlsx, json, dwca) don't need the BOM, so we keep it opt-in
        # rather than baking it in.
        self._use_utf8_sig = bool(use_utf8_sig)
        # Audit 2026-08-20 (B-2): cancellation flag. ``run()`` checks
        # this before opening the destination file and between every
        # CSV row write so a ``cancel()`` from
        # :meth:`ResultsTab.shutdown` stops a 50k-row write mid-loop
        # rather than letting it race against the GUI destructor.
        self._cancelled: bool = False

    def cancel(self) -> None:
        """Ask :meth:`run` to bail out at the next checkpoint.

        Audit 2026-08-20 (B-2). Called from :meth:`ResultsTab.shutdown`
        before ``QThread.wait``. The flag is sticky.
        """
        self._cancelled = True

    def run(self) -> None:  # noqa: D401 - QThread contract
        try:
            if self._cancelled:
                return
            if self._fmt == "xlsx":
                from ...exporters.xlsx import write_xlsx

                write_xlsx(self._run_output, self._path)
            elif self._fmt == "json":
                with open(self._path, "w", encoding="utf-8") as fh:
                    json.dump(
                        self._run_output,
                        fh,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
            elif self._fmt == "csv":
                # The GUI thread (in ``_export_csv``) has already
                # snapshotted the rows + applied Phase 63 Plan 6.5
                # (formula sanitisation) and 6.8 (NaN/Inf → "") so the
                # worker is pure IO + serialisation. We just write the
                # rows out, honouring the ``use_utf8_sig`` flag (Phase
                # 63 Plan 6.10: UTF-8 BOM for Excel-on-Windows).
                import csv

                encoding = "utf-8-sig" if self._use_utf8_sig else "utf-8"
                if not self._rows:
                    # No rows: still write an empty file with the BOM
                    # header (or just an empty file if no BOM). We
                    # use the first row's keys if any, else an empty
                    # header. Either way the file exists so the operator
                    # sees a successful save.
                    keys = list(self._rows[0].keys()) if self._rows else []
                else:
                    keys = list(self._rows[0].keys())
                with open(self._path, "w", newline="", encoding=encoding) as fh:
                    w = csv.DictWriter(fh, fieldnames=keys)
                    w.writeheader()
                    for r in self._rows:
                        # Audit 2026-08-20 (B-2): bail mid-loop if a
                        # shutdown raced in. Returning early skips the
                        # success signal — the caller is in shutdown so
                        # no UI update would be useful anyway.
                        if self._cancelled:
                            return
                        w.writerow(r)
            elif self._fmt == "dwca":
                from ...exporters.archive import write_dwca_zip

                # ``write_dwca_zip`` expects ``Path``; the GUI accepts
                # ``str`` (QFileDialog returns str) so coerce explicitly.
                write_dwca_zip(self._run_output, Path(self._path))
            else:
                # Defensive: _VALID_FMTS already rejected this in __init__,
                # but keep an explicit branch so a future refactor can't
                # silently fall through.
                raise ValueError(f"unknown export format: {self._fmt!r}")
            if self._cancelled:
                return
            self.finished_with_success.emit(self._path)
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
