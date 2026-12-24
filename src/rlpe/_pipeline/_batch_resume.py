"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .batch import Any, Path


def _merge_resume_rows(
    self, manifest_path: Path, rows: list[dict[str, Any]]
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
    from .batch import Path, _compat

    if not bool(self.config.extra.get("resume", False)):
        return rows
    prior = self._load_prior_rows(manifest_path)
    # F19: also recover the per-paper incremental journal the
    # workers append to — it survives a parent crash between
    # papers, which the canonical file (written once, at the end
    # of a full run) does not. Keep-last per paper_id.
    incremental = self._load_prior_rows(Path(self.config.work_dir) / "manifests" / "matches.jsonl")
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
        prior = prior + [r for pid in order if pid not in seen_pids for r in blocks.get(pid, [])]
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
            _compat.RadiolarianPipeline._is_stub_row(r) for r in rows if r.get("paper_id") == pid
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
