"""Shared helpers for the production exporters (export_csv / export_xlsx).

2026-09-26 (production audit P0): the per-paper journal
``work/manifests/matches.jsonl`` is append-only — every execution of a
paper (worker crash retry, ``--resume`` round, driver cleanup pass)
appends that paper's full row block again (pipeline.py appends in
``_process_one_pdf`` before the ``.done`` marker is written).  The
exporters therefore must NOT emit journal lines verbatim:

- paper-block keep-last: the last contiguous block of rows per paper is
  the authoritative one (mirrors the keep-last intent of
  ``RadiolarianPipeline._merge_resume_rows``);
- within-block exact duplicates are dropped (double-append of an
  identical block back to back);
- ingestion stub rows (``figure_id`` starting ``_ingestion_``) are
  routed to the caller's failure list instead of the data sheet.

The journal file itself is never modified — all filtering happens here,
at export time, so the raw run stays auditable and re-exportable.
"""

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

_INGESTION_STUB_PREFIX = "_ingestion_"


def load_journal_rows(src_path: Path):
    """Parse a matches.jsonl journal with paper-block keep-last semantics.

    Returns ``(rows, stub_rows, stats)``.  ``rows`` keeps
    first-appearance paper order; each paper contributes only its LAST
    REAL (non-stub) block.  A later stub-only re-run (worker crash /
    zero-rows placeholder) must NOT erase the paper's earlier real
    extraction, so stub blocks never win over a stored real block.
    ``stub_rows`` carries the last stub block of papers whose surviving
    state is stub-only — the exporter's failure list is built from it.
    Rows without a ``paper_id`` and unparseable lines are counted and
    skipped.

    A "block" is a maximal run of consecutive lines with the same
    ``paper_id`` (each ``_append_jsonl`` call is lock-protected, so a
    paper's rows land contiguously).  Because two re-appends can land
    back-to-back with no interleaving paper, the surviving block is also
    deduped on the exact row key ``(figure_id, panel_id, species,
    label_text, bbox, panel_path)`` keeping the first occurrence — the
    in-run finalize already guarantees uniqueness of that key within one
    extraction, so exact repeats can only be re-append artifacts.
    """
    blocks: OrderedDict[str, list] = OrderedDict()
    stub_blocks: OrderedDict[str, list] = OrderedDict()
    cur_pid = _SENTINEL = object()
    cur_block: list = []
    n_lines = n_bad = 0

    def _flush(pid, block):
        if pid is _SENTINEL or not block:
            return
        if _is_stub_block(block):
            # A failed re-run must not erase the paper's real extraction.
            if pid not in blocks:
                stub_blocks[pid] = block
            return
        # Round-8 fix (P1, W1): second real block for the same paper is
        # MERGED per panel key, not wholesale-overwritten. The keep-last
        # rule existed for replayed re-extractions (same panels, new
        # values — last block authoritative, pinned by
        # test_replayed_paper_keeps_last_block), but the A13.5
        # table-occurrence sidecar is documented to be concatenated
        # AFTER the main journal (cat matches.jsonl
        # matches_table_occ.jsonl), which put every paper's occurrence
        # block last and silently DELETED the paper's panel rows.
        # Keyed merge: same (figure_id, panel_id) → the later row wins
        # (re-extraction semantics preserved, overwrite counted as
        # replay); new keys (e.g. _table_occ_*) are appended.
        if pid in blocks:
            merged: list = []
            index: dict = {}
            overwritten = 0
            for r in blocks[pid] + block:
                key = (r.get("figure_id"), r.get("panel_id"))
                if key in index:
                    merged[index[key]] = r
                    overwritten += 1
                else:
                    index[key] = len(merged)
                    merged.append(r)
            # overwrites need no separate counter: the replay stat is
            # derived at return time as lines − bad − final_rows −
            # indup − stubs, and an overwritten row vanishes from
            # final_rows exactly like a dropped one (test
            # test_replayed_paper_keeps_last_block pins ==1).
            blocks[pid] = merged
        else:
            blocks[pid] = block

    with open(src_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                r = json.loads(line)
            except ValueError:
                n_bad += 1
                continue
            if not isinstance(r, dict):
                n_bad += 1
                continue
            pid = r.get("paper_id")
            if not (pid is None or isinstance(pid, str)):
                # Malformed paper_id (dict/list/number): cannot be
                # block-grouped or hashed — treat like a bad line.
                n_bad += 1
                continue
            if pid != cur_pid:
                _flush(cur_pid, cur_block)
                cur_pid, cur_block = pid, []
            cur_block.append(r)
    _flush(cur_pid, cur_block)
    # A paper that stub-failed once and later succeeded exists in both
    # dicts — the real block is what counts.
    for pid in list(stub_blocks):
        if pid in blocks:
            del stub_blocks[pid]

    rows: list = []
    stub_rows: list = []
    n_indup = 0
    for pid, block in blocks.items():
        if not isinstance(pid, str) or pid.startswith(_INGESTION_STUB_PREFIX):
            # Rows without a usable paper_id cannot be block-deduped or
            # joined back to a paper — skip them like stubs.
            continue
        seen: set = set()
        for r in block:
            if is_stub_row(r):
                continue  # residual row-level stub inside a real block
            key = (
                r.get("figure_id"),
                _hashable(r.get("panel_id")),
                _hashable(r.get("species")),
                _hashable(r.get("label_text")),
                _hashable(r.get("bbox"), seq=True),
                _hashable(r.get("panel_path")),
            )
            if key in seen:
                n_indup += 1
                continue
            seen.add(key)
            rows.append(r)
    for pid, block in stub_blocks.items():
        if isinstance(pid, str) and pid.startswith(_INGESTION_STUB_PREFIX):
            continue
        stub_rows.append(block[-1])

    # 2026-10-23 (P3): the replay stat must also subtract the in-block
    # exact duplicates (n_indup) — they were counted as "replay" even
    # though the row-key dedup inside each block dropped them, which
    # inflated the replay figure.
    n_replay = n_lines - n_bad - len(rows) - n_indup - sum(len(b) for b in stub_blocks.values())
    stats = {
        "journal_lines": n_lines,
        "bad_lines": n_bad,
        "papers": len(blocks) + len(stub_blocks),
        "data_papers": len(blocks),
        "stub_papers": len(stub_blocks),
        "rows": len(rows),
        "inblock_dup_rows_dropped": n_indup,
        "replay_rows_dropped": n_replay,
    }
    return rows, stub_rows, stats


def is_stub_row(r: dict) -> bool:
    """Ingestion-failure placeholder rows (zero_rows / od_failed / crash...)."""
    fid = r.get("figure_id")
    if isinstance(fid, str) and fid.startswith(_INGESTION_STUB_PREFIX):
        return True
    md = r.get("metadata")
    return bool(isinstance(md, dict) and md.get("ingestion_warning"))


def failure_class(r: dict) -> str:
    """Bucket a stub paper's zero-yield cause for failures.csv.

    2026-10-24 (code audit A8): 23% of the 8144-paper production run
    was zero-yield, but failures.csv recorded only the raw warning
    label — there was no way to answer "how many papers crashed vs.
    genuinely have no extractable plates" without re-parsing free
    text. Derive the class from the stub label AND the ingestion
    error text (crash stubs carry the exception, od/grobid cycle
    stubs carry the extractor name).

    Buckets (precedence high→low):
      worker_crash  — native crash / exception in the ingestion worker
      grobid_failed — GROBID cycle / timeout / OOM
      od_failed     — OpenDataLoader parse/cycle failure
      zero_rows     — extraction ran to completion, zero rows survived
      other         — unrecognised label (kept visible, never dropped)
    """
    fid = r.get("figure_id") if isinstance(r.get("figure_id"), str) else ""
    md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    # 2026-10-25 (round-6 P2): the stub figure_id IS the authoritative
    # class signal — check it first. The previous text-first order
    # mis-bucketed od/grobid failures as worker_crash whenever the
    # exception wording contained "exception" (od errors are str(exc),
    # so that was the common case).
    if fid.startswith("_ingestion_worker_crash"):
        return "worker_crash"
    if fid.startswith("_ingestion_grobid"):
        return "grobid_failed"
    if fid.startswith("_ingestion_od_"):
        return "od_failed"
    if fid.startswith("_ingestion_zero_rows"):
        return "zero_rows"
    label = fid or str(md.get("extraction_source") or "")
    err = str(md.get("ingestion_error") or "").lower()
    blob = f"{label} {err}".lower()
    if "crash" in blob or "0xc0000005" in blob or "sigsegv" in blob or "exception" in blob:
        return "worker_crash"
    if "grobid" in blob:
        return "grobid_failed"
    if "od_failed" in blob or "od_cycle" in blob or "opendataloader" in blob:
        return "od_failed"
    if "zero_rows" in blob:
        return "zero_rows"
    return "other"


def _hashable(v, seq: bool = False):
    """Coerce a dedup-key component to something hashable.

    Malformed journals can carry dict/list values in any field; the key
    must never raise.  Lists become tuples (so [1,2,3] == [1,2,3]);
    other unhashables fall back to their repr.
    """
    if seq and isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


def _is_stub_block(block) -> bool:
    """A whole-block failure return (worker crash / zero rows / od failed)."""
    return bool(block) and all(is_stub_row(r) for r in block)


def needs_review_flag(r: dict) -> bool:
    """Truthiness of metadata.needs_review across its possible shapes."""
    md = r.get("metadata")
    if not isinstance(md, dict):
        return False
    v = md.get("needs_review")
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v != v:
        # 2026-10-25 (round-6 P2): pandas round-trips write NaN for
        # the missing flag — the documented convention is NaN = clean.
        # bool(nan) is True, which silently EXCLUDED clean rows from
        # *_clean.csv while the rendered cell looked empty.
        return False
    if isinstance(v, (list, tuple, set)):
        return len(v) > 0
    if isinstance(v, str):
        # 2026-10-25 (round-7 P3): the string NaN forms (a pandas
        # to_csv round-trip) mean the documented clean state too.
        return v.strip() not in (
            "",
            "False",
            "false",
            "0",
            "None",
            "null",
            "nan",
            "NaN",
        )
    return bool(v)


def bbox_xyxy(r: dict):
    """Pass row['bbox'] = [x1, y1, x2, y2] corner coordinates through.

    2026-09-28 (R1 fix): the frozen production dataset stores CORNER
    coordinates — pipeline.normalize_bbox (stage 3 / F4, commit f4b0993)
    canonicalized every bbox to x2 >= x1 / y2 >= y1 corner form
    (44,584/44,584 monotonic in matches_final.jsonl; verified on 12
    image-size samples: 5/12 match corner semantics, 0/12 match the
    legacy top-left+size add).  The previous ``x2 = x + w`` decoding
    double-counted x1 into x2 for corner data (e.g. [135, 82, 410, 145]
    exported as x2=545) — every bbox in the 09-26 export is corrupted.

    2026-10-21 (B4 fix): the old "defensive swap" was wrong.  A legacy
    ``[x, y, w, h]`` row was swapped instead of converted, so the width
    landed on the left edge and the x on the right edge — the exported
    rectangle looked perfectly legal (x2 >= x1) so the corruption was
    invisible (measured: bbox_x1=112 (the width), bbox_x2=587 (the x)).

    Correct handling — corner-form detection, then conversion:
      * corner form (x2 >= x1 and y2 >= y1, the F4 dataset standard)
        → pass through unchanged (idempotent);
      * otherwise the row is legacy ``[x, y, w, h]`` → convert to
        corner form with x2 = x + w, y2 = y + h (|w|, |h| so the result
        stays monotonic and the conversion is idempotent);
      * a non-numeric component makes the rectangle undecidable → the
        ORIGINAL x1/y1 are passed through unchanged (keep the source
        value for auditing) while the derived x2/y2 stay empty (they
        cannot be trusted).  See ``test_non_numeric_passes_through``.
    """
    b = r.get("bbox")
    if not isinstance(b, list) or len(b) < 4:
        return "", "", "", ""

    def _num(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    x1, y1, x2, y2 = (_num(b[0]), _num(b[1]), _num(b[2]), _num(b[3]))
    if None in (x1, y1, x2, y2):
        # 非数字分量:矩形无法判定 —— 原始 x1/y1 原样透传(保留源值便于
        # 排查),派生量 x2/y2 不可信 → 留空。
        return b[0], b[1], "", ""
    # 2026-12-14 (audit exporters P1-4): the "x2 >= x1 and y2 >= y1" test is
    # degenerate - a legacy [x, y, w, h] row usually satisfies it (w >= x for
    # any right-hand-half panel), so [112, 40, 475, 105] passed through as a
    # "corner" rectangle and the four exported columns were silently wrong
    # while still looking legal. Two inputs make the form decidable; use them
    # in this order:
    #   1. an explicit row marker (bbox_form = "xywh" / "xyxy");
    #   2. the plate pixel size, when the row carries it.
    form = (
        str(r.get("bbox_form") or (r.get("metadata") or {}).get("bbox_form") or "").strip().lower()
    )
    if form == "xywh":
        return x1, y1, x1 + abs(x2), y1 + abs(y2)
    if form == "xyxy":
        return x1, y1, x2, y2
    width = _num(b[4]) if len(b) > 5 else None
    height = _num(b[5]) if len(b) > 5 else None
    if width is None or height is None:
        for _wk, _hk in (
            ("panel_width", "panel_height"),
            ("image_width", "image_height"),
            ("plate_width", "plate_height"),
        ):
            width = _num(r.get(_wk))
            height = _num(r.get(_hk))
            if width is not None and height is not None:
                break
    if width is not None and height is not None and width > 0 and height > 0:
        if x2 <= width and y2 <= height:
            return x1, y1, x2, y2
        if x1 + abs(x2) <= width and y1 + abs(y2) <= height:
            return x1, y1, x1 + abs(x2), y1 + abs(y2)
    if x2 >= x1 and y2 >= y1:
        # 角点形式(F4 标准)—— 原样透传。Still ambiguous without one of
        # the inputs above; the pipeline canonicalises every new bbox to
        # corner form (pipeline.normalize_bbox), so this is the right
        # default for rows produced after 2026-09-28.
        return x1, y1, x2, y2
    # 老格式 [x, y, w, h] —— 换算成角点,而不是交换(交换会把宽度放到左边)。
    return x1, y1, x1 + abs(x2), y1 + abs(y2)


# --- P2 metadata guards -----------------------------------------------------
# Journals written before the 2026-09-26 P2 fix carry cover-sheet garbage
# in paper_metadata.title / abstract.  Re-exporting with these helpers
# cleans the existing journal without reprocessing.  rlpe is imported
# lazily so the exporters stay usable as standalone data tools.

_rlpe_cleanup_fns: tuple = None


def _get_rlpe_cleanup():
    global _rlpe_cleanup_fns
    if _rlpe_cleanup_fns is None:
        try:
            from rlpe.paper_metadata_cleanup import (
                is_cover_boilerplate,
                looks_like_garbage_title,
            )

            _rlpe_cleanup_fns = (looks_like_garbage_title, is_cover_boilerplate)
        except Exception:
            _rlpe_cleanup_fns = (None, None)
    return _rlpe_cleanup_fns


def clean_title_cell(raw):
    """Empty the cell when the title is a parse artifact (P2 rules)."""
    if raw in (None, ""):
        return raw
    bad, _ = _get_rlpe_cleanup()
    if bad is not None and bad(str(raw)):
        return ""
    return raw


def clean_abstract_cell(raw):
    """Empty the cell when the 'abstract' is repository cover text (P2)."""
    if raw in (None, ""):
        return raw
    _, boiler = _get_rlpe_cleanup()
    if boiler is not None and boiler(str(raw)):
        return ""
    return raw


# ---------------------------------------------------------------------------
# 2026-12-14 (exporters P2-6 / P2-9): row helpers shared by the delivery writers.
#
# ``g`` / ``joinlist`` / ``geo_col`` were copied verbatim into export_csv.py and
# export_xlsx.py; ``image_name`` was a copy that had already DRIFTED (the CSV
# side truncated an over-long name and added a content hash, the xlsx side
# concatenated raw, so one row produced two different 图像文件 values and a
# >255-byte name simply failed on the xlsx side). One definition each, imported
# by both writers.
# ---------------------------------------------------------------------------


def g(r, *path, default=""):
    """Nested ``dict.get`` used by the column lambdas of both writers."""
    cur = r
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
        if cur is None:
            return default
    return cur


def joinlist(v, sep="; "):
    if isinstance(v, list):
        return sep.join(str(x) for x in v)
    return v if v else ""


def geo_col(r, field, sep=" | "):
    """Join one field of ``metadata.geology_links`` into a single cell."""
    links = g(r, "metadata", "geology_links", default=[])
    if isinstance(links, list):
        vals = [
            str(link.get(field, "")) for link in links if isinstance(link, dict) and link.get(field)
        ]
        return sep.join(vals)
    return ""


def image_name(r):
    """Deliverable file name for a panel: ``<paper_id>__<basename>``.

    Over-long names are truncated with a content hash appended. The threshold
    is 200 UTF-8 bytes because the consumer is a filesystem: a name past 255
    bytes cannot be created at all, and the hash keeps two truncated names
    from colliding. Both the CSV and the xlsx deliverable must agree on this,
    otherwise the same row points at two different image files.
    """
    panel_path = r.get("panel_path") or ""
    if not panel_path:
        return ""
    pid = r.get("paper_id") or "nopaper"
    base = os.path.basename(panel_path)
    name = f"{pid}__{base}"
    if len(name.encode("utf-8")) <= 200:
        return name
    stem, ext = os.path.splitext(base)
    digest = hashlib.md5(panel_path.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    # Budget in BYTES, not characters: the previous version sliced the stem by
    # character count against a byte budget, so a 120-character Chinese name
    # (360 bytes) still produced a 380-byte file name and kept failing. Total
    # = pid + "__" + stem + "_" + 12-char digest + ext.
    budget = max(0, 185 - len(pid.encode("utf-8")) - len(ext.encode("utf-8")))
    stem_trunc = stem.encode("utf-8")[:budget].decode("utf-8", "ignore")
    return f"{pid}__{stem_trunc}_{digest}{ext}"


def panel_index(r):
    """``panel_index`` lives on the row; ``metadata`` never carried it."""
    v = r.get("panel_index")
    if v is None:
        v = g(r, "metadata", "panel_index")
    return v


def species_source(r):
    """Hybrid rows carry an explicit source; the rest fall back to the method."""
    v = g(r, "metadata", "species_source")
    if v:
        return v
    return g(r, "metadata", "extraction_method")


def llm_model_version(r):
    """Gemma rows write it on the row; the classic path writes it in metadata."""
    v = g(r, "metadata", "llm_model_version")
    if v:
        return v
    return r.get("llm_model_version")
