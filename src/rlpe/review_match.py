"""Shared matching rules for human review corrections.

The API and the pipeline must agree byte-for-byte on which rows a review
correction addresses: the API flips ``image_verified`` (and the species
overlay) on the live ``RESULT_CACHE`` rows so the operator sees the change
immediately, and the pipeline replays the same ``corrections.jsonl`` on the
next run. The two sides used to carry hand-copied implementations of the same
predicate, and they had already diverged once: one side compared
``panel_path`` with ``startswith``, the other compared bare file names, so a
correction addressed by an exporter-produced file name applied to the live
view and silently missed on the re-run (audit 2026-12-14, api P2-10 /
pipeline_b P2-7). Everything both sides need now lives here.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

# ``/jobs/<id>/files/<relative path>`` — the URL shape ``_run_job`` stamps
# onto ``panel_path`` before returning rows to the browser.
_FILES_URL_RE = re.compile(r"^/jobs/([^/]+)/files/")


def correction_basename(value: object) -> str:
    """Return the file name of a panel path, tolerating URL and POSIX forms.

    Row paths are absolute filesystem paths, while a correction submitted
    from the browser carries either a ``/jobs/<id>/files/...`` URL or a
    relative name. Only the file name is stable across those forms, so that
    is what the match compares.
    """
    raw = str(value or "").strip().replace("\\", "/").rstrip("/")
    if not raw:
        return ""
    raw = unquote(raw.split("?", 1)[0].split("#", 1)[0])
    return raw.rsplit("/", 1)[-1]


def job_id_from_files_url(value: object) -> str:
    """Recover the job id from a ``/jobs/<id>/files/...`` panel URL."""
    match = _FILES_URL_RE.match(str(value or "").strip())
    return match.group(1) if match else ""


def row_matches_correction(
    correction: Any,
    *,
    paper_id: str,
    figure_id: str,
    panel_id: str,
    panel_name: str,
    allow_suffix: bool = False,
) -> bool:
    """True when *correction* addresses the row identified by the arguments.

    Matching order, identical on both sides:

    1. ``paper_id`` must be equal (always required).
    2. ``figure_id`` must be equal *when the correction carries one*.
       The CLI corrections file omits it to mean "every figure of this
       paper"; the API model requires it, so the web path never relies on
       the looser rule.
    3. A correction that names ``panel_id`` matches on that alone — the id
       is the stable identity and survives a ``panel_path`` rewrite.
    4. Otherwise a ``panel_path`` matches when the two file names are equal.
    5. A correction with neither identifier keeps the legacy figure-wide
       semantics used by the CLI corrections file.

    ``panel_id`` and ``panel_name`` must be the row's identity *before* any
    overlay is applied: a ``corrected_label`` rewrites ``row["panel_id"]``,
    so matching against the live field made one correction change which
    rows the next correction hit.
    """
    if not isinstance(correction, dict):
        return False
    if correction.get("paper_id") != paper_id:
        return False
    corr_figure = correction.get("figure_id")
    if corr_figure and corr_figure != figure_id:
        return False
    corr_panel_id = correction.get("panel_id")
    if corr_panel_id:
        return str(corr_panel_id) == panel_id
    corr_panel_path = correction.get("panel_path")
    if corr_panel_path:
        target = correction_basename(corr_panel_path)
        if not target:
            return False
        if target == panel_name:
            return True
        # ``allow_suffix`` is for the replay path only. The pipeline renames
        # panel images once it knows the species (``_finalize_rows`` stamps
        # ``{genus}_{species}_{year}_{author}_{short}_panel_01.png``), so a
        # correction captured against the previous export's ``panel_01.png``
        # addresses a row whose name no longer equals it. The suffix test is
        # opaque to the live API, where both names come from the same run.
        return bool(allow_suffix) and len(target) >= 8 and panel_name.endswith(target)
    return True
