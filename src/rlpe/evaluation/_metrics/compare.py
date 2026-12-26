"""Before/after prediction comparison helpers."""

from __future__ import annotations

from typing import Any

from ..gold import normalize_species
from . import _compat


def compare_before_after(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare baseline (e.g. classical rules) and enhanced (e.g. LLM-first)
    predictions against gold labels.

    Reports panel match accuracy before/after, the delta, and the mean
    LLM/LLM confidence in the "after" set.

    Round 9 (Bug-M2): the merge key is ``(paper_id, figure_id, panel_id)``,
    NOT ``(paper_id, figure_id, panel_path)``. The legacy implementation
    used ``panel_path`` and silently dropped every row where one side
    had ``panel_path=None`` (the common LLM-first case where the panel
    image isn't cropped yet — see ``pipeline.py:_llm_first_extract``).
    Dropping those rows means ``n_samples=0`` and ``match_improvement=0.0``
    regardless of actual performance — a silent regression that
    invalidated every LLM vs rules comparison.

    Note: panel_id can be None (e.g. placeholder rows). We exclude those
    from the merge so the count is "rows where both sides agree on a
    concrete panel", which is the meaningful comparison unit.
    """
    import pandas as pd

    df_b = pd.DataFrame(before_rows).copy()
    df_a = pd.DataFrame(after_rows).copy()
    df_g = pd.DataFrame(gold_rows).copy()

    # Flatten ``metadata.llm_confidence`` (and a couple other common
    # metadata fields) into top-level columns so the merge+aggregation
    # code can read them directly. Without this, ``llm_confidence``
    # would be buried in a ``metadata`` dict column and the agg below
    # would silently fall back to 0.0.
    for df in (df_b, df_a):
        if "metadata" in df.columns:
            md = df["metadata"].apply(lambda x: x if isinstance(x, dict) else {})
            # Legacy alias for rows exported before the 2026-12-26 rename.
            df["llm_confidence"] = md.apply(
                lambda x: x.get("llm_confidence", x.get("gemma_confidence"))
            )

    # Audit 2026-09-01 CR-27: normalise ``panel_id`` on both pred
    # frames and the gold frame before merging. Without this,
    # ``panel_id="1"`` (pred) and ``panel_id="01"`` (gold) become two
    # different merge keys, the eval sees N_pred=200 / N_gold=180 and
    # the ``correct_*`` columns are computed on the wrong rows. Use
    # ``_normalize_panel_id`` (the canonical ASCII-fold form) so the
    # join matches the eval pipeline elsewhere.
    if "panel_id" in df_b.columns:
        df_b["panel_id"] = df_b["panel_id"].apply(
            lambda v: _compat._normalize_panel_id(v) if isinstance(v, str) else v
        )
    if "panel_id" in df_a.columns:
        df_a["panel_id"] = df_a["panel_id"].apply(
            lambda v: _compat._normalize_panel_id(v) if isinstance(v, str) else v
        )
    if "panel_id" in df_g.columns:
        df_g["panel_id"] = df_g["panel_id"].apply(
            lambda v: _compat._normalize_panel_id(v) if isinstance(v, str) else v
        )
    # Round 9 fix: key on (paper_id, figure_id, panel_id) — panel_id is the
    # logical identity of a panel, panel_path is a downstream artefact that
    # the LLM-first path leaves as None.
    key_cols = ["paper_id", "figure_id", "panel_id"]
    for col in key_cols:
        if col not in df_b:
            df_b[col] = None
        if col not in df_a:
            df_a[col] = None
        if col not in df_g:
            df_g[col] = None

    if "species" not in df_g:
        df_g["species"] = None
    # audit 2026-07-26: ensure both prediction frames have a species
    # column so the merge always produces species_before/species_after
    # (otherwise one-sided species raises KeyError at the .fillna line).
    if "species" not in df_b:
        df_b["species"] = None
    if "species" not in df_a:
        df_a["species"] = None

    # Drop rows with no panel_id from BOTH sides — they're placeholders
    # and would silently inflate the merge denominator with junk.
    df_b = df_b[df_b["panel_id"].notna()]
    df_a = df_a[df_a["panel_id"].notna()]

    merged = df_b.merge(df_a, on=key_cols, suffixes=("_before", "_after"))
    merged = merged.merge(df_g[key_cols + ["species"]], on=key_cols, how="left")
    merged = merged.rename(columns={"species": "gold_species"})
    # 2026-12-14 audit (P0): the gold merge above is a LEFT join, so a
    # predicted row the gold never annotated keeps gold_species = NaN.
    # NaN normalises to an empty string and _compat._species_compatible("", "") is
    # True, so an EMPTY prediction on an unannotated panel scored as
    # correct and match_acc climbed to 1.0 whenever the gold covered only
    # part of the corpus. A row without a gold annotation is not evaluable:
    # drop it from the denominator instead of crediting it.
    merged = merged[merged["gold_species"].notna()]

    # Note: ``panel_id`` is part of the merge key, so it appears ONCE in
    # the merged DataFrame (no _before/_after suffix). The species
    # columns DO get suffixes because they aren't in the merge key.
    # Audit 2026-09-01 CR-26: replace strict ``==`` with
    # :func:`_species_compatible` so cf./aff. / trinomial /
    # trinomial-vs-binomial comparisons count as "correct" (matching
    # the rest of the eval pipeline — ``_species_compatible`` is the
    # canonical species-equality helper). Without this,
    # compare_before_after under-reports both ``before_acc`` and
    # ``after_acc`` by ~5-10 pp because the same species with two
    # different naming conventions is counted as a mismatch.
    def _match_one(row: Any, left: str, right: str) -> Any:
        """Audit 2026-09-04 (CI regression fix): coerce the
        apply-axis-1 result to a scalar so an empty merged frame
        doesn't fail with "Cannot set a DataFrame with multiple
        columns to the single column". On a non-empty frame
        ``_norm_species`` returns a ``str`` and ``_species_compatible``
        a ``bool``; on an empty frame ``row`` can be an empty
        Series-like and the apply's vectorised lambda returns a
        multi-column frame instead of a scalar Series.
        """
        try:
            l = _compat._norm_species(normalize_species(row.get(left))) or ""
        except Exception:
            l = ""
        try:
            r = _compat._norm_species(normalize_species(row.get(right))) or ""
        except Exception:
            r = ""
        return _compat._species_compatible(l, r)

    merged["correct_before"] = merged.apply(
        lambda r: _match_one(r, "species_before", "gold_species"),
        axis=1,
    )
    merged["correct_after"] = merged.apply(
        lambda r: _match_one(r, "species_after", "gold_species"),
        axis=1,
    )

    before_acc = (
        float(merged["correct_before"].mean())
        if len(merged) and "correct_before" in merged.columns
        else 0.0
    )
    after_acc = (
        float(merged["correct_after"].mean())
        if len(merged) and "correct_after" in merged.columns
        else 0.0
    )

    # llm_confidence is flattened from metadata above (only on the
    # after-side), so it doesn't get a _after suffix — pandas only
    # suffixes overlapping non-key columns. Fall back to the suffixed
    # name if a caller pre-flattened and renamed explicitly.
    if "llm_confidence_after" in merged.columns:
        llm_col = "llm_confidence_after"
    elif "llm_confidence" in merged.columns:
        llm_col = "llm_confidence"
    else:
        llm_col = None
    llm_mean = float(merged[llm_col].fillna(0).mean()) if llm_col else 0.0

    return {
        "n_samples": int(len(merged)),
        "match_acc_before": round(before_acc, 4),
        "match_acc_after": round(after_acc, 4),
        "match_improvement": round(after_acc - before_acc, 4),
        "llm_confidence_mean": round(llm_mean, 4),
    }
