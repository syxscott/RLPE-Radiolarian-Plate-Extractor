"""Prediction loading and gold-set evaluation."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..gold import GoldPanel, load_gold, match_panel, normalize_species
from . import _compat
from .report import EvaluationReport, PaperMetrics

logger = logging.getLogger("rlpe.evaluation.metrics")


def evaluate(predictions: list[dict[str, Any]], gold: list[GoldPanel]) -> EvaluationReport:
    """Score predictions against a gold set.

    Predictions are dicts with keys: paper_id, panel_id, species.
    A prediction is considered to "match" a gold panel if
    :func:`match_panel` returns True. Species comparison is
    case-insensitive whitespace-normalized equality.

    When multiple predictions have the same (paper_id, panel_id), the
    one with a non-empty species (or with the highest ``confidence``)
    is preferred. This matters when both a taxon-recognizer hit and a
    caption-parser hit exist for the same panel.
    """
    by_paper: dict[str, PaperMetrics] = defaultdict(lambda: PaperMetrics(paper_id=""))
    for g in gold:
        # Resolve the gold paper_id through the alias map so a Bragin
        # gold row (slug ``bragin2025``) and a Bragin pred row
        # (hash ``2e85364a3c605326``) land in the same PaperMetrics
        # bucket. Without this, Bragin showed 0% panel_match because
        # the two streams keyed off different identifiers.
        canonical_paper_id = _compat._normalize_paper_id(g.paper_id)
        m = by_paper[canonical_paper_id]
        m.paper_id = canonical_paper_id
        m.n_gold += 1

    # Build a list of predictions per (paper_id, figure_id, panel_id).
    # The figure_id is in the key so that the same panel label appearing
    # in two different figures (e.g. "1" in fig_1 and "1" in fig_2) is
    # treated as two distinct predictions. Without this, a single pred
    # "1" would falsely satisfy gold entries in every figure that
    # contains a panel labeled "1".
    pred_groups: dict[tuple[str, str, str | None], list[dict[str, Any]]] = {}
    n_skipped = 0
    for p in predictions:
        if not _compat._is_real_prediction(p):
            n_skipped += 1
            continue
        # Resolve the pred paper_id through the alias map (see comment
        # in the gold ingestion block above). This makes the per-paper
        # equality check ``pid != g.paper_id`` later in this function
        # succeed for Bragin.
        pid = _compat._normalize_paper_id(p.get("paper_id"))
        fid_value = p.get("figure_id")
        # Legacy callers may omit figure_id entirely (historical wildcard
        # behaviour). An explicitly empty figure_id is malformed output and
        # must remain unmatchable so it is counted as a false positive.
        fid = fid_value or ("\x00missing-figure\x00" if "figure_id" in p else "")
        plabel = p.get("panel_id")
        if not pid:
            continue
        # Keep missing panel_ids as unmatched prediction groups. Dropping
        # them here silently inflated precision.
        pred_groups.setdefault((pid, fid, plabel), []).append(p)

    def _best_pred(preds: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not preds:
            return None
        # audit 2026-07-31: the key was (confidence, has_species) —
        # an empty-species prediction with high confidence beat a
        # correct species with lower confidence, turning a TP into
        # FN (docstring claimed the opposite). Species presence must
        # sort FIRST.
        return max(
            preds,
            key=lambda p: (
                bool((p.get("species") or "").strip()),
                float(p.get("confidence") or 0.0),
            ),
        )

    # audit 2026-07-31: a prediction group can satisfy at most ONE
    # gold entry. The old code let one pred "5" match gold "5" AND
    # gold "5a" (prefix match), scoring 2 TP from a single
    # prediction and inflating recall/F1. Groups are consumed after
    # their first successful match.
    consumed_pred_keys: set[tuple[str, str, str | None]] = set()

    for g in gold:
        # Resolve the gold paper_id through the alias map at the per-
        # paper loop too — defence-in-depth in case a future caller
        # hands in raw GoldPanels whose paper_id wasn't pre-normalised
        # at ingestion time.
        canonical_paper_id = _compat._normalize_paper_id(g.paper_id)
        m = by_paper[canonical_paper_id]
        # audit 2026-08-02: apply Layer B normalisation (roman→arabic,
        # cf./aff.→cf/aff, parenthesised-content strip, whitespace
        # collapse, lowercase) BEFORE the existing taxonomy-aware
        # ``_norm_species`` rules. This closes the hollis2006 (61.9% F1)
        # and feng2007 (83.9% F1) gap caused by surface-form mismatches.
        gold_species = _compat._norm_species(normalize_species(g.species))
        # Find a matching prediction. Restrict to predictions in the
        # same figure so panel labels in different figures don't collide.
        matched_pred: dict[str, Any] | None = None
        matched_key: tuple[str, str, str | None] | None = None
        for (pid, fid, plabel), preds in pred_groups.items():
            if (pid, fid, plabel) in consumed_pred_keys:
                continue
            if pid != canonical_paper_id:
                continue
            # Phase 55 audit: explicit guard — skip when both are non-empty
            # and differ. The Phase 68 audit relax this to also allow a
            # match when the gold uses the new ``od_plate_<pid>_p<page>_pl<N>``
            # schema and the pred uses the legacy ``od_fig_<pid>_p<page>_<idx>``
            # schema for the same (paper_id, page). Without this fallback,
            # Bandini 2011 pl08 (22 panels) + pl09 (18 panels) miss the
            # eval entirely because the verified gold was re-keyed to
            # ``od_plate_*`` but the legacy extraction never re-emitted
            # those figures with the new schema.
            gold_fig = g.figure_id or ""
            if gold_fig and fid and fid != gold_fig:
                # W0 (2026-11-01): manual gold carries human plate
                # labels ("Plate 2"/"Plate I") that live in a different
                # id space than the OD figure ids. Align them through
                # the printed plate ordinal: gold "Plate 2" ↔ pred
                # ``..._pl02``. Same ordinal = same logical figure even
                # though page tokens differ; different ordinals = skip
                # (that panel lives on another plate). When either side
                # carries no plate ordinal (legacy od_fig ids, test
                # fixtures), fall through to the page-key comparison.
                gold_ord = _compat.plate_ordinal_from_human_figure(gold_fig)
                pred_ord = _compat.plate_ordinal_from_od_figure(fid)
                if gold_ord is not None and pred_ord is not None:
                    if gold_ord != pred_ord:
                        continue
                elif _compat._figure_id_logical_key(gold_fig) != _compat._figure_id_logical_key(
                    fid
                ):
                    continue
            if match_panel(g, pid, plabel):
                cand = _best_pred(preds)
                if cand is None:
                    continue
                if matched_pred is None:
                    matched_pred = cand
                    matched_key = (pid, fid, plabel)
                else:
                    # Prefer the candidate that matches the gold species
                    cand_sp = _compat._norm_species(normalize_species(cand.get("species")))
                    cur_sp = _compat._norm_species(normalize_species(matched_pred.get("species")))
                    if (
                        cand_sp.lower() == gold_species.lower()
                        and cur_sp.lower() != gold_species.lower()
                    ):
                        matched_pred = cand
                        matched_key = (pid, fid, plabel)
        matched_pred_species = (
            _compat._norm_species(normalize_species(matched_pred.get("species")))
            if matched_pred
            else None
        )
        if matched_pred is not None:
            m.panel_match += 1
            if matched_key is not None:
                consumed_pred_keys.add(matched_key)
            if (
                gold_species
                and matched_pred_species
                and _compat._species_compatible(gold_species, matched_pred_species)
            ):
                m.species_tp += 1
                m.exact_match += 1
            elif matched_pred_species and not gold_species:
                m.species_fp += 1
            elif gold_species and not matched_pred_species:
                m.species_fn += 1
            else:
                # Phase 55 audit fix: when both gold and predicted are empty,
                # this is agreement on "no species" — not a double error (FP+FN).
                # This is a true negative for species detection.
                # When both are non-empty but different, it IS a mismatch (FP+FN).
                if not gold_species and not matched_pred_species:
                    pass  # mutual absence = agreement, no penalty
                else:
                    # Both non-empty but different species: count as FP + FN
                    m.species_fp += 1
                    m.species_fn += 1
                    m.mismatches.append(
                        {
                            "figure_id": g.figure_id,
                            "panel_id": g.panel_id,
                            "expected": gold_species,
                            "predicted": matched_pred_species or "",
                        }
                    )
        else:
            if gold_species:
                m.species_fn += 1
                m.unmatched.append(
                    {
                        "figure_id": g.figure_id,
                        "panel_id": g.panel_id,
                        "expected": gold_species,
                    }
                )

    # Audit 2026-09-04 eval-3: the scoring loop above iterates ONLY
    # ``for g in gold`` — predictions that don't match any gold entry
    # (extra pred panels, OCR-hallucinated panel_ids, etc.) were
    # silently dropped. They should be counted as panel-level FPs
    # (n_pred_panels - panel_match) AND, when they carry a non-empty
    # species, as species-level FPs. Without this pass, precision
    # stayed artificially high on runs whose pred set was larger than
    # the gold set.
    for (pid, fid, plabel), preds in pred_groups.items():
        if (pid, fid, plabel) in consumed_pred_keys:
            continue
        canonical_pid = _compat._normalize_paper_id(pid)
        m = by_paper[canonical_pid]
        m.paper_id = canonical_pid
        # Each unconsumed pred key counts as one extra panel that
        # didn't match any gold entry. The panel-level FP is
        # reflected in n_pred_panels - panel_match (already in the
        # aggregate); here we additionally count species FPs.
        best = _best_pred(preds)
        if best is not None:
            sp = _compat._norm_species(normalize_species(best.get("species")))
            if sp:
                m.species_fp += 1

    # n_pred_panels per paper (count unique (figure, panel) pairs)
    pred_per_paper: dict[str, int] = defaultdict(int)
    for pid, _fid, _plabel in pred_groups.keys():
        pred_per_paper[pid] += 1
    for pid, n in pred_per_paper.items():
        if pid not in by_paper:
            by_paper[pid] = PaperMetrics(paper_id=pid)
        by_paper[pid].n_pred_panels = n

    if n_skipped:
        # Surface this in the report so users see why pred count != raw row
        # count. Both stdout (for legacy CLI scripts that grep this line)
        # and logger.info (for library callers / log aggregators) — the
        # previous print-only path made library users get unwanted
        # stdout, the logger-only version broke a CLI test that
        # captured stdout. Emitting on both channels keeps both
        # consumers happy.
        msg = (
            f"[eval] filtered {n_skipped} placeholder-caption rows "
            f"({n_skipped}/{len(predictions)} = "
            f"{100 * n_skipped / max(1, len(predictions)):.1f}% of raw predictions)"
        )
        print(msg)
        logger.info(msg)

    # Aggregate
    total_gold = sum(m.n_gold for m in by_paper.values())
    total_tp = sum(m.species_tp for m in by_paper.values())
    total_fp = sum(m.species_fp for m in by_paper.values())
    total_fn = sum(m.species_fn for m in by_paper.values())
    total_panel_match = sum(m.panel_match for m in by_paper.values())
    total_exact = sum(m.exact_match for m in by_paper.values())

    # Papers with an empty gold set contribute no signal to a per-paper mean;
    # see species_f1_macro below.
    _scored = [m for m in by_paper.values() if m.n_gold > 0]
    agg = {
        "n_papers": len(by_paper),
        "n_papers_scored": len(_scored),
        "n_gold": total_gold,
        "species_precision": total_tp / max(1, total_tp + total_fp),
        "species_recall": total_tp / max(1, total_tp + total_fn),
        # Audit 2026-09-01 BL-28: previous key ``species_f1`` was the
        # **micro-averaged** F1 (computed from pooled TP/FP/FN across
        # all panels) but ``PaperMetrics.species_f1`` (line 159) is the
        # **macro-averaged** F1 (per-paper mean). Two identical-looking
        # numbers from the same run could differ by 5-15 pp, and a
        # paper that reports both would have reviewers (correctly) ask
        # why the same field disagrees with itself. Rename the
        # micro-averaged aggregate to ``species_f1_micro`` so the two
        # definitions are unambiguous, and add an explicit
        # ``species_f1_macro`` field that averages the per-paper F1
        # values so downstream consumers can pick whichever definition
        # they want.
        "species_f1_micro": (2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)),
        # Audit 2026-09-04 eval-5: the legacy "species_f1" key was
        # ambiguous (micro vs macro) and was removed by BL-28; old
        # downstream consumers still reading it now see 0.0%. Keep a
        # back-compat alias to the micro value so any report that
        # hasn't been updated (see report.py:56) renders a meaningful
        # number instead of zero. New code MUST use
        # ``species_f1_micro`` / ``species_f1_macro`` explicitly.
        "species_f1": (2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)),
        # 2026-12-14 (audit algo P1-1): average only papers the gold set
        # actually annotates. A paper with n_gold == 0 scores species_f1 = 0.0
        # by construction, so including it dragged the macro average down
        # whenever the prediction covered papers gold never annotated
        # (measured on a one-gold-paper fixture with one extra unannotated
        # paper: macro 0.5 where it should be 1.0). The paper-facing number
        # is therefore systematically low.
        "species_f1_macro": (
            sum(m.species_f1 for m in _scored) / max(1, len(_scored)) if _scored else 0.0
        ),
        "panel_match_rate": total_panel_match / max(1, total_gold),
        "exact_match_rate": total_exact / max(1, total_gold),
    }

    return EvaluationReport(papers=dict(by_paper), aggregate=agg)


def load_predictions_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a predictions JSONL into a flat list of dicts.

    We pass through ``metadata`` so :func:`_is_real_prediction` can
    filter out placeholder-caption rows when scoring, and ``figure_id``
    so predictions of the same panel label in different figures don't
    collide in :func:`evaluate`. An omitted ``figure_id`` key is preserved
    as omitted for legacy wildcard matching; an explicit ``None`` remains
    malformed. The full record is kept available for downstream consumers.
    """
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            row = {
                "paper_id": d.get("paper_id"),
                "panel_id": d.get("panel_id"),
                "species": d.get("species"),
                "confidence": d.get("confidence"),
                "metadata": d.get("metadata") or {},
            }
            if "figure_id" in d:
                row["figure_id"] = d["figure_id"]
            out.append(row)
    return out


def evaluate_run(predictions_path: Path, gold_dir: Path) -> EvaluationReport:
    """Convenience: load a predictions JSONL + all gold files in a dir."""
    preds = _compat.load_predictions_jsonl(predictions_path)
    all_gold: list[GoldPanel] = []
    for gold_path in sorted(gold_dir.glob("*.jsonl")):
        all_gold.extend(load_gold(gold_path))
    return _compat.evaluate(preds, all_gold)
