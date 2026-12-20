"""Audit RLPE run_output.json for review-tier / confidence / taxon-group consistency.

2026-12-20 (C/D): CLI that verifies the published data package agrees with
itself:

* every panel has a valid review_tier (trusted / association_pending /
  species_review / excluded) that matches metadata.review_tier;
* confidence_calibrated never exceeds confidence_raw and carries
  confidence_components when present;
* every figure's review_tier equals the aggregation of its panels' tiers;
* the main ``taxa`` table contains only Radiolaria; companion taxa carry a
  non-Radiolaria taxon_group in ``companion_taxa``;
* each panel.taxon_id joins to either taxa or companion_taxa.

Exit code 0 when clean, 1 when violations exist (use --no-fail to always
return 0 and just report).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from rlpe.review import (  # noqa: E402
    REVIEW_TIERS,
    aggregate_review_tier,
    clamp_unit,
)


def audit_run_output(doc: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []
    panels = doc.get("panels") or []
    figures = doc.get("figures") or []
    taxa = doc.get("taxa") or []
    companion = doc.get("companion_taxa") or []

    panel_tiers_by_fig: dict[tuple[str, str], list[str]] = {}
    valid_taxon_ids: set[str] = set()
    for t in taxa:
        if isinstance(t, dict) and t.get("taxon_id"):
            valid_taxon_ids.add(str(t["taxon_id"]))
    for t in companion:
        if isinstance(t, dict) and t.get("taxon_id"):
            valid_taxon_ids.add(str(t["taxon_id"]))

    for i, p in enumerate(panels):
        if not isinstance(p, dict):
            continue
        pid = p.get("panel_id") or f"#{i}"
        tier = p.get("review_tier")
        md = p.get("metadata") if isinstance(p.get("metadata"), dict) else {}
        md_tier = md.get("review_tier")
        if tier not in REVIEW_TIERS:
            violations.append(f"panel {pid}: invalid/missing review_tier={tier!r}")
        if md_tier is not None and tier is not None and md_tier != tier:
            violations.append(
                f"panel {pid}: review_tier={tier!r} != metadata.review_tier={md_tier!r}"
            )
        rc = p.get("confidence_raw")
        cc = p.get("confidence_calibrated")
        if rc is not None and cc is not None:
            if clamp_unit(cc) > clamp_unit(rc) + 1e-6:
                violations.append(
                    f"panel {pid}: confidence_calibrated={cc} exceeds confidence_raw={rc}"
                )
        if cc is not None and not p.get("confidence_components"):
            violations.append(f"panel {pid}: confidence_calibrated without confidence_components")
        tg = p.get("taxon_group")
        if tg and tg != "Radiolaria":
            # Companion panel must still point at a companion taxon record
            # when species is present and taxon_id was resolved.
            tid = p.get("taxon_id")
            if tid and str(tid) not in valid_taxon_ids:
                violations.append(
                    f"panel {pid}: companion taxon_id {tid} not in taxa/companion_taxa"
                )
        tid = p.get("taxon_id")
        if tid and str(tid) not in valid_taxon_ids:
            violations.append(f"panel {pid}: taxon_id {tid} missing from taxa/companion_taxa")
        if tier in REVIEW_TIERS:
            panel_tiers_by_fig.setdefault(
                (str(p.get("paper_id") or ""), str(p.get("figure_id") or "")), []
            ).append(str(tier))

    for f in figures:
        if not isinstance(f, dict):
            continue
        fid = f.get("figure_id") or "?"
        ftier = f.get("review_tier")
        if ftier not in REVIEW_TIERS:
            violations.append(f"figure {fid}: invalid/missing review_tier={ftier!r}")
            continue
        key = (str(f.get("paper_id") or ""), str(fid))
        if key in panel_tiers_by_fig:
            expected = aggregate_review_tier(panel_tiers_by_fig[key])
            if expected != ftier:
                violations.append(
                    f"figure {fid}: review_tier={ftier!r} != aggregated panels {expected!r}"
                )

    for t in taxa:
        if isinstance(t, dict):
            tg = t.get("taxon_group")
            if tg and tg != "Radiolaria":
                violations.append(
                    f"taxa: companion taxon {t.get('normalized_name') or t.get('taxon_id')} "
                    f"leaked into radiolarian main table (taxon_group={tg!r})"
                )
    for t in companion:
        if isinstance(t, dict):
            tg = t.get("taxon_group")
            if not tg or tg == "Radiolaria":
                violations.append(
                    f"companion_taxa: {t.get('normalized_name') or t.get('taxon_id')} "
                    f"missing non-Radiolaria taxon_group (got {tg!r})"
                )

    return {
        "ok": not violations,
        "n_panels": len(panels),
        "n_figures": len(figures),
        "n_taxa": len(taxa),
        "n_companion_taxa": len(companion),
        "violations": violations,
        "violation_count": len(violations),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit RLPE run_output.json consistency")
    ap.add_argument("--run-output", required=True, help="Path to run_output.json")
    ap.add_argument("--json-out", default=None, help="Optional path to write the audit report JSON")
    ap.add_argument("--no-fail", action="store_true", help="Always exit 0 even with violations")
    args = ap.parse_args(argv)
    path = Path(args.run_output)
    doc = json.loads(path.read_text(encoding="utf-8"))
    report = audit_run_output(doc)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    if report["violations"] and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
