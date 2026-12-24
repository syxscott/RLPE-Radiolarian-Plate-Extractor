"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .verify import Any, Verdict


def check_authority(row: dict[str, Any]) -> Verdict:
    """Species-level PBDB match ⇒ confirmed; genus-only fallback or
    species absent-from-authority ⇒ contradicted ONLY when the epithet
    also has no text attestation; unreachable ⇒ unknown+fail-closed flag."""
    from .verify import CONFIRMED, CONTRADICTED, UNKNOWN, Verdict

    md = row.get("metadata") or {}
    payload = md.get("paleodb")
    species = (row.get("species") or "").strip()
    if not species:
        return Verdict("authority", UNKNOWN, reason="row has no species")
    if not isinstance(payload, dict) or not payload:
        # PBDB was never run (use_paleodb off) — distinct from unreachable.
        return Verdict(
            "authority",
            UNKNOWN,
            reason="paleodb enrichment absent (use_paleodb off?)",
            evidence={"fail_closed": True},
        )
    if payload.get("error"):
        return Verdict(
            "authority",
            UNKNOWN,
            reason=f"PBDB unreachable: {payload['error']}",
            evidence={"fail_closed": True, "authority_unavailable": True},
        )
    if not payload.get("looked_up"):
        return Verdict(
            "authority", UNKNOWN, reason="PBDB lookup not attempted", evidence={"fail_closed": True}
        )
    tax = payload.get("taxonomy") or {}
    # Round-8 fix (P1-1/P1-2): the serialized payload is
    # ``TaxonomyMatch.to_dict()`` — keys ``name`` / ``rank`` / ``source``
    # (the earlier ``accepted_name``/``taxon_name`` reads matched keys
    # nothing in the repo writes, so the channel was 100% dead). The
    # genus-fallback marker is ``source == "genus_fallback"``
    # (paleodb.py:489); the unattested-epithet signal is the pipeline's
    # ``review_reasons`` stamp "epithet_not_in_text" (pipeline.py:10916).
    accepted = str(tax.get("name") or "").strip()
    rank = str(tax.get("rank") or "").strip()
    genus_fallback = str(tax.get("source") or "") == "genus_fallback"
    if accepted and not genus_fallback:
        # exact species match against the row species (case-insensitive)
        if accepted.lower() == species.lower():
            return Verdict(
                "authority",
                CONFIRMED,
                reason="species-level PBDB name match",
                evidence={"name": accepted, "rank": rank},
            )
        # Prefix confirm ONLY at species rank — a genus-rank record
        # ("Collosphaera") must never hard-confirm a binomial row
        # ("Collosphaera huxleyi"), which is exactly what the
        # genus-fallback rule below exists to prevent (round-8 P1-2c).
        if rank == "species" and species.lower().startswith(accepted.lower()):
            return Verdict(
                "authority",
                CONFIRMED,
                reason="PBDB species name matches the row species prefix",
                evidence={"name": accepted, "rank": rank},
            )
    if genus_fallback:
        epithet_attested = "epithet_not_in_text" not in (md.get("review_reasons") or [])
        if not epithet_attested:
            return Verdict(
                "authority",
                CONTRADICTED,
                reason="only genus resolvable in PBDB AND epithet absent from source text",
                evidence={"genus": accepted},
            )
        return Verdict(
            "authority",
            UNKNOWN,
            reason="genus-only PBDB resolution (no species record)",
            evidence={"genus": accepted},
        )
    if accepted == "" or tax == {}:
        # species not in PBDB at all: common for endemic/Jurassic-Cretaceous
        # Tethyan taxa. Not a contradiction by itself — unknown.
        return Verdict(
            "authority",
            UNKNOWN,
            reason="no PBDB record for this species",
            evidence={"queried": species},
        )
    return Verdict(
        "authority",
        UNKNOWN,
        reason="PBDB match present but not species-level",
        evidence={"name": accepted, "rank": rank},
    )


def check_temporal(row: dict[str, Any]) -> Verdict:
    from .verify import (
        _OPEN_NOMENCLATURE_RE,
        AGE_OVERLAP_TOL_MA,
        CONFIRMED,
        CONTRADICTED,
        UNKNOWN,
        Verdict,
    )

    md = row.get("metadata") or {}
    payload = md.get("paleodb") or {}
    species = (row.get("species") or "").strip()
    window = _row_age_window(row)
    occs = payload.get("occurrences") or []
    if not occs or window is None:
        return Verdict(
            "temporal", UNKNOWN, reason="missing PBDB occurrences or extracted age window"
        )
    # collect the PBDB time span from occurrences (non-numeric Ma
    # cells are skipped; if nothing numeric remains the channel is
    # unknown — a malformed payload must never raise out of a channel)
    ma_tops = [
        float(o["max_ma"])
        for o in occs
        if isinstance(o.get("max_ma"), (int, float))
        and not isinstance(o.get("max_ma"), bool)  # bool is an int subclass
        and math.isfinite(float(o["max_ma"]))
    ]
    ma_bases = [
        float(o["min_ma"])
        for o in occs
        if isinstance(o.get("min_ma"), (int, float))
        and not isinstance(o.get("min_ma"), bool)
        and math.isfinite(float(o["min_ma"]))
    ]
    if not ma_tops or not ma_bases:
        return Verdict("temporal", UNKNOWN, reason="PBDB occurrences carry no numeric Ma bounds")
    pb_top = max(ma_tops)
    pb_base = min(ma_bases)
    if not math.isfinite(pb_top) or not math.isfinite(pb_base):
        return Verdict("temporal", UNKNOWN, reason="PBDB Ma bounds not numeric")
    overlap = min(window[0], pb_top) - max(window[1], pb_base)
    open_nom = bool(_OPEN_NOMENCLATURE_RE.search(species))
    # P1 2026-12-14: ``>= -AGE_OVERLAP_TOL_MA`` (not ``> 0.0``) so an exact
    # boundary contact (overlap == 0.0, e.g. Changhsingian base 254.14 =
    # Wuchiapingian top 254.14) counts as agreement instead of falling
    # through to CONTRADICTED and silently quarantining the row.
    if overlap >= -AGE_OVERLAP_TOL_MA:
        return Verdict(
            "temporal",
            CONFIRMED,
            reason="extracted age overlaps PBDB occurrence window",
            evidence={
                "row_ma": list(window),
                "pbdb_ma": [pb_top, pb_base],
                # Honest value: may be 0.0 (contact) or slightly negative
                # (within tolerance) - never clamped to 0.
                "overlap_ma": round(overlap, 3),
                "tol_ma": AGE_OVERLAP_TOL_MA,
            },
        )
    if open_nom:
        return Verdict(
            "temporal",
            UNKNOWN,
            reason="no temporal overlap but species is open-nomenclature",
            evidence={
                "row_ma": list(window),
                "pbdb_ma": [pb_top, pb_base],
                "overlap_ma": round(overlap, 3),
                "tol_ma": AGE_OVERLAP_TOL_MA,
            },
        )
    return Verdict(
        "temporal",
        CONTRADICTED,
        reason="extracted age window disjoint from PBDB occurrence window",
        evidence={
            "row_ma": list(window),
            "pbdb_ma": [pb_top, pb_base],
            "overlap_ma": round(overlap, 3),
            "tol_ma": AGE_OVERLAP_TOL_MA,
        },
    )


def check_stratigraphic(row: dict[str, Any]) -> Verdict:
    from .verify import AGE_OVERLAP_TOL_MA, CONFIRMED, CONTRADICTED, UNKNOWN, Verdict

    md = row.get("metadata") or {}
    gbdb = md.get("gbdb") or {}
    formation_info = gbdb.get("formation") or {}
    window = _row_age_window(row)
    if not formation_info or window is None:
        return Verdict(
            "stratigraphic", UNKNOWN, reason="no GBDB formation lookup or no extracted age"
        )
    pair = _formation_ma_window(formation_info)
    if pair is None:
        return Verdict(
            "stratigraphic",
            UNKNOWN,
            reason="GBDB formation intervals not classifiable to Ma",
            evidence={"early_intervals": formation_info.get("early_intervals")},
        )
    f_top_f, f_base_f = pair
    overlap = min(window[0], f_top_f) - max(window[1], f_base_f)
    # Same shared-boundary rule as check_temporal: a formation whose
    # interval ends exactly where the row's window starts is agreement.
    if overlap >= -AGE_OVERLAP_TOL_MA:
        return Verdict(
            "stratigraphic",
            CONFIRMED,
            reason="extracted age overlaps the GBDB formation interval",
            evidence={
                "row_ma": list(window),
                "formation_ma": [f_top_f, f_base_f],
                "overlap_ma": round(overlap, 3),
                "tol_ma": AGE_OVERLAP_TOL_MA,
            },
        )
    return Verdict(
        "stratigraphic",
        CONTRADICTED,
        reason="extracted age outside the GBDB formation interval",
        evidence={
            "row_ma": list(window),
            "formation_ma": [f_top_f, f_base_f],
            "overlap_ma": round(overlap, 3),
            "tol_ma": AGE_OVERLAP_TOL_MA,
        },
    )


def check_geographic(row: dict[str, Any]) -> Verdict:
    from .verify import _COUNTRY_BBOX, CONFIRMED, CONTRADICTED, UNKNOWN, Verdict

    pair, country = _row_coords_and_country(row)
    if pair is None:
        return Verdict("geographic", UNKNOWN, reason="no coordinates on row")
    lat, lon = pair
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        return Verdict(
            "geographic",
            CONTRADICTED,
            reason="coordinates outside physical bounds",
            evidence={"lat": lat, "lon": lon},
        )
    ev: dict[str, Any] = {"lat": lat, "lon": lon}
    if country and country in _COUNTRY_BBOX:
        min_lon, min_lat, max_lon, max_lat = _COUNTRY_BBOX[country]
        # Round-8 fix (P2-4): antimeridian wrap — Russia's bbox runs to
        # 190 (Chukotka east of 180 is reported as lon -175 by
        # geocoders); accept ``lon + 360`` when the raw value misses.
        in_lon = min_lon <= lon <= max_lon or (
            max_lon > 180.0 and min_lon <= lon + 360.0 <= max_lon
        )
        if not (min_lat <= lat <= max_lat and in_lon):
            return Verdict(
                "geographic",
                CONTRADICTED,
                reason="coordinates grossly outside the stated country",
                evidence={**ev, "country": country},
            )
        return Verdict(
            "geographic",
            CONFIRMED,
            reason="coordinates inside the stated country's bounding box",
            evidence={**ev, "country": country},
        )
    # No stated country or unknown bbox: physical bounds pass = weak confirm.
    return Verdict(
        "geographic",
        UNKNOWN,
        reason="coordinates physical-only (no resolvable country)",
        evidence=ev,
    )


def check_consensus(row: dict[str, Any]) -> Verdict:
    """Second, independent reading of the SAME evidence (panel image or
    chart image).

    2026-11-24 (claim-aware gate): this is the identity channel — the only
    one that can tell a mis-associated panel from a correct one — so its
    verdicts are strict about disagreement:

    * same binomial (qualifiers/authors ignored)      -> confirmed
    * row is genus-level and the genus agrees         -> confirmed
    * second model genus-level, row has an epithet   -> unknown (less specific)
    * same genus, different epithet                  -> CONTRADICTED
    * different genus                                -> CONTRADICTED

    The earlier code scored "same genus, different species" as unknown,
    which is exactly what a figure-number mis-association inside a plate
    looks like.
    """
    from .verify import (
        CONFIRMED,
        CONSENSUS_MAX_CANDIDATES,
        CONSENSUS_MIN_CONFIDENCE,
        CONTRADICTED,
        UNKNOWN,
        Verdict,
        is_table_row,
        taxon_parts,
    )

    md = row.get("metadata") or {}
    cons = md.get("consensus")
    if not isinstance(cons, dict) or not cons:
        return Verdict("consensus", UNKNOWN, reason="no consensus sidecar on this row")
    models = cons.get("models") or []
    if cons.get("error"):
        # Round-8 fix (P2-1): a second-model API outage must score
        # UNKNOWN (fail-closed), never CONTRADICTED — run_consensus
        # writes species=[] alongside the error, and the empty list
        # previously read as "second model extracted no species",
        # quarantining every candidate row during an outage.
        return Verdict(
            "consensus",
            UNKNOWN,
            reason=f"consensus provider error: {cons['error']}",
            evidence={"models": models, "fail_closed": True},
        )
    if len(models) < 2:
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="consensus needs >= 2 model opinions",
            evidence={"models": models},
        )

    if cons.get("kind") == "table_cell" and is_table_row(md):
        present = cons.get("present")
        evidence: dict[str, Any] = {"models": models, "kind": "table_cell"}
        for key in ("zone", "zones", "range_top_ma", "range_base_ma"):
            if cons.get(key) not in (None, "", []):
                evidence[key] = cons[key]
        if present is True:
            return Verdict(
                "consensus",
                CONFIRMED,
                reason="second model read the species' range off the chart; it covers this cell",
                evidence=evidence,
            )
        if present is False:
            return Verdict(
                "consensus",
                CONTRADICTED,
                reason="second model read the chart; the species' range does not cover this cell",
                evidence=evidence,
            )
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="second model could not read this cell off the chart",
            evidence=evidence,
        )

    if is_table_row(md):
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="range-chart row needs a table-cell confirmation sidecar",
            evidence={"models": models},
        )

    species = (row.get("species") or "").strip()
    others = [str(s).strip() for s in (cons.get("species") or []) if str(s).strip()]
    if len(others) > CONSENSUS_MAX_CANDIDATES:
        return Verdict(
            "consensus",
            UNKNOWN,
            reason=(
                f"second model listed {len(others)} species — a caption dump, not an identification"
            ),
            evidence={"models": models, "n_candidates": len(others)},
        )
    confidence = cons.get("confidence")
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        if confidence < CONSENSUS_MIN_CONFIDENCE:
            return Verdict(
                "consensus",
                UNKNOWN,
                reason=f"second model confidence {confidence} below {CONSENSUS_MIN_CONFIDENCE}",
                evidence={"models": models, "confidence": confidence},
            )
    if not others:
        return Verdict(
            "consensus",
            CONTRADICTED,
            reason="second model extracted no species for this panel",
            evidence={"models": models},
        )

    genus, epithet = taxon_parts(species)
    evidence = {"models": models, "species": species, "others": others[:3]}
    if not genus:
        return Verdict(
            "consensus", UNKNOWN, reason="row species has no parseable genus", evidence=evidence
        )
    same_taxon: list[str] = []
    congener: list[str] = []
    genus_only: list[str] = []
    for other in others:
        g2, e2 = taxon_parts(other)
        if g2 != genus:
            continue
        if epithet == "" or e2 == epithet:
            same_taxon.append(other)
        elif e2 == "":
            genus_only.append(other)
        else:
            congener.append(other)
    if same_taxon:
        return Verdict(
            "consensus",
            CONFIRMED,
            reason="second model agrees on the species"
            if epithet
            else "second model agrees on the genus (row is genus-level)",
            evidence=evidence,
        )
    if congener:
        return Verdict(
            "consensus",
            CONTRADICTED,
            reason="second model names a different species of the same genus for this panel",
            evidence=evidence,
        )
    if genus_only:
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="second model agrees on genus but gives no epithet",
            evidence=evidence,
        )
    return Verdict(
        "consensus",
        CONTRADICTED,
        reason="second model names a different genus for this panel",
        evidence=evidence,
    )


def check_review_denylist(row: dict[str, Any]) -> Verdict:
    """Channel 7: the pipeline's own rule-based review evidence.

    Round-8 fix (P2-6): the strongest anti-hallucination stamps the
    pipeline computes (``epithet_not_in_text`` = probable LLM world-
    knowledge completion; ``non_paleontological_paper``; unexplained
    ``panels_missing``) previously never reached the gate — a row
    carrying them could still auto-accept. These are DENY-LIST reasons:
    any hit quarantines regardless of channel confirmations.
    """
    from .verify import CONTRADICTED, UNKNOWN, Verdict

    md = row.get("metadata") or {}
    reasons = [str(r) for r in (md.get("review_reasons") or [])]
    hits = []
    for r in reasons:
        if r in ("epithet_not_in_text", "non_paleontological_paper"):
            hits.append(r)
        elif r.startswith("panels_missing"):
            hits.append("panels_missing")
    if hits:
        return Verdict(
            "review_denylist",
            CONTRADICTED,
            reason="pipeline review deny-list hit",
            evidence={"reasons": hits},
        )
    return Verdict("review_denylist", UNKNOWN, reason="no deny-list reasons")


def _row_age_window(row: dict[str, Any]) -> tuple[float, float] | None:
    """Extracted age window (ma_top >= ma_base) from geology summary."""
    md = row.get("metadata") or {}
    summary = md.get("geology_summary") or {}
    links = md.get("geology_links") or []

    def _pair(source: dict) -> tuple[float, float] | None:
        try:
            top = source.get("ma_top")
            base = source.get("ma_base")
            if top is None or base is None:
                return None
            top_f, base_f = float(top), float(base)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(top_f) and math.isfinite(base_f)):
            return None
        if top_f < base_f:
            top_f, base_f = base_f, top_f
        return (top_f, base_f)

    pair = _pair(summary)
    if pair:
        return pair
    for link in links:
        if isinstance(link, dict):
            pair = _pair(link)
            if pair:
                return pair
    return None


def _formation_ma_window(formation_info: dict[str, Any]) -> tuple[float, float] | None:
    """Ma bounds for a GBDB formation from its interval names.

    Round-8 fix (P1-3): ``GBDBFormationInfo`` has NO age fields — the
    earlier reader matched ``early_age``/``late_age`` keys nothing in
    the repo writes (channel was 100% dead). The real shape is
    ``early_intervals: list[str]`` (GBDB sections-table interval
    names); each name is classified through the ICS table
    (``stratigraphy.classify_age_string``) and the union of the
    classified spans forms the formation's plausible Ma window.
    """
    intervals = formation_info.get("early_intervals") or []
    if not isinstance(intervals, list):
        return None
    tops: list[float] = []
    bases: list[float] = []
    from .stratigraphy import classify_age_string

    for name in intervals:
        if not isinstance(name, str) or not name.strip():
            continue
        cls = classify_age_string(name)
        if cls.confidence < 0.5 or cls.ma_top is None or cls.ma_base is None:
            continue
        try:
            tops.append(float(cls.ma_top))
            bases.append(float(cls.ma_base))
        except (TypeError, ValueError):
            continue
    if not tops or not bases:
        return None
    # Union envelope in the same (larger, smaller) = (older, younger)
    # convention _row_age_window normalises to — the earlier
    # (max(tops), min(bases)) shape inverted the pair for
    # single-interval formations (Changhsingian top=251.9 < base=254.1)
    # and made every overlap negative.
    all_bounds = tops + bases
    return (max(all_bounds), min(all_bounds))


def _row_coords_and_country(row: dict[str, Any]) -> tuple[tuple[float, float] | None, str]:
    md = row.get("metadata") or {}
    summary = md.get("geology_summary") or {}
    lat = summary.get("modern_latitude")
    lon = summary.get("modern_longitude")
    country = str(summary.get("country") or "")
    if lat is None or lon is None:
        for link in md.get("geology_links") or []:
            if isinstance(link, dict):
                # Round-8 fix (P2-5): falsy-zero — a legit equator /
                # prime-meridian 0.0 must not be skipped by ``or``.
                if link.get("modern_latitude") is not None and lat is None:
                    lat = link.get("modern_latitude")
                if link.get("modern_longitude") is not None and lon is None:
                    lon = link.get("modern_longitude")
                country = country or str(link.get("country") or "")
                if lat is not None and lon is not None:
                    break
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, country.lower().strip()
    return (lat_f, lon_f), country.lower().strip()
