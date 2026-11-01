"""L1 independent verification layer (W2, 2026-11-01).

The pipeline's quality machinery is rich but all ANNOTATIVE: needs_review
flags, Wilson CIs, PBDB/GBDB enrichments, LLM-evidence verdicts — none of
it gates emission. This module is the missing EMISSION GATE:

    row --channels--> verdicts --policy--> emit_band ("auto_accept" | "quarantine")

Design rules (from the 7-round audit history):
- independence: every channel must be a DIFFERENT source of evidence
  than the LLM that produced the species (OCR readback, PBDB authority,
  temporal/stratigraphic/geographic consistency, cross-model consensus).
  The same-model Stage-5 self-critique is explicitly NOT a channel.
- fail-closed (user decision, 2026-11-01): when an external authority is
  unreachable the channel returns ``unknown`` WITH ``authority_unavailable``
  — under ``strict`` policy a row then cannot reach auto_accept on
  readback alone... see ``EMISSION_RULES``: strict additionally requires
  one *hard* confirmation (readback or authority), so a batch during an
  API outage degrades to quarantine instead of shipping unverified rows.
- annotate-first: ``policy="annotate"`` only stamps verdicts (for the
  baseline trigger-rate measurement every new channel must run through
  before its gate is switched on — discipline rule #3).

Channels (each returns a Verdict):
  readback        OCR read-back of the printed panel number (exists in
                  pipeline: ``printed_number_ocr_readback`` /
                  ``readback_swap`` / ``panel_label_mismatch`` /
                  ``non_micrograph_crop_readback``)
  authority       PBDB species-level accepted-name match
  temporal        PBDB occurrence Ma window vs the row's extracted age
  stratigraphic   GBDB formation/section age vs extracted age
  geographic      coordinate sanity (|lat|<=90, lon range) + country
                  keyword agreement where both present
  consensus       cross-model agreement, from the sidecar written by
                  production/run_consensus.py (model pair is user choice)
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

CONFIRMED = "confirmed"
CONTRADICTED = "contradicted"
UNKNOWN = "unknown"

CHANNELS = ("readback", "authority", "temporal", "stratigraphic", "geographic", "consensus")

AUTO_ACCEPT = "auto_accept"
QUARANTINE = "quarantine"

# Open-nomenclature tails: temporal contradiction is expected for
# long-ranging open taxa, so they downgrade to unknown.
_OPEN_NOMENCLATURE_RE = re.compile(
    r"\b(?:sp\.|spp\.|cf\.|aff\.|ex\.|gr\.|sensu|indet\.?)\s*$|\?$", re.I
)


@dataclass(slots=True)
class Verdict:
    channel: str
    state: str  # confirmed / contradicted / unknown
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "state": self.state,
            "reason": self.reason,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class RowVerification:
    paper_id: str
    figure_id: str
    panel_id: str | None
    verdicts: list[Verdict] = field(default_factory=list)
    emit_band: str = QUARANTINE
    reasons: list[str] = field(default_factory=list)

    @property
    def confirmed(self) -> list[str]:
        return [v.channel for v in self.verdicts if v.state == CONFIRMED]

    @property
    def contradicted(self) -> list[str]:
        return [v.channel for v in self.verdicts if v.state == CONTRADICTED]

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "figure_id": self.figure_id,
            "panel_id": self.panel_id,
            "emit_band": self.emit_band,
            "reasons": self.reasons,
            "confirmed": self.confirmed,
            "contradicted": self.contradicted,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


# ---------------------------------------------------------------------------
# Channel 1: OCR read-back (from pipeline stamps — independent of the LLM)
# ---------------------------------------------------------------------------


def check_readback(row: dict[str, Any]) -> Verdict:
    md = row.get("metadata") or {}
    method = str(md.get("association_method") or "")
    reasons = md.get("review_reasons") or []
    reasons_str = " ".join(str(r) for r in reasons)
    needs = md.get("needs_review")
    if method == "printed_number_ocr_readback":
        return Verdict(
            "readback",
            CONFIRMED,
            reason="printed panel number re-read by OCR matches",
            evidence={"association_method": method},
        )
    if "readback_swap" in reasons_str or md.get("readback_swap"):
        return Verdict(
            "readback",
            CONTRADICTED,
            reason="OCR read-back transposed label/panel; auto-swap applied",
            evidence={"association_method": method},
        )
    if "panel_label_mismatch" in reasons_str:
        return Verdict(
            "readback",
            CONTRADICTED,
            reason="OCR read-back disagrees with the panel label",
            evidence={"association_method": method},
        )
    if "non_micrograph_crop_readback" in reasons_str or "non_micrograph_crop_readback" in md:
        return Verdict(
            "readback",
            CONTRADICTED,
            reason="crop read-back shows a non-micrograph fragment",
            evidence={"association_method": method},
        )
    if needs and "readback" in reasons_str:
        return Verdict(
            "readback",
            CONTRADICTED,
            reason="read-back flagged for review",
            evidence={"association_method": method},
        )
    return Verdict(
        "readback",
        UNKNOWN,
        reason="no printed-number read-back evidence on this row",
        evidence={"association_method": method} if method else {},
    )


# ---------------------------------------------------------------------------
# Channel 2: PBDB taxonomic authority (independent external database)
# ---------------------------------------------------------------------------


def check_authority(row: dict[str, Any]) -> Verdict:
    """Species-level PBDB match ⇒ confirmed; genus-only fallback or
    species absent-from-authority ⇒ contradicted ONLY when the epithet
    also has no text attestation; unreachable ⇒ unknown+fail-closed flag."""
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
    accepted = str(tax.get("accepted_name") or tax.get("taxon_name") or "").strip()
    rank = str(tax.get("accepted_rank") or tax.get("taxon_rank") or "").strip()
    genus_fallback = bool(tax.get("from_genus_fallback") or tax.get("tax_from_genus"))
    if accepted and not genus_fallback:
        # exact species/accepted match against the row species (case-insensitive)
        if accepted.lower() == species.lower():
            return Verdict(
                "authority",
                CONFIRMED,
                reason="species-level accepted_name match in PBDB",
                evidence={"accepted_name": accepted, "rank": rank},
            )
        # PBDB name is a compatible normalisation (binomial prefix)
        if species.lower().startswith(accepted.lower()):
            return Verdict(
                "authority",
                CONFIRMED,
                reason="accepted_name matches the row species prefix",
                evidence={"accepted_name": accepted, "rank": rank},
            )
    if genus_fallback:
        epithet_attested = bool(md.get("epithet_supported_by_text"))
        if epithet_attested is False:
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
        evidence={"accepted_name": accepted, "rank": rank},
    )


# ---------------------------------------------------------------------------
# Channel 3: temporal consistency (PBDB occurrence window vs extracted age)
# ---------------------------------------------------------------------------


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


def check_temporal(row: dict[str, Any]) -> Verdict:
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
    if overlap > 0.0:
        return Verdict(
            "temporal",
            CONFIRMED,
            reason="extracted age overlaps PBDB occurrence window",
            evidence={
                "row_ma": list(window),
                "pbdb_ma": [pb_top, pb_base],
                "overlap_ma": round(overlap, 3),
            },
        )
    if open_nom:
        return Verdict(
            "temporal",
            UNKNOWN,
            reason="no temporal overlap but species is open-nomenclature",
            evidence={"row_ma": list(window), "pbdb_ma": [pb_top, pb_base]},
        )
    return Verdict(
        "temporal",
        CONTRADICTED,
        reason="extracted age window disjoint from PBDB occurrence window",
        evidence={"row_ma": list(window), "pbdb_ma": [pb_top, pb_base]},
    )


# ---------------------------------------------------------------------------
# Channel 4: stratigraphic consistency (GBDB formation gazetteer)
# ---------------------------------------------------------------------------


def check_stratigraphic(row: dict[str, Any]) -> Verdict:
    md = row.get("metadata") or {}
    gbdb = md.get("gbdb") or {}
    formation_info = gbdb.get("formation") or {}
    window = _row_age_window(row)
    if not formation_info or window is None:
        return Verdict(
            "stratigraphic", UNKNOWN, reason="no GBDB formation lookup or no extracted age"
        )
    f_top = formation_info.get("ma_top") or formation_info.get("early_age")
    f_base = formation_info.get("ma_base") or formation_info.get("late_age")
    try:
        f_top_f, f_base_f = float(f_top), float(f_base)
    except (TypeError, ValueError):
        return Verdict("stratigraphic", UNKNOWN, reason="GBDB formation Ma bounds not numeric")
    if f_top_f < f_base_f:
        f_top_f, f_base_f = f_base_f, f_top_f
    overlap = min(window[0], f_top_f) - max(window[1], f_base_f)
    if overlap > 0.0:
        return Verdict(
            "stratigraphic",
            CONFIRMED,
            reason="extracted age overlaps the GBDB formation interval",
            evidence={"row_ma": list(window), "formation_ma": [f_top_f, f_base_f]},
        )
    return Verdict(
        "stratigraphic",
        CONTRADICTED,
        reason="extracted age outside the GBDB formation interval",
        evidence={"row_ma": list(window), "formation_ma": [f_top_f, f_base_f]},
    )


# ---------------------------------------------------------------------------
# Channel 5: geographic sanity
# ---------------------------------------------------------------------------

# Rough bounding boxes for countries frequently seen in the corpus
# (min_lon, min_lat, max_lon, max_lat). Deliberately generous — this
# channel catches *gross* contradictions (a "Japan" locality at -40°),
# not geocoding noise.
_COUNTRY_BBOX: dict[str, tuple[float, float, float, float]] = {
    "japan": (122.0, 23.0, 154.0, 46.0),
    "china": (73.0, 17.0, 135.0, 54.0),
    "russia": (19.0, 41.0, 190.0, 82.0),
    "usa": (-180.0, 18.0, -66.0, 72.0),
    "united states": (-180.0, 18.0, -66.0, 72.0),
    "canada": (-141.0, 41.0, -52.0, 84.0),
    "india": (68.0, 6.0, 98.0, 36.0),
    "turkey": (25.0, 35.0, 45.0, 43.0),
    "italy": (6.0, 36.0, 19.0, 47.0),
    "poland": (14.0, 49.0, 25.0, 55.0),
    "germany": (5.5, 47.0, 15.5, 55.5),
    "france": (-5.5, 41.0, 10.0, 51.5),
    "spain": (-10.0, 35.5, 5.0, 44.0),
    "new zealand": (166.0, -47.5, 179.0, -34.0),
    "australia": (112.0, -44.0, 154.0, -10.0),
    "indonesia": (94.0, -11.0, 141.0, 6.5),
    "philippines": (116.0, 4.5, 127.0, 19.0),
    "thailand": (97.0, 5.5, 106.0, 21.0),
    "vietnam": (102.0, 8.5, 110.0, 23.5),
    "iran": (44.0, 25.0, 64.0, 40.0),
    "oman": (51.5, 16.5, 60.0, 26.5),
    "chile": (-76.0, -56.0, -66.0, -17.0),
    "argentina": (-74.0, -55.0, -53.0, -21.0),
    "south africa": (16.0, -35.0, 33.0, -22.0),
    "antarctica": (-180.0, -90.0, 180.0, -60.0),
}


def _row_coords_and_country(row: dict[str, Any]) -> tuple[tuple[float, float] | None, str]:
    md = row.get("metadata") or {}
    summary = md.get("geology_summary") or {}
    lat = summary.get("modern_latitude")
    lon = summary.get("modern_longitude")
    country = str(summary.get("country") or "")
    if lat is None or lon is None:
        for link in md.get("geology_links") or []:
            if isinstance(link, dict):
                lat = link.get("modern_latitude") or lat
                lon = link.get("modern_longitude") or lon
                country = country or str(link.get("country") or "")
                if lat is not None and lon is not None:
                    break
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, country.lower().strip()
    return (lat_f, lon_f), country.lower().strip()


def check_geographic(row: dict[str, Any]) -> Verdict:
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
        if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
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


# ---------------------------------------------------------------------------
# Channel 6: cross-model consensus (sidecar from production/run_consensus.py)
# ---------------------------------------------------------------------------


def check_consensus(row: dict[str, Any]) -> Verdict:
    md = row.get("metadata") or {}
    cons = md.get("consensus")
    if not isinstance(cons, dict) or not cons:
        return Verdict("consensus", UNKNOWN, reason="no consensus sidecar on this row")
    models = cons.get("models") or []
    if len(models) < 2:
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="consensus needs >= 2 model opinions",
            evidence={"models": models},
        )
    species = (row.get("species") or "").strip().lower()
    others = [str(s).strip().lower() for s in (cons.get("species") or []) if str(s).strip()]
    if not others:
        return Verdict(
            "consensus",
            CONTRADICTED,
            reason="second model extracted no species for this panel",
            evidence={"models": models},
        )
    if species and species in others:
        return Verdict(
            "consensus",
            CONFIRMED,
            reason="second model agrees on the species",
            evidence={"models": models, "species": species},
        )
    # same genus counts as partial — still unknown (species-level identity differs)
    genus = species.split()[0] if species else ""
    if genus and any(o.split() and o.split()[0] == genus for o in others):
        return Verdict(
            "consensus",
            UNKNOWN,
            reason="second model agrees on genus but not species",
            evidence={"models": models, "others": others[:3]},
        )
    return Verdict(
        "consensus",
        CONTRADICTED,
        reason="second model extracted a different species set",
        evidence={"models": models, "others": others[:3]},
    )


CHANNEL_FUNCS = {
    "readback": check_readback,
    "authority": check_authority,
    "temporal": check_temporal,
    "stratigraphic": check_stratigraphic,
    "geographic": check_geographic,
    "consensus": check_consensus,
}


# ---------------------------------------------------------------------------
# Emission policy
# ---------------------------------------------------------------------------

# "hard" channels carry POSITIVE independent evidence about either the
# panel pairing (readback) or the taxon identity (authority).
_HARD_CHANNELS = ("readback", "authority")


def decide(
    verification: RowVerification, policy: str = "standard", min_confirmed: int = 2
) -> RowVerification:
    """Apply the emission rule to a verified row.

    standard: >= min_confirmed confirmed AND 0 contradicted.
    strict:   standard AND at least one hard channel confirmed
              (fail-closed during authority outages).
    annotate: never bands (returns QUARANTINE band but stamps a reason
              saying annotation-only — callers must not filter on it).
    """
    reasons: list[str] = []
    n_conf = len(verification.confirmed)
    n_contra = len(verification.contradicted)
    has_hard = any(c in verification.confirmed for c in _HARD_CHANNELS)
    if n_contra:
        band = QUARANTINE
        reasons.append(f"contradicted:{','.join(verification.contradicted)}")
    elif n_conf >= min_confirmed and (policy != "strict" or has_hard):
        band = AUTO_ACCEPT
        reasons.append(f"confirmed:{','.join(verification.confirmed)}")
    else:
        band = QUARANTINE
        missing = min_confirmed - n_conf
        reasons.append(f"insufficient_confirmations:need_{min_confirmed}_have_{n_conf}")
        if policy == "strict" and not has_hard:
            reasons.append("strict_requires_hard_channel")
    verification.emit_band = band
    verification.reasons = reasons
    return verification


def verify_row(
    row: dict[str, Any],
    channels: Iterable[str] = CHANNELS,
    policy: str = "annotate",
    min_confirmed: int = 2,
) -> RowVerification:
    """Run the selected channels over one finalized row."""
    v = RowVerification(
        paper_id=str(row.get("paper_id") or ""),
        figure_id=str(row.get("figure_id") or ""),
        panel_id=row.get("panel_id"),
    )
    for name in channels:
        func = CHANNEL_FUNCS.get(name)
        if func is None:
            continue
        try:
            v.verdicts.append(func(row))
        except Exception as exc:  # noqa: BLE001 — a channel bug must never kill the run
            v.verdicts.append(
                Verdict(name, UNKNOWN, reason=f"channel error: {type(exc).__name__}: {exc}")
            )
    return decide(v, policy=policy, min_confirmed=min_confirmed)


def verify_rows(
    rows: list[dict[str, Any]],
    channels: Iterable[str] = CHANNELS,
    policy: str = "annotate",
    min_confirmed: int = 2,
) -> tuple[list[dict[str, Any]], list[RowVerification]]:
    """Verify + stamp every row (annotate/standard/strict policy).

    Stamps ``metadata.verification`` with the full verdict record and
    ``metadata.emit_band``. Returns the stamped rows (same order) and
    the RowVerification objects for aggregate reporting.
    """
    verifications: list[RowVerification] = []
    for row in rows:
        v = verify_row(row, channels=channels, policy=policy, min_confirmed=min_confirmed)
        md = row.setdefault("metadata", {})
        md["verification"] = v.to_dict()
        md["emit_band"] = v.emit_band if policy != "annotate" else "annotate_only"
        verifications.append(v)
    return rows, verifications


def summarize(verifications: list[RowVerification]) -> dict[str, Any]:
    """Batch-level channel statistics for the annotate-mode baseline."""
    n = len(verifications) or 1
    bands: dict[str, int] = {}
    per_channel: dict[str, dict[str, int]] = {
        c: {CONFIRMED: 0, CONTRADICTED: 0, UNKNOWN: 0} for c in CHANNELS
    }
    for v in verifications:
        bands[v.emit_band] = bands.get(v.emit_band, 0) + 1
        for verdict in v.verdicts:
            per_channel[verdict.channel][verdict.state] += 1
    return {
        "n_rows": len(verifications),
        "emit_bands": bands,
        "auto_accept_rate": bands.get(AUTO_ACCEPT, 0) / n,
        "per_channel": {
            c: {k: round(cnt / n, 4) for k, cnt in states.items()}
            for c, states in per_channel.items()
        },
    }
