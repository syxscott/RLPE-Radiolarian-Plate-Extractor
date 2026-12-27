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
- claim-aware (2026-11-24): the channels testify about DIFFERENT claims
  of a row. ``consensus`` is the only channel that speaks to the claim a
  GBDB occurrence actually makes — "this panel / chart cell depicts
  species X". ``readback`` (printed label <-> panel) and ``authority``
  (the name exists in PBDB) support it, but neither can tell a
  mis-associated panel from a correct one: the printed number reads
  fine and both species exist. ``temporal`` / ``stratigraphic`` /
  ``geographic`` are sanity checks of the row's NON-taxonomic fields.
  The earlier rule ("any 2 confirmed channels") therefore let a
  mis-associated panel auto-accept on authority + temporal + geographic
  alone, and scored a second model naming a CONGENER as ``unknown`` —
  indistinguishable from full agreement. See ``EMISSION_RULES``.
- fail-closed (user decision, 2026-11-01): when an external authority is
  unreachable the channel returns ``unknown`` WITH ``authority_unavailable``.
  Under ``strict`` an unreachable PBDB means zero auto-accepts (authority
  is required) — a batch during an API outage degrades to quarantine
  instead of shipping rows whose names were never checked.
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
                  production/llm/run_consensus.py (model pair is user choice).
                  Panel rows: the second model names the species of the
                  panel image. Range-chart rows have no panel image and
                  get a ``table_cell`` sidecar instead (the second model
                  reads the species' range off the chart image).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ._verify_checks import (
    _formation_ma_window as _impl_formation_ma_window,
)
from ._verify_checks import (
    _row_age_window as _impl_row_age_window,
)
from ._verify_checks import (
    _row_coords_and_country as _impl_row_coords_and_country,
)
from ._verify_checks import (
    check_authority as _impl_check_authority,
)
from ._verify_checks import (
    check_consensus as _impl_check_consensus,
)
from ._verify_checks import (
    check_geographic as _impl_check_geographic,
)
from ._verify_checks import (
    check_review_denylist as _impl_check_review_denylist,
)
from ._verify_checks import (
    check_stratigraphic as _impl_check_stratigraphic,
)
from ._verify_checks import (
    check_temporal as _impl_check_temporal,
)

CONFIRMED = "confirmed"
CONTRADICTED = "contradicted"
UNKNOWN = "unknown"

PANEL_ROW = "panel"
TABLE_ROW = "table"

# The emission rule, in one place (decide() implements it).
EMISSION_RULES = (
    "any contradicted channel -> quarantine. "
    "standard/annotate: >=1 identity channel (consensus) confirmed AND >=1 hard "
    "channel (readback/authority) confirmed AND identity+hard confirmations >= "
    "min_confirmed. strict, panel rows: consensus + readback + authority all "
    "confirmed. strict, range-chart rows (no printed label exists): consensus "
    "(table-cell confirmation) + authority confirmed. "
    "temporal/stratigraphic/geographic confirmations never count toward "
    "acceptance; their contradictions still quarantine."
)

CHANNELS = (
    "readback",
    "authority",
    "temporal",
    "stratigraphic",
    "geographic",
    "consensus",
    "review_denylist",
)

AUTO_ACCEPT = "auto_accept"
QUARANTINE = "quarantine"

# Boundary tolerance for the Ma-overlap tests (P1 2026-12-14).
#
# Adjacent ICS stages SHARE their boundary - Changhsingian base =
# Wuchiapingian top = 254.14 Ma - so two windows that merely touch give
# ``overlap = min(top) - max(base) = 0.0``. The old ``overlap > 0.0``
# test read that exact contact as a contradiction and quarantined the
# row. This is the same 1.0 Ma yardstick as
# ``geology_extraction.ages_consistent(..., tol_ma=1.0)``
# (geology_extraction.py:1524), which answers the identical "can these
# two intervals describe the same age?" question for caption-vs-anchor
# ages. One constant here so channels 3 and 4 cannot drift apart;
# hoisting it into geology_extraction (or a shared constants module)
# needs a file this change does not own.
#
# Why 1.0 Ma is safe: a real stage-level disagreement is at least one
# full ICS stage wide (shortest Phanerozoic stages are ~1.0-1.5 Ma, and
# the extracted window is normally a whole stage), while residual <1 Ma
# gaps come from ICS table rounding or from a window naming a boundary
# interval ("Changhsingian-Wuchiapingian"). So the tolerance bridges a
# shared boundary or rounding noise, never a genuinely disjoint pair.
AGE_OVERLAP_TOL_MA = 1.0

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
    # PANEL_ROW (image + printed label) or TABLE_ROW (range-chart cell:
    # readback is structurally impossible, the table-cell consensus
    # carries the association) — strict differs by kind, see EMISSION_RULES.
    row_kind: str = PANEL_ROW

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
            "row_kind": self.row_kind,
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
    if method in {"printed_number_ocr_readback", "printed_number_ocr_anchor"}:
        return Verdict(
            "readback",
            CONFIRMED,
            reason="printed panel number re-read by OCR matches",
            evidence={"association_method": method},
        )
    if "readback_swap" in reasons_str or method == "readback_swap":
        # Round-8 fix (P1-4): the producer stamps the swap in
        # ``association_method`` (pipeline.py:8522), not in
        # review_reasons — the earlier reader only checked reasons, so
        # the contradiction branch never fired on real output.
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
    return _impl_check_authority(row)


check_authority.__dict__["__wrapped__"] = _impl_check_authority


# ---------------------------------------------------------------------------
# Channel 3: temporal consistency (PBDB occurrence window vs extracted age)
# ---------------------------------------------------------------------------


def _row_age_window(row: dict[str, Any]) -> tuple[float, float] | None:
    """Extracted age window (ma_top >= ma_base) from geology summary."""
    return _impl_row_age_window(row)


_row_age_window.__dict__["__wrapped__"] = _impl_row_age_window


def check_temporal(row: dict[str, Any]) -> Verdict:
    return _impl_check_temporal(row)


check_temporal.__dict__["__wrapped__"] = _impl_check_temporal


# ---------------------------------------------------------------------------
# Channel 4: stratigraphic consistency (GBDB formation gazetteer)
# ---------------------------------------------------------------------------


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
    return _impl_formation_ma_window(formation_info)


_formation_ma_window.__dict__["__wrapped__"] = _impl_formation_ma_window


def check_stratigraphic(row: dict[str, Any]) -> Verdict:
    return _impl_check_stratigraphic(row)


check_stratigraphic.__dict__["__wrapped__"] = _impl_check_stratigraphic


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
    return _impl_row_coords_and_country(row)


_row_coords_and_country.__dict__["__wrapped__"] = _impl_row_coords_and_country


def check_geographic(row: dict[str, Any]) -> Verdict:
    return _impl_check_geographic(row)


check_geographic.__dict__["__wrapped__"] = _impl_check_geographic


# ---------------------------------------------------------------------------
# Channel 6: cross-model consensus (sidecar from production/llm/run_consensus.py)
# ---------------------------------------------------------------------------

# A second model that answers with the WHOLE caption's species list is not
# an identification. Above this many candidates the sidecar scores unknown
# instead of letting "species in others" confirm by inclusion.
CONSENSUS_MAX_CANDIDATES = 3
# Floor for the second model's self-reported confidence, when it gives one.
CONSENSUS_MIN_CONFIDENCE = 0.5

# Tokens dropped before two taxon strings are compared. Lower-case only;
# a CAPITALISED token after the epithet is an author string and ends it.
_OPEN_NOMENCLATURE_TOKENS = frozenset(
    (
        "cf aff sp spp indet ind nov gen gen et al sensu sl ss non ex gr ms "
        "auct forma morph stype hybrid subsp subspe var n"
    ).split()
)
_TAXON_TOKEN_RE = re.compile(r"\((?P<par>[^()]*)\)|(?P<word>[\w][\w'’\-]*)")
# Evidence that a capitalised word after the genus is an AUTHOR string
# rather than an OCR-capitalised epithet ("Canoptum Poissoni").
_AUTHOR_EVIDENCE_RE = re.compile(
    r"\b(?:1[5-9]\d{2}|20\d{2})[a-z]?\b|\bet\s+al\b|&|\band\b|\bex\b|\bin\b"
    r"|\bsensu\b|\bemend\b|\bnov\b",
    re.I,
)


def taxon_parts(name: str | None) -> tuple[str, str]:
    """``(genus, epithet)`` of a taxon string, lowercased, with open-
    nomenclature qualifiers, parenthesised subgenera and trailing author
    strings removed::

        "Canoptum cf. poissoni Nakaseko & Nishimura, 1980" -> ("canoptum", "poissoni")
        "Hegleria (?) sp."                                 -> ("hegleria", "")
        "Albaillella sp. G"                                -> ("albaillella", "g")

    A capitalised word directly after the genus counts as an author only
    when the rest of the string carries author evidence (year, ``&``,
    ``et al.``). Without it the word is an OCR-capitalised epithet —
    reading it as an author would degrade the row to "genus-level" and
    make it agree with ANY congener the second model names.
    """
    text = name or ""
    genus = epithet = ""
    for m in _TAXON_TOKEN_RE.finditer(text):
        if m.group("par") is not None:
            continue  # "(?)" doubt marker or a parenthesised subgenus
        word = m.group("word") or ""
        if not word or not word[:1].isalpha():
            continue
        low = word.lower()
        if not genus:
            genus = low
            continue
        if low in _OPEN_NOMENCLATURE_TOKENS:
            continue
        looks_like_author = (
            word[:1].isupper()
            and len(word) > 1
            and (
                bool(_AUTHOR_EVIDENCE_RE.search(text[m.end() :]))
                or text[: m.start()].rstrip().endswith(",")
            )
        )
        if not looks_like_author:
            epithet = low
        break
    return genus, epithet


def is_table_row(md: dict[str, Any] | None) -> bool:
    """Range-chart occurrence row (W1 A13.5) — no panel image, no printed label."""
    if not isinstance(md, dict):
        return False
    return md.get("occurrence_source") == "range_chart" and isinstance(md.get("table_occ"), dict)


def consensus_eligible(row: dict[str, Any], policy: str = "standard") -> bool:
    """Whether a second-model call can change this row's band.

    Consensus is the identity evidence every policy requires, so the
    call is worth making exactly when nothing ELSE already disqualifies
    the row: no channel contradicted, and the hard channel(s) the
    policy demands are confirmed (panel rows: readback or authority —
    both under strict; range-chart rows: authority, the only one that
    exists). Unstamped rows (no ``metadata.verification``) are never
    eligible — verify first.

    The old selector (``emit_band == auto_accept``) could not work
    once consensus became a prerequisite: before the second reading no
    row is auto_accept, so the runner would have checked nothing.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy!r} (expected one of {POLICIES})")
    ver = (row.get("metadata") or {}).get("verification")
    if not isinstance(ver, dict) or not ver:
        return False
    if ver.get("contradicted"):
        return False
    confirmed = set(ver.get("confirmed") or [])
    if is_table_row(row.get("metadata") or {}):
        return "authority" in confirmed
    if policy == "strict":
        return "readback" in confirmed and "authority" in confirmed
    return bool(confirmed & set(_HARD_CHANNELS))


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
    return _impl_check_consensus(row)


check_consensus.__dict__["__wrapped__"] = _impl_check_consensus


def check_review_denylist(row: dict[str, Any]) -> Verdict:
    """Channel 7: the pipeline's own rule-based review evidence.

    Round-8 fix (P2-6): the strongest anti-hallucination stamps the
    pipeline computes (``epithet_not_in_text`` = probable LLM world-
    knowledge completion; ``non_paleontological_paper``; unexplained
    ``panels_missing``) previously never reached the gate — a row
    carrying them could still auto-accept. These are DENY-LIST reasons:
    any hit quarantines regardless of channel confirmations.
    """
    return _impl_check_review_denylist(row)


check_review_denylist.__dict__["__wrapped__"] = _impl_check_review_denylist


CHANNEL_FUNCS = {
    "readback": check_readback,
    "authority": check_authority,
    "temporal": check_temporal,
    "stratigraphic": check_stratigraphic,
    "geographic": check_geographic,
    "consensus": check_consensus,
    "review_denylist": check_review_denylist,
}

POLICIES = ("annotate", "standard", "strict")


# ---------------------------------------------------------------------------
# Emission policy
# ---------------------------------------------------------------------------

# Channels and the claims they testify about (see EMISSION_RULES).
#
# identity: evidence for "this panel / chart cell depicts species X" —
#   the claim a GBDB occurrence actually makes.
# hard: supporting evidence — ``readback`` = the printed label belongs
#   to this panel (association), ``authority`` = the name is a real
#   taxon (name). Neither can tell a mis-associated panel from a
#   correct one on its own.
# temporal / stratigraphic / geographic: sanity of the row's
#   NON-taxonomic fields. Their confirmations never count toward
#   acceptance; their contradictions still quarantine.
_IDENTITY_CHANNELS = ("consensus",)
_HARD_CHANNELS = ("readback", "authority")
_FIELD_CHANNELS = ("temporal", "stratigraphic", "geographic")


def decide(
    verification: RowVerification, policy: str = "standard", min_confirmed: int = 2
) -> RowVerification:
    """Apply the emission rule (``EMISSION_RULES``) to a verified row.

    standard: no contradiction AND >= 1 identity channel confirmed AND
              >= 1 hard channel confirmed AND (identity + hard)
              confirmations >= ``min_confirmed``.
    strict:   standard's identity requirement AND, for panel rows, BOTH
              hard channels (readback + authority); range-chart rows
              have no printed label, so strict asks for authority only.
    annotate: computes the same band as standard (so the annotate-mode
              baseline measures what the gate WOULD do) — callers must
              not filter on it; ``verify_rows`` stamps
              ``emit_band="annotate_only"`` instead so no consumer can
              accidentally ship it.

    2026-11-24: the earlier rule ("any ``min_confirmed`` confirmed
    channels") counted field channels as if they testified about the
    species. A mis-associated panel auto-accepted on authority +
    temporal + geographic with no evidence at all about the panel's
    identity; the fix is claim-aware counting, not a higher threshold.
    """
    if policy not in POLICIES:
        # Round-8 fix (P2-3): a misspelled policy silently degraded to
        # standard ("Standard"/"annotat"), turning strict off or the
        # gate on. Fail loudly instead.
        raise ValueError(f"unknown policy: {policy!r} (expected one of {POLICIES})")
    if min_confirmed < 1:
        # Round-8 fix (P2-2): min_confirmed=0 auto-accepts rows with
        # ZERO confirmations (reason literally "confirmed:").
        raise ValueError(f"min_confirmed must be >= 1, got {min_confirmed}")
    reasons: list[str] = []
    conf = verification.confirmed
    contradicted = verification.contradicted
    identity = [c for c in _IDENTITY_CHANNELS if c in conf]
    hard = [c for c in _HARD_CHANNELS if c in conf]
    effective = len(identity) + len(hard)
    if contradicted:
        band = QUARANTINE
        reasons.append(f"contradicted:{','.join(contradicted)}")
    else:
        if effective < min_confirmed:
            reasons.append(f"insufficient_confirmations:need_{min_confirmed}_have_{effective}")
        if not identity:
            reasons.append("missing:identity(consensus)")
        if verification.row_kind == TABLE_ROW:
            # No printed label exists, so authority is the only possible
            # hard channel; strict states it as its own requirement.
            if "authority" not in conf:
                reasons.append(
                    "missing:strict:authority"
                    if policy == "strict"
                    else "missing:hard(readback|authority)"
                )
        elif not hard:
            reasons.append("missing:hard(readback|authority)")
        elif policy == "strict":
            reasons.extend(f"missing:strict:{c}" for c in _HARD_CHANNELS if c not in conf)
        if reasons:
            band = QUARANTINE
        else:
            band = AUTO_ACCEPT
            reasons.append(f"confirmed:{','.join(conf)}")
    verification.emit_band = band
    verification.reasons = reasons
    return verification


def verify_row(
    row: dict[str, Any],
    channels: Iterable[str] = CHANNELS,
    policy: str = "annotate",
    min_confirmed: int = 2,
) -> RowVerification:
    """Run the selected channels over one finalized row.

    The ``review_denylist`` channel (pipeline review evidence) is
    ALWAYS included — it runs even when a caller selects a channel
    subset, because deny-list hits must quarantine regardless of what
    else confirmed.
    """
    md = row.get("metadata") or {}
    v = RowVerification(
        paper_id=str(row.get("paper_id") or ""),
        figure_id=str(row.get("figure_id") or ""),
        panel_id=row.get("panel_id"),
        row_kind=TABLE_ROW if is_table_row(md) else PANEL_ROW,
    )
    names = list(channels)
    if "review_denylist" not in names:
        names.append("review_denylist")
    for name in names:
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
        md = row.get("metadata")
        if md is None:
            md = {}
            row["metadata"] = md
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

    def _bin(channel: str) -> dict[str, int]:
        return per_channel.setdefault(channel, {CONFIRMED: 0, CONTRADICTED: 0, UNKNOWN: 0})

    for v in verifications:
        bands[v.emit_band] = bands.get(v.emit_band, 0) + 1
        for verdict in v.verdicts:
            _bin(verdict.channel)[verdict.state] += 1
    kinds: dict[str, int] = {}
    n_identity = n_hard = n_eligible = 0
    for v in verifications:
        kinds[v.row_kind] = kinds.get(v.row_kind, 0) + 1
        conf = set(v.confirmed)
        has_identity = any(c in conf for c in _IDENTITY_CHANNELS)
        if v.row_kind == TABLE_ROW:
            has_hard = "authority" in conf
        else:
            has_hard = any(c in conf for c in _HARD_CHANNELS)
        n_identity += has_identity
        n_hard += has_hard
        # a consensus call is worth making only when nothing else already
        # disqualifies the row (production/llm/run_consensus.py --select eligible)
        n_eligible += has_hard and not v.contradicted
    return {
        "n_rows": len(verifications),
        "emit_bands": bands,
        "auto_accept_rate": bands.get(AUTO_ACCEPT, 0) / n,
        "identity_confirmed_rate": n_identity / n,
        "hard_confirmed_rate": n_hard / n,
        "consensus_eligible_rate": n_eligible / n,
        "row_kinds": kinds,
        "per_channel": {
            c: {k: round(cnt / n, 4) for k, cnt in states.items()}
            for c, states in per_channel.items()
        },
    }
