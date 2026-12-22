"""Geology link and context conversion."""

from __future__ import annotations

from . import _compat


def _geology_links_from_meta(meta: dict[str, _compat.Any]) -> list[_compat.GeologyLinkRecord]:
    out: list[_compat.GeologyLinkRecord] = []
    for g in meta.get("geology_links", []) or []:
        if not isinstance(g, dict):
            continue
        out.append(
            _compat.GeologyLinkRecord(
                age=g.get("age"),
                chronostratigraphy=g.get("chronostratigraphy"),
                chronostratigraphy_rank=g.get("chronostratigraphy_rank"),
                ma_top=g.get("ma_top"),
                ma_base=g.get("ma_base"),
                ma_mid=g.get("ma_mid"),
                formation=g.get("formation"),
                member=g.get("member"),
                group=g.get("group"),
                lithology=g.get("lithology"),
                locality=g.get("locality"),
                country=g.get("country"),
                latitude=g.get("latitude"),
                longitude=g.get("longitude"),
                modern_latitude=_compat._resolve_modern_coord(
                    g.get("modern_latitude"), g.get("latitude")
                ),
                modern_longitude=_compat._resolve_modern_coord(
                    g.get("modern_longitude"), g.get("longitude")
                ),
                paleo_latitude=g.get("paleo_latitude"),
                paleo_longitude=g.get("paleo_longitude"),
                plate_id=g.get("plate_id"),
                reconstruction_model=g.get("reconstruction_model"),
                reconstruction_age_ma=g.get("reconstruction_age_ma"),
                sample_id=g.get("sample_id"),
                section_type=g.get("section_type"),
                section_title=g.get("section_title"),
                evidence_text=g.get("evidence_text"),
                confidence=g.get("confidence", 0.0) or 0.0,
                biozone=g.get("biozone"),
                # 2026-10-24 (scientific review round 4): forward the new
                # provenance fields — assumed-sign coordinates, every
                # locality keyword match, and the PBDB backfill provenance
                # must survive into the published record, not just the
                # matches.jsonl journal.
                hemisphere_assumed=bool(g.get("hemisphere_assumed", False)),
                localities_all=list(g["localities_all"]) if g.get("localities_all") else None,
                pbdb_filled_fields=list(g.get("pbdb_filled_fields") or []),
                # Round 22 audit: forward the coord_source marker
                # so the frontend can distinguish regex-extracted
                # coords from country-centroid fallbacks.
                coord_source=g.get("coord_source", "") or "",
                # Round 24: environment / geochem / facies fields
                # (see GeologyLinkRecord docstring in schema_models.py).
                paleoenvironment=g.get("paleoenvironment"),
                redox=g.get("redox"),
                chemostrat=g.get("chemostrat"),
                facies=g.get("facies"),
                # Phase 63 Plan 6.15 (Bug 6.15): GBIF requires
                # ``coordinateUncertaintyInMeters``. We map
                # ``coord_source`` to a representative radius (see
                # ``_coordinate_uncertainty_for``). ``None`` when the
                # coord_source isn't one of the recognised values.
                coordinate_uncertainty_in_meters=_compat._coordinate_uncertainty_for(
                    g.get("coord_source", "") or ""
                ),
                # Audit 2026-09-05 (tier3-A2): forward the per-entry
                # link provenance. ``link_source`` (sample_match /
                # locality_match / llm_inference / geo_vision_point /
                # geo_vision_layer / cross_figure_linker:*) and
                # ``figure_id`` (source figure of the link) were
                # written by the geo-vision / cross-figure stages but
                # never mapped, so exports could not trace a geology
                # fact back to the figure that produced it.
                link_source=g.get("link_source"),
                figure_id=g.get("figure_id"),
            )
        )
    return out


def _geology_context_id(geo: dict[str, _compat.Any]) -> str:
    """Build a stable ``geology_context_id`` from a geology-link dict.

    Round 22 audit: ``panel_record_from_match`` previously used
    ``_stable_id("geo", age, chrono, formation, locality, evidence_text)``
    while ``geology_contexts_from_matches`` used
    ``_stable_id("geoctx", age, chrono, formation, member, locality,
    evidence_text)``. The two IDs NEVER matched for the same
    underlying geology fact, so ``PanelRecord.geology_context_id``
    could never reference a real ``GeologyContextRecord.geology_context_id``.
    The audit also showed the panel version was missing the ``member``
    field, so a panel whose first geology link's formation was the
    same but member differed would point to the wrong context.

    This helper produces ONE stable_id scheme used by both call
    sites. We deliberately include ``member`` so the join is unique
    on the full rank triad (Group / Formation / Member), matching
    ``geology_contexts_from_matches`` (Round 18 split).
    """
    return _compat._stable_id(
        "geoctx",
        geo.get("age"),
        geo.get("chronostratigraphy"),
        geo.get("formation"),
        geo.get("member"),
        geo.get("locality"),
        geo.get("evidence_text"),
    )


def _pbdb_enrich_geology(
    matches: list[_compat.MatchResult],
) -> None:
    """In-place: fill missing geology-link fields from PBDB occurrences.

    For each unique species with a ``paleodb.occurrences`` payload
    (the PBDB occurrences list), aggregate the most-common
    ``early_interval`` (used as biozone fallback), ``formation``,
    ``locality``, ``country``, and ``latitude`` / ``longitude``.
    When a panel's first geology link is missing any of these,
    fill from the PBDB aggregation. The cross-dating use case
    (user's suggestion 1) — e.g. "did this species also occur in
    the P/T boundary?  find its biostratigraphic range" — is
    the primary motivation.

    The fill is **only** into empty fields; the original
    extracted text is preserved. The ``coord_source`` is set
    to ``"paleodb"`` for coords filled this way so the
    operator can distinguish them from regex / centroid sources.

    Round 25: this function is no-op if no ``paleodb`` payload
    is attached to any match (i.e. ``use_paleodb=False`` in
    JobOptions).

    Phase 60 Plan 3 (Bug 3.7): the function is also a no-op when
    every match's metadata already carries ``pbdb_enriched=True``.
    The flag is flipped at the end of the pass so a second call
    (e.g. the export converter invoking it again after a re-run)
    does not re-aggregate and rewrite the already-populated
    geology-link fields. Without this guard, each subsequent
    pass appended another ``[PBDB first-occurrence: ...]`` suffix
    to ``evidence_text`` and re-averaged ``ma_top`` / ``ma_base``
    (drifting them away from the original PBDB values).
    """
    # Phase 60 Plan 3 (Bug 3.7): idempotency guard.
    if matches and all((m.metadata or {}).get("pbdb_enriched") for m in matches):
        return
    # Aggregate per species: most-common non-None value per field.
    species_agg: dict[str, dict[str, _compat.Any]] = {}
    for m in matches:
        pbdb = (m.metadata or {}).get("paleodb") or {}
        occs = pbdb.get("occurrences") or []
        sp = (m.species or "").strip()
        if not sp or not occs:
            continue
        agg = species_agg.setdefault(
            sp,
            {
                "early_interval": {},
                "formation": {},
                "locality": {},
                "country": {},
                "ma_top": [],
                "ma_base": [],
                "lat": [],
                "lon": [],
            },
        )
        for o in occs:
            for f in ("early_interval", "formation", "locality", "country"):
                v = o.get(f)
                if v:
                    agg[f][v] = agg[f].get(v, 0) + 1
            # 2026-09-17 (IO review): PBDB's max_ma is the OLDER bound and
            # min_ma the younger; the codebase convention is ma_top =
            # YOUNGER boundary (ma_top < ma_base). The old mapping stuffed
            # max_ma into ma_top, inverting every PBDB-enriched range.
            mt = o.get("min_ma")  # younger bound → ma_top
            mb = o.get("max_ma")  # older bound → ma_base
            if isinstance(mt, (int, float)):
                agg["ma_top"].append(float(mt))
            if isinstance(mb, (int, float)):
                agg["ma_base"].append(float(mb))
            lat = o.get("latitude")
            lon = o.get("longitude")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                agg["lat"].append(float(lat))
                agg["lon"].append(float(lon))

    # Per-species most-common value.
    species_top: dict[str, dict[str, _compat.Any]] = {}
    for sp, agg in species_agg.items():
        top: dict[str, _compat.Any] = {}
        for f in ("early_interval", "formation", "locality", "country"):
            if agg[f]:
                top[f] = max(agg[f].items(), key=lambda x: x[1])[0]
        # Phase 63 Plan 6.21 (Bug 6.21): use ``statistics.median`` for
        # biostratigraphic range bounds. Mean of a bimodal range has
        # no biostratigraphic meaning (a Carboniferous-Cambrian mean
        # is just a number, not a real range). Median selects the
        # centre of the largest cluster and is robust to outliers.
        if agg["ma_top"]:
            import statistics as _stats

            top["ma_top"] = _stats.median(agg["ma_top"])
        if agg["ma_base"]:
            import statistics as _stats

            top["ma_base"] = _stats.median(agg["ma_base"])
        if agg["lat"]:
            top["lat"] = sum(agg["lat"]) / len(agg["lat"])
            top["lon"] = sum(agg["lon"]) / len(agg["lon"])
        species_top[sp] = top

    # Fill missing fields on each geology link.
    # 2026-10-24 (scientific review): every PBDB-sourced fill is now
    # stamped into ``pbdb_filled_fields`` so a downstream reader can
    # tell paper-extracted facts from global-taxon-distribution
    # proxies (the filled locality/formation/country are the
    # species' most-common values across ALL PBDB occurrences —
    # this specimen may never have come from there).
    for m in matches:
        sp = (m.species or "").strip()
        if not sp or sp not in species_top:
            continue
        top = species_top[sp]
        for g in (m.metadata or {}).get("geology_links") or []:
            if not isinstance(g, dict):
                continue
            _pbdb_filled = g.setdefault("pbdb_filled_fields", [])
            if not g.get("chronostratigraphy") and top.get("early_interval"):
                # 2026-10-24 (scientific review): PBDB's early_interval
                # is a CHRONOSTRATIGRAPHIC interval — the previous
                # "cross-dating" write into ``biozone`` conflated the
                # two stratigraphic disciplines (a biozone is defined
                # by taxon ranges, not by an interval name). Write it
                # to the chronostratigraphy field it belongs to, with
                # the provenance tag.
                g["chronostratigraphy"] = top["early_interval"]
                _pbdb_filled.append("chronostratigraphy")
                g.setdefault("evidence_text", "")
                g["evidence_text"] = (
                    (g.get("evidence_text") or "")[:120]
                    + f" [PBDB early_interval: {top['early_interval']}]"
                )[:300]
            if not g.get("formation") and top.get("formation"):
                g["formation"] = top["formation"]
                _pbdb_filled.append("formation")
            if not g.get("locality") and top.get("locality"):
                g["locality"] = top["locality"]
                _pbdb_filled.append("locality")
            if not g.get("country") and top.get("country"):
                g["country"] = top["country"]
                _pbdb_filled.append("country")
            # Modern coords: only fill if BOTH lat AND lon missing.
            if (
                g.get("latitude") is None
                and g.get("longitude") is None
                and top.get("lat") is not None
                and top.get("lon") is not None
            ):
                g["latitude"] = round(top["lat"], 4)
                g["longitude"] = round(top["lon"], 4)
                g["modern_latitude"] = round(top["lat"], 4)
                g["modern_longitude"] = round(top["lon"], 4)
                g["coord_source"] = "paleodb"
                g["paleo_latitude"] = None
                g["paleo_longitude"] = None
            # Ma bounds from PBDB: only if the regex didn't
            # extract them.
            if g.get("ma_top") is None and top.get("ma_top") is not None:
                g["ma_top"] = round(top["ma_top"], 2)
            if g.get("ma_base") is None and top.get("ma_base") is not None:
                g["ma_base"] = round(top["ma_base"], 2)

    # Phase 60 Plan 3 (Bug 3.7): mark every touched match as
    # already-enriched so a second call to this function short-
    # circuits via the early-return at the top. The flag lives on
    # ``match.metadata`` so the export pipeline / future callers can
    # also short-circuit on the marker without re-invoking.
    for m in matches:
        meta = m.metadata or {}
        if meta.get("paleodb") and not meta.get("pbdb_enriched"):
            meta["pbdb_enriched"] = True
            m.metadata = meta


def geology_contexts_from_matches(
    matches: list[_compat.MatchResult],
) -> list[dict[str, _compat.Any]]:
    seen: dict[str, dict[str, _compat.Any]] = {}
    # Round 25: in-place enrich missing geology fields from
    # PBDB occurrences. The enrichment is a no-op when no
    # ``paleodb.occurrences`` payload is attached, so the
    # behaviour matches the pre-R25 path for jobs that
    # don't enable ``use_paleodb``.
    _compat._pbdb_enrich_geology(matches)
    for m in matches:
        geos = (m.metadata or {}).get("geology_links") or []
        if not isinstance(geos, list):
            continue
        for g in geos:
            if not isinstance(g, dict):
                continue
            key = _compat._geology_context_id(g)
            if key in seen:
                continue
            rec = _compat.GeologyContextRecord(
                geology_context_id=key,
                sample_id=g.get("sample_id"),
                age=g.get("age"),
                chronostratigraphy=g.get("chronostratigraphy"),
                chronostratigraphy_rank=g.get("chronostratigraphy_rank"),
                ma_top=g.get("ma_top"),
                ma_base=g.get("ma_base"),
                ma_mid=g.get("ma_mid"),
                formation=g.get("formation"),
                member=g.get("member"),
                group=g.get("group"),
                lithology=g.get("lithology"),
                biozone=g.get("biozone"),
                locality_id=_compat._locality_id(g, m.paper_id) if g.get("locality") else None,
                evidence_text=g.get("evidence_text"),
                confidence=float(g.get("confidence", 0.0) or 0.0),
            )
            seen[key] = rec.model_dump()
    return list(seen.values())
