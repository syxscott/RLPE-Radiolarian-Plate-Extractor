"""Linking helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat


def ages_consistent(age_a: str | None, age_b: str | None, tol_ma: float = 1.0) -> bool:
    """True when two free-form age strings can describe the same interval.

    Classifies both strings via the ICS lexicon and checks Ma-range overlap.
    Unclassifiable strings (confidence 0) are treated as consistent — the
    gate only rejects when BOTH sides resolve AND their [base, top] ranges
    are disjoint by more than ``tol_ma``. This is what lets "upper Albian"
    and "late Albian" coexist while "Upper Triassic" on an "Upper Santonian"
    caption is rejected.
    """
    if not age_a or not age_b:
        return True
    try:
        from ..stratigraphy import classify_age_string as _cas
    except Exception:  # pragma: no cover - lexicon unavailable
        return True
    try:
        ca, cb = _cas(str(age_a)), _cas(str(age_b))
    except Exception:
        return True
    if ca.confidence <= 0 or cb.confidence <= 0:
        return True
    a_lo, a_hi = sorted((ca.ma_base, ca.ma_top))
    b_lo, b_hi = sorted((cb.ma_base, cb.ma_top))
    if a_lo is None or a_hi is None or b_lo is None or b_hi is None:
        return True
    # Ma intervals are [younger, older]; disjoint when one ends before the
    # other starts (allowing a small tolerance for boundary rounding).
    return (a_hi + tol_ma >= b_lo) and (b_hi + tol_ma >= a_lo)


def filter_links_consistent_with_anchor(
    links: list[dict[str, _compat.Any]] | None,
    anchor_age: str | None,
    dropped_out: list[dict[str, _compat.Any]] | None = None,
) -> list[dict[str, _compat.Any]]:
    """Drop geology links whose age contradicts the anchor age.

    Used to keep species-comparison material (``"similar to specimens from
    the Perapedhi Formation (Upper Triassic, Cyprus)"``) out of rows whose
    own plate caption states a different period. Links without an age are
    kept — only age-bearing links can contradict.

    2026-10-24 (scientific review): every conflict resolution in this
    layer used to be SILENT — a scientist reading the CSV could not see
    that a contradiction was suppressed. Pass ``dropped_out`` (a list) to
    collect the rejected links; the caller stamps them onto row metadata
    (``age_conflicts_dropped``) so the suppression is operator-visible.
    """
    out: list[dict[str, _compat.Any]] = []
    for gl in links or []:
        if isinstance(gl, dict) and not _compat.ages_consistent(gl.get("age"), anchor_age):
            if dropped_out is not None:
                dropped_out.append(gl)
            continue
        out.append(gl)
    return out


def link_species_to_geology(
    species_names: list[str],
    sections: list[dict[str, str]],
    llm_runtime: _compat.Any | None = None,
) -> dict[str, list[dict[str, _compat.Any]]]:
    """Link species to geology records.
    If llm_runtime is provided, use LLM for relation refinement; else use proximity heuristics.

    Round 20 sampling: Danelian 2006 panel 6 leaked
    country=Japan / formation="Fonzaso Formation" through this
    function. The "Systematic Palaeontology" section discusses
    individual species and frequently cites other papers' type
    localities / formations in synonymy lists — those citations
    are NOT Danelian's own geology. To prevent the leak, this
    function filters ``sections`` to only those typed as
    ``geological_setting`` (or any non-excluded type if no
    ``geological_setting`` section exists). The same filtering
    was applied to ``link_panels_to_geology`` in Round 20.
    """
    # Filter sections to trust-worthy geology sources. Same logic
    # as ``link_panels_to_geology``: ``geological_setting`` first,
    # then everything except ``references`` and
    # ``systematic_paleontology`` as a fallback for papers that
    # don't use typed sections.
    geology_section_types = {"geological_setting"}
    geo_sections = [
        sec for sec in sections if (sec.get("section_type") or "").lower() in geology_section_types
    ]
    if not geo_sections:
        geo_sections = [
            sec
            for sec in sections
            if (sec.get("section_type") or "").lower()
            not in {"references", "systematic_paleontology"}
        ]
    geology = _compat.extract_geology_from_sections(geo_sections)
    links: dict[str, list[dict[str, _compat.Any]]] = {s: [] for s in species_names}
    if not species_names:
        return links

    if llm_runtime is None:
        # Heuristic linking: a species is linked to a geology record
        # ONLY when the species name actually appears in the same
        # section as the record. The previous implementation also
        # appended a fallback record to every unmatched species,
        # which produced the same 5-record dump for every panel of
        # a paper that uses generic any-age captions. The new
        # behaviour is honest: if the operator has no LLM and no
        # OCR, a panel with no detectable species ends up with NO
        # geology links rather than fabricated ones.
        for s in species_names:
            s_lower = s.lower()
            for sec in sections:
                text = (sec.get("text") or "").lower()
                if s_lower in text:
                    for rec in geology:
                        if rec.section_title == sec.get("title"):
                            links[s].append(rec.to_dict())
        return links

    # 使用 LLM 关系链接。
    from ..gemma_postprocess import gemma_extract_text_json

    system_prompt = (
        "You are a scientific IE assistant. Given species name and section text, "
        "extract linked geology fields as strict JSON with keys: label,species,confidence,reasoning."
    )
    for s in species_names:
        best_records: list[dict[str, _compat.Any]] = []
        for sec in geo_sections:
            text = sec.get("text", "")
            if not text:
                continue
            user_prompt = (
                f"Species: {s}\nSection title: {sec.get('title')}\n"
                f"Section type: {sec.get('section_type')}\n"
                f"Text: {text[:1500]}\n"
                'Return JSON: {"label":"geo_link","species":"...","confidence":0-1,"reasoning":"age=...,formation=...,locality=..."}'
            )
            out = gemma_extract_text_json(llm_runtime, system_prompt, user_prompt)
            conf = float(out.get("confidence", 0.0))
            if conf < 0.4:
                continue
            reasoning = str(out.get("reasoning", ""))
            # Round 25: the LLM path doesn't run the isotope
            # regex on the LLM response (the regex runs on the
            # raw section text in the regex path). Default to
            # None so the f-string is well-formed.
            iso_match = _compat._ISOTOPE_PATTERN.search(reasoning)
            isotope_value = iso_match.group(0).strip() if iso_match else None
            rec = _compat.GeologyRecord(
                age=_compat._extract_first(_compat.AGE_PATTERN, reasoning),
                formation=_compat._extract_first(_compat.FORMATION_PATTERN, reasoning),
                locality=_compat._extract_first(_compat.LOCALITY_PATTERN, reasoning),
                section_type=sec.get("section_type"),
                section_title=sec.get("title"),
                # Round 25: append the captured isotope value to
                # the evidence text so the operator can see
                # "δ13C = -3.2 ‰" without re-parsing the paper.
                # Truncated to 300 chars to keep the cell small.
                evidence_text=(
                    (text + (f"  [isotope: {isotope_value}]" if isotope_value else ""))[:300]
                ),
                confidence=conf,
            )
            best_records.append(rec.to_dict())
        links[s] = best_records[:5]
    return links


def link_panels_to_geology(
    captions: dict[str, str],
    fallback_sections: list[dict[str, str]] | None = None,
) -> dict[str, list[dict[str, _compat.Any]]]:
    """Link each panel to the geology facts MENTIONED IN ITS OWN CAPTION.

    This is the panel-scoped counterpart of
    :func:`link_species_to_geology`. Where the species-level version
    asks "which species lives in which section", this function asks
    "which age/formation/locality does THIS panel's caption mention".

    Parameters
    ----------
    captions : dict[str, str]
        Mapping ``panel_id -> caption_text``. The panel_id is free-form
        (e.g. ``"auto_fig_p004_r01:panel_01"``) and is preserved in the
        returned dict so the caller can wire it back into PanelRecord.
    fallback_sections : list[dict[str, str]] | None
        Optional list of fulltext sections, used as a SOURCE of geology
        records (NOT as the search text). The previous implementation
        searched fulltext for the panel's caption; this version keeps
        the search local to the caption and only pulls the candidate
        records (with their proper evidence_text) from the fulltext.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        ``{panel_id: [geology_record_dict, ...]}``. Panels whose
        caption does not mention any age/formation/locality get an
        empty list -- this is intentional and is the fix for the
        "every panel inherits the whole paper's geology" bug.
    """
    # Build the candidate record pool from the fulltext once. The
    # fulltext is used to populate `evidence_text` and the section
    # metadata, but the AGE/FORMATION/LOCALITY facts must appear in
    # the panel's own caption -- not in some other paragraph of
    # the body text.
    #
    # Round 20 sampling: Danelian 2006 panel 6 was getting
    # country=Japan / formation="Fonzaso Formation" from the
    # "Systematic Palaeontology" section. That section discusses
    # individual species and frequently cites OTHER papers' type
    # localities / formations in synonymy lists ("previously
    # reported from Japan", "Beccaro 2002 on Fonzaso Formation").
    # Those citations are NOT the paper's own geology. To prevent
    # the leak, only pull candidates from sections that actually
    # describe the paper's own stratigraphy / locality / age.
    candidates: list[_compat.GeologyRecord] = []
    if fallback_sections:
        # Section types we trust as geology sources for the
        # candidate pool. ``systematic_paleontology`` /
        # ``materials_methods`` / ``other`` are excluded because
        # they discuss individual species (with citation leakage)
        # or methods, not the paper's own geology.
        geology_section_types = {"geological_setting"}
        geo_sections = [
            sec
            for sec in fallback_sections
            if (sec.get("section_type") or "").lower() in geology_section_types
        ]
        # If no explicit geological_setting section exists, fall
        # back to the union of all sections EXCEPT references and
        # systematic_paleontology — preserving the Round 19
        # behaviour for papers that don't use the typed sections.
        if not geo_sections:
            geo_sections = [
                sec
                for sec in fallback_sections
                if (sec.get("section_type") or "").lower()
                not in {"references", "systematic_paleontology"}
            ]
        candidates = _compat.extract_geology_from_sections(geo_sections)
    out: dict[str, list[dict[str, _compat.Any]]] = {}
    # Memoise extraction results per unique caption text. In the
    # typical case (all panels in one figure), every panel_id maps
    # to the same caption string, so we only need to run the regex
    # pipeline once rather than N times (once per panel). The
    # cache key is the raw caption string; panel_id is not used
    # inside ``extract_geology_from_sections`` so two calls with
    # the same caption always produce the same records.
    _cap_cache: dict[str, list[_compat.GeologyRecord]] = {}
    for panel_id, caption in captions.items():
        if not caption:
            out[panel_id] = []
            continue
        records: list[_compat.GeologyRecord] = []
        # 1) Always try to extract FROM the caption first -- the
        # panel's own text is the authoritative source.
        # Use a per-caption cache so the regex pipeline runs once
        # per unique caption string rather than once per panel
        # (panels in the same figure share the same caption text;
        # the panel_id is cosmetic and does not affect extraction).
        if caption not in _cap_cache:
            _cap_cache[caption] = _compat.extract_geology_from_sections(
                [{"title": f"panel:{panel_id}", "text": caption, "section_type": "panel_caption"}]
            )
        # Deep-copy so per-panel metadata tweaks (confidence,
        # evidence_text) don't pollute the cached originals.
        for r in _cap_cache[caption]:
            r2 = _compat.replace(r)
            # audit 2026-07-31: drop records that carry NO geology
            # fields at all. Previously a regex hit on a peripheral
            # field (e.g. chemostrat="cie" from the word "species")
            # produced an otherwise-empty record that was kept and
            # shipped to every panel of the figure.
            if not r2.has_geology_content():
                continue
            # audit 2026-07-31: do NOT unconditionally raise the
            # confidence to 0.6. That made empty/weak records look
            # trustworthy (real runs shipped "all fields None,
            # confidence 0.6" links) and destroyed the
            # country-centroid 0.3 low-confidence signal. The
            # extractor's own confidence (0.3 / 0.55 / 0.7) is the
            # honest value; per-panel caption context is not
            # evidence of geology.
            r2.evidence_text = caption[:300]
            records.append(r2)
        # 2) If the caption is short ("Auto-generated figure for
        # page 1") or matches nothing, fall back to the
        # fulltext-derived candidates BUT only for facts the
        # caption actually mentions. This is the safety net
        # for papers where the caption is non-informative but
        # the body text mentions the same age the plate is
        # illustrating.
        if not records and candidates:
            cap_l = caption.lower()
            for c in candidates:
                # A candidate is "echoed in the caption" only when
                # at least one of its key fields is a substring.
                keys = (c.age, c.formation, c.locality, c.chronostratigraphy)
                if any(k and k.lower() in cap_l for k in keys):
                    records.append(c)
        # 3) If the caption is a known placeholder string (very
        # short, contains "auto-generated" / "placeholder" /
        # "page N") AND we have fulltext sections, attach the
        # most relevant fulltext geology record by section
        # title. We pick the FIRST section (typically the
        # "Geological setting" or "Introduction" section that
        # discusses the paper's stratigraphy and locality) --
        # this gives the operator a sensible per-paper default
        # without dumping every age in the paper onto every
        # panel.
        if not records and candidates and _compat._is_placeholder_caption(caption):
            # Pick candidates whose section_title is the FIRST
            # one in the fulltext. This anchors all panels in
            # the paper to the same introductory stratigraphy
            # context, which is the most common real-world case.
            first_title = fallback_sections[0].get("title") if fallback_sections else None
            for c in candidates:
                if first_title and c.section_title == first_title:
                    records.append(c)
            # If no candidates matched the first section (e.g.
            # the fulltext had no usable age mentions), fall
            # back to the first candidate. This is the only
            # path that uses a "global default" -- the previous
            # implementation applied this to every panel, the
            # new code applies it only to placeholders.
            if not records and candidates:
                records.append(candidates[0])
        out[panel_id] = [r.to_dict() for r in records]
    return out


def build_knowledge_graph(links: dict[str, list[dict[str, _compat.Any]]]) -> dict[str, _compat.Any]:
    nodes: list[dict[str, _compat.Any]] = []
    edges: list[dict[str, _compat.Any]] = []
    seen_nodes: set[tuple[str, str]] = set()
    for species, records in links.items():
        species_node = ("species", species)
        if species_node not in seen_nodes:
            seen_nodes.add(species_node)
            nodes.append({"id": f"species:{species}", "type": "species", "name": species})

        for idx, rec in enumerate(records):
            for field in ("age", "formation", "locality"):
                value = rec.get(field)
                if not value:
                    continue
                node_key = (field, value)
                if node_key not in seen_nodes:
                    seen_nodes.add(node_key)
                    nodes.append({"id": f"{field}:{value}", "type": field, "name": value})
                edges.append(
                    {
                        "source": f"species:{species}",
                        "target": f"{field}:{value}",
                        "relation": f"has_{field}",
                        "confidence": rec.get("confidence", 0.0),
                    }
                )
    return {"nodes": nodes, "edges": edges}


def dedup_geology_records(records: list[_compat.GeologyRecord]) -> list[_compat.GeologyRecord]:
    out: dict[tuple[_compat.Any, ...], _compat.GeologyRecord] = {}
    for rec in records:
        key = (rec.age, rec.chronostratigraphy, rec.formation, rec.locality, rec.section_title)
        old = out.get(key)
        if old is None or rec.confidence > old.confidence:
            out[key] = rec
    return list(out.values())


def _extract_first(pattern: _compat.re.Pattern, text: str) -> str | None:
    m = pattern.search(text or "")
    if not m:
        return None
    if m.lastindex:
        return str(m.group(1)).strip()
    return str(m.group(0)).strip()
