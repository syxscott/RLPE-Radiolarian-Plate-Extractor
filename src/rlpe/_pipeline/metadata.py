from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class MetadataMixin:
    if TYPE_CHECKING:
        config: Any

    def _attach_paleodb_metadata(self, matches: list) -> None:
        """Look up each unique species in PBDB and attach taxonomy + occurrences.

        On any failure (network, missing name, PBDB rate-limit) the match is
        left with an empty ``paleodb`` dict and the pipeline continues. Results
        are cached on disk so a second run is instant.
        """
        from ..paleodb import PaleoDB

        # Phase 54 audit: H1 — the previous ``... or 25`` guard treated
        # a legitimate ``0 = disable occurrences`` as falsy and silently
        # upgraded it to 25. That wasted PBDB quota and shipped
        # occurrence rows the operator opted out of. The default now
        # comes only from ``dict.get(..., 25)``; an explicit 0 is
        # preserved.
        max_occ = int(self.config.extra.get("paleodb_max_occurrences", 25))
        endpoint = self.config.extra.get("paleodb_endpoint")
        cache_dir = self.config.extra.get("paleodb_cache_dir")
        offline = bool(self.config.extra.get("paleodb_offline", False))
        # ``paleodb_min_interval`` is opt-in for operators who want to push
        # the rate above 30 req/min (NOT recommended — risks IP ban).
        # When the key is absent we pass nothing, so :class:`PaleoDB`
        # falls back to its own safe 2.0 s default (= 30 req/min, matching
        # PBDB's published public-API ToS). Previously a hard-coded
        # ``min_interval=0.2`` here allowed 300 req/min, which repeatedly
        # tripped PBDB's anti-abuse threshold (B-4 fix, 2026-08-19).
        min_interval_cfg = self.config.extra.get("paleodb_min_interval", None)
        paleo_kwargs: dict[str, Any] = {
            "endpoint": endpoint,
            "cache_dir": cache_dir,
            "offline": offline,
        }
        if min_interval_cfg is not None:
            paleo_kwargs["min_interval"] = float(min_interval_cfg)
        # 2026-11-24: cached PBDB answers expire (rlpe.paleodb.DEFAULT_
        # CACHE_TTL_DAYS); operators can set ``paleodb_cache_ttl_days`` in
        # the config extra (<= 0 = never expire, the old behaviour).
        ttl_cfg = self.config.extra.get("paleodb_cache_ttl_days", None)
        if ttl_cfg is not None:
            paleo_kwargs["cache_ttl_days"] = float(ttl_cfg)

        # Audit 2026-09-05 (tier3-D3): accept both MatchResult objects
        # (the legacy classical per-figure tail) and plain row dicts
        # (the paper-level call site in ``_process_one_pdf``, where
        # rows have already been finalized to dicts by
        # ``_finalize_rows``).
        def _row_species(m: Any) -> str:
            if isinstance(m, dict):
                return str(m.get("species") or "")
            return str(getattr(m, "species", "") or "")

        def _row_set_paleodb(m: Any, payload: dict[str, Any]) -> None:
            if isinstance(m, dict):
                md = m.setdefault("metadata", {})
            else:
                md = m.metadata
            md["paleodb"] = payload

        try:
            client = PaleoDB(**paleo_kwargs)
        except Exception as exc:
            _compat.logger.warning("PaleoDB init failed: %s", exc)
            for m in matches:
                _row_set_paleodb(m, {"error": str(exc)})
            return

        # Deduplicate species names so we only do one lookup per unique taxon
        unique_species: dict[str, None] = {}
        for m in matches:
            sp = _row_species(m)
            if sp and sp.strip():
                unique_species.setdefault(sp.strip(), None)

        for name in unique_species:
            # 2026-11-24: which PBDB answered — live / cache / expired
            # cache, and when it was fetched. An "authority confirmed"
            # verdict must be able to name the data version it used.
            retrieval: dict[str, Any] = {}
            try:
                tax = client.lookup_species(name)
                retrieval = dict(getattr(client, "last_meta", {}) or {})
                # Phase 31: genus-level fallback. When the species-level
                # lookup fails (common for extant Cenozoic species that
                # PBDB doesn't index at the species rank), try the
                # genus itself. PBDB returns the full classification
                # hierarchy so we can populate family/order/class_
                # even when no species-level record exists.
                #
                # Bug-fix M-1: occurrences are species-specific (PBDB
                # indexes them by full binomial). Looking up
                # occurrences on genus fallback would yield wrong
                # biozone / lat / lon for the species we actually
                # have. We track ``tax_from_genus`` separately and
                # skip the occurrence lookup when the taxonomy came
                # from the genus fallback path.
                tax_from_genus = False
                if tax is None and " " in name:
                    genus_name = name.split()[0].strip()
                    if genus_name:
                        try:
                            genus_tax = client.lookup_genus(genus_name)
                            if genus_tax is not None:
                                tax = genus_tax
                                tax_from_genus = True
                                _compat.logger.info(
                                    "PBDB species miss for %s; "
                                    "genus fallback filled family=%s "
                                    "order=%s class=%s",
                                    name,
                                    tax.family,
                                    tax.order,
                                    tax.class_,
                                )
                        except Exception as exc:
                            _compat.logger.debug(
                                "PBDB genus fallback failed for %s: %s",
                                genus_name,
                                exc,
                            )
                # Skip occurrence lookup on genus fallback path.
                occs = (
                    client.lookup_occurrences(name, max_n=max_occ)
                    if tax and not tax_from_genus
                    else []
                )
            except Exception as exc:
                _compat.logger.warning("PBDB lookup failed for %s: %s", name, exc)
                tax = None
                occs = []
            payload = {
                "taxonomy": tax.to_dict() if tax else None,
                "occurrences": [o.to_dict() for o in occs],
                "occurrence_count": len(occs),
                "looked_up": True,
                "retrieved": retrieval,
            }
            for m in matches:
                if _row_species(m).strip() == name:
                    _row_set_paleodb(m, payload)

    def _attach_gbdb_metadata(self, matches: list) -> None:
        """Attach offline GBDB reference data to each row's metadata.

        GBDB (Geobiodiversity Database, NIGPAS) is section-based and built
        from Chinese literature since the 1920s — the exact slice PBDB
        misses. Every payload carries the CC BY 4.0 attribution string so
        exported data can credit the source. Like the PBDB attachment this
        runs on finalized row dicts (the paper-level call site) and is
        attach-only: ``metadata["gbdb"]`` is added, no species/geology
        field is ever rewritten.
        """
        from ..gbdb import ATTRIBUTION, GBDB, GBDBError

        db_path = self.config.extra.get("gbdb_db_path")
        max_occ = int(self.config.extra.get("gbdb_max_occurrences", 25))

        def _row_species(m: Any) -> str:
            if isinstance(m, dict):
                return str(m.get("species") or "")
            return str(getattr(m, "species", "") or "")

        def _row_set_gbdb(m: Any, payload: dict[str, Any]) -> None:
            if isinstance(m, dict):
                md = m.setdefault("metadata", {})
            else:
                md = m.metadata
            md["gbdb"] = payload

        try:
            client = GBDB(db_path)
        except GBDBError as exc:
            _compat.logger.warning("GBDB init failed: %s", exc)
            return

        unique_species: dict[str, None] = {}
        unique_formations: dict[str, None] = {}
        for m in matches:
            sp = _row_species(m)
            if sp and sp.strip():
                unique_species.setdefault(sp.strip(), None)
            # Round-8 (P1-3 producer): the stratigraphic verify channel
            # needs the row's formation; collect unique names once.
            if isinstance(m, dict):
                _md0 = m.get("metadata") or {}
            else:
                _md0 = getattr(m, "metadata", {}) or {}
            _summary0 = _md0.get("geology_summary") or {}
            _form0 = str(_summary0.get("formation") or "").strip()
            if _form0:
                unique_formations.setdefault(_form0, None)

        formation_by_name: dict[str, Any] = {}
        with client:
            for fname in unique_formations:
                try:
                    finfo = client.lookup_formation(fname)
                except Exception as exc:
                    _compat.logger.warning("GBDB formation lookup failed for %s: %s", fname, exc)
                    finfo = None
                if finfo is not None:
                    formation_by_name[fname] = finfo.to_dict()
            for name in unique_species:
                try:
                    tax = client.lookup_species(name)
                    occs = client.lookup_occurrences(name, max_n=max_occ) if tax is not None else []
                except Exception as exc:
                    _compat.logger.warning("GBDB lookup failed for %s: %s", name, exc)
                    tax = None
                    occs = []
                payload = {
                    "taxonomy": tax.to_dict() if tax else None,
                    "occurrences": [o.to_dict() for o in occs],
                    "occurrence_count": len(occs),
                    "looked_up": True,
                    "attribution": ATTRIBUTION,
                }
                for m in matches:
                    if _row_species(m).strip() == name:
                        _row_set_gbdb(m, payload)
            # Round-8 (P1-3 producer): stamp the formation reference
            # (with its early_intervals for the stratigraphic verify
            # channel) onto every row that names it.
            for m in matches:
                if isinstance(m, dict):
                    md = m.setdefault("metadata", {})
                else:
                    md = m.metadata
                summary = md.get("geology_summary") or {}
                fname = str(summary.get("formation") or "").strip()
                if not fname or fname not in formation_by_name:
                    continue
                gbdb_md = md.setdefault("gbdb", {})
                gbdb_md.setdefault("formation", formation_by_name[fname])

    @staticmethod
    def _collect_fallback_error_info(
        matches: list, paper_id: str, figure_id: str
    ) -> dict[str, Any]:
        # Prefer llm_error; fall back to llm_reasoning (always set by
        # _make_error_result to "LLM API error: <Type>: <message>"); only
        # as last resort show the placeholder. This is what the Web
        # FallbackHandler popup surfaces to the user.
        first_err = next(
            (
                m.metadata.get("llm_error", "") or m.metadata.get("llm_reasoning", "")
                for m in matches
                if m.metadata.get("llm_error") or m.metadata.get("llm_reasoning")
            ),
            "",
        )
        first_type = next(
            (
                m.metadata.get("llm_error_type", "")
                or m.metadata.get("llm_fallback_type", "")
                or m.metadata.get("gemma_error_type", "")
                or m.metadata.get("gemma_fallback_type", "")
                for m in matches
                if (
                    m.metadata.get("llm_error_type")
                    or m.metadata.get("llm_fallback_type")
                    or m.metadata.get("gemma_error_type")
                    or m.metadata.get("gemma_fallback_type")
                )
            ),
            "",
        )
        first_fb = next(
            (
                m.metadata.get("llm_fallback", False) or m.metadata.get("gemma_fallback", False)
                for m in matches
                if m.metadata.get("llm_fallback") or m.metadata.get("gemma_fallback")
            ),
            False,
        )
        return {
            "error": first_err or "LLM returned fallback_used=True (see stderr for traceback)",
            "error_type": first_type or ("LLMAPIError" if first_fb else "Unknown"),
            "context": f"paper={paper_id} figure={figure_id} affected_panels="
            f"{sum(1 for m in matches if m.metadata.get('llm_error') or m.metadata.get('llm_fallback'))}",
            # Round 18 audit: LLM frequently refuses to extract species
            # from non-specimen figures (bar charts, tables, maps,
            # publication-count graphs) and returns reasoning like
            # "该panel为图表…无标签与物种可判定". The previous code
            # surfaced this as an LLMAPIError to the popup, which
            # (a) wasted the operator's time on a no-decision and
            # (b) burned API cost on a question with only one answer
            # (skip the figure). Mark these cases so the popup
            # handler can short-circuit to "silently skip" instead of
            # asking the user to choose a fallback.
            "is_non_specimen_figure": _compat.RadiolarianPipeline._looks_like_non_specimen_error(
                first_err, first_type
            ),
        }

    @staticmethod
    def _looks_like_non_specimen_error(err: str, err_type: str) -> bool:
        """Return True if the LLM error text / type signals that
        the figure isn't a radiolarian specimen image.

        LLM's stage-2 / LLM-first paths return deliberate refusals
        for non-specimen content ("this is a bar chart, no species
        to extract"). Surfacing those as LLMAPIError to the
        popup makes the operator click through a no-op. Detect them
        and silently skip the figure instead.
        """
        if not err and not err_type:
            return False
        # Patterns that indicate LLM correctly refused to extract
        # species because the figure isn't a radiolarian specimen
        # image. Mix of Chinese ("该panel", "非标本") and English
        # ("bar chart", "no specimen panels") markers; lowercased
        # for case-insensitive matching.
        non_specimen_markers = (
            "该panel",
            "并非",
            "不涉及",
            "无标签",
            "无物种",
            "不可判定",
            "不是放射虫",
            "不是标本",
            "非标本",
            "非放射虫",
            "不是图版",
            "不是放射虫图版",
            "非图版",
            "非显微",
            "bar chart",
            "bar graph",
            "柱状图",
            "统计图",
            "折线图",
            "数量统计",
            "publication count",
            "publication number",
            "no specimen",
            "no panel",
            "not a radiolarian",
            "not a specimen",
            "no radiolarian",
            "is not a radiolarian",
            "is not a specimen",
            "no specimen panels",
            "no panels found",
            "chart of",
            "graph of",
            "table of",
            "is a chart",
            "is a table",
            "is a graph",
            "is a diagram",
            "is a map",
            "is a photo",
            "is a photomicrograph",
            "is text",
            "is a title page",
            "is a reference",
        )
        haystack = ((err or "") + " " + (err_type or "")).lower()
        return any(m.lower() in haystack for m in non_specimen_markers)
