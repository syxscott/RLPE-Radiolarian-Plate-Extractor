from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image

from . import _compat


class EngineEnrichmentMixin:
    # ------------------------------------------------------------- stage 6 (geo)

    if TYPE_CHECKING:
        _infer_text: Any
        _infer_vision: Any
        backend: Any

    def extract_geology(
        self,
        image: Image.Image,
        caption: str,
        figure_type: str,
        paper_id: str,
        figure_id: str,
    ) -> list[dict[str, Any]]:
        """Run multi-modal the vision LLM extraction on a figure image.

        Returns a list of dicts shaped like ``GeologyLinkRecord`` so the
        caller can append them straight into ``panel.metadata.geology_links``.
        Skipped silently when ``figure_type`` has no prompt registered or
        the image is too small to be meaningful.

        Parameters
        ----------
        image : PIL.Image.Image
            Figure image (RGB or convertible).
        caption : str
            Figure caption text. Always included in the prompt.
        figure_type : str
            One of ``plate``, ``range_chart``, ``map``, ``paleogeographic_map``,
            ``stratigraphic_column``, ``litholog_column``. ``extract_geology``
            uses ``SECTION_TYPE_BY_FIGURE`` to fill the ``section_type`` field.
        paper_id, figure_id : str
            Provenance IDs; stamped into ``evidence_text`` so downstream
            audit can trace each link back to its source.

        Notes
        -----
        Range-chart vision extraction is intentionally NOT routed through
        this method (see ``range_chart_extractor.extract_range_chart()``)
        because the range-chart schema carries richer per-species / per-
        section information than this generic schema.
        """
        prompt_key = f"{figure_type}_geo"
        if prompt_key not in _compat.PROMPT_REGISTRY:
            return []
        # Skip tiny images — the vision LLM on a 16×16 thumbnail is
        # pure noise and burns cost without producing real signal.
        # Audit Bug 10: narrow the except to AttributeError/TypeError so
        # unrelated exceptions in the size check are not silently
        # swallowed. A non-PIL image raises AttributeError (no .width);
        # a PIL subclass with a buggy .width descriptor raises TypeError.
        try:
            if image.width < 32 or image.height < 32:
                return []
        except (AttributeError, TypeError):
            return []

        system_prompt = _compat.PROMPT_REGISTRY[prompt_key]
        user_prompt = (
            f"Paper: {paper_id}\nFigure: {figure_id}\n\n"
            f"Caption:\n{caption or '(no caption)'}\n\n"
            "Return strict JSON only, no markdown fences."
        )

        res = self._infer_vision(system_prompt, user_prompt, image)
        if res.get("fallback_used"):
            return []
        raw_text = res.get("raw_text") or ""
        try:
            parsed = _compat._safe_json_loads(raw_text)
        except ValueError as exc:
            # Malformed JSON (truncated, no balanced braces) — log and
            # return [] rather than propagating. The caller treats this
            # the same as fallback_used.
            _compat.logger.warning(
                "extract_geology: failed to parse JSON for %s/%s: %s",
                paper_id,
                figure_id,
                exc,
            )
            return []
        if not isinstance(parsed, dict):
            _compat.logger.warning(
                "extract_geology: backend returned non-dict JSON for %s/%s",
                paper_id,
                figure_id,
            )
            return []
        geo_list = parsed.get("geo")
        if not isinstance(geo_list, list):
            return []

        section_type = _compat.SECTION_TYPE_BY_FIGURE.get(figure_type, "figure_caption")
        out: list[dict[str, Any]] = []

        # --- Phase X: parse global geo entries (backward-compatible) ---
        for item in geo_list:
            if not isinstance(item, dict):
                continue
            item = dict(item)
            # Audit 2026-08-19 Phase 2b M-12: strip LLM-hallucinated
            # extras so they never reach panel.metadata.geology_links.
            _compat._apply_geo_whitelist(item)
            # Phase 6D audit 2026-08-19 NIT-3: auto-swap ma_top / ma_base
            # when the LLM emits an inverted range. Run BEFORE the strict
            # null-on-violation check so the swap happens first and the
            # data is preserved.
            _compat._normalize_ma_pair(item)
            # Audit 2026-08-19 Phase 2b M-13: enforce ma_top < ma_base.
            _compat._validate_ma_range(item)
            item.setdefault("section_type", section_type)
            # Stamp provenance into evidence_text for audit. Only override
            # if not already set by the model.
            if not item.get("evidence_text"):
                item["evidence_text"] = (
                    f"geo_vision[{figure_type}]: paper={paper_id} "
                    f"figure={figure_id} conf={item.get('confidence')}"
                )
            out.append(item)

        # --- Phase X: parse per-locality entries for paleogeographic maps ---
        # Each locality carries its own species + coords + age, so it becomes
        # a fully-independent GeologyLinkRecord with link_source="geo_vision_point".
        if figure_type == "paleogeographic_map":
            localities = parsed.get("localities")
            if isinstance(localities, list):
                for loc in localities:
                    if not isinstance(loc, dict):
                        continue
                    loc = dict(loc)
                    # Audit 2026-08-19 Phase 2b M-12/M-13
                    _compat._apply_geo_whitelist(loc)
                    # Phase 6D audit 2026-08-19 NIT-3: auto-swap before
                    # the strict null-on-violation check.
                    _compat._normalize_ma_pair(loc)
                    _compat._validate_ma_range(loc)
                    species = loc.get("species")
                    if not species:
                        # Skip entries without a species name — no useful link.
                        continue
                    evidence = (
                        loc.get("evidence")
                        or f"paleogeographic_map_vision[{figure_id}] "
                        f"point '{loc.get('label')}' conf={loc.get('confidence')}"
                    )
                    out.append(
                        {
                            "species": species,
                            "section_type": "paleogeographic_map",
                            "link_source": "geo_vision_point",
                            "age": loc.get("age"),
                            "ma_top": loc.get("ma_top"),
                            "ma_base": loc.get("ma_base"),
                            "formation": loc.get("formation"),
                            "lithology": loc.get("lithology"),
                            "biozone": loc.get("biozone"),
                            "latitude": loc.get("latitude"),
                            "longitude": loc.get("longitude"),
                            "paleo_latitude": loc.get("paleo_latitude"),
                            "paleo_longitude": loc.get("paleo_longitude"),
                            "evidence_text": evidence,
                            "confidence": loc.get("confidence", 0.0),
                            "figure_id": figure_id,
                        }
                    )

        # --- Phase X: parse per-layer entries for strat / litholog columns ---
        # Each layer carries its own formation/lithology/age/ma, forming
        # independent GeologyLinkRecords so downstream can associate species
        # to specific layers via the ma_top/ma_base range.
        if figure_type in ("strat_column", "litholog_column"):
            layers = parsed.get("layers")
            if isinstance(layers, list):
                for layer in layers:
                    if not isinstance(layer, dict):
                        continue
                    layer = dict(layer)
                    # Audit 2026-08-19 Phase 2b M-12/M-13
                    _compat._apply_geo_whitelist(layer)
                    # Phase 6D audit 2026-08-19 NIT-3: auto-swap before
                    # the strict null-on-violation check.
                    _compat._normalize_ma_pair(layer)
                    _compat._validate_ma_range(layer)
                    evidence = (
                        layer.get("evidence")
                        or f"{figure_type}_vision[{figure_id}] "
                        f"layer {layer.get('layer_index')} conf={layer.get('confidence')}"
                    )
                    out.append(
                        {
                            "section_type": section_type,
                            "link_source": "geo_vision_layer",
                            "age": layer.get("age"),
                            "ma_top": layer.get("ma_top"),
                            "ma_base": layer.get("ma_base"),
                            "formation": layer.get("formation"),
                            "member": layer.get("member"),
                            "lithology": layer.get("lithology"),
                            "biozone": layer.get("biozone"),
                            "evidence_text": evidence,
                            "confidence": layer.get("confidence", 0.0),
                            # layer index is informational provenance, not a formal field
                            "_layer_index": layer.get("layer_index"),
                            "_y_top_normalized": layer.get("y_top_normalized"),
                            "_y_base_normalized": layer.get("y_base_normalized"),
                            "_thickness_m": layer.get("thickness_m"),
                            "figure_id": figure_id,
                        }
                    )

        return out

    # ------------------------------------------------------------- stage 7 (schematic)

    def extract_schematic(
        self,
        image: Image.Image,
        caption: str,
        figure_type: str,
        paper_id: str,
        figure_id: str,
    ) -> dict[str, Any] | None:
        """Run the vision LLM extraction on a CONCEPTUAL figure.

        Used for schematic / diagram / reconstruction / phylogenetic
        figures (Phase 64 Plan B Task B.3). The output JSON matches the
        prompt contract declared in ``PROMPT_REGISTRY["schematic_geo"]``:

          {
            "figure_type": "schematic" | "diagram" | "reconstruction" | "phylogenetic",
            "text_elements": [{"text": str, "type": str, "confidence": float}, ...],
            "relationships": [{"from": str, "to": str, "label": str}, ...],
            "extracted_facts": {
                "ages_mentioned": [str, ...],
                "geographic_names": [str, ...],
                "taxa_mentioned": [str, ...],
            },
            "confidence": float,
          }

        Returns ``None`` when the figure type isn't one of the four
        supported, when the image is too small, when the backend
        returns no parseable text, or when the JSON shape is wrong.
        The caller treats ``None`` identically to an empty result
        (i.e. it falls through to downstream stubs).

        The returned dict is also stamped with two provenance fields:
          - ``_paper_id`` / ``_figure_id`` so audit can trace each
            extraction back to its source
          - ``_source`` = "schematic_geo" so downstream code can
            filter schematic extractions from regular geology links
        These leading-underscore fields are not part of the prompt
        contract; downstream code can strip them when projecting the
        data into the JSONL export.
        """
        if figure_type not in {
            "schematic",
            "diagram",
            "reconstruction",
            "phylogenetic",
        }:
            return None
        if "schematic_extract" not in _compat.PROMPT_REGISTRY:
            return None
        # Skip tiny images — same threshold as extract_geology. We
        # narrow the except to AttributeError/TypeError so unrelated
        # exceptions in the size check are not silently swallowed.
        try:
            if image.width < 32 or image.height < 32:
                return None
        except (AttributeError, TypeError):
            return None

        system_prompt = _compat.PROMPT_REGISTRY["schematic_extract"]
        user_prompt = (
            f"Paper: {paper_id}\nFigure: {figure_id}\n"
            f"figure_type: {figure_type}\n\n"
            f"Caption:\n{caption or '(no caption)'}\n\n"
            "Return strict JSON only, no markdown fences."
        )

        res = self._infer_vision(system_prompt, user_prompt, image)
        if res.get("fallback_used"):
            return None
        raw_text = res.get("raw_text") or ""
        try:
            parsed = _compat._safe_json_loads(raw_text)
        except ValueError as exc:
            _compat.logger.warning(
                "extract_schematic: failed to parse JSON for %s/%s: %s",
                paper_id,
                figure_id,
                exc,
            )
            return None
        if not isinstance(parsed, dict):
            _compat.logger.warning(
                "extract_schematic: backend returned non-dict JSON for %s/%s",
                paper_id,
                figure_id,
            )
            return None

        # Normalize the figure_type field. The classifier's caption-
        # grounded value is the more reliable signal (the LLM might
        # mis-categorize "schematic" as "diagram" since the prompt
        # contract is identical), so we always overwrite with the
        # caller's ``figure_type`` argument. This keeps the four
        # categories from blurring into each other downstream and
        # means the test/audit can trust ``figure_schematic_data.
        # figure_type`` to match the figure_type the pipeline chose.
        parsed["figure_type"] = figure_type

        # Stamp provenance for audit. Leading-underscore fields are
        # filtered out by the JSONL export but kept here so the
        # pipeline can pass them through unchanged.
        parsed["_paper_id"] = paper_id
        parsed["_figure_id"] = figure_id
        parsed["_source"] = "schematic_extract"
        return parsed

    # ------------------------------------------------------------- phase 65 plan a.3
    def infer_species_age_formation(
        self,
        panel_caption: str,
        paper_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cross-figure inference (Strategy 3 of the Phase 65 linker).

        Given a plate's caption snippet and a paper-level summary of
        every non-plate figure (strat column / litholog / paleogeographic
        map / range chart), ask the LLM to infer which formation /
        age / locality the plate's species most likely came from.

        Parameters
        ----------
        panel_caption : str
            The caption text for the plate (or panel) we are trying to
            link. Usually the ``MatchResult.caption_snippet`` field.
        paper_context : dict, optional
            Free-form paper-level context. The linker passes
            ``{"figures": [...]}`` where each entry has at minimum
            ``figure_id``, ``figure_type``, ``caption``, ``formation``,
            ``age``, ``locality``. May also be ``{}`` or ``None``.

        Returns
        -------
        dict
            Shape:
              ``{
                  "species": str | None,
                  "age": str | None,
                  "formation": str | None,
                  "locality": str | None,
                  "figure_id": str | None,
                  "confidence": float (0.3-0.6),
              }``

            Empty / fallback dict (``{"confidence": 0.0, ...}``) on
            backend failure so the caller can distinguish "LLM said no"
            from "LLM didn't run".

        Notes
        -----
        * Text-only call (no image). The cross-figure reasoning is over
          the paper's figure caption summary, not the figures' pixels;
          sending images would dramatically increase cost without much
          accuracy gain at this stage (Phase C covers image-based
          cross-figure linking).
        * Falls back to ``{"confidence": 0.0}`` (not raises) when the
          backend is unavailable / returns malformed JSON, so the
          cross_figure_linker can drop back to the ``unlinked`` source.
        """
        if self.backend is None:
            return {
                "species": None,
                "age": None,
                "formation": None,
                "locality": None,
                "figure_id": None,
                "confidence": 0.0,
            }
        paper_context = paper_context or {}
        figures = paper_context.get("figures") or []
        # Truncate each caption so the prompt stays within budget.
        # ~5 figures × 200 chars + plate caption (~400 chars) ≈ 1.4KB,
        # well within LLM's text window.
        figure_lines: list[str] = []
        for fig in figures[:8]:  # cap at 8 to keep prompt small
            fid = str(fig.get("figure_id") or "?")
            ftype = str(fig.get("figure_type") or "?")
            cap = str(fig.get("caption") or "")
            if len(cap) > 200:
                cap = cap[:200] + "..."
            formation = fig.get("formation")
            age = fig.get("age")
            locality = fig.get("locality")
            bits = [f"[{fid} type={ftype}]"]
            if cap:
                bits.append(f"caption={cap!r}")
            if formation:
                bits.append(f"formation={formation}")
            if age:
                bits.append(f"age={age}")
            if locality:
                bits.append(f"locality={locality}")
            figure_lines.append(" ".join(bits))
        figures_blob = "\n".join(figure_lines) if figure_lines else "(none)"
        panel_blob = (panel_caption or "").strip()
        if len(panel_blob) > 400:
            panel_blob = panel_blob[:400] + "..."

        system_prompt = _compat.PROMPT_REGISTRY["cross_figure_inference"]
        user_prompt = (
            f"Plate caption:\n{panel_blob or '(no caption)'}\n\n"
            f"Paper figures:\n{figures_blob}\n\n"
            "Return strict JSON only, no markdown fences."
        )

        try:
            res = self._infer_text(system_prompt, user_prompt)
        except Exception:
            _compat.logger.exception("infer_species_age_formation: backend call failed")
            return {
                "species": None,
                "age": None,
                "formation": None,
                "locality": None,
                "figure_id": None,
                "confidence": 0.0,
            }
        if res.get("fallback_used") or not (res.get("raw_text") or "").strip():
            return {
                "species": None,
                "age": None,
                "formation": None,
                "locality": None,
                "figure_id": None,
                "confidence": 0.0,
            }
        try:
            parsed = _compat._safe_json_loads(res.get("raw_text") or "")
        except ValueError:
            _compat.logger.warning("infer_species_age_formation: failed to parse JSON")
            return {
                "species": None,
                "age": None,
                "formation": None,
                "locality": None,
                "figure_id": None,
                "confidence": 0.0,
            }
        if not isinstance(parsed, dict):
            return {
                "species": None,
                "age": None,
                "formation": None,
                "locality": None,
                "figure_id": None,
                "confidence": 0.0,
            }
        # Clamp confidence to the spec band [0.3, 0.6] for this strategy.
        conf = parsed.get("confidence", 0.4)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.4
        conf = _compat._safe_conf(conf, default=0.4, lo=0.3, hi=0.6)
        return {
            "species": parsed.get("species"),
            "age": parsed.get("age"),
            "formation": parsed.get("formation"),
            "locality": parsed.get("locality"),
            "figure_id": parsed.get("figure_id"),
            "confidence": conf,
        }

    # ------------------------------------------------------------------ audit 2026-08-02
    def infer_morphology(
        self,
        species_name: str,
        source_text: str,
        *,
        source: str = "body_text",
        paper_id: str | None = None,
        max_chars: int = 6000,
    ) -> dict[str, Any]:
        """Stage 6: per-species morphological-description extraction.

        For a single species and a caption or body-text excerpt, ask
        the LLM to emit a structured morphological-description
        record. This is the audit-2026-08-02 Stage-6 MVP: opt-in via
        ``llm_stage_6=True``, never modifies existing species/panel
        fields, and never raises (any failure → ``{}`` so the caller
        can distinguish "LLM said no" from "LLM didn't run").

        Parameters
        ----------
        species_name : str
            The binomial or open-nomenclature name of the species
            (``"Triassocampe sp."``, ``"Podocyrtis sinuosa"``). The
            prompt does not gate on this — it's echoed back into the
            user message so the model knows which species to scope the
            extraction to.
        source_text : str
            Either the plate caption (when ``source="caption"``) or a
            body-text excerpt from the Description / Diagnosis /
            Remarks section (when ``source="body_text"``). Truncated
            to ``max_chars`` characters.
        source : str
            Provenance label forwarded into the returned dict so
            callers can round-trip the source kind without reading
            ``evidence_text``. One of ``"caption"``, ``"body_text"``,
            ``"llm_vision"``. Default ``"body_text"``.
        paper_id : str, optional
            For logging only — does not affect the prompt.
        max_chars : int
            Upper bound on the size of ``source_text`` included in the
            prompt. Default 6000 (matches the locator's default).

        Returns
        -------
        dict
            The parsed morphology record with the schema declared in
            ``PROMPT_REGISTRY["morphology_extract"]``. Any failure
            (no backend, empty response, malformed JSON) yields
            ``{}`` and emits a warning. Empty dict lets the caller
            distinguish "LLM ran but extracted nothing" from "LLM did
            not run".

        Notes
        -----
        * Null vs false: the prompt explicitly forbids ``false`` for
          unmentioned features. The caller is responsible for
          round-tripping null / false correctly when it stores the
          record.
        * Per-paper dedup: callers must dedup on
          ``(paper_id, normalized_species)`` BEFORE calling this
          method (the locator + pipeline helper already do).
        """
        if self.backend is None:
            return {}
        if not species_name or not species_name.strip():
            return {}
        if not source_text or not source_text.strip():
            return {}
        # Trim source_text to keep the prompt within budget. We add an
        # ellipsis to signal truncation to the model (it should not
        # invent features that were cut off).
        trimmed = source_text.strip()
        if len(trimmed) > max_chars:
            trimmed = trimmed[:max_chars] + "..."
        system_prompt = _compat.PROMPT_REGISTRY["morphology_extract"]
        user_prompt = (
            f"Species: {species_name.strip()}\n"
            f"Source ({source}):\n{trimmed}\n\n"
            "Return strict JSON only, no markdown fences."
        )
        try:
            res = self._infer_text(system_prompt, user_prompt)
        except Exception:
            _compat.logger.exception(
                "infer_morphology: backend call failed (paper=%s, species=%s)",
                paper_id,
                species_name,
            )
            return {}
        if res.get("fallback_used") or not (res.get("raw_text") or "").strip():
            return {}
        try:
            parsed = _compat._safe_json_loads(res.get("raw_text") or "")
        except ValueError:
            _compat.logger.warning(
                "infer_morphology: failed to parse JSON (paper=%s, species=%s)",
                paper_id,
                species_name,
            )
            return {}
        if not isinstance(parsed, dict):
            return {}
        # Clamp confidence to [0.0, 1.0]. The prompt asks for 0-1 but a
        # misbehaving model can emit 1.5 or -0.2 — round-trip safely.
        try:
            conf = float(parsed.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = _compat._safe_conf(conf)
        parsed["confidence"] = conf
        # Stamp the source kind onto the returned dict so the caller
        # doesn't have to remember which flavor of context produced
        # the record. Provenance is then carried into MorphologyRecord.
        parsed["_source"] = source
        return parsed

    # ------------------------------------------------------------- phase 66 plan c.1
    def cross_figure_visual_inference(
        self,
        plate_image: Image.Image,
        strat_image: Image.Image | None = None,
        plate_caption: str = "",
        strat_caption: str = "",
        *,
        litholog_image: Image.Image | None = None,
        paleogeographic_image: Image.Image | None = None,
        litholog_caption: str = "",
        paleogeographic_caption: str = "",
    ) -> dict[str, Any]:
        """VISION-based cross-figure inference (Phase 66 Plan C.1).

        Given an SEM plate image AND a strat column / paleogeographic
        map / litholog column image (with their captions), ask
        the LLM to identify which plate panels correspond to which
        strat layers / formations / ages. This is the precision-
        refinement counterpart to ``infer_species_age_formation``
        (text-only, confidence 0.3-0.6): vision grounding is
        intrinsically more reliable, so the caller trusts the returned
        confidence (0.0-1.0) without clamping.

        Parameters
        ----------
        plate_image : PIL.Image.Image
            The SEM plate figure image (RGB or convertible).
        strat_image : PIL.Image.Image | None, default ``None``
            The strat column / paleogeographic map / litholog column
            figure image from the same paper (the legacy single-
            secondary-image entry point). When supplied, takes
            priority over the keyword-only ``litholog_image`` and
            ``paleogeographic_image`` parameters so existing callers
            keep working unchanged.
        plate_caption : str
            Caption text for the plate.
        strat_caption : str
            Caption text for the strat column / map (legacy).
        litholog_image : PIL.Image.Image | None, default ``None``
            Optional litholog column image. Used as the secondary
            image only when ``strat_image`` is ``None``.
        paleogeographic_image : PIL.Image.Image | None, default ``None``
            Optional paleogeographic map image. Used as the secondary
            image only when BOTH ``strat_image`` and ``litholog_image``
            are ``None`` (lowest priority of the three).
        litholog_caption : str, default ``""
            Caption for the litholog column. Folded into the user
            prompt when ``litholog_image`` is the selected secondary.
        paleogeographic_caption : str, default ``""
            Caption for the paleogeographic map. Folded into the user
            prompt when ``paleogeographic_image`` is the selected
            secondary.

        Returns
        -------
        dict
            Shape::

              {
                "plate_panels": [
                  {
                    "cell_label": str,
                    "species": str,
                    "links_to_strat_layer": int | None,
                    "links_to_age": str | None,
                    "links_to_formation": str | None,
                    "confidence": float (0.0-1.0, unclamped),
                  },
                  ...
                ]
              }

            Returns ``{"plate_panels": []}`` (NOT raises) on any
            failure path: no backend, fallback_used, malformed JSON,
            tiny images, or any exception during inference. This lets
            the caller treat "LLM said nothing" identically to "LLM
            didn't run".

        Notes
        -----
        * The BOTH images (``plate_image`` AND the selected
          secondary) are forwarded to the backend when the backend
          supports it. The Anthropic-backed ``AnthropicCompatBackend``
          accepts multiple image blocks in a single Messages API call
          — it receives both images as separate content blocks so
          the model can ground plate panels against strat-column
          layers directly. Local backends (llama.cpp) are single-
          image and only see the plate image; ``infer_panel``
          injects a prompt note that the secondary image was
          dropped. (Audit M-14 / Phase 4D.)
        * Selection priority for the secondary image (Phase 4D):
          ``strat_image`` > ``litholog_image`` >
          ``paleogeographic_image``. The first non-``None`` value
          (with width/height ``>= 32``) wins. Callers that only
          have one figure type can pass it positionally; callers
          that have all three can use the keyword arguments so
          future multi-image backends can use them all.
        * Panel entries missing ``cell_label`` OR ``species`` are
          dropped before returning; the linker requires both keys to
          attach a visual link to a specific panel.
        * Confidence is clamped to ``[0.0, 1.0]`` for safety but
          otherwise NOT clamped to any narrower band — the visual
          signal can support > 0.6 confidence legitimately.
        """
        empty: dict[str, list[Any]] = {"plate_panels": []}
        if self.backend is None:
            return empty
        # Tiny images produce only noise; bail early without burning
        # a vision call. Same threshold as extract_geology / extract_schematic.
        try:
            if plate_image.width < 32 or plate_image.height < 32:
                return empty
        except (AttributeError, TypeError):
            return empty

        # Phase 4D: pick the first usable secondary image. ``_infer_vision``
        # today only forwards ONE extra_image, so we materialise the
        # priority chain (strat > litholog > paleo) into the existing
        # ``extra_image`` slot. When a future multi-extra-image backend
        # lands, callers can still pass all three and the engine will
        # at least surface them as prompt text via the captions below.
        candidates: list[tuple[str, Image.Image | None, str]] = [
            ("strat", strat_image, strat_caption),
            ("litholog", litholog_image, litholog_caption),
            ("paleogeographic", paleogeographic_image, paleogeographic_caption),
        ]
        chosen_label = ""
        chosen_image: Image.Image | None = None
        chosen_caption = ""
        for label, img, cap in candidates:
            if img is None:
                continue
            try:
                if img.width < 32 or img.height < 32:  # type: ignore[attr-defined]
                    continue
            except (AttributeError, TypeError):
                continue
            chosen_label = label
            chosen_image = img
            chosen_caption = cap or ""
            break
        if chosen_image is None:
            # No usable secondary image → silently bail with empty
            # result. The visual cross-figure contract requires both
            # images to be present; the trigger check is enforced
            # upstream (see ``cross_figure_linker._has_plate_and_anchor``).
            return empty

        system_prompt = _compat.PROMPT_REGISTRY["cross_figure_visual"]
        # Truncate captions to keep the prompt budget-bounded; long
        # captions mostly add noise for visual linking.
        plate_blob = (plate_caption or "").strip()
        if len(plate_blob) > 600:
            plate_blob = plate_blob[:600] + "..."
        secondary_blob = (chosen_caption or "").strip()
        if len(secondary_blob) > 600:
            secondary_blob = secondary_blob[:600] + "..."
        secondary_kind = {
            "strat": "Strat column / map",
            "litholog": "Litholog column",
            "paleogeographic": "Paleogeographic map",
        }.get(chosen_label, "Secondary figure")

        user_prompt = (
            f"Plate caption:\n{plate_blob or '(no caption)'}\n\n"
            f"{secondary_kind} caption:\n{secondary_blob or '(no caption)'}\n\n"
            "Return strict JSON only, no markdown fences."
        )

        # Audit M-14: forward BOTH images to the backend. The Anthropic
        # backend natively supports multi-image content blocks; local
        # backends (llama.cpp / Ollama) accept only one and the
        # ``infer_panel`` implementations inject a prompt note that
        # the second image was dropped.
        try:
            res = self._infer_vision(
                system_prompt, user_prompt, plate_image, extra_image=chosen_image
            )
        except Exception:
            _compat.logger.exception("cross_figure_visual_inference: backend call failed")
            return empty
        if res.get("fallback_used") or not (res.get("raw_text") or "").strip():
            return empty
        try:
            parsed = _compat._safe_json_loads(res.get("raw_text") or "")
        except ValueError:
            _compat.logger.warning("cross_figure_visual_inference: failed to parse JSON")
            return empty
        if not isinstance(parsed, dict):
            return empty
        panels_raw = parsed.get("plate_panels")
        if not isinstance(panels_raw, list):
            return empty

        # Filter + normalize each panel entry. We require cell_label
        # and species; everything else is optional and passes through
        # after a light type-coerce + confidence clamp.
        cleaned: list[dict[str, Any]] = []
        for entry in panels_raw:
            if not isinstance(entry, dict):
                continue
            cell_label = entry.get("cell_label")
            species = entry.get("species")
            if not cell_label or not species:
                continue
            # Confidence clamp to [0.0, 1.0]; never narrow the band.
            try:
                conf = float(entry.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            conf = _compat._safe_conf(conf)

            cleaned.append(
                {
                    "cell_label": str(cell_label),
                    "species": str(species),
                    "links_to_strat_layer": entry.get("links_to_strat_layer"),
                    "links_to_age": entry.get("links_to_age"),
                    "links_to_formation": entry.get("links_to_formation"),
                    "confidence": conf,
                }
            )

        return {"plate_panels": cleaned}

    def enrich_plate_panels(
        self,
        image: Image.Image,
        *,
        page_caption: str,
        paper_id: str,
        figure_id: str,
        expected_plate_label: str | None = None,
    ) -> list[dict[str, Any]]:
        """Round 7 multi-plate enrichment: ask the LLM to extract the full
        panel list from a plate image + page-level caption context.

        Used as a SECOND PASS when the first-pass extraction (OD caption-
        image pairing + LLM-first per-figure) produced fewer panels than
        the caption parser claims exist. Common failure mode: OpenDataLoader
        dropped the caption for some plates (e.g. Bandini 2011 Plate 7-9
        sit on pages with multiple figures and OD's pairing logic misses
        them). In that case ``enrich_plate_panels`` is called with the
        page-level caption (which includes captions for ALL plates on the
        page) and the model is told to only emit panels for the matching
        plate (``expected_plate_label`` like "Plate 7").

        Returns a list of dicts shaped like:
          ``{"label": "1", "species": "...", "confidence": 0.9, ...}``
        or ``[]`` when the model returns nothing usable (fallback_used,
        tiny image, malformed JSON, etc.).

        Cost: one LLM vision call (~¥0.01-0.02 per plate). Callers should
        gate this on observed panel-count loss to avoid wasted spend.
        """
        try:
            if image.width < 32 or image.height < 32:
                return []
        except (AttributeError, TypeError):
            return []

        system_prompt = _compat.PROMPT_REGISTRY["multi_plate_enrich"]
        constraint = (
            f" This image is plate '{expected_plate_label}'." if expected_plate_label else ""
        )
        user_prompt = (
            f"Paper: {paper_id}\n"
            f"Figure: {figure_id}{constraint}\n\n"
            f"Caption text from page(s):\n{page_caption or '(no caption)'}\n\n"
            "Identify all specimen panels in the plate image. Return JSON."
        )

        res = self._infer_vision(system_prompt, user_prompt, image)
        if res.get("fallback_used") or res.get("error"):
            _compat.logger.debug(
                "enrich_plate_panels %s/%s: LLM returned fallback/error",
                paper_id,
                figure_id,
            )
            return []

        # Parse JSON response. LLM sometimes wraps in ```json fences;
        # _safe_json_loads handles that, and we accept either {"panels": [...]}
        # at top level (model contract) or a bare list (lenient fallback).
        raw = res.get("raw_text") or ""
        # audit 2026-08-01 (M8): every sibling LLM method
        # (``extract_geology``, ``extract_schematic``,
        # ``cross_figure_visual_inference``, ``infer_species_age_formation``)
        # wraps this call and returns ``[]`` on unparseable output. This one
        # didn't, so a malformed response escaped as an exception and the
        # caller logged it as a generic "multi_plate_enrich failed".
        try:
            parsed = _compat._safe_json_loads(raw)
        except (ValueError, AttributeError):
            _compat.logger.warning(
                "enrich_plate_panels %s/%s: could not parse LLM JSON response",
                paper_id,
                figure_id,
            )
            return []
        panels_data: list[Any] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("panels"), list):
            panels_data = list(parsed.get("panels") or [])
        elif isinstance(parsed, list):
            # audit 2026-08-01 (M10): the balanced-object recovery inside
            # ``_safe_json_loads`` returns a LIST even when the model emitted
            # a single ``{"panels": [...]}`` object (typical after a fence /
            # preamble rescue). Unwrap that shape before treating the list as
            # a bare panel array — otherwise every recovered response yielded
            # zero panels because ``{"panels": ...}`` has no ``label`` key.
            if parsed and isinstance(parsed[0], dict) and "panels" in parsed[0]:
                inner = parsed[0].get("panels")
                panels_data = list(inner) if isinstance(inner, list) else []
            else:
                panels_data = list(parsed)
        elif isinstance(parsed, dict) and "label" in parsed and "species" in parsed:
            # audit 2026-09-04 (CI regression fix): the lenient
            # ``_safe_json_loads`` recovery sometimes unwraps a
            # top-level list to its first element when the model emitted
            # a single bare panel dict (e.g. ``[{"label": "1", "species":
            # "X"}]``). Treat that single-dict result as a one-row
            # panel list so callers get a populated row instead of
            # silently dropping it.
            panels_data = [parsed]
        if not panels_data:
            return []

        out: list[dict[str, Any]] = []
        for p in panels_data:
            if not isinstance(p, dict):
                continue
            label = str(p.get("label", "")).strip()
            species = _compat._clean_llm_species(p.get("species"))
            # same plausibility gate as the Stage-1 path (2026-09-15)
            if species and _compat._species_candidate_rejected(species):
                species = None
            # NOTE: no genus-support gate here. Enrichment is a VISION
            # path — the model reads the plate image, so a species that
            # appears only in the image's printed labels (not in the
            # page caption text) is legitimately the paper's taxon.
            # Text-path expansion verification lives at parse_caption
            # and the llm-first row builder; the Hernandez chart class
            # is blocked upstream by the figure-type routing.
            # _safe_conf rejects the JSON NaN/Infinity literals and
            # returns the 0.7 default for missing values.
            conf_f = _compat._safe_conf(p.get("confidence"), default=0.7)
            if not label:
                continue
            out.append(
                {
                    "label": label,
                    "species": species if species else None,
                    "confidence": conf_f,
                }
            )
        return out
