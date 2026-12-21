from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

from typing import Any

from PIL import Image

from ..semantic_engine import CaptionPair, Critique, PanelMatch


class EngineStagesMixin:


    # ------------------------------------------------------------------ stage 1
    def parse_caption(
        self,
        caption_text: str,
        lang: str | None = None,
    ) -> list[_compat.CaptionPair]:
        """Stage 1: caption text -> structured (label, species) pairs.

        Tries the LLM first; if the LLM returns nothing (rate-limited, low
        quality, model errors), falls back to a regex-based parser that
        handles the most common caption formats:
            "fig 1. Species A" / "figs 1-3. Species B" / "fig 1, 4. Species C"

        Phase 27: ``lang`` selects the system prompt. ``"ja"`` uses
        ``_PARSE_CAPTION_SYSTEM_JA`` (Japanese instructions, same JSON
        output schema); ``"zh"`` / ``"en"`` / ``None`` + detector returns
        ``"zh"`` use the existing Chinese prompt. ``None`` triggers
        auto-detection via ``_detect_caption_lang`` — Hiragana /
        Katakana / CJK characters in the caption text switch to JA.
        """
        if not self._stage_enabled(1) or not caption_text or not caption_text.strip():
            return []
        # 2026-09-15 (external review): PDF line breaks hyphenate species
        # epithets ("Afens perapedien-\nsis" → the parsers captured the
        # bare fragment "Afens perapedien"). Join the continuation form
        # once, here, so every parser (LLM prompt, clause, composite,
        # Danelian) sees the intact word. Only a lowercase continuation
        # is joined — real compound words at line ends keep their hyphen.
        caption_text = _compat._HYPHEN_BREAK_RE.sub(r"\1\2", caption_text)
        # Configurable: skip the LLM and go straight to the regex parser.
        # Useful for tests and for cost-sensitive runs where the regex is
        # accurate enough for the caption convention at hand.
        if self.config.get("llm_caption_regex_only", False):
            fallback = _compat._regex_parse_caption(caption_text)
            if fallback:
                _compat.logger.info(
                    "Stage 1 parse_caption -> %d pairs (regex only, llm_caption_regex_only=True)",
                    len(fallback),
                )
            return fallback
        # Phase 27: language dispatch. Explicit ``lang`` from the caller
        # wins; otherwise auto-detect from the caption text. Only ``"ja"``
        # switches prompts — everything else keeps the legacy Chinese
        # prompt so English-only papers are unaffected.
        if lang is None:
            lang = _compat._detect_caption_lang(caption_text)
        if lang == "ja":
            system_prompt = _compat._PARSE_CAPTION_SYSTEM_JA
        else:
            system_prompt = _compat._PARSE_CAPTION_SYSTEM
        prompt = (
            "请解析下列图版说明，输出严格的 JSON 数组（label->物种 配对列表）。"
            "\n\n[Caption]\n" + caption_text.strip() + "\n\n[输出 JSON]"
        )
        raw = self._infer_text(system_prompt, prompt)
        if not raw or raw.get("fallback_used"):
            return _compat._regex_parse_caption(caption_text)
        try:
            data = _compat._safe_json_loads(raw.get("raw_text", ""))
        except Exception as exc:
            _compat.logger.warning("Stage 1 JSON parse failed: %s", exc)
            return _compat._regex_parse_caption(caption_text)
        pairs: list[_compat.CaptionPair] = []
        if not isinstance(data, list):
            return []
        for item in data:
            if not isinstance(item, dict):
                continue
            labels = item.get("labels") or []
            species = _compat._clean_llm_species(item.get("species")) or ""
            if not labels or not species:
                continue
            # 2026-09-15: LLM-first pairs bypass the regex clause parser,
            # so apply the same non-taxon plausibility gate here — prose
            # taxa ("River basin" from a field-photo legend) reached
            # matches.jsonl through this path in the batch_2020 round.
            if _compat._species_candidate_rejected(species):
                continue
            # 2026-09-15 (Hernandez-Almeida FAIL): the LLM expands an
            # abbreviated caption genus ("A. setosa") from world knowledge
            # — "Acanthodesmia setosa" is a REAL genus that was never in
            # the paper. Require the genus to occur in the caption text
            # the model actually saw.
            # 2026-09-17 (v4 audit): complete truncated epithets BEFORE the
            # support gate — "Afens perapedien" (page-break fragment of
            # "perapediensis") would otherwise fail the exact-genus check
            # or ship as a bogus short epithet.
            species = _compat.complete_truncated_epithet(str(species), caption_text)
            if not _compat.species_supported_by_text(species, caption_text):
                _compat.logger.debug(
                    "Stage-1 LLM species rejected (genus not in caption): %r",
                    species,
                )
                continue
            if isinstance(labels, str):
                # Audit 2026-09-01 BL-20: the LLM sometimes emits a
                # **comma-separated string** like "1-3, 5, 8". The
                # previous code fed the entire string into
                # ``_expand_label_range`` which only handles a single
                # "A-Z" / "1-9" range — the result was a single label
                # "1-3, 5, 8" that matched every panel on the plate,
                # inflating image-verified F1 by counting one
                # caption-pair as several. Split on commas first, then
                # expand each segment individually.
                labels = [
                    lab
                    for seg in labels.split(",")
                    for lab in _compat._expand_label_range(seg)
                    if lab.strip()
                ]
            elif not isinstance(labels, list):
                continue
            # 2026-10-25 (round-6 P2): list-typed labels pass through
            # verbatim — a model answering ``"labels": ["1-3"]`` left
            # the pair keyed under the literal "1-3" (no panel is
            # labelled that) and the panels never received the species.
            # Expand every list element through the same range/list
            # expander the string path uses.
            labels = [
                lab
                for x in labels
                if str(x).strip()
                for lab in _compat._regex_expand_label_list(str(x).strip())
            ]
            if not labels:
                continue
            try:
                conf = float(item.get("confidence", 0.5))
            except Exception:
                conf = 0.5
            # audit 2026-08-19 Phase 1d (B-8): the LLM may emit
            # species without a trailing period on cf./aff. ("Triactoma
            # cf kamoense") or with the "(?)" uncertainty marker
            # ("Archaeodictyomitra (?) sp."). The regex fallback path
            # already calls _normalize_species before emitting
            # CaptionPair, but the LLM path was leaving the species
            # string verbatim — causing mismatches against gold.
            # Normalize both species and modifier so the LLM path
            # behaves consistently with the regex fallback.
            normalized_species = _compat._normalize_species(species)
            if normalized_species:
                species = normalized_species
            modifier_raw = str(item.get("modifier") or "").strip()
            # ``_normalize_species`` returns ``None`` when the input
            # reduces to whitespace-only (e.g. literal "(?)" — the
            # "(?)" uncertainty marker is stripped entirely). Map
            # that to an empty modifier so the LLM path behaves
            # consistently with the regex fallback (which never
            # emits a modifier containing "(?)").
            normalized_modifier = _compat._normalize_species(modifier_raw)
            if normalized_modifier is None:
                modifier_raw = ""
            else:
                modifier_raw = normalized_modifier
            pairs.append(
                _compat.CaptionPair(
                    labels=labels,
                    species=species,
                    modifier=modifier_raw,
                    confidence=_compat._safe_conf(conf),
                    notes=str(item.get("notes") or "").strip(),
                    raw_text=str(item.get("raw_text") or "").strip(),
                )
            )
        _compat.logger.info("Stage 1 parse_caption -> %d pairs", len(pairs))
        if pairs:
            return pairs
        # Fallback: regex-based caption parser. Avoids the cost (and flakiness)
        # of an LLM call when the caption is well-formed enough to parse
        # deterministically. Handles the convention used in most OA radiolarian
        # papers: ``figs 1-3. Species A. figs 4-5. Species B.``.
        fallback = _compat._regex_parse_caption(caption_text)
        if fallback:
            _compat.logger.info("Stage 1 parse_caption -> %d pairs (regex fallback)", len(fallback))
        return fallback


    # ------------------------------------------------------------------ stage 1b
    def parse_captions_batch(self, captions: dict[str, str]) -> dict[str, list[_compat.CaptionPair]]:
        """Parse MANY figure captions with ONE LLM call per batch (speed fix B).

        A 10-plate paper used to spend 10 sequential Stage-1 round-trips on
        caption parsing. Captions are independent, so they are merged into
        batches (≤6 per call) delimited by ``### <figure_id>`` markers; the
        model returns ``{"<figure_id>": [{"labels": [...], "species": ...,
        "modifier": ...}]}``. Each species passes the SAME validation gates
        as :meth:`parse_caption` (plausibility, truncation completion,
        genus-support). Figures whose batch slot came back empty or invalid
        fall back to the per-figure :meth:`parse_caption` (which itself
        falls back to the regex parser), so the batch path can only match —
        never degrade — single-caption quality.
        """
        items = {k: v for k, v in (captions or {}).items() if (v or "").strip()}
        out: dict[str, list[_compat.CaptionPair]] = {}
        if not items:
            return out
        # 2026-12-19 (P0): the batch prompt is English-only, while the
        # per-figure path auto-detects Japanese and switches to the JA
        # system prompt. Batching a JA paper would silently downgrade its
        # Stage-1 quality, so hand JA captions back to the per-figure path.
        if any(_compat._detect_caption_lang(v) == "ja" for v in items.values()):
            return out
        batches: list[dict[str, str]] = []
        current: dict[str, str] = {}
        budget = 0
        for fid, text in items.items():
            if current and (len(current) >= 6 or budget + len(text) > 24000):
                batches.append(current)
                current, budget = {}, 0
            current[fid] = text
            budget += len(text)
        if current:
            batches.append(current)

        for batch in batches:
            blob = "\n\n".join(f"### {fid}\n{txt.strip()}" for fid, txt in batch.items())
            system = (
                "You parse radiolarian PLATE CAPTIONS into label->species pairs. "
                "The input contains MULTIPLE captions separated by '### <id>' markers. "
                'Return strict JSON: {"<id>": [{"labels": ["1","2"], "species": '
                '"Genus species", "modifier": ""}], ...} — one entry per id, same '
                "schema per item as a single-caption parse. Keep label lists and "
                "species verbatim from each caption."
            )
            user = "[CAPTIONS]\n" + blob + "\n\n[输出 JSON]"
            try:
                raw = self._infer_text(system, user)
                parsed = _compat._safe_json_loads(raw.get("raw_text", "") or "")
            except _compat.PipelineCancelledError:
                raise
            except Exception:
                parsed = None
            by_id: dict[str, list[dict]] = {}
            if isinstance(parsed, dict):
                for fid, arr in parsed.items():
                    if isinstance(arr, list):
                        by_id[str(fid)] = [a for a in arr if isinstance(a, dict)]
            for fid, txt in batch.items():
                pairs: list[_compat.CaptionPair] = []
                for item in by_id.get(fid, []):
                    species = _compat._clean_llm_species(item.get("species"))
                    if not species or _compat._species_candidate_rejected(species):
                        continue
                    species = _compat.complete_truncated_epithet(species, txt)
                    if not _compat.species_supported_by_text(species, txt):
                        continue
                    labels = item.get("labels")
                    if isinstance(labels, str):
                        labels = _compat._regex_expand_label_list(labels)
                    elif isinstance(labels, list):
                        # 2026-10-25 (round-6 P2): expand list elements
                        # too — ["1-3"] previously stayed a literal key.
                        labels = [
                            lab
                            for x in labels
                            if str(x).strip()
                            for lab in _compat._regex_expand_label_list(str(x).strip())
                        ]
                    if not labels:
                        continue
                    # _safe_conf rejects the JSON NaN/Infinity literals
                    # (round-6 P1: float()+or keeps NaN alive).
                    conf = _compat._safe_conf(item.get("confidence"), default=0.9)
                    pairs.append(
                        _compat.CaptionPair(
                            labels=[str(x) for x in labels],
                            species=species,
                            modifier=str(item.get("modifier") or ""),
                            confidence=conf,
                            notes="batch_caption_parse",
                            raw_text=str(item.get("raw_text") or "")[:120],
                        )
                    )
                if pairs:
                    out[fid] = pairs
                else:
                    # 2026-12-19 (P0): the batch call already saw this
                    # caption. Try the deterministic regex parser before
                    # spending a SECOND LLM round-trip on the same text;
                    # only fall back to parse_caption when regex finds
                    # nothing (so quality can never degrade).
                    regex_pairs = _compat._regex_parse_caption(txt)
                    out[fid] = regex_pairs or self.parse_caption(txt)
        return out


    # ------------------------------------------------------------------ stage 2
    def classify_plate(self, plate_image: Image.Image) -> _compat.PlateClassification:
        """Stage 2: plate image -> semantic classification (filter non-plate)."""
        if not self._stage_enabled(2) or plate_image is None:
            return _compat.PlateClassification()
        prompt = (
            "观察这张图像，判断它是否是放射虫图版。"
            "严格输出 JSON（is_radiolarian_plate / image_type / panel_count_estimate / "
            "specimen_count_estimate / quality / dominant_taxa / reasoning）。"
        )
        raw = self._infer_vision(_compat._CLASSIFY_PLATE_SYSTEM, prompt, plate_image)
        if not raw or raw.get("fallback_used"):
            return _compat.PlateClassification()
        try:
            data = _compat._safe_json_loads(raw.get("raw_text", ""))
        except Exception as exc:
            _compat.logger.warning("Stage 2 JSON parse failed: %s", exc)
            return _compat.PlateClassification()
        if not isinstance(data, dict):
            return _compat.PlateClassification()
        cls = _compat.PlateClassification(
            is_radiolarian_plate=_compat._safe_bool(data.get("is_radiolarian_plate"), default=True),
            image_type=str(data.get("image_type") or "micrograph"),
            panel_count_estimate=_compat._safe_int(data.get("panel_count_estimate")),
            specimen_count_estimate=_compat._safe_int(data.get("specimen_count_estimate")),
            quality=str(data.get("quality") or "ok"),
            dominant_taxa=[str(x) for x in (data.get("dominant_taxa") or []) if str(x).strip()],
            reasoning=str(data.get("reasoning") or "").strip(),
        )
        _compat.logger.info(
            "Stage 2 classify_plate -> is_radiolarian=%s type=%s panels≈%s taxa=%s",
            cls.is_radiolarian_plate,
            cls.image_type,
            cls.panel_count_estimate,
            cls.dominant_taxa,
        )
        return cls


    # ------------------------------------------------------------------ stage 3
    def segment_panels(
        self, plate_image: Image.Image, hint_count: int | None = None
    ) -> list[_compat.PanelBox]:
        """Stage 3: plate image -> panel bboxes + visible labels."""
        if not self._stage_enabled(3) or plate_image is None:
            return []
        w, h = plate_image.size
        hint = f"\n\n提示：预期 panel 数量约 {hint_count}。\n" if hint_count else ""
        prompt = (
            f"观察这张放射虫图版（{w}x{h} 像素），识别每个独立 panel 的边界框 + 可见字母标签。"
            f"{hint}"
            "严格输出 JSON 数组（panel_id / bbox / visible_label / morphology / confidence）。"
        )
        raw = self._infer_vision(_compat._SEGMENT_PANELS_SYSTEM, prompt, plate_image)
        if not raw or raw.get("fallback_used"):
            return []
        try:
            data = _compat._safe_json_loads(raw.get("raw_text", ""))
        except Exception as exc:
            _compat.logger.warning("Stage 3 JSON parse failed: %s", exc)
            return []
        if not isinstance(data, list):
            return []
        panels: list[_compat.PanelBox] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            # 2026-10-21 (bug audit H2): ``_coerce_bbox`` raises
            # ValueError on malformed LLM output (negative coordinate,
            # out-of-range normalized coordinate).  The raise is
            # INTENDED — the docstring says the caller should "log the
            # source figure / caption and decide whether to skip the
            # panel or retry the LLM call".  This call site did not
            # honour that contract: the exception propagated straight
            # out of ``segment_panels`` into the pipeline's outer
            # ``except Exception`` around LLM stage 1-3, which wipes
            # llm_caption_pairs / llm_panels / llm_plate_cls.  One bad
            # bbox therefore destroyed the WHOLE figure's LLM work
            # (stage 1 caption pairs + stage 2 plate classification +
            # stage 3 panels), not just the one malformed panel.
            #
            # Skip the bad panel, keep the good ones.
            try:
                bbox = _compat._coerce_bbox(item.get("bbox"), w, h)
            except ValueError as exc:
                _compat.logger.warning(
                    "Stage 3: skipping panel %r with malformed bbox: %s",
                    item.get("panel_id"),
                    exc,
                )
                continue
            if bbox is None:
                continue
            try:
                conf = float(item.get("confidence", 0.5))
            except Exception:
                conf = 0.5
            panels.append(
                _compat.PanelBox(
                    panel_id=str(item.get("panel_id") or f"P{len(panels) + 1}"),
                    bbox=bbox,
                    # Phase 38: visible_label may be a list (e.g. LLM
                    # returns ["A", "B"] when it sees two labels).
                    # Previously ``str(item.get("visible_label")).strip()``
                    # would produce the Python repr ``"['A', 'B']"``
                    # which then broke panel_id assignment downstream
                    # because every panel ended up with a list-repr
                    # "label". Join list values with a comma; coerce
                    # numbers / None to a clean string.
                    visible_label=_compat._coerce_label(item.get("visible_label")),
                    morphology=str(item.get("morphology") or "").strip(),
                    confidence=_compat._safe_conf(conf),
                )
            )
        # Sort top-to-bottom, left-to-right and re-assign sequential ids if none.
        panels.sort(key=lambda p: (p.bbox[1], p.bbox[0]))
        # Two-pass id assignment so duplicates from the LLM (e.g. it
        # emitted "P1" three times) get unique sequential ids. The
        # previous one-pass loop only renamed empty / placeholder ids
        # and would happily leave three panels all called "P1", which
        # broke downstream lookups (any dict keyed on panel_id silently
        # collapsed those rows together).
        used_ids: set[str] = set()
        for i, p in enumerate(panels, start=1):
            cur = (p.panel_id or "").strip()
            if not cur or cur in used_ids:
                # Find a free Pn name. We start from i so the natural
                # case (no collisions) keeps the canonical numbering.
                k = i
                while f"P{k}" in used_ids:
                    k += 1
                p.panel_id = f"P{k}"
            used_ids.add(p.panel_id)
        _compat.logger.info("Stage 3 segment_panels -> %d panels", len(panels))
        return panels


    # ------------------------------------------------------------------ stage 4
    def match_panel(
        self,
        panel_image: Image.Image,
        caption_pairs: list[CaptionPair],
        caption_text: str = "",
        suggested_label: str | None = None,
    ) -> _compat.PanelMatch:
        """Stage 4: panel image + caption pairs -> (label, species, confidence).

        Two modes:
          - With caption pairs: standard LLM matcher with constrained candidates.
          - Visual-only (no caption): LLM does morphology-based identification
            with a separate prompt and conservative confidence.
        """
        if not self._stage_enabled(4) or panel_image is None:
            return _compat.PanelMatch(
                panel_id="?",
                label=None,
                species=None,
                confidence=0.0,
                reasoning="stage 4 disabled",
            )
        visual_only = not caption_pairs
        if visual_only:
            system_prompt = _compat._MATCH_PANEL_SYSTEM_VISUAL_ONLY
            hint = f"\n提示标签（来自 LLM 阶段 3）：{suggested_label}\n" if suggested_label else ""
            caption_block = (
                f"\n[完整图说（仅供参考，可能为空）]\n{caption_text.strip()}\n"
                if caption_text
                else ""
            )
            prompt = (
                # 2026-12-19 (P1): the caption block is identical for every
                # panel of this figure -> cacheable prefix.
                (f"{caption_block}{_compat._CACHE_PREFIX_MARKER}" if caption_block else "")
                + f"{hint}\n"
                + "模式：visual-only。无候选物种清单，请完全依靠形态特征鉴定。\n"
                + "请为该 panel 选出最可能的属/种，严格输出 JSON。"
            )
        else:
            system_prompt = _compat._MATCH_PANEL_SYSTEM
            pairs_json = _compat._caption_pairs_json_cached(caption_pairs)
            hint = f"\n提示标签（来自 LLM 阶段 3）：{suggested_label}\n" if suggested_label else ""
            caption_block = f"\n[完整图说]\n{caption_text.strip()}\n" if caption_text else ""
            # 2026-12-19 (P1): everything before the marker is identical
            # for every panel of this figure, so it becomes ONE cacheable
            # prefix instead of being re-sent per panel.
            prompt = (
                f"[候选配对（caption 解析）]\n{pairs_json}\n{caption_block}"
                f"{_compat._CACHE_PREFIX_MARKER}"
                f"{hint}\n"
                "请为该 panel 选出最可能的 label + 物种，严格输出 JSON。"
            )
        # Optional self-consistency: sample N times at higher temperature and vote.
        n_samples = max(1, int(self.config.get("llm_match_samples", 1)))
        results: list[dict[str, Any]] = []
        last_error: str | None = None
        last_raw_kept: dict[str, Any] | None = None
        for _ in range(n_samples):
            raw = self._infer_vision(system_prompt, prompt, panel_image)
            if not raw or raw.get("fallback_used"):
                # Capture the backend error so we can distinguish a real API
                # failure from "LLM said this isn't a radiolarian". The pipeline
                # uses raw["error"] to route through the FallbackHandler.
                if raw and raw.get("error"):
                    last_error = str(raw.get("error"))
                continue
            try:
                data = _compat._safe_json_loads(raw.get("raw_text", ""))
            except Exception:
                continue
            if isinstance(data, dict):
                results.append(data)
                # Accumulate backend telemetry across all self-consistency
                # samples so the winning PanelMatch reports merged token
                # usage, not just the last sample's worth (M13: previously
                # ``last_raw_kept`` only took the final sample,
                # undercounting actual token spend for multi-sample
                # self-consistency). ``usage`` is merged with int fields
                # summed and list fields concatenated so per-call
                # breakdowns are preserved.
                if last_raw_kept is None:
                    last_raw_kept = dict(raw)
                else:
                    # Phase 55 audit HIGH-6 fix: handle mixed-type usage values.
                    # The old code assumed merged[k] is always the same type as v,
                    # but a previous sample may have written a float/int while
                    # the new sample writes a list, or vice-versa. We now check
                    # both existing and new types before merging, and overwrite
                    # rather than crash when types mismatch.
                    prev_usage = last_raw_kept.get("usage")
                    new_usage = raw.get("usage")
                    if isinstance(prev_usage, dict) and isinstance(new_usage, dict):
                        merged: dict[str, Any] = dict(prev_usage)
                        for k, v in new_usage.items():
                            existing = merged.get(k)
                            if isinstance(v, list) and isinstance(existing, list):
                                # Both are lists — concatenate per-call breakdowns.
                                merged[k] = existing + v
                            elif (
                                isinstance(v, (int, float))
                                and type(v) is not bool
                                and isinstance(existing, (int, float))
                                and type(existing) is not bool
                            ):
                                # Both are numeric (excluding bool) — sum token counts.
                                # bool is a subclass of int so isinstance(True, int)
                                # is True; we must exclude it explicitly or bool
                                # flags get summed as integers (True+True=2).
                                merged[k] = existing + v
                            else:
                                # Type mismatch: don't crash, just take the newer value.
                                # This is defensible because mixed-type usage keys
                                # indicate a backend change mid-self-consistency run,
                                # which is not a supported configuration.
                                merged[k] = v
                        last_raw_kept["usage"] = merged
                    elif isinstance(new_usage, dict):
                        last_raw_kept["usage"] = dict(new_usage)
        if not results:
            # Two distinct failure modes that the pipeline treats very
            # differently. The previous code conflated them by setting
            # ``is_radiolarian=False`` for both:
            #   1. ``last_error`` is set → real API / runtime failure
            #      (network blip, LLM rejected the image, quota exceeded,
            #      ...). Pipeline routes this through the FallbackHandler
            #      so the user can retry or pick a local fallback.
            #   2. ``last_error`` is None → LLM returned a response but
            #      nothing parseable survived ``_safe_json_loads`` across
            #      N self-consistency samples. This is NOT the same as
            #      "LLM said this isn't a radiolarian" — LLM may simply
            #      have produced malformed JSON. Leaving
            #      ``is_radiolarian=True`` (the PanelMatch default) plus
            #      a ``raw["unparseable"]`` flag lets the pipeline treat
            #      this as a soft fallback (rule-based species preserved)
            #      instead of a hard rejection.
            if last_error:
                return _compat.PanelMatch(
                    panel_id="?",
                    label=None,
                    species=None,
                    confidence=0.0,
                    reasoning=f"LLM error: {last_error}",
                    is_radiolarian=False,
                    raw={"error": last_error},
                )
            return _compat.PanelMatch(
                panel_id="?",
                label=None,
                species=None,
                confidence=0.0,
                reasoning="LLM returned no parseable output",
                is_radiolarian=True,
                raw={"unparseable": True},
            )

        # Majority-vote on (label, species); keep best confidence.
        # Force both elements to be hashable strings (or None). The LLM
        # occasionally returns a list/dict for ``species`` (e.g. when it
        # decides the panel covers multiple species and emits an array);
        # ``votes.setdefault(key, [])`` would then raise
        # ``TypeError: unhashable type``.
        def _hashable(v: Any) -> str | None:
            if v is None:
                return None
            if isinstance(v, (str, int, float, bool)):
                return str(v).strip() or None
            try:
                return _compat.json.dumps(v, ensure_ascii=False, sort_keys=True)
            except Exception:
                return repr(v)

        votes: dict[tuple[str | None, str | None], list[dict[str, Any]]] = {}
        for r in results:
            key = (_hashable(r.get("label")), _hashable(r.get("species")))
            votes.setdefault(key, []).append(r)
        # m14: tie-break votes deterministically. ``max(..., key=len)`` alone
        # picks the first-inserted group when two groups have the same
        # vote count — that depends on dict insertion order (i.e. the
        # order in which the LLM emitted samples) and is not reproducible
        # across runs. Add a secondary key that prefers (1) the group
        # with the most votes *and* the highest single-sample confidence
        # within it, so the tie is broken by a stable signal.
        best_key, best_group = max(
            votes.items(),
            key=lambda kv: (
                len(kv[1]),
                max(
                    (_compat._safe_float(r.get("confidence")) for r in kv[1]),
                    default=0.0,
                ),
            ),
        )
        best = max(best_group, key=lambda r: _compat._safe_float(r.get("confidence")))
        conf = _compat._safe_float(best.get("confidence"))
        # If there's a runner-up, surface as alternative.
        runner_up: str | None = None
        if len(votes) > 1:
            sorted_groups = sorted(votes.values(), key=lambda g: -len(g))
            if len(sorted_groups) > 1:
                ru = max(sorted_groups[1], key=lambda r: _compat._safe_float(r.get("confidence")))
                ru_sp = str(ru.get("species") or "").strip() or None
                if ru_sp and ru_sp != best.get("species"):
                    runner_up = ru_sp
        # 2026-10-24 (audit): a MISSING is_radiolarian verdict must not be
        # silently read as "is a radiolarian" (_safe_bool default). Absence
        # = no verdict = unattested; the flag travels to the stage-4 merge
        # site, which then refuses to promote the LLM species.
        _verdict_missing = "is_radiolarian" not in (best or {})
        _raw_extra: dict[str, Any] = (
            {"is_radiolarian_verdict_missing": True} if _verdict_missing else {}
        )
        # 2026-10-24 (audit): archive the winning sample verbatim (bounded)
        # so a suspected hallucination can be adjudicated post hoc — the
        # previous raw carried only votes/agreement and discarded the
        # model's actual text.
        try:
            _raw_extra["llm_response_text"] = _compat.json.dumps(best, ensure_ascii=False)[:2000]
        except Exception:
            pass
        return _compat.PanelMatch(
            panel_id="?",
            label=(str(best.get("label") or "").strip() or None),
            species=_compat._clean_llm_species(best.get("species")),
            confidence=_compat._safe_conf(conf),
            reasoning=str(best.get("reasoning") or "").strip(),
            alternative=runner_up,
            is_radiolarian=_compat._safe_bool(best.get("is_radiolarian"), default=True),
            open_nomenclature_strength=str(best.get("open_nomenclature_strength") or "none"),
            raw={
                "votes": len(results),
                "agreement": len(best_group) / max(1, len(results)),
                **_raw_extra,
                **_compat._telemetry_subset(last_raw_kept),
            },
        )


    def match_panels_batch(
        self,
        panel_images: list[Image.Image],
        caption_pairs: list[CaptionPair],
        caption_text: str = "",
        suggested_labels: list[str | None] | None = None,
    ) -> list[_compat.PanelMatch]:
        """Stage 4 batch: N panel images -> one ``PanelMatch`` per image.

        Sends ONE multi-image request (``backend.infer_panels``) carrying
        every panel image and splits the ``{"panels": [...]}`` response
        back per panel. A batch failure NEVER loses a panel: any exception
        from ``_infer_vision_multi``, an unparseable response, or a missing
        per-panel entry falls back to the per-panel :meth:`match_panel`
        path. (Addresses the deferred Minor finding from Task 1.1.)

        Cancellation (``PipelineCancelledError``) and
        ``FallbackRecommendedError`` are re-raised so the pipeline can
        abort / switch backends instead of burning per-panel calls.
        """
        if not panel_images:
            return []
        if len(panel_images) == 1:
            return [
                self.match_panel(
                    panel_images[0],
                    caption_pairs,
                    caption_text,
                    (suggested_labels or [None])[0],
                )
            ]
        visual_only = not caption_pairs
        labels = suggested_labels or [None] * len(panel_images)
        hint_lines = "\n".join(
            f"[PANEL {i + 1}]" + (f" 提示标签：{lab}" if lab else "")
            for i, lab in enumerate(labels)
        )
        if visual_only:
            system_prompt = _compat._MATCH_PANEL_SYSTEM_VISUAL_ONLY
            caption_block = (
                f"\n[完整图说（仅供参考，可能为空）]\n{caption_text.strip()}\n"
                if caption_text
                else ""
            )
            prompt = (
                (f"{caption_block}{_compat._CACHE_PREFIX_MARKER}" if caption_block else "")
                + f"{hint_lines}\n"
                + "模式：visual-only。无候选物种清单，请完全依靠形态特征鉴定。\n"
                + "请为每个 panel 选出最可能的属/种，严格输出 JSON："
                + '{"panels": [{"index": 1, "label": ..., "species": ..., '
                + '"confidence": ..., "is_radiolarian": ..., '
                + '"open_nomenclature_strength": ..., "alternative": ..., '
                + '"reasoning": ...}]}'
            )
        else:
            system_prompt = _compat._MATCH_PANEL_SYSTEM
            pairs_json = _compat._caption_pairs_json_cached(caption_pairs)
            caption_block = f"\n[完整图说]\n{caption_text.strip()}\n" if caption_text else ""
            prompt = (
                f"[候选配对（caption 解析）]\n{pairs_json}\n{caption_block}"
                f"{_compat._CACHE_PREFIX_MARKER}"
                f"{hint_lines}\n"
                "请为每个 panel 选出最可能的 label + 物种。严格输出 JSON："
                '{"panels": [{"index": 1, "label": ..., "species": ..., '
                '"confidence": ..., "is_radiolarian": ..., '
                '"open_nomenclature_strength": ..., "alternative": ..., '
                '"reasoning": ...}]}'
            )
        try:
            raw = self._infer_vision_multi(system_prompt, prompt, panel_images)
            if not isinstance(raw, dict) or raw.get("fallback_used"):
                return [
                    self.match_panel(img, caption_pairs, caption_text, lab)
                    for img, lab in zip(panel_images, labels)
                ]
            parsed = _compat._safe_json_loads(raw.get("raw_text", "") or "")
        except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
            raise
        except Exception:
            _compat.logger.exception(
                "match_panels_batch: batch inference failed; falling back to per-panel"
            )
            return [
                self.match_panel(img, caption_pairs, caption_text, lab)
                for img, lab in zip(panel_images, labels)
            ]
        if not isinstance(parsed, dict) or not isinstance(parsed.get("panels"), list):
            return [
                self.match_panel(img, caption_pairs, caption_text, lab)
                for img, lab in zip(panel_images, labels)
            ]
        by_index: dict[int, Any] = {}
        for item in parsed["panels"]:
            # A malformed entry (e.g. ``null`` / a bare string) must not
            # abort the whole batch: skip it so the panel falls back to
            # per-panel ``match_panel`` below instead of losing every panel.
            if not isinstance(item, dict):
                continue
            try:
                by_index[int(item.get("index"))] = item
            except (TypeError, ValueError):
                continue
        out: list[_compat.PanelMatch] = []
        for i, (img, lab) in enumerate(zip(panel_images, labels), start=1):
            item = by_index.get(i)
            if not isinstance(item, dict):
                out.append(self.match_panel(img, caption_pairs, caption_text, lab))
                continue
            _verdict_missing = "is_radiolarian" not in item
            _raw: dict[str, Any] = {
                "batch_index": i,
                "votes": 1,
                "agreement": 1.0,
            }
            if _verdict_missing:
                _raw["is_radiolarian_verdict_missing"] = True
            try:
                _raw["llm_response_text"] = _compat.json.dumps(item, ensure_ascii=False)[:2000]
            except Exception:
                pass
            _raw.update(_compat._telemetry_subset(raw))
            out.append(
                _compat.PanelMatch(
                    panel_id="?",
                    label=str(item.get("label") or "").strip() or None,
                    species=_compat._clean_llm_species(item.get("species")),
                    confidence=_compat._safe_conf(item.get("confidence")),
                    reasoning=str(item.get("reasoning") or "").strip(),
                    alternative=str(item.get("alternative") or "").strip() or None,
                    is_radiolarian=_compat._safe_bool(item.get("is_radiolarian"), default=True),
                    open_nomenclature_strength=str(
                        item.get("open_nomenclature_strength") or "none"
                    ),
                    raw=_raw,
                )
            )
        return out


    def identify_panels_batch(
        self,
        panel_images: list[Image.Image],
        prompts: list[str],
        caption_texts: list[str] | None = None,
        ocr_labels: list[list[str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Stage 4.5 batch: N panel images + per-panel prompts -> N dicts.

        Sends ONE multi-image request (backend.infer_panels) carrying
        every panel image and a combined prompt with [PANEL i] blocks,
        then splits the {"panels": [...]} response back per panel. A
        batch failure NEVER loses a panel: any exception from
        _infer_vision_multi, an unparseable response, or a missing
        per-panel entry falls back to the per-panel infer_panel path.

        Cancellation (PipelineCancelledError) and
        FallbackRecommendedError are re-raised so the pipeline can
        abort / switch backends instead of burning per-panel calls.
        """
        if not panel_images:
            return []
        n = len(panel_images)
        prompts = list(prompts or [])
        if len(prompts) < n:
            prompts = prompts + [""] * (n - len(prompts))
        captions = list(caption_texts or [])
        if len(captions) < n:
            captions = captions + [""] * (n - len(captions))
        ocr_lists: list[list[str]] = [list(x or []) for x in (ocr_labels or [])]
        if len(ocr_lists) < n:
            ocr_lists = ocr_lists + [[] for _ in range(n - len(ocr_lists))]
        if n == 1:
            return [
                self._identify_panel_dict(
                    panel_images[0],
                    prompts[0],
                    caption_text=captions[0],
                    ocr_labels=ocr_lists[0],
                )
            ]
        hint_lines = "\n".join(f"[PANEL {i + 1}]\n{(prompts[i] or '').strip()}" for i in range(n))
        prompt = (
            f"{hint_lines}\n"
            "请为每个 panel 鉴定放射虫物种。严格输出 JSON："
            '{"panels": [{"index": 1, "species": ..., "label": ..., "confidence": ..., '
            '"reasoning": ..., "alternative": ...}]}'
        )
        try:
            raw = self._infer_vision_multi(_compat._MATCH_PANEL_SYSTEM, prompt, panel_images)
            parsed = _compat._safe_json_loads(raw.get("raw_text", "") or "")
        except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
            raise
        except Exception:
            _compat.logger.exception(
                "identify_panels_batch: batch inference failed; falling back to per-panel"
            )
            return [
                self._identify_panel_dict(
                    img,
                    prompts[i],
                    caption_text=captions[i],
                    ocr_labels=ocr_lists[i],
                )
                for i, img in enumerate(panel_images)
            ]
        if not isinstance(parsed, dict) or not isinstance(parsed.get("panels"), list):
            return [
                self._identify_panel_dict(
                    img,
                    prompts[i],
                    caption_text=captions[i],
                    ocr_labels=ocr_lists[i],
                )
                for i, img in enumerate(panel_images)
            ]
        by_index: dict[int, Any] = {}
        for item in parsed["panels"]:
            # A malformed entry (e.g. null / a bare string) must not
            # abort the whole batch: skip it so the panel falls back to
            # per-panel infer_panel below instead of losing every panel.
            if not isinstance(item, dict):
                continue
            try:
                by_index[int(item.get("index"))] = item
            except (TypeError, ValueError):
                continue
        out: list[dict[str, Any]] = []
        for i, img in enumerate(panel_images, start=1):
            item = by_index.get(i)
            if not isinstance(item, dict):
                out.append(
                    self._identify_panel_dict(
                        img,
                        prompts[i - 1],
                        caption_text=captions[i - 1],
                        ocr_labels=ocr_lists[i - 1],
                    )
                )
                continue
            out.append(
                {
                    "label": str(item.get("label") or "").strip() or None,
                    "species": _compat._clean_llm_species(item.get("species")),
                    "confidence": _compat._safe_conf(item.get("confidence")),
                    "reasoning": str(item.get("reasoning") or "").strip(),
                    "alternative": str(item.get("alternative") or "").strip() or None,
                    "_batch_request": True,
                }
            )
        return out


    def _identify_panel_dict(
        self,
        panel_image: Image.Image,
        prompt: str,
        caption_text: str = "",
        ocr_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Per-panel fallback for identify_panels_batch.

        Calls backend.infer_panel directly (the same call the pipeline's
        Stage 4.5 worker uses) and normalises the response. Returns an empty
        dict on any failure so the caller leaves the regex species intact.
        """
        if self.backend is None:
            return {}
        self._mark_llm_stage("match_panel")
        try:
            raw = self.backend.infer_panel(
                panel_image=panel_image,
                caption_text=caption_text,
                ocr_labels=list(ocr_labels or []),
                system_prompt=_compat._MATCH_PANEL_SYSTEM,
                user_prompt=prompt,
            )
        except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
            raise
        except Exception as exc:
            _compat.logger.warning("identify_panels_batch per-panel fallback failed: %s", exc)
            return {}
        if not isinstance(raw, dict) or raw.get("fallback_used"):
            return {}
        try:
            return _compat._normalize_panel_dict(dict(raw))
        except Exception:
            return {}


    # ------------------------------------------------------------------ stage 5
    def critique_matches(
        self,
        plate_image: Image.Image,
        matches: list[PanelMatch],
        caption_text: str = "",
        caption_pairs: list[CaptionPair] | None = None,
    ) -> list[_compat.Critique]:
        """Stage 5: full plate + per-panel matches -> critique / override list."""
        if not self._stage_enabled(5) or plate_image is None or not matches:
            return []
        matches_json = _compat.json.dumps(
            [
                {
                    "panel_id": m.panel_id,
                    "label": m.label,
                    "species": m.species,
                    "confidence": m.confidence,
                    "reasoning": m.reasoning,
                }
                for m in matches
            ],
            ensure_ascii=False,
            indent=2,
        )
        cap_block = f"\n[图说]\n{caption_text.strip()}\n" if caption_text else ""
        pairs_block = ""
        if caption_pairs:
            pairs_block = (
                "\n[图说解析出的候选配对]\n"
                + _compat.json.dumps([p.to_dict() for p in caption_pairs], ensure_ascii=False, indent=2)
                + "\n"
            )
        prompt = (
            "[当前配对结果]\n"
            f"{matches_json}\n"
            f"{cap_block}"
            f"{pairs_block}\n"
            "请逐个 panel 评判（agree / disagree / uncertain），必要时给出 suggested_species。严格 JSON 数组。"
        )
        raw = self._infer_vision(_compat._CRITIQUE_SYSTEM, prompt, plate_image)
        if not raw or raw.get("fallback_used"):
            return []
        try:
            data = _compat._safe_json_loads(raw.get("raw_text", ""))
        except Exception as exc:
            _compat.logger.warning("Stage 5 JSON parse failed: %s", exc)
            return []
        if not isinstance(data, list):
            return []
        out: list[_compat.Critique] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            # M14: drop critiques with empty/missing panel_id. The previous
            # ``str(item.get("panel_id") or "")`` silently turned None into
            # "" and then matched *every* panel in downstream code — that
            # cascade-applied the verdict to the whole plate. Skip empty
            # ids so the critique either names a panel or is rejected.
            if not item.get("panel_id"):
                continue
            verdict = str(item.get("verdict") or "").strip().lower()
            if verdict not in {"agree", "disagree", "uncertain"}:
                verdict = "uncertain"
            try:
                conf = float(item.get("confidence", 0.0))
            except Exception:
                conf = 0.0
            out.append(
                _compat.Critique(
                    panel_id=str(item.get("panel_id") or ""),
                    verdict=verdict,
                    suggested_species=(str(item.get("suggested_species") or "").strip() or None),
                    confidence=_compat._safe_conf(conf),
                    reasoning=str(item.get("reasoning") or "").strip(),
                )
            )
        _compat.logger.info("Stage 5 critique_matches -> %d critiques", len(out))
        return out


    # ------------------------------------------------------------------ apply
    @staticmethod
    def apply_critiques(
        matches: list[PanelMatch],
        critiques: list[Critique],
        override_threshold: float = 0.6,
    ) -> list[PanelMatch]:
        """Apply critiques to matches in place. Returns the same list (mutated).

        When multiple matches share a ``panel_id`` (e.g. OCR duplicates), each
        critique is applied to the FIRST unmatched match with that id, so no
        match receives a critique intended for a different panel. The previous
        ``by_id`` dict approach silently dropped duplicate critiques and could
        apply the wrong critique to the wrong match.
        """
        # Build a multimap: panel_id -> list of critiques (in order).
        by_id: dict[str, list[Critique]] = {}
        for c in critiques:
            by_id.setdefault(c.panel_id, []).append(c)
        # Track which critique indices have been consumed so each critique
        # is applied at most once.
        consumed: dict[str, int] = {}
        for m in matches:
            cands = by_id.get(m.panel_id)
            if not cands:
                continue
            pos = consumed.get(m.panel_id, 0)
            if pos >= len(cands):
                continue
            consumed[m.panel_id] = pos + 1
            c = cands[pos]
            if c.verdict == "agree":
                m.raw.setdefault("critique", {"verdict": "agree", "confidence": c.confidence})
                continue
            if c.suggested_species and c.confidence >= override_threshold:
                m.raw["critique"] = {
                    "verdict": c.verdict,
                    "from": m.species,
                    "to": c.suggested_species,
                    "confidence": c.confidence,
                    "reasoning": c.reasoning,
                }
                m.species = c.suggested_species
                # Lower confidence since we overrode
                m.confidence = min(m.confidence, max(0.3, c.confidence))
        return matches


    # ------------------------------------------------------------------ helpers
    def _stage_enabled(self, n: int) -> bool:
        return bool(self.config.get(f"llm_stage_{n}", True))
