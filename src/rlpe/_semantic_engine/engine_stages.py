from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from ..semantic_engine import CaptionPair
from . import _compat
from .engine_stage_caption_batch import CaptionBatchStageMixin
from .engine_stage_critique import CritiqueStageMixin
from .engine_stage_panel_batch import PanelBatchStageMixin
from .engine_stage_plate import PlateStageMixin


class EngineStagesMixin(
    CaptionBatchStageMixin,
    PlateStageMixin,
    PanelBatchStageMixin,
    CritiqueStageMixin,
):
    # ------------------------------------------------------------------ stage 1

    if TYPE_CHECKING:
        _infer_text: Any
        _infer_vision: Any
        config: Any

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

    # ------------------------------------------------------------------ helpers
    def _stage_enabled(self, n: int) -> bool:
        return bool(self.config.get(f"llm_stage_{n}", True))
