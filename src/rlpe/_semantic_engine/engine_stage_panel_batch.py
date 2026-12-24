from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from ..semantic_engine import CaptionPair
from . import _compat


class PanelBatchStageMixin:
    if TYPE_CHECKING:
        _infer_vision_multi: Any
        _mark_llm_stage: Any
        backend: Any
        match_panel: Any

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
                _raw["llm_response_text"] = json.dumps(item, ensure_ascii=False)[:2000]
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
