from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image

from . import _compat


class PlateStageMixin:
    # ------------------------------------------------------------------ stage 2

    if TYPE_CHECKING:
        _infer_vision: Any
        _stage_enabled: Any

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
        items = [item for item in data if isinstance(item, dict)]
        # Vision models intermittently answer with corner coordinates
        # [x1, y1, x2, y2] even though the prompt asks for [x, y, w, h].
        # Reading those as width/height stretches each box into its
        # neighbour, so the crop for panel N shows the printed number of
        # panel N+1.  Resolve the convention once per response (with
        # per-box repair) before coercing coordinates.
        bbox_formats = _compat._resolve_bbox_formats(
            [item.get("bbox") for item in items], w, h
        )
        corner_count = sum(1 for f in bbox_formats if f == "xyxy")
        if corner_count:
            _compat.logger.warning(
                "Stage 3: %d/%d boxes use [x1,y1,x2,y2] corner coordinates; converting to xywh",
                corner_count,
                len(items),
            )
        panels: list[_compat.PanelBox] = []
        for item, bbox_format in zip(items, bbox_formats):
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
                bbox = _compat._coerce_bbox(
                    item.get("bbox"), w, h, bbox_format=bbox_format
                )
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
