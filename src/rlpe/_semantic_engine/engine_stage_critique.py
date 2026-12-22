from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from ..semantic_engine import CaptionPair, Critique, PanelMatch
from . import _compat


class CritiqueStageMixin:
    # ------------------------------------------------------------------ stage 5

    if TYPE_CHECKING:
        _infer_vision: Any
        _stage_enabled: Any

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
                + _compat.json.dumps(
                    [p.to_dict() for p in caption_pairs], ensure_ascii=False, indent=2
                )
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
