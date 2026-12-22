from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _compat


class CaptionBatchStageMixin:
    # ------------------------------------------------------------------ stage 1b

    if TYPE_CHECKING:
        _infer_text: Any
        parse_caption: Any

    def parse_captions_batch(
        self, captions: dict[str, str]
    ) -> dict[str, list[_compat.CaptionPair]]:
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
