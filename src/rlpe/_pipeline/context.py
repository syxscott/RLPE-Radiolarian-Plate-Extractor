from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _compat


@dataclass
class PaperContext:
    """Explicit per-paper state shared by pipeline stages."""

    paper_id: str
    pdf_path: Path
    work_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    sections: list[dict[str, str]] = field(default_factory=list)
    figures: list[Any] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    support_text: str = ""
    unit_geology: dict[str, Any] = field(default_factory=dict)
    checkpoint_path: Path | None = None


class ContextMixin:
    if TYPE_CHECKING:
        config: Any
        gemma_runtime: Any
        _paper_support_text: dict[str, Any]
        _paper_unit_geology: dict[str, Any]
        _paper_sample_unit_geology: dict[str, Any]

    def _paper_context_stack(self) -> list[PaperContext]:
        state = getattr(self, "_paper_context_state", None)
        if state is None:
            state = self._paper_context_state = _compat.threading.local()
        stack = getattr(state, "stack", None)
        if stack is None:
            stack = state.stack = []
        return stack

    @property
    def current_paper_context(self) -> PaperContext | None:
        stack = self._paper_context_stack()
        return stack[-1] if stack else None

    def _new_paper_context(
        self,
        paper_id: str,
        pdf_path: Path,
        work_dir: Path | None = None,
    ) -> PaperContext:
        return PaperContext(
            paper_id=paper_id,
            pdf_path=Path(pdf_path),
            work_dir=Path(work_dir or self.config.work_dir),
        )

    @contextmanager
    def _paper_context_scope(self, context: PaperContext):
        stack = self._paper_context_stack()
        stack.append(context)
        try:
            yield context
        finally:
            if stack and stack[-1] is context:
                stack.pop()
            else:
                for index in range(len(stack) - 1, -1, -1):
                    if stack[index] is context:
                        del stack[index]
                        break

    def _update_paper_context(
        self,
        *,
        paper_id: str | None = None,
        metadata: Any = None,
        sections: Any = None,
        figures: Any = None,
        rows: Any = None,
        support_text: str | None = None,
        unit_geology: Any = None,
        checkpoint_path: Path | None = None,
    ) -> PaperContext | None:
        context = self.current_paper_context
        if context is None or (paper_id is not None and context.paper_id != paper_id):
            return None
        if metadata is not None:
            try:
                if hasattr(metadata, "to_dict"):
                    metadata = metadata.to_dict()
                if isinstance(metadata, Mapping):
                    context.metadata = dict(metadata)
            except Exception:
                _compat.logger.debug("paper-context metadata capture failed", exc_info=True)
        if sections is not None:
            try:
                context.sections = list(sections or [])
            except Exception:
                _compat.logger.debug("paper-context sections capture failed", exc_info=True)
        if figures is not None:
            try:
                context.figures = list(figures or [])
            except Exception:
                _compat.logger.debug("paper-context figures capture failed", exc_info=True)
        if rows is not None:
            try:
                context.rows = list(rows or [])
            except Exception:
                _compat.logger.debug("paper-context rows capture failed", exc_info=True)
        if support_text is not None:
            context.support_text = support_text
        if unit_geology is not None:
            try:
                context.unit_geology = dict(unit_geology or {})
            except Exception:
                _compat.logger.debug("paper-context geology capture failed", exc_info=True)
        if checkpoint_path is not None:
            try:
                context.checkpoint_path = Path(checkpoint_path)
            except Exception:
                _compat.logger.debug("paper-context checkpoint capture failed", exc_info=True)
        return context

    def _set_paper_support_text(self, paper_id: str, sections: list[dict[str, Any]] | None) -> None:
        """Cache the paper's systematic-paleontology / geological-setting
        section text as genus-support context (2026-09-15 softening).

        A caption may only carry the abbreviated genus ("1–3. A. setosa")
        while the full genus is spelled out in the systematic section on
        another page. The species-support gate consults this blob as a
        last resort so cross-page abbreviation does not cost recall.
        Capped per paper to bound memory.
        """
        cache = getattr(self, "_paper_support_text", None)
        if cache is None:
            self._paper_support_text = {}
            cache = self._paper_support_text
        parts: list[str] = []
        total = 0
        for sec in sections or []:
            st = str(sec.get("section_type") or "")
            if st not in ("systematic_paleontology", "geological_setting"):
                continue
            txt = sec.get("text") or ""
            if not txt:
                continue
            parts.append(txt)
            total += len(txt)
            if total > 400_000:
                break
        cache[paper_id] = "\n".join(parts)
        self._update_paper_context(paper_id=paper_id, support_text=cache[paper_id])

    def _support_context(self, paper_id: str, base_context: str) -> str:
        """Gate context = the immediate text (caption / page context) plus
        the cached paper support text when available."""
        blob = (getattr(self, "_paper_support_text", {}) or {}).get(paper_id, "")
        if not blob:
            return base_context
        return f"{base_context}\n{blob[:400_000]}"

    def _resolve_paper_unit_geology(
        self,
        paper_id: str,
        sections: list[dict[str, Any]] | None,
        wanted_units: set[str] | None,
        wanted_samples: set[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """One-shot paper-level unit→age resolution (2026-09-14).

        Many papers attach per-specimen stratigraphy to each plate item
        ("1 – Species AUTHOR, CV 60, UAZ A, x250"): the sample code and
        the local biozone unit live in the CAPTION, the unit's AGE lives
        in the prose ("UAZ A is assigned to early?–mid Bathonian –
        early Callovian pars"). The proximity geology linker cannot see
        this two-hop chain and stamps whichever geological-setting
        record it found first onto every panel — the observed
        "Early Jurassic 174.7-201.4" on Middle-Jurassic panels.

        Resolution is ONE LLM call per paper (cost bounded regardless
        of plate count); the regex fallback reads the two common prose
        shapes ("X is assigned to …" / "X (…)" headings) when no LLM is
        configured. Cached per paper.

        2026-09-14 (P1): when the captions cite SAMPLE codes instead of
        units (Boughdiri shape: "1) Species, CH4, specimen 7"), the same
        call also resolves sample→unit ("Sample CHA4 … attributed to
        UAZ 5-7"); the sample map is cached on
        ``_paper_sample_unit_geology[paper_id]`` and the units it
        references join the wanted-units set so their ages resolve in
        the same pass. Regex fallback: ``extract_sample_unit_map_regex``.
        """
        cached = getattr(self, "_paper_unit_geology", None)
        if cached is None:
            self._paper_unit_geology = {}
            cached = self._paper_unit_geology
        sample_cached = getattr(self, "_paper_sample_unit_geology", None)
        if sample_cached is None:
            self._paper_sample_unit_geology = {}
            sample_cached = self._paper_sample_unit_geology
        if getattr(self, "_paper_sections_cache", None) is None:
            self._paper_sections_cache = {}
        if getattr(self, "_paper_unit_geology_sections", None) is None:
            self._paper_unit_geology_sections = {}
        self._paper_sections_cache[paper_id] = list(sections or [])
        if paper_id in cached and paper_id in sample_cached:
            self._update_paper_context(
                paper_id=paper_id,
                sections=sections,
                unit_geology=cached[paper_id],
            )
            return cached[paper_id]

        wanted_samples = {str(s).strip().upper() for s in (wanted_samples or set()) if s}
        resolution: dict[str, dict[str, Any]] = {}
        sample_map: dict[str, dict[str, Any]] = {}
        # 2026-09-14: MERGE, not either/or. 2026-09-15 (Ozkan audit):
        # order REVERSED to evidence-first — the regex shapes quote the
        # unit's own sentence verbatim, while the LLM paraphrased UAZ 9
        # as the paper-level "Upper Cretaceous" (the paper also discusses
        # Cretaceous ophiolite emplacement). Regex resolves first; the
        # LLM runs ONCE and fills only the units the regex could not
        # parse (plus the sample map).
        try:
            from ..geology_extraction import extract_unit_age_map_regex

            if wanted_units:
                resolution.update(extract_unit_age_map_regex(sections, wanted_units))
        except Exception:
            _compat.logger.debug("unit-geology regex fallback failed", exc_info=True)
        _missing = {u for u in wanted_units if u not in resolution}
        if (_missing or wanted_samples) and self.gemma_runtime is not None:
            try:
                from ..gemma_postprocess import gemma_extract_text_json
                from ..geology_extraction import (
                    build_unit_resolution_prompt,
                    parse_sample_resolution_response,
                    parse_unit_resolution_response,
                )

                system_prompt, user_prompt = build_unit_resolution_prompt(
                    sections, _missing or set(), wanted_samples
                )
                out = gemma_extract_text_json(self.gemma_runtime, system_prompt, user_prompt)
                # Parse the sample map FIRST: the prose units it cites
                # join the wanted set so the units filter can't drop
                # them (a paper may assign units to samples in prose
                # only, never in a caption).
                sample_map = parse_sample_resolution_response(out, wanted_samples)
                prose_units = {
                    str(v.get("unit")).strip().upper() for v in sample_map.values() if v.get("unit")
                }
                extended_units = (set(_missing) | prose_units) or None
                llm_units = parse_unit_resolution_response(out, extended_units)
                for k, v in llm_units.items():
                    # evidence-first: regex entries keep precedence
                    resolution.setdefault(k, v)
                codes = (out or {}).get("section_codes")
                if isinstance(codes, dict):
                    self._paper_unit_geology_sections[paper_id] = {
                        str(k).strip().upper(): str(v)
                        for k, v in codes.items()
                        if isinstance(v, (str, list))
                    }
            except Exception:
                _compat.logger.debug(
                    "unit-geology LLM resolution failed for %s", paper_id, exc_info=True
                )
        if wanted_samples:
            try:
                from ..geology_extraction import (
                    extract_sample_unit_map_regex,
                    sample_codes_match,
                )

                _missing_samples = {
                    s
                    for s in wanted_samples
                    if not any(sample_codes_match(s, k) for k in sample_map)
                }
                if _missing_samples:
                    sample_map.update(extract_sample_unit_map_regex(sections, wanted_samples))
            except Exception:
                _compat.logger.debug("sample-unit regex fallback failed", exc_info=True)
        # prose units cited by the sample map may still lack ages — one
        # more regex pass now that the sample map is known.
        try:
            from ..geology_extraction import extract_unit_age_map_regex

            prose_units = {
                str(v.get("unit")).strip().upper() for v in sample_map.values() if v.get("unit")
            }
            _still_missing = {u for u in prose_units if u not in resolution}
            if _still_missing:
                resolution.update(extract_unit_age_map_regex(sections, _still_missing))
        except Exception:
            _compat.logger.debug("prose-unit age pass failed", exc_info=True)
        cached[paper_id] = resolution
        sample_cached[paper_id] = sample_map
        if resolution:
            _compat.logger.info(
                "unit-geology resolution for %s: %s",
                paper_id,
                ", ".join(sorted(resolution)),
            )
        if sample_map:
            _compat.logger.info(
                "sample-unit resolution for %s: %s",
                paper_id,
                ", ".join(f"{k}→{v.get('unit')}" for k, v in sorted(sample_map.items())),
            )
        self._update_paper_context(
            paper_id=paper_id,
            sections=sections,
            unit_geology=resolution,
        )
        return resolution
