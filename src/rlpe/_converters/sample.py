"""Sample identifier extraction and record conversion."""

from __future__ import annotations

from . import _compat


def sample_records_from_matches(matches: list[_compat.MatchResult]) -> list[dict[str, _compat.Any]]:
    seen: dict[tuple[str, str], dict[str, _compat.Any]] = {}
    # Audit 2026-08-18: separate index for cross-prefix dedup.
    # ``seen`` indexes by the full prefixed sample_id (X_PR-SB28, S_PR-SB28)
    # so the function returns exactly one record per distinct prefixed id.
    # ``raw_seen`` indexes by the raw sample value (PR-SB28) so when the
    # legacy ``S_`` regex fires after the helper already inserted X_PR-SB28,
    # the legacy hit is dropped. Both indexes are dicts; the function only
    # returns ``seen.values()`` so the raw_seen entries never surface as
    # duplicate records.
    raw_seen: set[tuple[str, str]] = set()
    # audit 2026-08-05 (Fill Gaps): try the canonical
    # ``extract_sample_ids`` helper from
    # ``src/rlpe/sample_id_extractor.py`` first. It already covers
    # the most common shapes ("Sample 12", "Loc. 5",
    # "ID-N", Boughdiri short codes) and returns a list of
    # typed ``SampleID`` dataclasses with kind + value + confidence.
    # The legacy _SAMPLE_PATTERNS tuple below is kept as a fallback
    # because it covers some niche patterns (parenthesised
    # numbered lists, "pl. N" abbreviated plate refs) that the
    # helper does not. Using ``X_`` prefix so the operator can
    # tell the extract_sample_ids source from the legacy regex
    # sources (S_/B_/R_/N_/L_/P_).
    try:
        from ..sample_id_extractor import (
            _ID_RE,
            _LOC_RE,
            _SAMPLE_RE,
            extract_sample_ids,
        )
    except Exception:  # pragma: no cover - module is shipped
        extract_sample_ids = None  # type: ignore[assignment]
        _SAMPLE_RE = _LOC_RE = _ID_RE = None  # type: ignore[assignment]
    # Audit 2026-08-18: text-span dedup. The value-based ``raw_seen``
    # check misses cases where the helper normalises the captured text
    # differently from the legacy regex (e.g. ``"Sample ID-203"``: the
    # helper strips the ``ID-`` prefix → value ``"203"``, but the legacy
    # ``Sample\s+`` regex keeps the full ``"ID-203"``; ``"Sample 100A"``:
    # the helper's ``\d{2,}`` branch captures just ``"100"`` but the
    # legacy regex captures ``"100A"``). Two records get inserted for
    # the same physical sample, inflating the count. The robust signal
    # is the text span: if the helper and the legacy regex match
    # overlapping character offsets in the caption, they refer to the
    # same physical sample, regardless of how each side normalises the
    # captured text.
    helper_spans: set[tuple[str, int, int]] = set()
    if extract_sample_ids is not None:
        for m in matches:
            text = m.caption_snippet or ""
            if not text or not m.paper_id:
                continue
            # Track text spans covered by the helper's regexes so the
            # legacy pass can skip overlapping matches below. We run
            # the helper's compiled regexes directly (instead of just
            # looking at the SampleID value list) because the span is
            # the only reliable overlap signal.
            for helper_re in (_SAMPLE_RE, _LOC_RE, _ID_RE):
                if helper_re is None:
                    continue
                for sm in helper_re.finditer(text):
                    helper_spans.add((m.paper_id, sm.start(), sm.end()))
            try:
                sample_ids = extract_sample_ids(text)
            except Exception:
                sample_ids = []
            for sid in sample_ids:
                key = (m.paper_id, f"X_{sid.value}")
                if key in seen:
                    continue
                # 2026-09-12 (geology linkage): derive the sample's
                # geology join keys from the SAME row's best link so
                # samples no longer float disconnected from the
                # localities/geology_contexts dims.
                _gl = (
                    next(
                        (
                            g
                            for g in ((m.metadata or {}).get("geology_links") or [])
                            if isinstance(g, dict) and g.get("locality")
                        ),
                        None,
                    )
                    or {}
                )
                rec = _compat.SampleRecord(
                    sample_id=f"X_{sid.value}",
                    paper_id=m.paper_id,
                    figure_id=m.figure_id,
                    caption_panel_range=None,
                    locality_id=_compat._locality_id(_gl, m.paper_id)
                    if _gl.get("locality")
                    else None,
                    geology_context_id=_compat._geology_context_id(_gl) if _gl else None,
                    evidence_text=text[:300],
                    page_index=(m.metadata or {}).get("page_index"),
                    confidence=sid.confidence,
                )
                seen[key] = rec.model_dump()
                # Audit 2026-08-18: register the raw value so the
                # legacy ``S_`` regex path's cross-prefix dedup
                # check (see ``raw_key in raw_seen`` below) drops
                # hits for ids the helper already covered. Kept for
                # backstop — the primary dedup now uses text spans
                # (see ``helper_spans`` check in the legacy loop).
                raw_seen.add((m.paper_id, sid.value))
    # Round 20 sampling: Boughdiri 2007 captions use the formats
    # ``CH4, specimen 7``, ``MB4, specimen 15`` — the old regex
    # ``Sample\\s+[A-Za-z0-9\\-]+`` matched none of these, leaving
    # samples = [] for the whole paper. The new pattern set
    # covers four common radiolarian-caption shapes:
    #
    #   1. ``Sample 12`` / ``Sample CH-4``  (legacy)
    #   2. ``CH4, MB4, GA7, RM3, ...``     (Boughdiri short codes)
    #   3. ``specimen 7``                  (Boughdiri long form)
    #   4. ``sample 14-2``                 (some Bandini plates)
    #
    # Each pattern is paired with a single-letter prefix that goes
    # into ``sample_id`` so the operator can tell which detector
    # fired (S_ legacy, B_ Boughdiri-style short code, R_ specimen,
    # N_ numeric-only).
    # Round 23 fix: the tuple type is ``tuple[re.Pattern[str], str]``
    # (compiled regex + sample-id prefix), not ``tuple[str, str]``.
    # The previous annotation was incorrect and tripped mypy.
    _SAMPLE_PATTERNS: tuple[tuple[_compat.re.Pattern[str], str], ...] = (
        # (compiled regex, sample-id prefix)
        (_compat.re.compile(r"Sample\s+([A-Za-z0-9][A-Za-z0-9\-]*)"), "S_"),
        # Boughdiri 2007-style short codes (CH4, MB4, GA7, RM3, etc.).
        # Round 21: extended prefix list to cover Bandini / Danelian /
        # other Mediterranean / Russian papers. The original 13 prefixes
        # (CH|MB|GA|RM|HK|JP|BS|TS|TR|SP|TK|DF|DP|MS|AS|RS) covered
        # Boughdiri; the additions cover:
        #   Al  — Bandini 2006 ("Al74_300" Greek locality codes)
        #   Mg  — Danelian 2006 ("Mg-100" Vocontian-Basin samples)
        #   Tr  — Tatric / Triassic / common 2-letter locality prefix
        #   Pl  — Polino / Polish / Plutonic papers
        #   BK  — Boughdiri Korbeek-Lo (less common but seen)
        #   OC  — Oceanic Core (IODP-style)
        #   WP  — West Pacific (deep-sea papers)
        #   CM  — Central Morocco / Mediterranean
        # The regex pattern uses three non-capturing tricks:
        #   1. ``(?<![A-Za-z0-9])`` — a NEGATIVE lookbehind so we
        #      don't match inside longer alphanumeric tokens. This
        #      replaces the leading ``\b`` which fails when the
        #      preceding char is itself alphanumeric (rare but seen
        #      in species names like ``NannAl74``).
        #   2. ``[-_]?\d{1,4}(?:[-_]\d{1,4})?`` — optionally a
        #      second ``-`` or ``_`` separated digit block, so
        #      Bandini's ``Al74_300`` (year_sample) matches fully
        #      rather than truncating to ``Al74``.
        #   3. ``(?!\d)`` — a NEGATIVE lookahead after the digit
        #      block so we don't truncate matches in the middle of
        #      longer digit runs.
        # Together these let us match ``Al74_300`` as a single
        # identifier (the full locality code + sample number).
        (
            _compat.re.compile(
                r"(?<![A-Za-z0-9])"
                r"(?:CH|MB|GA|RM|HK|JP|BS|TS|TR|SP|TK|DF|DP|MS|AS|RS|"
                r"Al|Mg|Tr|Pl|BK|OC|WP|CM)"
                r"[-_]?\d{1,4}(?:[-_]\d{1,4})?(?!\d)"
            ),
            "B_",
        ),
        # "specimen 7" / "specimen 15" — Boughdiri long form. The
        # sample_id embeds the full word so the operator sees
        # ``R_specimen_7`` (not just ``R_7``) and can distinguish
        # specimen numbers from any other numbered identifier.
        (_compat.re.compile(r"(specimen\s+\d{1,4})\b"), "R_"),
        # "sample 14-2" style (some Bandini captions)
        (
            _compat.re.compile(r"\bsample\s+(\d{1,4}[-/]?\d{0,4})\b", _compat.re.IGNORECASE),
            "N_",
        ),
        # Round 21: "Sample (12)" parenthesized form (rare but seen
        # in some Bandini captions). Tagged ``S_`` to fold into the
        # legacy sample bucket.
        #
        # Audit 2026-08-18: this pattern must come BEFORE the bare
        # ``\(\d{1,3}\)`` pattern below. The previous order fired the
        # bare-parenthesized detector first and emitted ``L_(12)``,
        # then the ``Sample\s+\(\d+\)`` detector dropped via the
        # legacy-to-legacy span dedup. Operator saw ``L_(12)`` with
        # no indication that this was actually a ``Sample (12)``
        # reference, losing semantic information. By ordering the
        # more-specific pattern first, the operator sees the more
        # informative ``S_Sample (12)`` (the bare ``L_`` pattern
        # still fires for genuinely-bare parenthesized numbers like
        # Bragin's ``(1) (2) (3)`` caption panel lists).
        (_compat.re.compile(r"Sample\s+\(\d+\)"), "S_"),
        # 2026-12-20 live-test fix (Ito 2021): the bare "(N)" pattern was
        # REMOVED. Panel labels like "(1) (2) (3)" in captions are panel
        # numbers, not samples; keeping the pattern minted L_(1)/L_(7)/L_(3)
        # sample rows on every Ito-style plate. Sample IDs now require an
        # explicit keyword (Sample / Loc. / ID- / Site / Hole) or a real
        # locality code.
        # Round 21: "pl. N" abbreviated plate reference — Bragin 2025
        # and other Russian / older papers. ``pl.`` is unambiguous in
        # plate captions. Tagged with prefix ``P_``.
        (_compat.re.compile(r"pl\.\s*(\d{1,2})\b"), "P_"),
    )
    for m in matches:
        text = m.caption_snippet or ""
        if not text or not m.paper_id:
            continue
        for pat, prefix in _SAMPLE_PATTERNS:
            for sm in pat.finditer(text):
                # group(1) is the captured id; fall back to group(0)
                # for patterns without a capture group (the Boughdiri
                # short-code pattern uses an alternation that doesn't
                # capture, so the whole match is the id).
                sid_raw = sm.group(1) if sm.lastindex else sm.group(0)
                sid_str = f"{prefix}{sid_raw}"
                # Audit 2026-08-18: span-overlap dedup against the helper
                # AND against any previously-recorded legacy span for the
                # same paper. Two spans ``[a, b)`` and ``[c, d)`` overlap
                # iff ``a < d and c < b``. The helper and the legacy
                # regex might normalise the same physical sample text
                # differently (e.g. helper strips ``ID-`` from
                # ``Sample ID-203`` → captures ``Sample ID-203`` span
                # but extracts ``"203"``; legacy captures ``Sample ID-203``
                # span and extracts ``"ID-203"``. Same span → dedup.
                # ``Sample 100A``: helper captures ``Sample 100`` span
                # (the ``\d{2,}`` branch stops at the trailing ``A``),
                # legacy captures ``Sample 100A`` span. Different spans
                # but they overlap → dedup. ``Sample (12)``: the
                # ``Sample\s+\(\d+\)`` pattern matches ``Sample (12)``
                # and the bare ``\(\d{1,3}\)` pattern matches ``(12)``
                # — both fire on the same physical sample. The first
                # one to fire inserts a record; the second is dropped
                # because its span overlaps the first's.
                legacy_start, legacy_end = sm.start(), sm.end()
                if any(
                    h_start < legacy_end and legacy_start < h_end
                    for h_paper, h_start, h_end in helper_spans
                    if h_paper == m.paper_id
                ):
                    continue
                # Audit 2026-08-18: dedupe across extractor prefixes.
                # The ``X_`` (extract_sample_ids helper) and ``S_``
                # (legacy regex) both match "Sample PR-SB28" — without
                # cross-prefix dedup the data package carried 2 records
                # per unique id, inflating the sample count. Compare
                # the raw value as a secondary key: if either the
                # helper or a previous regex already recorded this
                # sample value, skip the legacy hit. (Kept as a
                # backstop; the span check above is the primary dedup.)
                key = (m.paper_id, sid_str)
                if key in seen:
                    continue
                raw_key = (m.paper_id, sid_raw)
                if raw_key in raw_seen:
                    continue
                _gl2 = (
                    next(
                        (
                            g
                            for g in ((m.metadata or {}).get("geology_links") or [])
                            if isinstance(g, dict) and g.get("locality")
                        ),
                        None,
                    )
                    or {}
                )
                rec = _compat.SampleRecord(
                    sample_id=sid_str,
                    paper_id=m.paper_id,
                    figure_id=m.figure_id,
                    caption_panel_range=None,
                    locality_id=_compat._locality_id(_gl2, m.paper_id)
                    if _gl2.get("locality")
                    else None,
                    geology_context_id=_compat._geology_context_id(_gl2) if _gl2 else None,
                    evidence_text=text[:300],
                    page_index=(m.metadata or {}).get("page_index"),
                    confidence=0.5,
                )
                seen[key] = rec.model_dump()
                raw_seen.add(raw_key)
                # Register this legacy span so a subsequent legacy
                # pattern that overlaps (e.g. ``\(\d{1,3}\)`` vs
                # ``Sample\s+\(\d+\)`` both matching ``Sample (12)``)
                # is dropped. Mirrors the helper-span tracking above.
                helper_spans.add((m.paper_id, legacy_start, legacy_end))
    return list(seen.values())
