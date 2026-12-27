"""Extraction helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

import math
import time
from typing import Any

from . import _compat

_RANGE_CHART_SYSTEM_PROMPT = """You are an expert in radiolarian biostratigraphy reading a stratigraphic range chart (also called a species distribution chart).

The chart shows measured sections on the vertical axis (top = young / Triassic, bottom = old / Permian) and species on the horizontal axis. Each species has a vertical line/bar showing its range across one or more sections.

Extract every piece of geological information visible in the chart as strict JSON with these fields:

{
  "sections": [
    {
      "name": "Pingdingshan" or "Majiashan" etc. (string),
      "age_range": "Late Permian (Late Changhsingian) – Early Triassic" (string),
      "formations": ["Talung Formation", "Yinkeng Formation"] (array of strings),
      "formation_thickness_m": "Talung: ~9 m; Yinkeng: 2 m" (string, free text),
      "coordinates": "31°N, 117°E" or "Not visible in chart" (string)
    }
  ],
  "species_ranges": [
    {
      "species": "Neoalbaillella optima" (string, full Latin binomial),
      "section": "Pingdingshan" (string, must match a section.name),
      "range_top": "Bed 9 (Yinkeng Fm base)" (string, the YOUNG/upper limit),
      "range_base": "Bed 7 (top Talung Fm)" (string, the OLD/lower limit),
      "range_top_ma": 251.9 (number, optional — if the chart has a Ma
        axis and you can read the top boundary, give the Ma here;
        null/omit when no Ma axis or unreadable),
      "range_base_ma": 252.5 (number, optional — old/lower limit in Ma,
        null/omit when no Ma axis or unreadable),
      "biozone": "N. optima Zone (latest Changhsingian)" (string, optional),
      "confidence": 0.0-1.0 reflecting your certainty in THIS ROW specifically
        (species identity + chart position). Distinct from the chart-wide
        "confidence" below.
    }
  ],
  "biozones": [
    {
      "name": "Neoalbaillella optima Zone" (string),
      "age": "Latest Changhsingian (Late Permian)" (string),
      "thickness_m": "Pingdingshan: ~3 m" (string),
      "zone_type": "range" (string, optional — one of
        "range" / "concurrent range" / "interval" / "assemblage";
        pick the closest match to the chart label, or null if unclear),
      "zone_authority": "Ishiga & Imoto" (string, optional — the
        surname(s) of the author(s) who first defined the zone, e.g.
        "Ishiga & Imoto", "Sanfilippo & Nigrini", "Riedel"; only
        emit when the chart label or legend explicitly names the
        defining authority; null if unclear),
      "zone_publication_year": 1982 (int, optional — 4-digit year
        of the original defining publication; matches the
        ``zone_authority``; null if no authority was named or the
        year is not visible in the chart)
    }
  ],
  "other_fossils": [
    "Ammonoid: Pleuronodoceras sp. (Pingdingshan, bed 9, Yinkeng Fm)" (free text entries)
  ],
  "confidence": 0.0-1.0 reflecting your certainty in the extraction overall
}

Chart layout VARIANTS — adapt, do not refuse:
- The classic layout has measured sections on one axis and species on
  the other (examples above use sections on the vertical axis).
- SIMPLER RANGE TABLES list species as ROWS and geological time units
  (stages/epochs) as COLUMNS, with a mark/range bar per row. For these:
  emit one species_ranges entry per species row; set "section" to
  "whole chart"; describe range_top/range_base with the stage or epoch
  labels you can read (e.g. range_top="Carnian", range_base="Ladinian");
  omit bed numbers that the chart does not show.
- If NO species names are legible, return empty species_ranges — never
  invent names.

Rules:
- Read the species names carefully — chart text is often small and OCR can
  produce slight misreads (e.g. "Pteruridonrceras" should be corrected
  to the real ammonoid genus if the chart is clearly showing Pleuronodoceras).
- Only extract what you can READ from the chart. Do not invent.
- If a species appears in multiple sections, emit one entry per section.
- Preserve bed/level numbers exactly as printed.
- Return JSON only, no markdown fences, no commentary."""


def _parse_range_chart_raw_text(
    raw_text: str,
    *,
    result: _compat.RangeChartResult,
    paper_id: str,
    figure_id: str,
) -> _compat.RangeChartResult:
    result.raw_response = raw_text
    try:
        parsed = _compat._safe_json_loads(raw_text)
    except ValueError as exc:
        _compat.logger.warning(
            "range_chart JSON parse failed for %s/%s: %s", paper_id, figure_id, exc
        )
        # M21 (audit 2026-08-01): mark parse failures as status="error".
        result.status = "error"
        result.error_type = "JSONParseError"
        result.error = f"JSON parse error: {exc}"
        result.error_message = f"ValueError: {exc}"
        return result

    return _compat._parse_extraction_response(
        parsed=parsed, paper_id=paper_id, figure_id=figure_id, base_result=result
    )


def extract_range_chart(
    *,
    paper_id: str,
    figure_id: str,
    caption: str,
    image_path: str,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    timeout_sec: int = 120,
    max_tokens: int = 16384,
    max_tokens_cap: int = 32768,
    max_retries: int = 2,
    backend: Any | None = None,
) -> _compat.RangeChartResult:
    """Extract geological info from a stratigraphic range chart image.

    Returns a RangeChartResult (empty lists + confidence 0.0 on error;
    never raises). ``error_type`` classifies failures. Retries transient
    HTTP/transport errors, and escalates max_tokens once when the model
    exhausts the budget inside thinking (stop_reason=max_tokens, no text).
    """
    import base64
    import mimetypes

    result = _compat.RangeChartResult(
        figure_id=figure_id,
        paper_id=paper_id,
        image_path=image_path,
        caption=caption or "",
    )

    try:
        with open(image_path, "rb") as f:
            img_bytes = f.read()
    except OSError as exc:
        _compat.logger.warning("range_chart: cannot open %s: %s", image_path, exc)
        # M21 (audit 2026-08-01): previously this returned a
        # ``status="ok"`` empty result — indistinguishable from
        # "API said no data here". Mark as error and surface the
        # exception class + message so callers can distinguish
        # transport failures from genuine empty extractions.
        result.status = "error"
        result.error = f"OSError: cannot open {image_path}: {exc}"
        result.error_message = f"OSError: {exc}"
        return result

    mime, _ = mimetypes.guess_type(image_path)
    if mime is None:
        mime = "image/png"
    img_b64 = base64.b64encode(img_bytes).decode("ascii")

    user_prompt = (
        f"Paper: {paper_id}\nFigure: {figure_id}\n\nCaption:\n{caption or '(no caption)'}\n\n"
        "Extract the geological information as the strict JSON contract."
    )

    if backend is not None:
        from PIL import Image

        try:
            with Image.open(image_path) as image:
                extracted = backend.infer_panel(
                    panel_image=image,
                    caption_text=caption or "",
                    ocr_labels=[],
                    system_prompt=_RANGE_CHART_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                )
        except Exception as exc:
            result.status = "error"
            result.error_type = type(exc).__name__
            result.error = str(exc)
            result.error_message = f"{type(exc).__name__}: {exc}"
            return result

        raw_text = str(extracted.get("raw_text") or "")
        if extracted.get("fallback_used") or extracted.get("multimodal_degraded"):
            result.status = "error"
            result.error_type = "LocalBackendDegraded"
            result.error = "local range-chart backend fell back or degraded"
            result.error_message = result.error
            return result
        if not raw_text.strip():
            result.status = "error"
            result.error_type = "EmptyLocalResponse"
            result.error = "local range-chart backend returned empty text"
            result.error_message = result.error
            return result
        return _parse_range_chart_raw_text(
            raw_text,
            result=result,
            paper_id=paper_id,
            figure_id=figure_id,
        )

    _rt_max_tokens = max(1024, int(max_tokens or 16384))
    _rt_hard_cap = max(_rt_max_tokens, int(max_tokens_cap or 32768))
    _rt_attempts_left = max(0, int(max_retries or 0))
    _rt_escalated = False
    _rt_url = f"{base_url.rstrip('/')}/v1/messages"
    _rt_headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: dict[str, Any] | None = None
    raw_text = ""

    while True:
        _http_status: int | None = None
        _http_snippet = ""
        payload = None
        try:
            # Audit H4: use ``with`` so the response is closed even if a
            # non-RequestException (e.g. MemoryError, urllib3 internal
            # error) escapes ``requests.post``.
            with _compat.requests.post(
                _rt_url,
                headers=_rt_headers,
                json={
                    "model": model,
                    "max_tokens": _rt_max_tokens,
                    "system": _compat._RANGE_CHART_SYSTEM_PROMPT,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mime,
                                        "data": img_b64,
                                    },
                                },
                                {"type": "text", "text": user_prompt},
                            ],
                        }
                    ],
                },
                timeout=timeout_sec,
            ) as _resp:
                resp = _resp
                if resp.status_code != 200:
                    _http_status = int(resp.status_code)
                    try:
                        _http_snippet = resp.text[:200]
                    except Exception:
                        _http_snippet = ""
                else:
                    try:
                        payload = resp.json()
                    except ValueError as exc:
                        result.status = "error"
                        result.error_type = "JSONDecodeError"
                        result.error = f"JSON decode error: {exc}"
                        result.error_message = f"ValueError: {exc}"
                        return result
        except _compat.requests.RequestException as exc:
            if _rt_attempts_left > 0:
                _rt_attempts_left -= 1
                _rt_wait = min(2.0, 0.5 * (2 ** (1 - _rt_attempts_left)))
                _compat.logger.warning(
                    "range_chart API call failed for %s/%s (%s); retrying in %.1fs",
                    paper_id,
                    figure_id,
                    exc,
                    _rt_wait,
                )
                time.sleep(_rt_wait)
                continue
            _compat.logger.warning(
                "range_chart API call failed for %s/%s: %s", paper_id, figure_id, exc
            )
            result.status = "error"
            exc_cls = exc.__class__.__name__
            result.error_type = exc_cls
            result.error = str(exc)
            result.error_message = f"{exc_cls}: {exc}"
            return result
        finally:
            resp = None

        if payload is None:
            # Non-200 HTTP response.
            if (_http_status == 429 or (_http_status or 0) >= 500) and _rt_attempts_left > 0:
                _rt_attempts_left -= 1
                _rt_wait = min(2.0, 0.5 * (2 ** (1 - _rt_attempts_left)))
                _compat.logger.warning(
                    "range_chart API returned %s for %s/%s; retrying in %.1fs",
                    _http_status,
                    paper_id,
                    figure_id,
                    _rt_wait,
                )
                time.sleep(_rt_wait)
                continue
            _compat.logger.warning(
                "range_chart API returned %s for %s/%s: %s",
                _http_status,
                paper_id,
                figure_id,
                _http_snippet,
            )
            result.status = "error"
            result.error_type = f"HTTP{_http_status}"
            result.error = f"HTTP {_http_status}: {_http_snippet}"
            result.error_message = f"HTTPError: status={_http_status}"
            return result

        raw_text = ""
        for _c in payload.get("content", []) or []:
            if not isinstance(_c, dict):
                continue
            if _c.get("type") == "text":
                _candidate = _c.get("text", "") or ""
                if _candidate.strip():
                    raw_text = _candidate
                    break
        _stop_reason = payload.get("stop_reason")
        if not raw_text.strip() and _stop_reason == "max_tokens":
            # 2026-12-20 (A1): adaptive-thinking models can burn the whole
            # max_tokens budget inside thinking and return no text block.
            # Escalate once (doubling) instead of surfacing the misleading
            # "JSON parse error: empty text".
            if not _rt_escalated and _rt_max_tokens < _rt_hard_cap:
                _rt_new_max = min(_rt_hard_cap, max(_rt_max_tokens * 2, _rt_max_tokens + 8192))
                _compat.logger.warning(
                    "range_chart hit thinking-only max_tokens stop for %s/%s; "
                    "retrying once with max_tokens=%d",
                    paper_id,
                    figure_id,
                    _rt_new_max,
                )
                _rt_max_tokens = _rt_new_max
                _rt_escalated = True
                continue
            result.raw_response = ""
            result.status = "error"
            result.error_type = "ThinkingTruncated"
            result.error = "ThinkingTruncated: LLM output exhausted max_tokens inside thinking"
            result.error_message = (
                f"ThinkingTruncated: no text block (stop_reason=max_tokens, "
                f"max_tokens={_rt_max_tokens})"
            )
            return result
        break

    return _parse_range_chart_raw_text(
        raw_text,
        result=result,
        paper_id=paper_id,
        figure_id=figure_id,
    )


def _coerce_formation_list(value: Any) -> list[str]:
    """Coerce the LLM's ``formations`` field into a list of unit names.

    2026-10-21 (B9): the field is documented as an array of strings
    (``["Talung Formation", "Yinkeng Formation"]``), but the flash
    models sometimes emit a single string instead
    (``"Talung Formation, Yinkeng Formation"``). The old
    ``list(sec.get("formations") or [])`` then exploded that string
    into one-character entries (``["T", "a", "l", ...]``), which the
    geology exporter later joined into nonsense.

    Type dispatch: a string goes through the string path (split on the
    usual list separators), a list is taken item by item.
    """
    if value is None:
        return []
    if isinstance(value, str):
        parts = [p.strip() for p in _compat.re.split(r"[,;\n]", value)]
        return [p for p in parts if p]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    text = str(value).strip()
    return [text] if text else []


def _parse_extraction_response(
    *,
    parsed: dict[str, Any],
    paper_id: str,
    figure_id: str,
    base_result: _compat.RangeChartResult | None = None,
) -> _compat.RangeChartResult:
    """Populate ``RangeChartResult`` fields from the parsed JSON dict.

    Phase 62 Plan 5 (Bug 5.7): each ``SpeciesRange`` now carries its
    own ``confidence`` field (the LLM's per-row certainty), distinct
    from the chart-wide ``result.confidence``. When the JSON omits
    the per-row value, the species inherits the chart-wide value
    (backward-compat fallback).

    Extracted from ``extract_range_chart`` so tests can drive the
    JSON → dataclass conversion without making a real API call.
    """
    result = base_result or _compat.RangeChartResult(figure_id=figure_id, paper_id=paper_id)
    # 2026-09-12: key-alias normalisation — flash models sometimes emit
    # "species"/"ranges"/"species_list" instead of "species_ranges".
    if not parsed.get("species_ranges"):
        for alias in ("species", "ranges", "species_list"):
            if parsed.get(alias):
                parsed["species_ranges"] = parsed[alias]
                break
    if not parsed.get("sections"):
        for alias in ("columns", "measured_sections"):
            if parsed.get(alias):
                parsed["sections"] = parsed[alias]
                break
    for sec in parsed.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        result.sections.append(
            _compat.RangeChartSection(
                name=str(sec.get("name", "")),
                age_range=str(sec.get("age_range", "")),
                formations=_compat._coerce_formation_list(sec.get("formations")),
                formation_thickness_m=str(sec.get("formation_thickness_m", "")),
                coordinates=str(sec.get("coordinates", "")),
            )
        )
    # Phase 62 Plan 5 (Bug 5.7) + audit 2026-12-14 (P2-2): the chart-wide
    # confidence is parsed BEFORE the per-species loop so a row that omits
    # its own value can inherit it here. The previous shape stored 0.0 for
    # "the JSON omitted this field" and then promoted every 0.0 to the
    # chart-wide value, which made "the model explicitly said 0.0 for this
    # row" indistinguishable from "the model said nothing". A row the model
    # flagged as uncertain was therefore promoted to the chart's high
    # confidence and then passed downstream confidence filters as if it were
    # well supported — the opposite of what the model asked for.
    try:
        result.confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        result.confidence = 0.0
    # M21: clamp confidence into [0.0, 1.0]. The LLM occasionally emits NaN,
    # Inf, or out-of-range floats (e.g. 1.5 or -0.1); downstream sort/display
    # code then does the wrong thing (NaN sort order is undefined, 1.5 breaks
    # colour-bar binning). Non-finite values become 0.0, the rest are clipped.
    if not math.isfinite(result.confidence):
        result.confidence = 0.0
    result.confidence = max(0.0, min(1.0, result.confidence))
    for sp in parsed.get("species_ranges") or []:
        if not isinstance(sp, dict):
            continue
        # Per-row certainty. ``None`` means the JSON omitted the field (or
        # gave something unparsable) and only then is the chart-wide value
        # inherited; an explicit 0.0 from the model is kept as 0.0.
        raw_sp = sp.get("confidence")
        if raw_sp is None:
            raw_sp_conf = result.confidence
        else:
            try:
                raw_sp_conf = float(raw_sp)
            except (TypeError, ValueError):
                raw_sp_conf = result.confidence
            else:
                if not math.isfinite(raw_sp_conf):
                    raw_sp_conf = 0.0
                raw_sp_conf = max(0.0, min(1.0, raw_sp_conf))
        # Phase 3E audit 2026-08-19 (Bug M-11): numeric Ma bounds
        # parsed from the JSON's ``range_top_ma`` / ``range_base_ma``
        # fields. These default to ``None`` when the chart has no Ma
        # axis, the model omitted the field, or the value is not
        # finite. We do NOT silently derive Ma from bed numbers —
        # "Bed 9" without a section-specific legend is unreadable,
        # and pretending otherwise would corrupt the biostratigraphy
        # column on the Web UI / xlsx export.
        try:
            raw_top_ma = sp.get("range_top_ma")
            raw_top_ma = float(raw_top_ma) if raw_top_ma is not None else None
            if raw_top_ma is not None and not math.isfinite(raw_top_ma):
                raw_top_ma = None
        except (TypeError, ValueError):
            raw_top_ma = None
        try:
            raw_base_ma = sp.get("range_base_ma")
            raw_base_ma = float(raw_base_ma) if raw_base_ma is not None else None
            if raw_base_ma is not None and not math.isfinite(raw_base_ma):
                raw_base_ma = None
        except (TypeError, ValueError):
            raw_base_ma = None
        # Ma ages increase into the past: the top of a range must be
        # younger than or equal to its base. Discard an inverted pair
        # rather than publishing a negative-duration interval.
        if raw_top_ma is not None and raw_base_ma is not None and raw_top_ma > raw_base_ma:
            _compat.logger.warning(
                "range_chart %s/%s: inverted Ma bounds for %r "
                "(top=%s, base=%s); dropping numeric interval",
                paper_id,
                figure_id,
                sp.get("species", ""),
                raw_top_ma,
                raw_base_ma,
            )
            raw_top_ma = raw_base_ma = None
        result.species_ranges.append(
            _compat.SpeciesRange(
                species=str(sp.get("species", "")),
                section=str(sp.get("section", "")),
                range_top=str(sp.get("range_top", "")),
                range_base=str(sp.get("range_base", "")),
                range_top_ma=raw_top_ma,
                range_base_ma=raw_base_ma,
                biozone=str(sp.get("biozone", "")),
                confidence=raw_sp_conf,
            )
        )
    for bz in parsed.get("biozones") or []:
        if not isinstance(bz, dict):
            continue
        # Phase 3E audit 2026-08-19 (Bug M-10): parse the optional
        # ``zone_type`` from the JSON. Accepted values mirror the
        # standard ICS / Salvador biozone typology: "range",
        # "concurrent range", "interval", "assemblage". Any other
        # value is stored verbatim (forward compat) so unusual
        # labels from an LLM are not silently dropped. ``None`` when
        # the JSON omitted the field — downstream code can then fall
        # back to parsing the ``name`` suffix.
        zt_raw = bz.get("zone_type")
        if isinstance(zt_raw, str) and zt_raw.strip():
            zone_type = zt_raw.strip()
        else:
            zone_type = None
        # Phase 6D audit 2026-08-19 NIT-2: parse the optional
        # ``zone_authority`` and ``zone_publication_year``. Both
        # fields default to ``None`` when omitted / non-string /
        # non-integer. The year is clamped to a 4-digit positive
        # int (1700-2100) to defend against LLM hallucinations like
        # 198 (truncated), 0, or 99999 that would otherwise reach
        # the GBIF / Darwin Core export.
        za_raw = bz.get("zone_authority")
        if isinstance(za_raw, str) and za_raw.strip():
            zone_authority: str | None = za_raw.strip()
        else:
            zone_authority = None
        zy_raw = bz.get("zone_publication_year")
        zone_publication_year: int | None = None
        if zy_raw is not None:
            try:
                zy_int = int(zy_raw)
                if 1700 <= zy_int <= 2100:
                    zone_publication_year = zy_int
            except (TypeError, ValueError):
                zone_publication_year = None
        result.biozones.append(
            _compat.BiozoneRecord(
                name=str(bz.get("name", "")),
                age=str(bz.get("age", "")),
                thickness_m=str(bz.get("thickness_m", "")),
                zone_type=zone_type,
                zone_authority=zone_authority,
                zone_publication_year=zone_publication_year,
            )
        )
    of = parsed.get("other_fossils") or []
    if isinstance(of, list):
        result.other_fossils = [str(x) for x in of if str(x).strip()]
    # Per-row confidences were already resolved and clamped in the
    # species_ranges loop above; nothing left to promote here.

    _compat.logger.info(
        "range_chart %s/%s: %d sections, %d species_ranges, %d biozones, conf=%.2f",
        paper_id,
        figure_id,
        len(result.sections),
        len(result.species_ranges),
        len(result.biozones),
        result.confidence,
    )
    return result
