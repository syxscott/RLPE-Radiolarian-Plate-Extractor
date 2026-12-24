"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine_enrichment import Any, Image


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
    from .engine_enrichment import _compat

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
        res = self._infer_vision(system_prompt, user_prompt, plate_image, extra_image=chosen_image)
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
    from .engine_enrichment import _compat

    try:
        if image.width < 32 or image.height < 32:
            return []
    except (AttributeError, TypeError):
        return []

    system_prompt = _compat.PROMPT_REGISTRY["multi_plate_enrich"]
    constraint = f" This image is plate '{expected_plate_label}'." if expected_plate_label else ""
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
