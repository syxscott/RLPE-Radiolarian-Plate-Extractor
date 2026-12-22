from __future__ import annotations

from .prompt_accessors import (  # noqa: F401
    PROMPT_REGISTRY_VERSION,
    _detect_caption_lang,
    get_prompt_registry,
    get_prompt_registry_version,
)
from .prompt_enrichment_data import ENRICHMENT_PROMPTS
from .prompt_geo_data import PLATE_GEO_PROMPTS
from .prompt_stage_data import (  # noqa: F401
    _CLASSIFY_PLATE_SYSTEM,
    _CRITIQUE_SYSTEM,
    _MATCH_PANEL_SYSTEM,
    _MATCH_PANEL_SYSTEM_VISUAL_ONLY,
    _PARSE_CAPTION_SYSTEM,
    _PARSE_CAPTION_SYSTEM_JA,
    _SEGMENT_PANELS_SYSTEM,
)

# ---------------------------------------------------------------------------
# Multi-modal geology extraction
# ---------------------------------------------------------------------------
#
# ``extract_geology()`` below sends a figure image + caption to the
# the LLM backend and asks for structured geology fields (lithology,
# formation, member, group, country, biozone, Ma range, coordinates).
# One system prompt per figure_type keeps each prompt ~150 tokens and
# focused on what to look for. The JSON contract is identical across
# all six prompts so downstream callers can treat the output uniformly.
#
# Range-chart vision extraction is NOT routed through ``extract_geology``;
# ``range_chart_extractor.extract_range_chart()`` keeps its richer per-
# species-range / section / biozone JSON shape (committed earlier in
# 720df73). This module deliberately complements, not replaces, that
# path — different figure types have different data shapes and forcing
# them into a single schema would lose information.

PROMPT_REGISTRY: dict[str, str] = {
    **PLATE_GEO_PROMPTS,
    "strat_column_geo": (
        "You are a geology assistant reading a stratigraphic column "
        "(columnar section, measured section). The figure shows layered "
        "rock units on a vertical axis. Extract TWO kinds of information:\n\n"
        "1. GLOBAL CONTEXT (one entry in ``geo``): formation / member / group "
        "names, overall age, and Ma range for the entire column.\n\n"
        "2. PER-LAYER (one entry per visible layer in ``layers``): "
        "the lithology, formation, member, age, and Ma range of each "
        "distinct layer visible in the column (from top to bottom).\n\n"
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings.
        "Do not invent or guess latitude / longitude from a locality "
        "or country name. Emit them as null unless the figure or "
        'caption explicitly states coordinates (e.g. "outcrop at '
        '44.0 N, -107.9 E" or a map graticule).\n\n'
        "Return strict JSON only, no markdown fences:\n\n"
        "{\n"
        '  "geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}],\n'
        '  "layers": [\n'
        "    {\n"
        '      "layer_index": int,\n'
        '      "y_top_normalized": float|null,\n'
        '      "y_base_normalized": float|null,\n'
        '      "lithology": str|null,\n'
        '      "formation": str|null,\n'
        '      "member": str|null,\n'
        '      "age": str|null,\n'
        '      "ma_top": float|null,\n'
        '      "ma_base": float|null,\n'
        '      "biozone": str|null,\n'
        '      "thickness_m": float|null,\n'
        '      "evidence": str|null,\n'
        '      "confidence": 0.0-1.0\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- ``y_top_normalized`` and ``y_base_normalized`` are floats 0.0–1.0, "
        "where 0.0 = top of the column and 1.0 = base. Estimate from the "
        "relative heights of layers as printed.\n"
        "- ``layer_index`` starts at 0 (topmost layer).\n"
        "- ``thickness_m`` is the estimated thickness in metres if printed on "
        "the figure; otherwise null.\n"
        "- Include all visible layers even if unlithified or poorly printed.\n"
        "- Output JSON only, no markdown fences.\n\n"
        # Phase 4A: few-shot example covering the strat_column contract.
        "Example (Phase 4A):\n"
        "Input image: Tall stratigraphic column (figure caption: 'Fig. 4. "
        "Composite measured section of the Sundance Fm. showing five "
        "lithostratigraphic units; total thickness 27 m; outcrop at Mt. "
        "Wilmot, Wyoming, USA.'). Three layers visible from top to bottom: "
        "(L0) thin grey-green shale, ~2 m, age 'Late Jurassic'; (L1) "
        "yellowish limestone bed, ~8 m, age 'Middle Jurassic (Bajocian)'; "
        "(L2) red sandstone, ~17 m, age 'Early Jurassic'.\n"
        "Output:\n"
        "{\n"
        '  "geo": [{\n'
        '    "age": "Middle Jurassic",\n'
        '    "chronostratigraphy": null,\n'
        '    "chronostratigraphy_rank": null,\n'
        '    "ma_top": 170.0,\n'
        '    "ma_base": 174.0,\n'
        '    "ma_mid": 172.0,\n'
        '    "formation": "Sundance Fm",\n'
        '    "member": null,\n'
        '    "group": null,\n'
        '    "lithology": "mixed shale/limestone/sandstone",\n'
        '    "locality": "Mt. Wilmot",\n'
        '    "country": "USA",\n'
        # Audit 2026-09-04 llm-4: do NOT teach the model to invent
        # coordinates from locality / country strings. The previous
        # few-shot emitted 44.0, -107.9 for "Mt. Wilmot, Wyoming"
        # — a fabrication the model then reproduced on every future
        # locality string, polluting Darwin Core exports. Coordinates
        # must be null unless the figure explicitly prints them.
        '    "latitude": null,\n'
        '    "longitude": null,\n'
        '    "biozone": null,\n'
        '    "confidence": 0.92\n'
        "  }],\n"
        '  "layers": [\n'
        '    {"layer_index": 0, "y_top_normalized": 0.0, '
        '"y_base_normalized": 0.08, "lithology": "shale", '
        '"formation": "Sundance Fm", "member": null, '
        '"age": "Late Jurassic", "ma_top": 163.0, "ma_base": 168.0, '
        '"biozone": null, "thickness_m": 2.0, '
        '"evidence": "greenish shale at top of column", '
        '"confidence": 0.88},\n'
        '    {"layer_index": 1, "y_top_normalized": 0.08, '
        '"y_base_normalized": 0.38, "lithology": "limestone", '
        '"formation": "Sundance Fm", "member": null, '
        '"age": "Middle Jurassic", "ma_top": 170.0, "ma_base": 174.0, '
        '"biozone": null, "thickness_m": 8.0, '
        '"evidence": "yellowish limestone middle bed", '
        '"confidence": 0.9},\n'
        '    {"layer_index": 2, "y_top_normalized": 0.38, '
        '"y_base_normalized": 1.0, "lithology": "sandstone", '
        '"formation": "Sundance Fm", "member": null, '
        '"age": "Early Jurassic", "ma_top": 174.0, "ma_base": 200.0, '
        '"biozone": null, "thickness_m": 17.0, '
        '"evidence": "red sandstone at base", '
        '"confidence": 0.85}\n'
        "  ]\n"
        "}\n\n"
        "Output MUST match the JSON schema exactly. See example below."
    ),
    "litholog_column_geo": (
        "You are a geology assistant reading a lithological log "
        "(litholog column). The figure is a vertical strip showing rock "
        "type patterns and brief annotations. Extract TWO kinds of "
        "information:\n\n"
        "1. GLOBAL CONTEXT (one entry in ``geo``): the overall formation, "
        "member, age, and Ma range visible in the column header or legend.\n\n"
        "2. PER-LAYER (one entry per visible layer in ``layers``): "
        "the lithology, age, formation, and Ma range of each layer "
        "(from top to bottom).\n\n"
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings.
        "Do not invent or guess latitude / longitude from a locality "
        "or country name. Emit them as null unless the figure or "
        "caption explicitly states coordinates.\n\n"
        "Return strict JSON only, no markdown fences:\n\n"
        "{\n"
        '  "geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}],\n'
        '  "layers": [\n'
        "    {\n"
        '      "layer_index": int,\n'
        '      "y_top_normalized": float|null,\n'
        '      "y_base_normalized": float|null,\n'
        '      "lithology": str|null,\n'
        '      "formation": str|null,\n'
        '      "member": str|null,\n'
        '      "age": str|null,\n'
        '      "ma_top": float|null,\n'
        '      "ma_base": float|null,\n'
        '      "biozone": str|null,\n'
        '      "thickness_m": float|null,\n'
        '      "evidence": str|null,\n'
        '      "confidence": 0.0-1.0\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- ``y_top_normalized`` and ``y_base_normalized`` are floats 0.0–1.0, "
        "where 0.0 = top and 1.0 = base of the column.\n"
        "- ``layer_index`` starts at 0 (topmost layer).\n"
        "- Include all visible lithology patterns even if unlabelled.\n"
        "- Output JSON only, no markdown fences.\n\n"
        # Phase 4A: few-shot example covering the litholog_column contract.
        "Example (Phase 4A):\n"
        "Input image: Narrow litholog column (figure caption: 'Fig. 7. "
        "Lithological log of borehole BH-12 from the Lombardy Basin, "
        "northern Italy; Pleistocene-Holocene fluvial sediments; total "
        "depth 35 m.'). Three layers visible: (L0) light brown clay, ~5 m; "
        "(L1) grey silt with sand lenses, ~12 m; (L2) coarse gravel with "
        "rounded pebbles, ~18 m.\n"
        "Output:\n"
        "{\n"
        '  "geo": [{\n'
        '    "age": "Pleistocene-Holocene",\n'
        '    "chronostratigraphy": null,\n'
        '    "chronostratigraphy_rank": null,\n'
        '    "ma_top": 0.0,\n'
        '    "ma_base": 2.58,\n'
        '    "ma_mid": 1.29,\n'
        '    "formation": null,\n'
        '    "member": null,\n'
        '    "group": null,\n'
        '    "lithology": "mixed clay/silt/gravel",\n'
        '    "locality": "Lombardy Basin",\n'
        '    "country": "Italy",\n'
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings — the previous few-shot
        # emitted 45.4, 9.5 for "Lombardy Basin, Italy", training
        # the model to fabricate DwC decimalLatitude.
        '    "latitude": null,\n'
        '    "longitude": null,\n'
        '    "biozone": null,\n'
        '    "confidence": 0.85\n'
        "  }],\n"
        '  "layers": [\n'
        '    {"layer_index": 0, "y_top_normalized": 0.0, '
        '"y_base_normalized": 0.14, "lithology": "clay", '
        '"formation": null, "member": null, '
        '"age": "Holocene", "ma_top": 0.0, "ma_base": 0.012, '
        '"biozone": null, "thickness_m": 5.0, '
        '"evidence": "light brown clay at top", '
        '"confidence": 0.82},\n'
        '    {"layer_index": 1, "y_top_normalized": 0.14, '
        '"y_base_normalized": 0.49, "lithology": "silt with sand lenses", '
        '"formation": null, "member": null, '
        '"age": "Late Pleistocene", "ma_top": 0.012, "ma_base": 0.13, '
        '"biozone": null, "thickness_m": 12.0, '
        '"evidence": "grey silt middle", '
        '"confidence": 0.80},\n'
        '    {"layer_index": 2, "y_top_normalized": 0.49, '
        '"y_base_normalized": 1.0, "lithology": "gravel", '
        '"formation": null, "member": null, '
        '"age": "Middle Pleistocene", "ma_top": 0.13, "ma_base": 0.78, '
        '"biozone": null, "thickness_m": 18.0, '
        '"evidence": "coarse gravel at base", '
        '"confidence": 0.78}\n'
        "  ]\n"
        "}\n\n"
        "Output MUST match the JSON schema exactly. See example below."
    ),
    "paleogeographic_map_geo": (
        "You are a geology assistant reading a paleogeographic map. The "
        "figure shows reconstructed continents at a specific geological age, "
        "and may contain labelled sampling localities (each labelled with a "
        "species name and/or number). Extract TWO kinds of information:\n\n"
        "1. GLOBAL CONTEXT (one entry in ``geo``): the overall map age, "
        "continent/plate names, and any formation/lithology/country visible "
        "in the map legend or labels.\n\n"
        "2. POINT LOCALITIES (one entry per labelled point in ``localities``): "
        "read EVERY labelled locality on the map — each has a label (number "
        "or symbol), a species name (Latin binomial), and coordinates "
        "(latitude/longitude or relative position). Also extract the age, "
        "formation, and lithology associated with each point if visible.\n\n"
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings — only emit coordinates that
        # are explicitly printed on the map (graticule, scale, or
        # explicit "X°N Y°E" label).
        "Do not invent or guess latitude / longitude from a country "
        'name ("filled circle in Italy" is NOT a coordinate). Emit '
        "coordinates as null unless they are explicitly printed on "
        "the map.\n\n"
        "Return strict JSON only, no markdown fences:\n\n"
        "{\n"
        '  "geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}],\n'
        '  "localities": [\n'
        "    {\n"
        '      "species": str|null,\n'
        '      "label": str|null,\n'
        '      "latitude": float|null,\n'
        '      "longitude": float|null,\n'
        '      "paleo_latitude": float|null,\n'
        '      "paleo_longitude": float|null,\n'
        '      "age": str|null,\n'
        '      "ma_top": float|null,\n'
        '      "ma_base": float|null,\n'
        '      "formation": str|null,\n'
        '      "lithology": str|null,\n'
        '      "biozone": str|null,\n'
        '      "evidence": str|null,\n'
        '      "confidence": 0.0-1.0\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- For ``localities``: read EVERY visible point label (1, 2, 3… or "
        "symbols). Include all species names even if partial or hand-written.\n"
        "- Coordinates: use any printed lat/lon. If only relative position is "
        "shown (e.g. dots on a continent outline), record ``latitude: null`` "
        "``longitude: null`` and note the appearance in ``evidence``.\n"
        "- ``age`` per locality overrides the global ``geo.age`` when different.\n"
        "- ``confidence`` per locality reflects how clearly the species name "
        "is legible (not the taxonomic correctness).\n"
        "- Output JSON only, no markdown fences.\n\n"
        # Phase 4A: few-shot example covering the paleogeographic_map contract.
        "Example (Phase 4A):\n"
        "Input image: Paleogeographic map showing the Late Cretaceous "
        "(Maastrichtian, ~70 Ma) reconstruction of the Western Tethys "
        "(caption: 'Fig. 9. Late Cretaceous paleogeographic map of the "
        "Western Tethys region with sampling localities (filled circles) "
        "of radiolarian-bearing sediments.'). Three labelled localities: "
        "(1) Italy, ~45.4 N, 12.0 E, species 'Cretaceous radiolarian sp. A'; "
        "(2) Tunisia, ~34.0 N, 9.0 E, species 'Pseudocrucella sp.'; "
        "(3) Spain, ~40.0 N, -3.0 E, no species label printed.\n"
        "Output:\n"
        "{\n"
        '  "geo": [{\n'
        '    "age": "Late Cretaceous",\n'
        '    "chronostratigraphy": null,\n'
        '    "chronostratigraphy_rank": null,\n'
        '    "ma_top": 66.0,\n'
        '    "ma_base": 72.0,\n'
        '    "ma_mid": 69.0,\n'
        '    "formation": null,\n'
        '    "member": null,\n'
        '    "group": null,\n'
        '    "lithology": "marine chalk/limestone",\n'
        '    "locality": "Western Tethys",\n'
        '    "country": null,\n'
        '    "latitude": null,\n'
        '    "longitude": null,\n'
        '    "biozone": null,\n'
        '    "confidence": 0.9\n'
        "  }],\n"
        '  "localities": [\n'
        # Audit 2026-09-04 llm-4: do NOT teach the model to invent
        # coordinates from country / locality strings. The previous
        # few-shot emitted 45.4/12.0 for "Italy", 34.0/9.0 for
        # "Tunisia", 40.0/-3.0 for "Spain" — training the model to
        # fabricate DwC decimalLatitude. Set to null unless the
        # figure explicitly prints coordinates.
        '    {"species": "Cretaceous radiolarian sp. A", "label": "1", '
        '"latitude": null, "longitude": null, '
        '"paleo_latitude": null, "paleo_longitude": null, '
        '"age": "Late Cretaceous", "ma_top": 66.0, "ma_base": 72.0, '
        '"formation": null, "lithology": null, "biozone": null, '
        '"evidence": "filled circle in Italy, label 1", '
        '"confidence": 0.78},\n'
        '    {"species": "Pseudocrucella sp.", "label": "2", '
        '"latitude": null, "longitude": null, '
        '"paleo_latitude": null, "paleo_longitude": null, '
        '"age": "Late Cretaceous", "ma_top": 66.0, "ma_base": 72.0, '
        '"formation": null, "lithology": null, "biozone": null, '
        '"evidence": "filled circle in Tunisia, label 2", '
        '"confidence": 0.82},\n'
        '    {"species": null, "label": "3", '
        '"latitude": null, "longitude": null, '
        '"paleo_latitude": null, "paleo_longitude": null, '
        '"age": null, "ma_top": null, "ma_base": null, '
        '"formation": null, "lithology": null, "biozone": null, '
        '"evidence": "filled circle in Spain, label 3, no species", '
        '"confidence": 0.5}\n'
        "  ]\n"
        "}\n\n"
        "Output MUST match the JSON schema exactly. See example below."
    ),
    **ENRICHMENT_PROMPTS,
}
