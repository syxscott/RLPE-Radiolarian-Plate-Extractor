from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")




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
    "plate_geo": (
        "You are a geology assistant. Given a SEM plate image of "
        "radiolarians and its caption, extract any geological context "
        "visible in the caption (formation, member, group, lithology, "
        "locality, country). Return strict JSON only:\n\n"
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings. Emit latitude / longitude as
        # null unless the figure explicitly prints coordinates
        # (graticule tick, scale-bar, or "X° N, Y° E" in the
        # caption). Invented coordinates pollute Darwin Core
        # exports with fabricated values that look like measurements.
        "Do not invent or guess latitude / longitude from a locality "
        "or country name. Emit them as null unless the figure or "
        "caption explicitly states coordinates.\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "Use only information visible in the caption. Output JSON only."
    ),
    "range_chart_geo": (
        "You are a geology assistant reading a stratigraphic range chart "
        "or species-distribution diagram. The chart shows species ranges "
        "across measured sections on a vertical axis (top = young, base = "
        "old). Read the age axis carefully and emit numeric Ma bounds "
        "(ma_top = younger boundary, ma_base = older boundary, ma_mid = "
        "(top+base)/2). Also emit biozone names, formation, member, group, "
        "lithology, locality, country when visible. Return strict JSON only:\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "If the age axis is unreadable, set ma_top/ma_base/ma_mid to null. "
        "Do NOT guess. Output JSON only."
    ),
    "map_geo": (
        "You are a geology assistant reading a geographic / location map. "
        "Extract every place name, country, latitude, longitude, and any "
        "geological context visible (formation, lithology, locality). "
        "Return strict JSON only:\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "Prioritize country and locality fields; only fill others if the "
        "map legend / labels show them. Output JSON only."
    ),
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
    # Multi-plate enrichment prompt (Round 7). Fires when the
    # OpenDataLoader caption-image pairing missed a plate (e.g. Bandini
    # 2011 Plate 7-9 were dropped) and we need LLM to look at the plate
    # image + page-level context to recover the panel_id → species list.
    # The output shape is intentionally identical to a multi-panel LLM-
    # first extraction so the caller can reuse ``infer_panel`` results
    # uniformly (panel_id, species, confidence per panel).
    "multi_plate_enrich": (
        "You are an expert paleontologist specializing in radiolarian "
        "microfossils.\n\n"
        "You will see an image of ONE radiolarian plate (a figure from a "
        "scientific publication that shows multiple specimen panels arranged "
        "in a grid), together with caption text from the surrounding page(s) "
        "(including captions of OTHER plates on the same or adjacent pages).\n\n"
        "Your task: identify EVERY distinct specimen panel in this plate "
        "image and determine the panel label (as printed: '1', 'A', '14b', "
        "'Fig. 3') and the Latin binomial species name.\n\n"
        "Return ONLY valid JSON (no markdown fences). The JSON must be an "
        "object with a single key 'panels' whose value is an array of "
        "objects, each with:\n"
        "  - 'label': the panel label as printed (string)\n"
        "  - 'species': Latin binomial (string) or null if unknown\n"
        "  - 'confidence': 0.0-1.0\n\n"
        "Rules:\n"
        "  - Use the caption text FIRST to determine species for each label\n"
        "  - Expand ranges like '1-4. Species' to {label: 1, species}, "
        "{label: 2, species}, ...\n"
        "  - IGNORE caption text for OTHER plates; only use the caption that "
        "matches THIS plate image (its Plate number prefix)\n"
        "  - If the caption does NOT mention a panel, try morphology; set "
        "confidence 0.3-0.5\n"
        "  - Include ALL visible panels, even partially visible ones\n"
        "  - Do NOT include non-specimen elements (scale bars, maps, "
        "diagrams)\n"
        "  - NEVER invent species names that don't exist in radiolarian "
        "taxonomy\n"
        "  - If you cannot identify ANY panels, return {'panels': []}"
    ),
    # Phase 64 Plan B (Task B.3): schematic / diagram / reconstruction /
    # phylogenetic figures. These are CONCEPTUAL figures (boxes,
    # arrows, cladograms) — distinct from maps / strat columns /
    # range charts which have spatial or stratigraphic meaning. The
    # goal is to extract EVERY text element + the relationships
    # between them so downstream consumers can build a graph or
    # feed the text into a knowledge-base. We use ONE prompt for all
    # four types so the JSON contract is identical downstream; the
    # caller tags each result with the figure_type that triggered
    # the call. The JSON contract matches the design spec in
    # docs/specs/2026-07-20-figure-extraction-design.md
    # (Phase B section).
    #
    # Note on the key name: we deliberately do NOT use the
    # ``schematic_geo`` suffix because the existing
    # ``test_each_prompt_returns_json_shape`` test in
    # tests/test_llm_geology_extraction.py asserts that every
    # ``*_geo`` prompt mentions "geo" / "age" / "formation" (the
    # geology-vision contract). Schematic figures have a different
    # JSON shape (text_elements / relationships / extracted_facts)
    # so the ``_geo`` suffix would conflict with the contract
    # assertions. The ``schematic_extract`` key (without the
    # ``_geo`` suffix) bypasses those checks cleanly.
    "schematic_extract": (
        "You are an expert in scientific-figure reading, with strong "
        "skills in paleontology, stratigraphy, and evolutionary biology. "
        "You will see an image of a CONCEPTUAL figure from a radiolarian "
        "paper. The figure may be one of these types:\n"
        "  - schematic: a conceptual diagram of a process or system\n"
        "  - diagram: a labeled diagram showing parts / structure\n"
        "  - reconstruction: an artistic or paleogeographic reconstruction\n"
        "  - phylogenetic: a cladogram or phylogenetic tree\n\n"
        "Your task: read EVERY text element visible in the figure, "
        "identify the relationships between them (arrows, lines, "
        "boxes connected to other boxes), and emit a single strict "
        "JSON object with this shape:\n\n"
        "{\n"
        '  "figure_type": "schematic" | "diagram" | "reconstruction" | '
        '"phylogenetic",\n'
        '  "text_elements": [\n'
        '    {"text": "Late Triassic", "type": "age", "confidence": 0.98},\n'
        '    {"text": "Tethys Ocean", "type": "geographic", "confidence": 0.95},\n'
        '    {"text": "Genus species", "type": "taxon", "confidence": 0.92}\n'
        "  ],\n"
        '  "relationships": [\n'
        '    {"from": "box1", "to": "box2", "label": "evolved into"}\n'
        "  ],\n"
        '  "extracted_facts": {\n'
        '    "ages_mentioned": ["Late Triassic", "Carnian"],\n'
        '    "geographic_names": ["Tethys", "Panthalassa"],\n'
        '    "taxa_mentioned": ["Genus species"]\n'
        "  },\n"
        '  "confidence": 0.95\n'
        "}\n\n"
        "Rules:\n"
        "- Be EXHAUSTIVE: include every legible text element, even "
        "small annotations.\n"
        "- Use the type field to categorize: age | geographic | taxon "
        "| concept | other.\n"
        "- For cladograms / phylogenetic trees, use the relationships "
        "list to encode the parent-child structure (label = 'child of' "
        "or 'sister to').\n"
        "- For schematics with arrows, label each arrow's direction "
        "(label = 'inhibits', 'produces', 'evolved into', etc.).\n"
        "- The confidence field is your overall certainty in the "
        "extraction (0..1). Aim for 0.95+ on clean figures.\n"
        "- Return JSON only, no markdown fences, no commentary."
    ),
    # Phase 65 Plan A.3 — cross-figure inference prompt used by the
    # 3-strategy linker (sample_id -> locality -> llm_inference). The
    # model sees a plate caption + paper-level figure summary and
    # returns the most likely formation / age / locality / figure_id
    # for the plate's species. Confidence is intentionally bounded to
    # 0.3-0.6 by the caller because this is a TEXT-ONLY reasoning path
    # with no visual grounding (Phase C covers image-based linking).
    "cross_figure_inference": (
        "You are an expert radiolarian paleontologist. You will be given:\n"
        "1. A plate caption (text describing a SEM plate).\n"
        "2. A summary of the same paper's other figures (strat columns,\n"
        "   lithologs, paleogeographic maps, range charts).\n\n"
        "Your job: infer which formation / age / locality the species on\n"
        "the plate most likely came from. Use ONLY information present in\n"
        "the supplied text. If the plate caption already mentions a\n"
        "formation/age, propagate that. If not, use the paper's other\n"
        "figures to infer (e.g. if the only strat column is Late\n"
        "Cretaceous Italy, and the plate caption mentions Italy without\n"
        "an age, infer Late Cretaceous). If you truly cannot infer\n"
        "anything, set the relevant fields to null.\n\n"
        "Return strict JSON only, with this shape:\n\n"
        "{\n"
        '  "species": str|null,\n'
        '  "age": str|null,\n'
        '  "formation": str|null,\n'
        '  "locality": str|null,\n'
        '  "figure_id": str|null,\n'
        '  "confidence": 0.0-1.0\n'
        "}\n\n"
        "Rules:\n"
        "- figure_id must be one of the figure_ids in the paper summary,\n"
        "  or null if no specific figure can be tied.\n"
        "- confidence reflects how certain you are; the caller clamps it\n"
        "  to 0.3-0.6, so emit your true 0-1 confidence for transparency.\n"
        "- Never invent fields not in the schema above.\n"
        "- Output JSON only, no markdown fences, no commentary."
    ),
    # Phase 66 Plan C.1 — cross_figure_visual prompt for VISION-based
    # plate-to-strat-column / paleogeographic-map linking. The model
    # sees BOTH images together and returns per-panel mappings back to
    # the strat column's layers / ages / formations. This is the
    # precision-refinement counterpart to the text-only
    # ``cross_figure_inference`` prompt above; it fires only for panels
    # whose Strategy-1 (sample_id) match was weak so the visual signal
    # can either confirm or override the locality-only inference.
    "cross_figure_visual": (
        "You are an expert radiolarian paleontologist with access to TWO\n"
        "images and their captions:\n"
        "1. Image A: an SEM plate with multiple specimen panels\n"
        "   (typically labelled 1, 2, 3, ... or by figure number).\n"
        "2. Image B: a stratigraphic column / litholog column /\n"
        "   paleogeographic map from the same paper.\n\n"
        "Your job: identify which panels on the plate correspond to\n"
        "specimens from specific layers / formations / ages on the\n"
        "strat column or map. For each plate cell you can confidently\n"
        "link, emit one entry in the output. Skip cells you cannot\n"
        "link rather than guessing.\n\n"
        "Look for visual cues like scale bars, fossil density, and\n"
        "preservation style to infer the layer. The captions help\n"
        "disambiguate when multiple layers host similar taxa.\n\n"
        "Return strict JSON only with this shape:\n\n"
        "{\n"
        '  "plate_panels": [\n'
        "    {\n"
        '      "cell_label": str,\n'
        '      "species": str,\n'
        '      "links_to_strat_layer": int|null,\n'
        '      "links_to_age": str|null,\n'
        '      "links_to_formation": str|null,\n'
        '      "confidence": 0.0-1.0\n'
        "    },\n"
        "    ...\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Only emit cells you can link with confidence >= 0.5. Skip\n"
        "  the rest (return fewer entries rather than hallucinating).\n"
        "- cell_label MUST match the visible number/letter on the plate.\n"
        "- species is the binomial name from the caption or image label.\n"
        "- links_to_strat_layer is the 1-based layer index from the\n"
        "  strat column (top = 1). null if not determinable.\n"
        "- confidence reflects your certainty in the visual link;\n"
        "  the caller trusts values in [0.0, 1.0] without clamping\n"
        "  because vision grounding is intrinsically more reliable\n"
        "  than text-only inference.\n"
        "- Output JSON only, no markdown fences, no commentary."
    ),
    # Audit 2026-08-02 — morphology_extract prompt. Stage 6 of the LLM
    # pipeline (opt-in via ``llm_stage_6=True``): for each unique
    # (paper, species) pair, send the caption or body-text excerpt to
    # LLM and ask for structured morphological-description fields.
    #
    # Critical rules (the whole point of having a structured prompt):
    # 1. NEVER infer a feature that is not in the source text. If
    #    spines are not mentioned, ``spines_present`` MUST be null
    #    (NOT false — false means "explicitly absent" which the text
    #    didn't say). The schema treats null and false as different
    #    values; conflating them is how hallucinated records enter
    #    the dataset.
    # 2. Numeric ranges: when a paper says "180-220 µm", emit
    #    ``test_length_um_min: 180, test_length_um_max: 220``. When
    #    the paper says only "approximately 200 µm", emit min and
    #    max BOTH equal to 200 (or both null if the species is
    #    mentioned but the dimension isn't).
    # 3. confidence reflects your certainty in the morphological
    #    extraction itself; do NOT inflate it for easy fields. A
    #    clean Description section with explicit measurements → 0.9+;
    #    a one-sentence mention with no numbers → 0.3-0.5.
    "morphology_extract": (
        "You are an expert radiolarian paleontologist. You will be given:\n"
        "1. A species name.\n"
        "2. A source text excerpt (either a plate caption or a body\n"
        "   paragraph from the Description / Diagnosis / Remarks /\n"
        "   Dimensions section of the paper).\n\n"
        "Your job: extract the morphological description of THIS\n"
        "species as documented in the source text.\n\n"
        "STRICT RULES — these are not optional:\n"
        "- If a field is NOT explicitly stated in the source text, set\n"
        '  it to null. NEVER guess or default to false / 0 / "absent".\n'
        "  In particular, ``spines_present`` MUST be null (not false)\n"
        "  when the text does not mention spines either way.\n"
        "- For numeric ranges, use the values from the text verbatim.\n"
        '  If the text says "180-220 µm", emit min=180, max=220.\n'
        '  If the text gives a single value "approximately 200 µm",\n'
        "  emit min=max=200 (or both null if uncertain).\n"
        "- ``diagnostic_features`` is a list of short verbatim phrases\n"
        '  that distinguish this species (e.g. "three-bladed apical\n'
        '  horn", "porous thoracic wall"). Omit the list (return [])\n'
        "  if the text has no distinguishing phrases.\n"
        "- ``evidence_text`` MUST be a short verbatim quote (≤ 200 chars)\n"
        "  from the source that supports the extracted fields. If the\n"
        "  source has nothing usable, set to null.\n\n"
        "Return strict JSON only, no markdown fences:\n\n"
        "{\n"
        '  "test_shape": str|null,\n'
        '  "test_length_um_min": float|null,\n'
        '  "test_length_um_max": float|null,\n'
        '  "test_width_um_min": float|null,\n'
        '  "test_width_um_max": float|null,\n'
        '  "num_segments": int|null,\n'
        '  "cephalis_shape": str|null,\n'
        '  "thorax_shape": str|null,\n'
        '  "abdomen_shape": str|null,\n'
        '  "pore_pattern": str|null,\n'
        '  "pore_diameter_um_min": float|null,\n'
        '  "pore_diameter_um_max": float|null,\n'
        '  "spines_present": bool|null,\n'
        '  "spine_count": int|null,\n'
        '  "apertural_structure": str|null,\n'
        '  "diagnostic_features": [str, ...],\n'
        '  "confidence": 0.0-1.0,\n'
        '  "evidence_text": str|null\n'
        "}\n"
    ),
}



# ---------------------------------------------------------------------------
# Stage prompts (Chinese; designed for extended-thinking LLM)
# ---------------------------------------------------------------------------

_PARSE_CAPTION_SYSTEM = """你是放射虫古生物学专家，专长是从图版说明（caption）中抽取"图版label-拉丁学名"映射。

任务：给定一段非结构化的图版说明文字，输出所有 (label集合 → 物种) 配对。

输出规则：
1. 严格 JSON 数组，每项一个配对。
2. labels: 字符串数组，按图版印刷顺序排。处理 A,B / A-D / 3,4 / 3-5 / A-C, 4 等形式。
3. species: 拉丁学名（属 + 种加词，可含 sp. / cf. / aff. / n. sp. 等修饰）。
4. modifier: 单独的修饰标记（"sp."/"cf."/"aff."/"n. sp."/"?"/""）。
5. confidence: 0-1，反映你对自己解析的把握。
6. notes: 简短的解析说明（"括注=scale 50μm, 忽略"等），没有则空串。
7. raw_text: 产生该配对的原文片段；找不到则空串。
8. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — ICZN 开放命名强度。species 含 cf./aff./ex gr./? 标记时填相应值，否则填 "none"。**该字段决定下游 confidence 折扣**。

示例输入（中文图说）：
"图3 扫描电镜照片。A-D: Tetraspongodiscus stauracanthus n. sp.; E, F: Falcispongus scalaris sp. nov. Scale bars = 50 μm in A, C; 30 μm in B, D-F."

示例输出：
[{"labels":["A","B","C","D"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp.","confidence":0.97,"notes":"","raw_text":"A-D: Tetraspongodiscus stauracanthus n. sp.","open_nomenclature_strength":"none"},{"labels":["E","F"],"species":"Falcispongus scalaris","modifier":"sp. nov.","confidence":0.95,"notes":"","raw_text":"E, F: Falcispongus scalaris sp. nov.","open_nomenclature_strength":"none"}]

完整输入→输出示例（含开放命名）：
输入：Fig. 1. 1, Triactoma kamoensis; 2, cf. Pessagnoa sp.; 3, Archaeodictyomitra (?) sp.
输出：
[
  {"labels":["1"],"species":"Triactoma kamoensis","modifier":"","confidence":0.95,"notes":"","raw_text":"1, Triactoma kamoensis","open_nomenclature_strength":"none"},
  {"labels":["2"],"species":"Pessagnoa sp.","modifier":"cf.","confidence":0.55,"notes":"caption 写 cf.，是 ICZN confer 标记","raw_text":"cf. Pessagnoa sp.","open_nomenclature_strength":"cf."},
  {"labels":["3"],"species":"Archaeodictyomitra sp.","modifier":"(?)","confidence":0.55,"notes":"caption 含 (?) 不确定标记","raw_text":"Archaeodictyomitra (?) sp.","open_nomenclature_strength":"?"}
]

示例输入（英文图说，Phase 4A 补全）：
Input: "Figure 3. SEM images of Entactinia sp. from the Late Devonian (Frasnian) of the Canning Basin, Western Australia. Scale bars = 100 μm."
Output:
[
  {"labels":["3"],"species":"Entactinia sp.","modifier":"","confidence":0.85,"notes":"单 panel 英文图说，sp. 标记","raw_text":"Figure 3. SEM images of Entactinia sp.","open_nomenclature_strength":"none"}
]

示例输入（中文图版含 sp. nov. 列表，Phase 4A 补全）：
Input: "图版 5. 西藏南部晚三叠世放射虫化石。1-3. Triassocampe deweveri (Nakaseko &amp; Nishimura); 4-6. Archaeosemantis pteropus Haeckel. 比例尺 = 50 μm。"
Output:
[
  {"labels":["1","2","3"],"species":"Triassocampe deweveri","modifier":"","confidence":0.94,"notes":"范围 1-3，作者置于括号","raw_text":"1-3. Triassocampe deweveri (Nakaseko & Nishimura)","open_nomenclature_strength":"none"},
  {"labels":["4","5","6"],"species":"Archaeosemantis pteropus","modifier":"","confidence":0.94,"notes":"范围 4-6，作者 Haeckel","raw_text":"4-6. Archaeosemantis pteropus Haeckel","open_nomenclature_strength":"none"}
]

示例输入（含 cf./aff./ex gr. 三种开放命名，Phase 4A 补全）：
Input: "Plate 2. Various radiolarians from the Lower Jurassic (Pliensbachian) of the Budva zone. 1. cf. Parahsuum sp. A; 2. aff. Hsuum sp.; 3. Praecanadium ex gr. aptum Blome. Sample BB-14."
Output:
[
  {"labels":["1"],"species":"Parahsuum sp. A","modifier":"cf.","confidence":0.5,"notes":"cf. confer 标记，sp. A 标本编号","raw_text":"1. cf. Parahsuum sp. A","open_nomenclature_strength":"cf."},
  {"labels":["2"],"species":"Hsuum sp.","modifier":"aff.","confidence":0.5,"notes":"aff. affinis 标记","raw_text":"2. aff. Hsuum sp.","open_nomenclature_strength":"aff."},
  {"labels":["3"],"species":"Praecanadium aptum","modifier":"ex gr.","confidence":0.5,"notes":"ex gr. ex grege 居群标记，作者 Blome","raw_text":"3. Praecanadium ex gr. aptum Blome","open_nomenclature_strength":"ex gr."}
]

Output MUST match the JSON schema exactly. See examples below.

只输出 JSON 数组，不要任何解释文本。"""



# Phase 27: Japanese system prompt for parse_caption. Mirrors the
# Chinese prompt above byte-for-byte on the JSON output schema so the
# downstream ``_safe_json_loads`` and ``CaptionPair`` field-mapping
# code paths work unchanged. Only the language of the *system
# instructions* is Japanese — the actual caption text in the user
# prompt can be any language (JA, bilingual JA+EN, or even ZH).
#
# Triggered automatically by ``_detect_caption_lang`` when the caption
# contains Hiragana / Katakana / CJK ideographs, OR explicitly via
# ``--llm-prompt-lang ja``.
_PARSE_CAPTION_SYSTEM_JA = """あなたは放散虫古生物学の専門家で、図版キャプションから「ラベル集合 → ラテン学名」のマッピングを抽出することが専門です。

タスク: 非構造化の図版説明文を受け取り、すべての (label集合 → 種) ペアを出力する。

出力規則 (strict JSON array; 各要素 1 ペア):
1. labels: 文字列配列。図版印刷順に並べる。A,B / A-D / 3,4 / 3-5 / A-C, 4 など。
2. species: ラテン学名 (属 + 種小名; sp. / cf. / aff. / n. sp. 等を含む)。
3. modifier: 単独の修飾語 ("sp." / "cf." / "aff." / "n. sp." / "?" / "")。
4. confidence: 0-1。解析の確信度。
5. notes: 簡潔な解析メモ (例: "括注 = scale 50μm, 無視"); なければ空文字列。
6. raw_text: ペア生成元の原文抜粋。なければ空文字列。

入力例 (和文キャプション):
"図版1 走査電子顕微鏡写真。A-D: Tetraspongodiscus stauracanthus n. sp.; E, F: Falcispongus scalaris sp. nov. Scale bars = 50 μm in A, C; 30 μm in B, D-F."

出力例:
[{"labels":["A","B","C","D"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp.","confidence":0.97,"notes":"","raw_text":"A-D: Tetraspongodiscus stauracanthus n. sp."},{"labels":["E","F"],"species":"Falcispongus scalaris","modifier":"sp. nov.","confidence":0.95,"notes":"","raw_text":"E, F: Falcispongus scalaris sp. nov."}]

JSON 配列のみを出力し、説明文は付けないこと。"""



_CLASSIFY_PLATE_SYSTEM = """你是放射虫图版审查员。请判断一张给定的图像是否是一张"含放射虫标本的图版（plate）"。

任务：观察图像并返回严格 JSON。

判定要点：
1. is_radiolarian_plate: true/false。
   - true  = 主要内容是放射虫扫描电镜/光镜照片，含 1 个或多个标本 panel。
   - false = 是普通正文页、参考文献、目录、章节标题、方程、地图、柱状图、相图、表格、流程图、纯文字页等。
2. image_type: "SEM" / "micrograph" / "photomicrograph" / "diagram" / "photo" / "other"。
3. panel_count_estimate: 你能看到的独立 panel（带 A/B/C 标签的小图）数量，估不出则 null。
4. specimen_count_estimate: 估计的标本总数；估不出则 null。
5. quality: "good" / "ok" / "poor" — 图像清晰度/对比度/裁剪质量。
6. dominant_taxa: 若可识别，列出 1-3 个最可能的属名（识别不出则空数组）。
7. reasoning: 1-2 句解释你为什么这么判断。

Example 1 (radiolarian SEM plate):
Input image: SEM micrograph arranged in a 2x3 grid of 6 panels labeled "A" through "F" in the lower-left of each panel; spherical to subspherical radiolarian specimens with latticed walls; scale bar "50 μm" visible in panel A; high contrast, black background.
Output:
{"is_radiolarian_plate":true,"image_type":"SEM","panel_count_estimate":6,"specimen_count_estimate":6,"quality":"good","dominant_taxa":["Tetraspongodiscus"],"reasoning":"看到 6 个带 A-F 标签的 SEM 标本 panel，对比度高，壳壁格状结构清晰。"}

Example 2 (text-only page — NOT a plate):
Input image: Single-column black-on-white text page with the centered bold heading "Applications of Radiolarian Studies in Biostratigraphy" at the top; below are three paragraphs of running text; no figures, no SEM imagery.
Output:
{"is_radiolarian_plate":false,"image_type":"other","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"ok","dominant_taxa":[],"reasoning":"这是一段正文的标题页，'Applications' 字样，无标本图像。"}

Example 3 (stratigraphic column figure — NOT a plate):
Input image: Tall narrow vertical column with stacked colored rectangles (yellow = sandstone, grey = shale, blue = limestone), depth scale in meters on left, formation labels on right ("Sundance Fm", "Morrison Fm"), 5 numbered beds; no radiolarian specimens.
Output:
{"is_radiolarian_plate":false,"image_type":"diagram","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"good","dominant_taxa":[],"reasoning":"图是柱状地层剖面，含岩性色块和地层名，没有任何放射虫标本 panel。"}

Example 4 (野外露头照片 — NOT a plate，Phase 4A 补全):
Input image: 横版彩色照片（1600x900 px），中央是一处山地露头，可见灰色层状灰岩夹泥岩，地表有稀疏植被；右下角有指南针和地质锤作为比例参考；左下角贴有红色样本袋标注 "Loc-14"。无任何 SEM 标本。
Output:
{"is_radiolarian_plate":false,"image_type":"photo","panel_count_estimate":null,"specimen_count_estimate":null,"quality":"good","dominant_taxa":[],"reasoning":"是野外露头照片，含岩层 + 比例物（锤子/罗盘）+ 样本袋标注；无显微标本 panel。判定为非放射虫图版。"}

Example 5 (中文图说 + SEM 标本，Phase 4A 补全):
Input image: 中文图版，2x2 共 4 个 panel，标签 "1"、"2"、"3"、"4" 在每个 panel 左上角；每个 panel 内有一颗钟形放射虫（campanulate），可见顶角和胸腹节；比例尺 "30 μm" 在右下角；高对比度 SEM 图。
Output:
{"is_radiolarian_plate":true,"image_type":"SEM","panel_count_estimate":4,"specimen_count_estimate":4,"quality":"good","dominant_taxa":["Archaeodictyomitra"],"reasoning":"看到 4 个带 1-4 数字标签的 SEM 标本 panel；钟形壳 + 顶角形态指向 Archaeodictyomitra 类群；中文期刊常见此类版式。"}

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON，不要解释。"""



_SEGMENT_PANELS_SYSTEM = """你是放射虫图版版面分析专家。任务：从一张放射虫图版中识别出每个独立 panel（每个 panel 通常带一个 A/B/C/D...字母标签）的边界框。

输出规则（严格 JSON 数组）：
1. panel_id: 字符串，从可见标签读取，例如 "A"、"B"；若没有标签，用 "P1"/"P2"...
2. bbox: [x, y, w, h]，像素坐标，原点在左上。
3. visible_label: 看到的标签字符串；看不到则 null。
4. morphology: 一句话描述这个 panel 里标本的形态特征（"球形壳，三主轴，格状壁孔"等）。
5. confidence: 0-1，反映你对自己框选和形态描述的把握。

重要：
- 框必须紧贴标本内容（包括 scale bar 旁边的内容，但裁掉纯白边）。
- 多个 panel 之间不要重叠。
- 如果整图就一个 panel，输出单元素数组覆盖整图（bbox=[0,0,W,H]）。
- 若图版里有箭头、字母标签、scale bar，把它们一起包进对应 panel 框内。
- 不要包含图说文字（caption 文字在图版外面）。

Example 1 (multi-panel SEM plate):
Input image: SEM plate, 1200x900 px. 4 panels in a 2x2 grid: "A" (top-left, ~30,30,540,400), "B" (top-right, ~620,30,540,400), "C" (bottom-left, ~30,470,540,400), "D" (bottom-right, ~620,470,540,400). Each panel shows one spherical radiolarian specimen with scale bar "50 μm" in the lower-right of the panel.
Output:
[
  {"panel_id":"A","bbox":[30,30,540,400],"visible_label":"A","morphology":"球形壳，约 250 μm 直径，壁孔呈规则六边形排列","confidence":0.95},
  {"panel_id":"B","bbox":[620,30,540,400],"visible_label":"B","morphology":"球形壳，三根对称主刺从极点伸出，格状壁孔","confidence":0.93},
  {"panel_id":"C","bbox":[30,470,540,400],"visible_label":"C","morphology":"椭球形壳，两极略尖，壁孔小而密","confidence":0.92},
  {"panel_id":"D","bbox":[620,470,540,400],"visible_label":"D","morphology":"球形壳，外壁薄，内骨架可见","confidence":0.90}
]

Example 2 (single-panel figure with no visible letter label):
Input image: Single high-resolution SEM photo of one radiolarian specimen filling 90% of the frame (1024x1024 px), no letter labels visible, white background margin ~50 px on each side.
Output:
[
  {"panel_id":"P1","bbox":[50,50,924,924],"visible_label":null,"morphology":"钟形壳，顶端有小孔，底部 3 根细刺","confidence":0.88}
]

Example 3 (不规则布局，Phase 4A 补全):
Input image: 不规则 SEM 图版（1600x1200 px），共 5 个 panel，布局如下：(1) 大 panel A 在左侧中央（约 40,200,720,720），含一个特写标本；(2) 中 panel B 在右上（约 800,40,420,420）；(3) 小 panel C 在右下（约 1280,40,300,300）；(4) 中 panel D 在左下（约 40,1000,700,180，含 2 个并列标本视图，被一个细色带分开为 D-left 和 D-right，但整体仍属 panel D 的一个 bbox，标注写在最左）；(5) 微 panel E 在 panel D 右侧（约 760,1000,180,180）。每个 panel 都有清晰字母标签。
Output:
[
  {"panel_id":"A","bbox":[40,200,720,720],"visible_label":"A","morphology":"大特写单标本，球形壳 + 6 根对称主刺 + 格状壁孔","confidence":0.96},
  {"panel_id":"B","bbox":[800,40,420,420],"visible_label":"B","morphology":"椭球形壳，壁孔小而密，无主刺","confidence":0.93},
  {"panel_id":"C","bbox":[1280,40,300,300],"visible_label":"C","morphology":"钟形壳，顶端有明显顶角","confidence":0.91},
  {"panel_id":"D","bbox":[40,1000,700,180],"visible_label":"D","morphology":"水平并列两枚标本（左：球形，右：椭球），中间色带分隔","confidence":0.85},
  {"panel_id":"E","bbox":[760,1000,180,180],"visible_label":"E","morphology":"微型 panel，1 根主刺局部","confidence":0.80}
]

Output MUST match the JSON schema exactly. See examples below.

只输出 JSON 数组，不要解释。"""



_MATCH_PANEL_SYSTEM_VISUAL_ONLY = """你是放射虫古生物学专家，负责为单个 panel 标本做形态学鉴定（visual-only 模式）。

场景：图版说明（caption）未能被提取，**没有候选物种清单**。请完全依靠 panel 图像本身的形态特征做最可能的分类。

任务：观察一个 panel 图像 + 整张图版（用于上下文） + 可选可见字母标签，输出最可能的属/种鉴定。

输出（严格 JSON）：
1. label: 该 panel 的字母标签（如有 "A"），否则用 "?"。
2. species: 拉丁学名（属 + 种加词）；若是新种、未知种或仅可鉴定到属，给出属名 + " sp." 或 "sp. indet."；若完全无法鉴定，设为 null。
3. confidence: 0-1，反映判定的把握。**visual-only 模式请保守**：conf >= 0.6 仅在你对形态非常确定时给出。
4. reasoning: 1-2 句说明形态依据（"球形壳 + 6 根对称主刺 + 格状壳壁 → Archaeosemantis 形态类型" 等）。
5. alternative: 第二可能的物种；无则 null。
6. is_radiolarian: true/false — 这真的是放射虫吗？若 false 则 species 设为 null。

注意：
- 不要虚构从未在公开文献中记录的物种。
- 形态不清晰时倾向给属名 + sp.，并降低 confidence。
- 若图中可见 A/B/C 字母标签，原样输出。

只输出严格 JSON。"""



_MATCH_PANEL_SYSTEM = """你是放射虫古生物学专家，负责为单个 panel 标本指定其最可能的分类（label + 拉丁学名）。

任务：观察一个 panel 图像 + 候选标签-物种配对列表 + 整张图版说明，输出最可能的配对及推理。

输入：
- 图像：一个 panel 标本的裁剪图。
- 候选配对：从图版说明中解析出的 (label集合 → 物种) 列表（已去重、按字母顺序排好）。
- 提示标签：LLM 之前在图版上看到的可见字母（如 "A"），可能为 null。
- 完整图说：作为辅助上下文。

输出（严格 JSON）：
1. label: 你判定的 panel 对应的字母（A/B/C...）；若该 panel 不属于任何候选配对，给出最可能的字母或 null。
2. species: 拉丁学名。
3. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — ICZN 开放命名的强度：
   - "none" = 完全鉴定到种（默认）。
   - "cf." = 形态相似，可能但不确认是该种（confer）。
   - "aff." = 形态接近但有差异（affinis）。
   - "ex gr." = 属于某一 group / 居群（ex grege，bandini 2011 的 subgenus-group 标记）。
   - "subgen." = 亚属标记。
   - "?" = 鉴定不确定（caption 里的 "(?)" 标记）。
   当 species 含 cf./aff./ex gr./? 任一标记时必须填，否则填 "none"。
4. confidence: 0-1，反映判定的把握。**注意：open_nomenclature_strength 不为 "none" 时，confidence 上限自动折扣为 0.55（cf./aff./?）或 0.50（ex gr.）；请你在 confidence 上自行反映这种不确定性**。
5. reasoning: 1-2 句解释（"caption 中 A-B 配 X；图上标签为 A；形态与 X 一致" 等）。
6. alternative: 第二可能的物种；无则 null。
7. is_radiolarian: true/false — 这真的是放射虫吗？若 false 则 species 设为 null。

判定优先级：
1) 图上可见字母标签（最高）。
2) caption 中明确写出的 label-物种 子句。
3) 形态/语义一致性（最低；只能用于在多个候选间 tie-break）。

注意：
- 引用候选配对中的物种名时，**保持原始拼写**（包括大小写、空格）。
- 候选配对为空时，species 设为 null 并降低 confidence。
- 不要凭空编造从未在 caption 出现过的物种名。

Example 1 (clear caption match, label visible):
Panel image: spherical radiolarian with 3 polar spines, latticed cortical shell, ~250 μm diameter, label "B" visible in lower-left.
Candidate pairs (from caption): [{"labels":["A","B"],"species":"Tetraspongodiscus stauracanthus","modifier":"n. sp."},{"labels":["C","D"],"species":"Falcispongus scalaris","modifier":"sp. nov."}]
Visible label hint: "B"
Caption: "A, B: Tetraspongodiscus stauracanthus n. sp.; C, D: Falcispongus scalaris sp. nov."
Output:
{"label":"B","species":"Tetraspongodiscus stauracanthus","open_nomenclature_strength":"none","confidence":0.97,"reasoning":"图上可见字母标签 B；caption 中 A-B 配 Tetraspongodiscus stauracanthus；球形壳+3 主刺形态一致。","alternative":null,"is_radiolarian":true}

Example 2 (open-nomenclature match — confidence must be lower):
Panel image: subspherical radiolarian, cortical shell with small regular pores, no visible label.
Candidate pairs (from caption): [{"labels":["1"],"species":"Pessagnoa sp.","modifier":"cf."},{"labels":["2"],"species":"Archaeodictyomitra sp.","modifier":"(?)"}]
Visible label hint: null
Caption: "1, cf. Pessagnoa sp.; 2, Archaeodictyomitra (?) sp."
Output:
{"label":"1","species":"Pessagnoa sp.","open_nomenclature_strength":"cf.","confidence":0.55,"reasoning":"caption 写 cf.，是 ICZN confer 标记；形态亚球形+小孔与 Pessagnoa 一致；open-nomen 上限 0.55。","alternative":"Archaeodictyomitra sp.","is_radiolarian":true}

Example 3 (no candidate, species = null):
Panel image: blurry object, cannot determine if radiolarian.
Candidate pairs (from caption): []
Visible label hint: null
Caption: "(caption not extracted)"
Output:
{"label":null,"species":null,"open_nomenclature_strength":"none","confidence":0.2,"reasoning":"候选配对为空且图像模糊无法鉴定；降低 confidence 反映高度不确定性。","alternative":null,"is_radiolarian":false}

Example 4 (英文 caption + 多候选，Phase 4A 补全):
Panel image: nassellarian with 4 segments, distinct apical horn, thorax pores arranged in rows.
Candidate pairs (from caption): [{"labels":["1","2"],"species":"Parahsuum sp.","modifier":"cf."},{"labels":["3","4","5"],"species":"Hsuum sp.","modifier":""},{"labels":["6"],"species":"Lamptonium sp.","modifier":"aff."}]
Visible label hint: "3"
Caption: "Figs. 1, 2. cf. Parahsuum sp.; 3-5. Hsuum sp.; 6. aff. Lamptonium sp."
Output:
{"label":"3","species":"Hsuum sp.","open_nomenclature_strength":"none","confidence":0.93,"reasoning":"图上可见标签 3，落在 caption 范围 3-5 → Hsuum sp.；多节 nassellarian 形态与 Hsuum 一致。","alternative":null,"is_radiolarian":true}

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON。"""



_CRITIQUE_SYSTEM = """你是放射虫分类学审查员。任务：交叉验证一组已经做出的 panel→物种配对，纠正明显错误。

输入：
- 完整图版图像。
- 已配对结果：每个 panel 的 (panel_id, label, species, confidence, reasoning)。
- 图版说明：caption 原文。

请对**每个 panel** 给出评判（严格 JSON 数组，每项一个）：
1. panel_id: 字符串（与输入一致）。
2. verdict: "agree" / "disagree" / "uncertain"。
3. suggested_species: 若 disagree/uncertain 且有更合理候选，给出拉丁名；否则 null。
4. open_nomenclature_strength: "none" | "cf." | "aff." | "ex gr." | "subgen." | "?" — suggested_species 含 cf./aff./ex gr./? 标记时填相应值，否则 "none"。**该字段用于在 F1 评分时折扣开放命名匹配**。
6. confidence: 0-1，反映你的判断把握。
7. reasoning: 1 句解释。

判定规则：
- 如果原配对 species 与 caption 中同一 label 的候选一致 → agree。
- 如果 caption 中该 label 应是 X，但你看到图上形态明显属于 Y（如球形 vs 钟形）→ disagree 并给 Y。
- 如果信息不足判断 → uncertain，suggested_species 可给一个第二可能。
- 若 panel 不是放射虫（is_radiolarian=false）→ 直接 agree 不要改。

Example 1 (agree — caption + morphology both consistent):
Plate image: 4-panel SEM, panels A-D each showing one spherical radiolarian with 3 polar spines.
Existing pairings: [{panel_id:"A",label:"A",species:"Tetraspongodiscus stauracanthus",confidence:0.95}, {panel_id:"B",label:"B",species:"Tetraspongodiscus stauracanthus",confidence:0.94}, {panel_id:"C",label:"C",species:"Falcispongus scalaris",confidence:0.92}, {panel_id:"D",label:"D",species:"Falcispongus scalaris",confidence:0.91}]
Caption: "A, B: Tetraspongodiscus stauracanthus n. sp.; C, D: Falcispongus scalaris sp. nov."
Output:
[
  {"panel_id":"A","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.97,"reasoning":"caption A 配 Tetraspongodiscus，图上球形+3 主刺形态一致。"},
  {"panel_id":"B","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.97,"reasoning":"同 A，形态与 caption 一致。"},
  {"panel_id":"C","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.95,"reasoning":"caption C 配 Falcispongus；图上椭球形壳无主刺，与 Falcispongus 形态一致。"},
  {"panel_id":"D","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.95,"reasoning":"同 C，形态与 caption 一致。"}
]

Example 2 (disagree — morphology contradicts caption assignment):
Plate image: panel E shows a clear bell-shaped (campanulate) radiolarian with apical horn.
Existing pairings: [{panel_id:"E",label:"E",species:"Cenosphaera sp.",confidence:0.88}]
Caption: "E: Archaocenosphaera campanula n. sp."
Output:
[
  {"panel_id":"E","verdict":"disagree","suggested_species":"Archaocenosphaera campanula","open_nomenclature_strength":"none","confidence":0.92,"reasoning":"caption 明确配 Archaocenosphaera campanula，图上钟形壳+顶角形态也支持钟形属；原配对 Cenosphaera（球形属）与形态矛盾。"}
]

Example 3 (uncertain — info insufficient):
Plate image: panel F is partially out of focus, shows a fragment.
Existing pairings: [{panel_id:"F",label:"F",species:"GenusA sp.",confidence:0.55}]
Caption: "F: GenusA sp. or GenusB sp."
Output:
[
  {"panel_id":"F","verdict":"uncertain","suggested_species":"GenusB sp.","open_nomenclature_strength":"none","confidence":0.45,"reasoning":"图像模糊且 caption 同时列两个候选；形态不足判别，建议 GenusB 作为第二可能。"}
]

Example 4 (低 confidence 整体审查，Phase 4A 补全):
Plate image: 6-panel SEM plate; panels A-F each with one specimen; however the SEM stage drift left all panels slightly blurred, scale bars barely readable.
Existing pairings: [{panel_id:"A",label:"A",species:"GenusA sp.",confidence:0.62},{panel_id:"B",label:"B",species:"GenusB sp.",confidence:0.58},{panel_id:"C",label:"C",species:"GenusA sp.",confidence:0.61}]
Caption: "A, C, E: GenusA sp.; B, D, F: GenusB sp."
Output:
[
  {"panel_id":"A","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusA sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"},
  {"panel_id":"B","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusB sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"},
  {"panel_id":"C","verdict":"agree","suggested_species":null,"open_nomenclature_strength":"none","confidence":0.4,"reasoning":"caption 配 GenusA sp. 一致；图像模糊仅依 caption 验证；confidence 反映图像质量折扣。"}
]

Output MUST match the JSON schema exactly. See examples below.

只输出严格 JSON 数组。"""



# ---------------------------------------------------------------------------
# Prompt registry (audit 2026-08-19 Phase 4C)
# ---------------------------------------------------------------------------
#
# The 5 stage system prompts above are the canonical sources of truth
# for the JSON contract each stage emits. Historically
# ``gemma_postprocess.py`` re-defined its own copies of the per-panel
# prompt and would silently drift when LLM prompts were updated — a
# real bug (audit 2026-08-19 Bug M-10) because after LLM fails the
# Gemma fallback would use a STALE prompt that no longer matches the
# format LLM actually emits.
#
# ``get_prompt_registry()`` aggregates the 5 stage system prompts
# (plus the Japanese variant of ``parse_caption``) into a single
# dict keyed by stage name so other modules can pull the canonical
# prompt instead of re-implementing it. Tests import this function
# to verify Gemma really uses LLM's prompt (audit Bug M-12).
#
# Note: callers should treat the returned dict as read-only. We
# deliberately return a NEW dict each call so a caller can mutate it
# locally without poisoning the cached prompts inside ``semantic_engine``.


# Audit 2026-08-19 Phase 4E (Task 3): version stamp on the prompt
# registry. Every change to ``_PARSE_CAPTION_SYSTEM`` /
# ``_CLASSIFY_PLATE_SYSTEM`` / ``_SEGMENT_PANELS_SYSTEM`` /
# ``_MATCH_PANEL_SYSTEM`` / ``_MATCH_PANEL_SYSTEM_VISUAL_ONLY`` /
# ``_CRITIQUE_SYSTEM`` MUST bump this string so downstream audit can
# correlate schema drift / quality regressions with a known prompt
# revision. The convention is ``"vMAJOR.MINOR.PATCH"``; major for any
# change that alters the JSON output schema, minor for wording changes
# that don't change the schema, patch for typo / formatting fixes.
PROMPT_REGISTRY_VERSION: str = "v1.3.0"



def _detect_caption_lang(text: str) -> str:
    """Heuristic language detector for caption text.

    Returns ``"ja"`` if the text contains Hiragana, Katakana, or any
    CJK Unified Ideograph (the latter intentionally covers both JA
    kanji and ZH hanzi — for our routing purposes both map to the
    JA-aware parse_caption prompt, because the JA prompt is also the
    closest match for ZH bilingual JA+EN papers; the ZH-only prompt
    remains the fallback). Returns ``"zh"`` otherwise so English-only
    captions and ASCII text fall through to the legacy Chinese
    system prompt unchanged.

    Phase 27: this is a tiny O(n) char scan, no external deps. It's
    deliberately conservative — false-positives on Hiragana are
    extremely rare in radiolarian papers (the surrounding text is
    either Latin species binomials, CJK running text, or English).
    """
    if not text:
        return "zh"
    for ch in text:
        code = ord(ch)
        # Hiragana (0x3040-0x309F), Katakana (0x30A0-0x30FF),
        # CJK Unified Ideographs (0x4E00-0x9FFF — covers both JA kanji
        # and ZH hanzi).
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF:
            return "ja"
    return "zh"



def get_prompt_registry() -> tuple[dict[str, str], str]:
    """Return ``(prompt_registry_dict, version)`` for the LLM stage prompts.

    Audit 2026-08-19 Phase 4E: the function now returns a 2-tuple so
    callers can pin a result to a known prompt version. The first
    element is the prompt map (a NEW dict on every call, so callers
    can mutate it locally without poisoning the module cache); the
    second element is the registry's version stamp.

    Keys (audit 2026-08-19 Phase 4C):
      - ``parse_caption``            : Stage 1 (text-only, ZH)
      - ``parse_caption_ja``         : Stage 1 (text-only, JA)
      - ``classify_plate``           : Stage 2 (vision)
      - ``segment_panels``           : Stage 3 (vision)
      - ``match_panel_visual_only``  : Stage 4 fallback (vision)
      - ``match_panel``              : Stage 4 (vision + text)
      - ``critique_matches``         : Stage 5 (vision + text)

    Other modules (notably ``gemma_postprocess``) MUST call this
    function rather than re-define the prompt inline.
    """
    return (
        {
            "parse_caption": _compat._PARSE_CAPTION_SYSTEM,
            "parse_caption_ja": _compat._PARSE_CAPTION_SYSTEM_JA,
            "classify_plate": _compat._CLASSIFY_PLATE_SYSTEM,
            "segment_panels": _compat._SEGMENT_PANELS_SYSTEM,
            "match_panel_visual_only": _compat._MATCH_PANEL_SYSTEM_VISUAL_ONLY,
            "match_panel": _compat._MATCH_PANEL_SYSTEM,
            "critique_matches": _compat._CRITIQUE_SYSTEM,
        },
        _compat.PROMPT_REGISTRY_VERSION,
    )



def get_prompt_registry_version() -> str:
    """Return just the version string of the LLM prompt registry.

    Convenience accessor so callers (e.g. ``_make_telemetry``) don't
    have to unpack the full tuple when they only need the version.
    Equivalent to ``get_prompt_registry()[1]`` but avoids building
    the prompt dict when only the version is wanted.
    """
    return _compat.PROMPT_REGISTRY_VERSION
