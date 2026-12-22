from __future__ import annotations

ENRICHMENT_PROMPTS: dict[str, str] = {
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
