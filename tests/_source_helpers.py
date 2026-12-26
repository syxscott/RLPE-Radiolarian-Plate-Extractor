"""Source readers for implementation modules behind compatibility facades."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RLPE = ROOT / "src" / "rlpe"

PIPELINE_MODULE_ORDER = (
    "io",
    "caption",
    "workers",
    "review",
    "bbox",
    "runtime",
    "runtime_services",
    "runtime_init",
    "runtime_streaming",
    "runtime_lifecycle",
    "batch",
    "_batch_resume",
    "ingestion",
    "ingestion_guards",
    "ingestion_od",
    "ingestion_od_work",
    "ingestion_od_dispatch",
    "ingestion_od_tail",
    "ingestion_grobid",
    "ingestion_fallback",
    "range_chart",
    "detection",
    "detection_stage3",
    "detection_ocr",
    "detection_recovery",
    "detection_verify",
    "context",
    "geology",
    "_geology_multi_plate",
    "semantic",
    "semantic_enrichment",
    "semantic_morphology",
    "semantic_cross_figure",
    "semantic_llm_extract",
    "semantic_llm_hybrid",
    "semantic_llm_enrich",
    "semantic_region",
    "_semantic_region_classical",
    "semantic_stages",
    "finalize",
    "finalize_filter",
    "finalize_enrich",
    "finalize_review",
    "metadata",
    "services",
)


def pipeline_module_source(name: str) -> str:
    """Read one concrete ``rlpe._pipeline`` implementation module."""
    return (RLPE / "_pipeline" / f"{name}.py").read_text(encoding="utf-8")


def pipeline_source() -> str:
    """Aggregate real pipeline implementation modules in original source order."""
    chunks = [f"# --- pipeline.py ---\n{(RLPE / 'pipeline.py').read_text(encoding='utf-8')}\n"]
    for name in PIPELINE_MODULE_ORDER:
        path = RLPE / "_pipeline" / f"{name}.py"
        chunks.append(f"# --- {path.name} ---\n{path.read_text(encoding='utf-8')}")
    return "\n".join(chunks)


ASSOCIATION_MODULE_ORDER = (
    "constants",
    "caption",
    "models",
    "labels",
    "features",
    "matching",
)


def association_source() -> str:
    return _facade_source("association.py", "_association", ASSOCIATION_MODULE_ORDER)


LLM_BACKENDS_MODULE_ORDER = (
    "errors",
    "protocol",
    "network",
    "images",
    "json_tools",
    "config",
    "fallback",
    "anthropic_compat",
    "anthropic_payload",
    "anthropic_retry",
    "anthropic_response",
    "llamacpp",
    "ollama",
    "transformers",
)

OPENDATALOADER_MODULE_ORDER = (
    "types",
    "json_tree",
    "caption_text",
    "captions",
    "_captions_plate",
    "ocr",
    "metadata",
    "figures",
    "_figures_plate",
    "rescue",
    "runner",
    "extractor",
)

CONVERTERS_MODULE_ORDER = (
    "common",
    "taxon",
    "panel",
    "paper",
    "figure",
    "morphology",
    "sample",
    "geology",
    "locality",
    "paleo",
    "coordinates",
    "warnings",
    "run_output",
)


def _facade_source(facade_name: str, directory: str, module_order: tuple[str, ...]) -> str:
    chunks = [f"# --- {facade_name} ---\n{(RLPE / facade_name).read_text(encoding='utf-8')}\n"]
    for name in module_order:
        path = RLPE / directory / f"{name}.py"
        chunks.append(f"# --- {path.name} ---\n{path.read_text(encoding='utf-8')}")
    return "\n".join(chunks)


def llm_backends_source() -> str:
    return _facade_source("llm_backends.py", "_llm_backends", LLM_BACKENDS_MODULE_ORDER)


def opendataloader_source() -> str:
    return _facade_source(
        "opendataloader_extractor.py", "_opendataloader", OPENDATALOADER_MODULE_ORDER
    )


def converters_source() -> str:
    return _facade_source("converters.py", "_converters", CONVERTERS_MODULE_ORDER)


GEOLOGY_MODULE_ORDER = (
    "patterns",
    "models",
    "section_extraction",
    "linking",
    "unit_age",
    "sample_units",
)

TAXON_MODULE_ORDER = (
    "vocabulary",
    "_vocabulary_data_a",
    "_vocabulary_data_b",
    "patterns",
    "validation",
    "sanitizing",
    "recognizer",
)
STRATIGRAPHY_MODULE_ORDER = (
    "ics_data",
    "_ics_rows_a",
    "_ics_rows_b",
    "age_classification",
    "pbdb",
    "biozones",
)
RANGE_CHART_MODULE_ORDER = (
    "constants",
    "classify",
    "models",
    "json_utils",
    "extraction",
    "links",
)
OCR_MODULE_ORDER = ("tokens", "backend", "_backend_helpers")
SEGMENTATION_MODULE_ORDER = ("caption", "config", "preprocess", "segmenter")
PALEO_RECONSTRUCTION_MODULE_ORDER = ("data", "rotation", "service")
CLI_MODULE_ORDER = (
    "parser",
    "_parser_build",
    "_parser_gbdb",
    "_parser_llm",
    "config",
    "runtime",
)
METRICS_MODULE_ORDER = ("normalization", "report", "evaluate", "compare", "stats")


def geology_source() -> str:
    return _facade_source("geology_extraction.py", "_geology", GEOLOGY_MODULE_ORDER)


def taxon_source() -> str:
    return _facade_source("taxon.py", "_taxon", TAXON_MODULE_ORDER)


def stratigraphy_source() -> str:
    return _facade_source("stratigraphy.py", "_stratigraphy", STRATIGRAPHY_MODULE_ORDER)


def range_chart_source() -> str:
    return _facade_source("range_chart_extractor.py", "_range_chart", RANGE_CHART_MODULE_ORDER)


def ocr_source() -> str:
    return _facade_source("ocr.py", "_ocr", OCR_MODULE_ORDER)


def segmentation_source() -> str:
    return _facade_source("segmentation.py", "_segmentation", SEGMENTATION_MODULE_ORDER)


def paleo_reconstruction_source() -> str:
    return _facade_source(
        "paleo_reconstruction.py", "_paleo_reconstruction", PALEO_RECONSTRUCTION_MODULE_ORDER
    )


def cli_source() -> str:
    return _facade_source("cli.py", "_cli", CLI_MODULE_ORDER)


def metrics_source() -> str:
    return _facade_source("evaluation/metrics.py", "evaluation/_metrics", METRICS_MODULE_ORDER)


GUI_MODULE_ORDERS = {
    "jobs_tab.py": (
        "gui/_jobs",
        ("models", "delegates", "table", "disk", "workers", "actions", "lifecycle", "tab"),
    ),
    "results_tab.py": (
        "gui/_results",
        ("helpers", "details", "table", "verification", "export", "workers", "lifecycle", "tab"),
    ),
    "main_window.py": (
        "gui/_main_window",
        ("helpers", "ui", "tab", "settings", "jobs", "batch", "workers", "lifecycle"),
    ),
    "settings_tab.py": (
        "gui/_settings",
        ("validators", "persistence", "form", "tab"),
    ),
    "run_tab.py": (
        "gui/_run",
        ("helpers", "settings", "form", "runtime", "tab"),
    ),
    "styles.py": (
        "gui/_styles",
        ("tokens", "light", "dark", "theme"),
    ),
}


def gui_module_file_source(facade_name: str, module: str) -> str:
    """Read one concrete implementation module behind a GUI facade."""
    directory, _order = GUI_MODULE_ORDERS[facade_name]
    return (RLPE / directory / f"{module}.py").read_text(encoding="utf-8")


def gui_module_source(facade_name: str) -> str:
    """Aggregate one GUI facade with its focused implementation modules."""
    directory, module_order = GUI_MODULE_ORDERS[facade_name]
    return _facade_source(f"gui/{facade_name}", directory, module_order)


SEMANTIC_ENGINE_MODULE_ORDER = (
    "errors",
    "json_utils",
    "prompts",
    "prompt_geo_data",
    "prompt_enrichment_data",
    "prompt_stage_data",
    "prompt_accessors",
    "caption_text",
    "caption_patterns",
    "caption_cache",
    "caption_labels",
    "caption_special_parsers",
    "caption_clause_parser",
    "caption_pouille_parser",
    "caption_danelian_parser",
    "caption_baumgartner_parser",
    "caption_parser",
    "caption_regex",
    "species",
    "coercion",
    "engine_utils",
    "engine_core",
    "engine_stages",
    "engine_stage_caption_batch",
    "engine_stage_plate",
    "engine_stage_panel_batch",
    "engine_stage_critique",
    "engine_enrichment",
    "_engine_enrichment_visual",
)


def semantic_engine_module_source(name: str) -> str:
    """Read one concrete ``rlpe._semantic_engine`` implementation module."""
    return (RLPE / "_semantic_engine" / f"{name}.py").read_text(encoding="utf-8")


def semantic_engine_source() -> str:
    """Aggregate the semantic-engine facade and real implementation modules."""
    chunks = [
        f"# --- semantic_engine.py ---\n{(RLPE / 'semantic_engine.py').read_text(encoding='utf-8')}\n"
    ]
    for name in SEMANTIC_ENGINE_MODULE_ORDER:
        path = RLPE / "_semantic_engine" / f"{name}.py"
        chunks.append(f"# --- {path.name} ---\n{path.read_text(encoding='utf-8')}")
    return "\n".join(chunks)


def api_source() -> str:
    """Aggregate API implementation modules behind ``rlpe.api.app``."""
    api_dir = RLPE / "api"
    chunks = []
    for path in sorted(api_dir.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        chunks.append(
            f"# --- {path.relative_to(RLPE).as_posix()} ---\n{path.read_text(encoding='utf-8')}"
        )
    return "\n".join(chunks)


def export_stage_format_source() -> str:
    """Aggregate the stage-format facade and its focused implementation package."""
    root = ROOT / "production" / "export"
    order = ("constants", "validation", "mapping", "serialization", "writer")
    chunks = [
        f"# --- export_stage_format.py ---\n"
        f"{(root / 'export_stage_format.py').read_text(encoding='utf-8')}\n"
    ]
    for name in order:
        path = root / "_stage_format" / f"{name}.py"
        chunks.append(f"# --- {path.name} ---\n{path.read_text(encoding='utf-8')}")
    return "\n".join(chunks)


def source_block(source: str, marker: str) -> str:
    """Return the source block that starts at *marker*.

    The block is scoped to the module chunk that owns *marker* so a guard
    never reads across two implementation modules. A ``class`` marker
    extends to the next top-level class; a ``def`` marker extends to the
    next sibling method or class.
    """
    chunks = source.split("\n# --- ")
    for chunk in chunks:
        idx = chunk.find(marker)
        if idx < 0:
            continue
        rest = chunk[idx:]
        patterns = (
            ("\nclass ", "\ndef ")
            if marker.lstrip().startswith("class ")
            else (
                "\n    def ",
                "\ndef ",
                "\nclass ",
            )
        )
        stop = None
        for pattern in patterns:
            match = re.search(pattern, rest[1:])
            if match is None:
                continue
            pos = match.start() + 1
            if stop is None or pos < stop:
                stop = pos
        return rest if stop is None else rest[:stop]
    raise AssertionError(f"marker not found in source: {marker!r}")


def method_body(source: str, marker: str) -> str:
    """Return the source of one method that starts at *marker*.

    The historical source guards slice a method body out of a module by
    looking for the next sibling ``def``. That breaks when the method is
    the last one in its module (the focused implementation modules hold
    exactly one mixin method each), so fall back to the end of the source
    instead of failing the guard.
    """
    start = source.find(marker)
    if start < 0:
        raise AssertionError(f"marker not found in source: {marker!r}")
    next_def = source.find("\n    def ", start + 1)
    next_top_def = source.find("\ndef ", start + 1)
    candidates = [pos for pos in (next_def, next_top_def) if pos > 0]
    end = min(candidates) if candidates else len(source)
    return source[start:end]
