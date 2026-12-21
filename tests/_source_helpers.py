"""Source readers for implementation modules behind compatibility facades."""

from __future__ import annotations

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
    "batch",
    "ingestion",
    "range_chart",
    "detection",
    "context",
    "geology",
    "semantic",
    "finalize",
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


SEMANTIC_ENGINE_MODULE_ORDER = (
    "errors",
    "json_utils",
    "prompts",
    "caption_text",
    "caption_regex",
    "species",
    "coercion",
    "engine_utils",
    "engine_core",
    "engine_stages",
    "engine_enrichment",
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
