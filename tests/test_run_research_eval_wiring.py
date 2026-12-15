"""Smoke test that run_research_eval.py correctly wires text_extract + occurrence."""

import os
import sys
import time as _time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

# Stub AnthropicCompatBackend so import of run_research_eval doesn't try a real call
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
os.environ.setdefault("ANTHROPIC_BASE_URL", "https://test.invalid")
os.environ.setdefault("ANTHROPIC_MODEL", "dummy")

import rlpe.llm_backends


class _StubBackend:
    def __init__(self, *a, **kw):
        # Audit 2026-09-03 (CI regression): AnthropicCompatBackend.__post_init__
        # now reads ``self.data_outbound_policy`` and checks the env var
        # for ``api_full`` opt-in. The stub must expose the field
        # (with a default that doesn't trigger the opt-in requirement)
        # so downstream construction doesn't AttributeError.
        self.data_outbound_policy = kw.get("data_outbound_policy", "api_redacted")
        # The user-reported BLOCKER fix also assumes ``__post_init__``
        # exists; some tests do ``mock.patch.object(AnthropicCompatBackend,
        # "__post_init__", lambda self: None)`` which requires the
        # attribute to exist. Add a no-op stub for that case.
        self.__post_init__ = lambda: None

    def infer_panel(self, *a, **kw):
        return {"error": "stubbed"}


def _import_run_research_eval():
    """Import ``run_research_eval`` with ``AnthropicCompatBackend`` and
    ``time.sleep`` stubbed, then RESTORE both attributes.

    Audit 2026-09-04 (CI regression): this file used to patch both
    attributes at module level and never restore them. Every test
    file collected *after* this one then saw the stub instead of the
    real ``AnthropicCompatBackend`` (→ AttributeError in
    test_audit_2026_08_01_llm_backends / phase2c / phase4b) and a
    no-op ``time.sleep`` (→ M9 backoff-jitter assertions failing).
    The stubs are only needed WHILE ``gold_eval_anchored`` executes
    its module-level backend construction + ``time.sleep(60)`` paper
    loop, so keep them scoped to the import and put the originals
    back in a ``finally``.
    """
    real_backend = rlpe.llm_backends.AnthropicCompatBackend
    real_sleep = _time.sleep
    rlpe.llm_backends.AnthropicCompatBackend = _StubBackend
    _time.sleep = lambda *_a, **_kw: None
    try:
        # gold_eval_anchored.py is a script-style module: its top-level
        # ``for i, slug in enumerate(slugs)`` loop calls ``time.sleep(60)``
        # between papers. Stub it out BEFORE importing run_research_eval so
        # the transitive import doesn't take 9 minutes.
        import run_research_eval

        return run_research_eval._enrich_preds_with_text_and_group
    finally:
        rlpe.llm_backends.AnthropicCompatBackend = real_backend
        _time.sleep = real_sleep


_enrich_preds_with_text_and_group = _import_run_research_eval()


def test_enrich_attaches_occurrence_group_id():
    preds = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "1",
            "species": "A sp",
            "confidence": 0.9,
        },
        {
            "paper_id": "p1",
            "figure_id": "f2",
            "panel_id": "1",
            "species": "A sp",
            "confidence": 0.8,
        },
    ]
    out = _enrich_preds_with_text_and_group(preds)
    assert all("occurrence_group_id" in r for r in out)
    assert out[0]["occurrence_group_id"] == out[1]["occurrence_group_id"]


def test_enrich_does_not_modify_input():
    preds = [
        {
            "paper_id": "p1",
            "figure_id": "f1",
            "panel_id": "1",
            "species": "A sp",
            "confidence": 0.9,
        },
    ]
    snapshot = list(preds)
    _enrich_preds_with_text_and_group(preds)
    assert preds == snapshot
