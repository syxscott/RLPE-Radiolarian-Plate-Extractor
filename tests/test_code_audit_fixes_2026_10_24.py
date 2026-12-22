"""Regression tests for the 2026-10-24 code-audit fix round (round 5).

Covers the defects surfaced by the post-review code audit (distinct from
the same-day scientific round in test_scientific_fixes_2026_10_24.py):

- A1: stage-4 scientific gates were fail-open on their own exceptions
  (an unvalidated binomial could reach exports with no trace).
- A2: four data-path ``except: pass`` sites silently dropped published
  values (chrono Ma triple, pdf provenance, taxon entities, caption
  label pairs) — now logged.
- A8: failures.csv gains a ``失败类别`` (failure_class) bucket column.
- B3: biozone regex whitespace-join constants share one source module.
- B5: _regex_parse_caption is memoised with caller-isolated copies.
- D1: a failed PDF is retried once inside run() (source-pinned; the
  behavioural path needs a full batch run).
"""

from __future__ import annotations

from types import SimpleNamespace

from tests._source_helpers import pipeline_module_source

# ---------------------------------------------------------------------------
# A1 — attestation gates must flag, never fail open
# ---------------------------------------------------------------------------


def _stage4_instance():
    """Minimal pipeline + engine stubs for driving _apply_llm_stage4."""
    from rlpe.pipeline import RadiolarianPipeline

    inst = RadiolarianPipeline.__new__(RadiolarianPipeline)
    inst.config = SimpleNamespace(extra={})
    return inst


def _stage4_match(tmp_path):
    from PIL import Image

    from rlpe.types import MatchResult

    # stage 4 requires a real panel image file (it opens it before
    # calling the backend)
    panel_png = tmp_path / "panel1.png"
    Image.new("RGB", (48, 48), color=(200, 200, 200)).save(panel_png)
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id="1",
        species=None,
        panel_path=str(panel_png),
        bbox=[1, 2, 3, 4],
        confidence=0.5,
    )


def _stage4_engine(monkeypatch, species="Genus species"):
    from rlpe.semantic_engine import PanelMatch

    pm = PanelMatch(
        panel_id="1",
        label="1",
        species=species,
        confidence=0.9,
        reasoning="",
        is_radiolarian=True,
    )

    class _Eng:
        config = {"llm_skip_match_on_empty_caption": False}

        @staticmethod
        def match_panel(*args, **kwargs):
            return pm

    return _Eng()


def test_plausibility_gate_error_flags_row(monkeypatch, tmp_path):
    """A1: when _is_valid_species itself raises, the species must survive
    but the row must carry needs_review + attestation_gate_error — the
    old ``except: pass`` let an unvalidated binomial through unmarked."""
    inst = _stage4_instance()
    inst.semantic_engine = _stage4_engine(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("gate exploded")

    monkeypatch.setattr("rlpe.taxon._is_valid_species", _boom)

    # caption attests the binomial so the (healthy) genus/epithet gates
    # pass and the plausibility gate is the ONLY thing under test
    out = inst._apply_llm_stage4(
        [_stage4_match(tmp_path)], [], "Genus species is abundant here.", None
    )
    assert len(out) == 1
    md = out[0].metadata
    assert md.get("needs_review") is True
    assert "attestation_gate_error" in (md.get("review_reasons") or [])
    # no data loss: the LLM species is kept, just flagged
    assert out[0].species == "Genus species"


def test_genus_attestation_gate_error_flags_row(monkeypatch, tmp_path):
    """A1: same contract for the genus-attestation gate (2026-10-24
    scientific round added it — with the same fail-open except)."""
    inst = _stage4_instance()
    inst.semantic_engine = _stage4_engine(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("attestation exploded")

    monkeypatch.setattr("rlpe.semantic_engine.species_supported_by_text", _boom)

    out = inst._apply_llm_stage4([_stage4_match(tmp_path)], [], "cap", None)
    md = out[0].metadata
    assert md.get("needs_review") is True
    assert "attestation_gate_error" in (md.get("review_reasons") or [])


def test_gates_still_work_when_healthy(monkeypatch, tmp_path):
    """Guard against over-flagging: with the gates healthy, a supported
    binomial passes unflagged."""
    from rlpe import semantic_engine as se

    inst = _stage4_instance()
    inst.semantic_engine = _stage4_engine(monkeypatch)

    monkeypatch.setattr(se, "species_supported_by_text", lambda s, c: True)
    monkeypatch.setattr(se, "epithet_supported_by_text", lambda s, c: True)

    out = inst._apply_llm_stage4([_stage4_match(tmp_path)], [], "Genus species cap", None)
    md = out[0].metadata
    assert md.get("needs_review") is not True
    assert "attestation_gate_error" not in (md.get("review_reasons") or [])


# ---------------------------------------------------------------------------
# A2 — silent data drops are now visible
# ---------------------------------------------------------------------------


def test_chrono_resolver_crash_is_logged(caplog, monkeypatch):
    """A2: a classify_age_string crash used to silently drop the
    ma_top/ma_base/ma_mid triple from GeologyLinkRecord rows."""
    import logging
    from types import SimpleNamespace

    import rlpe.geology_extraction as geo

    # classify_age_string is called TWICE per section: once inside the
    # age-filter loop (must succeed) and once in the chrono block whose
    # ``except`` we hardened (must raise on the 2nd call).
    state = {"n": 0}

    def _ok_then_boom(*a, **k):
        state["n"] += 1
        if state["n"] >= 2:
            raise RuntimeError("ics table exploded")
        return SimpleNamespace(
            confidence=1.0,
            period="Cretaceous",
            epoch=None,
            age=None,
            rank="period",
            ma_top=145.0,
            ma_base=66.0,
            ma_mid=105.5,
        )

    # extract_geology_from_sections imports classify_age_string at call
    # time from .stratigraphy — patch it there
    monkeypatch.setattr("rlpe.stratigraphy.classify_age_string", _ok_then_boom)
    with caplog.at_level(logging.WARNING, logger="rlpe.geology_extraction"):
        recs = geo.extract_geology_from_sections(
            [
                {
                    # AGE_PATTERN must match so ages=[...] is non-empty and
                    # classify_age_string is actually invoked ("Hauterivian"
                    # alone is not in the pattern's period list)
                    "text": "The section contains Early Cretaceous radiolarians.",
                    "title": "t",
                    "section_type": "geological_setting",
                }
            ]
        )
    assert recs, "record must still be produced (no data loss)"
    assert any("Chrono rank resolution failed" in r.message for r in caplog.records), [
        r.message for r in caplog.records
    ]


def test_taxonerd_predict_crash_is_logged(caplog, monkeypatch):
    """A2: an engine.predict crash used to masquerade as 'no taxa in
    text' — an empty entity list with no signal."""
    import logging

    from rlpe.taxon import TaxonRecognizer

    inst = TaxonRecognizer.__new__(TaxonRecognizer)
    inst._predict_lock = __import__("threading").Lock()

    class _DeadEngine:
        def predict(self, text):
            raise RuntimeError("model mismatch")

    inst._engine = _DeadEngine()
    inst._hf_ner = None
    inst._lexicon = None  # lexicon fallback: falsy → returns [] immediately
    monkeypatch.setattr(inst, "_lazy_init", lambda: None)

    with caplog.at_level(logging.WARNING, logger="rlpe.taxon"):
        entities = inst.predict("Some text mentioning Genus species.")
    # the contract is VISIBILITY: the TaxoNERD crash must be logged (the
    # lexicon/heuristic fallbacks downstream may still contribute entities)
    assert any("TaxoNERD predict failed" in r.message for r in caplog.records), [
        r.message for r in caplog.records
    ]
    assert isinstance(entities, list)


def test_pdf_info_crash_is_logged(caplog, monkeypatch):
    """A2: a provenance.input_sha256 crash silently dropped the
    source_pdf / pdf_sha256 provenance trail from paper records."""
    import logging

    from rlpe.converters import run_output_from_provenance

    def _boom(*a, **k):
        raise RuntimeError("stable_id exploded")

    # the pdf_info block imports stable_id at call time from rlpe.utils
    monkeypatch.setattr("rlpe.utils.stable_id", _boom)

    with caplog.at_level(logging.WARNING, logger="rlpe.converters"):
        run_output_from_provenance({"input_sha256": {"some.pdf": "deadbeef"}}, [])
    assert any("pdf_info mapping" in r.message for r in caplog.records), [
        r.message for r in caplog.records
    ]


# ---------------------------------------------------------------------------
# A8 — failures.csv failure_class bucketing
# ---------------------------------------------------------------------------


def test_failure_class_buckets():
    from production.export.export_common import failure_class

    def _row(label, err=""):
        return {
            "figure_id": label,
            "metadata": {"ingestion_error": err, "ingestion_warning": True},
        }

    assert failure_class(_row("_ingestion_worker_crash", "access violation")) == "worker_crash"
    assert failure_class(_row("_ingestion_stub", "grobid cycle detected")) == "grobid_failed"
    assert failure_class(_row("_ingestion_od_failed", "opendataloader parse")) == "od_failed"
    assert failure_class(_row("_ingestion_zero_rows", "0 rows after extraction")) == "zero_rows"
    assert failure_class(_row("_ingestion_stub", "something novel")) == "other"
    # 2026-10-25 (round-6 P2): the stub figure_id is AUTHORITATIVE —
    # an od_failed stub whose exception text says "crashed" stays
    # od_failed (the old text-first order mis-bucketed every od/grobid
    # failure whose str(exc) contained "exception"/"crash" as
    # worker_crash, skewing the crash-vs-yield statistics).
    assert (
        failure_class(_row("_ingestion_od_failed", "worker crashed in opendataloader"))
        == "od_failed"
    )


def test_failure_class_never_raises_on_malformed_row():
    from production.export.export_common import failure_class

    assert failure_class({}) == "other"
    assert failure_class({"figure_id": 42, "metadata": "junk"}) == "other"


# ---------------------------------------------------------------------------
# B3 — one whitespace-join convention for both biozone regexes
# ---------------------------------------------------------------------------


def test_biozone_join_convention_shared():
    """Both biozone regexes reject newline joins (the phantom-Zone-40
    class) and accept same-line forms; the join constants come from the
    single shared module."""
    from rlpe import biozone_patterns as bp
    from rlpe.geology_extraction import _BIOZONE_RE as geo_re
    from rlpe.stratigraphy import _BIOZONE_RE as strat_re

    # invariant: a layout-element newline can never fabricate a zone
    assert strat_re.search("RP\n6") is None
    assert strat_re.search("UAZ\n5") is None
    assert geo_re.search("Zone\n40") is None
    assert geo_re.search("UAZ\n5") is None
    # same-line forms still match
    assert strat_re.search("UAZ 5")
    assert strat_re.search("rn5-5 biozone")
    assert geo_re.search("Zone 5")
    assert geo_re.search("Subzone 5a")
    # shared constants exist and are same-line-only
    assert "\\s" not in bp.SAME_LINE_BLANK
    assert bp.SAME_LINE_JOIN == r"[ \t]*"


def test_biozone_numbered_core_matches_stratigraphy_use():
    from rlpe.biozone_patterns import NUMBERED_ZONE_CORE
    from rlpe.stratigraphy import _BIOZONE_RE

    # the stratigraphy pattern is composed from the shared core
    assert NUMBERED_ZONE_CORE in _BIOZONE_RE.pattern


# ---------------------------------------------------------------------------
# A11 follow-up — italic-boundary period artifact in species normalization
# ---------------------------------------------------------------------------


def test_italic_boundary_period_folded_but_abbreviations_kept():
    """The eval must fold the PDF italic-boundary artifact
    'Genusname. sp.' → 'Genusname sp.' (Pouille 2014 pl. 2 fig. 9:
    gold 'Polyentactinia sp. cf. P. spinulenta' vs predicted
    'Polyentactinia. sp. cf P. spinulenta') WITHOUT touching
    legitimate single-letter genus abbreviations."""
    from rlpe.evaluation.metrics import _norm_species, _species_compatible

    gold = "Polyentactinia sp. cf. P. spinulenta"
    pred = "Polyentactinia. sp. cf. P. spinulenta"
    assert _norm_species(gold) == _norm_species(pred)
    # single-letter abbreviations are real taxonomy — untouched
    assert _norm_species("S. sp. A") == "S. sp. A"
    assert _norm_species("P. spinulenta") == "P. spinulenta"
    # the eval's comparison path feeds NORMALIZED strings to
    # _species_compatible — with the fold, the artifact pair matches
    assert _species_compatible(_norm_species(gold), _norm_species(pred))


# ---------------------------------------------------------------------------
# B5 — caption parser cache returns caller-isolated copies
# ---------------------------------------------------------------------------


def test_regex_parse_caption_cached_and_isolated():
    from rlpe.semantic_engine import _regex_parse_caption

    cap = "figs 1-3. Entactinia itsukichiensis: smooth shell."
    a = _regex_parse_caption(cap)
    b = _regex_parse_caption(cap)
    assert a == b and a is not b
    a[0].labels.append("XX")
    c = _regex_parse_caption(cap)
    assert c[0].labels == ["1", "2", "3"], "cache must not leak caller mutations"


# ---------------------------------------------------------------------------
# D1 — failed-PDF single retry is wired into run() (source-pinned: the
# behavioural path requires a full batch run with a flaky submit_fn)
# ---------------------------------------------------------------------------


def test_run_retries_failed_pdf_once():
    from pathlib import Path

    src = pipeline_module_source("runtime_streaming")
    assert "retry also failed for" in src
    assert "retry_rows = submit_fn(pdf)" in src
    assert "for _r in retry_rows:" in src
    assert "cancel_event is not None and cancel_event.is_set()" in src
