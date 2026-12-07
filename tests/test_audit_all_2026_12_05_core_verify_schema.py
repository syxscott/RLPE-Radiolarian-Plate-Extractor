"""Core audit regressions: verification gates and published schema invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rlpe.provenance.stamp import build_provenance
from rlpe.schema_models import FigureRecord, PanelRecord, ProvenanceRecord, RunOutput
from rlpe.verify import CONTRADICTED, check_consensus, verify_rows


def _panel(**overrides) -> PanelRecord:
    values = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": None,
        "species": "Genus species",
        "panel_path": None,
        "bbox": None,
        "confidence": 0.8,
    }
    values.update(overrides)
    return PanelRecord(**values)


def _run(panels: list[PanelRecord]) -> RunOutput:
    provenance = ProvenanceRecord(**build_provenance().to_dict())
    return RunOutput(provenance=provenance, panels=panels)


def test_table_cell_sidecar_cannot_bypass_panel_species_gate() -> None:
    row = {
        "paper_id": "p1",
        "figure_id": "f1",
        "panel_id": "1",
        "species": "Genus species",
        "metadata": {
            "consensus": {
                "kind": "table_cell",
                "models": ["model-a", "model-b"],
                "present": True,
                "species": [],
            }
        },
    }

    assert check_consensus(row).state == CONTRADICTED


def test_table_cell_sidecar_still_confirms_real_range_chart_row() -> None:
    row = {
        "paper_id": "p1",
        "figure_id": "_table_occ_0001",
        "panel_id": None,
        "species": "Genus species",
        "metadata": {
            "occurrence_source": "range_chart",
            "table_occ": {"section": "A"},
            "consensus": {
                "kind": "table_cell",
                "models": ["model-a", "model-b"],
                "present": True,
            },
        },
    }

    assert check_consensus(row).state == "confirmed"


def test_run_output_preserves_distinct_none_panel_records() -> None:
    first = _panel(panel_path="/a.png", species="Genus first", bbox=[0, 0, 10, 10])
    second = _panel(panel_path="/b.png", species="Genus second", bbox=[10, 10, 20, 20])

    assert len(_run([first, second]).panels) == 2


def test_run_output_still_drops_exact_none_panel_duplicates() -> None:
    first = _panel(panel_path="/a.png", species="Genus species", bbox=[0, 0, 10, 10])
    duplicate = _panel(panel_path="/a.png", species="Genus species", bbox=[0, 0, 10, 10])

    assert len(_run([first, duplicate]).panels) == 1


@pytest.mark.parametrize("bbox", [[10, 10, 5, 20], [10, 10, 20, 5], [10, 10, 10, 20]])
def test_figure_bbox_requires_ordered_corner_coordinates(bbox: list[int]) -> None:
    with pytest.raises(ValidationError):
        FigureRecord(figure_id="f1", paper_id="p1", bbox=bbox)


@pytest.mark.parametrize("bbox", [[10, 10, 5, 20], [10, 10, 20, 5], [10, 10, 10, 20]])
def test_panel_bbox_requires_ordered_corner_coordinates(bbox: list[int]) -> None:
    with pytest.raises(ValidationError):
        _panel(bbox=bbox)


def test_verify_rows_initializes_none_metadata() -> None:
    row = {"paper_id": "p1", "figure_id": "f1", "panel_id": "1", "metadata": None}

    rows, verifications = verify_rows([row], channels=(), policy="annotate")

    assert rows[0]["metadata"]["verification"]["panel_id"] == "1"
    assert rows[0]["metadata"]["emit_band"] == "annotate_only"
    assert len(verifications) == 1
