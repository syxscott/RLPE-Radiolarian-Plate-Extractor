from __future__ import annotations

from copy import deepcopy

import pytest

from rlpe.annotation.models import AnnotationState, ValidationIssue
from rlpe.annotation.validation import (
    validate_chart_value,
    validate_evidence_payload,
    validate_state,
)


@pytest.fixture
def state() -> AnnotationState:
    return AnnotationState(
        document_id="doc1",
        revision=1,
        specimen_cards={
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "family": "Family",
                "genus": "Genus",
                "species": "species",
                "figure_label": "Figure 4",
                "specimen_number": "1",
                "geo_context_id": "g1",
            },
        },
        evidence={
            "e1": {
                "specimen_id": "s1",
                "region_id": "r1",
                "source_kind": "chart",
                "chart_type": "range_chart",
                "data_type": "age_range",
                "value_json": {
                    "start": 100,
                    "end": 90,
                    "unit": "Ma",
                    "uncertainty": 1,
                },
            },
        },
        geo_contexts={
            "g1": {
                "sample": "S7",
                "country": "加拿大",
                "region": "British Columbia",
                "longitude": -131.5,
                "latitude": 53.2,
                "stage": "卡尼阶Carnian",
            }
        },
        regions={
            "r1": {
                "page_id": "p1",
                "geometry_type": "rectangle",
                "geometry_json": {"type": "rectangle", "width": 10, "height": 20},
                "normalized_bbox": [0.1, 0.2, 0.3, 0.4],
                "pdf_bbox": [10, 20, 30, 40],
            },
        },
        text_anchors={
            "t1": {
                "page_id": "p1",
                "text": "Jurassic",
                "bbox_json": [0.1, 0.2, 0.3, 0.4],
            },
        },
    )


@pytest.fixture
def table_cell_payload() -> dict:
    return {
        "specimen_id": "s1",
        "region_id": "r1",
        "source_kind": "chart",
        "chart_type": "table",
        "data_type": "table_cell",
        "value_json": {
            "table": "TABLE 1",
            "row": "Capnuchosphaera colemani",
            "match_key": None,
            "column": "1",
            "value": "R",
            "page_no": 4,
            "legend": None,
        },
    }


def test_valid_state_has_no_issues_and_validation_does_not_mutate_it(state):
    before = deepcopy(state.model_dump())

    issues = validate_state(state)

    assert issues == []
    assert all(isinstance(issue, ValidationIssue) for issue in issues)
    assert state.model_dump() == before


@pytest.mark.parametrize("region_id", [None, "", "   "])
def test_missing_specimen_region_is_reported(state, region_id):
    state.specimen_cards["s1"]["region_id"] = region_id

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_region", "s1", "region_id"),
    ]


def test_dangling_specimen_region_is_reported(state):
    state.specimen_cards["s1"]["region_id"] = "missing"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_region", "s1", "region_id"),
    ]


def test_legacy_rank_and_qualifier_are_not_required(state):
    state.specimen_cards["s1"]["rank"] = ""
    state.specimen_cards["s1"]["qualifier"] = ""

    assert validate_state(state) == []


@pytest.mark.parametrize("stage", ["卡尼阶Carnian", "诺利阶Norian", "长兴阶Changhsingian"])
def test_permian_triassic_stage_labels_are_valid(state, stage):
    state.geo_contexts["g1"]["stage"] = stage

    assert validate_state(state) == []


def test_invalid_stage_is_reported(state):
    state.geo_contexts["g1"]["stage"] = "侏罗纪Jurassic"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_stage", "g1", "stage"),
    ]


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("longitude", -181, "invalid_longitude"),
        ("longitude", 181, "invalid_longitude"),
        ("latitude", -91, "invalid_latitude"),
        ("latitude", 91, "invalid_latitude"),
    ],
)
def test_invalid_geo_coordinates_are_reported(state, field, value, code):
    state.geo_contexts["g1"][field] = value

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        (code, "g1", field),
    ]


def test_dangling_geo_context_link_is_reported(state):
    state.specimen_cards["s1"]["geo_context_id"] = "missing"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_geo_context", "s1", "geo_context_id"),
    ]


def test_blank_geo_context_link_is_allowed_after_detach(state):
    state.specimen_cards["s1"]["geo_context_id"] = ""

    assert validate_state(state) == []


def test_duplicate_specimen_region_is_reported_on_later_card(state):
    state.specimen_cards["s2"] = deepcopy(state.specimen_cards["s1"])

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("duplicate_specimen", "s2", "region_id"),
    ]


@pytest.mark.parametrize(
    "bbox",
    [
        [-0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 1.1, 0.4],
        [0.1, 0.2, 0.3],
        [0.1, 0.2, float("nan"), 0.4],
        [0.1, 0.2, True, 0.4],
        [0.4, 0.2, 0.3, 0.4],
        [0.1, 0.4, 0.3, 0.2],
    ],
)
def test_invalid_normalized_region_coordinates_are_reported(state, bbox):
    state.regions["r1"]["normalized_bbox"] = bbox

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_normalized_bbox", "r1", "normalized_bbox"),
    ]


@pytest.mark.parametrize(
    "bbox",
    [
        [0, 0, 1, 1],
        [0.2, 0.2, 0.2, 0.4],
        [0.1, 0.3, 0.4, 0.3],
    ],
)
def test_normalized_region_boundaries_are_inclusive(state, bbox):
    state.regions["r1"]["normalized_bbox"] = bbox

    assert validate_state(state) == []


@pytest.mark.parametrize("bbox", [[0.2, 0.2, 0.2, 0.4], [0.1, 0.3, 0.4, 0.3]])
def test_text_anchor_bbox_allows_zero_width_or_height(state, bbox):
    state.text_anchors["t1"]["bbox_json"] = bbox

    assert validate_state(state) == []


@pytest.mark.parametrize(
    "bbox",
    [
        [30, 20, 10, 40],
        [10, 40, 30, 20],
        [-1, 20, 30, 40],
        [10, 20, 30],
        [10, 20, float("inf"), 40],
    ],
)
def test_invalid_pdf_region_coordinates_are_reported(state, bbox):
    state.regions["r1"]["pdf_bbox"] = bbox

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_pdf_bbox", "r1", "pdf_bbox"),
    ]


@pytest.mark.parametrize(
    "bbox",
    [
        [0.1, 0.2, 1.2, 0.4],
        [0.4, 0.2, 0.3, 0.4],
        [0.1, 0.4, 0.3, 0.2],
    ],
)
def test_invalid_text_anchor_coordinates_are_reported(state, bbox):
    state.text_anchors["t1"]["bbox_json"] = bbox

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_coordinate", "t1", "bbox_json"),
    ]


@pytest.mark.parametrize(
    ("field", "expected_code"),
    [
        ("page_id", "missing_text_anchor_page_id"),
        ("bbox_json", "missing_text_anchor_bbox"),
    ],
)
def test_text_evidence_anchor_requires_page_id_and_bbox(state, field, expected_code):
    state.evidence["e1"].update(
        {"source_kind": "text", "text_anchor_id": "t1", "value_json": {"text": "Jurassic"}}
    )
    state.evidence["e1"].pop("chart_type")
    state.text_anchors["t1"].pop(field)

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        (expected_code, "t1", field),
    ]


def test_empty_chart_value_is_reported_with_plan_code(state):
    state.evidence["e1"]["value_json"] = {}

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_chart_value", "e1", "value_json"),
    ]


def test_missing_chart_field_is_reported_with_nested_field(state):
    state.evidence["e1"]["value_json"].pop("unit")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_chart_field", "e1", "value_json.unit"),
    ]


def test_invalid_map_coordinate_is_reported_with_nested_field(state):
    state.evidence["e1"].update(
        {
            "chart_type": "map",
            "data_type": "locality",
            "value_json": {"lon": 181, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"},
        }
    )

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_coordinate", "e1", "value_json.lon"),
    ]


def test_missing_evidence_data_type_is_reported(state):
    state.evidence["e1"].pop("data_type")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_data_type", "e1", "data_type"),
    ]


def test_missing_non_chart_evidence_value_is_reported(state):
    state.evidence["e1"].update({"source_kind": "text", "text_anchor_id": "t1", "value_json": ""})
    state.evidence["e1"].pop("chart_type")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_evidence_value", "e1", "value_json"),
    ]


def test_dangling_evidence_region_is_reported(state):
    state.evidence["e1"]["region_id"] = "missing"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_region", "e1", "region_id"),
    ]


def test_dangling_evidence_specimen_is_reported(state):
    state.evidence["e1"]["specimen_id"] = "missing"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_specimen", "e1", "specimen_id"),
    ]


@pytest.mark.parametrize("specimen_id", [None, "", "   ", [], {}])
def test_missing_evidence_specimen_is_reported(state, specimen_id):
    state.evidence["e1"]["specimen_id"] = specimen_id

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_specimen", "e1", "specimen_id"),
    ]


def test_dangling_text_anchor_is_reported(state):
    state.evidence["e1"].update(
        {"source_kind": "text", "text_anchor_id": "missing", "value_json": {"text": "Jurassic"}}
    )
    state.evidence["e1"].pop("chart_type")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_text_anchor", "e1", "text_anchor_id"),
    ]


def test_chart_evidence_requires_region(state):
    state.evidence["e1"].pop("region_id")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_region", "e1", "region_id"),
    ]


def test_text_evidence_requires_text_anchor(state):
    state.evidence["e1"].update({"source_kind": "text", "value_json": {"text": "Jurassic"}})
    state.evidence["e1"].pop("chart_type")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_text_anchor", "e1", "text_anchor_id"),
    ]


def test_dangling_evidence_geo_context_is_reported(state):
    state.evidence["e1"]["geo_context_id"] = "missing"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("dangling_geo_context", "e1", "geo_context_id"),
    ]


def test_missing_evidence_source_kind_is_reported(state):
    state.evidence["e1"].pop("source_kind")

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("missing_source_kind", "e1", "source_kind"),
    ]


@pytest.mark.parametrize(
    ("source_kind", "expected_code"),
    [
        ([], "missing_source_kind"),
        ({}, "missing_source_kind"),
        (["text"], "invalid_source_kind"),
        ({"kind": "text"}, "invalid_source_kind"),
    ],
)
def test_malformed_evidence_source_kind_is_reported_without_crashing(
    state, source_kind, expected_code
):
    state.evidence["e1"]["source_kind"] = source_kind

    assert validate_evidence_payload(state.evidence["e1"]) == [expected_code]
    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        (expected_code, "e1", "source_kind"),
    ]


def test_non_object_chart_value_is_reported(state):
    state.evidence["e1"]["value_json"] = "100-90 Ma"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_chart_value", "e1", "value_json"),
    ]


def test_invalid_numeric_chart_field_is_reported(state):
    state.evidence["e1"]["value_json"]["start"] = "old"

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_chart_number", "e1", "value_json.start"),
    ]


def test_issue_order_is_deterministic(state):
    state.specimen_cards["z"] = deepcopy(state.specimen_cards["s1"])
    state.specimen_cards["z"].update({"region_id": "rz", "geo_context_snapshot": {"stage": "bad"}})
    state.specimen_cards["a"] = deepcopy(state.specimen_cards["s1"])
    state.specimen_cards["a"].update({"region_id": "ra", "geo_context_snapshot": {"stage": "bad"}})
    state.regions["rz"] = deepcopy(state.regions["r1"])
    state.regions["ra"] = deepcopy(state.regions["r1"])

    first = validate_state(state)
    second = validate_state(state)

    assert [(issue.aggregate_id, issue.code) for issue in first] == [
        ("a", "invalid_stage"),
        ("z", "invalid_stage"),
    ]
    assert first == second


def test_issues_are_sorted_globally_by_aggregate_id_code_and_field(state):
    state.specimen_cards["s1"]["geo_context_snapshot"] = {"stage": "bad"}
    state.evidence["a"] = deepcopy(state.evidence["e1"])
    state.evidence["a"].pop("source_kind")
    state.evidence["a"]["data_type"] = ""
    state.evidence["c"] = deepcopy(state.evidence["e1"])
    state.evidence["c"]["value_json"].pop("start")
    state.evidence["c"]["value_json"].pop("end")
    state.regions["m"] = deepcopy(state.regions["r1"])
    state.regions["m"]["normalized_bbox"] = [0.1, 0.2, 1.2, 0.4]
    state.text_anchors["b"] = deepcopy(state.text_anchors["t1"])
    state.text_anchors["b"]["bbox_json"] = [0.1, 0.2, 1.2, 0.4]

    issues = validate_state(state)

    assert [(issue.aggregate_id, issue.code, issue.field) for issue in issues] == [
        ("a", "missing_data_type", "data_type"),
        ("a", "missing_source_kind", "source_kind"),
        ("b", "invalid_coordinate", "bbox_json"),
        ("c", "missing_chart_field", "value_json.end"),
        ("c", "missing_chart_field", "value_json.start"),
        ("m", "invalid_normalized_bbox", "normalized_bbox"),
        ("s1", "invalid_stage", "stage"),
    ]


@pytest.mark.parametrize(
    ("preset", "value", "missing_field"),
    [
        ("range_chart", {"start": 100, "end": 90, "unit": "Ma", "uncertainty": 1}, "start"),
        ("range_chart", {"start": 100, "end": 90, "unit": "Ma", "uncertainty": 1}, "end"),
        ("range_chart", {"start": 100, "end": 90, "unit": "Ma", "uncertainty": 1}, "unit"),
        ("range_chart", {"start": 100, "end": 90, "unit": "Ma", "uncertainty": 1}, "uncertainty"),
        ("map", {"lon": 116, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"}, "lon"),
        ("map", {"lon": 116, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"}, "lat"),
        ("map", {"lon": 116, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"}, "place"),
        ("map", {"lon": 116, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"}, "crs"),
        ("scatter", {"x": 1, "y": 2, "value": 3, "unit": "mm", "series": "A"}, "x"),
        ("scatter", {"x": 1, "y": 2, "value": 3, "unit": "mm", "series": "A"}, "y"),
        ("scatter", {"x": 1, "y": 2, "value": 3, "unit": "mm", "series": "A"}, "value"),
        ("scatter", {"x": 1, "y": 2, "value": 3, "unit": "mm", "series": "A"}, "unit"),
        ("scatter", {"x": 1, "y": 2, "value": 3, "unit": "mm", "series": "A"}, "series"),
        ("table", {"row": "R1", "column": "C1", "value": 3, "unit": "mm"}, "row"),
        ("table", {"row": "R1", "column": "C1", "value": 3, "unit": "mm"}, "column"),
        ("table", {"row": "R1", "column": "C1", "value": 3, "unit": "mm"}, "value"),
        ("table", {"row": "R1", "column": "C1", "value": 3, "unit": "mm"}, "unit"),
    ],
)
def test_chart_preset_requires_every_declared_field(preset, value, missing_field):
    value = deepcopy(value)
    value.pop(missing_field)

    assert validate_chart_value(preset, value) == [f"missing_chart_field:{missing_field}"]


@pytest.mark.parametrize("empty_value", [None, "", "   ", {}, []])
def test_chart_preset_treats_empty_values_as_missing(empty_value):
    value = {"start": 100, "end": 90, "unit": empty_value, "uncertainty": 1}

    assert validate_chart_value("range_chart", value) == ["missing_chart_field:unit"]


@pytest.mark.parametrize(
    ("preset", "value"),
    [
        (
            "range_chart",
            {"start": 0, "end": 0, "unit": "Ma", "uncertainty": 0, "note": "extra"},
        ),
        ("map", {"lon": -180, "lat": 90, "place": "Boundary", "crs": "EPSG:4326"}),
        ("scatter", {"x": 0, "y": 0, "value": 0, "unit": "mm", "series": "A"}),
        ("table", {"row": "R1", "column": "C1", "value": 0, "unit": "count"}),
    ],
)
def test_valid_chart_values_accept_zero_boundaries_and_extra_fields(preset, value):
    assert validate_chart_value(preset, value) == []


@pytest.mark.parametrize("lon", [181, -181, True, "116", float("nan"), float("inf")])
def test_map_rejects_invalid_longitude(lon):
    value = {"lon": lon, "lat": 40, "place": "Beijing", "crs": "EPSG:4326"}

    assert validate_chart_value("map", value) == ["invalid_longitude"]


@pytest.mark.parametrize("lat", [91, -91, False, "40", float("nan"), float("-inf")])
def test_map_rejects_invalid_latitude(lat):
    value = {"lon": 116, "lat": lat, "place": "Beijing", "crs": "EPSG:4326"}

    assert validate_chart_value("map", value) == ["invalid_latitude"]


@pytest.mark.parametrize(
    ("preset", "value", "field"),
    [
        ("range_chart", {"start": "old", "end": 90, "unit": "Ma", "uncertainty": 1}, "start"),
        ("scatter", {"x": 1, "y": "two", "value": 3, "unit": "mm", "series": "A"}, "y"),
    ],
)
def test_numeric_chart_fields_reject_non_numbers(preset, value, field):
    assert validate_chart_value(preset, value) == [f"invalid_chart_number:{field}"]


def test_unknown_chart_preset_is_rejected():
    assert validate_chart_value("pie", {"value": 1}) == ["unknown_chart_preset"]


def test_chart_value_must_be_an_object():
    assert validate_chart_value("map", []) == ["chart_value_must_be_object"]


def test_table_cell_payload_has_no_validation_issues(state, table_cell_payload):
    state.evidence["e1"] = table_cell_payload

    assert validate_evidence_payload(table_cell_payload) == []
    assert validate_state(state) == []


@pytest.mark.parametrize("field", ["table", "row", "column", "value", "page_no"])
def test_table_cell_payload_requires_cell_fields(table_cell_payload, field):
    table_cell_payload["value_json"].pop(field)

    assert validate_evidence_payload(table_cell_payload) == [f"missing_chart_field:{field}"]


def test_legacy_table_payload_still_requires_unit(table_cell_payload):
    table_cell_payload["data_type"] = "measurement"

    assert validate_evidence_payload(table_cell_payload) == ["missing_chart_field:unit"]


@pytest.mark.parametrize(
    ("chart_type", "value_json", "expected"),
    [
        (
            "range_chart",
            {"start": 100, "end": 90, "uncertainty": 1},
            ["missing_chart_field:unit"],
        ),
        (
            "map",
            {"lon": 116, "lat": 40, "place": "Beijing"},
            ["missing_chart_field:crs"],
        ),
        (
            "scatter",
            {"x": 1, "y": 2, "value": 3, "series": "A"},
            ["missing_chart_field:unit"],
        ),
    ],
)
def test_table_cell_data_type_does_not_relax_other_chart_presets(chart_type, value_json, expected):
    payload = {
        "source_kind": "chart",
        "chart_type": chart_type,
        "data_type": "table_cell",
        "value_json": value_json,
    }

    assert validate_evidence_payload(payload) == expected


def test_valid_chart_evidence_payload_has_no_errors(state):
    assert validate_evidence_payload(state.evidence["e1"]) == []


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, ["missing_source_kind", "missing_data_type", "missing_evidence_value"]),
        (
            {"source_kind": "region", "data_type": "age_range", "value_json": {}},
            ["missing_evidence_value"],
        ),
        (
            {
                "source_kind": "chart",
                "chart_type": "range_chart",
                "data_type": "age_range",
                "value_json": {},
            },
            ["missing_chart_value"],
        ),
        (
            {"source_kind": "unknown", "data_type": "age_range", "value_json": {"value": 1}},
            ["invalid_source_kind"],
        ),
        (
            {"source_kind": "chart", "data_type": "age_range", "value_json": {"start": 1}},
            ["missing_chart_type"],
        ),
        (
            {
                "source_kind": "chart",
                "chart_type": "pie",
                "data_type": "age_range",
                "value_json": {"value": 1},
            },
            ["unknown_chart_preset"],
        ),
    ],
)
def test_evidence_payload_validation_returns_stable_codes(payload, expected):
    assert validate_evidence_payload(payload) == expected


def test_evidence_payload_must_be_an_object():
    assert validate_evidence_payload([]) == ["evidence_payload_must_be_object"]


def test_export_validation_issues_reuses_state_validation_without_mutating(state):
    from rlpe.annotation.export import validation_issues

    state.specimen_cards["s1"]["geo_context_snapshot"] = {"stage": "bad"}
    before = deepcopy(state.model_dump())

    assert validation_issues(state) == validate_state(state)
    assert state.model_dump() == before


def test_validation_issues_does_not_gate_existing_exports(state):
    from rlpe.annotation.export import (
        export_csv_bundle,
        export_jsonl,
        export_xlsx,
        validation_issues,
    )

    state.specimen_cards["s1"]["geo_context_snapshot"] = {"stage": "bad"}

    assert [issue.code for issue in validation_issues(state)] == ["invalid_stage"]
    assert export_jsonl(state).endswith("\n")
    assert set(export_csv_bundle(state)) == {"specimens.csv", "evidence.csv", "geo_contexts.csv"}
    assert export_xlsx(state).startswith(b"PK")


@pytest.mark.parametrize("snapshot", ["bad", 1, True, [1]])
def test_nonempty_non_object_geo_context_snapshot_is_reported(state, snapshot):
    state.specimen_cards["s1"]["geo_context_snapshot"] = snapshot

    issues = validate_state(state)

    assert [(issue.code, issue.aggregate_id, issue.field) for issue in issues] == [
        ("invalid_geo_context_snapshot", "s1", "geo_context_snapshot"),
    ]
