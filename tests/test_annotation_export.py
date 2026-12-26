import csv
import io
import json
from copy import deepcopy

import pytest
from openpyxl import load_workbook

from rlpe._schema_models import PanelRecord
from rlpe.annotation.export import export_csv_bundle, export_jsonl, export_xlsx
from rlpe.annotation.models import AnnotationState
from rlpe.annotation.rlpe_adapter import to_rlpe_records


@pytest.fixture
def state() -> AnnotationState:
    return AnnotationState(
        document_id="doc1",
        revision=3,
        specimen_cards={
            "s2": {
                "page_id": "p2",
                "region_id": "r2",
                "family": "Family two",
                "genus": "Genus",
                "species": "two",
                "figure_label": "Figure 4",
                "specimen_number": "2",
                "geo_context_id": "g1",
                "image_verified": True,
            },
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "paper_id": "paper1",
                "figure_id": "fig1",
                "panel_id": "A",
                "source_page": 2,
                "family": "Family one",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Figure 4",
                "specimen_number": "1",
                "geo_context_id": "g1",
                "notes": "待核对的标本",
            },
        },
        evidence={
            "e3": {
                "specimen_id": "s2",
                "source_kind": "region",
                "region_id": "r2",
                "data_type": "age_range",
                "value_json": {"start": 120, "end": 100, "unit": "Ma"},
            },
            "e2": {
                "specimen_id": "s1",
                "source_kind": "text",
                "text_anchor_id": "t1",
                "data_type": "locality",
                "value_json": {"name": "北京", "lon": 116.0, "lat": 40.0},
            },
            "e1": {
                "specimen_id": "s1",
                "source_kind": "region",
                "region_id": "r1",
                "data_type": "age_range",
                "value_json": {"start": 100, "end": 90, "unit": "Ma", "scheme": "ICS"},
                "unit": "Ma",
            },
        },
        geo_contexts={
            "g1": {
                "sample": "S7",
                "formation": "Example Formation",
                "country": "加拿大",
                "region": "British Columbia",
                "longitude": -131.5,
                "latitude": 53.2,
                "stage": "卡尼阶Carnian",
                "notes": "共享地质上下文",
            }
        },
        regions={
            "r2": {
                "page_id": "p2",
                "geometry_type": "rectangle",
                "geometry_json": {"type": "rectangle", "width": 20, "height": 30},
                "normalized_bbox": [0.4, 0.5, 0.2, 0.3],
                "pdf_bbox": [40, 50, 60, 80],
            },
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
                "text": "北京",
                "char_start": 0,
                "char_end": 2,
                "bbox_json": [0.1, 0.2, 0.3, 0.4],
                "source_kind": "ocr",
            }
        },
    )


def _validated_panel_bbox(record: dict) -> list[int] | None:
    return PanelRecord.model_validate(record).bbox


def test_jsonl_contains_evidence_and_context(state):
    text = export_jsonl(state)
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["specimen_id"] == "s1"
    assert rows[0]["evidence"][0]["data_type"] == "age_range"
    assert rows[0]["geo_context"]["sample"] == "S7"
    assert rows[0]["family"] == "Family one"
    assert rows[0]["genus"] == "Genus"
    assert rows[0]["species"] == "one"
    assert rows[0]["figure_label"] == "Figure 4"
    assert rows[0]["specimen_number"] == "1"


def test_evidence_backfill_fields_survive_tabular_and_rlpe_exports(state):
    fields = {
        "author": "Carter & Orchard",
        "occurrence": "bed 4",
        "locality": "City, 12.3 N, 45.6 E",
        "lithology": "limestone",
        "measurement": "3.5",
        "table_cell": "row 2, column 3",
        "other": "extra note",
        "scale_value": "250",
        "scale_unit": "μm",
    }
    state.specimen_cards["s1"].update(fields)

    jsonl_row = next(
        row for row in (json.loads(line) for line in export_jsonl(state).splitlines())
        if row["specimen_id"] == "s1"
    )
    for field, value in fields.items():
        assert jsonl_row[field] == value

    specimens = list(csv.DictReader(io.StringIO(export_csv_bundle(state)["specimens.csv"])))
    csv_row = next(row for row in specimens if row["specimen_id"] == "s1")
    for field, value in fields.items():
        assert csv_row[field] == value

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True)
    try:
        rows = list(workbook["specimens"].iter_rows(values_only=True))
        headers = rows[0]
        xlsx_row = next(
            dict(zip(headers, values, strict=True))
            for values in rows[1:]
            if values[headers.index("specimen_id")] == "s1"
        )
        for field, value in fields.items():
            assert xlsx_row[field] == value
    finally:
        workbook.close()

    record = next(
        record for record in to_rlpe_records(state)
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )
    provenance = record["metadata"]["llm_diagnostic"]
    for field, value in fields.items():
        assert provenance[field] == value


def test_jsonl_preserves_provenance_and_is_deterministic(state):
    first = export_jsonl(state)
    rows = [json.loads(line) for line in first.splitlines()]

    assert first == export_jsonl(state)
    assert "待核对的标本" in first
    assert rows[0]["document_id"] == "doc1"
    assert rows[0]["revision"] == 3
    assert rows[0]["page_id"] == "p1"
    assert rows[0]["region_id"] == "r1"
    assert rows[0]["region"]["id"] == "r1"
    assert rows[0]["geo_context_id"] == "g1"
    assert rows[0]["image_verified"] is False
    assert rows[1]["image_verified"] is True
    assert rows[0]["evidence"][0]["evidence_id"] == "e1"
    assert rows[0]["evidence"][0]["page_id"] == "p1"
    assert rows[0]["evidence"][0]["region_id"] == "r1"
    assert rows[0]["evidence"][1]["page_id"] == "p1"
    assert rows[0]["evidence"][1]["text_anchor_id"] == "t1"


def test_source_paper_is_injected_into_all_export_formats(state):
    source_paper = "Carter & Orchard 2013 Carnian-Norian"

    jsonl_rows = [
        json.loads(line) for line in export_jsonl(state, source_paper=source_paper).splitlines()
    ]
    assert all(row["source_paper"] == source_paper for row in jsonl_rows)

    bundle = export_csv_bundle(state, source_paper=source_paper)
    specimens = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    assert all(row["source_paper"] == source_paper for row in specimens)

    workbook = load_workbook(
        io.BytesIO(export_xlsx(state, source_paper=source_paper)), read_only=True
    )
    try:
        rows = list(workbook["specimens"].iter_rows(values_only=True))
        headers = rows[0]
        source_index = headers.index("source_paper")
        assert all(row[source_index] == source_paper for row in rows[1:])
    finally:
        workbook.close()

    records = to_rlpe_records(state, source_paper=source_paper)
    assert all(record["paper_id"] == source_paper for record in records)
    assert all(
        record["metadata"]["llm_diagnostic"]["source_paper"] == source_paper for record in records
    )


def test_empty_state_exports_headers_only():
    state = AnnotationState(document_id="empty", revision=0)

    assert export_jsonl(state) == ""
    bundle = export_csv_bundle(state)
    assert set(bundle) == {"specimens.csv", "evidence.csv", "geo_contexts.csv"}
    for text in bundle.values():
        assert len(list(csv.reader(io.StringIO(text)))) == 1

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True)
    assert workbook.sheetnames == ["specimens", "evidence", "geo_contexts"]
    assert all(ws.max_row == 1 for ws in workbook.worksheets)


def test_csv_bundle_has_normalized_tables_and_one_shared_context(state):
    bundle = export_csv_bundle(state)

    assert set(bundle) == {"specimens.csv", "evidence.csv", "geo_contexts.csv"}
    specimens = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    evidence = list(csv.DictReader(io.StringIO(bundle["evidence.csv"])))
    contexts = list(csv.DictReader(io.StringIO(bundle["geo_contexts.csv"])))

    assert [row["specimen_id"] for row in specimens] == ["s1", "s2"]
    assert specimens[0]["geo_context_id"] == "g1"
    assert specimens[0]["image_verified"] == "false"
    assert specimens[1]["image_verified"] == "true"
    assert [row["evidence_id"] for row in evidence] == ["e1", "e2", "e3"]
    assert evidence[0]["page_id"] == "p1"
    assert evidence[0]["region_id"] == "r1"
    assert evidence[1]["page_id"] == "p1"
    assert evidence[1]["text_anchor_id"] == "t1"
    assert json.loads(evidence[0]["value_json"])["start"] == 100
    assert len(contexts) == 1
    assert contexts[0]["geo_context_id"] == "g1"
    assert contexts[0]["sample"] == "S7"
    assert contexts[0]["country"] == "加拿大"
    assert contexts[0]["region"] == "British Columbia"
    assert contexts[0]["longitude"] == "-131.5"
    assert contexts[0]["latitude"] == "53.2"
    assert contexts[0]["stage"] == "卡尼阶Carnian"
    assert specimens[0]["family"] == "Family one"
    assert specimens[0]["genus"] == "Genus"
    assert specimens[0]["species"] == "one"
    assert specimens[0]["figure_label"] == "Figure 4"
    assert specimens[0]["specimen_number"] == "1"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r", "\n", "＝"])
def test_csv_escapes_formula_like_text_without_changing_jsonl_or_xlsx(state, prefix):
    value = f"{prefix}=1+1" if prefix in "\t\r\n" else f"{prefix}1+1"
    state.specimen_cards["s1"]["notes"] = value

    specimens = list(csv.DictReader(io.StringIO(export_csv_bundle(state)["specimens.csv"])))
    assert specimens[0]["notes"] == f"'{value}"

    jsonl_rows = [json.loads(line) for line in export_jsonl(state).splitlines()]
    assert jsonl_rows[0]["notes"] == value

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), data_only=False)
    try:
        worksheet = workbook["specimens"]
        headers = [cell.value for cell in worksheet[1]]
        notes_cell = worksheet.cell(row=2, column=headers.index("notes") + 1)
        # xlsxwriter escapes a bare CR using the OOXML _x000D_ encoding.
        assert notes_cell.value == value.replace("\r", "_x000D_")
        assert notes_cell.data_type == "s"
    finally:
        workbook.close()


def test_csv_keeps_numeric_values_and_non_formula_text_unchanged(state):
    state.evidence["e1"]["value_json"] = -2
    state.specimen_cards["s1"]["notes"] = "A+B"

    bundle = export_csv_bundle(state)
    specimens = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    evidence = list(csv.DictReader(io.StringIO(bundle["evidence.csv"])))

    assert evidence[0]["value_json"] == "-2"
    assert specimens[0]["notes"] == "A+B"


def test_xlsx_has_three_matching_sheets(state):
    data = export_xlsx(state)

    assert isinstance(data, bytes)
    assert data.startswith(b"PK")
    workbook = load_workbook(io.BytesIO(data), read_only=True)
    assert workbook.sheetnames == ["specimens", "evidence", "geo_contexts"]

    specimens = list(workbook["specimens"].iter_rows(values_only=True))
    evidence = list(workbook["evidence"].iter_rows(values_only=True))
    contexts = list(workbook["geo_contexts"].iter_rows(values_only=True))

    specimen_headers = specimens[0]
    specimen_row = dict(zip(specimen_headers, specimens[1], strict=True))
    assert specimen_row["specimen_id"] == "s1"
    assert specimen_row["family"] == "Family one"
    assert specimen_row["genus"] == "Genus"
    assert specimen_row["species"] == "one"
    assert specimen_row["figure_label"] == "Figure 4"
    assert specimen_row["specimen_number"] == "1"

    evidence_headers = evidence[0]
    evidence_row = dict(zip(evidence_headers, evidence[1], strict=True))
    assert evidence_row["evidence_id"] == "e1"
    assert evidence_row["page_id"] == "p1"
    assert evidence_row["data_type"] == "age_range"

    context_headers = contexts[0]
    context_row = dict(zip(context_headers, contexts[1], strict=True))
    assert context_row["geo_context_id"] == "g1"
    assert context_row["sample"] == "S7"
    assert context_row["country"] == "加拿大"
    assert context_row["region"] == "British Columbia"
    assert context_row["longitude"] == -131.5
    assert context_row["latitude"] == 53.2
    assert context_row["stage"] == "卡尼阶Carnian"


def test_evidence_tables_include_geo_context_id(state):
    bundle = export_csv_bundle(state)
    evidence = list(csv.DictReader(io.StringIO(bundle["evidence.csv"])))
    by_id = {row["evidence_id"]: row for row in evidence}
    assert by_id["e1"]["geo_context_id"] == "g1"
    assert by_id["e2"]["geo_context_id"] == "g1"
    assert by_id["e3"]["geo_context_id"] == "g1"

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True)
    try:
        rows = list(workbook["evidence"].iter_rows(values_only=True))
        headers = rows[0]
        exported = [dict(zip(headers, row, strict=True)) for row in rows[1:]]
    finally:
        workbook.close()
    assert {row["evidence_id"]: row["geo_context_id"] for row in exported} == {
        "e1": "g1",
        "e2": "g1",
        "e3": "g1",
    }


def test_specimen_tables_include_legacy_classification_fields(state):
    fields = {
        "taxon_verbatim": "Genus cf. species",
        "taxon_normalized": "Genus species",
        "rank": "species",
        "qualifier": "cf.",
        "morphotype": "type A",
    }
    state.specimen_cards["s1"].update(fields)

    bundle = export_csv_bundle(state)
    specimens = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    csv_row = next(row for row in specimens if row["specimen_id"] == "s1")
    for field, value in fields.items():
        assert csv_row[field] == value

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True)
    try:
        rows = list(workbook["specimens"].iter_rows(values_only=True))
        headers = rows[0]
        xlsx_row = next(
            dict(zip(headers, values, strict=True))
            for values in rows[1:]
            if values[headers.index("specimen_id")] == "s1"
        )
    finally:
        workbook.close()
    for field, value in fields.items():
        assert xlsx_row[field] == value


def test_tabular_exports_json_encode_string_value_json(state):
    state.evidence["e1"]["value_json"] = "plain text"

    bundle = export_csv_bundle(state)
    evidence = list(csv.DictReader(io.StringIO(bundle["evidence.csv"])))
    csv_row = next(row for row in evidence if row["evidence_id"] == "e1")
    assert json.loads(csv_row["value_json"]) == "plain text"

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True)
    try:
        rows = list(workbook["evidence"].iter_rows(values_only=True))
        headers = rows[0]
        xlsx_row = next(
            dict(zip(headers, values, strict=True))
            for values in rows[1:]
            if values[headers.index("evidence_id")] == "e1"
        )
    finally:
        workbook.close()
    assert json.loads(xlsx_row["value_json"]) == "plain text"


def test_xlsx_rejects_cell_text_over_excel_limit(state):
    state.specimen_cards["s1"]["notes"] = "x" * 32768

    with pytest.raises(ValueError, match="32767"):
        export_xlsx(state)


def test_xlsx_rejects_number_outside_excel_numeric_range(state):
    state.geo_contexts["g1"]["longitude"] = 10**400

    with pytest.raises(ValueError, match="numeric range"):
        export_xlsx(state)


def test_xlsx_rejects_integer_that_loses_precision(state):
    value = 9007199254740993
    state.specimen_cards["s1"]["notes"] = value

    with pytest.raises(ValueError, match="cannot be represented exactly"):
        export_xlsx(state)

    jsonl_row = next(
        row
        for row in (json.loads(line) for line in export_jsonl(state).splitlines())
        if row["specimen_id"] == "s1"
    )
    assert jsonl_row["notes"] == value
    csv_rows = list(csv.DictReader(io.StringIO(export_csv_bundle(state)["specimens.csv"])))
    csv_row = next(row for row in csv_rows if row["specimen_id"] == "s1")
    assert csv_row["notes"] == str(value)


def test_xlsx_preserves_largest_exact_integer(state):
    value = 2**53
    state.specimen_cards["s1"]["notes"] = value

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True, data_only=True)
    try:
        rows = list(workbook["specimens"].iter_rows(values_only=True))
        headers = rows[0]
        row = next(
            dict(zip(headers, values, strict=True))
            for values in rows[1:]
            if values[headers.index("specimen_id")] == "s1"
        )
        assert row["notes"] == value
    finally:
        workbook.close()


def test_xlsx_writes_formula_like_notes_as_literal_text(state):
    state.specimen_cards["s1"]["notes"] = "=1+1"
    data = export_xlsx(state)

    workbook = load_workbook(io.BytesIO(data), data_only=False)
    worksheet = workbook["specimens"]
    headers = [cell.value for cell in worksheet[1]]
    notes_cell = worksheet.cell(row=2, column=headers.index("notes") + 1)
    assert notes_cell.value == "=1+1"
    assert notes_cell.data_type == "s"
    workbook.close()

    values_workbook = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    values_sheet = values_workbook["specimens"]
    assert values_sheet.cell(row=2, column=headers.index("notes") + 1).value == "=1+1"
    values_workbook.close()


def test_rlpe_adapter_maps_fields_and_preserves_annotation_source(state):
    records = to_rlpe_records(state)

    assert [record["metadata"]["llm_diagnostic"]["specimen_id"] for record in records] == [
        "s1",
        "s2",
    ]
    assert [record["panel_id"] for record in records] == ["A", "2"]
    assert [record["image_verified"] for record in records] == [False, True]
    for record in records:
        PanelRecord.model_validate(record)
        assert "panel_id" not in record["metadata"]
        assert record["metadata"]["llm_diagnostic"]["panel_id"] == record["panel_id"]
    record = records[0]
    provenance = record["metadata"]["llm_diagnostic"]
    assert record["paper_id"] == "paper1"
    assert record["figure_id"] == "fig1"
    assert record["panel_id"] == "A"
    assert record["species"] == "Genus one"
    assert record["label_text"] == "Figure 4.1"
    assert record["bbox"] is None
    assert provenance["region"]["pdf_bbox"] == [10, 20, 30, 40]
    assert provenance["region"]["normalized_bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert provenance["source_page"] == 2
    assert provenance["source"] == "annotation"
    assert provenance["document_id"] == "doc1"
    assert provenance["region_id"] == "r1"
    assert provenance["geo_context_id"] == "g1"
    assert provenance["revision"] == 3
    assert provenance["evidence"][0]["evidence_id"] == "e1"
    assert provenance["evidence"][0]["page_id"] == "p1"


@pytest.mark.parametrize("coordinate_field", ["pdf_bbox", "normalized_bbox"])
def test_rlpe_adapter_does_not_map_annotation_coordinates_to_pixel_bbox(state, coordinate_field):
    region = state.regions["r1"]
    region.pop("pdf_bbox", None)
    region.pop("normalized_bbox", None)
    region[coordinate_field] = (
        [10.5, 20.5, 30.5, 40.5] if coordinate_field == "pdf_bbox" else [0.1, 0.2, 0.3, 0.4]
    )

    records = to_rlpe_records(state)
    for record in records:
        PanelRecord.model_validate(record)
    record = records[0]

    assert record["bbox"] is None
    assert _validated_panel_bbox(record) is None
    assert (
        record["metadata"]["llm_diagnostic"]["region"][coordinate_field] == region[coordinate_field]
    )


@pytest.mark.parametrize(
    ("owner", "field"),
    [("card", "rlpe_bbox"), ("card", "bbox"), ("region", "rlpe_bbox"), ("region", "bbox")],
)
def test_rlpe_adapter_maps_explicit_valid_integer_pixel_bbox(state, owner, field):
    target = state.specimen_cards["s1"] if owner == "card" else state.regions["r1"]
    target[field] = [1, 2, 11, 22]

    records = to_rlpe_records(state)
    for record in records:
        PanelRecord.model_validate(record)
    record = records[0]

    assert record["bbox"] == [1, 2, 11, 22]
    assert _validated_panel_bbox(record) == [1, 2, 11, 22]


@pytest.mark.parametrize(
    "bbox",
    [
        [1.5, 2, 3, 4],
        [True, 2, 3, 4],
        [1, 2, 3],
        [-1, 2, 3, 4],
        [3, 2, 1, 4],
    ],
)
def test_rlpe_adapter_rejects_invalid_explicit_bbox(state, bbox):
    state.specimen_cards["s1"]["rlpe_bbox"] = bbox

    records = to_rlpe_records(state)
    for record in records:
        PanelRecord.model_validate(record)
    record = records[0]

    assert record["bbox"] is None
    assert _validated_panel_bbox(record) is None


def test_rlpe_adapter_does_not_invent_image_verified(state):
    records = to_rlpe_records(state)
    assert records[0]["image_verified"] is False
    state.specimen_cards["s1"]["image_verified"] = True
    assert to_rlpe_records(state)[0]["image_verified"] is True


def test_rlpe_image_verified_requires_literal_true(state):
    state.specimen_cards["s1"]["image_verified"] = 1
    assert to_rlpe_records(state)[0]["image_verified"] is False
    state.specimen_cards["s1"]["image_verified"] = "true"
    assert to_rlpe_records(state)[0]["image_verified"] is False


@pytest.mark.parametrize(
    "source_page", [True, False, "p2", "02", "２", " 2 ", "+2", 2.0]
)
def test_rlpe_source_page_rejects_boolean_and_noncanonical_values(state, source_page):
    state.specimen_cards["s1"]["source_page"] = source_page

    record = next(
        record
        for record in to_rlpe_records(state)
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )

    assert record["metadata"]["page_index"] is None


@pytest.mark.parametrize("blank", ["", "   "])
def test_rlpe_source_page_blank_falls_back_to_page_id(state, blank):
    state.specimen_cards["s1"]["source_page"] = blank
    state.specimen_cards["s1"]["page_id"] = "p3"

    record = next(
        record
        for record in to_rlpe_records(state)
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )

    assert record["metadata"]["llm_diagnostic"]["source_page"] == 3
    assert record["metadata"]["page_index"] == 2


def test_rlpe_adapter_coerces_numeric_identifiers_and_context(state):
    state.geo_contexts["g1"]["sample"] = 123
    state.specimen_cards["s1"]["sample_id"] = 456
    state.specimen_cards["s1"]["paper_id"] = 789
    state.specimen_cards["s1"]["panel_id"] = 12

    records = to_rlpe_records(state)
    for record in records:
        PanelRecord.model_validate(record)

    s1 = next(
        record
        for record in records
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )
    s2 = next(
        record
        for record in records
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s2"
    )
    assert s1["sample_id"] == "456"
    assert s1["paper_id"] == "789"
    assert s1["panel_id"] == "12"
    assert s2["sample_id"] == "123"


def test_all_exports_are_read_only(state):
    before = deepcopy(state.model_dump())

    export_jsonl(state)
    export_csv_bundle(state)
    export_xlsx(state)
    to_rlpe_records(state)

    assert state.model_dump() == before


def test_independent_geo_snapshot_exports_in_all_formats(state):
    snapshot = {
        "sample": "S9",
        "country": "加拿大",
        "region": "Guangxi",
        "longitude": 107.5,
        "latitude": 22.5,
        "stage": "长兴阶Changhsingian",
    }
    state.specimen_cards["s1"]["geo_context_id"] = None
    state.specimen_cards["s1"]["geo_context_snapshot"] = snapshot

    jsonl_rows = [json.loads(line) for line in export_jsonl(state).splitlines()]
    jsonl_s1 = next(row for row in jsonl_rows if row["specimen_id"] == "s1")
    assert jsonl_s1["geo_context_id"] is None
    assert jsonl_s1["geo_context"]["sample"] == "S9"

    contexts = list(csv.DictReader(io.StringIO(export_csv_bundle(state)["geo_contexts.csv"])))
    assert [row["geo_context_id"] for row in contexts] == ["g1", "snapshot:s1"]
    snapshot_row = next(row for row in contexts if row["geo_context_id"] == "snapshot:s1")
    assert snapshot_row["sample"] == "S9"
    assert snapshot_row["stage"] == "长兴阶Changhsingian"

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True, data_only=True)
    try:
        rows = list(workbook["geo_contexts"].iter_rows(values_only=True))
        headers = rows[0]
        exported = [dict(zip(headers, row, strict=True)) for row in rows[1:]]
        assert [row["geo_context_id"] for row in exported] == ["g1", "snapshot:s1"]
        assert exported[1]["sample"] == "S9"
    finally:
        workbook.close()

    records = to_rlpe_records(state)
    record_s1 = next(
        record for record in records if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )
    assert record_s1["geology_context_id"] == "snapshot:s1"
    assert record_s1["sample_id"] == "S9"
    assert record_s1["metadata"]["llm_diagnostic"]["geo_context"]["sample"] == "S9"


@pytest.mark.parametrize(
    ("legacy_name", "expected_species"),
    [
        ("Genus cf. species", "species"),
        ("Genus aff. species", "species"),
        ("Genus species cf. other", "species"),
        ("Genus sp.", ""),
    ],
)
def test_legacy_taxon_name_skips_qualifiers(state, legacy_name, expected_species):
    card = state.specimen_cards["s1"]
    for field in ("family", "genus", "species"):
        card.pop(field, None)
    card["taxon_normalized"] = legacy_name
    card["taxon_verbatim"] = legacy_name

    row = next(
        json.loads(line)
        for line in export_jsonl(state).splitlines()
        if json.loads(line)["specimen_id"] == "s1"
    )
    assert row["genus"] == "Genus"
    assert row["species"] == expected_species

    record = next(
        record
        for record in to_rlpe_records(state)
        if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s1"
    )
    assert record["species"] == (f"Genus {expected_species}" if expected_species else "Genus")
    assert record["metadata"]["llm_diagnostic"]["taxon_normalized"] == legacy_name
    assert record["metadata"]["llm_diagnostic"]["taxon_verbatim"] == legacy_name


def test_non_finite_coordinates_export_as_null(state):
    state.geo_contexts["g1"]["longitude"] = float("nan")
    state.geo_contexts["g1"]["latitude"] = float("inf")

    text = export_jsonl(state)
    assert "NaN" not in text
    assert "Infinity" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert all(row["geo_context"]["longitude"] is None for row in rows)
    assert all(row["geo_context"]["latitude"] is None for row in rows)

    contexts = list(csv.DictReader(io.StringIO(export_csv_bundle(state)["geo_contexts.csv"])))
    assert contexts[0]["longitude"] == ""
    assert contexts[0]["latitude"] == ""

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True, data_only=True)
    try:
        rows = list(workbook["geo_contexts"].iter_rows(values_only=True))
        headers = rows[0]
        context = dict(zip(headers, rows[1], strict=True))
        assert context["longitude"] is None
        assert context["latitude"] is None
    finally:
        workbook.close()


def test_rlpe_page_index_accepts_pN_page_ids(state):
    records = to_rlpe_records(state)
    record_s2 = next(
        record for record in records if record["metadata"]["llm_diagnostic"]["specimen_id"] == "s2"
    )
    assert record_s2["metadata"]["page_index"] == 1
    assert record_s2["metadata"]["llm_diagnostic"]["source_page"] == 2


def test_exports_include_image_filename_with_author_year(state):
    rows = [
        json.loads(line)
        for line in export_jsonl(
            state, source_paper="paper", author_year="Carter&Orchard2013"
        ).splitlines()
    ]
    assert [row["image_filename"] for row in rows] == [
        "Genus_one_Carter&Orchard2013_fig4_01.png",
        "Genus_two_Carter&Orchard2013_fig4_02.png",
    ]

    bundle = export_csv_bundle(state, source_paper="paper", author_year="Carter&Orchard2013")
    csv_rows = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    assert [row["image_filename"] for row in csv_rows] == [row["image_filename"] for row in rows]

    workbook = load_workbook(
        io.BytesIO(export_xlsx(state, source_paper="paper", author_year="Carter&Orchard2013")),
        read_only=True,
    )
    try:
        header = list(next(workbook["specimens"].iter_rows(min_row=1, max_row=1)))
        names = [cell.value for cell in header]
        assert "image_filename" in names
        column = names.index("image_filename") + 1
        assert workbook["specimens"].cell(row=2, column=column).value == rows[0]["image_filename"]
    finally:
        workbook.close()


def test_image_filename_is_null_when_region_is_missing(state):
    broken = deepcopy(state)
    broken.specimen_cards["s1"]["region_id"] = "missing"

    rows = [json.loads(line) for line in export_jsonl(broken, source_paper="paper").splitlines()]

    by_id = {row["specimen_id"]: row for row in rows}
    assert by_id["s1"]["image_filename"] is None
    assert by_id["s2"]["image_filename"] == "Genus_two_paper_fig4_02.png"


@pytest.mark.parametrize("bad_ref", [["r1"], {"id": "r1"}], ids=["list", "dict"])
def test_non_string_references_are_missing_in_all_exports(state, bad_ref):
    state.specimen_cards["s1"]["region_id"] = bad_ref
    state.specimen_cards["s1"]["geo_context_id"] = bad_ref
    state.evidence["e1"]["region_id"] = bad_ref
    state.evidence["e2"]["text_anchor_id"] = bad_ref
    state.evidence["e3"]["specimen_id"] = bad_ref
    before = deepcopy(state.model_dump())

    jsonl_rows = [json.loads(line) for line in export_jsonl(state).splitlines()]
    jsonl_s1 = next(row for row in jsonl_rows if row["specimen_id"] == "s1")
    assert jsonl_s1["region_id"] is None
    assert jsonl_s1["region"] is None
    assert jsonl_s1["geo_context_id"] is None
    assert jsonl_s1["geo_context"] is None
    jsonl_evidence = {item["evidence_id"]: item for item in jsonl_s1["evidence"]}
    assert jsonl_evidence["e1"]["region_id"] is None
    assert jsonl_evidence["e2"]["text_anchor_id"] is None

    bundle = export_csv_bundle(state)
    csv_specimens = list(csv.DictReader(io.StringIO(bundle["specimens.csv"])))
    csv_s1 = next(row for row in csv_specimens if row["specimen_id"] == "s1")
    assert csv_s1["region_id"] == ""
    assert csv_s1["geo_context_id"] == ""
    csv_evidence = {
        row["evidence_id"]: row for row in csv.DictReader(io.StringIO(bundle["evidence.csv"]))
    }
    assert csv_evidence["e1"]["region_id"] == ""
    assert csv_evidence["e2"]["text_anchor_id"] == ""
    assert csv_evidence["e3"]["specimen_id"] == ""

    workbook = load_workbook(io.BytesIO(export_xlsx(state)), read_only=True, data_only=True)
    try:
        specimen_rows = list(workbook["specimens"].iter_rows(values_only=True))
        specimen_headers = specimen_rows[0]
        xlsx_s1 = next(
            dict(zip(specimen_headers, values, strict=True))
            for values in specimen_rows[1:]
            if values[specimen_headers.index("specimen_id")] == "s1"
        )
        assert xlsx_s1["region_id"] is None
        assert xlsx_s1["geo_context_id"] is None
        evidence_rows = list(workbook["evidence"].iter_rows(values_only=True))
        evidence_headers = evidence_rows[0]
        xlsx_evidence = {
            values[evidence_headers.index("evidence_id")]: dict(
                zip(evidence_headers, values, strict=True)
            )
            for values in evidence_rows[1:]
        }
        assert xlsx_evidence["e1"]["region_id"] is None
        assert xlsx_evidence["e2"]["text_anchor_id"] is None
        assert xlsx_evidence["e3"]["specimen_id"] is None
    finally:
        workbook.close()

    record = next(record for record in to_rlpe_records(state) if record["panel_id"] == "A")
    diagnostic = record["metadata"]["llm_diagnostic"]
    assert diagnostic["region_id"] is None
    assert diagnostic["region"] is None
    assert diagnostic["geo_context_id"] is None
    assert diagnostic["geo_context"] is None
    diagnostic_evidence = {item["evidence_id"]: item for item in diagnostic["evidence"]}
    assert diagnostic_evidence["e1"]["region_id"] is None
    assert diagnostic_evidence["e2"]["text_anchor_id"] is None
    assert state.model_dump() == before
