import test from "node:test";
import assert from "node:assert/strict";
import * as validation from "../../web/js/annotation/validation.js";
import { CHART_PRESETS, renderChartFields, validateChartValue as validateChartValueCodes } from "../../web/js/annotation/chart-tools.js";

const tableCellValue = {
    table: "TABLE 1",
    row: "Quadrisaturnalis quadrata",
    column: "1",
    value: "R",
    page_no: 4
};

const tableCellPayload = {
    specimen_id: "s1",
    region_id: "r1",
    source_kind: "chart",
    chart_type: "table",
    data_type: "table_cell",
    value_json: tableCellValue
};

const validCard = {
    region_id: "r1",
    family: "Family",
    genus: "Genus",
    species: "species",
    figure_label: "Figure 4",
    specimen_number: "1"
};

test("specimen cards do not require rank or qualifier", () => {
    const card = { ...validCard, taxon_verbatim: "Genus species cf. other" };
    assert.deepEqual(validation.validateSpecimenCard(card), []);
});

test("geo context accepts bilingual stages and coordinate boundaries", () => {
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "卡尼阶Carnian",
        longitude: -180,
        latitude: 90
    }, "g1"), []);
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "诺利阶Norian",
        longitude: 180,
        latitude: -90
    }, "g1"), []);
});

test("geo context rejects unknown stages and invalid coordinates", () => {
    assert.deepEqual(validation.validateGeoContextValues({
        stage: "Jurassic",
        longitude: 181,
        latitude: -91
    }, "g1").map((issue) => [issue.code, issue.aggregate_id, issue.field]), [
        ["invalid_stage", "g1", "stage"],
        ["invalid_longitude", "g1", "longitude"],
        ["invalid_latitude", "g1", "latitude"]
    ]);
    assert.deepEqual(validation.validateGeoContextValues({
        longitude: "-1.5",
        latitude: true
    }, "g1").map((issue) => issue.code), [
        "invalid_longitude",
        "invalid_latitude"
    ]);
});

test("specimen geo snapshots are validated with the specimen id", () => {
    const issues = validation.validateSpecimenCard({
        ...validCard,
        geo_context_snapshot: { stage: "invalid", longitude: 200 }
    }, null, "s1");
    assert.deepEqual(issues.map((issue) => [issue.code, issue.aggregate_id]), [
        ["invalid_stage", "s1"],
        ["invalid_longitude", "s1"]
    ]);
});

test("chart value validation accepts table_cell data type without unit", () => {
    assert.deepEqual(validateChartValueCodes("table", tableCellValue, "table_cell"), []);
});

test("table_cell evidence without unit has no validation issues", () => {
    assert.deepEqual(validation.validateEvidencePayload(tableCellPayload), []);
});

test("table_cell evidence requires page_no", () => {
    const value = { ...tableCellValue };
    delete value.page_no;
    const issues = validation.validateEvidencePayload({
        ...tableCellPayload,
        value_json: value
    }, null, "e1");
    assert.deepEqual(issues.map((issue) => [issue.code, issue.aggregate_id, issue.field]), [
        ["missing_chart_field", "e1", "value_json.page_no"]
    ]);
});

test("table preset uses table_cell data type and fields", () => {
    assert.equal(CHART_PRESETS.table.dataType, "table_cell");
    assert.deepEqual(CHART_PRESETS.table.fields, ["table", "row", "column", "value", "page_no"]);
});

test("table preset validates table_cell fields without an explicit data type", () => {
    assert.deepEqual(validateChartValueCodes("table", tableCellValue), []);
    for (const field of CHART_PRESETS.table.fields) {
        const value = { ...tableCellValue };
        delete value[field];
        assert.deepEqual(validateChartValueCodes("table", value), [`missing_chart_field:${field}`]);
    }
});

test("table preset renders labels for all table_cell fields", () => {
    const createElement = (tagName) => ({
        tagName,
        children: [],
        dataset: {},
        attributes: {},
        append(...children) {
            this.children.push(...children);
        },
        setAttribute(name, value) {
            this.attributes[name] = value;
        }
    });
    const document = {
        createElement,
        createDocumentFragment: () => createElement("#fragment")
    };
    const container = {
        ownerDocument: document,
        dataset: {},
        replaceChildren(fragment) {
            this.children = fragment.children;
        }
    };

    renderChartFields("table", container);

    assert.deepEqual(
        container.children.map((label) => label.children[0].textContent),
        ["表格", "行", "列", "数值", "表格页码"]
    );
    assert.deepEqual(
        container.children.map((label) => label.children[1].name),
        ["table", "row", "column", "value", "page_no"]
    );
});
