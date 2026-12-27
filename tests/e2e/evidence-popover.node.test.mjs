import test from "node:test";
import assert from "node:assert/strict";
import * as evidencePopover from "../../web/js/annotation/evidence-popover.js";

const auditedTextTypes = [
    ["age_range", "年代 / 地层范围"],
    ["first_appearance", "首现"]
];

const existingTextTypes = [
    "author",
    "family",
    "genus",
    "species",
    "figure_label",
    "specimen_number",
    "occurrence",
    "formation",
    "member",
    "bed",
    "sample",
    "country",
    "region",
    "locality",
    "lithology",
    "longitude",
    "latitude",
    "stage",
    "notes",
    "scale",
    "measurement",
    "table_cell",
    "other"
];

function typeValues(dataTypes) {
    return dataTypes.map(([value]) => value);
}

test("text evidence options include audited types exactly once", () => {
    const { TEXT_DATA_TYPES } = evidencePopover;
    assert.ok(Array.isArray(TEXT_DATA_TYPES), "TEXT_DATA_TYPES should be exported");
    const values = typeValues(TEXT_DATA_TYPES);
    for (const [value, label] of auditedTextTypes) {
        assert.equal(values.filter((item) => item === value).length, 1, value);
        assert.deepEqual(TEXT_DATA_TYPES.find(([item]) => item === value), [value, label]);
    }
});

test("chart evidence options include every text option exactly once", () => {
    const { TEXT_DATA_TYPES, CHART_DATA_TYPES } = evidencePopover;
    assert.ok(Array.isArray(TEXT_DATA_TYPES), "TEXT_DATA_TYPES should be exported");
    assert.ok(Array.isArray(CHART_DATA_TYPES), "CHART_DATA_TYPES should be exported");
    const textValues = typeValues(TEXT_DATA_TYPES);
    const chartValues = typeValues(CHART_DATA_TYPES);
    assert.equal(new Set(chartValues).size, chartValues.length, "chart options must be unique");
    for (const value of [...textValues, ...auditedTextTypes.map(([item]) => item)]) {
        assert.equal(chartValues.filter((item) => item === value).length, 1, value);
    }
});

test("existing text evidence options remain available", () => {
    const { TEXT_DATA_TYPES } = evidencePopover;
    assert.ok(Array.isArray(TEXT_DATA_TYPES), "TEXT_DATA_TYPES should be exported");
    const values = typeValues(TEXT_DATA_TYPES);
    for (const value of existingTextTypes) {
        assert.equal(values.filter((item) => item === value).length, 1, value);
    }
    assert.deepEqual(TEXT_DATA_TYPES.find(([value]) => value === "table_cell"), ["table_cell", "表格单元格"]);
});
