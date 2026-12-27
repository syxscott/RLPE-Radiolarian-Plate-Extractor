import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
    buildCellEventPlan,
    buildRowEventPlan,
    deterministicTableIds,
    filterNewPlans,
    tableCellKey
} from "../../web/js/annotation/table-batch.js";

const EVENT_KEYS = [
    "aggregate_id",
    "aggregate_type",
    "base_revision",
    "document_id",
    "event_id",
    "operation",
    "payload",
    "timestamp"
];

function cellInput(overrides = {}) {
    return {
        documentId: "doc1",
        baseRevision: 7,
        specimenId: "s1",
        table: "TABLE 1",
        row: "Capnuchosphaera colemani",
        matchKey: "capnuchosphaera colemani",
        column: "1",
        value: "R",
        pageNo: 4,
        bbox: [0.2, 0.4, 0.3, 0.5],
        legend: "R, rare (1-2)",
        ...overrides
    };
}

function rowInput(overrides = {}) {
    return {
        documentId: "doc1",
        baseRevision: 10,
        specimenId: "s1",
        table: "TABLE 4",
        row: "Row X",
        matchKey: null,
        columns: [],
        pageNo: 18,
        bboxes: [],
        legend: "x, present",
        ...overrides
    };
}

function evidenceForPlan(plan) {
    const evidence = plan.events.find((event) => event.aggregate_type === "evidence");
    return {
        specimen_id: evidence.payload.specimen_id,
        value_json: evidence.payload.value_json
    };
}

function assertValidOrderedBbox(bbox, label, { nonNegative = false } = {}) {
    assert.ok(Array.isArray(bbox), label + " 必须是数组");
    assert.equal(bbox.length, 4, label + " 必须是 4 个数");
    assert.ok(bbox.every((item) => typeof item === "number" && Number.isFinite(item)), label + " 只允许有限数");
    assert.ok(bbox[0] <= bbox[2] && bbox[1] <= bbox[3], label + " 必须有序");
    if (nonNegative) {
        assert.ok(bbox.every((item) => item >= 0), label + " 必须非负");
    }
}

test("brief: cell plan creates region then evidence with deterministic ids", async () => {
    const plan = await buildCellEventPlan({
        documentId: "doc1",
        baseRevision: 7,
        specimenId: "s1",
        table: "TABLE 1",
        row: "Capnuchosphaera colemani",
        matchKey: "capnuchosphaera colemani",
        column: "1",
        value: "R",
        pageNo: 4,
        bbox: [0.2, 0.4, 0.3, 0.5],
        legend: "R, rare (1-2)"
    });
    assert.equal(plan.events.length, 2);
    assert.equal(plan.events[0].aggregate_type, "region");
    assert.equal(plan.events[1].aggregate_type, "evidence");
    assert.deepEqual(plan.events[1].payload.value_json, {
        table: "TABLE 1",
        row: "Capnuchosphaera colemani",
        match_key: "capnuchosphaera colemani",
        column: "1",
        value: "R",
        page_no: 4,
        legend: "R, rare (1-2)"
    });
    const ids = await deterministicTableIds(plan.key);
    assert.equal(ids.regionId, plan.events[0].aggregate_id);
});

test("tableCellKey 稳定且各字段独立，不因分隔符拼接碰撞", () => {
    const base = { specimenId: "s1", table: "TABLE 1", row: "Row A", column: "1" };
    assert.equal(tableCellKey(base), tableCellKey({ ...base }));

    const variants = [
        { ...base, specimenId: "s2" },
        { ...base, table: "TABLE 2" },
        { ...base, row: "Row B" },
        { ...base, column: "2" }
    ];
    const keys = new Set([tableCellKey(base), ...variants.map((item) => tableCellKey(item))]);
    assert.equal(keys.size, 5);

    assert.equal(tableCellKey({ ...base, column: 1 }), tableCellKey(base));

    assert.notEqual(
        tableCellKey({ specimenId: "s1", table: "T", row: 'a","b', column: "c" }),
        tableCellKey({ specimenId: "s1", table: "T", row: "a", column: 'b","c' })
    );
    assert.notEqual(
        tableCellKey({ specimenId: "s1", table: "T", row: "a|b", column: "c" }),
        tableCellKey({ specimenId: "s1", table: "T", row: "a", column: "b|c" })
    );
    assert.notEqual(
        tableCellKey({ specimenId: "s1", table: "T", row: "a\tb", column: "c" }),
        tableCellKey({ specimenId: "s1", table: "T\ta", row: "b", column: "c" })
    );
});

test("tableCellKey 拒绝缺失或空白字段", () => {
    const base = { specimenId: "s1", table: "TABLE 1", row: "Row A", column: "1" };
    for (const field of ["specimenId", "table", "row", "column"]) {
        assert.throws(() => tableCellKey({ ...base, [field]: undefined }), TypeError);
        assert.throws(() => tableCellKey({ ...base, [field]: "   " }), TypeError);
    }
    assert.throws(() => tableCellKey(), TypeError);
    assert.throws(() => tableCellKey({ ...base, column: Number.NaN }), TypeError);
});

test("deterministicTableIds 返回稳定十六进制前缀 ID 并与手工 SHA-256 一致", async () => {
    const key = tableCellKey({ specimenId: "s1", table: "TABLE 1", row: "Row A", column: "1" });
    const first = await deterministicTableIds(key);
    const second = await deterministicTableIds(key);
    assert.deepEqual(first, second);

    const expectedHex = createHash("sha256").update(key, "utf8").digest("hex").slice(0, 16);
    assert.equal(first.regionId, `r_tbl_${expectedHex}`);
    assert.equal(first.evidenceId, `e_tbl_${expectedHex}`);
    assert.match(first.regionId, /^r_tbl_[0-9a-f]{16}$/);
    assert.match(first.evidenceId, /^e_tbl_[0-9a-f]{16}$/);
    assert.notEqual(first.regionId, first.evidenceId);

    const otherKey = tableCellKey({ specimenId: "s1", table: "TABLE 1", row: "Row B", column: "1" });
    const other = await deterministicTableIds(otherKey);
    assert.notEqual(other.regionId, first.regionId);
    assert.notEqual(other.evidenceId, first.evidenceId);

    await assert.rejects(() => deterministicTableIds(""), TypeError);
    await assert.rejects(() => deterministicTableIds("   "), TypeError);
    await assert.rejects(() => deterministicTableIds(null), TypeError);
});

test("buildCellEventPlan 产出完整的 region → evidence 事件信封与递增 base_revision", async () => {
    const plan = await buildCellEventPlan(cellInput());
    assert.equal(plan.events.length, 2);
    const [region, evidence] = plan.events;
    assert.deepEqual(Object.keys(region).sort(), EVENT_KEYS);
    assert.deepEqual(Object.keys(evidence).sort(), EVENT_KEYS);

    const ids = await deterministicTableIds(plan.key);
    for (const event of plan.events) {
        assert.equal(event.document_id, "doc1");
        assert.equal(event.operation, "create");
        assert.ok(Number.isFinite(Date.parse(event.timestamp)));
        assert.equal(event.timestamp, region.timestamp);
    }
    assert.equal(region.aggregate_id, ids.regionId);
    assert.equal(region.event_id, ids.regionId);
    assert.equal(region.base_revision, 7);
    assert.equal(evidence.aggregate_id, ids.evidenceId);
    assert.equal(evidence.event_id, ids.evidenceId);
    assert.equal(evidence.base_revision, 8);
    assert.equal(
        plan.key,
        tableCellKey({
            specimenId: "s1",
            table: "TABLE 1",
            row: "Capnuchosphaera colemani",
            column: "1"
        })
    );
});

test("buildCellEventPlan region 负载包含 page_id/normalized_bbox/pdf_bbox/viewport_bbox/rotation", async () => {
    const plan = await buildCellEventPlan(cellInput());
    const payload = plan.events[0].payload;
    assert.equal(payload.page_id, "p4");
    assert.equal(payload.geometry_type, "rectangle");
    assert.deepEqual(payload.normalized_bbox, [0.2, 0.4, 0.3, 0.5]);
    assertValidOrderedBbox(payload.normalized_bbox, "normalized_bbox");
    assert.ok(payload.normalized_bbox.every((item) => item >= 0 && item <= 1));
    assertValidOrderedBbox(payload.pdf_bbox, "pdf_bbox", { nonNegative: true });
    assertValidOrderedBbox(payload.viewport_bbox, "viewport_bbox", { nonNegative: true });
    assert.equal(payload.rotation, 0);
    assert.equal(payload.geometry_json.type, "rectangle");
    assert.equal(payload.geometry_json.x, 0.2);
    assert.equal(payload.geometry_json.y, 0.4);
    assert.ok(Math.abs(payload.geometry_json.width - 0.1) < 1e-12);
    assert.ok(Math.abs(payload.geometry_json.height - 0.1) < 1e-12);
    assert.deepEqual(payload.geometry_json.viewport_bbox, payload.viewport_bbox);
    assert.equal(payload.geometry_json.rotation, 0);

    // 默认 PDF/viewport 几何由同一个归一化 bbox 推导：x 不变、y 反向，宽高一致
    assert.ok(Math.abs(payload.pdf_bbox[0] - payload.viewport_bbox[0]) < 1e-9);
    assert.ok(Math.abs((payload.pdf_bbox[2] - payload.pdf_bbox[0]) - (payload.viewport_bbox[2] - payload.viewport_bbox[0])) < 1e-9);
    assert.ok(Math.abs((payload.pdf_bbox[3] - payload.pdf_bbox[1]) - (payload.viewport_bbox[3] - payload.viewport_bbox[1])) < 1e-9);
    assert.ok(Math.abs((payload.pdf_bbox[1] + payload.viewport_bbox[3]) - (payload.pdf_bbox[3] + payload.viewport_bbox[1])) < 1e-9);
});

test("buildCellEventPlan 优先使用调用方提供的 pdfBbox/viewportBbox/rotation", async () => {
    const plan = await buildCellEventPlan(cellInput({
        pdfBbox: [10, 20, 30, 40],
        viewportBbox: [100, 110, 120, 130],
        rotation: 90
    }));
    const payload = plan.events[0].payload;
    assert.deepEqual(payload.pdf_bbox, [10, 20, 30, 40]);
    assert.deepEqual(payload.viewport_bbox, [100, 110, 120, 130]);
    assert.equal(payload.rotation, 90);
    assert.deepEqual(payload.geometry_json.viewport_bbox, [100, 110, 120, 130]);
    assert.equal(payload.geometry_json.rotation, 90);

    await assert.rejects(buildCellEventPlan(cellInput({ pdfBbox: [-1, 0, 1, 1] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ pdfBbox: [1, 0, 2] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ viewportBbox: [10, 10, 5, 20] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ viewportBbox: "x" })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ rotation: Number.NaN })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ rotation: "90" })), TypeError);
});

test("buildCellEventPlan evidence 负载固定字段、source_note 与 region_id 关联", async () => {
    const plan = await buildCellEventPlan(cellInput());
    const [region, evidence] = plan.events;
    assert.deepEqual(Object.keys(evidence.payload).sort(), [
        "chart_type",
        "data_type",
        "region_id",
        "source_kind",
        "source_note",
        "specimen_id",
        "value_json"
    ]);
    assert.equal(evidence.payload.specimen_id, "s1");
    assert.equal(evidence.payload.source_kind, "chart");
    assert.equal(evidence.payload.chart_type, "table");
    assert.equal(evidence.payload.data_type, "table_cell");
    assert.equal(evidence.payload.region_id, region.aggregate_id);
    assert.equal(
        evidence.payload.source_note,
        "TABLE 1, PDF page 4, row Capnuchosphaera colemani, column 1"
    );
});

test("buildCellEventPlan matchKey 为 null 时保留表格原文 row 与 match_key: null", async () => {
    for (const matchKey of [null, undefined]) {
        const plan = await buildCellEventPlan(cellInput({ row: "Fontinella", matchKey }));
        const valueJson = plan.events[1].payload.value_json;
        assert.equal(valueJson.row, "Fontinella");
        assert.equal(valueJson.match_key, null);
        assert.equal(
            plan.key,
            tableCellKey({ specimenId: "s1", table: "TABLE 1", row: "Fontinella", column: "1" })
        );
    }

    const defaultLegend = await buildCellEventPlan(cellInput({ legend: undefined }));
    assert.equal(defaultLegend.events[1].payload.value_json.legend, null);

    await assert.rejects(buildCellEventPlan(cellInput({ matchKey: "   " })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ matchKey: 42 })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ legend: 42 })), TypeError);
});

test("buildCellEventPlan 保留 x/-/?/R/C/A 原文符号并拒绝空值", async () => {
    for (const value of ["R", "C", "A", "x", "-", "?", " R "]) {
        const plan = await buildCellEventPlan(cellInput({ value }));
        assert.equal(plan.events[1].payload.value_json.value, value);
    }
    for (const value of [null, undefined, "", "   ", "\t\n"]) {
        await assert.rejects(buildCellEventPlan(cellInput({ value })), TypeError);
    }
    for (const value of [true, {}, ["R"]]) {
        await assert.rejects(buildCellEventPlan(cellInput({ value })), TypeError);
    }
});

test("buildCellEventPlan 校验必填参数、递增基数与 bbox 数值", async () => {
    await assert.rejects(buildCellEventPlan(null), TypeError);
    await assert.rejects(buildCellEventPlan("bad"), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ documentId: "" })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ documentId: undefined })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ specimenId: " " })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ table: "" })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ row: "  " })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ column: "" })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ baseRevision: -1 })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ baseRevision: 1.5 })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ baseRevision: "7" })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ pageNo: 0 })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ pageNo: 4.5 })), TypeError);
    await assert.rejects(buildCellEventPlan(cellInput({ pageNo: "4" })), TypeError);

    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [0.2, 0.4, 0.3] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [-0.1, 0.4, 0.3, 0.5] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [0.5, 0.4, 0.3, 0.5] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [0.2, 0.6, 0.3, 0.5] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [0.2, 0.4, Number.NaN, 0.5] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: [0.2, 0.4, 1.2, 0.5] })), RangeError);
    await assert.rejects(buildCellEventPlan(cellInput({ bbox: { x: 1 } })), RangeError);

    const customTimestamp = "2026-12-26T00:00:00.000Z";
    const plan = await buildCellEventPlan(cellInput({ timestamp: customTimestamp }));
    assert.equal(plan.events[0].timestamp, customTimestamp);
    assert.equal(plan.events[1].timestamp, customTimestamp);
    await assert.rejects(buildCellEventPlan(cellInput({ timestamp: "" })), TypeError);
});

test("buildRowEventPlan 按列顺序生成 region/evidence 对并跳过空白列", async () => {
    const columns = [
        { key: "1", label: "1", value: "R" },
        { key: "2a", label: "2a", value: "" },
        "2b",
        { key: "2c", label: "2c", value: null },
        { key: "3", label: "3", value: "A" },
        { key: "4", label: "4", value: "   " },
        { key: "5", label: "5", value: "x" },
        { key: "6", label: "6", value: "-" },
        { key: "7", label: "7", value: "?" }
    ];
    const bboxes = [
        [0.10, 0.20, 0.12, 0.22],
        [0.12, 0.20, 0.14, 0.22],
        [0.14, 0.20, 0.16, 0.22],
        [0.16, 0.20, 0.18, 0.22],
        [0.18, 0.20, 0.20, 0.22],
        [0.20, 0.20, 0.22, 0.22],
        [0.24, 0.20, 0.26, 0.22],
        [0.26, 0.20, 0.28, 0.22],
        [0.28, 0.20, 0.30, 0.22]
    ];

    const rowPlan = await buildRowEventPlan(rowInput({ columns, bboxes, baseRevision: 10 }));
    const expected = [
        ["1", "R", 0],
        ["3", "A", 4],
        ["5", "x", 6],
        ["6", "-", 7],
        ["7", "?", 8]
    ];
    assert.equal(rowPlan.events.length, expected.length * 2);
    assert.equal(rowPlan.keys.length, expected.length);
    assert.equal(rowPlan.plans.length, expected.length);

    for (const [position, [column, value, bboxIndex]] of expected.entries()) {
        const region = rowPlan.events[position * 2];
        const evidence = rowPlan.events[position * 2 + 1];
        assert.equal(region.aggregate_type, "region");
        assert.equal(evidence.aggregate_type, "evidence");
        assert.equal(region.base_revision, 10 + position * 2);
        assert.equal(evidence.base_revision, 10 + position * 2 + 1);
        assert.deepEqual(region.payload.normalized_bbox, bboxes[bboxIndex]);
        assert.equal(region.payload.page_id, "p18");
        assert.equal(evidence.payload.value_json.table, "TABLE 4");
        assert.equal(evidence.payload.value_json.row, "Row X");
        assert.equal(evidence.payload.value_json.match_key, null);
        assert.equal(evidence.payload.value_json.column, column);
        assert.equal(evidence.payload.value_json.value, value);
        assert.equal(evidence.payload.value_json.page_no, 18);
        assert.equal(evidence.payload.value_json.legend, "x, present");
        assert.equal(evidence.payload.region_id, region.aggregate_id);

        const expectedKey = tableCellKey({ specimenId: "s1", table: "TABLE 4", row: "Row X", column });
        assert.equal(rowPlan.keys[position], expectedKey);
        const ids = await deterministicTableIds(expectedKey);
        assert.equal(region.aggregate_id, ids.regionId);
        assert.equal(evidence.aggregate_id, ids.evidenceId);
        assert.equal(rowPlan.plans[position].key, expectedKey);
        assert.deepEqual(rowPlan.plans[position].events, [region, evidence]);
    }

    assert.equal(new Set(rowPlan.events.map((event) => event.timestamp)).size, 1);
    assert.ok(rowPlan.events.every((event) => event.document_id === "doc1" && event.operation === "create"));
});

test("buildRowEventPlan 支持按列 key 索引的 bboxes 与列对象自带几何覆盖", async () => {
    const bboxes = {
        "88-SP-8A": {
            bbox: [0.30, 0.50, 0.32, 0.52],
            pdfBbox: [178.584, 404.107, 190.49, 420.945],
            viewportBbox: [150, 120, 162, 132],
            rotation: 90
        },
        "88-SP-9": [0.32, 0.50, 0.34, 0.52],
        "87 SHU 6 #1": [0.34, 0.50, 0.36, 0.52]
    };
    const rowPlan = await buildRowEventPlan(rowInput({
        table: "TABLE 1",
        row: "Capnuchosphaera colemani",
        matchKey: "capnuchosphaera colemani",
        baseRevision: 0,
        pageNo: 4,
        legend: "C, common (3-6)",
        columns: [
            { key: "88-SP-8A", label: "88-SP-8A", value: "C" },
            { key: "88-SP-9", label: "88-SP-9", value: "R" },
            { key: "87 SHU 6 #1", label: "87 SHU 6", value: "A" },
            {
                label: "2a",
                value: "x",
                bbox: [0.36, 0.50, 0.38, 0.52],
                pdfBbox: [214.3, 404.107, 226.2, 420.945],
                viewportBbox: [160, 120, 172, 132],
                rotation: 180
            },
            { key: "empty", label: "empty", value: "" }
        ],
        bboxes
    }));

    assert.equal(rowPlan.events.length, 8);
    assert.deepEqual(rowPlan.keys.map((key) => JSON.parse(key)[3]), ["88-SP-8A", "88-SP-9", "87 SHU 6 #1", "2a"]);

    const firstPayload = rowPlan.events[0].payload;
    assert.deepEqual(firstPayload.normalized_bbox, [0.30, 0.50, 0.32, 0.52]);
    assert.deepEqual(firstPayload.pdf_bbox, [178.584, 404.107, 190.49, 420.945]);
    assert.deepEqual(firstPayload.viewport_bbox, [150, 120, 162, 132]);
    assert.equal(firstPayload.rotation, 90);
    assert.equal(firstPayload.geometry_json.rotation, 90);

    const secondPayload = rowPlan.events[2].payload;
    assert.deepEqual(secondPayload.normalized_bbox, [0.32, 0.50, 0.34, 0.52]);
    assert.equal(secondPayload.rotation, 0);

    // 重复列名但 key 不同时，value_json.column 与自然键使用 key
    const thirdEvidence = rowPlan.events[5].payload;
    assert.equal(thirdEvidence.value_json.column, "87 SHU 6 #1");
    assert.equal(thirdEvidence.value_json.value, "A");

    // label 回退为列标识，并使用列对象自带几何
    const fourthRegionPayload = rowPlan.events[6].payload;
    assert.deepEqual(fourthRegionPayload.normalized_bbox, [0.36, 0.50, 0.38, 0.52]);
    assert.deepEqual(fourthRegionPayload.pdf_bbox, [214.3, 404.107, 226.2, 420.945]);
    assert.deepEqual(fourthRegionPayload.viewport_bbox, [160, 120, 172, 132]);
    assert.equal(fourthRegionPayload.rotation, 180);
    assert.equal(rowPlan.events[7].payload.value_json.column, "2a");
    assert.equal(rowPlan.events[7].payload.value_json.value, "x");
});

test("buildRowEventPlan 全空列返回空计划，缺失/非法输入报错", async () => {
    const empty = await buildRowEventPlan(rowInput({
        columns: ["1", { key: "2", value: "" }, { key: "3", value: "   " }, { key: "4", value: null }],
        bboxes: []
    }));
    assert.deepEqual(empty.events, []);
    assert.deepEqual(empty.keys, []);
    assert.deepEqual(empty.plans, []);

    const emptyNoBboxes = await buildRowEventPlan(rowInput({ columns: [], bboxes: undefined }));
    assert.deepEqual(emptyNoBboxes.events, []);

    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: undefined })),
        /缺少列 1/
    );
    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: [] })),
        /缺少列 1/
    );
    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: { "2": [0.1, 0.1, 0.2, 0.2] } })),
        /缺少列 1/
    );

    await assert.rejects(
        buildRowEventPlan(rowInput({
            columns: [{ key: "1", value: "R" }, { key: "1", value: "C" }],
            bboxes: [[0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]]
        })),
        /重复/
    );

    const dedupedEmpty = await buildRowEventPlan(rowInput({
        columns: [{ key: "1", value: "R" }, { key: "1", value: "" }],
        bboxes: [[0.1, 0.1, 0.2, 0.2]]
    }));
    assert.equal(dedupedEmpty.events.length, 2);

    await assert.rejects(buildRowEventPlan(null), TypeError);
    await assert.rejects(buildRowEventPlan(rowInput({ columns: "1" })), TypeError);
    await assert.rejects(buildRowEventPlan(rowInput({ columns: [{ value: "R" }], bboxes: [] })), TypeError);
    await assert.rejects(buildRowEventPlan(rowInput({ columns: [null], bboxes: [] })), TypeError);
    await assert.rejects(buildRowEventPlan(rowInput({ columns: [true], bboxes: [] })), TypeError);
    await assert.rejects(buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: "x" })), TypeError);
    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: {} }], bboxes: [[0.1, 0.1, 0.2, 0.2]] })),
        TypeError
    );
    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: [[0.9, 0.1, 0.2, 0.2]] })),
        RangeError
    );
    await assert.rejects(
        buildRowEventPlan(rowInput({
            columns: [{ key: "1", value: "R" }],
            bboxes: [{ bbox: [0.1, 0.1, 0.2, 0.2], pdfBbox: [-1, 0, 1, 1] }]
        })),
        RangeError
    );
    await assert.rejects(
        buildRowEventPlan(rowInput({ columns: [{ key: "1", value: "R" }], bboxes: [{ pdfBbox: [0, 0, 1, 1] }] })),
        /缺少列 1/
    );
    await assert.rejects(buildRowEventPlan(rowInput({ pageNo: 0 })), RangeError);
    await assert.rejects(buildRowEventPlan(rowInput({ baseRevision: -2 })), RangeError);
});

test("filterNewPlans 按自然键区分 fresh / skipped / conflicts，不静默覆盖", async () => {
    const freshPlan = await buildCellEventPlan(cellInput({ column: "2", value: "C" }));
    const samePlan = await buildCellEventPlan(cellInput());
    const conflictPlan = await buildCellEventPlan(cellInput({ value: "A" }));

    const existingEvidence = {
        e_existing: {
            id: "e_existing",
            specimen_id: "s1",
            source_kind: "chart",
            chart_type: "table",
            data_type: "table_cell",
            region_id: "r_existing",
            value_json: {
                table: "TABLE 1",
                row: "Capnuchosphaera colemani",
                match_key: "capnuchosphaera colemani",
                column: "1",
                value: "R",
                page_no: 4,
                legend: "R, rare (1-2)"
            },
            source_note: "TABLE 1, PDF page 4, row Capnuchosphaera colemani, column 1"
        },
        e_other_kind: {
            id: "e_other_kind",
            specimen_id: "s1",
            source_kind: "text",
            data_type: "occurrence",
            value_json: "Capnuchosphaera colemani"
        },
        e_manual_table: {
            id: "e_manual_table",
            specimen_id: "s1",
            source_kind: "chart",
            chart_type: "table",
            data_type: "table_cell",
            region_id: "r_manual",
            value_json: { row: "Capnuchosphaera colemani", column: "1", value: "R", unit: "" }
        }
    };

    const mapResult = filterNewPlans([freshPlan, samePlan], existingEvidence);
    assert.deepEqual(mapResult.fresh, [freshPlan]);
    assert.deepEqual(mapResult.skipped, [samePlan.key]);
    assert.deepEqual(mapResult.conflicts, []);

    const mapConflict = filterNewPlans([conflictPlan], existingEvidence);
    assert.deepEqual(mapConflict.fresh, []);
    assert.deepEqual(mapConflict.skipped, []);
    assert.deepEqual(mapConflict.conflicts, [conflictPlan.key]);

    const arrayResult = filterNewPlans([freshPlan, samePlan], Object.values(existingEvidence));
    assert.deepEqual(arrayResult.fresh, [freshPlan]);
    assert.deepEqual(arrayResult.skipped, [samePlan.key]);
    assert.deepEqual(arrayResult.conflicts, []);

    const arrayConflict = filterNewPlans([conflictPlan], Object.values(existingEvidence));
    assert.deepEqual(arrayConflict.fresh, []);
    assert.deepEqual(arrayConflict.skipped, []);
    assert.deepEqual(arrayConflict.conflicts, [conflictPlan.key]);

    const spreadState = {
        evidence: {
            [conflictPlan.key]: {
                id: conflictPlan.key,
                ...samePlan.events[1].payload,
                value_json: { ...samePlan.events[1].payload.value_json, value: "R" }
            }
        }
    };
    const spreadResult = filterNewPlans([samePlan], spreadState.evidence);
    assert.deepEqual(spreadResult.fresh, []);
    assert.deepEqual(spreadResult.skipped, [samePlan.key]);
    assert.deepEqual(spreadResult.conflicts, []);
});

test("filterNewPlans 对 specimen/table/row/column 任一字段变化都视为新计划", async () => {
    const existingEvidence = {
        e1: {
            specimen_id: "s1",
            value_json: {
                table: "TABLE 1",
                row: "Capnuchosphaera colemani",
                column: "1",
                value: "R"
            }
        }
    };
    const plans = [
        await buildCellEventPlan(cellInput({ specimenId: "s2" })),
        await buildCellEventPlan(cellInput({ table: "TABLE 2" })),
        await buildCellEventPlan(cellInput({ row: "Other row" })),
        await buildCellEventPlan(cellInput({ column: "9" }))
    ];
    const result = filterNewPlans(plans, existingEvidence);
    assert.equal(result.fresh.length, 4);
    assert.deepEqual(result.skipped, []);
    assert.deepEqual(result.conflicts, []);
    assert.deepEqual(result.fresh, plans);
});

test("filterNewPlans 对缺失证据集合返回全部 fresh", async () => {
    const plan = await buildCellEventPlan(cellInput());
    for (const existing of [undefined, null, {}]) {
        const result = filterNewPlans([plan], existing);
        assert.deepEqual(result.fresh, [plan]);
        assert.deepEqual(result.skipped, []);
        assert.deepEqual(result.conflicts, []);
    }
});

test("filterNewPlans 对重复候选与多值现有证据保守处理", async () => {
    const planR1 = await buildCellEventPlan(cellInput({ value: "R" }));
    const planR2 = await buildCellEventPlan(cellInput({ value: "R" }));
    const planA = await buildCellEventPlan(cellInput({ value: "A" }));

    const deduped = filterNewPlans([planR1, planR2], {});
    assert.deepEqual(deduped.fresh, [planR1]);
    assert.deepEqual(deduped.skipped, [planR1.key]);
    assert.deepEqual(deduped.conflicts, []);

    const duplicated = filterNewPlans([planR1, planA], {});
    assert.deepEqual(duplicated.fresh, []);
    assert.deepEqual(duplicated.skipped, []);
    assert.deepEqual(duplicated.conflicts, [planR1.key]);

    const multiExisting = {
        e1: {
            specimen_id: "s1",
            value_json: { table: "TABLE 1", row: "Capnuchosphaera colemani", column: "1", value: "R" }
        },
        e2: {
            specimen_id: "s1",
            value_json: { table: "TABLE 1", row: "Capnuchosphaera colemani", column: "1", value: "A" }
        }
    };
    const multi = filterNewPlans([planR1], multiExisting);
    assert.deepEqual(multi.fresh, []);
    assert.deepEqual(multi.skipped, []);
    assert.deepEqual(multi.conflicts, [planR1.key]);
});

test("filterNewPlans 支持精简计划对象并拒绝非法输入", async () => {
    const key = tableCellKey({ specimenId: "s1", table: "TABLE 1", row: "Row A", column: "1" });
    const shorthand = { key, value: "R" };
    const result = filterNewPlans([shorthand], {});
    assert.deepEqual(result.fresh, [shorthand]);

    assert.throws(() => filterNewPlans("bad", {}), TypeError);
    assert.throws(() => filterNewPlans([null], {}), TypeError);
    assert.throws(() => filterNewPlans([{ value: "R" }], {}), TypeError);
    assert.throws(() => filterNewPlans([{ key: "k", events: [] }], {}), TypeError);
    assert.throws(() => filterNewPlans([shorthand], "bad"), TypeError);

    const plan = await buildCellEventPlan(cellInput());
    const planWithoutValue = { key: plan.key, events: [plan.events[0]] };
    assert.throws(() => filterNewPlans([planWithoutValue], {}), TypeError);
});

test("rebaseEventPlans 将首/中/尾及多个重复列过滤后的 fresh plans 连续编号", async () => {
    const { rebaseEventPlans } = await import("../../web/js/annotation/table-batch.js");
    assert.equal(typeof rebaseEventPlans, "function");

    const columnKeys = ["1", "2a", "2b", "2c", "3", "4", "5", "6"];
    const cases = [
        { duplicates: ["1"], expectedColumns: ["2a", "2b", "2c", "3", "4", "5", "6"], revisions: [73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86] },
        { duplicates: ["2c"], expectedColumns: ["1", "2a", "2b", "3", "4", "5", "6"], revisions: [73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86] },
        { duplicates: ["6"], expectedColumns: ["1", "2a", "2b", "2c", "3", "4", "5"], revisions: [73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86] },
        { duplicates: ["1", "6"], expectedColumns: ["2a", "2b", "2c", "3", "4", "5"], revisions: [73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84] }
    ];

    for (const { duplicates, expectedColumns, revisions } of cases) {
        const rowPlan = await buildRowEventPlan(rowInput({
            baseRevision: 73,
            columns: columnKeys.map((key, index) => ({
                key,
                value: "xxxx",
                bbox: [index / 10, 0.2, index / 10 + 0.05, 0.22]
            }))
        }));
        const existingEvidence = Object.fromEntries(duplicates.map((column) => {
            const index = columnKeys.indexOf(column);
            return [column, evidenceForPlan(rowPlan.plans[index])];
        }));
        const filtered = filterNewPlans(rowPlan.plans, existingEvidence);
        assert.deepEqual(filtered.conflicts, []);
        assert.deepEqual(filtered.skipped, duplicates.map((column) => rowPlan.keys[columnKeys.indexOf(column)]));

        const originalFresh = structuredClone(filtered.fresh);
        const rebased = rebaseEventPlans(filtered.fresh, 73);
        const events = rebased.flatMap((plan) => plan.events);
        assert.deepEqual(events.map((event) => event.base_revision), revisions);
        assert.deepEqual(
            events.filter((event) => event.aggregate_type === "evidence").map((event) => event.payload.value_json.column),
            expectedColumns
        );
        assert.deepEqual(filtered.fresh, originalFresh, "rebase 不得修改原计划");

        for (const [planIndex, plan] of rebased.entries()) {
            const original = filtered.fresh[planIndex];
            assert.equal(plan.key, original.key);
            for (const [eventIndex, event] of plan.events.entries()) {
                const { base_revision: ignoredRevision, ...eventContent } = event;
                const { base_revision: originalRevision, ...originalContent } = original.events[eventIndex];
                assert.deepEqual(eventContent, originalContent, "rebase 只允许修改 base_revision");
            }
        }
    }
});

test("rebaseEventPlans 拒绝非法计划与 revision", async () => {
    const { rebaseEventPlans } = await import("../../web/js/annotation/table-batch.js");
    assert.equal(typeof rebaseEventPlans, "function");
    assert.throws(() => rebaseEventPlans(null, 0), TypeError);
    assert.throws(() => rebaseEventPlans([], -1), RangeError);
    assert.throws(() => rebaseEventPlans([{ events: [null] }], 0), TypeError);
});
