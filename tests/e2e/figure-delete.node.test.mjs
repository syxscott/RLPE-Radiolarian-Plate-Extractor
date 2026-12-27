import test from "node:test";
import assert from "node:assert/strict";
import { buildFigureDeletePlan } from "../../web/js/annotation/figure-delete.js";

function createState() {
    return {
        document_id: "doc-1",
        revision: 5,
        specimen_cards: {
            s1: { id: "s1", figure_label: "FIGURE 3", region_id: "r1", geo_context_id: "ctx-1" },
            s2: { id: "s2", figure_label: "FIGURE 3", region_id: "r2", geo_context_id: null },
            s3: { id: "s3", figure_label: "FIGURE 4", region_id: "r3", geo_context_id: "ctx-1" },
            s4: { id: "s4", figure_label: "FIGURE 4", region_id: "r4", geo_context_id: null }
        },
        evidence: {
            e1: { id: "e1", specimen_id: "s1", text_anchor_id: "ta1", region_id: "r1" },
            e2: { id: "e2", specimen_id: "s2", text_anchor_id: "ta2", region_id: null },
            e3: { id: "e3", specimen_id: "s3", text_anchor_id: "ta1", region_id: "r3" },
            e4: { id: "e4", specimen_id: "s4", text_anchor_id: "ta4", region_id: "r4" }
        },
        regions: { r1: {}, r2: {}, r3: {}, r4: {} },
        text_anchors: { ta1: {}, ta2: {}, ta4: {} },
        geo_contexts: { "ctx-1": {}, "ctx-2": {} }
    };
}

test("buildFigureDeletePlan 删除目标图版及其孤立依赖，保留共享对象", () => {
    const plan = buildFigureDeletePlan(createState(), "FIGURE 3");

    assert.deepEqual(plan.summary, {
        figure_label: "FIGURE 3",
        specimen_cards: 2,
        evidence: 2,
        regions: 2,
        text_anchors: 1,
        geo_contexts: 0
    });
    assert.deepEqual(plan.events.map((event) => event.aggregateType + ":" + event.aggregateId), [
        "evidence:e1",
        "evidence:e2",
        "specimen_card:s1",
        "specimen_card:s2",
        "region:r1",
        "region:r2",
        "text_anchor:ta2"
    ]);
    assert.ok(plan.events.every((event) => event.operation === "delete"));
    assert.ok(plan.events.every((event) => JSON.stringify(event.payload) === "{}"));
});

test("buildFigureDeletePlan 清理仅被目标证据使用的地质上下文", () => {
    const state = createState();
    state.specimen_cards.s3.geo_context_id = null;
    state.evidence.e3.geo_context_id = null;

    const plan = buildFigureDeletePlan(state, "FIGURE 3");

    assert.equal(plan.summary.geo_contexts, 1);
    assert.ok(plan.events.some((event) => event.aggregateType === "geo_context" && event.aggregateId === "ctx-1"));
});

test("buildFigureDeletePlan 对空图版或无匹配标本报错", () => {
    assert.throws(() => buildFigureDeletePlan(createState(), "  "), /figure_label/);
    assert.throws(() => buildFigureDeletePlan(createState(), "FIGURE 99"), /没有标本/);
});
