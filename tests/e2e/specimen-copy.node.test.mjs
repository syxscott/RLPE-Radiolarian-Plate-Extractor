import test from "node:test";
import assert from "node:assert/strict";
import {
    buildSpecimenCopyPlan,
    copySpecimenData,
    resolveGeoContextValues
} from "../../web/js/annotation/specimen-copy.js";

const TIMESTAMP = "2026-12-25T10:00:00.000Z";

function createState() {
    return {
        document_id: "doc-1",
        revision: 5,
        specimen_cards: {
            s1: {
                id: "s1",
                page_id: "p1",
                region_id: "r1",
                family: "Fam",
                genus: "Genus",
                species: "one",
                figure_label: "Plate 1",
                specimen_number: "1",
                image_verified: false,
                geo_context_id: "ctx-1",
                geo_context_snapshot: null
            },
            s2: {
                id: "s2",
                page_id: "p1",
                region_id: "r2",
                family: "",
                genus: "",
                species: "",
                figure_label: "Plate 1",
                specimen_number: "2",
                image_verified: false,
                geo_context_id: null,
                geo_context_snapshot: null
            }
        },
        evidence: {
            e1: {
                id: "e1",
                specimen_id: "s1",
                source_kind: "text",
                text_anchor_id: "ta1",
                data_type: "age_range",
                value_json: "Carnian",
                geo_context_id: "ctx-1"
            },
            e2: {
                id: "e2",
                specimen_id: "s2",
                source_kind: "region",
                region_id: "r2",
                data_type: "measurement",
                value_json: 1
            }
        },
        geo_contexts: {
            "ctx-1": {
                id: "ctx-1",
                sample: "S7",
                country: "加拿大",
                stage: "卡尼阶Carnian",
                notes: "n"
            }
        },
        regions: {},
        text_anchors: {}
    };
}

function nextIds() {
    let counter = 0;
    return () => `id-${++counter}`;
}

test("buildSpecimenCopyPlan 复制分类、地质与证据并排除目标自身字段", () => {
    const state = createState();

    const plan = buildSpecimenCopyPlan(state, "s1", "s2", { createId: nextIds() });

    assert.deepEqual(plan.cardPatch, {
        author: "",
        family: "Fam",
        genus: "Genus",
        species: "one",
        occurrence: "",
        locality: "",
        lithology: "",
        measurement: "",
        table_cell: "",
        other: "",
        scale_value: "",
        scale_unit: "",
        geo_context_id: null,
        geo_context: null,
        geo_context_snapshot: {
            sample: "S7",
            country: "加拿大",
            stage: "卡尼阶Carnian",
            notes: "n",
            id: "id-1"
        }
    });
    assert.equal(Object.hasOwn(plan.cardPatch, "figure_label"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "specimen_number"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "image_verified"), false);
    assert.equal(Object.hasOwn(plan.cardPatch, "region_id"), false);
    assert.equal(plan.evidencePayloads.length, 1);
    assert.equal(plan.evidencePayloads[0].aggregateId, "id-2");
    assert.deepEqual(plan.evidencePayloads[0].payload, {
        specimen_id: "s2",
        source_kind: "text",
        text_anchor_id: "ta1",
        data_type: "age_range",
        value_json: "Carnian"
    });
    assert.equal(plan.summary.geoFieldCount, 4);
    assert.equal(plan.summary.evidenceCount, 1);
    assert.equal(plan.summary.targetHasContent, true);
});

test("buildSpecimenCopyPlan 复制全部证据对应的标本字段", () => {
    const state = createState();
    const evidenceFields = {
        author: "Carter & Orchard",
        occurrence: "bed 4",
        locality: "City, 12.3 N, 45.6 E",
        lithology: "limestone",
        measurement: "3.5",
        table_cell: "row 2, column 3",
        other: "extra note",
        scale_value: "250",
        scale_unit: "μm"
    };
    Object.assign(state.specimen_cards.s1, evidenceFields);

    const plan = buildSpecimenCopyPlan(state, "s1", "s2", { createId: nextIds() });

    for (const [field, value] of Object.entries(evidenceFields)) {
        assert.equal(plan.cardPatch[field], value, field);
    }
});

test("buildSpecimenCopyPlan 拒绝源与目标相同或缺失", () => {
    const state = createState();

    assert.throws(() => buildSpecimenCopyPlan(state, "s1", "s1", {}), /不能把标本复制到它自己/);
    assert.throws(() => buildSpecimenCopyPlan(state, "missing", "s2", {}), /源标本不存在/);
    assert.throws(() => buildSpecimenCopyPlan(state, "s1", "missing", {}), /目标标本不存在/);
});

test("copySpecimenData 串行发送事件并更新本地状态", async () => {
    const state = createState();
    const events = [];
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    const plan = await copySpecimenData({
        state,
        sourceId: "s1",
        targetId: "s2",
        sendEvent,
        createId: nextIds(),
        now: () => TIMESTAMP
    });

    assert.equal(events.length, 2);
    assert.deepEqual(
        events.map(({ aggregate_type, aggregate_id, operation, base_revision }) => ({
            aggregate_type,
            aggregate_id,
            operation,
            base_revision
        })),
        [
            {
                aggregate_type: "specimen_card",
                aggregate_id: "s2",
                operation: "update",
                base_revision: 5
            },
            {
                aggregate_type: "evidence",
                aggregate_id: "id-2",
                operation: "create",
                base_revision: 6
            }
        ]
    );
    assert.equal(state.revision, 7);
    assert.equal(state.specimen_cards.s2.family, "Fam");
    assert.equal(state.specimen_cards.s2.geo_context_id, null);
    assert.equal(state.specimen_cards.s2.geo_context_snapshot.sample, "S7");
    assert.equal(state.specimen_cards.s2.figure_label, "Plate 1");
    assert.equal(state.specimen_cards.s2.geo_context_id, null);
    assert.equal(state.evidence["id-2"].specimen_id, "s2");
    assert.equal(state.evidence.e2.specimen_id, "s2");
    assert.equal(state.specimen_cards.s1.family, "Fam");
    assert.equal(state.specimen_cards.s1.geo_context_id, "ctx-1");
    assert.equal(plan.summary.evidenceCount, 1);
});

test("copySpecimenData 复制无地质数据源时清除目标旧内联地质字段", async () => {
    const state = createState();
    Object.assign(state.specimen_cards.s1, {
        geo_context_id: null,
        geo_context_snapshot: null
    });
    state.specimen_cards.s2.geo_context = {
        id: "legacy",
        formation: "Old formation",
        sample: "Old sample"
    };
    const events = [];
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    const plan = await copySpecimenData({
        state,
        sourceId: "s1",
        targetId: "s2",
        sendEvent,
        createId: nextIds(),
        now: () => TIMESTAMP
    });

    assert.equal(plan.cardPatch.geo_context, null);
    assert.deepEqual(plan.cardPatch.geo_context_snapshot, { id: "id-1" });
    assert.equal(events[0].payload.geo_context, null);
    assert.equal(state.specimen_cards.s2.geo_context, null);
    assert.deepEqual(state.specimen_cards.s2.geo_context_snapshot, { id: "id-1" });
    assert.equal(resolveGeoContextValues(state, state.specimen_cards.s2), null);
});

test("copySpecimenData 中途失败时逆序删除已创建的证据", async () => {
    const state = createState();
    state.evidence.e3 = {
        id: "e3",
        specimen_id: "s1",
        source_kind: "region",
        region_id: "r1",
        data_type: "occurrence",
        value_json: "present"
    };
    const events = [];
    let evidenceCreates = 0;
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        if (event.aggregate_type === "evidence" && event.operation === "create") {
            evidenceCreates += 1;
            if (evidenceCreates === 2) {
                return { ok: false, revision: state.revision, error: "reject_second" };
            }
        }
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    await assert.rejects(
        copySpecimenData({
            state,
            sourceId: "s1",
            targetId: "s2",
            sendEvent,
            createId: nextIds(),
            now: () => TIMESTAMP
        }),
        /reject_second/
    );

    const deleteEvents = events.filter((event) => event.operation === "delete");
    assert.equal(deleteEvents.length, 1);
    assert.equal(deleteEvents[0].aggregate_type, "evidence");
    assert.equal(deleteEvents[0].aggregate_id, "id-2");
    assert.equal(Object.hasOwn(state.evidence, "id-2"), false);
    assert.equal(Object.hasOwn(state.evidence, "id-3"), false);
    assert.equal(state.specimen_cards.s2.family, "Fam");
});

test("copySpecimenData 失败响应同步 revision 后使用最新值补偿删除", async () => {
    const state = createState();
    state.evidence.e3 = {
        id: "e3",
        specimen_id: "s1",
        source_kind: "region",
        region_id: "r1",
        data_type: "occurrence",
        value_json: "present"
    };
    const events = [];
    let evidenceCreates = 0;
    let revisionAtCompensation = null;
    const sendEvent = async (event) => {
        events.push(structuredClone(event));
        if (event.aggregate_type === "evidence" && event.operation === "create") {
            evidenceCreates += 1;
            if (evidenceCreates === 2) {
                return { ok: false, revision: 99, error: { code: "reject_second" } };
            }
        }
        if (event.aggregate_type === "evidence" && event.operation === "delete") {
            revisionAtCompensation = state.revision;
            if (event.base_revision !== 99) {
                return { ok: false, revision: 99, error: { code: "stale_delete" } };
            }
        }
        return { ok: true, revision: state.revision + 1, aggregate_id: event.aggregate_id };
    };

    let failure;
    await assert.rejects(
        copySpecimenData({
            state,
            sourceId: "s1",
            targetId: "s2",
            sendEvent,
            createId: nextIds(),
            now: () => TIMESTAMP
        }),
        (error) => {
            failure = error;
            return true;
        }
    );

    const deleteEvents = events.filter((event) => event.operation === "delete");
    assert.equal(deleteEvents.length, 1);
    assert.equal(deleteEvents[0].aggregate_id, "id-2");
    assert.equal(deleteEvents[0].base_revision, 99);
    assert.equal(revisionAtCompensation, 99);
    assert.equal(state.revision, 100);
    assert.equal(Object.hasOwn(state.evidence, "id-2"), false);
    assert.equal(Object.hasOwn(state.evidence, "id-3"), false);
    assert.deepEqual(failure.compensationFailures, []);
    assert.equal(state.specimen_cards.s2.family, "Fam");
});

test("resolveGeoContextValues 忽略无有效字段的共享上下文并回退快照或旧内联对象", () => {
    const state = createState();
    state.geo_contexts.empty = {};
    state.geo_contexts.idOnly = { id: "idOnly" };

    for (const sharedId of ["empty", "idOnly"]) {
        assert.deepEqual(
            resolveGeoContextValues(state, {
                geo_context_id: sharedId,
                geo_context_snapshot: { id: "snapshot", sample: "S8" }
            }),
            { id: "snapshot", sample: "S8" }
        );
        assert.deepEqual(
            resolveGeoContextValues(state, {
                geo_context_id: sharedId,
                geo_context_snapshot: {},
                geo_context: { sample: "S9", country: "Legacy country" }
            }),
            { sample: "S9", country: "Legacy country" }
        );
    }
});

test("resolveGeoContextValues 依次解析旧链接、快照与旧内联对象", () => {
    const state = createState();

    assert.equal(resolveGeoContextValues(state, state.specimen_cards.s1).sample, "S7");
    assert.deepEqual(
        resolveGeoContextValues(state, { geo_context_id: null, geo_context_snapshot: { sample: "S8" } }),
        { sample: "S8" }
    );
    assert.deepEqual(
        resolveGeoContextValues(state, { geo_context_id: null, geo_context: { sample: "S9" } }),
        { sample: "S9" }
    );
    assert.deepEqual(
        resolveGeoContextValues(state, {
            geo_context_id: null,
            geo_context_snapshot: {},
            geo_context: { sample: "S10", country: "Legacy country" }
        }),
        { sample: "S10", country: "Legacy country" }
    );
    assert.equal(resolveGeoContextValues(state, { geo_context_id: "missing" }), null);
});
