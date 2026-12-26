import { SPECIMEN_EVIDENCE_CARD_FIELDS } from "./evidence-backfill.js";

const COLLECTIONS = {
    specimen_card: "specimen_cards",
    evidence: "evidence"
};
const TAXON_FIELDS = Object.freeze(["family", "genus", "species"]);
const COPY_FIELDS = Object.freeze(SPECIMEN_EVIDENCE_CARD_FIELDS.filter(
    (field) => field !== "figure_label" && field !== "specimen_number"
));
const GEO_FIELDS = Object.freeze([
    "formation",
    "member",
    "bed",
    "sample",
    "country",
    "region",
    "longitude",
    "latitude",
    "stage",
    "notes"
]);

function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function hasGeoContextValues(value) {
    return isRecord(value) && Object.keys(value).some((key) => key !== "id");
}

function cloneValue(value) {
    if (value === null || typeof value !== "object") {
        return value;
    }
    if (typeof globalThis.structuredClone === "function") {
        return globalThis.structuredClone(value);
    }
    return JSON.parse(JSON.stringify(value));
}

export function resolveGeoContextValues(state, card) {
    if (!isRecord(card)) {
        return null;
    }
    const contexts = isRecord(state?.geo_contexts) ? state.geo_contexts : {};
    if (card.geo_context_id && hasGeoContextValues(contexts[card.geo_context_id])) {
        return cloneValue(contexts[card.geo_context_id]);
    }
    if (hasGeoContextValues(card.geo_context_snapshot)) {
        return cloneValue(card.geo_context_snapshot);
    }
    if (isRecord(card.geo_context)) {
        return cloneValue(card.geo_context);
    }
    return null;
}

export function buildSpecimenCopyPlan(state, sourceId, targetId, { createId } = {}) {
    if (!isRecord(state) || !isRecord(state.specimen_cards)) {
        throw new Error("当前标注状态缺少标本卡集合。");
    }
    if (typeof sourceId !== "string" || typeof targetId !== "string" || !sourceId || !targetId) {
        throw new Error("需要有效的源标本与目标标本。");
    }
    if (sourceId === targetId) {
        throw new Error("不能把标本复制到它自己。");
    }
    const source = state.specimen_cards[sourceId];
    const target = state.specimen_cards[targetId];
    if (!isRecord(source)) {
        throw new Error("源标本不存在。");
    }
    if (!isRecord(target)) {
        throw new Error("目标标本不存在。");
    }

    const geoSource = resolveGeoContextValues(state, source) || {};
    const snapshot = {};
    for (const field of GEO_FIELDS) {
        if (Object.hasOwn(geoSource, field)) {
            snapshot[field] = cloneValue(geoSource[field]);
        }
    }
    if (typeof createId === "function") {
        snapshot.id = createId("ctx");
    }

    const cardPatch = {
        geo_context_id: null,
        geo_context: null,
        geo_context_snapshot: snapshot
    };
    for (const field of COPY_FIELDS) {
        cardPatch[field] = source[field] ?? "";
    }

    const evidencePayloads = [];
    const evidenceEntries = isRecord(state.evidence) ? Object.entries(state.evidence) : [];
    evidenceEntries.sort(([left], [right]) => left.localeCompare(right));
    let targetEvidenceCount = 0;
    for (const [, evidence] of evidenceEntries) {
        if (!isRecord(evidence)) {
            continue;
        }
        if (evidence.specimen_id === targetId) {
            targetEvidenceCount += 1;
        }
        if (evidence.specimen_id !== sourceId) {
            continue;
        }
        const payload = cloneValue(evidence);
        delete payload.id;
        delete payload.geo_context_id;
        payload.specimen_id = targetId;
        evidencePayloads.push({
            aggregateId: typeof createId === "function" ? createId("ev") : "",
            payload
        });
    }

    const targetGeo = resolveGeoContextValues(state, target);
    const targetHasContent = COPY_FIELDS.some(
        (field) => typeof target[field] === "string" && target[field].trim() !== ""
    ) || targetGeo !== null || targetEvidenceCount > 0;

    return {
        cardPatch,
        evidencePayloads,
        summary: {
            sourceId,
            targetId,
            taxonFields: TAXON_FIELDS.map((field) => ({ field, value: cardPatch[field] })),
            geoFieldCount: Object.keys(snapshot).filter((key) => key !== "id").length,
            evidenceCount: evidencePayloads.length,
            targetHasContent
        }
    };
}

export async function copySpecimenData({
    state,
    sourceId,
    targetId,
    sendEvent,
    createId,
    now = () => new Date().toISOString()
}) {
    if (typeof sendEvent !== "function") {
        throw new TypeError("copySpecimenData 需要 sendEvent 回调。");
    }
    const plan = buildSpecimenCopyPlan(state, sourceId, targetId, { createId });
    const createdEvidenceIds = [];

    const send = async (aggregateType, aggregateId, operation, payload) => {
        const event = {
            event_id: typeof createId === "function" ? createId("e") : `${Date.now()}`,
            document_id: state.document_id,
            aggregate_type: aggregateType,
            aggregate_id: aggregateId,
            operation,
            payload: cloneValue(payload),
            base_revision: state.revision,
            timestamp: now()
        };
        const result = await sendEvent(event);
        if (!isRecord(result) || typeof result.ok !== "boolean" || !Number.isInteger(result.revision)) {
            throw new Error("事件接口响应缺少 ok 或 revision。");
        }
        state.revision = result.revision;
        if (!result.ok) {
            const error = new Error(result.error || "event_rejected");
            error.revision = result.revision;
            throw error;
        }
        const collection = COLLECTIONS[aggregateType];
        if (operation === "create") {
            state[collection][aggregateId] = { id: aggregateId, ...cloneValue(payload) };
        } else if (operation === "delete") {
            delete state[collection][aggregateId];
        } else if (aggregateType === "specimen_card") {
            state.specimen_cards[aggregateId] = {
                ...state.specimen_cards[aggregateId],
                ...cloneValue(payload)
            };
        }
        return result;
    };

    try {
        await send("specimen_card", targetId, "update", plan.cardPatch);
        for (const item of plan.evidencePayloads) {
            await send("evidence", item.aggregateId, "create", item.payload);
            createdEvidenceIds.push(item.aggregateId);
        }
    } catch (error) {
        const compensationFailures = [];
        for (const evidenceId of [...createdEvidenceIds].reverse()) {
            try {
                await send("evidence", evidenceId, "delete", {});
            } catch (compensationError) {
                compensationFailures.push(`${evidenceId}: ${compensationError.message}`);
            }
        }
        error.compensationFailures = compensationFailures;
        throw error;
    }
    return plan;
}
