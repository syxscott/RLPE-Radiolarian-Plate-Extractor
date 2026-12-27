function deleteEvent(aggregateType, aggregateId) {
    return { aggregateType, aggregateId, operation: "delete", payload: {} };
}

function uniqueReferences(values, collection) {
    const result = [];
    const seen = new Set();
    for (const value of values) {
        if (typeof value !== "string" || !value.trim() || seen.has(value)) continue;
        if (!Object.hasOwn(collection || {}, value)) continue;
        seen.add(value);
        result.push(value);
    }
    return result;
}

export function buildFigureDeletePlan(state, figureLabel) {
    const normalized = typeof figureLabel === "string" ? figureLabel.trim() : "";
    if (!normalized) throw new TypeError("figure_label 不能为空。");
    const cards = state?.specimen_cards || {};
    const evidence = state?.evidence || {};
    const targetCards = Object.entries(cards).filter(([, card]) => card?.figure_label === normalized);
    if (targetCards.length === 0) throw new Error("该图版没有标本卡。");

    const targetCardIds = new Set(targetCards.map(([id]) => id));
    const targetEvidence = Object.entries(evidence).filter(([, item]) => targetCardIds.has(item?.specimen_id));
    const targetEvidenceIds = new Set(targetEvidence.map(([id]) => id));
    const remainingCards = Object.entries(cards).filter(([id]) => !targetCardIds.has(id));
    const remainingEvidence = Object.entries(evidence).filter(([id]) => !targetEvidenceIds.has(id));

    const usedRegions = new Set([
        ...remainingCards.map(([, card]) => card?.region_id),
        ...remainingEvidence.map(([, item]) => item?.region_id)
    ].filter((value) => typeof value === "string" && value));
    const usedAnchors = new Set(
        remainingEvidence.map(([, item]) => item?.text_anchor_id).filter((value) => typeof value === "string" && value)
    );
    const usedGeoContexts = new Set([
        ...remainingCards.map(([, card]) => card?.geo_context_id),
        ...remainingEvidence.map(([, item]) => item?.geo_context_id)
    ].filter((value) => typeof value === "string" && value));

    const regionIds = uniqueReferences([
        ...targetCards.map(([, card]) => card?.region_id),
        ...targetEvidence.map(([, item]) => item?.region_id)
    ], state?.regions).filter((id) => !usedRegions.has(id));
    const anchorIds = uniqueReferences(
        targetEvidence.map(([, item]) => item?.text_anchor_id),
        state?.text_anchors
    ).filter((id) => !usedAnchors.has(id));
    const geoContextIds = uniqueReferences([
        ...targetCards.map(([, card]) => card?.geo_context_id),
        ...targetEvidence.map(([, item]) => item?.geo_context_id)
    ], state?.geo_contexts).filter((id) => !usedGeoContexts.has(id));

    const events = [
        ...targetEvidence.map(([id]) => deleteEvent("evidence", id)),
        ...targetCards.map(([id]) => deleteEvent("specimen_card", id)),
        ...regionIds.map((id) => deleteEvent("region", id)),
        ...anchorIds.map((id) => deleteEvent("text_anchor", id)),
        ...geoContextIds.map((id) => deleteEvent("geo_context", id))
    ];
    return {
        events,
        summary: {
            figure_label: normalized,
            specimen_cards: targetCards.length,
            evidence: targetEvidence.length,
            regions: regionIds.length,
            text_anchors: anchorIds.length,
            geo_contexts: geoContextIds.length
        }
    };
}
