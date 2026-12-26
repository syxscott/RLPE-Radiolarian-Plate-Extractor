export const SPECIMEN_EVIDENCE_CARD_FIELDS = Object.freeze([
    "author",
    "family",
    "genus",
    "species",
    "figure_label",
    "specimen_number",
    "occurrence",
    "locality",
    "lithology",
    "measurement",
    "table_cell",
    "other",
    "scale_value",
    "scale_unit"
]);

const CARD_FIELD_BY_TYPE = Object.freeze({
    author: "author",
    family: "family",
    genus: "genus",
    species: "species",
    figure_label: "figure_label",
    specimen_number: "specimen_number",
    occurrence: "occurrence",
    locality: "locality",
    lithology: "lithology",
    measurement: "measurement",
    table_cell: "table_cell",
    other: "other"
});

const GEO_FIELD_BY_TYPE = Object.freeze({
    formation: "formation",
    member: "member",
    bed: "bed",
    sample: "sample",
    country: "country",
    region: "region",
    longitude: "longitude",
    latitude: "latitude",
    stage: "stage",
    notes: "notes"
});
const NUMERIC_GEO_FIELDS = new Set(["longitude", "latitude"]);

function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function hasGeoContextValues(value) {
    return isRecord(value) && Object.keys(value).some((key) => key !== "id");
}

function normalizeScaleUnit(value) {
    const unit = typeof value === "string" ? value.trim().toLowerCase() : "";
    if (unit === "nm") return "nm";
    if (unit === "mm") return "mm";
    return "μm";
}

export function buildEvidenceBackfillPatch(payload, card, geoContexts = {}, { createId } = {}) {
    if (payload?.source_kind !== "text" || !isRecord(card)) {
        return null;
    }
    const value = typeof payload.value_json === "string" ? payload.value_json.trim() : "";
    if (!value) {
        return null;
    }

    if (payload.data_type === "scale") {
        return {
            patch: {
                scale_value: value,
                scale_unit: normalizeScaleUnit(payload.unit)
            },
            draftFields: ["scale_value", "scale_unit"]
        };
    }

    const cardField = CARD_FIELD_BY_TYPE[payload.data_type];
    if (cardField) {
        return {
            patch: { [cardField]: value },
            draftFields: [cardField]
        };
    }

    const geoField = GEO_FIELD_BY_TYPE[payload.data_type];
    if (!geoField) {
        return null;
    }

    const contexts = isRecord(geoContexts) ? geoContexts : {};
    const sharedId = typeof card.geo_context_id === "string" ? card.geo_context_id : "";
    const shared = sharedId && hasGeoContextValues(contexts[sharedId]) ? contexts[sharedId] : null;
    const snapshotContext = hasGeoContextValues(card.geo_context_snapshot) ? card.geo_context_snapshot : null;
    const current = shared || snapshotContext || (isRecord(card.geo_context) ? card.geo_context : {});
    const numericValue = NUMERIC_GEO_FIELDS.has(geoField) ? Number(value) : value;
    const snapshot = {
        ...current,
        [geoField]: Number.isFinite(numericValue) ? numericValue : value
    };
    if ((sharedId || !snapshot.id) && typeof createId === "function") {
        snapshot.id = createId("ctx");
    } else if (sharedId) {
        delete snapshot.id;
    }

    return {
        patch: {
            geo_context_id: null,
            geo_context_snapshot: snapshot
        },
        draftFields: [`geo_context_snapshot.${geoField}`]
    };
}
