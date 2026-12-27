import { CHART_PRESETS, validateChartValue as validateChartValueCodes } from "./chart-tools.js";
import { PERMIAN_TRIASSIC_STAGE_LABELS } from "./stages.js";

const SOURCE_KINDS = new Set(["region", "text", "chart"]);

function isObject(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function dictionary(value) {
    return isObject(value) ? value : {};
}

function isEmpty(value) {
    if (value === null || value === undefined) {
        return true;
    }
    if (typeof value === "string") {
        return value.trim() === "";
    }
    if (Array.isArray(value)) {
        return value.length === 0;
    }
    if (typeof value === "object") {
        return Object.keys(value).length === 0;
    }
    return false;
}

function isNormalizedBbox(value) {
    return (
        Array.isArray(value)
        && value.length === 4
        && value.every((item) => (
            typeof item === "number"
            && Number.isFinite(item)
            && item >= 0
            && item <= 1
        ))
        && value[0] <= value[2]
        && value[1] <= value[3]
    );
}

function issue(code, message, aggregateId = "", field = null) {
    return {
        code,
        message,
        aggregate_id: typeof aggregateId === "string" ? aggregateId : String(aggregateId ?? ""),
        field,
    };
}

function isDanglingReference(value, aggregates) {
    return !isEmpty(value) && (typeof value !== "string" || !Object.hasOwn(aggregates, value));
}

function hasPreset(preset) {
    return typeof preset === "string" && Object.hasOwn(CHART_PRESETS, preset);
}

/**
 * Return stable issue objects for one chart preset value.
 * Field rules and raw error codes come from chart-tools.js.
 */
export function validateChartValue(preset, value, aggregateId = "", dataType = null) {
    return validateChartValueCodes(preset, value, dataType).map((error) => {
        if (error.startsWith("missing_chart_field:")) {
            const field = error.split(":")[1];
            return issue("missing_chart_field", error.replace(/_/g, " "), aggregateId, `value_json.${field}`);
        }
        if (error.startsWith("invalid_chart_number:")) {
            const field = error.split(":")[1];
            return issue("invalid_chart_number", error.replace(/_/g, " "), aggregateId, `value_json.${field}`);
        }
        if (error === "chart_value_must_be_object") {
            return issue("invalid_chart_value", "chart value must be object", aggregateId, "value_json");
        }
        if (error === "invalid_longitude") {
            return issue("invalid_coordinate", "invalid longitude", aggregateId, "value_json.lon");
        }
        if (error === "invalid_latitude") {
            return issue("invalid_coordinate", "invalid latitude", aggregateId, "value_json.lat");
        }
        return issue(error, error.replace(/_/g, " "), aggregateId, "chart_type");
    });
}

/**
 * Validate a specimen card, resolving references only when a state is supplied.
 * Empty geo_context_id values are allowed for detached contexts.
 */
export function validateSpecimenCard(card, state = null, aggregateId = "") {
    if (!isObject(card)) {
        return [issue("invalid_specimen_card", "specimen card must be an object", aggregateId)];
    }

    const hasContext = isObject(state);
    const context = dictionary(state);
    const issues = [];
    const regionId = card.region_id;
    if (isEmpty(regionId)) {
        issues.push(issue("missing_region", "region_id is required", aggregateId, "region_id"));
    } else if (hasContext && isDanglingReference(regionId, dictionary(context.regions))) {
        issues.push(issue("dangling_region", "region_id does not resolve to a region", aggregateId, "region_id"));
    }

    if (isObject(card.geo_context_snapshot)) {
        issues.push(...validateGeoContextValues(card.geo_context_snapshot, aggregateId));
    }

    if (hasContext) {
        issues.push(...validateGeoContextLink(
            card.geo_context_id,
            dictionary(context.geo_contexts),
            aggregateId,
        ));
    }
    return issues;
}

/**
 * Validate an Evidence payload, resolving references only when a state is supplied.
 */
export function validateEvidencePayload(payload, state = null, aggregateId = "") {
    if (!isObject(payload)) {
        return [issue("invalid_evidence_payload", "evidence payload must be an object", aggregateId)];
    }

    const hasContext = isObject(state);
    const context = dictionary(state);
    const issues = [];
    const sourceKind = payload.source_kind;
    if (isEmpty(sourceKind)) {
        issues.push(issue("missing_source_kind", "missing source kind", aggregateId, "source_kind"));
    } else if (typeof sourceKind !== "string" || !SOURCE_KINDS.has(sourceKind)) {
        issues.push(issue("invalid_source_kind", "invalid source kind", aggregateId, "source_kind"));
    }

    if (isEmpty(payload.data_type)) {
        issues.push(issue("missing_data_type", "missing data type", aggregateId, "data_type"));
    }

    const value = payload.value_json;
    if (sourceKind === "chart") {
        const chartType = payload.chart_type;
        if (isEmpty(chartType)) {
            issues.push(issue("missing_chart_type", "missing chart type", aggregateId, "chart_type"));
        } else if (!hasPreset(chartType)) {
            issues.push(issue("unknown_chart_preset", "unknown chart preset", aggregateId, "chart_type"));
        }

        if (isEmpty(value)) {
            issues.push(issue("missing_chart_value", "missing chart value", aggregateId, "value_json"));
        } else if (!isObject(value)) {
            issues.push(issue("invalid_chart_value", "chart value must be object", aggregateId, "value_json"));
        } else if (hasPreset(chartType)) {
            issues.push(...validateChartValue(chartType, value, aggregateId, payload.data_type));
        }
    } else if (isEmpty(value)) {
        issues.push(issue("missing_evidence_value", "missing evidence value", aggregateId, "value_json"));
    }

    const regionId = payload.region_id;
    if ((sourceKind === "region" || sourceKind === "chart") && isEmpty(regionId)) {
        issues.push(issue(
            "missing_region",
            "region_id is required for region and chart evidence",
            aggregateId,
            "region_id",
        ));
    } else if (hasContext && isDanglingReference(regionId, dictionary(context.regions))) {
        issues.push(issue("dangling_region", "region_id does not resolve to a region", aggregateId, "region_id"));
    }

    const textAnchorId = payload.text_anchor_id;
    if (sourceKind === "text" && isEmpty(textAnchorId)) {
        issues.push(issue(
            "missing_text_anchor",
            "text_anchor_id is required for text evidence",
            aggregateId,
            "text_anchor_id",
        ));
    } else if (hasContext && isDanglingReference(textAnchorId, dictionary(context.text_anchors))) {
        issues.push(issue(
            "dangling_text_anchor",
            "text_anchor_id does not resolve to a text anchor",
            aggregateId,
            "text_anchor_id",
        ));
    }

    const specimenId = payload.specimen_id;
    if (isEmpty(specimenId)) {
        issues.push(issue(
            "missing_specimen",
            "specimen_id is required",
            aggregateId,
            "specimen_id",
        ));
    } else if (hasContext && isDanglingReference(specimenId, dictionary(context.specimen_cards))) {
        issues.push(issue(
            "dangling_specimen",
            "specimen_id does not resolve to a specimen card",
            aggregateId,
            "specimen_id",
        ));
    }

    if (hasContext) {
        issues.push(...validateGeoContextLink(
            payload.geo_context_id,
            dictionary(context.geo_contexts),
            aggregateId,
        ));
    }
    return issues;
}

/**
 * Validate one TextAnchor payload using the backend's stable issue codes.
 */
export function validateTextAnchor(anchor, aggregateId = "") {
    if (!isObject(anchor)) {
        return [issue("invalid_text_anchor", "text anchor must be an object", aggregateId)];
    }

    const issues = [];
    if (isEmpty(anchor.page_id)) {
        issues.push(issue(
            "missing_text_anchor_page_id",
            "page_id is required for a text anchor",
            aggregateId,
            "page_id",
        ));
    }

    const bbox = anchor.bbox_json;
    if (isEmpty(bbox)) {
        issues.push(issue(
            "missing_text_anchor_bbox",
            "bbox_json is required for a text anchor",
            aggregateId,
            "bbox_json",
        ));
    } else if (!isNormalizedBbox(bbox)) {
        issues.push(issue(
            "invalid_coordinate",
            "bbox_json must contain four finite numbers from 0 to 1",
            aggregateId,
            "bbox_json",
        ));
    }
    return issues;
}

/**
 * Validate shared or specimen-local GeoContext values using the backend's rules.
 */
export function validateGeoContextValues(context, aggregateId = "") {
    const value = dictionary(context);
    const issues = [];
    const stage = value.stage;
    if (!isEmpty(stage) && (typeof stage !== "string" || !PERMIAN_TRIASSIC_STAGE_LABELS.has(stage))) {
        issues.push(issue(
            "invalid_stage",
            "stage must be a Permian or Triassic stage label",
            aggregateId,
            "stage",
        ));
    }
    for (const [field, code, limit] of [
        ["longitude", "invalid_longitude", 180],
        ["latitude", "invalid_latitude", 90],
    ]) {
        const coordinate = value[field];
        if (!isEmpty(coordinate) && (
            typeof coordinate !== "number"
            || !Number.isFinite(coordinate)
            || coordinate < -limit
            || coordinate > limit
        )) {
            issues.push(issue(
                code,
                `${field} is outside the valid range`,
                aggregateId,
                field,
            ));
        }
    }
    return issues;
}

/**
 * Validate one GeoContext link. Empty links are valid after detaching a context.
 */
export function validateGeoContextLink(geoContextId, geoContexts = {}, aggregateId = "") {
    if (isEmpty(geoContextId)) {
        return [];
    }
    if (isDanglingReference(geoContextId, dictionary(geoContexts))) {
        return [issue(
            "dangling_geo_context",
            "geo_context_id does not resolve to a geo context",
            aggregateId,
            "geo_context_id",
        )];
    }
    return [];
}
