export const CHART_PRESETS = {
    range_chart: {
        label: "地层范围图",
        dataType: "age_range",
        fields: ["start", "end", "unit", "uncertainty"],
    },
    map: {
        label: "地图",
        dataType: "locality",
        fields: ["lon", "lat", "place", "crs"],
    },
    scatter: {
        label: "散点/曲线",
        dataType: "measurement",
        fields: ["x", "y", "value", "unit", "series"],
    },
    table: {
        label: "表格/热图",
        dataType: "table_cell",
        fields: ["table", "row", "column", "value", "page_no"],
    },
};

const FIELD_LABELS = {
    start: "起始值",
    end: "结束值",
    unit: "单位",
    uncertainty: "不确定性",
    lon: "经度",
    lat: "纬度",
    place: "地点",
    crs: "坐标参考系",
    x: "X 值",
    y: "Y 值",
    value: "数值",
    series: "系列",
    table: "表格",
    row: "行",
    column: "列",
    page_no: "表格页码",
};

const NUMERIC_FIELDS = {
    range_chart: new Set(["start", "end"]),
    map: new Set(["lon", "lat"]),
    scatter: new Set(["x", "y", "value"]),
    table: new Set(),
};

function hasPreset(preset) {
    return typeof preset === "string" && Object.hasOwn(CHART_PRESETS, preset);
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

function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
}

function createFieldInput(document, preset, field) {
    const label = document.createElement("label");
    label.className = "chart-field";

    const text = document.createElement("span");
    text.textContent = FIELD_LABELS[field];

    const input = document.createElement("input");
    const numeric = NUMERIC_FIELDS[preset].has(field);
    input.type = numeric ? "number" : "text";
    input.name = field;
    input.dataset.chartField = field;
    input.dataset.valueType = numeric ? "number" : "string";
    input.autocomplete = "off";
    input.setAttribute("aria-required", "true");
    if (numeric) {
        input.step = "any";
        input.inputMode = "decimal";
    }
    if (field === "lon") {
        input.min = "-180";
        input.max = "180";
    } else if (field === "lat") {
        input.min = "-90";
        input.max = "90";
    } else if (field === "crs") {
        input.placeholder = "EPSG:4326";
    }

    label.append(text, input);
    return label;
}

/**
 * Render one chart preset's fields into a container.
 *
 * Numeric inputs expose data-value-type="number"; callers collecting form values
 * should use input.valueAsNumber (or Number(input.value)) before validation.
 */
export function renderChartFields(preset, container) {
    if (!hasPreset(preset)) {
        throw new Error(`未知图表预设：${String(preset)}`);
    }
    if (!container || typeof container.replaceChildren !== "function" || !container.ownerDocument) {
        throw new TypeError("renderChartFields 需要具有 ownerDocument 的 HTMLElement 容器。");
    }

    const document = container.ownerDocument;
    const fragment = document.createDocumentFragment();
    for (const field of CHART_PRESETS[preset].fields) {
        fragment.append(createFieldInput(document, preset, field));
    }
    container.dataset.chartPreset = preset;
    container.replaceChildren(fragment);
}

/**
 * Return stable error codes using the same field rules as the backend validator.
 * table_cell data uses cell fields; other data types use the preset fields.
 * This function does not mutate the supplied value.
 */
export function validateChartValue(preset, value, dataType = null) {
    if (!hasPreset(preset)) {
        return ["unknown_chart_preset"];
    }
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
        return ["chart_value_must_be_object"];
    }

    const errors = [];
    const requiredFields = preset === "table" && dataType === "table_cell"
        ? ["table", "row", "column", "value", "page_no"]
        : CHART_PRESETS[preset].fields;
    for (const field of requiredFields) {
        const fieldValue = value[field];
        if (!Object.hasOwn(value, field) || isEmpty(fieldValue)) {
            errors.push(`missing_chart_field:${field}`);
            continue;
        }
        if (preset === "map" && field === "lon") {
            if (!isFiniteNumber(fieldValue) || fieldValue < -180 || fieldValue > 180) {
                errors.push("invalid_longitude");
            }
        } else if (preset === "map" && field === "lat") {
            if (!isFiniteNumber(fieldValue) || fieldValue < -90 || fieldValue > 90) {
                errors.push("invalid_latitude");
            }
        } else if (NUMERIC_FIELDS[preset].has(field) && !isFiniteNumber(fieldValue)) {
            errors.push(`invalid_chart_number:${field}`);
        }
    }
    return errors;
}
