import { CHART_PRESETS, renderChartFields, validateChartValue } from "./chart-tools.js";

export const TEXT_DATA_TYPES = [
    ["author", "命名人"],
    ["family", "科"],
    ["genus", "属"],
    ["species", "种"],
    ["figure_label", "图版"],
    ["specimen_number", "图版序号"],
    ["occurrence", "出现层位"],
    ["formation", "组"],
    ["member", "段"],
    ["bed", "层"],
    ["sample", "样品"],
    ["country", "国家"],
    ["region", "地区"],
    ["locality", "地点"],
    ["lithology", "岩性"],
    ["longitude", "经度"],
    ["latitude", "纬度"],
    ["stage", "年代（阶）"],
    ["notes", "备注"],
    ["scale", "比例尺"],
    ["measurement", "测量值"],
    ["table_cell", "表格单元格"],
    ["other", "其他"],
    ["age_range", "年代 / 地层范围"],
    ["first_appearance", "首现"]
];

export const CHART_DATA_TYPES = [
    ...TEXT_DATA_TYPES
];

const ATTACHMENTS = [
    ["specimen", "当前标本"]
];

const CHART_ERROR_MESSAGES = {
    unknown_chart_preset: "未知的图表预设。",
    chart_value_must_be_object: "图表值必须是对象。",
    missing_chart_value: "请填写图表证据数值。",
    invalid_longitude: "经度必须在 -180 到 180 之间。",
    invalid_latitude: "纬度必须在 -90 到 90 之间。"
};

function createId(prefix) {
    const uuid = globalThis.crypto?.randomUUID?.();
    const suffix = uuid || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    return `${prefix}_${suffix}`;
}

function applyStyle(element, styles) {
    Object.assign(element.style, styles);
    return element;
}

function firstString(...values) {
    for (const value of values) {
        if (typeof value === "string" && value.trim()) {
            return value.trim();
        }
    }
    return "";
}

function sourceTextFrom(text) {
    if (typeof text === "string") {
        return text;
    }
    if (!text || typeof text !== "object") {
        return "";
    }
    const value = text.value_json;
    return firstString(text.text, text.value, text.source_text, text.sourceText, typeof value === "string" ? value : "");
}

function textAnchorIdFrom(geometry, text) {
    const direct = firstString(
        text?.text_anchor_id,
        text?.textAnchorId,
        text?.id,
        geometry?.text_anchor_id,
        geometry?.textAnchorId
    );
    if (direct) {
        return direct;
    }
    const geometryLooksLikeAnchor = geometry
        && (geometry.char_start !== undefined || geometry.char_end !== undefined || geometry.bbox_json);
    return geometryLooksLikeAnchor ? firstString(geometry.id) : "";
}

function regionIdFrom(geometry, text, allowGeometryId) {
    return firstString(
        geometry?.region_id,
        geometry?.regionId,
        allowGeometryId ? geometry?.id : "",
        text?.region_id,
        text?.regionId
    );
}

function referenceIdFrom(source, snakeCase, camelCase) {
    return firstString(source?.[snakeCase], source?.[camelCase]);
}

function chartErrorMessage(code) {
    if (CHART_ERROR_MESSAGES[code]) {
        return CHART_ERROR_MESSAGES[code];
    }
    if (code.startsWith("missing_chart_field:")) {
        const field = code.slice("missing_chart_field:".length);
        return `请填写图表字段：${field}。`;
    }
    if (code.startsWith("invalid_chart_number:")) {
        const field = code.slice("invalid_chart_number:".length);
        return `图表字段 ${field} 必须是有效数字。`;
    }
    return code;
}

function labeledField(document, labelText, control) {
    const label = applyStyle(document.createElement("label"), {
        display: "grid",
        gap: "6px",
        color: "var(--text, #172033)",
        fontSize: "13px",
        fontWeight: "600"
    });
    const text = document.createElement("span");
    text.textContent = labelText;
    label.append(text, control);
    return label;
}

function styleInput(control) {
    return applyStyle(control, {
        width: "100%",
        minWidth: "0",
        padding: "8px 10px",
        border: "1px solid var(--border-strong, #c3cede)",
        borderRadius: "var(--radius-sm, 5px)",
        background: "var(--surface, #ffffff)",
        color: "var(--text, #172033)",
        font: "inherit"
    });
}

function styleButton(button, primary) {
    return applyStyle(button, {
        padding: "8px 14px",
        border: `1px solid ${primary ? "var(--primary, #2563eb)" : "var(--border-strong, #c3cede)"}`,
        borderRadius: "var(--radius-sm, 5px)",
        background: primary ? "var(--primary, #2563eb)" : "var(--surface, #ffffff)",
        color: primary ? "#ffffff" : "var(--text, #172033)",
        font: "inherit",
        fontWeight: "600",
        cursor: "pointer"
    });
}

export class EvidencePopover {
    constructor() {
        this.saveHandler = null;
        this.dialog = null;
        this.form = null;
        this.errorBox = null;
        this.saveButton = null;
        this.cancelButton = null;
        this.dataTypeSelect = null;
        this.valueInput = null;
        this.unitInput = null;
        this.chartPresetSelect = null;
        this.chartFields = null;
        this.mode = null;
        this.geometry = null;
        this.text = "";
        this.saveContext = null;
        this.previousFocus = null;
        this.saving = false;
    }

    onSave(callback) {
        if (typeof callback !== "function") {
            throw new TypeError("onSave(callback) 需要函数回调。");
        }
        this.saveHandler = callback;
    }

    open(options = {}) {
        if (!options || typeof options !== "object") {
            throw new TypeError("open(options) 需要选项对象。");
        }
        if (options.mode !== "text" && options.mode !== "chart") {
            throw new TypeError('open(options) 的 mode 必须是 "text" 或 "chart"。');
        }

        const document = globalThis.document;
        if (!document?.body) {
            throw new Error("EvidencePopover 只能在浏览器文档中打开。");
        }

        this.close();
        this.mode = options.mode;
        this.geometry = options.geometry ?? null;
        this.text = options.text ?? "";
        this.saveContext = options.saveContext ?? null;
        this.previousFocus = document.activeElement;
        this.saving = false;

        const dialog = document.createElement("dialog");
        dialog.className = "evidence-popover";
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        applyStyle(dialog, {
            width: "min(560px, calc(100vw - 32px))",
            maxHeight: "calc(100dvh - 32px)",
            margin: "auto",
            padding: "0",
            overflow: "auto",
            border: "1px solid var(--border, #dbe3ee)",
            borderRadius: "var(--radius-lg, 12px)",
            background: "var(--surface, #ffffff)",
            color: "var(--text, #172033)",
            boxShadow: "0 24px 64px rgba(15, 23, 42, 0.24)"
        });

        const title = document.createElement("h2");
        title.id = "evidence-popover-title";
        title.textContent = this.mode === "chart" ? "新建图表证据" : "新建文本证据";
        applyStyle(title, {
            margin: "0",
            fontSize: "18px",
            lineHeight: "1.3"
        });

        const description = document.createElement("p");
        description.id = "evidence-popover-description";
        description.textContent = this.mode === "chart"
            ? "选择图表预设并填写数值；保存后将生成 evidence.create 事件。"
            : "确认数据类型和具体数值；保存后将生成 evidence.create 事件。";
        applyStyle(description, {
            margin: "6px 0 0",
            color: "var(--muted, #64748b)",
            fontSize: "13px"
        });
        dialog.setAttribute("aria-labelledby", title.id);
        dialog.setAttribute("aria-describedby", description.id);

        const headingGroup = applyStyle(document.createElement("div"), {
            display: "grid",
            gap: "0"
        });
        headingGroup.append(title);
        const header = applyStyle(document.createElement("header"), {
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            gap: "16px",
            padding: "20px 20px 0"
        });
        header.append(headingGroup);

        const form = document.createElement("form");
        form.className = "evidence-popover-form";
        form.noValidate = true;
        applyStyle(form, {
            display: "grid",
            gap: "16px",
            padding: "16px 20px 20px"
        });
        this.form = form;

        const errorBox = document.createElement("div");
        errorBox.className = "evidence-popover-error";
        errorBox.setAttribute("role", "alert");
        errorBox.setAttribute("aria-live", "assertive");
        errorBox.setAttribute("aria-atomic", "true");
        errorBox.tabIndex = -1;
        errorBox.hidden = true;
        applyStyle(errorBox, {
            padding: "10px 12px",
            border: "1px solid #fecaca",
            borderRadius: "var(--radius-sm, 5px)",
            background: "#fef2f2",
            color: "var(--danger, #b91c1c)",
            fontSize: "13px"
        });
        this.errorBox = errorBox;
        form.append(errorBox);

        if (this.mode === "text") {
            const sourceText = sourceTextFrom(this.text);
            if (sourceText) {
                const preview = document.createElement("blockquote");
                preview.textContent = `选中文本：${sourceText}`;
                applyStyle(preview, {
                    margin: "0",
                    padding: "10px 12px",
                    borderLeft: "3px solid var(--primary, #2563eb)",
                    background: "var(--primary-soft, #eff6ff)",
                    color: "var(--text, #172033)",
                    whiteSpace: "pre-wrap",
                    wordBreak: "break-word"
                });
                form.append(preview);
            }
            if (this.text?.lowConfidence || this.text?.source_kind === "ocr") {
                const notice = document.createElement("p");
                notice.className = "evidence-confidence-notice";
                notice.setAttribute("role", "status");
                notice.textContent = this.text?.lowConfidence
                    ? "低可信手动录入：当前页面没有可用的文本层或 OCR 文本，请核对后填写。"
                    : `OCR 文本${Number.isFinite(Number(this.text?.confidence)) ? `（置信度 ${Number(this.text.confidence).toFixed(2)}）` : ""}，请核对识别结果。`;
                applyStyle(notice, {
                    margin: "0",
                    padding: "8px 10px",
                    border: "1px solid #fcd34d",
                    borderRadius: "var(--radius-sm, 5px)",
                    background: "#fffbeb",
                    color: "#92400e",
                    fontSize: "12px"
                });
                form.append(notice);
            }
        }

        const dataTypeSelect = document.createElement("select");
        dataTypeSelect.name = "data_type";
        dataTypeSelect.required = true;
        styleInput(dataTypeSelect);
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "请选择数据类型";
        dataTypeSelect.append(placeholder);
        const dataTypes = this.mode === "chart" ? CHART_DATA_TYPES : TEXT_DATA_TYPES;
        for (const [value, label] of dataTypes) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = label;
            dataTypeSelect.append(option);
        }
        this.dataTypeSelect = dataTypeSelect;
        form.append(labeledField(document, "数据类型", dataTypeSelect));

        if (this.mode === "chart") {
            const presetKeys = Object.keys(CHART_PRESETS);
            if (presetKeys.length === 0) {
                throw new Error("CHART_PRESETS 中没有可用的图表预设。");
            }

            const presetSelect = document.createElement("select");
            presetSelect.name = "chart_type";
            presetSelect.required = true;
            styleInput(presetSelect);
            for (const key of presetKeys) {
                const option = document.createElement("option");
                option.value = key;
                option.textContent = CHART_PRESETS[key].label || key;
                presetSelect.append(option);
            }
            const initialPreset = firstString(
                this.geometry?.chart_type,
                this.geometry?.chartType,
                this.text?.chart_type,
                this.text?.chartType
            );
            presetSelect.value = Object.hasOwn(CHART_PRESETS, initialPreset) ? initialPreset : presetKeys[0];
            this.chartPresetSelect = presetSelect;
            form.append(labeledField(document, "图表预设", presetSelect));

            const chartFields = document.createElement("div");
            chartFields.dataset.chartFields = "";
            applyStyle(chartFields, {
                display: "grid",
                gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                gap: "12px"
            });
            this.chartFields = chartFields;
            form.append(chartFields);

            dataTypeSelect.disabled = true;
            dataTypeSelect.value = CHART_PRESETS[presetSelect.value].dataType;
            presetSelect.addEventListener("change", () => {
                this.clearError();
                const preset = presetSelect.value;
                dataTypeSelect.value = CHART_PRESETS[preset].dataType;
                this.renderChartFields(preset);
            });
            this.renderChartFields(presetSelect.value);
        } else {
            const valueInput = document.createElement("textarea");
            valueInput.name = "value_json";
            valueInput.rows = 3;
            valueInput.required = true;
            valueInput.placeholder = "输入文本原值或具体数值";
            styleInput(valueInput);
            applyStyle(valueInput, {
                minHeight: "84px",
                resize: "vertical"
            });
            valueInput.value = sourceTextFrom(this.text);
            this.valueInput = valueInput;
            form.append(labeledField(document, "具体数值", valueInput));
        }

        const unitInput = document.createElement("input");
        unitInput.type = "text";
        unitInput.name = "unit";
        unitInput.placeholder = this.mode === "chart" ? "留空时使用图表字段中的单位" : "如 Ma、cf.、aff.、约";
        styleInput(unitInput);
        this.unitInput = unitInput;
        form.append(labeledField(document, "单位 / 限定（可选）", unitInput));

        const attachmentFieldset = document.createElement("fieldset");
        attachmentFieldset.style.margin = "0";
        attachmentFieldset.style.padding = "0";
        attachmentFieldset.style.border = "0";
        const attachmentLegend = document.createElement("legend");
        attachmentLegend.textContent = "挂到";
        applyStyle(attachmentLegend, {
            marginBottom: "8px",
            color: "var(--text, #172033)",
            fontSize: "13px",
            fontWeight: "600"
        });
        attachmentFieldset.append(attachmentLegend);
        const attachmentOptions = applyStyle(document.createElement("div"), {
            display: "flex",
            flexWrap: "wrap",
            gap: "8px"
        });
        for (const [value, labelText] of ATTACHMENTS) {
            const label = applyStyle(document.createElement("label"), {
                display: "flex",
                alignItems: "center",
                gap: "6px",
                padding: "8px",
                border: "1px solid var(--border, #dbe3ee)",
                borderRadius: "var(--radius-sm, 5px)",
                background: "var(--surface-muted, #f7f9fc)",
                cursor: "pointer"
            });
            const radio = document.createElement("input");
            radio.type = "radio";
            radio.name = "attachment";
            radio.value = value;
            radio.checked = value === "specimen";
            const radioText = document.createElement("span");
            radioText.textContent = labelText;
            label.append(radio, radioText);
            attachmentOptions.append(label);
        }
        attachmentFieldset.append(attachmentOptions);
        form.append(attachmentFieldset);

        const actions = applyStyle(document.createElement("div"), {
            display: "flex",
            justifyContent: "flex-end",
            gap: "8px",
            paddingTop: "4px"
        });
        const cancelButton = document.createElement("button");
        cancelButton.type = "button";
        cancelButton.textContent = "取消";
        styleButton(cancelButton, false);
        this.cancelButton = cancelButton;
        cancelButton.addEventListener("click", () => this.close());

        const saveButton = document.createElement("button");
        saveButton.type = "submit";
        saveButton.textContent = "保存标注";
        styleButton(saveButton, true);
        this.saveButton = saveButton;
        actions.append(cancelButton, saveButton);
        form.append(actions);

        form.addEventListener("input", () => this.clearError());
        form.addEventListener("change", () => this.clearError());
        form.addEventListener("submit", (event) => void this.handleSubmit(event));
        dialog.addEventListener("cancel", (event) => {
            if (this.saving) {
                event.preventDefault();
            }
        });
        dialog.addEventListener("close", () => {
            if (this.dialog === dialog) {
                this.close();
            }
        });

        headingGroup.append(description);
        dialog.append(header, form);
        document.body.append(dialog);
        this.dialog = dialog;

        if (typeof dialog.showModal === "function") {
            dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
        (this.valueInput || dataTypeSelect).focus();
    }

    close() {
        const dialog = this.dialog;
        if (!dialog) {
            return;
        }
        this.dialog = null;
        this.form = null;
        this.errorBox = null;
        this.saveButton = null;
        this.cancelButton = null;
        this.dataTypeSelect = null;
        this.valueInput = null;
        this.unitInput = null;
        this.chartPresetSelect = null;
        this.chartFields = null;
        this.saveContext = null;
        this.saving = false;
        if (dialog.open && typeof dialog.close === "function") {
            dialog.close();
        }
        dialog.remove();
        if (this.previousFocus?.isConnected) {
            this.previousFocus.focus();
        }
        this.previousFocus = null;
    }

    renderChartFields(preset) {
        if (!this.chartFields) {
            return;
        }
        try {
            renderChartFields(preset, this.chartFields);
            for (const field of this.chartFields.children) {
                applyStyle(field, {
                    display: "grid",
                    gap: "6px",
                    color: "var(--text, #172033)",
                    fontSize: "13px",
                    fontWeight: "600"
                });
                for (const input of field.querySelectorAll("input")) {
                    styleInput(input);
                }
            }
        } catch (error) {
            this.showErrors([error?.message || "图表字段渲染失败。"]);
        }
    }

    clearError() {
        if (!this.errorBox) {
            return;
        }
        this.errorBox.hidden = true;
        this.errorBox.replaceChildren();
        for (const field of this.form?.querySelectorAll("[aria-invalid='true']") || []) {
            field.removeAttribute("aria-invalid");
        }
    }

    showErrors(messages) {
        if (!this.errorBox) {
            return;
        }
        this.errorBox.replaceChildren();
        const title = document.createElement("strong");
        title.textContent = "无法保存证据";
        const list = document.createElement("ul");
        applyStyle(list, {
            margin: "6px 0 0",
            paddingLeft: "20px"
        });
        for (const message of messages) {
            const item = document.createElement("li");
            item.textContent = message;
            list.append(item);
        }
        this.errorBox.append(title, list);
        this.errorBox.hidden = false;
        this.errorBox.focus();
    }

    collectChartValue() {
        const value = {};
        for (const input of this.chartFields?.querySelectorAll("[data-chart-field]") || []) {
            const field = input.dataset.chartField;
            if (input.dataset.valueType === "number") {
                value[field] = input.value.trim() === "" ? "" : input.valueAsNumber;
            } else {
                value[field] = input.value.trim();
            }
        }
        return value;
    }

    validate() {
        const errors = [];
        if (!this.dataTypeSelect.value) {
            errors.push("请选择数据类型。");
            this.dataTypeSelect.setAttribute("aria-invalid", "true");
        }

        if (this.mode === "chart") {
            const preset = this.chartPresetSelect.value;
            const value = this.collectChartValue();
            for (const code of validateChartValue(preset, value)) {
                errors.push(chartErrorMessage(code));
            }
            for (const input of this.chartFields?.querySelectorAll("input") || []) {
                if (!input.value.trim()) {
                    input.setAttribute("aria-invalid", "true");
                }
            }
        } else if (!this.valueInput.value.trim()) {
            errors.push("请填写具体数值。");
            this.valueInput.setAttribute("aria-invalid", "true");
        }
        return errors;
    }

    buildSaveEvent() {
        const attachmentInput = this.form.querySelector("input[name='attachment']:checked");
        const attachment = attachmentInput?.value || "specimen";
        const explicitUnit = this.unitInput.value.trim();
        const payload = {
            source_kind: this.mode,
            data_type: this.dataTypeSelect.value,
            value_json: this.mode === "chart" ? this.collectChartValue() : this.valueInput.value.trim(),
            unit: explicitUnit || null
        };

        const regionId = regionIdFrom(this.geometry, this.text, this.mode === "chart");
        if (regionId) {
            payload.region_id = regionId;
        }

        if (this.mode === "chart") {
            payload.chart_type = this.chartPresetSelect.value;
            if (!payload.unit && typeof payload.value_json.unit === "string" && payload.value_json.unit.trim()) {
                payload.unit = payload.value_json.unit.trim();
            }
        } else {
            const textAnchorId = textAnchorIdFrom(this.geometry, this.text);
            if (textAnchorId) {
                payload.text_anchor_id = textAnchorId;
            }
            const sourceText = sourceTextFrom(this.text);
            if (sourceText) {
                payload.source_note = sourceText;
            }
        }

        const specimenId = firstString(
            referenceIdFrom(this.geometry, "specimen_id", "specimenId"),
            referenceIdFrom(this.text, "specimen_id", "specimenId")
        );
        if (attachment === "specimen" && specimenId) {
            payload.specimen_id = specimenId;
        }

        return {
            event: {
                aggregateType: "evidence",
                aggregateId: createId("ev"),
                operation: "create",
                payload
            },
            context: {
                mode: this.mode,
                attachment,
                geometry: this.geometry,
                text: this.text,
                saveContext: this.saveContext
            }
        };
    }

    async handleSubmit(submitEvent) {
        submitEvent.preventDefault();
        if (this.saving) {
            return;
        }

        this.clearError();
        const errors = this.validate();
        if (errors.length > 0) {
            this.showErrors(errors);
            return;
        }
        if (!this.saveHandler) {
            this.showErrors(["尚未注册保存回调，无法生成证据事件。"]);
            return;
        }

        const dialog = this.dialog;
        const { event, context } = this.buildSaveEvent();
        this.saving = true;
        this.saveButton.disabled = true;
        this.cancelButton.disabled = true;
        this.saveButton.textContent = "保存中…";
        dialog.setAttribute("aria-busy", "true");

        try {
            const result = this.saveHandler(event, context);
            if (result && typeof result.then === "function") {
                await result;
            }
            if (this.dialog === dialog) {
                this.close();
            }
        } catch (error) {
            if (this.dialog !== dialog) {
                return;
            }
            this.saving = false;
            this.saveButton.disabled = false;
            this.cancelButton.disabled = false;
            this.saveButton.textContent = "保存标注";
            dialog.removeAttribute("aria-busy");
            this.showErrors([error?.message || "保存失败，请重试。"]);
        }
    }
}
