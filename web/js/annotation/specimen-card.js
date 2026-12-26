const SOURCE_KIND_LABELS = { region: "区域", text: "文本", chart: "图表", pdf_text: "PDF 文本", ocr: "OCR" };
const GEO_FIELDS = Object.freeze({
    geo_formation: "formation", geo_member: "member", geo_bed: "bed", geo_sample: "sample",
    geo_country: "country", geo_region: "region", geo_longitude: "longitude",
    geo_latitude: "latitude", geo_stage: "stage", geo_notes: "notes"
});

function hasGeoContextValues(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value)
        && Object.keys(value).some((key) => key !== "id");
}

function formatValue(value) {
    if (typeof value === "string") return value;
    if (value === null || value === undefined) return "";
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
}

function formatEvidence(evidence) {
    const parts = [];
    if (evidence.data_type) parts.push(String(evidence.data_type));
    if (evidence.value_json !== undefined && evidence.value_json !== null && evidence.value_json !== "") {
        parts.push(formatValue(evidence.value_json));
    }
    if (evidence.unit) parts.push(String(evidence.unit));
    if (evidence.source_kind) parts.push(`来源：${SOURCE_KIND_LABELS[evidence.source_kind] || evidence.source_kind}`);
    if (evidence.region_id) parts.push(`区域 ${evidence.region_id}`);
    if (evidence.text_anchor_id) parts.push(`文本 ${evidence.text_anchor_id}`);
    return parts.join(" · ") || "证据条目";
}

export class SpecimenCard {
    constructor(root) {
        this.root = root || document.querySelector(".inspector-body");
        if (!this.root) throw new Error("未找到标本检查器容器。");
        this.empty = this.root.querySelector("#inspector-empty");
        this.fieldsets = [...this.root.querySelectorAll(".inspector-fields")];
        const allInputs = [...this.root.querySelectorAll(".inspector-fields input[name], .inspector-fields select[name]")];
        this.inputs = allInputs.filter((input) => !input.name.startsWith("geo_"));
        this.geoInputs = allInputs.filter((input) => input.name.startsWith("geo_"));
        this.geoFieldset = this.fieldsets.find((fieldset) => fieldset.querySelector("legend")?.textContent.includes("来自哪里"));
        this.evidenceFieldset = this.fieldsets.find((fieldset) => fieldset.querySelector("legend")?.textContent.includes("证据在哪里"));
        this.geoContent = this.root.querySelector("#geo-context-summary");
        this.validationBox = this.root.querySelector("#specimen-validation");
        this.evidenceContent = this.evidenceFieldset?.querySelector(".placeholder-list");
        this.card = null;
        this.handlers = {};
        this.eventsBound = false;
        this.busy = false;
        this.dirtyInputs = new WeakMap();
        this.dirtyGeoInputs = new WeakMap();
        this.suppressGeoChange = new WeakSet();
        this.suppressSpecimenChanges = new WeakSet();
    }

    render(card) {
        this.card = card?.id ? card : null;
        const hasCard = Boolean(this.card);
        if (this.empty) this.empty.hidden = hasCard;
        for (const fieldset of this.fieldsets) fieldset.disabled = !hasCard;
        for (const input of this.inputs) {
            const preserveDraft = Boolean(this.card) && this.dirtyInputs.get(input) === this.card.id;
            if (!preserveDraft) {
                if (input.type === "checkbox") input.checked = hasCard ? Boolean(this.card[input.name]) : false;
                else {
                    const value = hasCard ? formatValue(this.card[input.name]) : "";
                    input.value = input.name === "scale_unit" && !value ? "μm" : value;
                }
                this.dirtyInputs.delete(input);
            }
        }
        this.renderGeoContext();
        this.renderEvidence();
        this.setValidationIssues([]);
    }

    clearInputDrafts(cardId, fields) {
        if (this.card?.id !== cardId) return;
        const draftFields = new Set(Array.isArray(fields) ? fields : []);
        for (const input of [...this.inputs, ...this.geoInputs]) {
            const field = input.name.startsWith("geo_")
                ? `geo_context_snapshot.${GEO_FIELDS[input.name]}`
                : input.name;
            if (!draftFields.has(field)) continue;
            this.dirtyInputs.delete(input);
            this.dirtyGeoInputs.delete(input);
            if (document.activeElement === input) {
                if (input.name.startsWith("geo_")) this.suppressGeoChange.add(input);
                else this.suppressSpecimenChanges.add(input);
                input.blur();
            }
        }
    }

    bindEvents(handlers) {
        if (!handlers || typeof handlers !== "object") throw new TypeError("bindEvents(handlers) 需要事件处理对象。");
        this.handlers = handlers;
        if (this.eventsBound) return;
        for (const input of this.inputs) {
            input.addEventListener("input", () => {
                if (!this.card || input.disabled) return;
                this.dirtyInputs.set(input, this.card.id);
                if (typeof this.handlers.onInputDraft === "function") {
                    const value = input.type === "checkbox" ? input.checked : input.value;
                    this.handlers.onInputDraft(this.card.id, input.name, value, this.card, "specimen_card");
                }
            });
            input.addEventListener("change", () => {
                if (this.suppressSpecimenChanges.delete(input)) return;
                this.dirtyInputs.delete(input);
                if (!this.card || input.disabled) return;
                if (typeof this.handlers.onUpdate === "function") {
                    const value = input.type === "checkbox" ? input.checked : input.value;
                    this.handlers.onUpdate(this.card.id, { [input.name]: value }, this.card);
                }
            });
        }
        for (const input of this.geoInputs) {
            input.addEventListener("input", () => {
                if (!this.card || input.disabled) return;
                this.dirtyGeoInputs.set(input, this.card.id);
                if (typeof this.handlers.onInputDraft === "function") {
                    this.handlers.onInputDraft(this.card.id, input.name, input.value, this.card, "geo_context");
                }
            });
            input.addEventListener("change", () => {
                this.dirtyGeoInputs.delete(input);
                if (this.suppressGeoChange.delete(input)) return;
                if (!this.card || input.disabled || this.busy) return;
                if (typeof this.handlers.onGeoContextUpdate === "function") {
                    this.handlers.onGeoContextUpdate(this.card.id, { [input.name]: input.value }, this.card);
                }
            });
        }
        this.eventsBound = true;
    }

    renderGeoContext() {
        const inlineContext = this.card?.geo_context;
        const context = this.card?.geo_context_id && hasGeoContextValues(inlineContext)
            ? inlineContext
            : hasGeoContextValues(this.card?.geo_context_snapshot)
                ? this.card.geo_context_snapshot
                : hasGeoContextValues(inlineContext) ? inlineContext : null;
        if (this.geoContent) {
            if (!this.card) {
                this.geoContent.textContent = "选择标本卡后显示地质数据";
            } else {
                const details = context
                    ? [
                        context.formation,
                        context.member,
                        context.bed,
                        context.sample,
                        context.country,
                        context.region,
                        context.stage
                    ]
                        .filter((value) => typeof value === "string" && value.trim())
                        .join(" · ")
                    : "";
                this.geoContent.textContent = details || "尚未填写地质数据";
            }
        }
        for (const input of this.geoInputs) {
            const preserveDraft = Boolean(this.card) && this.dirtyGeoInputs.get(input) === this.card.id;
            if (!preserveDraft) {
                input.value = context ? formatValue(context[GEO_FIELDS[input.name]]) : "";
                this.dirtyGeoInputs.delete(input);
            }
        }
    }

    renderEvidence() {
        if (!this.evidenceContent) return;
        const evidence = Array.isArray(this.card?.evidence) ? this.card.evidence : [];
        this.evidenceContent.replaceChildren();
        if (evidence.length === 0) {
            const empty = document.createElement("span");
            empty.textContent = this.card ? "尚无证据条目" : "选择标本卡后显示证据";
            this.evidenceContent.append(empty);
            return;
        }
        for (const item of evidence) {
            const row = document.createElement("span");
            row.textContent = formatEvidence(item);
            row.title = row.textContent;
            this.evidenceContent.append(row);
        }
    }

    prepareGeoContextEdit(cardId) {
        if (this.card?.id !== cardId) return;
        for (const input of this.geoInputs) {
            if (document.activeElement === input) {
                this.suppressGeoChange.add(input);
                input.blur();
            }
        }
    }

    setGeoContextBusy(busy) {
        this.busy = Boolean(busy);
        if (this.geoFieldset) this.geoFieldset.setAttribute("aria-busy", String(this.busy));
    }

    setValidationIssues(issues) {
        const list = Array.isArray(issues) ? issues : [];
        for (const input of [...this.inputs, ...this.geoInputs]) input.removeAttribute("aria-invalid");
        if (!this.validationBox) return;
        this.validationBox.replaceChildren();
        if (list.length === 0) { this.validationBox.hidden = true; return; }
        const title = document.createElement("strong");
        title.textContent = "需要修正";
        const items = document.createElement("ul");
        for (const issue of list) {
            const item = document.createElement("li");
            const message = issue.message || issue.code || "字段无效";
            item.textContent = issue.code ? `${message}（${issue.code}）` : message;
            items.append(item);
            const field = issue.field || "";
            const geoField = Object.hasOwn(GEO_FIELDS, field) ? field : Object.keys(GEO_FIELDS).find((name) => GEO_FIELDS[name] === field);
            const input = [...this.inputs, ...this.geoInputs].find((candidate) => candidate.name === (geoField || field));
            input?.setAttribute("aria-invalid", "true");
        }
        this.validationBox.append(title, items);
        this.validationBox.hidden = false;
    }
}
