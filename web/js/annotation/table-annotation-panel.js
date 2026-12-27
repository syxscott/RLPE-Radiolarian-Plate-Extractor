import { buildCellEventPlan, buildRowEventPlan, filterNewPlans, rebaseEventPlans } from "./table-batch.js";

function isBlank(value) {
    return value === null || value === undefined || (typeof value === "string" && value.trim() === "");
}

export function tableRowOptionValue(sourceLabel, pageNo) {
    if (typeof sourceLabel !== "string" || sourceLabel.trim() === "") {
        throw new TypeError("表格行 source_label 必须是非空字符串。");
    }
    if (!Number.isInteger(pageNo) || pageNo < 1) {
        throw new RangeError("表格行 page_no 必须是从 1 开始的整数。");
    }
    return JSON.stringify([sourceLabel, pageNo]);
}

export function resolveTableRow(table, optionValue, pageNo) {
    if (!table || !Array.isArray(table.rows)) return null;
    let parsed;
    try {
        parsed = JSON.parse(optionValue);
    } catch {
        return null;
    }
    if (!Array.isArray(parsed) || parsed.length !== 2) return null;
    const [sourceLabel, rowPageNo] = parsed;
    if (rowPageNo !== pageNo) return null;
    return table.rows.find((row) => row.source_label === sourceLabel && row.page_no === pageNo) || null;
}

function cellBbox(row, column) {
    const columnBbox = column?.bboxes?.[String(row.page_no)];
    if (!Array.isArray(row?.bbox) || !Array.isArray(columnBbox)) {
        throw new Error(`第 ${row?.page_no || "?"} 页缺少行或列 bbox。`);
    }
    const bbox = [
        Math.max(row.bbox[0], columnBbox[0]),
        Math.max(row.bbox[1], columnBbox[1]),
        Math.min(row.bbox[2], columnBbox[2]),
        Math.min(row.bbox[3], columnBbox[3])
    ];
    if (bbox[0] > bbox[2] || bbox[1] > bbox[3]) {
        throw new Error("行 bbox 与列 bbox 没有交集。");
    }
    return bbox;
}

function fallbackCardLabel(card, cardId) {
    const taxon = [card?.genus, card?.species].filter((item) => String(item || "").trim()).join(" ");
    if (taxon) return taxon;
    const figure = String(card?.figure_label || "").trim();
    const number = String(card?.specimen_number || "").trim();
    if (figure || number) return [figure, number].filter(Boolean).join(" / ");
    return cardId;
}

export function formatCardOptionLabel(card, cardId, primaryLabel = fallbackCardLabel(card, cardId)) {
    const figure = String(card?.figure_label || "").trim();
    const number = String(card?.specimen_number ?? "").trim();
    return [
        primaryLabel,
        figure ? `图版 ${figure}` : null,
        number ? `序号 ${number}` : null,
        `ID ${cardId}`
    ].filter(Boolean).join(" · ");
}

export function cardMatchesSearch(card, cardId, primaryLabel, query) {
    const normalizedQuery = String(query || "").trim().toLocaleLowerCase();
    if (!normalizedQuery) return true;
    return formatCardOptionLabel(card, cardId, primaryLabel).toLocaleLowerCase().includes(normalizedQuery);
}

export function annotationCardsSignature(cards = {}) {
    return JSON.stringify(Object.entries(cards || {})
        .map(([cardId, card]) => [
            cardId,
            String(card?.genus || ""),
            String(card?.species || ""),
            String(card?.figure_label || ""),
            String(card?.specimen_number ?? "")
        ])
        .sort(([left], [right]) => left.localeCompare(right)));
}

export class TableAnnotationPanel {
    constructor(root, options = {}) {
        this.root = root;
        this.options = options;
        this.workbench = root.closest(".workbench");
        this.button = document.querySelector("#table-annotation-button");
        this.elements = {
            close: root.querySelector("#table-annotation-close"),
            tableSelect: root.querySelector("#table-select"),
            pageInput: root.querySelector("#table-page-input"),
            cardSearch: root.querySelector("#table-card-search"),
            cardSelect: root.querySelector("#table-card-select"),
            rowSelect: root.querySelector("#table-row-select"),
            matchStatus: root.querySelector("#table-row-match-status"),
            cellFieldset: root.querySelector("#table-cell-fieldset"),
            columnSelect: root.querySelector("#table-column-select"),
            valueInput: root.querySelector("#table-value-input"),
            previewButton: root.querySelector("#table-preview-button"),
            saveButton: root.querySelector("#table-save-button"),
            rowSection: root.querySelector("#table-row-section"),
            rowAction: root.querySelector("#table-annotation-actions"),
            rowValues: root.querySelector("#table-row-values"),
            applyRowButton: root.querySelector("#table-apply-row-button"),
            legend: root.querySelector("#table-legend"),
            status: root.querySelector("#table-panel-status"),
            savedCount: root.querySelector("#table-saved-count")
        };
        this.documentId = null;
        this.definitions = { tables: [], matches: {}, pending: [] };
        this.definitionsStateSignature = "";
        this.definitionsLoading = false;
        this.definitionsRefreshSignature = null;
        this.state = null;
        this.values = new Map();
        this.busy = false;
        this.loadSequence = 0;
        this.bindEvents();
        this.updateControls();
    }

    bindEvents() {
        this.button?.addEventListener("click", () => {
            if (this.root.hidden) void this.open();
            else this.close();
        });
        this.elements.close.addEventListener("click", () => this.close());
        this.elements.tableSelect.addEventListener("change", () => this.onTableChange());
        this.elements.pageInput.addEventListener("input", () => this.onPageInput());
        this.elements.cardSearch.addEventListener("input", () => this.renderCards());
        this.elements.cardSelect.addEventListener("change", () => {
            this.updateControls();
            this.updateSavedCount();
        });
        this.elements.rowSelect.addEventListener("change", () => this.onRowChange());
        this.elements.columnSelect.addEventListener("change", () => {
            this.elements.valueInput.value = this.values.get(this.elements.columnSelect.value) || "";
            this.updateControls();
        });
        this.elements.valueInput.addEventListener("input", () => {
            const column = this.elements.columnSelect.value;
            if (column) this.values.set(column, this.elements.valueInput.value);
            this.syncRowValueInput(column, this.elements.valueInput.value);
            this.updateControls();
        });
        this.elements.rowValues.addEventListener("input", (event) => {
            const input = event.target.closest("input[data-column-key]");
            if (!input) return;
            this.values.set(input.dataset.columnKey, input.value);
            if (input.dataset.columnKey === this.elements.columnSelect.value) {
                this.elements.valueInput.value = input.value;
            }
            this.updateControls();
        });
        this.elements.previewButton.addEventListener("click", () => void this.previewCell());
        this.elements.saveButton.addEventListener("click", () => void this.saveCell());
        this.elements.applyRowButton.addEventListener("click", () => void this.applyRow());
    }

    setDocument(documentId) {
        if (this.documentId === documentId) return;
        this.documentId = documentId || null;
        this.loadSequence += 1;
        this.definitions = { tables: [], matches: {}, pending: [] };
        this.definitionsStateSignature = "";
        this.definitionsLoading = false;
        this.definitionsRefreshSignature = null;
        this.values.clear();
        this.elements.tableSelect.replaceChildren();
        this.elements.rowSelect.replaceChildren();
        this.elements.columnSelect.replaceChildren();
        this.elements.cardSelect.replaceChildren();
        this.elements.rowValues.replaceChildren();
        this.elements.pageInput.value = "";
        this.elements.cardSearch.value = "";
        this.elements.valueInput.value = "";
        this.elements.legend.textContent = "请选择表格。";
        this.elements.matchStatus.textContent = "请选择表格行。";
        this.elements.matchStatus.className = "table-match-status";
        if (!this.documentId) this.close();
        this.setStatus(documentId ? "正在加载表格定义…" : "等待打开文档。", "info");
        if (this.documentId && !this.root.hidden) void this.loadDefinitions();
        this.updateControls();
        this.updateSavedCount();
    }

    refreshState() {
        const state = typeof this.options.getState === "function" ? this.options.getState() : null;
        const documentId = state?.documentId || null;
        if (documentId !== this.documentId) this.setDocument(documentId);
        const nextSignature = annotationCardsSignature(state?.cards);
        const cardsChanged = nextSignature !== this.definitionsStateSignature;
        this.state = state;
        this.renderCards();
        this.updateSavedCount();
        this.updateControls();
        if (this.definitionsLoading) {
            this.definitionsRefreshSignature = nextSignature;
            return;
        }
        if (!cardsChanged || this.root.hidden) return;
        void this.loadDefinitions({
            refreshOnly: this.definitions.tables.length > 0,
            signature: nextSignature
        });
    }

    async open() {
        if (!this.documentId) {
            this.setStatus("请先打开文档。", "error");
            return;
        }
        this.root.hidden = false;
        this.workbench?.classList.add("has-table-panel");
        this.button?.setAttribute("aria-expanded", "true");
        this.updateControls();
        await this.loadDefinitions();
    }

    close() {
        this.root.hidden = true;
        this.workbench?.classList.remove("has-table-panel");
        this.button?.setAttribute("aria-expanded", "false");
    }

    async loadDefinitions({ refreshOnly = false, signature = annotationCardsSignature(this.state?.cards) } = {}) {
        if (!this.documentId) return;
        if (this.definitionsLoading) {
            this.definitionsRefreshSignature = signature;
            return;
        }
        const sequence = ++this.loadSequence;
        const documentId = this.documentId;
        const shouldRefreshMatches = refreshOnly && this.definitions.tables.length > 0;
        this.definitionsLoading = true;
        this.definitionsRefreshSignature = null;
        this.setStatus(shouldRefreshMatches ? "正在刷新行匹配…" : "正在加载表格定义…", "info");
        this.updateControls();
        let loadSucceeded = false;
        try {
            const payload = typeof this.options.fetchTables === "function"
                ? await this.options.fetchTables(documentId)
                : await this.fetchTablesDirect(documentId);
            if (sequence !== this.loadSequence || documentId !== this.documentId) return;
            const nextDefinitions = {
                tables: Array.isArray(payload?.tables) ? payload.tables : [],
                matches: payload?.matches && typeof payload.matches === "object" ? payload.matches : {},
                pending: Array.isArray(payload?.pending) ? payload.pending : []
            };
            if (shouldRefreshMatches) {
                this.definitions.matches = nextDefinitions.matches;
                this.definitions.pending = nextDefinitions.pending;
                this.populateRows();
                this.updateRowMatchStatus();
                this.renderCards();
                this.setStatus("行匹配状态已刷新。", "success");
            } else {
                this.definitions = nextDefinitions;
                this.populateTables();
                this.setStatus(`已加载 ${this.definitions.tables.length} 张表格。`, "success");
            }
            this.definitionsStateSignature = signature;
            const latestSignature = annotationCardsSignature(this.state?.cards);
            if (latestSignature !== signature) {
                this.definitionsRefreshSignature = latestSignature;
            }
            loadSucceeded = true;
        } catch (error) {
            if (sequence !== this.loadSequence || documentId !== this.documentId) return;
            this.setStatus(`表格定义加载失败：${error.message}`, "error");
        } finally {
            if (sequence === this.loadSequence) {
                this.definitionsLoading = false;
                this.updateControls();
                const queuedSignature = this.definitionsRefreshSignature;
                this.definitionsRefreshSignature = null;
                if (loadSucceeded
                    && queuedSignature
                    && queuedSignature !== this.definitionsStateSignature
                    && documentId === this.documentId
                    && !this.root.hidden) {
                    void this.loadDefinitions({
                        refreshOnly: this.definitions.tables.length > 0,
                        signature: queuedSignature
                    });
                }
            }
        }
    }

    async fetchTablesDirect(documentId) {
        const response = await fetch(`/annotations/documents/${encodeURIComponent(documentId)}/tables`, { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
    }

    populateTables() {
        const previous = this.elements.tableSelect.value;
        this.elements.tableSelect.replaceChildren();
        for (const table of this.definitions.tables) {
            const option = document.createElement("option");
            option.value = table.table_id;
            option.textContent = `${table.table_id} · ${table.title}`;
            this.elements.tableSelect.append(option);
        }
        if (this.definitions.tables.some((table) => table.table_id === previous)) {
            this.elements.tableSelect.value = previous;
        }
        this.onTableChange();
    }

    onTableChange() {
        const table = this.currentTable();
        this.values.clear();
        this.elements.rowSelect.replaceChildren();
        this.elements.columnSelect.replaceChildren();
        this.elements.rowValues.replaceChildren();
        this.elements.valueInput.value = "";
        this.elements.cardSearch.value = "";
        this.elements.matchStatus.textContent = "请选择表格行。";
        this.elements.matchStatus.className = "table-match-status";
        if (!table) {
            this.elements.pageInput.value = "";
            this.elements.legend.textContent = "请选择表格。";
            this.elements.rowSection.hidden = true;
            this.updateControls();
            return;
        }
        this.elements.pageInput.min = String(Math.min(...table.pages));
        this.elements.pageInput.max = String(Math.max(...table.pages));
        this.elements.pageInput.value = String(table.pages[0]);
        this.elements.legend.textContent = table.legend || "该表未提供图例。";
        this.elements.rowSection.hidden = false;
        this.populateRows();
        this.populateColumns();
        this.renderRowValues();
        this.updateControls();
    }

    onPageInput() {
        const pageNo = Number(this.elements.pageInput.value);
        const table = this.currentTable();
        if (!table || !Number.isInteger(pageNo) || !table.pages.includes(pageNo)) return;
        this.populateRows();
        this.updateControls();
    }

    populateRows() {
        const table = this.currentTable();
        const pageNo = Number(this.elements.pageInput.value);
        const previous = this.elements.rowSelect.value;
        this.elements.rowSelect.replaceChildren();
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "请选择表格行…";
        this.elements.rowSelect.append(placeholder);
        if (!table) return;
        for (const row of table.rows.filter((item) => item.page_no === pageNo)) {
            const option = document.createElement("option");
            option.value = tableRowOptionValue(row.source_label, row.page_no);
            const candidates = this.definitions.matches[row.source_label] || [];
            const suffix = this.definitions.pending.includes(row.source_label)
                ? "（待复核）"
                : candidates.length === 1
                    ? "（唯一候选）"
                    : candidates.length > 1
                        ? "（多候选）"
                        : "（待复核）";
            option.textContent = `${row.source_label}${suffix}`;
            this.elements.rowSelect.append(option);
        }
        if ([...this.elements.rowSelect.options].some((option) => option.value === previous)) {
            this.elements.rowSelect.value = previous;
        }
    }

    populateColumns() {
        const table = this.currentTable();
        const previous = this.elements.columnSelect.value;
        this.elements.columnSelect.replaceChildren();
        if (!table) return;
        for (const column of table.columns) {
            const option = document.createElement("option");
            option.value = column.key;
            option.textContent = column.label || column.key;
            this.elements.columnSelect.append(option);
        }
        if (table.columns.some((column) => column.key === previous)) {
            this.elements.columnSelect.value = previous;
        }
        this.elements.valueInput.value = this.values.get(this.elements.columnSelect.value) || "";
    }

    onRowChange() {
        const row = this.currentRow();
        this.values.clear();
        this.elements.valueInput.value = "";
        this.renderRowValues();
        if (!row) {
            this.updateRowMatchStatus();
            this.renderCards();
            this.updateControls();
            return;
        }
        this.elements.pageInput.value = String(row.page_no);
        this.elements.cardSelect.value = "";
        this.updateRowMatchStatus();
        this.renderCards();
        this.updateControls();
    }

    updateRowMatchStatus() {
        const row = this.currentRow();
        if (!row) {
            this.elements.matchStatus.textContent = "请选择表格行。";
            this.elements.matchStatus.className = "table-match-status";
            return;
        }
        const candidates = this.definitions.matches[row.source_label] || [];
        if (this.definitions.pending.includes(row.source_label) || row.match_key === null) {
            this.elements.matchStatus.textContent = "待复核：该行不会自动挂卡，请人工选择标本卡。";
            this.elements.matchStatus.className = "table-match-status is-warning";
        } else if (candidates.length === 1) {
            const label = this.cardOptionLabel(candidates[0]);
            this.elements.matchStatus.textContent = `唯一候选：${label}。请从标本卡列表人工确认。`;
            this.elements.matchStatus.className = "table-match-status is-success";
        } else if (candidates.length > 1) {
            this.elements.matchStatus.textContent = `多候选（${candidates.length}）：请人工选择标本卡。`;
            this.elements.matchStatus.className = "table-match-status is-warning";
        } else {
            this.elements.matchStatus.textContent = "待复核：未找到候选卡片，请人工选择标本卡。";
            this.elements.matchStatus.className = "table-match-status is-warning";
        }
    }

    renderCards() {
        const previous = this.elements.cardSelect.value;
        const query = this.elements.cardSearch.value.trim().toLocaleLowerCase();
        const cards = Object.entries(this.state?.cards || {});
        const row = this.currentRow();
        const candidates = row ? (this.definitions.matches[row.source_label] || []) : [];
        const filtered = cards.filter(([cardId, card]) => (
            cardMatchesSearch(card, cardId, this.cardLabel(cardId, card), query)
        ));
        this.elements.cardSelect.replaceChildren();
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = cards.length === 0 ? "当前文档没有标本卡" : "请选择标本卡…";
        this.elements.cardSelect.append(placeholder);
        for (const [cardId, card] of filtered) {
            const option = document.createElement("option");
            option.value = cardId;
            const candidateText = candidates.includes(cardId) ? " · 候选" : "";
            option.textContent = `${this.cardOptionLabel(cardId, card)}${candidateText}`;
            this.elements.cardSelect.append(option);
        }
        if (filtered.some(([cardId]) => cardId === previous)) {
            this.elements.cardSelect.value = previous;
        }
        this.updateControls();
        this.updateSavedCount();
    }

    renderRowValues() {
        this.elements.rowValues.replaceChildren();
        const table = this.currentTable();
        if (!table) return;
        for (const column of table.columns) {
            const label = document.createElement("label");
            const text = document.createElement("span");
            text.textContent = column.label || column.key;
            const input = document.createElement("input");
            input.type = "text";
            input.dataset.columnKey = column.key;
            input.value = this.values.get(column.key) || "";
            input.setAttribute("aria-label", `整行值 ${column.label || column.key}`);
            label.append(text, input);
            this.elements.rowValues.append(label);
        }
    }

    syncRowValueInput(columnKey, value) {
        const input = this.elements.rowValues.querySelector(`input[data-column-key="${CSS.escape(columnKey)}"]`);
        if (input) input.value = value;
    }

    currentTable() {
        return this.definitions.tables.find((table) => table.table_id === this.elements.tableSelect.value) || null;
    }

    currentRow() {
        const table = this.currentTable();
        return resolveTableRow(table, this.elements.rowSelect.value, Number(this.elements.pageInput.value));
    }

    cardLabel(cardId, card = this.state?.cards?.[cardId]) {
        if (typeof this.options.cardLabel === "function") return this.options.cardLabel(cardId);
        return fallbackCardLabel(card, cardId);
    }

    cardOptionLabel(cardId, card = this.state?.cards?.[cardId]) {
        return formatCardOptionLabel(card, cardId, this.cardLabel(cardId, card));
    }

    captureSelection() {
        const table = this.currentTable();
        const row = this.currentRow();
        return {
            documentId: this.documentId,
            table,
            row,
            cardId: this.elements.cardSelect.value,
            columnKey: this.elements.columnSelect.value,
            value: this.elements.valueInput.value
        };
    }

    planContext(selection, baseRevision) {
        return {
            documentId: selection.documentId,
            baseRevision,
            specimenId: selection.cardId,
            table: selection.table.table_id,
            row: selection.row.source_label,
            matchKey: selection.row.match_key,
            pageNo: selection.row.page_no,
            legend: selection.table.legend || null,
            timestamp: new Date().toISOString()
        };
    }

    async buildCellPlans(selection, baseRevision) {
        const column = selection.table.columns.find((item) => item.key === selection.columnKey);
        if (!column) throw new Error("请选择表格列。");
        const plan = await buildCellEventPlan({
            ...this.planContext(selection, baseRevision),
            column: column.key,
            value: selection.value,
            bbox: cellBbox(selection.row, column)
        });
        return { plans: [plan], events: plan.events };
    }

    async buildRowPlans(selection, baseRevision, values = this.values) {
        const columns = selection.table.columns.map((column) => ({
            key: column.key,
            value: values.get(column.key) || "",
            bbox: cellBbox(selection.row, column)
        }));
        const plan = await buildRowEventPlan({
            ...this.planContext(selection, baseRevision),
            columns
        });
        return { plans: plan.plans, events: plan.events };
    }

    finalisePlans(built, baseRevision) {
        const state = typeof this.options.getState === "function" ? this.options.getState() : null;
        const filtered = filterNewPlans(built.plans, state?.evidence || {});
        if (filtered.conflicts.length > 0) {
            throw new Error(`冲突：${filtered.conflicts.length} 个单元格已存在不同值，整批未保存。`);
        }
        const freshPlans = rebaseEventPlans(filtered.fresh, baseRevision);
        return {
            events: freshPlans.flatMap((plan) => plan.events),
            skipped: filtered.skipped.length,
            planned: built.plans.length
        };
    }

    async saveCell() {
        if (this.busy) return;
        const selection = this.captureSelection();
        if (!selection.cardId || !selection.row || !selection.columnKey || isBlank(selection.value)) return;
        this.setBusy(true);
        this.setStatus("正在保存单元格…", "info");
        try {
            const result = await this.options.save(async (baseRevision) => (
                this.finalisePlans(await this.buildCellPlans(selection, baseRevision), baseRevision)
            ));
            this.setSaveResult(result, "单元格");
        } catch (error) {
            this.setStatus(`保存失败：${error.message}`, "error");
        } finally {
            this.setBusy(false);
        }
    }

    async applyRow() {
        if (this.busy) return;
        const selection = this.captureSelection();
        if (!selection.cardId || !selection.row) return;
        const values = new Map(this.values);
        const nonBlankCount = selection.table.columns.filter((column) => !isBlank(values.get(column.key))).length;
        if (nonBlankCount === 0) return;
        this.setBusy(true);
        this.setStatus("正在保存整行…", "info");
        try {
            const result = await this.options.save(async (baseRevision) => (
                this.finalisePlans(await this.buildRowPlans(selection, baseRevision, values), baseRevision)
            ));
            this.setSaveResult(result, "整行");
        } catch (error) {
            this.setStatus(`保存失败：${error.message}`, "error");
        } finally {
            this.setBusy(false);
        }
    }

    setSaveResult(result, label) {
        const saved = Number(result?.saved) || 0;
        const skipped = Number(result?.skipped) || 0;
        if (saved > 0) {
            this.setStatus(`已保存 ${saved} 个${label}单元格${skipped ? `，跳过 ${skipped} 个重复项` : ""}。`, "success");
        } else if (skipped > 0) {
            this.setStatus(`已跳过 ${skipped} 个重复${label}，未生成重复证据。`, "warning");
        } else {
            this.setStatus("没有需要保存的单元格。", "warning");
        }
    }

    async previewCell() {
        if (this.busy) return;
        const selection = this.captureSelection();
        if (!selection.row || !selection.columnKey) return;
        const column = selection.table.columns.find((item) => item.key === selection.columnKey);
        if (!column) return;
        try {
            const bbox = cellBbox(selection.row, column);
            await this.options.preview({ pageNo: selection.row.page_no, bbox });
            this.setStatus(`已切换到第 ${selection.row.page_no} 页并高亮单元格。`, "success");
        } catch (error) {
            this.setStatus(`预览失败：${error.message}`, "error");
        }
    }

    setBusy(busy) {
        this.busy = busy;
        this.root.setAttribute("aria-busy", String(busy));
        this.updateControls();
    }

    setStatus(message, state = "info") {
        this.elements.status.textContent = message;
        this.elements.status.className = `table-panel-status${state === "info" ? "" : ` is-${state}`}`;
    }

    updateSavedCount() {
        const evidence = Object.values(this.state?.evidence || {});
        const cardId = this.elements.cardSelect.value;
        const count = evidence.filter((item) => (
            item.data_type === "table_cell" && (!cardId || item.specimen_id === cardId)
        )).length;
        this.elements.savedCount.textContent = `已保存 ${count} 个表格单元格`;
    }

    updateControls() {
        const ready = Boolean(this.documentId && this.state?.ready);
        const table = this.currentTable();
        const row = this.currentRow();
        const cardId = this.elements.cardSelect.value;
        const value = this.elements.valueInput.value;
        const nonBlankCount = table
            ? table.columns.filter((column) => !isBlank(this.values.get(column.key))).length
            : 0;
        this.elements.rowAction.hidden = this.elements.rowSection.hidden;
        if (this.button) this.button.disabled = !ready || this.busy;
        this.elements.tableSelect.disabled = !ready || this.busy || this.definitions.tables.length === 0;
        this.elements.pageInput.disabled = !ready || this.busy || !table;
        this.elements.cardSearch.disabled = !ready || this.busy;
        this.elements.cardSelect.disabled = !ready || this.busy || Object.keys(this.state?.cards || {}).length === 0;
        this.elements.rowSelect.disabled = !ready || this.busy || !table;
        this.elements.cellFieldset.disabled = !ready || this.busy || !table || !row;
        this.elements.previewButton.disabled = this.busy || !ready || !row || !this.elements.columnSelect.value;
        this.elements.saveButton.disabled = this.busy || !ready || !cardId || !row
            || !this.elements.columnSelect.value || isBlank(value);
        this.elements.applyRowButton.disabled = this.busy || !ready || !cardId || !row
            || nonBlankCount === 0;
        this.elements.applyRowButton.textContent = nonBlankCount > 0 ? `应用整行 ${nonBlankCount}` : "应用整行";
        for (const input of this.elements.rowValues.querySelectorAll("input[data-column-key]")) {
            input.disabled = this.busy || !ready || !row;
        }
    }
}
