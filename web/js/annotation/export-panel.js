const API_KEY_STORAGE_KEY = "rlpe.apiAccessKey";

const EXPORT_OPTIONS = [
    {
        format: "jsonl",
        label: "JSONL",
        description: "Canonical 标本卡，一行一条记录",
        filename: "annotations.jsonl"
    },
    {
        format: "csv",
        label: "CSV bundle",
        description: "ZIP 包含 specimens、evidence、geo_contexts",
        filename: "annotations-csv.zip"
    },
    {
        format: "xlsx",
        label: "Excel",
        description: "三个 sheet 的人工检查工作簿",
        filename: "annotations.xlsx"
    },
    {
        format: "images",
        label: "分割图像 ZIP",
        description: "按标本区域裁剪 PNG，文件名含属名/种名/作者年份/图版/序号",
        filename: "annotations-images.zip"
    },
    {
        format: "rlpe",
        label: "RLPE JSONL",
        description: "只读适配导出，不写回 RLPE 文件",
        filename: "annotations-rlpe.jsonl"
    },
    {
        format: "full",
        label: "完整标注 ZIP（含 PDF）",
        description: "包含 PDF、JSON、Excel、CSV、分割图像与事件历史，便于完整归档和重新导入",
        filename: "annotations-full.zip"
    }
];

function readApiKey() {
    try {
        return globalThis.localStorage?.getItem(API_KEY_STORAGE_KEY)?.trim() || "";
    } catch {
        return "";
    }
}

function authHeaders(extra = {}) {
    const headers = { ...extra };
    const apiKey = readApiKey();
    if (apiKey) {
        headers["X-API-Key"] = apiKey;
    }
    return headers;
}

function applyStyle(element, styles) {
    Object.assign(element.style, styles);
    return element;
}

async function readJson(response) {
    const text = await response.text();
    if (!text) {
        return null;
    }
    try {
        return JSON.parse(text);
    } catch {
        throw new Error("接口返回了无效的 JSON。");
    }
}

async function httpError(response, action) {
    let detail = "";
    try {
        const text = await response.text();
        if (text) {
            try {
                const payload = JSON.parse(text);
                const value = payload?.detail ?? payload;
                detail = typeof value === "string" ? value : JSON.stringify(value);
            } catch {
                detail = text;
            }
        }
    } catch {
        // Keep the HTTP status fallback when the error body cannot be read.
    }
    const message = detail
        ? `${action}：${detail}`
        : `${action}（HTTP ${response.status}）`;
    const error = new Error(message);
    error.status = response.status;
    return error;
}

function filenameFromResponse(response, fallback) {
    const header = response.headers?.get?.("content-disposition") || "";
    const utf8Match = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(header);
    const quotedMatch = /filename\s*=\s*"([^"]+)"/i.exec(header);
    const bareMatch = /filename\s*=\s*([^;]+)/i.exec(header);
    let filename = quotedMatch?.[1] || bareMatch?.[1]?.trim() || fallback;
    if (utf8Match?.[1]) {
        try {
            filename = decodeURIComponent(utf8Match[1]);
        } catch {
            filename = utf8Match[1];
        }
    }
    filename = filename.replace(/^['"]|['"]$/g, "").split(/[\\/]/).pop();
    return filename || fallback;
}

export class ExportPanel {
    constructor() {
        this.dialog = null;
        this.documentId = "";
        this.previousFocus = null;
        this.controller = null;
        this.busy = false;
        this.beforeExport = null;
        this.status = null;
        this.issuesSection = null;
        this.issuesList = null;
        this.errorBox = null;
        this.authorInput = null;
        this.exportButtons = [];
    }

    open(documentId, { beforeExport } = {}) {
        if (typeof documentId !== "string" || !documentId.trim()) {
            throw new TypeError("open(documentId) 需要非空文档 ID。");
        }
        const document = globalThis.document;
        if (!document?.body) {
            throw new Error("ExportPanel 只能在浏览器文档中打开。");
        }

        this.close();
        this.documentId = documentId.trim();
        this.beforeExport = typeof beforeExport === "function" ? beforeExport : null;
        this.previousFocus = document.activeElement;
        this.busy = false;

        const dialog = document.createElement("dialog");
        dialog.className = "export-panel";
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        applyStyle(dialog, {
            width: "min(640px, calc(100vw - 32px))",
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
        title.id = "export-panel-title";
        title.textContent = "导出标注";
        applyStyle(title, {
            margin: "0",
            fontSize: "20px",
            lineHeight: "1.3"
        });

        const description = document.createElement("p");
        description.id = "export-panel-description";
        description.textContent = "每次导出前都会校验当前文档；存在问题时会列出全部问题并停止导出。";
        applyStyle(description, {
            margin: "6px 0 0",
            color: "var(--muted, #64748b)",
            fontSize: "13px",
            lineHeight: "1.5"
        });
        dialog.setAttribute("aria-labelledby", title.id);
        dialog.setAttribute("aria-describedby", description.id);

        const headingGroup = document.createElement("div");
        headingGroup.append(title, description);

        const closeButton = document.createElement("button");
        closeButton.type = "button";
        closeButton.className = "text-button";
        closeButton.textContent = "关闭";
        closeButton.setAttribute("aria-label", "关闭导出面板");
        closeButton.addEventListener("click", () => this.close());

        const header = applyStyle(document.createElement("header"), {
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
            gap: "16px",
            padding: "20px 20px 0"
        });
        header.append(headingGroup, closeButton);

        const documentLine = applyStyle(document.createElement("p"), {
            margin: "16px 20px 0",
            color: "var(--muted, #64748b)",
            fontSize: "13px",
            overflowWrap: "anywhere"
        });
        const documentLabel = document.createElement("strong");
        documentLabel.textContent = "当前文档：";
        const documentCode = document.createElement("code");
        documentCode.textContent = this.documentId;
        documentLine.append(documentLabel, documentCode);

        const authorLabel = document.createElement("label");
        applyStyle(authorLabel, {
            display: "grid",
            gap: "6px",
            margin: "12px 20px 0",
            fontSize: "13px",
            color: "var(--text, #172033)"
        });
        authorLabel.textContent = "作者20xx（用于图像文件名）";
        const authorInput = document.createElement("input");
        authorInput.type = "text";
        authorInput.id = "export-author-year";
        authorInput.name = "author_year";
        authorInput.placeholder = "如 Carter&Orchard2013";
        applyStyle(authorInput, {
            padding: "8px 10px",
            border: "1px solid var(--border, #dbe3ee)",
            borderRadius: "var(--radius-sm, 8px)",
            fontSize: "14px"
        });
        authorLabel.append(authorInput);
        this.authorInput = authorInput;

        const status = applyStyle(document.createElement("p"), {
            margin: "12px 20px 0",
            fontSize: "13px",
            lineHeight: "1.5"
        });
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");
        status.dataset.state = "idle";
        status.textContent = "请选择导出格式。";
        this.status = status;

        const issuesSection = applyStyle(document.createElement("section"), {
            margin: "12px 20px 0",
            padding: "12px",
            border: "1px solid #fecaca",
            borderRadius: "var(--radius-sm, 8px)",
            background: "#fef2f2",
            color: "#991b1b"
        });
        issuesSection.hidden = true;
        const issuesHeading = applyStyle(document.createElement("h3"), {
            margin: "0 0 8px",
            fontSize: "14px"
        });
        issuesHeading.textContent = "校验问题";
        const issuesList = applyStyle(document.createElement("ul"), {
            margin: "0",
            paddingLeft: "20px",
            display: "grid",
            gap: "6px",
            fontSize: "13px",
            lineHeight: "1.5",
            overflowWrap: "anywhere"
        });
        issuesSection.append(issuesHeading, issuesList);
        this.issuesSection = issuesSection;
        this.issuesList = issuesList;

        const errorBox = applyStyle(document.createElement("div"), {
            margin: "12px 20px 0",
            padding: "10px 12px",
            border: "1px solid #fecaca",
            borderRadius: "var(--radius-sm, 8px)",
            background: "#fef2f2",
            color: "#991b1b",
            fontSize: "13px",
            lineHeight: "1.5",
            overflowWrap: "anywhere"
        });
        errorBox.setAttribute("role", "alert");
        errorBox.setAttribute("aria-live", "assertive");
        errorBox.hidden = true;
        this.errorBox = errorBox;

        const actions = applyStyle(document.createElement("div"), {
            display: "grid",
            gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
            gap: "10px",
            padding: "16px 20px 20px"
        });
        this.exportButtons = [];
        for (const option of EXPORT_OPTIONS) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "button";
            button.setAttribute("data-export-format", option.format);
            applyStyle(button, {
                display: "grid",
                gap: "4px",
                padding: "12px",
                border: "1px solid var(--border, #dbe3ee)",
                borderRadius: "var(--radius-sm, 8px)",
                background: "var(--surface, #ffffff)",
                color: "var(--text, #172033)",
                textAlign: "left",
                cursor: "pointer"
            });
            const label = document.createElement("strong");
            label.textContent = option.label;
            const hint = applyStyle(document.createElement("span"), {
                color: "var(--muted, #64748b)",
                fontSize: "12px",
                fontWeight: "400",
                lineHeight: "1.4"
            });
            hint.textContent = option.description;
            button.append(label, hint);
            button.addEventListener("click", () => this.runExport(option, dialog, this.documentId));
            this.exportButtons.push(button);
            actions.append(button);
        }

        dialog.append(header, documentLine, authorLabel, status, issuesSection, errorBox, actions);
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            this.close();
        });
        dialog.addEventListener("close", () => {
            if (this.dialog === dialog) {
                this.close();
            }
        });

        document.body.append(dialog);
        this.dialog = dialog;
        if (typeof dialog.showModal === "function") {
            dialog.showModal();
        } else {
            dialog.setAttribute("open", "");
        }
        void this.prefillCitation(documentId, dialog, authorInput);
        this.exportButtons[0]?.focus();
    }

    close() {
        const dialog = this.dialog;
        this.dialog = null;
        this.controller?.abort();
        this.controller = null;
        this.busy = false;
        this.beforeExport = null;
        this.exportButtons = [];
        this.status = null;
        this.issuesSection = null;
        this.issuesList = null;
        this.errorBox = null;
        this.authorInput = null;
        if (dialog?.open && typeof dialog.close === "function") {
            dialog.close();
        }
        dialog?.remove();
        if (this.previousFocus?.isConnected) {
            this.previousFocus.focus();
        }
        this.previousFocus = null;
        this.documentId = "";
    }

    async runExport(option, dialog, documentId) {
        if (this.busy || this.dialog !== dialog || this.documentId !== documentId) {
            return;
        }

        this.busy = true;
        this.setBusy(true, dialog);
        this.hideError();
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        this.controller = controller;
        let stage = "同步";

        try {
            if (typeof this.beforeExport === "function") {
                await this.beforeExport(documentId);
                if (this.dialog !== dialog) return;
            }
            stage = "校验";
            const validation = await this.fetchValidation(documentId, controller);
            if (this.dialog !== dialog) {
                return;
            }
            if (validation?.document_id !== documentId) {
                throw new Error("校验响应的 document_id 与当前文档不一致。");
            }
            if (!Number.isInteger(validation?.revision) || validation.revision < 0) {
                throw new Error("校验响应缺少有效 revision。");
            }
            if (!Array.isArray(validation.issues)) {
                throw new Error("校验响应缺少 issues 列表。");
            }

            if (validation.issues.length > 0) {
                this.showIssues(validation.issues);
                this.setStatus(`校验发现 ${validation.issues.length} 个问题，已取消导出。`, "error");
                return;
            }

            this.clearIssues();
            stage = "导出";
            this.setStatus("校验通过，正在生成导出文件…", "busy");
            const { blob, filename } = await this.fetchExport(option, documentId, controller);
            if (this.dialog !== dialog) {
                return;
            }
            this.saveBlob(blob, filename);
            this.setStatus(`已下载 ${filename}。`, "success");
        } catch (error) {
            if (this.dialog !== dialog || error?.name === "AbortError") {
                return;
            }
            this.showError(error?.message || "操作失败，请重试。");
            this.setStatus(
                stage === "同步"
                    ? "同步失败，未执行导出。"
                    : stage === "校验"
                        ? "校验失败，未执行导出。"
                        : "导出失败，当前标注未改动。",
                "error"
            );
        } finally {
            if (this.dialog === dialog) {
                this.controller = null;
                this.setBusy(false, dialog);
            }
        }
    }

    async fetchValidation(documentId, controller) {
        const response = await this.apiFetch(
            `/annotations/documents/${encodeURIComponent(documentId)}/validation`,
            { method: "GET", headers: authHeaders(), signal: controller?.signal },
            "无法连接校验接口"
        );
        if (!response.ok) {
            throw await httpError(response, "校验失败");
        }
        return readJson(response);
    }

    async fetchCitation(documentId, controller) {
        const response = await this.apiFetch(
            `/annotations/documents/${encodeURIComponent(documentId)}/citation`,
            { method: "GET", headers: authHeaders(), signal: controller?.signal },
            "无法连接论文信息接口"
        );
        if (!response.ok) {
            return null;
        }
        return readJson(response);
    }

    async prefillCitation(documentId, dialog, input) {
        try {
            const citation = await this.fetchCitation(documentId, null);
            if (this.dialog !== dialog || this.documentId !== documentId) {
                return;
            }
            if (typeof citation?.author_year === "string" && citation.author_year.trim() && !input.value.trim()) {
                input.value = citation.author_year.trim();
            }
        } catch {
            // 预填失败不阻塞导出。
        }
    }

    async fetchExport(option, documentId, controller) {
        const isRlpe = option.format === "rlpe";
        const authorYear = this.authorInput?.value?.trim() || "";
        const exportQuery = `/annotations/export?document_id=${encodeURIComponent(documentId)}&format=${encodeURIComponent(option.format)}`
            + (authorYear ? `&author_year=${encodeURIComponent(authorYear)}` : "");
        const url = isRlpe ? "/annotations/export/rlpe" : exportQuery;
        const options = {
            method: isRlpe ? "POST" : "GET",
            headers: isRlpe
                ? authHeaders({ "Content-Type": "application/json" })
                : authHeaders(),
            signal: controller?.signal
        };
        if (isRlpe) {
            options.body = JSON.stringify({ document_id: documentId });
        }

        const response = await this.apiFetch(url, options, "无法连接导出接口");
        if (!response.ok) {
            throw await httpError(response, "导出失败");
        }
        let blob;
        try {
            blob = await response.blob();
        } catch (cause) {
            const error = new Error("无法读取导出文件响应。");
            error.cause = cause;
            throw error;
        }
        return { blob, filename: filenameFromResponse(response, option.filename) };
    }

    async apiFetch(url, options, networkMessage) {
        try {
            return await fetch(url, options);
        } catch (cause) {
            if (cause?.name === "AbortError") {
                throw cause;
            }
            const error = new Error(networkMessage);
            error.cause = cause;
            throw error;
        }
    }

    saveBlob(blob, filename) {
        const document = globalThis.document;
        if (typeof URL.createObjectURL !== "function") {
            throw new Error("当前浏览器不支持 Blob 下载。");
        }
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = filename;
        anchor.style.display = "none";
        document.body.append(anchor);
        try {
            anchor.click();
        } finally {
            anchor.remove();
            globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
        }
    }

    setBusy(busy, dialog) {
        if (this.dialog !== dialog) {
            return;
        }
        this.busy = busy;
        dialog.setAttribute("aria-busy", String(busy));
        for (const button of this.exportButtons) {
            button.disabled = busy;
        }
    }

    setStatus(message, state) {
        if (!this.status) {
            return;
        }
        this.status.textContent = message;
        this.status.dataset.state = state;
    }

    showIssues(issues) {
        if (!this.issuesList || !this.issuesSection) {
            return;
        }
        this.issuesList.replaceChildren();
        for (const issue of issues) {
            const item = globalThis.document.createElement("li");
            const message = typeof issue?.message === "string" && issue.message
                ? issue.message
                : "未提供问题描述";
            const details = [];
            if (issue?.code) details.push(`code: ${issue.code}`);
            if (issue?.aggregate_id) details.push(`aggregate_id: ${issue.aggregate_id}`);
            if (issue?.field) details.push(`field: ${issue.field}`);
            item.textContent = details.length > 0
                ? `${message}（${details.join("；")}）`
                : message;
            this.issuesList.append(item);
        }
        this.issuesSection.hidden = false;
    }

    clearIssues() {
        this.issuesList?.replaceChildren();
        if (this.issuesSection) {
            this.issuesSection.hidden = true;
        }
    }

    showError(message) {
        if (!this.errorBox) {
            return;
        }
        this.errorBox.textContent = message;
        this.errorBox.hidden = false;
    }

    hideError() {
        if (this.errorBox) {
            this.errorBox.textContent = "";
            this.errorBox.hidden = true;
        }
    }
}
