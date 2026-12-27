const API_KEY_STORAGE_KEY = "rlpe.apiAccessKey";
const IMPORT_URL = "/annotations/import";
const IMPORT_STATUSES = new Set(["imported", "skipped", "rejected"]);

/**
 * @typedef {Object} ImportReport
 * @property {"imported" | "skipped" | "rejected"} status
 * @property {string} document_id
 * @property {number} revision
 * @property {Record<string, number>} counts
 * @property {string | null} [detail]
 */

/**
 * @typedef {Object} ImportProgress
 * @property {"start" | "uploading" | "complete"} phase
 * @property {string} message
 * @property {ImportReport} [report]
 */

function readApiKey() {
    try {
        return globalThis.localStorage?.getItem(API_KEY_STORAGE_KEY)?.trim() || "";
    } catch {
        return "";
    }
}

function authHeaders() {
    const headers = {};
    const apiKey = readApiKey();
    if (apiKey) {
        headers["X-API-Key"] = apiKey;
    }
    return headers;
}

function notifyProgress(onProgress, event) {
    if (typeof onProgress !== "function") {
        return;
    }
    try {
        const result = onProgress(event);
        if (result && typeof result.then === "function") {
            void Promise.resolve(result).catch(() => {});
        }
    } catch {
        // Progress reporting must never affect the import result.
    }
}

function isRecord(value) {
    return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function detailText(detail) {
    if (typeof detail === "string") {
        return detail;
    }
    if (detail === null || detail === undefined) {
        return "";
    }
    try {
        return JSON.stringify(detail);
    } catch {
        return String(detail);
    }
}

async function readResponse(response) {
    try {
        const text = await response.text();
        if (!text) {
            return { text: "", payload: null };
        }
        try {
            return { text, payload: JSON.parse(text) };
        } catch {
            return { text, payload: null };
        }
    } catch (cause) {
        return { text: "", payload: null, cause };
    }
}

function httpError(response, payload, text) {
    const hasDetail = isRecord(payload) && Object.hasOwn(payload, "detail");
    const detail = hasDetail ? payload.detail : (text || null);
    const suffix = detailText(detail) ? `：${detailText(detail)}` : "";
    const error = new Error(`ZIP 导入失败（HTTP ${response.status}）${suffix}`);
    error.status = response.status;
    error.detail = detail;
    if (isRecord(payload) && IMPORT_STATUSES.has(payload.status)) {
        error.report = payload;
    }
    return error;
}

function invalidReport(message, status) {
    const error = new Error(message);
    error.status = status;
    return error;
}

function validateReport(payload, status) {
    if (!isRecord(payload)) {
        throw invalidReport("ZIP 导入接口响应不是 JSON 对象。", status);
    }
    if (!IMPORT_STATUSES.has(payload.status)) {
        throw invalidReport("ZIP 导入接口响应缺少有效 status。", status);
    }
    if (typeof payload.document_id !== "string" || !payload.document_id) {
        throw invalidReport("ZIP 导入接口响应缺少有效 document_id。", status);
    }
    if (!Number.isInteger(payload.revision) || payload.revision < 0) {
        throw invalidReport("ZIP 导入接口响应缺少有效 revision。", status);
    }
    if (!isRecord(payload.counts)
        || !Object.values(payload.counts).every((count) => Number.isInteger(count) && count >= 0)) {
        throw invalidReport("ZIP 导入接口响应缺少有效 counts。", status);
    }
    if (payload.detail !== undefined && payload.detail !== null && typeof payload.detail !== "string") {
        throw invalidReport("ZIP 导入接口响应的 detail 无效。", status);
    }
    return payload;
}

/**
 * Upload an annotated ZIP package without changing the current document.
 * Progress is stage-based because fetch does not expose upload completion.
 *
 * @param {File} file
 * @param {{ onProgress?: (progress: ImportProgress) => void }} [options]
 * @returns {Promise<ImportReport>}
 */
export async function importAnnotatedZip(file, { onProgress } = {}) {
    if (!file) {
        throw new TypeError("importAnnotatedZip 需要 ZIP 文件。");
    }
    if (typeof globalThis.FormData !== "function") {
        throw new Error("当前环境不支持 FormData，无法导入 ZIP。");
    }

    notifyProgress(onProgress, { phase: "start", message: "正在准备 ZIP 导入…" });

    const body = new globalThis.FormData();
    if (typeof file.name === "string" && file.name) {
        body.append("file", file, file.name);
    } else {
        body.append("file", file);
    }

    notifyProgress(onProgress, { phase: "uploading", message: "正在上传 ZIP…" });

    let response;
    try {
        response = await globalThis.fetch(IMPORT_URL, {
            method: "POST",
            headers: authHeaders(),
            body
        });
    } catch (cause) {
        if (cause?.name === "AbortError") {
            throw cause;
        }
        const error = new Error("无法连接 ZIP 导入接口。");
        error.cause = cause;
        throw error;
    }

    const { text, payload, cause } = await readResponse(response);
    if (!response.ok) {
        throw httpError(response, payload, text);
    }
    if (cause) {
        throw invalidReport("无法读取 ZIP 导入接口响应。", response.status);
    }
    if (!text) {
        throw invalidReport("ZIP 导入接口返回了空响应。", response.status);
    }
    if (payload === null) {
        throw invalidReport("ZIP 导入接口返回了无效的 JSON。", response.status);
    }

    const report = validateReport(payload, response.status);
    if (report.status === "rejected") {
        const error = new Error(`ZIP 导入被拒绝${detailText(report.detail) ? `：${detailText(report.detail)}` : "。"}`);
        error.status = response.status;
        error.detail = report.detail ?? null;
        error.report = report;
        throw error;
    }

    notifyProgress(onProgress, {
        phase: "complete",
        message: "ZIP 导入完成。",
        report
    });
    return report;
}
