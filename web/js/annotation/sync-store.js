const DATABASE_NAME = "rlpe-annotation-drafts";
const DATABASE_VERSION = 1;
const STORE_NAME = "events";
const DEBOUNCE_MS = 800;

function openDatabase() {
    return new Promise((resolve, reject) => {
        if (typeof indexedDB === "undefined") {
            reject(new Error("IndexedDB is not available"));
            return;
        }

        const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
                db.createObjectStore(STORE_NAME, { keyPath: "event_id" });
            }
        };
        request.onsuccess = () => {
            const db = request.result;
            db.onversionchange = () => db.close();
            resolve(db);
        };
        request.onerror = () => reject(request.error || new Error("Unable to open annotation drafts database"));
        request.onblocked = () => reject(new Error("Annotation drafts database upgrade is blocked"));
    });
}

function runTransaction(db, mode, operation) {
    return new Promise((resolve, reject) => {
        const transaction = db.transaction(STORE_NAME, mode);
        let result;
        const request = operation(transaction.objectStore(STORE_NAME));
        request.onsuccess = () => {
            result = request.result;
        };
        transaction.oncomplete = () => resolve(result);
        transaction.onerror = () => reject(transaction.error || request.error || new Error("IndexedDB transaction failed"));
        transaction.onabort = () => reject(transaction.error || request.error || new Error("IndexedDB transaction aborted"));
    });
}

function readApiKey() {
    try {
        return globalThis.localStorage?.getItem("rlpe.apiAccessKey")?.trim() || "";
    } catch {
        return "";
    }
}

async function readResponsePayload(response) {
    if (typeof response.text === "function") {
        const text = await response.text();
        if (!text) return null;
        try {
            return JSON.parse(text);
        } catch {
            return { detail: text.slice(0, 1000) };
        }
    }
    if (typeof response.json === "function") {
        return response.json();
    }
    return null;
}

function createSyncError(diagnostic, cause) {
    const error = new Error(diagnostic.message);
    error.name = "SyncStoreError";
    error.diagnostic = diagnostic;
    if (cause) error.cause = cause;
    return error;
}

const RECOVERABLE_HTTP_STATUSES = new Set([401, 403, 407, 408, 425, 429]);

function isPermanentHttpStatus(status) {
    return Number.isInteger(status) && status >= 400 && status < 500 && !RECOVERABLE_HTTP_STATUSES.has(status);
}

function isRecoverablePayloadError(code) {
    return typeof code === "string" && /auth|api[_-]?key|forbidden|unauthorized|permission|config/i.test(code);
}

function describeEventFields(payload) {
    const fields = [];
    const values = {};
    if (!payload || typeof payload !== "object") return { fields, values };
    for (const [key, value] of Object.entries(payload)) {
        if (key === "geo_context_snapshot" && value && typeof value === "object" && !Array.isArray(value)) {
            for (const [nestedKey, nestedValue] of Object.entries(value)) {
                const field = `geo_context_snapshot.${nestedKey}`;
                fields.push(field);
                values[field] = nestedValue;
            }
        } else {
            fields.push(key);
            values[key] = value;
        }
    }
    return { fields, values };
}

function describeRejectedEvent(event, diagnostic) {
    const { fields, values } = describeEventFields(event.payload);
    return {
        event_id: event.event_id,
        document_id: event.document_id,
        aggregate_type: event.aggregate_type,
        aggregate_id: event.aggregate_id,
        operation: event.operation,
        fields,
        values,
        server_revision: diagnostic.server_revision ?? null
    };
}

function mergeRejectedEvents(previousEvents, currentEvents) {
    const merged = new Map();
    for (const events of [previousEvents, currentEvents]) {
        if (!Array.isArray(events)) continue;
        for (const event of events) {
            merged.set(event.event_id, event);
        }
    }
    return Array.from(merged.values());
}

function collectDiagnosticChain(diagnostic) {
    const diagnostics = [];
    const seen = new Set();
    for (let current = diagnostic; current && !seen.has(current); current = current.previous_diagnostic) {
        seen.add(current);
        diagnostics.push(current);
    }
    return diagnostics;
}

function linkDiagnostics(diagnostics) {
    for (let index = 0; index < diagnostics.length; index += 1) {
        if (index + 1 < diagnostics.length) {
            diagnostics[index].previous_diagnostic = diagnostics[index + 1];
        } else {
            delete diagnostics[index].previous_diagnostic;
        }
    }
    return diagnostics[0] || null;
}

function compareEvents(left, right) {
    const documentOrder = String(left.document_id).localeCompare(String(right.document_id));
    if (documentOrder !== 0) return documentOrder;
    const revisionOrder = Number(left.base_revision) - Number(right.base_revision);
    if (revisionOrder !== 0) return revisionOrder;
    const timestampOrder = String(left.timestamp || "").localeCompare(String(right.timestamp || ""));
    if (timestampOrder !== 0) return timestampOrder;
    return String(left.event_id).localeCompare(String(right.event_id));
}

export class SyncStore {
    constructor(options = {}) {
        if (options === null || typeof options !== "object" || Array.isArray(options)) {
            throw new TypeError("SyncStore options 必须是对象。");
        }
        if (options.flushCallback !== undefined && typeof options.flushCallback !== "function") {
            throw new TypeError("flushCallback 必须是函数。");
        }
        this.flushCallback = typeof options.flushCallback === "function"
            ? options.flushCallback
            : () => this.flush();
        this.dbPromise = null;
        this.timer = null;
        this.flushPromise = null;
        this.currentStatus = "saved";
        this.lastDiagnostic = null;
        this.discardingDocuments = new Set();
        this.discardGenerations = new Map();
        this.discardPromises = new Map();
        this.activeFlushes = new Set();

        this.handleOnline = () => {
            this.scheduleFlush();
        };
        this.handleVisibilityChange = () => {
            if (document.visibilityState === "visible") {
                this.handleOnline();
            }
        };

        if (typeof window !== "undefined") {
            window.addEventListener("online", this.handleOnline);
        }
        if (typeof document !== "undefined") {
            document.addEventListener("visibilitychange", this.handleVisibilityChange);
        }
    }

    status() {
        return this.currentStatus;
    }

    diagnostics() {
        return this.lastDiagnostic;
    }

    acknowledgeDiagnostics(documentId) {
        const diagnostics = collectDiagnosticChain(this.lastDiagnostic);
        if (diagnostics.length === 0) return;
        let index = diagnostics.findIndex((diagnostic) => diagnostic.document_id === documentId);
        if (index === -1) {
            index = diagnostics.findIndex((diagnostic) => !diagnostic.document_id);
        }
        if (index === -1) return;
        diagnostics.splice(index, 1);
        this.lastDiagnostic = linkDiagnostics(diagnostics);
    }

    async discardDocument(documentId) {
        if (typeof documentId !== "string" || documentId.trim() === "") {
            throw new TypeError("文档 ID 必须是非空字符串。");
        }
        const existing = this.discardPromises.get(documentId);
        if (existing) {
            return existing;
        }
        this.discardingDocuments.add(documentId);
        this.discardGenerations.set(documentId, (this.discardGenerations.get(documentId) || 0) + 1);
        if (this.timer !== null) {
            clearTimeout(this.timer);
            this.timer = null;
        }
        const discardPromise = this.performDiscardDocument(documentId).finally(() => {
            this.discardingDocuments.delete(documentId);
            this.discardPromises.delete(documentId);
        });
        this.discardPromises.set(documentId, discardPromise);
        return discardPromise;
    }

    async performDiscardDocument(documentId) {
        while (this.flushPromise || this.activeFlushes.size > 0) {
            const pendingFlushes = [
                ...(this.flushPromise ? [this.flushPromise] : []),
                ...this.activeFlushes
            ];
            // flush 的错误由原调用方处理；discard 仍需完成本地清理。
            await Promise.allSettled(pendingFlushes);
        }
        if (this.timer !== null) {
            clearTimeout(this.timer);
            this.timer = null;
        }
        const events = await this.readAll();
        for (const event of events) {
            if (event.document_id !== documentId) continue;
            const db = await this.getDatabase();
            await runTransaction(db, "readwrite", (store) => store.delete(event.event_id));
        }
        const remaining = await this.readAll();
        const diagnostics = collectDiagnosticChain(this.lastDiagnostic)
            .filter((diagnostic) => diagnostic.document_id !== documentId);
        this.lastDiagnostic = linkDiagnostics(diagnostics);
        const persistentDiagnostic = diagnostics.find((diagnostic) => diagnostic.permanent === true)
            || diagnostics.find((diagnostic) => diagnostic.code === "stale_revision")
            || null;
        const hasFlushableEvents = remaining.some((event) =>
            !this.discardingDocuments.has(event.document_id));
        if (hasFlushableEvents) {
            this.setStatus("saving");
            this.scheduleFlush();
        } else if (remaining.length > 0) {
            this.setStatus("saving");
        } else if (persistentDiagnostic) {
            this.currentStatus = persistentDiagnostic.status;
        } else {
            this.setStatus("saved");
        }
    }

    async enqueue(event) {
        if (this.discardingDocuments.has(event?.document_id)) {
            throw new TypeError("文档正在丢弃本地标注事件，暂时不能入队。");
        }
        try {
            const discardGeneration = this.discardGenerations.get(event.document_id) || 0;
            const db = await this.getDatabase();
            if (this.discardingDocuments.has(event.document_id)) {
                throw new TypeError("文档正在丢弃本地标注事件，暂时不能入队。");
            }
            await runTransaction(db, "readwrite", (store) => store.put(event));
            if ((this.discardGenerations.get(event.document_id) || 0) !== discardGeneration) {
                await runTransaction(db, "readwrite", (store) => store.delete(event.event_id));
                throw new TypeError("文档正在丢弃本地标注事件，暂时不能入队。");
            }
            if (this.lastDiagnostic?.permanent !== true && this.lastDiagnostic?.code !== "stale_revision") {
                this.lastDiagnostic = null;
            }
            this.setStatus("saving");
            this.scheduleFlush();
        } catch (cause) {
            if (cause instanceof TypeError && cause.message === "文档正在丢弃本地标注事件，暂时不能入队。") {
                throw cause;
            }
            const diagnostic = {
                status: "error",
                code: "indexeddb_write_failed",
                event_id: event?.event_id || null,
                message: "Unable to persist annotation event locally"
            };
            this.currentStatus = diagnostic.status;
            if (this.lastDiagnostic?.permanent === true || this.lastDiagnostic?.code === "stale_revision") {
                this.lastDiagnostic.secondary_diagnostic = diagnostic;
            } else {
                this.lastDiagnostic = diagnostic;
            }
            throw createSyncError(diagnostic, cause);
        }
    }

    async restore(documentId) {
        const events = await this.readAll();
        const documentEvents = events.filter((event) => event.document_id === documentId);
        if (documentEvents.length > 0 && this.currentStatus === "saved") {
            this.setStatus("saving");
            if (!this.discardingDocuments.has(documentId)) {
                this.scheduleFlush();
            }
        }
        return documentEvents;
    }

    flush() {
        if (this.flushPromise) {
            return this.flushPromise;
        }
        if (this.timer !== null) {
            clearTimeout(this.timer);
            this.timer = null;
        }
        this.flushPromise = this.runFlush().finally(() => {
            this.flushPromise = null;
        });
        return this.flushPromise;
    }

    getDatabase() {
        if (!this.dbPromise) {
            this.dbPromise = openDatabase().catch((error) => {
                this.dbPromise = null;
                throw error;
            });
        }
        return this.dbPromise;
    }

    async readAll() {
        const db = await this.getDatabase();
        const events = await runTransaction(db, "readonly", (store) => store.getAll());
        return events.sort(compareEvents);
    }

    scheduleFlush() {
        if (this.timer !== null) {
            clearTimeout(this.timer);
        }
        this.timer = setTimeout(() => {
            this.timer = null;
            const flush = () => Promise.resolve()
                .then(() => this.flushCallback())
                .catch(() => {});
            if (this.flushPromise) {
                void this.flushPromise.then(flush, flush);
            } else {
                void flush();
            }
        }, DEBOUNCE_MS);
    }

    setStatus(status) {
        this.currentStatus = status;
    }

    async runFlush() {
        let settleActiveFlush;
        const activeFlush = new Promise((resolve) => {
            settleActiveFlush = resolve;
        });
        this.activeFlushes.add(activeFlush);
        try {
            const persistentDiagnosticsAtStart = collectDiagnosticChain(
                this.lastDiagnostic?.permanent === true || this.lastDiagnostic?.code === "stale_revision"
                    ? this.lastDiagnostic
                    : null
            );
            const persistentDiagnosticAtStart = persistentDiagnosticsAtStart[0] || null;
            const events = await this.readAll();
            if (events.length === 0) {
                const persistentDiagnostic = this.lastDiagnostic?.permanent === true
                    || this.lastDiagnostic?.code === "stale_revision"
                    ? this.lastDiagnostic
                    : null;
                if (persistentDiagnostic) {
                    delete persistentDiagnostic.secondary_diagnostic;
                    this.currentStatus = persistentDiagnostic.status;
                    if (persistentDiagnostic.permanent === true) {
                        const error = createSyncError(persistentDiagnostic);
                        error.synced = [];
                        error.rejected_events = persistentDiagnostic.rejected_events || [];
                        throw error;
                    }
                    return [];
                }
                this.lastDiagnostic = null;
                this.setStatus("saved");
                return [];
            }

            this.setStatus("saving");
            const synced = [];
            const staleDocuments = new Set();
            const rejectedEvents = [];
            const staleDiagnostics = [];
            const permanentDiagnostics = new Map();
            let transientDiagnostic = null;
            for (const event of events) {
                if (staleDocuments.has(event.document_id)
                    || this.discardingDocuments.has(event.document_id)) {
                    continue;
                }
                let result;
                try {
                    result = await this.postEvent(event);
                } catch (cause) {
                    if (this.discardingDocuments.has(event.document_id)) {
                        continue;
                    }
                    const diagnostic = cause.diagnostic;
                    if (diagnostic?.code === "stale_revision") {
                        staleDocuments.add(event.document_id);
                        if (!staleDiagnostics.some((item) => item.document_id === event.document_id)) {
                            staleDiagnostics.push(diagnostic);
                        }
                        continue;
                    }
                    if (diagnostic?.permanent === true) {
                        try {
                            const db = await this.getDatabase();
                            await runTransaction(db, "readwrite", (store) => store.delete(event.event_id));
                        } catch (deleteError) {
                            throw createSyncError({
                                status: "error",
                                code: "indexeddb_delete_failed",
                                event_id: event.event_id,
                                document_id: event.document_id,
                                message: "Rejected annotation event could not be removed from the local queue"
                            }, deleteError);
                        }
                        rejectedEvents.push(describeRejectedEvent(event, diagnostic));
                        if (!permanentDiagnostics.has(event.document_id)) {
                            permanentDiagnostics.set(event.document_id, diagnostic);
                        }
                        continue;
                    }
                    if (!transientDiagnostic) transientDiagnostic = diagnostic;
                    break;
                }
                synced.push({
                    event_id: event.event_id,
                    document_id: event.document_id,
                    revision: result.revision
                });
                try {
                    const db = await this.getDatabase();
                    await runTransaction(db, "readwrite", (store) => store.delete(event.event_id));
                } catch (cause) {
                    const diagnostic = {
                        status: "error",
                        code: "indexeddb_delete_failed",
                        event_id: event.event_id,
                        document_id: event.document_id,
                        message: "Annotation event synced but could not be removed from the local queue"
                    };
                    const newPermanentDiagnostics = Array.from(permanentDiagnostics.values());
                    for (const permanentDiagnostic of newPermanentDiagnostics) {
                        const previousRejectedEvents = persistentDiagnosticsAtStart
                            .filter((previous) => previous.document_id === permanentDiagnostic.document_id)
                            .flatMap((previous) => Array.isArray(previous.rejected_events)
                                ? previous.rejected_events.filter((item) => item.document_id === permanentDiagnostic.document_id)
                                : []);
                        permanentDiagnostic.rejected_events = mergeRejectedEvents(
                            previousRejectedEvents,
                            rejectedEvents.filter((item) => item.document_id === permanentDiagnostic.document_id)
                        );
                    }
                    const supersededDocuments = new Set(
                        [...newPermanentDiagnostics, ...staleDiagnostics].map((item) => item.document_id)
                    );
                    const batchDiagnostics = [
                        ...newPermanentDiagnostics,
                        ...staleDiagnostics.filter((item) => !newPermanentDiagnostics.some(
                            (permanent) => permanent.document_id === item.document_id
                        )),
                        ...persistentDiagnosticsAtStart.filter((item) => !supersededDocuments.has(item.document_id))
                    ];
                    const primaryDiagnostic = persistentDiagnosticAtStart || batchDiagnostics[0] || diagnostic;
                    linkDiagnostics([
                        primaryDiagnostic,
                        ...batchDiagnostics.filter((item) => item !== primaryDiagnostic)
                    ]);
                    if (primaryDiagnostic !== diagnostic) {
                        primaryDiagnostic.secondary_diagnostic = diagnostic;
                    }
                    const error = createSyncError(primaryDiagnostic, cause);
                    error.synced = synced;
                    if (Array.isArray(primaryDiagnostic.rejected_events)) {
                        error.rejected_events = primaryDiagnostic.rejected_events;
                    }
                    if (primaryDiagnostic !== diagnostic) {
                        error.secondary_diagnostic = diagnostic;
                    }
                    const retryScheduled = events.some((event) =>
                        !staleDocuments.has(event.document_id)
                        && !this.discardingDocuments.has(event.document_id));
                    if (retryScheduled) {
                        this.scheduleFlush();
                        error.retryScheduled = true;
                    }
                    throw error;
                }
            }

            const remaining = await this.readAll();
            const newPermanentDiagnostics = Array.from(permanentDiagnostics.values());
            if (newPermanentDiagnostics.length > 0) {
                for (const diagnostic of newPermanentDiagnostics) {
                    const previousRejectedEvents = persistentDiagnosticsAtStart
                        .filter((previous) => previous.document_id === diagnostic.document_id)
                        .flatMap((previous) => Array.isArray(previous.rejected_events)
                            ? previous.rejected_events.filter((item) => item.document_id === diagnostic.document_id)
                            : []);
                    diagnostic.rejected_events = mergeRejectedEvents(
                        previousRejectedEvents,
                        rejectedEvents.filter((item) => item.document_id === diagnostic.document_id)
                    );
                }
                const supersededDocuments = new Set(
                    [...newPermanentDiagnostics, ...staleDiagnostics].map((diagnostic) => diagnostic.document_id)
                );
                const retainedDiagnostics = persistentDiagnosticsAtStart.filter((previous) =>
                    !supersededDocuments.has(previous.document_id));
                linkDiagnostics([
                    ...newPermanentDiagnostics,
                    ...staleDiagnostics.filter((diagnostic) =>
                        !newPermanentDiagnostics.some((permanent) => permanent.document_id === diagnostic.document_id)),
                    ...retainedDiagnostics
                ]);
                const permanentDiagnostic = newPermanentDiagnostics[0];
                if (transientDiagnostic) permanentDiagnostic.secondary_diagnostic = transientDiagnostic;
                this.currentStatus = permanentDiagnostic.status;
                this.lastDiagnostic = permanentDiagnostic;
                const error = createSyncError(permanentDiagnostic);
                error.synced = synced;
                error.rejected_events = permanentDiagnostic.rejected_events;
                if (transientDiagnostic) error.secondary_diagnostic = transientDiagnostic;
                if (remaining.some((event) => !staleDocuments.has(event.document_id)
                    && !this.discardingDocuments.has(event.document_id))) {
                    this.setStatus("saving");
                    this.scheduleFlush();
                    error.retryScheduled = true;
                }
                throw error;
            }
            if (staleDiagnostics.length > 0) {
                const staleDocumentsWithDiagnostics = new Set(
                    staleDiagnostics.map((diagnostic) => diagnostic.document_id)
                );
                const retainedDiagnostics = persistentDiagnosticsAtStart.filter((previous) =>
                    !(staleDocumentsWithDiagnostics.has(previous.document_id)
                        && previous.code === "stale_revision"));
                linkDiagnostics([...staleDiagnostics, ...retainedDiagnostics]);
                const staleDiagnostic = staleDiagnostics[0];
                if (transientDiagnostic) staleDiagnostic.secondary_diagnostic = transientDiagnostic;
                this.currentStatus = staleDiagnostic.status;
                this.lastDiagnostic = staleDiagnostic;
                if (remaining.some((event) => !staleDocuments.has(event.document_id)
                    && !this.discardingDocuments.has(event.document_id))) {
                    this.setStatus("saving");
                    this.scheduleFlush();
                }
                return synced;
            }
            if (transientDiagnostic) {
                const primaryDiagnostic = persistentDiagnosticAtStart || transientDiagnostic;
                if (persistentDiagnosticAtStart) primaryDiagnostic.secondary_diagnostic = transientDiagnostic;
                this.currentStatus = primaryDiagnostic.status;
                this.lastDiagnostic = primaryDiagnostic;
                const error = createSyncError(primaryDiagnostic);
                error.synced = synced;
                if (Array.isArray(primaryDiagnostic.rejected_events)) {
                    error.rejected_events = primaryDiagnostic.rejected_events;
                }
                if (persistentDiagnosticAtStart) error.secondary_diagnostic = transientDiagnostic;
                const retryScheduled = remaining.some((event) =>
                    !this.discardingDocuments.has(event.document_id));
                if (retryScheduled) this.scheduleFlush();
                error.retryScheduled = retryScheduled;
                throw error;
            }
            if (persistentDiagnosticAtStart) {
                delete persistentDiagnosticAtStart.secondary_diagnostic;
            } else if (this.lastDiagnostic?.permanent !== true && this.lastDiagnostic?.code !== "stale_revision") {
                this.lastDiagnostic = null;
            }
            if (remaining.length > 0) {
                this.setStatus("saving");
                if (remaining.some((event) => !this.discardingDocuments.has(event.document_id))) {
                    this.scheduleFlush();
                }
            } else if (persistentDiagnosticAtStart) {
                this.setStatus(persistentDiagnosticAtStart.status);
            } else {
                this.setStatus("saved");
            }
            return synced;
        } catch (cause) {
            const diagnostic = cause.diagnostic || {
                status: "error",
                code: "indexeddb_read_failed",
                event_id: null,
                message: cause.message || "Unable to read annotation drafts queue"
            };
            if (!cause.retryScheduled
                && diagnostic.code !== "indexeddb_read_failed"
                && diagnostic.permanent !== true) {
                this.scheduleFlush();
            }
            this.currentStatus = diagnostic.status;
            this.lastDiagnostic = diagnostic;
            if (cause.name === "SyncStoreError") {
                throw cause;
            }
            const error = createSyncError(diagnostic, cause);
            if (Array.isArray(cause.synced)) error.synced = cause.synced;
            if (Array.isArray(cause.rejected_events)) error.rejected_events = cause.rejected_events;
            if (cause.secondary_diagnostic) error.secondary_diagnostic = cause.secondary_diagnostic;
            throw error;
        } finally {
            this.activeFlushes.delete(activeFlush);
            settleActiveFlush();
        }
    }

    async postEvent(event) {
        if (typeof navigator !== "undefined" && navigator.onLine === false) {
            throw createSyncError({
                status: "offline",
                code: "offline",
                event_id: event.event_id,
                document_id: event.document_id,
                message: "Browser is offline"
            });
        }

        const headers = { "Content-Type": "application/json" };
        const apiKey = readApiKey();
        if (apiKey) {
            headers["X-API-Key"] = apiKey;
        }

        let response;
        try {
            response = await fetch("/annotations/events", {
                method: "POST",
                headers,
                body: JSON.stringify(event)
            });
        } catch (cause) {
            throw createSyncError({
                status: "offline",
                code: "network_error",
                event_id: event.event_id,
                document_id: event.document_id,
                message: "Unable to reach annotation events API"
            }, cause);
        }

        let payload;
        try {
            payload = await readResponsePayload(response);
        } catch (cause) {
            throw createSyncError({
                status: "offline",
                code: "response_read_failed",
                event_id: event.event_id,
                document_id: event.document_id,
                message: "Unable to read annotation events API response"
            }, cause);
        }

        if (payload?.error === "stale_revision") {
            throw createSyncError({
                status: "error",
                code: "stale_revision",
                event_id: event.event_id,
                document_id: event.document_id,
                server_revision: payload.revision ?? null,
                response: payload,
                message: "Annotation event has a stale base revision"
            });
        }
        if (!response.ok) {
            const retryableRejection = isRecoverablePayloadError(payload?.error);
            throw createSyncError({
                status: "error",
                code: retryableRejection ? "event_retryable_rejection" : "http_error",
                event_id: event.event_id,
                document_id: event.document_id,
                aggregate_type: event.aggregate_type,
                aggregate_id: event.aggregate_id,
                ...describeEventFields(event.payload),
                http_status: response.status,
                server_revision: payload?.revision ?? null,
                response: payload,
                permanent: retryableRejection ? false : isPermanentHttpStatus(response.status),
                retryable: retryableRejection,
                message: retryableRejection
                    ? `Annotation event was rejected: ${payload.error}`
                    : `Annotation events API returned HTTP ${response.status}`
            });
        }
        if (payload?.ok !== true) {
            const rejected = payload && typeof payload === "object" && typeof payload.error === "string";
            const retryableRejection = rejected && isRecoverablePayloadError(payload.error);
            throw createSyncError({
                status: "error",
                code: rejected ? (retryableRejection ? "event_retryable_rejection" : "event_rejected") : "invalid_response",
                event_id: event.event_id,
                document_id: event.document_id,
                aggregate_type: event.aggregate_type,
                aggregate_id: event.aggregate_id,
                ...describeEventFields(event.payload),
                server_revision: payload?.revision ?? null,
                response: payload,
                permanent: rejected && !retryableRejection,
                retryable: retryableRejection,
                message: rejected
                    ? `Annotation event was rejected: ${payload.error}`
                    : "Annotation events API returned an invalid response"
            });
        }
        if (!Number.isInteger(payload.revision) || payload.revision < 0) {
            throw createSyncError({
                status: "error",
                code: "invalid_response",
                event_id: event.event_id,
                document_id: event.document_id,
                response: payload,
                message: "Annotation events API returned an invalid revision"
            });
        }
        return payload;
    }
}
