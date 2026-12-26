import { SyncStore } from "./sync-store.js";

const DEFAULT_STORAGE_KEY_PREFIX = "rlpe.annotationState.";
const AGGREGATE_COLLECTIONS = Object.freeze({
    specimen_card: "specimen_cards",
    evidence: "evidence",
    geo_context: "geo_contexts",
    region: "regions",
    text_anchor: "text_anchors"
});
const OPERATIONS = new Set(["create", "update", "delete"]);
const INPUT_DRAFT_DATABASE_NAME = "rlpe-annotation-input-drafts";
const INPUT_DRAFT_DATABASE_VERSION = 1;
const INPUT_DRAFT_STORE_NAME = "drafts";

function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function cloneValue(value) {
    if (value === null || typeof value !== "object") {
        return value;
    }
    if (typeof globalThis.structuredClone === "function") {
        return globalThis.structuredClone(value);
    }
    return JSON.parse(JSON.stringify(value));
}

function assertDocumentId(documentId) {
    if (typeof documentId !== "string" || documentId.trim() === "") {
        throw new TypeError("文档 ID 必须是非空字符串。");
    }
    return documentId;
}

function assertInputDraftString(value, label) {
    if (typeof value !== "string" || value.trim() === "") {
        throw new TypeError(`${label} 必须是非空字符串。`);
    }
    return value;
}

function cloneInputDraftValue(value) {
    if (value === null || typeof value === "string" || typeof value === "boolean") {
        return value;
    }
    if (typeof value === "number" && Number.isFinite(value)) {
        return value;
    }
    if (typeof value !== "object") {
        throw new TypeError("输入草稿 value 必须是字符串、布尔值、null、有限数字或可 structuredClone 的对象。");
    }
    try {
        if (typeof globalThis.structuredClone !== "function") {
            throw new Error("structuredClone API 不可用");
        }
        return globalThis.structuredClone(value);
    } catch (cause) {
        throw new TypeError("输入草稿 value 无法 structuredClone。", { cause });
    }
}

function createInputDraftRecord(input) {
    if (!isRecord(input)) {
        throw new TypeError("输入草稿必须是对象。");
    }
    const documentId = assertDocumentId(input.document_id);
    const aggregateType = assertInputDraftString(input.aggregate_type, "aggregate_type");
    const aggregateId = assertInputDraftString(input.aggregate_id, "aggregate_id");
    const field = assertInputDraftString(input.field, "field");
    if (!Object.hasOwn(input, "value")) {
        throw new TypeError("输入草稿 value 不能省略。");
    }
    const value = cloneInputDraftValue(input.value);
    const updatedAt = input.updated_at === undefined
        ? new Date().toISOString()
        : assertInputDraftString(input.updated_at, "updated_at");
    const record = {
        draft_id: JSON.stringify([documentId, aggregateType, aggregateId, field]),
        document_id: documentId,
        aggregate_type: aggregateType,
        aggregate_id: aggregateId,
        field,
        value,
        updated_at: updatedAt
    };
    if (input.blocked === true) {
        record.blocked = true;
    }
    if (Number.isInteger(input.version) && input.version >= 0) {
        record.version = input.version;
    }
    return record;
}

function compareInputDrafts(left, right) {
    const leftUpdatedAt = String(left.updated_at);
    const rightUpdatedAt = String(right.updated_at);
    if (leftUpdatedAt < rightUpdatedAt) return -1;
    if (leftUpdatedAt > rightUpdatedAt) return 1;
    const leftDraftId = String(left.draft_id);
    const rightDraftId = String(right.draft_id);
    if (leftDraftId < rightDraftId) return -1;
    if (leftDraftId > rightDraftId) return 1;
    return 0;
}

function isValidState(state, documentId) {
    return Boolean(
        isRecord(state)
        && state.document_id === documentId
        && Number.isInteger(state.revision)
        && state.revision >= 0
        && Object.values(AGGREGATE_COLLECTIONS).every((collection) => isRecord(state[collection]))
    );
}

function assertState(state) {
    if (!isRecord(state)) {
        throw new TypeError("标注状态必须是对象。");
    }
    assertDocumentId(state.document_id);
    if (!Number.isInteger(state.revision) || state.revision < 0) {
        throw new TypeError("标注状态 revision 必须是非负整数。");
    }
    for (const collection of Object.values(AGGREGATE_COLLECTIONS)) {
        if (!isRecord(state[collection])) {
            throw new TypeError(`标注状态集合 ${collection} 必须是对象。`);
        }
    }
    return state;
}

function describeEvent(event) {
    if (!isRecord(event)) {
        throw new TypeError("标注事件必须是对象。");
    }
    if (!Object.hasOwn(AGGREGATE_COLLECTIONS, event.aggregate_type)) {
        throw new TypeError(`未知的 aggregate_type：${String(event.aggregate_type)}。`);
    }
    if (!OPERATIONS.has(event.operation)) {
        throw new TypeError(`不支持的标注事件 operation：${String(event.operation)}。`);
    }
    assertDocumentId(event.aggregate_id);
    if (event.operation !== "delete" && !isRecord(event.payload)) {
        throw new TypeError("创建或更新标注事件时 payload 必须是对象。");
    }
    return AGGREGATE_COLLECTIONS[event.aggregate_type];
}

function assertBaseRevision(event) {
    if (!Number.isInteger(event.base_revision) || event.base_revision < 0) {
        throw new TypeError("标注事件 base_revision 必须是非负整数。");
    }
}

function getLocalStorage() {
    try {
        const storage = globalThis.localStorage;
        if (!storage || typeof storage.getItem !== "function" || typeof storage.setItem !== "function") {
            throw new Error("localStorage API 不完整");
        }
        return storage;
    } catch (cause) {
        throw new Error("本地缓存不可用：浏览器禁止访问 localStorage。", { cause });
    }
}

function openInputDraftDatabase(name, version) {
    return new Promise((resolve, reject) => {
        const indexedDb = globalThis.indexedDB;
        if (!indexedDb || typeof indexedDb.open !== "function") {
            reject(new Error("IndexedDB API 不可用"));
            return;
        }
        let request;
        try {
            request = indexedDb.open(name, version);
        } catch (cause) {
            reject(cause);
            return;
        }
        if (!request || typeof request !== "object") {
            reject(new Error("IndexedDB open 返回了无效请求。"));
            return;
        }
        request.onupgradeneeded = () => {
            try {
                const db = request.result;
                if (!db.objectStoreNames.contains(INPUT_DRAFT_STORE_NAME)) {
                    db.createObjectStore(INPUT_DRAFT_STORE_NAME, { keyPath: "draft_id" });
                }
            } catch (cause) {
                reject(cause);
            }
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error || new Error("无法打开输入草稿数据库。"));
        request.onblocked = () => reject(new Error("输入草稿数据库升级被阻塞。"));
    });
}

function runInputDraftTransaction(db, mode, operation) {
    return new Promise((resolve, reject) => {
        let transaction;
        let request;
        let result;
        let settled = false;
        const fail = (cause) => {
            if (settled) return;
            settled = true;
            reject(cause);
        };
        try {
            transaction = db.transaction(INPUT_DRAFT_STORE_NAME, mode);
            request = operation(transaction.objectStore(INPUT_DRAFT_STORE_NAME), { transaction, fail });
            if (request) {
                request.onsuccess = () => {
                    result = request.result;
                };
            }
            transaction.oncomplete = () => {
                if (settled) return;
                settled = true;
                resolve(result);
            };
            transaction.onerror = () => fail(
                transaction.error || request?.error || new Error("输入草稿事务失败。")
            );
            transaction.onabort = () => fail(
                transaction.error || request?.error || new Error("输入草稿事务已中止。")
            );
        } catch (cause) {
            fail(cause);
        }
    });
}

function runInputDraftAtomicTransaction(db, operation) {
    return new Promise((resolve, reject) => {
        let transaction;
        let result;
        let settled = false;
        const fail = (cause) => {
            if (settled) return;
            settled = true;
            reject(cause);
        };
        try {
            transaction = db.transaction(INPUT_DRAFT_STORE_NAME, "readwrite");
            operation(transaction.objectStore(INPUT_DRAFT_STORE_NAME), {
                transaction,
                fail,
                setResult(value) {
                    result = value;
                }
            });
            transaction.oncomplete = () => {
                if (settled) return;
                settled = true;
                resolve(result);
            };
            transaction.onerror = () => fail(
                transaction.error || new Error("输入草稿事务失败。")
            );
            transaction.onabort = () => fail(
                transaction.error || new Error("输入草稿事务已中止。")
            );
        } catch (cause) {
            fail(cause);
        }
    });
}

function createLocalStateError(message, cause, fallbackCode = "sync_store_error") {
    const error = new Error(message, { cause });
    error.name = "LocalAnnotationStoreError";
    error.code = cause?.diagnostic?.code || cause?.code || fallbackCode;
    if (cause?.diagnostic) {
        error.diagnostic = cause.diagnostic;
    }
    return error;
}

export function applyAnnotationEvent(state, event) {
    if (!isRecord(state)) {
        throw new TypeError("标注状态必须是对象。");
    }
    const collectionName = describeEvent(event);
    const collection = state[collectionName];
    if (!isRecord(collection)) {
        throw new TypeError(`标注状态集合 ${collectionName} 必须是对象。`);
    }

    if (event.operation === "delete") {
        delete collection[event.aggregate_id];
        return state;
    }

    let payload;
    try {
        payload = cloneValue(event.payload);
    } catch (cause) {
        throw new TypeError("标注事件 payload 无法深拷贝。", { cause });
    }
    const current = event.operation === "update" && isRecord(collection[event.aggregate_id])
        ? collection[event.aggregate_id]
        : {};
    const aggregate = { ...current, ...payload, id: event.aggregate_id };
    Object.defineProperty(collection, event.aggregate_id, {
        value: aggregate,
        enumerable: true,
        configurable: true,
        writable: true
    });
    return state;
}

export function replayAnnotationEvents(state, events) {
    if (!isRecord(state)) {
        throw new TypeError("标注状态必须是对象。");
    }
    if (!Array.isArray(events)) {
        throw new TypeError("待重放的标注事件必须是数组。");
    }
    if (!Number.isInteger(state.revision) || state.revision < 0) {
        throw new TypeError("标注状态 revision 必须是非负整数。");
    }
    for (const event of events) {
        applyAnnotationEvent(state, event);
        assertBaseRevision(event);
        state.revision = Math.max(state.revision, event.base_revision) + 1;
    }
    return state;
}

export class LocalAnnotationStore {
    constructor(options = {}) {
        if (!isRecord(options)) {
            throw new TypeError("本地标注存储选项必须是对象。");
        }
        const {
            storageKeyPrefix = DEFAULT_STORAGE_KEY_PREFIX,
            onStatus,
            onFlushed,
            onFlushError,
            databaseFactory = openInputDraftDatabase
        } = options;
        if (typeof storageKeyPrefix !== "string") {
            throw new TypeError("storageKeyPrefix 必须是字符串。");
        }
        if (onStatus !== undefined && typeof onStatus !== "function") {
            throw new TypeError("onStatus 必须是函数。");
        }
        if (onFlushed !== undefined && typeof onFlushed !== "function") {
            throw new TypeError("onFlushed 必须是函数。");
        }
        if (onFlushError !== undefined && typeof onFlushError !== "function") {
            throw new TypeError("onFlushError 必须是函数。");
        }
        if (typeof databaseFactory !== "function") {
            throw new TypeError("databaseFactory 必须是函数。");
        }
        this.storageKeyPrefix = storageKeyPrefix;
        this.onStatus = onStatus;
        this.onFlushed = onFlushed;
        this.onFlushError = onFlushError;
        this.inputDraftDatabaseFactory = databaseFactory;
        this.inputDraftDbPromise = null;
        this.syncStore = new SyncStore({ flushCallback: () => this.flush() });
    }

    notifyStatus(diagnostics = this.diagnostics()) {
        if (typeof this.onStatus !== "function") {
            return;
        }
        try {
            this.onStatus({ status: this.status(), diagnostics });
        } catch {
            // 状态回调失败不能阻断标注编辑。
        }
    }

    cacheState(state) {
        try {
            assertState(state);
            const storage = getLocalStorage();
            storage.setItem(this.storageKeyPrefix + state.document_id, JSON.stringify(state));
        } catch {
            this.notifyStatus({
                status: "error",
                code: "local_cache_unavailable",
                message: "本地标注缓存不可用；当前修改仍保留在内存中，请尽快恢复网络同步。"
            });
        }
    }

    readCachedState(documentId) {
        assertDocumentId(documentId);
        let serialized;
        try {
            serialized = getLocalStorage().getItem(this.storageKeyPrefix + documentId);
        } catch {
            return null;
        }
        if (typeof serialized !== "string" || serialized === "") {
            return null;
        }
        try {
            const state = JSON.parse(serialized);
            return isValidState(state, documentId) ? state : null;
        } catch {
            return null;
        }
    }

    getInputDraftDatabase() {
        if (!this.inputDraftDbPromise) {
            this.inputDraftDbPromise = Promise.resolve()
                .then(() => this.inputDraftDatabaseFactory(INPUT_DRAFT_DATABASE_NAME, INPUT_DRAFT_DATABASE_VERSION))
                .then((db) => {
                    if (!db || typeof db.transaction !== "function") {
                        throw new Error("输入草稿数据库 API 不完整。");
                    }
                    if (typeof db.close === "function") {
                        db.onversionchange = () => db.close();
                    }
                    return db;
                })
                .catch((cause) => {
                    this.inputDraftDbPromise = null;
                    throw cause;
                });
        }
        return this.inputDraftDbPromise;
    }

    async saveInputDraft(input) {
        const draft = createInputDraftRecord(input);
        try {
            const db = await this.getInputDraftDatabase();
            await runInputDraftTransaction(db, "readwrite", (store) => store.put(draft));
            return draft;
        } catch (cause) {
            throw createLocalStateError(
                "保存输入草稿失败，当前修改尚未写入本地草稿。",
                cause,
                "input_draft_write_failed"
            );
        }
    }

    async saveInputDraftIfVersion(input, expectedVersion) {
        const draft = createInputDraftRecord(input);
        if (!Number.isInteger(expectedVersion) || expectedVersion < 0) {
            throw new TypeError("输入草稿版本必须是非负整数。");
        }
        try {
            const db = await this.getInputDraftDatabase();
            return await runInputDraftAtomicTransaction(db, (store, { fail, setResult }) => {
                const request = store.get(draft.draft_id);
                request.onerror = () => fail(request.error || new Error("读取输入草稿失败。"));
                request.onsuccess = () => {
                    try {
                        const current = request.result;
                        if (!current) {
                            setResult({ status: "missing" });
                            return;
                        }
                        const currentVersion = Number.isInteger(current.version) ? current.version : 0;
                        if (currentVersion > expectedVersion) {
                            setResult({ status: "stale", version: currentVersion, draft: current });
                            return;
                        }
                        store.put({ ...draft, blocked: true, version: expectedVersion });
                        setResult({ status: "saved", version: expectedVersion });
                    } catch (cause) {
                        fail(cause);
                    }
                };
            });
        } catch (cause) {
            throw createLocalStateError(
                "保存输入草稿阻止状态失败。",
                cause,
                "input_draft_write_failed"
            );
        }
    }

    async upgradeInputDraftIfVersion(input, expectedVersion) {
        const draft = createInputDraftRecord(input);
        if (!Number.isInteger(expectedVersion) || expectedVersion < 0) {
            throw new TypeError("输入草稿版本必须是非负整数。");
        }
        try {
            const db = await this.getInputDraftDatabase();
            return await runInputDraftAtomicTransaction(db, (store, { fail, setResult }) => {
                const request = store.get(draft.draft_id);
                request.onerror = () => fail(request.error || new Error("读取输入草稿失败。"));
                request.onsuccess = () => {
                    try {
                        const current = request.result;
                        if (!current) {
                            setResult({ status: "missing" });
                            return;
                        }
                        const currentVersion = Number.isInteger(current.version) ? current.version : 0;
                        if (currentVersion > expectedVersion) {
                            setResult({ status: "stale", draft: current });
                            return;
                        }
                        store.put(draft);
                        setResult({ status: "saved", draft });
                    } catch (cause) {
                        fail(cause);
                    }
                };
            });
        } catch (cause) {
            throw createLocalStateError(
                "升级输入草稿版本失败。",
                cause,
                "input_draft_write_failed"
            );
        }
    }

    async clearInputDraftIfVersion(draftId, expectedVersion) {
        assertInputDraftString(draftId, "draft_id");
        if (!Number.isInteger(expectedVersion) || expectedVersion < 0) {
            throw new TypeError("输入草稿版本必须是非负整数。");
        }
        try {
            const db = await this.getInputDraftDatabase();
            return await runInputDraftAtomicTransaction(db, (store, { fail, setResult }) => {
                const request = store.get(draftId);
                request.onerror = () => fail(request.error || new Error("读取输入草稿失败。"));
                request.onsuccess = () => {
                    try {
                        const current = request.result;
                        if (!current) {
                            setResult({ status: "missing" });
                            return;
                        }
                        const currentVersion = Number.isInteger(current.version) ? current.version : 0;
                        if (currentVersion > expectedVersion) {
                            setResult({ status: "stale", version: currentVersion, draft: current });
                            return;
                        }
                        if (currentVersion < expectedVersion) {
                            setResult({ status: "older", version: currentVersion, draft: current });
                            return;
                        }
                        store.delete(draftId);
                        setResult({ status: "deleted", version: currentVersion });
                    } catch (cause) {
                        fail(cause);
                    }
                };
            });
        } catch (cause) {
            throw createLocalStateError(
                "删除输入草稿失败。",
                cause,
                "input_draft_write_failed"
            );
        }
    }

    async loadInputDrafts(documentId) {
        assertDocumentId(documentId);
        try {
            const db = await this.getInputDraftDatabase();
            const drafts = await runInputDraftTransaction(db, "readonly", (store) => store.getAll());
            if (!Array.isArray(drafts)) {
                throw new TypeError("输入草稿查询返回了无效列表。");
            }
            return drafts
                .filter((draft) => draft.document_id === documentId)
                .sort(compareInputDrafts);
        } catch (cause) {
            throw createLocalStateError(
                "读取输入草稿失败，无法恢复未同步的输入。",
                cause,
                "input_draft_read_failed"
            );
        }
    }

    async clearInputDrafts(documentId, options = {}) {
        assertDocumentId(documentId);
        if (!isRecord(options)) {
            throw new TypeError("输入草稿清理选项必须是对象。");
        }
        const hasAggregateType = Object.hasOwn(options, "aggregate_type");
        const hasAggregateId = Object.hasOwn(options, "aggregate_id");
        const hasField = Object.hasOwn(options, "field");
        if (hasAggregateType !== hasAggregateId) {
            throw new TypeError("aggregate_type 与 aggregate_id 必须同时提供。");
        }
        if (hasField && (!hasAggregateType || !hasAggregateId)) {
            throw new TypeError("提供 field 时必须同时提供 aggregate_type 与 aggregate_id。");
        }
        const aggregateType = hasAggregateType
            ? assertInputDraftString(options.aggregate_type, "aggregate_type")
            : null;
        const aggregateId = hasAggregateId
            ? assertInputDraftString(options.aggregate_id, "aggregate_id")
            : null;
        const field = hasField ? assertInputDraftString(options.field, "field") : null;
        try {
            const db = await this.getInputDraftDatabase();
            await runInputDraftTransaction(db, "readwrite", (store, { transaction, fail }) => {
                const request = store.getAll();
                request.onsuccess = () => {
                    try {
                        if (!Array.isArray(request.result)) {
                            throw new TypeError("输入草稿查询返回了无效列表。");
                        }
                        for (const draft of request.result) {
                            if (draft.document_id !== documentId) {
                                continue;
                            }
                            if (aggregateType !== null
                                && (draft.aggregate_type !== aggregateType || draft.aggregate_id !== aggregateId)) {
                                continue;
                            }
                            if (field !== null && draft.field !== field) {
                                continue;
                            }
                            store.delete(draft.draft_id);
                        }
                    } catch (cause) {
                        fail(cause);
                        try {
                            transaction.abort();
                        } catch {
                            // 事务可能已经结束；原始错误已通过 fail 保留。
                        }
                    }
                };
                return null;
            });
        } catch (cause) {
            throw createLocalStateError(
                "清理输入草稿失败，本地草稿可能未完全删除。",
                cause,
                "input_draft_delete_failed"
            );
        }
    }

    async load(documentId) {
        assertDocumentId(documentId);
        const state = this.readCachedState(documentId);
        let pendingEvents;
        try {
            pendingEvents = await this.syncStore.restore(documentId);
        } catch (cause) {
            throw createLocalStateError("读取本地标注队列失败，无法恢复离线事件。", cause);
        }
        if (!Array.isArray(pendingEvents)) {
            throw new TypeError("本地标注队列返回了无效的事件列表。");
        }
        if (state) {
            replayAnnotationEvents(state, pendingEvents);
        }
        return {
            state,
            pendingEvents,
            source: state ? "cache" : "empty"
        };
    }

    async enqueue(event, state) {
        assertState(state);
        describeEvent(event);
        assertDocumentId(event.event_id);
        assertDocumentId(event.document_id);
        assertBaseRevision(event);
        if (event.document_id !== state.document_id) {
            throw new TypeError("标注事件 document_id 与当前状态不一致。");
        }
        if (event.operation !== "delete") {
            try {
                cloneValue(event.payload);
            } catch (cause) {
                throw new TypeError("标注事件 payload 无法深拷贝。", { cause });
            }
        }

        try {
            await this.syncStore.enqueue(event);
        } catch (cause) {
            throw createLocalStateError("标注事件写入本地队列失败，当前状态未修改。", cause);
        }
        replayAnnotationEvents(state, [event]);
        return { state, queued: true };
    }

    async confirmCachedState(state) {
        this.cacheState(state);
        return state;
    }

    async flush() {
        try {
            const synced = await this.syncStore.flush();
            if (typeof this.onFlushed === "function") {
                try {
                    const callbackResult = this.onFlushed(synced);
                    if (callbackResult && typeof callbackResult.catch === "function") {
                        void callbackResult.catch((callbackError) => {
                            console.error("Annotation flush confirmation callback failed", callbackError);
                        });
                    }
                } catch (callbackError) {
                    console.error("Annotation flush confirmation callback failed", callbackError);
                }
            }
            return synced;
        } catch (error) {
            if (typeof this.onFlushError === "function") {
                try {
                    const callbackResult = this.onFlushError(error, Array.isArray(error?.synced) ? error.synced : []);
                    if (callbackResult && typeof callbackResult.catch === "function") {
                        void callbackResult.catch((callbackError) => {
                            console.error("Annotation flush error callback failed", callbackError);
                        });
                    }
                } catch (callbackError) {
                    console.error("Annotation flush error callback failed", callbackError);
                }
            }
            throw error;
        } finally {
            this.notifyStatus();
        }
    }

    async discardPendingDocumentEvents(documentId) {
        assertDocumentId(documentId);
        return this.syncStore.discardDocument(documentId);
    }

    async pending(documentId) {
        assertDocumentId(documentId);
        try {
            const events = await this.syncStore.restore(documentId);
            if (!Array.isArray(events)) {
                throw new TypeError("本地标注队列返回了无效的事件列表。");
            }
            return events;
        } catch (cause) {
            if (cause instanceof TypeError) {
                throw cause;
            }
            throw createLocalStateError("读取本地标注队列失败。", cause);
        }
    }

    status() {
        return this.syncStore.status();
    }

    diagnostics() {
        return this.syncStore.diagnostics();
    }

    acknowledgeDiagnostics(documentId) {
        this.syncStore.acknowledgeDiagnostics(documentId);
    }
}
