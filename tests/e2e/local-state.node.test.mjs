import test from "node:test";
import assert from "node:assert/strict";
import {
    applyAnnotationEvent,
    replayAnnotationEvents,
    LocalAnnotationStore
} from "../../web/js/annotation/local-state.js";

const AGGREGATES = [
    ["specimen_card", "specimen_cards"],
    ["evidence", "evidence"],
    ["geo_context", "geo_contexts"],
    ["region", "regions"],
    ["text_anchor", "text_anchors"]
];

function emptyState(documentId = "doc-1", revision = 0) {
    return {
        document_id: documentId,
        revision,
        specimen_cards: {},
        evidence: {},
        geo_contexts: {},
        regions: {},
        text_anchors: {}
    };
}

function event(aggregateType, aggregateId, operation, payload = {}, baseRevision = 0) {
    return {
        event_id: `event-${aggregateId}-${operation}`,
        document_id: "doc-1",
        aggregate_type: aggregateType,
        aggregate_id: aggregateId,
        operation,
        payload,
        base_revision: baseRevision,
        timestamp: "2026-12-24T10:00:00.000Z"
    };
}

function installLocalStorage(t, initialValues = {}) {
    const values = new Map(Object.entries(initialValues));
    const storage = {
        getItem(key) {
            return values.has(String(key)) ? values.get(String(key)) : null;
        },
        setItem(key, value) {
            values.set(String(key), String(value));
        },
        removeItem(key) {
            values.delete(String(key));
        }
    };
    const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {
        configurable: true,
        value: storage
    });
    t.after(() => {
        if (previous) {
            Object.defineProperty(globalThis, "localStorage", previous);
        } else {
            delete globalThis.localStorage;
        }
    });
    return storage;
}

function createStore(t, options = {}) {
    installLocalStorage(t);
    return new LocalAnnotationStore(options);
}

function createInputDraftDatabaseFactory() {
    const records = new Map();
    const calls = [];
    const failures = [];

    function databaseFactory(name, version) {
        calls.push({ type: "open", name, version });
        return Promise.resolve({
            close() {},
            transaction(storeName, mode) {
                calls.push({ type: "transaction", storeName, mode });
                const transaction = {
                    error: null,
                    objectStore(requestedName) {
                        assert.equal(requestedName, "drafts");
                        return {
                            put(value) {
                                return enqueue("put", () => {
                                    const record = structuredClone(value);
                                    records.set(record.draft_id, record);
                                    return record.draft_id;
                                });
                            },
                            get(key) {
                                return enqueue("get", () => structuredClone(records.get(String(key))));
                            },
                            getAll() {
                                return enqueue("getAll", () => structuredClone([...records.values()]));
                            },
                            delete(key) {
                                return enqueue("delete", () => {
                                    records.delete(String(key));
                                });
                            }
                        };
                    },
                    abort() {
                        queueMicrotask(() => transaction.onabort?.());
                    }
                };
                let pending = 0;
                let completionScheduled = false;

                function enqueue(method, operation) {
                    const request = { result: undefined, error: null };
                    pending += 1;
                    queueMicrotask(() => {
                        const failureIndex = failures.findIndex((failure) => failure.method === method);
                        if (failureIndex >= 0) {
                            const [failure] = failures.splice(failureIndex, 1);
                            request.error = failure.cause;
                            transaction.error = failure.cause;
                            request.onerror?.();
                            transaction.onerror?.();
                            transaction.onabort?.();
                            return;
                        }
                        try {
                            request.result = operation();
                            request.onsuccess?.();
                        } catch (cause) {
                            request.error = cause;
                            transaction.error = cause;
                            request.onerror?.();
                            transaction.onerror?.();
                            transaction.onabort?.();
                            return;
                        }
                        pending -= 1;
                        if (pending === 0 && !completionScheduled) {
                            completionScheduled = true;
                            queueMicrotask(() => transaction.oncomplete?.());
                        }
                    });
                    return request;
                }

                return transaction;
            }
        });
    }

    return {
        records,
        calls,
        databaseFactory,
        failNext(method, cause) {
            failures.push({ method, cause });
        }
    };
}

test("applyAnnotationEvent 支持五类聚合的 create/update/delete，并确保 id 与深拷贝", (t) => {
    for (const [aggregateType, collection] of AGGREGATES) {
        t.test(aggregateType, () => {
            const state = emptyState();
            const createPayload = { id: "wrong-id", nested: { value: 1 }, label: aggregateType };
            const createEvent = event(aggregateType, "item-1", "create", createPayload);
            const createSnapshot = structuredClone(createEvent);

            assert.equal(applyAnnotationEvent(state, createEvent), state);
            assert.deepEqual(state[collection]["item-1"], {
                id: "item-1",
                nested: { value: 1 },
                label: aggregateType
            });
            assert.notEqual(state[collection]["item-1"].nested, createPayload.nested);
            assert.deepEqual(createEvent, createSnapshot);

            const updatePayload = { nested: { value: 2 }, extra: true };
            const updateEvent = event(aggregateType, "item-1", "update", updatePayload);
            const updateSnapshot = structuredClone(updateEvent);
            applyAnnotationEvent(state, updateEvent);
            assert.deepEqual(state[collection]["item-1"], {
                id: "item-1",
                nested: { value: 2 },
                label: aggregateType,
                extra: true
            });
            assert.notEqual(state[collection]["item-1"].nested, updatePayload.nested);
            assert.deepEqual(updateEvent, updateSnapshot);

            applyAnnotationEvent(state, event(aggregateType, "item-1", "delete"));
            assert.equal(Object.hasOwn(state[collection], "item-1"), false);
        });
    }
});

test("delete 不存在的键是幂等的，未知 aggregate_type 抛出中文错误", () => {
    const state = emptyState("doc-1", 3);
    assert.equal(applyAnnotationEvent(state, event("region", "missing", "delete")), state);
    assert.equal(state.revision, 3);
    assert.throws(
        () => applyAnnotationEvent(state, event("unknown", "item-1", "create")),
        /未知.*aggregate_type|不支持的.*aggregate_type/
    );
});

test("replayAnnotationEvents 保持顺序并按 base_revision 逐次推进 revision", () => {
    const state = emptyState("doc-1", 5);
    const events = [
        event("specimen_card", "card-1", "create", { label: "first" }, 5),
        event("specimen_card", "card-1", "update", { label: "second" }, 6),
        event("evidence", "evidence-1", "create", { value: 1 }, 7)
    ];
    const snapshots = structuredClone(events);

    assert.equal(replayAnnotationEvents(state, events), state);
    assert.equal(state.revision, 8);
    assert.equal(state.specimen_cards["card-1"].label, "second");
    assert.equal(state.evidence["evidence-1"].value, 1);
    assert.deepEqual(events, snapshots);
});

test("enqueue 立即应用事件并推进 revision，但不缓存乐观状态", async (t) => {
    const storage = installLocalStorage(t);
    const store = new LocalAnnotationStore();
    const state = emptyState("doc-1", 5);
    const queued = [];
    store.syncStore.enqueue = async (queuedEvent) => {
        assert.equal(state.revision, 5);
        assert.equal(Object.hasOwn(state.specimen_cards, "card-1"), false);
        queued.push(queuedEvent);
    };
    const nextEvent = event("specimen_card", "card-1", "update", { label: "offline" }, 5);

    const result = await store.enqueue(nextEvent, state);

    assert.equal(result.state, state);
    assert.equal(result.queued, true);
    assert.equal(state.revision, 6);
    assert.equal(state.specimen_cards["card-1"].label, "offline");
    assert.deepEqual(queued, [nextEvent]);
    assert.equal(storage.getItem("rlpe.annotationState.doc-1"), null);
});

test("enqueue 失败时不得修改 state，也不得写缓存", async (t) => {
    const storage = installLocalStorage(t);
    const store = new LocalAnnotationStore();
    const state = emptyState("doc-1", 5);
    const failure = new Error("fake indexeddb failure");
    store.syncStore.enqueue = async () => {
        throw failure;
    };

    await assert.rejects(
        store.enqueue(event("region", "region-1", "create", { page_id: "p1" }, 5), state),
        (error) => error === failure || /索引|队列|IndexedDB/.test(error.message)
    );
    assert.equal(state.revision, 5);
    assert.deepEqual(state.regions, {});
    assert.equal(storage.getItem("rlpe.annotationState.doc-1"), null);
});

test("load 从已确认缓存重放 pending 一次：revision 5 + base_revision 5 => 6", async (t) => {
    const storage = installLocalStorage(t);
    const store = new LocalAnnotationStore();
    const confirmed = emptyState("doc-1", 5);
    confirmed.specimen_cards["card-1"] = { id: "card-1", label: "confirmed" };
    storage.setItem("rlpe.annotationState.doc-1", JSON.stringify(confirmed));
    const pendingEvent = event("specimen_card", "card-1", "update", { label: "offline" }, 5);
    let restoreCalls = 0;
    store.syncStore.restore = async (documentId) => {
        restoreCalls += 1;
        assert.equal(documentId, "doc-1");
        return [pendingEvent];
    };

    const result = await store.load("doc-1");

    assert.equal(result.source, "cache");
    assert.equal(result.state.revision, 6);
    assert.equal(result.state.specimen_cards["card-1"].label, "offline");
    assert.deepEqual(result.pendingEvents, [pendingEvent]);
    assert.equal(restoreCalls, 1);
    assert.deepEqual(JSON.parse(storage.getItem("rlpe.annotationState.doc-1")), confirmed);
});

test("load 无缓存时返回 null state，且不会清空 pending 队列", async (t) => {
    const store = createStore(t);
    const pendingEvent = event("evidence", "evidence-1", "create", { value: 1 }, 0);
    store.syncStore.restore = async () => [pendingEvent];

    const result = await store.load("doc-1");

    assert.deepEqual(result, {
        state: null,
        pendingEvents: [pendingEvent],
        source: "empty"
    });
});

test("readCachedState 校验 document_id、revision 和五类集合", (t) => {
    const storage = installLocalStorage(t);
    const store = new LocalAnnotationStore();
    const valid = emptyState("doc-1", 2);
    storage.setItem("rlpe.annotationState.doc-1", JSON.stringify(valid));
    assert.deepEqual(store.readCachedState("doc-1"), valid);

    const invalidStates = [
        { ...valid, document_id: "other" },
        { ...valid, revision: -1 },
        { ...valid, revision: 1.5 },
        { ...valid, specimen_cards: [] },
        { ...valid, evidence: null },
        { ...valid, geo_contexts: "bad" },
        { ...valid, regions: undefined },
        { ...valid, text_anchors: [] }
    ];
    for (const invalid of invalidStates) {
        storage.setItem("rlpe.annotationState.doc-1", JSON.stringify(invalid));
        assert.equal(store.readCachedState("doc-1"), null);
    }
});

test("localStorage JSON 损坏或不可用时安全降级", (t) => {
    const storage = installLocalStorage(t, { "rlpe.annotationState.doc-1": "{not-json" });
    const store = new LocalAnnotationStore();
    assert.equal(store.readCachedState("doc-1"), null);

    Object.defineProperty(globalThis, "localStorage", {
        configurable: true,
        get() {
            throw new Error("storage denied");
        }
    });
    assert.equal(store.readCachedState("doc-1"), null);
    assert.doesNotThrow(() => store.cacheState(emptyState("doc-1", 1)));
    assert.equal(storage.getItem("rlpe.annotationState.doc-1"), "{not-json");
});

test("cacheState 失败只发出一次本地缓存不可用诊断", (t) => {
    installLocalStorage(t);
    Object.defineProperty(globalThis, "localStorage", {
        configurable: true,
        value: {
            getItem() {
                return null;
            },
            setItem() {
                throw new Error("quota exceeded");
            }
        }
    });
    const notifications = [];
    const store = new LocalAnnotationStore({ onStatus: (status) => notifications.push(status) });

    assert.doesNotThrow(() => store.cacheState(emptyState("doc-1", 1)));
    assert.equal(notifications.length, 1);
    assert.equal(notifications[0].diagnostics.code, "local_cache_unavailable");
    assert.match(notifications[0].diagnostics.message, /缓存/);
});

test("confirmCachedState 保存调用方已校准的确认快照", async (t) => {
    const storage = installLocalStorage(t);
    const store = new LocalAnnotationStore();
    const state = emptyState("doc-1", 6);
    state.specimen_cards["card-1"] = { id: "card-1", label: "confirmed" };

    assert.equal(await store.confirmCachedState(state), state);
    assert.deepEqual(store.readCachedState("doc-1"), state);
    assert.equal(JSON.parse(storage.getItem("rlpe.annotationState.doc-1")).revision, 6);
});

test("flush 成功和失败都通知当前 status/diagnostics，并保持原返回值或错误", async (t) => {
    const notifications = [];
    const store = new LocalAnnotationStore({ onStatus: (status) => notifications.push(status) });
    const successValue = { ok: true };
    store.syncStore.currentStatus = "saved";
    store.syncStore.lastDiagnostic = null;
    store.syncStore.flush = async () => successValue;

    assert.equal(await store.flush(), successValue);
    assert.deepEqual(notifications.at(-1), { status: "saved", diagnostics: null });

    const failure = new Error("flush failed");
    const diagnostic = { status: "error", code: "network_error", message: "network failed" };
    store.syncStore.currentStatus = diagnostic.status;
    store.syncStore.lastDiagnostic = diagnostic;
    store.syncStore.flush = async () => {
        throw failure;
    };

    await assert.rejects(store.flush(), (error) => error === failure);
    assert.deepEqual(notifications.at(-1), { status: "error", diagnostics: diagnostic });
});

test("pending/status/diagnostics 委托 SyncStore，document_id 错误使用中文提示", async (t) => {
    const store = createStore(t);
    const pendingEvent = event("region", "region-1", "create", { page_id: "p1" }, 0);
    store.syncStore.restore = async (documentId) => {
        assert.equal(documentId, "doc-1");
        return [pendingEvent];
    };
    store.syncStore.currentStatus = "saving";
    store.syncStore.lastDiagnostic = { status: "offline", code: "offline", message: "offline" };

    assert.deepEqual(await store.pending("doc-1"), [pendingEvent]);
    assert.equal(store.status(), "saving");
    assert.equal(store.diagnostics(), store.syncStore.lastDiagnostic);
    await assert.rejects(store.pending(""), /文档 ID/);
    assert.throws(() => store.readCachedState(""), /文档 ID/);
});

test("discardPendingDocumentEvents 委托 SyncStore 且不触碰输入草稿数据库", async (t) => {
    let databaseCalls = 0;
    const store = new LocalAnnotationStore({
        databaseFactory: async () => {
            databaseCalls += 1;
            throw new Error("discard must not open the input draft database");
        }
    });
    const discarded = [];
    store.syncStore.discardDocument = async (documentId) => {
        discarded.push(documentId);
    };

    await store.discardPendingDocumentEvents("doc-1");

    assert.deepEqual(discarded, ["doc-1"]);
    assert.equal(databaseCalls, 0);
    await assert.rejects(store.discardPendingDocumentEvents(""), /文档 ID/);
    assert.deepEqual(discarded, ["doc-1"]);
});

test("saveInputDraft 使用独立 IndexedDB，按 draft_id 覆盖且不写 localStorage/事件队列", async (t) => {
    const storage = installLocalStorage(t);
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    let enqueueCalls = 0;
    let restoreCalls = 0;
    store.syncStore.enqueue = async () => {
        enqueueCalls += 1;
        throw new Error("input drafts must not enter the event queue");
    };
    store.syncStore.restore = async () => {
        restoreCalls += 1;
        return [];
    };
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: { text: "first" },
        updated_at: "2026-12-24T10:00:00.000Z"
    };

    await store.saveInputDraft(draft);
    draft.value.text = "mutated-by-caller";
    await store.saveInputDraft({
        ...draft,
        value: { text: "second" },
        updated_at: "2026-12-24T10:00:01.000Z"
    });

    const drafts = await store.loadInputDrafts("doc-1");
    assert.equal(drafts.length, 1);
    assert.deepEqual(drafts[0], {
        draft_id: '["doc-1","specimen_card","card-1","label"]',
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: { text: "second" },
        updated_at: "2026-12-24T10:00:01.000Z"
    });
    assert.equal(Object.hasOwn(drafts[0], "blocked"), false);
    assert.equal(fake.records.size, 1);
    assert.deepEqual(fake.calls[0], {
        type: "open",
        name: "rlpe-annotation-input-drafts",
        version: 1
    });
    assert.ok(fake.calls.some((call) => call.type === "transaction" && call.storeName === "drafts"));
    assert.equal(storage.getItem("rlpe.annotationState.doc-1"), null);
    assert.equal(enqueueCalls, 0);
    assert.equal(restoreCalls, 0);
});

test("saveInputDraft 持久化 blocked 草稿并保留 updated_at", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "rejected input",
        updated_at: "2026-12-24T10:00:00.000Z",
        blocked: true
    };

    const saved = await store.saveInputDraft(draft);
    assert.equal(saved.blocked, true);
    assert.equal(saved.updated_at, draft.updated_at);

    const reloadedStore = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const drafts = await reloadedStore.loadInputDrafts("doc-1");
    assert.deepEqual(drafts, [saved]);
    assert.equal(drafts[0].blocked, true);
    assert.equal(drafts[0].updated_at, draft.updated_at);
    assert.equal(fake.records.get(saved.draft_id).blocked, true);
});

test("saveInputDraft 持久化单调 version 以避免同毫秒误判", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "same value",
        updated_at: "2026-12-24T10:00:00.000Z",
        version: 7
    };

    const saved = await store.saveInputDraft(draft);
    assert.equal(saved.version, 7);
    const reloadedStore = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const drafts = await reloadedStore.loadInputDrafts("doc-1");
    assert.equal(drafts[0].version, 7);
});


test("saveInputDraftIfVersion 只阻断匹配版本且不覆盖新版本", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "old",
        updated_at: "2026-12-24T10:00:00.000Z",
        version: 1
    };
    await store.saveInputDraft(draft);
    const stale = await store.saveInputDraftIfVersion({ ...draft, value: "stale" }, 0);
    assert.equal(stale.status, "stale");
    assert.equal((await store.loadInputDrafts("doc-1"))[0].value, "old");
    const saved = await store.saveInputDraftIfVersion(draft, 1);
    assert.equal(saved.status, "saved");
    assert.equal((await store.loadInputDrafts("doc-1"))[0].blocked, true);
});


test("saveInputDraftIfVersion 可将较旧数据库版本升级为当前 blocked 版本", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "old",
        updated_at: "2026-12-24T10:00:00.000Z",
        version: 1
    };
    await store.saveInputDraft(draft);
    const upgraded = await store.saveInputDraftIfVersion({ ...draft, value: "new", version: 2 }, 2);
    assert.equal(upgraded.status, "saved");
    const stored = (await store.loadInputDrafts("doc-1"))[0];
    assert.equal(stored.value, "new");
    assert.equal(stored.version, 2);
    assert.equal(stored.blocked, true);
});


test("upgradeInputDraftIfVersion 原子升级且不覆盖并发更高版本", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "v1",
        updated_at: "2026-12-24T10:00:00.000Z",
        version: 1
    };
    await store.saveInputDraft(draft);
    const upgraded = await store.upgradeInputDraftIfVersion({ ...draft, value: "v2", version: 2 }, 2);
    assert.equal(upgraded.status, "saved");
    assert.equal((await store.loadInputDrafts("doc-1"))[0].value, "v2");
    await store.saveInputDraft({ ...draft, value: "v3", version: 3 });
    const stale = await store.upgradeInputDraftIfVersion({ ...draft, value: "v2", version: 2 }, 2);
    assert.equal(stale.status, "stale");
    assert.equal(stale.draft.value, "v3");
    assert.equal((await store.loadInputDrafts("doc-1"))[0].value, "v3");
});


test("clearInputDraftIfVersion 只删除匹配版本", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "old",
        updated_at: "2026-12-24T10:00:00.000Z",
        version: 1
    };
    const saved = await store.saveInputDraft(draft);
    const stale = await store.clearInputDraftIfVersion(saved.draft_id, 0);
    assert.equal(stale.status, "stale");
    assert.equal((await store.loadInputDrafts("doc-1")).length, 1);
    const older = await store.clearInputDraftIfVersion(saved.draft_id, 2);
    assert.equal(older.status, "older");
    assert.equal((await store.loadInputDrafts("doc-1")).length, 1);
    const deleted = await store.clearInputDraftIfVersion(saved.draft_id, 1);
    assert.equal(deleted.status, "deleted");
    assert.equal((await store.loadInputDrafts("doc-1")).length, 0);
});


test("loadInputDrafts 按文档过滤，并按 updated_at、draft_id 稳定排序", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const base = {
        document_id: "doc-1",
        aggregate_type: "region",
        aggregate_id: "r1",
        field: "name",
        value: "region"
    };

    await store.saveInputDraft({
        ...base,
        document_id: "doc-2",
        updated_at: "2026-12-24T09:00:00.000Z"
    });
    await store.saveInputDraft({ ...base, updated_at: "2026-12-24T10:00:00.000Z" });
    await store.saveInputDraft({
        ...base,
        aggregate_type: "geo_context",
        aggregate_id: "g1",
        field: "note",
        value: "geo",
        updated_at: "2026-12-24T10:00:00.000Z"
    });
    await store.saveInputDraft({
        ...base,
        aggregate_type: "evidence",
        aggregate_id: "e1",
        field: "value",
        value: "evidence",
        updated_at: "2026-12-24T10:00:00.000Z"
    });

    const drafts = await store.loadInputDrafts("doc-1");
    assert.deepEqual(drafts.map((draft) => draft.draft_id), [
        '["doc-1","evidence","e1","value"]',
        '["doc-1","geo_context","g1","note"]',
        '["doc-1","region","r1","name"]'
    ]);
    assert.ok(drafts.every((draft) => draft.document_id === "doc-1"));
    assert.deepEqual(await store.loadInputDrafts("missing"), []);
});

test("saveInputDraft 缺省生成 ISO 时间，并保留可 structuredClone 的值", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const values = ["text", true, null, 12.5, { nested: { label: "object" } }, [1, { ok: true }]];
    const originalObject = values[4];

    for (const [index, value] of values.entries()) {
        await store.saveInputDraft({
            document_id: "doc-1",
            aggregate_type: "specimen_card",
            aggregate_id: "card-1",
            field: `field-${index}`,
            value
        });
    }
    originalObject.nested.label = "mutated";

    const drafts = await store.loadInputDrafts("doc-1");
    assert.equal(drafts.length, values.length);
    for (const draft of drafts) {
        assert.match(draft.updated_at, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/);
        assert.ok(Number.isFinite(Date.parse(draft.updated_at)));
    }
    assert.deepEqual(drafts.find((draft) => draft.field === "field-4").value, {
        nested: { label: "object" }
    });
    assert.deepEqual(drafts.find((draft) => draft.field === "field-5").value, [1, { ok: true }]);
});

test("saveInputDraft 拒绝非法标识、updated_at 和不可 structuredClone 的值", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const valid = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "label",
        value: "ok",
        updated_at: "2026-12-24T10:00:00.000Z"
    };
    const cases = [
        [null, /对象/],
        [{ ...valid, document_id: "" }, /文档 ID/],
        [{ ...valid, document_id: "   " }, /文档 ID/],
        [{ ...valid, aggregate_type: 1 }, /aggregate_type/],
        [{ ...valid, aggregate_id: "" }, /aggregate_id/],
        [{ ...valid, field: null }, /field/],
        [{ ...valid, updated_at: "" }, /updated_at/],
        [{ ...valid, updated_at: null }, /updated_at/],
        [{ ...valid, value: undefined }, /value/],
        [{ ...valid, value: Number.NaN }, /value/],
        [{ ...valid, value: Number.POSITIVE_INFINITY }, /value/],
        [{ ...valid, value: 1n }, /value/],
        [{ ...valid, value: Symbol("bad") }, /value/],
        [{ ...valid, value: () => "bad" }, /value/],
        [{ ...valid, value: { nested: () => "bad" } }, /value/]
    ];

    for (const [input, pattern] of cases) {
        await assert.rejects(store.saveInputDraft(input), (error) => {
            assert.ok(error instanceof TypeError);
            assert.match(error.message, pattern);
            return true;
        });
    }
    assert.equal(fake.calls.length, 0);
    await assert.rejects(store.loadInputDrafts(""), /文档 ID/);
});

test("clearInputDrafts 支持全部、按聚合删除并保持幂等", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const base = {
        document_id: "doc-1",
        aggregate_type: "region",
        aggregate_id: "r1",
        field: "name",
        value: "region"
    };

    await store.saveInputDraft(base);
    await store.saveInputDraft({ ...base, field: "code", value: "R1" });
    await store.saveInputDraft({
        ...base,
        aggregate_type: "evidence",
        aggregate_id: "e1",
        field: "value",
        value: "evidence"
    });
    await store.saveInputDraft({ ...base, document_id: "doc-2" });

    await store.clearInputDrafts("doc-1", { aggregate_type: "region", aggregate_id: "r1" });
    assert.deepEqual((await store.loadInputDrafts("doc-1")).map((draft) => draft.field), ["value"]);
    assert.equal((await store.loadInputDrafts("doc-2")).length, 1);

    await store.clearInputDrafts("doc-1", { aggregate_type: "region", aggregate_id: "r1" });
    await store.clearInputDrafts("doc-1");
    assert.deepEqual(await store.loadInputDrafts("doc-1"), []);
    assert.equal((await store.loadInputDrafts("doc-2")).length, 1);

    await store.clearInputDrafts("doc-1");
    await store.clearInputDrafts("missing");
    await assert.rejects(
        store.clearInputDrafts("doc-1", { aggregate_type: "region" }),
        /aggregate_type.*aggregate_id|同时/
    );
    await assert.rejects(
        store.clearInputDrafts("doc-1", { aggregate_type: "region", aggregate_id: "" }),
        /aggregate_id/
    );
    await assert.rejects(store.clearInputDrafts("doc-1", null), /选项|对象/);
    await assert.rejects(store.clearInputDrafts(""), /文档 ID/);
});

test("输入草稿存储失败抛出中文诊断错误并保留 cause", async () => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const draft = {
        document_id: "doc-1",
        aggregate_type: "region",
        aggregate_id: "r1",
        field: "name",
        value: "region",
        updated_at: "2026-12-24T10:00:00.000Z"
    };
    const writeCause = new Error("write failed");
    fake.failNext("put", writeCause);

    await assert.rejects(store.saveInputDraft(draft), (error) => {
        assert.equal(error.name, "LocalAnnotationStoreError");
        assert.match(error.message, /输入草稿/);
        assert.equal(error.code, "input_draft_write_failed");
        assert.equal(error.cause, writeCause);
        return true;
    });
    assert.deepEqual(await store.loadInputDrafts("doc-1"), []);

    await store.saveInputDraft(draft);
    const readCause = new Error("read failed");
    fake.failNext("getAll", readCause);
    await assert.rejects(store.loadInputDrafts("doc-1"), (error) => {
        assert.equal(error.code, "input_draft_read_failed");
        assert.equal(error.cause, readCause);
        return true;
    });

    const deleteCause = new Error("delete failed");
    fake.failNext("delete", deleteCause);
    await assert.rejects(store.clearInputDrafts("doc-1"), (error) => {
        assert.equal(error.code, "input_draft_delete_failed");
        assert.equal(error.cause, deleteCause);
        return true;
    });

    const openCause = new Error("open failed");
    const unavailableStore = new LocalAnnotationStore({
        databaseFactory: async () => {
            throw openCause;
        }
    });
    await assert.rejects(unavailableStore.saveInputDraft(draft), (error) => {
        assert.match(error.message, /输入草稿/);
        assert.equal(error.cause, openCause);
        return true;
    });
});

test("clearInputDrafts 可按 field 只删除对应输入草稿", async (t) => {
    const fake = createInputDraftDatabaseFactory();
    const store = new LocalAnnotationStore({ databaseFactory: fake.databaseFactory });
    const base = {
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        updated_at: "2026-12-24T10:00:00.000Z"
    };
    await store.saveInputDraft({ ...base, field: "taxon_normalized", value: "Species one" });
    await store.saveInputDraft({ ...base, field: "notes", value: "keep me" });

    await store.clearInputDrafts("doc-1", {
        aggregate_type: "specimen_card",
        aggregate_id: "card-1",
        field: "taxon_normalized"
    });

    const remaining = await store.loadInputDrafts("doc-1");
    assert.equal(remaining.length, 1);
    assert.equal(remaining[0].field, "notes");

    await store.clearInputDrafts("doc-1", {
        aggregate_type: "specimen_card",
        aggregate_id: "card-1"
    });
    assert.deepEqual(await store.loadInputDrafts("doc-1"), []);

    await assert.rejects(
        store.clearInputDrafts("doc-1", { field: "notes" }),
        /提供 field.*aggregate_type.*aggregate_id/
    );
    await assert.rejects(
        store.clearInputDrafts("doc-1", {
            aggregate_type: "specimen_card",
            aggregate_id: "card-1",
            field: ""
        }),
        /field/
    );
});

test("LocalAnnotationStore.flush 把 synced 结果交给 onFlushed", async (t) => {
    const notifications = [];
    const store = new LocalAnnotationStore({ onFlushed: (synced) => notifications.push(synced) });
    const synced = [{ event_id: "event-1", document_id: "doc-1", revision: 4 }];
    store.syncStore.flush = async () => synced;

    assert.equal(await store.flush(), synced);
    assert.deepEqual(notifications, [synced]);
});

test("SyncStore 定时重试经过 LocalAnnotationStore.flush 并触发 onFlushed", async (t) => {
    const notifications = [];
    const store = new LocalAnnotationStore({ onFlushed: (synced) => notifications.push(synced) });
    const synced = [{ event_id: "event-1", document_id: "doc-1", revision: 5 }];
    let flushCalls = 0;
    store.syncStore.flush = async () => {
        flushCalls += 1;
        return synced;
    };
    t.after(() => {
        if (store.syncStore.timer !== null) clearTimeout(store.syncStore.timer);
    });

    store.syncStore.scheduleFlush();
    await new Promise((resolve) => setTimeout(resolve, 850));

    assert.equal(flushCalls, 1);
    assert.deepEqual(notifications, [synced]);
});
