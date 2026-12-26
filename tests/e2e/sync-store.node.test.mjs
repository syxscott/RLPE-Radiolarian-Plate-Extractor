import test from "node:test";
import assert from "node:assert/strict";
import { SyncStore } from "../../web/js/annotation/sync-store.js";

function createEvent(overrides = {}) {
    return {
        event_id: "event-1",
        document_id: "doc-1",
        aggregate_type: "region",
        aggregate_id: "region-1",
        operation: "create",
        payload: {},
        base_revision: 0,
        timestamp: "2026-12-24T10:00:00.000Z",
        ...overrides
    };
}

function jsonResponse(payload, { ok = true, status = 200 } = {}) {
    return {
        ok,
        status,
        async text() {
            return JSON.stringify(payload);
        }
    };
}

function installFetch(t, implementation) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, "fetch");
    const calls = [];
    Object.defineProperty(globalThis, "fetch", {
        configurable: true,
        value: async (url, options) => {
            calls.push({ url, options });
            return implementation(url, options, calls.length);
        }
    });
    t.after(() => {
        if (previous) {
            Object.defineProperty(globalThis, "fetch", previous);
        } else {
            delete globalThis.fetch;
        }
    });
    return calls;
}

function createMemoryDatabase(initialEvents = []) {
    const events = new Map(initialEvents.map((event) => [event.event_id, structuredClone(event)]));
    const transactions = [];
    let nextPutError = null;
    let nextDeleteError = null;
    let nextPutCompletion = null;
    const db = {
        transaction(storeName, mode) {
            transactions.push({ storeName, mode });
            assert.equal(storeName, "events");
            assert.ok(mode === "readonly" || mode === "readwrite");
            let request;
            let operationType;
            const transaction = {
                objectStore() {
                    return {
                        put(value) {
                            operationType = "put";
                            request = {
                                operation() {
                                    if (nextPutError) {
                                        const error = nextPutError;
                                        nextPutError = null;
                                        throw error;
                                    }
                                    events.set(value.event_id, structuredClone(value));
                                    return value.event_id;
                                }
                            };
                            return request;
                        },
                        getAll() {
                            request = {
                                operation() {
                                    return Array.from(events.values(), (event) => structuredClone(event));
                                }
                            };
                            return request;
                        },
                        delete(eventId) {
                            request = {
                                operation() {
                                    if (nextDeleteError && (nextDeleteError.eventId === null || nextDeleteError.eventId === eventId)) {
                                        const error = nextDeleteError.error;
                                        nextDeleteError = null;
                                        throw error;
                                    }
                                    events.delete(eventId);
                                    return undefined;
                                }
                            };
                            return request;
                        }
                    };
                }
            };
            queueMicrotask(() => {
                try {
                    request.result = request.operation();
                    request.onsuccess?.();
                    if (operationType === "put" && nextPutCompletion) {
                        const completion = nextPutCompletion;
                        nextPutCompletion = null;
                        completion.markCommitted();
                        void completion.promise.then(() => transaction.oncomplete?.());
                    } else {
                        transaction.oncomplete?.();
                    }
                } catch (error) {
                    request.error = error;
                    transaction.error = error;
                    request.onerror?.();
                    transaction.onerror?.();
                    transaction.onabort?.();
                }
            });
            return transaction;
        }
    };
    return {
        db,
        transactions,
        failNextPut(error) {
            nextPutError = error;
        },
        holdNextPutCompletion() {
            let release;
            let markCommitted;
            const promise = new Promise((resolve) => { release = resolve; });
            const committed = new Promise((resolve) => { markCommitted = resolve; });
            nextPutCompletion = { promise, markCommitted };
            return { committed, release };
        },
        failNextDelete(error, eventId = null) {
            nextDeleteError = { error, eventId };
        },
        put(event) {
            events.set(event.event_id, structuredClone(event));
        },
        snapshot() {
            return Array.from(events.values(), (event) => structuredClone(event));
        }
    };
}

function createStore(t, initialEvents = []) {
    const memory = createMemoryDatabase(initialEvents);
    const store = new SyncStore();
    store.getDatabase = async () => memory.db;
    t.after(() => {
        if (store.timer !== null) {
            clearTimeout(store.timer);
        }
    });
    return { store, memory };
}

test("postEvent 成功返回解析后的 { ok: true, revision } payload", async (t) => {
    const payload = { ok: true, revision: 7, aggregate_id: "region-1" };
    const calls = installFetch(t, async () => jsonResponse(payload));
    const store = new SyncStore();

    const result = await store.postEvent(createEvent());

    assert.deepEqual(result, payload);
    assert.equal(calls.length, 1);
});

test("runFlush 返回成功同步事件的 revision 数组并删除队列", async (t) => {
    const first = createEvent({ event_id: "event-1", base_revision: 0 });
    const second = createEvent({ event_id: "event-2", base_revision: 1 });
    const { store, memory } = createStore(t, [first, second]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        return jsonResponse({ ok: true, revision: event.base_revision + 1, aggregate_id: event.aggregate_id });
    });

    const result = await store.runFlush();

    assert.deepEqual(result, [
        { event_id: "event-1", document_id: "doc-1", revision: 1 },
        { event_id: "event-2", document_id: "doc-1", revision: 2 }
    ]);
    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.status(), "saved");
});

test("stale 事件不进入成功结果且保留在队列中", async (t) => {
    const other = createEvent({
        event_id: "event-other",
        document_id: "doc-other",
        base_revision: 4
    });
    const staleFirst = createEvent({
        event_id: "event-stale-1",
        document_id: "doc-stale",
        base_revision: 8
    });
    const staleSecond = createEvent({
        event_id: "event-stale-2",
        document_id: "doc-stale",
        base_revision: 9
    });
    const { store, memory } = createStore(t, [other, staleFirst, staleSecond]);
    const calls = installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.document_id === "doc-stale") {
            return jsonResponse(
                { ok: false, revision: 10, error: "stale_revision" },
                { ok: true, status: 200 }
            );
        }
        return jsonResponse({ ok: true, revision: 5, aggregate_id: event.aggregate_id });
    });

    const result = await store.runFlush();

    assert.deepEqual(result, [
        { event_id: "event-other", document_id: "doc-other", revision: 5 }
    ]);
    assert.deepEqual(
        memory.snapshot().map((event) => event.event_id).sort(),
        ["event-stale-1", "event-stale-2"]
    );
    assert.equal(calls.length, 2);
});

test("网络失败不产生成功结果且事件保留在队列中", async (t) => {
    const event = createEvent();
    const { store, memory } = createStore(t, [event]);
    const calls = installFetch(t, async () => {
        throw new Error("network down");
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.name, "SyncStoreError");
        assert.equal(error.diagnostic.code, "network_error");
        return true;
    });

    assert.deepEqual(memory.snapshot(), [event]);
    assert.equal(calls.length, 1);
});

test("永久拒绝事件出队且后续补偿事件继续发送", async (t) => {
    const rejected = createEvent({ event_id: "event-rejected", aggregate_type: "evidence", operation: "create" });
    const compensation = createEvent({
        event_id: "event-compensation",
        aggregate_type: "text_anchor",
        operation: "delete",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [rejected, compensation]);
    const calls = installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, aggregate_id: event.aggregate_id, error: "injected_evidence_failure" });
        }
        return jsonResponse({ ok: true, revision: 2, aggregate_id: event.aggregate_id });
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.name, "SyncStoreError");
        assert.equal(error.diagnostic.code, "event_rejected");
        assert.equal(error.diagnostic.permanent, true);
        assert.equal(error.diagnostic.server_revision, 2);
        return true;
    });

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(calls.length, 2);
    assert.deepEqual(JSON.parse(calls[1].options.body), compensation);
});

test("空队列 flush 返回空数组且不发送请求", async (t) => {
    const { store } = createStore(t);
    const calls = installFetch(t, async () => {
        throw new Error("fetch should not be called");
    });

    assert.deepEqual(await store.runFlush(), []);
    assert.equal(calls.length, 0);
    assert.equal(store.status(), "saved");
});

test("scheduleFlush 的 800ms 定时器通过注入 flush 回调执行", async (t) => {
    const store = new SyncStore();
    let callbackCalls = 0;
    let directCalls = 0;
    store.flush = async () => {
        directCalls += 1;
        return [];
    };
    const routed = new SyncStore({
        flushCallback: async () => {
            callbackCalls += 1;
        }
    });
    routed.flush = store.flush;
    t.after(() => {
        if (routed.timer !== null) clearTimeout(routed.timer);
    });

    routed.scheduleFlush();
    await new Promise((resolve) => setTimeout(resolve, 850));

    assert.equal(callbackCalls, 1);
    assert.equal(directCalls, 0);
});

test("restore 发现 pending 时安排延迟 flush 并恢复同步", async (t) => {
    const event = createEvent({ event_id: "event-restored", document_id: "doc-restored" });
    const { store, memory } = createStore(t, [event]);
    const calls = installFetch(t, async () => jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id }));

    const restored = await store.restore(event.document_id);

    assert.deepEqual(restored, [event]);
    assert.equal(store.status(), "saving");
    assert.notEqual(store.timer, null);
    const firstTimer = store.timer;
    await store.restore(event.document_id);
    assert.equal(store.timer, firstTimer, "pending 查询不得重置已安排的重试定时器");
    await new Promise((resolve) => setTimeout(resolve, 850));
    assert.equal(calls.length, 1);
    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.status(), "saved");
});

test("stale 诊断后的 pending 读取不得安排新的重试", async (t) => {
    const stale = createEvent({ event_id: "event-stale-restore", document_id: "doc-stale-restore" });
    const { store } = createStore(t, [stale]);
    installFetch(t, async () => jsonResponse({ ok: false, revision: 9, error: "stale_revision" }));

    await store.runFlush();
    assert.equal(store.diagnostics().code, "stale_revision");
    if (store.timer !== null) {
        clearTimeout(store.timer);
        store.timer = null;
    }

    await store.restore(stale.document_id);

    assert.equal(store.timer, null);
    assert.equal(store.status(), "error");
});

test("永久拒绝诊断在后续空队列 flush 中保持可见", async (t) => {
    const rejected = createEvent({ aggregate_type: "evidence", operation: "create" });
    const { store, memory } = createStore(t, [rejected]);
    installFetch(t, async () => jsonResponse({
        ok: false,
        revision: 2,
        aggregate_id: rejected.aggregate_id,
        error: "injected_evidence_failure"
    }));

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.permanent, true);
        return true;
    });
    const diagnostic = store.diagnostics();
    assert.deepEqual(memory.snapshot(), []);

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic, diagnostic);
        return true;
    });
    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(store.status(), diagnostic.status);
});

test("永久拒绝错误携带同批已成功 revision 和被拒聚合信息", async (t) => {
    const accepted = createEvent({ event_id: "event-accepted", base_revision: 0 });
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        aggregate_id: "evidence-1",
        operation: "create",
        base_revision: 1
    });
    const { store } = createStore(t, [accepted, rejected]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, aggregate_id: event.aggregate_id, error: "rejected" });
        }
        return jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id });
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.deepEqual(error.synced, [
            { event_id: accepted.event_id, document_id: accepted.document_id, revision: 1 }
        ]);
        assert.equal(error.diagnostic.aggregate_type, "evidence");
        assert.equal(error.diagnostic.aggregate_id, "evidence-1");
        assert.equal(error.diagnostic.document_id, "doc-1");
        return true;
    });
});


test("concurrent flush 复用进行中的 Promise 时不会把后入队事件报告为已同步", async (t) => {
    const first = createEvent({ event_id: "event-first", base_revision: 0 });
    const second = createEvent({
        event_id: "event-second",
        aggregate_id: "region-2",
        operation: "create",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [first]);
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === first.event_id) {
            markFirstStarted();
            await firstGate;
            return jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id });
        }
        return jsonResponse({ ok: true, revision: 2, aggregate_id: event.aggregate_id });
    });

    const flushing = store.flush();
    await firstStarted;
    await store.enqueue(second);
    releaseFirst();
    const result = await flushing;

    assert.deepEqual(result, [
        { event_id: first.event_id, document_id: first.document_id, revision: 1 }
    ]);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [second.event_id]);
});

test("scheduled flush waits for an in-flight flush before reading newly queued events", async (t) => {
    const first = createEvent({ event_id: "event-first", base_revision: 0 });
    const second = createEvent({ event_id: "event-second", base_revision: 1 });
    const { store, memory } = createStore(t, [first]);
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    let markSecondStarted;
    const secondStarted = new Promise((resolve) => { markSecondStarted = resolve; });
    const calls = installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === first.event_id) {
            markFirstStarted();
            await firstGate;
            return jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id });
        }
        markSecondStarted();
        return jsonResponse({ ok: true, revision: 2, aggregate_id: event.aggregate_id });
    });

    const flushing = store.flush();
    await firstStarted;
    memory.put(second);
    store.scheduleFlush();
    await new Promise((resolve) => setTimeout(resolve, 850));
    releaseFirst();
    await flushing;

    let timeout;
    const expired = new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("queued event was not retried")), 1000);
    });
    try {
        await Promise.race([secondStarted, expired]);
    } finally {
        clearTimeout(timeout);
    }
    for (let attempt = 0; attempt < 50 && memory.snapshot().length > 0; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.equal(calls.length, 2);
    assert.deepEqual(memory.snapshot(), []);
});

test("同批永久拒绝后的网络错误不覆盖永久诊断、成功结果或被拒事件列表", async (t) => {
    const accepted = createEvent({ event_id: "event-accepted", base_revision: 0 });
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        aggregate_id: "evidence-1",
        operation: "create",
        base_revision: 1
    });
    const network = createEvent({
        event_id: "event-network",
        aggregate_id: "region-network",
        operation: "create",
        base_revision: 2
    });
    const { store, memory } = createStore(t, [accepted, rejected, network]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === accepted.event_id) {
            return jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id });
        }
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, aggregate_id: event.aggregate_id, error: "domain_rejection" });
        }
        throw new Error("network down");
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.code, "event_rejected");
        assert.equal(error.diagnostic.permanent, true);
        assert.deepEqual(error.synced, [
            { event_id: accepted.event_id, document_id: accepted.document_id, revision: 1 }
        ]);
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [rejected.event_id]);
        assert.equal(error.secondary_diagnostic.code, "network_error");
        return true;
    });
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [network.event_id]);
});

test("stale 诊断后的网络错误不覆盖 stale 并保留网络事件", async (t) => {
    const stale = createEvent({
        event_id: "event-stale",
        document_id: "doc-a-stale",
        base_revision: 8
    });
    const network = createEvent({
        event_id: "event-network",
        document_id: "doc-b-network",
        aggregate_id: "region-network",
        operation: "create",
        base_revision: 0
    });
    const { store, memory } = createStore(t, [stale, network]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === stale.event_id) {
            return jsonResponse({ ok: false, revision: 9, error: "stale_revision" });
        }
        throw new Error("network down");
    });

    try {
        await store.runFlush();
    } catch {
        // stale 主诊断可以返回 synced 或抛出综合错误；诊断与队列保留是断言重点。
    }
    assert.equal(store.diagnostics().code, "stale_revision");
    assert.equal(store.diagnostics().secondary_diagnostic.code, "network_error");
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [stale.event_id, network.event_id]);
});

test("HTTP 401/403/407 保留队列且不作为永久拒绝", async (t) => {
    for (const status of [401, 403, 407]) {
        const event = createEvent({ event_id: `event-auth-${status}` });
        const { store, memory } = createStore(t, [event]);
        installFetch(t, async () => jsonResponse({ detail: "authentication required" }, { ok: false, status }));

        await assert.rejects(store.runFlush(), (error) => {
            assert.equal(error.diagnostic.http_status, status);
            assert.notEqual(error.diagnostic.permanent, true);
            return true;
        });
        assert.deepEqual(memory.snapshot(), [event]);
    }
});

test("认证/配置类 payload 错误保留队列且不作为永久拒绝", async (t) => {
    for (const code of ["invalid_api_key", "unauthorized", "configuration_error"]) {
        const event = createEvent({ event_id: `event-${code}` });
        const { store, memory } = createStore(t, [event]);
        installFetch(t, async () => jsonResponse({ ok: false, revision: 0, error: code }));

        await assert.rejects(store.runFlush(), (error) => {
            assert.notEqual(error.diagnostic.permanent, true);
            assert.equal(error.diagnostic.code, "event_retryable_rejection");
            return true;
        });
        assert.deepEqual(memory.snapshot(), [event]);
    }
});


test("permanent 诊断在新事件 enqueue 后仍保留直到显式确认", async (t) => {
    const rejected = createEvent({ event_id: "event-rejected", aggregate_type: "evidence", operation: "create" });
    const later = createEvent({
        event_id: "event-later",
        aggregate_id: "region-later",
        operation: "create",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [rejected]);
    installFetch(t, async () => jsonResponse({ ok: false, revision: 2, error: "domain_rejection" }));
    await assert.rejects(store.runFlush());
    const diagnostic = store.diagnostics();
    assert.equal(diagnostic.permanent, true);

    await store.enqueue(later);
    assert.equal(store.diagnostics(), diagnostic);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [later.event_id]);

    store.acknowledgeDiagnostics("doc-1");
    assert.equal(store.diagnostics(), null);
});

test("同批先永久拒绝 A 后成功 B 时 synced 仍包含 B", async (t) => {
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        operation: "create",
        base_revision: 0
    });
    const accepted = createEvent({
        event_id: "event-accepted",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { taxon_normalized: "Accepted B" },
        base_revision: 1
    });
    const { store, memory } = createStore(t, [rejected, accepted]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, error: "reject_A" });
        }
        return jsonResponse({ ok: true, revision: 3, aggregate_id: event.aggregate_id });
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.event_id, rejected.event_id);
        assert.deepEqual(error.synced, [
            { event_id: accepted.event_id, document_id: accepted.document_id, revision: 3 }
        ]);
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [rejected.event_id]);
        return true;
    });
    assert.deepEqual(memory.snapshot(), []);
});

test("并发调用两次 flush 复用同一 Promise 且只处理首次队列快照", async (t) => {
    const first = createEvent({ event_id: "event-first", base_revision: 0 });
    const later = createEvent({
        event_id: "event-later",
        aggregate_id: "region-later",
        operation: "create",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [first]);
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    const calls = installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        assert.equal(event.event_id, first.event_id);
        markFirstStarted();
        await firstGate;
        return jsonResponse({ ok: true, revision: 1, aggregate_id: event.aggregate_id });
    });

    const firstFlush = store.flush();
    await firstStarted;
    await store.enqueue(later);
    const secondFlush = store.flush();

    assert.equal(secondFlush, firstFlush);
    releaseFirst();
    const [firstResult, secondResult] = await Promise.all([firstFlush, secondFlush]);

    assert.equal(firstResult, secondResult);
    assert.deepEqual(firstResult, [
        { event_id: first.event_id, document_id: first.document_id, revision: 1 }
    ]);
    assert.deepEqual(secondResult, firstResult);
    assert.equal(calls.length, 1);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [later.event_id]);
});

test("同批多个 permanent rejection 完整记录并继续同步后续事件", async (t) => {
    const rejectedA = createEvent({
        event_id: "event-rejected-a",
        aggregate_type: "evidence",
        aggregate_id: "evidence-a",
        operation: "create",
        payload: { evidence_id: "evidence-a" },
        base_revision: 0
    });
    const rejectedB = createEvent({
        event_id: "event-rejected-b",
        aggregate_type: "evidence",
        aggregate_id: "evidence-b",
        operation: "create",
        payload: { evidence_id: "evidence-b" },
        base_revision: 1
    });
    const accepted = createEvent({
        event_id: "event-accepted",
        aggregate_type: "specimen_card",
        aggregate_id: "specimen-1",
        operation: "update",
        payload: { taxon_normalized: "Accepted" },
        base_revision: 2
    });
    const retained = createEvent({
        event_id: "event-retained",
        aggregate_id: "region-retained",
        operation: "create",
        base_revision: 3
    });
    const { store, memory } = createStore(t, [rejectedA, rejectedB, accepted, retained]);
    const calls = installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejectedA.event_id || event.event_id === rejectedB.event_id) {
            return jsonResponse({ ok: false, revision: event.base_revision + 1, error: "domain_rejection" });
        }
        if (event.event_id === accepted.event_id) {
            return jsonResponse({ ok: true, revision: event.base_revision + 1, aggregate_id: event.aggregate_id });
        }
        throw new Error("network down");
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.code, "event_rejected");
        assert.equal(error.diagnostic.permanent, true);
        assert.deepEqual(error.synced, [
            { event_id: accepted.event_id, document_id: accepted.document_id, revision: 3 }
        ]);
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [
            rejectedA.event_id,
            rejectedB.event_id
        ]);
        assert.deepEqual(error.rejected_events.map((item) => item.values.evidence_id), [
            "evidence-a",
            "evidence-b"
        ]);
        assert.equal(error.secondary_diagnostic.code, "network_error");
        assert.equal(error.retryScheduled, true);
        return true;
    });

    assert.deepEqual(calls.map((call) => JSON.parse(call.options.body).event_id), [
        rejectedA.event_id,
        rejectedB.event_id,
        accepted.event_id,
        retained.event_id
    ]);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [retained.event_id]);
});

test("HTTP 400 的认证 payload 错误优先按可重试拒绝处理", async (t) => {
    const event = createEvent();
    const { store, memory } = createStore(t, [event]);
    installFetch(t, async () => jsonResponse(
        { ok: false, revision: 0, error: "invalid_api_key" },
        { ok: false, status: 400 }
    ));

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.code, "event_retryable_rejection");
        assert.equal(error.diagnostic.permanent, false);
        assert.equal(error.diagnostic.retryable, true);
        assert.equal(error.diagnostic.http_status, 400);
        return true;
    });
    assert.deepEqual(memory.snapshot(), [event]);
});

test("同文档新的 permanent rejection 合并并按 event_id 去重旧 rejected_events", async (t) => {
    const oldA = createEvent({
        event_id: "event-old-a",
        aggregate_type: "evidence",
        aggregate_id: "evidence-a",
        payload: { evidence_id: "evidence-a" },
        base_revision: 0
    });
    const oldB = createEvent({
        event_id: "event-old-b",
        aggregate_type: "evidence",
        aggregate_id: "evidence-b",
        payload: { evidence_id: "evidence-b" },
        base_revision: 1
    });
    const duplicateB = createEvent({
        event_id: oldB.event_id,
        aggregate_type: oldB.aggregate_type,
        aggregate_id: oldB.aggregate_id,
        payload: { evidence_id: "evidence-b-new" },
        base_revision: 1
    });
    const newC = createEvent({
        event_id: "event-new-c",
        aggregate_type: "evidence",
        aggregate_id: "evidence-c",
        payload: { evidence_id: "evidence-c" },
        base_revision: 2
    });
    const { store, memory } = createStore(t, [oldA, oldB]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        return jsonResponse({ ok: false, revision: event.base_revision + 1, error: "domain_rejection" });
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [oldA.event_id, oldB.event_id]);
        return true;
    });

    await store.enqueue(duplicateB);
    await store.enqueue(newC);
    await assert.rejects(store.runFlush(), (error) => {
        assert.deepEqual(error.diagnostic.rejected_events.map((item) => item.event_id), [
            oldA.event_id,
            oldB.event_id,
            newC.event_id
        ]);
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [
            oldA.event_id,
            oldB.event_id,
            newC.event_id
        ]);
        assert.equal(
            error.diagnostic.rejected_events.filter((item) => item.event_id === oldB.event_id).length,
            1
        );
        assert.equal(store.diagnostics(), error.diagnostic);
        return true;
    });
    assert.deepEqual(memory.snapshot(), []);
});

test("旧 permanent 后新 transient 时顶层 error 保留 rejected_events", async (t) => {
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        operation: "create"
    });
    const network = createEvent({
        event_id: "event-network",
        aggregate_id: "region-network",
        operation: "create",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [rejected]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, error: "domain_rejection" });
        }
        throw new Error("network down");
    });

    await assert.rejects(store.runFlush());
    const diagnostic = store.diagnostics();
    await store.enqueue(network);

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic, diagnostic);
        assert.deepEqual(error.rejected_events, diagnostic.rejected_events);
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [rejected.event_id]);
        assert.equal(error.secondary_diagnostic.code, "network_error");
        return true;
    });
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [network.event_id]);
});

test("未确认 permanent 在新事件成功 flush 后保持主诊断状态并清除 secondary", async (t) => {
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        operation: "create"
    });
    const later = createEvent({
        event_id: "event-later",
        aggregate_id: "region-later",
        operation: "create",
        base_revision: 1
    });
    const { store, memory } = createStore(t, [rejected]);
    let laterShouldFail = true;
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id === rejected.event_id) {
            return jsonResponse({ ok: false, revision: 2, error: "domain_rejection" });
        }
        if (laterShouldFail) throw new Error("network down");
        return jsonResponse({ ok: true, revision: 2, aggregate_id: event.aggregate_id });
    });

    await assert.rejects(store.runFlush());
    const diagnostic = store.diagnostics();
    await store.enqueue(later);
    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic, diagnostic);
        assert.equal(error.secondary_diagnostic.code, "network_error");
        return true;
    });

    laterShouldFail = false;
    assert.deepEqual(await store.runFlush(), [
        { event_id: later.event_id, document_id: later.document_id, revision: 2 }
    ]);
    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(store.status(), diagnostic.status);
    assert.equal(store.diagnostics().secondary_diagnostic, undefined);

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic, diagnostic);
        return true;
    });
    assert.equal(store.status(), diagnostic.status);
});

test("未确认 stale 在新事件成功 flush 后保持主诊断状态并清除 secondary", async (t) => {
    const stale = createEvent({
        event_id: "event-stale",
        document_id: "doc-a-stale",
        base_revision: 8
    });
    const later = createEvent({
        event_id: "event-later",
        document_id: "doc-b-later",
        aggregate_id: "region-later",
        operation: "create",
        base_revision: 0
    });
    const { store, memory } = createStore(t, [stale, later]);
    let recovered = false;
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (!recovered && event.event_id === stale.event_id) {
            return jsonResponse({ ok: false, revision: 9, error: "stale_revision" });
        }
        if (!recovered) throw new Error("network down");
        return jsonResponse({ ok: true, revision: event.base_revision + 1, aggregate_id: event.aggregate_id });
    });

    await store.runFlush();
    const diagnostic = store.diagnostics();
    assert.equal(diagnostic.code, "stale_revision");
    assert.equal(diagnostic.secondary_diagnostic.code, "network_error");

    recovered = true;
    assert.deepEqual(await store.runFlush(), [
        { event_id: stale.event_id, document_id: stale.document_id, revision: 9 },
        { event_id: later.event_id, document_id: later.document_id, revision: 1 }
    ]);
    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(store.status(), diagnostic.status);
    assert.equal(store.diagnostics().secondary_diagnostic, undefined);

    assert.deepEqual(await store.runFlush(), []);
    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(store.status(), diagnostic.status);
});

test("enqueue 写失败保留 permanent 诊断、rejected_events 并附加写失败", async (t) => {
    const rejected = createEvent({
        event_id: "event-rejected",
        aggregate_type: "evidence",
        operation: "create"
    });
    const { store, memory } = createStore(t, [rejected]);
    installFetch(t, async () => jsonResponse({ ok: false, revision: 2, error: "domain_rejection" }));
    await assert.rejects(store.runFlush());
    const diagnostic = store.diagnostics();
    const rejectedEvents = diagnostic.rejected_events;
    const later = createEvent({
        event_id: "event-later",
        aggregate_id: "region-later",
        base_revision: 1
    });
    const writeFailure = new Error("put failed");
    memory.failNextPut(writeFailure);

    await assert.rejects(store.enqueue(later), (error) => {
        assert.equal(error.name, "SyncStoreError");
        assert.equal(error.diagnostic.code, "indexeddb_write_failed");
        assert.equal(error.cause, writeFailure);
        return true;
    });

    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(diagnostic.secondary_diagnostic.code, "indexeddb_write_failed");
    assert.equal(diagnostic.secondary_diagnostic.event_id, later.event_id);
    assert.equal(diagnostic.rejected_events, rejectedEvents);
    assert.deepEqual(diagnostic.rejected_events.map((item) => item.event_id), [rejected.event_id]);
    assert.deepEqual(memory.snapshot(), []);
});

test("enqueue 写失败保留 stale 主诊断并附加写失败", async (t) => {
    const stale = createEvent({
        event_id: "event-stale",
        document_id: "doc-a-stale",
        base_revision: 8
    });
    const { store, memory } = createStore(t, [stale]);
    installFetch(t, async () => jsonResponse({ ok: false, revision: 9, error: "stale_revision" }));
    await store.runFlush();
    const diagnostic = store.diagnostics();
    const later = createEvent({
        event_id: "event-later",
        document_id: "doc-b-later",
        base_revision: 0
    });
    const writeFailure = new Error("put failed");
    memory.failNextPut(writeFailure);

    await assert.rejects(store.enqueue(later), (error) => {
        assert.equal(error.diagnostic.code, "indexeddb_write_failed");
        assert.equal(error.cause, writeFailure);
        return true;
    });

    assert.equal(store.diagnostics(), diagnostic);
    assert.equal(diagnostic.code, "stale_revision");
    assert.equal(diagnostic.secondary_diagnostic.code, "indexeddb_write_failed");
    assert.equal(diagnostic.secondary_diagnostic.event_id, later.event_id);
    assert.deepEqual(memory.snapshot(), [stale]);
});


test("同文档未确认 permanent 诊断在后续 stale 时保留在诊断链中", async (t) => {
    const rejected = createEvent({
        event_id: "event-rejected",
        document_id: "doc-a",
        aggregate_type: "evidence",
        aggregate_id: "evidence-a",
        payload: { evidence_id: "evidence-a" },
        base_revision: 0
    });
    const { store } = createStore(t, [rejected]);
    installFetch(t, async () => jsonResponse({
        ok: false,
        revision: 5,
        aggregate_id: "evidence-a",
        error: "domain_rejection"
    }));
    await assert.rejects(store.runFlush(), (error) => error.diagnostic.permanent === true);

    const stale = createEvent({
        event_id: "event-stale",
        document_id: "doc-a",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        payload: { rank: "species" },
        base_revision: 1
    });
    await store.enqueue(stale);
    installFetch(t, async () => jsonResponse({
        ok: false,
        revision: 9,
        aggregate_id: "s1",
        error: "stale_revision"
    }));
    await store.runFlush();

    const diagnostic = store.diagnostics();
    assert.equal(diagnostic.code, "stale_revision");
    const chain = [];
    for (let current = diagnostic; current; current = current.previous_diagnostic) {
        chain.push(current);
    }
    const permanent = chain.find((item) => item.permanent === true);
    assert.ok(permanent, "permanent diagnostic must remain in the diagnostic chain");
    assert.deepEqual(
        permanent.rejected_events.map((item) => item.event_id),
        [rejected.event_id]
    );
});

test("同批跨文档 permanent 拒绝按文档分桶且同文档拒绝继续合并", async (t) => {
    const rejectedA1 = createEvent({
        event_id: "event-rejected-a-1",
        document_id: "doc-a",
        aggregate_type: "evidence",
        aggregate_id: "evidence-a-1",
        payload: { evidence_id: "evidence-a-1" },
        base_revision: 0
    });
    const rejectedA2 = createEvent({
        event_id: "event-rejected-a-2",
        document_id: "doc-a",
        aggregate_type: "evidence",
        aggregate_id: "evidence-a-2",
        payload: { evidence_id: "evidence-a-2" },
        base_revision: 1
    });
    const rejectedB = createEvent({
        event_id: "event-rejected-b",
        document_id: "doc-b",
        aggregate_type: "evidence",
        aggregate_id: "evidence-b",
        payload: { evidence_id: "evidence-b" },
        base_revision: 0
    });
    const { store, memory } = createStore(t, [rejectedA1, rejectedA2, rejectedB]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        return jsonResponse({ ok: false, revision: event.base_revision + 1, error: "domain_rejection" });
    });

    await assert.rejects(store.runFlush(), (error) => {
        assert.equal(error.diagnostic.document_id, "doc-a");
        assert.deepEqual(error.rejected_events.map((item) => item.event_id), [
            rejectedA1.event_id,
            rejectedA2.event_id
        ]);
        assert.equal(error.diagnostic.previous_diagnostic.document_id, "doc-b");
        assert.deepEqual(
            error.diagnostic.previous_diagnostic.rejected_events.map((item) => item.event_id),
            [rejectedB.event_id]
        );
        return true;
    });

    assert.deepEqual(memory.snapshot(), []);
    store.acknowledgeDiagnostics("doc-a");
    assert.equal(store.diagnostics().document_id, "doc-b");
    assert.deepEqual(store.diagnostics().rejected_events.map((item) => item.event_id), [rejectedB.event_id]);
    store.acknowledgeDiagnostics("doc-b");
    assert.equal(store.diagnostics(), null);
});

test("同批多文档 stale 诊断逐项确认且不会清除其他文档诊断", async (t) => {
    const staleA = createEvent({
        event_id: "event-stale-a",
        document_id: "doc-a",
        base_revision: 8
    });
    const staleB = createEvent({
        event_id: "event-stale-b",
        document_id: "doc-b",
        base_revision: 10
    });
    const { store, memory } = createStore(t, [staleA, staleB]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        return jsonResponse({ ok: false, revision: event.base_revision + 1, error: "stale_revision" });
    });

    assert.deepEqual(await store.runFlush(), []);
    const diagnosticA = store.diagnostics();
    const diagnosticB = diagnosticA.previous_diagnostic;
    assert.equal(diagnosticA.document_id, "doc-a");
    assert.equal(diagnosticB?.document_id, "doc-b");
    assert.equal(diagnosticB.server_revision, 11);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [staleA.event_id, staleB.event_id]);

    store.acknowledgeDiagnostics("doc-a");
    assert.equal(store.diagnostics(), diagnosticB);
    store.acknowledgeDiagnostics("doc-b");
    assert.equal(store.diagnostics(), null);
});

test("成功事件删除失败保留 permanent/stale 主诊断并携带已确认 synced", async (t) => {
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.document_id.startsWith("doc-a")) {
            const permanent = event.document_id.endsWith("permanent");
            return jsonResponse({
                ok: false,
                revision: 2,
                error: permanent ? "domain_rejection" : "stale_revision"
            });
        }
        return jsonResponse({ ok: true, revision: 3, aggregate_id: event.aggregate_id });
    });

    for (const kind of ["permanent", "stale"]) {
        const rejected = createEvent({
            event_id: `event-${kind}-a`,
            document_id: `doc-a-${kind}`,
            aggregate_type: "evidence",
            operation: "create"
        });
        const accepted = createEvent({
            event_id: `event-${kind}-b`,
            document_id: `doc-b-${kind}`,
            aggregate_id: `region-${kind}`,
            base_revision: 1
        });
        const { store, memory } = createStore(t, [rejected]);
        if (kind === "permanent") {
            await assert.rejects(store.runFlush());
        } else {
            await store.runFlush();
        }
        const diagnostic = store.diagnostics();
        const rejectedEvents = diagnostic.rejected_events;
        await store.enqueue(accepted);
        const deleteFailure = new Error("delete failed");
        memory.failNextDelete(deleteFailure);

        await assert.rejects(store.runFlush(), (error) => {
            assert.equal(error.diagnostic, diagnostic);
            assert.deepEqual(error.synced, [{
                event_id: accepted.event_id,
                document_id: accepted.document_id,
                revision: 3
            }]);
            assert.equal(error.secondary_diagnostic.code, "indexeddb_delete_failed");
            assert.equal(error.secondary_diagnostic.event_id, accepted.event_id);
            assert.equal(error.cause, deleteFailure);
            if (kind === "permanent") {
                assert.equal(error.rejected_events, rejectedEvents);
            }
            return true;
        });

        assert.equal(store.diagnostics(), diagnostic);
        assert.equal(diagnostic.secondary_diagnostic.code, "indexeddb_delete_failed");
        assert.equal(diagnostic.secondary_diagnostic.event_id, accepted.event_id);
        if (kind === "permanent") {
            assert.equal(diagnostic.rejected_events, rejectedEvents);
            assert.deepEqual(memory.snapshot().map((event) => event.event_id), [accepted.event_id]);
        } else {
            assert.deepEqual(
                memory.snapshot().map((event) => event.event_id).sort(),
                [rejected.event_id, accepted.event_id].sort()
            );
        }
    }
});


test("同批 permanent/stale 诊断在成功事件删除失败后重试仍保留", async (t) => {
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.event_id.startsWith("event-rejected")) {
            const permanent = event.document_id.endsWith("permanent");
            return jsonResponse({
                ok: false,
                revision: 2,
                error: permanent ? "domain_rejection" : "stale_revision"
            });
        }
        return jsonResponse({ ok: true, revision: 3, aggregate_id: event.aggregate_id });
    });

    for (const kind of ["permanent", "stale"]) {
        const rejected = createEvent({
            event_id: `event-rejected-${kind}`,
            document_id: `doc-a-${kind}`,
            aggregate_type: "evidence",
            operation: "create"
        });
        const accepted = createEvent({
            event_id: `event-accepted-${kind}`,
            document_id: `doc-b-${kind}`,
            aggregate_id: `region-${kind}`,
            base_revision: 1
        });
        const { store, memory } = createStore(t, [rejected, accepted]);
        const deleteFailure = new Error("delete failed");
        memory.failNextDelete(deleteFailure, accepted.event_id);
        let failure;

        await assert.rejects(store.runFlush(), (error) => {
            failure = error;
            assert.deepEqual(error.synced, [{
                event_id: accepted.event_id,
                document_id: accepted.document_id,
                revision: 3
            }]);
            assert.equal(error.diagnostic.document_id, rejected.document_id);
            assert.equal(error.diagnostic.code, kind === "permanent" ? "event_rejected" : "stale_revision");
            assert.equal(error.secondary_diagnostic.code, "indexeddb_delete_failed");
            assert.equal(error.secondary_diagnostic.event_id, accepted.event_id);
            assert.equal(error.cause, deleteFailure);
            if (kind === "permanent") {
                assert.deepEqual(error.rejected_events.map((item) => item.event_id), [rejected.event_id]);
            }
            return true;
        });
        assert.equal(store.diagnostics(), failure.diagnostic);

        assert.deepEqual(await store.runFlush(), [{
            event_id: accepted.event_id,
            document_id: accepted.document_id,
            revision: 3
        }]);
        assert.equal(store.diagnostics().document_id, rejected.document_id);
        assert.equal(store.diagnostics().code, kind === "permanent" ? "event_rejected" : "stale_revision");
        assert.deepEqual(
            memory.snapshot().map((event) => event.event_id),
            kind === "permanent" ? [] : [rejected.event_id]
        );
    }
});

test("discardDocument 只删除目标文档事件并保持其他队列 saving", async (t) => {
    const targetFirst = createEvent({ event_id: "event-target-1", document_id: "doc-a" });
    const targetSecond = createEvent({
        event_id: "event-target-2",
        document_id: "doc-a",
        aggregate_id: "region-2",
        base_revision: 1
    });
    const other = createEvent({
        event_id: "event-other",
        document_id: "doc-b",
        aggregate_id: "region-3"
    });
    const { store, memory } = createStore(t, [targetFirst, targetSecond, other]);

    await store.discardDocument("doc-a");

    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [other.event_id]);
    assert.equal(store.status(), "saving");
    assert.notEqual(store.timer, null);
});

test("discardDocument 删除最后事件后恢复 saved 并清空目标诊断", async (t) => {
    const target = createEvent({ event_id: "event-target", document_id: "doc-a" });
    const { store, memory } = createStore(t, [target]);
    store.lastDiagnostic = {
        status: "error",
        code: "stale_revision",
        document_id: "doc-a",
        event_id: target.event_id,
        message: "stale"
    };

    await store.discardDocument("doc-a");

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), null);
    assert.equal(store.status(), "saved");
    assert.equal(store.timer, null);
});

test("discardDocument 空队列仅剩非持久诊断时恢复 saved 并保留其他文档诊断", async (t) => {
    const target = createEvent({ event_id: "event-target", document_id: "doc-a" });
    const { store, memory } = createStore(t, [target]);
    const otherDiagnostic = {
        status: "offline",
        code: "network_error",
        document_id: "doc-b",
        message: "offline"
    };
    store.lastDiagnostic = {
        status: "error",
        code: "stale_revision",
        document_id: "doc-a",
        message: "stale",
        previous_diagnostic: otherDiagnostic
    };

    await store.discardDocument("doc-a");

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), otherDiagnostic);
    assert.equal(store.status(), "saved");
});

test("discardDocument 清理目标 permanent 诊断但保留其他文档 stale 诊断和事件", async (t) => {
    const target = createEvent({ event_id: "event-target", document_id: "doc-a" });
    const other = createEvent({
        event_id: "event-other-stale",
        document_id: "doc-b",
        aggregate_id: "region-2",
        base_revision: 4
    });
    const { store, memory } = createStore(t, [target, other]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.document_id === "doc-a") {
            return jsonResponse({ ok: false, revision: 1, error: "domain_rejection" });
        }
        return jsonResponse({ ok: false, revision: 5, error: "stale_revision" });
    });

    await assert.rejects(store.runFlush());
    const otherDiagnostic = store.diagnostics().previous_diagnostic;
    assert.equal(otherDiagnostic.document_id, "doc-b");
    assert.equal(otherDiagnostic.code, "stale_revision");

    await store.discardDocument("doc-a");

    assert.equal(store.diagnostics(), otherDiagnostic);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [other.event_id]);
    assert.equal(store.status(), "saving");
    assert.notEqual(store.timer, null);
});

test("discardDocument 清理目标 stale 诊断后由剩余 permanent 诊断反映状态", async (t) => {
    const target = createEvent({
        event_id: "event-target-stale",
        document_id: "doc-a",
        base_revision: 8
    });
    const other = createEvent({
        event_id: "event-other-permanent",
        document_id: "doc-b",
        aggregate_id: "region-2"
    });
    const { store, memory } = createStore(t, [target, other]);
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        if (event.document_id === "doc-a") {
            return jsonResponse({ ok: false, revision: 9, error: "stale_revision" });
        }
        return jsonResponse({ ok: false, revision: 1, error: "domain_rejection" });
    });

    await assert.rejects(store.runFlush());
    const permanentDiagnostic = store.diagnostics();
    assert.equal(permanentDiagnostic.document_id, "doc-b");
    assert.equal(permanentDiagnostic.permanent, true);

    await store.discardDocument("doc-a");

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), permanentDiagnostic);
    assert.equal(store.status(), permanentDiagnostic.status);
    assert.equal(store.timer, null);
});

test("discardDocument 与 flush 并发时阻止目标文档继续发布并允许完成后重新入队", async (t) => {
    const targetFirst = createEvent({
        event_id: "event-target-1",
        document_id: "doc-a",
        base_revision: 0
    });
    const targetSecond = createEvent({
        event_id: "event-target-2",
        document_id: "doc-a",
        aggregate_id: "region-2",
        base_revision: 1
    });
    const other = createEvent({
        event_id: "event-other",
        document_id: "doc-b",
        aggregate_id: "region-3"
    });
    const { store, memory } = createStore(t, [targetFirst, targetSecond, other]);
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    const posted = [];
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        posted.push(event.event_id);
        if (event.event_id === targetFirst.event_id) {
            markFirstStarted();
            await firstGate;
        }
        return jsonResponse({ ok: true, revision: event.base_revision + 1, aggregate_id: event.aggregate_id });
    });

    let discardSettled = false;
    const flushing = store.runFlush();
    await firstStarted;
    const transactionCountBeforeDiscard = memory.transactions.length;
    const discarding = store.discardDocument("doc-a").then(() => {
        discardSettled = true;
    });

    await assert.rejects(store.enqueue(createEvent({
        event_id: "event-blocked",
        document_id: "doc-a",
        aggregate_id: "region-4",
        base_revision: 2
    })), /discard|丢弃/i);
    assert.equal(discardSettled, false);
    assert.equal(memory.transactions.length, transactionCountBeforeDiscard);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [
        targetFirst.event_id,
        targetSecond.event_id,
        other.event_id
    ]);

    releaseFirst();
    const [synced] = await Promise.all([flushing, discarding]);

    assert.deepEqual(posted, [targetFirst.event_id, other.event_id]);
    assert.deepEqual(synced, [
        { event_id: targetFirst.event_id, document_id: "doc-a", revision: 1 },
        { event_id: other.event_id, document_id: "doc-b", revision: 1 }
    ]);
    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), null);
    assert.equal(store.status(), "saved");

    const later = createEvent({
        event_id: "event-later",
        document_id: "doc-a",
        aggregate_id: "region-5"
    });
    await store.enqueue(later);
    assert.deepEqual(memory.snapshot().map((event) => event.event_id), [later.event_id]);
});

test("discardDocument 阻止已通过初次检查但尚未写入的 enqueue", async (t) => {
    const target = createEvent({ event_id: "event-target", document_id: "doc-a" });
    const { store, memory } = createStore(t, [target]);
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    installFetch(t, async (_url, options) => {
        const event = JSON.parse(options.body);
        markFirstStarted();
        await firstGate;
        return jsonResponse({ ok: true, revision: event.base_revision + 1, aggregate_id: event.aggregate_id });
    });

    const flushing = store.runFlush();
    await firstStarted;
    const originalGetDatabase = store.getDatabase.bind(store);
    let delayNextDatabaseRead = true;
    let releaseDatabaseRead;
    const databaseReadGate = new Promise((resolve) => { releaseDatabaseRead = resolve; });
    let markDatabaseReadStarted;
    const databaseReadStarted = new Promise((resolve) => { markDatabaseReadStarted = resolve; });
    store.getDatabase = async () => {
        if (delayNextDatabaseRead) {
            delayNextDatabaseRead = false;
            markDatabaseReadStarted();
            await databaseReadGate;
        }
        return originalGetDatabase();
    };

    const blocked = createEvent({
        event_id: "event-blocked-before-write",
        document_id: "doc-a",
        aggregate_id: "region-2",
        base_revision: 1
    });
    const enqueueAssertion = assert.rejects(store.enqueue(blocked), /discard|丢弃/i);
    await databaseReadStarted;
    const discarding = store.discardDocument("doc-a");
    releaseDatabaseRead();
    try {
        await enqueueAssertion;
    } finally {
        releaseFirst();
        await Promise.allSettled([flushing, discarding]);
    }

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.status(), "saved");
});

test("discardDocument 拒绝 put 已提交但事务尚未完成的 enqueue", async (t) => {
    const { store, memory } = createStore(t);
    const event = createEvent({ event_id: "event-late-put", document_id: "doc-a" });
    const completion = memory.holdNextPutCompletion();
    const enqueueAssertion = assert.rejects(store.enqueue(event), /discard|丢弃/i);

    await completion.committed;
    await store.discardDocument("doc-a");
    completion.release();
    await enqueueAssertion;

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.status(), "saved");
    assert.equal(store.timer, null);
});

test("discardDocument 不使用过期诊断快照覆盖新 permanent 状态", async (t) => {
    const target = createEvent({ event_id: "event-target", document_id: "doc-a" });
    const { store, memory } = createStore(t, [target]);
    const originalReadAll = store.readAll.bind(store);
    let readCalls = 0;
    let releaseSecondRead;
    const secondReadGate = new Promise((resolve) => { releaseSecondRead = resolve; });
    let markSecondReadStarted;
    const secondReadStarted = new Promise((resolve) => { markSecondReadStarted = resolve; });
    store.readAll = async () => {
        readCalls += 1;
        if (readCalls === 2) {
            markSecondReadStarted();
            await secondReadGate;
        }
        return originalReadAll();
    };

    const discarding = store.discardDocument("doc-a");
    await secondReadStarted;
    const permanent = {
        status: "error",
        code: "event_rejected",
        document_id: "doc-b",
        event_id: "event-other",
        permanent: true,
        message: "rejected"
    };
    store.lastDiagnostic = permanent;
    store.currentStatus = "error";
    releaseSecondRead();
    await discarding;

    assert.deepEqual(memory.snapshot(), []);
    assert.equal(store.diagnostics(), permanent);
    assert.equal(store.status(), "error");
});
