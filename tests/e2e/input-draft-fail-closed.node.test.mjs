import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const appSource = fs.readFileSync(new URL("../../web/js/annotation/app.js", import.meta.url), "utf8");
const localStateSource = fs.readFileSync(new URL("../../web/js/annotation/local-state.js", import.meta.url), "utf8");

function extractFunction(source, name) {
    const match = new RegExp("(?:async\\s+)?function\\s+" + name + "\\s*\\(").exec(source);
    if (!match) throw new Error("Function not found: " + name);
    const start = match.index;
    const rest = source.slice(start + 1);
    const next = /\n(?:async\s+)?function\s+/.exec(rest);
    return next ? source.slice(start, start + 1 + next.index) : source.slice(start);
}

function extractOptionalFunction(source, name) {
    try {
        return extractFunction(source, name);
    } catch {
        return "";
    }
}

const appFunctions = [
    "inputDraftsForDocument",
    "inputDraftVersion",
    "isSameInputDraft",
    "backfillDraftMetadataKey",
    "isCanonicalBackfillDraftSnapshot",
    "readBackfillDraftMetadata",
    "writeBackfillDraftMetadata",
    "persistBackfillDraftSnapshots",
    "readBackfillDraftSnapshots",
    "backfillDraftSnapshotsForDocument",
    "discardBackfillDraftSnapshots",
    "persistInputDraft",
    "cancelInputDraftTimer",
    "scheduleInputDraftSync",
    "enqueueInputDraftSync",
    "syncInputDraft",
    "draftMatchesState",
    "clearInputDraftIfUnchanged",
    "clearInputDraftSnapshots",
    "discardInputDraftsForFields",
    "hasUnclearedBackfillSnapshot",
    "clearInputDraftsForSyncedEvents",
    "blockInputDraft",
    "blockInputDrafts",
    "loadInputDraftMap",
    "runExclusive",
    "dispatchAnnotationEvent",
    "handleSpecimenUpdate"
].map((name) => extractFunction(appSource, name)).join("\n\n")
    + "\n"
    + [
        "isInputDraftSyncCurrent",
        "markInputDraftBlocked",
        "preserveBlockedDraftAfterStale",
        "persistBlockedInputDraft"
    ].map((name) => extractOptionalFunction(appSource, name)).join("\n");

const localStateFunctions = [
    "isRecord",
    "assertDocumentId",
    "assertInputDraftString",
    "cloneInputDraftValue",
    "createInputDraftRecord"
].map((name) => extractFunction(localStateSource, name)).join("\n\n");

const harness = `
const values = new Map();
let persisted = new Map();
let failBlockedSave = false;
let failBlockedClear = false;
let failUpgrade = false;
let blockedSaveDelayMs = 0;
let afterLoadDrafts = null;
let afterClear = null;
const sent = [];
const statuses = [];
const toasts = [];
let inputDraftsByDocument = new Map();
let inputDraftTimers = new Map();
let blockedInputDraftIds = new Set();
let inputDraftSyncQueue = Promise.resolve();
const inputDraftVersions = new Map();
const INPUT_DRAFT_DEBOUNCE_MS = 800;
let eventQueue = Promise.resolve();

const localStorage = {
    getItem(key) { return values.has(String(key)) ? values.get(String(key)) : null; },
    setItem(key, value) { values.set(String(key), String(value)); },
    removeItem(key) { values.delete(String(key)); }
};

const localStore = {
    async saveInputDraft(input) {
        if (input.blocked === true && blockedSaveDelayMs > 0) {
            await new Promise((resolve) => setTimeout(resolve, blockedSaveDelayMs));
        }
        if (failBlockedSave && input.blocked === true) throw new Error("Injected blocked draft persistence failure");
        const draft = createInputDraftRecord(input);
        persisted.set(draft.draft_id, structuredClone(draft));
        return draft;
    },
    async saveInputDraftIfVersion(input, expectedVersion) {
        if (blockedSaveDelayMs > 0) {
            await new Promise((resolve) => setTimeout(resolve, blockedSaveDelayMs));
        }
        if (failBlockedSave) throw new Error("Injected blocked draft persistence failure");
        const current = persisted.get(input.draft_id);
        if (!current) return { status: "missing" };
        const currentVersion = Number.isInteger(current.version) ? current.version : 0;
        if (currentVersion > expectedVersion) return { status: "stale", version: currentVersion, draft: structuredClone(current) };
        const draft = createInputDraftRecord({ ...input, blocked: true, version: expectedVersion });
        persisted.set(draft.draft_id, structuredClone(draft));
        return { status: "saved", version: expectedVersion };
    },
    async upgradeInputDraftIfVersion(input, expectedVersion) {
        if (failUpgrade) throw new Error("Injected snapshot upgrade failure");
        const current = persisted.get(input.draft_id);
        if (!current) return { status: "missing" };
        const currentVersion = Number.isInteger(current.version) ? current.version : 0;
        if (currentVersion > expectedVersion) return { status: "stale", draft: structuredClone(current) };
        const draft = createInputDraftRecord(input);
        persisted.set(draft.draft_id, structuredClone(draft));
        return { status: "saved", draft: structuredClone(draft) };
    },
    async clearInputDraftIfVersion(draftId, expectedVersion) {
        if (failBlockedClear) throw new Error("Injected blocked draft clear failure");
        const current = persisted.get(draftId);
        let result;
        if (!current) result = { status: "missing" };
        else {
            const currentVersion = Number.isInteger(current.version) ? current.version : 0;
            if (currentVersion > expectedVersion) result = { status: "stale", version: currentVersion, draft: structuredClone(current) };
            else if (currentVersion < expectedVersion) result = { status: "older", version: currentVersion, draft: structuredClone(current) };
            else {
                persisted.delete(draftId);
                result = { status: "deleted", version: currentVersion };
            }
        }
        if (afterClear) await afterClear(result);
        return result;
    },
    async loadInputDrafts() {
        const drafts = [...persisted.values()].map((draft) => structuredClone(draft));
        if (afterLoadDrafts) await afterLoadDrafts();
        return drafts;
    },
    async clearInputDrafts(documentId, options = {}) {
        for (const [id, draft] of persisted) {
            if (draft.document_id !== documentId) continue;
            if (options.aggregate_type && draft.aggregate_type !== options.aggregate_type) continue;
            if (options.aggregate_id && draft.aggregate_id !== options.aggregate_id) continue;
            if (options.field && draft.field !== options.field) continue;
            persisted.delete(id);
        }
        if (afterClear) await afterClear({ status: "deleted" });
    },
    async pending() { return []; },
    diagnostics() { return null; }
};

const session = {
    ready: true,
    document: { documentId: "doc-1" },
    state: { document_id: "doc-1", revision: 0, geo_contexts: {}, specimen_cards: { s1: { id: "s1", genus: "old" } } }
};
const currentDocument = { documentId: "doc-1" };
const specimenCard = { clearInputDrafts() {} };
const renderSelectedSpecimen = () => {};
const renderValidation = () => {};
const renderAnnotationState = () => {};
const setSaveStatus = (...args) => statuses.push(args);
const showToast = (...args) => toasts.push(args);
const scheduleAnnotationStateReconcile = () => {};
const captureDocumentSession = () => session;
const isAnnotationStateStale = () => false;
const isCurrentDocumentSession = () => true;
const hasBlockingSyncDiagnostic = () => false;
const canClaimAnnotationSaved = () => false;
const sendAnnotationEvent = async (currentSession, event) => {
    sent.push({ aggregate_type: event.aggregate_type, aggregate_id: event.aggregate_id, payload: structuredClone(event.payload) });
    return { ok: true, queued: true, event_id: "sent-" + sent.length };
};
`;

const scenarios = `
(async () => {
    const results = {};
    const failures = [];
    const check = (condition, message) => { if (!condition) failures.push(message); };
    const key = backfillDraftMetadataKey("doc-1");
    const timestamp = "2026-01-01T00:00:00.000Z";
    const draft = (value, version = 1, field = "genus") => ({
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", field]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field,
        value,
        version,
        updated_at: timestamp
    });
    const reset = () => {
        values.clear();
        persisted = new Map();
        sent.length = 0;
        statuses.length = 0;
        toasts.length = 0;
        inputDraftsByDocument = new Map();
        inputDraftTimers = new Map();
        blockedInputDraftIds = new Set();
        inputDraftSyncQueue = Promise.resolve();
        inputDraftVersions.clear();
        eventQueue = Promise.resolve();
        failBlockedSave = false;
        failBlockedClear = false;
        failUpgrade = false;
        blockedSaveDelayMs = 0;
        afterLoadDrafts = null;
        afterClear = null;
    };

    reset();
    const queuedDraft = draft("stale");
    inputDraftsForDocument("doc-1").set(queuedDraft.draft_id, queuedDraft);
    scheduleInputDraftSync(queuedDraft, 10);
    const backfillTask = runExclusive(async () => {
        await new Promise((resolve) => setTimeout(resolve, 30));
        return { ok: true, queued: true, event_id: "backfill" };
    });
    await backfillTask;
    await blockInputDraft(queuedDraft);
    await inputDraftSyncQueue;
    results.issue2 = { sentAfterBlocked: sent.map((event) => event.payload), blocked: blockedInputDraftIds.has(queuedDraft.draft_id) };
    check(sent.length === 0, "issue2: stale draft task sent after blocked");

    reset();
    const firstDraft = draft("stale-scale", 1, "scale_value");
    const secondDraft = draft("stale-unit", 1, "scale_unit");
    inputDraftsForDocument("doc-1").set(firstDraft.draft_id, firstDraft);
    inputDraftsForDocument("doc-1").set(secondDraft.draft_id, secondDraft);
    scheduleInputDraftSync(firstDraft, 10);
    scheduleInputDraftSync(secondDraft, 10);
    const batchBackfillTask = runExclusive(async () => {
        await new Promise((resolve) => setTimeout(resolve, 30));
        return { ok: true, queued: true, event_id: "backfill" };
    });
    await batchBackfillTask;
    blockedSaveDelayMs = 40;
    await blockInputDrafts([firstDraft, secondDraft]);
    await inputDraftSyncQueue;
    results.issue2b = { sentAfterBlocked: sent.map((event) => event.payload) };
    check(sent.length === 0, "issue2b: a later draft task sent while earlier blocked persistence was pending");

    reset();
    const blockedDraft = draft("draft-genus");
    inputDraftsForDocument("doc-1").set(blockedDraft.draft_id, blockedDraft);
    persisted.set(blockedDraft.draft_id, createInputDraftRecord(blockedDraft));
    failBlockedSave = true;
    const blockFailed = await blockInputDraft(blockedDraft);
    failBlockedSave = false;
    inputDraftsByDocument = new Map();
    blockedInputDraftIds = new Set();
    await loadInputDraftMap("doc-1");
    const restoredAfterFailure = inputDraftsForDocument("doc-1").get(blockedDraft.draft_id);
    results.issue3 = {
        blockFailed,
        restoredMapSize: inputDraftsForDocument("doc-1").size,
        restoredValue: restoredAfterFailure?.value ?? null,
        restoredBlocked: restoredAfterFailure?.blocked === true
    };
    check(!restoredAfterFailure || restoredAfterFailure.blocked === true, "issue3: blocked persistence failure revived an unblocked draft");

    reset();
    const oldFailureDraft = draft("old", 1);
    inputDraftsForDocument("doc-1").set(oldFailureDraft.draft_id, oldFailureDraft);
    persisted.set(oldFailureDraft.draft_id, createInputDraftRecord(oldFailureDraft));
    blockedSaveDelayMs = 40;
    failBlockedSave = true;
    const failingBlock = blockInputDraft(oldFailureDraft);
    await new Promise((resolve) => setTimeout(resolve, 10));
    const newerAfterFailure = draft("newer", 2);
    inputDraftsForDocument("doc-1").set(newerAfterFailure.draft_id, newerAfterFailure);
    await localStore.saveInputDraft(newerAfterFailure);
    await failingBlock;
    failBlockedSave = false;
    blockedSaveDelayMs = 0;
    inputDraftsByDocument = new Map();
    blockedInputDraftIds = new Set();
    await loadInputDraftMap("doc-1");
    const restoredAfterFailureRace = inputDraftsForDocument("doc-1").get(oldFailureDraft.draft_id);
    results.issue3b = {
        restoredValue: restoredAfterFailureRace?.value ?? null,
        restoredVersion: restoredAfterFailureRace?.version ?? null
    };
    check(restoredAfterFailureRace?.value === "newer" && restoredAfterFailureRace?.version === 2,
        "issue3b: failed old block deleted a newer same-field draft");

    reset();
    const oldSuccessDraft = draft("old", 1);
    inputDraftsForDocument("doc-1").set(oldSuccessDraft.draft_id, oldSuccessDraft);
    persisted.set(oldSuccessDraft.draft_id, createInputDraftRecord(oldSuccessDraft));
    blockedSaveDelayMs = 40;
    const succeedingBlock = blockInputDraft(oldSuccessDraft);
    await new Promise((resolve) => setTimeout(resolve, 10));
    const newerAfterSuccess = draft("newer", 2);
    inputDraftsForDocument("doc-1").set(newerAfterSuccess.draft_id, newerAfterSuccess);
    await localStore.saveInputDraft(newerAfterSuccess);
    await succeedingBlock;
    blockedSaveDelayMs = 0;
    inputDraftsByDocument = new Map();
    blockedInputDraftIds = new Set();
    await loadInputDraftMap("doc-1");
    const restoredAfterSuccessRace = inputDraftsForDocument("doc-1").get(oldSuccessDraft.draft_id);
    results.issue3c = {
        restoredValue: restoredAfterSuccessRace?.value ?? null,
        restoredVersion: restoredAfterSuccessRace?.version ?? null,
        restoredBlocked: restoredAfterSuccessRace?.blocked === true
    };
    check(restoredAfterSuccessRace?.value === "newer" && restoredAfterSuccessRace?.version === 2
        && restoredAfterSuccessRace?.blocked !== true,
        "issue3c: delayed old block overwrote a newer same-field draft");

    reset();
    values.set(key, "{not-json");
    const corruptDraft = draft("keep-in-memory", 1);
    persisted.set(corruptDraft.draft_id, createInputDraftRecord(corruptDraft));
    failBlockedSave = true;
    failBlockedClear = true;
    const corruptLoadResult = await loadInputDraftMap("doc-1");
    failBlockedSave = false;
    failBlockedClear = false;
    results.issue3f = {
        loadResult: corruptLoadResult,
        memorySize: inputDraftsForDocument("doc-1").size,
        memoryValue: inputDraftsForDocument("doc-1").get(corruptDraft.draft_id)?.value ?? null,
        blocked: blockedInputDraftIds.has(corruptDraft.draft_id)
    };
    check(corruptLoadResult === false && results.issue3f.memorySize === 1
        && results.issue3f.memoryValue === "keep-in-memory" && results.issue3f.blocked,
        "issue3f: corrupt metadata cleanup discarded a draft that could not be persisted blocked");

    reset();
    const concurrentV1 = draft("v1", 1);
    persisted.set(concurrentV1.draft_id, createInputDraftRecord(concurrentV1));
    const snapshotV2 = draft("v2", 2);
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [snapshotV2] }
    }));
    afterLoadDrafts = async () => {
        const concurrentV3 = draft("v3", 3);
        persisted.set(concurrentV3.draft_id, createInputDraftRecord(concurrentV3));
    };
    await loadInputDraftMap("doc-1");
    afterLoadDrafts = null;
    const storedAfterConcurrentUpgrade = persisted.get(concurrentV1.draft_id);
    const memoryAfterConcurrentUpgrade = inputDraftsForDocument("doc-1").get(concurrentV1.draft_id);
    results.issue3g = {
        storedValue: storedAfterConcurrentUpgrade?.value ?? null,
        storedVersion: storedAfterConcurrentUpgrade?.version ?? null,
        memoryValue: memoryAfterConcurrentUpgrade?.value ?? null,
        memoryVersion: memoryAfterConcurrentUpgrade?.version ?? null
    };
    check(storedAfterConcurrentUpgrade?.value === "v3" && storedAfterConcurrentUpgrade?.version === 3
        && memoryAfterConcurrentUpgrade?.value === "v3" && memoryAfterConcurrentUpgrade?.version === 3,
        "issue3g: snapshot write-back overwrote a concurrent newer IndexedDB version");

    reset();
    const floorV1 = draft("db-v1", 1);
    persisted.set(floorV1.draft_id, createInputDraftRecord(floorV1));
    const floorSnapshot = draft("snapshot-v3", 3);
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [floorSnapshot] }
    }));
    failUpgrade = true;
    await loadInputDraftMap("doc-1");
    failUpgrade = false;
    const restoredAfterFailedUpgrade = inputDraftsForDocument("doc-1").get(floorV1.draft_id);
    persistInputDraft({ ...restoredAfterFailedUpgrade, value: "user-edit" }, false);
    inputDraftsByDocument = new Map();
    blockedInputDraftIds = new Set();
    await loadInputDraftMap("doc-1");
    const finalAfterFloor = persisted.get(floorV1.draft_id);
    const finalMemoryAfterFloor = inputDraftsForDocument("doc-1").get(floorV1.draft_id);
    results.issue3h = {
        restoredAfterFailedUpgrade: {
            value: restoredAfterFailedUpgrade?.value ?? null,
            version: restoredAfterFailedUpgrade?.version ?? null
        },
        finalStored: {
            value: finalAfterFloor?.value ?? null,
            version: finalAfterFloor?.version ?? null
        },
        finalMemory: {
            value: finalMemoryAfterFloor?.value ?? null,
            version: finalMemoryAfterFloor?.version ?? null
        }
    };
    check(finalAfterFloor?.value === "user-edit" && finalAfterFloor?.version === 4
        && finalMemoryAfterFloor?.value === "user-edit" && finalMemoryAfterFloor?.version === 4,
        "issue3h: failed snapshot upgrade allowed a later edit to reuse an older version");

    reset();
    values.set(key, "{not-json");
    const corruptConcurrentV1 = draft("v1", 1);
    persisted.set(corruptConcurrentV1.draft_id, createInputDraftRecord(corruptConcurrentV1));
    afterLoadDrafts = async () => {
        const corruptConcurrentV2 = draft("concurrent-v2", 2);
        persisted.set(corruptConcurrentV2.draft_id, createInputDraftRecord(corruptConcurrentV2));
    };
    const corruptConcurrentResult = await loadInputDraftMap("doc-1");
    afterLoadDrafts = null;
    results.issue3i = {
        loadResult: corruptConcurrentResult,
        memorySize: inputDraftsForDocument("doc-1").size,
        memoryValue: inputDraftsForDocument("doc-1").get(corruptConcurrentV1.draft_id)?.value ?? null,
        blocked: blockedInputDraftIds.has(corruptConcurrentV1.draft_id)
    };
    check(corruptConcurrentResult === false && results.issue3i.memorySize === 1 && results.issue3i.blocked,
        "issue3i: corrupt metadata reported success while a concurrent newer draft stayed unblocked");

    reset();
    const staleMemoryV1 = draft("memory-v1", 1);
    const staleDbV3 = draft("db-v3", 3);
    inputDraftsForDocument("doc-1").set(staleMemoryV1.draft_id, staleMemoryV1);
    persisted.set(staleMemoryV1.draft_id, createInputDraftRecord(staleDbV3));
    const staleSaveResult = await blockInputDraft(staleMemoryV1);
    persistInputDraft({ ...staleMemoryV1, value: "edit-after-save-stale" }, false);
    const storedAfterSaveStaleEdit = persisted.get(staleMemoryV1.draft_id);
    results.issue3j = {
        blockResult: staleSaveResult,
        storedValue: storedAfterSaveStaleEdit?.value ?? null,
        storedVersion: storedAfterSaveStaleEdit?.version ?? null
    };
    check(staleSaveResult === false && storedAfterSaveStaleEdit?.value === "edit-after-save-stale"
        && storedAfterSaveStaleEdit?.version === 4,
        "issue3j: edit after save-stale reused a version lower than the concurrent database draft");

    reset();
    const staleClearMemoryV1 = draft("memory-v1", 1);
    const staleClearDbV3 = draft("db-v3", 3);
    inputDraftsForDocument("doc-1").set(staleClearMemoryV1.draft_id, staleClearMemoryV1);
    persisted.set(staleClearMemoryV1.draft_id, createInputDraftRecord(staleClearDbV3));
    failBlockedSave = true;
    const staleClearResult = await blockInputDraft(staleClearMemoryV1);
    failBlockedSave = false;
    persistInputDraft({ ...staleClearMemoryV1, value: "edit-after-clear-stale" }, false);
    const storedAfterClearStaleEdit = persisted.get(staleClearMemoryV1.draft_id);
    results.issue3k = {
        blockResult: staleClearResult,
        storedValue: storedAfterClearStaleEdit?.value ?? null,
        storedVersion: storedAfterClearStaleEdit?.version ?? null
    };
    check(staleClearResult === false && storedAfterClearStaleEdit?.value === "edit-after-clear-stale"
        && storedAfterClearStaleEdit?.version === 4,
        "issue3k: edit after clear-stale reused a version lower than the concurrent database draft");

    reset();
    const olderForFailure = draft("older", 1);
    persisted.set(olderForFailure.draft_id, createInputDraftRecord(olderForFailure));
    const newerForFailure = draft("newer", 2);
    inputDraftsForDocument("doc-1").set(newerForFailure.draft_id, newerForFailure);
    failBlockedSave = true;
    const newerBlockResult = await blockInputDraft(newerForFailure);
    failBlockedSave = false;
    results.issue3e = {
        blockResult: newerBlockResult,
        memorySize: inputDraftsForDocument("doc-1").size,
        memoryValue: inputDraftsForDocument("doc-1").get(newerForFailure.draft_id)?.value ?? null,
        persistedSize: persisted.size,
        blocked: blockedInputDraftIds.has(newerForFailure.draft_id),
        toast: toasts.at(-1)?.[0] ?? null
    };
    check(newerBlockResult === false && results.issue3e.memorySize === 1
        && results.issue3e.memoryValue === "newer" && results.issue3e.persistedSize === 1 && results.issue3e.blocked,
        "issue3e: fallback delete silently discarded the newer in-memory draft");

    reset();
    const olderStoredDraft = draft("older", 1);
    persisted.set(olderStoredDraft.draft_id, createInputDraftRecord(olderStoredDraft));
    const newerSnapshotDraft = draft("newer", 2);
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [newerSnapshotDraft] }
    }));
    await loadInputDraftMap("doc-1");
    const restoredNewer = inputDraftsForDocument("doc-1").get(olderStoredDraft.draft_id);
    await blockInputDraft(restoredNewer);
    inputDraftsByDocument = new Map();
    blockedInputDraftIds = new Set();
    await loadInputDraftMap("doc-1");
    const storedAfterOlderDbBlock = persisted.get(olderStoredDraft.draft_id);
    results.issue3d = {
        storedValue: storedAfterOlderDbBlock?.value ?? null,
        storedVersion: storedAfterOlderDbBlock?.version ?? null,
        storedBlocked: storedAfterOlderDbBlock?.blocked === true
    };
    check(storedAfterOlderDbBlock?.value === "newer" && storedAfterOlderDbBlock?.version === 2
        && storedAfterOlderDbBlock?.blocked === true,
        "issue3d: older IndexedDB version made blocked persistence report false success");

    reset();
    const oldSnapshot = draft("same-value", 1);
    values.set(key, JSON.stringify({ "event-1": { document_id: "doc-1", drafts: [oldSnapshot] } }));
    const newerSameMs = draft("same-value", 2);
    const storedNewer = createInputDraftRecord(newerSameMs);
    persisted.set(storedNewer.draft_id, structuredClone(storedNewer));
    await loadInputDraftMap("doc-1");
    const restoredVersion = inputDraftsForDocument("doc-1").get(oldSnapshot.draft_id)?.version ?? null;
    const clearedNewer = await clearInputDraftSnapshots([oldSnapshot]);
    results.issue4 = { storedVersion: storedNewer.version ?? null, restoredVersion, clearedNewer, remainingRecords: persisted.size };
    check(persisted.has(oldSnapshot.draft_id) && !clearedNewer, "issue4: newer same-ms draft was cleared by the old snapshot");

    return { results, failures };
})()
`;

test("input draft fail-closed guards queued sync, persistence failure, and version isolation", async () => {
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenarios,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    const { results, failures } = JSON.parse(JSON.stringify(result));
    assert.deepEqual(failures, [], JSON.stringify(results, null, 2));
    assert.deepEqual(results.issue2.sentAfterBlocked, []);
    assert.equal(results.issue2.blocked, true);
    assert.deepEqual(results.issue2b.sentAfterBlocked, []);
    assert.equal(results.issue3.restoredMapSize, 0);
    assert.equal(results.issue3b.restoredValue, "newer");
    assert.equal(results.issue3b.restoredVersion, 2);
    assert.equal(results.issue3c.restoredValue, "newer");
    assert.equal(results.issue3c.restoredVersion, 2);
    assert.equal(results.issue3c.restoredBlocked, false);
    assert.equal(results.issue3d.storedValue, "newer");
    assert.equal(results.issue3d.storedVersion, 2);
    assert.equal(results.issue3d.storedBlocked, true);
    assert.equal(results.issue3e.blockResult, false);
    assert.equal(results.issue3e.memorySize, 1);
    assert.equal(results.issue3e.memoryValue, "newer");
    assert.equal(results.issue3e.persistedSize, 1);
    assert.equal(results.issue3e.blocked, true);
    assert.match(results.issue3e.toast, /较旧数据库草稿仍保留/);
    assert.doesNotMatch(results.issue3e.toast, /旧版本已清理/);
    assert.equal(results.issue3f.loadResult, false);
    assert.equal(results.issue3f.memorySize, 1);
    assert.equal(results.issue3f.memoryValue, "keep-in-memory");
    assert.equal(results.issue3f.blocked, true);
    assert.equal(results.issue3g.storedValue, "v3");
    assert.equal(results.issue3g.storedVersion, 3);
    assert.equal(results.issue3g.memoryValue, "v3");
    assert.equal(results.issue3g.memoryVersion, 3);
    assert.equal(results.issue3h.finalStored.value, "user-edit");
    assert.equal(results.issue3h.finalStored.version, 4);
    assert.equal(results.issue3h.finalMemory.value, "user-edit");
    assert.equal(results.issue3h.finalMemory.version, 4);
    assert.equal(results.issue3i.loadResult, false);
    assert.equal(results.issue3i.memorySize, 1);
    assert.equal(results.issue3i.blocked, true);
    assert.equal(results.issue3j.blockResult, false);
    assert.equal(results.issue3j.storedValue, "edit-after-save-stale");
    assert.equal(results.issue3j.storedVersion, 4);
    assert.equal(results.issue3k.blockResult, false);
    assert.equal(results.issue3k.storedValue, "edit-after-clear-stale");
    assert.equal(results.issue3k.storedVersion, 4);
    assert.equal(results.issue4.storedVersion, 2);
    assert.equal(results.issue4.restoredVersion, 2);
    assert.equal(Boolean(results.issue4.clearedNewer), false);
});

test("confirmed backfill cleanup failure retains association and blocks the old draft", async () => {
    const scenario = `
(async () => {
    const key = backfillDraftMetadataKey("doc-1");
    const draft = (value, version = 1) => ({
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value,
        version,
        updated_at: "2026-01-01T00:00:00.000Z"
    });
    const oldDraft = draft("old", 1);
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord(oldDraft));
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [oldDraft] }
    }));
    clearInputDraftIfUnchanged = async () => false;
    await clearInputDraftsForSyncedEvents("doc-1", [{ event_id: "event-1", document_id: "doc-1" }]);
    return {
        metadata: values.get(key) || null,
        blocked: blockedInputDraftIds.has(oldDraft.draft_id),
        memoryBlocked: inputDraftsForDocument("doc-1").get(oldDraft.draft_id)?.blocked === true,
        persistedBlocked: persisted.get(oldDraft.draft_id)?.blocked === true
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.notEqual(result.metadata, null);
    assert.equal(result.blocked, true);
    assert.equal(result.persistedBlocked, true);
});

test("multi-field backfill cleanup failure blocks every old draft", async () => {
    const scenario = `
(async () => {
    const makeDraft = (field) => ({
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", field]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field,
        value: "old-" + field,
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    });
    const drafts = [makeDraft("scale_value"), makeDraft("scale_unit")];
    for (const draft of drafts) {
        inputDraftsForDocument("doc-1").set(draft.draft_id, draft);
        persisted.set(draft.draft_id, createInputDraftRecord(draft));
    }
    localStore.clearInputDraftIfVersion = async () => { throw new Error("Injected multi-field cleanup failure"); };
    let thrown = null;
    try {
        await clearInputDraftSnapshots(drafts);
    } catch (error) {
        thrown = error.message;
    }
    return {
        thrown,
        blocked: drafts.map((draft) => blockedInputDraftIds.has(draft.draft_id)),
        persistedBlocked: drafts.map((draft) => persisted.get(draft.draft_id)?.blocked === true)
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    const normalized = JSON.parse(JSON.stringify(result));
    assert.match(normalized.thrown, /Injected multi-field cleanup failure/);
    assert.deepEqual(normalized.blocked, [true, true]);
    assert.deepEqual(normalized.persistedBlocked, [true, true]);
});

test("blocked persisted backfill draft keeps its association", async () => {
    const scenario = `
(async () => {
    const key = backfillDraftMetadataKey("doc-1");
    const draft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    persisted.set(draft.draft_id, createInputDraftRecord({ ...draft, blocked: true }));
    blockedInputDraftIds.add(draft.draft_id);
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [draft] }
    }));
    await clearInputDraftsForSyncedEvents("doc-1", [{ event_id: "event-1", document_id: "doc-1" }]);
    return {
        metadata: values.get(key) || null,
        persisted: persisted.has(draft.draft_id),
        blocked: blockedInputDraftIds.has(draft.draft_id)
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.notEqual(result.metadata, null);
    assert.equal(result.persisted, true);
    assert.equal(result.blocked, true);
});

test("structurally corrupt backfill metadata fails closed", async () => {
    const scenario = `
(async () => {
    const key = backfillDraftMetadataKey("doc-1");
    const draft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    persisted.set(draft.draft_id, createInputDraftRecord(draft));
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: "not-an-array" }
    }));
    const loaded = await loadInputDraftMap("doc-1");
    return {
        loaded,
        memorySize: inputDraftsForDocument("doc-1").size,
        blocked: blockedInputDraftIds.has(draft.draft_id),
        metadata: values.get(key) || null
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.loaded, true);
    assert.equal(result.memorySize, 0);
    assert.equal(result.blocked, true);
    assert.notEqual(result.metadata, null);
});

test("backfill metadata rejects foreign documents and non-canonical draft ids", async () => {
    const scenario = `
(() => {
    const key = backfillDraftMetadataKey("doc-1");
    const foreignDraft = {
        draft_id: JSON.stringify(["doc-2", "specimen_card", "s1", "genus"]),
        document_id: "doc-2",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "foreign",
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-1", drafts: [foreignDraft] }
    }));
    const foreignSnapshot = readBackfillDraftMetadata("doc-1");
    values.set(key, JSON.stringify({
        "event-1": {
            document_id: "doc-1",
            drafts: [{ ...foreignDraft, document_id: "doc-1", draft_id: "not-a-canonical-draft-id" }]
        }
    }));
    const nonCanonicalSnapshot = readBackfillDraftMetadata("doc-1");
    values.set(key, JSON.stringify({
        "event-1": { document_id: "doc-2", drafts: [] }
    }));
    const foreignEntry = readBackfillDraftMetadata("doc-1");
    return { foreignSnapshot, nonCanonicalSnapshot, foreignEntry };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.foreignSnapshot, null);
    assert.equal(result.nonCanonicalSnapshot, null);
    assert.equal(result.foreignEntry, null);
});

test("cleanup failure plus blocked persistence failure never leaves an unblocked old draft", async () => {
    const scenario = `
(async () => {
    const draft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(draft.draft_id, draft);
    persisted.set(draft.draft_id, createInputDraftRecord(draft));
    const originalClear = localStore.clearInputDraftIfVersion;
    let clearAttempts = 0;
    localStore.clearInputDraftIfVersion = async (...args) => {
        if (clearAttempts++ === 0) throw new Error("Injected cleanup failure");
        return originalClear(...args);
    };
    failBlockedSave = true;
    let thrown = null;
    try {
        await clearInputDraftSnapshots([draft]);
    } catch (error) {
        thrown = error.message;
    }
    const stored = persisted.get(draft.draft_id);
    return {
        thrown,
        persisted: Boolean(stored),
        persistedBlocked: stored?.blocked === true,
        memoryPresent: inputDraftsForDocument("doc-1").has(draft.draft_id),
        memoryBlocked: inputDraftsForDocument("doc-1").get(draft.draft_id)?.blocked === true
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.match(result.thrown, /Injected cleanup failure|阻止状态保存失败/);
    assert.equal(result.persistedBlocked || !result.persisted, true);
    assert.equal(!result.memoryPresent || result.memoryBlocked, true);
});

test("backfill metadata rejects blank identifiers and snapshots without value", async () => {
    const scenario = `
(() => {
    const key = backfillDraftMetadataKey("doc-1");
    const base = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    const missingValue = { ...base };
    delete missingValue.value;
    const variants = [
        { ...base, aggregate_type: "   ", draft_id: JSON.stringify(["doc-1", "   ", "s1", "genus"]) },
        { ...base, aggregate_id: "   ", draft_id: JSON.stringify(["doc-1", "specimen_card", "   ", "genus"]) },
        { ...base, field: "   ", draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "   "]) },
        missingValue
    ];
    return variants.map((snapshot) => {
        values.set(key, JSON.stringify({
            "event-1": { document_id: "doc-1", drafts: [snapshot] }
        }));
        return readBackfillDraftMetadata("doc-1");
    });
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.length, 4);
    assert.ok(result.every((value) => value === null));
});

test("backfill metadata rejects missing or invalid updated_at", async () => {
    const scenario = `
(() => {
    const key = backfillDraftMetadataKey("doc-1");
    const base = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    const missing = { ...base };
    delete missing.updated_at;
    const variants = [
        missing,
        { ...base, updated_at: "   " },
        { ...base, updated_at: 123 }
    ];
    return variants.map((snapshot) => {
        values.set(key, JSON.stringify({
            "event-1": { document_id: "doc-1", drafts: [snapshot] }
        }));
        return readBackfillDraftMetadata("doc-1");
    });
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.length, 3);
    assert.ok(result.every((value) => value === null));
});

test("strict cleanup failure never overwrites a newer persisted draft", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord({
        ...oldDraft,
        value: "newer",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    }));
    localStore.clearInputDraftIfVersion = async () => { throw new Error("Injected cleanup failure"); };
    let thrown = null;
    try {
        await clearInputDraftSnapshots([{ ...oldDraft }]);
    } catch (error) {
        thrown = error.message;
    }
    const stored = persisted.get(oldDraft.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        thrown,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        storedBlocked: stored?.blocked === true,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        warned: statuses.some(([message]) => String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.match(result.thrown, /Injected cleanup failure/);
    assert.equal(result.storedValue, "newer");
    assert.equal(result.storedVersion, 2);
    assert.equal(result.storedBlocked, false);
    assert.equal(result.memoryValue, "newer");
    assert.equal(result.memoryVersion, 2);
    assert.equal(result.warned, true);
});

test("field discard cleanup failure never overwrites a newer persisted draft", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord({
        ...oldDraft,
        value: "newer",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    }));
    localStore.clearInputDraftIfVersion = async () => { throw new Error("Injected cleanup failure"); };
    let thrown = null;
    try {
        await discardInputDraftsForFields("doc-1", "s1", ["genus"]);
    } catch (error) {
        thrown = error.message;
    }
    const stored = persisted.get(oldDraft.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        thrown,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        storedBlocked: stored?.blocked === true,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        warned: statuses.some(([message]) => String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.match(result.thrown, /Injected cleanup failure/);
    assert.equal(result.storedValue, "newer");
    assert.equal(result.storedVersion, 2);
    assert.equal(result.storedBlocked, false);
    assert.equal(result.memoryValue, "newer");
    assert.equal(result.memoryVersion, 2);
    assert.equal(result.warned, true);
});

test("strict cleanup preserves a newer persisted draft when deletion succeeds", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord({
        ...oldDraft,
        value: "newer",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    }));
    const cleared = await clearInputDraftIfUnchanged(oldDraft, { strict: true });
    const stored = persisted.get(oldDraft.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        cleared,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        storedBlocked: stored?.blocked === true,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        memoryBlocked: memory?.blocked === true,
        warned: statuses.some(([message]) => String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.cleared, false);
    assert.equal(result.storedValue, "newer");
    assert.equal(result.storedVersion, 2);
    assert.equal(result.storedBlocked, false);
    assert.equal(result.memoryValue, "newer");
    assert.equal(result.memoryVersion, 2);
    assert.equal(result.memoryBlocked, true);
    assert.equal(result.warned, true);
});

test("strict cleanup never restores an older in-memory replacement over a newer persisted draft", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord(oldDraft));
    afterClear = async () => {
        const memoryV2 = {
            ...oldDraft,
            value: "memory-v2",
            version: 2,
            updated_at: "2026-01-01T00:00:01.000Z"
        };
        inputDraftsForDocument("doc-1").set(memoryV2.draft_id, memoryV2);
        persisted.set(memoryV2.draft_id, createInputDraftRecord({
            ...memoryV2,
            value: "db-v3",
            version: 3,
            updated_at: "2026-01-01T00:00:02.000Z"
        }));
    };
    const cleared = await clearInputDraftIfUnchanged(oldDraft, { strict: true });
    const stored = persisted.get(oldDraft.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        cleared,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        warned: statuses.some(([message]) => String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.cleared, false);
    assert.equal(result.storedValue, "db-v3");
    assert.equal(result.storedVersion, 3);
    assert.equal(result.memoryValue, "memory-v2");
    assert.equal(result.memoryVersion, 2);
    assert.equal(result.warned, true);
});

test("field discard preserves a newer persisted draft and reports the conflict", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    persisted.set(oldDraft.draft_id, createInputDraftRecord({
        ...oldDraft,
        value: "newer",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    }));
    let thrown = null;
    try {
        await discardInputDraftsForFields("doc-1", "s1", ["genus"]);
    } catch (error) {
        thrown = error.message;
    }
    const stored = persisted.get(oldDraft.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        thrown,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        storedBlocked: stored?.blocked === true,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        memoryBlocked: memory?.blocked === true,
        warned: statuses.some(([message]) => String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.match(result.thrown, /较新|变更|未清理/);
    assert.equal(result.storedValue, "newer");
    assert.equal(result.storedVersion, 2);
    assert.equal(result.storedBlocked, false);
    assert.equal(result.memoryValue, "newer");
    assert.equal(result.memoryVersion, 2);
    assert.equal(result.memoryBlocked, true);
    assert.equal(result.warned, true);
});

test("cleanup fails closed when the persisted draft version is older", async () => {
    const scenario = `
(async () => {
    const memoryV2 = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "memory-v2",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    };
    inputDraftsForDocument("doc-1").set(memoryV2.draft_id, memoryV2);
    persisted.set(memoryV2.draft_id, createInputDraftRecord({
        ...memoryV2,
        value: "db-v1",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    }));
    const cleared = await clearInputDraftIfUnchanged(memoryV2, { strict: true });
    const stored = persisted.get(memoryV2.draft_id);
    const memory = inputDraftsForDocument("doc-1").get(memoryV2.draft_id);
    return {
        cleared,
        storedValue: stored?.value,
        storedVersion: stored?.version,
        storedBlocked: stored?.blocked === true,
        memoryPresent: Boolean(memory),
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        memoryBlocked: memory?.blocked === true,
        warned: statuses.some(([message]) => String(message).includes("版本较旧") || String(message).includes("较新输入草稿"))
            || toasts.some(([message]) => String(message).includes("版本较旧") || String(message).includes("较新输入草稿"))
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.cleared, false);
    assert.equal(result.storedValue, "memory-v2");
    assert.equal(result.storedVersion, 2);
    assert.equal(result.storedBlocked, true);
    assert.ok(!result.memoryPresent || (result.memoryValue === "memory-v2" && result.memoryVersion === 2 && result.memoryBlocked));
    assert.equal(result.warned, true);
});

test("stale cleanup keeps the blocked set consistent when memory changes before return", async () => {
    const scenario = `
(async () => {
    const oldDraft = {
        draft_id: JSON.stringify(["doc-1", "specimen_card", "s1", "genus"]),
        document_id: "doc-1",
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "old",
        version: 1,
        updated_at: "2026-01-01T00:00:00.000Z"
    };
    inputDraftsForDocument("doc-1").set(oldDraft.draft_id, oldDraft);
    const dbV2 = createInputDraftRecord({
        ...oldDraft,
        value: "db-v2",
        version: 2,
        updated_at: "2026-01-01T00:00:01.000Z"
    });
    persisted.set(oldDraft.draft_id, dbV2);
    localStore.clearInputDraftIfVersion = async () => {
        const memoryV3 = {
            ...oldDraft,
            value: "memory-v3",
            version: 3,
            updated_at: "2026-01-01T00:00:02.000Z"
        };
        inputDraftsForDocument("doc-1").set(memoryV3.draft_id, memoryV3);
        return { status: "stale", version: 2, draft: structuredClone(dbV2) };
    };
    const cleared = await clearInputDraftIfUnchanged(oldDraft, { strict: true });
    const memory = inputDraftsForDocument("doc-1").get(oldDraft.draft_id);
    return {
        cleared,
        memoryValue: memory?.value,
        memoryVersion: memory?.version,
        memoryBlocked: memory?.blocked === true,
        blockedSetHasId: blockedInputDraftIds.has(oldDraft.draft_id),
        timerScheduled: inputDraftTimers.has(oldDraft.draft_id)
    };
})()
`;
    const result = await vm.runInNewContext(
        harness + "\n" + appFunctions + "\n" + localStateFunctions + "\n" + scenario,
        { console, setTimeout, clearTimeout, structuredClone },
        { timeout: 5000 }
    );
    assert.equal(result.cleared, false);
    assert.equal(result.memoryValue, "memory-v3");
    assert.equal(result.memoryVersion, 3);
    assert.equal(result.memoryBlocked, true);
    assert.equal(result.blockedSetHasId, true);
    assert.equal(result.timerScheduled, false);
});
