import path from "node:path";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";
const SHARED_CONTEXT_ID = "ctx-shared";

async function uploadPdf(request) {
    const buffer = await readFile(samplePdf);
    const response = await request.post("/annotations/documents", {
        multipart: { file: { name: "feng2007.pdf", mimeType: "application/pdf", buffer } }
    });
    const text = await response.text();
    expect(response.ok(), `PDF upload failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text).document_id;
}

async function appendEvent(request, documentId, event) {
    const response = await request.post("/annotations/events", { data: event });
    const text = await response.text();
    expect(response.ok(), `Annotation event failed: ${response.status()} ${text}`).toBeTruthy();
    const payload = JSON.parse(text);
    expect(payload.ok, `Annotation event rejected: ${text}`).toBeTruthy();
    return payload.revision;
}

async function seedDocument(request, { linkContext = true, snapshot = true } = {}) {
    const documentId = await uploadPdf(request);
    let revision = 0;
    const append = async (aggregateType, aggregateId, payload) => {
        revision = await appendEvent(request, documentId, {
            event_id: `seed-${randomUUID()}`,
            document_id: documentId,
            aggregate_type: aggregateType,
            aggregate_id: aggregateId,
            operation: "create",
            payload,
            base_revision: revision,
            timestamp: new Date().toISOString()
        });
    };
    await append("geo_context", SHARED_CONTEXT_ID, {
        id: SHARED_CONTEXT_ID,
        formation: "Example Formation",
        sample: "S7"
    });
    await append("region", "r1", {
        page_id: "p1",
        geometry_type: "rectangle",
        geometry_json: { type: "rectangle", x: 0.1, y: 0.2, width: 0.15, height: 0.2 },
        normalized_bbox: [0.1, 0.2, 0.25, 0.4],
        pdf_bbox: [10, 20, 30, 40]
    });
    await append("specimen_card", "s1", {
        document_id: documentId,
        page_id: "p1",
        region_id: "r1",
        figure_label: "fig. A",
        family: "Species one",
        genus: "Species one",
        species: "species",
        geo_context_id: linkContext ? SHARED_CONTEXT_ID : null,
        geo_context_snapshot: linkContext || !snapshot ? null : { sample: "S7" },
        image_verified: false,
        notes: "seeded"
    });
    await append("evidence", "evidence1", {
        specimen_id: "s1",
        source_kind: "region",
        region_id: "r1",
        data_type: "age_range",
        value_json: { start: 100, end: 90 }
    });
    return { documentId, revision };
}

async function openDocument(page, documentId) {
    await page.addInitScript(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentId });
    await page.goto("/web/annotation.html");
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
}

async function openDocumentViaSession(page, documentId) {
    await page.goto("/web/annotation.html");
    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentId });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
}

async function replaceAbortEventRoute(page, abortEvents, handler) {
    await page.route("**/annotations/events", handler);
    await page.unroute("**/annotations/events", abortEvents);
}

async function readQueuedEvents(page) {
    return page.evaluate(() => new Promise((resolve, reject) => {
        const request = indexedDB.open("rlpe-annotation-drafts", 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains("events")) db.createObjectStore("events", { keyPath: "event_id" });
        };
        request.onerror = () => reject(request.error || new Error("Unable to open event queue"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction("events", "readonly");
            const getAll = transaction.objectStore("events").getAll();
            getAll.onsuccess = () => resolve(getAll.result || []);
            getAll.onerror = () => reject(getAll.error || new Error("Unable to read event queue"));
            transaction.oncomplete = () => db.close();
        };
    }));
}

async function seedOrderedDocuments(request) {
    let documentA;
    let documentC;
    do {
        documentA = await seedDocument(request);
        documentC = await seedDocument(request);
    } while (documentA.documentId >= documentC.documentId);
    return { documentA, documentC };
}

async function readServerState(request, documentId) {
    const response = await request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    const text = await response.text();
    expect(response.ok(), `Annotation state read failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text);
}

async function readInputDrafts(page, documentId) {
    return page.evaluate((id) => new Promise((resolve, reject) => {
        const request = indexedDB.open("rlpe-annotation-input-drafts", 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains("drafts")) db.createObjectStore("drafts", { keyPath: "draft_id" });
        };
        request.onerror = () => reject(request.error || new Error("Unable to open input drafts"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction("drafts", "readonly");
            const getAll = transaction.objectStore("drafts").getAll();
            getAll.onsuccess = () => resolve((getAll.result || []).filter((draft) => draft.document_id === id));
            getAll.onerror = () => reject(getAll.error || new Error("Unable to read input drafts"));
            transaction.oncomplete = () => db.close();
        };
    }), documentId);
}

async function readCachedState(page, documentId) {
    return page.evaluate((id) => {
        const value = localStorage.getItem(`rlpe.annotationState.${id}`);
        return value ? JSON.parse(value) : null;
    }, documentId);
}

test("input draft survives immediate refresh and syncs after the 800ms debounce", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const value = "Draft before refresh";
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);

    await page.getByLabel("属", { exact: true }).fill(value);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === value);
    }).toBe(true);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue(value);
    await page.unroute("**/annotations/events", abortEvents);

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe(value);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);

    await page.reload();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue(value);
});

test("800ms background retry confirms revision and cache before refresh", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const value = "Background retry species";
    let attempts = 0;
    await page.route("**/annotations/events", async (route) => {
        attempts += 1;
        if (attempts === 1) {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const input = page.getByLabel("属", { exact: true });
    await input.fill(value);
    await input.press("Tab");
    await expect.poll(() => attempts).toBeGreaterThanOrEqual(2);
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe(value);
    await expect.poll(async () => {
        const cached = await readCachedState(page, documentId);
        return cached?.specimen_cards?.s1?.genus;
    }).toBe(value);

    await page.reload();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue(value);
});

test("permanent rejection restores confirmed display and keeps diagnostic on empty flush", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    await page.route("**/annotations/events", async (route) => {
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "injected_permanent_rejection" })
        });
    });

    const input = page.getByLabel("属", { exact: true });
    await input.fill("Rejected optimistic species");
    await input.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/拒绝|rejected/i);
    await expect(input).toHaveValue("Species one");
    expect((await readServerState(request, documentId)).specimen_cards.s1.genus).toBe("Species one");
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.genus).toBe("Species one");
    const rejectedDrafts = await readInputDrafts(page, documentId);
    const rejectedDraft = rejectedDrafts.find((draft) => draft.value === "Rejected optimistic species");
    expect(rejectedDraft).toBeTruthy();
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.value === "Rejected optimistic species" && draft.blocked === true);
    }).toBe(true);
    const blockedDraft = (await readInputDrafts(page, documentId))
        .find((draft) => draft.value === "Rejected optimistic species");
    expect(blockedDraft.updated_at).toBe(rejectedDraft.updated_at);

    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect(page.locator("#save-status")).toContainText(/拒绝|rejected/i);

    const eventsAfterReload = [];
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events") {
            eventsAfterReload.push(request.postDataJSON());
        }
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(input).toHaveValue("Species one");
    await page.waitForTimeout(1100);
    expect(eventsAfterReload).toEqual([]);
    expect((await readInputDrafts(page, documentId)).some((draft) => (
        draft.value === "Rejected optimistic species" && draft.blocked === true
    ))).toBe(true);
});

test("blocked input draft persistence failure isolates the stale draft", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    await page.route("**/annotations/events", async (route) => {
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "injected_permanent_rejection" })
        });
    });
    await page.evaluate(() => {
        const originalPut = IDBObjectStore.prototype.put;
        IDBObjectStore.prototype.put = function (value) {
            if (value?.blocked === true) {
                throw new DOMException("Injected blocked draft persistence failure", "QuotaExceededError");
            }
            return originalPut.apply(this, arguments);
        };
    });

    const input = page.getByLabel("属", { exact: true });
    await input.fill("Rejected with persistence failure");
    await input.press("Tab");
    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect.poll(async () => (await readInputDrafts(page, documentId)).some((draft) =>
        draft.value === "Rejected with persistence failure")).toBe(false);
});

test("selected specimen inspector shows related evidence reference errors", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    const state = await readServerState(request, documentId);
    state.evidence.evidence1.region_id = "missing-region";
    state.evidence.evidence2 = {
        id: "evidence2",
        specimen_id: "s1",
        source_kind: "text",
        text_anchor_id: "missing-anchor",
        data_type: "occurrence",
        value_json: "invalid reference"
    };
    await page.route(`**/annotations/documents/${encodeURIComponent(documentId)}`, async (route) => {
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(state) });
    });

    await openDocument(page, documentId);

    const validation = page.locator("#specimen-validation");
    await expect(validation).toBeVisible();
    await expect(validation).toContainText("dangling_region");
    await expect(validation).toContainText("dangling_text_anchor");
});


test("offline queued draft is not cleared by a same-value input", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    await page.route("**/annotations/events", (route) => route.abort("internetdisconnected"));
    const input = page.getByLabel("属", { exact: true });
    const value = "Offline same value";
    await input.fill(value);
    await input.press("Tab");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === value);
    }).toBe(true);

    await input.evaluate((element) => element.dispatchEvent(new Event("input", { bubbles: true })));
    await page.waitForTimeout(900);

    const drafts = await readInputDrafts(page, documentId);
    expect(drafts.some((draft) => draft.field === "genus" && draft.value === value)).toBe(true);
});

test("legacy linked GeoContext edit requires confirmation and writes a specimen snapshot", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);

    await page.getByLabel("样本号", { exact: true }).fill("S8");
    const firstDialog = page.getByRole("dialog", { name: "编辑旧共享地质数据", exact: true });
    await expect(firstDialog).toBeVisible();
    await firstDialog.getByRole("button", { name: "取消", exact: true }).click();
    await expect(page.getByLabel("样本号", { exact: true })).toHaveValue("S7");
    await expect.poll(async () => (await readServerState(request, documentId)).geo_contexts[SHARED_CONTEXT_ID]?.sample).toBe("S7");
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    const cachedAfterCancel = await readCachedState(page, documentId);
    expect(cachedAfterCancel?.specimen_cards?.s1?.geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(cachedAfterCancel?.specimen_cards?.s1?.geo_context_snapshot).toBeNull();
    expect(cachedAfterCancel?.geo_contexts?.[SHARED_CONTEXT_ID]?.sample).toBe("S7");

    await page.getByLabel("样本号", { exact: true }).fill("S8");
    const secondDialog = page.getByRole("dialog", { name: "编辑旧共享地质数据", exact: true });
    await expect(secondDialog).toBeVisible();
    await secondDialog.getByRole("button", { name: "继续编辑", exact: true }).click();
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return [
            state.specimen_cards.s1?.geo_context_id,
            state.specimen_cards.s1?.geo_context_snapshot?.sample,
            state.geo_contexts[SHARED_CONTEXT_ID]?.sample
        ];
    }).toEqual([null, "S8", "S7"]);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText("已保存");
    await expect(page.locator("#save-status")).not.toContainText(/保存失败|拒绝/);
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.geo_context_snapshot?.sample).toBe("S8");
});

test("independent GeoContext input draft uses the specimen snapshot field", async ({ page, request }) => {
    const consoleErrors = [];
    page.on("console", (message) => {
        if (message.type() === "error" && !message.text().includes("frame-ancestors")) consoleErrors.push(message.text());
    });
    const { documentId } = await seedDocument(request, { linkContext: false });
    await openDocument(page, documentId);
    await page.route("**/annotations/events", (route) => route.abort("internetdisconnected"));

    await page.getByLabel("样本号", { exact: true }).fill("S9");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.aggregate_type === "specimen_card"
            && draft.aggregate_id === "s1"
            && draft.field === "geo_context_snapshot.sample"
            && draft.value === "S9");
    }).toBe(true);

    await page.unroute("**/annotations/events");
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.geo_context_snapshot?.sample;
    }).toBe("S9");
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText("已保存");
    await expect(page.locator("#save-status")).not.toContainText(/保存失败|拒绝/);
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.geo_context_snapshot?.sample).toBe("S9");
    expect(consoleErrors).toEqual([]);
});

test("geo edits store a specimen snapshot without creating a GeoContext", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { linkContext: false, snapshot: false });
    await openDocument(page, documentId);

    await page.getByLabel("样本号", { exact: true }).fill("S10");
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return [state.specimen_cards.s1?.geo_context_id, state.specimen_cards.s1?.geo_context_snapshot?.sample];
    }).toEqual([null, "S10"]);
    const state = await readServerState(request, documentId);
    expect(Object.keys(state.geo_contexts)).toEqual([SHARED_CONTEXT_ID]);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText("已保存");
    expect((await readCachedState(page, documentId))?.specimen_cards?.s1?.geo_context_snapshot?.sample).toBe("S10");
});


test("syncing one field clears only that field draft and keeps the other field draft", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const normalizedValue = "First field synced";
    const verbatimValue = "Second field still draft";
    let verbatimAttempts = 0;
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && Object.hasOwn(event.payload, "family")) {
            verbatimAttempts += 1;
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    await page.getByLabel("属", { exact: true }).fill(normalizedValue);
    await page.getByLabel("科", { exact: true }).fill(verbatimValue);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === normalizedValue)
            && drafts.some((draft) => draft.field === "family" && draft.value === verbatimValue);
    }).toBe(true);

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe(normalizedValue);
    await expect.poll(() => verbatimAttempts).toBeGreaterThanOrEqual(1);

    const draftsAfterFirstSync = await readInputDrafts(page, documentId);
    expect(draftsAfterFirstSync.map((draft) => draft.field).sort()).toEqual(["family"]);
    expect(draftsAfterFirstSync[0].value).toBe(verbatimValue);
    expect((await readServerState(request, documentId)).specimen_cards.s1.family).toBe("Species one");

    await page.unroute("**/annotations/events");
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.family;
    }).toBe(verbatimValue);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
});


test("background permanent rejection restores older confirmed cache and marks stale", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const input = page.getByLabel("属", { exact: true });
    await input.fill("Rejected background species");
    await input.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步/);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Rejected background species");
    }).toBe(true);

    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "injected_background_rejection" })
        });
    });
    await page.route(`**/annotations/documents/${encodeURIComponent(documentId)}`, (route) => route.abort("internetdisconnected"));
    await page.evaluate(() => window.dispatchEvent(new Event("online")));

    await expect(page.locator("#save-status")).toContainText(/拒绝/);
    await expect(input).toHaveValue("Species one");
    const cached = await readCachedState(page, documentId);
    expect(cached?.specimen_cards?.s1?.genus).toBe("Species one");
    expect(cached?.revision).toBeLessThan(5);
    await expect(page.locator("#save-status")).toContainText(/刷新核对/);
});

test("permanent rejection without confirmed snapshot does not claim restoration", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const input = page.getByLabel("属", { exact: true });
    await input.fill("Rejected without snapshot");
    await input.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步/);
    await page.evaluate((id) => localStorage.removeItem(`rlpe.annotationState.${id}`), documentId);

    let attempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        attempts += 1;
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "injected_missing_snapshot_rejection" })
        });
    });
    await page.route(`**/annotations/documents/${encodeURIComponent(documentId)}`, (route) => route.abort("internetdisconnected"));
    await page.evaluate(() => window.dispatchEvent(new Event("online")));

    await expect(page.locator("#save-status")).toContainText(/拒绝/);
    await expect(page.locator("#save-status")).not.toContainText(/已恢复/);
    await expect(page.locator("#save-status")).toContainText(/无可用确认快照|没有.*确认快照/);
    await expect(page.locator("#save-status")).toContainText(/刷新核对/);
    expect(await readCachedState(page, documentId)).toBeNull();

    await page.getByLabel("种", { exact: true }).fill("genus");
    await page.getByLabel("种", { exact: true }).press("Tab");
    await page.waitForTimeout(900);
    expect(attempts).toBe(1);
});

test("permanent rejection retaining newer local changes blocks later mutations as stale", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const normalized = page.getByLabel("属", { exact: true });
    await normalized.fill("Rejected A before newer B");
    await normalized.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步/);
    await page.evaluate((id) => localStorage.removeItem(`rlpe.annotationState.${id}`), documentId);

    let releaseStateRead;
    const stateReadGate = new Promise((resolve) => { releaseStateRead = resolve; });
    let markStateReadStarted;
    const stateReadStarted = new Promise((resolve) => { markStateReadStarted = resolve; });
    let mutationAttempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.payload?.genus === "Rejected A before newer B") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "reject_before_newer_B" })
            });
            return;
        }
        mutationAttempts += 1;
        await route.continue();
    });
    await page.route(`**/annotations/documents/${encodeURIComponent(documentId)}`, async (route) => {
        markStateReadStarted();
        await stateReadGate;
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await stateReadStarted;

    const verbatimValue = "Newer B local";
    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill(verbatimValue);
    await verbatim.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/刷新核对|revision 冲突|保存失败/);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "family" && draft.value === verbatimValue);
    }).toBe(true);
    releaseStateRead();

    const serverState = await readServerState(request, documentId);
    expect(serverState.specimen_cards.s1.family).toBe("Species one");
    await expect(page.locator("#save-status")).toContainText(/刷新核对/);
    await expect.poll(() => mutationAttempts).toBe(1);
    const species = page.getByLabel("种", { exact: true });
    await species.fill("genus");
    await species.press("Tab");
    await page.waitForTimeout(900);
    expect(mutationAttempts).toBe(1);
});


test("concurrent background flush does not clear a later event draft", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const normalizedValue = "Concurrent first event";
    const verbatimValue = "Concurrent second event";
    const normalized = page.getByLabel("属", { exact: true });
    await normalized.fill(normalizedValue);
    await normalized.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步/);

    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === normalizedValue) {
            markFirstStarted();
            await firstGate;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await firstStarted;

    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill(verbatimValue);
    await verbatim.press("Tab");
    releaseFirst();

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe(normalizedValue);
    await page.waitForTimeout(100);
    const draftsAfterSharedFlush = await readInputDrafts(page, documentId);
    expect(draftsAfterSharedFlush.some((draft) => draft.field === "family" && draft.value === verbatimValue)).toBe(true);
    expect((await readServerState(request, documentId)).specimen_cards.s1.family).toBe("Species one");

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.family;
    }).toBe(verbatimValue);
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
});

test("other document offline pending does not mark the current saved document offline", async ({ page, request }) => {
    const { documentA, documentC } = await seedOrderedDocuments(request);
    await openDocumentViaSession(page, documentA.documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    await page.getByLabel("属", { exact: true }).fill("Offline document A");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).some((event) => event.document_id === documentA.documentId)).toBe(true);

    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentC.documentId });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();

    let documentAAttempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === documentA.documentId) {
            documentAAttempts += 1;
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect.poll(() => documentAAttempts).toBeGreaterThan(0);
    await page.waitForTimeout(200);
    await expect(page.locator("#save-status")).not.toContainText(/离线|待同步/);
});

for (const failure of ["stale_revision", "permanent"]) {
    test(`document A ${failure} diagnostic does not affect document B`, async ({ page, request }) => {
        const documentA = await seedDocument(request);
        const documentB = await seedDocument(request);
        await openDocumentViaSession(page, documentA.documentId);
        const abortEvents = (route) => route.abort("internetdisconnected");
        await page.route("**/annotations/events", abortEvents);
        const inputA = page.getByLabel("属", { exact: true });
        await inputA.fill("Document A queued value");
        await inputA.press("Tab");
        await expect(page.locator("#save-status")).toContainText(/离线|待同步/);
        await expect.poll(async () => (await readQueuedEvents(page)).some((event) => event.document_id === documentA.documentId)).toBe(true);

        await page.evaluate(({ key, id }) => {
            sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
        }, { key: SESSION_DOCUMENT_KEY, id: documentB.documentId });
        await page.reload();
        await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
        await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();

        let documentAAttempts = 0;
        await replaceAbortEventRoute(page, abortEvents, async (route) => {
            const event = route.request().postDataJSON();
            if (event.document_id === documentA.documentId) {
                documentAAttempts += 1;
                await route.fulfill({
                    status: 200,
                    contentType: "application/json",
                    body: JSON.stringify({
                        ok: false,
                        revision: 99,
                        aggregate_id: event.aggregate_id,
                        error: failure === "stale_revision" ? "stale_revision" : "document_a_domain_rejection"
                    })
                });
                return;
            }
            await route.continue();
        });
        await page.evaluate(() => window.dispatchEvent(new Event("online")));
        await expect.poll(() => documentAAttempts).toBeGreaterThan(0);
        await page.waitForTimeout(100);

        const valueB = "Document B saved value";
        const inputB = page.getByLabel("属", { exact: true });
        await inputB.fill(valueB);
        await inputB.press("Tab");
        await expect.poll(async () => {
            const state = await readServerState(request, documentB.documentId);
            return state.specimen_cards.s1?.genus;
        }).toBe(valueB);
        await expect(inputB).toHaveValue(valueB);
        await expect(page.locator("#save-status")).toContainText("已保存");
        await expect(page.locator("#save-status")).not.toContainText(/revision 冲突|永久拒绝/);
        expect((await readCachedState(page, documentB.documentId))?.specimen_cards?.s1?.genus).toBe(valueB);
    });
}

test("cross-document batch marks current document rejection without caching it later", async ({ page, request }) => {
    const { documentA, documentC } = await seedOrderedDocuments(request);
    await openDocumentViaSession(page, documentA.documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    await page.getByLabel("属", { exact: true }).fill("Rejected document A");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).some((event) => event.document_id === documentA.documentId)).toBe(true);

    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentC.documentId });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    const inputC = page.getByLabel("属", { exact: true });
    await inputC.fill("Rejected current C1");
    await inputC.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    let documentAAttempts = 0;
    let documentCAttempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === documentA.documentId) {
            documentAAttempts += 1;
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_cross_document_A" })
            });
            return;
        }
        documentCAttempts += 1;
        if (event.payload?.genus === "Rejected current C1") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_cross_document_C1" })
            });
            return;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect.poll(() => documentAAttempts).toBeGreaterThan(0);
    await expect.poll(() => documentCAttempts).toBeGreaterThan(0);
    await expect(inputC).toHaveValue("Species one");
    await expect(page.locator("#save-status")).toContainText(/拒绝/);

    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill("Accepted current C2");
    await verbatim.press("Tab");
    await expect.poll(async () => {
        const state = await readServerState(request, documentC.documentId);
        return state.specimen_cards.s1?.family;
    }).toBe("Accepted current C2");
    const cached = await readCachedState(page, documentC.documentId);
    expect(cached?.specimen_cards?.s1?.genus).toBe("Species one");
    expect(cached?.specimen_cards?.s1?.family).toBe("Accepted current C2");
    await expect(page.locator("#save-status")).toContainText("已保存");
});

test("cross-document batch confirms current document synced records", async ({ page, request }) => {
    const { documentA, documentC } = await seedOrderedDocuments(request);
    await openDocumentViaSession(page, documentA.documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    await page.getByLabel("属", { exact: true }).fill("Rejected document A primary");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).some((event) => event.document_id === documentA.documentId)).toBe(true);

    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentC.documentId });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    const inputC = page.getByLabel("属", { exact: true });
    await inputC.fill("Confirmed current C batch");
    await inputC.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    let documentAAttempts = 0;
    let documentCAttempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === documentA.documentId) {
            documentAAttempts += 1;
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_A_primary" })
            });
            return;
        }
        documentCAttempts += 1;
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect.poll(() => documentAAttempts).toBeGreaterThan(0);
    await expect.poll(() => documentCAttempts).toBeGreaterThan(0);
    await expect.poll(async () => {
        const state = await readServerState(request, documentC.documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Confirmed current C batch");
    await expect.poll(async () => {
        const cached = await readCachedState(page, documentC.documentId);
        return cached?.specimen_cards?.s1?.genus;
    }).toBe("Confirmed current C batch");
    await expect(inputC).toHaveValue("Confirmed current C batch");
    await expect(page.locator("#save-status")).toContainText("已保存");
});

test("permanent rejection followed by a newer mutation keeps the new draft local and stale", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const normalized = page.getByLabel("属", { exact: true });
    await normalized.fill("Rejected A value");
    await normalized.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步/);

    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.payload?.genus === "Rejected A value") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_A" })
            });
            return;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect(page.locator("#save-status")).toContainText(/拒绝/);
    await expect(normalized).toHaveValue("Species one");

    const verbatimValue = "Local B value";
    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill(verbatimValue);
    await verbatim.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/刷新核对|revision 冲突|保存失败/);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "family" && draft.value === verbatimValue);
    }).toBe(true);

    const serverState = await readServerState(request, documentId);
    expect(serverState.specimen_cards.s1.family).toBe("Species one");
    const cached = await readCachedState(page, documentId);
    expect(cached?.specimen_cards?.s1?.genus).toBe("Species one");
    expect(cached?.specimen_cards?.s1?.family).toBe("Species one");
    await expect(normalized).toHaveValue("Species one");
    await expect(verbatim).toHaveValue(verbatimValue);
    await expect(page.locator("#save-status")).not.toContainText("已保存");
});


test("same batch rejected A does not roll back confirmed B", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const verbatimValue = "Confirmed same-batch B";
    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill(verbatimValue);
    await verbatim.press("Tab");
    const normalized = page.getByLabel("属", { exact: true });
    await normalized.fill("Rejected same-batch A");
    await normalized.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.payload?.genus === "Rejected same-batch A") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_same_batch_A" })
            });
            return;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.family;
    }).toBe(verbatimValue);
    await expect(verbatim).toHaveValue(verbatimValue);
    await expect(normalized).toHaveValue("Species one");
    await expect.poll(async () => {
        const cached = await readCachedState(page, documentId);
        return cached?.specimen_cards?.s1?.family;
    }).toBe(verbatimValue);
    const cached = await readCachedState(page, documentId);
    expect(cached?.specimen_cards?.s1?.genus).toBe("Species one");
    await expect(page.locator("#save-status")).toContainText("拒绝");
    await expect(page.locator("#save-status")).not.toContainText(/仍需核对|待同步/);
});

test("current document stale in a multi-document diagnostic chain blocks later mutations", async ({ page, request }) => {
    const { documentA, documentC } = await seedOrderedDocuments(request);
    await openDocumentViaSession(page, documentA.documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    await page.getByLabel("属", { exact: true }).fill("Stale document A");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).some((event) => event.document_id === documentA.documentId)).toBe(true);

    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "feng2007.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentC.documentId });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await page.getByLabel("属", { exact: true }).fill("Stale current C");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    let documentAAttempts = 0;
    let documentCAttempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === documentA.documentId) {
            documentAAttempts += 1;
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 99, aggregate_id: event.aggregate_id, error: "stale_revision" })
            });
            return;
        }
        documentCAttempts += 1;
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 88, aggregate_id: event.aggregate_id, error: "stale_revision" })
        });
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect.poll(() => documentAAttempts).toBeGreaterThan(0);
    await expect.poll(() => documentCAttempts).toBeGreaterThan(0);
    await expect(page.locator("#save-status")).toContainText(/revision 冲突/);

    const attemptsBeforeLaterMutation = documentCAttempts;
    await page.getByLabel("科", { exact: true }).fill("Blocked later C");
    await page.getByLabel("科", { exact: true }).press("Tab");
    await page.waitForTimeout(900);
    expect(documentCAttempts).toBe(attemptsBeforeLaterMutation);
});

test("authoritative snapshot after rejection keeps concurrent newer updates", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    await page.evaluate((id) => localStorage.removeItem(`rlpe.annotationState.${id}`), documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const verbatim = page.getByLabel("科", { exact: true });
    await verbatim.fill("Synced B");
    await verbatim.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(1);
    const normalized = page.getByLabel("属", { exact: true });
    await normalized.fill("Rejected A");
    await normalized.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.payload?.genus === "Rejected A") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: event.aggregate_id, error: "reject_A" })
            });
            return;
        }
        await route.continue();
    });

    let injectedConcurrentUpdate = false;
    await page.route(`**/annotations/documents/${encodeURIComponent(documentId)}`, async (route) => {
        const response = await route.fetch();
        const state = await response.json();
        if (!injectedConcurrentUpdate && state.specimen_cards.s1?.family === "Synced B") {
            const update = await request.post("/annotations/events", {
                data: {
                    event_id: `concurrent-${randomUUID()}`,
                    document_id: documentId,
                    aggregate_type: "specimen_card",
                    aggregate_id: "s1",
                    operation: "update",
                    payload: { family: "Concurrent C" },
                    base_revision: state.revision,
                    timestamp: new Date().toISOString()
                }
            });
            expect(update.ok()).toBeTruthy();
            injectedConcurrentUpdate = true;
            const updated = await readServerState(request, documentId);
            await route.fulfill({ response, json: updated });
            return;
        }
        await route.fulfill({ response });
    });

    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect(page.locator("#save-status")).toContainText(/拒绝/);
    await expect.poll(async () => {
        const cached = await readCachedState(page, documentId);
        return cached?.specimen_cards?.s1?.family;
    }).toBe("Concurrent C");
    await expect(verbatim).toHaveValue("Concurrent C");
});

test("multiple rejected events keep every affected input draft blocked", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);
    const normalized = page.getByLabel("属", { exact: true });
    const verbatim = page.getByLabel("科", { exact: true });
    await normalized.fill("Rejected multi A");
    await normalized.press("Tab");
    await verbatim.fill("Rejected multi B");
    await verbatim.press("Tab");
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(2);

    let attempts = 0;
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        attempts += 1;
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "reject_multi" })
        });
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect.poll(() => attempts).toBe(2);
    await expect(page.locator("#save-status")).toContainText(/拒绝/);
    await expect(normalized).toHaveValue("Species one");
    await expect(verbatim).toHaveValue("Species one");

    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await page.waitForTimeout(900);
    expect(attempts).toBe(2);
    const drafts = await readInputDrafts(page, documentId);
    expect(drafts.some((draft) => draft.value === "Rejected multi A")).toBe(true);
    expect(drafts.some((draft) => draft.value === "Rejected multi B")).toBe(true);
});




test("permanent recovery still restores state when synced draft cleanup fails", async ({ page, request }) => {
    const { documentId, revision } = await seedDocument(request);
    await openDocument(page, documentId);
    const abortEvents = (route) => route.abort("internetdisconnected");
    await page.route("**/annotations/events", abortEvents);

    const genus = page.getByLabel("属", { exact: true });
    await genus.fill("First confirmed genus");
    await genus.press("Tab");
    await expect.poll(async () => {
        const events = await readQueuedEvents(page);
        return events.some((event) => event.payload?.genus === "First confirmed genus");
    }).toBe(true);

    const species = page.getByLabel("种", { exact: true });
    await species.fill("Rejected optimistic species");
    await species.press("Tab");
    await expect.poll(async () => {
        const events = await readQueuedEvents(page);
        return events.some((event) => event.payload?.species === "Rejected optimistic species");
    }).toBe(true);

    await page.evaluate(() => {
        const originalDelete = IDBObjectStore.prototype.delete;
        IDBObjectStore.prototype.delete = function (...args) {
            if (this.name === "drafts") {
                throw new DOMException("Injected synced draft cleanup failure", "UnknownError");
            }
            return originalDelete.apply(this, args);
        };
    });
    await replaceAbortEventRoute(page, abortEvents, async (route) => {
        const event = route.request().postDataJSON();
        if (event.payload?.species === "Rejected optimistic species") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({
                    ok: false,
                    revision: revision + 1,
                    aggregate_id: "s1",
                    error: "injected_batch_rejection"
                })
            });
            return;
        }
        await route.continue();
    });
    await page.evaluate(() => window.dispatchEvent(new Event("online")));

    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect(species).toHaveValue("species");
    await expect(genus).toHaveValue("First confirmed genus");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "First confirmed genus"
            && draft.blocked === true);
    }).toBe(true);
});

test("same-millisecond replacement draft survives the older rejection task", async ({ page, request }) => {
    const { documentId, revision } = await seedDocument(request);
    await page.addInitScript(() => {
        Date.prototype.toISOString = () => "2026-01-01T00:00:00.000Z";
    });
    await openDocument(page, documentId);

    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
    let markFirstStarted;
    const firstStarted = new Promise((resolve) => { markFirstStarted = resolve; });
    let releaseSecond;
    const secondGate = new Promise((resolve) => { releaseSecond = resolve; });
    let markSecondStarted;
    const secondStarted = new Promise((resolve) => { markSecondStarted = resolve; });
    let secondSyncStarted = false;
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "First same-ms draft") {
            markFirstStarted();
            await firstGate;
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision, aggregate_id: "s1", error: "injected_old_task_rejection" })
            });
            return;
        } else if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Second same-ms draft") {
            secondSyncStarted = true;
            markSecondStarted();
            await secondGate;
        }
        await route.continue();
    });

    const input = page.getByLabel("属", { exact: true });
    await input.fill("First same-ms draft");
    await input.press("Tab");
    await firstStarted;
    await input.fill("Second same-ms draft");
    await input.press("Tab");
    releaseFirst();

    await expect.poll(() => secondSyncStarted, { timeout: 5000 }).toBe(true);
    const draftsWhileSecondSyncs = await readInputDrafts(page, documentId);
    expect(draftsWhileSecondSyncs.some((draft) => draft.field === "genus"
        && draft.value === "Second same-ms draft")).toBe(true);

    releaseSecond();
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Second same-ms draft");
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
});


for (const field of ["genus", "geo_formation"]) {
    test(`focused permanent rejection clears dirty ${field} state without re-enqueueing on blur`, async ({ page, request }) => {
        const { documentId } = await seedDocument(request, field === "geo_formation" ? { linkContext: false, snapshot: true } : {});
        await openDocument(page, documentId);
        await page.route("**/annotations/events", async (route) => {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 5, aggregate_id: "s1", error: "injected_focused_rejection" })
            });
        });
        const input = field === "geo_formation"
            ? page.getByLabel("地层组", { exact: true })
            : page.getByLabel("属", { exact: true });
        const confirmedValue = await input.inputValue();
        const mutationRequests = [];
        page.on("request", (request) => {
            if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events") {
                mutationRequests.push(request.postDataJSON());
            }
        });

        await input.fill("Rejected focused value");
        await expect(page.locator("#save-status")).toContainText(/拒绝|rejected/i);
        await expect(input).toHaveValue(confirmedValue);
        await expect(input).not.toBeFocused();

        await input.evaluate((element) => element.blur());
        await page.waitForTimeout(300);
        expect(mutationRequests).toHaveLength(1);
    });
}


test("legacy qualified taxon loads genus and species without the qualifier token", async ({ page, request }) => {
    const { documentId, revision } = await seedDocument(request);
    await appendEvent(request, documentId, {
        event_id: `legacy-taxon-${randomUUID()}`,
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: {
            family: null,
            genus: null,
            species: null,
            taxon_normalized: "Genus cf. species",
            taxon_verbatim: "Genus cf. species"
        },
        base_revision: revision,
        timestamp: new Date().toISOString()
    });
    await openDocument(page, documentId);

    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Genus");
    await expect(page.getByLabel("种", { exact: true })).toHaveValue("species");
});
