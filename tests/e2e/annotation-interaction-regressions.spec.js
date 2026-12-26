import path from "node:path";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";

async function uploadPdf(request, name = "feng2007.pdf") {
    const buffer = await readFile(samplePdf);
    const response = await request.post("/annotations/documents", {
        multipart: { file: { name, mimeType: "application/pdf", buffer } }
    });
    const text = await response.text();
    expect(response.ok(), `PDF upload failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text);
}

async function appendEvent(request, documentId, event) {
    const response = await request.post("/annotations/events", { data: event });
    const text = await response.text();
    expect(response.ok(), `Annotation event failed: ${response.status()} ${text}`).toBeTruthy();
    const payload = JSON.parse(text);
    expect(payload.ok, `Annotation event rejected: ${text}`).toBeTruthy();
    return payload.revision;
}

async function seedDocument(request, name = "seeded.pdf") {
    const { document_id: documentId } = await uploadPdf(request, name);
    let revision = 0;
    const append = async (aggregateType, aggregateId, operation, payload) => {
        revision = await appendEvent(request, documentId, {
            event_id: `seed-${randomUUID()}`,
            document_id: documentId,
            aggregate_type: aggregateType,
            aggregate_id: aggregateId,
            operation,
            payload,
            base_revision: revision,
            timestamp: new Date().toISOString()
        });
    };
    await append("region", "r1", "create", {
        page_id: "p1",
        geometry_type: "rectangle",
        geometry_json: { type: "rectangle", x: 0.1, y: 0.2, width: 0.15, height: 0.2 },
        normalized_bbox: [0.1, 0.2, 0.25, 0.4],
        pdf_bbox: [10, 20, 30, 40]
    });
    await append("specimen_card", "s1", "create", {
        document_id: documentId,
        page_id: "p1",
        region_id: "r1",
        family: "Species one",
        genus: "Species one",
        species: "species",
        geo_context_id: null,
        geo_context_snapshot: { sample: "S7" },
        image_verified: false
    });
    return { documentId, revision };
}

async function openDocument(page, documentId) {
    await page.addInitScript(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "seeded.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentId });
    await page.goto("/web/annotation.html");
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
}

async function readRecords(page, databaseName, storeName, keyPath) {
    return page.evaluate(({ databaseName, storeName, keyPath }) => new Promise((resolve, reject) => {
        const request = indexedDB.open(databaseName, 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains(storeName)) db.createObjectStore(storeName, { keyPath });
        };
        request.onerror = () => reject(request.error || new Error("Unable to open IndexedDB"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction(storeName, "readonly");
            const getAll = transaction.objectStore(storeName).getAll();
            getAll.onsuccess = () => resolve(getAll.result || []);
            getAll.onerror = () => reject(getAll.error || new Error("Unable to read IndexedDB"));
            transaction.oncomplete = () => db.close();
        };
    }), { databaseName, storeName, keyPath });
}

async function readEvents(page, documentId) {
    const events = await readRecords(page, "rlpe-annotation-drafts", "events", "event_id");
    return events.filter((event) => event.document_id === documentId);
}

async function readDrafts(page, documentId) {
    const drafts = await readRecords(page, "rlpe-annotation-input-drafts", "drafts", "draft_id");
    return drafts.filter((draft) => draft.document_id === documentId);
}

async function readServerState(request, documentId) {
    const response = await request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    const text = await response.text();
    expect(response.ok(), `Annotation state read failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text);
}

async function importNewPdf(page) {
    const buffer = await readFile(samplePdf);
    await page.getByLabel("选择 PDF").setInputFiles({
        name: "new-document.pdf",
        mimeType: "application/pdf",
        buffer
    });
    const uploadResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/documents"
    ));
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    const response = await uploadResponse;
    expect(response.ok()).toBeTruthy();
    const payload = await response.json();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator("#document-tree .tree-document-title strong")).toHaveText(payload.title);
    return payload;
}

async function selectTextEvidence(page) {
    await page.getByRole("button", { name: "文本", exact: true }).click();
    const spans = page.locator(".textLayer span");
    const count = await spans.count();
    for (let index = 0; index < count; index += 1) {
        const span = spans.nth(index);
        if (!(await span.isVisible()) || ((await span.textContent()) || "").trim().length < 2) continue;
        await span.click();
        const dialog = page.getByRole("dialog", { name: "新建文本证据" });
        await expect(dialog).toBeVisible();
        return dialog;
    }
    throw new Error("Could not select PDF text for evidence");
}

for (const outcome of ["success", "failure"]) {
    test(`superseded restore with old PDF ${outcome} cannot replace the newly imported document`, async ({ page, request }) => {
        const { documentId: oldDocumentId } = await seedDocument(request, "old-document.pdf");
        let releaseOldFile;
        const oldFileGate = new Promise((resolve) => { releaseOldFile = resolve; });
        let markOldFileStarted;
        const oldFileStarted = new Promise((resolve) => { markOldFileStarted = resolve; });
        await page.route(`**/annotations/documents/${oldDocumentId}/file`, async (route) => {
            markOldFileStarted();
            await oldFileGate;
            if (outcome === "failure") {
                await route.fulfill({ status: 500, contentType: "text/plain", body: "injected old PDF failure" });
                return;
            }
            await route.continue();
        });
        await page.addInitScript(async ({ key, id }) => {
            sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "old-document.pdf" }));
            const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
            const originalDestroy = PDFViewer.prototype.destroyCurrentDocument;
            PDFViewer.prototype.destroyCurrentDocument = async function () {
                // Keep the delayed old request alive so this exercises the app-level stale await,
                // rather than PDF.js cancelling the request before the new import starts.
                if (this.loadingTask) this.loadingTask.destroy = async () => {};
                return originalDestroy.call(this);
            };
            window.__oldPdfRaceInstrumented = true;
        }, { key: SESSION_DOCUMENT_KEY, id: oldDocumentId });
        await page.route("**/web/js/annotation/app.js*", async (route) => {
            await page.waitForFunction(() => window.__oldPdfRaceInstrumented === true);
            await route.continue();
        });
        await page.goto("/web/annotation.html");
        await oldFileStarted;

        const imported = await importNewPdf(page);
        releaseOldFile();
        await page.waitForTimeout(500);

        const sessionDocument = await page.evaluate((key) => JSON.parse(sessionStorage.getItem(key)), SESSION_DOCUMENT_KEY);
        expect(sessionDocument?.documentId).toBe(imported.document_id);
        await expect(page.locator("#document-tree .tree-document-title strong")).toHaveText(imported.title);
        await expect(page.locator("#document-tree")).not.toContainText("old-document.pdf");
        await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
        await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    });
}

test("superseded annotation state session does not flush its old pending events", async ({ page, request }) => {
    const { documentId: oldDocumentId } = await seedDocument(request, "old-state.pdf");
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();

    const oldEvent = {
        event_id: `old-pending-${randomUUID()}`,
        document_id: oldDocumentId,
        aggregate_type: "region",
        aggregate_id: "old-pending-region",
        operation: "create",
        payload: {
            page_id: "p1",
            geometry_type: "rectangle",
            geometry_json: { type: "rectangle", x: 0.3, y: 0.3, width: 0.1, height: 0.1 },
            normalized_bbox: [0.3, 0.3, 0.4, 0.4],
            pdf_bbox: [30, 30, 40, 40]
        },
        base_revision: 0,
        timestamp: new Date().toISOString()
    };
    await page.evaluate((event) => new Promise((resolve, reject) => {
        const request = indexedDB.open("rlpe-annotation-drafts", 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains("events")) db.createObjectStore("events", { keyPath: "event_id" });
        };
        request.onerror = () => reject(request.error || new Error("Unable to open event queue"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction("events", "readwrite");
            transaction.objectStore("events").put(event);
            transaction.oncomplete = () => { db.close(); resolve(); };
            transaction.onerror = () => reject(transaction.error || new Error("Unable to seed event queue"));
        };
    }), oldEvent);

    await page.evaluate(({ key, id }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename: "old-state.pdf" }));
    }, { key: SESSION_DOCUMENT_KEY, id: oldDocumentId });
    let releaseOldState;
    const oldStateGate = new Promise((resolve) => { releaseOldState = resolve; });
    let markOldStateStarted;
    const oldStateStarted = new Promise((resolve) => { markOldStateStarted = resolve; });
    await page.route(`**/annotations/documents/${oldDocumentId}`, async (route) => {
        markOldStateStarted();
        await oldStateGate;
        await route.continue();
    });
    const oldEventPosts = [];
    page.on("request", (request) => {
        if (request.method() !== "POST" || new URL(request.url()).pathname !== "/annotations/events") return;
        const event = request.postDataJSON();
        if (event.document_id === oldDocumentId) oldEventPosts.push(event);
    });

    await page.reload();
    await oldStateStarted;
    const imported = await importNewPdf(page);
    releaseOldState();
    await page.waitForTimeout(700);

    expect(oldEventPosts).toEqual([]);
    const sessionDocument = await page.evaluate((key) => JSON.parse(sessionStorage.getItem(key)), SESSION_DOCUMENT_KEY);
    expect(sessionDocument.documentId).toBe(imported.document_id);
    await expect(page.locator("#document-tree .tree-document-title strong")).toHaveText(imported.title);
});

test("background reconciliation waits for an active transform and runs after the gesture", async ({ page, request }) => {
    const { documentId, revision } = await seedDocument(request);
    await openDocument(page, documentId);
    await appendEvent(request, documentId, {
        event_id: `server-during-gesture-${randomUUID()}`,
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { family: "Server during gesture" },
        base_revision: revision,
        timestamp: new Date().toISOString()
    });

    await page.evaluate(async () => {
        const { AnnotationCanvas } = await import("/web/js/annotation/annotation-canvas.js");
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        window.__interactionActive = true;
        window.__reconciliationRenderCount = 0;
        window.__reconciliationClearCount = 0;
        const originalRender = AnnotationCanvas.prototype.renderRegions;
        AnnotationCanvas.prototype.renderRegions = function (...args) {
            window.__reconciliationRenderCount += 1;
            return originalRender.apply(this, args);
        };
        const originalClear = PDFViewer.prototype.clearRegions;
        PDFViewer.prototype.clearRegions = function (...args) {
            window.__reconciliationClearCount += 1;
            return originalClear.apply(this, args);
        };
        AnnotationCanvas.prototype.isTransforming = function () {
            return window.__interactionActive;
        };
    });

    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await page.waitForTimeout(1300);
    const duringGesture = await page.evaluate(() => ({
        renderCount: window.__reconciliationRenderCount,
        clearCount: window.__reconciliationClearCount
    }));
    expect(duringGesture).toEqual({ renderCount: 0, clearCount: 0 });

    await page.evaluate(() => { window.__interactionActive = false; });
    await expect.poll(() => page.evaluate(() => window.__reconciliationRenderCount)).toBeGreaterThan(0);
    await expect(page.getByLabel("科", { exact: true })).toHaveValue("Server during gesture");
});

test("stale document requires explicit discard and then reloads server state while keeping drafts", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    const reloadButton = page.getByRole("button", { name: "丢弃冲突并重新加载", exact: true });
    await expect(reloadButton).toBeHidden();
    let eventMode = "abort";
    await page.route("**/annotations/events", async (route) => {
        if (eventMode === "abort") {
            await route.abort("internetdisconnected");
            return;
        }
        if (eventMode === "stale") {
            const event = route.request().postDataJSON();
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 99, aggregate_id: event.aggregate_id, error: "stale_revision" })
            });
            return;
        }
        await route.continue();
    });

    const genus = page.getByLabel("属", { exact: true });
    await genus.fill("Stale draft value");
    await genus.press("Tab");
    await expect.poll(async () => (await readEvents(page, documentId)).length).toBe(1);
    await expect.poll(async () => (await readDrafts(page, documentId)).some((draft) => draft.value === "Stale draft value")).toBe(true);

    eventMode = "stale";
    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await expect(page.locator("#save-status")).toContainText("刷新核对");
    await expect(reloadButton).toBeVisible();

    await reloadButton.click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText("待同步事件");
    await expect(dialog).toContainText("服务端");
    await expect(dialog).toContainText("输入草稿");
    await dialog.getByRole("button", { name: "取消", exact: true }).click();
    await expect(dialog).toBeHidden();
    expect(await readEvents(page, documentId)).toHaveLength(1);

    eventMode = "abort";
    await reloadButton.click();
    await page.getByRole("dialog").getByRole("button", { name: "丢弃并重新加载", exact: true }).click();
    await expect(reloadButton).toBeHidden();
    await expect.poll(async () => (await readEvents(page, documentId)).length).toBe(0);
    expect((await readDrafts(page, documentId)).some((draft) => draft.value === "Stale draft value")).toBe(true);
    expect((await readServerState(request, documentId)).specimen_cards.s1.genus).toBe("Species one");
    const cached = await page.evaluate((id) => JSON.parse(localStorage.getItem(`rlpe.annotationState.${id}`)), documentId);
    expect(cached.specimen_cards.s1.genus).toBe("Species one");

    eventMode = "continue";
    await expect.poll(async () => (await readServerState(request, documentId)).specimen_cards.s1.genus).toBe("Stale draft value");
    await expect(reloadButton).toBeHidden();
});

test("failed evidence backfill keeps the corresponding input draft", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openDocument(page, documentId);
    await page.evaluate(() => {
        const nativeSetTimeout = window.setTimeout.bind(window);
        window.setTimeout = (callback, delay = 0, ...args) => nativeSetTimeout(
            callback,
            delay === 800 ? 60_000 : delay,
            ...args
        );
    });

    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Evidence genus") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 99, aggregate_id: event.aggregate_id, error: "stale_revision" })
            });
            return;
        }
        await route.continue();
    });
    const genus = page.getByLabel("属", { exact: true });
    await genus.fill("Draft genus");
    await expect.poll(async () => (await readDrafts(page, documentId)).some((draft) => (
        draft.field === "genus" && draft.value === "Draft genus"
    ))).toBe(true);
    // Keep the input-only draft local: suppress the blur/change sync while opening evidence.
    await genus.evaluate((input) => { input.disabled = true; });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Evidence genus");

    const backfillResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(request.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "specimen_card"
            && request.postDataJSON()?.payload?.genus === "Evidence genus";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await backfillResponse;
    await expect(page.locator("#save-status")).toContainText(/回填失败|revision 冲突/);
    await expect.poll(async () => (await readDrafts(page, documentId)).some((draft) => (
        draft.field === "genus" && draft.value === "Draft genus"
    ))).toBe(true);
    const state = await readServerState(request, documentId);
    expect(state.specimen_cards.s1.genus).toBe("Species one");
    expect(Object.values(state.evidence).some((evidence) => evidence.value_json === "Evidence genus")).toBe(true);
});
