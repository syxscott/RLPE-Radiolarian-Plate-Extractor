import path from "node:path";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";

async function uploadPdf(request, buffer, name) {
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

async function seedDocument(request) {
    const buffer = await readFile(samplePdf);
    const { document_id: documentId } = await uploadPdf(request, buffer, "seeded.pdf");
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
            if (!request.result.objectStoreNames.contains("drafts")) {
                request.result.createObjectStore("drafts", { keyPath: "draft_id" });
            }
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

async function seedInputDraft(page, draft) {
    await page.evaluate(async (input) => {
        const db = await new Promise((resolve, reject) => {
            const request = indexedDB.open("rlpe-annotation-input-drafts", 1);
            request.onupgradeneeded = () => {
                if (!request.result.objectStoreNames.contains("drafts")) {
                    request.result.createObjectStore("drafts", { keyPath: "draft_id" });
                }
            };
            request.onerror = () => reject(request.error || new Error("Unable to open input draft database"));
            request.onsuccess = () => resolve(request.result);
        });
        const record = {
            ...input,
            draft_id: JSON.stringify([input.document_id, input.aggregate_type, input.aggregate_id, input.field]),
            updated_at: new Date().toISOString()
        };
        await new Promise((resolve, reject) => {
            const transaction = db.transaction("drafts", "readwrite");
            transaction.objectStore("drafts").put(record);
            transaction.oncomplete = () => {
                db.close();
                resolve();
            };
            transaction.onerror = () => {
                db.close();
                reject(transaction.error || new Error("Unable to seed input draft"));
            };
        });
    }, draft);
}

async function delayInputDraftDebounce(page, delayMs) {
    await page.addInitScript((replacementDelay) => {
        const nativeSetTimeout = window.setTimeout.bind(window);
        window.__rlpeNativeSetTimeout = nativeSetTimeout;
        window.setTimeout = (callback, timeout, ...args) => nativeSetTimeout(
            callback,
            timeout === 800 ? replacementDelay : timeout,
            ...args
        );
    }, delayMs);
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

async function drawRectangle(page, { x = 100, y = 120, width = 80, height = 60 } = {}) {
    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) throw new Error("PDF overlay has no bounding box");
    const startX = box.x + Math.max(0, Math.min(x, box.width - width - 1));
    const startY = box.y + Math.max(0, Math.min(y, box.height - height - 1));
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + width, startY + height, { steps: 6 });
    await page.mouse.up();
}

async function importPdf(page, buffer, name) {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.getByLabel("选择 PDF").setInputFiles({ name, mimeType: "application/pdf", buffer });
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
    return payload.document_id;
}

async function waitForAnnotationEvent(page, aggregateType, action) {
    const responsePromise = page.waitForResponse((response) => {
        const request = response.request();
        if (request.method() !== "POST" || new URL(response.url()).pathname !== "/annotations/events") {
            return false;
        }
        try {
            return request.postDataJSON()?.aggregate_type === aggregateType;
        } catch {
            return false;
        }
    });
    await action();
    const response = await responsePromise;
    expect(response.ok()).toBeTruthy();
    const result = await response.json();
    expect(result.ok).toBe(true);
    return { event: response.request().postDataJSON(), result };
}

function createImageOnlyPdf() {
    const chunks = [Buffer.from("%PDF-1.4\n")];
    const offsets = [0];
    const appendObject = (objectNumber, body, stream = null) => {
        offsets[objectNumber] = chunks.reduce((total, chunk) => total + chunk.length, 0);
        chunks.push(Buffer.from(`${objectNumber} 0 obj\n`));
        chunks.push(Buffer.isBuffer(body) ? body : Buffer.from(body));
        if (stream) chunks.push(Buffer.from("\nstream\n"), stream, Buffer.from("\nendstream"));
        chunks.push(Buffer.from("\nendobj\n"));
    };
    const content = Buffer.from("q\n200 0 0 200 0 0 cm\n/Im0 Do\nQ\n");
    const image = Buffer.from([0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255]);
    appendObject(1, "<< /Type /Catalog /Pages 2 0 R >>");
    appendObject(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    appendObject(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>");
    appendObject(4, "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>", image);
    appendObject(5, `<< /Length ${content.length} >>`, content);
    const objectCount = 5;
    const xrefOffset = chunks.reduce((total, chunk) => total + chunk.length, 0);
    chunks.push(Buffer.from(`xref\n0 ${objectCount + 1}\n0000000000 65535 f \n`));
    for (let objectNumber = 1; objectNumber <= objectCount; objectNumber += 1) {
        chunks.push(Buffer.from(`${String(offsets[objectNumber]).padStart(10, "0")} 00000 n \n`));
    }
    chunks.push(Buffer.from(`trailer\n<< /Size ${objectCount + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`));
    return Buffer.concat(chunks);
}

test("reconciliation during evidence save preserves the session and synced offline cache", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await page.addInitScript(() => {
        const nativeSetTimeout = window.setTimeout.bind(window);
        window.setTimeout = (callback, delay = 0, ...args) => nativeSetTimeout(
            callback,
            delay === 800 ? 50 : delay,
            ...args
        );
    });
    await openDocument(page, documentId);
    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("author");
    const evidenceText = "Reconciliation race evidence";
    await dialog.getByLabel("具体数值").fill(evidenceText);

    let releaseReconcile;
    const reconcileGate = new Promise((resolve) => { releaseReconcile = resolve; });
    let markReconcileStarted;
    const reconcileStarted = new Promise((resolve) => { markReconcileStarted = resolve; });
    let reconcileGetCount = 0;
    await page.route(`**/annotations/documents/${documentId}`, async (route) => {
        reconcileGetCount += 1;
        if (reconcileGetCount === 1) {
            markReconcileStarted();
            await reconcileGate;
            await route.continue();
            return;
        }
        await route.abort("internetdisconnected");
    });

    await page.evaluate(() => window.dispatchEvent(new Event("online")));
    await reconcileStarted;
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        if (request.method() !== "POST" || new URL(response.url()).pathname !== "/annotations/events") {
            return false;
        }
        return request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    releaseReconcile();
    const response = await evidenceResponse;
    expect(response.ok()).toBeTruthy();

    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return Object.values(state.evidence).some((evidence) => evidence.value_json === evidenceText);
    }).toBe(true);
    await expect(page.locator("#evidence-content")).toContainText("证据 · 第 1 页 · author");
    await expect.poll(() => page.evaluate((id) => {
        const cached = JSON.parse(localStorage.getItem(`rlpe.annotationState.${id}`) || "null");
        return Object.values(cached?.evidence || {}).some((evidence) => evidence.value_json === "Reconciliation race evidence");
    }, documentId)).toBe(true);
});

test("scanned page text tool supports dragging and saving manual text evidence", async ({ page, request }) => {
    await page.route(/\/annotations\/documents\/([^/]+)\/pages\/1$/, async (route) => {
        const documentId = route.request().url().match(/\/annotations\/documents\/([^/]+)\/pages\/1$/)?.[1]
            || "scanned-document";
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({
                document_id: documentId,
                page_no: 1,
                width: 300,
                height: 300,
                rotation: 0,
                image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nHAAAAAASUVORK5CYII=",
                text_spans: [],
                ocr_spans: [],
                text_layer_status: "ocr"
            })
        });
    });
    const documentId = await importPdf(page, createImageOnlyPdf(), "scanned-page.pdf");
    await expect(page.locator("#viewer-status")).toContainText("未检测到文本层");

    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawRectangle(page, { x: 70, y: 90, width: 70, height: 50 });
    const createDialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(createDialog).toBeVisible();
    await createDialog.getByRole("button", { name: "取消", exact: true }).click();

    await page.getByRole("button", { name: "文本", exact: true }).click();
    await expect.soft(page.locator("#pdf-overlay")).toHaveCSS("pointer-events", "auto");
    await drawRectangle(page, { x: 90, y: 110, width: 60, height: 45 });
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    const manualText = "文本工具拖动：扫描页标本 A";
    await dialog.getByLabel("具体数值").fill(manualText);
    const { event } = await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));
    expect(event.payload).toMatchObject({
        source_kind: "text",
        data_type: "author",
        value_json: manualText,
        text_anchor_id: expect.any(String)
    });
    const state = await readServerState(request, documentId);
    expect(state.text_anchors[event.payload.text_anchor_id]).toMatchObject({
        page_id: "p1",
        source_kind: "ocr",
        manual: true,
        low_confidence: true,
        confidence: 0
    });
});

for (const outcome of ["queued", "permanent", "stale"]) {
    test(`evidence backfill ${outcome} result preserves the unsynced input draft`, async ({ page, request }) => {
        const { documentId } = await seedDocument(request);
        await delayInputDraftDebounce(page, 60000);
        await openDocument(page, documentId);
        await seedInputDraft(page, {
            document_id: documentId,
            aggregate_type: "specimen_card",
            aggregate_id: "s1",
            field: "genus",
            value: "Unsynced draft genus"
        });
        await page.reload();
        await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
        await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
        await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

        let backfillSent = false;
        await page.route("**/annotations/events", async (route) => {
            const event = route.request().postDataJSON();
            if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Backfill genus") {
                backfillSent = true;
                if (outcome === "queued") {
                    await route.abort("internetdisconnected");
                    return;
                }
                await route.fulfill({
                    status: 200,
                    contentType: "application/json",
                    body: JSON.stringify({
                        ok: false,
                        revision: 99,
                        aggregate_id: "s1",
                        error: outcome === "stale" ? "stale_revision" : "injected_backfill_rejection"
                    })
                });
                return;
            }
            await route.continue();
        });

        const dialog = await selectTextEvidence(page);
        await dialog.getByLabel("数据类型").selectOption("genus");
        await dialog.getByLabel("具体数值").fill("Backfill genus");
        const evidenceResponse = page.waitForResponse((response) => {
            const request = response.request();
            return request.method() === "POST"
                && new URL(response.url()).pathname === "/annotations/events"
                && request.postDataJSON()?.aggregate_type === "evidence";
        });
        await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
        await evidenceResponse;

        await expect.poll(() => backfillSent).toBe(true);
        await expect.poll(async () => {
            const drafts = await readInputDrafts(page, documentId);
            return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
        }).toBe(true);
        if (outcome === "queued") {
            await expect(page.locator("#save-status")).toContainText(/待同步|离线/);
        } else {
            await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
            if (outcome === "permanent") {
                await expect.poll(async () => {
                    const drafts = await readInputDrafts(page, documentId);
                    return drafts.some((draft) => draft.field === "genus"
                        && draft.value === "Unsynced draft genus"
                        && draft.blocked === true);
                }).toBe(true);
            } else {
                const staleDraft = (await readInputDrafts(page, documentId))
                    .find((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
                expect(staleDraft?.blocked).not.toBe(true);
            }
        }
    });
}


test("queued backfill confirmation clears the older field draft and keeps the backfill value", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    let allowBackfill = false;
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card"
            && event.payload?.genus === "Backfill genus"
            && !allowBackfill) {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
    }).toBe(true);

    allowBackfill = true;
    await page.evaluate(() => {
        if (window.__rlpeNativeSetTimeout) window.setTimeout = window.__rlpeNativeSetTimeout;
        window.dispatchEvent(new Event("online"));
    });
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Backfill genus");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
    }).toBe(false);
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Backfill genus");
});


test("queued backfill association survives refresh and clears the old draft after confirmation", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    let allowBackfill = false;
    let releaseBackfill;
    const backfillGate = new Promise((resolve) => { releaseBackfill = resolve; });
    let markBackfillSeen;
    const backfillSeen = new Promise((resolve) => { markBackfillSeen = resolve; });
    const oldDraftEvents = [];
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Unsynced draft genus") {
            oldDraftEvents.push(event);
        }
        if (event.aggregate_type === "specimen_card"
            && event.payload?.genus === "Backfill genus"
            && !allowBackfill) {
            markBackfillSeen();
            await backfillGate;
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;
    await backfillSeen;
    expect(await page.evaluate((id) => localStorage.getItem(`rlpe.annotationBackfillDrafts.${id}`), documentId))
        .not.toBeNull();
    releaseBackfill();
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
    }).toBe(true);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    await page.evaluate(() => {
        const originalTransaction = IDBDatabase.prototype.transaction;
        IDBDatabase.prototype.transaction = function (storeNames, mode, ...args) {
            const transaction = originalTransaction.call(this, storeNames, mode, ...args);
            if (storeNames === "drafts" && mode === "readwrite") {
                let completionHandler = null;
                Object.defineProperty(transaction, "oncomplete", {
                    configurable: true,
                    get: () => completionHandler,
                    set: (handler) => {
                        completionHandler = handler;
                        transaction.addEventListener("complete", () => {
                            setTimeout(() => handler?.call(transaction, new Event("complete")), 1200);
                        }, { once: true });
                    }
                });
            }
            return transaction;
        };
    });
    allowBackfill = true;
    await page.evaluate(() => {
        if (window.__rlpeNativeSetTimeout) window.setTimeout = window.__rlpeNativeSetTimeout;
        window.dispatchEvent(new Event("online"));
    });
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Backfill genus");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
    }).toBe(false);
    await page.waitForTimeout(1200);
    expect((await readServerState(request, documentId)).specimen_cards.s1?.genus).toBe("Backfill genus");
    expect(oldDraftEvents).toEqual([]);
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Backfill genus");
});

test("queued backfill blocks old drafts when association persistence fails", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    await page.evaluate(() => {
        const originalSetItem = Storage.prototype.setItem;
        Storage.prototype.setItem = function (key, value) {
            if (key.startsWith("rlpe.annotationBackfillDrafts.")) {
                throw new DOMException("Injected localStorage failure", "QuotaExceededError");
            }
            return originalSetItem.call(this, key, value);
        };
    });

    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Backfill genus") {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;

    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Unsynced draft genus"
            && draft.blocked === true);
    }).toBe(true);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Unsynced draft genus"
            && draft.blocked === true);
    }).toBe(true);
    await expect(page.getByLabel("属", { exact: true })).not.toHaveValue("Unsynced draft genus");
});

test("corrupt backfill metadata fails closed without overwriting existing associations", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    const corruptMetadata = "{not-json";
    await page.evaluate(({ documentId, value }) => {
        localStorage.setItem(`rlpe.annotationBackfillDrafts.${documentId}`, value);
    }, { documentId, value: corruptMetadata });

    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Backfill genus") {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;

    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Unsynced draft genus"
            && draft.blocked === true);
    }).toBe(true);
    expect(await page.evaluate((id) => localStorage.getItem(`rlpe.annotationBackfillDrafts.${id}`), documentId))
        .toBe(corruptMetadata);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Unsynced draft genus"
            && draft.blocked === true);
    }).toBe(true);
    await expect(page.getByLabel("属", { exact: true })).not.toHaveValue("Unsynced draft genus");
});


test("blocked draft persistence failure removes the stale draft before refresh", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await page.addInitScript(() => {
        const originalPut = IDBObjectStore.prototype.put;
        IDBObjectStore.prototype.put = function (value, ...args) {
            if (value?.blocked === true) {
                throw new DOMException("Injected blocked draft failure", "QuotaExceededError");
            }
            return originalPut.call(this, value, ...args);
        };
    });
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    await page.evaluate(() => {
        const originalSetItem = Storage.prototype.setItem;
        Storage.prototype.setItem = function (key, value) {
            if (key.startsWith("rlpe.annotationBackfillDrafts.")) {
                throw new DOMException("Injected localStorage failure", "QuotaExceededError");
            }
            return originalSetItem.call(this, key, value);
        };
    });
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card" && event.payload?.genus === "Backfill genus") {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;

    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect.poll(async () => (await readInputDrafts(page, documentId)).length).toBe(0);
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    expect(await readInputDrafts(page, documentId)).toEqual([]);
    await expect(page.getByLabel("属", { exact: true })).not.toHaveValue("Unsynced draft genus");
});


test("empty backfill metadata blocks restored drafts instead of rescheduling them", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    const corruptMetadata = "";
    await page.evaluate(({ documentId, value }) => {
        localStorage.setItem(`rlpe.annotationBackfillDrafts.${documentId}`, value);
    }, { documentId, value: corruptMetadata });
    await page.route("**/annotations/events", (route) => route.abort("internetdisconnected"));

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Unsynced draft genus"
            && draft.blocked === true);
    }).toBe(true);
    await expect(page.getByLabel("属", { exact: true })).not.toHaveValue("Unsynced draft genus");
    expect(await page.evaluate((id) => localStorage.getItem(`rlpe.annotationBackfillDrafts.${id}`), documentId))
        .toBe(corruptMetadata);
});


test("queued backfill confirmation preserves a newer same-field draft", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Unsynced draft genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Unsynced draft genus");

    let allowBackfill = false;
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.aggregate_type === "specimen_card"
            && event.payload?.genus === "Backfill genus"
            && !allowBackfill) {
            await route.abort("internetdisconnected");
            return;
        }
        await route.continue();
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Backfill genus");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus");
    }).toBe(true);

    const genusInput = page.getByLabel("属", { exact: true });
    await genusInput.evaluate((element) => {
        element.value = "Newer draft genus";
        element.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await expect(genusInput).toHaveValue("Newer draft genus");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Newer draft genus");
    }).toBe(true);

    allowBackfill = true;
    await page.evaluate(() => {
        if (window.__rlpeNativeSetTimeout) window.setTimeout = window.__rlpeNativeSetTimeout;
        window.dispatchEvent(new Event("online"));
    });
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Backfill genus");
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus" && draft.value === "Newer draft genus");
    }).toBe(true);
    const drafts = await readInputDrafts(page, documentId);
    expect(drafts.some((draft) => draft.field === "genus" && draft.value === "Unsynced draft genus")).toBe(false);
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Newer draft genus");
    await expect.poll(async () => page.evaluate(
        (id) => localStorage.getItem(`rlpe.annotationBackfillDrafts.${id}`),
        documentId
    )).toBeNull();
    await genusInput.evaluate((element) => element.dispatchEvent(new Event("input", { bubbles: true })));
    await expect.poll(async () => {
        const state = await readServerState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Newer draft genus");
});


test("evidence backfill cleanup failure keeps the draft blocked and surfaces an error", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Confirmed backfill genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator('#document-tree [data-specimen-id="s1"]')).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Confirmed backfill genus");
    await page.evaluate(() => {
        const originalDelete = IDBObjectStore.prototype.delete;
        IDBObjectStore.prototype.delete = function (...args) {
            if (this.name === "drafts") {
                throw new DOMException("Injected input draft delete failure", "UnknownError");
            }
            return originalDelete.apply(this, args);
        };
    });

    const dialog = await selectTextEvidence(page);
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("Confirmed backfill genus");
    const backfillResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "specimen_card"
            && request.postDataJSON()?.payload?.genus === "Confirmed backfill genus";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await backfillResponse;

    await expect(page.locator("#save-status")).toHaveAttribute("data-state", "error");
    await expect(page.locator("#save-status")).toContainText(/回填失败|草稿/);
    await expect.poll(async () => {
        const drafts = await readInputDrafts(page, documentId);
        return drafts.some((draft) => draft.field === "genus"
            && draft.value === "Confirmed backfill genus"
            && draft.blocked === true);
    }).toBe(true);
    expect(await page.evaluate((id) => localStorage.getItem(`rlpe.annotationBackfillDrafts.${id}`), documentId))
        .not.toBeNull();
    expect((await readServerState(request, documentId)).specimen_cards.s1.genus).toBe("Confirmed backfill genus");
});


test("specimen card prefers a newer snapshot over a stale inline geo context", async ({ page }) => {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    const rendered = await page.evaluate(async () => {
        const { SpecimenCard } = await import("/web/js/annotation/specimen-card.js");
        const card = new SpecimenCard(document.querySelector(".inspector-body"));
        card.render({
            id: "s-legacy-inline",
            geo_context_id: null,
            geo_context: { formation: "Old inline formation", sample: "OLD-SAMPLE" },
            geo_context_snapshot: { formation: "New snapshot formation", sample: "NEW-SAMPLE" },
            evidence: []
        });
        return {
            summary: document.querySelector("#geo-context-summary").textContent,
            formation: document.querySelector('[name="geo_formation"]').value,
            sample: document.querySelector('[name="geo_sample"]').value
        };
    });
    expect(rendered).toEqual({
        summary: "New snapshot formation · NEW-SAMPLE",
        formation: "New snapshot formation",
        sample: "NEW-SAMPLE"
    });
});

test("specimen card ignores empty or id-only snapshots when inline geo data exists", async ({ page }) => {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    const rendered = await page.evaluate(async () => {
        const { SpecimenCard } = await import("/web/js/annotation/specimen-card.js");
        const card = new SpecimenCard(document.querySelector(".inspector-body"));
        return [{}, { id: "ctx-only" }].map((snapshot) => {
            card.render({
                id: "s-empty-snapshot",
                geo_context_id: null,
                geo_context: { formation: "Legacy formation", sample: "LEGACY" },
                geo_context_snapshot: snapshot,
                evidence: []
            });
            return {
                summary: document.querySelector("#geo-context-summary").textContent,
                formation: document.querySelector('[name="geo_formation"]').value,
                sample: document.querySelector('[name="geo_sample"]').value
            };
        });
    });
    expect(rendered).toEqual([
        {
            summary: "Legacy formation · LEGACY",
            formation: "Legacy formation",
            sample: "LEGACY"
        },
        {
            summary: "Legacy formation · LEGACY",
            formation: "Legacy formation",
            sample: "LEGACY"
        }
    ]);
});
