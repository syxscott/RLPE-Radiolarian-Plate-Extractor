import path from "node:path";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { inflateRawSync } from "node:zlib";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const API_KEY_STORAGE_KEY = "rlpe.apiAccessKey";
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";
const SHARED_CONTEXT_ID = "ctx-shared";

function specimenButton(page, index) {
    return page.locator(`#document-tree [data-specimen-id="s${index + 1}"]`);
}

function geoContextGroup(page) {
    return page.getByRole("group", { name: "我来自哪里", exact: true });
}

async function uploadPdf(request) {
    const buffer = await readFile(samplePdf);
    const response = await request.post("/annotations/documents", {
        multipart: {
            file: {
                name: "feng2007.pdf",
                mimeType: "application/pdf",
                buffer
            }
        }
    });
    const text = await response.text();
    expect(response.ok(), `PDF upload failed: ${response.status()} ${text}`).toBeTruthy();
    const payload = JSON.parse(text);
    expect(typeof payload.document_id).toBe("string");
    return payload.document_id;
}

async function appendEvent(request, documentId, event) {
    const response = await request.post("/annotations/events", { data: event });
    const text = await response.text();
    expect(response.ok(), `Annotation event failed: ${response.status()} ${text}`).toBeTruthy();
    const result = JSON.parse(text);
    expect(result.ok, `Annotation event rejected: ${text}`).toBe(true);
    expect(Number.isInteger(result.revision)).toBe(true);
    return result.revision;
}

async function seedDocument(request, { specimenCount = 1, linkContext = true, geoContext = {} } = {}) {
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
        section: "Section A",
        formation: "Example Formation",
        member: "",
        bed: "",
        sample: "S7",
        age: "",
        stage: "",
        locality: "",
        notes: "共享地质上下文",
        ...geoContext
    });

    const specimenIds = [];
    for (let index = 0; index < specimenCount; index += 1) {
        const regionId = `r${index + 1}`;
        const specimenId = `s${index + 1}`;
        const x1 = 0.1 + index * 0.05;
        const x2 = x1 + 0.15;
        await append("region", regionId, {
            page_id: "p1",
            geometry_type: "rectangle",
            geometry_json: {
                type: "rectangle",
                x: x1,
                y: 0.2,
                width: x2 - x1,
                height: 0.2
            },
            normalized_bbox: [x1, 0.2, x2, 0.4],
            pdf_bbox: [10, 20, 30, 40],
            bbox: [1, 2, 11, 22]
        });
        await append("specimen_card", specimenId, {
            document_id: documentId,
            page_id: "p1",
            region_id: regionId,
            paper_id: "paper1",
            figure_id: "fig1",
            panel_id: String.fromCharCode(65 + index),
            figure_label: `fig. ${String.fromCharCode(65 + index)}`,
            source_page: 1,
            family: "Species one",
            genus: "Species one",
            species: "species",
            qualifier: "",
            morphotype: "",
            geo_context_id: linkContext ? SHARED_CONTEXT_ID : null,
            geo_context_snapshot: null,
            image_verified: false,
            notes: "E2E seeded specimen"
        });
        specimenIds.push(specimenId);
    }

    await append("evidence", "evidence1", {
        specimen_id: specimenIds[0],
        source_kind: "region",
        region_id: "r1",
        data_type: "age_range",
        geo_context_id: SHARED_CONTEXT_ID,
        value_json: { start: 100, end: 90, unit: "Ma" }
    });

    return { documentId, revision, specimenIds };
}

async function openSeededDocument(page, documentId) {
    await page.addInitScript(({ key, id, filename }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentId, filename: "feng2007.pdf" });
    await page.goto("/web/annotation.html");
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();
}

async function readAnnotationState(request, documentId) {
    const response = await request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    const text = await response.text();
    expect(response.ok(), `Annotation state read failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text);
}

async function readQueuedEvents(page) {
    return page.evaluate(() => new Promise((resolve, reject) => {
        if (typeof indexedDB === "undefined") {
            reject(new Error("IndexedDB is unavailable"));
            return;
        }
        const request = indexedDB.open("rlpe-annotation-drafts", 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains("events")) {
                db.createObjectStore("events", { keyPath: "event_id" });
            }
        };
        request.onerror = () => reject(request.error || new Error("Unable to open draft queue"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction("events", "readonly");
            const getAll = transaction.objectStore("events").getAll();
            getAll.onsuccess = () => resolve(getAll.result || []);
            getAll.onerror = () => reject(getAll.error || new Error("Unable to read draft queue"));
            transaction.oncomplete = () => db.close();
        };
    }));
}

async function seedQueuedEvent(page, event) {
    await page.evaluate(async (input) => {
        const db = await new Promise((resolve, reject) => {
            const request = indexedDB.open("rlpe-annotation-drafts", 1);
            request.onupgradeneeded = () => {
                if (!request.result.objectStoreNames.contains("events")) {
                    request.result.createObjectStore("events", { keyPath: "event_id" });
                }
            };
            request.onerror = () => reject(request.error || new Error("Unable to open event queue"));
            request.onsuccess = () => resolve(request.result);
        });
        await new Promise((resolve, reject) => {
            const transaction = db.transaction("events", "readwrite");
            transaction.objectStore("events").put(input);
            transaction.oncomplete = () => {
                db.close();
                resolve();
            };
            transaction.onerror = () => {
                db.close();
                reject(transaction.error || new Error("Unable to seed queued event"));
            };
        });
    }, event);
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

async function readInputDrafts(page) {
    return page.evaluate(() => new Promise((resolve, reject) => {
        const request = indexedDB.open("rlpe-annotation-input-drafts", 1);
        request.onerror = () => reject(request.error || new Error("Unable to open input draft database"));
        request.onsuccess = () => {
            const db = request.result;
            const transaction = db.transaction("drafts", "readonly");
            const getAll = transaction.objectStore("drafts").getAll();
            getAll.onsuccess = () => resolve(getAll.result || []);
            getAll.onerror = () => reject(getAll.error || new Error("Unable to read input drafts"));
            transaction.oncomplete = () => db.close();
        };
    }));
}

async function delayInputDraftDebounce(page, delayMs) {
    await page.addInitScript((replacementDelay) => {
        const nativeSetTimeout = window.setTimeout.bind(window);
        window.setTimeout = (callback, timeout, ...args) => nativeSetTimeout(
            callback,
            timeout === 800 ? replacementDelay : timeout,
            ...args
        );
    }, delayMs);
}

async function failInputDraftDeletes(page) {
    await page.addInitScript(() => {
        const originalDelete = IDBObjectStore.prototype.delete;
        IDBObjectStore.prototype.delete = function (...args) {
            if (this.name === "drafts") {
                throw new DOMException("Injected input draft delete failure", "UnknownError");
            }
            return originalDelete.apply(this, args);
        };
    });
}

function parseJsonl(buffer) {
    return buffer.toString("utf8")
        .split(/\r?\n/)
        .filter((line) => line.trim() !== "")
        .map((line) => JSON.parse(line));
}

function readZipEntries(buffer) {
    let eocdOffset = buffer.length - 22;
    while (eocdOffset >= 0 && buffer.readUInt32LE(eocdOffset) !== 0x06054b50) {
        eocdOffset -= 1;
    }
    if (eocdOffset < 0) {
        throw new Error("ZIP end-of-central-directory record not found");
    }

    const entryCount = buffer.readUInt16LE(eocdOffset + 10);
    let offset = buffer.readUInt32LE(eocdOffset + 16);
    const entries = {};
    for (let index = 0; index < entryCount; index += 1) {
        if (buffer.readUInt32LE(offset) !== 0x02014b50) {
            throw new Error("Invalid ZIP central directory entry");
        }
        const compressionMethod = buffer.readUInt16LE(offset + 10);
        const compressedSize = buffer.readUInt32LE(offset + 20);
        const nameLength = buffer.readUInt16LE(offset + 28);
        const extraLength = buffer.readUInt16LE(offset + 30);
        const commentLength = buffer.readUInt16LE(offset + 32);
        const localHeaderOffset = buffer.readUInt32LE(offset + 42);
        const name = buffer.subarray(offset + 46, offset + 46 + nameLength).toString("utf8");

        if (buffer.readUInt32LE(localHeaderOffset) !== 0x04034b50) {
            throw new Error(`Invalid ZIP local header for ${name}`);
        }
        const localNameLength = buffer.readUInt16LE(localHeaderOffset + 26);
        const localExtraLength = buffer.readUInt16LE(localHeaderOffset + 28);
        const dataStart = localHeaderOffset + 30 + localNameLength + localExtraLength;
        const compressed = buffer.subarray(dataStart, dataStart + compressedSize);
        if (compressionMethod === 0) {
            entries[name] = Buffer.from(compressed);
        } else if (compressionMethod === 8) {
            entries[name] = inflateRawSync(compressed);
        } else {
            throw new Error(`Unsupported ZIP compression method ${compressionMethod} for ${name}`);
        }
        offset += 46 + nameLength + extraLength + commentLength;
    }
    return entries;
}

async function downloadFromPanel(page, buttonName) {
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    const button = dialog.getByRole("button", { name: buttonName });
    await expect(button).toBeEnabled();
    const downloadPromise = page.waitForEvent("download");
    await button.click();
    const download = await downloadPromise;
    const downloadPath = await download.path();
    if (!downloadPath) {
        throw new Error("Playwright did not expose a local path for the download");
    }
    return { download, buffer: await readFile(downloadPath) };
}

async function drawSpecimen(page) {
    await page.getByRole("button", { name: "框选", exact: true }).click();
    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) {
        throw new Error("PDF overlay has no bounding box");
    }
    await page.mouse.move(box.x + 100, box.y + 120);
    await page.mouse.down();
    await page.mouse.move(box.x + 180, box.y + 180, { steps: 5 });
    await page.mouse.up();
    await expect(page.getByRole("button", { name: "未命名 未命名", exact: true })).toBeVisible();
}

async function expectSpecimenSample(page, index, sample) {
    await specimenButton(page, index).click();
    await expect(geoContextGroup(page)).toContainText(sample);
}

test("legacy shared GeoContext stays readable while share controls are removed", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    const stateBeforeOpen = await readAnnotationState(request, documentId);
    await openSeededDocument(page, documentId);
    const openedState = await readAnnotationState(request, documentId);

    expect(stateBeforeOpen.evidence.evidence1.geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(openedState.specimen_cards.s1.geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(openedState.specimen_cards.s1.geo_context_snapshot).toBeNull();
    expect(openedState.geo_contexts[SHARED_CONTEXT_ID]).toEqual(stateBeforeOpen.geo_contexts[SHARED_CONTEXT_ID]);
    expect(openedState.evidence.evidence1.geo_context_id).toBe(stateBeforeOpen.evidence.evidence1.geo_context_id);

    await expect(page.locator("#batch-button")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "解除共享", exact: true })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "复制为独立", exact: true })).toHaveCount(0);
    await expect(geoContextGroup(page).getByLabel("样本号", { exact: true })).toHaveValue("S7");
    await expect(page.locator("#geo-context-summary")).not.toContainText("共享地质数据");
    await expect(page.locator("#geo-context-summary")).not.toContainText(SHARED_CONTEXT_ID);
    await expectSpecimenSample(page, 1, "S7");
});



test("formation text evidence detaches shared geo context without mutating other specimens", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    const before = await readAnnotationState(request, documentId);
    await openSeededDocument(page, documentId);

    await page.getByRole("button", { name: "文本", exact: true }).click();
    const spans = page.locator(".textLayer span");
    await expect(spans.first()).toBeAttached();
    let opened = false;
    for (let index = 0; index < await spans.count(); index += 1) {
        const span = spans.nth(index);
        const text = (await span.textContent())?.trim() || "";
        if (!await span.isVisible() || text.length < 2) continue;
        await span.click();
        opened = true;
        break;
    }
    expect(opened).toBe(true);

    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("formation");
    await dialog.getByLabel("具体数值").fill("Backfilled Formation");
    const evidenceResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence";
    });
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    expect((await evidenceResponse).ok()).toBeTruthy();

    await expect(page.locator('input[name="geo_formation"]')).toHaveValue("Backfilled Formation");
    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenIds[0]].geo_context_id;
    }).toBeNull();

    const after = await readAnnotationState(request, documentId);
    expect(after.specimen_cards[specimenIds[0]].geo_context_snapshot.formation).toBe("Backfilled Formation");
    expect(after.specimen_cards[specimenIds[0]].geo_context_snapshot.sample).toBe("S7");
    expect(after.specimen_cards[specimenIds[1]].geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(after.geo_contexts[SHARED_CONTEXT_ID]).toEqual(before.geo_contexts[SHARED_CONTEXT_ID]);
});

test("offline edit survives refresh and automatically syncs after network recovery", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request);
    await openSeededDocument(page, documentId);
    const draftValue = "Offline draft species";

    await page.context().setOffline(true);
    const normalizedName = page.getByLabel("属", { exact: true });
    await normalizedName.fill(draftValue);
    await normalizedName.press("Tab");
    await expect(page.locator("#save-status")).toContainText(/离线|待同步|offline/i);
    await expect.poll(async () => {
        const events = await readQueuedEvents(page);
        return events.some((event) => event.payload?.genus === draftValue);
    }).toBe(true);

    await page.context().setOffline(false);
    const abortEvents = (route) => route.abort("internetdisconnected");
    const abortStateButAllowPdf = (route) => {
        const pathname = new URL(route.request().url()).pathname;
        if (pathname.endsWith("/file")) {
            return route.continue();
        }
        return route.abort("internetdisconnected");
    };
    await page.route("**/annotations/events", abortEvents);
    await page.route("**/annotations/documents/**", abortStateButAllowPdf);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue(draftValue);
    await expect.poll(async () => {
        const events = await readQueuedEvents(page);
        return events.some((event) => event.payload?.genus === draftValue);
    }).toBe(true);

    await page.unroute("**/annotations/events", abortEvents);
    await page.unroute("**/annotations/documents/**", abortStateButAllowPdf);
    await page.evaluate(() => window.dispatchEvent(new Event("online")));

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenIds[0]]?.genus;
    }).toBe(draftValue);
    await expect.poll(async () => (await readQueuedEvents(page)).length).toBe(0);
    await expect(page.locator("#save-status")).toContainText(/已保存|saved/i);
});

test("export blocks while an unsynced input draft exists", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await delayInputDraftDebounce(page, 60000);
    await openSeededDocument(page, documentId);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        field: "genus",
        value: "Draft export genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Draft export genus");

    const exportRequests = [];
    page.on("request", (request) => {
        if (new URL(request.url()).pathname === "/annotations/export") exportRequests.push(request.url());
    });
    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await dialog.getByRole("button", { name: /^JSONL/ }).click();
    await expect(dialog.getByRole("alert")).toContainText("输入草稿");
    expect(exportRequests).toHaveLength(0);
});

test("export flushes queued events before downloading current state", async ({ page, request }) => {
    const { documentId, revision } = await seedDocument(request);
    await openSeededDocument(page, documentId);
    await seedQueuedEvent(page, {
        event_id: `export-${randomUUID()}`,
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { genus: "Queued export genus" },
        base_revision: revision,
        timestamp: new Date().toISOString()
    });

    const requestOrder = [];
    page.on("request", (request) => {
        const pathname = new URL(request.url()).pathname;
        if (request.method() === "POST" && pathname === "/annotations/events") requestOrder.push("event");
        if (pathname === "/annotations/export") requestOrder.push("export");
    });
    await page.getByRole("button", { name: "导出", exact: true }).click();
    await downloadFromPanel(page, /^JSONL/);

    expect(requestOrder).toEqual(["event", "export"]);
    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Queued export genus");
});



test("clean current document export ignores another document permanent diagnostic", async ({ page, request }) => {
    const current = await seedDocument(request);
    const other = await seedDocument(request);
    await openSeededDocument(page, current.documentId);
    await seedQueuedEvent(page, {
        event_id: `other-doc-${randomUUID()}`,
        document_id: other.documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { genus: "Other document rejected genus" },
        base_revision: other.revision,
        timestamp: new Date().toISOString()
    });

    const requestOrder = [];
    page.on("request", (request) => {
        const pathname = new URL(request.url()).pathname;
        if (request.method() === "POST" && pathname === "/annotations/events") requestOrder.push("event");
        if (pathname === "/annotations/export") requestOrder.push("export");
    });
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === other.documentId) {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({
                    ok: false,
                    revision: other.revision,
                    aggregate_id: "s1",
                    error: "injected_other_document_rejection"
                })
            });
            return;
        }
        await route.continue();
    });

    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    const downloadPromise = page.waitForEvent("download", { timeout: 5000 }).catch(() => null);
    await dialog.getByRole("button", { name: /^JSONL/ }).click();
    await expect(dialog.getByRole("alert")).toHaveCount(0);
    const download = await downloadPromise;
    expect(download).not.toBeNull();
    expect(requestOrder).toEqual(["export"]);
});


test("export continues after current pending sync when another document then fails", async ({ page, request }) => {
    const current = await seedDocument(request);
    const other = await seedDocument(request);
    await openSeededDocument(page, current.documentId);
    await seedQueuedEvent(page, {
        event_id: `current-export-${randomUUID()}`,
        document_id: current.documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { genus: "Current export genus" },
        base_revision: current.revision,
        timestamp: "2026-01-01T00:00:01.000Z"
    });
    await seedQueuedEvent(page, {
        event_id: `other-export-${randomUUID()}`,
        document_id: other.documentId,
        aggregate_type: "specimen_card",
        aggregate_id: "s1",
        operation: "update",
        payload: { genus: "Other document rejected genus" },
        base_revision: other.revision,
        timestamp: "2026-01-01T00:00:02.000Z"
    });

    const requestOrder = [];
    page.on("request", (request) => {
        const pathname = new URL(request.url()).pathname;
        if (request.method() === "POST" && pathname === "/annotations/events") requestOrder.push("event");
        if (pathname === "/annotations/export") requestOrder.push("export");
    });
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === other.documentId) {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({
                    ok: false,
                    revision: other.revision,
                    aggregate_id: "s1",
                    error: "injected_other_document_rejection"
                })
            });
            return;
        }
        await route.continue();
    });

    await page.getByRole("button", { name: "导出", exact: true }).click();
    await downloadFromPanel(page, /^JSONL/);
    expect(requestOrder).toEqual(["event", "event", "export"]);
    await expect.poll(async () => {
        const state = await readAnnotationState(request, current.documentId);
        return state.specimen_cards.s1?.genus;
    }).toBe("Current export genus");
});

test("invalid stage appears in inspector and status, and blocks export with issues", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { geoContext: { stage: "侏罗纪Jurassic" } });
    await openSeededDocument(page, documentId);

    const stageError = page.getByRole("alert").filter({ hasText: /invalid_stage|stage/i });
    await expect(stageError).toBeVisible();
    await expect(page.locator("#save-status")).toContainText(/1\s*(个)?\s*(错误|error)/i);

    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await expect(dialog).toBeVisible();
    const downloadPromise = page.waitForEvent("download", { timeout: 3000 }).catch(() => null);
    await dialog.getByRole("button", { name: /^JSONL/ }).click();

    await expect(dialog.getByRole("heading", { name: "校验问题", exact: true })).toBeVisible();
    await expect(dialog.getByRole("listitem").filter({ hasText: /invalid_stage|stage/i })).toBeVisible();
    await expect(dialog.getByRole("status")).toContainText(/已取消导出|校验发现/);
    expect(await downloadPromise).toBeNull();
});

test("export panel downloads JSONL, CSV zip, Excel and RLPE JSONL with expected content", async ({ page, request }) => {
    const { documentId } = await seedDocument(request);
    await openSeededDocument(page, documentId);
    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await expect(dialog).toBeVisible();

    const jsonl = await downloadFromPanel(page, /^JSONL/);
    expect(jsonl.download.suggestedFilename()).toBe("annotations.jsonl");
    const jsonlRows = parseJsonl(jsonl.buffer);
    expect(jsonlRows).toHaveLength(1);
    expect(jsonlRows[0]).toMatchObject({
        document_id: documentId,
        specimen_id: "s1",
        source_paper: "feng2007",
        geo_context_id: SHARED_CONTEXT_ID
    });
    expect(jsonlRows[0].geo_context.sample).toBe("S7");
    expect(jsonlRows[0].evidence[0].evidence_id).toBe("evidence1");

    const csv = await downloadFromPanel(page, /^CSV bundle/);
    expect(csv.download.suggestedFilename()).toBe("annotations-csv.zip");
    const csvEntries = readZipEntries(csv.buffer);
    expect(Object.keys(csvEntries).sort()).toEqual(["evidence.csv", "geo_contexts.csv", "specimens.csv"]);
    expect(csvEntries["specimens.csv"].toString("utf8")).toContain("s1");
    expect(csvEntries["specimens.csv"].toString("utf8")).toContain("feng2007");
    expect(csvEntries["evidence.csv"].toString("utf8")).toContain("evidence1");
    expect(csvEntries["geo_contexts.csv"].toString("utf8")).toContain("S7");

    const excel = await downloadFromPanel(page, /^Excel/);
    expect(excel.download.suggestedFilename()).toBe("annotations.xlsx");
    const excelEntries = readZipEntries(excel.buffer);
    expect(Object.keys(excelEntries)).toContain("xl/workbook.xml");
    const workbookXml = Object.entries(excelEntries)
        .filter(([name]) => name.endsWith(".xml"))
        .map(([, content]) => content.toString("utf8"))
        .join("\n");
    expect(workbookXml).toContain('name="specimens"');
    expect(workbookXml).toContain('name="evidence"');
    expect(workbookXml).toContain('name="geo_contexts"');
    expect(workbookXml).toContain("s1");
    expect(workbookXml).toContain("evidence1");
    expect(workbookXml).toContain("S7");
    expect(workbookXml).toContain("feng2007");

    const rlpe = await downloadFromPanel(page, /^RLPE JSONL/);
    expect(rlpe.download.suggestedFilename()).toBe("annotations-rlpe.jsonl");
    const rlpeRows = parseJsonl(rlpe.buffer);
    expect(rlpeRows).toHaveLength(1);
    expect(rlpeRows[0]).toMatchObject({
        paper_id: "feng2007",
        figure_id: "fig1",
        panel_id: "A",
        geology_context_id: SHARED_CONTEXT_ID,
        sample_id: "S7",
        bbox: [1, 2, 11, 22],
        extraction_method: "manual_annotation",
        image_verified: false
    });
    const provenance = rlpeRows[0].metadata.llm_diagnostic;
    expect(provenance).toMatchObject({
        source: "annotation",
        source_paper: "feng2007",
        document_id: documentId,
        specimen_id: "s1",
        region_id: "r1",
        geo_context_id: SHARED_CONTEXT_ID
    });
    expect(provenance.evidence[0].evidence_id).toBe("evidence1");
});

test("API key mode sends X-API-Key for upload, PDF load, events and export", async ({ page, request }) => {
    const apiKey = "e2e-api-key";
    const capturedRequests = [];
    await page.addInitScript(({ key, value }) => {
        localStorage.setItem(key, value);
    }, { key: API_KEY_STORAGE_KEY, value: apiKey });
    await page.route("**/annotations/**", async (route) => {
        capturedRequests.push({
            method: route.request().method(),
            url: route.request().url(),
            headers: await route.request().allHeaders()
        });
        await route.continue();
    });

    await page.goto("/web/annotation.html");
    await page.locator("#pdf-input").setInputFiles(samplePdf);
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();

    const documentId = await page.evaluate((key) => {
        const saved = JSON.parse(sessionStorage.getItem(key) || "null");
        return saved?.documentId;
    }, SESSION_DOCUMENT_KEY);
    expect(typeof documentId).toBe("string");

    await drawSpecimen(page);
    const initialState = await readAnnotationState(request, documentId);
    const specimenId = Object.keys(initialState.specimen_cards)[0];
    expect(typeof specimenId).toBe("string");

    const species = page.getByLabel("种", { exact: true });
    await species.fill("species");
    await species.press("Tab");
    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenId]?.species;
    }).toBe("species");

    await page.getByRole("button", { name: "导出", exact: true }).click();
    const exported = await downloadFromPanel(page, /^JSONL/);
    expect(exported.download.suggestedFilename()).toBe("annotations.jsonl");
    expect(parseJsonl(exported.buffer)[0].specimen_id).toBe(specimenId);

    const paths = capturedRequests.map((entry) => new URL(entry.url).pathname);
    expect(capturedRequests.some((entry) => entry.method === "POST" && new URL(entry.url).pathname === "/annotations/documents")).toBe(true);
    expect(capturedRequests.some((entry) => entry.method === "GET" && new URL(entry.url).pathname.endsWith("/file"))).toBe(true);
    expect(capturedRequests.some((entry) => entry.method === "POST" && new URL(entry.url).pathname === "/annotations/events")).toBe(true);
    expect(paths.some((pathname) => pathname.endsWith("/validation"))).toBe(true);
    expect(paths).toContain("/annotations/export");
    for (const entry of capturedRequests) {
        expect(entry.headers["x-api-key"], `${entry.method} ${entry.url} missing X-API-Key`).toBe(apiKey);
    }
});

test("export panel prefills author year and downloads image zip", async ({ page, request }) => {
    const { documentId } = await seedDocument(request, { linkContext: false });
    await openSeededDocument(page, documentId);
    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await expect(dialog).toBeVisible();
    const authorInput = dialog.locator("#export-author-year");
    await expect.poll(async () => authorInput.inputValue()).not.toBe("");
    await authorInput.fill("Carter&Orchard2013");

    const images = await downloadFromPanel(page, /^分割图像 ZIP/);
    expect(images.download.suggestedFilename()).toBe("annotations-images.zip");
    const entries = readZipEntries(images.buffer);
    const names = Object.keys(entries);
    const pngNames = names.filter((name) => name.endsWith(".png"));
    expect(pngNames).toHaveLength(1);
    expect(pngNames[0]).toMatch(/^Species-one_species_Carter&Orchard2013_plate_a\.png$/);
    expect(names).toContain("manifest.csv");
    expect(entries["manifest.csv"].toString("utf8")).toContain("Carter&Orchard2013");
});

test("copy specimen copies taxon, geo snapshot and evidence without touching source", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);

    await specimenButton(page, 1).click();
    const copyButton = page.getByRole("button", { name: "从其他标本复制…", exact: true });
    await expect(copyButton).toBeEnabled();
    await copyButton.click();

    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("button", { name: "复制", exact: true })).toBeDisabled();
    await dialog.getByRole("radio").first().check();
    await expect(dialog).toContainText("证据条目：新增 1 条");
    await expect(dialog).toContainText("目标已有内容");
    await dialog.getByRole("button", { name: "复制", exact: true }).click();

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        const target = state.specimen_cards[specimenIds[1]];
        return [
            target.family,
            target.genus,
            target.species,
            target.geo_context_id,
            target.geo_context_snapshot?.sample,
            target.image_verified,
            target.figure_label
        ];
    }).toEqual(["Species one", "Species one", "species", null, "S7", false, "fig. B"]);

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return Object.values(state.evidence).filter((item) => item.specimen_id === specimenIds[1]);
    }).toHaveLength(1);

    const state = await readAnnotationState(request, documentId);
    const targetEvidence = Object.values(state.evidence).find((item) => item.specimen_id === specimenIds[1]);
    expect(targetEvidence.text_anchor_id ?? targetEvidence.region_id).toBe("r1");
    expect(state.specimen_cards[specimenIds[0]].geo_context_id).toBe(SHARED_CONTEXT_ID);
    expect(Object.values(state.evidence).filter((item) => item.specimen_id === specimenIds[0])).toHaveLength(1);
});

test("copy specimen flushes a restored source draft before preview and copy", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);
    await delayInputDraftDebounce(page, 60000);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: specimenIds[0],
        field: "genus",
        value: "Restored source genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();

    await specimenButton(page, 0).click();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Restored source genus");
    await specimenButton(page, 1).click();
    await page.getByRole("button", { name: "从其他标本复制…", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await dialog.getByRole("radio").first().check();
    await expect(dialog).toContainText("科/属/种：Species one / Restored source genus / species");
    await dialog.getByRole("button", { name: "复制", exact: true }).click();

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenIds[1]]?.genus;
    }).toBe("Restored source genus");
    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenIds[0]]?.genus;
    }).toBe("Restored source genus");
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Restored source genus");
    const drafts = await readInputDrafts(page);
    expect(drafts.some((draft) => draft.document_id === documentId
        && draft.aggregate_id === specimenIds[0]
        && draft.field === "genus")).toBe(false);
});

test("copy specimen flushes a restored target draft so it cannot overwrite the copy", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);
    await delayInputDraftDebounce(page, 60000);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: specimenIds[1],
        field: "genus",
        value: "Restored target genus"
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();

    await specimenButton(page, 1).click();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Restored target genus");
    await page.getByRole("button", { name: "从其他标本复制…", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await dialog.getByRole("radio").first().check();
    await expect(dialog).toContainText("科/属/种：Species one / Species one / species");
    await expect(dialog).toContainText("目标已有内容");
    await dialog.getByRole("button", { name: "复制", exact: true }).click();

    await expect.poll(async () => {
        const state = await readAnnotationState(request, documentId);
        return state.specimen_cards[specimenIds[1]]?.genus;
    }).toBe("Species one");
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Species one");
    const drafts = await readInputDrafts(page);
    expect(drafts.some((draft) => draft.document_id === documentId
        && draft.aggregate_id === specimenIds[1]
        && draft.field === "genus")).toBe(false);
});

test("copy specimen ignores a stale session after switching documents", async ({ page, request }) => {
    const sourceDocument = await seedDocument(request, { specimenCount: 2, linkContext: true });
    const nextDocument = await seedDocument(request, { specimenCount: 2, linkContext: true });
    const updateGenus = async (specimenId, genus) => {
        nextDocument.revision = await appendEvent(request, nextDocument.documentId, {
            event_id: `seed-${randomUUID()}`,
            document_id: nextDocument.documentId,
            aggregate_type: "specimen_card",
            aggregate_id: specimenId,
            operation: "update",
            payload: { genus },
            base_revision: nextDocument.revision,
            timestamp: new Date().toISOString()
        });
    };
    await updateGenus(nextDocument.specimenIds[0], "B source genus");
    await updateGenus(nextDocument.specimenIds[1], "B target genus");
    await openSeededDocument(page, sourceDocument.documentId);
    await page.route("**/annotations/documents", async (route) => {
        if (route.request().method() === "POST") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ document_id: nextDocument.documentId })
            });
            return;
        }
        await route.continue();
    });

    let releaseCopy;
    const copyGate = new Promise((resolve) => { releaseCopy = resolve; });
    let markCopyStarted;
    const copyStarted = new Promise((resolve) => { markCopyStarted = resolve; });
    await page.route("**/annotations/events", async (route) => {
        const event = route.request().postDataJSON();
        if (event.document_id === sourceDocument.documentId
            && event.aggregate_type === "specimen_card"
            && event.operation === "update"
            && event.payload?.geo_context_id === null) {
            markCopyStarted();
            await copyGate;
        }
        await route.continue();
    });

    await specimenButton(page, 1).click();
    await page.getByRole("button", { name: "从其他标本复制…", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await dialog.getByRole("radio").first().check();
    const copyResponsePromise = page.waitForResponse((response) => {
        if (response.request().method() !== "POST" || !response.url().endsWith("/annotations/events")) return false;
        const event = response.request().postDataJSON();
        return event.document_id === sourceDocument.documentId
            && event.aggregate_type === "specimen_card"
            && event.operation === "update";
    });
    await dialog.getByRole("button", { name: "复制", exact: true }).click();
    await copyStarted;

    await page.locator("#pdf-input").setInputFiles(samplePdf);
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();
    await expect(specimenButton(page, 1)).toBeVisible();
    await expect(page.locator("#save-status")).toContainText(`revision ${nextDocument.revision}`);

    await specimenButton(page, 1).click();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("B target genus");
    await page.getByRole("button", { name: "从其他标本复制…", exact: true }).click();
    const nextDialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await nextDialog.getByRole("radio").first().check();
    await nextDialog.getByRole("button", { name: "复制", exact: true }).click();

    releaseCopy();
    const copyResponse = await copyResponsePromise;
    await copyResponse.finished();
    await page.evaluate(() => new Promise((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(resolve));
    }));

    await expect.poll(async () => {
        const state = await readAnnotationState(request, sourceDocument.documentId);
        return state.specimen_cards[sourceDocument.specimenIds[1]]?.geo_context_id;
    }).toBeNull();
    await expect.poll(async () => {
        const state = await readAnnotationState(request, nextDocument.documentId);
        return state.specimen_cards[nextDocument.specimenIds[1]]?.genus;
    }).toBe("B source genus");
    const completedSourceState = await readAnnotationState(request, sourceDocument.documentId);
    const completedNextState = await readAnnotationState(request, nextDocument.documentId);
    await expect(page.locator("#save-status")).toContainText(`revision ${completedNextState.revision}`);
    await expect(page.locator("#save-status")).not.toContainText(`revision ${completedSourceState.revision}`);
});

test("copy specimen aborts when an IndexedDB draft delete fails", async ({ page, request }) => {
    const { documentId, specimenIds } = await seedDocument(request, { specimenCount: 2, linkContext: true });
    await openSeededDocument(page, documentId);
    await delayInputDraftDebounce(page, 60000);
    await failInputDraftDeletes(page);
    await seedInputDraft(page, {
        document_id: documentId,
        aggregate_type: "specimen_card",
        aggregate_id: specimenIds[1],
        field: "genus",
        value: "Restored target genus"
    });
    const events = [];
    await page.route("**/annotations/events", async (route) => {
        events.push(route.request().postDataJSON());
        await route.continue();
    });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(specimenButton(page, 0)).toBeVisible();

    await specimenButton(page, 1).click();
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Restored target genus");
    await page.getByRole("button", { name: "从其他标本复制…", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "从其他标本复制", exact: true });
    await dialog.getByRole("radio").first().check();

    await expect(dialog).toContainText("无法复制：");
    await expect(dialog).toContainText("清理输入草稿失败");
    await expect(dialog.getByRole("button", { name: "复制", exact: true })).toBeDisabled();
    expect(events.some((event) => event.document_id === documentId
        && event.payload?.geo_context_id === null)).toBe(false);
    const drafts = await readInputDrafts(page);
    expect(drafts.some((draft) => draft.document_id === documentId
        && draft.aggregate_id === specimenIds[1]
        && draft.field === "genus")).toBe(true);
    const state = await readAnnotationState(request, documentId);
    expect(state.specimen_cards[specimenIds[1]].geo_context_id).toBe(SHARED_CONTEXT_ID);
});
