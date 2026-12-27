import path from "node:path";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");


test.describe("high-DPI PDF rendering", () => {
    test.use({ deviceScaleFactor: 2 });

    test("canvas backing store matches device pixel ratio", async ({ page }) => {
        await page.goto("/web/annotation.html");
        await page.locator("#pdf-input").setInputFiles(samplePdf);
        await page.locator("#import-button").click();
        await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
        await expect(page.locator("#pdf-loading")).toBeHidden();

        const metrics = await page.locator("#pdf-canvas-host canvas").evaluate((canvas) => ({
            width: canvas.width,
            height: canvas.height,
            cssWidth: canvas.getBoundingClientRect().width,
            cssHeight: canvas.getBoundingClientRect().height,
            dpr: window.devicePixelRatio
        }));
        expect(metrics.dpr).toBe(2);
        expect(metrics.width).toBe(Math.ceil(metrics.cssWidth * metrics.dpr));
        expect(metrics.height).toBe(Math.ceil(metrics.cssHeight * metrics.dpr));
    });
});

test("draw specimen box and create card", async ({ page }) => {
    await page.goto("/web/annotation.html");
    await page.locator("#pdf-input").setInputFiles(samplePdf);
    await page.locator("#import-button").click();

    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await page.getByRole("button", { name: "框选", exact: true }).click();

    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) {
        throw new Error("PDF overlay has no bounding box");
    }

    const startX = box.x + 100;
    const startY = box.y + 120;
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + 80, startY + 60, { steps: 5 });
    await page.mouse.up();

    const tree = page.locator("#document-tree");
    await expect(tree.getByText("未命名 未命名", { exact: true })).toBeVisible();
    await expect(page.locator('input[name="family"]')).toHaveValue("");

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(tree.getByText("未命名 未命名", { exact: true })).toBeVisible();
});

test("document tree shows the extracted paper title instead of the UUID", async ({ page }) => {
    await page.goto("/web/annotation.html");
    await page.getByLabel("选择 PDF").setInputFiles(samplePdf);
    const uploadResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/documents";
    });
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    const payload = await (await uploadResponse).json();
    expect(payload.title).toBeTruthy();

    const title = page.locator("#document-tree .tree-document-title strong");
    await expect(title).toHaveText(payload.title);
    await expect(title).not.toHaveText(payload.document_id);
    await expect(page.locator("#document-tree")).not.toContainText(payload.document_id);
});

test("restored document uses the server title instead of a stale session filename", async ({ page }) => {
    await page.goto("/web/annotation.html");
    await page.getByLabel("选择 PDF").setInputFiles(samplePdf);
    const uploadResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/documents"
    ));
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    const payload = await (await uploadResponse).json();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();

    await page.evaluate(({ documentId, filename }) => {
        sessionStorage.setItem("rlpe.annotationSessionDocument", JSON.stringify({
            documentId,
            title: filename,
            filename
        }));
    }, { documentId: payload.document_id, filename: payload.filename });
    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#document-tree .tree-document-title strong")).toHaveText(payload.title);
});

test("consecutive specimen boxes keep revision and restore selection after reload", async ({ page }) => {
    const events = [];
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events") {
            events.push(request.postDataJSON());
        }
    });
    await page.goto("/web/annotation.html");
    await page.locator("#pdf-input").setInputFiles(samplePdf);
    await page.locator("#import-button").click();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await page.getByRole("button", { name: "框选", exact: true }).click();

    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) throw new Error("PDF overlay has no bounding box");
    const draw = async (x, y) => {
        await page.mouse.move(box.x + x, box.y + y);
        await page.mouse.down();
        await page.mouse.move(box.x + x + 80, box.y + y + 60, { steps: 5 });
        await page.mouse.up();
    };

    const unnamedCards = page.locator("#document-tree").getByRole("button", { name: "未命名 未命名", exact: true });
    await draw(100, 120);
    await expect(unnamedCards).toHaveCount(1);
    await expect(page.locator('input[name="family"]')).toBeEnabled();
    await expect(page.getByRole("button", { name: "选择", exact: true })).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await draw(220, 150);
    await expect(unnamedCards).toHaveCount(2);
    await expect(page.locator('input[name="family"]')).toBeEnabled();
    await expect(page.getByRole("button", { name: "选择", exact: true })).toHaveAttribute("aria-pressed", "true");

    expect(events.map((event) => [event.aggregate_type, event.operation, event.base_revision])).toEqual([
        ["region", "create", 0],
        ["specimen_card", "create", 1],
        ["region", "create", 2],
        ["specimen_card", "create", 3]
    ]);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#document-tree").getByRole("button", { name: "未命名 未命名", exact: true })).toHaveCount(2);
    await expect(page.locator('input[name="family"]')).toBeEnabled();
});

test("newly created specimen box can be fine-tuned immediately with resize handles", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    const specimenId = await createAnnotationCard(page, documentId, { x: 100, y: 120, width: 80, height: 60 });
    const before = await getAnnotationState(page, documentId);
    const regionId = before.specimen_cards[specimenId].region_id;
    const beforeBbox = before.regions[regionId].normalized_bbox;

    await expect(page.getByRole("button", { name: "选择", exact: true })).toHaveAttribute("aria-pressed", "true");
    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) throw new Error("PDF overlay has no bounding box");
    const updateResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "region"
            && request.postDataJSON()?.operation === "update";
    });
    await page.mouse.move(box.x + 180, box.y + 180);
    await page.mouse.down();
    await page.mouse.move(box.x + 210, box.y + 200, { steps: 6 });
    await page.mouse.up();
    const response = await updateResponse;
    expect(response.ok()).toBeTruthy();

    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        return state.regions[regionId].normalized_bbox;
    }).not.toEqual(beforeBbox);
    const after = await getAnnotationState(page, documentId);
    const afterBbox = after.regions[regionId].normalized_bbox;
    expect(afterBbox[0]).toBeCloseTo(beforeBbox[0], 3);
    expect(afterBbox[1]).toBeCloseTo(beforeBbox[1], 3);
    expect(afterBbox[2]).toBeGreaterThan(beforeBbox[2]);
    expect(afterBbox[3]).toBeGreaterThan(beforeBbox[3]);
});

test("selecting a specimen in text tool does not intercept PDF text selection", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await createAnnotationCard(page, documentId);
    await page.getByRole("button", { name: "文本", exact: true }).click();

    const tree = page.locator("#document-tree");
    await tree.getByRole("button", { name: "未命名 未命名", exact: true }).click();
    await expect(page.locator("#pdf-overlay")).toHaveCSS("pointer-events", "none");

    const spans = page.locator(".textLayer span");
    const count = await spans.count();
    for (let index = 0; index < count; index += 1) {
        const span = spans.nth(index);
        if (!(await span.isVisible()) || ((await span.textContent()) || "").trim().length < 2) {
            continue;
        }
        await span.click();
        await expect(page.getByRole("dialog", { name: "新建文本证据" })).toBeVisible();
        return;
    }
    throw new Error("Could not click PDF text after selecting a specimen in text tool");
});

test("specimen selection is preserved when navigating to a page with another card", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    const firstSpecimenId = await createAnnotationCard(page, documentId);

    const tree = page.locator("#document-tree");
    const firstCard = tree.locator(`[data-specimen-id="${firstSpecimenId}"]`);
    await expect(firstCard).toHaveAttribute("aria-pressed", "true");

    await page.locator("#page-select").selectOption("2");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
    const secondSpecimenId = await createAnnotationCard(page, documentId, { x: 220, y: 150 });
    const secondCard = tree.locator(`[data-specimen-id="${secondSpecimenId}"]`);
    await expect(secondCard).toHaveAttribute("aria-pressed", "true");

    await firstCard.click();
    await expect(page.locator("#page-input")).toHaveValue("1");
    await expect(firstCard).toHaveAttribute("aria-pressed", "true");

    await page.locator("#page-select").selectOption("2");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
    await expect(firstCard).toHaveAttribute("aria-pressed", "true");
    await expect(secondCard).toHaveAttribute("aria-pressed", "false");
    await expect(page.locator('input[name="family"]')).toBeEnabled();
});

test("document load selects a default card when no selection exists", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    const firstSpecimenId = await createAnnotationCard(page, documentId);
    await createAnnotationCard(page, documentId, { x: 220, y: 150 });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();

    const tree = page.locator("#document-tree");
    await expect(tree.locator("[data-specimen-id]")).toHaveCount(2);
    await expect(tree.locator(`[data-specimen-id="${firstSpecimenId}"]`)).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator('input[name="family"]')).toBeEnabled();
});

test("specimen inspector uses family genus species figure and stage fields", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await createAnnotationCard(page, documentId);

    await expect(page.getByLabel("科", { exact: true })).toBeEnabled();
    await expect(page.getByLabel("属", { exact: true })).toBeEnabled();
    await expect(page.getByLabel("种", { exact: true })).toBeEnabled();
    await expect(page.getByLabel("分类等级", { exact: true })).toHaveCount(0);
    await expect(page.getByLabel("形态型", { exact: true })).toHaveCount(0);
    await expect(page.getByLabel("图版（Figure / Plate）", { exact: true })).toBeEnabled();
    await expect(page.getByLabel("图版序号", { exact: true })).toBeEnabled();
    await expect(page.locator("#geo-stage")).toContainText("卡尼阶Carnian");
    await expect(page.locator("#geo-stage")).toContainText("诺利阶Norian");

    await page.getByLabel("科", { exact: true }).fill("Family");
    await page.getByLabel("属", { exact: true }).fill("Genus");
    await page.getByLabel("种", { exact: true }).fill("species");
    await page.getByLabel("图版（Figure / Plate）", { exact: true }).fill("Figure 4");
    await page.getByLabel("图版序号", { exact: true }).fill("1");
    await page.getByLabel("国家", { exact: true }).fill("加拿大");
    await page.getByLabel("地区", { exact: true }).fill("British Columbia");
    await page.getByLabel("经度", { exact: true }).fill("-131.5");
    await page.getByLabel("纬度", { exact: true }).fill("53.2");
    await page.locator("#geo-stage").selectOption({ label: "卡尼阶Carnian" });

    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        return [card?.family, card?.genus, card?.species, card?.figure_label, card?.specimen_number];
    }).toEqual(["Family", "Genus", "species", "Figure 4", "1"]);
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        const context = card?.geo_context_snapshot;
        return [context?.country, context?.region, context?.longitude, context?.latitude, context?.stage];
    }).toEqual(["加拿大", "British Columbia", -131.5, 53.2, "卡尼阶Carnian"]);
    const exportedState = await getAnnotationState(page, documentId);
    expect(Object.keys(exportedState.geo_contexts)).toHaveLength(0);
    expect(Object.values(exportedState.specimen_cards)[0].geo_context_id).toBeNull();

    const tree = page.locator("#document-tree");
    await expect(tree.getByRole("button", { name: "Genus species", exact: true })).toBeVisible();
    await createAnnotationCard(page, documentId, { x: 220, y: 150 });
    await page.getByLabel("图版（Figure / Plate）", { exact: true }).fill("Figure 4");
    await page.getByLabel("图版序号", { exact: true }).fill("2");
    await expect(tree.getByRole("button", { name: "图版4 序号2", exact: true })).toBeVisible();
    await expect(tree.getByRole("button", { name: "Genus species", exact: true })).toBeVisible();

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.getByLabel("科", { exact: true })).toHaveValue("Family");
    await expect(page.getByLabel("属", { exact: true })).toHaveValue("Genus");
    await expect(page.getByLabel("种", { exact: true })).toHaveValue("species");
    await expect(page.getByLabel("图版（Figure / Plate）", { exact: true })).toHaveValue("Figure 4");
    await expect(page.getByLabel("图版序号", { exact: true })).toHaveValue("1");
    await expect(page.locator("#geo-stage")).toHaveValue("卡尼阶Carnian");
});

test("specimen label updates immediately from genus and species drafts", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await createAnnotationCard(page, documentId);
    const tree = page.locator("#document-tree");

    await page.getByLabel("属", { exact: true }).fill("InstantGenus");
    await expect(tree.getByRole("button", { name: "InstantGenus", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "实体、关系与证据" })).toContainText("InstantGenus");

    await page.getByLabel("种", { exact: true }).fill("instantissima");
    await expect(tree.getByRole("button", { name: "InstantGenus instantissima", exact: true })).toBeVisible();
});

function createImageOnlyPdf() {
    const chunks = [Buffer.from("%PDF-1.4\n")];
    const offsets = [0];
    const appendObject = (objectNumber, body, stream = null) => {
        offsets[objectNumber] = chunks.reduce((total, chunk) => total + chunk.length, 0);
        chunks.push(Buffer.from(`${objectNumber} 0 obj\n`));
        chunks.push(Buffer.isBuffer(body) ? body : Buffer.from(body));
        if (stream) {
            chunks.push(Buffer.from("\nstream\n"), stream, Buffer.from("\nendstream"));
        }
        chunks.push(Buffer.from("\nendobj\n"));
    };
    const content = Buffer.from("q\n200 0 0 200 0 0 cm\n/Im0 Do\nQ\n");
    const image = Buffer.from([0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255]);
    appendObject(1, "<< /Type /Catalog /Pages 2 0 R >>");
    appendObject(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    appendObject(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>");
    appendObject(4, "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>", image);
    appendObject(5, `<< /Length ${content.length} >>`, content);
    const xrefOffset = chunks.reduce((total, chunk) => total + chunk.length, 0);
    chunks.push(Buffer.from("xref\n0 6\n0000000000 65535 f \n"));
    for (let objectNumber = 1; objectNumber <= 5; objectNumber += 1) {
        chunks.push(Buffer.from(`${String(offsets[objectNumber]).padStart(10, "0")} 00000 n \n`));
    }
    chunks.push(Buffer.from(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`));
    return Buffer.concat(chunks);
}

test("OCR span click serializes text_anchor before evidence", async ({ page }) => {
    const ocrText = "E2E OCR radiolaria";
    await page.route(/\/annotations\/documents\/([^/]+)\/pages\/1$/, async (route) => {
        const documentId = route.request().url().match(/\/annotations\/documents\/([^/]+)\/pages\/1$/)?.[1]
            || "ocr-document";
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
                ocr_spans: [{ text: ocrText, bbox: [30, 40, 220, 80], confidence: 0.88 }],
                text_layer_status: "ocr"
            })
        });
    });

    await page.goto("/web/annotation.html");
    await page.locator("#pdf-input").setInputFiles({
        name: "ocr-page.pdf",
        mimeType: "application/pdf",
        buffer: createImageOnlyPdf()
    });
    await page.locator("#import-button").click();
    await expect(page.locator(".ocr-text-span")).toHaveText(ocrText);
    await expect(page.locator("#pdf-loading")).toBeHidden();

    await page.getByRole("button", { name: "框选", exact: true }).click();
    const overlay = page.locator("#pdf-overlay");
    const box = await overlay.boundingBox();
    if (!box) {
        throw new Error("PDF overlay has no bounding box");
    }
    await page.mouse.move(box.x + 60, box.y + 100);
    await page.mouse.down();
    await page.mouse.move(box.x + 150, box.y + 170, { steps: 5 });
    await page.mouse.up();
    await expect(page.locator("#document-tree").getByRole("button", { name: /未命名 未命名|图版/ })).toBeVisible();
    await expect(page.getByRole("dialog")).toHaveCount(0);

    const events = [];
    const recordEvent = (request) => {
        if (request.method() !== "POST" || new URL(request.url()).pathname !== "/annotations/events") {
            return;
        }
        events.push(request.postDataJSON());
    };
    page.on("request", recordEvent);

    await page.getByRole("button", { name: "文本", exact: true }).click();
    await page.locator(".ocr-text-span").click();
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    const evidenceResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "evidence"
    ));
    const backfillResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "specimen_card"
        && response.request().postDataJSON()?.payload?.author === ocrText
    ));
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;
    await backfillResponse;
    await expect(dialog).toBeHidden();
    page.off("request", recordEvent);

    expect(events.map((event) => event.aggregate_type)).toEqual(["text_anchor", "evidence", "specimen_card"]);
    expect(events[1].base_revision).toBe(events[0].base_revision + 1);
    expect(events[2].base_revision).toBe(events[1].base_revision + 1);
    expect(events[0].payload).toMatchObject({
        page_id: "p1",
        text: ocrText,
        source_kind: "ocr",
        confidence: 0.88
    });
    expect(events[1].payload).toMatchObject({
        source_kind: "text",
        value_json: ocrText,
        source_note: ocrText
    });
    expect(events[2].payload).toMatchObject({ author: ocrText });

    await page.getByRole("button", { name: "证据", exact: true }).click();
    await expect(page.locator("#evidence-content")).toContainText(ocrText);
});


async function importAnnotationDocument(page, file = samplePdf) {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.getByLabel("选择 PDF").setInputFiles(file);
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

async function getAnnotationState(page, documentId) {
    const response = await page.request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    expect(response.ok()).toBeTruthy();
    return response.json();
}

async function drawAnnotationRectangle(page, { x = 100, y = 120, width = 80, height = 60 } = {}) {
    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) {
        throw new Error("PDF overlay has no bounding box");
    }
    const startX = box.x + Math.max(0, Math.min(x, box.width - width - 1));
    const startY = box.y + Math.max(0, Math.min(y, box.height - height - 1));
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + width, startY + height, { steps: 6 });
    await page.mouse.up();
}

async function createAnnotationCard(page, documentId, rectangle = {}) {
    const before = await getAnnotationState(page, documentId);
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page, rectangle);
    await expect(page.getByLabel("科")).toBeEnabled();
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        return Object.keys(state.specimen_cards).length;
    }).toBe(Object.keys(before.specimen_cards).length + 1);
    const after = await getAnnotationState(page, documentId);
    return Object.keys(after.specimen_cards).find((id) => !before.specimen_cards[id]);
}

async function selectPdfTextSpan(page, textToken = "") {
    await page.getByRole("button", { name: "文本", exact: true }).click();
    const spans = page.locator(".textLayer span");
    await expect(spans.first()).toBeAttached();
    let target = null;
    if (textToken) {
        target = spans.filter({ hasText: textToken }).first();
        await expect(target).toBeVisible();
    } else {
        const count = await spans.count();
        for (let index = 0; index < count; index += 1) {
            const candidate = spans.nth(index);
            if (await candidate.isVisible() && ((await candidate.textContent()) || "").trim()) {
                target = candidate;
                break;
            }
        }
    }
    if (!target) {
        throw new Error("Could not find a visible PDF text span");
    }
    const rawText = await target.evaluate((element) => {
        const range = document.createRange();
        range.selectNodeContents(element);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        element.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
        return element.textContent || "";
    });
    return { rawText, text: rawText.trim() };
}

function createOcrBoundaryPdf({ rotation = 0, userUnit = 1 } = {}) {
    const chunks = [Buffer.from("%PDF-1.6\n")];
    const offsets = [0];
    const appendObject = (objectNumber, body, stream = null) => {
        offsets[objectNumber] = chunks.reduce((total, chunk) => total + chunk.length, 0);
        chunks.push(Buffer.from(`${objectNumber} 0 obj\n`));
        chunks.push(Buffer.isBuffer(body) ? body : Buffer.from(body));
        if (stream) {
            chunks.push(Buffer.from("\nstream\n"), stream, Buffer.from("\nendstream\n"));
        }
        chunks.push(Buffer.from("\nendobj\n"));
    };
    const content = Buffer.from("q\n200 0 0 100 0 0 cm\n/Im0 Do\nQ\n");
    const image = Buffer.from([0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255]);
    appendObject(1, "<< /Type /Catalog /Pages 2 0 R >>");
    appendObject(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    appendObject(3, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Rotate ${rotation} /UserUnit ${userUnit} /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`);
    appendObject(4, "<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>", image);
    appendObject(5, `<< /Length ${content.length} >>`, content);
    const xrefOffset = chunks.reduce((total, chunk) => total + chunk.length, 0);
    chunks.push(Buffer.from("xref\n0 6\n0000000000 65535 f \n"));
    for (let objectNumber = 1; objectNumber <= 5; objectNumber += 1) {
        chunks.push(Buffer.from(`${String(offsets[objectNumber]).padStart(10, "0")} 00000 n \n`));
    }
    chunks.push(Buffer.from(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`));
    return Buffer.concat(chunks);
}

async function mockOcrPage(page, { rotation = 0, userUnit = 1, spans }) {
    const rotated = rotation % 180 !== 0;
    const width = Math.round((rotated ? 100 : 200) * userUnit * 1.5);
    const height = Math.round((rotated ? 200 : 100) * userUnit * 1.5);
    await page.route(/\/annotations\/documents\/[^/]+\/pages\/1$/, async (route) => {
        const documentId = route.request().url().match(/\/annotations\/documents\/([^/]+)\/pages\/1$/)?.[1]
            || "ocr-document";
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({
                document_id: documentId,
                page_no: 1,
                width,
                height,
                rotation,
                image_url: "",
                text_spans: [],
                ocr_spans: spans,
                text_layer_status: "ocr"
            })
        });
    });
    return { width, height };
}

test("evidence popover keeps the page and specimen captured when opened", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    const firstCardId = await createAnnotationCard(page, documentId);
    await page.locator("#page-input").fill("2");
    await page.locator("#page-input").press("Enter");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
    const secondCardId = await createAnnotationCard(page, documentId);
    await page.locator("#page-input").fill("1");
    await page.locator("#page-input").press("Enter");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 1 页");
    await page.locator(`#document-tree [data-specimen-id="${firstCardId}"]`).click();
    await expect(page.locator(`#document-tree [data-specimen-id="${firstCardId}"]`)).toHaveAttribute("aria-pressed", "true");

    const { text } = await selectPdfTextSpan(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    await dialog.getByLabel("具体数值").fill(text);

    await page.locator("#next-page").evaluate((button) => button.click());
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
    await expect(page.locator("#document-tree").getByRole("button", { name: /未命名 未命名|图版/ })).toHaveCount(2);

    const events = [];
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events") {
            events.push(request.postDataJSON());
        }
    });
    const evidenceResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "evidence"
    ));
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;

    const state = await getAnnotationState(page, documentId);
    const anchorEvent = events.find((event) => event.aggregate_type === "text_anchor");
    const evidenceEvent = events.find((event) => event.aggregate_type === "evidence");
    expect(anchorEvent.payload.page_id).toBe("p1");
    expect(evidenceEvent.payload.specimen_id).toBe(firstCardId);
    expect(evidenceEvent.payload.specimen_id).not.toBe(secondCardId);
    expect(state.text_anchors[evidenceEvent.payload.text_anchor_id].page_id).toBe("p1");
});

test("switching documents cancels an open evidence popover", async ({ page }) => {
    await importAnnotationDocument(page);
    await page.getByRole("button", { name: "图表", exact: true }).click();
    await drawAnnotationRectangle(page);
    const dialog = page.getByRole("dialog", { name: "新建图表证据" });
    await expect(dialog).toBeVisible();

    await page.getByLabel("选择 PDF").setInputFiles(samplePdf);
    const uploadResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/documents"
    ));
    await page.locator("#import-button").evaluate((button) => button.click());
    const response = await uploadResponse;
    expect(response.ok()).toBeTruthy();
    await expect(dialog).toHaveCount(0);
});

test("failed evidence compensation restores the latest revision and diagnostics", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await createAnnotationCard(page, documentId);
    const { text } = await selectPdfTextSpan(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    await dialog.getByLabel("具体数值").fill(text);

    const events = [];
    const diagnosticPromises = [];
    page.on("console", (message) => {
        if (message.type() === "error" && message.text().includes("Evidence save failed")) {
            const errorArgument = message.args()[1];
            if (errorArgument) {
                diagnosticPromises.push(errorArgument.evaluate((error) => ({
                    name: error.name,
                    message: error.message,
                    compensationError: error.compensationError ? {
                        name: error.compensationError.name,
                        message: error.compensationError.message,
                        revision: error.compensationError.revision,
                        failures: error.compensationError.failures
                    } : null
                })).catch(() => null));
            }
        }
    });
    await page.route("**/annotations/events", async (route) => {
        const request = route.request();
        const event = request.postDataJSON();
        events.push(event);
        if (event.aggregate_type === "evidence" && event.operation === "create") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 2, aggregate_id: event.aggregate_id, error: "injected_evidence_failure" })
            });
        } else if (event.aggregate_type === "text_anchor" && event.operation === "delete") {
            await route.fulfill({
                status: 200,
                contentType: "application/json",
                body: JSON.stringify({ ok: false, revision: 7, aggregate_id: event.aggregate_id, error: "injected_compensation_failure" })
            });
        } else {
            await route.continue();
        }
    });

    const deletionResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "text_anchor"
        && response.request().postDataJSON()?.operation === "delete"
    ));
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await deletionResponse;
    await expect(dialog).toContainText("injected_evidence_failure");
    await expect(dialog).toContainText("injected_compensation_failure");
    await expect.poll(async () => (await Promise.all(diagnosticPromises)).filter(Boolean).length).toBe(1);
    await dialog.getByRole("button", { name: "取消", exact: true }).click();

    const taxonInput = page.locator('input[name="family"]');
    const updateResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "specimen_card"
        && response.request().postDataJSON()?.operation === "update"
    ));
    await taxonInput.fill("After compensation failure");
    await taxonInput.press("Tab");
    await updateResponse;

    const updateEvent = events.find((event) => event.aggregate_type === "specimen_card" && event.operation === "update");
    expect(updateEvent.base_revision).toBe(7);
    const diagnostics = (await Promise.all(diagnosticPromises)).filter(Boolean);
    expect(diagnostics[0].compensationError).toMatchObject({
        name: "AnnotationCompensationError",
        revision: 7
    });
    expect(diagnostics[0].compensationError.failures[0]).toMatchObject({
        aggregateType: "text_anchor",
        operation: "delete",
        revision: 7,
        message: expect.stringContaining("injected_compensation_failure")
    });
});

for (const scenario of [
    { name: "rotation 90 with UserUnit 2", rotation: 90, userUnit: 2 },
    { name: "rotation 270 with UserUnit 0.5", rotation: 270, userUnit: 0.5 }
]) {
    test(`OCR overlay matches canvas under ${scenario.name}`, async ({ page }) => {
        const normalized = [0.1, 0.2, 0.4, 0.6];
        const expected = {
            width: (scenario.rotation % 180 !== 0 ? 100 : 200) * scenario.userUnit * 1.5,
            height: (scenario.rotation % 180 !== 0 ? 200 : 100) * scenario.userUnit * 1.5
        };
        await mockOcrPage(page, {
            ...scenario,
            spans: [{
                text: "rotated OCR",
                bbox: [
                    normalized[0] * expected.width,
                    normalized[1] * expected.height,
                    normalized[2] * expected.width,
                    normalized[3] * expected.height
                ],
                confidence: 0.9
            }]
        });
        await importAnnotationDocument(page, {
            name: "ocr-coordinate.pdf",
            mimeType: "application/pdf",
            buffer: createOcrBoundaryPdf(scenario)
        });
        const measure = () => page.evaluate(() => {
            const host = document.querySelector("#pdf-canvas-host");
            const canvas = host.querySelector("canvas");
            const ocr = document.querySelector(".ocr-text-span");
            const hostRect = host.getBoundingClientRect();
            const ocrRect = ocr.getBoundingClientRect();
            return {
                hostWidth: hostRect.width,
                hostHeight: hostRect.height,
                canvasWidth: canvas.width,
                canvasHeight: canvas.height,
                normalized: [
                    (ocrRect.left - hostRect.left) / hostRect.width,
                    (ocrRect.top - hostRect.top) / hostRect.height,
                    (ocrRect.right - hostRect.left) / hostRect.width,
                    (ocrRect.bottom - hostRect.top) / hostRect.height
                ]
            };
        });
        await expect(page.locator(".ocr-text-span")).toBeVisible();
        const initial = await measure();
        expect(initial.hostWidth).toBeCloseTo(expected.width, 1);
        expect(initial.hostHeight).toBeCloseTo(expected.height, 1);
        expect(initial.canvasWidth).toBe(Math.ceil(expected.width));
        expect(initial.canvasHeight).toBe(Math.ceil(expected.height));
        initial.normalized.forEach((value, index) => expect(value).toBeCloseTo(normalized[index], 2));
    });
}

test("OCR char offsets ignore surrounding whitespace in the page text sequence", async ({ page }) => {
    await mockOcrPage(page, {
        spans: [{ text: "  padded OCR  ", bbox: [30, 30, 120, 60], confidence: 0.9 }]
    });
    const documentId = await importAnnotationDocument(page, {
        name: "ocr-whitespace.pdf",
        mimeType: "application/pdf",
        buffer: createOcrBoundaryPdf()
    });
    await createAnnotationCard(page, documentId);
    await page.getByRole("button", { name: "文本", exact: true }).click();
    await page.locator(".ocr-text-span").click();
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");

    const events = [];
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events") {
            events.push(request.postDataJSON());
        }
    });
    const evidenceResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "evidence"
    ));
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;
    const anchorEvent = events.find((event) => event.aggregate_type === "text_anchor");
    expect(anchorEvent.payload).toMatchObject({
        text: "padded OCR",
        char_start: 2,
        char_end: 12
    });
});
