import path from "node:path";
import { randomUUID } from "node:crypto";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");

const chartCases = [
    {
        preset: "range_chart",
        label: "地层范围图",
        dataType: "age_range",
        values: { start: 100, end: 90, unit: "Ma", uncertainty: "±2" },
        fieldLabels: { start: "起始值", end: "结束值", unit: "单位", uncertainty: "不确定性" },
        summaryToken: "±2"
    },
    {
        preset: "map",
        label: "地图",
        dataType: "locality",
        values: { lon: 116.397, lat: 39.908, place: "E2E 北京", crs: "EPSG:4326" },
        fieldLabels: { lon: "经度", lat: "纬度", place: "地点", crs: "坐标参考系" },
        summaryToken: "E2E 北京"
    },
    {
        preset: "scatter",
        label: "散点/曲线",
        dataType: "measurement",
        values: { x: 1.5, y: 2.5, value: 3.5, unit: "mm", series: "E2E series" },
        fieldLabels: { x: "X 值", y: "Y 值", value: "数值", unit: "单位", series: "系列" },
        summaryToken: "E2E series"
    },
    {
        preset: "table",
        label: "表格/热图",
        dataType: "table_cell",
        values: { table: "TABLE 1", row: "E2E row", column: "E2E column", value: "0.75", page_no: "1" },
        fieldLabels: { table: "表格", row: "行", column: "列", value: "数值", page_no: "表格页码" },
        summaryToken: "E2E row"
    }
];

function evidencePanel(page) {
    return page.getByRole("region", { name: "实体、关系与证据" });
}

async function importPdf(page, file = samplePdf) {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.getByLabel("选择 PDF").setInputFiles(file);

    const uploadResponse = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/documents";
    });
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();

    const response = await uploadResponse;
    expect(response.ok()).toBeTruthy();
    const payload = await response.json();
    expect(payload.document_id).toEqual(expect.any(String));

    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.getByRole("spinbutton", { name: /页码/ })).toHaveValue("1");
    return payload.document_id;
}

async function drawRectangle(page, { x = 100, y = 120, width = 80, height = 60 } = {}) {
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

async function createSpecimenCard(page) {
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawRectangle(page);

    const cardButton = page.locator("#document-tree").getByRole("button", { name: /未命名 未命名|图版/ });
    await expect(cardButton).toBeVisible();
    await expect(page.getByLabel("科")).toBeEnabled();
    return cardButton;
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
    return {
        event: response.request().postDataJSON(),
        result
    };
}

async function getDocumentState(page, documentId) {
    const response = await page.request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    expect(response.ok()).toBeTruthy();
    return response.json();
}

async function addTextEvidence(page, documentId, { evidenceId, anchorId, text, createAnchor = true }) {
    const state = await getDocumentState(page, documentId);
    const specimenId = Object.keys(state.specimen_cards)[0];
    let revision = state.revision;
    if (createAnchor) {
        revision = await postAnnotationEvent(page, {
            documentId,
            aggregateType: "text_anchor",
            aggregateId: anchorId,
            operation: "create",
            payload: {
                page_id: "p1",
                text,
                char_start: 0,
                char_end: text.length,
                bbox_json: [0.1, 0.1, 0.4, 0.2],
                source_kind: "pdf_text"
            },
            baseRevision: revision
        });
    }
    revision = await postAnnotationEvent(page, {
        documentId,
        aggregateType: "evidence",
        aggregateId: evidenceId,
        operation: "create",
        payload: {
            specimen_id: specimenId,
            source_kind: "text",
            text_anchor_id: anchorId,
            data_type: "taxon",
            value_json: text,
            source_note: text
        },
        baseRevision: revision
    });
    return { specimenId, anchorId, evidenceId, revision };
}

async function exportJsonl(page, documentId) {
    const response = await page.request.get(
        `/annotations/export?document_id=${encodeURIComponent(documentId)}&format=jsonl`
    );
    expect(response.ok()).toBeTruthy();
    const text = await response.text();
    return text.trim() ? text.trim().split(/\r?\n/).map((line) => JSON.parse(line)) : [];
}

async function exportRlpeJsonl(page, documentId) {
    const response = await page.request.post("/annotations/export/rlpe", {
        data: { document_id: documentId }
    });
    expect(response.ok()).toBeTruthy();
    const text = await response.text();
    return text.trim() ? text.trim().split(/\r?\n/).map((line) => JSON.parse(line)) : [];
}

async function postAnnotationEvent(page, {
    documentId,
    aggregateType,
    aggregateId,
    operation,
    payload,
    baseRevision
}) {
    const response = await page.request.post("/annotations/events", {
        data: {
            event_id: `e2e_${randomUUID()}`,
            document_id: documentId,
            aggregate_type: aggregateType,
            aggregate_id: aggregateId,
            operation,
            payload,
            base_revision: baseRevision,
            timestamp: new Date().toISOString()
        }
    });
    expect(response.ok()).toBeTruthy();
    const result = await response.json();
    expect(result.ok).toBe(true);
    return result.revision;
}

async function selectPdfText(page) {
    await page.getByRole("button", { name: "文本", exact: true }).click();
    const spans = page.locator(".textLayer span");
    await expect(spans.first()).toBeAttached();

    const count = await spans.count();
    for (let index = 0; index < count; index += 1) {
        const span = spans.nth(index);
        if (!(await span.isVisible())) {
            continue;
        }
        const text = (await span.textContent())?.trim() || "";
        if (text.length < 2) {
            continue;
        }

        await span.scrollIntoViewIfNeeded();
        const box = await span.boundingBox();
        if (!box || box.width < 8 || box.height < 4) {
            continue;
        }

        await page.evaluate(() => window.getSelection()?.removeAllRanges());
        const middleY = box.y + box.height / 2;
        await page.mouse.move(box.x + 1, middleY);
        await page.mouse.down();
        await page.mouse.move(box.x + box.width - 1, middleY, { steps: 8 });
        await page.mouse.up();

        const selectedText = await page.evaluate(() => window.getSelection()?.toString().trim() || "");
        if (selectedText) {
            return selectedText;
        }
    }

    throw new Error("Could not select non-empty text from the PDF text layer");
}

function createPaddedTextPdf() {
    const chunks = [Buffer.from("%PDF-1.4\n")];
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
    // PDF.js trims content-stream boundary spaces; the test adds DOM padding below.
    const content = Buffer.from("BT\n/F1 18 Tf\n20 160 Td\n(padded PDF text) Tj\nET\n");
    appendObject(1, "<< /Type /Catalog /Pages 2 0 R >>");
    appendObject(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    appendObject(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 180] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>");
    appendObject(4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    appendObject(5, `<< /Length ${content.length} >>`, content);
    const xrefOffset = chunks.reduce((total, chunk) => total + chunk.length, 0);
    chunks.push(Buffer.from("xref\n0 6\n0000000000 65535 f \n"));
    for (let objectNumber = 1; objectNumber <= 5; objectNumber += 1) {
        chunks.push(Buffer.from(`${String(offsets[objectNumber]).padStart(10, "0")} 00000 n \n`));
    }
    chunks.push(Buffer.from(`trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`));
    return Buffer.concat(chunks);
}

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
    const image = Buffer.from([
        0, 0, 0,
        255, 255, 255,
        255, 0, 0,
        0, 0, 255
    ]);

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
    chunks.push(Buffer.from(
        `trailer\n<< /Size ${objectCount + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`
    ));
    return Buffer.concat(chunks);
}

test("selected PDF text saves as evidence and survives reload", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);

    const selectedText = await selectPdfText(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    await dialog.getByLabel("具体数值").fill(selectedText);

    const { event } = await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));
    expect(event.payload).toMatchObject({
        source_kind: "text",
        data_type: "author",
        value_json: selectedText,
        source_note: selectedText
    });
    expect(event.payload.text_anchor_id).toEqual(expect.any(String));
    expect(event.payload.specimen_id).toEqual(expect.any(String));

    const state = await getDocumentState(page, documentId);
    expect(state.text_anchors[event.payload.text_anchor_id]).toMatchObject({
        page_id: "p1",
        source_kind: "pdf_text"
    });
    expect(state.text_anchors[event.payload.text_anchor_id].bbox_json).toHaveLength(4);

    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();
    await expect(evidencePanel(page)).toContainText(selectedText);

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();
    await expect(evidencePanel(page)).toContainText(selectedText);
});

test("PDF text selection trims char offsets with surrounding whitespace", async ({ page }) => {
    const documentId = await importPdf(page, {
        name: "padded-text.pdf",
        mimeType: "application/pdf",
        buffer: createPaddedTextPdf()
    });
    await createSpecimenCard(page);
    await page.getByRole("button", { name: "文本", exact: true }).click();

    const span = page.locator(".textLayer span").first();
    await expect(span).toBeVisible();
    const rawText = await span.evaluate(async (element) => {
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        const originalCapture = PDFViewer.prototype.captureTextSelection;
        let viewer = null;
        PDFViewer.prototype.captureTextSelection = function patchedCapture(...args) {
            viewer = this;
            return originalCapture.apply(this, args);
        };
        const selection = window.getSelection();
        const selectSpan = () => {
            const range = document.createRange();
            range.selectNodeContents(element);
            selection.removeAllRanges();
            selection.addRange(range);
            element.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
        };

        selectSpan();
        const itemIndex = Number(element.dataset.pdfTextIndex);
        viewer.textItems[itemIndex].str = "  padded PDF text  ";
        viewer.pageText = viewer.textItems.map((item) => item.str).join("\n");
        viewer.textItemOffsets = [];
        let textOffset = 0;
        for (const item of viewer.textItems) {
            viewer.textItemOffsets.push(textOffset);
            textOffset += item.str.length + 1;
        }
        element.textContent = "  padded PDF text  ";
        selectSpan();
        const selectedText = selection.toString();
        PDFViewer.prototype.captureTextSelection = originalCapture;
        return selectedText;
    });
    expect(rawText).toBe("  padded PDF text  ");
    await expect(page.getByRole("dialog", { name: "新建文本证据" })).toBeVisible();
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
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
        text: "padded PDF text",
        char_start: 2,
        char_end: 17
    });
    const state = await getDocumentState(page, documentId);
    expect(state.text_anchors[anchorEvent.aggregate_id]).toMatchObject({
        text: "padded PDF text",
        char_start: 2,
        char_end: 17
    });
});

test("evidence panel uses Chinese labels in entity and relation views", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    const text = "中文证据标签";
    await addTextEvidence(page, documentId, { evidenceId: "label_evidence", anchorId: "label_anchor", text });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();

    await evidencePanel(page).getByRole("button", { name: "实体", exact: true }).click();
    await expect(evidencePanel(page)).toContainText("证据 ·");
    await expect(evidencePanel(page)).toContainText(text);
    await expect(evidencePanel(page)).not.toContainText("Evidence ·");

    await evidencePanel(page).getByRole("button", { name: "关系", exact: true }).click();
    await expect(evidencePanel(page)).toContainText("标本卡 → 证据 · label_evidence");
    await expect(evidencePanel(page)).not.toContainText("标本卡 → Evidence");
});

test("deleting evidence confirms and removes its orphan text anchor", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    const text = "待删除证据";
    const { specimenId } = await addTextEvidence(page, documentId, {
        evidenceId: "delete_evidence",
        anchorId: "delete_anchor",
        text
    });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();

    const deleteButton = evidencePanel(page).getByRole("button", { name: /^删除证据：/ });
    await expect(deleteButton).toBeVisible();

    page.once("dialog", (dialog) => dialog.dismiss());
    await deleteButton.click();
    await expect(evidencePanel(page)).toContainText(text);

    const evidenceDelete = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence"
            && request.postDataJSON()?.operation === "delete";
    });
    const anchorDelete = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "text_anchor"
            && request.postDataJSON()?.operation === "delete";
    });
    page.once("dialog", (dialog) => dialog.accept());
    await deleteButton.click();
    await Promise.all([evidenceDelete, anchorDelete]);

    await expect(evidencePanel(page)).not.toContainText(text);
    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        return {
            evidence: Object.keys(state.evidence).length,
            anchor: Boolean(state.text_anchors.delete_anchor),
            region: Boolean(state.regions[state.specimen_cards[specimenId].region_id])
        };
    }).toEqual({ evidence: 0, anchor: false, region: true });
});

test("deleting one evidence preserves a text anchor shared by another", async ({ page }) => {
    const browserErrors = [];
    page.on("console", (message) => {
        if (message.type() === "error" && !message.text().includes("frame-ancestors")) {
            browserErrors.push(`console: ${message.text()}`);
        }
    });
    page.on("pageerror", (error) => browserErrors.push(`pageerror: ${error.message}`));
    page.on("crash", () => browserErrors.push("page crashed"));

    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    const text = "共享文本锚点";
    await addTextEvidence(page, documentId, { evidenceId: "shared_evidence_a", anchorId: "shared_anchor", text });
    await addTextEvidence(page, documentId, {
        evidenceId: "shared_evidence_b",
        anchorId: "shared_anchor",
        text,
        createAnchor: false
    });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();

    const evidenceDelete = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "evidence"
            && request.postDataJSON()?.operation === "delete";
    });
    page.once("dialog", (dialog) => dialog.accept());
    await evidencePanel(page).getByRole("button", { name: /^删除证据：/ }).first().click();
    await evidenceDelete;

    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        return {
            evidence: Object.keys(state.evidence).sort(),
            anchor: Boolean(state.text_anchors.shared_anchor)
        };
    }).toEqual({ evidence: ["shared_evidence_b"], anchor: true });
    await expect(evidencePanel(page).getByRole("button", { name: /^删除证据：/ })).toHaveCount(1);
    expect(browserErrors).toEqual([]);
});

test("deleting evidence removes an orphan region", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    const state = await getDocumentState(page, documentId);
    const specimenId = Object.keys(state.specimen_cards)[0];
    let revision = state.revision;
    revision = await postAnnotationEvent(page, {
        documentId,
        aggregateType: "region",
        aggregateId: "orphan_region",
        operation: "create",
        payload: {
            page_id: "p1",
            geometry_type: "rectangle",
            geometry_json: { type: "rectangle", x: 0.4, y: 0.4, width: 0.2, height: 0.2 },
            normalized_bbox: [0.4, 0.4, 0.6, 0.6],
            pdf_bbox: [40, 40, 60, 60]
        },
        baseRevision: revision
    });
    await postAnnotationEvent(page, {
        documentId,
        aggregateType: "evidence",
        aggregateId: "region_evidence",
        operation: "create",
        payload: {
            specimen_id: specimenId,
            source_kind: "region",
            region_id: "orphan_region",
            data_type: "measurement",
            value_json: { value: 1, unit: "mm" }
        },
        baseRevision: revision
    });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();

    const regionDelete = page.waitForResponse((response) => {
        const request = response.request();
        return request.method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events"
            && request.postDataJSON()?.aggregate_type === "region"
            && request.postDataJSON()?.operation === "delete";
    });
    page.once("dialog", (dialog) => dialog.accept());
    await evidencePanel(page).getByRole("button", { name: /^删除证据：/ }).click();
    await regionDelete;

    await expect.poll(async () => {
        const next = await getDocumentState(page, documentId);
        return { evidence: Object.keys(next.evidence).length, region: Boolean(next.regions.orphan_region) };
    }).toEqual({ evidence: 0, region: false });
});

test("offline evidence deletion queues cascade events and syncs after recovery", async ({ page, context }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    const text = "离线删除证据";
    await addTextEvidence(page, documentId, { evidenceId: "offline_evidence", anchorId: "offline_anchor", text });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();

    await context.setOffline(true);
    page.once("dialog", (dialog) => dialog.accept());
    await evidencePanel(page).getByRole("button", { name: /^删除证据：/ }).click();
    await expect(evidencePanel(page)).not.toContainText(text);
    await context.setOffline(false);

    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        return {
            evidence: Object.keys(state.evidence).length,
            anchor: Boolean(state.text_anchors.offline_anchor)
        };
    }).toEqual({ evidence: 0, anchor: false });
});

for (const evidenceType of [
    { value: "genus", label: "属" },
    { value: "figure_label", label: "图版" }
]) {
    test(`text evidence supports ${evidenceType.label} data type`, async ({ page }) => {
        await importPdf(page);
        await createSpecimenCard(page);
        const selectedText = await selectPdfText(page);
        const dialog = page.getByRole("dialog", { name: "新建文本证据" });
        const dataType = dialog.getByLabel("数据类型");
        await expect(dataType.locator(`option[value="${evidenceType.value}"]`)).toHaveText(evidenceType.label);
        await dataType.selectOption(evidenceType.value);

        const { event } = await waitForAnnotationEvent(page, "evidence", () => (
            dialog.getByRole("button", { name: "保存标注", exact: true }).click()
        ));
        expect(event.payload).toMatchObject({
            source_kind: "text",
            data_type: evidenceType.value,
            value_json: selectedText,
            source_note: selectedText
        });
    });
}

test("saving genus text evidence immediately fills the inspector and overwrites the old genus", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    await page.getByLabel("属", { exact: true }).fill("OldGenus");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        return Object.values(state.specimen_cards)[0]?.genus;
    }).toBe("OldGenus");

    await selectPdfText(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await dialog.getByLabel("数据类型").selectOption("genus");
    await dialog.getByLabel("具体数值").fill("NewGenus");
    await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));

    await expect(page.getByLabel("属", { exact: true })).toHaveValue("NewGenus");
    await expect(page.locator("#document-tree").getByRole("button", { name: "NewGenus", exact: true })).toBeVisible();
    await expect(page.locator(".inspector-fields").filter({ hasText: "证据在哪里" })).toContainText("NewGenus");
});

test("saving species text evidence immediately fills the inspector and combines the specimen label", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    await page.getByLabel("属", { exact: true }).fill("ExistingGenus");
    await page.getByLabel("属", { exact: true }).press("Tab");
    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        return Object.values(state.specimen_cards)[0]?.genus;
    }).toBe("ExistingGenus");

    await selectPdfText(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await dialog.getByLabel("数据类型").selectOption("species");
    await dialog.getByLabel("具体数值").fill("newspecies");
    await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));

    await expect(page.getByLabel("种", { exact: true })).toHaveValue("newspecies");
    await expect(page.locator("#document-tree").getByRole("button", { name: "ExistingGenus newspecies", exact: true })).toBeVisible();
    await expect(page.locator(".inspector-fields").filter({ hasText: "证据在哪里" })).toContainText("newspecies");
});

const textBackfillCases = [
    { type: "author", input: "author", field: "author" },
    { type: "family", input: "family", field: "family" },
    { type: "genus", input: "genus", field: "genus" },
    { type: "species", input: "species", field: "species" },
    { type: "figure_label", input: "figure_label", field: "figure_label" },
    { type: "specimen_number", input: "specimen_number", field: "specimen_number" },
    { type: "occurrence", input: "occurrence", field: "occurrence" },
    { type: "formation", input: "geo_formation", geoField: "formation" },
    { type: "member", input: "geo_member", geoField: "member" },
    { type: "bed", input: "geo_bed", geoField: "bed" },
    { type: "sample", input: "geo_sample", geoField: "sample" },
    { type: "country", input: "geo_country", geoField: "country" },
    { type: "region", input: "geo_region", geoField: "region" },
    { type: "locality", input: "locality", field: "locality" },
    { type: "lithology", input: "lithology", field: "lithology" },
    { type: "longitude", input: "geo_longitude", geoField: "longitude", numeric: true },
    { type: "latitude", input: "geo_latitude", geoField: "latitude", numeric: true },
    { type: "stage", input: "geo_stage", geoField: "stage", value: "卡尼阶Carnian" },
    { type: "notes", input: "geo_notes", geoField: "notes" },
    { type: "measurement", input: "measurement", field: "measurement" },
    { type: "table_cell", input: "table_cell", field: "table_cell" },
    { type: "other", input: "other", field: "other" }
];

test("specimen inspector matches evidence fields and removes legacy controls", async ({ page }) => {
    await importPdf(page);
    await createSpecimenCard(page);
    await expect(page.getByRole("heading", { name: "图版/地层数据", exact: true })).toBeVisible();
    for (const item of textBackfillCases) {
        await expect(page.locator(`[name="${item.input}"]`), item.type).toBeEnabled();
        await expect(page.locator(`[name="${item.input}"]`), item.type).toBeVisible();
    }
    await expect(page.locator('input[name="scale_value"]')).toBeEnabled();
    await expect(page.locator('select[name="scale_unit"]')).toHaveValue("μm");
    await expect(page.locator('select[name="scale_unit"] option')).toHaveText(["纳米 nm", "微米 μm", "毫米 mm"]);
    await expect(page.locator('[name="taxon"]')).toHaveCount(0);
    await expect(page.locator('[name="age_range"]')).toHaveCount(0);
    await expect(page.getByRole("checkbox", { name: "已核对图像", exact: true })).toHaveCount(0);
});

test("text evidence types include audited age range and first appearance options", async ({ page }) => {
    await importPdf(page);
    await createSpecimenCard(page);
    await page.getByRole("button", { name: "文本", exact: true }).click();
    await selectPdfText(page);

    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    const dataTypeSelect = dialog.getByLabel("数据类型");
    await expect(dataTypeSelect.locator('option[value="age_range"]')).toHaveCount(1);
    await expect(dataTypeSelect.locator('option[value="age_range"]')).toHaveText("年代 / 地层范围");
    await expect(dataTypeSelect.locator('option[value="first_appearance"]')).toHaveCount(1);
    await expect(dataTypeSelect.locator('option[value="first_appearance"]')).toHaveText("首现");
    await dialog.getByRole("button", { name: "取消", exact: true }).click();
});

for (const item of textBackfillCases) {
    test(`saving ${item.type} text evidence immediately fills ${item.input}`, async ({ page }) => {
        const documentId = await importPdf(page);
        await createSpecimenCard(page);
        const value = item.value || (item.numeric ? "12.5" : `E2E ${item.type}`);
        await selectPdfText(page);
        const dialog = page.getByRole("dialog", { name: "新建文本证据" });
        await dialog.getByLabel("数据类型").selectOption(item.type);
        await dialog.getByLabel("具体数值").fill(value);
        await waitForAnnotationEvent(page, "evidence", () => (
            dialog.getByRole("button", { name: "保存标注", exact: true }).click()
        ));

        await expect(page.locator(`[name="${item.input}"]`)).toHaveValue(value);
        await expect.poll(async () => {
            const state = await getDocumentState(page, documentId);
            const card = Object.values(state.specimen_cards)[0];
            return item.geoField ? card?.geo_context_snapshot?.[item.geoField] : card?.[item.field];
        }).toBe(item.numeric ? Number(value) : value);
    });
}

test("saving scale text evidence fills value and normalizes the unit", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);
    await selectPdfText(page);
    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await dialog.getByLabel("数据类型").selectOption("scale");
    await dialog.getByLabel("具体数值").fill("250");
    await dialog.getByLabel("单位 / 限定（可选）").fill("um");
    await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));

    await expect(page.locator('input[name="scale_value"]')).toHaveValue("250");
    await expect(page.locator('select[name="scale_unit"]')).toHaveValue("μm");
    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        return [card?.scale_value, card?.scale_unit];
    }).toEqual(["250", "μm"]);
});

test("clicking a PDF text span opens the text evidence dialog", async ({ page }) => {
    await importPdf(page);
    await createSpecimenCard(page);
    await page.getByRole("button", { name: "文本", exact: true }).click();

    const spans = page.locator(".textLayer span");
    const count = await spans.count();
    for (let index = 0; index < count; index += 1) {
        const span = spans.nth(index);
        if (!(await span.isVisible())) {
            continue;
        }
        const text = (await span.textContent())?.trim() || "";
        if (text.length < 2) {
            continue;
        }
        await span.click();
        await expect(page.getByRole("dialog", { name: "新建文本证据" })).toBeVisible();
        return;
    }
    throw new Error("Could not find a clickable PDF text span");
});

for (const chartCase of chartCases) {
    test(`save ${chartCase.label} chart evidence to specimen and evidence panel`, async ({ page }) => {
        await importPdf(page);
        const chartButton = page.getByRole("button", { name: "图表", exact: true });
        await expect(chartButton).toBeEnabled();
        await chartButton.click();
        await drawRectangle(page, { x: 140, y: 150, width: 90, height: 70 });

        const dialog = page.getByRole("dialog", { name: "新建图表证据" });
        await expect(dialog).toBeVisible();
        await dialog.getByLabel("图表预设").selectOption(chartCase.preset);
        for (const [field, value] of Object.entries(chartCase.values)) {
            await dialog.getByLabel(chartCase.fieldLabels[field], { exact: true }).fill(String(value));
        }

        const { event } = await waitForAnnotationEvent(page, "evidence", () => (
            dialog.getByRole("button", { name: "保存标注", exact: true }).click()
        ));
        expect(event.payload).toMatchObject({
            source_kind: "chart",
            chart_type: chartCase.preset,
            data_type: chartCase.dataType,
            value_json: chartCase.values
        });
        expect(event.payload.region_id).toEqual(expect.any(String));
        expect(event.payload.specimen_id).toEqual(expect.any(String));

        await expect(page.locator("#document-tree").getByRole("button", { name: /未命名 未命名|图版/ })).toBeVisible();
        await expect(page.getByRole("group", { name: "证据在哪里" })).toContainText(chartCase.summaryToken);
        await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();
        await expect(evidencePanel(page)).toContainText(chartCase.summaryToken);
    });
}

test("image verification control is removed while legacy data stays exportable", async ({ page }) => {
    const documentId = await importPdf(page);
    await createSpecimenCard(page);

    await expect(page.getByRole("checkbox", { name: "已核对图像", exact: true })).toHaveCount(0);
    const state = await getDocumentState(page, documentId);
    const cards = Object.values(state.specimen_cards);
    expect(cards).toHaveLength(1);
    expect(cards[0].image_verified).toBe(false);

    const exported = await exportJsonl(page, documentId);
    expect(exported).toHaveLength(1);
    expect(exported[0].image_verified).toBe(false);
    const rlpeExported = await exportRlpeJsonl(page, documentId);
    expect(rlpeExported).toHaveLength(1);
    expect(rlpeExported[0].image_verified).toBe(false);
});

test("scanned page allows rectangle selection followed by manual text evidence", async ({ page }) => {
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

    const documentId = await importPdf(page, {
        name: "scanned-page.pdf",
        mimeType: "application/pdf",
        buffer: createImageOnlyPdf()
    });
    await expect(page.locator("#viewer-status")).toContainText("未检测到文本层");

    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawRectangle(page, { x: 70, y: 90, width: 70, height: 50 });

    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    const manualText = "手动录入：扫描页标本 A";
    await dialog.getByLabel("具体数值").fill(manualText);

    const { event } = await waitForAnnotationEvent(page, "evidence", () => (
        dialog.getByRole("button", { name: "保存标注", exact: true }).click()
    ));
    expect(event.payload).toMatchObject({
        source_kind: "text",
        data_type: "author",
        value_json: manualText
    });
    expect(event.payload.text_anchor_id).toEqual(expect.any(String));

    const state = await getDocumentState(page, documentId);
    expect(state.text_anchors[event.payload.text_anchor_id]).toMatchObject({
        page_id: "p1",
        source_kind: "ocr"
    });

    await expect(page.locator("#document-tree").getByRole("button", { name: /未命名 未命名|图版/ })).toBeVisible();
    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();
    await expect(evidencePanel(page)).toContainText(manualText);
});

test("clicking text evidence relocates to its anchored PDF page", async ({ page }) => {
    const documentId = await importPdf(page);
    const relinkText = "Cross-page relink target";
    let revision = 0;

    revision = await postAnnotationEvent(page, {
        documentId,
        aggregateType: "region",
        aggregateId: "relink_region",
        operation: "create",
        payload: {
            page_id: "p1",
            geometry_type: "rectangle",
            geometry_json: { type: "rectangle", x: 0.1, y: 0.1, width: 0.2, height: 0.2 },
            normalized_bbox: [0.1, 0.1, 0.3, 0.3],
            pdf_bbox: [10, 10, 30, 30]
        },
        baseRevision: revision
    });
    revision = await postAnnotationEvent(page, {
        documentId,
        aggregateType: "specimen_card",
        aggregateId: "relink_specimen",
        operation: "create",
        payload: {
            document_id: documentId,
            page_id: "p1",
            region_id: "relink_region",
            figure_label: "relink",
            rank: "indet",
            image_verified: false
        },
        baseRevision: revision
    });
    revision = await postAnnotationEvent(page, {
        documentId,
        aggregateType: "text_anchor",
        aggregateId: "relink_anchor",
        operation: "create",
        payload: {
            page_id: "p2",
            text: relinkText,
            char_start: 0,
            char_end: relinkText.length,
            bbox_json: [0.1, 0.1, 0.4, 0.2],
            source_kind: "pdf_text"
        },
        baseRevision: revision
    });
    await postAnnotationEvent(page, {
        documentId,
        aggregateType: "evidence",
        aggregateId: "relink_evidence",
        operation: "create",
        payload: {
            specimen_id: "relink_specimen",
            source_kind: "text",
            text_anchor_id: "relink_anchor",
            data_type: "taxon",
            value_json: relinkText,
            source_note: relinkText
        },
        baseRevision: revision
    });

    await page.reload();
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    await expect(page.getByRole("spinbutton", { name: /页码/ })).toHaveValue("1");

    await evidencePanel(page).getByRole("button", { name: "证据", exact: true }).click();
    const relinkButton = evidencePanel(page).locator(".evidence-link").filter({ hasText: relinkText });
    await expect(relinkButton).toBeVisible();
    await relinkButton.click();

    await expect(page.getByRole("spinbutton", { name: /页码/ })).toHaveValue("2");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
});
