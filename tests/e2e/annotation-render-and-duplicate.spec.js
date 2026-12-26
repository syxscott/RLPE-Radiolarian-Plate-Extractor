import path from "node:path";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const fallbackPng = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nHAAAAAASUVORK5CYII=";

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

function recordAnnotationEvents(page) {
    const events = [];
    page.on("request", (request) => {
        if (request.method() !== "POST" || new URL(request.url()).pathname !== "/annotations/events") {
            return;
        }
        events.push(request.postDataJSON());
    });
    return events;
}

async function forceSecondPageRenderFailureOnce(page) {
    await page.evaluate(async () => {
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        const original = PDFViewer.prototype.renderPage;
        let shouldFail = true;
        PDFViewer.prototype.renderPage = function patchedRenderPage(pageNo) {
            if (shouldFail && pageNo === 2) {
                shouldFail = false;
                return Promise.reject(new Error("E2E forced PDF.js render failure"));
            }
            return original.call(this, pageNo);
        };
    });
}

async function openSecondPage(page) {
    await page.locator("#page-input").fill("2");
    await page.locator("#page-input").press("Enter");
}

function createPredefinedCMapPdf() {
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
    const text = "CMap PDF text";
    const codes = [...Buffer.from(text)].map((byte) => byte.toString(16).padStart(4, "0"));
    const encodedText = codes.join("");
    const bfchar = codes.map((code) => `<${code}> <${code}>`).join("\n");
    const toUnicode = Buffer.from([
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin",
        "begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS2 def",
        "/CMapType 2 def",
        "1 begincodespacerange",
        "<0000> <FFFF>",
        "endcodespacerange",
        `${codes.length} beginbfchar`,
        bfchar,
        "endbfchar",
        "endcmap",
        "CMapName currentdict /CMap defineresource pop",
        "end",
        "end",
        ""
    ].join("\n"));
    const content = Buffer.from(`BT\n/F1 18 Tf\n20 160 Td\n<${encodedText}> Tj\nET\n`);
    appendObject(1, "<< /Type /Catalog /Pages 2 0 R >>");
    appendObject(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    appendObject(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 180] /Resources << /Font << /F1 4 0 R >> >> /Contents 7 0 R >>");
    appendObject(4, "<< /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /UniJIS-UCS2-H /DescendantFonts [5 0 R] /ToUnicode 8 0 R >>");
    appendObject(5, "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor 6 0 R /DW 1000 >>");
    appendObject(6, "<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>");
    appendObject(7, `<< /Length ${content.length} >>`, content);
    appendObject(8, `<< /Length ${toUnicode.length} >>`, toUnicode);
    const xrefOffset = chunks.reduce((total, chunk) => total + chunk.length, 0);
    chunks.push(Buffer.from("xref\n0 9\n0000000000 65535 f \n"));
    for (let objectNumber = 1; objectNumber <= 8; objectNumber += 1) {
        chunks.push(Buffer.from(`${String(offsets[objectNumber]).padStart(10, "0")} 00000 n \n`));
    }
    chunks.push(Buffer.from(`trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`));
    return Buffer.concat(chunks);
}


test("predefined CMap PDF renders canvas and text layer from the configured asset path", async ({ page }) => {
    const cMapRequests = [];
    page.on("request", (request) => {
        const pathname = new URL(request.url()).pathname;
        if (pathname.startsWith("/web/vendor/pdfjs/cmaps/")) {
            cMapRequests.push(pathname);
        }
    });

    await importAnnotationDocument(page, {
        name: "predefined-cmap.pdf",
        mimeType: "application/pdf",
        buffer: createPredefinedCMapPdf()
    });
    await expect(page.locator(".textLayer")).toHaveText(/CMap\s+PDF\s+text/);
    await expect(page.locator(".textLayer span").first()).toBeVisible();
    expect(cMapRequests).toContain("/web/vendor/pdfjs/cmaps/UniJIS-UCS2-H.bcmap");

    const inkPixels = await page.locator("#pdf-canvas-host canvas").evaluate((canvas) => {
        const context = canvas.getContext("2d");
        const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
        let count = 0;
        for (let index = 0; index < data.length; index += 4) {
            if (data[index] < 250 || data[index + 1] < 250 || data[index + 2] < 250) {
                count += 1;
            }
        }
        return count;
    });
    expect(inkPixels).toBeGreaterThan(0);
});

test("multi-span text selection keeps char offsets aligned with trimmed text", async ({ page }) => {
    const documentId = await importAnnotationDocument(page, {
        name: "multi-span-text.pdf",
        mimeType: "application/pdf",
        buffer: createPredefinedCMapPdf()
    });
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    await expect(page.getByLabel("科", { exact: true })).toBeEnabled();
    await page.getByRole("button", { name: "文本", exact: true }).click();

    const events = recordAnnotationEvents(page);
    const rawText = await page.locator(".textLayer").evaluate((layer) => {
        const spaces = [...layer.querySelectorAll("span")].filter((span) => span.textContent === " ");
        const range = document.createRange();
        range.setStart(spaces[0].firstChild, 0);
        range.setEnd(spaces[1].firstChild, 1);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        layer.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
        return selection.toString();
    });
    expect(rawText).toBe(" PDF ");

    const dialog = page.getByRole("dialog", { name: "新建文本证据" });
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("数据类型").selectOption("author");
    await dialog.getByLabel("具体数值").fill("PDF");
    const evidenceResponse = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events"
        && response.request().postDataJSON()?.aggregate_type === "evidence"
    ));
    await dialog.getByRole("button", { name: "保存标注", exact: true }).click();
    await evidenceResponse;

    const anchorEvent = events.find((event) => event.aggregate_type === "text_anchor");
    expect(anchorEvent.payload).toMatchObject({ text: "PDF", char_start: 5, char_end: 8 });
    const state = await getAnnotationState(page, documentId);
    expect(state.text_anchors[anchorEvent.aggregate_id]).toMatchObject({ text: "PDF", char_start: 5, char_end: 8 });
});

test("duplicate region merge and cancel do not create another card", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    await expect(page.getByLabel("科")).toBeEnabled();
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        return Object.keys(state.specimen_cards).length;
    }).toBe(1);

    const before = await getAnnotationState(page, documentId);
    const events = recordAnnotationEvents(page);
    const tree = page.locator("#document-tree");
    const dialog = page.getByRole("dialog", { name: "同一区域已有标本" });

    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText("已有标本：未命名 未命名");
    await dialog.getByRole("button", { name: "取消", exact: true }).click();
    await expect(dialog).toBeHidden();
    expect(events).toEqual([]);
    const afterCancel = await getAnnotationState(page, documentId);
    expect(afterCancel.revision).toBe(before.revision);
    expect(Object.keys(afterCancel.specimen_cards)).toHaveLength(1);
    expect(Object.keys(afterCancel.regions)).toHaveLength(1);

    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "合并到已有标本", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(tree.getByRole("button", { name: "未命名 未命名", exact: true })).toHaveAttribute("aria-pressed", "true");
    await expect(tree.getByRole("checkbox")).toHaveCount(0);
    await expect(page.getByLabel("科")).toBeEnabled();
    await expect(page.locator("#pdf-overlay")).toBeVisible();
    expect(events).toEqual([]);

    const afterMerge = await getAnnotationState(page, documentId);
    expect(afterMerge.revision).toBe(before.revision);
    expect(Object.keys(afterMerge.specimen_cards)).toHaveLength(1);
    expect(Object.keys(afterMerge.regions)).toHaveLength(1);
});

test("duplicate region can be kept as a new specimen", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    await expect(page.getByLabel("科")).toBeEnabled();
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        return Object.keys(state.specimen_cards).length;
    }).toBe(1);

    const events = recordAnnotationEvents(page);
    await page.getByRole("button", { name: "框选", exact: true }).click();
    await drawAnnotationRectangle(page);
    const dialog = page.getByRole("dialog", { name: "同一区域已有标本" });
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "保留为新标本", exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect.poll(async () => {
        const state = await getAnnotationState(page, documentId);
        return Object.keys(state.specimen_cards).length;
    }).toBe(2);

    const tree = page.locator("#document-tree");
    await expect(tree.getByRole("button", { name: /未命名 未命名/ })).toHaveCount(2);
    await expect(tree.getByRole("button", { name: "未命名 未命名", exact: true }).nth(1)).toHaveAttribute("aria-pressed", "true");
    expect(events.map((event) => event.aggregate_type)).toEqual(["region", "specimen_card"]);

    const state = await getAnnotationState(page, documentId);
    expect(Object.keys(state.regions)).toHaveLength(2);
    const cards = Object.values(state.specimen_cards);
    const firstBbox = state.regions[cards[0].region_id].normalized_bbox;
    const secondBbox = state.regions[cards[1].region_id].normalized_bbox;
    firstBbox.forEach((value, index) => {
        expect(Math.abs(value - secondBbox[index])).toBeLessThanOrEqual(1e-9);
    });
});

test("render failure shows image fallback and retry restores PDF.js", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await page.route(/\/annotations\/documents\/[^/]+\/pages\/2$/, async (route) => {
        await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify({
                document_id: documentId,
                page_no: 2,
                width: 1,
                height: 1,
                rotation: 0,
                image_url: fallbackPng,
                text_spans: [],
                ocr_spans: [],
                text_layer_status: "none"
            })
        });
    });
    await forceSecondPageRenderFailureOnce(page);
    await openSecondPage(page);

    const fallback = page.locator("#pdf-render-fallback");
    await expect(fallback).toBeVisible();
    await expect(fallback).toHaveAttribute("data-state", "ready");
    await expect(fallback.getByRole("img", { name: "PDF 页面图片回退" })).toBeVisible();
    await expect(page.locator("#pdf-canvas-host")).toBeHidden();
    await expect(page.locator("#pdf-overlay")).toBeHidden();
    await expect(page.locator("#pdf-overlay")).toHaveCSS("pointer-events", "none");
    await expect(page.getByRole("button", { name: "框选", exact: true })).toBeDisabled();

    await fallback.getByRole("button", { name: "重试渲染", exact: true }).click();
    await expect(fallback).toHaveCount(0);
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
    await expect(page.locator("#pdf-overlay")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
});

test("fallback API failure shows a retryable error state", async ({ page }) => {
    const documentId = await importAnnotationDocument(page);
    await page.route(/\/annotations\/documents\/[^/]+\/pages\/2$/, async (route) => {
        await route.fulfill({
            status: 500,
            contentType: "application/json",
            body: JSON.stringify({ detail: "E2E fallback unavailable" })
        });
    });
    await forceSecondPageRenderFailureOnce(page);
    await openSecondPage(page);

    const fallback = page.locator("#pdf-render-fallback");
    await expect(fallback).toBeVisible();
    await expect(fallback).toHaveAttribute("data-state", "error");
    await expect(fallback).toContainText("页面图片回退加载失败");
    await expect(fallback).toContainText("E2E fallback unavailable");
    await expect(fallback.getByRole("img", { name: "PDF 页面图片回退" })).toBeHidden();
    await expect(fallback.getByRole("button", { name: "重试渲染", exact: true })).toBeEnabled();
    await expect(page.locator("#pdf-canvas-host")).toBeHidden();
    await expect(page.locator("#pdf-overlay")).toBeHidden();

    await fallback.getByRole("button", { name: "重试渲染", exact: true }).click();
    await expect(fallback).toHaveCount(0);
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 2 页");
});
