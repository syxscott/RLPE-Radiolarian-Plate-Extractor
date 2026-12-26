import path from "node:path";
import { readFile } from "node:fs/promises";
import { test, expect } from "@playwright/test";

const oldPdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const newPdf = path.join(__dirname, "../../data/pdfs/boughdiri2007.pdf");

async function uploadPdf(request, filePath, name) {
    const buffer = await readFile(filePath);
    const response = await request.post("/annotations/documents", {
        multipart: { file: { name, mimeType: "application/pdf", buffer } }
    });
    const text = await response.text();
    expect(response.ok(), `PDF upload failed: ${response.status()} ${text}`).toBeTruthy();
    return JSON.parse(text);
}

async function importPdf(page, filePath) {
    await page.getByLabel("选择 PDF").setInputFiles(filePath);
    const uploaded = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/documents"
    ));
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    const response = await uploaded;
    expect(response.ok()).toBeTruthy();
    return response.json();
}

test("PDFViewer ignores an older load that resumes after a newer load", async ({ page, request }) => {
    const oldDocument = await uploadPdf(request, oldPdf, "old-load.pdf");
    const newDocument = await uploadPdf(request, newPdf, "new-load.pdf");
    const newState = await (await request.get(`/annotations/documents/${newDocument.document_id}`)).json();

    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.evaluate(async () => {
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        const originalLoad = PDFViewer.prototype.load;
        PDFViewer.prototype.load = function patchedLoad(...args) {
            window.__viewer = this;
            return originalLoad.apply(this, args);
        };
    });
    const importedOld = await importPdf(page, oldPdf);
    await expect.poll(() => page.evaluate(() => window.__viewer?.documentId)).toBe(importedOld.document_id);

    await page.evaluate(async (documentId) => {
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        window.__oldDestroyGate = new Promise((resolve) => { window.__releaseOldDestroy = resolve; });
        window.__newDestroyGate = new Promise((resolve) => { window.__releaseNewDestroy = resolve; });
        const originalDestroy = PDFViewer.prototype.destroyCurrentDocument;
        let destroyCalls = 0;
        PDFViewer.prototype.destroyCurrentDocument = function patchedDestroy(...args) {
            destroyCalls += 1;
            window.__destroyCalls = destroyCalls;
            const gate = destroyCalls === 1 ? window.__oldDestroyGate : window.__newDestroyGate;
            return gate.then(() => originalDestroy.apply(this, args));
        };
        window.__oldLoad = window.__viewer.load(documentId).catch(() => null);
    }, oldDocument.document_id);
    await expect.poll(() => page.evaluate(() => window.__destroyCalls)).toBe(1);

    await page.getByLabel("选择 PDF").setInputFiles(newPdf);
    const uploaded = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/documents"
    ));
    await page.getByRole("button", { name: "导入 PDF", exact: true }).click();
    const uploadResponse = await uploaded;
    expect(uploadResponse.ok()).toBeTruthy();
    const imported = await uploadResponse.json();
    await expect.poll(() => page.evaluate(() => window.__destroyCalls)).toBe(2);

    await page.evaluate(() => window.__releaseNewDestroy());
    await expect.poll(() => page.evaluate(() => window.__viewer?.documentId)).toBe(imported.document_id);
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();

    await page.evaluate(() => window.__releaseOldDestroy());
    await page.evaluate(() => window.__oldLoad);
    await expect.poll(() => page.evaluate(() => window.__viewer?.documentId)).toBe(imported.document_id);
    const viewerState = await page.evaluate(() => ({
        documentId: window.__viewer.documentId,
        numPages: window.__viewer.pdf?.numPages,
        pageNo: window.__viewer.pageNo,
        hasLoadingTask: Boolean(window.__viewer.loadingTask)
    }));
    expect(viewerState).toEqual({
        documentId: imported.document_id,
        numPages: newState.page_count,
        pageNo: 1,
        hasLoadingTask: false
    });
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
});

test("PDFViewer ignores an older getPage result after a newer render", async ({ page, request }) => {
    const document = await uploadPdf(request, oldPdf, "render-race.pdf");
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.evaluate(async () => {
        const { PDFViewer } = await import("/web/js/annotation/pdf-viewer.js");
        const originalLoad = PDFViewer.prototype.load;
        PDFViewer.prototype.load = function patchedLoad(...args) {
            window.__viewer = this;
            return originalLoad.apply(this, args);
        };
    });
    const imported = await importPdf(page, oldPdf);
    await expect.poll(() => page.evaluate(() => window.__viewer?.documentId)).toBe(imported.document_id);
    await expect.poll(() => page.evaluate(() => Boolean(window.__viewer?.pdf))).toBe(true);
    expect(document.document_id).toEqual(expect.any(String));

    await page.evaluate(() => {
        const viewer = window.__viewer;
        const originalGetPage = viewer.pdf.getPage.bind(viewer.pdf);
        let releaseOldPage;
        const oldPageGate = new Promise((resolve) => { releaseOldPage = resolve; });
        let markOldPageStarted;
        const oldPageStarted = new Promise((resolve) => { markOldPageStarted = resolve; });
        let first = true;
        viewer.pdf.getPage = async (pageNo) => {
            if (first && pageNo === 2) {
                first = false;
                markOldPageStarted();
                await oldPageGate;
            }
            return originalGetPage(pageNo);
        };
        window.__releaseOldPage = releaseOldPage;
        window.__oldPageStarted = oldPageStarted;
        window.__oldRender = viewer.renderPage(2).catch(() => null);
    });
    await page.evaluate(() => window.__oldPageStarted);
    await page.evaluate(() => {
        window.__newRender = window.__viewer.renderPage(1);
    });
    await page.evaluate(() => window.__newRender);
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 1 页");

    await page.evaluate(() => window.__releaseOldPage());
    await page.evaluate(() => window.__oldRender);
    const renderState = await page.evaluate(() => ({
        pageNo: window.__viewer.pageNo,
        pageNumber: window.__viewer.page?.pageNumber,
        canvasLabel: document.querySelector("#pdf-canvas-host canvas")?.getAttribute("aria-label")
    }));
    expect(renderState).toEqual({ pageNo: 1, pageNumber: 1, canvasLabel: "PDF 第 1 页" });
});
