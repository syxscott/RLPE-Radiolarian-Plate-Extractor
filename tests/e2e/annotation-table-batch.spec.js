import path from "node:path";
import { test, expect } from "@playwright/test";
import { tableRowOptionValue } from "../../web/js/annotation/table-annotation-panel.js";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");

async function importPdf(page) {
    await page.goto("/web/annotation.html");
    await expect(page.getByRole("button", { name: "导入 PDF", exact: true })).toBeEnabled();
    await page.getByLabel("选择 PDF").setInputFiles(samplePdf);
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

async function createCard(page, genus, species) {
    await page.getByRole("button", { name: "框选", exact: true }).click();
    const overlay = page.locator("#pdf-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const box = await overlay.boundingBox();
    if (!box) throw new Error("PDF overlay has no bounding box");
    const startX = box.x + 100;
    const startY = box.y + 120;
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + 80, startY + 60, { steps: 6 });
    await page.mouse.up();
    await expect(page.getByLabel("科")).toBeEnabled();
    await page.getByLabel("属", { exact: true }).fill(genus);
    await page.getByLabel("种", { exact: true }).fill(species);
    await page.getByLabel("种", { exact: true }).press("Tab");
}

async function getDocumentState(page, documentId) {
    const response = await page.request.get(`/annotations/documents/${encodeURIComponent(documentId)}`);
    expect(response.ok()).toBeTruthy();
    return response.json();
}

async function getTables(page, documentId) {
    const response = await page.request.get(`/annotations/documents/${encodeURIComponent(documentId)}/tables`);
    expect(response.ok()).toBeTruthy();
    return response.json();
}

async function setupCard(page, genus, species) {
    const documentId = await importPdf(page);
    await createCard(page, genus, species);
    await expect.poll(async () => {
        const state = await getDocumentState(page, documentId);
        const card = Object.values(state.specimen_cards)[0];
        return card ? [card.genus, card.species] : null;
    }).toEqual([genus, species]);
    const state = await getDocumentState(page, documentId);
    const cardId = Object.keys(state.specimen_cards)[0];
    expect(cardId).toBeTruthy();
    return { documentId, cardId, baseline: state };
}

async function openTablePanel(page, documentId) {
    const responsePromise = page.waitForResponse((response) => (
        response.request().method() === "GET"
        && new URL(response.url()).pathname === `/annotations/documents/${encodeURIComponent(documentId)}/tables`
    ));
    await page.getByRole("button", { name: "表格批标", exact: true }).click();
    const response = await responsePromise;
    expect(response.ok()).toBeTruthy();
    await expect(page.locator("#table-annotation-panel")).toBeVisible();
    return response.json();
}

async function chooseTableRow(page, tableId, pageNo, sourceLabel) {
    await page.locator("#table-select").selectOption(tableId);
    await page.locator("#table-page-input").fill(String(pageNo));
    await page.locator("#table-row-select").selectOption(tableRowOptionValue(sourceLabel, pageNo));
}

function expectedCellBbox(table, sourceLabel, pageNo, columnKey) {
    const row = table.rows.find((item) => item.source_label === sourceLabel && item.page_no === pageNo);
    const column = table.columns.find((item) => item.key === columnKey);
    if (!row || !column) throw new Error("Missing table row or column");
    const columnBbox = column.bboxes[String(row.page_no)];
    return [
        Math.max(row.bbox[0], columnBbox[0]),
        Math.max(row.bbox[1], columnBbox[1]),
        Math.min(row.bbox[2], columnBbox[2]),
        Math.min(row.bbox[3], columnBbox[3])
    ];
}

function expectBbox(actual, expected) {
    expect(actual).toHaveLength(4);
    for (let index = 0; index < 4; index += 1) {
        expect(actual[index]).toBeCloseTo(expected[index], 6);
    }
}

function tableEvidence(state) {
    return Object.values(state.evidence).filter((item) => item.data_type === "table_cell");
}

test("TABLE 1 单元格经 UI 保存为 1 region + 1 table evidence，重复保存跳过", async ({ page }) => {
    const sourceLabel = "Capnuchosphaera colemani Blome";
    const columnKey = "88-SP-8A";
    const { documentId, cardId, baseline } = await setupCard(page, "Capnuchosphaera", "colemani");
    const definitions = await openTablePanel(page, documentId);
    await chooseTableRow(page, "TABLE 1", 4, sourceLabel);

    await expect(page.locator("#table-row-match-status")).toContainText("唯一候选");
    await expect(page.locator("#table-card-select")).toHaveValue("");
    await page.locator("#table-card-select").selectOption(cardId);
    await page.locator("#table-column-select").selectOption(columnKey);
    await page.locator("#table-value-input").fill("R");
    await expect(page.locator("#table-save-button")).toBeEnabled();

    await page.locator("#table-preview-button").click();
    await expect(page.locator("#page-input")).toHaveValue("4");
    await expect(page.locator("#pdf-canvas-host canvas")).toHaveAttribute("aria-label", "PDF 第 4 页");

    const batchResponsePromise = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events/batch"
    ));
    await page.locator("#table-save-button").click();
    const batchResponse = await batchResponsePromise;
    expect(batchResponse.ok()).toBeTruthy();
    const batchPayload = await batchResponse.json();
    expect(batchPayload.ok).toBe(true);
    const batchEvents = batchResponse.request().postDataJSON().events;
    expect(batchEvents).toHaveLength(2);
    expect(batchEvents.map((event) => event.aggregate_type)).toEqual(["region", "evidence"]);
    expect(batchEvents.map((event) => event.base_revision)).toEqual([
        baseline.revision,
        baseline.revision + 1
    ]);

    const saved = await getDocumentState(page, documentId);
    expect(Object.keys(saved.specimen_cards)).toHaveLength(Object.keys(baseline.specimen_cards).length);
    expect(Object.keys(saved.regions)).toHaveLength(Object.keys(baseline.regions).length + 1);
    expect(Object.keys(saved.evidence)).toHaveLength(Object.keys(baseline.evidence).length + 1);
    const evidence = tableEvidence(saved)[0];
    expect(evidence.specimen_id).toBe(cardId);
    expect(evidence.value_json).toEqual({
        table: "TABLE 1",
        row: sourceLabel,
        match_key: "Capnuchosphaera colemani",
        column: columnKey,
        value: "R",
        page_no: 4,
        legend: definitions.tables.find((table) => table.table_id === "TABLE 1").legend
    });
    expect(Object.keys(evidence.value_json)).toHaveLength(7);
    const table = definitions.tables.find((item) => item.table_id === "TABLE 1");
    expectBbox(saved.regions[evidence.region_id].normalized_bbox, expectedCellBbox(table, sourceLabel, 4, columnKey));
    await expect(page.locator("#table-saved-count")).toContainText("1");

    let duplicateBatchRequests = 0;
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events/batch") {
            duplicateBatchRequests += 1;
        }
    });
    await page.locator("#table-save-button").click();
    await expect(page.locator("#table-panel-status")).toContainText("重复");
    await page.waitForTimeout(250);
    expect(duplicateBatchRequests).toBe(0);
    const repeated = await getDocumentState(page, documentId);
    expect(Object.keys(repeated.regions)).toHaveLength(Object.keys(saved.regions).length);
    expect(Object.keys(repeated.evidence)).toHaveLength(Object.keys(saved.evidence).length);
});

for (const { tableId, pageNo } of [
    { tableId: "TABLE 2", pageNo: 7 },
    { tableId: "TABLE 3", pageNo: 10 }
]) {
    test(`重复行名在 ${tableId} 使用第 ${pageNo} 页几何且切表清空旧选择`, async ({ page }) => {
        const sourceLabel = "Capnuchosphaera colemani Blome";
        const columnKey = tableId === "TABLE 2" ? "88-FI-A9" : "87 BI 4C";
        const { documentId, cardId, baseline } = await setupCard(page, "Capnuchosphaera", "colemani");
        const definitions = await openTablePanel(page, documentId);
        const table = definitions.tables.find((item) => item.table_id === tableId);

        await chooseTableRow(page, "TABLE 1", 4, sourceLabel);
        await page.locator("#table-select").selectOption(tableId);
        await expect(page.locator("#table-row-select")).toHaveValue("");
        await page.locator("#table-page-input").fill(String(pageNo));
        await expect(page.locator("#table-row-select")).toHaveValue("");
        await page.locator("#table-row-select").selectOption(tableRowOptionValue(sourceLabel, pageNo));
        await page.locator("#table-card-select").selectOption(cardId);
        await page.locator("#table-column-select").selectOption(columnKey);
        await page.locator("#table-value-input").fill("R");

        await page.locator("#table-preview-button").click();
        await expect(page.locator("#page-input")).toHaveValue(String(pageNo));
        const batchResponsePromise = page.waitForResponse((response) => (
            response.request().method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events/batch"
        ));
        await page.locator("#table-save-button").click();
        const batchResponse = await batchResponsePromise;
        expect(batchResponse.ok()).toBeTruthy();

        const saved = await getDocumentState(page, documentId);
        const evidence = tableEvidence(saved)[0];
        expect(evidence.value_json.page_no).toBe(pageNo);
        expect(Object.keys(saved.regions)).toHaveLength(Object.keys(baseline.regions).length + 1);
        expect(Object.keys(saved.evidence)).toHaveLength(Object.keys(baseline.evidence).length + 1);
        expectBbox(
            saved.regions[evidence.region_id].normalized_bbox,
            expectedCellBbox(table, sourceLabel, pageNo, columnKey)
        );
    });
}

test("pending 行保持待复核，未选卡时保存禁用且不自动挂卡", async ({ page }) => {
    const sourceLabel = "Capnuchosphaera schenki Blome";
    const { documentId, baseline } = await setupCard(page, "Capnuchosphaera", "schenki");
    await openTablePanel(page, documentId);
    await chooseTableRow(page, "TABLE 1", 4, sourceLabel);

    await expect(page.locator("#table-row-match-status")).toContainText("待复核");
    await expect(page.locator("#table-card-select")).toHaveValue("");
    await page.locator("#table-column-select").selectOption("88-SP-8A");
    await page.locator("#table-value-input").fill("R");
    await expect(page.locator("#table-save-button")).toBeDisabled();

    const state = await getDocumentState(page, documentId);
    expect(Object.keys(state.specimen_cards)).toHaveLength(Object.keys(baseline.specimen_cards).length);
    expect(Object.keys(state.regions)).toHaveLength(Object.keys(baseline.regions).length);
    expect(Object.keys(state.evidence)).toHaveLength(Object.keys(baseline.evidence).length);
});

for (const tableId of ["TABLE 1", "TABLE 2", "TABLE 3", "TABLE 4"]) {
    test(`${tableId} 整行只为非空列生成 region/evidence，并保留原符号`, async ({ page }) => {
        const { documentId, cardId, baseline } = await setupCard(page, "Capnuchosphaera", "colemani");
        const definitions = await openTablePanel(page, documentId);
        const table = definitions.tables.find((item) => item.table_id === tableId);
        expect(table).toBeTruthy();
        expect(table.columns.length).toBeGreaterThan(1);
        const pageNo = table.pages[0];
        const row = table.rows.find((item) => item.page_no === pageNo);
        expect(row).toBeTruthy();
        await chooseTableRow(page, tableId, pageNo, row.source_label);
        await page.locator("#table-card-select").selectOption(cardId);

        await expect(page.locator("#table-row-section")).toBeVisible();
        await expect(page.locator("#table-row-values input")).toHaveCount(table.columns.length);
        const symbols = ["R", "C", "A", "x", "-", "?", "R"];
        const values = new Map(table.columns.slice(0, -1).map((column, index) => [
            column.key,
            symbols[index % symbols.length]
        ]));
        const blankColumn = table.columns[table.columns.length - 1].key;
        for (const [columnKey, value] of values) {
            await page.locator(`#table-row-values [data-column-key="${columnKey}"]`).fill(value);
        }
        await expect(page.locator("#table-apply-row-button")).toBeEnabled();
        await expect(page.locator("#table-apply-row-button")).toHaveText(`应用整行 ${values.size}`);

        const batchResponsePromise = page.waitForResponse((response) => (
            response.request().method() === "POST"
            && new URL(response.url()).pathname === "/annotations/events/batch"
        ));
        await page.locator("#table-apply-row-button").click();
        const batchResponse = await batchResponsePromise;
        expect(batchResponse.ok()).toBeTruthy();
        const batchEvents = batchResponse.request().postDataJSON().events;
        expect(batchEvents).toHaveLength(values.size * 2);
        expect(batchEvents.map((event) => event.base_revision)).toEqual(
            Array.from({ length: values.size * 2 }, (_, index) => baseline.revision + index)
        );

        const saved = await getDocumentState(page, documentId);
        expect(Object.keys(saved.specimen_cards)).toHaveLength(Object.keys(baseline.specimen_cards).length);
        expect(Object.keys(saved.regions)).toHaveLength(Object.keys(baseline.regions).length + values.size);
        expect(Object.keys(saved.evidence)).toHaveLength(Object.keys(baseline.evidence).length + values.size);
        const evidenceItems = tableEvidence(saved);
        expect(evidenceItems).toHaveLength(values.size);
        expect(evidenceItems.some((item) => item.value_json.column === blankColumn)).toBe(false);
        for (const evidence of evidenceItems) {
            const columnKey = evidence.value_json.column;
            expect(evidence.value_json.table).toBe(tableId);
            expect(evidence.value_json.row).toBe(row.source_label);
            expect(evidence.value_json.page_no).toBe(pageNo);
            expect(evidence.value_json.value).toBe(values.get(columnKey));
            expect(Object.keys(evidence.value_json)).toHaveLength(7);
            expectBbox(
                saved.regions[evidence.region_id].normalized_bbox,
                expectedCellBbox(table, row.source_label, pageNo, columnKey)
            );
        }
        await expect(page.locator("#table-saved-count")).toContainText(String(values.size));
    });
}

test("同键异值冲突时整批拒绝，不产生部分证据", async ({ page }) => {
    const sourceLabel = "Capnuchosphaera colemani Blome";
    const { documentId, cardId, baseline } = await setupCard(page, "Capnuchosphaera", "colemani");
    await openTablePanel(page, documentId);
    await chooseTableRow(page, "TABLE 1", 4, sourceLabel);
    await page.locator("#table-card-select").selectOption(cardId);
    await page.locator("#table-column-select").selectOption("88-SP-8A");
    await page.locator("#table-value-input").fill("R");

    let batchRequests = 0;
    page.on("request", (request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/annotations/events/batch") {
            batchRequests += 1;
        }
    });
    const firstResponsePromise = page.waitForResponse((response) => (
        response.request().method() === "POST"
        && new URL(response.url()).pathname === "/annotations/events/batch"
    ));
    await page.locator("#table-save-button").click();
    await firstResponsePromise;
    const saved = await getDocumentState(page, documentId);

    await page.locator("#table-value-input").fill("A");
    await page.locator("#table-save-button").click();
    await expect(page.locator("#table-panel-status")).toContainText("冲突");
    await page.waitForTimeout(250);
    expect(batchRequests).toBe(1);
    const conflicted = await getDocumentState(page, documentId);
    expect(Object.keys(conflicted.regions)).toHaveLength(Object.keys(saved.regions).length);
    expect(Object.keys(conflicted.evidence)).toHaveLength(Object.keys(saved.evidence).length);
    expect(Object.keys(conflicted.specimen_cards)).toHaveLength(Object.keys(baseline.specimen_cards).length);
});
