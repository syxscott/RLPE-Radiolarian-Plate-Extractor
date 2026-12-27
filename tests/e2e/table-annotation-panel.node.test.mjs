import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as panelModule from "../../web/js/annotation/table-annotation-panel.js";

const { TableAnnotationPanel } = panelModule;
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");

const repeatedRows = [
    { source_label: "Capnuchosphaera colemani Blome", page_no: 4, bbox: [0, 0.1, 1, 0.2], match_key: "Capnuchosphaera colemani" },
    { source_label: "Capnuchosphaera colemani Blome", page_no: 7, bbox: [0, 0.3, 1, 0.4], match_key: "Capnuchosphaera colemani" },
    { source_label: "Capnuchosphaera colemani Blome", page_no: 10, bbox: [0, 0.5, 1, 0.6], match_key: "Capnuchosphaera colemani" }
];

function makeRowPanel(pageNo, rowValue = panelModule.tableRowOptionValue(repeatedRows[0].source_label, pageNo)) {
    const panel = Object.create(TableAnnotationPanel.prototype);
    panel.definitions = { tables: [{ table_id: "TABLE 1", rows: repeatedRows }], matches: {}, pending: [] };
    panel.elements = {
        tableSelect: { value: "TABLE 1" },
        rowSelect: { value: rowValue },
        pageInput: { value: String(pageNo) }
    };
    return panel;
}

test("currentRow 跨页重复行名按当前 page_no 解析", () => {
    for (const row of repeatedRows) {
        const panel = makeRowPanel(row.page_no);
        assert.equal(panel.currentRow(), row);
    }
});

test("行选项值包含页码，解析器拒绝跨页错配", () => {
    assert.equal(typeof panelModule.tableRowOptionValue, "function");
    assert.equal(typeof panelModule.resolveTableRow, "function");
    const table = { table_id: "TABLE 1", rows: repeatedRows };
    const values = repeatedRows.map((row) => panelModule.tableRowOptionValue(row.source_label, row.page_no));
    assert.equal(new Set(values).size, repeatedRows.length);
    for (const row of repeatedRows) {
        const value = panelModule.tableRowOptionValue(row.source_label, row.page_no);
        assert.equal(panelModule.resolveTableRow(table, value, row.page_no), row);
        assert.equal(panelModule.resolveTableRow(table, value, row.page_no === 4 ? 7 : 4), null);
    }
});

test("同 taxon 卡片标签和搜索包含图版、序号与 ID", () => {
    assert.equal(typeof panelModule.formatCardOptionLabel, "function");
    assert.equal(typeof panelModule.cardMatchesSearch, "function");
    const cards = [
        { genus: "Capnuchosphaera", species: "colemani", figure_label: "Figure 4", specimen_number: "12" },
        { genus: "Capnuchosphaera", species: "colemani", figure_label: "Figure 5", specimen_number: "13" }
    ];
    const ids = ["card-a", "card-b"];
    const labels = cards.map((card, index) => panelModule.formatCardOptionLabel(card, ids[index], "Capnuchosphaera colemani"));
    assert.notEqual(labels[0], labels[1]);
    assert.match(labels[0], /Figure 4/);
    assert.match(labels[0], /12/);
    assert.match(labels[0], /card-a/);
    assert.match(labels[1], /Figure 5/);
    assert.match(labels[1], /13/);
    assert.match(labels[1], /card-b/);
    assert.equal(panelModule.cardMatchesSearch(cards[0], ids[0], "Capnuchosphaera colemani", "Figure 4"), true);
    assert.equal(panelModule.cardMatchesSearch(cards[0], ids[0], "Capnuchosphaera colemani", "13"), false);
    assert.equal(panelModule.cardMatchesSearch(cards[1], ids[1], "Capnuchosphaera colemani", "card-b"), true);
});

function makeRefreshPanel({ state, definitions, signature = "", fetchTables }) {
    const panel = Object.create(TableAnnotationPanel.prototype);
    Object.assign(panel, {
        options: { getState: () => state, fetchTables },
        documentId: state.documentId,
        root: { hidden: false },
        definitions,
        definitionsStateSignature: signature,
        definitionsLoading: false,
        definitionsRefreshSignature: null,
        loadSequence: 0,
        state: null,
        renderCards() {},
        updateSavedCount() {},
        updateControls() {},
        populateTables() {},
        populateRows() {},
        updateRowMatchStatus() {},
        setStatus() {}
    });
    return panel;
}

async function settlePromises() {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
}

test("卡片变化刷新成功后提交签名，证据变化不重复请求", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "Capnuchosphaera", species: "colemani" } },
        evidence: {},
        ready: true
    };
    let fetchCount = 0;
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [{}], matches: {}, pending: [] },
        signature: panelModule.annotationCardsSignature(state.cards),
        fetchTables: async () => {
            fetchCount += 1;
            return { tables: [{}], matches: {}, pending: [] };
        }
    });

    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 0);
    state.evidence["evidence-a"] = { data_type: "table_cell" };
    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 0);

    state.cards["card-a"].genus = "Changed";
    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 1);
    assert.equal(panel.definitionsStateSignature, panelModule.annotationCardsSignature(state.cards));
    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 1);
});

test("首次 definitions 加载期间卡片变化会在首次 GET 后补一次刷新", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "Capnuchosphaera", species: "colemani" } },
        evidence: {},
        ready: true
    };
    let fetchCount = 0;
    let resolveFirst;
    const firstRequest = new Promise((resolve) => { resolveFirst = resolve; });
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [], matches: {}, pending: [] },
        fetchTables: () => {
            fetchCount += 1;
            if (fetchCount === 1) return firstRequest;
            return Promise.resolve({ tables: [{}], matches: { current: ["card-a"] }, pending: [] });
        }
    });

    const initialLoad = panel.loadDefinitions();
    state.cards["card-a"].genus = "Changed";
    panel.refreshState();
    assert.equal(fetchCount, 1);

    resolveFirst({ tables: [{}], matches: { stale: ["card-a"] }, pending: ["stale"] });
    await initialLoad;
    await settlePromises();
    assert.equal(fetchCount, 2);
    assert.equal(panel.definitionsStateSignature, panelModule.annotationCardsSignature(state.cards));
    assert.deepEqual(panel.definitions.matches, { current: ["card-a"] });

    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 2);
});

test("刷新请求失败不提交签名，下次 state render 可重试", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "Before", species: "colemani" } },
        evidence: {},
        ready: true
    };
    const beforeSignature = panelModule.annotationCardsSignature(state.cards);
    state.cards["card-a"].genus = "After";
    let fetchCount = 0;
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [{}], matches: {}, pending: [] },
        signature: beforeSignature,
        fetchTables: async () => {
            fetchCount += 1;
            if (fetchCount === 1) throw new Error("temporary failure");
            return { tables: [{}], matches: { current: ["card-a"] }, pending: [] };
        }
    });

    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 1);
    assert.equal(panel.definitionsStateSignature, beforeSignature);

    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 2);
    assert.equal(panel.definitionsStateSignature, panelModule.annotationCardsSignature(state.cards));
});

test("加载失败时不链式重试，下次 render 使用最新签名重试", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "Before", species: "colemani" } },
        evidence: {},
        ready: true
    };
    const beforeSignature = panelModule.annotationCardsSignature(state.cards);
    let rejectFirst;
    const firstRequest = new Promise((resolve, reject) => { rejectFirst = reject; });
    let fetchCount = 0;
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [{}], matches: {}, pending: [] },
        signature: beforeSignature,
        fetchTables: () => {
            fetchCount += 1;
            if (fetchCount === 1) return firstRequest;
            return Promise.resolve({ tables: [{}], matches: { current: ["card-a"] }, pending: [] });
        }
    });

    state.cards["card-a"].genus = "During";
    panel.refreshState();
    state.cards["card-a"].genus = "Latest";
    panel.refreshState();
    rejectFirst(new Error("temporary failure"));
    await settlePromises();
    assert.equal(fetchCount, 1);
    assert.equal(panel.definitionsStateSignature, beforeSignature);

    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 2);
    assert.equal(panel.definitionsStateSignature, panelModule.annotationCardsSignature(state.cards));
});

test("加载中 A→B→A 不保留过期队列签名", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "A", species: "colemani" } },
        evidence: {},
        ready: true
    };
    const signatureA = panelModule.annotationCardsSignature(state.cards);
    let resolveFirst;
    const firstRequest = new Promise((resolve) => { resolveFirst = resolve; });
    let fetchCount = 0;
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [{}], matches: {}, pending: [] },
        signature: signatureA,
        fetchTables: () => {
            fetchCount += 1;
            if (fetchCount === 1) return firstRequest;
            return Promise.resolve({ tables: [{}], matches: {}, pending: [] });
        }
    });

    const loading = panel.loadDefinitions({ refreshOnly: true, signature: signatureA });
    state.cards["card-a"].genus = "B";
    panel.refreshState();
    state.cards["card-a"].genus = "A";
    panel.refreshState();
    resolveFirst({ tables: [{}], matches: {}, pending: [] });
    await loading;
    await settlePromises();

    assert.equal(fetchCount, 1);
    assert.equal(panel.definitionsStateSignature, signatureA);
    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 1);
});

test("加载中签名恢复时只补必要的一次最新刷新", async () => {
    const state = {
        documentId: "doc-1",
        cards: { "card-a": { genus: "A", species: "colemani" } },
        evidence: {},
        ready: true
    };
    const signatureA = panelModule.annotationCardsSignature(state.cards);
    state.cards["card-a"].genus = "B";
    const signatureB = panelModule.annotationCardsSignature(state.cards);
    let resolveFirst;
    const firstRequest = new Promise((resolve) => { resolveFirst = resolve; });
    let fetchCount = 0;
    const panel = makeRefreshPanel({
        state,
        definitions: { tables: [{}], matches: {}, pending: [] },
        signature: signatureA,
        fetchTables: () => {
            fetchCount += 1;
            if (fetchCount === 1) return firstRequest;
            return Promise.resolve({ tables: [{}], matches: { current: ["card-a"] }, pending: [] });
        }
    });

    const loading = panel.loadDefinitions({ refreshOnly: true, signature: signatureB });
    state.cards["card-a"].genus = "A";
    panel.refreshState();
    resolveFirst({ tables: [{}], matches: { stale: ["card-a"] }, pending: [] });
    await loading;
    await settlePromises();

    assert.equal(fetchCount, 2);
    assert.equal(panel.definitionsStateSignature, signatureA);
    assert.deepEqual(panel.definitions.matches, { current: ["card-a"] });
    panel.refreshState();
    await settlePromises();
    assert.equal(fetchCount, 2);
});

test("CSS 在 1075px 及以下堆叠表格面板", () => {
    const css = fs.readFileSync(path.join(repoRoot, "web/css/annotation.css"), "utf8");
    assert.match(css, /@media\s*\(max-width:\s*1075px\)/);
    assert.doesNotMatch(css, /@media\s*\(max-width:\s*980px\)/);
});

test("桌面表格面板跨满工作台高度且不被证据面板覆盖", () => {
    const css = fs.readFileSync(path.join(repoRoot, "web/css/annotation.css"), "utf8");
    const desktopRules = css.match(/@media\s*\(min-width:\s*1076px\)\s*\{([\s\S]*?)\n\}/)?.[1];
    assert.ok(desktopRules, "缺少桌面表格面板布局规则");
    assert.match(desktopRules, /\.workbench\.has-table-panel\s+\.table-annotation-panel\s*\{[^}]*grid-row:\s*1\s*\/\s*-1\s*;/);
    assert.match(desktopRules, /\.workbench\.has-table-panel\s+\.evidence-panel\s*\{[^}]*grid-column:\s*1\s*\/\s*4\s*;/);
});

test("整行应用按钮固定在表格面板底部操作栏", () => {
    const css = fs.readFileSync(path.join(repoRoot, "web/css/annotation.css"), "utf8");
    const html = fs.readFileSync(path.join(repoRoot, "web/annotation.html"), "utf8");
    const panelScript = fs.readFileSync(path.join(repoRoot, "web/js/annotation/table-annotation-panel.js"), "utf8");
    const rowSection = html.match(/<section class="table-row-batch"[\s\S]*?<\/section>/)?.[0];
    const actions = html.match(/<div class="table-annotation-actions"[\s\S]*?<\/div>/)?.[0];

    assert.ok(rowSection, "缺少整行值区域");
    assert.ok(actions, "缺少表格面板底部操作栏");
    assert.doesNotMatch(rowSection, /id="table-apply-row-button"/);
    assert.match(actions, /id="table-apply-row-button"/);
    assert.match(css, /\.table-annotation-panel\s*\{[^}]*grid-template-rows:\s*63px minmax\(0,\s*1fr\) auto;/);
    assert.match(css, /\.table-annotation-actions\s*\{[^}]*border-top:\s*1px solid var\(--border\);/);
    assert.match(panelScript, /this\.elements\.rowAction\.hidden\s*=\s*this\.elements\.rowSection\.hidden/);
});

test("E2E bbox 预期函数同时匹配行名和页码", () => {
    const spec = fs.readFileSync(path.join(repoRoot, "tests/e2e/annotation-table-batch.spec.js"), "utf8");
    assert.match(spec, /function expectedCellBbox\(table, sourceLabel, pageNo, columnKey\)/);
    assert.match(spec, /item\.source_label === sourceLabel\s*&&\s*item\.page_no === pageNo/);
    assert.match(spec, /for \(const \{ tableId, pageNo \} of \[/);
    assert.match(spec, /\{ tableId: "TABLE 2", pageNo: 7 \}/);
    assert.match(spec, /\{ tableId: "TABLE 3", pageNo: 10 \}/);
});

function makeTable4RowFixture(evidence = {}) {
    const panel = Object.create(TableAnnotationPanel.prototype);
    panel.options = { getState: () => ({ evidence }) };
    const columnKeys = ["1", "2a", "2b", "2c", "3", "4", "5", "6", "7"];
    const selection = {
        documentId: "doc1",
        cardId: "card1",
        table: {
            table_id: "TABLE 4",
            legend: null,
            columns: columnKeys.map((key, index) => ({
                key,
                bboxes: { "18": [index / 10, 0.2, index / 10 + 0.05, 0.22] }
            }))
        },
        row: {
            source_label: "Quadrisaturnalis quadrata Yeh",
            page_no: 18,
            match_key: null,
            bbox: [0, 0.1, 1, 0.3]
        }
    };
    const values = new Map(columnKeys.map((key) => [key, key === "7" ? "" : "xxxx"]));
    return { panel, selection, values };
}

test("finalisePlans 对 TABLE 4 首列重复的整行 fresh events 从当前 revision 连续 rebase", async () => {
    const { panel, selection, values } = makeTable4RowFixture();
    const built = await panel.buildRowPlans(selection, 41, values);
    const duplicateEvidence = built.plans[0].events[1].payload;
    panel.options.getState = () => ({ evidence: { existing: duplicateEvidence } });

    const result = panel.finalisePlans(built, 41);
    assert.equal(result.planned, 8);
    assert.equal(result.skipped, 1);
    assert.equal(result.events.length, 14);
    assert.deepEqual(
        result.events.map((event) => event.base_revision),
        [41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54]
    );
    assert.deepEqual(
        result.events.filter((event) => event.aggregate_type === "evidence").map((event) => event.payload.value_json.column),
        ["2a", "2b", "2c", "3", "4", "5", "6"]
    );
});

test("finalisePlans 遇到同键异值时仍整批拒绝", async () => {
    const { panel, selection, values } = makeTable4RowFixture();
    const built = await panel.buildRowPlans(selection, 41, values);
    const conflictEvidence = {
        ...built.plans[2].events[1].payload,
        value_json: { ...built.plans[2].events[1].payload.value_json, value: "different" }
    };
    panel.options.getState = () => ({ evidence: { existing: conflictEvidence } });

    assert.throws(() => panel.finalisePlans(built, 41), /冲突：1 个单元格已存在不同值，整批未保存/);
});

const wholeRowTableIds = ["TABLE 1", "TABLE 2", "TABLE 3", "TABLE 4"];

function createFakeElement(tagName) {
    return {
        tagName,
        children: [],
        dataset: {},
        attributes: {},
        hidden: false,
        disabled: false,
        value: "",
        textContent: "",
        className: "",
        append(...children) {
            this.children.push(...children);
        },
        replaceChildren(...children) {
            this.children = [...children];
        },
        setAttribute(name, value) {
            this.attributes[name] = String(value);
        },
        querySelectorAll(selector) {
            if (selector !== "input[data-column-key]") return [];
            return this.children
                .flatMap((child) => child.children || [])
                .filter((child) => child.tagName === "input" && child.dataset.columnKey);
        }
    };
}

function makeWholeRowTable(tableId) {
    return {
        table_id: tableId,
        title: tableId,
        pages: [1],
        legend: `${tableId} legend`,
        columns: ["alpha", "beta", "gamma"].map((key, index) => ({
            key,
            label: `Column ${key}`,
            bboxes: { "1": [index / 10, 0.2, index / 10 + 0.05, 0.22] }
        })),
        rows: [{
            source_label: `${tableId} row`,
            page_no: 1,
            bbox: [0, 0.1, 1, 0.3],
            match_key: null
        }]
    };
}

function makeWholeRowPanel(tableId, values = new Map()) {
    const table = makeWholeRowTable(tableId);
    const panel = Object.create(TableAnnotationPanel.prototype);
    Object.assign(panel, {
        documentId: "doc1",
        definitions: { tables: [table], matches: {}, pending: [] },
        state: { ready: true, cards: { card1: { genus: "Test", species: "row" } }, evidence: {} },
        values,
        busy: false,
        options: { getState: () => panel.state },
        elements: {
            tableSelect: { value: tableId, disabled: false },
            pageInput: { value: "1", min: "", max: "", disabled: false },
            cardSearch: { value: "", disabled: false },
            cardSelect: { value: "card1", disabled: false },
            rowSelect: Object.assign(createFakeElement("select"), {
                value: panelModule.tableRowOptionValue(table.rows[0].source_label, 1),
                disabled: false
            }),
            columnSelect: Object.assign(createFakeElement("select"), {
                value: "alpha",
                disabled: false
            }),
            valueInput: { value: "", disabled: false },
            cellFieldset: { disabled: false },
            previewButton: { disabled: false },
            saveButton: { disabled: false },
            rowSection: { hidden: false },
            rowAction: { hidden: false },
            rowValues: createFakeElement("div"),
            applyRowButton: { disabled: false, textContent: "" },
            legend: { textContent: "" },
            matchStatus: { textContent: "", className: "" }
        }
    });
    return { panel, table };
}

for (const tableId of wholeRowTableIds) {
    test(`${tableId} 切换后显示整行区并为所有列生成输入`, () => {
        const previousDocument = globalThis.document;
        globalThis.document = { createElement: createFakeElement };
        try {
            const { panel, table } = makeWholeRowPanel(tableId);
            panel.populateRows = () => {};
            panel.populateColumns = () => {};
            panel.updateControls = () => {};

            panel.onTableChange();

            assert.equal(panel.elements.rowSection.hidden, false);
            assert.equal(panel.elements.rowValues.children.length, table.columns.length);
            assert.deepEqual(
                panel.elements.rowValues.querySelectorAll("input[data-column-key]").map((input) => input.dataset.columnKey),
                table.columns.map((column) => column.key)
            );
        } finally {
            if (previousDocument === undefined) delete globalThis.document;
            else globalThis.document = previousDocument;
        }
    });

    test(`${tableId} 的 applyRow 不被表名阻止且空白列不进入计划`, async () => {
        const { panel } = makeWholeRowPanel(tableId, new Map([
            ["alpha", "R"],
            ["beta", ""],
            ["gamma", "   "]
        ]));
        let saveCalls = 0;
        let savedEvents = [];
        panel.options.save = async (callback) => {
            saveCalls += 1;
            const result = await callback(11);
            savedEvents = result.events;
            return { saved: result.events.length / 2, skipped: result.skipped };
        };
        panel.setBusy = () => {};
        panel.setStatus = () => {};
        panel.setSaveResult = () => {};

        await panel.applyRow();

        assert.equal(saveCalls, 1);
        assert.equal(savedEvents.length, 2);
        assert.deepEqual(
            savedEvents.filter((event) => event.aggregate_type === "evidence")
                .map((event) => event.payload.value_json.column),
            ["alpha"]
        );
    });

    test(`${tableId} 的非空计数正确控制整行按钮`, () => {
        const { panel } = makeWholeRowPanel(tableId, new Map([
            ["alpha", "R"],
            ["beta", "   "],
            ["gamma", ""]
        ]));

        panel.updateControls();
        assert.equal(panel.elements.applyRowButton.disabled, false);
        assert.equal(panel.elements.applyRowButton.textContent, "应用整行 1");
        assert.equal(panel.elements.rowAction.hidden, false);

        panel.values.set("alpha", " ");
        panel.updateControls();
        assert.equal(panel.elements.applyRowButton.disabled, true);
        assert.equal(panel.elements.applyRowButton.textContent, "应用整行");
    });
}
