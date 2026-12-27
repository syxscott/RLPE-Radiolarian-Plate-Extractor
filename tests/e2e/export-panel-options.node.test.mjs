import test from "node:test";
import assert from "node:assert/strict";
import { ExportPanel } from "../../web/js/annotation/export-panel.js";

class FakeElement {
    constructor(tagName) {
        this.tagName = tagName.toUpperCase();
        this.children = [];
        this.style = {};
        this.dataset = {};
        this.attributes = new Map();
        this.listeners = new Map();
        this.value = "";
        this.disabled = false;
        this.hidden = false;
        this.open = false;
        this.isConnected = false;
    }

    setAttribute(name, value) {
        this.attributes.set(name, String(value));
    }

    getAttribute(name) {
        return this.attributes.get(name) ?? null;
    }

    append(...children) {
        this.children.push(...children);
    }

    replaceChildren(...children) {
        this.children = children;
    }

    addEventListener(type, listener) {
        const listeners = this.listeners.get(type) || [];
        listeners.push(listener);
        this.listeners.set(type, listeners);
    }

    click() {
        for (const listener of this.listeners.get("click") || []) {
            listener({ target: this, preventDefault() {} });
        }
    }

    focus() {}
    showModal() { this.open = true; }
    close() { this.open = false; }

    remove() {
        this.isConnected = false;
        this.children = [];
    }
}

function installGlobal(t, name, value) {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { configurable: true, value });
    t.after(() => {
        if (descriptor) {
            Object.defineProperty(globalThis, name, descriptor);
        } else {
            delete globalThis[name];
        }
    });
}

function jsonResponse(payload) {
    return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" }
    });
}

function createHarness(t, { issues = [] } = {}) {
    const created = [];
    const order = [];
    const downloads = [];
    const body = new FakeElement("body");
    body.isConnected = true;
    const activeElement = new FakeElement("button");
    const document = {
        body,
        activeElement,
        createElement(tagName) {
            const element = new FakeElement(tagName);
            created.push(element);
            return element;
        }
    };
    installGlobal(t, "document", document);
    installGlobal(t, "localStorage", null);
    installGlobal(t, "fetch", async (url) => {
        if (url === "/annotations/documents/doc%201/citation") {
            return new Response(null, { status: 404 });
        }
        if (url === "/annotations/documents/doc%201/validation") {
            order.push("validation");
            return jsonResponse({ document_id: "doc 1", revision: 7, issues });
        }
        if (url === "/annotations/export?document_id=doc%201&format=full") {
            order.push("export");
            return new Response(new Blob(["PK\x03\x04full"], { type: "application/zip" }), { status: 200 });
        }
        throw new Error("未预期的请求：" + url);
    });
    t.mock.method(URL, "createObjectURL", (blob) => {
        order.push("download");
        downloads.push(blob);
        return "blob:full-export";
    });
    t.mock.method(URL, "revokeObjectURL", () => {});

    const panel = new ExportPanel();
    panel.open("doc 1", {
        async beforeExport(documentId) {
            assert.equal(documentId, "doc 1");
            order.push("sync");
        }
    });
    t.after(() => panel.close());
    return { panel, created, order, downloads };
}

function fullButton(panel) {
    return panel.exportButtons.find((button) => button.getAttribute("data-export-format") === "full");
}

async function clickAndWait(panel, button) {
    const runExport = panel.runExport.bind(panel);
    let pending;
    panel.runExport = (...args) => {
        pending = runExport(...args);
        return pending;
    };
    assert.ok(button, "应存在 full 导出按钮");
    button.click();
    assert.ok(pending instanceof Promise, "按钮应触发导出流程");
    await pending;
}

test("导出面板保留既有格式并展示完整标注 ZIP 选项", (t) => {
    const { panel } = createHarness(t);
    assert.deepEqual(
        panel.exportButtons.map((button) => button.getAttribute("data-export-format")),
        ["jsonl", "csv", "xlsx", "images", "rlpe", "full"]
    );
    const button = fullButton(panel);
    assert.ok(button, "应存在 full 导出按钮");
    assert.equal(button.children[0].textContent, "完整标注 ZIP（含 PDF）");
    for (const term of ["PDF", "JSON", "Excel", "CSV", "图像", "事件历史"]) {
        assert.ok(button.children[1].textContent.includes(term), "完整导出说明应包含 " + term);
    }
});

test("完整 ZIP 导出复用同步、校验和 Blob 下载门禁", async (t) => {
    const { panel, created, order, downloads } = createHarness(t);
    await clickAndWait(panel, fullButton(panel));

    assert.deepEqual(order, ["sync", "validation", "export", "download"]);
    assert.equal(downloads.length, 1);
    assert.equal(await downloads[0].text(), "PK\x03\x04full");
    const anchor = created.find((element) => element.tagName === "A");
    assert.equal(anchor.download, "annotations-full.zip");
    assert.equal(panel.status.textContent, "已下载 annotations-full.zip。");
});

test("完整 ZIP 导出在校验发现问题时停止且不下载", async (t) => {
    const { panel, created, order, downloads } = createHarness(t, {
        issues: [{ code: "missing_field", message: "缺少必填字段" }]
    });
    await clickAndWait(panel, fullButton(panel));

    assert.deepEqual(order, ["sync", "validation"]);
    assert.equal(downloads.length, 0);
    assert.equal(created.some((element) => element.tagName === "A"), false);
    assert.equal(panel.issuesSection.hidden, false);
    assert.match(panel.status.textContent, /已取消导出/);
});
