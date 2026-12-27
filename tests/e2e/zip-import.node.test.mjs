import test from "node:test";
import assert from "node:assert/strict";
import { importAnnotatedZip } from "../../web/js/annotation/zip-import.js";

function createFile(name = "plate.zip") {
    const bytes = new TextEncoder().encode("PK\x03\x04 test package");
    if (typeof File === "function") {
        return new File([bytes], name, { type: "application/zip" });
    }
    const blob = new Blob([bytes], { type: "application/zip" });
    Object.defineProperty(blob, "name", { value: name });
    return blob;
}

function installGlobals(t, { fetchImpl, storage }) {
    const fetchDescriptor = Object.getOwnPropertyDescriptor(globalThis, "fetch");
    const storageDescriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "fetch", {
        configurable: true,
        value: fetchImpl
    });
    Object.defineProperty(globalThis, "localStorage", {
        configurable: true,
        value: storage
    });
    t.after(() => {
        if (fetchDescriptor) {
            Object.defineProperty(globalThis, "fetch", fetchDescriptor);
        } else {
            delete globalThis.fetch;
        }
        if (storageDescriptor) {
            Object.defineProperty(globalThis, "localStorage", storageDescriptor);
        } else {
            delete globalThis.localStorage;
        }
    });
}

function jsonResponse(payload, status = 200) {
    return new Response(JSON.stringify(payload), {
        status,
        headers: { "Content-Type": "application/json" }
    });
}

function importedReport() {
    return {
        status: "imported",
        document_id: "doc-1",
        revision: 3,
        counts: {
            specimen_cards: 2,
            evidence: 1,
            geo_contexts: 0,
            regions: 1,
            text_anchors: 1
        },
        detail: null
    };
}

test("importAnnotatedZip 上传 file 字段、注入 API key，并原样返回 imported 报告", async (t) => {
    const file = createFile();
    const report = importedReport();
    const calls = [];
    const progress = [];
    const storage = {
        getItem(key) {
            assert.equal(key, "rlpe.apiAccessKey");
            return "  test-key  ";
        }
    };
    installGlobals(t, {
        storage,
        fetchImpl: async (url, options) => {
            calls.push({ url, options });
            return jsonResponse(report);
        }
    });

    const result = await importAnnotatedZip(file, {
        onProgress(event) {
            progress.push(event);
        }
    });

    assert.deepEqual(result, report);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, "/annotations/import");
    assert.equal(calls[0].options.method, "POST");
    assert.equal(calls[0].options.headers["X-API-Key"], "test-key");
    assert.equal(Object.hasOwn(calls[0].options.headers, "Content-Type"), false);
    assert.ok(calls[0].options.body instanceof FormData);
    const uploaded = calls[0].options.body.get("file");
    assert.ok(uploaded instanceof File);
    assert.equal(uploaded.name, "plate.zip");
    assert.equal(uploaded.size, file.size);
    assert.equal(uploaded.type, file.type);
    assert.deepEqual(
        new Uint8Array(await uploaded.arrayBuffer()),
        new Uint8Array(await file.arrayBuffer())
    );
    assert.deepEqual(progress.map((event) => event.phase), ["start", "uploading", "complete"]);
    assert.equal(progress.at(-1).report, result);
    assert.ok(progress.every((event) => !Object.hasOwn(event, "percent")));
});

test("importAnnotatedZip 在 localStorage 不可用时仍可返回 skipped 报告", async (t) => {
    const report = {
        status: "skipped",
        document_id: "doc-1",
        revision: 3,
        counts: { specimen_cards: 2 },
        detail: null
    };
    let request;
    installGlobals(t, {
        storage: {
            getItem() {
                throw new Error("storage denied");
            }
        },
        fetchImpl: async (url, options) => {
            request = { url, options };
            return jsonResponse(report);
        }
    });

    const result = await importAnnotatedZip(createFile());

    assert.deepEqual(result, report);
    assert.equal(request.options.headers["X-API-Key"], undefined);
    assert.equal(Object.hasOwn(request.options.headers, "Content-Type"), false);
});

test("importAnnotatedZip 将 409 rejected 报告抛出并保留 status、detail 和 report", async (t) => {
    const report = {
        status: "rejected",
        document_id: "doc-1",
        revision: 3,
        counts: { specimen_cards: 2 },
        detail: "document 'doc-1' already exists with different content"
    };
    const progress = [];
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => jsonResponse(report, 409)
    });

    await assert.rejects(
        importAnnotatedZip(createFile(), { onProgress: (event) => progress.push(event) }),
        (error) => {
            assert.equal(error.status, 409);
            assert.equal(error.detail, report.detail);
            assert.deepEqual(error.report, report);
            assert.match(error.message, /already exists with different content/);
            assert.doesNotMatch(error.message, /imported|skipped/);
            return true;
        }
    );
    assert.deepEqual(progress.map((event) => event.phase), ["start", "uploading"]);
});

test("importAnnotatedZip 将 400 后端 detail 保留在错误中", async (t) => {
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => jsonResponse({ detail: "manifest_missing: manifest.json" }, 400)
    });

    await assert.rejects(importAnnotatedZip(createFile()), (error) => {
        assert.equal(error.status, 400);
        assert.equal(error.detail, "manifest_missing: manifest.json");
        assert.match(error.message, /manifest_missing/);
        return true;
    });
});

test("importAnnotatedZip 网络失败抛出带 cause 的错误且不发送完成进度", async (t) => {
    const cause = new TypeError("Failed to fetch");
    const progress = [];
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => {
            throw cause;
        }
    });

    await assert.rejects(
        importAnnotatedZip(createFile(), { onProgress: (event) => progress.push(event) }),
        (error) => {
            assert.equal(error.cause, cause);
            assert.equal(error.status, undefined);
            assert.match(error.message, /无法连接|网络/);
            return true;
        }
    );
    assert.deepEqual(progress.map((event) => event.phase), ["start", "uploading"]);
});

test("importAnnotatedZip 不等待进度回调且回调异常不影响导入", { timeout: 1000 }, async (t) => {
    const report = importedReport();
    const progress = [];
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => jsonResponse(report)
    });

    const result = await importAnnotatedZip(createFile(), {
        onProgress(event) {
            progress.push(event);
            return new Promise(() => {});
        }
    });

    assert.deepEqual(result, report);
    assert.deepEqual(progress.map((event) => event.phase), ["start", "uploading", "complete"]);
    assert.equal(progress.at(-1).report, result);

    const throwingProgress = [];
    const secondResult = await importAnnotatedZip(createFile(), {
        onProgress(event) {
            throwingProgress.push(event);
            throw new Error("progress callback failed");
        }
    });
    assert.deepEqual(secondResult, report);
    assert.deepEqual(throwingProgress.map((event) => event.phase), ["start", "uploading", "complete"]);
});

test("importAnnotatedZip 不把 HTTP 200 的 rejected 报告伪装成成功", async (t) => {
    const report = {
        status: "rejected",
        document_id: "doc-1",
        revision: 0,
        counts: {},
        detail: "import failed"
    };
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => jsonResponse(report)
    });

    await assert.rejects(importAnnotatedZip(createFile()), (error) => {
        assert.equal(error.status, 200);
        assert.equal(error.detail, "import failed");
        assert.deepEqual(error.report, report);
        return true;
    });
});

test("importAnnotatedZip 对缺失文件和无效 JSON 给出明确错误", async (t) => {
    let fetchCalls = 0;
    installGlobals(t, {
        storage: null,
        fetchImpl: async () => {
            fetchCalls += 1;
            return new Response("not-json", { status: 200 });
        }
    });

    await assert.rejects(importAnnotatedZip(null), TypeError);
    assert.equal(fetchCalls, 0);
    await assert.rejects(importAnnotatedZip(createFile()), (error) => {
        assert.equal(error.status, 200);
        assert.match(error.message, /JSON/);
        return true;
    });
});
