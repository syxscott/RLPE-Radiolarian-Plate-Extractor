import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repositoryRoot = fileURLToPath(new URL("../../", import.meta.url));
const pdfjsRoot = path.join(repositoryRoot, "web/vendor/pdfjs");
const viewerUrl = new URL("../../web/js/annotation/pdf-viewer.js", import.meta.url);
const viewerSource = await readFile(viewerUrl, "utf8");
const pdfjsImport = 'import * as pdfjs from "/web/vendor/pdfjs/pdf.min.mjs";';
assert.equal(viewerSource.includes(pdfjsImport), true, "PDFViewer 的 pdfjs 导入约定已变化");
const testableSource = viewerSource.replace(
    pdfjsImport,
    "const pdfjs = globalThis.__pdfjsTestDouble;"
);
const getDocumentCalls = [];
globalThis.__pdfjsTestDouble = {
    GlobalWorkerOptions: {},
    getDocument(options) {
        getDocumentCalls.push(options);
        return {
            promise: Promise.resolve({ numPages: 1, destroy: async () => {} }),
            destroy: async () => {}
        };
    }
};
const { PDFViewer } = await import(
    `data:text/javascript;base64,${Buffer.from(testableSource).toString("base64")}`
);
delete globalThis.__pdfjsTestDouble;

const PDFJS_VERSION = "6.5.438";
const EXPECTED_FILES = {
    "pdf.min.mjs": "3a88402882cfa3e7e72c2c9b5149f52f0f88baf1c5b62aa11a41abdbc2072440",
    "pdf.worker.min.mjs": "1e64c8240e54735ec5913b37acd5134747799cb8c6bb3777c70adbc01232d2aa",
    "LICENSE": "0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594"
};
const EXPECTED_DIRECTORIES = {
    "cmaps": {
        count: 169,
        hash: "f79f55e2765bb9656f9abeec040dc1989f24257396f9eef5b127e08117604ed3"
    },
    "wasm": {
        count: 15,
        hash: "9bdfc669e048767e58cdfac4c614c6f989af01206753c0c304663c0ba5b4c0d0"
    },
    "standard_fonts": {
        count: 16,
        hash: "b237e2906cc6b4a47bfe9ef11d8dcbcbedc3b0a655a14127ad2ff8b4d92e1950"
    }
};

function sha256(bytes) {
    return createHash("sha256").update(bytes).digest("hex");
}

async function listFiles(directory) {
    const entries = await readdir(directory, { withFileTypes: true });
    const files = [];
    for (const entry of entries) {
        const fullPath = path.join(directory, entry.name);
        if (entry.isDirectory()) {
            files.push(...await listFiles(fullPath));
        } else if (entry.isFile()) {
            files.push(fullPath);
        }
    }
    return files;
}

async function directoryDigest(directory) {
    const files = await listFiles(directory);
    files.sort((left, right) => {
        const leftPath = path.relative(directory, left).replaceAll("\\", "/");
        const rightPath = path.relative(directory, right).replaceAll("\\", "/");
        return leftPath < rightPath ? -1 : leftPath > rightPath ? 1 : 0;
    });
    const hash = createHash("sha256");
    for (const file of files) {
        hash.update(path.relative(directory, file).replaceAll("\\", "/"));
        hash.update("\0");
        hash.update(await readFile(file));
    }
    return { count: files.length, hash: hash.digest("hex") };
}

test("PDF.js runtime files and version match the official 6.5.438 release", async () => {
    for (const [file, expectedHash] of Object.entries(EXPECTED_FILES)) {
        const bytes = await readFile(path.join(pdfjsRoot, file));
        assert.equal(sha256(bytes), expectedHash, `${file} 与官方 6.5.438 文件不一致`);
    }
    for (const file of ["pdf.min.mjs", "pdf.worker.min.mjs"]) {
        const source = await readFile(path.join(pdfjsRoot, file), "utf8");
        const version = source.match(/pdfjsVersion\s*=\s*([0-9.]+)/)?.[1];
        assert.equal(version, PDFJS_VERSION, `${file} 版本不一致`);
    }
});

for (const [directory, expected] of Object.entries(EXPECTED_DIRECTORIES)) {
    test(`PDF.js ${directory}/ assets match the official 6.5.438 release`, async () => {
        assert.deepEqual(
            await directoryDigest(path.join(pdfjsRoot, directory)),
            expected,
            `${directory}/ 文件缺失或与官方 6.5.438 资源不一致`
        );
    });
}

test("PDFViewer configures local WASM and standard fonts in both API-key branches", async (t) => {
    const previousStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    t.after(() => {
        if (previousStorage) {
            Object.defineProperty(globalThis, "localStorage", previousStorage);
        } else {
            delete globalThis.localStorage;
        }
    });

    for (const apiKey of [null, "test-api-key"]) {
        getDocumentCalls.length = 0;
        Object.defineProperty(globalThis, "localStorage", {
            configurable: true,
            value: { getItem: () => apiKey }
        });
        const viewer = Object.create(PDFViewer.prototype);
        Object.assign(viewer, {
            loadSequence: 0,
            renderSequence: 0,
            loadingTask: null,
            pdf: null,
            documentId: null,
            cancelActiveRender() {},
            clearPage() {},
            emit() {},
            async destroyCurrentDocument() {
                this.loadingTask = null;
                this.pdf = null;
            }
        });

        await viewer.load("doc-1");

        assert.deepEqual(getDocumentCalls, [{
            url: "/annotations/documents/doc-1/file",
            cMapUrl: "/web/vendor/pdfjs/cmaps/",
            cMapPacked: true,
            wasmUrl: "/web/vendor/pdfjs/wasm/",
            standardFontDataUrl: "/web/vendor/pdfjs/standard_fonts/",
            ...(apiKey ? { httpHeaders: { "X-API-Key": apiKey } } : {})
        }]);
    }
});
