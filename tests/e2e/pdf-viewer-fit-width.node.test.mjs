import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const viewerUrl = new URL("../../web/js/annotation/pdf-viewer.js", import.meta.url);
const viewerSource = await readFile(viewerUrl, "utf8");
const pdfjsImport = 'import * as pdfjs from "/web/vendor/pdfjs/pdf.min.mjs";';
assert.equal(viewerSource.includes(pdfjsImport), true, "PDFViewer 的 pdfjs 导入约定已变化");
const testableSource = viewerSource.replace(
    pdfjsImport,
    "const pdfjs = globalThis.__pdfjsTestDouble;"
);
globalThis.__pdfjsTestDouble = { GlobalWorkerOptions: {} };
const { PDFViewer } = await import(
    `data:text/javascript;base64,${Buffer.from(testableSource).toString("base64")}`
);
delete globalThis.__pdfjsTestDouble;

function deferred() {
    let resolve;
    const promise = new Promise((resolvePromise) => {
        resolve = resolvePromise;
    });
    return { promise, resolve };
}

function pdfPage(width = 100) {
    return {
        getViewport({ scale }) {
            assert.equal(scale, 1);
            return { width };
        }
    };
}

function createViewer(pdf) {
    const viewer = Object.create(PDFViewer.prototype);
    Object.assign(viewer, {
        pdf,
        pageNo: 1,
        loadSequence: 7,
        scale: 1.5
    });
    viewer.testRenders = [];
    viewer.renderPage = async (pageNo) => {
        viewer.testRenders.push({ pageNo, scale: viewer.scale });
    };
    return viewer;
}

test("fitWidth ignores an old getPage result after the document changes", async () => {
    const pageGate = deferred();
    const oldPdf = {
        getPage(pageNo) {
            assert.equal(pageNo, 1);
            return pageGate.promise;
        }
    };
    const viewer = createViewer(oldPdf);
    const pending = viewer.fitWidth(300);

    viewer.pdf = { numPages: 2 };
    viewer.loadSequence += 1;
    viewer.pageNo = 2;
    pageGate.resolve(pdfPage());
    await pending;

    assert.equal(viewer.scale, 1.5);
    assert.deepEqual(viewer.testRenders, []);
});

test("fitWidth ignores an old getPage result after the page changes", async () => {
    const pageGate = deferred();
    const pdf = {
        getPage(pageNo) {
            assert.equal(pageNo, 1);
            return pageGate.promise;
        }
    };
    const viewer = createViewer(pdf);
    const pending = viewer.fitWidth(300);

    viewer.pageNo = 2;
    pageGate.resolve(pdfPage());
    await pending;

    assert.equal(viewer.scale, 1.5);
    assert.deepEqual(viewer.testRenders, []);
});

test("fitWidth ignores an old getPage result after the load sequence changes", async () => {
    const pageGate = deferred();
    const pdf = {
        getPage(pageNo) {
            assert.equal(pageNo, 1);
            return pageGate.promise;
        }
    };
    const viewer = createViewer(pdf);
    const pending = viewer.fitWidth(300);

    viewer.loadSequence += 1;
    pageGate.resolve(pdfPage());
    await pending;

    assert.equal(viewer.scale, 1.5);
    assert.deepEqual(viewer.testRenders, []);
});

test("fitWidth still applies the scale when the document and page are unchanged", async () => {
    const pdf = {
        async getPage(pageNo) {
            assert.equal(pageNo, 1);
            return pdfPage(150);
        }
    };
    const viewer = createViewer(pdf);

    await viewer.fitWidth(300);

    assert.equal(viewer.scale, 2);
    assert.deepEqual(viewer.testRenders, [{ pageNo: 1, scale: 2 }]);
});
