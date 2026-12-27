import path from "node:path";
import { randomUUID } from "node:crypto";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { deflateRawSync, inflateRawSync } from "node:zlib";
import { test, expect } from "@playwright/test";

const samplePdf = path.join(__dirname, "../../data/pdfs/feng2007.pdf");
const SESSION_DOCUMENT_KEY = "rlpe.annotationSessionDocument";
const EMPTY_COUNTS = {
    specimen_cards: 0,
    evidence: 0,
    geo_contexts: 0,
    regions: 0,
    text_anchors: 0
};

function sha256(buffer) {
    return createHash("sha256").update(buffer).digest("hex");
}

function canonicalJson(value) {
    if (Array.isArray(value)) {
        return `[${value.map(canonicalJson).join(",")}]`;
    }
    if (value && typeof value === "object") {
        return `{${Object.keys(value).sort().map((key) => (
            `${JSON.stringify(key)}:${canonicalJson(value[key])}`
        )).join(",")}}`;
    }
    return JSON.stringify(value);
}

const CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let index = 0; index < table.length; index += 1) {
        let value = index;
        for (let bit = 0; bit < 8; bit += 1) {
            value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
        }
        table[index] = value >>> 0;
    }
    return table;
})();

function crc32(buffer) {
    let crc = 0xffffffff;
    for (const byte of buffer) {
        crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
    }
    return (crc ^ 0xffffffff) >>> 0;
}

function readZipEntries(buffer) {
    let eocdOffset = buffer.length - 22;
    while (eocdOffset >= 0 && buffer.readUInt32LE(eocdOffset) !== 0x06054b50) {
        eocdOffset -= 1;
    }
    if (eocdOffset < 0) {
        throw new Error("ZIP end-of-central-directory record not found");
    }

    const entryCount = buffer.readUInt16LE(eocdOffset + 10);
    let offset = buffer.readUInt32LE(eocdOffset + 16);
    const entries = {};
    for (let index = 0; index < entryCount; index += 1) {
        if (buffer.readUInt32LE(offset) !== 0x02014b50) {
            throw new Error(`Invalid ZIP central header at ${offset}`);
        }
        const compressionMethod = buffer.readUInt16LE(offset + 10);
        const compressedSize = buffer.readUInt32LE(offset + 20);
        const nameLength = buffer.readUInt16LE(offset + 28);
        const extraLength = buffer.readUInt16LE(offset + 30);
        const commentLength = buffer.readUInt16LE(offset + 32);
        const localOffset = buffer.readUInt32LE(offset + 42);
        const name = buffer.subarray(offset + 46, offset + 46 + nameLength).toString("utf8");
        if (buffer.readUInt32LE(localOffset) !== 0x04034b50) {
            throw new Error(`Invalid ZIP local header for ${name}`);
        }
        const localNameLength = buffer.readUInt16LE(localOffset + 26);
        const localExtraLength = buffer.readUInt16LE(localOffset + 28);
        const dataStart = localOffset + 30 + localNameLength + localExtraLength;
        const compressed = buffer.subarray(dataStart, dataStart + compressedSize);
        if (compressionMethod === 0) {
            entries[name] = Buffer.from(compressed);
        } else if (compressionMethod === 8) {
            entries[name] = inflateRawSync(compressed);
        } else {
            throw new Error(`Unsupported ZIP compression method ${compressionMethod} for ${name}`);
        }
        offset += 46 + nameLength + extraLength + commentLength;
    }
    return entries;
}

function buildZip(entries) {
    const localParts = [];
    const centralParts = [];
    let offset = 0;
    const names = Object.keys(entries);

    for (const name of names) {
        const payload = entries[name];
        const nameBuffer = Buffer.from(name, "utf8");
        const compressed = deflateRawSync(payload);
        const checksum = crc32(payload);

        const local = Buffer.alloc(30);
        local.writeUInt32LE(0x04034b50, 0);
        local.writeUInt16LE(20, 4);
        local.writeUInt16LE(0x0800, 6);
        local.writeUInt16LE(8, 8);
        local.writeUInt16LE(0x21, 12);
        local.writeUInt32LE(checksum, 14);
        local.writeUInt32LE(compressed.length, 18);
        local.writeUInt32LE(payload.length, 22);
        local.writeUInt16LE(nameBuffer.length, 26);
        localParts.push(local, nameBuffer, compressed);

        const central = Buffer.alloc(46);
        central.writeUInt32LE(0x02014b50, 0);
        central.writeUInt16LE(20, 4);
        central.writeUInt16LE(20, 6);
        central.writeUInt16LE(0x0800, 8);
        central.writeUInt16LE(8, 10);
        central.writeUInt16LE(0x21, 14);
        central.writeUInt32LE(checksum, 16);
        central.writeUInt32LE(compressed.length, 20);
        central.writeUInt32LE(payload.length, 24);
        central.writeUInt16LE(nameBuffer.length, 28);
        central.writeUInt32LE(offset, 42);
        centralParts.push(central, nameBuffer);

        offset += local.length + nameBuffer.length + compressed.length;
    }

    const centralBuffer = Buffer.concat(centralParts);
    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(0x06054b50, 0);
    eocd.writeUInt16LE(names.length, 8);
    eocd.writeUInt16LE(names.length, 10);
    eocd.writeUInt32LE(centralBuffer.length, 12);
    eocd.writeUInt32LE(offset, 16);
    return Buffer.concat([...localParts, centralBuffer, eocd]);
}

function manifestCsv(files) {
    return [
        "path,size,sha256",
        ...files.map((entry) => `${entry.path},${entry.size},${entry.sha256}`)
    ].join("\n") + "\n";
}

function updateManifestEntry(manifest, path, payload) {
    const entry = manifest.files.find((candidate) => candidate.path === path);
    if (!entry) {
        throw new Error(`Manifest entry not found: ${path}`);
    }
    entry.size = payload.length;
    entry.sha256 = sha256(payload);
}

function remapEmptyPackage(buffer, documentId) {
    const entries = readZipEntries(buffer);
    const manifestPath = Object.keys(entries).find((name) => name.endsWith("/manifest.json"));
    if (!manifestPath) {
        throw new Error("Full export did not contain manifest.json");
    }
    const root = manifestPath.slice(0, -"/manifest.json".length);
    const manifest = JSON.parse(entries[manifestPath].toString("utf8"));
    const statePath = `${root}/data/state.json`;
    const eventsPath = `${root}/data/events.jsonl`;
    const validationPath = `${root}/data/validation.json`;
    const state = JSON.parse(entries[statePath].toString("utf8"));
    const validation = JSON.parse(entries[validationPath].toString("utf8"));
    if (state.revision !== 0 || entries[eventsPath].length !== 0) {
        throw new Error("Round-trip fixture must use an empty revision-zero document");
    }

    state.document_id = documentId;
    validation.document_id = documentId;
    const stateBytes = Buffer.from(canonicalJson(state), "utf8");
    const validationBytes = Buffer.from(canonicalJson(validation), "utf8");
    entries[statePath] = stateBytes;
    entries[validationPath] = validationBytes;
    manifest.document_id = documentId;
    updateManifestEntry(manifest, statePath, stateBytes);
    updateManifestEntry(manifest, validationPath, validationBytes);
    manifest.content_sha256 = sha256(Buffer.from(
        `${stateBytes.toString("utf8")}\n${entries[eventsPath].toString("utf8")}\n${manifest.pdf_sha256}`,
        "utf8"
    ));
    entries[`${root}/manifest.csv`] = Buffer.from(manifestCsv(manifest.files), "utf8");
    entries[manifestPath] = Buffer.from(canonicalJson(manifest), "utf8");
    return buildZip(entries);
}

async function createRoundtripPackage(request) {
    const pdf = await readFile(samplePdf);
    const upload = await request.post("/annotations/documents", {
        multipart: {
            file: {
                name: "feng2007.pdf",
                mimeType: "application/pdf",
                buffer: pdf
            }
        }
    });
    const uploadText = await upload.text();
    expect(upload.ok(), `PDF upload failed: ${upload.status()} ${uploadText}`).toBeTruthy();
    const sourceDocumentId = JSON.parse(uploadText).document_id;
    expect(typeof sourceDocumentId).toBe("string");

    const exported = await request.get(
        `/annotations/export?document_id=${encodeURIComponent(sourceDocumentId)}&format=full`
    );
    expect(exported.ok(), `Full export failed: ${exported.status()}`).toBeTruthy();
    const documentId = `zip-${randomUUID()}`;
    const buffer = remapEmptyPackage(await exported.body(), documentId);
    return { buffer, documentId, sourceDocumentId };
}

async function openDocument(page, documentId) {
    await page.addInitScript(({ key, id, filename }) => {
        sessionStorage.setItem(key, JSON.stringify({ documentId: id, filename }));
    }, { key: SESSION_DOCUMENT_KEY, id: documentId, filename: "feng2007.pdf" });
    await page.goto("/web/annotation.html");
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
}

async function sessionDocumentId(page) {
    return page.evaluate((key) => {
        const saved = JSON.parse(sessionStorage.getItem(key) || "null");
        return saved?.documentId || null;
    }, SESSION_DOCUMENT_KEY);
}

async function canvasSignature(page) {
    return page.locator("#pdf-canvas-host canvas").evaluate((canvas) => canvas.toDataURL());
}

async function pageState(page) {
    return {
        documentId: await sessionDocumentId(page),
        page: await page.locator("#page-input").inputValue(),
        pageCount: await page.locator("#page-count").textContent(),
        canvas: await canvasSignature(page)
    };
}

test("ZIP UI imports a full package, opens it, skips duplicates, and offers full export", async ({ page, request }) => {
    const fixture = await createRoundtripPackage(request);
    const documentFileRequests = [];
    await page.route("**/annotations/documents/*/file", async (route) => {
        documentFileRequests.push(new URL(route.request().url()).pathname);
        await route.continue();
    });
    await openDocument(page, fixture.sourceDocumentId);
    const sourceState = await pageState(page);
    const sourceRequestCount = documentFileRequests.length;

    await expect(page.locator("#zip-input")).toHaveCount(1);
    await expect(page.locator("#zip-input")).toHaveAttribute("accept", "application/zip,.zip");
    await expect(page.locator("#zip-import-button")).toBeVisible();

    await page.locator("#zip-input").setInputFiles({
        name: "broken.zip",
        mimeType: "application/zip",
        buffer: Buffer.from("not a zip package")
    });
    await page.locator("#zip-import-button").click();
    await expect(page.locator("#zip-import-status")).toContainText("错误");
    await expect(page.locator("#toast")).toContainText("ZIP 导入失败");
    expect(documentFileRequests).toHaveLength(sourceRequestCount);
    expect(await pageState(page)).toEqual(sourceState);

    let releaseImport;
    const importGate = new Promise((resolve) => { releaseImport = resolve; });
    let markImportStarted;
    const importStarted = new Promise((resolve) => { markImportStarted = resolve; });
    await page.route("**/annotations/import", async (route) => {
        markImportStarted();
        await importGate;
        await route.continue();
    });

    await page.locator("#zip-input").setInputFiles({
        name: "roundtrip.zip",
        mimeType: "application/zip",
        buffer: fixture.buffer
    });
    await page.locator("#zip-import-button").click();
    await importStarted;
    await expect(page.locator("#zip-import-status")).toContainText("正在上传 ZIP");
    releaseImport();

    await expect(page.locator("#zip-import-status")).toContainText("imported");
    await expect(page.locator("#zip-import-status")).toContainText(`文档 ${fixture.documentId}`);
    await expect(page.locator("#zip-import-status")).toContainText("revision 0");
    await expect(page.locator("#zip-import-status")).toContainText("标本卡 0");
    await expect.poll(() => sessionDocumentId(page)).toBe(fixture.documentId);
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();

    await page.locator("#zip-input").setInputFiles({
        name: "roundtrip.zip",
        mimeType: "application/zip",
        buffer: fixture.buffer
    });
    await page.locator("#zip-import-button").click();
    await expect(page.locator("#zip-import-status")).toContainText("skipped");
    await expect(page.locator("#zip-import-status")).toContainText(`文档 ${fixture.documentId}`);
    await expect(page.locator("#zip-import-status")).toContainText("revision 0");
    await expect.poll(() => sessionDocumentId(page)).toBe(fixture.documentId);
    await expect(page.locator("#pdf-canvas-host canvas")).toBeVisible();
    await expect(page.locator("#pdf-loading")).toBeHidden();
    const importedState = await pageState(page);
    const importedRequestCount = documentFileRequests.length;

    await page.getByRole("button", { name: "导出", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "导出标注", exact: true });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole("button", { name: /^完整标注 ZIP（含 PDF）/ })).toBeVisible();
    await dialog.getByRole("button", { name: "关闭导出面板", exact: true }).click();
    await expect(dialog).toBeHidden();

    await page.unroute("**/annotations/import");
    await page.route("**/annotations/import", async (route) => {
        await route.fulfill({
            status: 409,
            contentType: "application/json",
            body: JSON.stringify({
                status: "rejected",
                document_id: fixture.documentId,
                revision: 0,
                counts: EMPTY_COUNTS,
                detail: "document already exists with different content"
            })
        });
    });
    await page.locator("#zip-input").setInputFiles({
        name: "conflict.zip",
        mimeType: "application/zip",
        buffer: fixture.buffer
    });
    await page.locator("#zip-import-button").click();
    await expect(page.locator("#zip-import-status")).toContainText("rejected");
    await expect(page.locator("#zip-import-status")).toContainText("HTTP 409");
    await expect(page.locator("#zip-import-status")).toContainText(`文档 ${fixture.documentId}`);
    await expect(page.locator("#zip-import-status")).toContainText("revision 0");
    await expect(page.locator("#zip-import-status")).toContainText("后端明细：document already exists with different content");
    expect(documentFileRequests).toHaveLength(importedRequestCount);
    expect(await pageState(page)).toEqual(importedState);

    const openFailureFixture = await createRoundtripPackage(request);
    const beforeOpenFailureState = await pageState(page);
    await page.unroute("**/annotations/import");
    await page.route(`**/annotations/documents/${openFailureFixture.documentId}/file`, async (route) => {
        await route.abort("failed");
    });
    await page.locator("#zip-input").setInputFiles({
        name: "open-failure.zip",
        mimeType: "application/zip",
        buffer: openFailureFixture.buffer
    });
    await page.locator("#zip-import-button").click();
    await expect(page.locator("#zip-import-status")).toContainText("imported");
    await expect(page.locator("#zip-import-status")).toContainText(`文档 ${openFailureFixture.documentId}`);
    await expect(page.locator("#zip-import-status")).toContainText("打开文档失败");
    expect(await sessionDocumentId(page)).toBe(fixture.documentId);
    expect(await pageState(page)).toEqual(beforeOpenFailureState);
});
