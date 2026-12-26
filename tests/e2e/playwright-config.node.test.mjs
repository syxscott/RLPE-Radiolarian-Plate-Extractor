import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const configPath = require.resolve("./playwright.config.js");

function loadConfig() {
    delete require.cache[configPath];
    return require(configPath);
}

function isRunDirectory(value) {
    return typeof value === "string"
        && path.dirname(path.resolve(value)) === path.resolve(os.tmpdir())
        && path.basename(value).startsWith("rlpe-e2e-");
}

function removeRunDirectory(value) {
    if (isRunDirectory(value)) {
        fs.rmSync(value, { recursive: true, force: true });
    }
}

test("each config load creates a unique OS temporary work directory", () => {
    const previous = process.env.RLPE_API_TEST_TMP;
    const directories = [];
    try {
        const first = loadConfig();
        const second = loadConfig();
        const firstDir = first.webServer.env.RLPE_API_TEST_TMP;
        const secondDir = second.webServer.env.RLPE_API_TEST_TMP;
        directories.push(firstDir, secondDir);

        assert.ok(isRunDirectory(firstDir), `expected an OS temp run directory, got ${firstDir}`);
        assert.ok(isRunDirectory(secondDir), `expected an OS temp run directory, got ${secondDir}`);
        assert.notEqual(firstDir, secondDir);
        assert.equal(process.env.RLPE_API_TEST_TMP, secondDir);
    } finally {
        for (const directory of directories) {
            removeRunDirectory(directory);
        }
        if (previous === undefined) {
            delete process.env.RLPE_API_TEST_TMP;
        } else {
            process.env.RLPE_API_TEST_TMP = previous;
        }
    }
});

test("global teardown recursively removes the run directory", async () => {
    const previous = process.env.RLPE_API_TEST_TMP;
    const config = loadConfig();
    const workDir = config.webServer.env.RLPE_API_TEST_TMP;
    try {
        assert.ok(isRunDirectory(workDir), `expected an OS temp run directory, got ${workDir}`);
        assert.equal(typeof config.globalTeardown, "string");
        const teardown = require(config.globalTeardown);
        assert.equal(typeof teardown, "function");

        const nested = path.join(workDir, "nested", "deeper");
        fs.mkdirSync(nested, { recursive: true });
        fs.writeFileSync(path.join(nested, "fixture.bin"), "temporary");

        await teardown();

        assert.equal(fs.existsSync(workDir), false);
        assert.equal(process.env.RLPE_API_TEST_TMP, undefined);
    } finally {
        removeRunDirectory(workDir);
        if (previous === undefined) {
            delete process.env.RLPE_API_TEST_TMP;
        } else {
            process.env.RLPE_API_TEST_TMP = previous;
        }
    }
});

test("Playwright uses managed Chromium and keeps the constrained runtime settings", () => {
    const previousPort = process.env.RLPE_E2E_PORT;
    const previousTmp = process.env.RLPE_API_TEST_TMP;
    let workDir;
    try {
        delete process.env.RLPE_E2E_PORT;
        const config = loadConfig();
        workDir = config.webServer.env.RLPE_API_TEST_TMP;

        assert.equal(config.use.channel, undefined);
        assert.equal(config.use.browserName, "chromium");
        assert.equal(config.workers, 1);
        assert.equal(config.use.trace, "off");
        assert.match(config.webServer.command, /conda run -n dev python/);
        assert.match(config.webServer.env.RLPE_PORT, /^8766$/);
        assert.equal(config.webServer.env.PYTEST_DISABLE_PLUGIN_AUTOLOAD, "1");
    } finally {
        removeRunDirectory(workDir);
        if (previousPort === undefined) {
            delete process.env.RLPE_E2E_PORT;
        } else {
            process.env.RLPE_E2E_PORT = previousPort;
        }
        if (previousTmp === undefined) {
            delete process.env.RLPE_API_TEST_TMP;
        } else {
            process.env.RLPE_API_TEST_TMP = previousTmp;
        }
    }
});


test("global teardown refuses directories not created for this run", async () => {
    const previous = process.env.RLPE_API_TEST_TMP;
    const config = loadConfig();
    const workDir = config.webServer.env.RLPE_API_TEST_TMP;
    const unrelated = fs.mkdtempSync(path.join(os.tmpdir(), "rlpe-unrelated-"));
    try {
        assert.equal(typeof config.globalTeardown, "string");
        const teardown = require(config.globalTeardown);
        process.env.RLPE_API_TEST_TMP = unrelated;

        await teardown();

        assert.equal(fs.existsSync(unrelated), true);
        assert.equal(process.env.RLPE_API_TEST_TMP, unrelated);
    } finally {
        removeRunDirectory(workDir);
        fs.rmSync(unrelated, { recursive: true, force: true });
        if (previous === undefined) {
            delete process.env.RLPE_API_TEST_TMP;
        } else {
            process.env.RLPE_API_TEST_TMP = previous;
        }
    }
});
