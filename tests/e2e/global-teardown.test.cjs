const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

function isRunDirectory(value) {
    if (typeof value !== "string" || value.length === 0) {
        return false;
    }
    const candidate = path.resolve(value);
    return path.dirname(candidate) === path.resolve(os.tmpdir())
        && path.basename(candidate).startsWith("rlpe-e2e-");
}

module.exports = async function globalTeardown() {
    const workDir = process.env.RLPE_API_TEST_TMP;
    if (!isRunDirectory(workDir)) {
        return;
    }
    await fs.promises.rm(workDir, { recursive: true, force: true });
    if (process.env.RLPE_API_TEST_TMP === workDir) {
        delete process.env.RLPE_API_TEST_TMP;
    }
};
