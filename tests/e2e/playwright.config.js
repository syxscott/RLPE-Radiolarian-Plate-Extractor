const { defineConfig } = require("@playwright/test");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const repoRoot = path.resolve(__dirname, "../..");
const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "rlpe-e2e-"));
process.env.RLPE_API_TEST_TMP = workDir;
const port = Number(process.env.RLPE_E2E_PORT || 8766);
const baseURL = process.env.RLPE_E2E_BASE_URL || `http://127.0.0.1:${port}`;
const pythonOverride = process.env.RLPE_E2E_PYTHON;
const pythonCommand = pythonOverride ? `"${pythonOverride}"` : "conda run -n dev python";

module.exports = defineConfig({
  testDir: __dirname,
  testMatch: "**/*.spec.js",
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  use: {
    baseURL,
    browserName: "chromium",
    headless: true,
    viewport: { width: 1600, height: 1000 },
    trace: "off",
    screenshot: "only-on-failure",
  },
  globalTeardown: path.join(__dirname, "global-teardown.test.cjs"),
  webServer: {
    command: `${pythonCommand} "${path.join(repoRoot, "bin", "run_web_server.py")}"`,
    url: baseURL,
    reuseExistingServer: false,
    timeout: 120_000,
    env: {
      RLPE_HOST: "127.0.0.1",
      RLPE_PORT: String(port),
      RLPE_API_KEY: "",
      RLPE_API_TEST_TMP: workDir,
      PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1",
    },
  },
});
