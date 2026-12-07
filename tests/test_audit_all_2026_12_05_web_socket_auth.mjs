import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const appSource = fs.readFileSync(new URL("../web/js/app.js", import.meta.url), "utf8");

function extractFunction(name) {
  const match = appSource.match(new RegExp(`function ${name}\\([\\s\\S]*?\\n}`));
  assert.ok(match, `${name} must be defined in web/js/app.js`);
  return match[0];
}

function loadHelpers({ apiBaseUrl = "", apiAccessKey = "" } = {}) {
  const context = vm.createContext({
    CONFIG: { apiBaseUrl, apiAccessKey },
    window: { location: { origin: "http://localhost:8000" } },
    TextEncoder,
    btoa,
    WebSocket: class {
      constructor(url, protocols) {
        this.url = url;
        this.protocols = protocols;
      }
    },
  });
  vm.runInContext(
    `${extractFunction("webSocketProtocols")}\n${extractFunction("openJobWebSocket")}`,
    context,
  );
  return context;
}

function expectedProtocols(apiKey) {
  const token = Buffer.from(apiKey, "utf8")
    .toString("base64url")
    .replace(/=+$/, "");
  return ["rlpe-api-key", token];
}

test("browser WebSocket helper authenticates without putting the key in the URL", () => {
  const apiKey = "key with spaces,汉字";
  const context = loadHelpers({ apiAccessKey: apiKey });
  const socket = context.openJobWebSocket("job/1");
  assert.equal(socket.url, "ws://localhost:8000/ws/jobs/job%2F1");
  assert.deepEqual(Array.from(socket.protocols), expectedProtocols(apiKey));
  assert.equal(socket.url.includes(apiKey), false);
});

test("browser WebSocket helper preserves no-key loopback behavior", () => {
  const context = loadHelpers();
  assert.equal(context.webSocketProtocols(), undefined);
  const socket = context.openJobWebSocket("job-1");
  assert.equal(socket.url, "ws://localhost:8000/ws/jobs/job-1");
  assert.equal(socket.protocols, undefined);
});

test("browser WebSocket helper maps https API bases to wss", () => {
  const context = loadHelpers({ apiBaseUrl: "https://example.test/base" });
  const socket = context.openJobWebSocket("job-1");
  assert.equal(socket.url, "wss://example.test/base/ws/jobs/job-1");
});
