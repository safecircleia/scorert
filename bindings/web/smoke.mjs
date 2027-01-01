// Runs the web binding in headless Chrome with a model: node smoke.mjs MODEL.scorert
// Needs build.sh first and Chrome (CHROME to override the binary). Serves only on 127.0.0.1.
import { spawn } from "node:child_process";
import { createReadStream, mkdtempSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

const model = process.argv[2];
if (!model) throw new Error("usage: node smoke.mjs MODEL.scorert");
const here = new URL(".", import.meta.url).pathname;
const files = {
  "/model": [model, "application/octet-stream"],
  "/scorert.js": [join(here, "scorert.js"), "text/javascript"],
  "/pkg/scorert.js": [join(here, "pkg/scorert.js"), "text/javascript"],
  "/pkg/scorert_bg.wasm": [join(here, "pkg/scorert_bg.wasm"), "application/wasm"],
  "/smoke/worker.js": [join(here, "smoke/worker.js"), "text/javascript"],
};
const page = `<!doctype html><script type="module">
const worker = new Worker("/smoke/worker.js", { type: "module" });
const send = (data) => fetch("/result", { method: "POST", body: JSON.stringify(data) });
worker.onmessage = (event) => send(event.data);
worker.onerror = (event) => send({ error: event.message });
</script>`;

const profile = mkdtempSync(join(tmpdir(), "scorert-chrome-"));
let chrome;
const finish = (code) => {
  server.close();
  const cleanUp = () => {
    rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    process.exit(code);
  };
  if (!chrome || chrome.exitCode !== null) cleanUp();
  else {
    chrome.once("exit", () => setTimeout(cleanUp, 500));
    process.kill(-chrome.pid); // the process group, so Chrome's helpers stop writing too
  }
};
const server = createServer((request, response) => {
  if (request.url === "/result") {
    let body = "";
    request.on("data", (chunk) => (body += chunk));
    request.on("end", () => {
      process.stdout.write(`${body}\n`);
      response.end();
      const result = JSON.parse(body);
      finish(result.fromResponse?.ok && result.fromOpfs?.ok ? 0 : 1);
    });
  } else if (request.url === "/") {
    response.writeHead(200, { "content-type": "text/html" }).end(page);
  } else if (files[request.url]) {
    const [path, type] = files[request.url];
    response.writeHead(200, { "content-type": type, "content-length": statSync(path).size });
    createReadStream(path).pipe(response);
  } else {
    response.writeHead(404).end();
  }
});
server.listen(0, "127.0.0.1", () => {
  const url = `http://127.0.0.1:${server.address().port}/`;
  const args = ["--headless=new", "--disable-gpu", "--no-first-run", `--user-data-dir=${profile}`, url];
  chrome = spawn(process.env.CHROME ?? "google-chrome-stable", args, { stdio: "ignore", detached: true });
});
setTimeout(() => {
  console.error("timed out");
  finish(1);
}, 600_000);
