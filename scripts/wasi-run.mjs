// Runs a wasm32-wasip1 binary (cargo's test runner, see .cargo/config.toml).
import { readFile } from "node:fs/promises";
import { WASI } from "node:wasi";

const [file, ...args] = process.argv.slice(2);
const root = new URL("..", import.meta.url).pathname;
const wasi = new WASI({ version: "preview1", args: [file, ...args], preopens: { [root]: root } });
const module = await WebAssembly.compile(await readFile(file));
process.exit(wasi.start(await WebAssembly.instantiate(module, wasi.getImportObject())));
