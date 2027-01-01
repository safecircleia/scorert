// Loads /model twice (from the response, then from a copy in OPFS) and times one request on each.
import { load } from "../scorert.js";

const request = { op: "classify", messages: ["the cat sat on the mat 🙂", "ok"] };

async function measure(source) {
  let start = performance.now();
  const engine = await load(source);
  const loadMs = performance.now() - start;
  const info = engine.run({ op: "info" });
  start = performance.now();
  const answer = engine.run(request);
  const runMs = performance.now() - start;
  const warm = performance.now();
  engine.run(request);
  const result = {
    arch: info.arch,
    kernels: info.kernels,
    loadMs: Math.round(loadMs),
    runMs: Math.round(runMs),
    warmMs: Math.round(performance.now() - warm),
    ok: answer.ok,
    answer: answer.answer ?? answer.flags ?? answer.error,
    probability: answer.probability ?? answer.benign,
    wasmMiB: Math.round(engine.memoryBytes() / 2 ** 20),
  };
  engine.free();
  return result;
}

async function opfsCopy() {
  const directory = await navigator.storage.getDirectory();
  const file = await directory.getFileHandle("model.scorert", { create: true });
  await (await fetch("/model")).body.pipeTo(await file.createWritable());
  return file.getFile();
}

try {
  const fromResponse = await measure(await fetch("/model"));
  const fromOpfs = await measure(await opfsCopy());
  postMessage({ fromResponse, fromOpfs });
} catch (error) {
  postMessage({ error: String(error) });
}
