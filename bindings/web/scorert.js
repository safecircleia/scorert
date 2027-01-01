// ScoreRT in the browser. run() blocks while the model works, so call it from a Web Worker.
// Build pkg/ first with build.sh.
import init, { Engine, ModelBuffer } from "./pkg/scorert.js";

/**
 * Loads a model, writing it straight into wasm memory so no second copy of the file is held.
 *
 * @param {Response | Blob} source the model file: a fetch() response, or a File (OPFS, file input)
 * @param {import("./scorert.js").Options} [options]
 * @returns {Promise<import("./scorert.js").ScoreRT>}
 */
export async function load(source, options = {}) {
  const wasm = await init();
  const isBlob = source instanceof Blob;
  if (!isBlob && !source.ok) throw new Error(`cannot fetch the model: HTTP ${source.status}`);
  const size = isBlob ? source.size : Number(source.headers.get("content-length"));
  // One allocation in wasm32 is below 2 GiB, and the model's is rounded up to 8 bytes.
  if (!Number.isSafeInteger(size) || size <= 0 || size > 2 ** 31 - 8) {
    throw new Error("the model's size is unknown or too large");
  }
  const model = new ModelBuffer(size);
  try {
    const reader = (isBlob ? source.stream() : source.body).getReader();
    let offset = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > size) throw new Error("the model is larger than announced");
      // The buffer is re-read each time in case memory grew.
      new Uint8Array(wasm.memory.buffer, (model.ptr() >>> 0) + offset, value.length).set(value);
      offset += value.length;
    }
    if (offset !== size) throw new Error("the model is shorter than announced");
  } catch (error) {
    model.free();
    throw error;
  }
  const engine = new Engine(model, JSON.stringify(options)); // takes the buffer, even when it throws
  return {
    run: (request) => JSON.parse(engine.run(JSON.stringify(request))),
    memoryBytes: () => wasm.memory.buffer.byteLength,
    free: () => engine.free(),
  };
}
