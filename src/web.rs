//! JavaScript bindings (bindings/web). Build with `wasm-pack build --target web`.

use wasm_bindgen::prelude::*;

use crate::{Backing, Engine, Options};

/// Wasm memory for a model file: JavaScript writes the file into it, then makes an [`WebEngine`] of it.
#[wasm_bindgen]
pub struct ModelBuffer(Backing);

#[wasm_bindgen]
impl ModelBuffer {
    #[wasm_bindgen(constructor)]
    pub fn new(len: usize) -> ModelBuffer {
        ModelBuffer(Backing::owned(len))
    }

    /// Where the buffer starts. A view `new Uint8Array(memory.buffer, ptr, len)` stays valid until
    /// wasm memory next grows.
    pub fn ptr(&mut self) -> *mut u8 {
        self.0.bytes_mut().map_or(std::ptr::null_mut(), |bytes| bytes.as_mut_ptr())
    }
}

#[wasm_bindgen(js_name = Engine)]
pub struct WebEngine(Engine);

#[wasm_bindgen(js_class = Engine)]
impl WebEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(model: ModelBuffer, options_json: &str) -> Result<WebEngine, JsError> {
        Options::from_json(options_json)
            .and_then(|options| Engine::from_backing(model.0, options))
            .map(WebEngine)
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// One JSON request, one JSON response. Blocks, so call it from a worker. A panic aborts the module
    /// here (there is no unwinding on wasm), so the model has to be loaded again after one.
    pub fn run(&mut self, request: &str) -> String {
        self.0.run(request)
    }
}
