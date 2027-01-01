//! C ABI (see include/scorert.h). Strings are NUL-terminated UTF-8.

#![cfg(not(target_arch = "wasm32"))]

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::Mutex;

use serde_json::json;

use crate::{Engine, Options};

pub struct ScoreRTEngine(Mutex<Engine>);

fn error_json(message: &str) -> String {
    json!({"ok": false, "error": message}).to_string()
}

fn to_c(text: String) -> *mut c_char {
    // JSON output never contains a raw NUL.
    CString::new(text).unwrap_or_default().into_raw()
}

/// `Ok(None)` for null.
///
/// # Safety
/// `text` is null or a valid NUL-terminated string.
unsafe fn from_c<'a>(text: *const c_char) -> Result<Option<&'a str>, &'static str> {
    if text.is_null() {
        return Ok(None);
    }
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(text) }.to_str().map(Some).map_err(|_| "a string is not UTF-8")
}

/// Opens a model. `options_json` may be null. On failure returns null and, if `error_out` is not null,
/// stores a JSON error there (free it with `scorert_string_free`).
///
/// # Safety
/// `path` and `options_json` are null or valid strings; `error_out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn scorert_open(
    path: *const c_char,
    options_json: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut ScoreRTEngine {
    // SAFETY: guaranteed by the caller.
    let (path, options) = unsafe { (from_c(path), from_c(options_json)) };
    let opened = std::panic::catch_unwind(|| -> Result<Engine, String> {
        let path = path?.ok_or("missing model path")?;
        let options = match options? {
            Some(text) => Options::from_json(text).map_err(|e| e.to_string())?,
            None => Options::default(),
        };
        Engine::open(Path::new(path), options).map_err(|e| e.to_string())
    });
    let error = match opened {
        Ok(Ok(engine)) => return Box::into_raw(Box::new(ScoreRTEngine(Mutex::new(engine)))),
        Ok(Err(e)) => e,
        Err(_) => "internal error".to_owned(),
    };
    if !error_out.is_null() {
        // SAFETY: writable per the contract.
        unsafe { *error_out = to_c(error_json(&error)) };
    }
    std::ptr::null_mut()
}

/// Runs one JSON request and returns the JSON response (free it with `scorert_string_free`).
/// Calls on the same engine are serialised.
///
/// # Safety
/// `engine` came from `scorert_open` and has not been closed; `request_json` is null or a valid string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn scorert_run(engine: *mut ScoreRTEngine, request_json: *const c_char) -> *mut c_char {
    // SAFETY: guaranteed by the caller.
    let (Some(engine), Ok(Some(request))) = (unsafe { engine.as_ref() }, unsafe { from_c(request_json) }) else {
        return to_c(error_json("missing engine or request, or the request is not UTF-8"));
    };
    // `run` catches panics itself and clears its cache, so a poisoned lock is still usable.
    let mut engine = engine.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    to_c(engine.run(request))
}

/// # Safety
/// `text` is null or a string returned by this library, freed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn scorert_string_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: created by `CString::into_raw`.
        drop(unsafe { CString::from_raw(text) });
    }
}

/// # Safety
/// `engine` is null or came from `scorert_open`, is not in use, and is closed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn scorert_close(engine: *mut ScoreRTEngine) {
    if !engine.is_null() {
        // SAFETY: created by `Box::into_raw`.
        drop(unsafe { Box::from_raw(engine) });
    }
}
