//! JNI functions for `com.safecircle.scorert.ScoreRT` (bindings/android). Errors and panics become a
//! `RuntimeException`.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use jni::errors::ThrowRuntimeExAndDefault;
use jni::objects::{JClass, JObject, JString};
use jni::sys::jlong;
use jni::{EnvUnowned, jni_mangle};

use crate::{Engine, Error, Options, Result};

impl From<jni::errors::Error> for Error {
    fn from(e: jni::errors::Error) -> Self {
        Error::new(e.to_string())
    }
}

#[jni_mangle("com.safecircle.scorert.ScoreRT")]
pub fn native_open<'local>(
    mut env: EnvUnowned<'local>,
    _class: JClass<'local>,
    path: JString<'local>,
    options: JString<'local>,
) -> jlong {
    env.with_env(|env| -> Result<jlong> {
        let path = path.try_to_string(env)?;
        let options = Options::from_json(&options.try_to_string(env)?)?;
        let engine = Engine::open(Path::new(&path), options)?;
        Ok(Box::into_raw(Box::new(Mutex::new(engine))) as jlong)
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

#[jni_mangle("com.safecircle.scorert.ScoreRT")]
pub fn native_run<'local>(
    mut env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
    request: JString<'local>,
) -> JString<'local> {
    env.with_env(|env| -> Result<_> {
        let request = request.try_to_string(env)?;
        // SAFETY: a non-zero handle comes from `nativeOpen`, and the Kotlin class never passes one it
        // has closed.
        let engine = unsafe { (handle as *const Mutex<Engine>).as_ref() }.ok_or_else(|| Error::new("closed"))?;
        // `run` catches panics itself and clears its cache, so a poisoned lock is still usable.
        let response = engine.lock().unwrap_or_else(PoisonError::into_inner).run(&request);
        Ok(env.new_string(response)?)
    })
    .resolve::<ThrowRuntimeExAndDefault>()
}

#[jni_mangle("com.safecircle.scorert.ScoreRT")]
pub fn native_close<'local>(_env: EnvUnowned<'local>, _this: JObject<'local>, handle: jlong) {
    if handle != 0 {
        // SAFETY: created by `nativeOpen` and closed once (the Kotlin class zeroes its handle).
        drop(unsafe { Box::from_raw(handle as *mut Mutex<Engine>) });
    }
}
