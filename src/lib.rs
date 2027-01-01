//! ScoreRT: SafeCircle's on-device runtime for the Horizon Mobile (Gemma 3) and Vigil (ModernBERT) models.
//!
//! One [`Engine`] loads one `.scorert` model file and answers JSON requests with [`Engine::run`].
//! Nothing here opens a network connection, writes a file or logs text.

mod api;
mod choose;
mod container;
mod gemma;
#[cfg(all(feature = "gpu", target_arch = "wasm32"))]
compile_error!("the gpu feature does not support the browser yet");
#[cfg(feature = "gpu")]
mod gpu;
mod kernels;
mod math;
mod pool;
mod tensor;
mod tokenizer;
mod vigil;

#[cfg(target_os = "android")]
mod android;
pub mod ffi;
#[cfg(test)]
mod parity;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod web;

pub use api::{Engine, Options};
pub use container::Backing;

/// A message safe to show to the caller; it never contains request text.
#[derive(Debug)]
pub struct Error(pub(crate) String);

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Error(message.into())
    }

    /// For a NaN or infinity in the model's output, which would otherwise turn into an answer.
    pub(crate) fn not_a_number() -> Self {
        Error::new("the model produced a value that is not a number")
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
