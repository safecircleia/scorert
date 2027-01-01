//! The `.scorert` container: a safetensors file, memory-mapped and read in place.

use std::collections::HashMap;
use std::ops::Deref;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;

use crate::{Error, Result, math::f16_to_f32};

const MAX_HEADER: u64 = 64 << 20;

/// The bytes a model is read from. Views keep them alive, so they are never moved or changed.
pub enum Backing {
    #[cfg(not(target_arch = "wasm32"))]
    Mapped(memmap2::Mmap),
    /// An 8-byte aligned buffer, for callers that cannot map files (the web build).
    Owned { words: Vec<u64>, len: usize },
}

impl Backing {
    /// A zeroed buffer of `len` bytes to be filled through [`Backing::bytes_mut`].
    pub fn owned(len: usize) -> Self {
        Backing::Owned { words: vec![0; len.div_ceil(8)], len }
    }

    pub fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Backing::Mapped(_) => None,
            // SAFETY: `words` holds at least `len` initialised bytes.
            Backing::Owned { words, len } => {
                Some(unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), *len) })
            }
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Backing::Mapped(map) => map,
            // SAFETY: as above.
            Backing::Owned { words, len } => unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), *len) },
        }
    }
}

/// Types a tensor can be read as. Every bit pattern is a valid value.
pub trait Element: Copy + Send + Sync + 'static {
    const DTYPE: &'static str;
}
impl Element for f32 {
    const DTYPE: &'static str = "F32";
}
impl Element for u32 {
    const DTYPE: &'static str = "U32";
}
impl Element for u16 {
    const DTYPE: &'static str = "F16";
}
impl Element for i8 {
    const DTYPE: &'static str = "I8";
}
impl Element for u8 {
    const DTYPE: &'static str = "U8";
}

/// A typed slice of the model file.
pub struct View<T: Element> {
    ptr: *const T,
    len: usize,
    _backing: Arc<Backing>,
}

#[cfg(feature = "gpu")]
impl<T: Element> View<T> {
    /// Drops the view's pages from this process; reading them again maps them back from the file.
    pub fn release(&self) {
        #[cfg(unix)]
        if let Backing::Mapped(map) = &*self._backing {
            let offset = self.ptr as usize - map.as_ptr() as usize;
            let len = self.len * size_of::<T>();
            // SAFETY: a read-only mapping of a file the caller does not change, so dropped pages come back as
            // they were. Only memory use depends on the advice being taken.
            let _ = unsafe { map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len) };
        }
    }
}

// SAFETY: a view only ever reads the backing bytes, which are immutable while any view exists.
unsafe impl<T: Element> Send for View<T> {}
// SAFETY: as above.
unsafe impl<T: Element> Sync for View<T> {}

impl<T: Element> Deref for View<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: bounds and alignment were checked in `Container::view`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

pub struct Container {
    backing: Arc<Backing>,
    tensors: HashMap<String, Entry>,
    data_start: usize,
    /// The `scorert` metadata object.
    pub meta: Value,
}

fn item_size(dtype: &str) -> Option<u64> {
    match dtype {
        "F32" | "U32" => Some(4),
        "F16" => Some(2),
        "I8" | "U8" => Some(1),
        _ => None,
    }
}

fn corrupt(what: &str) -> Error {
    Error::new(format!("not a valid scorert model: {what}"))
}

impl Container {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|e| Error::new(format!("cannot open the model: {e}")))?;
        // SAFETY: the caller must not modify or truncate the file while it is mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Error::new(format!("cannot map the model: {e}")))?;
        Self::new(Backing::Mapped(map))
    }

    pub fn new(backing: Backing) -> Result<Self> {
        let bytes = backing.bytes();
        let prefix: [u8; 8] = bytes.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| corrupt("too short"))?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len > MAX_HEADER || header_len > bytes.len() as u64 - 8 {
            return Err(corrupt("bad header length"));
        }
        let data_start = 8 + header_len as usize;
        let mut header: HashMap<String, Value> =
            serde_json::from_slice(&bytes[8..data_start]).map_err(|_| corrupt("header is not JSON"))?;
        let meta = header
            .remove("__metadata__")
            .and_then(|m| m.get("scorert").and_then(Value::as_str).map(str::to_owned))
            .and_then(|s| serde_json::from_str(&s).ok())
            .ok_or_else(|| corrupt("no scorert metadata"))?;
        let data_len = (bytes.len() - data_start) as u64;
        let mut tensors = HashMap::with_capacity(header.len());
        for (name, value) in header {
            let entry: Entry = serde_json::from_value(value).map_err(|_| corrupt("bad tensor entry"))?;
            let item = item_size(&entry.dtype).ok_or_else(|| corrupt("unsupported dtype"))?;
            let size = entry
                .shape
                .iter()
                .try_fold(item, |total, &d| total.checked_mul(d))
                .ok_or_else(|| corrupt("tensor size overflows"))?;
            let [begin, end] = entry.data_offsets;
            if end > data_len || end.checked_sub(begin) != Some(size) {
                return Err(corrupt("tensor data out of range"));
            }
            tensors.insert(name, entry);
        }
        Ok(Container { backing: Arc::new(backing), tensors, data_start, meta })
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.tensors.get(name).ok_or_else(|| corrupt(&format!("missing tensor {name}")))
    }

    pub fn dtype(&self, name: &str) -> Result<&str> {
        Ok(&self.entry(name)?.dtype)
    }

    /// Number of elements along the first dimension of `name`.
    pub fn rows(&self, name: &str) -> Result<usize> {
        let first = self.entry(name)?.shape.first().copied().ok_or_else(|| corrupt("scalar tensor"))?;
        usize::try_from(first).map_err(|_| corrupt("tensor too large"))
    }

    /// A tensor of exactly this dtype and shape.
    pub fn view<T: Element>(&self, name: &str, shape: &[usize]) -> Result<View<T>> {
        let entry = self.entry(name)?;
        if entry.dtype != T::DTYPE {
            return Err(corrupt(&format!("{name} is {}, expected {}", entry.dtype, T::DTYPE)));
        }
        if entry.shape.len() != shape.len() || entry.shape.iter().zip(shape).any(|(&a, &b)| a != b as u64) {
            return Err(corrupt(&format!("{name} has shape {:?}, expected {shape:?}", entry.shape)));
        }
        let [begin, end] = entry.data_offsets;
        // In range: checked against the file length in `new`.
        let bytes = &self.backing.bytes()[self.data_start + begin as usize..self.data_start + end as usize];
        if bytes.as_ptr().align_offset(align_of::<T>()) != 0 {
            return Err(corrupt(&format!("{name} is not aligned")));
        }
        Ok(View { ptr: bytes.as_ptr().cast(), len: bytes.len() / size_of::<T>(), _backing: self.backing.clone() })
    }

    /// A small F32 or F16 tensor copied out as f32 (norm weights, biases, head parameters).
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        match self.dtype(name)? {
            "F16" => Ok(self.view::<u16>(name, shape)?.iter().map(|&h| f16_to_f32(h)).collect()),
            _ => Ok(self.view::<f32>(name, shape)?.to_vec()),
        }
    }
}
