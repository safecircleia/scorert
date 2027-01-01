//! The GPU backend: the device, the compute kernels and the plumbing the two models share (see docs/design.md).
//! The models' layers are in gemma/gpu.rs and vigil/gpu.rs.

mod matmul;

use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use wgpu::util::DeviceExt;

use crate::tensor::Matrix;
pub use matmul::Format;

/// Longest wait for submitted work: a hung GPU must not hang the caller with it.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Workgroups a matrix product tries to have: a GPU with few of them sits mostly idle. With fewer, a product splits
/// its blocks.
const BUSY: usize = 64;
/// From this many bytes of weights a product waits on memory, and takes more inputs per invocation so that the
/// weights are read fewer times, as long as it keeps `BUSY` workgroups. Measured on an integrated GPU.
const LARGE: usize = 1 << 20;
/// The most ways a product splits its blocks.
const MAX_PARTS: usize = 8;
/// Floats a scratch buffer needs for the partial sums of any split product (see `multiply`).
pub const SCRATCH: usize = 64 * 1024;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Name and driver API of the adapter.
    pub adapter: String,
    pub kernels: Kernels,
    /// The first error of the device. The GPU is not used again after one.
    failure: Arc<OnceLock<String>>,
    /// Tests make the read after this many fail.
    #[cfg(test)]
    pub reads_left: std::sync::atomic::AtomicUsize,
}

pub struct Kernels {
    /// By format, then 8, 16 or 32 inputs per invocation.
    product: [[wgpu::ComputePipeline; 3]; 2],
    pub rms_norm: wgpu::ComputePipeline,
    pub layer_norm: wgpu::ComputePipeline,
    pub rope_norm: wgpu::ComputePipeline,
    pub rope: wgpu::ComputePipeline,
    pub scores: wgpu::ComputePipeline,
    pub softmax: wgpu::ComputePipeline,
    pub mix_values: wgpu::ComputePipeline,
    pub add: wgpu::ComputePipeline,
    add_partials: wgpu::ComputePipeline,
    pub gate_tanh: wgpu::ComputePipeline,
    pub gate_erf: wgpu::ComputePipeline,
}

/// A slice of a GPU buffer that holds several tensors.
#[derive(Clone)]
pub struct Part {
    buffer: wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl Part {
    /// Floats `from..from + len` of a storage buffer.
    pub fn of(buffer: &wgpu::Buffer, from: usize, len: usize) -> Part {
        Part { buffer: buffer.clone(), offset: (from * 4) as u64, size: (len * 4) as u64 }
    }
}

/// What a kernel binds: a whole buffer or a part of one.
pub trait Bind {
    fn resource(&self) -> wgpu::BindingResource<'_>;
}

impl Bind for wgpu::Buffer {
    fn resource(&self) -> wgpu::BindingResource<'_> {
        self.as_entire_binding()
    }
}

impl Bind for Part {
    fn resource(&self) -> wgpu::BindingResource<'_> {
        let size = NonZeroU64::new(self.size);
        wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.buffer, offset: self.offset, size })
    }
}

/// A weight matrix in GPU memory.
pub struct Product {
    format: Format,
    pub rows: usize,
    blocks: usize,
    weights: Part,
    scales: Option<Part>,
}

/// How a product of a `rows` by `32 * blocks` matrix with `n` inputs is divided: the inputs each invocation takes
/// (8, 16 or 32) and the ways its blocks are split.
fn plan(format: Format, rows: usize, blocks: usize, n: usize) -> (usize, usize) {
    let groups = rows.div_ceil(64);
    let bytes = rows * blocks * if format == Format::Q4 { 16 } else { 64 };
    let wide = |tile: usize| groups * n.div_ceil(tile) >= BUSY;
    let tile = match n {
        64.. if bytes >= 2 * LARGE && wide(32) => 32,
        9.. if bytes >= LARGE && wide(16) => 16,
        _ => 8,
    };
    (tile, BUSY.div_ceil(groups * n.div_ceil(tile)).min(MAX_PARTS).min(blocks))
}

/// Groups of four keys the scores kernel computes for each row: enough for any token's window, as
/// `groups_per_row` in kernels.wgsl computes it.
pub fn score_groups(keys: usize, window: usize, causal: bool) -> usize {
    let all = keys.div_ceil(4);
    match window {
        0 => all,
        _ => all.min((if causal { window } else { 2 * window + 1 } + 6) / 4),
    }
}

/// Whether the GPU's hidden states match the CPU's closely enough to trust it with a verdict.
pub fn agree(want: &[f32], got: &[f32]) -> bool {
    let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    largest > 0.0
        && want.len() == got.len()
        && want.iter().zip(got).all(|(a, b)| b.is_finite() && (a - b).abs() <= 1e-3 * largest)
}

/// The bytes of f32 values, for uploading.
fn bytes(values: &[f32]) -> &[u8] {
    // SAFETY: every byte of an f32 is initialised, and u8 has no alignment.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl Gpu {
    pub fn open() -> Result<Arc<Gpu>, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU: {e}"))?;
        let info = adapter.get_info();
        // A software renderer is slower than the CPU path. The tests use one to run the shaders without a GPU.
        if info.device_type == wgpu::DeviceType::Cpu && !cfg!(test) {
            return Err(format!("only a software GPU ({})", info.name));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            // Small memory blocks: with the large default ones, the weights leave about 70 MB unused.
            memory_hints: wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: (4 << 20)..(16 << 20) },
            ..Default::default()
        }))
        .map_err(|e| format!("cannot use the GPU: {e}"))?;

        let failure = Arc::new(OnceLock::new());
        let first = failure.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let _ = first.set(format!("GPU error: {e}")); // later errors follow from the first
        }));
        let first = failure.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = first.set(format!("GPU lost ({reason:?}): {message}"));
        });

        let kernels = Kernels::new(&device);
        let gpu = Gpu {
            adapter: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
            kernels,
            failure,
            #[cfg(test)]
            reads_left: usize::MAX.into(),
        };
        gpu.wait()?;
        Ok(Arc::new(gpu))
    }

    pub fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    /// Stops the GPU being used, keeping the first reason.
    pub fn fail(&self, reason: impl Into<String>) {
        let _ = self.failure.set(reason.into());
    }

    fn check(&self) -> Result<(), String> {
        self.failure().map_or(Ok(()), |reason| Err(reason.to_owned()))
    }

    /// Waits for everything submitted, then reports any error.
    pub fn wait(&self) -> Result<(), String> {
        self.wait_for(None)
    }

    fn wait_for(&self, index: Option<wgpu::SubmissionIndex>) -> Result<(), String> {
        if let Err(e) = self.device.poll(wgpu::PollType::Wait { submission_index: index, timeout: Some(TIMEOUT) }) {
            self.fail(format!("the GPU did not finish: {e}"));
        }
        self.check()
    }

    /// Submits one layer's work once no layer but the `previous` one is still running. Work waiting to run holds
    /// memory (about 60 MB for a whole model queued at once, measured), and waiting this way keeps the GPU busy.
    pub fn submit_layer(
        &self,
        previous: &mut Option<wgpu::SubmissionIndex>,
        encoder: wgpu::CommandEncoder,
    ) -> Result<(), String> {
        let submitted = self.queue.submit([encoder.finish()]);
        match std::mem::replace(previous, submitted) {
            Some(index) => self.wait_for(Some(index)),
            None => Ok(()),
        }
    }

    fn buffer(&self, floats: usize, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (floats.max(4) * 4) as u64,
            usage,
            mapped_at_creation: false,
        })
    }

    /// A buffer of `floats` f32 that kernels read and write.
    pub fn storage(&self, floats: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.buffer(floats, U::STORAGE | U::COPY_SRC | U::COPY_DST)
    }

    /// A buffer to read results back through.
    pub fn staging(&self, floats: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.buffer(floats, U::MAP_READ | U::COPY_DST)
    }

    /// One buffer holding all of `tensors`, each at an offset a binding can start at. Many small buffers waste
    /// memory on some drivers.
    pub fn pack(&self, tensors: &[&[u8]]) -> Result<Vec<Part>, String> {
        let limits = self.device.limits();
        let align = u64::from(limits.min_storage_buffer_offset_alignment);
        let mut total = 0;
        let offsets: Vec<u64> = tensors
            .iter()
            .map(|t| {
                let offset = total;
                total = (offset + t.len() as u64).next_multiple_of(align);
                offset
            })
            .collect();
        if total > limits.max_buffer_size
            || tensors.iter().any(|t| t.len() as u64 > limits.max_storage_buffer_binding_size)
        {
            return Err("the model's weights are over the GPU's buffer limits".to_owned());
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: total.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut parts = Vec::with_capacity(tensors.len());
        for (&data, offset) in tensors.iter().zip(offsets) {
            let (whole, rest) = data.split_at(data.len() - data.len() % 4);
            self.queue.write_buffer(&buffer, offset, whole);
            if !rest.is_empty() {
                let mut last = [0; 4];
                last[..rest.len()].copy_from_slice(rest);
                self.queue.write_buffer(&buffer, offset + whole.len() as u64, &last);
            }
            parts.push(Part { buffer: buffer.clone(), offset, size: data.len().next_multiple_of(4) as u64 });
        }
        Ok(parts)
    }

    /// Writes `data` into `buffer` from float `at`.
    pub fn write(&self, buffer: &wgpu::Buffer, at: usize, data: &[f32]) {
        self.queue.write_buffer(buffer, (at * 4) as u64, bytes(data));
    }

    /// The parameters of one or more dispatches.
    pub fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        let mut padded = [0u8; 64];
        for (bytes, word) in padded.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *bytes = word.to_le_bytes();
        }
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &padded,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// The first `floats` values of a staging buffer, after the work that fills it.
    pub fn read(&self, staging: &wgpu::Buffer, floats: usize) -> Result<Vec<f32>, String> {
        let slice = staging.slice(..(floats * 4) as u64);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result); // the receiver waits below
        });
        let values = self.wait().and_then(|()| {
            #[cfg(test)]
            if self.reads_left.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                return Err("injected failure".to_owned());
            }
            receive
                .try_recv()
                .map_err(|_| "the GPU buffer was not mapped".to_owned())?
                .map_err(|e| format!("cannot read from the GPU: {e}"))?;
            let range = slice.get_mapped_range().map_err(|e| format!("cannot read from the GPU: {e}"))?;
            Ok(range.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
        });
        // Unmapped whether or not the read worked: a buffer left mapped, or waiting to be, would fail its next use.
        staging.unmap();
        values
    }

    /// Zeroes buffers that held activations, keys or values, before their memory is reused.
    pub fn clear<'a>(&self, buffers: impl IntoIterator<Item = &'a wgpu::Buffer>) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for buffer in buffers {
            encoder.clear_buffer(buffer, 0, None);
        }
        self.queue.submit([encoder.finish()]);
        // A GPU that has failed may be hung, so it is not waited for again.
        if self.failure().is_none()
            && let Err(e) = self.wait()
        {
            self.fail(e);
        }
    }

    /// Binds `buffers` in order and runs `kernel` on `x * y` workgroups.
    pub fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass,
        kernel: &wgpu::ComputePipeline,
        buffers: &[&dyn Bind],
        [x, y]: [usize; 2],
    ) {
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry { binding, resource: buffer.resource() })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    }

    /// Copies one layer's weight matrices and norm weights to the GPU in one buffer, the matrices in the file's
    /// layouts, and waits for the copy, so that the data on its way does not pile up.
    pub fn layer(&self, matrices: &[&Matrix], vectors: &[&[f32]]) -> Result<(Vec<Product>, Vec<Part>), String> {
        let mut tensors = Vec::new();
        let mut shapes = Vec::new();
        for matrix in matrices {
            let (format, weights, scales) = matrix.raw().ok_or("the GPU reads only Q4 and fp16 weights")?;
            if !matrix.cols.is_multiple_of(32) {
                return Err("a weight matrix is not a multiple of 32 wide".to_owned());
            }
            tensors.push(weights);
            tensors.extend(scales);
            shapes.push((format, matrix.rows, matrix.cols / 32, scales.is_some()));
        }
        tensors.extend(vectors.iter().map(|v| bytes(v)));
        let mut parts = self.pack(&tensors)?.into_iter();
        let mut next = || parts.next().ok_or_else(|| "a tensor is missing".to_owned());
        let mut products = Vec::with_capacity(shapes.len());
        for (format, rows, blocks, scaled) in shapes {
            let weights = next()?;
            let scales = if scaled { Some(next()?) } else { None };
            products.push(Product { format, rows, blocks, weights, scales });
        }
        let vectors = parts.collect();
        self.queue.submit([]);
        self.wait()?;
        Ok((products, vectors))
    }

    /// `y[base + t] = W x[t]` for the first `n` rows of `x`. `scratch` holds `SCRATCH` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn multiply(
        &self,
        pass: &mut wgpu::ComputePass,
        product: &Product,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        n: usize,
        base: usize,
        scratch: &wgpu::Buffer,
    ) {
        let (tile, parts) = plan(product.format, product.rows, product.blocks, n);
        let (out, from) = if parts > 1 { (scratch, 0) } else { (y, base) };
        let kernel = &self.kernels.product[product.format as usize][tile.trailing_zeros() as usize - 3];
        let words = [product.rows, product.blocks, n, from, parts].map(|v| v as u32);
        let params = self.uniform(&words);
        let mut buffers: Vec<&dyn Bind> = vec![&product.weights, x, out, &params];
        buffers.extend(product.scales.as_ref().map(|s| s as &dyn Bind));
        self.dispatch(pass, kernel, &buffers, [product.rows.div_ceil(64) * parts, n.div_ceil(tile)]);
        if parts > 1 {
            let count = product.rows * n;
            let params = self.uniform(&[count, parts, base * product.rows].map(|v| v as u32));
            self.dispatch(pass, &self.kernels.add_partials, &[scratch, y, &params], [count.div_ceil(64), 1]);
        }
    }
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None, // no cache written to disk
            })
        };
        let product = [Format::Q4, Format::F16]
            .map(|format| [8, 16, 32].map(|tile| pipeline(&module(matmul::shader(format, tile)), "main")));
        let shared = module(include_str!("kernels.wgsl").to_owned());
        Kernels {
            product,
            rms_norm: pipeline(&shared, "rms_norm"),
            layer_norm: pipeline(&shared, "layer_norm"),
            rope_norm: pipeline(&shared, "rope_norm"),
            rope: pipeline(&shared, "rope"),
            scores: pipeline(&shared, "scores"),
            softmax: pipeline(&shared, "softmax"),
            mix_values: pipeline(&shared, "mix_values"),
            add: pipeline(&shared, "add"),
            add_partials: pipeline(&shared, "add_partials"),
            gate_tanh: pipeline(&shared, "gate_tanh"),
            gate_erf: pipeline(&shared, "gate_erf"),
        }
    }
}

/// The GPU for a test, or None on a machine without one. CI sets SCORERT_REQUIRE_GPU, so that the GPU tests cannot
/// pass by being skipped.
#[cfg(test)]
pub fn for_test() -> Option<Arc<Gpu>> {
    match Gpu::open() {
        Ok(gpu) => Some(gpu),
        Err(reason) => {
            assert!(std::env::var_os("SCORERT_REQUIRE_GPU").is_none(), "{reason}");
            eprintln!("skipped: {reason}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::container::{Backing, Container};
    use crate::pool::Pool;
    use crate::tensor::Batch;

    /// A random matrix in the model file's layout.
    fn matrix(format: Format, rows: usize, cols: usize, random: &mut impl FnMut() -> u64) -> Matrix {
        let f16 = |random: &mut dyn FnMut() -> u64, signed: bool| {
            let sign = if signed { (random() as u16 & 1) << 15 } else { 0 };
            (sign | (0x1400 + (random() % 0x800) as u16)).to_le_bytes()
        };
        let mut data = Vec::new();
        let mut header = serde_json::json!({"__metadata__": {"scorert": "{}"}});
        let mut add = |name: &str, dtype: &str, shape: [usize; 2], bytes: Vec<u8>| {
            let offsets = [data.len(), data.len() + bytes.len()];
            header[name] = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": offsets});
            data.extend(bytes);
        };
        match format {
            Format::Q4 => {
                let weights = (0..rows * cols / 2).map(|_| random() as u8).collect();
                add("w", "U8", [rows, cols / 2], weights);
                let scales = (0..rows * cols / 32).flat_map(|_| f16(random, false)).collect();
                add("w.scale", "F16", [rows, cols / 32], scales);
            }
            Format::F16 => add("w", "F16", [rows, cols], (0..rows * cols).flat_map(|_| f16(random, true)).collect()),
        }
        let mut header = header.to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let file = [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat();
        let mut backing = Backing::owned(file.len());
        backing.bytes_mut().unwrap().copy_from_slice(&file);
        Matrix::load(&Container::new(backing).unwrap(), "w", rows, cols).unwrap()
    }

    #[test]
    fn the_start_up_checks_use_every_product_kernel_a_request_can() {
        // Rows and columns of each matrix of a layer, and the longest input the kernels see at once.
        let gemma = [(1024, 1152), (256, 1152), (1152, 1024), (6912, 1152), (1152, 6912)];
        let vigil = [(2304, 768), (768, 768), (768, 1152)];
        for (format, shapes, probe, longest) in
            [(Format::Q4, &gemma[..], &crate::gemma::PROBE[..], 64), (Format::F16, &vigil, &crate::vigil::PROBE, 8192)]
        {
            let kernels = |lengths: &mut dyn Iterator<Item = usize>| -> BTreeSet<(usize, bool)> {
                lengths
                    .flat_map(|n| {
                        shapes.iter().map(move |&(rows, cols)| {
                            let (tile, parts) = plan(format, rows, cols / 32, n);
                            (tile, parts > 1)
                        })
                    })
                    .collect()
            };
            assert_eq!(kernels(&mut probe.iter().copied()), kernels(&mut (1..=longest)), "{format:?}");
        }
    }

    #[test]
    fn products_match_the_cpus_at_every_width_and_split() {
        let Some(gpu) = for_test() else { return };
        let pool = Pool::new(0).unwrap();
        let mut seed = 1u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Format, rows, columns, inputs and the row of the output to start at, then the expected tile and parts.
        for (format, rows, cols, n, base, want) in [
            (Format::Q4, 128, 1024, 1, 3, (8, 8)),
            (Format::Q4, 128, 1024, 20, 0, (8, 8)),
            (Format::Q4, 64, 32, 3, 0, (8, 1)),
            (Format::Q4, 4096, 512, 3, 0, (8, 1)),
            (Format::Q4, 4096, 512, 12, 1, (16, 1)),
            (Format::Q4, 4096, 1024, 70, 0, (32, 1)),
            (Format::F16, 96, 64, 5, 2, (8, 2)),
            (Format::F16, 4096, 128, 9, 0, (16, 1)),
            (Format::F16, 4096, 320, 65, 0, (32, 1)),
        ] {
            let case = format!("{format:?} {rows}x{cols} n={n} base={base}");
            assert_eq!(plan(format, rows, cols / 32, n), want, "{case}");
            let weights = matrix(format, rows, cols, &mut random);
            let x: Vec<f32> = (0..n * cols).map(|_| (random() % 2001) as f32 / 1000.0 - 1.0).collect();
            let expected = weights.apply(&Batch::new(&x, cols, false), &pool);

            let (products, _) = gpu.layer(&[&weights], &[]).unwrap();
            let len = (base + n) * rows;
            let (input, output) = (gpu.storage(n * cols), gpu.storage(len));
            let (scratch, staging) = (gpu.storage(SCRATCH), gpu.staging(len));
            gpu.write(&input, 0, &x);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let pass = &mut encoder.begin_compute_pass(&Default::default());
                gpu.multiply(pass, &products[0], &input, &output, n, base, &scratch);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, (len * 4) as u64);
            gpu.queue.submit([encoder.finish()]);
            let got = gpu.read(&staging, len).unwrap();
            assert!(got[..base * rows].iter().all(|&v| v == 0.0), "{case}: wrote before the base");
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let off = got[base * rows..].iter().zip(&expected).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(off <= 1e-5 * largest, "{case}: off by {off} of {largest}");
        }
    }
}
