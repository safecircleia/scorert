//! Gemma's transformer layers on the GPU. The CPU's cache stays the record of keys and values: the GPU holds a copy
//! for the length of one request (`Session`), uploading the rows the CPU added and reading back the ones it computed.

use std::sync::Arc;

use super::{BATCH, Cache, Gemma};
use crate::gpu::{Gpu, Part, Product, SCRATCH, score_groups};
use crate::math::rms_norm;
use crate::pool::Pool;
use crate::tensor::Matrix;

/// The layers' weights in GPU memory.
pub struct Net {
    pub gpu: Arc<Gpu>,
    layers: Vec<Layer>,
}

struct Layer {
    q: Product,
    k: Product,
    v: Product,
    o: Product,
    gate: Product,
    up: Product,
    down: Product,
    /// Norm weights as 1 + w.
    norm_attn: Part,
    norm_attn_post: Part,
    norm_mlp: Part,
    norm_mlp_post: Part,
    q_norm: Part,
    k_norm: Part,
    sliding: bool,
}

/// The weight matrices of a layer, in the order they are uploaded in.
fn matrices(layer: &super::Layer) -> [&Matrix; 7] {
    [&layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up, &layer.down]
}

/// Drops a layer's weights from this process (the file keeps them).
fn release(layer: &super::Layer) {
    matrices(layer).iter().for_each(|m| m.release());
}

/// The buffers of one request, reused by each of its forwards and cleared when dropped.
pub struct Session {
    gpu: Arc<Gpu>,
    /// Tokens the keys and values have room for.
    capacity: usize,
    /// Tokens whose keys and values are in `keys` and `values`.
    synced: usize,
    keys: Vec<wgpu::Buffer>,
    values: Vec<wgpu::Buffer>,
    x: wgpu::Buffer,
    h: wgpu::Buffer,
    y: wgpu::Buffer,
    u: wgpu::Buffer,
    q: wgpu::Buffer,
    scores: wgpu::Buffer,
    attended: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    /// Partial sums of split matrix products.
    scratch: wgpu::Buffer,
    rope_full: wgpu::Buffer,
    rope_local: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl Drop for Session {
    fn drop(&mut self) {
        let activations = [
            &self.x,
            &self.h,
            &self.y,
            &self.u,
            &self.q,
            &self.scores,
            &self.attended,
            &self.gate,
            &self.up,
            &self.scratch,
            &self.staging,
        ];
        self.gpu.clear(self.keys.iter().chain(&self.values).chain(activations));
    }
}

/// The forwards of the start-up check. Between them they use every product kernel that a forward can.
pub const PROBE: [usize; 3] = [64, 9, 3];

impl Net {
    /// Uploads the layers of `model`, then checks that the GPU computes what the CPU does.
    pub fn new(gpu: Arc<Gpu>, model: &Gemma, pool: &Pool) -> Result<Self, String> {
        let cfg = &model.cfg;
        if !cfg.hidden.is_multiple_of(4) || !cfg.head_dim.is_multiple_of(8) || !cfg.intermediate.is_multiple_of(4) {
            return Err("the model's sizes do not fit the GPU kernels".to_owned());
        }
        if model.layers.iter().flat_map(matrices).any(|m| m.raw().is_none()) {
            return Err("the GPU reads only Q4 and fp16 weights".to_owned());
        }
        // A fixed prompt, whose later forwards reuse the cache.
        let total = PROBE.iter().sum::<usize>() as u32;
        let tokens: Vec<u32> = (0..total).map(|i| (i * 7 + 3) % cfg.vocab as u32).collect();
        let mut rest = &tokens[..];
        let prompt = PROBE.map(|len| {
            let (part, after) = rest.split_at(len);
            rest = after;
            part
        });
        // The CPU runs it before anything goes to the GPU: it reads every weight, and each layer's are dropped from
        // this process as they are uploaded, so that the two copies are never both in memory.
        let mut cache = model.new_cache();
        let want = prompt.map(|part| model.forward_cpu(part, &mut cache, false, true, pool));
        model.layers.iter().for_each(release);
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let norms = [
                &layer.norm_attn,
                &layer.norm_attn_post,
                &layer.norm_mlp,
                &layer.norm_mlp_post,
                &layer.q_norm,
                &layer.k_norm,
            ]
            .map(|w| w.iter().map(|w| 1.0 + w).collect::<Vec<_>>());
            let (products, vectors) = gpu.layer(&matrices(layer), &norms.each_ref().map(Vec::as_slice))?;
            release(layer);
            let (
                Ok([q, k, v, o, gate, up, down]),
                Ok([norm_attn, norm_attn_post, norm_mlp, norm_mlp_post, q_norm, k_norm]),
            ) = (<[Product; 7]>::try_from(products), <[Part; 6]>::try_from(vectors))
            else {
                return Err("a tensor is missing".to_owned());
            };
            layers.push(Layer {
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                norm_attn,
                norm_attn_post,
                norm_mlp,
                norm_mlp_post,
                q_norm,
                k_norm,
                sliding: layer.sliding,
            });
        }
        let net = Net { gpu, layers };
        let mut cache = model.new_cache();
        for (part, want) in prompt.into_iter().zip(want) {
            if !crate::gpu::agree(&want, &net.forward(model, part, &mut cache, true)?) {
                return Err("the GPU's results differ from the CPU's".to_owned());
            }
        }
        Ok(net)
    }

    /// Whether the device takes the buffers and dispatches of a cache with room for `tokens`. If not, the CPU runs the
    /// forward: nothing is wrong with the GPU.
    pub fn fits(&self, model: &Gemma, tokens: usize) -> bool {
        let (cfg, limits) = (&model.cfg, self.gpu.device.limits());
        let capacity = tokens.next_multiple_of(64);
        // The largest bindings are the keys and the scores; the longest dispatch is the scores'.
        let floats = capacity * (cfg.kv_heads * cfg.head_dim).max(BATCH * cfg.heads);
        let groups = (BATCH * cfg.heads * capacity.div_ceil(4)).div_ceil(64);
        4 * floats as u64 <= limits.max_storage_buffer_binding_size
            && groups <= limits.max_compute_workgroups_per_dimension as usize
    }

    /// As `Gemma::forward`, with the layers on the GPU. On an error the cache holds a part of `tokens`.
    pub fn forward(&self, model: &Gemma, tokens: &[u32], cache: &mut Cache, all: bool) -> Result<Vec<f32>, String> {
        let needed = cache.len() + tokens.len();
        // Taken out of the cache, so that an error drops it.
        let mut session = match cache.gpu.take() {
            Some(session) if session.capacity >= needed => session,
            _ => Box::new(self.session(model, needed.max(cache.room).next_multiple_of(64))),
        };
        let width = cache.width;
        for (l, (keys, values)) in session.keys.iter().zip(&session.values).enumerate() {
            self.gpu.write(keys, session.synced * width, &cache.k[l][session.synced * width..]);
            self.gpu.write(values, session.synced * width, &cache.v[l][session.synced * width..]);
        }
        let d = model.cfg.hidden;
        let mut out = Vec::new();
        for chunk in tokens.chunks(BATCH) {
            let (mut hidden, keys, values) = self.step(model, &mut session, cache.len(), &model.embed(chunk))?;
            if hidden.iter().any(|v| !v.is_finite()) || hidden.iter().all(|&v| v == 0.0) {
                return Err("the GPU's output is not a number or empty".to_owned());
            }
            let new = chunk.len() * width;
            for (l, (k, v)) in cache.k.iter_mut().zip(&mut cache.v).enumerate() {
                k.extend_from_slice(&keys[l * new..][..new]);
                v.extend_from_slice(&values[l * new..][..new]);
            }
            cache.tokens.extend_from_slice(chunk);
            session.synced = cache.len();
            rms_norm(&mut hidden, &model.norm, model.cfg.rms_eps);
            if all {
                out.extend(hidden);
            } else {
                out = hidden[hidden.len() - d..].to_vec();
            }
        }
        cache.gpu = Some(session);
        Ok(out)
    }

    fn session(&self, model: &Gemma, capacity: usize) -> Session {
        let cfg = &model.cfg;
        let (gpu, d, hd) = (&self.gpu, cfg.hidden, cfg.head_dim);
        let (width, kv_width) = (cfg.heads * hd, cfg.kv_heads * hd);
        let per_layer = |size| (0..self.layers.len()).map(|_| gpu.storage(size)).collect();
        let batch = |size| gpu.storage(BATCH * size);
        Session {
            gpu: gpu.clone(),
            capacity,
            synced: 0,
            keys: per_layer(capacity * kv_width),
            values: per_layer(capacity * kv_width),
            x: batch(d),
            h: batch(d),
            y: batch(d),
            u: batch(d),
            q: batch(width),
            scores: batch(cfg.heads * capacity),
            attended: batch(width),
            gate: batch(cfg.intermediate),
            up: batch(cfg.intermediate),
            scratch: gpu.storage(SCRATCH),
            rope_full: batch(hd),
            rope_local: batch(hd),
            staging: gpu.staging(self.layers.len() * 2 * BATCH * kv_width + BATCH * d),
        }
    }

    /// One batch of at most `BATCH` tokens after `start` cached ones: its hidden states before the final norm and its
    /// keys and values, layer by layer.
    #[allow(clippy::type_complexity)]
    fn step(
        &self,
        model: &Gemma,
        s: &mut Session,
        start: usize,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let cfg = &model.cfg;
        let (gpu, kernels) = (&*self.gpu, &self.gpu.kernels);
        let (d, hd, inter) = (cfg.hidden, cfg.head_dim, cfg.intermediate);
        let (width, kv_width) = (cfg.heads * hd, cfg.kv_heads * hd);
        let n = x.len() / d;
        let end = start + n;
        gpu.write(&s.x, 0, x);
        gpu.write(&s.rope_full, 0, &model.full.table(start, n));
        gpu.write(&s.rope_local, 0, &model.local.table(start, n));

        let word = |v: usize| v as u32;
        let eps = cfg.rms_eps.to_bits();
        let rows = gpu.uniform(&[word(n), word(d / 4), eps]);
        let q_heads = gpu.uniform(&[word(n), word(cfg.heads), word(hd / 4), word(width / 4), 0, eps]);
        let new_keys = word(start * kv_width / 4);
        let k_heads = gpu.uniform(&[word(n), word(cfg.kv_heads), word(hd / 4), word(kv_width / 4), new_keys, eps]);
        let attention = |window: usize| {
            let params = [n, cfg.heads, cfg.kv_heads, hd / 4, 0, width / 4, 0, kv_width / 4, 0, kv_width / 4];
            let mut words: Vec<u32> = params.into_iter().map(word).collect();
            words.extend([word(start), word(end), word(window), 1, word(s.capacity), cfg.attn_scale.to_bits()]);
            (gpu.uniform(&words), score_groups(end, window, true))
        };
        let (sliding, full) = (attention(cfg.window), attention(0));
        let items = gpu.uniform(&[word(n * d / 4)]);
        let gates = gpu.uniform(&[word(n * inter / 4)]);
        let groups = |invocations: usize| [invocations.div_ceil(64), 1];

        let kv_bytes = (n * kv_width * 4) as u64;
        let mut previous = None;
        for (l, layer) in self.layers.iter().enumerate() {
            let rope = if layer.sliding { &s.rope_local } else { &s.rope_full };
            let (at, score_groups) = if layer.sliding { &sliding } else { &full };
            let (keys, values) = (&s.keys[l], &s.values[l]);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let pass = &mut encoder.begin_compute_pass(&Default::default());
                let norm = |pass: &mut wgpu::ComputePass, from, to, weights| {
                    gpu.dispatch(pass, &kernels.rms_norm, &[from, to, weights, &rows], [n, 1]);
                };
                norm(pass, &s.x, &s.h, &layer.norm_attn);
                gpu.multiply(pass, &layer.q, &s.h, &s.q, n, 0, &s.scratch);
                gpu.multiply(pass, &layer.k, &s.h, keys, n, start, &s.scratch);
                gpu.multiply(pass, &layer.v, &s.h, values, n, start, &s.scratch);
                gpu.dispatch(pass, &kernels.rope_norm, &[&s.q, rope, &q_heads, &layer.q_norm], groups(n * cfg.heads));
                gpu.dispatch(
                    pass,
                    &kernels.rope_norm,
                    &[keys, rope, &k_heads, &layer.k_norm],
                    groups(n * cfg.kv_heads),
                );
                gpu.dispatch(pass, &kernels.scores, &[at, &s.q, keys, &s.scores], groups(n * cfg.heads * score_groups));
                gpu.dispatch(pass, &kernels.softmax, &[at, &s.scores], [n * cfg.heads, 1]);
                gpu.dispatch(pass, &kernels.mix_values, &[at, &s.scores, values, &s.attended], groups(n * width / 4));
                gpu.multiply(pass, &layer.o, &s.attended, &s.y, n, 0, &s.scratch);
                norm(pass, &s.y, &s.u, &layer.norm_attn_post);
                gpu.dispatch(pass, &kernels.add, &[&s.x, &s.u, &items], groups(n * d / 4));
                norm(pass, &s.x, &s.h, &layer.norm_mlp);
                gpu.multiply(pass, &layer.gate, &s.h, &s.gate, n, 0, &s.scratch);
                gpu.multiply(pass, &layer.up, &s.h, &s.up, n, 0, &s.scratch);
                gpu.dispatch(pass, &kernels.gate_tanh, &[&s.gate, &s.up, &gates], groups(n * inter / 4));
                gpu.multiply(pass, &layer.down, &s.gate, &s.y, n, 0, &s.scratch);
                norm(pass, &s.y, &s.u, &layer.norm_mlp_post);
                gpu.dispatch(pass, &kernels.add, &[&s.x, &s.u, &items], groups(n * d / 4));
            }
            let from = (start * kv_width * 4) as u64;
            encoder.copy_buffer_to_buffer(keys, from, &s.staging, 2 * l as u64 * kv_bytes, kv_bytes);
            encoder.copy_buffer_to_buffer(values, from, &s.staging, (2 * l as u64 + 1) * kv_bytes, kv_bytes);
            // Submitted layer by layer: a GPU can stop work that runs too long.
            gpu.submit_layer(&mut previous, encoder)?;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let kv_end = 2 * self.layers.len() as u64 * kv_bytes;
        encoder.copy_buffer_to_buffer(&s.x, 0, &s.staging, kv_end, (n * d * 4) as u64);
        gpu.queue.submit([encoder.finish()]);

        let mut back = gpu.read(&s.staging, self.layers.len() * 2 * n * kv_width + n * d)?;
        let hidden = back.split_off(self.layers.len() * 2 * n * kv_width);
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for pair in back.chunks_exact(2 * n * kv_width) {
            keys.extend_from_slice(&pair[..n * kv_width]);
            values.extend_from_slice(&pair[n * kv_width..]);
        }
        Ok((hidden, keys, values))
    }
}
