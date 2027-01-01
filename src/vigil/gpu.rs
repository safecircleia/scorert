//! Vigil's encoder on the GPU: one forward over the whole sequence, with nothing kept between calls. The decision
//! head is small and stays on the CPU.

use std::sync::Arc;

use super::Vigil;
use crate::gpu::{Gpu, Part, Product, SCRATCH, score_groups};
use crate::pool::Pool;
use crate::tensor::Matrix;

/// Tokens whose attention is computed at a time, so that the scores stay small.
const CHUNK: usize = 64;

/// The encoder's weights in GPU memory.
pub struct Net {
    pub gpu: Arc<Gpu>,
    layers: Vec<Layer>,
    final_norm: Part,
}

struct Layer {
    qkv: Product,
    o: Product,
    wi: Product,
    wo: Product,
    attn_norm: Option<Part>,
    mlp_norm: Part,
    sliding: bool,
}

/// The buffers of one forward, cleared when dropped.
struct Buffers {
    gpu: Arc<Gpu>,
    x: wgpu::Buffer,
    h: wgpu::Buffer,
    y: wgpu::Buffer,
    qkv: wgpu::Buffer,
    attended: wgpu::Buffer,
    gate: wgpu::Buffer,
    act: wgpu::Buffer,
    scores: wgpu::Buffer,
    scratch: wgpu::Buffer,
    rope_full: wgpu::Buffer,
    rope_local: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl Drop for Buffers {
    fn drop(&mut self) {
        self.gpu.clear([
            &self.x,
            &self.h,
            &self.y,
            &self.qkv,
            &self.attended,
            &self.gate,
            &self.act,
            &self.scores,
            &self.scratch,
            &self.staging,
        ]);
    }
}

/// The input lengths of the start-up check: one longer than a chunk of queries and than a sliding window, and a short
/// one. Between them they use every product kernel that an input can.
pub const PROBE: [usize; 2] = [CHUNK + 9, 20];

impl Net {
    /// Uploads the encoder of `model`, then checks that the GPU computes what the CPU does.
    pub fn new(gpu: Arc<Gpu>, model: &Vigil, pool: &Pool) -> Result<Self, String> {
        let cfg = &model.cfg;
        let dim = cfg.hidden / cfg.heads;
        if !cfg.hidden.is_multiple_of(4) || !dim.is_multiple_of(8) || !cfg.intermediate.is_multiple_of(4) {
            return Err("the model's sizes do not fit the GPU kernels".to_owned());
        }
        if model.layers.iter().flat_map(matrices).any(|m| m.raw().is_none()) {
            return Err("the GPU reads only Q4 and fp16 weights".to_owned());
        }
        // The largest binding and the longest dispatch, at the longest input.
        let (n, limits) = (model.spec.seq_len, gpu.device.limits());
        let floats = (n * (3 * cfg.hidden).max(2 * cfg.intermediate)).max(CHUNK * cfg.heads * n.next_multiple_of(4));
        let scores = CHUNK * cfg.heads * n.div_ceil(4);
        let groups = (n * cfg.hidden.max(cfg.intermediate) / 4).max(scores).div_ceil(64);
        if 4 * floats as u64 > limits.max_storage_buffer_binding_size
            || groups > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err("the model's longest inputs do not fit this GPU".to_owned());
        }
        // Fixed inputs. As in Gemma, the CPU runs them first and each layer's weights are dropped from this process as
        // they are uploaded.
        let inputs =
            PROBE.map(|n| model.embedded(&(0..n as u32).map(|i| (i * 7 + 3) % cfg.vocab as u32).collect::<Vec<_>>()));
        let want = inputs.each_ref().map(|x| model.encode_cpu(x.clone(), pool));
        model.layers.iter().for_each(release);
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let norms: Vec<&[f32]> =
                layer.attn_norm.iter().map(Vec::as_slice).chain([layer.mlp_norm.as_slice()]).collect();
            let (products, mut norms) = gpu.layer(&matrices(layer), &norms)?;
            release(layer);
            let (Ok([qkv, o, wi, wo]), Some(mlp_norm)) = (<[Product; 4]>::try_from(products), norms.pop()) else {
                return Err("a tensor is missing".to_owned());
            };
            layers.push(Layer { qkv, o, wi, wo, attn_norm: norms.pop(), mlp_norm, sliding: layer.sliding });
        }
        let (_, mut norms) = gpu.layer(&[], &[&model.final_norm])?;
        let final_norm = norms.pop().ok_or("a tensor is missing")?;
        let net = Net { gpu, layers, final_norm };
        for (x, want) in inputs.iter().zip(&want) {
            if !crate::gpu::agree(want, &net.encode(model, x)?) {
                return Err("the GPU's results differ from the CPU's".to_owned());
            }
        }
        Ok(net)
    }

    fn buffers(&self, model: &Vigil, n: usize) -> Buffers {
        let cfg = &model.cfg;
        let (gpu, d) = (&self.gpu, cfg.hidden);
        let per_token = |size| gpu.storage(n * size);
        Buffers {
            gpu: gpu.clone(),
            x: per_token(d),
            h: per_token(d),
            y: per_token(d),
            qkv: per_token(3 * d),
            attended: per_token(d),
            gate: per_token(2 * cfg.intermediate),
            act: per_token(cfg.intermediate),
            scores: gpu.storage(CHUNK * cfg.heads * n.next_multiple_of(4)),
            scratch: gpu.storage(SCRATCH),
            rope_full: per_token(d / cfg.heads),
            rope_local: per_token(d / cfg.heads),
            staging: gpu.staging(n * d),
        }
    }

    /// As `Vigil::encode_cpu`: the hidden state of each token after the layers and the final norm.
    pub fn encode(&self, model: &Vigil, x: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &model.cfg;
        let (gpu, kernels) = (&*self.gpu, &self.gpu.kernels);
        let (d, dim, inter) = (cfg.hidden, cfg.hidden / cfg.heads, cfg.intermediate);
        let n = x.len() / d;
        let b = self.buffers(model, n);
        gpu.write(&b.x, 0, x);
        gpu.write(&b.rope_full, 0, &model.full.table(0, n));
        gpu.write(&b.rope_local, 0, &model.local.table(0, n));

        let word = |v: usize| v as u32;
        let rows = gpu.uniform(&[word(n), word(d / 4), cfg.eps.to_bits()]);
        let stride = 3 * d / 4;
        let heads_at = |base: usize| gpu.uniform(&[word(n), word(cfg.heads), word(dim / 4), word(stride), word(base)]);
        let (q_heads, k_heads) = (heads_at(0), heads_at(d / 4));
        let cap = n.next_multiple_of(4);
        // Per chunk of queries, for the full layers and for the sliding ones: the uniform, its score groups and the
        // chunk's part of the output.
        let chunks = |window: usize| {
            (0..n)
                .step_by(CHUNK)
                .map(|start| {
                    let tokens = CHUNK.min(n - start);
                    let params = [tokens, cfg.heads, cfg.heads, dim / 4, start * stride, stride];
                    let mut words: Vec<u32> = params.into_iter().map(word).collect();
                    words.extend([d / 4, stride, d / 2, stride, start, n, window].map(word));
                    words.extend([0, word(cap), (1.0 / (dim as f32).sqrt()).to_bits()]);
                    let out = Part::of(&b.attended, start * d, tokens * d);
                    (tokens, gpu.uniform(&words), score_groups(n, window, false), out)
                })
                .collect::<Vec<_>>()
        };
        let (sliding, full) = (chunks(cfg.window), chunks(0));
        let items = gpu.uniform(&[word(n * d / 4)]);
        let gates = gpu.uniform(&[word(n * inter / 4), word(inter / 4)]);
        let groups = |invocations: usize| [invocations.div_ceil(64), 1];
        let norm = |pass: &mut wgpu::ComputePass, from, to, weights| {
            gpu.dispatch(pass, &kernels.layer_norm, &[from, to, weights, &rows], [n, 1]);
        };

        let mut previous = None;
        for layer in &self.layers {
            let rope = if layer.sliding { &b.rope_local } else { &b.rope_full };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let pass = &mut encoder.begin_compute_pass(&Default::default());
                let input = match &layer.attn_norm {
                    Some(weights) => {
                        norm(pass, &b.x, &b.h, weights);
                        &b.h
                    }
                    None => &b.x,
                };
                gpu.multiply(pass, &layer.qkv, input, &b.qkv, n, 0, &b.scratch);
                for heads in [&q_heads, &k_heads] {
                    gpu.dispatch(pass, &kernels.rope, &[&b.qkv, rope, heads], groups(n * cfg.heads));
                }
                for (tokens, at, score_groups, out) in if layer.sliding { &sliding } else { &full } {
                    let rows = tokens * cfg.heads;
                    gpu.dispatch(pass, &kernels.scores, &[at, &b.qkv, &b.qkv, &b.scores], groups(rows * score_groups));
                    gpu.dispatch(pass, &kernels.softmax, &[at, &b.scores], [rows, 1]);
                    gpu.dispatch(pass, &kernels.mix_values, &[at, &b.scores, &b.qkv, out], groups(tokens * d / 4));
                }
                gpu.multiply(pass, &layer.o, &b.attended, &b.y, n, 0, &b.scratch);
                gpu.dispatch(pass, &kernels.add, &[&b.x, &b.y, &items], groups(n * d / 4));
                norm(pass, &b.x, &b.h, &layer.mlp_norm);
                gpu.multiply(pass, &layer.wi, &b.h, &b.gate, n, 0, &b.scratch);
                gpu.dispatch(pass, &kernels.gate_erf, &[&b.gate, &b.act, &gates], groups(n * inter / 4));
                gpu.multiply(pass, &layer.wo, &b.act, &b.y, n, 0, &b.scratch);
                gpu.dispatch(pass, &kernels.add, &[&b.x, &b.y, &items], groups(n * d / 4));
            }
            // Submitted layer by layer: a GPU can stop work that runs too long.
            gpu.submit_layer(&mut previous, encoder)?;
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        norm(&mut encoder.begin_compute_pass(&Default::default()), &b.x, &b.h, &self.final_norm);
        encoder.copy_buffer_to_buffer(&b.h, 0, &b.staging, 0, (n * d * 4) as u64);
        gpu.queue.submit([encoder.finish()]);
        let out = gpu.read(&b.staging, n * d)?;
        if out.iter().any(|v| !v.is_finite()) || out.iter().all(|&v| v == 0.0) {
            return Err("the GPU's output is not a number or empty".to_owned());
        }
        Ok(out)
    }
}

/// The weight matrices of a layer, in the order they are uploaded in.
fn matrices(layer: &super::EncoderLayer) -> [&Matrix; 4] {
    [&layer.qkv, &layer.o, &layer.wi, &layer.wo]
}

/// Drops a layer's weights from this process (the file keeps them).
fn release(layer: &super::EncoderLayer) {
    matrices(layer).iter().for_each(|m| m.release());
}
