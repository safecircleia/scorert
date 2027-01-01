//! Gemma 3 text model (Horizon Mobile).

use serde::Deserialize;

use crate::container::Container;
use crate::math::{Rope, add, gelu_tanh_mul, rms_norm};
use crate::pool::Pool;
use crate::tensor::{Batch, Heads, Matrix, attend};
use crate::{Error, Result};

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(all(test, feature = "gpu"))]
pub use gpu::PROBE;

/// Tokens run at once during prefill; bounds the size of the activation buffers.
const BATCH: usize = 64;

#[derive(Deserialize)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    rms_eps: f32,
    full_theta: f64,
    local_theta: f64,
    window: usize,
    sliding: Vec<bool>,
    attn_scale: f32,
    pub eos: Vec<u32>,
}

struct Layer {
    norm_attn: Vec<f32>,
    norm_attn_post: Vec<f32>,
    norm_mlp: Vec<f32>,
    norm_mlp_post: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    sliding: bool,
}

/// Keys and values of the tokens run so far, per layer.
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub tokens: Vec<u32>,
    /// Floats per token in each layer's keys (and in its values).
    width: usize,
    /// Tokens the last `reserve` made room for, to size the GPU's copy.
    #[cfg(feature = "gpu")]
    room: usize,
    /// The GPU's copy of the keys and values, for the length of a request.
    #[cfg(feature = "gpu")]
    gpu: Option<Box<gpu::Session>>,
}

impl Cache {
    /// Forgets everything after the first `len` tokens, overwriting it and freeing the memory: one long
    /// conversation must not leave its cache allocated.
    pub fn truncate(&mut self, len: usize) {
        #[cfg(feature = "gpu")]
        {
            self.gpu = None; // cleared as it is dropped
        }
        let len = len.min(self.tokens.len());
        if self.tokens.is_empty() {
            return;
        }
        let total = self.tokens.len();
        for cache in self.k.iter_mut().chain(&mut self.v) {
            let keep = cache.len() / total * len;
            wipe(&mut cache[keep..]);
            cache.truncate(keep);
            cache.shrink_to_fit();
        }
        wipe(&mut self.tokens[len..]);
        self.tokens.truncate(len);
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Room for `tokens` more tokens. Without it the cache grows by copying, which leaves keys and
    /// values of a conversation behind in freed memory.
    pub fn reserve(&mut self, tokens: usize) {
        self.k.iter_mut().chain(&mut self.v).for_each(|layer| layer.reserve_exact(tokens * self.width));
        self.tokens.reserve_exact(tokens);
        #[cfg(feature = "gpu")]
        {
            self.room = self.tokens.len() + tokens;
        }
    }

    /// Gives back the GPU's copy of the keys and values.
    #[cfg(feature = "gpu")]
    pub fn drop_gpu(&mut self) {
        self.gpu = None;
    }

    /// Whether the GPU holds a copy of the keys and values.
    #[cfg(all(test, feature = "gpu"))]
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Floats allocated for keys and values, used or not.
    #[cfg(test)]
    pub fn allocated(&self) -> usize {
        self.k.iter().chain(&self.v).map(Vec::capacity).sum()
    }
}

/// Covers the ways a cache goes away without `truncate`: closing the engine and resetting it after an internal error.
impl Drop for Cache {
    fn drop(&mut self) {
        self.k.iter_mut().chain(&mut self.v).for_each(|layer| wipe(layer));
        wipe(&mut self.tokens);
    }
}

/// Overwrites `data` with zeros. Volatile, so the compiler cannot drop the writes to memory about to be freed.
fn wipe<T: Copy + Default>(data: &mut [T]) {
    for value in data {
        // SAFETY: `value` is a valid, aligned and exclusive reference.
        unsafe { std::ptr::write_volatile(value, T::default()) };
    }
}

pub struct Gemma {
    pub cfg: Config,
    embed: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    full: Rope,
    local: Rope,
    /// The layers on the GPU, when the engine asks for it and it works.
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::Net>,
}

#[cfg(feature = "gpu")]
impl Gemma {
    /// Gives back the GPU's copy of the weights.
    pub fn drop_gpu(&mut self) {
        self.gpu = None;
    }

    #[cfg(test)]
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    #[cfg(test)]
    pub fn gpu_fits(&self, tokens: usize) -> bool {
        self.gpu.as_ref().is_some_and(|net| net.fits(self, tokens))
    }
}

impl Gemma {
    pub fn load(c: &Container) -> Result<Self> {
        let cfg: Config = serde_json::from_value(c.meta["model"].clone())
            .map_err(|e| Error::new(format!("bad gemma3 config: {e}")))?;
        let sane = cfg.hidden > 0
            && cfg.hidden <= 1 << 14
            && cfg.head_dim > 0
            && cfg.head_dim <= 1 << 12
            && cfg.head_dim.is_multiple_of(2)
            && cfg.heads > 0
            && cfg.heads <= 256
            && cfg.kv_heads > 0
            && cfg.heads.is_multiple_of(cfg.kv_heads)
            && cfg.intermediate > 0
            && cfg.intermediate <= 1 << 16
            && cfg.layers <= 256
            && cfg.vocab <= 1 << 22
            && cfg.window > 0
            && cfg.sliding.len() == cfg.layers;
        if !sane {
            return Err(Error::new("bad gemma3 config"));
        }
        let (h, hd, inter) = (cfg.hidden, cfg.head_dim, cfg.intermediate);
        let layers = (0..cfg.layers)
            .map(|i| {
                let name = |part: &str| format!("layers.{i}.{part}");
                let norm = |part: &str, len: usize| c.floats(&name(part), &[len]);
                let matrix = |part: &str, rows, cols| Matrix::load(c, &name(part), rows, cols);
                Ok(Layer {
                    norm_attn: norm("norm_attn", h)?,
                    norm_attn_post: norm("norm_attn_post", h)?,
                    norm_mlp: norm("norm_mlp", h)?,
                    norm_mlp_post: norm("norm_mlp_post", h)?,
                    q_norm: norm("q_norm", hd)?,
                    k_norm: norm("k_norm", hd)?,
                    q: matrix("q", cfg.heads * hd, h)?,
                    k: matrix("k", cfg.kv_heads * hd, h)?,
                    v: matrix("v", cfg.kv_heads * hd, h)?,
                    o: matrix("o", h, cfg.heads * hd)?,
                    gate: matrix("gate", inter, h)?,
                    up: matrix("up", inter, h)?,
                    down: matrix("down", h, inter)?,
                    sliding: cfg.sliding[i],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Gemma {
            embed: Matrix::load(c, "embed", cfg.vocab, h)?,
            norm: c.floats("norm", &[h])?,
            full: Rope::new(hd, cfg.full_theta),
            local: Rope::new(hd, cfg.local_theta),
            layers,
            cfg,
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    /// Moves the layers' arithmetic to the GPU, after checking that it agrees with the CPU.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&mut self, gpu: std::sync::Arc<crate::gpu::Gpu>, pool: &Pool) -> std::result::Result<(), String> {
        self.gpu = Some(gpu::Net::new(gpu, self, pool)?);
        Ok(())
    }

    pub fn new_cache(&self) -> Cache {
        let empty = || (0..self.layers.len()).map(|_| Vec::new()).collect();
        Cache {
            k: empty(),
            v: empty(),
            tokens: Vec::new(),
            width: self.cfg.kv_heads * self.cfg.head_dim,
            #[cfg(feature = "gpu")]
            room: 0,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Bytes of keys and values that each token adds to the cache.
    pub fn cache_bytes_per_token(&self) -> usize {
        self.layers.len() * 2 * self.cfg.kv_heads * self.cfg.head_dim * size_of::<f32>()
    }

    /// Runs `tokens` after what is cached. Returns their final hidden states: all of them, or only
    /// the last one.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache, int8: bool, all: bool, pool: &Pool) -> Vec<f32> {
        // A single token is a step of text generation, which the CPU does faster.
        #[cfg(feature = "gpu")]
        if let Some(net) = &self.gpu
            && tokens.len() > 1
            && net.gpu.failure().is_none()
            && net.fits(self, cache.room.max(cache.len() + tokens.len()))
        {
            let start = cache.len();
            match net.forward(self, tokens, cache, all) {
                Ok(out) => return out,
                Err(reason) => {
                    // The CPU runs the whole forward again, from the cache as it was.
                    net.gpu.fail(reason);
                    cache.truncate(start);
                }
            }
        }
        self.forward_cpu(tokens, cache, int8, all, pool)
    }

    fn forward_cpu(&self, tokens: &[u32], cache: &mut Cache, int8: bool, all: bool, pool: &Pool) -> Vec<f32> {
        let mut out = Vec::new();
        for chunk in tokens.chunks(BATCH) {
            let hidden = self.step(chunk, cache, int8, pool);
            if all {
                out.extend(hidden);
            } else {
                out = hidden[hidden.len() - self.cfg.hidden..].to_vec();
            }
        }
        out
    }

    fn step(&self, tokens: &[u32], cache: &mut Cache, int8: bool, pool: &Pool) -> Vec<f32> {
        let cfg = &self.cfg;
        let (d, hd) = (cfg.hidden, cfg.head_dim);
        let mut x = self.embed(tokens);
        let start = cache.len();
        let heads = Heads { heads: cfg.heads, kv_heads: cfg.kv_heads, dim: hd, scale: cfg.attn_scale };

        for (l, layer) in self.layers.iter().enumerate() {
            let rope = if layer.sliding { &self.local } else { &self.full };
            let mut h = x.clone();
            rms_norm(&mut h, &layer.norm_attn, cfg.rms_eps);
            let input = Batch::new(&h, d, int8);
            let mut q = layer.q.apply(&input, pool);
            let mut k = layer.k.apply(&input, pool);
            let v = layer.v.apply(&input, pool);
            for (states, norm, width) in
                [(&mut q, &layer.q_norm, cfg.heads * hd), (&mut k, &layer.k_norm, cfg.kv_heads * hd)]
            {
                rms_norm(states, norm, cfg.rms_eps);
                for (t, row) in states.chunks_exact_mut(width).enumerate() {
                    row.chunks_exact_mut(hd).for_each(|head| rope.apply(head, start + t));
                }
            }
            cache.k[l].extend_from_slice(&k);
            cache.v[l].extend_from_slice(&v);
            let window = |t: usize| {
                let end = start + t + 1;
                let first = if layer.sliding { end.saturating_sub(cfg.window) } else { 0 };
                first..end
            };
            let attended = attend(&q, &cache.k[l], &cache.v[l], &heads, window, pool);

            let mut o = layer.o.apply(&Batch::new(&attended, cfg.heads * hd, int8), pool);
            rms_norm(&mut o, &layer.norm_attn_post, cfg.rms_eps);
            add(&mut x, &o);

            let mut h = x.clone();
            rms_norm(&mut h, &layer.norm_mlp, cfg.rms_eps);
            let input = Batch::new(&h, d, int8);
            let mut gate = layer.gate.apply(&input, pool);
            let up = layer.up.apply(&input, pool);
            gelu_tanh_mul(&mut gate, &up);
            let mut down = layer.down.apply(&Batch::new(&gate, cfg.intermediate, int8), pool);
            rms_norm(&mut down, &layer.norm_mlp_post, cfg.rms_eps);
            add(&mut x, &down);
        }
        cache.tokens.extend_from_slice(tokens);
        rms_norm(&mut x, &self.norm, cfg.rms_eps);
        x
    }

    /// The first layer's input: each token's embedding, scaled.
    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut x = vec![0.0; tokens.len() * d];
        let scale = (d as f32).sqrt();
        for (row, &token) in x.chunks_exact_mut(d).zip(tokens) {
            self.embed.read_row(token as usize, row);
            row.iter_mut().for_each(|v| *v *= scale);
        }
        x
    }

    /// The output layer for one token: logit = hidden · embedding(token).
    pub fn logit(&self, hidden: &[f32], token: u32) -> f32 {
        self.embed.dot(token as usize, hidden)
    }

    /// Logits over the whole vocabulary.
    pub fn logits(&self, hidden: &[f32], pool: &Pool) -> Vec<f32> {
        self.embed.apply(&Batch::new(hidden, self.cfg.hidden, false), pool)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wipe_zeroes_floats_and_tokens() {
        let (mut floats, mut tokens) = ([1.5_f32; 9], [7_u32; 3]);
        super::wipe(&mut floats);
        super::wipe(&mut tokens);
        assert_eq!(floats, [0.0; 9]);
        assert_eq!(tokens, [0; 3]);
    }
}
