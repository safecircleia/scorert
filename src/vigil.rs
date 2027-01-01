//! Vigil: a ModernBERT encoder with the Laya decision head, and the decision rule of `vigil_spec.json`.

use std::collections::HashMap;

use serde::Deserialize;

use crate::container::Container;
use crate::math::{Rope, add, gelu_erf, gelu_erf_mul, layer_norm, softmax_f64};
use crate::pool::Pool;
use crate::tensor::{Batch, Heads, Matrix, attend};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(all(test, feature = "gpu"))]
pub use gpu::PROBE;

#[derive(Deserialize)]
struct Config {
    hidden: usize,
    layers: usize,
    heads: usize,
    intermediate: usize,
    vocab: usize,
    eps: f32,
    full_theta: f64,
    local_theta: f64,
    window: usize,
    sliding: Vec<bool>,
    head_layers: usize,
    head_heads: usize,
}

struct Norm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

struct EncoderLayer {
    attn_norm: Option<Vec<f32>>,
    qkv: Matrix,
    o: Matrix,
    mlp_norm: Vec<f32>,
    wi: Matrix,
    wo: Matrix,
    sliding: bool,
}

struct HeadLayer {
    norm1: Norm,
    qkv: Matrix,
    qkv_bias: Vec<f32>,
    o: Matrix,
    o_bias: Vec<f32>,
    norm2: Norm,
    ff1: Matrix,
    ff1_bias: Vec<f32>,
    ff2: Matrix,
    ff2_bias: Vec<f32>,
}

struct Scorer {
    norm: Norm,
    fc1: Matrix,
    fc1_bias: Vec<f32>,
    fc2: Matrix,
    fc2_bias: Vec<f32>,
}

#[derive(Deserialize)]
struct Question {
    prefix_ids: Vec<u32>,
    marker_pos: Vec<usize>,
    qtype: usize,
    temperature: f64,
}

#[derive(Deserialize)]
struct Questions {
    category: Question,
    severity: Question,
}

#[derive(Deserialize)]
struct Spec {
    seq_len: usize,
    sep_id: u32,
    mask_token: String,
    categories: Vec<String>,
    severity_levels: Vec<String>,
    thresholds: HashMap<String, f64>,
    gate: String,
    questions: Questions,
}

pub struct Decision {
    pub benign: f64,
    /// (category, probability, flagged), in the spec's order.
    pub categories: Vec<(String, f64, bool)>,
    /// Expected severity level.
    pub severity: f64,
    pub tokens: usize,
    pub truncated: bool,
}

pub struct Vigil {
    cfg: Config,
    embed: Matrix,
    embed_norm: Vec<f32>,
    layers: Vec<EncoderLayer>,
    final_norm: Vec<f32>,
    type_emb: Vec<f32>,
    head: Vec<HeadLayer>,
    scorer: Scorer,
    full: Rope,
    local: Rope,
    spec: Spec,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::Net>,
}

#[cfg(feature = "gpu")]
impl Vigil {
    /// Gives back the GPU's copy of the weights.
    pub fn drop_gpu(&mut self) {
        self.gpu = None;
    }

    #[cfg(test)]
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }
}

impl Vigil {
    pub fn load(c: &Container) -> Result<Self> {
        let cfg: Config = serde_json::from_value(c.meta["model"].clone())
            .map_err(|e| Error::new(format!("bad vigil config: {e}")))?;
        let sane = cfg.hidden > 0
            && cfg.hidden <= 1 << 14
            && cfg.heads > 0
            && cfg.head_heads > 0
            && cfg.hidden.is_multiple_of(cfg.heads)
            && cfg.hidden.is_multiple_of(cfg.head_heads)
            && (cfg.hidden / cfg.heads).is_multiple_of(2)
            && cfg.intermediate > 0
            && cfg.intermediate <= 1 << 16
            && cfg.layers <= 256
            && cfg.head_layers <= 16
            && cfg.vocab <= 1 << 22
            && cfg.sliding.len() == cfg.layers;
        if !sane {
            return Err(Error::new("bad vigil config"));
        }
        let spec: Spec = serde_json::from_value(c.meta["decision"].clone())
            .map_err(|e| Error::new(format!("bad vigil decision spec: {e}")))?;
        let h = cfg.hidden;
        let floats = |name: &str, len: usize| c.floats(name, &[len]);
        let matrix = |name: &str, rows, cols| Matrix::load(c, name, rows, cols);
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm { weight: floats(name, h)?, bias: Some(floats(&format!("{name}_bias"), h)?) })
        };
        let layers = (0..cfg.layers)
            .map(|i| {
                let name = |part: &str| format!("layers.{i}.{part}");
                Ok(EncoderLayer {
                    attn_norm: if i == 0 { None } else { Some(floats(&name("attn_norm"), h)?) },
                    qkv: matrix(&name("qkv"), 3 * h, h)?,
                    o: matrix(&name("o"), h, h)?,
                    mlp_norm: floats(&name("mlp_norm"), h)?,
                    wi: matrix(&name("wi"), 2 * cfg.intermediate, h)?,
                    wo: matrix(&name("wo"), h, cfg.intermediate)?,
                    sliding: cfg.sliding[i],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let head = (0..cfg.head_layers)
            .map(|i| {
                let name = |part: &str| format!("head.{i}.{part}");
                Ok(HeadLayer {
                    norm1: norm(&name("norm1"))?,
                    qkv: matrix(&name("qkv"), 3 * h, h)?,
                    qkv_bias: floats(&name("qkv_bias"), 3 * h)?,
                    o: matrix(&name("o"), h, h)?,
                    o_bias: floats(&name("o_bias"), h)?,
                    norm2: norm(&name("norm2"))?,
                    ff1: matrix(&name("ff1"), 4 * h, h)?,
                    ff1_bias: floats(&name("ff1_bias"), 4 * h)?,
                    ff2: matrix(&name("ff2"), h, 4 * h)?,
                    ff2_bias: floats(&name("ff2_bias"), h)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scorer = Scorer {
            norm: norm("scorer.norm")?,
            fc1: matrix("scorer.fc1", h, h)?,
            fc1_bias: floats("scorer.fc1_bias", h)?,
            fc2: matrix("scorer.fc2", 1, h)?,
            fc2_bias: floats("scorer.fc2_bias", 1)?,
        };
        let head_dim = h / cfg.heads;
        let vigil = Vigil {
            embed: matrix("embed", cfg.vocab, h)?,
            embed_norm: floats("embed_norm", h)?,
            final_norm: floats("final_norm", h)?,
            type_emb: c.floats("type_emb", &[3, h])?,
            full: Rope::new(head_dim, cfg.full_theta),
            local: Rope::new(head_dim, cfg.local_theta),
            layers,
            head,
            scorer,
            spec,
            cfg,
            #[cfg(feature = "gpu")]
            gpu: None,
        };
        vigil.check_spec()?;
        Ok(vigil)
    }

    fn check_spec(&self) -> Result<()> {
        let spec = &self.spec;
        let question = |q: &Question, markers: usize| {
            q.marker_pos.len() == markers
                && q.marker_pos.iter().all(|&m| m < q.prefix_ids.len())
                && q.prefix_ids.iter().all(|&id| (id as usize) < self.cfg.vocab)
                && q.prefix_ids.len() + 1 < spec.seq_len
                && q.qtype < 3
                && q.temperature > 0.0
        };
        let ok = spec.seq_len <= 8192
            && (spec.sep_id as usize) < self.cfg.vocab
            && question(&spec.questions.category, spec.categories.len() + 1)
            && question(&spec.questions.severity, spec.severity_levels.len())
            && spec.categories.iter().all(|c| spec.thresholds.contains_key(c))
            && matches!(spec.gate.as_str(), "threshold" | "argmax");
        if ok { Ok(()) } else { Err(Error::new("bad vigil decision spec")) }
    }

    /// Moves the encoder's arithmetic to the GPU, after checking that it agrees with the CPU.
    #[cfg(feature = "gpu")]
    pub fn use_gpu(&mut self, gpu: std::sync::Arc<crate::gpu::Gpu>, pool: &Pool) -> std::result::Result<(), String> {
        self.gpu = Some(gpu::Net::new(gpu, self, pool)?);
        Ok(())
    }

    /// Rows of the embedding table.
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    /// The first layer's input: each token's normalised embedding.
    fn embedded(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut x = vec![0.0; ids.len() * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(ids) {
            self.embed.read_row(id as usize, row);
        }
        layer_norm(&mut x, &self.embed_norm, None, self.cfg.eps);
        x
    }

    /// The encoder: each token's hidden state after the layers and the final norm.
    fn encode(&self, x: Vec<f32>, pool: &Pool) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        if let Some(net) = &self.gpu
            && net.gpu.failure().is_none()
        {
            match net.encode(self, &x) {
                Ok(out) => return out,
                Err(reason) => net.gpu.fail(reason),
            }
        }
        self.encode_cpu(x, pool)
    }

    fn encode_cpu(&self, mut x: Vec<f32>, pool: &Pool) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.hidden;
        let n = x.len() / d;
        let dim = d / cfg.heads;
        let heads = Heads { heads: cfg.heads, kv_heads: cfg.heads, dim, scale: 1.0 / (dim as f32).sqrt() };
        for layer in &self.layers {
            let mut h = x.clone();
            if let Some(norm) = &layer.attn_norm {
                layer_norm(&mut h, norm, None, cfg.eps);
            }
            let qkv = layer.qkv.apply(&Batch::new(&h, d, false), pool);
            let (mut q, mut k, v) = split3(&qkv, d);
            let rope = if layer.sliding { &self.local } else { &self.full };
            for states in [&mut q, &mut k] {
                for (t, row) in states.chunks_exact_mut(d).enumerate() {
                    row.chunks_exact_mut(dim).for_each(|head| rope.apply(head, t));
                }
            }
            let window = |t: usize| {
                if layer.sliding { t.saturating_sub(cfg.window)..(t + cfg.window + 1).min(n) } else { 0..n }
            };
            let attended = attend(&q, &k, &v, &heads, window, pool);
            add(&mut x, &layer.o.apply(&Batch::new(&attended, d, false), pool));

            let mut h = x.clone();
            layer_norm(&mut h, &layer.mlp_norm, None, cfg.eps);
            let wi = layer.wi.apply(&Batch::new(&h, d, false), pool);
            let mut act = vec![0.0; n * cfg.intermediate];
            for (out, row) in act.chunks_exact_mut(cfg.intermediate).zip(wi.chunks_exact(2 * cfg.intermediate)) {
                let (input, gate) = row.split_at(cfg.intermediate);
                gelu_erf_mul(out, input, gate);
            }
            add(&mut x, &layer.wo.apply(&Batch::new(&act, cfg.intermediate, false), pool));
        }
        layer_norm(&mut x, &self.final_norm, None, cfg.eps);
        x
    }

    /// One logit per marker position for a token sequence.
    fn logits(&self, ids: &[u32], markers: &[usize], qtype: usize, pool: &Pool) -> Vec<f32> {
        let cfg = &self.cfg;
        let (n, d) = (ids.len(), cfg.hidden);
        let mut x = self.encode(self.embedded(ids), pool);

        let type_row = &self.type_emb[qtype * d..][..d];
        for row in x.chunks_exact_mut(d) {
            add(row, type_row);
        }
        let head_dim = d / cfg.head_heads;
        let shape = Heads {
            heads: cfg.head_heads,
            kv_heads: cfg.head_heads,
            dim: head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        for layer in &self.head {
            let mut h = x.clone();
            layer_norm(&mut h, &layer.norm1.weight, layer.norm1.bias.as_deref(), cfg.eps);
            let qkv = layer.qkv.apply_biased(&h, &layer.qkv_bias, pool);
            let (q, k, v) = split3(&qkv, d);
            let attended = attend(&q, &k, &v, &shape, |_| 0..n, pool);
            add(&mut x, &layer.o.apply_biased(&attended, &layer.o_bias, pool));

            let mut h = x.clone();
            layer_norm(&mut h, &layer.norm2.weight, layer.norm2.bias.as_deref(), cfg.eps);
            let mut hidden = layer.ff1.apply_biased(&h, &layer.ff1_bias, pool);
            // Not `f32::max`, which would turn a NaN into 0 and hide it.
            hidden.iter_mut().for_each(|v| *v = if *v < 0.0 { 0.0 } else { *v });
            add(&mut x, &layer.ff2.apply_biased(&hidden, &layer.ff2_bias, pool));
        }

        let mut picked: Vec<f32> = markers.iter().flat_map(|&m| x[m * d..][..d].iter().copied()).collect();
        let scorer = &self.scorer;
        layer_norm(&mut picked, &scorer.norm.weight, scorer.norm.bias.as_deref(), cfg.eps);
        let mut hidden = scorer.fc1.apply_biased(&picked, &scorer.fc1_bias, pool);
        hidden.iter_mut().for_each(|v| *v = gelu_erf(*v));
        scorer.fc2.apply_biased(&hidden, &scorer.fc2_bias, pool)
    }

    /// The token rows the model sees for `state`: each question's fixed prefix, the most recent
    /// state tokens that fit, and a separator.
    pub fn rows(&self, tokenizer: &Tokenizer, state: &str) -> (Vec<Vec<u32>>, usize, bool) {
        let state = state.replace(&self.spec.mask_token, " ");
        // Typed special tokens stay plain text, as in Gemma's chat: words in a chat must not be able to
        // put a separator into the input.
        let ids = tokenizer.encode(&state, false);
        let mut truncated = false;
        let rows = [&self.spec.questions.category, &self.spec.questions.severity]
            .map(|q| {
                let room = self.spec.seq_len - q.prefix_ids.len() - 1;
                let skip = ids.len().saturating_sub(room);
                truncated |= skip > 0;
                let mut row = q.prefix_ids.clone();
                row.extend_from_slice(&ids[skip..]);
                row.push(self.spec.sep_id);
                row
            })
            .to_vec();
        (rows, ids.len(), truncated)
    }

    pub fn classify(&self, tokenizer: &Tokenizer, state: &str, pool: &Pool) -> Result<Decision> {
        let (rows, tokens, truncated) = self.rows(tokenizer, state);
        let questions = [&self.spec.questions.category, &self.spec.questions.severity];
        let [category, severity] = [0, 1].map(|i| {
            let q = questions[i];
            softmax_f64(&self.logits(&rows[i], &q.marker_pos, q.qtype, pool), q.temperature)
        });
        if category.iter().chain(&severity).any(|p| !p.is_finite()) {
            return Err(Error::not_a_number());
        }
        let benign = category[0];
        let probs = &category[1..];
        // "argmax" flags only the top category, and only when it beats benign.
        let top = probs.iter().enumerate().fold(0, |best, (i, &p)| if p > probs[best] { i } else { best });
        let categories = self
            .spec
            .categories
            .iter()
            .zip(probs)
            .enumerate()
            .map(|(i, (name, &p))| {
                let gated = self.spec.gate == "argmax" && (benign >= probs[top] || i != top);
                (name.clone(), p, !gated && p >= self.spec.thresholds[name])
            })
            .collect();
        let severity = severity.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
        Ok(Decision { benign, categories, severity, tokens, truncated })
    }

    /// Marker logits of question 0 (category) or 1 (severity), for the parity tests.
    #[cfg(test)]
    pub fn marker_logits(&self, ids: &[u32], question: usize, pool: &Pool) -> Vec<f32> {
        let q = [&self.spec.questions.category, &self.spec.questions.severity][question];
        self.logits(ids, &q.marker_pos, q.qtype, pool)
    }
}

/// Splits `[n, 3 * width]` rows into queries, keys and values.
fn split3(qkv: &[f32], width: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let part =
        |i: usize| qkv.chunks_exact(3 * width).flat_map(|row| row[i * width..][..width].iter().copied()).collect();
    (part(0), part(1), part(2))
}
