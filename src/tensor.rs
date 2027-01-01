//! Weight matrices read in place from the model file, and attention over cached keys and values.

use std::ops::Range;

use crate::container::{Container, View};
use crate::kernels::{self, BLOCK, Int8, Isa};
use crate::math::{add_scaled, f16_to_f32, softmax};
use crate::pool::{Pool, Shared};
use crate::{Error, Result};

/// Inputs per kernel call, so that each weight row is decoded once for all of them.
const GROUP: usize = 4;
/// Inputs a matrix product finishes with before taking the next ones, so that they stay in cache while
/// the weights stream past. A multiple of `GROUP`.
const INPUT_BLOCK: usize = 8;

/// Multiply-accumulates below which splitting work across threads costs more than it saves.
const GRAIN: usize = 1 << 16;

enum Weights {
    F32(View<f32>),
    F16(View<u16>),
    /// Per-row int8.
    Q8 {
        data: View<i8>,
        scales: View<f32>,
    },
    /// 32-value blocks of int4.
    Q4 {
        data: View<u8>,
        scales: View<u16>,
    },
}

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    weights: Weights,
}

/// Input vectors for matrix products: `n` rows of `cols` values, quantized to int8 once when asked
/// so that every projection of the same input shares the result.
pub struct Batch<'a> {
    pub n: usize,
    cols: usize,
    x: &'a [f32],
    quantized: Option<(Vec<i8>, Vec<f32>)>,
}

impl<'a> Batch<'a> {
    pub fn new(x: &'a [f32], cols: usize, int8: bool) -> Self {
        let n = x.len() / cols;
        let quantized = (int8 && cols.is_multiple_of(BLOCK)).then(|| {
            let mut q = vec![0; x.len()];
            let mut scales = vec![0.0; x.len() / BLOCK];
            kernels::quantize(x, &mut q, &mut scales);
            (q, scales)
        });
        Batch { n, cols, x, quantized }
    }

    fn row(&self, t: usize) -> &[f32] {
        &self.x[t * self.cols..][..self.cols]
    }
}

impl Matrix {
    pub fn load(c: &Container, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let scale = format!("{name}.scale");
        let weights = match c.dtype(name)? {
            "F32" => Weights::F32(c.view(name, &[rows, cols])?),
            "F16" => Weights::F16(c.view(name, &[rows, cols])?),
            "I8" => Weights::Q8 { data: c.view(name, &[rows, cols])?, scales: c.view(&scale, &[rows])? },
            "U8" if cols.is_multiple_of(BLOCK) => {
                Weights::Q4 { data: c.view(name, &[rows, cols / 2])?, scales: c.view(&scale, &[rows, cols / BLOCK])? }
            }
            other => return Err(Error::new(format!("{name}: unsupported weight type {other}"))),
        };
        Ok(Matrix { rows, cols, weights })
    }

    /// dot(row, x) with full-precision x.
    pub fn dot(&self, row: usize, x: &[f32]) -> f32 {
        let [value] = self.dots(kernels::detect(), row, [x]);
        value
    }

    /// dot(row, x) for each of N full-precision inputs.
    fn dots<const N: usize>(&self, isa: Isa, row: usize, xs: [&[f32]; N]) -> [f32; N] {
        let c = self.cols;
        match &self.weights {
            Weights::F32(w) => kernels::dot_f32(isa, &w[row * c..][..c], xs),
            Weights::F16(w) => kernels::dot_f16(isa, &w[row * c..][..c], xs),
            Weights::Q8 { data, scales } => kernels::dot_i8(isa, &data[row * c..][..c], xs).map(|v| v * scales[row]),
            Weights::Q4 { data, scales } => {
                let blocks = c / BLOCK;
                kernels::dot_q4(isa, &data[row * c / 2..][..c / 2], &scales[row * blocks..][..blocks], xs)
            }
        }
    }

    /// dot(row, input t) for the N inputs from `first`, using the int8 activations if there are any.
    fn dot_batch<const N: usize>(&self, isa: Isa, row: usize, x: &Batch, first: usize) -> [f32; N] {
        let c = self.cols;
        if let Some((q, qs)) = &x.quantized {
            let blocks = c / BLOCK;
            let inputs: [Int8; N] = std::array::from_fn(|i| {
                let t = first + i;
                (&q[t * c..][..c], &qs[t * blocks..][..blocks])
            });
            match &self.weights {
                Weights::Q8 { data, scales } => {
                    return kernels::dot_i8_i8(isa, &data[row * c..][..c], inputs).map(|v| v * scales[row]);
                }
                Weights::Q4 { data, scales } => {
                    let scales = &scales[row * blocks..][..blocks];
                    return kernels::dot_q4_i8(isa, &data[row * c / 2..][..c / 2], scales, inputs);
                }
                Weights::F32(_) | Weights::F16(_) => {}
            }
        }
        self.dots(isa, row, std::array::from_fn(|i| x.row(first + i)))
    }

    /// `out[t * rows + r] = dot(row r, input t)`.
    pub fn apply(&self, x: &Batch, pool: &Pool) -> Vec<f32> {
        assert_eq!(x.cols, self.cols);
        let (n, rows) = (x.n, self.rows);
        let isa = kernels::detect();
        let mut out = vec![0.0; n * rows];
        let shared = Shared::new(&mut out);
        pool.for_ranges(rows, GRAIN / (n * self.cols).max(1), |start, end| {
            for block in (0..n).step_by(INPUT_BLOCK) {
                let block_end = (block + INPUT_BLOCK).min(n);
                let grouped = block_end - (block_end - block) % GROUP;
                for r in start..end {
                    // SAFETY: each (t, r) is written by the one range that contains r.
                    let write = |t: usize, value: f32| unsafe { shared.write(t * rows + r, value) };
                    for first in (block..grouped).step_by(GROUP) {
                        let values = self.dot_batch::<GROUP>(isa, r, x, first);
                        values.into_iter().enumerate().for_each(|(i, v)| write(first + i, v));
                    }
                    for t in grouped..block_end {
                        let [value] = self.dot_batch(isa, r, x, t);
                        write(t, value);
                    }
                }
            }
        });
        out
    }

    /// `apply` plus a bias per output.
    pub fn apply_biased(&self, x: &[f32], bias: &[f32], pool: &Pool) -> Vec<f32> {
        let mut out = self.apply(&Batch::new(x, self.cols, false), pool);
        for row in out.chunks_exact_mut(bias.len()) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
        out
    }

    /// The stored weights and scales as bytes, for the GPU, which reads the same layouts. None for other weight types.
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    pub fn raw(&self) -> Option<(crate::gpu::Format, &[u8], Option<&[u8]>)> {
        use crate::gpu::Format;
        match &self.weights {
            Weights::Q4 { data, scales } => Some((Format::Q4, data, Some(le_bytes(scales)))),
            Weights::F16(w) => Some((Format::F16, le_bytes(w), None)),
            Weights::F32(_) | Weights::Q8 { .. } => None,
        }
    }

    /// Drops the weights' pages from this process once the GPU has its own copy.
    #[cfg(feature = "gpu")]
    pub fn release(&self) {
        match &self.weights {
            Weights::F32(w) => w.release(),
            Weights::F16(w) => w.release(),
            Weights::Q8 { data, scales } => {
                data.release();
                scales.release();
            }
            Weights::Q4 { data, scales } => {
                data.release();
                scales.release();
            }
        }
    }

    /// Row `row` as f32 (used for embedding lookups).
    pub fn read_row(&self, row: usize, out: &mut [f32]) {
        let c = self.cols;
        match &self.weights {
            Weights::F32(w) => out.copy_from_slice(&w[row * c..][..c]),
            Weights::F16(w) => {
                for (o, &h) in out.iter_mut().zip(&w[row * c..][..c]) {
                    *o = f16_to_f32(h);
                }
            }
            Weights::Q8 { data, scales } => {
                for (o, &q) in out.iter_mut().zip(&data[row * c..][..c]) {
                    *o = f32::from(q) * scales[row];
                }
            }
            Weights::Q4 { data, scales } => {
                let blocks = data[row * c / 2..][..c / 2].as_chunks::<16>().0;
                let scales = &scales[row * (c / BLOCK)..][..c / BLOCK];
                for ((out, w), &scale) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(blocks).zip(scales) {
                    let scale = f16_to_f32(scale);
                    for j in 0..16 {
                        out[j] = f32::from((w[j] & 15) as i8 - 8) * scale;
                        out[j + 16] = f32::from((w[j] >> 4) as i8 - 8) * scale;
                    }
                }
            }
        }
    }
}

/// The model file is little-endian, as every target ScoreRT builds for is.
#[cfg(feature = "gpu")]
fn le_bytes(values: &[u16]) -> &[u8] {
    // SAFETY: every byte of a u16 is initialised, and u8 has no alignment.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

pub struct Heads {
    pub heads: usize,
    /// Key/value heads; each serves `heads / kv_heads` query heads.
    pub kv_heads: usize,
    pub dim: usize,
    pub scale: f32,
}

/// Scaled dot-product attention. `q` is `[n, heads * dim]`, `k` and `v` are `[len, kv_heads * dim]`;
/// query t sees the keys in `window(t)`.
pub fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: &Heads,
    window: impl Fn(usize) -> Range<usize> + Sync,
    pool: &Pool,
) -> Vec<f32> {
    let Heads { heads, kv_heads, dim, scale } = *shape;
    let width = heads * dim;
    let n = q.len() / width;
    let mut out = vec![0.0; n * width];
    let shared = Shared::new(&mut out);
    pool.for_ranges(n, 1, |start, end| {
        let isa = kernels::detect();
        let mut scores = Vec::new();
        let mut mixed = vec![0.0; dim];
        for t in start..end {
            let keys = window(t);
            for head in 0..heads {
                let kv = head / (heads / kv_heads);
                let query = &q[t * width + head * dim..][..dim];
                let at = |j: usize| j * kv_heads * dim + kv * dim;
                // The query takes the weight row's place, and the keys are the grouped inputs.
                let key = |i: usize| &k[at(keys.start + i)..][..dim];
                scores.clear();
                scores.resize(keys.len(), 0.0);
                let (groups, rest) = scores.as_chunks_mut::<GROUP>();
                for (g, group) in groups.iter_mut().enumerate() {
                    *group = kernels::dot_f32(isa, query, std::array::from_fn(|i| key(g * GROUP + i)));
                }
                let done = groups.len() * GROUP;
                for (i, score) in rest.iter_mut().enumerate() {
                    [*score] = kernels::dot_f32(isa, query, [key(done + i)]);
                }
                scores.iter_mut().for_each(|s| *s *= scale);
                softmax(&mut scores);
                mixed.fill(0.0);
                for (&weight, j) in scores.iter().zip(keys.clone()) {
                    add_scaled(&mut mixed, &v[at(j)..][..dim], weight);
                }
                for (i, &m) in mixed.iter().enumerate() {
                    // SAFETY: token t belongs to this range only.
                    unsafe { shared.write(t * width + head * dim + i, m) };
                }
            }
        }
    });
    out
}
