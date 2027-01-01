//! AVX2 + FMA + F16C kernels. Callers (the parent module) check the CPU. Each kernel slices its inputs
//! to the length of the weights before reading them through pointers.

use std::arch::x86_64::*;

use super::{BLOCK, Int8};
use crate::math::f16_to_f32;

/// One f16 scale in all eight f32 lanes.
#[inline]
#[target_feature(enable = "avx2,f16c")]
fn broadcast_f16(half: u16) -> __m256 {
    _mm256_cvtph_ps(_mm_set1_epi16(half as i16))
}

#[inline]
#[target_feature(enable = "avx2")]
fn hsum(v: __m256) -> f32 {
    let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)))
}

/// Float dot products of one weight row, decoded 16 at a time by `load`, with N inputs.
macro_rules! float_dots {
    ($w:ident, $xs:ident, $i:ident, $load:expr, $one:expr) => {{
        let n = $w.len();
        let $xs = $xs.map(|x| &x[..n]);
        let mut a = [_mm256_setzero_ps(); N];
        let mut b = [_mm256_setzero_ps(); N];
        let mut $i = 0;
        while $i + 16 <= n {
            // SAFETY: $i + 16 <= n, the length of the weights and of every input.
            unsafe {
                let (w0, w1) = $load;
                for k in 0..N {
                    let x = $xs[k].as_ptr().add($i);
                    a[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a[k]);
                    b[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), b[k]);
                }
            }
            $i += 16;
        }
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = hsum(_mm256_add_ps(a[k], b[k]));
            for $i in $i..n {
                out[k] += $one * $xs[k][$i];
            }
        }
        out
    }};
}

#[target_feature(enable = "avx2,fma")]
pub fn dot_f32<const N: usize>(w: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(w, xs, i, (_mm256_loadu_ps(w.as_ptr().add(i)), _mm256_loadu_ps(w.as_ptr().add(i + 8))), w[i])
}

#[target_feature(enable = "avx2,fma,f16c")]
pub fn dot_f16<const N: usize>(w: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(
        w,
        xs,
        i,
        (
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i).cast())),
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i + 8).cast()))
        ),
        f16_to_f32(w[i])
    )
}

#[target_feature(enable = "avx2,fma")]
pub fn dot_i8<const N: usize>(w: &[i8], xs: [&[f32]; N]) -> [f32; N] {
    let widen = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    float_dots!(
        w,
        xs,
        i,
        (widen(_mm_loadl_epi64(w.as_ptr().add(i).cast())), widen(_mm_loadl_epi64(w.as_ptr().add(i + 8).cast()))),
        f32::from(w[i])
    )
}

/// The 32 values of a q4 block as int8 in [-8, 7]. As ggml's x86 kernels do it (MIT; see NOTICE).
///
/// # Safety
/// `block` points to 16 readable bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack(block: *const u8) -> __m256i {
    // SAFETY: guaranteed by the caller.
    let bytes = unsafe { _mm_loadu_si128(block.cast()) };
    let split = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
    _mm256_sub_epi8(_mm256_and_si256(split, _mm256_set1_epi8(15)), _mm256_set1_epi8(8))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub fn dot_q4<const N: usize>(w: &[u8], scales: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    let w = &w[..16 * scales.len()];
    let xs = xs.map(|x| &x[..BLOCK * scales.len()]);
    let mut acc = [_mm256_setzero_ps(); N];
    for (b, &scale) in scales.iter().enumerate() {
        // SAFETY: block b is inside w (16 bytes a block) and inside every input (32 values a block).
        unsafe {
            let q = unpack(w.as_ptr().add(16 * b));
            let (low, high) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
            let widen = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            let parts = [widen(low), widen(_mm_srli_si128(low, 8)), widen(high), widen(_mm_srli_si128(high, 8))];
            let scale = broadcast_f16(scale);
            for k in 0..N {
                let x = xs[k].as_ptr().add(BLOCK * b);
                let mut sum = _mm256_mul_ps(parts[0], _mm256_loadu_ps(x));
                sum = _mm256_fmadd_ps(parts[1], _mm256_loadu_ps(x.add(8)), sum);
                sum = _mm256_fmadd_ps(parts[2], _mm256_loadu_ps(x.add(16)), sum);
                sum = _mm256_fmadd_ps(parts[3], _mm256_loadu_ps(x.add(24)), sum);
                acc[k] = _mm256_fmadd_ps(sum, scale, acc[k]);
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}

/// The sum of w[i] * x[i] over 32 values, as eight i32 partial sums.
///
/// Pairwise `maddubs` needs the first operand unsigned: |w| with the sign moved onto x. With weights and
/// activations in [-127, 127] no pair sum can saturate (2 * 127 * 127 < 32767).
/// As ggml's x86 kernels do it (MIT; see NOTICE).
#[inline]
#[target_feature(enable = "avx2")]
fn int_dot(w: __m256i, magnitude: __m256i, x: __m256i) -> __m256i {
    let pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(x, w));
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

#[target_feature(enable = "avx2,fma")]
pub fn dot_i8_i8<const N: usize>(w: &[i8], xs: [Int8; N]) -> [f32; N] {
    let blocks = w.len() / BLOCK;
    let xs = xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
    let mut acc = [_mm256_setzero_ps(); N];
    for b in 0..blocks {
        // SAFETY: block b is inside w and every input.
        unsafe {
            let weights = _mm256_loadu_si256(w.as_ptr().add(BLOCK * b).cast());
            let magnitude = _mm256_sign_epi8(weights, weights);
            for k in 0..N {
                let x = _mm256_loadu_si256(xs[k].0.as_ptr().add(BLOCK * b).cast());
                let sum = _mm256_cvtepi32_ps(int_dot(weights, magnitude, x));
                acc[k] = _mm256_fmadd_ps(sum, _mm256_set1_ps(xs[k].1[b]), acc[k]);
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
pub fn dot_q4_i8<const N: usize>(w: &[u8], w_scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    let blocks = w_scales.len();
    let w = &w[..16 * blocks];
    let xs = xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
    let mut acc = [_mm256_setzero_ps(); N];
    for (b, &w_scale) in w_scales.iter().enumerate() {
        let w_scale = broadcast_f16(w_scale);
        // SAFETY: block b is inside w and every input.
        unsafe {
            let weights = unpack(w.as_ptr().add(16 * b));
            let magnitude = _mm256_sign_epi8(weights, weights);
            for k in 0..N {
                let x = _mm256_loadu_si256(xs[k].0.as_ptr().add(BLOCK * b).cast());
                let sum = _mm256_cvtepi32_ps(int_dot(weights, magnitude, x));
                let scale = _mm256_mul_ps(w_scale, _mm256_set1_ps(xs[k].1[b]));
                acc[k] = _mm256_fmadd_ps(sum, scale, acc[k]);
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}
