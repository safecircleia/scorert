//! WebAssembly simd128 kernels (no relaxed SIMD, so every browser with SIMD runs them and results are
//! deterministic). Each kernel slices its inputs to the length of the weights before reading them
//! through pointers.

use std::arch::wasm32::*;

use super::{BLOCK, Int8};
use crate::math::f16_to_f32;

fn hsum(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
}

/// # Safety
/// `p` points to 16 readable bytes.
unsafe fn load<T>(p: *const T) -> v128 {
    // SAFETY: guaranteed by the caller; wasm loads need no alignment.
    unsafe { v128_load(p.cast()) }
}

/// Four f16 values (zero-extended to u32 lanes) to f32.
fn widen_f16(half: v128) -> v128 {
    let sign = u32x4_shl(v128_and(half, u32x4_splat(0x8000)), 16);
    let magnitude = v128_and(half, u32x4_splat(0x7fff));
    // Multiplying by 2^112 moves the exponent bias from 15 to 127, subnormals included.
    let finite = f32x4_mul(u32x4_shl(magnitude, 13), f32x4_splat(f32::from_bits(0x7780_0000)));
    // The multiplication would turn an infinity or a NaN (a corrupted file) into an ordinary number.
    let special = u32x4_ge(magnitude, u32x4_splat(0x7c00));
    v128_or(v128_or(finite, v128_and(special, u32x4_splat(0x7f80_0000))), sign)
}

/// The two halves of eight sign-extended int8 values as f32.
fn widen_i16(values: v128) -> (v128, v128) {
    (f32x4_convert_i32x4(i32x4_extend_low_i16x8(values)), f32x4_convert_i32x4(i32x4_extend_high_i16x8(values)))
}

macro_rules! float_dots {
    ($w:ident, $xs:ident, $i:ident, $load:expr, $one:expr) => {{
        let n = $w.len();
        let $xs = $xs.map(|x| &x[..n]);
        let mut a = [f32x4_splat(0.0); N];
        let mut b = [f32x4_splat(0.0); N];
        let mut $i = 0;
        while $i + 8 <= n {
            // SAFETY: $i + 8 <= n, the length of the weights and of every input.
            unsafe {
                let (w0, w1) = $load;
                for k in 0..N {
                    let x = $xs[k].as_ptr().add($i);
                    a[k] = f32x4_add(a[k], f32x4_mul(w0, load(x)));
                    b[k] = f32x4_add(b[k], f32x4_mul(w1, load(x.add(4))));
                }
            }
            $i += 8;
        }
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = hsum(f32x4_add(a[k], b[k]));
            for $i in $i..n {
                out[k] += $one * $xs[k][$i];
            }
        }
        out
    }};
}

pub fn dot_f32<const N: usize>(w: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(w, xs, i, (load(w.as_ptr().add(i)), load(w.as_ptr().add(i + 4))), w[i])
}

pub fn dot_f16<const N: usize>(w: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(
        w,
        xs,
        i,
        {
            let half = load(w.as_ptr().add(i));
            (widen_f16(u32x4_extend_low_u16x8(half)), widen_f16(u32x4_extend_high_u16x8(half)))
        },
        f16_to_f32(w[i])
    )
}

pub fn dot_i8<const N: usize>(w: &[i8], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(w, xs, i, widen_i16(i16x8_load_extend_i8x8(w.as_ptr().add(i))), f32::from(w[i]))
}

/// The 32 values of a q4 block as two int8 vectors in [-8, 7].
fn unpack(block: v128) -> (v128, v128) {
    let eight = i8x16_splat(8);
    (i8x16_sub(v128_and(block, u8x16_splat(15)), eight), i8x16_sub(u8x16_shr(block, 4), eight))
}

pub fn dot_q4<const N: usize>(w: &[u8], scales: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    let w = &w[..16 * scales.len()];
    let xs = xs.map(|x| &x[..BLOCK * scales.len()]);
    let mut acc = [f32x4_splat(0.0); N];
    for (b, &scale) in scales.iter().enumerate() {
        let scale = widen_f16(u32x4_splat(u32::from(scale)));
        // SAFETY: block b is inside w (16 bytes a block) and inside every input (32 values a block).
        unsafe {
            let (low, high) = unpack(load(w.as_ptr().add(16 * b)));
            let halves = [
                widen_i16(i16x8_extend_low_i8x16(low)),
                widen_i16(i16x8_extend_high_i8x16(low)),
                widen_i16(i16x8_extend_low_i8x16(high)),
                widen_i16(i16x8_extend_high_i8x16(high)),
            ];
            for k in 0..N {
                let x = xs[k].as_ptr().add(BLOCK * b);
                let mut sum = f32x4_splat(0.0);
                for (i, &(p0, p1)) in halves.iter().enumerate() {
                    sum = f32x4_add(sum, f32x4_mul(p0, load(x.add(8 * i))));
                    sum = f32x4_add(sum, f32x4_mul(p1, load(x.add(8 * i + 4))));
                }
                acc[k] = f32x4_add(acc[k], f32x4_mul(sum, scale));
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}

/// The sum of a[i] * b[i] over 16 int8 values, as four i32 partial sums.
fn int_dot(a: v128, b: v128) -> v128 {
    let low = i32x4_dot_i16x8(i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(b));
    let high = i32x4_dot_i16x8(i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(b));
    i32x4_add(low, high)
}

macro_rules! block_dot {
    ($w0:expr, $w1:expr, $x:expr) => {
        f32x4_convert_i32x4(i32x4_add(int_dot($w0, load($x)), int_dot($w1, load($x.add(16)))))
    };
}

pub fn dot_i8_i8<const N: usize>(w: &[i8], xs: [Int8; N]) -> [f32; N] {
    let blocks = w.len() / BLOCK;
    let xs = xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
    let mut acc = [f32x4_splat(0.0); N];
    for b in 0..blocks {
        // SAFETY: block b is inside w and every input.
        unsafe {
            let (w0, w1) = (load(w.as_ptr().add(BLOCK * b)), load(w.as_ptr().add(BLOCK * b + 16)));
            for k in 0..N {
                let sum = block_dot!(w0, w1, xs[k].0.as_ptr().add(BLOCK * b));
                acc[k] = f32x4_add(acc[k], f32x4_mul(sum, f32x4_splat(xs[k].1[b])));
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}

pub fn dot_q4_i8<const N: usize>(w: &[u8], w_scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    let blocks = w_scales.len();
    let w = &w[..16 * blocks];
    let xs = xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
    let mut acc = [f32x4_splat(0.0); N];
    for (b, &w_scale) in w_scales.iter().enumerate() {
        let w_scale = widen_f16(u32x4_splat(u32::from(w_scale)));
        // SAFETY: block b is inside w and every input.
        unsafe {
            let (w0, w1) = unpack(load(w.as_ptr().add(16 * b)));
            for k in 0..N {
                let sum = block_dot!(w0, w1, xs[k].0.as_ptr().add(BLOCK * b));
                let scale = f32x4_mul(w_scale, f32x4_splat(xs[k].1[b]));
                acc[k] = f32x4_add(acc[k], f32x4_mul(sum, scale));
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = hsum(acc[k]);
    }
    out
}
