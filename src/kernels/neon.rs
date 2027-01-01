//! NEON kernels, with `sdot` variants for CPUs that have `dotprod`. Each kernel slices its inputs to
//! the length of the weights before reading them through pointers.

use std::arch::aarch64::*;
use std::arch::asm;

use super::{BLOCK, Int8};
use crate::math::f16_to_f32;

/// f16 to f32 for four values (`fcvtl`, part of every AArch64 CPU).
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16(half: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let (low, high): (float32x4_t, float32x4_t);
    // SAFETY: a baseline conversion instruction; no memory access.
    unsafe {
        asm!("fcvtl {low:v}.4s, {h:v}.4h", "fcvtl2 {high:v}.4s, {h:v}.8h",
             h = in(vreg) half, low = out(vreg) low, high = out(vreg) high,
             options(pure, nomem, nostack));
    }
    (low, high)
}

/// One f16 scale in all four f32 lanes.
#[inline]
#[target_feature(enable = "neon")]
fn broadcast_f16(half: u16) -> float32x4_t {
    widen_f16(vdupq_n_u16(half)).0
}

macro_rules! float_dots {
    ($w:ident, $xs:ident, $i:ident, $load:expr, $one:expr) => {{
        let n = $w.len();
        let $xs = $xs.map(|x| &x[..n]);
        let mut a = [vdupq_n_f32(0.0); N];
        let mut b = [vdupq_n_f32(0.0); N];
        let mut $i = 0;
        while $i + 8 <= n {
            // SAFETY: $i + 8 <= n, the length of the weights and of every input.
            unsafe {
                let (w0, w1) = $load;
                for k in 0..N {
                    let x = $xs[k].as_ptr().add($i);
                    a[k] = vfmaq_f32(a[k], w0, vld1q_f32(x));
                    b[k] = vfmaq_f32(b[k], w1, vld1q_f32(x.add(4)));
                }
            }
            $i += 8;
        }
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = vaddvq_f32(vaddq_f32(a[k], b[k]));
            for $i in $i..n {
                out[k] += $one * $xs[k][$i];
            }
        }
        out
    }};
}

#[target_feature(enable = "neon")]
pub fn dot_f32<const N: usize>(w: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(w, xs, i, (vld1q_f32(w.as_ptr().add(i)), vld1q_f32(w.as_ptr().add(i + 4))), w[i])
}

#[target_feature(enable = "neon")]
pub fn dot_f16<const N: usize>(w: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    float_dots!(w, xs, i, widen_f16(vld1q_u16(w.as_ptr().add(i))), f16_to_f32(w[i]))
}

#[target_feature(enable = "neon")]
pub fn dot_i8<const N: usize>(w: &[i8], xs: [&[f32]; N]) -> [f32; N] {
    let widen = |v: int8x8_t| {
        let wide = vmovl_s8(v);
        (vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))), vcvtq_f32_s32(vmovl_high_s16(wide)))
    };
    float_dots!(w, xs, i, widen(vld1_s8(w.as_ptr().add(i))), f32::from(w[i]))
}

#[target_feature(enable = "neon")]
fn unpack(block: uint8x16_t) -> (int8x16_t, int8x16_t) {
    let eight = vdupq_n_s8(8);
    let low = vreinterpretq_s8_u8(vandq_u8(block, vdupq_n_u8(15)));
    let high = vreinterpretq_s8_u8(vshrq_n_u8(block, 4));
    (vsubq_s8(low, eight), vsubq_s8(high, eight))
}

#[target_feature(enable = "neon")]
pub fn dot_q4<const N: usize>(w: &[u8], scales: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    let w = &w[..16 * scales.len()];
    let xs = xs.map(|x| &x[..BLOCK * scales.len()]);
    let mut acc = [vdupq_n_f32(0.0); N];
    for (b, &scale) in scales.iter().enumerate() {
        let scale = broadcast_f16(scale);
        // SAFETY: block b is inside w (16 bytes a block) and inside every input (32 values a block).
        unsafe {
            let (low, high) = unpack(vld1q_u8(w.as_ptr().add(16 * b)));
            let widen = |v: int8x8_t| {
                let wide = vmovl_s8(v);
                (vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))), vcvtq_f32_s32(vmovl_high_s16(wide)))
            };
            let (p0, p1) = widen(vget_low_s8(low));
            let (p2, p3) = widen(vget_high_s8(low));
            let (p4, p5) = widen(vget_low_s8(high));
            let (p6, p7) = widen(vget_high_s8(high));
            let parts = [p0, p1, p2, p3, p4, p5, p6, p7];
            for k in 0..N {
                let x = xs[k].as_ptr().add(BLOCK * b);
                let mut sum = vdupq_n_f32(0.0);
                for (i, &part) in parts.iter().enumerate() {
                    sum = vfmaq_f32(sum, part, vld1q_f32(x.add(4 * i)));
                }
                acc[k] = vfmaq_f32(acc[k], sum, scale);
            }
        }
    }
    let mut out = [0.0; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]);
    }
    out
}

/// acc + pairwise sums of a[i] * b[i], without `dotprod`.
#[inline]
#[target_feature(enable = "neon")]
fn widening_dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let low = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let high = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, low), high)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: `dotprod` is enabled for this function; no memory access.
    unsafe {
        asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
             acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    }
    acc
}

macro_rules! i8_i8 {
    ($w:ident, $xs:ident, $dot:ident) => {{
        let blocks = $w.len() / BLOCK;
        let $xs = $xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
        let mut acc = [vdupq_n_f32(0.0); N];
        for b in 0..blocks {
            // SAFETY: block b is inside the weights and every input.
            unsafe {
                let w0 = vld1q_s8($w.as_ptr().add(BLOCK * b));
                let w1 = vld1q_s8($w.as_ptr().add(BLOCK * b + 16));
                for k in 0..N {
                    let x = $xs[k].0.as_ptr().add(BLOCK * b);
                    let sum = $dot($dot(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)));
                    acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(sum), $xs[k].1[b]);
                }
            }
        }
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = vaddvq_f32(acc[k]);
        }
        out
    }};
}

macro_rules! q4_i8 {
    ($w:ident, $w_scales:ident, $xs:ident, $dot:ident) => {{
        let blocks = $w_scales.len();
        let $w = &$w[..16 * blocks];
        let $xs = $xs.map(|(x, scales)| (&x[..BLOCK * blocks], &scales[..blocks]));
        let mut acc = [vdupq_n_f32(0.0); N];
        for (b, &w_scale) in $w_scales.iter().enumerate() {
            let w_scale = broadcast_f16(w_scale);
            // SAFETY: block b is inside the weights and every input.
            unsafe {
                let (w0, w1) = unpack(vld1q_u8($w.as_ptr().add(16 * b)));
                for k in 0..N {
                    let x = $xs[k].0.as_ptr().add(BLOCK * b);
                    let sum = $dot($dot(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)));
                    let scale = vmulq_n_f32(w_scale, $xs[k].1[b]);
                    acc[k] = vfmaq_f32(acc[k], vcvtq_f32_s32(sum), scale);
                }
            }
        }
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = vaddvq_f32(acc[k]);
        }
        out
    }};
}

#[target_feature(enable = "neon")]
pub fn dot_i8_i8<const N: usize>(w: &[i8], xs: [Int8; N]) -> [f32; N] {
    i8_i8!(w, xs, widening_dot)
}

#[target_feature(enable = "neon,dotprod")]
pub fn dot_i8_i8_dotprod<const N: usize>(w: &[i8], xs: [Int8; N]) -> [f32; N] {
    i8_i8!(w, xs, sdot)
}

#[target_feature(enable = "neon")]
pub fn dot_q4_i8<const N: usize>(w: &[u8], w_scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    q4_i8!(w, w_scales, xs, widening_dot)
}

#[target_feature(enable = "neon,dotprod")]
pub fn dot_q4_i8_dotprod<const N: usize>(w: &[u8], w_scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    q4_i8!(w, w_scales, xs, sdot)
}
