//! Portable kernels: the reference for the SIMD ones, and the fallback.

use super::{BLOCK, Int8};
use crate::math::f16_to_f32;

fn sum_products<const L: usize>(a: &[f32], b: &[f32], f: impl Fn(f32) -> f32 + Copy) -> f32 {
    let (a_chunks, a_rest) = a.as_chunks::<L>();
    let (b_chunks, b_rest) = b.as_chunks::<L>();
    let mut acc = [0.0f32; L];
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for i in 0..L {
            acc[i] += f(a[i]) * b[i];
        }
    }
    acc.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(&a, b)| f(a) * b).sum::<f32>()
}

pub fn dot_f32<const N: usize>(w: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    xs.map(|x| sum_products::<8>(w, x, |v| v))
}

pub fn dot_f16<const N: usize>(w: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    xs.map(|x| w.iter().zip(x).map(|(&w, x)| f16_to_f32(w) * x).sum())
}

pub fn dot_i8<const N: usize>(w: &[i8], xs: [&[f32]; N]) -> [f32; N] {
    xs.map(|x| w.iter().zip(x).map(|(&w, x)| f32::from(w) * x).sum())
}

fn nibbles(w: &[u8; 16]) -> [i8; BLOCK] {
    std::array::from_fn(|i| {
        let byte = w[i % 16];
        (if i < 16 { byte & 15 } else { byte >> 4 }) as i8 - 8
    })
}

pub fn dot_q4<const N: usize>(w: &[u8], scales: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    let mut out = [0.0; N];
    for (b, (w, &scale)) in w.as_chunks::<16>().0.iter().zip(scales).enumerate() {
        let (weights, scale) = (nibbles(w), f16_to_f32(scale));
        for (out, x) in out.iter_mut().zip(xs) {
            let sum: f32 = weights.iter().zip(&x[b * BLOCK..][..BLOCK]).map(|(&w, x)| f32::from(w) * x).sum();
            *out += sum * scale;
        }
    }
    out
}

fn int_dot(w: &[i8], x: &[i8]) -> f32 {
    w.iter().zip(x).map(|(&w, &x)| i32::from(w) * i32::from(x)).sum::<i32>() as f32
}

pub fn dot_i8_i8<const N: usize>(w: &[i8], xs: [Int8; N]) -> [f32; N] {
    let mut out = [0.0; N];
    for (b, w) in w.as_chunks::<BLOCK>().0.iter().enumerate() {
        for (out, (x, x_scales)) in out.iter_mut().zip(xs) {
            *out += int_dot(w, &x[b * BLOCK..][..BLOCK]) * x_scales[b];
        }
    }
    out
}

pub fn dot_q4_i8<const N: usize>(w: &[u8], w_scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    let mut out = [0.0; N];
    for (b, (w, &w_scale)) in w.as_chunks::<16>().0.iter().zip(w_scales).enumerate() {
        let (weights, w_scale) = (nibbles(w), f16_to_f32(w_scale));
        for (out, (x, x_scales)) in out.iter_mut().zip(xs) {
            *out += int_dot(&weights, &x[b * BLOCK..][..BLOCK]) * w_scale * x_scales[b];
        }
    }
    out
}
