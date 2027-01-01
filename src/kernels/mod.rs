//! Dot products between one weight row and one or more input vectors, and activation quantization.
//!
//! Quantized weights and activations are in blocks of [`BLOCK`] values. A q4 block is 16 bytes in ggml's
//! `Q4_0` layout (byte j: element j in the low nibble, element j + 16 in the high one, value =
//! nibble - 8) with one f16 scale. An int8 activation block has one f32 scale.
//!
//! Every kernel takes N inputs, so the weight row is decoded once for all of them. [`detect`] picks the
//! instruction set at run time; every version computes the same integer sums, while float results can
//! differ in the last bits.

mod scalar;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

use std::sync::OnceLock;

use crate::math::multiversioned;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // each target constructs only its own
pub enum Isa {
    Scalar,
    /// AVX2, FMA and F16C.
    Avx2,
    Neon,
    /// NEON with the dot product instructions (`sdot`).
    NeonDot,
    /// WebAssembly simd128.
    Wasm,
}

pub fn detect() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Isa::Avx2;
            }
            Isa::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") { Isa::NeonDot } else { Isa::Neon }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            Isa::Wasm
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            Isa::Scalar
        }
    })
}

/// An int8 activation vector and its per-block scales.
pub type Int8<'a> = (&'a [i8], &'a [f32]);

macro_rules! dispatch {
    ($isa:expr, $name:ident, $dot:ident, ($($arg:expr),*)) => {
        match $isa {
            #[cfg(target_arch = "x86_64")]
            #[allow(unused_unsafe)]
            // SAFETY: `Avx2` is only reported (and only passed in) when the CPU has these features.
            Isa::Avx2 => unsafe { avx2::$name($($arg),*) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is part of the baseline of every AArch64 target with `std`.
            Isa::Neon => unsafe { neon::$name($($arg),*) },
            #[cfg(target_arch = "aarch64")]
            #[allow(unused_unsafe)]
            // SAFETY: `NeonDot` is only reported when the CPU has `dotprod`.
            Isa::NeonDot => unsafe { neon::$dot($($arg),*) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Isa::Wasm => wasm::$name($($arg),*),
            _ => scalar::$name($($arg),*),
        }
    };
}

/// f32 weights against f32 inputs.
pub fn dot_f32<const N: usize>(isa: Isa, w: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    assert!(xs.iter().all(|x| x.len() == w.len()));
    dispatch!(isa, dot_f32, dot_f32, (w, xs))
}

/// f16 weights against f32 inputs.
pub fn dot_f16<const N: usize>(isa: Isa, w: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    assert!(xs.iter().all(|x| x.len() == w.len()));
    dispatch!(isa, dot_f16, dot_f16, (w, xs))
}

/// int8 weights (before their row scale) against f32 inputs.
pub fn dot_i8<const N: usize>(isa: Isa, w: &[i8], xs: [&[f32]; N]) -> [f32; N] {
    assert!(xs.iter().all(|x| x.len() == w.len()));
    dispatch!(isa, dot_i8, dot_i8, (w, xs))
}

/// q4 weights against f32 inputs.
pub fn dot_q4<const N: usize>(isa: Isa, w: &[u8], scales: &[u16], xs: [&[f32]; N]) -> [f32; N] {
    assert!(w.len() == scales.len() * 16 && xs.iter().all(|x| x.len() == scales.len() * BLOCK));
    dispatch!(isa, dot_q4, dot_q4, (w, scales, xs))
}

/// int8 weights (before their row scale) against int8 inputs.
pub fn dot_i8_i8<const N: usize>(isa: Isa, w: &[i8], xs: [Int8; N]) -> [f32; N] {
    assert!(w.len().is_multiple_of(BLOCK) && xs.iter().all(|(x, s)| x.len() == w.len() && s.len() == w.len() / BLOCK));
    dispatch!(isa, dot_i8_i8, dot_i8_i8_dotprod, (w, xs))
}

/// q4 weights against int8 inputs.
pub fn dot_q4_i8<const N: usize>(isa: Isa, w: &[u8], scales: &[u16], xs: [Int8; N]) -> [f32; N] {
    let blocks = scales.len();
    assert!(w.len() == blocks * 16 && xs.iter().all(|(x, s)| x.len() == blocks * BLOCK && s.len() == blocks));
    dispatch!(isa, dot_q4_i8, dot_q4_i8_dotprod, (w, scales, xs))
}

multiversioned! {
    /// Symmetric int8 quantization of each block of `x`, into [-127, 127]. A block with a NaN gets a
    /// NaN scale, so that the NaN reaches the output instead of turning into a number.
    pub fn quantize(x: &[f32], q: &mut [i8], scales: &mut [f32]) {
        for ((x, q), scale) in x.as_chunks::<BLOCK>().0.iter().zip(q.as_chunks_mut::<BLOCK>().0).zip(scales) {
            let (mut max, mut nan) = (0.0f32, false);
            for v in x {
                max = max.max(v.abs());
                nan |= v.is_nan();
            }
            *scale = if nan { f32::NAN } else { max / 127.0 };
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            for (q, x) in q.iter_mut().zip(x) {
                // The clamp covers blocks so small that `inv` overflows to infinity.
                *q = (x * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_keeps_nan_and_stays_in_range() {
        let (mut x, mut q, mut scale) = ([1.0f32; BLOCK], [0i8; BLOCK], [0.0f32]);
        x[0] = f32::NAN;
        quantize(&x, &mut q, &mut scale);
        assert!(scale[0].is_nan());
        // Small enough that 127 / max overflows.
        x = [0.0; BLOCK];
        (x[0], x[1]) = (-1e-37, 1e-37);
        quantize(&x, &mut q, &mut scale);
        assert_eq!((q[0], q[1], q[2]), (-127, 127, 0));
    }

    #[test]
    fn non_finite_weights_stay_non_finite() {
        // NaN, infinity and minus infinity as float16.
        for special in [0x7e00u16, 0x7c00, 0xfc00] {
            let x = [1.0f32; BLOCK];
            let mut w = [0x3c00u16; BLOCK];
            w[1] = special;
            let [float] = dot_f16(detect(), &w, [&x]);
            let [scaled] = dot_q4(detect(), &[0x99u8; 16], &[special], [&x]);
            assert!(!float.is_finite() && !scaled.is_finite(), "{special:#06x}: {float} {scaled}");
        }
    }

    /// A small deterministic generator (xorshift), so failures reproduce.
    fn bits(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Uniform in [-1, 1].
    fn random(seed: &mut u64) -> f32 {
        (bits(seed) % 2001) as f32 / 1000.0 - 1.0
    }

    /// Float sums may be added in another order, so the last digits can differ.
    fn close(a: [f32; 4], b: [f32; 4], what: &str) {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 2e-3 + 1e-5 * b.abs(), "{what}: {a} != {b}");
        }
    }

    /// Every available instruction set gives the scalar results.
    #[test]
    fn simd_kernels_match_scalar() {
        let isa = detect();
        println!("kernels under test: {isa:?}");
        let mut seed = 7;
        for blocks in [1, 2, 7, 36] {
            let n = blocks * BLOCK;
            let floats: Vec<Vec<f32>> = (0..4).map(|_| (0..n).map(|_| random(&mut seed)).collect()).collect();
            let xs: [&[f32]; 4] = std::array::from_fn(|i| floats[i].as_slice());
            let quantized: Vec<(Vec<i8>, Vec<f32>)> = floats
                .iter()
                .map(|x| {
                    let (mut q, mut s) = (vec![0; n], vec![0.0; blocks]);
                    quantize(x, &mut q, &mut s);
                    (q, s)
                })
                .collect();
            let ints: [Int8; 4] = std::array::from_fn(|i| (quantized[i].0.as_slice(), quantized[i].1.as_slice()));

            let w32: Vec<f32> = (0..n).map(|_| random(&mut seed)).collect();
            // Any bit pattern below 2.0: zeros, subnormals and both signs included.
            let w16: Vec<u16> = (0..n).map(|_| bits(&mut seed) as u16 & 0xbfff).collect();
            let w8: Vec<i8> = (0..n).map(|_| (random(&mut seed) * 127.0) as i8).collect();
            let w4: Vec<u8> = (0..n / 2).map(|_| bits(&mut seed) as u8).collect();
            let s4: Vec<u16> = (0..blocks).map(|i| [0x3c00, 0xbc00, 0x2e66, 0x0001][i % 4]).collect();

            close(dot_f32(isa, &w32, xs), dot_f32(Isa::Scalar, &w32, xs), "f32");
            close(dot_f16(isa, &w16, xs), dot_f16(Isa::Scalar, &w16, xs), "f16");
            close(dot_i8(isa, &w8, xs), dot_i8(Isa::Scalar, &w8, xs), "i8");
            close(dot_q4(isa, &w4, &s4, xs), dot_q4(Isa::Scalar, &w4, &s4, xs), "q4");
            close(dot_i8_i8(isa, &w8, ints), dot_i8_i8(Isa::Scalar, &w8, ints), "i8 x i8");
            close(dot_q4_i8(isa, &w4, &s4, ints), dot_q4_i8(Isa::Scalar, &w4, &s4, ints), "q4 x i8");
            // One input at a time matches four at once.
            close(ints.map(|x| dot_q4_i8(isa, &w4, &s4, [x])[0]), dot_q4_i8(isa, &w4, &s4, ints), "q4 x i8, singles");
        }
        // Saturation check: the largest magnitudes of int4 and int8 together.
        let (w4, s4) = (vec![0u8; 16], vec![0x3c00]);
        let (q, s) = (vec![127i8; 32], vec![1.0]);
        close(dot_q4_i8(isa, &w4, &s4, [(&q, &s); 4]), dot_q4_i8(Isa::Scalar, &w4, &s4, [(&q, &s); 4]), "q4 extremes");
        let w8 = vec![-127i8; 32];
        close(dot_i8_i8(isa, &w8, [(&q, &s); 4]), [-127.0 * 127.0 * 32.0; 4], "i8 extremes");
    }
}
