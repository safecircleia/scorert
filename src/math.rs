//! Element-wise math. The transcendental functions are branch-free polynomials so loops over them
//! vectorize; each is accurate to a few units in the last place of f32.

/// Defines a function compiled twice on x86-64, once for AVX2 and FMA (picked at run time) and once
/// for the baseline. Elsewhere the baseline already uses the vector unit.
macro_rules! multiversioned {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$meta])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn baseline($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                if $crate::kernels::detect() == $crate::kernels::Isa::Avx2 {
                    #[target_feature(enable = "avx2,fma")]
                    fn avx2($($arg: $ty),*) $(-> $ret)? {
                        baseline($($arg),*)
                    }
                    // SAFETY: `detect` reports Avx2 only on CPUs with AVX2 and FMA.
                    return unsafe { avx2($($arg),*) };
                }
            }
            baseline($($arg),*)
        }
    };
}
pub(crate) use multiversioned;

/// Sum of `f(v)` with eight separate accumulators, which lets the loop vectorize.
#[inline(always)]
fn sum_by(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let (chunks, rest) = x.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for chunk in chunks {
        for (sum, &v) in sums.iter_mut().zip(chunk) {
            *sum += f(v);
        }
    }
    sums.iter().sum::<f32>() + rest.iter().map(|&v| f(v)).sum::<f32>()
}

/// f16 bits to f32.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from(h >> 10) & 0x1f;
    let man = u32::from(h) & 0x3ff;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal: man * 2^-24, renormalised.
            let top = 31 - man.leading_zeros();
            sign | ((top + 103) << 23) | ((man << (23 - top)) & 0x7f_ffff)
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// e^x, relative error below 3e-7 (range reduction by ln 2 in two parts).
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.3, 88.3);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.0
        + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// tanh(x): the rational approximation of Eigen 3.4's `generic_fast_tanh_float` (MPL-2.0; see NOTICE).
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let x = x.clamp(-7.905_311, 7.905_311);
    let x2 = x * x;
    let p = x
        * (4.893_524_6e-3
            + x2 * (6.372_619_3e-4
                + x2 * (1.485_722_4e-5
                    + x2 * (5.122_297e-8 + x2 * (-8.604_672e-11 + x2 * (2.000_188e-13 + x2 * -2.760_768_5e-16))))));
    let q = 4.893_525e-3 + x2 * (2.268_434_6e-3 + x2 * (1.185_347_1e-4 + x2 * 1.198_258_4e-6));
    p / q
}

/// erf(x), absolute error below 5e-7 (Abramowitz and Stegun 7.1.26).
#[inline(always)]
pub fn erf(x: f32) -> f32 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
    (1.0 - poly * exp(-a * a)).copysign(x)
}

#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    // sqrt(2 / pi) * (x + 0.044715 x^3)
    0.5 * x * (1.0 + tanh(0.797_884_6 * (x + 0.044_715 * x * x * x)))
}

#[inline(always)]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

multiversioned! {
    /// RMSNorm of each `weight.len()`-sized row, scaled by `1 + weight` as Gemma stores it.
    pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
        for row in x.chunks_exact_mut(weight.len()) {
            let mean = sum_by(row, |v| v * v) / row.len() as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for (v, w) in row.iter_mut().zip(weight) {
                *v = *v * scale * (1.0 + w);
            }
        }
    }
}

multiversioned! {
    /// LayerNorm of each row.
    pub fn layer_norm(x: &mut [f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) {
        for row in x.chunks_exact_mut(weight.len()) {
            let n = row.len() as f32;
            let mean = sum_by(row, |v| v) / n;
            let variance = sum_by(row, |v| (v - mean) * (v - mean)) / n;
            let scale = 1.0 / (variance + eps).sqrt();
            for (v, w) in row.iter_mut().zip(weight) {
                *v = (*v - mean) * scale * w;
            }
            if let Some(bias) = bias {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
    }
}

multiversioned! {
    /// In-place softmax in f32.
    pub fn softmax(x: &mut [f32]) {
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in x.iter_mut() {
            *v = exp(*v - max);
        }
        let total = sum_by(x, |v| v);
        for v in x.iter_mut() {
            *v /= total;
        }
    }
}

multiversioned! {
    /// x += y
    pub fn add(x: &mut [f32], y: &[f32]) {
        for (x, y) in x.iter_mut().zip(y) {
            *x += y;
        }
    }
}

multiversioned! {
    /// out += scale * x
    pub fn add_scaled(out: &mut [f32], x: &[f32], scale: f32) {
        for (o, x) in out.iter_mut().zip(x) {
            *o += scale * x;
        }
    }
}

multiversioned! {
    /// x = gelu_tanh(x) * y, the gate of Gemma's MLP.
    pub fn gelu_tanh_mul(x: &mut [f32], y: &[f32]) {
        for (x, y) in x.iter_mut().zip(y) {
            *x = gelu_tanh(*x) * y;
        }
    }
}

multiversioned! {
    /// out = gelu_erf(x) * y, the gate of ModernBERT's MLP.
    pub fn gelu_erf_mul(out: &mut [f32], x: &[f32], y: &[f32]) {
        for ((o, &x), y) in out.iter_mut().zip(x).zip(y) {
            *o = gelu_erf(x) * y;
        }
    }
}

/// Softmax of `logits / temperature` in f64, as the reference decision code does it.
pub fn softmax_f64(logits: &[f32], temperature: f64) -> Vec<f64> {
    let z: Vec<f64> = logits.iter().map(|&l| f64::from(l) / temperature).collect();
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = z.iter().map(|v| (v - max).exp()).collect();
    let total: f64 = exp.iter().sum();
    exp.iter().map(|v| v / total).collect()
}

/// Rotary position embedding in the `rotate_half` layout: element j pairs with j + dim/2.
pub struct Rope {
    inv_freq: Vec<f32>,
}

impl Rope {
    pub fn new(dim: usize, theta: f64) -> Self {
        let inv_freq = (0..dim / 2).map(|j| (1.0 / theta.powf(2.0 * j as f64 / dim as f64)) as f32).collect();
        Rope { inv_freq }
    }

    /// For tokens at positions `first..first + n`: each one's cosines and then its sines, as `apply` computes them,
    /// for the GPU's kernels.
    #[cfg(feature = "gpu")]
    pub fn table(&self, first: usize, n: usize) -> Vec<f32> {
        let half = self.inv_freq.len();
        let mut table = vec![0.0; n * 2 * half];
        for (t, row) in table.chunks_exact_mut(2 * half).enumerate() {
            let (cos, sin) = row.split_at_mut(half);
            for ((cos, sin), freq) in cos.iter_mut().zip(sin).zip(&self.inv_freq) {
                (*sin, *cos) = ((first + t) as f32 * freq).sin_cos();
            }
        }
        table
    }

    /// Rotates one head vector in place.
    pub fn apply(&self, x: &mut [f32], position: usize) {
        let (a, b) = x.split_at_mut(self.inv_freq.len());
        for ((a, b), freq) in a.iter_mut().zip(b).zip(&self.inv_freq) {
            let (sin, cos) = (position as f32 * freq).sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(name: &str, f: impl Fn(f32) -> f32, reference: impl Fn(f64) -> f64, relative: bool, limit: f64) {
        let mut worst = 0.0f64;
        for i in -200_000..=200_000 {
            let x = i as f32 * 1e-4;
            let want = reference(f64::from(x));
            let mut error = (f64::from(f(x)) - want).abs();
            if relative {
                error /= want.abs().max(1e-30);
            }
            worst = worst.max(error);
        }
        assert!(worst < limit, "{name}: worst error {worst:e}");
    }

    /// erf to about 1e-15 by its Taylor series (small |x|) and continued fraction (large |x|).
    fn erf_exact(x: f64) -> f64 {
        let a = x.abs();
        let value = if a < 2.5 {
            let (mut term, mut sum) = (a, a);
            for n in 1..80 {
                term *= -a * a / f64::from(n);
                sum += term / f64::from(2 * n + 1);
            }
            sum * std::f64::consts::FRAC_2_SQRT_PI
        } else {
            let mut f = a;
            for n in (1..60).rev() {
                f = a + f64::from(n) / 2.0 / f;
            }
            1.0 - (-a * a).exp() / std::f64::consts::PI.sqrt() / f
        };
        value.copysign(x)
    }

    #[test]
    fn approximations_are_accurate() {
        check("exp", exp, f64::exp, true, 5e-7);
        check("tanh", tanh, f64::tanh, false, 5e-7);
        check("erf", erf, erf_exact, false, 5e-7);
    }

    #[test]
    fn half_floats_convert_exactly() {
        for h in 0..=u16::MAX {
            let (sign, exp, man) =
                (if h & 0x8000 != 0 { -1.0f64 } else { 1.0 }, (h >> 10) & 0x1f, f64::from(h & 0x3ff));
            let want = match exp {
                0 => sign * man * 2f64.powi(-24),
                31 if man == 0.0 => sign * f64::INFINITY,
                31 => f64::NAN,
                e => sign * (1.0 + man / 1024.0) * 2f64.powi(i32::from(e) - 15),
            };
            let got = f64::from(f16_to_f32(h));
            assert!(got == want || (got.is_nan() && want.is_nan()), "{h:#06x}: {got} != {want}");
        }
    }
}
