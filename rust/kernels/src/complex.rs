//! Complex helpers that round like the Numba kernels.
pub use num_complex::Complex;

pub type C64 = Complex<f64>;
pub const ZERO: C64 = C64::new(0.0, 0.0);

/// Smith's quotient. `num_complex` squares the divisor and rounds differently.
#[inline(always)]
pub fn div(a: C64, b: C64) -> C64 {
    if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        C64::new((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
    } else {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        C64::new((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    }
}

#[inline(always)]
pub fn finite(a: C64) -> bool {
    a.re.is_finite() && a.im.is_finite()
}

#[inline(always)]
pub fn scale(a: C64, s: f64) -> C64 {
    C64::new(a.re * s, a.im * s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotient_inverts_the_product_in_both_branches() {
        for b in [C64::new(3.0, -0.5), C64::new(0.25, 7.0)] {
            let a = C64::new(1.5, -2.0);
            assert!((div(a, b) * b - a).norm_sqr() < 1e-30);
        }
        assert!(!finite(div(C64::new(1.0, 0.0), ZERO)));
    }
}
