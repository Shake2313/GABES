//! Real and complex numbers under one name, so that one elimination serves both.
use crate::complex::{self, C64};
use std::ops::{AddAssign, Mul, MulAssign, Neg, SubAssign};

pub trait Scalar:
    Copy + PartialEq + Send + Sync + Mul<Output = Self> + AddAssign + SubAssign + MulAssign + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    /// LAPACK's pivot size: |x|, or |Re| + |Im|.
    fn size(self) -> f64;
    fn finite(self) -> bool;
    fn inverse(self) -> Self;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline(always)]
    fn size(self) -> f64 {
        self.abs()
    }
    #[inline(always)]
    fn finite(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        1.0 / self
    }
}

impl Scalar for C64 {
    const ZERO: Self = complex::ZERO;
    const ONE: Self = C64::new(1.0, 0.0);
    #[inline(always)]
    fn size(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    #[inline(always)]
    fn finite(self) -> bool {
        complex::finite(self)
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        complex::div(Self::ONE, self)
    }
}
