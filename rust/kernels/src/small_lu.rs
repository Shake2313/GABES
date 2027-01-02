//! LU of one complex block of at most 8 rows: row equilibration, partial pivoting.
use crate::complex::{C64, ZERO, div, finite, scale};

pub const MAX: usize = 8;
pub type Block = [[C64; MAX]; MAX];

#[derive(Clone, Copy)]
pub struct SmallLu {
    pub a: Block,
    size: usize,
    pivot: [usize; MAX],
    row_scale: [f64; MAX],
}

impl SmallLu {
    pub const EMPTY: Self =
        Self { a: [[ZERO; MAX]; MAX], size: 0, pivot: [0; MAX], row_scale: [1.0; MAX] };

    /// Factor the leading `size` rows and columns of `a` in place. False: singular or not finite.
    #[inline(always)]
    pub fn factor(&mut self, size: usize) -> bool {
        let n = size.min(MAX);
        self.size = n;
        let a = &mut self.a;
        for i in 0..n {
            let mut largest = 0.0;
            for z in &a[i][..n] {
                let v = z.re.abs() + z.im.abs();
                if v > largest {
                    largest = v;
                }
            }
            if !largest.is_finite() {
                return false;
            }
            let s = if largest > 0.0 { 1.0 / largest } else { 1.0 };
            self.row_scale[i] = s;
            self.pivot[i] = i;
            for z in &mut a[i][..n] {
                *z = scale(*z, s);
            }
        }
        for k in 0..n {
            let mut p = k;
            let mut largest = a[k][k].re.abs() + a[k][k].im.abs();
            for i in k + 1..n {
                let v = a[i][k].re.abs() + a[i][k].im.abs();
                if v > largest {
                    largest = v;
                    p = i;
                }
            }
            if p != k {
                a.swap(k, p);
                self.pivot.swap(k, p);
                self.row_scale.swap(k, p);
            }
            if !finite(a[k][k]) || a[k][k] == ZERO {
                return false;
            }
            let inverse = div(C64::new(1.0, 0.0), a[k][k]);
            let pivot_row = a[k];
            for row in &mut a[k + 1..n] {
                let l = row[k] * inverse;
                row[k] = l;
                for (z, u) in row[k + 1..n].iter_mut().zip(&pivot_row[k + 1..n]) {
                    *z -= l * u;
                }
            }
        }
        true
    }

    /// Solve for the first `columns` columns of `b`. False: a result is not finite.
    #[inline(always)]
    pub fn solve<const K: usize>(
        &self, b: &[[C64; K]; MAX], columns: usize, x: &mut [[C64; K]; MAX],
    ) -> bool {
        let (n, m, a) = (self.size.min(MAX), columns.min(K), &self.a);
        for i in 0..n {
            let source = b[self.pivot[i] & (MAX - 1)];
            for c in 0..m {
                x[i][c] = scale(source[c], self.row_scale[i]);
            }
            for j in 0..i {
                let (l, known) = (a[i][j], x[j]);
                for c in 0..m {
                    x[i][c] -= l * known[c];
                }
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                let (u, known) = (a[i][j], x[j]);
                for c in 0..m {
                    x[i][c] -= u * known[c];
                }
            }
            for c in 0..m {
                x[i][c] = div(x[i][c], a[i][i]);
                if !finite(x[i][c]) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_block_that_needs_pivoting_and_refuses_a_singular_one() {
        let mut lu = SmallLu::EMPTY;
        for i in 0..5 {
            for j in 0..5 {
                lu.a[i][j] = C64::new(((3 * i + 7 * j) % 11) as f64, ((i * j) % 5) as f64 - 1.0);
            }
        }
        lu.a[0][0] = ZERO;
        let a = lu.a;
        let mut b = [[ZERO; 2]; MAX];
        for i in 0..5 {
            b[i] = [C64::new(1.0 + i as f64, 0.5), C64::new(0.0, i as f64)];
        }
        let mut x = [[ZERO; 2]; MAX];
        assert!(lu.factor(5) && lu.solve(&b, 2, &mut x));
        for i in 0..5 {
            for c in 0..2 {
                let back: C64 = (0..5).map(|j| a[i][j] * x[j][c]).sum();
                assert!((back - b[i][c]).norm_sqr() < 1e-24);
            }
        }
        let mut singular = SmallLu::EMPTY;
        assert!(!singular.factor(3));
    }
}
