//! LU with partial pivoting for real or complex square matrices, stored by rows.
//! Replaces `_lu_factor`, `_lu_factor_real` and `_lu_solve` of `gabes/kernels.py`.
use crate::scalar::Scalar;

/// Why an elimination stopped; the numbers are those of `kernels._LU_*`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    Singular = 1,
    NonFinite = 2,
}

/// Factor the n x n matrix `a` in place. `pivot` has n entries.
#[inline(always)]
pub fn factor<T: Scalar>(a: &mut [T], pivot: &mut [usize]) -> Result<(), Failure> {
    let n = pivot.len();
    assert_eq!(a.len(), n * n);
    for k in 0..n {
        let (mut p, mut largest) = (k, a[k * n + k].size());
        for i in k + 1..n {
            let size = a[i * n + k].size();
            if size > largest {
                largest = size;
                p = i;
            }
        }
        pivot[k] = p;
        let (above, below) = a.split_at_mut((k + 1) * n);
        let top = &mut above[k * n..];
        if p != k {
            top.swap_with_slice(&mut below[(p - k - 1) * n..(p - k) * n]);
        }
        if !top[k].finite() {
            return Err(Failure::NonFinite);
        }
        if top[k] == T::ZERO {
            return Err(Failure::Singular);
        }
        let inverse = top[k].inverse();
        for row in below.chunks_exact_mut(n) {
            let l = row[k] * inverse;
            row[k] = l;
            for (x, &u) in row[k + 1..].iter_mut().zip(&top[k + 1..]) {
                *x -= l * u;
            }
        }
    }
    Ok(())
}

/// Solve for every column of `b` in place, with the factors of `factor`.
#[inline(always)]
pub fn solve<T: Scalar>(a: &[T], pivot: &[usize], b: &mut [T]) -> Result<(), Failure> {
    let n = pivot.len();
    if n == 0 {
        return Ok(());
    }
    let columns = b.len() / n;
    assert!(a.len() == n * n && b.len() == n * columns);
    for (k, &p) in pivot.iter().enumerate() {
        if p != k {
            for j in 0..columns {
                b.swap(k * columns + j, p * columns + j);
            }
        }
    }
    for i in 1..n {
        let (known, rest) = b.split_at_mut(i * columns);
        let row = &mut rest[..columns];
        for (&l, x) in a[i * n..i * n + i].iter().zip(known.chunks_exact(columns)) {
            for (y, &x) in row.iter_mut().zip(x) {
                *y -= l * x;
            }
        }
    }
    for i in (0..n).rev() {
        let (rest, known) = b.split_at_mut((i + 1) * columns);
        let row = &mut rest[i * columns..];
        for (&u, x) in a[i * n + i + 1..(i + 1) * n].iter().zip(known.chunks_exact(columns)) {
            for (y, &x) in row.iter_mut().zip(x) {
                *y -= u * x;
            }
        }
        let inverse = a[i * n + i].inverse();
        for y in row {
            *y *= inverse;
            if !y.finite() {
                return Err(Failure::NonFinite);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::C64;

    fn round_trip<T: Scalar + std::fmt::Debug>(make: impl Fn(f64, f64) -> T) {
        let (n, columns) = (6, 3);
        let mut a: Vec<T> = (0..n * n).map(|k| make(((3 * k * k + 5 * k + 1) % 17) as f64 - 6.0, (k % 5) as f64 - 2.0)).collect();
        a[0] = T::ZERO; // needs a row exchange
        let b: Vec<T> = (0..n * columns).map(|k| make(k as f64, 1.0)).collect();
        let (mut lu, mut x, mut pivot) = (a.clone(), b.clone(), vec![0; n]);
        factor(&mut lu, &mut pivot).unwrap();
        solve(&lu, &pivot, &mut x).unwrap();
        for i in 0..n {
            for c in 0..columns {
                let mut left = -b[i * columns + c];
                for j in 0..n {
                    left += a[i * n + j] * x[j * columns + c];
                }
                assert!(left.size() < 1e-10, "{left:?}");
            }
        }
    }

    #[test]
    fn real_and_complex_systems_are_solved_by_the_same_code() {
        round_trip(|re, _| re);
        round_trip(C64::new);
    }

    #[test]
    fn a_singular_and_a_non_finite_matrix_are_told_apart() {
        assert_eq!(factor(&mut [1.0, 2.0, 2.0, 4.0], &mut [0; 2]), Err(Failure::Singular));
        assert_eq!(factor(&mut [f64::NAN, 2.0, 2.0, 4.0], &mut [0; 2]), Err(Failure::NonFinite));
    }
}
