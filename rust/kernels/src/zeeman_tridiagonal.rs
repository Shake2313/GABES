//! Weak-probe response of the 24-level atom: block-tridiagonal elimination, one row per frequency.
//!
//! Same steps, order and rounding as `_solve_tridiag_sweep` in `gabes/_fwm_zeeman_optical.py`.
//! Blocks follow the magnetic number m; each block holds ground then excited coherences.
use crate::complex::{C64, ZERO, div, scale};
use crate::small_lu::{Block, MAX, SmallLu};
use crate::sweep;

/// Sparse rows: entries `ptr[i]..ptr[i + 1]` belong to row i.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub ptr: &'a [i64],
    pub col: &'a [i64],
    pub val: &'a [C64],
}

impl<'a> Rows<'a> {
    fn check(&self, rows: usize, columns: usize) -> bool {
        self.ptr.len() == rows + 1
            && self.ptr[0] == 0
            && self.ptr.windows(2).all(|w| w[0] <= w[1])
            && self.ptr[rows] as usize == self.col.len()
            && self.col.len() == self.val.len()
            && self.col.iter().all(|&c| (c as usize) < columns)
    }

    #[inline(always)]
    fn row(&self, i: usize) -> impl Iterator<Item = (usize, C64)> + 'a {
        let range = self.ptr[i] as usize..self.ptr[i + 1] as usize;
        self.col[range.clone()].iter().map(|&c| c as usize).zip(self.val[range].iter().copied())
    }
}

/// The atom: fixed during a sweep. Couplings between m-blocks are 4 x 4, row-major.
#[derive(Clone, Copy)]
pub struct Atom<'a> {
    pub starts: &'a [i64],
    pub sizes: &'a [i64],
    pub diagonal: &'a [C64],
    pub lower: &'a [C64],
    pub upper: &'a [C64],
    pub schur_block: &'a [i64],
    pub schur_row: &'a [i64],
    pub schur_col: &'a [i64],
    pub schur_optical: &'a [i64],
    pub schur_value: &'a [C64],
    pub to_retained: Rows<'a>,
    pub to_optical: Rows<'a>,
    pub retained: Rows<'a>,
    pub retained_diagonal: &'a [C64],
    pub optical: &'a [C64],
    pub optical_doppler: &'a [C64],
    pub readout: &'a [C64],
    pub off_diagonal_norm_sq: f64,
}

/// One entry per velocity. The right-hand sides hold two columns per state.
#[derive(Clone, Copy)]
pub struct Velocities<'a> {
    pub rhs_retained: &'a [C64],
    pub rhs_optical: &'a [C64],
    pub drive_norms: &'a [f64],
    pub detuning: &'a [f64],
    pub frequency_scale: &'a [f64],
    pub weights: &'a [f64],
}

pub type Chi = [C64; 4];

struct Work {
    lu: Vec<SmallLu>,
    upper: Vec<[[C64; 4]; MAX]>,
    rhs: Vec<[[C64; 2]; MAX]>,
    x: Vec<[C64; 2]>,
    y: Vec<[C64; 2]>,
    inverse: Vec<C64>,
    driven: Vec<[C64; 2]>,
}

fn check(a: &Atom, v: &Velocities) -> Result<(), &'static str> {
    let (nb, n, no, nv) =
        (a.sizes.len(), a.retained_diagonal.len(), a.optical.len(), v.detuning.len());
    let blocks = nb > 0
        && a.starts.len() == nb + 1
        && a.starts[0] == 0
        && a.starts[nb] as usize == n
        && (0..nb).all(|b| {
            a.sizes[b] == a.starts[b + 1] - a.starts[b]
                && (0..=MAX as i64).contains(&a.sizes[b])
                && a.sizes[b] % 2 == 0
        })
        && a.diagonal.len() == nb * MAX * MAX
        && a.lower.len() == (nb - 1) * 16
        && a.upper.len() == (nb - 1) * 16;
    if !blocks {
        return Err("m-blocks do not match");
    }
    let ns = a.schur_value.len();
    let below = |x: &[i64], limit: usize| x.len() == ns && x.iter().all(|&i| (i as usize) < limit);
    if !(below(a.schur_block, nb)
        && below(a.schur_row, MAX)
        && below(a.schur_col, MAX)
        && below(a.schur_optical, no)
        && a.to_retained.check(n, no)
        && a.to_optical.check(no, n)
        && a.retained.check(n, n)
        && a.optical_doppler.len() == no
        && a.readout.len() == 2 * no)
    {
        return Err("couplings do not match");
    }
    if !(v.rhs_retained.len() == nv * n * 2
        && v.rhs_optical.len() == nv * no * 2
        && [v.drive_norms, v.frequency_scale, v.weights].iter().all(|x| x.len() == nv))
    {
        return Err("velocity arrays do not match");
    }
    Ok(())
}

#[inline(always)]
fn norm_sq(z: C64) -> f64 {
    z.re * z.re + z.im * z.im
}

/// Averaged chi and the largest relative residual at one frequency. None: an elimination failed.
#[inline(always)]
fn row(a: &Atom, vel: &Velocities, w: &mut Work, f: f64, raw: Option<&mut [Chi]>) -> Option<(Chi, f64)> {
    let (nb, n, no) = (a.sizes.len(), a.retained_diagonal.len(), a.optical.len());
    let (mut average, mut worst) = ([ZERO; 4], 0.0);
    let mut raw = raw;
    for v in 0..vel.detuning.len() {
        let shift = C64::new(0.0, f * vel.frequency_scale[v]);
        let d = vel.detuning[v];
        let rhs_r = vel.rhs_retained[v * n * 2..(v + 1) * n * 2].as_chunks::<2>().0;
        let rhs_o = vel.rhs_optical[v * no * 2..(v + 1) * no * 2].as_chunks::<2>().0;

        let mut optical_norm_sq = 0.0;
        for o in 0..no {
            let od = a.optical[o] - scale(a.optical_doppler[o], d) + shift;
            optical_norm_sq += norm_sq(od);
            if od == ZERO {
                return None;
            }
            let inverse = div(C64::new(1.0, 0.0), od);
            w.inverse[o] = inverse;
            w.driven[o] = [inverse * rhs_o[o][0], inverse * rhs_o[o][1]];
        }

        for (b, source) in a.diagonal.as_chunks::<64>().0.iter().enumerate() {
            let block: &mut Block = &mut w.lu[b].a;
            block.as_flattened_mut().copy_from_slice(source);
            for (i, line) in block.iter_mut().enumerate() {
                line[i] += shift;
            }
        }
        for k in 0..a.schur_value.len() {
            w.lu[a.schur_block[k] as usize].a[a.schur_row[k] as usize][a.schur_col[k] as usize] -=
                a.schur_value[k] * w.inverse[a.schur_optical[k] as usize];
        }

        for b in 0..nb {
            let start = a.starts[b] as usize;
            for i in 0..a.sizes[b] as usize {
                let mut r = rhs_r[start + i];
                for (c, value) in a.to_retained.row(start + i) {
                    r[0] -= value * w.driven[c][0];
                    r[1] -= value * w.driven[c][1];
                }
                w.rhs[b][i] = r;
            }
        }

        // Forward elimination: only excited-to-ground corners couple neighbouring blocks.
        for b in 0..nb {
            let size = a.sizes[b] as usize;
            let half = size / 2;
            if !w.lu[b].factor(size) {
                return None;
            }
            let mut solved = [[ZERO; 2]; MAX];
            if !w.lu[b].solve(&w.rhs[b], 2, &mut solved) {
                return None;
            }
            w.rhs[b] = solved;
            if b + 1 == nb {
                break;
            }
            let next = a.sizes[b + 1] as usize / 2;
            let upper = a.upper[16 * b..16 * (b + 1)].as_chunks::<4>().0;
            let lower = a.lower[16 * b..16 * (b + 1)].as_chunks::<4>().0;
            let mut corner = [[ZERO; 4]; MAX];
            corner[..half].copy_from_slice(&upper[..half]);
            if !w.lu[b].solve(&corner, next, &mut w.upper[b]) {
                return None;
            }
            for i in 0..next {
                let (mut block, mut r) = ([ZERO; 4], [ZERO; 2]);
                for k in 0..half {
                    let l = lower[i][k];
                    for j in 0..next {
                        block[j] += l * w.upper[b][half + k][j];
                    }
                    r[0] += l * solved[half + k][0];
                    r[1] += l * solved[half + k][1];
                }
                for j in 0..next {
                    w.lu[b + 1].a[i][next + j] -= block[j];
                }
                w.rhs[b + 1][i][0] -= r[0];
                w.rhs[b + 1][i][1] -= r[1];
            }
        }
        for b in (0..nb).rev() {
            let start = a.starts[b] as usize;
            for i in 0..a.sizes[b] as usize {
                let mut r = w.rhs[b][i];
                if b + 1 < nb {
                    let next = a.sizes[b + 1] as usize / 2;
                    let from = a.starts[b + 1] as usize + next;
                    for j in 0..next {
                        let u = w.upper[b][i][j];
                        r[0] -= u * w.x[from + j][0];
                        r[1] -= u * w.x[from + j][1];
                    }
                }
                w.x[start + i] = r;
            }
        }

        // Optical states, readout and the backward error in the original equations.
        let (mut chi, mut solution_sq, mut defect_sq) = ([ZERO; 4], 0.0, 0.0);
        for o in 0..no {
            let mut m = [ZERO; 2];
            for (c, value) in a.to_optical.row(o) {
                m[0] += value * w.x[c][0];
                m[1] += value * w.x[c][1];
            }
            let y = [
                w.driven[o][0] - w.inverse[o] * m[0],
                w.driven[o][1] - w.inverse[o] * m[1],
            ];
            w.y[o] = y;
            solution_sq += y[0].re * y[0].re + y[0].im * y[0].im
                + y[1].re * y[1].re + y[1].im * y[1].im;
            let (r0, r1) = (a.readout[o], a.readout[no + o]);
            chi[0] += r0 * y[0];
            chi[1] += r0 * y[1];
            chi[2] += r1 * y[0];
            chi[3] += r1 * y[1];
            let od = a.optical[o] - scale(a.optical_doppler[o], d) + shift;
            let e = [m[0] + od * y[0] - rhs_o[o][0], m[1] + od * y[1] - rhs_o[o][1]];
            defect_sq += e[0].re * e[0].re + e[0].im * e[0].im
                + e[1].re * e[1].re + e[1].im * e[1].im;
        }
        for (k, c) in chi.iter_mut().enumerate() {
            *c = scale(*c, 2.0);
            average[k] += scale(*c, vel.weights[v]);
        }
        if let Some(raw) = raw.as_deref_mut() {
            raw[v] = chi;
        }

        let mut matrix_sq = a.off_diagonal_norm_sq + optical_norm_sq;
        for g in 0..n {
            let x = w.x[g];
            solution_sq += x[0].re * x[0].re + x[0].im * x[0].im
                + x[1].re * x[1].re + x[1].im * x[1].im;
            matrix_sq += norm_sq(a.retained_diagonal[g] + shift);
            let mut e = [shift * x[0] - rhs_r[g][0], shift * x[1] - rhs_r[g][1]];
            for (c, value) in a.retained.row(g) {
                e[0] += value * w.x[c][0];
                e[1] += value * w.x[c][1];
            }
            for (c, value) in a.to_retained.row(g) {
                e[0] += value * w.y[c][0];
                e[1] += value * w.y[c][1];
            }
            defect_sq += e[0].re * e[0].re + e[0].im * e[0].im
                + e[1].re * e[1].re + e[1].im * e[1].im;
        }
        let size = (matrix_sq.sqrt() * solution_sq.sqrt() + vel.drive_norms[v]).max(1e-300);
        let residual = defect_sq.sqrt() / size;
        if !residual.is_finite() {
            return None;
        }
        if residual > worst {
            worst = residual;
        }
    }
    Some((average, worst))
}

/// The same code compiled for wider registers. No fused operations, so no bit changes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn row_avx2(a: &Atom, v: &Velocities, w: &mut Work, f: f64, raw: Option<&mut [Chi]>) -> Option<(Chi, f64)> {
    row(a, v, w, f, raw)
}

/// Averaged chi and residual per frequency; `raw` gets every velocity when it is not empty.
/// A failed row has residual 1, as in the Numba kernel; the caller then uses the dense solver.
pub fn sweep(
    a: &Atom, v: &Velocities, frequencies: &[f64], threads: usize,
    average: &mut [Chi], residual: &mut [f64], raw: &mut [Chi],
) -> Result<(), &'static str> {
    check(a, v)?;
    let (count, nv) = (frequencies.len(), v.detuning.len());
    if average.len() != count || residual.len() != count || !(raw.is_empty() || raw.len() == count * nv) {
        return Err("output arrays do not match");
    }
    let (nb, n, no) = (a.sizes.len(), a.retained_diagonal.len(), a.optical.len());
    #[cfg(target_arch = "x86_64")]
    let wide = std::arch::is_x86_feature_detected!("avx2");
    let mut raws = raw.chunks_mut(nv.max(1));
    let rows = frequencies.iter().zip(average).zip(residual).map(|((&f, avg), res)| (f, avg, res, raws.next()));
    sweep::share(
        rows, count, threads,
        || Work {
            lu: vec![SmallLu::EMPTY; nb],
            upper: vec![[[ZERO; 4]; MAX]; nb],
            rhs: vec![[[ZERO; 2]; MAX]; nb],
            x: vec![[ZERO; 2]; n],
            y: vec![[ZERO; 2]; no],
            inverse: vec![ZERO; no],
            driven: vec![[ZERO; 2]; no],
        },
        |w, (f, avg, res, raw)| {
            #[cfg(target_arch = "x86_64")]
            let out = if wide {
                // SAFETY: AVX2 was detected on this processor.
                unsafe { row_avx2(a, v, w, f, raw) }
            } else {
                row(a, v, w, f, raw)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let out = row(a, v, w, f, raw);
            (*avg, *res) = out.unwrap_or(([ZERO; 4], 1.0));
        },
    );
    Ok(())
}
