//! Finite-Floquet response on a detuning x velocity grid: `_floquet_chi_grid_hermitian`.
use crate::complex::{C64, ZERO, scale};
use crate::{lu, sweep};

/// Real generators in the Hermitian basis; `coupling` raises the harmonic by one.
pub struct Atom<'a> {
    pub base: &'a [f64],
    pub per_detuning: &'a [f64],
    pub per_velocity: &'a [f64],
    pub coupling: &'a [C64],
    pub beat: f64,
    pub branch: f64,
    pub readout_probe: &'a [C64],
    pub readout_conjugate: &'a [C64],
    pub levels: usize,
    pub harmonics: usize,
}

struct Grid<'a> {
    atom: &'a Atom<'a>,
    shifts: &'a [f64],
}

pub struct Work {
    l: Vec<f64>,
    a: Vec<C64>,
    r: Vec<C64>,
    x: Vec<C64>,
    effective: Vec<f64>,
    state: Vec<f64>,
    pivot: Vec<usize>,
}

impl<'a> sweep::Kernel for Grid<'a> {
    type Work = Work;
    type Row = (f64, &'a mut [C64], &'a mut [C64], &'a mut [i64]);

    fn work(&self) -> Work {
        let m = self.atom.levels * self.atom.levels;
        Work {
            l: vec![0.0; m * m], a: vec![ZERO; m * m], r: vec![ZERO; m * m], x: vec![ZERO; m * m],
            effective: vec![0.0; m * m], state: vec![0.0; m], pivot: vec![0; m],
        }
    }

    #[inline(always)]
    fn row(&self, w: &mut Work, (delta, probe, conjugate, failure): Self::Row) {
        let at = self.atom;
        let m = at.levels * at.levels;
        let beat = at.beat + at.branch * delta;
        for (j, &shift) in self.shifts.iter().enumerate() {
            for k in 0..m * m {
                w.l[k] = at.base[k] + delta * at.per_detuning[k] - shift * at.per_velocity[k];
            }
            // Only the positive chain: the negative one is its conjugate (docs/ultra_performance.md).
            for harmonic in (1..=at.harmonics).rev() {
                for r in 0..m {
                    let row = &mut w.a[r * m..(r + 1) * m];
                    for (x, &l) in row.iter_mut().zip(&w.l[r * m..]) {
                        *x = C64::new(l, 0.0);
                    }
                    row[r].im += harmonic as f64 * beat;
                    if harmonic < at.harmonics {
                        for k in 0..m {
                            let c = at.coupling[r * m + k].conj();
                            for (x, &y) in row.iter_mut().zip(&w.r[k * m..(k + 1) * m]) {
                                *x += c * y;
                            }
                        }
                    }
                }
                w.x.copy_from_slice(at.coupling);
                if let Err(e) = lu::factor(&mut w.a, &mut w.pivot).and_then(|()| lu::solve(&w.a, &w.pivot, &mut w.x)) {
                    failure.copy_from_slice(&[e as i64, j as i64, harmonic as i64]);
                    return;
                }
                for (r, &x) in w.r.iter_mut().zip(&w.x) {
                    *r = -x;
                }
            }

            // L + 2 Re(C- R1), with the trace condition in row 0.
            for r in 0..m {
                let row = &mut w.effective[r * m..(r + 1) * m];
                row.fill(0.0);
                for k in 0..m {
                    let c = at.coupling[r * m + k];
                    for (x, y) in row.iter_mut().zip(&w.r[k * m..(k + 1) * m]) {
                        *x += c.re * y.re + c.im * y.im;
                    }
                }
                for (x, &l) in row.iter_mut().zip(&w.l[r * m..]) {
                    *x = l + 2.0 * *x;
                }
            }
            w.effective[..at.levels].fill(1.0);
            w.effective[at.levels..m].fill(0.0);
            w.state.fill(0.0);
            w.state[0] = 1.0;
            if let Err(e) = lu::factor(&mut w.effective, &mut w.pivot)
                .and_then(|()| lu::solve(&w.effective, &w.pivot, &mut w.state))
            {
                failure.copy_from_slice(&[e as i64, j as i64, 0]);
                return;
            }

            let (mut p, mut c) = (ZERO, ZERO);
            for r in 0..m {
                p += scale(at.readout_probe[r], w.state[r]);
                let mut first = ZERO;
                for (&x, &s) in w.r[r * m..(r + 1) * m].iter().zip(&w.state) {
                    first += scale(x, s);
                }
                c += at.readout_conjugate[r] * first;
            }
            (probe[j], conjugate[j]) = (p, c);
        }
    }
}

/// `failures` gets (status, velocity index, harmonic) per detuning; status 0 is success.
pub fn grid(
    atom: &Atom, detunings: &[f64], shifts: &[f64], threads: usize,
    probe: &mut [C64], conjugate: &mut [C64], failures: &mut [i64],
) -> Result<(), &'static str> {
    let (m, n) = (atom.levels * atom.levels, detunings.len() * shifts.len());
    let square = [atom.base.len(), atom.per_detuning.len(), atom.per_velocity.len(), atom.coupling.len()];
    if m == 0 || atom.harmonics == 0 || shifts.is_empty() || square != [m * m; 4]
        || [atom.readout_probe.len(), atom.readout_conjugate.len()] != [m; 2]
        || [probe.len(), conjugate.len()] != [n; 2] || failures.len() != 3 * detunings.len()
    {
        return Err("Floquet arrays do not match");
    }
    failures.fill(0);
    let rows = detunings.iter().copied().zip(probe.chunks_mut(shifts.len()))
        .zip(conjugate.chunks_mut(shifts.len())).zip(failures.chunks_mut(3))
        .map(|(((d, p), c), f)| (d, p, c, f));
    sweep::share(&Grid { atom, shifts }, rows, threads);
    Ok(())
}
