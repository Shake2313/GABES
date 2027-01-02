//! Pump steady state of the 24-level atom: optical pairs eliminated, then a real dense solve.
//! `solve_mirror_pump_eliminated` of `gabes/_fwm_zeeman_optical.py`.
use crate::{lu, sweep};

pub struct Atom<'a> {
    pub retained: &'a [f64],
    pub from_optical: &'a [f64],
    pub to_optical: &'a [f64],
    /// 2 x 2 blocks o0 - detuning od.
    pub optical: &'a [[f64; 4]],
    pub optical_doppler: &'a [[f64; 4]],
    pub trace: &'a [f64],
    pub retained_columns: &'a [i64],
    pub optical_columns: &'a [i64],
}

pub struct Work {
    w: Vec<f64>,
    schur: Vec<f64>,
    x: Vec<f64>,
    pivot: Vec<usize>,
}

impl Atom<'_> {
    fn sizes(&self) -> (usize, usize) {
        (self.retained_columns.len(), self.optical_columns.len())
    }

    #[inline(always)]
    fn solve(&self, m: &mut Work, d: f64, state: &mut [f64]) -> Option<()> {
        let (nr, no) = self.sizes();
        for (b, (o, od)) in self.optical.iter().zip(self.optical_doppler).enumerate() {
            let a: [f64; 4] = std::array::from_fn(|k| o[k] - d * od[k]);
            let det = a[0] * a[3] - a[1] * a[2];
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let inverse = 1.0 / det;
            for j in 0..nr {
                let (c0, c1) = (self.to_optical[2 * b * nr + j], self.to_optical[(2 * b + 1) * nr + j]);
                m.w[2 * b * nr + j] = (a[3] * c0 - a[1] * c1) * inverse;
                m.w[(2 * b + 1) * nr + j] = (-a[2] * c0 + a[0] * c1) * inverse;
            }
        }
        for i in 0..nr {
            let row = &mut m.schur[i * nr..(i + 1) * nr];
            row.fill(0.0);
            for k in 0..no {
                let c = self.from_optical[i * no + k];
                for (x, &w) in row.iter_mut().zip(&m.w[k * nr..][..nr]) {
                    *x += c * w;
                }
            }
            for (x, &r) in row.iter_mut().zip(&self.retained[i * nr..]) {
                *x = r - *x;
            }
        }
        m.schur[..nr].copy_from_slice(self.trace);
        m.x.fill(0.0);
        m.x[0] = 1.0;
        for (row, x) in m.schur.chunks_exact_mut(nr).zip(&mut m.x) {
            let mut largest = 0.0;
            for v in row.iter() {
                if v.abs() > largest {
                    largest = v.abs();
                }
            }
            if !f64::is_finite(largest) || largest == 0.0 {
                return None;
            }
            let inverse = 1.0 / largest;
            for v in row {
                *v *= inverse;
            }
            *x *= inverse;
        }
        lu::factor(&mut m.schur, &mut m.pivot).ok()?;
        lu::solve(&m.schur, &m.pivot, &mut m.x).ok()?;
        for (&column, &x) in self.retained_columns.iter().zip(&m.x) {
            state[column as usize] = x;
        }
        for (o, &column) in self.optical_columns.iter().enumerate() {
            let mut sum = 0.0;
            for (&w, &x) in m.w[o * nr..].iter().zip(&m.x) {
                sum += w * x;
            }
            state[column as usize] = -sum;
        }
        Some(())
    }
}

struct Pump<'a>(&'a Atom<'a>);

impl<'a> sweep::Kernel for Pump<'a> {
    type Work = Work;
    type Row = (f64, &'a mut [f64], &'a mut i64);

    fn work(&self) -> Work {
        let (nr, no) = self.0.sizes();
        Work { w: vec![0.0; no * nr], schur: vec![0.0; nr * nr], x: vec![0.0; nr], pivot: vec![0; nr] }
    }

    #[inline(always)]
    fn row(&self, work: &mut Work, (d, state, bad): Self::Row) {
        *bad = self.0.solve(work, d, state).is_none() as i64;
    }
}

/// States per velocity; `bad` is 1 where the caller must use the dense solver.
pub fn states(
    atom: &Atom, detunings: &[f64], threads: usize, out: &mut [f64], bad: &mut [i64],
) -> Result<(), &'static str> {
    let (nr, no) = atom.sizes();
    let n = nr + no;
    if nr == 0 || atom.retained.len() != nr * nr || atom.from_optical.len() != nr * no
        || atom.to_optical.len() != no * nr || [2 * atom.optical.len(), 2 * atom.optical_doppler.len()] != [no; 2]
        || atom.trace.len() != nr || out.len() != n * detunings.len() || bad.len() != detunings.len()
        || atom.retained_columns.iter().chain(atom.optical_columns).any(|&c| c as usize >= n)
    {
        return Err("pump arrays do not match");
    }
    out.fill(0.0);
    let rows = detunings.iter().copied().zip(out.chunks_mut(n)).zip(bad).map(|((d, s), b)| (d, s, b));
    sweep::share(&Pump(atom), rows, threads);
    Ok(())
}
