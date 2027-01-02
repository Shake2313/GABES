//! Pole-residue Doppler average: the stages around the eigenproblem, which stays in LAPACK.
//! `_pole_schur_rows`, `_pole_residue_rows` and `pole_discrete_mean` of `gabes/kernels.py`.
use crate::complex::{C64, ZERO, scale};
use crate::{lu, sweep};

/// Columns that may be nonzero in each row, or all of them when the plan is empty.
#[derive(Clone, Copy)]
pub struct Columns<'a> {
    pub counts: &'a [i64],
    pub columns: &'a [i64],
}

impl<'a> Columns<'a> {
    fn check(&self, rows: usize, limit: usize) -> bool {
        if self.counts.is_empty() {
            return self.columns.is_empty();
        }
        let width = self.columns.len() / self.counts.len();
        self.counts.len() == rows
            && self.columns.len() == rows * width
            && self.counts.iter().enumerate().all(|(i, &c)| {
                (0..=width as i64).contains(&c)
                    && self.columns[i * width..][..c as usize].iter().all(|&k| (k as usize) < limit)
            })
    }

    #[inline(always)]
    fn each(&self, row: usize, all: usize, mut f: impl FnMut(usize)) {
        if self.counts.is_empty() {
            for k in 0..all {
                f(k);
            }
        } else {
            let width = self.columns.len() / self.counts.len();
            for &k in &self.columns[row * width..][..self.counts[row] as usize] {
                f(k as usize);
            }
        }
    }
}

/// A(t) = x0 + t x1, split in a null space N and the rest R, all stored by rows.
#[derive(Clone, Copy)]
pub struct Affine<'a> {
    pub x0: &'a [f64],
    pub x1: &'a [f64],
}

impl Affine<'_> {
    #[inline(always)]
    fn at(&self, k: usize, t: f64) -> f64 {
        self.x0[k] + t * self.x1[k]
    }
    fn is(&self, len: usize) -> bool {
        self.x0.len() == len && self.x1.len() == len
    }
}

pub struct Schur<'a> {
    pub nn: Affine<'a>,
    pub nr: Affine<'a>,
    pub rn: Affine<'a>,
    pub rr: Affine<'a>,
    pub inverse_shift: &'a [f64],
    pub source_n: &'a [f64],
    pub source_r: &'a [f64],
    pub readout_r: &'a [C64],
    pub readout_n: &'a [C64],
    pub rn_plan: Columns<'a>,
    pub shift_plan: Columns<'a>,
    pub readout_plan: Columns<'a>,
    /// Row sets of N that do not couple to each other; empty for one dense block.
    pub blocks: Columns<'a>,
}

pub struct SchurWork {
    b: Vec<f64>,
    rn: Vec<f64>,
    k: Vec<f64>,
    u: Vec<f64>,
    a: Vec<f64>,
    x: Vec<f64>,
    pivot: Vec<usize>,
}

pub struct SchurRow<'a> {
    t: f64,
    z: &'a mut [f64],
    g: &'a mut [f64],
    c0: &'a mut [C64],
    weff: &'a mut [C64],
    failure: &'a mut i64,
}

impl Schur<'_> {
    fn sizes(&self) -> (usize, usize) {
        (self.source_n.len(), self.source_r.len())
    }

    /// Overwrite b with A_NN^-1 b.
    #[inline(always)]
    fn solve_null(&self, w: &mut SchurWork, t: f64) -> Result<(), lu::Failure> {
        let (n, r) = self.sizes();
        if self.blocks.counts.is_empty() {
            for (k, a) in w.a.iter_mut().enumerate() {
                *a = self.nn.at(k, t);
            }
            lu::factor(&mut w.a, &mut w.pivot)?;
            return lu::solve(&w.a, &w.pivot, &mut w.b);
        }
        let (width, columns) = (self.blocks.columns.len() / self.blocks.counts.len(), r + 1);
        for (block, &count) in self.blocks.counts.iter().enumerate() {
            let m = count as usize;
            let rows = &self.blocks.columns[block * width..][..m];
            for (j, &row) in rows.iter().enumerate() {
                for (k, &col) in rows.iter().enumerate() {
                    w.a[j * m + k] = self.nn.at(row as usize * n + col as usize, t);
                }
                w.x[j * columns..][..columns].copy_from_slice(&w.b[row as usize * columns..][..columns]);
            }
            lu::factor(&mut w.a[..m * m], &mut w.pivot[..m])?;
            lu::solve(&w.a[..m * m], &w.pivot[..m], &mut w.x[..m * columns])?;
            for (j, &row) in rows.iter().enumerate() {
                w.b[row as usize * columns..][..columns].copy_from_slice(&w.x[j * columns..][..columns]);
            }
        }
        Ok(())
    }
}

impl<'a> sweep::Kernel for Schur<'a> {
    type Work = SchurWork;
    type Row = SchurRow<'a>;

    fn work(&self) -> SchurWork {
        let (n, r) = self.sizes();
        SchurWork {
            b: vec![0.0; n * (r + 1)], rn: vec![0.0; r * n], k: vec![0.0; r * r], u: vec![0.0; r],
            a: vec![0.0; n * n], x: vec![0.0; n * (r + 1)], pivot: vec![0; n],
        }
    }

    #[inline(always)]
    fn row(&self, w: &mut SchurWork, out: SchurRow<'a>) {
        let ((n, r), t) = (self.sizes(), out.t);
        let wide = r + 1;
        for a in 0..n {
            for b in 0..r {
                w.b[a * wide + b] = self.nr.at(a * r + b, t);
            }
            w.b[a * wide + r] = self.source_n[a];
        }
        for a in 0..r {
            self.rn_plan.each(a, n, |k| w.rn[a * n + k] = self.rn.at(a * n + k, t));
        }
        if let Err(e) = self.solve_null(w, t) {
            *out.failure = e as i64;
            return;
        }
        // Accumulate along k in the outer loop: the order of each sum is unchanged.
        for a in 0..r {
            let row = &mut w.k[a * r..(a + 1) * r];
            for (b, x) in row.iter_mut().enumerate() {
                *x = self.rr.at(a * r + b, t);
            }
            let mut last = -self.source_r[a];
            self.rn_plan.each(a, n, |k| {
                let (c, line) = (w.rn[a * n + k], &w.b[k * wide..][..wide]);
                for (x, &y) in row.iter_mut().zip(line) {
                    *x -= c * y;
                }
                last += c * line[r];
            });
            w.u[a] = last;
        }
        for a in 0..r {
            let row = &mut out.z[a * r..(a + 1) * r];
            row.fill(0.0);
            let mut last = 0.0;
            self.shift_plan.each(a, r, |k| {
                let c = self.inverse_shift[a * r + k];
                for (x, &y) in row.iter_mut().zip(&w.k[k * r..][..r]) {
                    *x += c * y;
                }
                last += c * w.u[k];
            });
            out.g[a] = last;
        }
        for q in 0..out.c0.len() {
            let row = &mut out.weff[q * r..(q + 1) * r];
            row.copy_from_slice(&self.readout_r[q * r..(q + 1) * r]);
            let mut last = ZERO;
            self.readout_plan.each(q, n, |k| {
                let (c, line) = (self.readout_n[q * n + k], &w.b[k * wide..][..wide]);
                for (x, &y) in row.iter_mut().zip(line) {
                    *x -= scale(c, y);
                }
                last += scale(c, line[r]);
            });
            out.c0[q] = last;
        }
    }
}

/// Z, g, the constant readout and the readout on R per scan point; `failures` gets the LU status.
#[allow(clippy::too_many_arguments)]
pub fn schur(
    system: &Schur, t: &[f64], threads: usize, z: &mut [f64], g: &mut [f64], c0: &mut [C64],
    weff: &mut [C64], failures: &mut [i64],
) -> Result<(), &'static str> {
    let ((n, r), rows) = (system.sizes(), t.len());
    let q = system.readout_r.len().checked_div(r).unwrap_or(0);
    let s = system;
    if r == 0 || q == 0 || !(s.nn.is(n * n) && s.nr.is(n * r) && s.rn.is(r * n) && s.rr.is(r * r))
        || s.inverse_shift.len() != r * r || s.readout_r.len() != q * r || s.readout_n.len() != q * n
        || !(s.rn_plan.check(r, n) && s.shift_plan.check(r, r) && s.readout_plan.check(q, n))
        || !s.blocks.check(s.blocks.counts.len(), n)
        || s.blocks.counts.iter().any(|&c| c as usize > n)
        || [z.len(), g.len(), c0.len(), weff.len(), failures.len()] != [rows * r * r, rows * r, rows * q, rows * q * r, rows]
    {
        return Err("Schur arrays do not match");
    }
    failures.fill(0);
    let items = t.iter().zip(z.chunks_mut(r * r)).zip(g.chunks_mut(r)).zip(c0.chunks_mut(q))
        .zip(weff.chunks_mut(q * r)).zip(failures)
        .map(|(((((&t, z), g), c0), weff), failure)| SchurRow { t, z, g, c0, weff, failure });
    sweep::share(system, items, threads);
    Ok(())
}

pub struct ResidueRow<'a> {
    vectors: &'a [C64],
    g: &'a [C64],
    weff: &'a [C64],
    out: &'a mut [C64],
    failure: &'a mut i64,
}

/// Number of poles. The lifetime is that of the rows.
struct Residues<'a>(usize, std::marker::PhantomData<&'a ()>);

impl<'a> sweep::Kernel for Residues<'a> {
    type Work = (Vec<C64>, Vec<C64>, Vec<usize>);
    type Row = ResidueRow<'a>;

    fn work(&self) -> Self::Work {
        (vec![ZERO; self.0 * self.0], vec![ZERO; self.0], vec![0; self.0])
    }

    #[inline(always)]
    fn row(&self, (a, x, pivot): &mut Self::Work, row: ResidueRow<'a>) {
        let r = self.0;
        a.copy_from_slice(row.vectors);
        x.copy_from_slice(row.g);
        if let Err(e) = lu::factor(a, pivot).and_then(|()| lu::solve(a, pivot, x)) {
            *row.failure = e as i64;
            return;
        }
        for (out, w) in row.out.chunks_mut(r).zip(row.weff.chunks(r)) {
            out.fill(ZERO);
            for (&w, v) in w.iter().zip(row.vectors.chunks(r)) {
                for (o, &v) in out.iter_mut().zip(v) {
                    *o += w * v;
                }
            }
            for (o, &x) in out.iter_mut().zip(x.iter()) {
                *o *= x;
            }
        }
    }
}

/// (weff V)_k (V^-1 g)_k per row.
pub fn residues(
    vectors: &[C64], g: &[C64], weff: &[C64], threads: usize, out: &mut [C64], failures: &mut [i64],
) -> Result<(), &'static str> {
    let rows = failures.len();
    let r = g.len().checked_div(rows).unwrap_or(0);
    let q = weff.len().checked_div(rows * r).unwrap_or(0);
    if r == 0 || q == 0 || g.len() != rows * r || vectors.len() != rows * r * r
        || weff.len() != rows * q * r || out.len() != weff.len()
    {
        return Err("residue arrays do not match");
    }
    failures.fill(0);
    let items = vectors.chunks(r * r).zip(g.chunks(r)).zip(weff.chunks(q * r)).zip(out.chunks_mut(q * r)).zip(failures)
        .map(|((((vectors, g), weff), out), failure)| ResidueRow { vectors, g, weff, out, failure });
    sweep::share(&Residues(r, std::marker::PhantomData), items, threads);
    Ok(())
}

struct Mean<'a> {
    nodes: &'a [f64],
    weights: &'a [f64],
    total: f64,
}

impl<'a> sweep::Kernel for Mean<'a> {
    type Work = ();
    type Row = (&'a [C64], &'a [C64], &'a [C64], &'a mut [C64]);

    fn work(&self) {}

    #[inline(always)]
    fn row(&self, _: &mut (), (poles, residues, constant, out): Self::Row) {
        for (q, out) in out.iter_mut().enumerate() {
            *out = scale(constant[q], self.total);
        }
        for (k, pole) in poles.iter().enumerate() {
            let (mut re, mut im) = (0.0, 0.0);
            for (&node, &weight) in self.nodes.iter().zip(self.weights) {
                let d = pole.re - node;
                let s = weight / (d * d + pole.im * pole.im);
                re += d * s;
                im -= pole.im * s;
            }
            for (q, out) in out.iter_mut().enumerate() {
                *out -= residues[q * poles.len() + k] * C64::new(re, im);
            }
        }
    }
}

/// Weighted mean over velocities of c0 - sum_k res_k / (pole_k - node).
#[allow(clippy::too_many_arguments)]
pub fn mean(
    poles: &[C64], residues: &[C64], constant: &[C64], nodes: &[f64], weights: &[f64], readouts: usize,
    threads: usize, out: &mut [C64],
) -> Result<(), &'static str> {
    let rows = constant.len().checked_div(readouts).unwrap_or(0);
    let r = poles.len().checked_div(rows).unwrap_or(0);
    if r == 0 || constant.len() != rows * readouts || poles.len() != rows * r
        || residues.len() != rows * readouts * r || nodes.len() != weights.len() || out.len() != constant.len()
    {
        return Err("pole arrays do not match");
    }
    let kernel = Mean { nodes, weights, total: weights.iter().fold(0.0, |a, w| a + w) };
    let items = poles.chunks(r).zip(residues.chunks(readouts * r)).zip(constant.chunks(readouts)).zip(out.chunks_mut(readouts))
        .map(|(((p, x), c), o)| (p, x, c, o));
    sweep::share(&kernel, items, threads);
    Ok(())
}
