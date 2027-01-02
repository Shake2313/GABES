//! Segmented 2 x 2 propagation with pump depletion: `depletion_propagation_rows`.
use crate::complex::{C64, ZERO, div, scale};
use crate::sweep;

/// Principal root by the algorithm of NumPy and Numba.
fn sqrt(z: C64) -> C64 {
    let (a, b) = (z.re, z.im);
    if a == 0.0 && b == 0.0 {
        return C64::new(b.abs(), b);
    }
    if !a.is_finite() || !b.is_finite() {
        return z.re.is_nan().then_some(C64::new(a, a)).unwrap_or_else(|| {
            if b.is_infinite() {
                C64::new(b.abs(), b)
            } else if a < 0.0 {
                C64::new((b - b).abs(), a.copysign(b))
            } else {
                C64::new(a, (b - b).copysign(b))
            }
        });
    }
    const LIMIT: f64 = f64::MAX / 2.414213562373095;
    let large = a.abs() >= LIMIT || b.abs() >= LIMIT;
    let (a, b) = if large { (a * 0.25, b * 0.25) } else { (a, b) };
    let root = if a >= 0.0 {
        let t = ((a + a.hypot(b)) * 0.5).sqrt();
        C64::new(t, b / (2.0 * t))
    } else {
        let t = ((-a + a.hypot(b)) * 0.5).sqrt();
        C64::new(b.abs() / (2.0 * t), t.copysign(b))
    };
    if large { scale(root, 2.0) } else { root }
}

fn abs(z: C64) -> f64 {
    z.re.hypot(z.im)
}

/// Larger value; a NaN stays a NaN, as in NumPy.
fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

pub struct Row<'a> {
    matrix: &'a [C64],
    length: f64,
    profile: &'a [f64],
    budget: f64,
    area_ratio: f64,
    dynamic: bool,
    probe: &'a mut f64,
    conjugate: &'a mut f64,
    clipped: &'a mut i64,
}

struct Propagation<'a>(f64, std::marker::PhantomData<&'a ()>);

impl<'a> sweep::Kernel for Propagation<'a> {
    type Work = ();
    type Row = Row<'a>;

    fn work(&self) {}

    #[inline(always)]
    fn row(&self, _: &mut (), row: Row<'a>) {
        let clamp = self.0;
        let limit = |z: C64| C64::new(z.re.max(-clamp).min(clamp), z.im);
        let (mut a0, mut a1, mut log_norm) = (C64::new(1.0, 0.0), ZERO, 0.0);
        let (mut remaining, dz) = (row.budget, row.length / row.profile.len() as f64);
        let (mut probe, mut conjugate) = (1.0, 0.0);
        let m = row.matrix;
        for &profile in row.profile {
            let mut coupling = profile;
            if row.dynamic {
                let fraction = maximum(remaining / maximum(row.budget, 1e-30), 0.0);
                coupling = profile * if fraction > 1.0 { 1.0 } else { fraction }.sqrt();
            }
            let (m01, m10) = (scale(m[1], coupling), scale(m[2], coupling));
            let half = scale(m[0] + m[3], 0.5);
            let (q00, q11) = (m[0] - half, m[3] - half);
            let root = sqrt(-(q00 * q11 - m01 * m10) + ZERO);
            let (c, s) = (limit(scale(root, dz)), limit(scale(half, dz)));
            let (sin, cos) = (c.im.sin(), c.im.cos());
            let sinh = if abs(root) > 1e-30 {
                div(C64::new(cos * c.re.sinh(), sin * c.re.cosh()), root)
            } else {
                C64::new(dz, 0.0)
            };
            let cosh = C64::new(cos * c.re.cosh(), sin * c.re.sinh());
            let r = s.re.exp();
            let exp = C64::new(r * s.im.cos(), r * s.im.sin());
            let (t00, t01) = (exp * (cosh + sinh * q00), exp * sinh * m01);
            let (t10, t11) = (exp * sinh * m10, exp * (cosh + sinh * q11));
            let size = abs(t00).max(abs(t01)).max(abs(t10)).max(abs(t11)).max(1e-300);
            let over = |z: C64, d: f64| C64::new(z.re / d, z.im / d);
            let b0 = over(t00, size) * a0 + over(t01, size) * a1;
            let b1 = over(t10, size) * a0 + over(t11, size) * a1;
            let norm = abs(b0).max(abs(b1)).max(1e-300);
            (a0, a1) = (over(b0, norm), over(b1, norm));
            log_norm += size.ln() + norm.ln();
            let gain = |a: C64| 2.0 * log_norm + 2.0 * abs(a).max(1e-300).ln();
            let (lp, lc) = (gain(a0), gain(a1));
            probe = if abs(a0) == 0.0 { 0.0 } else { lp.min(690.0).exp() };
            conjugate = if abs(a1) == 0.0 { 0.0 } else { lc.min(690.0).exp() };
            if lp > 690.0 || lc > 690.0 {
                *row.clipped = 1;
            }
            let (added, collected) = (maximum(probe - 1.0, 0.0), maximum(conjugate * row.area_ratio, 0.0));
            remaining = maximum(row.budget - added - collected, 0.0);
        }
        (*row.probe, *row.conjugate) = (probe, conjugate);
    }
}

pub struct Inputs<'a> {
    pub matrices: &'a [C64],
    pub lengths: &'a [f64],
    pub profiles: &'a [f64],
    pub budgets: &'a [f64],
    pub area_ratios: &'a [f64],
    pub dynamic: &'a [i64],
    pub clamp: f64,
}

/// Probe and conjugate gain per row; `clipped` marks gains capped at exp(690).
pub fn propagate(
    x: &Inputs, threads: usize, probe: &mut [f64], conjugate: &mut [f64], clipped: &mut [i64],
) -> Result<(), &'static str> {
    let n = x.lengths.len();
    let segments = x.profiles.len().checked_div(n).unwrap_or(0);
    if n > 0 && segments == 0 || x.profiles.len() != n * segments || x.matrices.len() != 4 * n
        || [x.budgets.len(), x.area_ratios.len(), x.dynamic.len()] != [n; 3]
        || [probe.len(), conjugate.len(), clipped.len()] != [n; 3]
    {
        return Err("propagation arrays do not match");
    }
    clipped.fill(0);
    let rows = probe.iter_mut().zip(conjugate).zip(clipped).enumerate().map(|(i, ((probe, conjugate), clipped))| Row {
        matrix: &x.matrices[4 * i..4 * i + 4],
        length: x.lengths[i],
        profile: &x.profiles[i * segments..(i + 1) * segments],
        budget: x.budgets[i],
        area_ratio: x.area_ratios[i],
        dynamic: x.dynamic[i] != 0,
        probe,
        conjugate,
        clipped,
    });
    sweep::share(&Propagation(x.clamp, std::marker::PhantomData), rows, threads);
    Ok(())
}
