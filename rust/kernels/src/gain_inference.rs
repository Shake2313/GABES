//! Effective uniform medium from a gain pair: `_infer_batch_nb` of `gabes/fwm_experiment_noise.py`.
const MIN_GAIN: f64 = 1e-24;
const MAX_LOG_DETERMINANT: f64 = 300.0;

fn uniform_gains(squeeze: f64, log_determinant: f64, probe_loss: bool) -> (f64, f64) {
    let half = 0.5 * log_determinant;
    let radius = squeeze.hypot(half);
    if radius == 0.0 {
        return (1.0, 0.0);
    }
    let (positive, negative) = ((-half + radius).exp(), (-half - radius).exp());
    let large = 0.5 * (1.0 + half / radius);
    let small = 0.5 * squeeze * squeeze / (radius * (radius + half));
    let probe = if probe_loss { positive * small + negative * large } else { positive * large + negative * small };
    let conjugate = (positive - negative) * squeeze / (2.0 * radius);
    (probe * probe, conjugate * conjugate)
}

/// Logarithm of a 2 x 2 transfer matrix: probe diagonal, mixing, conjugate diagonal.
fn log_transfer(u: f64, v: f64, log_determinant: f64) -> (f64, f64, f64) {
    let w = ((-log_determinant).exp() + v * v) / u;
    let radius = (u - w).hypot(2.0 * v);
    if radius == 0.0 {
        return (u.ln(), 0.0, w.ln());
    }
    let log_large = (0.5 * (u + w + radius)).ln();
    let log_small = -log_determinant - log_large;
    let (plus, minus) = if u >= w {
        (0.5 * (1.0 + (u - w) / radius), 2.0 * v * v / (radius * (radius + u - w)))
    } else {
        (2.0 * v * v / (radius * (radius + w - u)), 0.5 * (1.0 + (w - u) / radius))
    };
    (plus * log_large + minus * log_small, (log_large - log_small) * v / radius, minus * log_large + plus * log_small)
}

/// Brent's root finder in the steps of `scipy.optimize.brentq`.
fn brent(f: impl Fn(f64) -> f64, (mut xpre, mut fpre): (f64, f64), (mut xcur, mut fcur): (f64, f64), xtol: f64) -> f64 {
    if fpre == 0.0 {
        return xpre;
    }
    if fcur == 0.0 {
        return xcur;
    }
    let (mut xblk, mut fblk, mut spre, mut scur) = (xpre, fpre, 0.0, 0.0);
    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && (fpre < 0.0) != (fcur < 0.0) {
            (xblk, fblk) = (xpre, fpre);
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            (xpre, xcur, xblk) = (xcur, xblk, xcur);
            (fpre, fcur, fblk) = (fcur, fblk, fcur);
        }
        let delta = (xtol + 4.0 * f64::EPSILON * xcur.abs()) * 0.5;
        let bisect: f64 = (xblk - xcur) * 0.5;
        if fcur == 0.0 || bisect.abs() <= delta {
            break;
        }
        if f64::abs(spre) > delta && fcur.abs() < fpre.abs() {
            let step = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let (dpre, dblk) = ((fpre - fcur) / (xpre - xcur), (fblk - fcur) / (xblk - xcur));
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            (spre, scur) = if 2.0 * step.abs() < spre.abs().min(3.0 * bisect.abs() - delta) {
                (scur, step)
            } else {
                (bisect, bisect)
            };
        } else {
            (spre, scur) = (bisect, bisect);
        }
        (xpre, fpre) = (xcur, fcur);
        xcur += if f64::abs(scur) > delta { scur } else if bisect > 0.0 { delta } else { -delta };
        fcur = f(xcur);
    }
    xcur
}

/// Squeezing, probe and conjugate transmission, and whether the bounded-loss form was used.
/// None: the gain is outside what the model can reach.
fn point(probe: f64, conjugate: f64, common: f64) -> Option<[f64; 4]> {
    let (gp, gc) = ((probe / common).max(MIN_GAIN), (conjugate / common).max(0.0));
    if gc == 0.0 && gp <= 1.0 {
        return Some([0.0, common * gp, common, 0.0]);
    }
    if (gp - gc - 1.0).abs() <= 8.0 * f64::EPSILON * gp.max(gc).max(1.0) {
        return Some([gc.sqrt().asinh(), common, common, 0.0]);
    }
    let probe_loss = gp - gc <= 1.0;
    let transmissions = |t: f64| if probe_loss { (common * t, common) } else { (common, common * t) };
    let (u, v) = (gp.sqrt(), gc.max(MIN_GAIN).sqrt());
    let diagonal = |q: f64| {
        let (p, _, c) = log_transfer(u, v, q);
        if probe_loss { c } else { p }
    };
    let (low, high) = (diagonal(0.0), diagonal(MAX_LOG_DETERMINANT));
    if low >= 0.0 && high <= 0.0 {
        let q = brent(diagonal, (0.0, low), (MAX_LOG_DETERMINANT, high), 1e-11);
        let (tp, tc) = transmissions((-2.0 * q).exp());
        return Some([log_transfer(u, v, q).1, tp, tc, 0.0]);
    }
    let excess = |s: f64| {
        let (p, c) = uniform_gains(s, MAX_LOG_DETERMINANT, probe_loss);
        if probe_loss { c - gc } else { p - gp }
    };
    let mut upper = 1.0_f64.max(gc.sqrt().asinh()).max(gp.max(1.0).sqrt().acosh());
    let (low, mut high) = (excess(0.0), excess(upper));
    while high < 0.0 {
        upper *= 2.0;
        high = excess(upper);
    }
    if !high.is_finite() {
        return None;
    }
    let squeeze = brent(excess, (0.0, low), (upper, high), 1e-12);
    let (tp, tc) = transmissions((-2.0 * MAX_LOG_DETERMINANT).exp());
    Some([squeeze, tp, tc, 1.0])
}

/// Four rows of `out`, one column per gain pair. False: a pair could not be inferred.
pub fn infer(probe: &[f64], conjugate: &[f64], common: f64, out: &mut [f64]) -> Result<bool, &'static str> {
    let n = probe.len();
    if conjugate.len() != n || out.len() != 4 * n {
        return Err("gain arrays do not match");
    }
    for i in 0..n {
        let Some(values) = point(probe[i], conjugate[i], common) else { return Ok(false) };
        for (row, value) in values.into_iter().enumerate() {
            out[row * n + i] = value;
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inferred_loss_reproduces_the_gain_pair() {
        for (gp, gc) in [(14.0, 13.4), (5.0, 2.0), (1.0, 0.1)] {
            let [s, tp, tc, bounded] = point(gp, gc, 1.0).unwrap();
            assert_eq!(bounded, 0.0);
            let (p, c) = uniform_gains(s, -0.5 * (tp * tc).ln(), tp < tc);
            assert!((p / gp - 1.0).abs() < 1e-8 && (c / gc - 1.0).abs() < 1e-8);
        }
    }
}
