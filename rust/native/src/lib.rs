//! C interface of the kernels, called by `gabes_native.py`. No numerics here.
//! Inputs and outputs arrive in the order in which each function reads them.
mod view;

use gabes_kernels::{depletion, floquet, gain_inference, pole, zeeman_pump, zeeman_tridiagonal as tri};
use pole::{Affine, Columns};
use view::{Input, Output};

/// Define one exported function: `|inputs, outputs, threads| body`, where the body returns
/// None when the arrays do not fit.
macro_rules! export {
    ($name:ident, |$i:ident, $o:ident, $threads:ident| $body:block) => {
        /// # Safety
        /// The views describe live arrays; outputs overlap nothing else.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            input: *const Input, inputs: usize, output: *const Output, outputs: usize, $threads: usize,
        ) -> i32 {
            unsafe { view::run(input, inputs, output, outputs, |$i, $o| $body) }
        }
    };
}

export!(gabes_zeeman_tridiagonal_sweep, |i, o, threads| {
    let (diagonal, lower, upper) = (i.complex()?, i.complex()?, i.complex()?);
    let (starts, sizes) = (i.int()?, i.int()?);
    let (optical, optical_doppler, readout) = (i.complex()?, i.complex()?, i.complex()?);
    let (schur_block, schur_row, schur_col, schur_optical) = (i.int()?, i.int()?, i.int()?, i.int()?);
    let schur_value = i.complex()?;
    let mut rows = || Some(tri::Rows { ptr: i.int()?, col: i.int()?, val: i.complex()? });
    let (to_retained, to_optical, retained) = (rows()?, rows()?, rows()?);
    let atom = tri::Atom {
        starts, sizes, diagonal, lower, upper, schur_block, schur_row, schur_col, schur_optical,
        schur_value, to_retained, to_optical, retained, optical, optical_doppler, readout,
        off_diagonal_norm_sq: i.number()?, retained_diagonal: i.complex()?,
    };
    let velocities = tri::Velocities {
        rhs_retained: i.complex()?, rhs_optical: i.complex()?, drive_norms: i.real()?,
        detuning: i.real()?, frequency_scale: i.real()?, weights: i.real()?,
    };
    let frequencies = i.real()?;
    let (average, raw, residual) = (o.complex()?, o.complex()?, o.real()?);
    i.end().and(o.end())?;
    let ((average, a), (raw, b)) = (average.as_chunks_mut::<4>(), raw.as_chunks_mut::<4>());
    if !a.is_empty() || !b.is_empty() {
        return None;
    }
    tri::sweep(&atom, &velocities, frequencies, threads, average, residual, raw).ok()
});

export!(gabes_floquet_grid, |i, o, threads| {
    let (base, per_detuning, per_velocity, coupling) = (i.real()?, i.real()?, i.real()?, i.complex()?);
    let (detunings, shifts) = (i.real()?, i.real()?);
    let atom = floquet::Atom {
        base, per_detuning, per_velocity, coupling, beat: i.number()?, branch: i.number()?,
        readout_probe: i.complex()?, readout_conjugate: i.complex()?, levels: i.size()?, harmonics: i.size()?,
    };
    let (probe, conjugate, failures) = (o.complex()?, o.complex()?, o.int()?);
    i.end().and(o.end())?;
    floquet::grid(&atom, detunings, shifts, threads, probe, conjugate, failures).ok()
});

export!(gabes_pole_schur, |i, o, threads| {
    let mut affine = || Some(Affine { x0: i.real()?, x1: i.real()? });
    let (nn, nr, rn, rr) = (affine()?, affine()?, affine()?, affine()?);
    let (inverse_shift, source_n, source_r) = (i.real()?, i.real()?, i.real()?);
    let (readout_r, readout_n, t) = (i.complex()?, i.complex()?, i.real()?);
    let mut plan = || Some(Columns { counts: i.int()?, columns: i.int()? });
    let system = pole::Schur {
        nn, nr, rn, rr, inverse_shift, source_n, source_r, readout_r, readout_n,
        rn_plan: plan()?, shift_plan: plan()?, readout_plan: plan()?, blocks: plan()?,
    };
    let (z, g, c0, weff, failures) = (o.real()?, o.real()?, o.complex()?, o.complex()?, o.int()?);
    i.end().and(o.end())?;
    pole::schur(&system, t, threads, z, g, c0, weff, failures).ok()
});

export!(gabes_pole_residues, |i, o, threads| {
    let (vectors, g, weff) = (i.complex()?, i.complex()?, i.complex()?);
    let (residues, failures) = (o.complex()?, o.int()?);
    i.end().and(o.end())?;
    pole::residues(vectors, g, weff, threads, residues, failures).ok()
});

export!(gabes_pole_mean, |i, o, threads| {
    let (poles, residues, constant) = (i.complex()?, i.complex()?, i.complex()?);
    let (nodes, weights, readouts) = (i.real()?, i.real()?, i.size()?);
    let mean = o.complex()?;
    i.end().and(o.end())?;
    pole::mean(poles, residues, constant, nodes, weights, readouts, threads, mean).ok()
});

export!(gabes_zeeman_pump, |i, o, threads| {
    let (retained, from_optical, to_optical) = (i.real()?, i.real()?, i.real()?);
    let ((optical, a), (optical_doppler, b)) = (i.real()?.as_chunks::<4>(), i.real()?.as_chunks::<4>());
    if !a.is_empty() || !b.is_empty() {
        return None;
    }
    let atom = zeeman_pump::Atom {
        retained, from_optical, to_optical, optical, optical_doppler,
        trace: i.real()?, retained_columns: i.int()?, optical_columns: i.int()?,
    };
    let detunings = i.real()?;
    let (states, bad) = (o.real()?, o.int()?);
    i.end().and(o.end())?;
    zeeman_pump::states(&atom, detunings, threads, states, bad).ok()
});

export!(gabes_depletion, |i, o, threads| {
    let x = depletion::Inputs {
        matrices: i.complex()?, lengths: i.real()?, profiles: i.real()?, budgets: i.real()?,
        area_ratios: i.real()?, dynamic: i.int()?, clamp: i.number()?,
    };
    let (probe, conjugate, clipped) = (o.real()?, o.real()?, o.int()?);
    i.end().and(o.end())?;
    depletion::propagate(&x, threads, probe, conjugate, clipped).ok()
});

export!(gabes_infer_gains, |i, o, _threads| {
    let (probe, conjugate, common) = (i.real()?, i.real()?, i.number()?);
    let (values, done) = (o.real()?, o.int()?);
    i.end().and(o.end())?;
    let [done] = done else { return None };
    *done = gain_inference::infer(probe, conjugate, common, values).ok()? as i64;
    Some(())
});
