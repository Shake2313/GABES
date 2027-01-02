//! C interface of the kernels, called by `gabes_native.py`. No numerics here.
mod view;

use gabes_kernels::complex::C64;
use gabes_kernels::zeeman_tridiagonal::{self as tri, Atom, Rows, Velocities};
use view::{Input, Output, guard};

/// Argument order as in `_solve_tridiag_sweep`, with the scalar
/// `off_diagonal_norm_sq` as an array of one. Outputs: average, residual, raw (may be empty).
///
/// # Safety
/// The views must describe live arrays; outputs must not overlap anything else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gabes_zeeman_tridiagonal_sweep(
    input: *const Input, inputs: usize, output: *const Output, outputs: usize, threads: usize,
) -> i32 {
    guard(|| {
        let mut i = unsafe { view::inputs(input, inputs) }?;
        let (diagonal, lower, upper) = (i.complex()?, i.complex()?, i.complex()?);
        let (starts, sizes) = (i.int()?, i.int()?);
        let (optical, optical_doppler, readout) = (i.complex()?, i.complex()?, i.complex()?);
        let (schur_block, schur_row, schur_col, schur_optical) = (i.int()?, i.int()?, i.int()?, i.int()?);
        let schur_value = i.complex()?;
        let mut rows = || Some(Rows { ptr: i.int()?, col: i.int()?, val: i.complex()? });
        let (to_retained, to_optical, retained) = (rows()?, rows()?, rows()?);
        let &[off_diagonal_norm_sq] = i.real()? else { return None };
        let atom = Atom {
            starts, sizes, diagonal, lower, upper, schur_block, schur_row, schur_col, schur_optical,
            schur_value, to_retained, to_optical, retained, retained_diagonal: i.complex()?,
            optical, optical_doppler, readout, off_diagonal_norm_sq,
        };
        let velocities = Velocities {
            rhs_retained: i.complex()?, rhs_optical: i.complex()?, drive_norms: i.real()?,
            detuning: i.real()?, frequency_scale: i.real()?, weights: i.real()?,
        };
        let frequencies = i.real()?;
        i.end()?;
        let mut o = unsafe { view::outputs(output, outputs) }?;
        let (average, residual, raw) = (o.complex()?, o.real()?, o.complex()?);
        o.end()?;
        let chi = |x: &'static mut [C64]| {
            let (rows, rest) = x.as_chunks_mut::<4>();
            rest.is_empty().then_some(rows)
        };
        tri::sweep(&atom, &velocities, frequencies, threads, chi(average)?, residual, chi(raw)?).ok()
    })
}
