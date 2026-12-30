"""Compare optical Schur solves on actual single-velocity Lambda and IF systems.

Run as python -m gabes_lab.tools.check_block_solve [--high-precision].
The optional 55-digit solve checks the supplied binary64 equations only.
"""
import argparse
from unittest.mock import patch

import numpy as np

from gabes import affine_doppler, core, kernels, rydberg_electrometry as rf
from gabes.block_solve import columns_resolved
from gabes.schemes import absorption, rydberg
from gabes_lab.blocks.io import dumps_json


def _factor(block, scale):
    # An isolated tiny scalar pivot has condition number one. Check its
    # absolute size against the complete operator as well as the block.
    from scipy.linalg.lapack import get_lapack_funcs

    if not np.isfinite(block).all() or not np.isfinite(scale):
        raise np.linalg.LinAlgError("nonfinite elimination block")
    getrf, gecon = get_lapack_funcs(("getrf", "gecon"), (block,))
    lu, piv, info = getrf(block)
    if info or not np.isfinite(lu).all():
        raise np.linalg.LinAlgError("singular elimination block")
    norm = np.linalg.norm(block, 1)
    rcond, info = gecon(lu, norm)
    if (info or not np.isfinite(rcond) or
            rcond * norm <= len(block)*np.finfo(float).eps*max(norm, scale)):
        raise np.linalg.LinAlgError("unresolved elimination block")
    return lu, piv


class BlockElimination:
    """Reusable Schur solve with a direct fallback in the input coordinates.

    For [A B; C D] eliminate the coordinates selected by the Boolean mask.
    Factor D and S = A - B solve(D, C) once. The source may be a vector or
    a panel. Use transpose=True for rows Y M = R by passing R.T and taking
    the transpose of the result. Conjugation is a separate physical choice.
    """

    def __init__(self, matrix, eliminate):
        from scipy.linalg import lu_solve

        matrix = np.asarray(matrix)
        mask = np.asarray(eliminate)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or mask.dtype.kind != 'b' or mask.shape != matrix.shape[:1]
                or not mask.any() or mask.all()):
            raise ValueError("expected a square matrix and a nontrivial Boolean partition")
        self._matrix = matrix.astype(complex if np.iscomplexobj(matrix) else float)
        if not np.isfinite(self._matrix).all():
            raise ValueError("finite matrix required")
        self._e = e = np.flatnonzero(mask)
        self._r = r = np.flatnonzero(~mask)
        m = self._matrix
        scale = np.linalg.norm(m, 1)
        self._b = m[np.ix_(r, e)]
        self._schur = None
        try:
            self._d = _factor(m[np.ix_(e, e)], scale)
            self._dc = lu_solve(self._d, m[np.ix_(e, r)])
            with np.errstate(over="raise", invalid="raise"):
                self._schur = _factor(m[np.ix_(r, r)] - self._b @ self._dc, scale)
        except (np.linalg.LinAlgError, FloatingPointError):
            # A failed block need not imply a singular full operator.
            pass

    def _apply(self, rhs, transpose):
        from scipy.linalg import lu_solve

        r, e = self._r, self._e
        x = np.empty_like(rhs)
        if transpose:
            x[r] = lu_solve(self._schur, rhs[r] - self._dc.T @ rhs[e], trans=1)
            x[e] = lu_solve(self._d, rhs[e] - self._b.T @ x[r], trans=1)
        else:
            v = lu_solve(self._d, rhs[e])
            x[r] = lu_solve(self._schur, rhs[r] - self._b @ v)
            x[e] = v - self._dc @ x[r]
        return x

    def solve(self, rhs, *, transpose=False, accept=None):
        """Refine once in the original equations, replaying unsafe solves.

        accept(x) can refuse the restored candidate on physical or readout
        grounds. The caller still owns diagnostics on the direct solution.
        """
        m = self._matrix.T if transpose else self._matrix
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != len(m) or not rhs.size:
            raise ValueError("expected one or more source columns")
        rhs = np.asarray(rhs, dtype=complex if np.iscomplexobj(rhs) else m.dtype)
        if not np.isfinite(rhs).all():
            raise ValueError("finite sources required")
        if self._schur is not None:
            columns = rhs[:, None] if rhs.ndim == 1 else rhs
            with np.errstate(over="raise", invalid="raise"):
                try:
                    x = self._refine(m, columns, transpose)
                except (FloatingPointError, np.linalg.LinAlgError):
                    x = None
            if x is not None:
                result = x[:, 0] if rhs.ndim == 1 else x
                if accept is None or accept(result):
                    return result
        return np.linalg.solve(m, rhs)

    def _refine(self, matrix, columns, transpose):
        x = self._apply(columns, transpose)
        defect = columns - matrix @ x
        if not np.isfinite(defect).all():
            return None
        remaining = defect
        if np.any(defect):
            x += self._apply(defect, transpose)
            remaining = columns - matrix @ x
            if np.any(np.max(abs(remaining), axis=0) > np.max(abs(defect), axis=0)):
                return None
        if columns_resolved(matrix, x, columns, remaining):
            return x
        return None


def lambda_scan(mode, relaxation_khz, detunings_mhz):
    scheme = absorption.LambdaScheme(mode)
    params = dict(scheme._default_values(mode), species=absorption.LAMBDA_GENERIC, doppler="off")
    if relaxation_khz is not None:
        params.update(ground_relax_source=absorption.GROUND_MANUAL,
                      buffer_ground_relax_khz=relaxation_khz)
    scan = np.array(detunings_mhz) * absorption.MHZ
    instances = []
    original = affine_doppler.AffineScan.stationary

    def capture(self, axis):
        instances.append(self)
        return original(self, axis)

    with kernels.numpy_only(), patch.object(affine_doppler.AffineScan, "stationary", capture):
        raw = scheme._solve(params, scan=scan)
    affine, = instances
    # The native NumPy path solves in the real Hermitian basis.
    u = core.hermitian_basis(3)
    base = core.to_real_liouvillian(affine.base, 3)
    shift = core.to_real_liouvillian(-affine.A, 3)
    assert affine.coherence == (2, 0)
    row = u[6] / affine.probe_omega
    optical = np.any(abs(u[[2, 5, 6, 7]]) > 0, axis=0)
    for s, native in zip(scan, raw["chi_bar"], strict=True):
        matrix = base - s*shift
        rhs = core._border_trace(matrix, core.population_trace(3, "hermitian"))[:, 0]
        yield matrix, rhs, row, optical, native


def rydberg_if(scan_mhz, if_khz):
    scheme = rydberg.RydbergEITScheme()
    params = dict(scheme._REF, view="AT electrometry", if_khz=if_khz)
    scan = np.array([scan_mhz]) * rydberg.MHZ
    raw = scheme._solve(params, scan=scan)
    atom = scheme._atom(*scheme._finite_if_dephasing(raw))
    generator = scheme._finite_if_liouvillians(atom, raw, params, scan)[0]
    h = scheme._hamiltonian_at_scan_detuning(raw, params, scan[0])
    np.testing.assert_array_equal(generator, core.build_liouvillian(h, atom))
    w = if_khz * 1e3 * 2 * np.pi
    op = scheme._absorption_quadrature_operator()
    kwargs = dict(signal_transition=(2, 3))
    response = rf.weak_signal_response_from_liouvillian(generator, 4, w, **kwargs)
    native = response.real_observable_phasor_per_angular_rabi(op)
    _, phasors, _ = scheme._superheterodyne_atomic_phasors(raw, params, scan / rydberg.MHZ, None)
    np.testing.assert_allclose(phasors[0], native, rtol=1e-12, atol=0.)

    # The two conjugate sidebands give twice Tr(O rho_minus) for Hermitian O.
    drive = np.zeros((4, 4), complex)
    drive[3, 2] = .5
    rhs = -np.einsum("ij,j->i", core.comm_super(drive), response.steady_state.ravel())
    matrix = generator + 1j*w*np.eye(16)
    i, j = np.divmod(np.arange(16), 4)
    return matrix, rhs, 2*op.T.ravel(), (i == 0) ^ (j == 0), phasors[0]


def _error(x, target):
    return float(abs(x - target)/abs(target)) if target else float(abs(x))


def check(matrix, source, row, mask, observed, *, digits=0):
    """Record readout rejection separately from the equation residual test."""
    plan = BlockElimination(matrix, mask)
    direct = np.linalg.solve(matrix, source)
    candidate = []

    def accept(x):
        candidate.append(x)
        value = row @ x
        return all(abs(a - b) <= 1e-12*abs(b)
                   for a, b in ((value.real, observed.real), (value.imag, observed.imag)))

    value = plan.solve(source, accept=accept)
    report = dict(eliminated=int(mask.sum()), direct_error=_error(row @ direct, observed),
                  replay="equations" if not candidate else
                         "readout" if value is not candidate[0] else "none",
                  candidate_error=_error(row @ candidate[0], observed) if candidate else None,
                  selected_error=_error(row @ value, observed))
    if digits:
        from mpmath import mp
        with mp.workdps(digits):
            a, b, c = (mp.matrix(np.asarray(x).tolist()) for x in (matrix, source, row))
            reference = (c.T * mp.lu_solve(a, b))[0]
            for name, state in (("direct", direct), ("selected", value)):
                z = mp.matrix(state.tolist())
                report[name + "_fixed_error"] = _error((c.T*z)[0], reference)
                report[name + "_residual"] = float(mp.norm(b - a*z, mp.inf))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-precision", action="store_true",
                        help="compare with mpmath on the same binary64 equations")
    digits = 55 if parser.parse_args().high_precision else 0
    out = {}
    with core.blas_single_thread(), kernels.numpy_only():
        for name, shifts, rate in (("eit", [0., .37, 6.], None),
                                   ("cpt", [0., .000001], .0001)):
            for shift, case in zip(shifts, lambda_scan(name, rate, shifts), strict=True):
                out[f"{name} {shift} MHz"] = check(*case, digits=digits)
        for shift, freq in ((0., 40.), (1.7, 40.), (1.7, 1.), (1.7, 500.), (1.7, 1e-5)):
            out[f"Rydberg {shift} MHz IF {freq} kHz"] = check(
                *rydberg_if(shift, freq), digits=digits)
    print(dumps_json(out))


if __name__ == "__main__":
    main()
