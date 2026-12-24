"""Field drift and both noise orderings from one adjoint solve per optical port.

For a pumped atom with generator ``L`` and stationary state ``rho``, port ``i``
has the atomic operator ``A_i`` (``<A_i>`` removed). The adjoint solution

    (L^dagger + i Omega) X_i = -A_i,   X_i = int_0^inf A_i(tau) exp(i Omega tau) dtau

gives, by quantum regression, three small matrices per frequency:

    commutator_ij = Tr rho [X_i, A_j^dagger]
    greater_ij    = Tr rho (A_i X_j^dagger + X_i A_j^dagger)
    lesser_ij     = Tr rho (X_j^dagger A_i + A_j^dagger X_i)

Photon-flux coordinates with signs ``s``, couplings ``g`` [s^-1/2] and linear
density ``lambda`` [1/m] turn them into

    M_ij  = -lambda s_i g_i g_j commutator_ij,
    D>_ij =  lambda s_i s_j g_i g_j greater_ij,   D<_ij likewise.

The gain and the noise therefore share one atomic solve and one state. The
equality with the reservoir-resolved basis elimination
(:func:`gabes.quantum.traveling.eliminate_atomic_noise`) holds only for a GKSL
generator, and ``D> - D< = -(M J + J M^dagger)`` holds for any stationary state.

Vectors use core's row-major density vectorization: an operator ``A`` is stored
as ``vec(A^T)``, so that ``Tr(A rho) = vec(A^T) . vec(rho)``. A caller may pass
only the coordinates of a closed sector of ``L``.
"""

from dataclasses import dataclass

import numpy as np

from .contracts import GeneratorFrequencyAxis, readonly_array
from .traveling import LocalNambuGenerator, _signs

COMBINED_RESERVOIR = "all declared reservoirs of the atomic generator"


@dataclass(frozen=True)
class PortKernels:
    """Reduced matrices in seconds, shape ``(..., port, port)``, for one atom."""

    commutator: np.ndarray
    greater: np.ndarray
    lesser: np.ndarray

    def __post_init__(self):
        shape = np.shape(self.commutator)
        if len(shape) < 2 or shape[-1] != shape[-2] or any(
                np.shape(v) != shape for v in (self.greater, self.lesser)):
            raise ValueError("port kernels need equal shapes ending in one square block")

    def __add__(self, other):
        return PortKernels(self.commutator+other.commutator, self.greater+other.greater,
                           self.lesser+other.lesser)


def adjoint_port_solutions(generator, readouts, omega_rad_s, *, stationary=None,
                           return_residual=False):
    """Solve ``(L^dagger + i Omega) X = -A`` for every port, in vector form.

    ``generator`` has shape ``(..., n, n)`` and ``omega_rad_s`` a broadcastable
    shape ``(...)``. ``readouts`` is ``(port, n)`` with rows ``vec(A^T)``. Rows
    are equilibrated because GHz optical and slow Raman rates share a matrix.

    A sector that contains populations has the zero mode of ``L``. Pass
    ``stationary=(vec(1), vec(rho))`` there: the mean is removed from ``A`` and
    the zero mode is deflated, which leaves the solution unchanged.
    """
    matrix = np.swapaxes(np.asarray(generator, complex), -1, -2)
    rows = np.asarray(readouts, complex)
    omega = np.asarray(omega_rad_s, float)
    if rows.ndim != 2 or matrix.shape[-2:] != (rows.shape[1],)*2:
        raise ValueError("readout rows must match the generator coordinates")
    if not (np.isfinite(matrix).all() and np.isfinite(rows).all() and np.isfinite(omega).all()):
        raise ValueError("finite generator, readouts and frequencies required")
    n = rows.shape[1]
    if stationary is not None:
        identity, rho = (np.asarray(v, complex) for v in stationary)
        rows = rows-(rows@rho)[:, None]*identity
        rate = np.max(np.abs(np.diagonal(matrix, axis1=-2, axis2=-1)))
        matrix = matrix-max(float(rate), 1.)*np.outer(identity, rho)
    shape = np.broadcast_shapes(matrix.shape[:-2], omega.shape)
    shifted = np.broadcast_to(matrix, shape+(n, n)).copy()
    index = np.arange(n)
    shifted[..., index, index] += 1j*omega[..., None]
    scale = np.maximum(np.max(np.abs(shifted), axis=-1), np.finfo(float).tiny)[..., None]
    rhs = np.broadcast_to(-rows.T, shape+rows.T.shape)
    solution = np.linalg.solve(shifted/scale, rhs/scale)
    result = np.swapaxes(solution, -1, -2)
    if not return_residual:
        return result
    defect = np.linalg.norm(shifted@solution-rhs, axis=(-2, -1))
    size = (np.linalg.norm(shifted, axis=(-2, -1))*np.linalg.norm(solution, axis=(-2, -1))
            +np.linalg.norm(rhs, axis=(-2, -1)))
    return result, float(np.max(defect/np.maximum(size, np.finfo(float).tiny)))


def port_kernels(state_times_port, port_times_state, solutions):
    """Kernels from ``vec((rho A)^T)``, ``vec((A rho)^T)`` and the solutions.

    All three are ``(..., port, n)`` with broadcastable leading shapes and with
    the port means already removed. ``rho`` must be Hermitian. Only the two Gram
    matrices ``Tr(rho A_i X_j^dagger)`` and ``Tr(A_i rho X_j^dagger)`` are formed.
    """
    conjugate = np.swapaxes(np.conj(solutions), -1, -2)
    left = np.asarray(state_times_port)@conjugate
    right = np.asarray(port_times_state)@conjugate
    adjoint = [np.conj(np.swapaxes(v, -1, -2)) for v in (left, right)]
    return PortKernels(adjoint[0]-adjoint[1], left+adjoint[0], right+adjoint[1])


def field_generator(kernels, signs, coupling_s_inverse_sqrt_flux, frequency_axis, *,
                    linear_density_m_inverse, mode_labels, reservoir_name=COMBINED_RESERVOIR):
    """Photon-flux drift and ordered noise of ``linear_density`` identical atoms."""
    signs = _signs(signs)
    g = readonly_array(coupling_s_inverse_sqrt_flux, real=True)
    density = float(linear_density_m_inverse)
    if g.shape != signs.shape or np.any(g <= 0):
        raise ValueError("one positive coupling per Nambu coordinate required")
    if not np.isfinite(density) or density < 0:
        raise ValueError("finite nonnegative linear density required")
    weight = density*np.outer(g, g)
    ordered = weight*np.outer(signs, signs)
    result = LocalNambuGenerator(
        frequency_axis, signs, mode_labels, -weight*signs[:, None]*kernels.commutator,
        (ordered*kernels.greater)[None], (ordered*kernels.lesser)[None], (reservoir_name,))
    if not result.audit()["passed"]:
        raise ValueError("adjoint field generator failed commutator/PSD audit")
    return result


def adjoint_field_generator(generator, stationary_state, readout_operators,
                            coupling_s_inverse_sqrt_flux, signs, frequency_axis, *,
                            linear_density_m_inverse, mode_labels):
    """Same field generator as ``eliminate_atomic_noise``, without an operator basis.

    ``generator`` is the full row-major Liouvillian and must be a GKSL one: the
    ordered noise is that of its regression, and the PSD audit rejects a
    phenomenological decay that has no positive reservoir.
    """
    if not isinstance(frequency_axis, GeneratorFrequencyAxis):
        raise TypeError("explicit generator-frequency axis required")
    rho = readonly_array(stationary_state)
    ports = readonly_array(readout_operators)
    n = rho.shape[0]
    if rho.shape != (n, n) or ports.ndim != 3 or ports.shape[1:] != (n, n):
        raise ValueError("matching atomic state and readout operators required")
    if np.linalg.norm(rho-rho.conj().T) > 1e-10 or abs(np.trace(rho)-1) > 1e-10:
        raise ValueError("state must be trace-one and Hermitian")
    full = np.asarray(generator, complex)
    scale = max(float(np.linalg.norm(full)), np.finfo(float).tiny)
    if full.shape != (n*n, n*n) or np.linalg.norm(full@rho.reshape(-1)) > 1e-10*scale:
        raise ValueError("supplied state is not stationary for this generator")
    means = np.einsum("iab,ba->i", ports, rho)
    centered = ports-means[:, None, None]*np.eye(n)
    vectors = lambda values: np.swapaxes(values, -1, -2).reshape(len(ports), -1)
    solutions = adjoint_port_solutions(
        full, vectors(ports), frequency_axis.omega_rad_s,
        stationary=(np.eye(n).reshape(-1), rho.reshape(-1)))
    kernels = port_kernels(vectors(rho@centered), vectors(centered@rho), solutions)
    return field_generator(kernels, signs, coupling_s_inverse_sqrt_flux, frequency_axis,
                           linear_density_m_inverse=linear_density_m_inverse, mode_labels=mode_labels)
