"""Effective pump susceptibility from complete, axisymmetrically sampled paths.

A centred pump and an isotropic ensemble give a scalar response at each
radius. The atomic histories still depend on the full, complex drive along
each path. The radial approximation acts only on the returned susceptibility.
"""

import numpy as np
from scipy.interpolate import BSpline

from . import constants, doppler, hyperfine, observables


def free_gas_chi(setup):
    """Unsaturated, infinite-age Maxwell gas with the specified entry populations.

    Match the spatial Zeeman Hamiltonian, optical coherence width (no
    transit reset) and actual pump wavevector. This continues the estimate
    in unsupported directions without adding a second material source.
    """
    temperature = setup.temperature_k
    density = hyperfine.number_density(temperature)
    width = .5*(hyperfine.self_broadened_gamma(density)
                + constants.ground_coherence_dephasing(temperature, density, floor=0.))
    sigma = setup.wavevectors_rad_m[0, 2]*constants.thermal_speed(temperature, constants.MASS_85RB)
    fraction = setup.entry_f3_fraction
    pop = hyperfine.GROUND_POP if fraction is None else {2: 1.-fraction, 3: fraction}
    response = 0j
    for g, e in hyperfine.TRANSITIONS:
        detuning = (setup.detuning_rad_s + (g == 3)*constants.OMEGA_HF
                    + (e == 2)*constants.OMEGA_EXCITED_HF)
        strength = pop[g]*hyperfine.uniform_manifold_dipole_fraction(g, e)
        response += strength*doppler.maxwell_resolvent_mean(detuning+1j*width, 0., sigma)
    return observables.chi_phys(.5*response, density, line_strength=1.)


class RadialBasis:
    """Clamped splines in u = exp(-r^2/w^2), with more knots in the wing.

    Dependence on r^2 enforces zero slope on axis. The partition of unity
    represents uniform chi exactly. Cubics also span both u and u^2.
    """

    def __init__(self, setup, grid, order, *, physical=True):
        if setup.pump.angle_rad or any(setup.pump.offset_xy_m):
            raise ValueError("radial pump requires a centred, untilted pump on the cell axis")
        self.order = order
        self.waist2 = setup.pump.waist_m**2
        degree = min(3, order-1)
        breaks = np.linspace(0., 1., order-degree+1)**2
        knots = np.r_[np.zeros(degree), breaks, np.ones(degree)]
        self.spline = BSpline(knots, np.eye(order), degree)
        self.r2 = grid.radius_squared_m2
        self.profiles = self._basis(self.r2)
        # Custom media have no specified atomic background. Vacuum is
        # their unsupported limit, including the exact no-source control.
        self.background = free_gas_chi(setup) if physical else 0j
        self.outside = self.r2 > setup.cell.radius_m**2

    def _basis(self, r2):
        return self.spline(np.exp(-r2/self.waist2))

    def moments(self, layers):
        return (np.zeros((layers, self.order, self.order)),
                np.zeros((layers, self.order), complex))

    def deposit(self, moments, xyz, layers, weights, field, source):
        """Accumulate weighted least squares for S = E sum_j B_j chi_j.

        Weights include path occupancy, fractional residence and the
        endpoint or stage quadrature. Using the *sampled* Gram matrix
        corrects for spatial variations of the sampled gas density. No
        extra density or intensity factor belongs in the optical step.
        """
        gram, rhs = moments
        if (np.shape(source) != field.shape or not np.isfinite(source).all()
                or xyz.shape[:-1] != field.shape):
            raise ValueError("finite pump sources required at every radial sample")
        basis = self._basis(xyz[..., 0]**2 + xyz[..., 1]**2)
        power = weights*abs(field)**2
        cross = weights*field.conj()*source
        for layer in np.unique(layers):
            take = layers == layer
            b = basis[take].reshape(-1, self.order)
            gram[layer] += b.T @ (power[take].reshape(-1, 1)*b)
            rhs[layer] += b.T @ cross[take].ravel()

    def estimate(self, moments, peak_intensity, groups=()):
        """Keep the free-gas value in dark or rank-deficient directions.

        Solve only on directions carrying resolvable power. The relative
        cutoff limits the condition number of the field design to about
        1e4. The absolute floor rejects an entire set of dark samples
        relative to the light on the FFT faces, even if the Gram matrix
        restricted to those samples would be well conditioned.
        """
        gram, rhs = moments
        values, vectors = np.linalg.eigh(gram)
        eps = np.finfo(float).eps
        floor = eps*peak_intensity*np.pi*self.waist2
        use = values > np.maximum(floor, np.sqrt(eps)*values[:, -1:])
        delta = rhs - self.background*gram.sum(axis=-1)
        projected = np.einsum("nji,nj->ni", vectors, delta)
        coeff = np.divide(projected, values, out=np.zeros_like(projected), where=use)
        coeff = np.einsum("nij,nj->ni", vectors, coeff)
        chi = self.background + np.einsum("nj,yxj->nyx", coeff, self.profiles)
        # A spline can extrapolate beyond the thermal disk even if
        # every basis direction is resolved inside it. A global group
        # spans all slabs. Each local group covers exactly one slab.
        for group in groups:
            slab = chi if group.layer is None else chi[group.layer]
            slab[..., self.r2 > group.radius**2] = self.background
        chi[:, self.outside] = 0.
        return chi
