"""Independent propagation limits and signed material work for spatial FWM."""

import numpy as np
import pytest

from gabes import paraxial
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_pump import propagate_pump


SETUP = comparison_setup("Sim", radius_m=.006)
LENGTH = SETUP.cell.length_m
WAVELENGTH = SETUP.wavelengths_m[0]
K = 2*np.pi/WAVELENGTH
POWER = SETUP.pump_power_w


@pytest.mark.parametrize("chi", [None, 1.7e-6 + 2.3e-6j])
def test_complex_gaussian_at_every_plane_and_signed_power(chi):
    grid = paraxial.ParaxialGrid.square(.001, 96)
    z = np.linspace(0, LENGTH, 9)
    waist = 80e-6
    field = paraxial.gaussian_field(grid, POWER, waist, WAVELENGTH)
    result = propagate_pump(SETUP, grid, z, field,
                            susceptibility=None if chi is None else lambda i: chi)
    q = (1+1j*z/(np.pi*waist**2/WAVELENGTH))[:, None, None]
    optical = np.exp(.5j*K*z*(chi or 0j))
    analytic = (field[48, 48]*optical[:, None, None]/q
                * np.exp(-grid.radius_squared_m2/(waist**2*q)))
    assert np.linalg.norm(result.field-analytic)/np.linalg.norm(analytic) < LIMITS.relative_uniform
    np.testing.assert_allclose(result.power_w, POWER*abs(optical)**2, rtol=1e-12)
    assert abs(result.power_balance_error_w) < 1e-12*POWER
    assert result.max_boundary_power_fraction < 1e-10
    if chi is None:
        assert result.material_power_change_w == 0
        assert not np.any(result.material_power_density_change_w_m2)
    else:
        assert result.material_power_change_w < 0
        change = result.incident_material_intensity_w_m2*np.expm1(-K*chi.imag*z[1])
        np.testing.assert_allclose(result.material_power_density_change_w_m2, change, atol=1e-6)
    assert not result.field.flags.writeable


def test_nonlinear_lens_matches_fft_and_independent_radial_solver():
    radius, waist = 1.2e-3, 150e-6
    grid = paraxial.ParaxialGrid.square(radius, 96)
    rgrid = paraxial.RadialQDHTGrid(radius, 96)
    z = np.linspace(0, LENGTH, 25)
    field = paraxial.gaussian_field(grid, POWER, waist, WAVELENGTH)
    radial = paraxial.gaussian_radial_field(rgrid, POWER, waist, WAVELENGTH)

    def chi(intensity):
        return (-6.+1j)*1e-6/(1+intensity/1e7)

    result = propagate_pump(SETUP, grid, z, field, susceptibility=chi)
    args = dict(wavelength_m=WAVELENGTH, length_m=LENGTH, steps=len(z)-1, susceptibility=chi)
    fft = paraxial.propagate(field, grid, **args)
    hankel = paraxial.propagate_axisymmetric(radial, rgrid, **args)
    np.testing.assert_array_equal(result.field[-1], fft.final_field)
    np.testing.assert_allclose(result.power_w, hankel.power_w, rtol=1e-8)
    reference = hankel.to_2d_field(grid)
    assert np.linalg.norm(result.field[-1]-reference)/np.linalg.norm(reference) < LIMITS.relative_uniform
    assert abs(result.material_power_change_w-hankel.material_power_change_w) < 1e-8*POWER


def test_additive_complex_polarization_is_at_midplane_and_work_is_signed():
    grid = paraxial.ParaxialGrid.square(.001, 32)
    z = np.linspace(0., LENGTH, 4)
    dz = z[1]
    qx, qy = 2*np.pi*np.array([3., -1.])/.002
    ramp = np.exp(1j*(qx*grid.x_m+qy*grid.y_m[:, None]))
    phase = np.exp(-.25j*dz*(qx**2+qy**2)/K)
    increments = np.array([.1+.01j, -.2-.01j, .04j])
    source = increments[:, None, None]*ramp/dz
    result = propagate_pump(SETUP, grid, z, ramp, source_per_m=source, boundary_tolerance=None)
    p = 1.
    for j, inc in enumerate(increments):
        p = (p*phase + inc)*phase
        np.testing.assert_allclose(result.field[j+1], p*ramp, atol=1e-12)
    changes = result.material_power_density_change_w_m2.sum(axis=(1, 2))*grid.pixel_area_m2
    np.testing.assert_allclose(changes, np.diff(result.power_w), rtol=1e-10)
    assert changes[0] > 0 > changes[1]
    driven = propagate_pump(SETUP, grid, z, 0*ramp, source_per_m=source, boundary_tolerance=None)
    np.testing.assert_allclose(driven.field[1], increments[0]*phase*ramp, atol=1e-12)
    assert driven.power_w[-1] == pytest.approx(driven.material_power_change_w, rel=1e-12)


def test_rejects_invalid_planes_sources_and_edge_power():
    grid = paraxial.ParaxialGrid.square(.001, 16)
    plane = np.ones(grid.shape)
    z = [0., LENGTH]
    for bad in ([], [0.], [0., 0., LENGTH], [0., .2*LENGTH, LENGTH], [0., np.nan]):
        with pytest.raises(ValueError):
            propagate_pump(SETUP, grid, bad, plane, boundary_tolerance=None)
    with pytest.raises(ValueError, match="boundary"):
        propagate_pump(SETUP, grid, z, plane)
    for bad in (plane, [plane*np.nan]):
        with pytest.raises(ValueError, match="source"):
            propagate_pump(SETUP, grid, z, plane, source_per_m=bad, boundary_tolerance=None)
    with pytest.raises(ValueError, match="one material"):
        propagate_pump(SETUP, grid, z, plane, source_per_m=[plane], susceptibility=lambda i: 0j)
    with pytest.raises(ValueError, match="nonfinite"):
        propagate_pump(SETUP, grid, z, plane, susceptibility=lambda i: np.nan, boundary_tolerance=None)
    dark = propagate_pump(SETUP, grid, z, plane*0., source_per_m=[plane*0.])
    assert dark.max_boundary_power_fraction == dark.material_power_change_w == 0.
