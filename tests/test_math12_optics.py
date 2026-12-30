"""Independent checks of the common velocity measure and local material step."""
import math

import numpy as np
import pytest
from scipy.special import lambertw

from gabes import fwm_spatial_beams as beams, fwm_spatial_chords as chords, paraxial


@pytest.mark.parametrize("cut", [1.75, 7.0])
def test_transverse_speed_rule_keeps_truncated_probability_and_moment(cut):
    sigma = 215.
    speed, weights = beams._transverse_speed_rule(64, cut, sigma)
    u = speed / sigma
    # s = u**2/2 turns the measure into exp(-s) ds without a Jacobian left over.
    limit = cut**2 / 2
    mass = 1 - math.exp(-limit)
    moment = 1 - (1 + limit) * math.exp(-limit)
    np.testing.assert_allclose([weights.sum(), weights @ (u**2 / 2)], [mass, moment],
                               rtol=0, atol=2e-14)
    # Counting flux twice would replace the mass by this distinct first speed moment.
    extra = math.sqrt(math.pi / 2) * math.erf(cut / math.sqrt(2)) - cut * math.exp(-limit)
    assert weights @ u == pytest.approx(extra, abs=2e-14)
    assert extra != pytest.approx(mass)


def test_shared_interval_rule_stays_readonly_and_keeps_midpoint_rounding():
    n, lo, hi = 7, -1000., .125
    x, w = np.polynomial.legendre.leggauss(n)
    expected = (.5 * (hi + lo) + .5 * (hi - lo) * x, .5 * (hi - lo) * w)
    for module in (beams, chords):
        for actual, target in zip(module._gl_interval(n, lo, hi), expected):
            assert actual.tobytes() == target.tobytes()
            assert not actual.flags.writeable


@pytest.mark.parametrize("invalid", [False, np.bool_(True), -1, 0, 2.0, 2.5])
def test_speed_order_rejects_nonpositive_or_noninteger_inputs(invalid):
    beam = beams.Beam(waist_m=.00033, focus_z_m=.006, crossing_z_m=.006)
    with pytest.raises(ValueError, match="^n_speed must be a positive integer$"):
        beams.transverse_crossing_paths(beam, 343., n_speed=invalid)
    with pytest.raises(ValueError, match="^n_tangent_speed must be a positive integer$"):
        chords.cylinder_inflow_paths(chords.Cell(.0125, .004), 343., n_tangent_speed=invalid)


def test_material_step_converges_in_amplitude_and_phase_without_diffraction():
    # kL = 1, chi = (b+i)/(1+I). log I + I falls by 1 and d phase = -b/2 d log I.
    initial = np.array([.01, 1., 3., 10.])
    b = .7
    exact = lambertw(initial * np.exp(initial - 1.)).real
    phase = -.5 * b * np.log(exact / initial)
    errors = []
    for n in (4, 8, 16, 32, 64):
        a = np.sqrt(initial).astype(complex)
        for _ in range(n):
            paraxial._material_step(a, abs(a)**2, lambda i: (b+1j)/(1+i), 1., 1/n)
        errors.append((np.max(abs(abs(a)**2 / exact - 1)), np.max(abs(np.angle(a) - phase))))
    errors = np.array(errors)
    assert np.all((errors[:-1] / errors[1:]) > 3.7)
    assert np.max(errors[-1]) < 1.5e-6


@pytest.mark.parametrize("radial", [False, True])
def test_susceptibility_shape_failure_keeps_geometry_on_midpoint_call(radial):
    if radial:
        grid = paraxial.RadialQDHTGrid(.003, 32)
        initial, run, target = paraxial.gaussian_radial_field, paraxial.propagate_axisymmetric, "radial grid"
    else:
        grid = paraxial.ParaxialGrid.square(.003, 32)
        initial, run, target = paraxial.gaussian_field, paraxial.propagate, "grid"
    field = initial(grid, .0001, .00053, 795e-9)
    values = iter([1e-6j, np.zeros(3)])
    with pytest.raises(ValueError, match=f"^susceptibility must broadcast to {target} shape$"):
        run(field, grid, wavelength_m=795e-9, length_m=.01, steps=1,
            susceptibility=lambda _: next(values))
