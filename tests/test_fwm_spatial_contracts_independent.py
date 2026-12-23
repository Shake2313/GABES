"""Checks of the spatial reference contracts written by the checker, not the author.

Reference values are typed here (Steck 85Rb D1) or derived in the test; the
module under test is never its own oracle.
"""
import math

import numpy as np
import pytest

from gabes.fwm_spatial_contracts import LIMITS, Beam, Cell, Path, Setup, comparison_setup

C = 299792458.0
NU_D1 = 377.107385690e12          # fine-structure centroid
A_S, A_P = 1011.910813e6, 120.527e6
HFS_G, HFS_E = 3*A_S, 3*A_P       # I = 5/2, J = 1/2
F2_TO_F3 = NU_D1 + 7/12*HFS_G + 5/12*HFS_E
LABELS = ("P", "C", "D", "Sim")


def _setup(**changes):
    values = dict(temperature_k=380., detuning_rad_s=2*np.pi*.9e9, delta_rad_s=2*np.pi*8e6,
                  pump_power_w=.6, seed_power_w=8e-6, cell=Cell(.0125, .004),
                  pump=Beam(530e-6, .006, .006), probe=Beam(330e-6, .006, .006, angle_rad=.0056),
                  conjugate=Beam(330e-6, .006, .006, angle_rad=-.0056))
    return Setup(**{**values, **changes})


def test_optical_frequencies_against_typed_steck_values():
    nu = C/_setup().wavelengths_m
    pump = F2_TO_F3 + .9e9
    expected = np.array([pump, pump - HFS_G + 8e6, pump + HFS_G - 8e6])
    np.testing.assert_allclose(nu - NU_D1, expected - NU_D1, rtol=0., atol=2e4)


def test_grating_phases_by_demodulating_moving_atom_fields():
    """Build the lab phases of all fields along a path; divide out the pump."""
    s = _setup()
    kp, ks, kc = s.wavevectors_rad_m
    wp, ws, wc = 2*np.pi*C/s.wavelengths_m
    path = Path((1e-4, -2e-4, .003), (150., -90., -210.), 3e-6, 1.)
    t = np.linspace(0., 3e-6, 200)
    r = path.at(t)
    # The seed drives e<-g like the pump. The conjugate drives g<-e, so its
    # complex conjugate accompanies the conjugated pump carrier.
    seed = r @ (ks - kp) - (ws - wp)*t
    conj = -(r @ (kc - kp)) + (wc - wp)*t
    slow = -s.beat_rad_s*t
    expected = np.exp(1j*np.stack((seed - slow, conj - slow), axis=-1))
    np.testing.assert_allclose(s.grating_phases(r), expected, atol=2e-6)


@pytest.mark.parametrize("label", LABELS)
def test_cross_element_carries_the_whole_vacuum_mismatch(label):
    s = comparison_setup(label, radius_m=.01)
    p, k, c = s.wavevectors_rad_m
    r = np.array([[3e-5, 7e-5, .7*s.cell.length_m]])
    u = s.grating_phases(r)[0]
    np.testing.assert_allclose(u[0].conj()*u[1], np.exp(1j*(r[0] @ (2*p - k - c))), atol=1e-12)
    # Magnitude from geometry alone: k*theta^2*L for equal wavelengths.
    theta = s.probe.angle_rad
    phase = (2*p - k - c)[2]*s.cell.length_m
    assert phase == pytest.approx(2*np.pi/795e-9*theta**2*s.cell.length_m, rel=2e-3)
    assert phase > 0.


def test_wavevector_direction_matches_the_declared_axis():
    s = _setup()
    for beam, k in zip((s.pump, s.probe, s.conjugate), s.wavevectors_rad_m):
        assert k[0]/k[2] == pytest.approx(math.tan(beam.angle_rad), abs=1e-15)
        assert k[1] == 0.


@pytest.mark.parametrize("label,opd_mhz_from_f2p,paper_delta,temp,angle", [
    ("P", -687., 16., 89., .45), ("C", -771., 16., 89., .45)])
def test_kim_points_from_the_values_printed_in_the_paper(label, opd_mhz_from_f2p, paper_delta,
                                                         temp, angle):
    """The paper refers the pump to F'=2 and has the opposite sign of delta."""
    s = comparison_setup(label, radius_m=.01)
    assert s.detuning_rad_s/2e6/np.pi == pytest.approx(opd_mhz_from_f2p - HFS_E/1e6, abs=.01)
    assert s.delta_rad_s/2e6/np.pi == pytest.approx(-paper_delta)
    assert s.temperature_k - 273.15 == pytest.approx(temp)
    assert math.degrees(s.probe.angle_rad) == pytest.approx(angle)
    assert math.degrees(s.conjugate.angle_rad) == pytest.approx(-angle)
    assert (s.pump_power_w, s.pump.waist_m, s.probe.waist_m, s.cell.length_m) == pytest.approx(
        (1., 950e-6, 300e-6, .012))


def test_deposit_rule_gives_unit_density_for_a_free_thermal_gas():
    """Volume-uniform atoms see chords in proportion to flux times duration."""
    cell = Cell(.004, .001)
    rng = np.random.default_rng(7)
    n = 20000
    rho = cell.radius_m*np.sqrt(rng.random(n))
    phi = 2*np.pi*rng.random(n)
    inside = np.column_stack((rho*np.cos(phi), rho*np.sin(phi), cell.length_m*rng.random(n)))
    v = rng.normal(0., 193., (n, 3))
    # Own chord intersection, independent of node E.
    a = v[:, 0]**2 + v[:, 1]**2
    b = inside[:, 0]*v[:, 0] + inside[:, 1]*v[:, 1]
    root = np.sqrt(b*b - a*(rho**2 - cell.radius_m**2))
    tz = np.sort(np.stack(((0. - inside[:, 2])/v[:, 2],
                           (cell.length_m - inside[:, 2])/v[:, 2])), axis=0)
    start = np.maximum((-b - root)/a, tz[0])
    stop = np.minimum((-b + root)/a, tz[1])
    counts = np.zeros((2, 4))
    edges = np.linspace(0., cell.length_m, 5)
    for i in range(n):
        path = Path(inside[i] + start[i]*v[i], v[i], stop[i] - start[i], 1./n)
        t = (np.arange(16) + .5)/16*path.duration_s
        r = path.at(t)
        radial = (np.hypot(r[:, 0], r[:, 1]) > cell.radius_m/math.sqrt(2)).astype(int)
        axial = np.clip(np.digitize(r[:, 2], edges) - 1, 0, 3)
        np.add.at(counts, (radial, axial), path.weight/16)
    density = counts*cell.volume_m3/(cell.volume_m3/8)
    np.testing.assert_allclose(density, 1., atol=.04)


def test_agreed_limits_are_the_frozen_ones():
    assert (LIMITS.trace, LIMITS.hermiticity, LIMITS.min_eigenvalue, LIMITS.pairing) == (
        1e-10, 1e-10, -1e-9, 1e-10)
    assert (LIMITS.exponential_age, LIMITS.relative_uniform, LIMITS.relative_time_step) == (
        1e-10, 1e-6, 1e-5)
    assert (LIMITS.power_balance, LIMITS.residual, LIMITS.iterations) == (1e-3, 1e-6, 100)
    assert (LIMITS.log_gain_change, LIMITS.transfer_change) == (.02, .02)
    assert (LIMITS.weak_fraction, LIMITS.budget_fraction) == (.01, 1.)
    assert (LIMITS.pilot_seconds, LIMITS.pilot_bytes, LIMITS.pilot_workers) == (600, 4*1024**3, 4)
    assert (LIMITS.relative_boundary_hit, LIMITS.relative_occupancy, LIMITS.mode) == (
        1e-10, .02, 1e-10)


def test_path_accepts_its_own_end_points_and_rejects_bad_input():
    path = Path((0., 0., 0.), (10., 0., 100.), 3e-6, .1)
    np.testing.assert_allclose(path.at([0., path.duration_s])[1], (3e-5, 0., 3e-4))
    with pytest.raises(ValueError):
        path.at(np.nan)
    with pytest.raises(ValueError):
        Path((0., 0., 0.), (0., 0., 0.), 1e-6, -1e-3)
