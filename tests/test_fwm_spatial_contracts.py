"""Author checks on the backend spatial reference contracts."""
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from gabes import constants
from gabes.fwm_spatial_contracts import LIMITS, Beam, Cell, Path, comparison_setup
from gabes.schemes.fwm.phase_matching import seeded_option_a_wavenumbers


@pytest.mark.parametrize("label,opd,delta,temp,phase", [
    ("P", -1.04858, -16, 89, 5.85), ("C", -1.13258, -16, 89, 5.85),
    ("D", -1.04858, 26, 91, 7.22), ("Sim", .9, 8, 107, 3.08),
])
def test_carrier_gauge(label, opd, delta, temp, phase):
    s = comparison_setup(label, radius_m=.012)
    assert s.temperature_k == pytest.approx(temp + 273.15)
    beat = delta*2*np.pi*1e6 - constants.OMEGA_HF
    assert s.beat_rad_s == pytest.approx(beat)
    k = seeded_option_a_wavenumbers(opd, opd + beat/(2*np.pi*1e9))
    np.testing.assert_allclose(np.linalg.norm(s.wavevectors_rad_m, axis=1), k, rtol=2e-15)
    np.testing.assert_allclose(s.wavelengths_m, 2*np.pi/np.array(k))
    z = np.linspace(0, s.cell.length_m, 101)
    u = s.grating_phases(np.column_stack((0*z, 0*z, z)))
    mismatch = np.unwrap(np.angle(u[:, 1]*u[:, 0].conj()))
    assert mismatch[-1] == pytest.approx(phase, abs=.012)
    np.testing.assert_allclose(abs(u), 1., atol=1e-15)


def test_chord_and_two_independent_beats():
    s = comparison_setup("Sim", radius_m=.005)
    v = np.array([119., -54., -180.])
    p = Path([0., 0., .003], v, 2e-6, .5)
    v[0] = -50
    t = np.array([0., 1e-9])
    u = s.grating_phases(p.at(t))
    q = s.wavevectors_rad_m[1:] - s.wavevectors_rad_m[0]
    np.testing.assert_allclose(np.angle(u[1]/u[0])/t[1],
                               (q @ p.velocity_m_s)*[1, -1], rtol=1e-10)
    np.testing.assert_allclose(p.at(0.), p.position_m)
    with pytest.raises(ValueError):
        p.at(3e-6)
    assert s.cell.sampled(.002).volume_m3 == pytest.approx(.16*s.cell.volume_m3)
    with pytest.raises(ValueError):
        s.cell.sampled(.006)


def test_domain_and_gate_integrity():
    s = comparison_setup("P", radius_m=.01)
    assert LIMITS.iterations == 100
    with pytest.raises(FrozenInstanceError):
        LIMITS.residual = .1
    for invalid in (dict(pump=s.probe), dict(temperature_k=0), dict(delta_rad_s=np.inf),
                    dict(delta_rad_s=constants.OMEGA_HF), dict(seed_power_w=-1)):
        with pytest.raises(ValueError):
            replace(s, **invalid)
    with pytest.raises(TypeError):
        replace(s, transit_rate=1.)
    with pytest.raises(ValueError):
        Path([1, 2], [0, 0, 1], 1., 1.)
    with pytest.raises(ValueError):
        Beam(-1., 0., 0.)
    with pytest.raises(ValueError):
        Cell(1., np.nan)
