"""Checker's tests for SI sources, Doppler direction and local deposition."""
import math

import numpy as np
import pytest

from gabes import hyperfine
from gabes.fwm_spatial_beams import transverse_crossing_paths
from gabes.fwm_spatial_contracts import Path, comparison_setup
from gabes.fwm_spatial_history import chord_times, path_response, transverse_occupancy

C, GAMMA = 299792458.0, 2*np.pi*5.75e6
SIM = comparison_setup("Sim", radius_m=.01)


def test_absolute_strength_from_the_einstein_coefficient():
    """At first the medium obeys dS/dt = i N pi c^3 Gamma/omega^3 E.

    For J=1/2 to J'=1/2 the ground-averaged x or y dipole squared is
    pi eps0 hbar c^3 Gamma/omega^3, whatever the hyperfine structure. The
    conjugate-star row grows with the opposite sign.
    """
    duration = 2e-13
    path = Path((1e-4, 0., .005), (100., -50., 80.), duration, 1.)
    t = np.linspace(0., duration, 65)
    small = 1e-3
    drive = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    got = path_response(SIM, path, t, np.full(len(t), small), drive)
    omega = 2*np.pi*377.107385690e12
    density = hyperfine.number_density(SIM.temperature_k)
    rate = density*np.pi*C**3*GAMMA/omega**3
    assert got.pump_source[-1]/small == pytest.approx(1j*rate*duration, rel=5e-3)
    weak = got.weak_source[-1]
    assert weak[0, 0] == pytest.approx(1j*rate*duration, rel=5e-3)
    assert weak[1, 1] == pytest.approx(-1j*rate*duration, rel=5e-3)
    assert abs(weak[0, 1]) + abs(weak[1, 0]) < 1e-6*abs(weak[0, 0])


def test_atoms_moving_with_a_blue_pump_are_the_resonant_ones():
    """A pump 0.9 GHz above resonance is absorbed at v_z = +lambda*0.9 GHz."""
    v0 = SIM.wavelengths_m[0]*.9e9
    t = np.linspace(0., 2e-7, 4001)

    def absorption(vz):
        path = Path((0., 0., .006), (0., 0., vz), t[-1], 1.)
        return path_response(SIM, path, t, np.full(len(t), 1e-3)).pump_source[-1].imag

    centre = absorption(v0)
    assert centre > 50*absorption(-v0) > 0.
    width = 795e-9*20e6
    assert centre > absorption(v0 + width) and centre > absorption(v0 - width)


def test_pixel_density_away_from_the_centre():
    paths = transverse_crossing_paths(SIM.pump, SIM.temperature_k, z_m=.006, n_impact=96,
                                      n_speed=8, n_axial=1, n_azimuth=24, speed_cut=6.)
    r = paths.support_radius_m
    # One axial node carries its own weight; divide it out by the total.
    x = np.array([.2, .35, .5])*r
    y = np.array([-.6, -.3, -.1])*r
    density = transverse_occupancy(paths, x, y)/paths.total_weight
    np.testing.assert_allclose(density, 1., atol=.03)


def test_face_hits_conserve_time_and_follow_the_path():
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(-1e-3, 1e-3, 7))
    y = np.sort(rng.uniform(-1e-3, 1e-3, 6))
    z = np.linspace(0., .0125, 9)
    for _ in range(50):
        path = Path(rng.uniform((-2e-3, -2e-3, 0.), (2e-3, 2e-3, .0125)),
                    rng.normal(0., 193., 3), rng.uniform(1e-6, 4e-5), .1)
        t, ids = chord_times(path, x, y, z, steps=5)
        assert t[0] == 0. and t[-1] == path.duration_s and np.all(np.diff(t) > 0)
        for a, b, (k, j, i) in zip(t[:-1], t[1:], ids):
            for s in (.02, .5, .98):
                p = path.at(a + s*(b - a))
                inside = (x[0] < p[0] < x[-1]) and (y[0] < p[1] < y[-1]) and (z[0] < p[2] < z[-1])
                if i < 0:
                    assert not inside
                else:
                    assert x[i] <= p[0] <= x[i+1] and y[j] <= p[1] <= y[j+1]
                    assert z[k] <= p[2] <= z[k+1]
    assert math.isfinite(t[-1])
