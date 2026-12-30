"""Jones vectors and polarization-optic matrices in one place (gabes.jones).

Part 1: the moved code returns, bit for bit, what sabes.beamstate and sabes.devices
computed on public main da33057 (the old expressions are written out below).
Part 2: the handedness agrees with gabes.psr_conventions, so no convention changed.
Tolerance for part 2, stated first: 4e-15 per component (psr_conventions takes the
angle in degrees; the round trip of angles up to 2 pi costs a few ulps).
"""
import math

import numpy as np

from gabes import jones as J
from gabes import psr_conventions as P

RNG = np.random.default_rng(20261230)
ANGLES = RNG.uniform(-2*math.pi, 2*math.pi, 2000)
VECTORS = [J.normalize_jones(v) for v in (RNG.normal(size=(500, 2)) + 1j*RNG.normal(size=(500, 2)))]


def _old_rotation(diagonal, angle_rad):
    a, b = diagonal
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return ((a * c * c + b * s * s, (a - b) * c * s), ((a - b) * c * s, a * s * s + b * c * c))


def test_the_moved_matrices_are_the_old_ones():
    for a in ANGLES.tolist():
        c, s = math.cos(2.0 * a), math.sin(2.0 * a)
        assert J.half_wave_matrix(a) == ((c, s), (s, -c))
        assert J.quarter_wave_matrix(a) == _old_rotation((1.0 + 0j, 1j), a)
        for ratio in (0.5, 1e3, 1e5):
            leak = math.sqrt(1.0 / max(float(ratio), 1.0))
            assert J.polarizer_matrix(a, ratio) == _old_rotation((1.0 + 0j, complex(leak)), a)
        deg = math.degrees(a)
        r = math.radians(float(deg))
        assert J.linear_jones(deg) == (complex(math.cos(r)), complex(math.sin(r)))


def test_projection_and_application_are_the_old_ones():
    for v, axis in zip(VECTORS, VECTORS[1:]):
        assert J.projected_fraction(v, axis) == abs(
            v[0] * axis[0].conjugate() + v[1] * axis[1].conjugate()) ** 2
        m = J.quarter_wave_matrix(0.3)
        out = (m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1])
        fraction = abs(out[0]) ** 2 + abs(out[1]) ** 2
        norm = math.hypot(abs(out[0]), abs(out[1]))
        assert J.apply_jones_matrix(v, m) == (fraction, (out[0] / norm, out[1] / norm))
    assert J.apply_jones_matrix(J.JONES_H, ((0, 0), (0, 0))) == (0.0, J.JONES_H)


def test_handedness_agrees_with_psr_conventions():
    for a in ANGLES[:500].tolist():
        _, ours = J.apply_jones_matrix(J.JONES_H, J.quarter_wave_matrix(a))
        theirs = P.qwp_jones(math.degrees(a))
        assert np.max(np.abs(np.array(ours) - theirs)) <= 4e-15
    _, circular = J.apply_jones_matrix(J.JONES_H, J.quarter_wave_matrix(math.pi / 4))
    assert math.isclose(2 * (circular[0].conjugate() * circular[1]).imag, -1.0, abs_tol=4e-15)
    assert P.jones_polarization_angles(np.array(circular))[1] < 0


def test_linear_states_and_half_wave_rotation_agree_with_psr_conventions():
    for a in ANGLES[:500].tolist():
        ours = np.array(J.linear_jones(math.degrees(a)))
        theirs = P.jones_from_angles(a)
        assert np.max(np.abs(ours - theirs)) <= 4e-15
        _, turned = J.apply_jones_matrix(J.JONES_H, J.half_wave_matrix(a / 2))
        azimuth, ellipticity = P.jones_polarization_angles(np.array(turned))
        wrapped = (a + math.pi / 2) % math.pi - math.pi / 2
        assert abs(ellipticity) <= 4e-15
        assert min(abs(azimuth - wrapped), math.pi - abs(azimuth - wrapped)) <= 1e-14
