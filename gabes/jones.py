"""Jones vectors and the matrices of the polarization optics.

Moved here from ``sabes.beamstate`` and ``sabes.devices`` so that GABES holds one
copy; the formulas are unchanged. Basis (x, y) with x the transmission axis of a
polarizer at 0 degrees, the carrier along +z.

Handedness agrees with ``gabes.psr_conventions``: a quarter-wave plate at angle a
takes x-polarized light to (cos^2 a + i sin^2 a, (1 - i) sin a cos a), the field of
``psr_conventions.qwp_jones`` and the magneto solver; at a = 45 degrees that is
S3 = 2 Im(Ex* Ey) = -1. Tests: tests/test_jones.py.
"""
import math

#: The two linear basis states.
JONES_H = (1.0 + 0j, 0.0 + 0j)
JONES_V = (0.0 + 0j, 1.0 + 0j)


def normalize_jones(jones):
    """Unit-norm Jones vector. Power lives in the spectrum, not in this vector."""
    ex, ey = complex(jones[0]), complex(jones[1])
    norm = math.hypot(abs(ex), abs(ey))
    if norm <= 0.0:
        raise ValueError("Jones vector has zero norm")
    return (ex / norm, ey / norm)


def linear_jones(angle_deg):
    """Linear polarization at `angle_deg` from the transmission axis x."""
    a = math.radians(float(angle_deg))
    return (complex(math.cos(a)), complex(math.sin(a)))


def apply_jones_matrix(jones, matrix):
    """(transmitted power fraction, renormalized Jones vector) for a 2x2 matrix.

    Returning the fraction separately keeps the Jones vector a pure direction:
    the loss it implies is applied where power is tracked.
    """
    (m00, m01), (m10, m11) = matrix
    ex, ey = jones
    out = (m00 * ex + m01 * ey, m10 * ex + m11 * ey)
    fraction = abs(out[0]) ** 2 + abs(out[1]) ** 2
    if fraction <= 0.0:
        # Fully extinguished: keep the incoming direction so the state stays
        # well-formed; the caller multiplies the power by 0.
        return 0.0, jones
    return fraction, normalize_jones(out)


def projected_fraction(jones, axis):
    """Fraction of the power whose polarization lies along the Jones vector `axis`."""
    return abs(jones[0] * axis[0].conjugate() + jones[1] * axis[1].conjugate()) ** 2


def rotated_diagonal(diagonal, angle_rad):
    """R(theta) . diag(a, b) . R(-theta) as a nested tuple."""
    a, b = diagonal
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return ((a * c * c + b * s * s, (a - b) * c * s),
            ((a - b) * c * s, a * s * s + b * c * c))


def half_wave_matrix(angle_rad):
    """Half-wave plate with its fast axis at `angle_rad`: a mirror about that axis."""
    c, s = math.cos(2.0 * angle_rad), math.sin(2.0 * angle_rad)
    return ((c, s), (s, -c))


def quarter_wave_matrix(angle_rad):
    """Quarter-wave plate with its fast axis at `angle_rad` (slow axis delayed by i)."""
    return rotated_diagonal((1.0 + 0j, 1j), angle_rad)


def polarizer_matrix(angle_rad, extinction_ratio):
    """Polarizer at `angle_rad` whose crossed axis passes 1/extinction of the power."""
    leak_amp = math.sqrt(1.0 / max(float(extinction_ratio), 1.0))
    return rotated_diagonal((1.0 + 0j, complex(leak_amp)), angle_rad)
