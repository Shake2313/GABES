"""Pump-seed angle in the reduced thermal noise cell.

A crossed vacuum pair has ``Delta_k = 2 k_pump-k_probe-k_conjugate != 0``, while
the atomic solver needs one Raman phase, i.e. a closed triad. With the conjugate
direction set by transverse momentum the mismatch is purely axial. It then
belongs to the Maxwell phase, and the atoms see a closed triad that keeps the
transverse Raman Doppler shift. What the split neglects is the loop Doppler
shift ``Delta_k v_z``; solving with two different closed triads bounds it.
"""

import numpy as np

from .. import constants as c
from ..quantum.contracts import AnalysisFrequencyAxis
from ..quantum.readout import bright_seed_cell
from ..quantum.traveling import LocalNambuGenerator, with_axial_mismatch
from .kinetic import CarrierGeometry, kinetic_local_field
from .normalization import optical_carriers

AXIAL_SHARES = {"conjugate": (0., 0., 1.), "probe": (0., 1., 0.), "both": (0., .5, .5)}


def vacuum_recoil_pair(inputs, *, probe_angle_rad):
    """Vacuum beams with ``k_c sin(theta_c) = k_p sin(theta_p)``; only an axial mismatch is left."""
    angle = float(probe_angle_rad)
    if not np.isfinite(angle) or abs(angle) >= np.pi/2:
        raise ValueError("forward finite probe angle required")
    k = optical_carriers(inputs.detunings)/c.C_LIGHT
    recoil = np.arcsin(k[1]*np.sin(angle)/k[2])
    return CarrierGeometry(
        [[0., 0., k[0]], [k[1]*np.sin(angle), 0., k[1]*np.cos(angle)],
         [-k[1]*np.sin(angle), 0., k[2]*np.cos(recoil)]],
        "declared vacuum plane waves; conjugate direction from transverse momentum balance")


def axial_split(geometry, *, absorb="conjugate"):
    """``(closed atomic geometry, axial mismatch for Maxwell)`` of a crossed vacuum pair.

    ``absorb`` names the wavevector that takes the mismatch in the atomic frame.
    The choice is not physical. A transverse mismatch cannot enter the axial
    envelope phase and is refused.
    """
    if absorb not in AXIAL_SHARES:
        raise ValueError(f"absorb must be one of {tuple(AXIAL_SHARES)}")
    k, mismatch = geometry.wavevectors_rad_m, geometry.mismatch_rad_m
    if np.linalg.norm(mismatch[:2]) > 1e-9*np.linalg.norm(k[0]):
        raise ValueError("transverse momentum mismatch cannot enter the axial Maxwell phase")
    # The whole vector is moved so that transverse roundoff closes as well.
    closed = k+np.array(AXIAL_SHARES[absorb])[:, None]*mismatch
    return (CarrierGeometry(closed, f"{geometry.source}; axial mismatch moved to Maxwell, absorbed by {absorb}"),
            float(mismatch[2]))


def main_sector(local):
    """The ``(a_probe, a_conjugate^dagger)`` block of a pump-only four-coordinate generator.

    With a pump-only atomic state the generator has no element between this
    block and its companion; anything else is refused, not dropped.
    """
    keep, rest = [0, 3], [1, 2]
    for matrices in (local.drift, local.noise_greater, local.noise_lesser):
        cross = max(np.max(np.abs(matrices[:, keep][:, :, rest])), np.max(np.abs(matrices[:, rest][:, :, keep])))
        if cross > 1e-10*np.max(np.abs(matrices)):
            raise ValueError("the companion sector is coupled; a pump-only generator is required")
    block = np.ix_(range(len(local.drift)), keep, keep)
    return LocalNambuGenerator(
        local.frequency_axis, (1, -1), ("probe", "conjugate"), local.drift[block],
        np.stack([noise[block] for noise in local.noise_greater_by_reservoir]),
        np.stack([noise[block] for noise in local.noise_lesser_by_reservoir]), local.reservoir_names)


def crossed_pump_cell(inputs, geometry, quadrature, detector, *, axial_mismatch_rad_m,
                      convention="uniform-zeeman-rms"):
    """``kinetic.thermal_pump_cell`` for a split geometry; equal to it at zero angle."""
    rf = detector.analysis_axis.omega_rad_s
    axis = AnalysisFrequencyAxis(np.unique(np.r_[-rf, 0., rf]))
    local = kinetic_local_field(inputs, geometry, quadrature, axis, convention=convention, retain_classes=False)
    generator = with_axial_mismatch(main_sector(local["generator"]), axial_mismatch_rad_m)
    omega = optical_carriers(inputs.detunings)[1:]
    seed = np.sqrt(inputs.seed_power_W/(c.HBAR*omega[0]))*np.exp(1j*inputs.seed_phase_rad)
    cell = bright_seed_cell(generator, axis, inputs.length_m, seed, detector)
    powers = c.HBAR*omega*np.abs(cell["output_carriers_sqrt_flux"])**2
    return dict(cell, local=local, output_powers_W=powers,
                probe_power_gain=float(powers[0]/inputs.seed_power_W),
                conjugate_power_gain=float(powers[1]/inputs.seed_power_W),
                scope="uniform classical pump, thermal pump-state weak-field mean, bright detector; "
                      "closed atomic triad with the axial mismatch in the Maxwell phase")
