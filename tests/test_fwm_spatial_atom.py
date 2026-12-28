"""Author checks for the finite-age Zeeman24 solver (backend only)."""

import numpy as np
import pytest

from gabes import fwm_zeeman_response as stationary
from gabes import fwm_spatial_atom as atom
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup


SIM = comparison_setup("Sim", radius_m=.012)
T, D, BETA = SIM.temperature_k, SIM.detuning_rad_s, SIM.beat_rad_s
OMEGA = 2*np.pi*300e6


def drive(t):
    return np.broadcast_to(np.eye(2, dtype=complex), (len(t), 2, 2))


def relative(actual, expected):
    return np.linalg.norm(actual-expected) / np.linalg.norm(expected)


def test_thermal_boundary_no_reset_and_dark_state():
    t = np.linspace(0., 8e-6, 33)
    history = atom.evolve_atom(T, D, BETA, t, np.zeros_like(t))
    assert history.weak_polarization is None
    assert history.diagnostics["state_valid"]
    assert np.max(abs(history.density - np.diag(np.r_[np.ones(12)/12, np.zeros(12)]))) < 1e-14
    assert not np.any(history.pump_polarization)
    model = atom._blocks(T).model
    assert model.provenance["transit_reset_rate_rad_s"] == 0.
    assert model.provenance["ground_hyperfine_dephasing_rate_rad_s"] > 0.
    assert model.provenance["optical_elastic_dephasing_rate_rad_s"] > 0.


@pytest.mark.parametrize("mode", stationary.EMISSION_MODES)
def test_exponential_age_average_is_stationary_reset_both_columns(mode):
    # Integrating gamma*exp(-gamma*t) times the exact transient equations
    # gives a triangular Laplace solve at gamma. Only the reference has a
    # physical transit reset. This tests both generators and sources.
    decay = 2*np.pi*84e3
    blocks = atom._blocks(T, mode)
    p, w = atom._generators(blocks, D, BETA)
    p += OMEGA*blocks.pump[2]
    w += OMEGA*blocks.weak[2]
    r = np.linalg.solve(decay*np.eye(len(p))-p, decay*blocks.initial)
    y = np.linalg.solve(decay*np.eye(len(w))-w, (blocks.sources @ r).T)
    ref = stationary.prepare_pump(OMEGA, [D], T=T, transit_rate=decay, emission_mode=mode)
    chi = stationary.evaluate_prepared(ref, [SIM.delta_rad_s], use_mirror_symmetry=False)
    pump = ref.pump_state[0].ravel()[blocks.model.sectors[0]]
    assert relative(blocks.basis @ r, pump) < LIMITS.exponential_age
    assert relative(blocks.readout @ y, chi.chi_matrix[0, 0]) < LIMITS.exponential_age


@pytest.mark.parametrize("mode", stationary.EMISSION_MODES)
def test_long_residence_300_mhz_matches_uniform_no_reset(mode):
    # Resolve the abrupt thermal entry before following the slow dynamics.
    # 1 ms is >20 of the 49 us slowest pump relaxation times here.
    t = np.r_[0., np.geomspace(3e-9, 1e-3, 256)]
    h = atom.evolve_atom(T, D, BETA, t, np.full_like(t, OMEGA), drive(t), emission_mode=mode)
    assert h.diagnostics["state_valid"]
    ref = stationary.prepare_pump(OMEGA, [D], T=T, transit_rate=0., emission_mode=mode)
    chi = stationary.evaluate_prepared(ref, [SIM.delta_rad_s], use_mirror_symmetry=False)
    assert relative(h.density[-1], ref.pump_state[0]) < LIMITS.relative_uniform
    assert relative(h.weak_polarization[-1], chi.chi_matrix[0, 0]) < LIMITS.relative_uniform
    assert not np.any(h.weak_polarization[0])


def test_complex_transient_pairing_gauge_and_time_refinement():
    def sampled(n):
        t = np.linspace(0., 20e-12, n+1)
        x = t/t[-1]
        pump = OMEGA*(1 + .2j*x)
        weak = np.exp(.13j*x[:, None, None])*np.array([[1., -.1j], [.7j, 1.+.4j]])
        return t, pump, weak

    t, pump, weak = sampled(128)
    a = atom.evolve_atom(T, D, BETA, t, pump, weak)
    b = atom.evolve_atom(T, D, -BETA, t, pump, weak[:, ::-1].conj())
    assert relative(b.weak_polarization, a.weak_polarization[:, ::-1].conj()) < LIMITS.pairing
    rot = np.exp(1j*.53)
    rows = np.array([rot, rot.conjugate()])[:, None]
    g = atom.evolve_atom(T, D, BETA, t, pump*rot, weak*rows)
    assert relative(g.pump_polarization, rot*a.pump_polarization) < LIMITS.pairing
    assert relative(g.weak_polarization, rows*a.weak_polarization) < LIMITS.pairing
    half = atom.evolve_atom(T, D, BETA, *sampled(256))
    for h in (a, b, g, half):
        assert h.diagnostics["state_valid"]
        assert h.diagnostics["max_response_trace_error"] <= LIMITS.trace
    for attr in ("pump_polarization", "weak_polarization"):
        assert relative(getattr(a, attr), getattr(half, attr)[::2]) < LIMITS.relative_time_step


def test_nonzero_signed_grating_velocity_equivalent_to_shifted_beat():
    t = np.linspace(0., 1e-9, 1025)
    v = np.array([192., 0., -33.])
    k0, ks, kc = SIM.wavevectors_rad_m
    deff = D-k0@v
    phase = SIM.grating_phases(t[:, None]*v)
    assert abs(phase[-1, 0]-1) > 1e-3
    pump = np.zeros_like(t)
    full = atom.evolve_atom(T, deff, BETA, t, pump, drive(t)*phase[:, :, None])
    for j, q in enumerate((ks-k0, k0-kc)):
        ref = atom.evolve_atom(T, deff, BETA-q@v, t, pump, drive(t))
        assert relative(full.weak_polarization[:, j, j] * phase[:, j].conj(),
                        ref.weak_polarization[:, j, j]) < LIMITS.relative_time_step


def test_dark_drive_and_coarse_unphysical_state_flagged():
    t = np.linspace(0., 2e-6, 3)
    h = atom.evolve_atom(T, D, BETA, t, np.full_like(t, OMEGA), np.zeros_like(drive(t)))
    assert not np.any(h.weak_polarization)
    # A single 1 us entry step under a suddenly applied pump breaks PSD.
    # The reference must expose this instead of projecting the density.
    assert h.diagnostics["minimum_pump_eigenvalue"] < LIMITS.min_eigenvalue
    assert not h.diagnostics["state_valid"]


@pytest.mark.parametrize("times,pump,weak", [
    ([0., 0.], [1., 2.], None), ([0., 1.], [np.nan, 1.], None),
    ([1., 2.], [1., 1.], None), ([0., 1.], [1.], None),
    ([0., 1.], [1., 1.], np.ones((2, 2))),
])
def test_invalid_samples(times, pump, weak):
    with pytest.raises(ValueError):
        atom.evolve_atom(T, D, BETA, times, pump, weak)
