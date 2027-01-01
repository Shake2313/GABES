"""Independent local checks of the five effective equations in common_math_engine.md.

The alternative solves here are mathematical witnesses, not product dispatch.
Raw states near symmetry zeros are checked on their own state scale. The
small PSR stencil also checks cancellation separately from readout parity.
"""

import numpy as np
import pytest

from gabes import atoms, constants, core, field_ballistic, field_history
from gabes import magneto_multilevel as magneto
from gabes import psr, rydberg_electrometry
from gabes._sdirk import SDIRK_DIAGONAL, stage_work
from gabes.ballistic_pumping import BallisticProbe85D1, TrajectoryGrid
from gabes.quantum.diffusion import traceless_hermitian_basis
from gabes.schemes import absorption, fwm
from gabes.schemes.fwm.frequency import FREQUENCY, seeded_frequency
from gabes.schemes.rydberg import RydbergEITScheme


def _state_check(candidate, reference):
    scale = np.max(np.abs(reference))
    assert np.max(np.abs(candidate - reference)) <= 1e-12 * scale


def test_return_map_and_its_field_derivative_recover_the_rotation(monkeypatch):
    # The caller normally eliminates light first. Reverse only that step.
    original = magneto._reservoir_solution
    checked = []

    def eliminate_dark(light, dark, weights, a, b, mixing, trace, thermal, magnetic):
        assert a > 0 and b > 0 and mixing == "none" and len(weights) > 1
        eye = np.eye(len(trace))
        R = np.linalg.solve(b * eye - dark, b * eye)
        derivative = R @ magnetic @ R / b
        x, factors = core.stationary_factored(light + a * (R - eye), trace)
        dx = core.stationary_response(factors, x @ (magnetic + a * derivative).T)
        z = x @ R.T
        dz = dx @ R.T + x @ derivative.T
        expected = original(light, dark, weights, a, b, mixing, trace, thermal, magnetic)
        for actual, reference in zip((x, z, dx, dz), expected):
            _state_check(actual, reference)
        # The neglected return derivative and velocity dependence are both real.
        assert np.linalg.norm(dz - dx @ R.T) > 1e-3 * np.linalg.norm(dz)
        assert np.max(np.abs(z - weights @ z)) > 1e-6
        checked.append(len(weights))
        return x, z, dx, dz

    settings = dict(isotope="Rb87", intensity_mw_cm2=.02, velocity_mixing="none",
                    velocity_points=2, b_ut=.3, gamma_out_hz=3e4, gamma_in_hz=2e4,
                    ground_relaxation_hz=5e3, wall_relaxation_hz=2e3)
    direct = magneto.multilevel_response([-100.], **settings)
    mixed = magneto.multilevel_response([-100.], **dict(settings, velocity_mixing="complete"))
    monkeypatch.setattr(magneto, "_reservoir_solution", eliminate_dark)
    effective = magneto.multilevel_response([-100.], **settings)
    assert checked and effective["slope_valid"].all()
    for key in ("chi_plus", "chi_minus", "rotation_rad", "rotation_slope_rad_per_t"):
        np.testing.assert_allclose(effective[key], direct[key], rtol=1e-12, atol=0)
    assert not np.allclose(mixed["rotation_slope_rad_per_t"], direct["rotation_slope_rad_per_t"])


@pytest.mark.parametrize("detuning, step", [(400., 2.), (-100., .05)])
def test_psr_mirror_and_exact_ellipticity_tangent(detuning, step):
    angles = np.array([0., step, -step, step / 2, -step / 2])
    eps = -np.deg2rad(angles)
    responses = [
        magneto.multilevel_response(
            [detuning], isotope="Rb87", b_ut=0., qwp_deg=float(angle), doppler=False,
            gamma_in_hz=0., gamma_out_hz=0., ground_relaxation_hz=psr.DEFAULT_GROUND_RELAXATION_HZ,
            intensity_mw_cm2=psr.DEFAULT_INTENSITY_MW_CM2, temp_c=psr.DEFAULT_TEMP_C)
        for angle in angles
    ]
    plus = np.array([complex(r["chi_plus"][0, 0]) for r in responses])
    minus = np.array([complex(r["chi_minus"][0, 0]) for r in responses])
    probe = np.array([complex(r["chi_probe"][0, 0]) for r in responses])
    mirrored_plus, mirrored_minus = plus.copy(), minus.copy()
    mirrored_plus[[2, 4]], mirrored_minus[[2, 4]] = minus[[1, 3]], plus[[1, 3]]
    np.testing.assert_allclose(mirrored_plus, plus, rtol=1e-12, atol=0)
    np.testing.assert_allclose(mirrored_minus, minus, rtol=1e-12, atol=0)

    result = psr.compute_psr_response([detuning], doppler=False)
    assert result["tangent_valid"][0]
    assert result["tangent_relative_residual"][0] <= psr.TANGENT_RESIDUAL_LIMIT
    assert result["tangent_trace_error"][0] <= psr.TANGENT_TRACE_LIMIT
    np.testing.assert_allclose(result["tangent"]["chi_plus"][0], plus[0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["tangent"]["chi_minus"][0], minus[0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["tangent"]["chi_probe"][0], probe[0], rtol=1e-12, atol=0)

    k = 2 * np.pi * result["frequency_hz"] / constants.C_LIGHT
    rates = np.array([psr._stokes_rates(t, p, m, k) for t, p, m in zip(angles, plus, minus)])
    chi_probe = ((plus + minus) + (plus - minus) * np.sin(2 * eps)) / 2
    np.testing.assert_allclose(chi_probe, probe, rtol=1e-12, atol=0)
    scale = k * np.max(np.abs([minus, plus]))
    roundoff = 32 * np.finfo(float).eps * scale
    np.testing.assert_allclose(rates[:, 1], k * (minus - plus).real / 4, atol=roundoff, rtol=0)
    drift = k * np.cos(2 * eps) * (minus - plus).imag / 4
    np.testing.assert_allclose(rates[:, 2], drift, atol=roundoff, rtol=0)

    # Compare the finite-difference slopes at the stencil against the exact tangent.
    fine_g = (rates[3, 1] - rates[4, 1]) / (eps[3] - eps[4])
    fine_e = (rates[3, 2] - rates[4, 2]) / (eps[3] - eps[4])
    np.testing.assert_allclose(fine_g, result["g_per_m"][0], rtol=2e-3)
    np.testing.assert_allclose(fine_e, result["ellipticity_drift_per_m"][0], rtol=2e-3)

    def at_field(angle):
        return magneto.multilevel_response(
            [detuning], isotope="Rb87", b_ut=3., qwp_deg=angle, doppler=False,
            gamma_in_hz=0., gamma_out_hz=0., ground_relaxation_hz=1e3,
            intensity_mw_cm2=psr.DEFAULT_INTENSITY_MW_CM2, temp_c=psr.DEFAULT_TEMP_C)

    difference = at_field(-step)["chi_plus"] - at_field(step)["chi_minus"]
    assert abs(difference.item()) > 1e-6 * abs(plus[1])


def _stages(initial, step, free, drive, a1, a2, source):
    """SDIRK for z' = (free + a drive)z + a source, via first-stage slope."""
    d = SDIRK_DIAGONAL

    def solve(rhs, a):
        generator = free + a * drive
        left = np.eye(len(initial)) - d * step * generator
        return np.linalg.solve(left, rhs + d * step * a * source)

    first = solve(initial, a1)
    slope = (free + a1 * drive) @ first + a1 * source
    return first, solve(initial + (1 - d) * step * slope, a2)


def test_flight_displacement_restores_flux_photons_and_weak_limit():
    probe = BallisticProbe85D1(372.15)
    delta, waist, peak = -1114.23 * absorption.MHZ, .53e-3, 12.
    grid = TrajectoryGrid(nx=32, nb=2, nv=2, bcut=1.8, vcut=4.)
    steps, r1, r2, _, scale, flux = probe._measure(grid, waist)
    drive, obs = probe._drive(delta)
    thermal = probe.thermal
    np.testing.assert_array_equal(probe._free @ thermal, 0.)
    source = drive @ thermal
    net = excess = 0.
    off = probe.path(delta, [0.], [0.], 1e-8, accelerated=False)
    np.testing.assert_array_equal(off.populations[-1], thermal)
    assert off.absorbed_photons == 0.
    for b, v in np.ndindex(flux.shape):
        f, g = np.exp(-2 * r1[b]**2), np.exp(-2 * r2[b]**2)
        dt = steps[b] * scale[v]
        original = probe.path(delta, peak * f, peak * g, dt, accelerated=False)
        u = np.zeros_like(thermal)
        for i, h in enumerate(dt):
            previous = u
            first, u = _stages(previous, h, probe._free, peak * drive, f[i], g[i], source)
            p1, p = thermal + peak * first, thermal + peak * u
            _state_check(p, original.populations[i + 1])
            photons = stage_work(h, peak * f[i], obs @ p1, peak * g[i], obs @ p)
            net += flux[b, v] * photons
            excess += flux[b, v] * peak * stage_work(h, f[i], obs @ first, g[i], obs @ u)
            # Net absorbed photons = stored excitation change + spontaneous losses.
            excited = slice(probe._ng, None)
            stored = peak * (u - previous)[excited].sum()
            emitted = probe.manifold.gamma * stage_work(h, 1., p1[excited].sum(), 1., p[excited].sum())
            np.testing.assert_allclose(photons, stored + emitted, rtol=1e-12, atol=0)
            np.testing.assert_allclose(photons, original.absorbed_photons_per_step[i], rtol=1e-12, atol=0)
    area = np.pi * waist**2 / 2
    weak, finite = probe.cross_sections([delta], [0., peak], waist, grid=grid, accelerated=False)[:, 0]
    assert weak == probe.weak_cross_sections([delta])[0] * grid.weak_factor()
    np.testing.assert_allclose(probe.photon_energy_j * net / (area * peak), finite, rtol=1e-12, atol=0)
    np.testing.assert_allclose(probe.photon_energy_j * excess / area, finite - weak, rtol=1e-12, atol=0)


def test_field_flight_counts_use_amplitude_in_both_drive_and_observation():
    probe = field_ballistic.FieldBallisticProbe("Rb87", "D1", 372.15)
    ops = probe._operators(-100 * absorption.MHZ)
    drive = field_history.rabi_per_sqrt_intensity(ops) * ops.driver.toarray()
    peak, dt, a, b = 9., 1.2e-8, .2, .7
    root = np.sqrt(peak)
    rho1, rho2 = _stages(ops.initial, dt, ops.base.toarray(), drive, root * a, root * b, 0.)
    obs = ops.excited_population @ drive
    photons = stage_work(dt, root * a, obs @ rho1, root * b, obs @ rho2)
    arguments = [np.array([[value]]) for value in (a, b, dt, 0)]
    # _direct integrates photons per peak intensity, also defined at zero.
    values = field_ballistic._direct(ops, *arguments, np.ones(1), np.ones((1, 1)),
                                     np.array([0., root]), 1, None)
    zero = np.zeros_like(ops.initial)
    u1, u2 = _stages(zero, dt, ops.base.toarray(), 0. * drive, a, b, drive @ ops.initial)
    limit = stage_work(dt, a, obs @ u1, b, obs @ u2).real
    assert limit > 0
    np.testing.assert_allclose(values[0, 0], limit, rtol=1e-12, atol=0)
    np.testing.assert_allclose(peak * values[1, 0], photons.real, rtol=1e-12, atol=0)


def _lambda_blocks(generator):
    # Eliminate rho22 = 1 - rho00 - rho11, omitting its redundant rate.
    real = core.to_real_liouvillian(generator, 3)
    keep = [0, 1, 3, 4, 5, 6, 7, 8]
    matrix = real[np.ix_(keep, keep)]
    matrix[:, :2] -= real[keep, 2, None]
    rhs = -real[keep, 2]
    A, B = matrix[:4, :4], matrix[:4, 4:]
    C, D = matrix[4:, :4], matrix[4:, 4:]
    eliminated = np.linalg.solve(D, np.column_stack((C, rhs[4:])))
    return A - B @ eliminated[:, :4], rhs[:4] - B @ eliminated[:, 4], eliminated


def test_lambda_schur_recovers_optical_coherence_but_loses_affine_velocity():
    scheme = absorption.LambdaScheme("eit")
    scan = absorption.MHZ * np.array([-2., 0., 2.])
    params = dict(species=absorption.LAMBDA_GENERIC, doppler="off",
                  coupling_rabi_source=absorption.RABI_MANUAL, coupling_rabi_mhz=2.,
                  ground_relax_source=absorption.GROUND_MANUAL, buffer_ground_relax_khz=30.)
    raw = scheme._solve(params, scan)
    atom = atoms.lambda3(gamma_gg=30 * absorption.KHZ, gamma=raw["gamma"],
                         two_photon_doppler_ratio=raw["two_photon_k_ratio"])
    probe = absorption.PROBE_RABI * raw["gamma"]
    for delta, chi in zip(scan, raw["chi_bar"]):
        h = np.array([[0., 0., probe / 2], [0., -delta, absorption.MHZ],
                      [probe / 2, absorption.MHZ, -delta]])
        L = core.build_liouvillian(h, atom)
        reduced, rhs, eliminated = _lambda_blocks(L)
        x = np.linalg.solve(reduced, rhs)
        y = eliminated[:, 4] - eliminated[:, :4] @ x
        coeff = np.r_[x[:2], 1. - x[:2].sum(), x[2:], y]
        rho = (core.hermitian_basis(3) @ coeff).reshape(3, 3)
        _state_check(rho, core.steady_state_from_liouvillian(L, 3))
        np.testing.assert_allclose(np.trace(rho), 1., rtol=1e-15)
        np.testing.assert_allclose(rho[2, 0] / probe, chi, rtol=1e-12, atol=0)
        assert np.max(np.abs(L @ rho.ravel())) <= 1e-12 * raw["gamma"]
        lower, upper = (_lambda_blocks(L + sign * absorption.MHZ * atom.S_v)[0]
                        for sign in (-1, 1))
        assert np.max(np.abs(lower + upper - 2 * reduced)) > 1e-4 * np.max(np.abs(reduced))


def test_singular_elimination_block_can_hide_a_unique_full_solution():
    swap = np.array([[0., 1.], [1., 0.]])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(swap[1:, 1:], np.ones(1))
    np.testing.assert_array_equal(np.linalg.solve(swap, [1., 2.]), [2., 1.])


def test_finite_if_traceless_reconstruction_and_coherent_average():
    scheme = RydbergEITScheme()
    atom = scheme._atom(.15 * absorption.MHZ, .03 * absorption.MHZ)
    raw = dict(probe_rabi_mhz=.4, coupling_rabi_mhz=3., lo_rabi_mhz=2.)
    params = dict(scan_axis="Probe detuning", coupling_detuning_mhz=0.)
    h = scheme._hamiltonian_at_scan_detuning(raw, params, 1.7 * absorption.MHZ)
    base = core.build_liouvillian(h, atom)
    shifts = absorption.MHZ * np.array([-1.1, 0., .75])
    weights = np.array([.2, .5, .3])
    omega = .5 * absorption.MHZ
    operator = scheme._absorption_quadrature_operator()
    U = traceless_hermitian_basis(4).reshape(15, 16).T
    trace = np.eye(4).ravel()
    np.testing.assert_allclose(U.conj().T @ U, np.eye(15), rtol=0, atol=1e-15)
    assert np.max(np.abs(trace @ U)) <= np.finfo(float).eps
    hm = np.zeros((4, 4), complex)
    hm[3, 2] = .5
    phasors, static = [], []
    for shift in shifts:
        L = base + shift * atom.S_v
        assert np.max(np.abs(trace @ L)) <= 1e-15 * np.max(np.abs(L))
        direct = rydberg_electrometry.weak_signal_response_from_liouvillian(
            L, 4, omega, signal_transition=(2, 3))
        rho = direct.steady_state
        source = 1j * (hm @ rho - rho @ hm)
        assert np.trace(source) == 0.
        shifted = L + 1j * omega * np.eye(16)
        y = np.linalg.solve(U.conj().T @ shifted @ U, U.conj().T @ source.ravel())
        sideband = (U @ y).reshape(4, 4)
        np.testing.assert_allclose(sideband, direct.rho_minus_per_angular_rabi, rtol=1e-12, atol=0)
        np.testing.assert_allclose(sideband.conj().T, direct.rho_plus_per_angular_rabi, rtol=1e-12, atol=0)
        _state_check(shifted @ sideband.ravel(), source.ravel())
        phasors.append(2 * np.trace(operator @ sideband))
        # At DC the two drives coincide. Solve a trace-constrained derivative.
        _, factors = core.stationary_factored(L, trace)
        dc = core.stationary_response(factors, -(source + source.conj().T).ravel())
        static.append(np.trace(operator @ dc.reshape(4, 4)))

    average = weights @ phasors
    caller = scheme._velocity_averaged_if_phasor(base, atom, shifts, weights, omega, operator)
    np.testing.assert_allclose(average, caller, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.angle(average), np.angle(caller), rtol=1e-12, atol=0)
    assert abs(average) < .999 * (weights @ np.abs(phasors))
    assert abs(average - weights @ static) > .01 * abs(average)
    with pytest.raises(ValueError):
        rydberg_electrometry.weak_signal_response_from_liouvillian(
            base, 4, 0., signal_transition=(2, 3))


@pytest.mark.parametrize("lab", [-500., -8., 0., 16., 500.])
def test_red_seed_round_trip_includes_the_physical_carriers(lab):
    scheme = fwm.FWMScheme()
    params = scheme.with_frequency(scheme.defaults(), lab_tpd_mhz=lab)
    point = seeded_frequency(params)
    assert not {"lab_tpd_mhz", "f_eom_mhz", "internal_delta_mhz"} & params.keys()
    assert params["tpd"] == point["internal_delta_mhz"] == -lab
    spacing = point["f_eom_mhz"]
    assert scheme.with_frequency(scheme.defaults(), f_eom_mhz=spacing) == params
    opd = 900.
    red = FREQUENCY.frequencies_from_delta_mhz(opd, point["branch"], params["tpd"])
    blue = FREQUENCY.frequencies_from_delta_mhz(opd, +1, -params["tpd"])
    assert red.lab_tpd == lab and blue.lab_tpd is None
    assert red.sideband_beat == blue.sideband_beat
    assert red.conjugate_from_ref == blue.seed_from_ref
    np.testing.assert_allclose([opd - red.seed_from_ref, red.conjugate_from_ref - opd],
                               spacing, rtol=0., atol=2 * np.spacing(3035.732439))
