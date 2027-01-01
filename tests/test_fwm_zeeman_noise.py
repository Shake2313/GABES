"""Langevin noise from the same 24-state solve as the product gain."""
import numpy as np
import pytest

from gabes import constants as c
from gabes import fwm_zeeman_gain as gain
from gabes import fwm_zeeman_noise as zn
from gabes import fwm_zeeman_response as atom
from gabes import observables
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse

TWO_PI = 2*np.pi
RF = TWO_PI*np.array([-5e6, -1e6, 0., 1e6, 5e6])


def _raw(**changes):
    settings = dict(opd=.9, temp_c=121., pump_mw=600., pump_waist_um=530., probe_uw=8.,
                    probe_waist_um=330., cell_mm=12.5, seeded_angle_deg=.32, line_strength=.426)
    settings.update(changes)
    return dict(gain.context_from_params(settings), transit_reset_rate_rad_s=c.GAMMA_GG)


def _detector(rf_hz, delay_s=0., efficiency=.8694):
    rf = np.array(rf_hz, float)
    response = np.stack([np.ones(len(rf)), np.exp(1j*TWO_PI*rf*delay_s)], axis=-1)
    return DetectorResponse(AnalysisFrequencyAxis.from_hz(rf), [efficiency]*2, response, 1.,
                            np.zeros(len(rf)), "test")


@pytest.fixture(scope="module")
def coarse():
    raw = _raw()
    return raw, atom.prepare_response(**gain.atomic_inputs(raw, 40., 4.), mirror_pump=True)


@pytest.mark.parametrize("branch,delta_mhz", [(-1, 8.), (1, -12.)])
def test_response_equals_the_gain_solver(coarse, branch, delta_mhz):
    raw, prepared = coarse
    kernels = zn.atomic_port_kernels(prepared, TWO_PI*delta_mhz*1e6, AnalysisFrequencyAxis(RF),
                                     temperature_K=raw["temperature_K"], branch=branch)
    direct = atom.evaluate_prepared(prepared, [TWO_PI*delta_mhz*1e6], branch=branch,
                                    analysis_frequency_axis_rad_s=RF)
    np.testing.assert_allclose(kernels.chi, direct.chi_matrix[:, 0], rtol=0,
                               atol=1e-10*np.max(np.abs(kernels.chi)))
    assert kernels.maximum_residual < 1e-12


@pytest.mark.parametrize("branch,delta_mhz", [(-1, 8.), (1, -12.)])
def test_drift_equals_the_product_drift(branch, delta_mhz):
    """Same uniform-overlap drift, including both mismatch terms, in photon-flux units."""
    raw = _raw()
    raw["branch"] = branch
    product = gain.build_response(raw, [delta_mhz], velocity_step=40., velocity_cutoff=4., method="direct")
    prepared = atom.prepare_response(**gain.atomic_inputs(raw, 40., 4.))
    kernels = zn.atomic_port_kernels(prepared, TWO_PI*delta_mhz*1e6, AnalysisFrequencyAxis([0.]),
                                     temperature_K=raw["temperature_K"], branch=branch, transverse_order=1)
    local, record = zn.local_field(raw, delta_mhz, kernels)
    k = record["wavenumbers_rad_m"]
    expected, _ = observables.canonical_drift_from_field(
        product["propagation_snapshot"]["drift_per_m"], c.C_LIGHT*k[0], c.C_LIGHT*k[1], 1e-7, 1e-7)
    np.testing.assert_allclose(local.drift, expected, rtol=0, atol=1e-10*np.max(np.abs(expected)))
    assert record["vacuum_mismatch_rad_m"]+record["pump_index_mismatch_rad_m"] == pytest.approx(
        product["delta_k_z"][0], rel=1e-10)


def test_noise_is_positive_and_keeps_the_commutator(coarse):
    raw, prepared = coarse
    kernels = zn.atomic_port_kernels(prepared, TWO_PI*8e6, AnalysisFrequencyAxis(RF),
                                     temperature_K=raw["temperature_K"], probe_angle_rad=np.radians(.32))
    local, _ = zn.local_field(raw, 8., kernels)
    assert local.audit(rtol=1e-10)["passed"]
    for noise in (local.noise_greater, local.noise_lesser):
        assert np.min(np.linalg.eigvalsh(noise)) > 0
    # Both amplifier-type ports emit: neither ordering is the bare commutator.
    assert np.all(np.diagonal(local.noise_lesser, axis1=1, axis2=2).real > 0)


def test_residual_scales_gain_and_noise_together(coarse):
    raw, prepared = coarse
    kernels = zn.atomic_port_kernels(prepared, TWO_PI*8e6, AnalysisFrequencyAxis([0.]),
                                     temperature_K=raw["temperature_K"])
    one, first = zn.local_field(raw, 8., kernels, residual=.3, include_mismatch=False)
    two, second = zn.local_field(raw, 8., kernels, residual=.6, include_mismatch=False)
    np.testing.assert_allclose(two.drift, 2*one.drift, rtol=1e-13)
    np.testing.assert_allclose(two.noise_greater, 2*one.noise_greater, rtol=1e-13)
    assert second["pump_index_mismatch_rad_m"] == pytest.approx(2*first["pump_index_mismatch_rad_m"], rel=1e-12)
    dark, _ = zn.local_field(raw, 8., kernels, residual=0., include_mismatch=False)
    assert not dark.drift.any() and not dark.noise_greater.any()


def test_reference_point_keeps_its_value():
    """0.9 GHz, +8 MHz, 0.32 deg, 121 C, 12.5 mm: the study value, now from the package."""
    point = zn.selected_point_noise(_raw(), 8., _detector((1e5, 1e6)))
    assert point["available"] and point["status"] == zn.AVAILABLE, point["convergence"]
    assert point["probe_photon_gain"] == pytest.approx(15., abs=.02)
    np.testing.assert_allclose(point["detection"]["quantum_db"], [-7.921, -7.742], atol=.005)
    assert point["pump_index_mismatch_rad_m"] == pytest.approx(-801.3, rel=1e-3)
    assert point["maximum_adjoint_residual"] < 1e-12


def test_axial_shares_agree_and_the_angle_is_used(coarse):
    raw, prepared = coarse
    detector = _detector((1e6,))
    axis = AnalysisFrequencyAxis(TWO_PI*np.array([-1e6, 0., 1e6]))

    def level(**options):
        kernels = zn.atomic_port_kernels(prepared, TWO_PI*8e6, axis, temperature_K=raw["temperature_K"],
                                         probe_angle_rad=np.radians(.32), **options)
        local, _ = zn.local_field(raw, 8., kernels)
        return kernels, zn.bright_seed_cell(local, axis, raw["cell_length_m"], 1e6, detector)["spectrum"].quantum_db[0]

    values = [level(axial_absorb=share)[1] for share in zn.AXIAL_SHARES]
    assert np.ptp(values) < 1e-3
    crossed, collinear = level()[0], level(transverse_order=1)[0]
    assert np.max(np.abs(crossed.chi-collinear.chi)) > 1e-4*np.max(np.abs(crossed.chi))


def test_conjugate_arm_delay_recovers_high_frequency_squeezing(coarse):
    """The cell delays the probe, so the same delay on the conjugate current restores it."""
    raw, prepared = coarse
    axis = AnalysisFrequencyAxis(TWO_PI*np.array([-20e6, 0., 20e6]))
    kernels = zn.atomic_port_kernels(prepared, TWO_PI*8e6, axis, temperature_K=raw["temperature_K"],
                                     probe_angle_rad=np.radians(.32))
    local, _ = zn.local_field(raw, 8., kernels)
    levels = [zn.bright_seed_cell(local, axis, raw["cell_length_m"], 1e6, _detector((20e6,), delay))
              ["spectrum"].quantum_db[0] for delay in (0., 3.5e-9)]
    assert levels[0] > 4 and levels[1] < -5.5


def test_unconverged_and_invalid_requests_are_refused(coarse):
    raw, prepared = coarse
    point = zn.selected_point_noise(raw, 8., _detector((1e6,)), velocity_step=160., db_atol=1e-9)
    assert not point["available"] and point["status"] == zn.NOT_CONVERGED and "detection" not in point
    axis = AnalysisFrequencyAxis([0.])
    for options in (dict(branch=0), dict(axial_absorb="pump"), dict(transverse_order=0),
                    dict(probe_angle_rad=2.)):
        with pytest.raises(ValueError):
            zn.atomic_port_kernels(prepared, 0., axis, temperature_K=394., **options)
    still = atom.prepare_response(.9, T=394.15, pump_power_W=.6, pump_waist_m=530e-6, velocities=[0.],
                                  velocity_weights=[1.], transit_rate=0.)
    with pytest.raises(ValueError, match="transit"):
        zn.atomic_port_kernels(still, 0., axis, temperature_K=394.15)


@pytest.mark.parametrize("branch,delta_mhz", [(-1, 8.), (1, -12.)])
def test_reflected_adjoint_diagnostic(coarse, branch, delta_mhz):
    """Check the sector equations and contractions separately from replay eligibility."""
    from gabes_lab.tools.fwm_zeeman_reflection import reflection_trial

    raw, p = coarse
    axis = AnalysisFrequencyAxis(RF)
    options = dict(temperature_K=raw["temperature_K"], branch=branch,
                   probe_angle_rad=np.radians(.32), transverse_order=3)

    def solve(**extra):
        return zn.atomic_port_kernels(p, TWO_PI*delta_mhz*1e6, axis, **options, **extra)

    direct = solve(mirror_reflection=False)
    with reflection_trial() as checks:
        paired = solve()
    check, = checks
    assert check["replay"] is None and set(check["ports"]) == {-1, 1}
    for residuals in check["ports"].values():
        assert len(residuals) == 2 and max(residuals) < 1e-12
    np.testing.assert_array_equal(paired.mean_pump_state, direct.mean_pump_state)
    assert paired.velocity_classes == direct.velocity_classes
    for name in ("commutator", "greater", "lesser"):
        a, b = (getattr(k.kernels, name) for k in (direct, paired))
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=0.)
        nonzero = a != 0.
        np.testing.assert_allclose(np.angle(b[nonzero]/a[nonzero]), 0., atol=1e-12)

    def detected(kernel):
        local, _ = zn.local_field(dict(raw, branch=branch), delta_mhz, kernel)
        result = zn.bright_seed_cell(local, axis, raw["cell_length_m"], 1e6,
                                     _detector((1e6, 5e6), 3.5e-9), seed_fano=1.25)
        return result["spectrum"].quantum_db

    np.testing.assert_allclose(detected(paired), detected(direct), rtol=1e-12, atol=0.)


@pytest.mark.parametrize("change", ["readouts", "response_bases", "sources", "velocity_diagonals",
                                    "phase", "pivot", "residual"])
def test_reflection_trial_replays_both_sectors(coarse, monkeypatch, change):
    from dataclasses import replace

    from gabes_lab.blocks import snapshot
    from gabes_lab.tools.fwm_zeeman_reflection import reflection_trial

    raw, p = coarse
    reason = "structure"
    if change == "phase":
        perm, sign = p.model.weak_mirror
        p = replace(p, model=replace(p.model, weak_mirror=(perm, -sign)))
    elif change in ("pivot", "residual"):
        reason = change
        original = zn.adjoint_port_solutions

        def fault(*args, **kwargs):
            if kwargs.get("return_residual"):
                return original(*args, **kwargs)
            if change == "pivot":
                raise np.linalg.LinAlgError
            trial = original(*args, **kwargs)
            trial[..., 1, :] = 0.
            return trial

        monkeypatch.setattr(zn, "adjoint_port_solutions", fault)
    else:
        values = dict(getattr(p, change))
        values[1] = 1.01*values[1]
        p = replace(p, **{change: values})

    def solve(**extra):
        return zn.atomic_port_kernels(p, TWO_PI*8e6, AnalysisFrequencyAxis([0.]),
                                      temperature_K=raw["temperature_K"], transverse_order=1, **extra)

    direct = solve(mirror_reflection=False)
    with reflection_trial() as checks:
        replay = solve()
    assert [check["replay"] for check in checks] == [reason]
    assert snapshot.compare(snapshot.capture(direct), snapshot.capture(replay)).identical
