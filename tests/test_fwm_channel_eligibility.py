"""A04: photon-flux drift and passive-vacuum eligibility of the FWM channel.

No bath is constructed. The checks use independent arithmetic: scipy expm and
logm, analytic mismatch phases, and the A00 +50 MHz operating point.
"""
import numpy as np
import pytest
from scipy.linalg import expm, logm

from gabes import observables
from gabes.quantum.traveling import ordered_noise_difference, passive_vacuum_eligibility
from gabes.schemes import fwm

J = np.diag([1., -1.]).astype(complex)
SIGNS = (1, -1)
LABELS = ("probe a", "conjugate b^dagger")
L = .0125


def _audit(drift):
    return passive_vacuum_eligibility(np.asarray(drift, complex)[None], SIGNS, mode_labels=LABELS)


def test_lossless_reciprocal_flux_drift_preserves_j_and_needs_no_bath():
    drift = np.array([[30j, 80.-40j], [80.+40j, -20j]])
    audit = _audit(drift)
    assert audit["all_eligible"] and audit["reasons"] == [()]
    np.testing.assert_allclose(audit["required_loss_rate_per_m"], 0., atol=1e-12)
    np.testing.assert_allclose(ordered_noise_difference(drift, SIGNS), 0., atol=1e-12)
    transfer = expm(drift * L)
    np.testing.assert_allclose(transfer @ J @ transfer.conj().T, J, atol=1e-12)
    assert audit["bath_constructed"] is False


def test_flux_conversion_is_one_similarity_with_frequencies_and_areas():
    omega_p, omega_c, area_p, area_c = 2.37e15, 2.39e15, 1.7e-7, 3.1e-7
    flux = np.array([[-5.+30j, 80.-40j], [80.+40j, -3.-20j]])
    q = observables.photon_flux_mode_matrix(omega_p, omega_c, area_p, area_c)
    field = q @ flux @ np.linalg.inv(q)
    converted, _ = observables.canonical_drift_from_field(field, omega_p, omega_c, area_p, area_c)
    np.testing.assert_allclose(converted, flux, rtol=1e-13)
    np.testing.assert_array_equal(np.diag(converted), np.diag(field))
    np.testing.assert_allclose(np.linalg.inv(q) @ expm(field * L) @ q, expm(flux * L), rtol=1e-11)
    # Read as flux, the field-coordinate drift is nonreciprocal: the conversion matters.
    assert not _audit(field)["all_eligible"]
    assert "NONRECIPROCAL_COUPLING" in _audit(field)["reasons"][0]


@pytest.mark.parametrize("diagonal, eligible, reason", [
    ((-7.+0j, -4.+0j), True, None),
    ((0j, 0j), True, None),
    ((+7.+0j, -4.+0j), False, "ACTIVE_DIAGONAL:probe a"),
    ((-7.+0j, +4.+0j), False, "ACTIVE_DIAGONAL:conjugate b^dagger"),
])
def test_unit_passive_and_active_diagonals(diagonal, eligible, reason):
    drift = np.array([[diagonal[0], 50.+20j], [50.-20j, diagonal[1]]])
    audit = _audit(drift)
    assert bool(audit["eligible"][0]) is eligible
    expected_loss = -2.0 * np.real(np.asarray(diagonal))
    np.testing.assert_allclose(audit["required_loss_rate_per_m"][0], expected_loss, atol=1e-12)
    if reason:
        assert reason in audit["reasons"][0]
    else:
        assert audit["reasons"][0] == ()


def test_complex_reciprocal_passes_and_nonreciprocal_fails():
    reciprocal = np.array([[-2.+0j, 3.+4j], [3.-4j, -1.+0j]])
    nonreciprocal = np.array([[-2.+0j, 3.+4j], [3.+4j, -1.+0j]])
    assert _audit(reciprocal)["all_eligible"]
    audit = _audit(nonreciprocal)
    assert not audit["all_eligible"]
    assert audit["reasons"][0] == ("NONRECIPROCAL_COUPLING",)
    k = audit["noise_difference_per_m"][0]
    assert abs(k[0, 1]) == pytest.approx(8.0)  # |A01 - conj(A10)|
    # A common phase rotation of a reciprocal coupling stays reciprocal.
    phase = np.diag([np.exp(.7j), np.exp(-.7j)])
    assert _audit(phase @ reciprocal @ phase.conj())["all_eligible"]


def _drift(delta_k=None, *, mixing=True):
    chi = [np.array([2e-4+3e-5j]), np.array([5e-5+1e-5j]) if mixing else np.zeros(1, complex),
           np.array([4e-5-2e-5j]) if mixing else np.zeros(1, complex), np.array([1e-4+2e-5j])]
    return observables._gain_matrix_from_chi(
        *chi, 8.05e6, 8.06e6, 1e12, 1e-29, 1., delta_k_z=delta_k)[0]


def test_phase_mismatch_enters_once_and_leaves_eligibility_unchanged():
    dk = 246.536
    difference = _drift(np.array([dk])) - _drift(None)
    np.testing.assert_allclose(difference, np.diag([-.5j * dk, .5j * dk]), atol=1e-9)
    first, second = _drift(np.array([dk])), _drift(np.array([0.]))
    np.testing.assert_allclose(_audit(first)["noise_difference_per_m"],
                               _audit(second)["noise_difference_per_m"], atol=1e-9)


def test_finite_difference_phase_sign_of_the_mismatch():
    h, dk = 1e-3, 120.
    up = expm(_drift(np.array([dk + h]), mixing=False) * L)
    down = expm(_drift(np.array([dk - h]), mixing=False) * L)
    slope = np.angle(np.diag(up) / np.diag(down)) / (2 * h)
    np.testing.assert_allclose(slope, [-L / 2, +L / 2], rtol=1e-6)


@pytest.fixture(scope="module")
def plus_50():
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults()))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .049, scan_max=center + .051, coarse_points=3)
    raw = fwm.compute_spectrum(**inputs)
    assert (raw["probe_axis_GHz"][1] - center) * 1e3 == pytest.approx(50.0)
    return raw


def test_plus_50_mhz_row_is_refused_as_passive(plus_50):
    from gabes.fwm_quantum.eligibility import production_row_eligibility

    raw = plus_50
    result = production_row_eligibility(raw, raw["probe_axis_GHz"][1])
    assert result["available"] and result["bath_constructed"] is False
    assert raw["G_s"][1] == pytest.approx(.06584704753163258, rel=1e-8)
    assert raw["G_c"][1] == pytest.approx(.0697724693505189, rel=1e-8)
    assert result["status"] == "NOT_PASSIVE_VACUUM"
    assert "ACTIVE_DIAGONAL:conjugate b^dagger" in result["reasons"]
    assert result["first_ineligible_segment"] == 0
    probe_t, conjugate_t = result["net_cross_off_transmission"]
    assert conjugate_t == pytest.approx(2.08862, rel=1e-5)
    assert probe_t == pytest.approx(.059963, rel=1e-4)
    assert conjugate_t == pytest.approx(
        raw["dressed_cell_transmission"]["in_cell_conjugate_transmission"][1], rel=1e-12)
    flux = result["flux_drift_per_m"]
    np.testing.assert_array_equal(np.diagonal(flux, axis1=-2, axis2=-1)[0],
                                  np.diag(raw["propagation_snapshot"]["drift_per_m"][1]))
    # Independent sign check: the first segment's flux transfer has log = A dz.
    replay = fwm.selected_row_segments(raw, raw["probe_axis_GHz"][1])
    q = observables.photon_flux_mode_matrix(
        raw["omega_probe_rad_s"][1], raw["omega_conjugate_rad_s"][1],
        observables.gaussian_mode_area(raw["w_probe_m"]),
        observables.gaussian_mode_area(raw["w_probe_m"]) * replay["conjugate_power_ratio"])
    first = np.linalg.inv(q) @ replay["segment_transfer"][0] @ q
    np.testing.assert_allclose(logm(first) / replay["segment_length_m"], flux[0], rtol=1e-8)
    assert result["flux_transfer_commutator_defect_max"] > .5  # dissipative, not canonical


def test_unavailable_rows_are_not_audited(plus_50):
    from gabes.fwm_quantum.eligibility import production_row_eligibility

    off = production_row_eligibility(plus_50, plus_50["probe_axis_GHz"][1] + 1e-7)
    assert off == {"available": False, "status": "NOT_A_SOLVED_ROW"}
