"""A05: ordered passive vacuum-noise propagation over eligible FWM segments.

References are independent of the propagator: Jasperse's eigenbasis integral
(gabes.jasperse), closed cosh/sinh forms, and scipy solve_ivp on the complex
covariance ODE dN/dz = M N + N M^dagger + D with hand-written vacuum baths.
"""
import re

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gabes import observables
from gabes.fwm_quantum import passive_noise as pn
from gabes.jasperse import jasperse_distributed_noise

J = np.diag([1., -1.]).astype(complex)
VAC_G = np.diag([1., 0.]).astype(complex)   # <x x^dagger> of vacuum (a, b^dagger)
VAC_L = np.diag([0., 1.]).astype(complex)   # <x^dagger x>


def _jasperse_drift(s, ta, tb):
    return np.array([[np.log(ta) / 2, s], [s, np.log(tb) / 2]], complex)


@pytest.mark.parametrize("s, ta, tb", [
    (1.1, 1.0, 1.0),      # uniform lossless
    (1.1, 0.72, 1.0),     # probe arm only
    (1.1, 1.0, 0.8),      # conjugate arm only
    (1.1, 0.72, 0.86),    # both arms, unequal
    (0.0, 0.6, 0.9),      # no mixing: pure absorption
])
def test_single_segment_matches_independent_jasperse_solution(s, ta, tb):
    transfer, audit = pn.propagate_passive_segments(_jasperse_drift(s, ta, tb)[None], [1.0])
    ref = jasperse_distributed_noise(s, ta, tb)
    np.testing.assert_allclose(transfer.transfer[0], ref["transfer"], atol=1e-12)
    np.testing.assert_allclose(2 * pn.symmetric_covariance(transfer)[0].real,
                               ref["quadrature_covariance"], atol=1e-11)
    np.testing.assert_allclose((transfer.noise_greater[0] + transfer.noise_lesser[0]).real,
                               ref["reservoir_quadrature_covariance"], atol=1e-12)
    assert audit["all_eligible"]


def test_lossless_case_has_no_bath_and_the_closed_twin_beam_form():
    s = 0.9
    transfer, _ = pn.propagate_passive_segments(_jasperse_drift(s, 1, 1)[None], [1.0])
    np.testing.assert_allclose(transfer.noise_greater, 0, atol=1e-15)
    np.testing.assert_allclose(transfer.noise_lesser, 0, atol=1e-15)
    greater, lesser = transfer.vacuum_output()
    np.testing.assert_allclose(greater[0], [[np.cosh(s)**2, np.cosh(s) * np.sinh(s)],
                                            [np.cosh(s) * np.sinh(s), np.sinh(s)**2]], atol=1e-12)
    np.testing.assert_allclose(greater[0] - lesser[0], J, atol=1e-12)


def test_uniform_cell_split_into_ordered_segments_equals_one_segment():
    drift = _jasperse_drift(1.3, 0.7, 0.9)
    whole, _ = pn.propagate_passive_segments(drift[None], [1.0])
    split, _ = pn.propagate_passive_segments(np.repeat(drift[None], 7, axis=0), np.full(7, 1 / 7))
    for name in ("transfer", "noise_greater", "noise_lesser"):
        np.testing.assert_allclose(getattr(split, name), getattr(whole, name), atol=1e-11)


def _complex_segments():
    # Mismatch phases on the diagonal, complex reciprocal couplings, unequal losses.
    return np.array([
        [[-12. + 40j, 90. - 35j], [90. + 35j, -4. - 25j]],
        [[-30. - 10j, 20. + 60j], [20. - 60j, -2. + 15j]],
        [[-6. + 5j, 140. + 0j], [140. + 0j, -18. - 5j]],
    ]), np.array([4e-3, 2.5e-3, 6e-3])


def _ode_reference(drifts, lengths):
    """Integrate both orderings segment by segment with an explicit vacuum bath."""
    def rhs_for(m):
        alpha = -2 * np.real(np.diag(m))
        dg, dl = np.diag([alpha[0], 0.]), np.diag([0., alpha[1]])

        def rhs(_, y):
            g, l = y[:4].reshape(2, 2), y[4:].reshape(2, 2)
            return np.r_[(m @ g + g @ m.conj().T + dg).ravel(),
                         (m @ l + l @ m.conj().T + dl).ravel()]
        return rhs
    y = np.r_[VAC_G.ravel(), VAC_L.ravel()]
    t = np.eye(2, dtype=complex)
    for m, length in zip(drifts, lengths):
        y = solve_ivp(rhs_for(m), (0, length), y, method="DOP853",
                      rtol=1e-12, atol=1e-14).y[:, -1]
        t = solve_ivp(lambda _, v, m=m: (m @ v.reshape(2, 2)).ravel(), (0, length), t.ravel(),
                      method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(2, 2)
    return t, y[:4].reshape(2, 2), y[4:].reshape(2, 2)


def test_ordered_complex_segments_match_the_covariance_ode():
    drifts, lengths = _complex_segments()
    transfer, _ = pn.propagate_passive_segments(drifts, lengths)
    ref_t, ref_g, ref_l = _ode_reference(drifts, lengths)
    greater, lesser = transfer.vacuum_output()
    np.testing.assert_allclose(transfer.transfer[0], ref_t, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(greater[0], ref_g, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(lesser[0], ref_l, rtol=1e-9, atol=1e-10)
    # Commutator: vacuum outputs keep [x_i, x_j^dagger] = J.
    np.testing.assert_allclose(greater[0] - lesser[0], J, atol=1e-10)
    for matrix in (greater[0], lesser[0]):
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-10)
        assert np.linalg.eigvalsh(matrix).min() > -1e-10


def test_segment_order_matters_and_is_kept():
    drifts, lengths = _complex_segments()
    forward, _ = pn.propagate_passive_segments(drifts, lengths)
    backward, _ = pn.propagate_passive_segments(drifts[::-1], lengths[::-1])
    ref_t, ref_g, _ = _ode_reference(drifts[::-1], lengths[::-1])
    np.testing.assert_allclose(backward.vacuum_output()[0][0], ref_g, rtol=1e-9, atol=1e-10)
    assert np.max(np.abs(forward.vacuum_output()[0][0] - backward.vacuum_output()[0][0])) > 1e-2
    assert np.max(np.abs(forward.transfer[0] - backward.transfer[0])) > 1e-2


@pytest.mark.parametrize("bad, reason", [
    (np.array([[+5. + 0j, 3.], [3., -1.]]), "ACTIVE_DIAGONAL:probe a"),
    (np.array([[-5. + 0j, 3.], [3., +1.]]), "ACTIVE_DIAGONAL:conjugate b^dagger"),
    (np.array([[-5. + 0j, 3. + 4j], [3. + 4j, -1.]]), "NONRECIPROCAL_COUPLING"),
])
def test_an_ineligible_segment_refuses_the_whole_row_without_a_substitute(bad, reason):
    good = _jasperse_drift(1.0, 0.8, 0.9)
    with pytest.raises(ValueError, match=f"segment 1 .*{re.escape(reason)}"):
        pn.propagate_passive_segments(np.stack([good, bad, good]), [1e-3] * 3)
    with pytest.raises(ValueError, match=re.escape(reason)):
        pn.passive_vacuum_generator(bad)


def test_bath_has_one_vacuum_reservoir_per_mode_in_the_right_ordering():
    local = pn.passive_vacuum_generator(np.array([[-3. + 2j, 4. - 1j], [4. + 1j, -7. - 1j]]))
    assert local.reservoir_names == pn.RESERVOIR_NAMES
    np.testing.assert_allclose(local.noise_greater_by_reservoir[0, 0], [[6, 0], [0, 0]])
    np.testing.assert_allclose(local.noise_lesser_by_reservoir[1, 0], [[0, 0], [0, 14]])
    np.testing.assert_allclose(local.noise_lesser_by_reservoir[0], 0)
    np.testing.assert_allclose(local.noise_greater_by_reservoir[1], 0)
    assert local.audit()["passed"]


@pytest.fixture(scope="module")
def plus_50():
    from gabes.schemes import fwm
    scheme = fwm.FWMScheme()
    inputs = scheme._seeded_compute_inputs(dict(scheme.defaults()))
    center = fwm.branch_center_GHz(inputs["D_GHz"], -1)
    inputs.update(scan_min=center + .049, scan_max=center + .051, coarse_points=3)
    return fwm.compute_spectrum(**inputs)


def test_production_plus_50_mhz_row_gets_no_passive_noise(plus_50):
    result = pn.production_row_passive_noise(plus_50, plus_50["probe_axis_GHz"][1])
    assert result["available"] is False
    assert result["status"] == "NOT_PASSIVE_VACUUM"
    assert result["bath_constructed"] is False
    assert "NONRECIPROCAL_COUPLING" in result["reasons"]


def test_production_adapter_composes_replayed_segments_in_order(plus_50):
    """Eligible synthetic snapshot through the production replay and adapter."""
    from gabes.observables import gaussian_mode_area
    from gabes.schemes import fwm

    raw = dict(plus_50)
    index = 1
    omega_p = float(raw["omega_probe_rad_s"][index])
    omega_c = float(raw["omega_conjugate_rad_s"][index])
    area_p = float(gaussian_mode_area(raw["w_probe_m"]))
    snapshot = dict(raw["propagation_snapshot"])
    area_c = area_p * float(snapshot.get("conjugate_power_ratio", 1.0))
    flux = np.array([[-20. + 30j, 150. - 60j], [150. + 60j, -8. - 30j]])
    q = observables.photon_flux_mode_matrix(omega_p, omega_c, area_p, area_c)
    drift = np.array(snapshot["drift_per_m"], complex)
    drift[index] = q @ flux @ np.linalg.inv(q)
    snapshot["drift_per_m"] = drift
    raw["propagation_snapshot"] = snapshot
    probe = raw["probe_axis_GHz"][index]

    result = pn.production_row_passive_noise(raw, probe)
    assert result["available"] and result["status"] == "PASSIVE_VACUUM_PROPAGATED"
    replay = fwm.selected_row_segments(raw, probe)
    segments = np.broadcast_to(flux, (replay["coupling_scale"].size, 2, 2)).copy()
    segments[:, 0, 1] *= replay["coupling_scale"]
    segments[:, 1, 0] *= replay["coupling_scale"]
    ref_t, ref_g, ref_l = _ode_reference(
        segments, np.full(len(segments), replay["segment_length_m"]))
    np.testing.assert_allclose(result["flux_transfer"], ref_t, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(result["vacuum_output_greater"], ref_g, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(result["vacuum_output_lesser"], ref_l, rtol=1e-8, atol=1e-10)
    # Same ordered product as the mean recurrence, in flux coordinates.
    mean_flux, _ = observables.canonical_drift_from_field(replay["transfer"], omega_p, omega_c,
                                                          area_p, area_c)
    np.testing.assert_allclose(result["flux_transfer"], mean_flux, rtol=1e-9, atol=1e-12)
