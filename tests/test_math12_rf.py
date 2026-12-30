"""Independent controls for ordered matrix checks and the four-sideband detector."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag

from gabes.quantum import periodic, periodic_field, readout, segmented_transport, sidebands, traveling
from gabes.quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis


def test_ordered_matrix_metrics_keep_distinct_error_scales():
    # The same negative eigenvalue fails the self-scale and absolute-floor tests.
    a = np.array([np.diag([-2e-15, 0.])])
    assert not periodic._psd(a)["passed"]
    assert traveling._matrix_audit(a, 1e-9, 1.)["passed"]
    assert not traveling._matrix_audit(a, 1e-9, 0.)["passed"]
    assert not segmented_transport._ordered_audit(a, 1e-15)["passed"]
    b = np.array([[1., 2j], [0., 1.]])
    matrices = np.stack([a, np.zeros_like(a), b[None]])
    norm, defect, minimum = traveling._hermitian_metrics(matrices)
    np.testing.assert_array_equal(norm, np.array([[2e-15], [0.], [np.sqrt(6.)]]))
    np.testing.assert_array_equal(defect, np.array([[0.], [0.], [np.sqrt(8.)]]))
    np.testing.assert_array_equal(minimum, np.array([[-2e-15], [0.], [0.]]))
    for x, expected in [(matrices[1], True), (matrices[2], False)]:
        assert periodic._psd(x)["passed"] is expected
        assert traveling._matrix_audit(x, 1e-9, 1.)["passed"] is expected
        assert segmented_transport._ordered_audit(x, 1e-15)["passed"] is expected


_MODES = ("probe", "conjugate")
_BETA = np.array([2e6, 1.1e6*np.exp(.62j)])


def _detector():
    f = np.array([1e6, 2.5e6, 4e6])
    return readout.DetectorResponse.from_model(
        f, [.84, .61], balance=.87, delays_s=(120e-9, 50e-9), gains=(1., .9),
        white_noise_A2_Hz=1e-26, source="unequal efficiencies and delays")


def _transfer(angle=0.):
    # Unequal vacuum attenuators, a two-mode squeezer, then a passive mixer.
    rf = _detector().analysis_axis.omega_rad_s
    axis = GeneratorFrequencyAxis(np.r_[-rf[::-1], 0., rf], "lab")
    u = np.cosh(.57)*np.eye(2)
    v = np.sinh(.57)*np.exp(.91j)*np.fliplr(np.eye(2))
    c, s = np.cos(angle), np.sin(angle)
    mixer = np.array([[c, s], [-s, c]])
    x = block_diag(mixer, mixer) @ np.block([[u, v], [v.conj(), u]])
    delay = np.exp(1j*axis.omega_rad_s[:, None]*np.tile([1.1e-7, 2.7e-8], 2))
    x = delay[:, :, None]*x
    loss = [.21, .42]

    def noise(weights):
        return x @ np.diag(weights) @ x.conj().swapaxes(-1, -2)

    names = tuple(m+suffix for suffix in (":a", ":adag") for m in _MODES)
    return traveling.NambuTransfer(axis, [1, 1, -1, -1], names,
        x @ np.diag(np.sqrt(1-np.tile(loss, 2))), noise(loss+[0., 0.]), noise([0., 0.]+loss))


def _sectors(t):
    def select(indices):
        return traveling.NambuTransfer(t.frequency_axis, t.signs[indices], _MODES,
            *(x[:, indices][:, :, indices] for x in (t.transfer, t.noise_greater, t.noise_lesser)))

    return sidebands.sideband_channels(select([0, 3]), select([2, 1]),
                                      AnalysisFrequencyAxis(t.frequency_axis.omega_rad_s))


@pytest.mark.parametrize("angle", [0., .44])
def test_pair_transforms_both_directions_and_preserves_noise(angle):
    t = _transfer(angle)
    ch = periodic_field.paired_frequency_channel(t, _MODES, 4, 2)
    # Direct unitary map from real (x,p) pairs to doubled coordinates (+RF,-RF).
    w = np.zeros((8, 8), complex)
    for row, slot in enumerate([0, 1, 2, 3, 2, 3, 0, 1]):
        w[row, 2*slot:2*slot+2] = [1, 1j if row % 4 < 2 else -1j]
    w /= np.sqrt(2)
    noise = (t.noise_greater+t.noise_lesser)/2
    a = block_diag(t.transfer[4], t.transfer[2])
    y = block_diag(noise[4], noise[2])
    v = ch.apply_covariance(np.eye(8)/2)
    for real, doubled in [(ch.transfer, a), (ch.added_covariance, y), (v, a @ a.conj().T/2+y)]:
        np.testing.assert_allclose(real, w.conj().T @ doubled @ w, atol=2e-15, rtol=0)
        np.testing.assert_allclose(w @ real @ w.conj().T, doubled, atol=2e-15, rtol=0)
    if not angle:
        reduced = _sectors(t).channels[0]
        order = [0, 1, 6, 7, 4, 5, 2, 3]
        for full, small in [(ch.transfer, reduced.transfer), (ch.added_covariance, reduced.added_covariance)]:
            np.testing.assert_allclose(full[np.ix_(order, order)], small, atol=2e-15, rtol=0)


def _identity():
    t = _transfer()
    zero = np.zeros_like(t.transfer)
    return replace(t, transfer=np.tile(np.eye(4), (7, 1, 1)), noise_greater=zero, noise_lesser=zero)


def test_same_transfer_and_two_cp_sectors_do_not_fix_cross_correlations():
    base = _identity()
    noise = np.tile(block_diag(*([np.array([[.3, .28], [.28, .3]])]*2)), (7, 1, 1))
    t = replace(base, noise_greater=noise, noise_lesser=noise)
    full = periodic_field.paired_frequency_channel(t, _MODES, 4, 2)
    np.testing.assert_array_equal(full.transfer, np.eye(8))
    reduced = _sectors(t)
    assert all(ch.audit().passed for ch in reduced.channels)
    v = full.apply_covariance(np.eye(8)/2)
    order = [0, 1, 6, 7, 4, 5, 2, 3]
    d = _detector()

    def observe(values):
        return readout.intensity_difference_spectrum(
            values, _BETA, d, mode_labels=sidebands.SIDEBAND_MODES, analysis_axis=d.analysis_axis).quantum_db

    assert np.max(abs(observe(np.tile(v[np.ix_(order, order)], (3, 1, 1)))
                      -observe(reduced.vacuum_covariances()))) > .1


def _observe(t, labels=_MODES):
    return readout._paired_vacuum_spectrum(t, labels, _BETA, _detector(), keep_channels=True)


def test_one_audit_per_sweep_but_standalone_checks_all_rows(monkeypatch):
    t = _transfer(.44)
    original = traveling.NambuTransfer.audit
    calls = []

    def audit(transfer):
        calls.append(len(transfer.transfer))
        return original(transfer)

    monkeypatch.setattr(traveling.NambuTransfer, "audit", audit)
    spec, values, channels, minimum = _observe(t)
    assert calls == [7]
    assert minimum == min(c.audit().minimum_cp_eigenvalue for c in channels)
    for k, (i, j) in enumerate([(4, 2), (5, 1), (6, 0)]):
        ch = periodic_field.paired_frequency_channel(t, _MODES, i, j)
        value = ch.apply_covariance(np.eye(8)/2)
        order = [0, 1, 6, 7, 4, 5, 2, 3]
        assert values[k].tobytes() == value[np.ix_(order, order)].tobytes()
    assert calls[1:] == [7, 7, 7]
    # An independent positive-RF detector contraction checks the labels and conjugations.
    d = _detector()
    h = d.current_response * np.array([1., -d.balance])
    eta = d.transmissions
    w = np.concatenate([eta*h*_BETA.conj(), eta*h*_BETA], axis=1)
    f = (t.transfer @ t.transfer.conj().swapaxes(-1, -2)+t.noise_greater+t.noise_lesser)[4:]/2
    shot = np.sum(eta*abs(h*_BETA)**2, axis=1)
    excess = np.einsum("fi,fij,fj->f", w, f-np.eye(4)/2, w.conj())
    np.testing.assert_allclose(spec.quantum_ratio, 1+excess/shot, atol=4e-15, rtol=0)
    broken = t.noise_greater.copy()
    broken[3] = -np.eye(4)
    with pytest.raises(ValueError, match="valid Nambu transfer"):
        _observe(replace(t, noise_greater=broken))
    assert calls[-1] == 7 and len(calls) == 5


def test_global_checks_do_not_replace_each_frequency_guard():
    t = _identity()
    bad = t.transfer.copy()
    bad[[0, 6]] *= 1+1e-9
    stretch = replace(t, transfer=bad)
    assert stretch.audit()["passed"]
    with pytest.raises(ValueError, match="failed CP"):
        _observe(stretch)
    bad = t.transfer.copy()
    bad[0] *= 1j
    with pytest.raises(ValueError, match="reflection failed"):
        _observe(replace(t, transfer=bad))
    with pytest.raises(ValueError, match="matched labels"):
        _observe(t, _MODES[::-1])
    with pytest.raises(ValueError, match="matched labels"):
        _observe(replace(t, signs=-t.signs))
    with pytest.raises(ValueError, match="strictly positive RF"):
        periodic_field.paired_frequency_channel(t, _MODES, 3, 3)
    axis = t.frequency_axis.omega_rad_s.copy()
    axis[0] += 1e-8
    with pytest.raises(IndexError):
        _observe(replace(t, frequency_axis=GeneratorFrequencyAxis(axis, "missing mirror")))
    axis[0] = axis[1]
    with pytest.raises(ValueError, match="strictly increasing"):
        GeneratorFrequencyAxis(axis, "duplicate mirror")


def test_finite_seed_periodic_cell_keeps_cross_sector_output():
    from gabes.fwm_quantum.inputs import ReducedPowerInputs
    from gabes.fwm_quantum.periodic_cell import reduced_periodic_cell

    tau = 2*np.pi
    inputs = ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
        uniform_area_m2=np.pi*(330e-6)**2/2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=tau*.9e9, two_photon_rad_s=tau*8e6, transit_rate_s_inverse=tau*1e5)
    d = _detector()
    result = reduced_periodic_cell(inputs, d, segments=2, mean_order=4, response_order=3)
    t = result["transfer"]
    expected = (t.transfer @ t.transfer.conj().swapaxes(-1, -2)+t.noise_greater+t.noise_lesser)[4:]/2
    v = result["sideband_covariances"]
    q = readout._SIDEBAND_FIELD
    np.testing.assert_allclose(q @ v @ q.conj().T, expected, rtol=0, atol=5e-14)
    # Replacing the output by the product of the two marginals loses probe sideband pairing.
    cut = v.copy()
    cut[:, :4, 4:] = 0
    cut[:, 4:, :4] = 0
    lost = readout.intensity_difference_spectrum(
        cut, result["output_carrier_amplitudes_sqrt_flux"], d,
        mode_labels=sidebands.SIDEBAND_MODES, analysis_axis=d.analysis_axis)
    assert lost.quantum_db[0] > result["spectrum"].quantum_db[0]
