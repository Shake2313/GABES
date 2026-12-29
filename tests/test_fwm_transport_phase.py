"""Uniform common phase of a moving, pump-only four-port atom."""
import numpy as np
import pytest

from gabes import constants
from gabes.fwm_quantum import transport, transport_ensemble as ensemble
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.inflow import maxwell_box_inflow


RF = AnalysisFrequencyAxis.from_hz([-1e6, 0., 1e6])
SOURCES = ('atomic_inflow', 'jump:test')
OFFSETS = np.array([3., -3., -3., 3.])
SCOPE = 'one moving pump-only reduced RMS Rb atom; finite seed, full Zeeman, ensemble and Maxwell field absent'


def _packet(duration, panels=None):
    # Manufactured envelope 2t/T. Its integrated amplitude is exactly T.
    area = duration if panels is None else duration*np.mean((2*np.arange(panels)+1)/panels)
    mean = area*np.array([[1+2j, .6, .6j, .34j], [.1+.4j, .7-.5j, .03+.15j, .08j],
                          [.5, .2j, .14, -.73j]])
    outer = mean[:, :, None]*mean[:, None, :].conj()
    packet = dict(analysis_axis=RF, source_names=SOURCES, residence_time_s=duration,
                  frequencies_rad_s=RF.omega_rad_s[:, None]+OFFSETS, audit={'passed': True},
                  metadata=dict(scope=SCOPE, mode_labels=ensemble.MODE_LABELS,
                                carrier_offsets_rad_s=OFFSETS, entry_phase_rad=0.,
                                coupling_s_inverse_sqrt_flux=[1., 1.]),
                  mean_pulse=mean, retarded_response=(3+2j)*outer,
                  greater_by_source=np.stack([outer, .31*outer.conj()]),
                  lesser_by_source=np.stack([.66*outer.conj(), .09*outer]))
    for name in ('greater', 'lesser'):
        packet[name] = packet[name+'_by_source'].sum(axis=0)
    return packet


def _average(matrix):
    # Four actual phase rotations integrate the constant and +/-2 terms exactly.
    total = np.zeros_like(matrix)
    for z in (1., 1j, -1., -1j):
        d = np.diag([z, z.conjugate(), z.conjugate(), z])
        total += d@matrix@d.conj().T
    return total/4


def _outer(packet):
    return np.einsum('fi,fj->fij', packet['mean_pulse'], packet['mean_pulse'].conj())


def test_shared_mask_cannot_be_mutated_through_the_ensemble_api():
    assert ensemble.MASK.dtype == bool
    with pytest.raises(ValueError):
        ensemble.MASK.setflags(write=True)


def test_packet_keeps_phase_averaged_outer_product_and_both_orderings():
    p = _packet(2e-9)
    # A supplied total may round differently from the sum of its sources.
    p['greater'][:, 0, 0] *= 1+1e-14
    avg = transport.average_pump_only_entry_phase(p)
    np.testing.assert_array_equal(avg['mean_pulse_phase_average'], np.zeros_like(p['mean_pulse']))
    number = _average(_outer(p))
    assert number[0, 0, 3] != 0 and number[0, 0, 1] == 0
    # The einsum oracle and elementwise complex products round independently.
    np.testing.assert_allclose(avg['mean_outer_phase_average'], number, rtol=2e-15, atol=0.)
    np.testing.assert_array_equal(avg['retarded_response_phase_average'], _average(p['retarded_response']))
    for name in ('greater', 'lesser'):
        for key in (name, name+'_by_source'):
            np.testing.assert_array_equal(avg['conditional_'+key], _average(p[key]))
        np.testing.assert_allclose(avg['raw_'+name+'_phase_average'], _average(p[name])+number,
                                   rtol=2e-15, atol=0.)
    assert all(not a.flags.writeable for a in avg.values() if isinstance(a, np.ndarray))
    p['metadata']['scope'] = 'finite seed'
    with pytest.raises(ValueError, match='pump-only'):
        transport.average_pump_only_entry_phase(p)


def _supply(path, convention):
    duration = path.residence_time_s
    packet = _packet(duration, 4)
    token = ensemble.packet_digest(path, packet, convention)
    rows = []
    for kind, panels in (('path_refinement', 2), ('independent_reference', None)):
        reference = _packet(duration, panels)
        errors = {}
        for name in ensemble.PATH_METRICS:
            a, b = ((_outer(packet), _outer(reference)) if name == 'mean_outer'
                    else (packet[name], reference[name]))
            errors[name] = np.max(np.abs(a-b))
        rows.append(ensemble.NumericalComparison(
            kind, errors, {k: 1e-15 for k in errors}, 'midpoint' if panels else 'analytic',
            token, (panels or 0, 4), 'max absolute per array', 'linear envelope integral'))
    evidence = ensemble.ConvergenceEvidence(token, convention.model_scope, tuple(rows), 'analytic pulse')
    return ensemble.SuppliedPathPacket(packet, convention, evidence)


def test_stream_preserves_source_sum_and_adds_poisson_number_once():
    flow = maxwell_box_inflow([-1e-4]*3, [1e-4]*3, temperature_K=380., mass_kg=constants.MASS_85RB,
                              density_m3=1e12, points_per_face_power=0, seed=3, source='test box')
    c = ensemble.PumpOnlyConvention(
        analysis_axis=RF, number_density_m3=flow.density_m3, coupling_scales=np.ones(4),
        readout_scales=np.ones(4), source_names=SOURCES, carrier_offsets_at_rest_rad_s=OFFSETS,
        port_wavevectors_rad_m=np.zeros((4, 3)), model_id='linear pulse', model_scope='analytic_fixture',
        provenance='manufactured moments', phase_provenance='uniform common beat')
    result = ensemble.aggregate_pump_only_stream(flow, c, lambda path: _supply(path, c))
    assert result['path_evidence_passed'] and not result['certified']
    assert result['consumed_path_count'] == 6
    actual = result['spectra']
    expected = {}
    for duration, rate in zip(flow.residence_time_s, flow.rate_s_inverse):
        p = _packet(duration)
        for name in ('greater_by_source', 'lesser_by_source', 'retarded_response', 'poisson_number'):
            value = _outer(p) if name == 'poisson_number' else p[name]
            expected[name] = expected.get(name, 0.) + rate*_average(value)
    for name in ('greater', 'lesser'):
        expected['internal_'+name] = expected[name+'_by_source'].sum(axis=0)
        expected[name] = expected['internal_'+name] + expected['poisson_number']
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-15, atol=0.)
        assert not actual[key].flags.writeable
    p = _packet(flow.residence_time_s[0])
    missing = ensemble.aggregate_pump_only_stream(flow, c, lambda path: ensemble.SuppliedPathPacket(p, c))
    assert missing['consumed_path_count'] == 1 and missing['spectra'] is None
    p['metadata']['pump_only'] = False
    with pytest.raises(ValueError, match='non-pump-only'):
        ensemble.aggregate_pump_only_stream(flow, c, lambda path: ensemble.SuppliedPathPacket(p, c))
