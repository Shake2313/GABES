"""A09: stimulated-emission and correlated noise sources, derived separately.

The sources come from the microscopic reduced D1 sector (both orderings and
both RF signs). Independent checks: the pump-off limit (atoms in ground
states: pure absorption, no emission, no pair noise), the medium-free limit,
the conjugate companion at -Omega, positivity, the commutator and the
rejection of a diagonal bath substituted for an active, nonreciprocal drift.
"""
import numpy as np
import pytest

from gabes.fwm_quantum import noise_sources as ns
from gabes.fwm_quantum.field import reduced_field_pair
from gabes.fwm_quantum.inputs import ReducedPowerInputs, signed_rf_axis
from gabes.fwm_quantum.model import reduced_pump_noise
from gabes.fwm_quantum.normalization import optical_carriers, reduced_dipoles
from gabes.fwm_quantum.passive_noise import passive_vacuum_generator
from gabes.quantum.traveling import constant_segment

TWO_PI = 2 * np.pi
AXIS = signed_rf_axis([1e6, 2e6])
INPUTS = ReducedPowerInputs(
    pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e17,
    uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=8e-6,
    one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * 8e6,
    transit_rate_s_inverse=TWO_PI * 100e3)


def _pair(pump_W=INPUTS.pump_power_W, density=INPUTS.number_density_m3, mismatch=0.0):
    coupling = reduced_dipoles("uniform-zeeman-rms")
    atom = reduced_pump_noise(coupling.pump_rabi_rad_s(pump_W, INPUTS.pump_waist_m),
                              INPUTS.one_photon_rad_s,
                              transit_rate_s_inverse=INPUTS.transit_rate_s_inverse,
                              transition_scales=coupling.transition_scales)
    return reduced_field_pair(
        atom, INPUTS.detunings, AXIS, number_density_m3=density,
        uniform_area_m2=INPUTS.uniform_area_m2,
        optical_omega_rad_s=optical_carriers(INPUTS.detunings)[1:],
        effective_dipole_C_m=coupling.base_dipole_C_m,
        transition_scales=coupling.transition_scales, phase_mismatch_rad_m=mismatch)


@pytest.fixture(scope="module")
def pumped():
    pair = _pair()
    return pair, ns.reduced_pair_noise_sources(pair)


@pytest.mark.parametrize("sector", ["main", "companion"])
def test_separated_sources_rebuild_both_orderings_exactly(pumped, sector):
    pair, result = pumped
    local, sources = getattr(pair, sector), result[sector]
    greater, lesser = sources.orderings()
    np.testing.assert_allclose(greater, local.noise_greater, rtol=0, atol=1e-15)
    np.testing.assert_allclose(lesser, local.noise_lesser, rtol=0, atol=1e-15)
    assert sources.reservoir_names == local.reservoir_names
    assert sources.provenance["sector"] == sector
    assert sources.provenance["frame"] == local.frequency_axis.frame


@pytest.mark.parametrize("sector", ["main", "companion"])
def test_balance_positivity_and_commutator(pumped, sector):
    balance = pumped[1][sector].balance()
    assert balance["net_gain_relative_residual"] < 1e-10
    assert balance["pair_commutator_relative_residual"] < 1e-10
    assert balance["minimum_rate_relative"] > -1e-12
    assert balance["cauchy_schwarz_excess_relative"] < 1e-12


def test_pumped_sector_has_emission_and_pair_sources_beside_absorption(pumped):
    main = pumped[1]["main"]
    assert np.all(main.emission > 0) and np.all(main.absorption > 0)
    assert np.all(np.abs(main.correlated_greater) > 0.1 * main.emission[:, 1])
    # Per-reservoir provenance: the sources come from named atomic channels.
    names = main.reservoir_names
    assert any(n.startswith("decay") for n in names) and any(n.startswith("transit") for n in names)


def test_plus_and_minus_sidebands_agree_through_the_conjugate_companion(pumped):
    consistency = pumped[1]["sideband_consistency"]
    for key in ("absorption", "emission", "correlated", "drift"):
        assert consistency[key] < 1e-10, key


def test_pump_off_limit_is_pure_absorption():
    result = ns.reduced_pair_noise_sources(_pair(pump_W=0.0))
    main = result["main"]
    scale = np.max(main.absorption)
    assert scale > 0
    assert np.max(main.emission) < 1e-12 * scale
    assert np.max(np.abs(main.correlated_greater)) < 1e-12 * scale
    assert np.max(np.abs(main.correlated_lesser)) < 1e-12 * scale
    # Ground-state atoms: only the probe (g2 lowering) is absorbed in this frame.
    np.testing.assert_allclose(main.emission - main.absorption,
                               2 * np.real(np.diagonal(main.drift, axis1=-2, axis2=-1)),
                               atol=1e-12 * scale)


def test_medium_free_limit_has_no_sources_and_identity_transfer():
    pair = _pair(density=0.0)
    result = ns.reduced_pair_noise_sources(pair)
    for sources in (result["main"], result["companion"]):
        for value in (sources.absorption, sources.emission,
                      sources.correlated_greater, sources.correlated_lesser, sources.drift):
            assert np.max(np.abs(value)) == 0.0
    transfer = constant_segment(pair.main, INPUTS.length_m)
    np.testing.assert_array_equal(transfer.transfer, np.broadcast_to(np.eye(2), (5, 2, 2)))
    greater, lesser = transfer.vacuum_output()
    np.testing.assert_allclose(greater, np.broadcast_to(np.diag([1., 0.]), (5, 2, 2)), atol=0)
    np.testing.assert_allclose(lesser, np.broadcast_to(np.diag([0., 1.]), (5, 2, 2)), atol=0)


def test_microscopic_bath_is_accepted_and_a_diagonal_substitute_is_rejected(pumped):
    pair = pumped[0]
    local = pair.main
    accepted = ns.check_candidate_bath(local.drift, local.noise_greater, local.noise_lesser,
                                       local.signs)
    assert accepted["accepted"] and accepted["bath_constructed"] is False
    # The drift is active and nonreciprocal: the passive path refuses it.
    with pytest.raises(ValueError, match="NONRECIPROCAL_COUPLING"):
        passive_vacuum_generator(local.drift[2], omega_rad_s=(0.0,))
    # Arbitrary diagonal substitute: keep each net diagonal rate, drop pair noise.
    k = -(local.drift @ np.diag(local.signs) + np.diag(local.signs) @ local.drift.conj().swapaxes(-1, -2))
    diag_g = np.zeros_like(k)
    diag_l = np.zeros_like(k)
    for i, s in enumerate(local.signs):
        rate = np.real(k[:, i, i])
        diag_g[:, i, i] = np.maximum(rate, 0)
        diag_l[:, i, i] = np.maximum(-rate, 0)
    rejected = ns.check_candidate_bath(local.drift, diag_g, diag_l, local.signs)
    assert not rejected["accepted"]
    assert ns.DIAGONAL_SUBSTITUTE in rejected["reasons"]
    assert ns.COMMUTATOR_MISMATCH in rejected["reasons"]


def test_sign_folded_active_diagonal_is_rejected():
    drift = np.array([[+4. + 0j, 0], [0, -1. + 0j]])      # probe gain
    folded_g = np.diag([4. * 2, 0.]).astype(complex)      # |gain| put into absorption
    folded_l = np.diag([0., 2.]).astype(complex)
    result = ns.check_candidate_bath(drift, folded_g, folded_l, (1, -1))
    assert ns.COMMUTATOR_MISMATCH in result["reasons"]
    proper_g = np.diag([0., 0.]).astype(complex)
    proper_l = np.diag([8., 2.]).astype(complex)          # emission ordering for a, absorption for b
    assert ns.check_candidate_bath(drift, proper_g, proper_l, (1, -1))["accepted"]
    negative = ns.check_candidate_bath(drift, np.diag([-1., 0.]), np.diag([7., 2.]), (1, -1))
    assert ns.NOT_POSITIVE in negative["reasons"]


def test_sources_need_a_microscopic_sector_and_provenance(pumped):
    pair = pumped[0]
    with pytest.raises(TypeError, match="drift alone"):
        ns.derive_noise_sources(pair.main.drift, provenance=ns.REDUCED_PAIR_PROVENANCE)
    with pytest.raises(ValueError, match="provenance"):
        ns.derive_noise_sources(pair.main, provenance={"model": "x"})
