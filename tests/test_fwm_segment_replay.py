"""A03: the mean recurrence exposes its per-segment drift and scales.

The record is checked against independent arithmetic (scipy expm, the
amplitude recurrence and the pump debit), and the compiled gain-only kernel
is compared with the NumPy recurrence on the same inputs.
"""
import numpy as np
import pytest
from scipy.linalg import expm

from gabes import fwm_chi_gain, kernels
from gabes.schemes import fwm

# Unequal diagonals, complex reciprocal and nonreciprocal couplings.
DRIFTS = np.array([
    [[-4.+30j, 160j], [-160j, -6.-20j]],
    [[-7.-15j, 90.+20j], [90.-20j, -2.+25j]],
    [[-18.+80j, 45.-10j], [55.+12j, -12.-50j]],
    [[-30.+5j, 400.+300j], [400.-300j, -25.-5j]],
])
LENGTH = .0125
PROFILE = np.linspace(.4, 1., 16)


def _record(seed, pump=1.5e-4, area=1.8, drift=DRIFTS):
    return kernels.depleted_transfer_from_drift(
        drift, LENGTH, PROFILE, pump, seed, conjugate_power_ratio=area, record_segments=True)


@pytest.mark.parametrize("seed", [1e-5, 1e-12, 0.], ids=["seed", "weak", "dark"])
def test_record_reconstructs_both_gains_and_the_transfer(seed):
    pump, area = 1.5e-4, 1.8
    gs, gc, transfer, remaining, record = _record(seed, pump, area)
    plain = kernels.depleted_transfer_from_drift(
        DRIFTS, LENGTH, PROFILE, pump, seed, conjugate_power_ratio=area)
    for recorded, reference in zip((gs, gc, transfer, remaining), plain):
        np.testing.assert_array_equal(recorded, reference)  # arithmetic unchanged
    dz = record["segment_length_m"]
    assert dz == pytest.approx(LENGTH / PROFILE.size)
    floor = max(seed, 1e-30)
    for row, drift in enumerate(DRIFTS):
        product = np.eye(2, dtype=complex)
        amplitude = np.array([np.sqrt(floor), 0j])
        left = pump
        for segment in range(PROFILE.size):
            # Depletion scale from the pump left before this segment.
            assert record["depletion_scale"][row, segment] == pytest.approx(
                np.sqrt(np.clip(left / pump, 0., 1.)), rel=1e-12)
            scale = record["coupling_scale"][row, segment]
            assert scale == pytest.approx(PROFILE[segment] * record["depletion_scale"][row, segment],
                                          rel=1e-12)
            local = drift.copy()
            local[0, 1] *= scale
            local[1, 0] *= scale
            step = expm(local * dz)
            np.testing.assert_allclose(record["transfer"][row, segment], step, rtol=1e-10, atol=1e-14)
            amplitude = step @ amplitude
            product = step @ product
            left = max(pump - max(abs(amplitude[0])**2 - seed, 0.) - abs(amplitude[1])**2 * area, 0.)
            assert record["pump_remaining_W"][row, segment] == pytest.approx(left, rel=1e-9, abs=1e-20)
        np.testing.assert_allclose(transfer[row], product, rtol=1e-9, atol=1e-14)
        assert gs[row] == pytest.approx(abs(product[0, 0])**2, rel=1e-9)
        assert gc[row] == pytest.approx(abs(product[1, 0])**2, rel=1e-9)


def test_depletion_lowers_the_coupling_scale_only_where_the_pump_is_spent():
    strong = np.array([[[-1.+0j, 900.+0j], [900.+0j, -1.+0j]]])
    gs, _, _, remaining, record = _record(1e-6, pump=2e-4, area=1., drift=strong)
    assert gs[0] > 10.
    assert record["depletion_scale"][0, 0] == 1.
    assert record["depletion_scale"][0, -1] < .99
    assert remaining[0] < 2e-4
    np.testing.assert_allclose(record["coupling_scale"][0],
                               PROFILE * record["depletion_scale"][0], rtol=1e-12)


@pytest.mark.parametrize("area", [1., 1.8])
def test_compiled_kernel_matches_the_numpy_recurrence(area):
    seed, pump = 1e-5, 1.5e-4
    gs, gc, _, _, _ = _record(seed, pump, area)
    compiled_s, compiled_c, clipped = fwm_chi_gain.propagate(
        DRIFTS, LENGTH, PROFILE, pump, seed, area)
    assert not np.any(clipped)
    np.testing.assert_allclose(compiled_s, gs, rtol=3e-13)
    np.testing.assert_allclose(compiled_c, gc * area, rtol=3e-13)


@pytest.fixture(scope="module")
def default_raw():
    scheme = fwm.FWMScheme()
    return scheme.compute(dict(scheme.defaults()))


def test_selected_row_replay_reproduces_the_stored_gains(default_raw):
    raw = default_raw
    axis = raw["probe_axis_GHz"]
    for index in (0, axis.size // 3, axis.size // 2, axis.size - 1):
        replay = fwm.selected_row_segments(raw, axis[index])
        assert replay["available"] and replay["row_index"] == index
        # One row replayed alone sums its segments in another order than the grid; with
        # the G1 line data this can differ by one ulp on some platforms (Linux, NumPy
        # 2.5), so compare within a few ulps instead of bit for bit.
        np.testing.assert_allclose(replay["G_s"], raw["G_s"][index], rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(replay["G_c"], raw["G_c"][index], rtol=1e-14, atol=0.0)
        product = np.eye(2, dtype=complex)
        for step in replay["segment_transfer"]:
            product = step @ product
        np.testing.assert_allclose(replay["transfer"], product, rtol=1e-12, atol=1e-15)
        drift = replay["drift_per_m"]
        # Off-diagonal phase is kept; only the magnitude is scaled.
        for arm in ((0, 1), (1, 0)):
            ratio = replay["segment_drift_per_m"][:, arm[0], arm[1]] / drift[arm]
            np.testing.assert_allclose(ratio.real, replay["coupling_scale"], rtol=1e-12)
            np.testing.assert_allclose(ratio.imag, 0., atol=1e-12)
        np.testing.assert_array_equal(replay["segment_drift_per_m"][:, 0, 0], drift[0, 0])


def test_selected_row_replay_refuses_unsolved_coordinates(default_raw):
    raw = default_raw
    off_grid = fwm.selected_row_segments(raw, raw["probe_axis_GHz"][3] + 1e-7)
    assert not off_grid["available"] and off_grid["status"] == "NOT_A_SOLVED_ROW"
    legacy = fwm.selected_row_segments({"probe_axis_GHz": raw["probe_axis_GHz"]},
                                       raw["probe_axis_GHz"][0])
    assert legacy["status"] == "UNAVAILABLE_NO_PROPAGATION_SNAPSHOT"
