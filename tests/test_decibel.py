"""One implementation of the decibel conversions (gabes.decibel).

Each function is compared, bit for bit, with the expression its callers wrote out in
place before (public main da33057), on 2000 random levels and powers. Tolerance: none.
"""
import math

import numpy as np
import pytest

from gabes import decibel, electro_optic, spectrum_analyzer
from sabes import devices, noise
from sabes.instruments.base import to_dbm

RNG = np.random.default_rng(20261230)
LEVELS = RNG.uniform(-180.0, 60.0, 2000)
RATIOS = 10.0 ** RNG.uniform(-30.0, 12.0, 2000)


def _same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True) and np.array_equal(
        np.signbit(a), np.signbit(b))


def test_scalar_functions_round_like_the_old_expressions():
    for level, ratio in zip(LEVELS.tolist(), RATIOS.tolist()):
        assert decibel.power_db(ratio) == 10.0 * math.log10(ratio)
        assert decibel.amplitude_db(ratio) == 20.0 * math.log10(ratio)
        assert decibel.from_db(level) == 10.0 ** (level / 10.0)
        assert decibel.dbm_to_watt(level) == 1e-3 * 10.0 ** (level / 10.0)
        assert decibel.dbm_to_watt(level) == 10.0 ** (level / 10.0) * 1e-3
        assert decibel.watt_to_dbm(ratio) == 10.0 * math.log10(ratio / 1e-3)


def test_array_functions_round_like_the_old_expressions():
    assert _same(decibel.power_db_array(RATIOS), 10.0 * np.log10(RATIOS))
    assert _same(decibel.amplitude_db_array(RATIOS), 20.0 * np.log10(RATIOS))
    assert _same(decibel.from_db(LEVELS), 10.0 ** (LEVELS / 10.0))
    assert _same(decibel.watt_to_dbm_array(RATIOS), 10.0 * np.log10(RATIOS / 1e-3))
    # NumPy scalars keep the NumPy logarithm, as the callers had it.
    for ratio in RATIOS[:50]:
        assert float(decibel.power_db_array(ratio)) == 10.0 * float(np.log10(ratio))


def test_the_callers_return_what_they_wrote_out_before():
    for level in LEVELS.tolist():
        assert devices.db_to_fraction(level) == 10.0 ** (-abs(float(level)) / 10.0)
        assert noise._db_to_linear(level) == 10.0 ** (float(level) / 10.0)
        assert electro_optic.dbm_to_watt(level) == 10.0 ** (float(level) / 10.0) * 1e-3
    for ratio in [*RATIOS[:200].tolist(), 0.0, -1.0]:
        assert noise._linear_to_db(ratio) == 10.0 * math.log10(max(float(ratio), 1.0e-300))
    for a, b in zip(RATIOS[:200].tolist(), RATIOS[200:400].tolist()):
        assert spectrum_analyzer._ratio_db(a, b) == 10.0 * math.log10(a / b)
    assert spectrum_analyzer._ratio_db(0.0, 1.0) is None
    assert spectrum_analyzer._ratio_db(1.0, math.inf) is None
    watts = np.concatenate([RATIOS, [0.0, -2.0, np.nan, np.inf]])
    old = np.full(watts.shape, np.nan)
    old[np.isfinite(watts) & (watts <= 0.0)] = -np.inf
    positive = np.isfinite(watts) & (watts > 0.0)
    old[positive] = 10.0 * np.log10(watts[positive] / 1e-3)
    assert _same(spectrum_analyzer.watts_to_dbm(watts), old)
    floored = np.maximum(np.concatenate([RATIOS, [0.0, -2.0]]), 1e-30)
    assert _same(to_dbm(np.concatenate([RATIOS, [0.0, -2.0]])), 10.0 * np.log10(floored / 1e-3))


def test_zero_and_signs():
    assert decibel.power_db(1.0) == 0.0 and not math.copysign(1.0, decibel.power_db(1.0)) < 0
    assert decibel.from_db(0.0) == 1.0 and decibel.dbm_to_watt(0.0) == 1e-3
    assert decibel.power_db(0.5) < 0.0 < decibel.power_db(2.0)
    with pytest.raises(ValueError):
        decibel.power_db(0.0)
    with np.errstate(divide="ignore"):
        assert decibel.power_db_array(np.array([0.0]))[0] == -np.inf
