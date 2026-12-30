"""Decibels: one implementation of 10 log10, 20 log10 and their inverses.

A power ratio r is ``10 log10 r`` dB and an amplitude ratio ``20 log10 r`` dB. A
power in dBm is referred to 1 mW.

Two flavours of the logarithm are kept apart on purpose. ``math.log10`` and
``numpy.log10`` need not round alike, so the scalar functions use ``math`` and
the ``*_array`` functions use NumPy, as their callers did before they moved here.
The inverse uses the ``**`` operator for both, which keeps the type of its input.
Floors, NaN masks and refusals of zero stay with the caller: they differ on
purpose (a trace floor, an undefined margin, a decibel axis).
"""
import math

import numpy as np

#: Reference of dBm.
MILLIWATT_W = 1e-3


def power_db(ratio):
    """10 log10 of a positive scalar power ratio."""
    return 10.0 * math.log10(ratio)


def amplitude_db(ratio):
    """20 log10 of a positive scalar amplitude ratio (current, voltage, field)."""
    return 20.0 * math.log10(ratio)


def power_db_array(ratio):
    """10 log10 of power ratios with NumPy (array or NumPy scalar out)."""
    return 10.0 * np.log10(ratio)


def amplitude_db_array(ratio):
    """20 log10 of amplitude ratios with NumPy."""
    return 20.0 * np.log10(ratio)


def from_db(value_db):
    """Power ratio of a level in dB: 10**(dB/10), for a scalar or an array."""
    return 10.0 ** (value_db / 10.0)


def dbm_to_watt(value_dbm):
    """Power in W of a level in dBm, for a scalar or an array."""
    return MILLIWATT_W * from_db(value_dbm)


def watt_to_dbm(power_w):
    """Level in dBm of a positive scalar power in W."""
    return power_db(power_w / MILLIWATT_W)


def watt_to_dbm_array(power_w):
    """Levels in dBm of powers in W with NumPy."""
    return power_db_array(power_w / MILLIWATT_W)
