"""Detuning selection policies shared by the seeded squeezing analyses."""
from dataclasses import dataclass

import numpy as np


GAP_MIN, GAP_MAX = 0.5, 1.5


def gap_in_range(gap):
    """Inclusive twin-beam gain-difference gate."""
    return (gap >= GAP_MIN) & (gap <= GAP_MAX)


def near_edge(index, size):
    return bool(index < 2 or index >= size - 2)


@dataclass(frozen=True)
class Selection:
    noise: np.ndarray
    gap: np.ndarray
    gap_bad: np.ndarray
    edge: np.ndarray
    valid: np.ndarray

    def minimum(self):
        """Flat index of the first trusted minimum, or None for caller-specific fallback."""
        if not self.valid.any():
            return None
        return int(np.argmin(np.where(self.valid, self.noise, np.inf)))


def select_detuning(noise, signal, conjugate, *, exclude_edges=0,
                    rejected=None, allow_nan_gap=False):
    """Gate the last (detuning) axis, keeping rejection and edge masks separate.

    The angle scan historically rejects only out-of-range comparisons. A NaN
    gap with finite noise therefore survives there alone. Frontier and variable
    scans tag edges after selection. The tolerance scan drops two samples.
    """
    gap = signal - conjugate
    gap_bad = ~gap_in_range(gap)
    if allow_nan_gap:
        gap_bad &= ~np.isnan(gap)
    edge = np.zeros_like(noise, dtype=bool)
    if exclude_edges:
        edge[..., :exclude_edges] = edge[..., -exclude_edges:] = True
    valid = np.isfinite(noise) & ~gap_bad & ~edge
    if rejected is not None:
        valid &= ~np.asarray(rejected, dtype=bool)
    return Selection(noise, gap, gap_bad, edge, valid)
