"""Where the broad light of the amplifier goes: pump path and seed path of a chain.

The ledger reads a solved chain. ASE is a continuum, so it is never added to the
spectral lines of a beam or to the power that drives the atoms.

Per plane it follows two numbers that behave differently:

  - Broad power. A surface or a fibre takes the same part of it as of the line, etalons
    take far more: a row passes the mean of its comb.
  - Density per line power next to the line, which makes the beat noise. Filters that
    pass the line leave it alone. Only the modulator raises it, by one over the share of
    the light that it leaves in the seed line.

Light in other spatial modes than the line ends at the first single-mode fibre.

The mean of a row of etalons depends on spacings that differ by less than anyone usually
knows. With equal spacings and all peaks on one centre it is an upper bound, and that is
what is used unless the real spacings and the shape of the continuum are given. The
stages are taken as isolated, whatever cascade rule the chain uses.
"""
from dataclasses import dataclass

import math

import numpy as np

from gabes import etalon as etalon_optics
from gabes import optical_amplifier
from gabes.optical_amplifier import Density

from .amplifier_stage import ase_state
from .etalon_stage import PhysicalStage

_POINTS_PER_WIDTH = 40


@dataclass(frozen=True)
class AseRow:
    """One plane. ``line_w`` is the pump or, behind the modulator, the seed line.

    ``guided_w`` and ``other_w`` are broad powers inside and outside the mode of the
    line, None if not known. ``is_bound`` marks ``guided_w`` as an upper bound, which it
    never is if it rests on a lower estimate. ``density`` is r of the line at this plane.
    """
    path: str
    plane: str
    line_w: float
    guided_w: float | None
    other_w: float | None
    is_bound: bool
    density: Density | None

    @property
    def ratio(self):
        """Broad light in the mode of the line over the line."""
        if self.guided_w is None or self.line_w <= 0.0:
            return None
        return self.guided_w / self.line_w


def stage_curve(stage, spacing_hz=None):
    """Transmission of one stage around its own peak, as a function of an array [Hz].

    ``spacing_hz`` replaces the spacing of the stage and keeps its width in hertz.
    """
    spacing = stage.fsr_hz if spacing_hz is None else spacing_hz
    if isinstance(stage, PhysicalStage):
        phase = math.pi / spacing
        return lambda offset: np.asarray(
            stage.spread.transmission(stage.mirrors, phase * offset).total, dtype=float)
    coefficient = etalon_optics.coefficient_from_fwhm(stage.fwhm_hz, spacing)
    return lambda offset: ((stage.peak_transmission - stage.leak)
                           * etalon_optics.airy(math.pi * offset / spacing, coefficient)
                           + stage.leak)


def _width(stage):
    return stage.fwhm_hz or stage.fsr_hz


def comb_transmission(stages, *, continuum=None, spacings_hz=None):
    """(share of a continuum that passes a row, whether it is an upper bound).

    Without ``spacings_hz``, one per stage, all stages have the first spacing and one
    centre. With them the shape of the ``continuum`` is needed too, because its width
    decides how far the combs walk apart.
    """
    if not stages:
        return 1.0, False
    if (continuum is None) != (spacings_hz is None):
        raise ValueError("real spacings need the shape of the continuum, and the shape "
                         "only matters with real spacings")
    if spacings_hz is not None:
        if len(spacings_hz) < len(stages):
            raise ValueError("one spacing is needed for every etalon")
        curves = [_from_seed(stage, spacing) for stage, spacing in zip(stages, spacings_hz)]
        step = min(_width(stage) for stage in stages) / _POINTS_PER_WIDTH
        return optical_amplifier.continuum_transmission(curves, continuum, step), False
    points = max(int(_POINTS_PER_WIDTH * stages[0].fsr_hz
                     / min(_width(stage) for stage in stages)), 400)
    period = (np.arange(points) + 0.5) / points * stages[0].fsr_hz
    passed = np.ones(points)
    for stage in stages:
        # Physical stages turn the spacing of their own into the common period.
        passed *= stage_curve(stage)(period * stage.fsr_hz / stages[0].fsr_hz)
    return float(passed.mean()), True


def _from_seed(stage, spacing_hz):
    """`stage_curve` over the offset from the pump, so that peaks stay where they are."""
    curve = stage_curve(stage, spacing_hz)
    return lambda offset: curve(offset - stage.center_offset_hz)


def ase_budget(chain, *, continuum=None, spacings_hz=None):
    """`AseRow` for every plane of a chain, () if nothing is known about its ASE.

    ``continuum`` is a `gabes.optical_amplifier.Continuum` around the pump frequency and
    ``spacings_hz`` the measured spacing of every etalon.
    """
    state = ase_state(chain)
    low = state.density is not None and state.density.from_lower_estimate
    if state.guided is None and state.other is None and state.density is None:
        return ()
    rows = []

    def add(path, plane, line_w, ratio, density, bound=state.guided_is_bound, other=0.0):
        rows.append(AseRow(
            path, plane, line_w, None if ratio is None else ratio * line_w,
            None if other is None else other * line_w, bound and not low, density))

    guided, density = state.guided, state.density
    beams = {(row.path, row.name): row.beam for row in chain.stages}
    seed_at = lambda beam: beam.power_at(chain.seed_offset_hz, tolerance_hz=1.0)
    add("common", "amplifier", beams["common", "tapered amplifier"].total_power_w, guided,
        density, other=state.other)
    add("pump", "fibre", beams["pump", "delivery fiber"].total_power_w, guided, density)
    add("pump", "cell", chain.pump_power_w, guided, density)
    add("seed", "modulator input", beams["seed", "into fiber EOM"].total_power_w, guided,
        density)

    behind = chain.eom_output
    line_w = seed_at(behind)
    if line_w <= 0.0:
        return tuple(rows)
    share = line_w / behind.total_power_w
    if density is not None:
        density = optical_amplifier.behind_phase_modulator(density, share)
    if guided is not None:
        guided /= share
    add("seed", "modulator output", line_w, guided, density)

    broad_w, bound = None if guided is None else guided * line_w, state.guided_is_bound
    for count in range(1, len(chain.etalon_filters) + 1):
        line_w = seed_at(beams["seed", f"etalon {count}"])
        if line_w <= 0.0:
            return tuple(rows)
        if broad_w is not None:
            passed, is_bound = comb_transmission(
                chain.etalon_filters[:count], continuum=continuum, spacings_hz=spacings_hz)
            guided, bound = broad_w * passed / line_w, state.guided_is_bound or is_bound
        add("seed", f"etalon {count}", line_w, guided, density, bound)
    # Mirrors and the delivery fibre behind the etalons take the same part of both.
    add("seed", "cell", chain.wanted_seed_sideband_power_w, guided, density, bound)
    return tuple(rows)
