"""Physical amplifier for the SABES source chain. Opt-in.

The default source chain uses `devices.TaperedAmplifier`: one-pole saturation and a
constant ASE share, all with nominal values. This module builds the same stage from what
a bench can say about a real one: a law fitted to it or a measured table, and one
statement about its spontaneous emission with the plane where it was found. The physics
is in `gabes.optical_amplifier`; this module holds the apparatus inputs.

A power meter behind the amplifier sees the line and the ASE together. A law and a table
give that sum, called all light here, and only a stated share turns it into line power.

ASE in the spatial mode of the line follows it through fibres. The rest stays outside
every single-mode fibre. Which part is which is an input, and without it all ASE counts
as guided and the results are marked as upper bounds.

Nothing about the installed amplifier is known here.
"""
from bisect import bisect_right
from dataclasses import dataclass

import math

from gabes import decibel, optical_amplifier
from gabes.optical_amplifier import Density, DistributedLaw, OnePoleLaw

from .devices import INPUT_EXTINCTION_RATIO, Polarizer, amplified

#: Upper end of the seed power in two published data sheets of 780 and 795 nm chips.
PUBLISHED_MAX_INPUT_W = 0.050
PLANES = ("amplifier", "behind fibre")


class TableLeft(ValueError):
    """An output was asked of a measured table outside its range."""


@dataclass(frozen=True)
class OutputTable:
    """Measured output, all light, for every pair of a current and an input power.

    ``outputs_w`` holds one row per current. Interpolation is linear in both, and
    nothing is given outside. A table of one input power holds for that power only.
    """
    currents_a: tuple
    inputs_w: tuple
    outputs_w: tuple
    source: str

    def __post_init__(self):
        for name in ("currents_a", "inputs_w"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        object.__setattr__(self, "outputs_w", tuple(
            tuple(float(v) for v in row) for row in self.outputs_w))
        for values in (self.currents_a, self.inputs_w):
            if not all(low < high for low, high in zip(values, values[1:])):
                raise ValueError("currents and inputs must rise from one entry to the next")
        if len(self.currents_a) < 2 or not self.inputs_w or not self.inputs_w[0] > 0.0:
            raise ValueError("a table needs two currents and an input power above zero")
        if len(self.outputs_w) != len(self.currents_a) or any(
                len(row) != len(self.inputs_w) for row in self.outputs_w):
            raise ValueError("a table needs one output for every current and input")
        if not all(0.0 <= v < math.inf for row in self.outputs_w for v in row):
            raise ValueError("outputs must be finite and not negative")
        if not self.source:
            raise ValueError("a table needs its source")

    def _place(self, values, value, name, unit):
        low, high = values[0], values[-1]
        slack = 0.01 * low if len(values) == 1 else 1e-9 * high
        if not low - slack <= value <= high + slack:
            raise TableLeft(f"{name} {value:.4g} {unit} is outside the measured table, "
                            f"which holds {low:.4g} to {high:.4g} {unit}")
        if len(values) == 1:
            return 0, 0, 0.0
        index = min(max(bisect_right(values, value) - 1, 0), len(values) - 2)
        return index, index + 1, (value - values[index]) / (values[index + 1] - values[index])

    def _cell(self, current_a, input_w):
        """Output and its two slopes."""
        a, b, up = self._place(self.currents_a, current_a, "current", "A")
        c, d, right = self._place(self.inputs_w, input_w, "input power", "W")
        rows = self.outputs_w
        low = rows[a][c] + right * (rows[a][d] - rows[a][c])
        high = rows[b][c] + right * (rows[b][d] - rows[b][c])
        by_current = (high - low) / (self.currents_a[b] - self.currents_a[a])
        by_input = None
        if c != d:
            left, far = (rows[a][k] + up * (rows[b][k] - rows[a][k]) for k in (c, d))
            by_input = (far - left) / (self.inputs_w[d] - self.inputs_w[c])
        return low + up * (high - low), by_current, by_input

    def output_w(self, current_a, input_w):
        return self._cell(current_a, input_w)[0]

    def input_sensitivity(self, current_a, input_w):
        """d ln P_out/d ln P_in, None for a table of one input power."""
        out, _, slope = self._cell(current_a, input_w)
        return None if slope is None or out <= 0.0 else slope * input_w / out

    def current_sensitivity(self, current_a, input_w):
        """d ln P_out/dI [1/A], None without output."""
        out, slope, _ = self._cell(current_a, input_w)
        return slope / out if out > 0.0 else None


@dataclass(frozen=True)
class AseInput:
    """One statement about the ASE, given in one of three ways:

      noise_figure_db   quantum estimate of the density in the mode of the line, with
                        ``input_coupling``, the part of the light that enters the chip,
                        and ``laser_density``, what the light brought along
      density           measured or published density per line power
      share             measured share of all light

    plane            where density or share were found, "amplifier" or "behind fibre".
                     Only the second holds light of the guided mode alone
    guided_fraction  part of the ASE power at the amplifier that is in the mode of the
                     line. None if it is not known
    width_hz         effective width, density times width = broad power over line power.
                     Only with it does a density give a broad power, or a share a density
    """
    noise_figure_db: float | None = None
    input_coupling: float | None = None
    laser_density: Density | None = None
    density: Density | None = None
    share: float | None = None
    plane: str = "amplifier"
    guided_fraction: float | None = None
    width_hz: float | None = None

    def __post_init__(self):
        given = [v is not None for v in (self.noise_figure_db, self.density, self.share)]
        if sum(given) != 1:
            raise ValueError("state the ASE once: a noise figure, a density or a share")
        if self.plane not in PLANES:
            raise ValueError(f"unknown plane of the ASE: {self.plane!r}")
        if self.noise_figure_db is None and (
                self.input_coupling is not None or self.laser_density is not None):
            raise ValueError("input coupling and laser density belong to a noise figure")
        if self.noise_figure_db is not None:
            optical_amplifier.density_from_noise_figure(
                self.noise_figure_db, 1.0, 1.0, self.input_coupling)
        if self.share is not None:
            optical_amplifier.ratio_from_share(self.share)
        if self.guided_fraction is not None:
            if self.share is None or self.plane != "amplifier":
                raise ValueError("a guided fraction divides a share found at the amplifier")
            if not 0.0 <= self.guided_fraction <= 1.0:
                raise ValueError("the guided fraction lies between 0 and 1")
        if self.width_hz is not None and not 0.0 < self.width_hz < math.inf:
            raise ValueError("the effective width must be positive")


@dataclass(frozen=True)
class AseState:
    """ASE at the amplifier output. Ratios are broad power over line power.

    ``guided`` is in the mode of the line, ``other`` is not. None stands for unknown.
    ``guided_is_bound`` marks an upper bound.
    """
    guided: float | None
    other: float | None
    guided_is_bound: bool
    density: Density | None

    @property
    def share(self):
        """ASE share of all light, None if a part is unknown."""
        if self.guided is None or self.other is None:
            return None
        return optical_amplifier.share_from_ratio(self.guided + self.other)


def share_state(share, *, plane="amplifier", guided_fraction=None, width_hz=None):
    """`AseState` of a stated share."""
    ratio = optical_amplifier.ratio_from_share(share)
    if plane == "behind fibre":
        guided, other, bound = ratio, None, False
    elif guided_fraction is None:
        guided, other, bound = ratio, 0.0, share > 0.0
    else:
        guided, other, bound = ratio * guided_fraction, ratio * (1.0 - guided_fraction), False
    density = optical_amplifier.density_from_share(
        optical_amplifier.share_from_ratio(guided), width_hz)
    if density is not None and bound:
        density = density.times(1.0, is_bound=True)
    return AseState(guided, other, bound, density)


@dataclass(frozen=True)
class PhysicalAmplifier:
    """Inputs of the physical route.

    law or table       output of all light, `OnePoleLaw`, `DistributedLaw` or `OutputTable`
    ase                `AseInput`, None if nothing is known. The line then counts as all
                       light
    unseeded_output_w  measured output without input light at this current. None: unknown
    m2_out             None takes the calibrated value
    max_input_w, limits_source
                       largest input power and where the limit comes from
    """
    law: OnePoleLaw | DistributedLaw | None = None
    table: OutputTable | None = None
    ase: AseInput | None = None
    unseeded_output_w: float | None = None
    m2_out: float | None = None
    max_input_w: float = PUBLISHED_MAX_INPUT_W
    limits_source: str = "published chips"

    def __post_init__(self):
        if (self.law is None) == (self.table is None):
            raise ValueError("state the output once: a law or a measured table")
        if self.unseeded_output_w is not None and not 0.0 <= self.unseeded_output_w < math.inf:
            raise ValueError("the unseeded output must be finite and not negative")
        if not self.max_input_w > 0.0:
            raise ValueError("the largest input power must be positive")

    def build(self, current_a, frequency_hz, calibration):
        return AmplifierStage(
            self, current_a, frequency_hz,
            calibration.value("ta_m2_out") if self.m2_out is None else self.m2_out)


@dataclass(frozen=True)
class AmplifierStage:
    """The amplifier at one current."""
    inputs: PhysicalAmplifier
    current_a: float
    frequency_hz: float
    m2_out: float

    @property
    def source(self):
        """The law or the table, whichever was given."""
        return self.inputs.law or self.inputs.table

    def entering(self, beam):
        """The part of ``beam`` that is amplified, the one along the gain axis."""
        return Polarizer(0.0, INPUT_EXTINCTION_RATIO).apply(beam)

    def gain_output_w(self, input_w):
        """All light behind the chip, None without input if it was never measured."""
        if input_w <= 0.0:
            return self.inputs.unseeded_output_w
        return self.source.output_w(self.current_a, input_w)

    def ase_state(self, input_w):
        """What is known about the ASE with this input."""
        given = self.inputs.ase
        if given is None or input_w <= 0.0:
            return AseState(None, None, False, None)
        if given.share is not None:
            return share_state(given.share, plane=given.plane, width_hz=given.width_hz,
                               guided_fraction=given.guided_fraction)
        if given.density is not None:
            # In front of a fibre a measured density also holds other spatial modes.
            density = given.density.times(1.0, is_bound=given.plane == "amplifier")
        else:
            density = optical_amplifier.density_from_noise_figure(
                given.noise_figure_db, input_w, self.frequency_hz, given.input_coupling)
            if given.laser_density is not None:
                density = density.plus(given.laser_density)
        guided = None if given.width_hz is None else density.per_hz * given.width_hz
        return AseState(guided, None, density.is_bound, density)

    def line_output_w(self, input_w):
        """Power of the line: all light without the ASE that is known."""
        if input_w <= 0.0:
            return 0.0
        ase = self.ase_state(input_w)
        known = (ase.guided or 0.0) + (ase.other or 0.0)
        return self.gain_output_w(input_w) * (
            1.0 - optical_amplifier.share_from_ratio(known))

    def apply(self, beam):
        entering = self.entering(beam)
        return amplified(entering, self.line_output_w(entering.total_power_w), self.m2_out)

    def warnings(self, input_w):
        """Conditions under which the numbers of this stage should not be trusted."""
        inputs = self.inputs
        found = list(input_warnings(input_w, inputs.max_input_w, inputs.limits_source,
                                    inputs.unseeded_output_w))
        slope = getattr(inputs.law, "slope_w_per_a", 0.0)
        limit = optical_amplifier.power_per_current_limit(self.frequency_hz)
        if slope > limit:
            found.append(f"the amplifier slope of {slope:.3g} W/A is above {limit:.3g} W/A, "
                         "one photon per electron")
        share = self.ase_state(input_w).share
        if share is not None and inputs.unseeded_output_w is not None:
            seeded = share * self.gain_output_w(input_w)
            if seeded > inputs.unseeded_output_w:
                found.append(
                    f"ASE of {seeded * 1e3:.3g} mW with seed is above the "
                    f"{inputs.unseeded_output_w * 1e3:.3g} mW without seed: at one current "
                    "and temperature the seed can only lower it")
        return tuple(found)


def input_warnings(input_w, max_input_w=PUBLISHED_MAX_INPUT_W, source="published chips",
                   unseeded_output_w=None):
    """Warnings of either route about the light at the amplifier input."""
    if input_w <= 0.0:
        light = ("of unknown power" if unseeded_output_w is None
                 else f"of {unseeded_output_w * 1e3:.3g} mW")
        return (f"no light enters the amplifier: it emits only ASE {light}, and running it "
                "like this can damage it",)
    if input_w > max_input_w:
        return (f"amplifier input {input_w * 1e3:.1f} mW is above {max_input_w * 1e3:.0f} mW "
                f"({source})",)
    return ()


def ase_state(chain):
    """`AseState` of either route. The effective one knows only its calibrated share."""
    if chain.ta_model == "physical":
        return chain.amplifier.ase_state(chain.amplifier_input_w)
    if chain.amplifier_input_w <= 0.0:
        return AseState(None, None, False, None)
    return share_state(chain.amplifier.ase_fraction)


def amplifier_view(chain):
    """Small-signal gain and sensitivities of either route, None where not known.

    ``input_sensitivity`` is the share of a small relative change of the input power that
    reaches the output, and ``current_sensitivity`` the relative output change per ampere.
    """
    stage, input_w = chain.amplifier, chain.amplifier_input_w
    if chain.ta_model == "physical":
        source, current = stage.source, stage.current_a
        origin = ("measured table" if stage.inputs.table is not None else
                  "one-pole law" if isinstance(source, OnePoleLaw) else "distributed law")
    else:
        source, current, origin = stage.law, stage.current_a, "nominal one-pole law"
    gain = source.small_signal_gain(current) if hasattr(source, "small_signal_gain") else None
    lit = input_w > 0.0
    return dict(
        origin=origin, input_w=input_w,
        small_signal_gain_db=decibel.power_db(gain) if gain else None,
        input_sensitivity=source.input_sensitivity(current, input_w) if lit else None,
        current_sensitivity_per_a=source.current_sensitivity(current, input_w)
        if lit else None)


def amplifier_record(chain):
    """The amplifier of a chain as plain values, for a session export."""
    stage, input_w = chain.amplifier, chain.amplifier_input_w
    ase = ase_state(chain)
    record = dict(
        model=chain.ta_model, current_a=stage.current_a, m2_out=stage.m2_out,
        **amplifier_view(chain),
        all_light_w=stage.gain_output_w(input_w) if input_w > 0.0
        or chain.ta_model == "physical" else None,
        line_output_w=stage.line_output_w(input_w),
        ase=dict(share=ase.share, guided_over_line=ase.guided, other_modes_over_line=ase.other,
                 guided_is_upper_bound=ase.guided_is_bound, density_per_line_power=ase.density))
    if chain.ta_model == "physical":
        record["inputs"] = stage.inputs
    return record
