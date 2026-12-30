"""Rb D-line frequencies and elemental-density composition in one contract.

A frequency is stored as a fixed Rb85 fine-centroid reference plus an offset.
Changing isotope fractions never changes that frequency origin. Named atomic
references are coordinate conversions, not different optical frequencies.
Use offsets for detuning arithmetic: forming and subtracting optical absolute
frequencies loses sub-Hz precision. This module assigns no validity range to an
atomic response model; selecting a D line is not a claim of arbitrary-detuning
or simultaneous-D1/D2 physics support.
"""
from dataclasses import dataclass
import math

import numpy as np

from . import constants, magneto_multilevel, species


SEEDED_BRANCHES = (-1, 1)
TWO_PI = 2.0 * np.pi


REFERENCE_CHOICES = (
    "fine_centroid", "upper_ground_centroid", "lower_ground_centroid",
    "hyperfine_transition",
)


def _isotope_and_line(isotope, line):
    if isotope not in ("Rb85", "Rb87"):
        raise ValueError("isotope must be Rb85 or Rb87")
    if line not in ("D1", "D2"):
        raise ValueError("line must be D1 or D2")
    return species.ISOTOPES[isotope]


def reference_offset_hz(isotope, line, *, reference="fine_centroid",
                        ground_f=None, excited_f=None):
    """Named atomic reference minus this band's fixed Rb85 fine centroid.

    Ground-component centroids reuse the shared line-strength centroid. Exact
    hyperfine transitions reuse the shared level structure and reject forbidden
    dipole transitions. The output is an offset in ordinary Hz, not rad/s.
    """
    iso = _isotope_and_line(isotope, line)
    if reference not in REFERENCE_CHOICES:
        raise ValueError(f"reference must be one of {REFERENCE_CHOICES}")
    isotope_shift = iso.line(line)[1]-species.RB85.line(line)[1]
    if reference == "fine_centroid":
        if ground_f is not None or excited_f is not None:
            raise ValueError("fine_centroid does not accept hyperfine level selectors")
        return float(isotope_shift)
    atom = magneto_multilevel.build_multilevel_atom(isotope, line)
    ground_levels = tuple(sorted({f for f, _ in atom.ground}))
    if reference in ("upper_ground_centroid", "lower_ground_centroid"):
        if ground_f is not None or excited_f is not None:
            raise ValueError("upper/lower centroid already selects its ground level")
        selected = max(ground_levels) if reference.startswith("upper") else min(ground_levels)
        return float(isotope_shift + 1e6*magneto_multilevel.component_centroid_mhz(atom, selected))
    if (isinstance(ground_f, bool) or isinstance(excited_f, bool)
            or ground_f not in ground_levels):
        raise ValueError("hyperfine_transition requires valid ground_f and excited_f")
    excited_levels = tuple(sorted({f for f, _ in atom.excited}))
    if excited_f not in excited_levels:
        raise ValueError("hyperfine_transition requires valid ground_f and excited_f")
    if species.line_strength(ground_f, excited_f, iso.I, iso.Jg, iso.line(line)[0]) <= 0:
        raise ValueError("selected hyperfine transition is dipole-forbidden")
    ground_energy = atom.ground_energy_mhz[ground_levels.index(ground_f)]
    excited_energy = atom.excited_energy_mhz[next(
        i for i, (f, _) in enumerate(atom.excited) if f == excited_f)]
    return float(isotope_shift + 1e6*(excited_energy-ground_energy))


@dataclass(frozen=True)
class RbOpticalFrequency:
    """A physical carrier as Rb85 fine-centroid Hz plus a stable offset Hz."""
    line: str
    offset_hz: float

    def __post_init__(self):
        _isotope_and_line("Rb85", self.line)
        offset = float(self.offset_hz)
        if not math.isfinite(offset) or self.reference_hz+offset <= 0:
            raise ValueError("offset_hz must be finite and give a positive physical frequency")
        object.__setattr__(self, "offset_hz", offset)

    @property
    def reference_hz(self):
        return float(species.RB85.line(self.line)[1])

    @property
    def absolute_hz(self):
        """Optical Hz for presentation/wavevector; use offsets for differences."""
        return self.reference_hz+self.offset_hz

    @property
    def wavelength_m(self):
        return constants.C_LIGHT/self.absolute_hz

    @classmethod
    def from_detuning(cls, isotope, line, detuning_hz, *, reference="fine_centroid",
                      ground_f=None, excited_f=None):
        detuning = float(detuning_hz)
        if not math.isfinite(detuning):
            raise ValueError("detuning_hz must be finite")
        origin = reference_offset_hz(isotope, line, reference=reference,
                                     ground_f=ground_f, excited_f=excited_f)
        return cls(line, origin+detuning)

    @classmethod
    def from_absolute_hz(cls, frequency_hz, line):
        """Import measured absolute Hz; cannot recover precision already lost."""
        _isotope_and_line("Rb85", line)
        value = float(frequency_hz)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("frequency_hz must be finite and positive")
        return cls(line, value-species.RB85.line(line)[1])

    def shifted_hz(self, shift_hz):
        """Move a carrier/sideband by ordinary Hz without optical subtraction."""
        shift = float(shift_hz)
        if not math.isfinite(shift):
            raise ValueError("shift_hz must be finite")
        return type(self)(self.line, self.offset_hz+shift)

    def detuning_hz(self, isotope, *, reference="fine_centroid", ground_f=None,
                    excited_f=None):
        origin = reference_offset_hz(isotope, self.line, reference=reference,
                                     ground_f=ground_f, excited_f=excited_f)
        return self.offset_hz-origin

    def detuning_mhz(self, isotope, **reference_options):
        return self.detuning_hz(isotope, **reference_options)/1e6

    def as_dict(self):
        return dict(line=self.line, reference_isotope="Rb85", reference_kind="fine_centroid",
                    reference_hz=self.reference_hz, offset_hz=self.offset_hz,
                    absolute_hz=self.absolute_hz, wavelength_m=self.wavelength_m,
                    detuning_sign="laser minus named atomic reference")


@dataclass(frozen=True)
class RbComposition:
    """Complementary isotope shares of ONE total elemental Rb number density.

    No abundance multiplies a pure-isotope response a second time. Zero-share
    isotopes are omitted, and isotope fraction does not select a frequency zero.
    The existing SAS parser remains unchanged; this contract follows its custom
    composition rule without changing the legacy natural/pure UI paths.
    """
    rb85_fraction: float

    def __post_init__(self):
        fraction = float(self.rb85_fraction)
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("rb85_fraction must be finite and between 0 and 1")
        object.__setattr__(self, "rb85_fraction", fraction)

    @classmethod
    def natural(cls):
        return cls(species.RB85.abundance)

    @property
    def components(self):
        return tuple((name, fraction) for name, fraction in (
            ("Rb85", self.rb85_fraction), ("Rb87", 1-self.rb85_fraction)) if fraction > 0)

    def as_dict(self):
        return dict(rb85_fraction=self.rb85_fraction, rb87_fraction=1-self.rb85_fraction,
                    density_basis="shares of total elemental Rb number density",
                    frequency_reference="fixed Rb85 fine centroid of selected D line")


# =====================================================================
# Shared seeded-FWM frequency and branch map (G3)
# =====================================================================
def _resolve_isotope(isotope):
    if isinstance(isotope, species.Isotope):
        return isotope
    if isotope not in species.ISOTOPES:
        raise ValueError(f"isotope must be one of {tuple(species.ISOTOPES)}, got {isotope!r}")
    return species.ISOTOPES[isotope]


def _validate_line(line):
    if line not in ("D1", "D2"):
        raise ValueError(f"line must be 'D1' or 'D2', got {line!r}")
    return line


def _validate_branch(branch):
    if isinstance(branch, bool) or branch not in SEEDED_BRANCHES:
        raise ValueError(f"branch must be one of {SEEDED_BRANCHES}, got {branch!r}")
    return int(branch)


def _validate_transition(iso, line, ground_f, excited_f):
    if isinstance(ground_f, bool) or isinstance(excited_f, bool):
        raise ValueError("ground_f and excited_f must be numeric hyperfine quantum numbers")
    je = iso.line(line)[0]
    ground_fs = species.f_values(iso.I, iso.Jg)
    excited_fs = species.f_values(iso.I, je)
    if ground_f not in ground_fs:
        raise ValueError(f"invalid ground_f={ground_f} for {iso.name} (allowed {ground_fs})")
    if excited_f not in excited_fs:
        raise ValueError(f"invalid excited_f={excited_f} for {iso.name} {line} (allowed {excited_fs})")
    if species.line_strength(ground_f, excited_f, iso.I, iso.Jg, je) <= 0:
        raise ValueError(
            f"transition {iso.name} {line} F={ground_f} -> F'={excited_f} is dipole-forbidden")
    return float(ground_f), float(excited_f)


def ground_hyperfine_splitting_mhz(isotope):
    """Ground-state hyperfine splitting Δν_HF = (I + 1/2) A_S [MHz, cycles]."""
    iso = _resolve_isotope(isotope)
    return float((iso.I + 0.5) * iso.A_S)


def ground_hyperfine_splitting_hz(isotope):
    """Ground-state hyperfine splitting Δν_HF = (I + 1/2) A_S * 1e6 [Hz, cycles]."""
    iso = _resolve_isotope(isotope)
    return float((iso.I + 0.5) * iso.A_S * 1e6)


def ground_hyperfine_splitting_ghz(isotope):
    """Ground-state hyperfine splitting Δν_HF [GHz, cycles]."""
    return float(ground_hyperfine_splitting_hz(isotope) / 1e9)


def ground_hyperfine_splitting_rad_s(isotope):
    """Ground-state hyperfine splitting ω_HF = 2π Δν_HF [rad/s, angular]."""
    return float(TWO_PI * ground_hyperfine_splitting_hz(isotope))


def transition_offset_from_centroid_hz(isotope, line, ground_f, excited_f):
    """Transition frequency minus the isotope/line fine centroid [Hz, cycles]."""
    iso = _resolve_isotope(isotope)
    line = _validate_line(line)
    ground_f, excited_f = _validate_transition(iso, line, ground_f, excited_f)
    je, _nu, _gamma, a_exc, b_exc = iso.line(line)
    e_ground = species.hf_energy_mhz(iso.A_S, 0.0, iso.I, iso.Jg, ground_f)
    e_excited = species.hf_energy_mhz(a_exc, b_exc, iso.I, je, excited_f)
    return float(1e6 * (e_excited - e_ground))


@dataclass(frozen=True)
class SeededCarrierOffsets:
    """Pump, seed and conjugate offsets for one seeded-FWM operating point."""
    unit: str
    branch: int
    pump_from_ref: float
    seed_from_ref: float
    conjugate_from_ref: float
    pump_from_centroid: float
    seed_from_centroid: float
    conjugate_from_centroid: float
    sideband_beat: float
    floquet_frequency: float
    lab_tpd: float | None


def _require_red_branch_lab(branch):
    branch = _validate_branch(branch)
    if branch != -1:
        raise ValueError(
            "lab TPD / EOM convention is defined for the red branch (branch=-1) only; "
            "use delta_* or sideband_beat_* on branch=+1")
    return branch


@dataclass(frozen=True)
class SeededFrequencyMap:
    """Shared seeded-FWM frequency and branch map for any isotope/line/reference.

    Sign conventions (defined once for all callers and both branches):
      * ``branch = -1``: red / Stokes seed below pump;
        ``branch = +1``: blue / anti-Stokes seed above pump.
      * One-photon detuning ``opd``: pump frequency minus reference transition
        (positive = blue-detuned).
      * Branch center: ``branch_center = opd + branch * nu_HF``.
      * Seed detuning from reference transition:
        ``seed = opd + branch * nu_HF + delta``.
      * Conjugate detuning (energy conservation ``seed + conjugate = 2 * pump``):
        ``conjugate = opd - branch * nu_HF - delta``.
      * Lab two-photon detuning sign: **``lab_tpd = -delta``** (``delta = -lab_tpd``)
        on the red branch (``branch = -1``) only; ``None`` / ``ValueError`` on
        the blue branch (``branch = +1``) where no lab convention is adopted.
      * Positive optical pump-seed beat magnitude:
        ``sideband_beat = nu_HF + branch * delta`` (cycles) or
        ``omega_HF + branch * delta_rad_s`` (angular).
      * Signed Floquet frequency (pump minus probe):
        ``floquet_frequency = -branch * sideband_beat``.

    Cycles (``_hz``, ``_mhz``, ``_ghz``) and angular (``_rad_s``) methods are
    named distinctly. All ground splittings come from ``species.Isotope``
    records (never ``constants.NU_HF`` or ``constants.OMEGA_HF``).
    """
    isotope: str
    line: str
    reference_ground_f: float
    reference_excited_f: float

    def __post_init__(self):
        iso = _resolve_isotope(self.isotope)
        line = _validate_line(self.line)
        gf, ef = _validate_transition(iso, line, self.reference_ground_f, self.reference_excited_f)
        object.__setattr__(self, "isotope", iso.name)
        object.__setattr__(self, "line", line)
        object.__setattr__(self, "reference_ground_f", gf)
        object.__setattr__(self, "reference_excited_f", ef)

    @classmethod
    def for_transition(cls, isotope, line, reference_ground_f, reference_excited_f):
        iso = _resolve_isotope(isotope)
        return cls(iso.name, line, reference_ground_f, reference_excited_f)

    @property
    def _isotope(self):
        return species.ISOTOPES[self.isotope]

    @property
    def ground_hf_hz(self):
        return ground_hyperfine_splitting_hz(self._isotope)

    @property
    def ground_hf_mhz(self):
        return ground_hyperfine_splitting_mhz(self._isotope)

    @property
    def ground_hf_ghz(self):
        return ground_hyperfine_splitting_ghz(self._isotope)

    @property
    def ground_hf_rad_s(self):
        return ground_hyperfine_splitting_rad_s(self._isotope)

    @property
    def reference_offset_from_centroid_hz(self):
        return transition_offset_from_centroid_hz(
            self._isotope, self.line, self.reference_ground_f, self.reference_excited_f)

    # --- Branch center & OPD inverses (cycles and angular) ---
    def branch_center_hz(self, opd_hz, branch):
        branch = _validate_branch(branch)
        return opd_hz + branch * self.ground_hf_hz

    def branch_center_mhz(self, opd_mhz, branch):
        branch = _validate_branch(branch)
        return opd_mhz + branch * self.ground_hf_mhz

    def branch_center_ghz(self, opd_ghz, branch):
        branch = _validate_branch(branch)
        return opd_ghz + branch * self.ground_hf_hz / 1e9

    def branch_center_rad_s(self, opd_rad_s, branch):
        branch = _validate_branch(branch)
        return opd_rad_s + branch * self.ground_hf_rad_s

    def opd_ghz_from_branch_center_ghz(self, center_ghz, branch):
        branch = _validate_branch(branch)
        return center_ghz - branch * self.ground_hf_hz / 1e9

    # --- Lab TPD <-> GABES delta (red branch only; blue branch has no lab convention) ---
    @staticmethod
    def lab_tpd_hz_from_delta_hz(delta_hz, branch=-1):
        _require_red_branch_lab(branch)
        return -delta_hz

    @staticmethod
    def delta_hz_from_lab_tpd_hz(lab_tpd_hz, branch=-1):
        _require_red_branch_lab(branch)
        return -lab_tpd_hz

    @staticmethod
    def lab_tpd_mhz_from_delta_mhz(delta_mhz, branch=-1):
        _require_red_branch_lab(branch)
        return -delta_mhz

    @staticmethod
    def delta_mhz_from_lab_tpd_mhz(lab_tpd_mhz, branch=-1):
        _require_red_branch_lab(branch)
        return -lab_tpd_mhz

    @staticmethod
    def lab_tpd_rad_s_from_delta_rad_s(delta_rad_s, branch=-1):
        _require_red_branch_lab(branch)
        return -delta_rad_s

    @staticmethod
    def delta_rad_s_from_lab_tpd_rad_s(lab_tpd_rad_s, branch=-1):
        _require_red_branch_lab(branch)
        return -lab_tpd_rad_s

    # --- Sideband beat & Floquet frequency (forward & inverse) ---
    def sideband_beat_hz(self, delta_hz, branch):
        branch = _validate_branch(branch)
        return self.ground_hf_hz + branch * delta_hz

    def delta_hz_from_sideband_beat_hz(self, beat_hz, branch):
        branch = _validate_branch(branch)
        return branch * (beat_hz - self.ground_hf_hz)

    def sideband_beat_mhz(self, delta_mhz, branch):
        branch = _validate_branch(branch)
        return self.ground_hf_mhz + branch * delta_mhz

    def delta_mhz_from_sideband_beat_mhz(self, beat_mhz, branch):
        branch = _validate_branch(branch)
        return branch * (beat_mhz - self.ground_hf_mhz)

    def sideband_beat_rad_s(self, delta_rad_s, branch):
        branch = _validate_branch(branch)
        return self.ground_hf_rad_s + branch * delta_rad_s

    def delta_rad_s_from_sideband_beat_rad_s(self, beat_rad_s, branch):
        branch = _validate_branch(branch)
        return branch * (beat_rad_s - self.ground_hf_rad_s)

    def floquet_frequency_hz(self, delta_hz, branch):
        branch = _validate_branch(branch)
        return -branch * self.sideband_beat_hz(delta_hz, branch)

    def delta_hz_from_floquet_frequency_hz(self, freq_hz, branch):
        branch = _validate_branch(branch)
        return self.delta_hz_from_sideband_beat_hz(-branch * freq_hz, branch)

    def floquet_frequency_rad_s(self, delta_rad_s, branch):
        branch = _validate_branch(branch)
        return -branch * self.sideband_beat_rad_s(delta_rad_s, branch)

    def delta_rad_s_from_floquet_frequency_rad_s(self, freq_rad_s, branch):
        branch = _validate_branch(branch)
        return self.delta_rad_s_from_sideband_beat_rad_s(-branch * freq_rad_s, branch)

    # --- Lab EOM beat maps (MHz; red branch only, preserves exact 85Rb D1 float bit-identity) ---
    def eom_mhz_from_delta_mhz(self, delta_mhz, branch=-1):
        _require_red_branch_lab(branch)
        origin = self.ground_hf_rad_s / (2 * np.pi * 1e6)
        delta_arr = np.asarray(delta_mhz, dtype=float)
        return origin - delta_arr

    def delta_mhz_from_eom_mhz(self, eom_mhz, branch=-1):
        _require_red_branch_lab(branch)
        origin = self.ground_hf_rad_s / (2 * np.pi * 1e6)
        eom_arr = np.asarray(eom_mhz, dtype=float)
        return origin - eom_arr

    def lab_tpd_mhz_from_eom_mhz(self, eom_mhz, branch=-1):
        """Red seed. f_EOM is the net optical spacing, including all passes."""
        delta = self.delta_mhz_from_eom_mhz(eom_mhz, branch)
        return self.lab_tpd_mhz_from_delta_mhz(delta, branch)

    def eom_mhz_from_lab_tpd_mhz(self, lab_tpd_mhz, branch=-1):
        delta = self.delta_mhz_from_lab_tpd_mhz(np.asarray(lab_tpd_mhz, dtype=float), branch)
        return self.eom_mhz_from_delta_mhz(delta, branch)

    # --- Carrier offsets: forward & inverse (cycles and angular) ---
    def _build_offsets(self, unit, opd, branch, delta, ground_hf, ref_from_centroid):
        branch = _validate_branch(branch)
        center = opd + branch * ground_hf
        seed = center + delta
        conj = opd - branch * ground_hf - delta
        beat = ground_hf + branch * delta
        floq = -branch * beat
        return SeededCarrierOffsets(
            unit=unit,
            branch=branch,
            pump_from_ref=opd,
            seed_from_ref=seed,
            conjugate_from_ref=conj,
            pump_from_centroid=opd + ref_from_centroid,
            seed_from_centroid=seed + ref_from_centroid,
            conjugate_from_centroid=conj + ref_from_centroid,
            sideband_beat=beat,
            floquet_frequency=floq,
            lab_tpd=(-delta if branch == -1 else None),
        )

    def frequencies_from_delta_hz(self, opd_hz, branch, delta_hz):
        return self._build_offsets(
            "Hz", opd_hz, branch, delta_hz,
            self.ground_hf_hz, self.reference_offset_from_centroid_hz,
        )

    def frequencies_from_delta_mhz(self, opd_mhz, branch, delta_mhz):
        return self._build_offsets(
            "MHz", opd_mhz, branch, delta_mhz,
            self.ground_hf_mhz, self.reference_offset_from_centroid_hz / 1e6,
        )

    def frequencies_from_delta_ghz(self, opd_ghz, branch, delta_ghz):
        return self._build_offsets(
            "GHz", opd_ghz, branch, delta_ghz,
            self.ground_hf_hz / 1e9, self.reference_offset_from_centroid_hz / 1e9,
        )

    def frequencies_from_delta_rad_s(self, opd_rad_s, branch, delta_rad_s):
        return self._build_offsets(
            "rad/s", opd_rad_s, branch, delta_rad_s,
            self.ground_hf_rad_s, TWO_PI * self.reference_offset_from_centroid_hz,
        )

    def delta_hz_from_seed_hz(self, seed_hz, opd_hz, branch):
        return seed_hz - self.branch_center_hz(opd_hz, branch)

    def delta_mhz_from_seed_mhz(self, seed_mhz, opd_mhz, branch):
        return seed_mhz - self.branch_center_mhz(opd_mhz, branch)

    def delta_ghz_from_seed_ghz(self, seed_ghz, opd_ghz, branch):
        return seed_ghz - self.branch_center_ghz(opd_ghz, branch)

    def delta_rad_s_from_seed_rad_s(self, seed_rad_s, opd_rad_s, branch):
        return seed_rad_s - self.branch_center_rad_s(opd_rad_s, branch)

    def delta_rad_s_from_probe_ghz(self, probe_ghz, opd_ghz, branch):
        """Legacy probe-axis [GHz] -> GABES two-photon detuning δ [rad/s]."""
        delta_hz = (probe_ghz - self.branch_center_ghz(opd_ghz, branch)) * 1e9
        return TWO_PI * delta_hz

    def delta_hz_from_conjugate_hz(self, conjugate_hz, opd_hz, branch):
        branch = _validate_branch(branch)
        return opd_hz - branch * self.ground_hf_hz - conjugate_hz

    def delta_mhz_from_conjugate_mhz(self, conjugate_mhz, opd_mhz, branch):
        branch = _validate_branch(branch)
        return opd_mhz - branch * self.ground_hf_mhz - conjugate_mhz

    def delta_rad_s_from_conjugate_rad_s(self, conjugate_rad_s, opd_rad_s, branch):
        branch = _validate_branch(branch)
        return opd_rad_s - branch * self.ground_hf_rad_s - conjugate_rad_s

    def opd_hz_from_seed_hz(self, seed_hz, branch, delta_hz):
        branch = _validate_branch(branch)
        return seed_hz - branch * self.ground_hf_hz - delta_hz

    def opd_mhz_from_seed_mhz(self, seed_mhz, branch, delta_mhz):
        branch = _validate_branch(branch)
        return seed_mhz - branch * self.ground_hf_mhz - delta_mhz

    def opd_rad_s_from_seed_rad_s(self, seed_rad_s, branch, delta_rad_s):
        branch = _validate_branch(branch)
        return seed_rad_s - branch * self.ground_hf_rad_s - delta_rad_s

    def rb_carriers_from_delta_hz(self, opd_hz, branch, delta_hz):
        """Return ``(pump, seed, conjugate)`` as :class:`RbOpticalFrequency` objects."""
        _isotope_and_line(self.isotope, self.line)
        offsets = self.frequencies_from_delta_hz(opd_hz, branch, delta_hz)
        ref = dict(reference="hyperfine_transition",
                   ground_f=self.reference_ground_f,
                   excited_f=self.reference_excited_f)
        return (
            RbOpticalFrequency.from_detuning(self.isotope, self.line, offsets.pump_from_ref, **ref),
            RbOpticalFrequency.from_detuning(self.isotope, self.line, offsets.seed_from_ref, **ref),
            RbOpticalFrequency.from_detuning(self.isotope, self.line, offsets.conjugate_from_ref, **ref),
        )

    def pump_opd_hz_for_target_seed(
        self, target_isotope, target_line, target_ground_f, target_excited_f,
        *, branch=-1, delta_hz=0.0,
    ):
        """Pump detuning [Hz] from this map's reference so the seed hits a target line.

        Avoids subtracting optical ~384 THz floats: uses isotope-shift offset
        arithmetic directly (for Rb on the same line, reuses ``reference_offset_hz``).
        """
        branch = _validate_branch(branch)
        target_iso = _resolve_isotope(target_isotope)
        target_line = _validate_line(target_line)
        tgf, tef = _validate_transition(target_iso, target_line, target_ground_f, target_excited_f)
        if (self.isotope in ("Rb85", "Rb87") and target_iso.name in ("Rb85", "Rb87")
                and self.line == target_line):
            target_off = reference_offset_hz(
                target_iso.name, target_line, reference="hyperfine_transition",
                ground_f=tgf, excited_f=tef)
            self_off = reference_offset_hz(
                self.isotope, self.line, reference="hyperfine_transition",
                ground_f=self.reference_ground_f, excited_f=self.reference_excited_f)
            seed_from_self_ref_hz = target_off - self_off
        else:
            self_iso = self._isotope
            seed_from_self_ref_hz = (
                (target_iso.line(target_line)[1] - self_iso.line(self.line)[1])
                + transition_offset_from_centroid_hz(target_iso, target_line, tgf, tef)
                - self.reference_offset_from_centroid_hz
            )
        return float(self.opd_hz_from_seed_hz(seed_from_self_ref_hz, branch, delta_hz))

    def pump_opd_mhz_for_target_seed(
        self, target_isotope, target_line, target_ground_f, target_excited_f,
        *, branch=-1, delta_mhz=0.0,
    ):
        return float(self.pump_opd_hz_for_target_seed(
            target_isotope, target_line, target_ground_f, target_excited_f,
            branch=branch, delta_hz=delta_mhz * 1e6) / 1e6)


RB85_D1_SEEDED_MAP = SeededFrequencyMap("Rb85", "D1", 2, 3)
