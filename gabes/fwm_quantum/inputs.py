"""Power-to-readout adapter and evidence bound to the actual consumed SI values."""

from dataclasses import dataclass, fields

import numpy as np

from .. import constants as c
from ..quantum.contracts import (
    AnalysisFrequencyAxis, InputAudit, OpticalDetunings, audit_independent_inputs,
)
from .model import reduced_pump_noise
from .normalization import optical_carriers, reduced_dipoles
from .readout import reduced_seeded_readout


INPUT_UNITS = {
    "pump_power_W": "W", "pump_waist_m": "m", "number_density_m3": "m^-3",
    "uniform_area_m2": "m^2", "length_m": "m", "seed_power_W": "W",
    "one_photon_rad_s": "rad/s", "two_photon_rad_s": "rad/s",
    "transit_rate_s_inverse": "s^-1", "phase_mismatch_rad_m": "rad/m",
    "seed_phase_rad": "rad",
}


@dataclass(frozen=True)
class ReducedPowerInputs:
    pump_power_W: float
    pump_waist_m: float
    number_density_m3: float
    uniform_area_m2: float
    length_m: float
    seed_power_W: float
    one_photon_rad_s: float
    two_photon_rad_s: float
    transit_rate_s_inverse: float
    phase_mismatch_rad_m: float = 0.
    seed_phase_rad: float = 0.

    def __post_init__(self):
        for item in fields(self):
            value = float(getattr(self, item.name))
            if not np.isfinite(value):
                raise ValueError("finite SI inputs required")
            object.__setattr__(self, item.name, value)
        for key in ("pump_waist_m", "uniform_area_m2", "seed_power_W"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("pump_power_W", "number_density_m3", "length_m", "transit_rate_s_inverse"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must be nonnegative")

    @property
    def detunings(self):
        return OpticalDetunings(self.one_photon_rad_s, self.two_photon_rad_s)

    def consumed_inputs(self, detector, *, convention):
        """Scalar ledger including detector samples; units are exact SI labels.

        Density is supplied directly, without an implicit T->density law. Reset
        is supplied directly, without inferring collisions or beam transit from w.
        Zero phase/flat response are model assumptions requiring evidence too.
        """
        coupling = reduced_dipoles(convention)
        entries = {k: (getattr(self, k), unit) for k, unit in INPUT_UNITS.items()}
        entries.update({"natural_decay": (c.GAMMA, "s^-1"),
            "D1_centroid": (c.NU_D1_85RB, "Hz"),
            "ground_hyperfine_splitting": (c.NU_GROUND_HF, "Hz"),
            "excited_hyperfine_splitting": (c.NU_EXCITED_HF_D1, "Hz"),
            "reset_F2_population": (5/12, "1"), "reset_F3_population": (7/12, "1"),
            "detector_balance": (detector.balance, "1")})
        if convention == "legacy-reciprocal":
            entries["stored_D1_dipole"] = (c.DIPOLE_D1, "C m")
        for j, beam in enumerate(("probe", "conjugate")):
            entries[f"{beam}_transmission"] = (float(detector.transmissions[j]), "1")
        for k, freq in enumerate(detector.analysis_axis.frequency_hz):
            entries[f"rf_{k}"] = (float(freq), "Hz")
            for j, beam in enumerate(("probe", "conjugate")):
                response = detector.current_response[k, j]
                entries[f"{beam}_response_real_{k}"] = (float(response.real), "A/A")
                entries[f"{beam}_response_imag_{k}"] = (float(response.imag), "A/A")
            entries[f"electronics_psd_{k}"] = (float(detector.electronics_difference_psd_A2_Hz[k]), "A^2/Hz")
        return {"scalars": entries, "convention": convention,
            "derived": {"base_dipole_C_m": coupling.base_dipole_C_m,
                "dipole_matrix_C_m": coupling.matrix_C_m.tolist(),
                "pump_rabi_rad_s": coupling.pump_rabi_rad_s(self.pump_power_W, self.pump_waist_m),
                "optical_carriers_rad_s": optical_carriers(self.detunings).tolist()},
            "assumptions": [coupling.scope, "single velocity and uniform weak-field area",
                "Gaussian pump peak sampled uniformly; no transverse average",
                "Markov replacement to declared thermal populations",
                "bright seed, prescribed undepleted pump; no target-fit parameters"],
            "experimental_validation": False}


def audit_consumed_inputs(ledger, evidence, *, target_dataset_ids=()):
    """An evidence record for a different value or unit cannot approve this run.

    Exact equality is intentional after conversion to the declared SI units;
    numpy's absolute tolerance would falsely equate distinct atomic dipoles.
    Even a pass is a metadata audit, not proof of measurements/model validity.
    """
    evidence = tuple(evidence)
    base = audit_independent_inputs(evidence, required_ids=ledger["scalars"],
                                    target_dataset_ids=target_dataset_ids)
    reasons = list(base.reasons)
    by_id = {p.parameter_id: p for p in evidence}
    for key, (value, unit) in ledger["scalars"].items():
        if key not in by_id:
            continue
        record = by_id[key]
        if record.value != value:
            reasons.append(f"{key}: evidence value differs from consumed value")
        if record.unit != unit:
            reasons.append(f"{key}: evidence unit differs from consumed unit")
    return InputAudit(not reasons, tuple(reasons), "consumed scalar values and declared evidence only")


def power_normalized_readout(inputs, analysis_axis, detector, *, convention="uniform-zeeman-rms"):
    """Recompute rho, M, both D orderings and readout from one fixed dipole map."""
    if not isinstance(inputs, ReducedPowerInputs):
        raise TypeError("ReducedPowerInputs required")
    coupling = reduced_dipoles(convention)
    atom = reduced_pump_noise(coupling.pump_rabi_rad_s(inputs.pump_power_W, inputs.pump_waist_m),
        inputs.one_photon_rad_s, transit_rate_s_inverse=inputs.transit_rate_s_inverse,
        transition_scales=coupling.transition_scales)
    return reduced_seeded_readout(atom, inputs.detunings, analysis_axis, detector,
        number_density_m3=inputs.number_density_m3, uniform_area_m2=inputs.uniform_area_m2,
        optical_omega_rad_s=optical_carriers(inputs.detunings)[1:],
        effective_dipole_C_m=coupling.base_dipole_C_m, transition_scales=coupling.transition_scales,
        length_m=inputs.length_m, seed_power_W=inputs.seed_power_W,
        seed_phase_rad=inputs.seed_phase_rad, phase_mismatch_rad_m=inputs.phase_mismatch_rad_m)


# A11: input, geometry and detection contract of the opt-in microscopic (beta)
# readout. Contract only: nothing here selects beta, solves it, or sets a default.

BETA_CONTRACT_VERSION = 1
BETA_CONTRACT_COMPLETE = "CONTRACT_COMPLETE"
BETA_CONTRACT_UNSUPPORTED = "UNSUPPORTED_INPUTS"
SUPPORTED_GEOMETRY = "collinear"

BETA_DATA_INPUTS = tuple(INPUT_UNITS)
BETA_ASSUMPTIONS = (
    "single velocity class; no Doppler or thermal average",
    "uniform weak-field area shared by probe and conjugate (no Gaussian overlap)",
    "Gaussian pump peak sampled uniformly; no transverse average",
    "prescribed undepleted pump; no depletion",
    "Markov reset to the declared thermal populations at the supplied rate",
    "bright coherent seed; conjugate input in vacuum",
    "collinear carriers; a scalar axial mismatch is the only geometry input",
    "detector: declared transmission x QE per arm, response and electronics",
)
# Product controls with no beta counterpart. Each is reported, never mapped.
BETA_UNSUPPORTED_CONTROLS = {
    "seed_classical_rin": "seed classical RIN has no beta input; beta assumes a shot-noise seed",
    "empirical_gain_calibration": "empirical gain calibrations act on gains, not on the beta model",
    "zeeman24_gains": "Zeeman24 gains are a separate model; beta uses its own reduced atom",
    "jasperse_common_loss": "the effective Jasperse closure does not apply to beta",
    "noncollinear_geometry": "beta solves collinear carriers; an angle is not projected to collinear",
    "product_line_strength_residual": "residual coupling scales of the product are not beta inputs",
}


def signed_rf_axis(detector_frequencies_hz):
    """Beta RF axis: zero and both signs of every positive detector frequency."""
    frequencies = np.asarray(detector_frequencies_hz, dtype=float)
    if (frequencies.ndim != 1 or not frequencies.size or not np.all(np.isfinite(frequencies))
            or np.any(frequencies <= 0) or np.unique(frequencies).size != frequencies.size):
        raise ValueError("distinct finite positive detector RF frequencies required")
    positive = np.sort(frequencies)
    return AnalysisFrequencyAxis.from_hz(np.concatenate((-positive[::-1], [0.0], positive)))


def rf_contract(analysis_axis, detector):
    """Check the signed beta axis against the positive detector axis exactly."""
    signed = np.asarray(analysis_axis.omega_rad_s)
    positive = np.asarray(detector.analysis_axis.omega_rad_s)
    if 0.0 not in signed:
        raise ValueError("the beta RF axis must contain zero")
    missing = [float(w) for w in positive
               if not (np.any(signed == w) and np.any(signed == -w))]
    if missing:
        raise ValueError("every detector RF frequency needs both signs on the beta axis")
    return {
        "beta_axis_rad_s": signed.tolist(),
        "detector_axis_hz": (positive / (2*np.pi)).tolist(),
        "sidebands": "upper and lower sidebands of both carriers at +/-Omega; "
                     "detector PSD is one-sided at positive Omega",
        "convention": "f(t) = integral f(Omega) exp(-i Omega t) dOmega/(2 pi)",
    }


def beta_contract(inputs, analysis_axis, detector, *, convention="uniform-zeeman-rms",
                  geometry_angle_deg=0.0, unsupported=()):
    """One record of what a beta readout would consume, assume and not support.

    ``data_inputs`` are the SI values the readout would use; ``assumptions``
    are model statements, kept separate. A nonzero ``geometry_angle_deg`` is
    unsupported (never silently made collinear). ``unsupported`` names product
    controls (keys of ``BETA_UNSUPPORTED_CONTROLS``) that are active.
    """
    if not isinstance(inputs, ReducedPowerInputs):
        raise TypeError("ReducedPowerInputs required")
    rf = rf_contract(analysis_axis, detector)
    angle = float(geometry_angle_deg)
    blocked = list(dict.fromkeys(unsupported))
    unknown = [key for key in blocked if key not in BETA_UNSUPPORTED_CONTROLS]
    if unknown:
        raise ValueError(f"unknown unsupported control: {unknown}")
    if angle != 0.0 and "noncollinear_geometry" not in blocked:
        blocked.append("noncollinear_geometry")
    coupling = reduced_dipoles(convention)
    data = {key: {"value": getattr(inputs, key), "unit": unit} for key, unit in INPUT_UNITS.items()}
    carriers = optical_carriers(inputs.detunings)
    return {
        "version": BETA_CONTRACT_VERSION,
        "status": BETA_CONTRACT_UNSUPPORTED if blocked else BETA_CONTRACT_COMPLETE,
        "convention": convention,
        "data_inputs": data,
        "derived": {
            "one_photon_hz": inputs.one_photon_rad_s/(2*np.pi),
            "two_photon_hz": inputs.two_photon_rad_s/(2*np.pi),
            "two_photon_convention": ("GABES internal delta: probe = pump - omega_HF + 2 pi delta; "
                                     "lab TPD = f_EOM - nu_HF = -delta"),
            "pump_rabi_rad_s": float(coupling.pump_rabi_rad_s(inputs.pump_power_W, inputs.pump_waist_m)),
            "optical_carriers_rad_s": [float(value) for value in carriers],
            "seed_carrier_phase_rad": inputs.seed_phase_rad,
        },
        "assumptions": list(BETA_ASSUMPTIONS) + [coupling.scope],
        "geometry": {"required": SUPPORTED_GEOMETRY, "angle_deg": angle,
                     "status": "supported" if angle == 0.0 else "unsupported"},
        "rf": rf,
        "detection": {
            "plane": "detector, after one transmission x QE per arm",
            "transmissions": [float(value) for value in detector.transmissions],
            "balance": float(detector.balance),
            "electronics_psd_A2_Hz": [float(value) for value in detector.electronics_difference_psd_A2_Hz],
            "source": detector.source,
        },
        "unsupported_controls": {key: BETA_UNSUPPORTED_CONTROLS[key] for key in blocked},
        "experimental_validation": False,
    }
