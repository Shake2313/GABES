"""Inspect model coverage and readout availability before retiring controls.

Run ``python -m gabes_lab.tools.condition_coverage`` from the repository root.
Uses shipped settings and the synthetic operating points below. Prints JSON
to stdout. No saved models, fitting, experimental data or external files.
The weak-probe matrix tests backend selection, not spectral accuracy.
"""

import argparse
from collections import Counter
from itertools import product

import numpy as np

from gabes import buffer_relaxation, collisions, core, model_transition, od_models, schemes, species
from gabes.fwm_gain_calibration import MODEL_LAB_CURRENT
from gabes.schemes import sas
from gabes.schemes.absorption import ODScheme
from gabes.schemes.fwm import common as fwm_common, readout as fwm_readout
from gabes_lab.blocks.io import dumps_json


def _absorption():
    scheme = schemes.get("sas")
    defaults = scheme.defaults()
    cells = {
        "uniform": {},
        "coated": dict(paraffin_coated=True),
        "buffer": dict(ne_pressure_torr=20.),
        "measured_ne_zero_pressure": dict(optical_collision_model=collisions.REFERENCE_COLLISIONS),
        "segmented": dict(cell_propagation=sas.sas_axial.SEGMENTED),
    }
    profiles = {}
    for name, cell in cells.items():
        counts = Counter()
        for medium, line, pump in product(species.SPECIES_ORDER, ("D1", "D2"), (0., .5)):
            p = dict(defaults, species=medium, line=line, pump_power_mw=pump, probe_power_uw=0., **cell)
            profile = sas._weak_probe_profile(p)
            counts[profile["applied"] if profile else "no Exact background"] += 1
        profiles[name] = counts
    solves = []
    for pump, probe in product((0., .5), (0., 10.)):
        p = dict(defaults, pump_power_mw=pump, probe_power_uw=probe, scan_points=401)
        raw = scheme.compute(p)
        solves.append(dict(pump_mw=pump, probe_uw=probe, model=raw["probe_model"]))
    return dict(beam_crossing_fidelities=od_models.BALLISTIC_FIDELITIES,
                weak_probe_species=species.SPECIES_ORDER, weak_probe_profile_counts=profiles,
                default_cell_401_points=solves)


def _neon_coverage_audit():
    """Temperature, segmented-cell and saved-settings audit for Ne coefficients."""
    temperatures_k = (297.15, 313.0, 337.0, 393.15)
    pressures_torr = (0.0, 20.0)
    matrix = []
    zero_pressure_identical = True
    for iso, line, temp_k, pressure in product(
            ("Rb85", "Rb87", "Cs133"), ("D1", "D2"), temperatures_k, pressures_torr):
        legacy = collisions.pressure_effects(
            iso, line, pressure, temp_k, mode=collisions.LEGACY_COLLISIONS).readout()
        ref = collisions.pressure_effects(
            iso, line, pressure, temp_k, mode=collisions.REFERENCE_COLLISIONS).readout()
        rec = collisions.coefficient_record(
            iso, line, pressure, temp_k, applied=collisions.REFERENCE_COLLISIONS)
        if pressure == 0.0:
            zero_pressure_identical = zero_pressure_identical and (
                legacy["fwhm_mhz"] == 0.0 and legacy["shift_mhz"] == 0.0
                and ref["fwhm_mhz"] == 0.0 and ref["shift_mhz"] == 0.0
            )
        matrix.append(dict(
            isotope=iso, line=line, temperature_k=temp_k, pressure_torr=pressure,
            legacy_fwhm_mhz=legacy["fwhm_mhz"], legacy_shift_mhz=legacy["shift_mhz"],
            reference_fwhm_mhz=ref["fwhm_mhz"], reference_shift_mhz=ref["shift_mhz"],
            temperature_matches_reference=rec["support"]["temperature_matches_reference"],
            pressure_in_reference_range=rec["support"]["pressure_in_reference_range"],
            warnings=ref["warnings"],
        ))

    sas_scheme = schemes.get("sas")
    sas_defaults = sas_scheme.defaults()
    segmented = {}
    seg_alphas = {}
    for pressure in (0.0, 20.0):
        by_mode = {}
        for mode in collisions.COLLISION_CHOICES:
            p = dict(sas_defaults, cell_propagation=sas.sas_axial.SEGMENTED,
                     ne_pressure_torr=pressure, optical_collision_model=mode, scan_points=51)
            try:
                raw = sas_scheme.compute(p)
            except sas.sas_axial.AxialInputError as exc:
                by_mode[mode] = dict(
                    status="rejected",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                continue
            alpha = np.asarray(raw["alpha_unit"], dtype=float)
            recs = list(raw["ne_coefficients"].values())
            applied_set = sorted({r["applied"] for r in recs})
            by_mode[mode] = dict(
                status="supported",
                applied=applied_set[0] if len(applied_set) == 1 else applied_set,
                isotopes=sorted(raw["ne_coefficients"]),
                segmented_flag=all(bool(r["support"]["segmented_cell"]) for r in recs),
                temperature_matches_reference=all(
                    bool(r["support"]["temperature_matches_reference"]) for r in recs),
                all_finite=bool(np.all(np.isfinite(alpha))),
                max_abs_alpha=float(np.max(np.abs(alpha))),
            )
            seg_alphas[(pressure, mode)] = alpha
        segmented[f"{pressure:g}_torr"] = by_mode
    seg_zero_both = (0.0, collisions.LEGACY_COLLISIONS) in seg_alphas and (0.0, collisions.REFERENCE_COLLISIONS) in seg_alphas
    seg_p20_both = (20.0, collisions.LEGACY_COLLISIONS) in seg_alphas and (20.0, collisions.REFERENCE_COLLISIONS) in seg_alphas
    segmented_zero_identical = (
        bool(np.array_equal(
            seg_alphas[(0.0, collisions.LEGACY_COLLISIONS)],
            seg_alphas[(0.0, collisions.REFERENCE_COLLISIONS)]))
        if seg_zero_both else None
    )
    seg_p20_diff = (
        float(np.max(np.abs(
            seg_alphas[(20.0, collisions.LEGACY_COLLISIONS)]
            - seg_alphas[(20.0, collisions.REFERENCE_COLLISIONS)])))
        if seg_p20_both else None
    )

    od_scheme = ODScheme()
    od_base = dict(od_scheme.defaults(), ne_pressure_torr=20.0, scan_points=51)
    od_leg = od_scheme.compute(dict(od_base, optical_collision_model=collisions.LEGACY_COLLISIONS))
    od_ref = od_scheme.compute(dict(od_base, optical_collision_model=collisions.REFERENCE_COLLISIONS))
    sas_base = dict(sas_defaults, ne_pressure_torr=20.0, scan_points=51)
    sas_leg = sas_scheme.compute(dict(sas_base, optical_collision_model=collisions.LEGACY_COLLISIONS))
    sas_ref = sas_scheme.compute(dict(sas_base, optical_collision_model=collisions.REFERENCE_COLLISIONS))
    saved_replay = dict(
        od=dict(
            legacy_preserved=od_leg["ne_coefficients"]["applied"] == collisions.LEGACY_COLLISIONS,
            reference_preserved=od_ref["ne_coefficients"]["applied"] == collisions.REFERENCE_COLLISIONS,
            legacy_peak_alpha=float(np.max(np.asarray(od_leg["alpha"], dtype=float))),
            reference_peak_alpha=float(np.max(np.asarray(od_ref["alpha"], dtype=float))),
            peak_alpha_diff=float(abs(
                np.max(np.asarray(od_leg["alpha"], dtype=float))
                - np.max(np.asarray(od_ref["alpha"], dtype=float)))),
            legacy_buffer_fwhm_mhz=float(od_leg["buffer_gamma"] / (2.0 * np.pi * 1e6)),
            reference_buffer_fwhm_mhz=float(od_ref["buffer_gamma"] / (2.0 * np.pi * 1e6)),
        ),
        sas=dict(
            legacy_preserved=all(
                r["applied"] == collisions.LEGACY_COLLISIONS
                for r in sas_leg["ne_coefficients"].values()),
            reference_preserved=all(
                r["applied"] == collisions.REFERENCE_COLLISIONS
                for r in sas_ref["ne_coefficients"].values()),
            max_abs_alpha_diff=float(np.max(np.abs(
                np.asarray(sas_leg["alpha_unit"], dtype=float)
                - np.asarray(sas_ref["alpha_unit"], dtype=float)))),
        ),
    )
    return dict(
        zero_pressure_identical=zero_pressure_identical,
        temperature_pressure_matrix=matrix,
        segmented_cell=dict(
            modes=segmented,
            zero_pressure_bit_identical=segmented_zero_identical,
            max_abs_alpha_diff_20_torr=seg_p20_diff,
        ),
        saved_settings_replay=saved_replay,
    )


def _neon():
    cylinder = dict(isotope="Rb87", gas="Ne", pressure_torr=20., temperature_k=297.15,
                    radius_m=.007, length_m=.02, wall="quenching")
    rates = []
    for radius in (.001, .002):
        budget = buffer_relaxation.cylinder_budget(**cylinder, beam_radius_m=radius)
        rates.append(dict(beam_radius_m=radius, status=budget["status"],
                          total_s_inverse=budget.get("total_s_inverse"),
                          relative_uncertainty=budget.get("relative_uncertainty"),
                          crossing_s=budget.get("diffusion", {}).get("beam_crossing_time_s")))
    optical = []
    for iso, line, mode in product(("Rb85", "Rb87", "Cs133"), ("D1", "D2"), collisions.COLLISION_CHOICES):
        response = collisions.pressure_effects(
            iso, line, cylinder["pressure_torr"], cylinder["temperature_k"], mode=mode).readout()
        optical.append(dict(isotope=iso, line=line, mode=mode, status=response["status"],
                            fwhm_mhz=response["fwhm_mhz"], shift_mhz=response["shift_mhz"],
                            warnings=response["warnings"]))
    return dict(cylinder=cylinder, rates=rates, optical_at_same_pressure_and_temperature=optical,
                coverage_audit=_neon_coverage_audit())


def _rydberg():
    scheme = schemes.get("rydberg_eit")
    rows = []
    for view, preset in scheme.recommended_defaults({}).items():
        for mode in ("off", "on"):
            p = dict(preset, doppler=mode)
            data = scheme.headless_observables(scheme.compute(p), p)["rydberg_readout"]
            rf = data["finite_if"]
            rows.append(dict(view=view, doppler=mode, calibration=data["calibration_status"],
                             eit_width_mhz=data["eit_width_mhz"], at_split_mhz=data["at_split_mhz"],
                             at_status=(data["at_validity"] or {}).get("status"),
                             finite_if_status=rf["status"],
                             total_field_asd_nv_cm_per_sqrt_hz=rf["total_field_asd_nv_cm_per_sqrt_hz"],
                             convergence=data["numerical_convergence"]))
    return rows


def _visible_for_calculation(spec, model):
    rule = spec.visible_if or {}
    allowed = rule.get("calculation")
    if allowed is None:
        return True
    if isinstance(allowed, str):
        return model == allowed
    return model in allowed


def _psr_coverage_audit(scheme, specs):
    """Per-mode transition, scan, excess-noise and propagation coverage for PSR."""
    modes = {}
    for model in specs["calculation"].choices:
        fixed = scheme.atom_conditions(dict(scheme.defaults(), calculation=model))["fixed"]
        if fixed:
            isotopes = (f"{fixed['Atom']}{fixed['Isotope']}",)
            lines = (fixed["Transition line"],)
        else:
            isotopes = tuple(specs["isotope"].choices)
            lines = tuple(specs["line"].choices)
        supports_detuning = (
            _visible_for_calculation(specs["view"], model)
            and "Optical detuning" in specs["view"].choices
        )
        uses_excess = _visible_for_calculation(specs["excess_noise_per_od"], model)
        if _visible_for_calculation(specs["prop_velocity_model"], model):
            velocity_modes = tuple(specs["prop_velocity_model"].choices)
            propagation_mode = "longitudinal_propagated"
        elif _visible_for_calculation(specs["doppler"], model):
            velocity_modes = ("off", "on")
            propagation_mode = "local_effective"
        elif _visible_for_calculation(specs["thermal_accuracy"], model):
            velocity_modes = ("thermal",)
            propagation_mode = "uniform_pump"
        elif _visible_for_calculation(specs["obe_velocity_m_s"], model):
            velocity_modes = ("single",)
            propagation_mode = ("single_point_obe" if model == "Rb87 D1 steady state"
                                else "uniform_pump")
        else:
            velocity_modes = ()
            propagation_mode = "unknown"
        modes[model] = dict(
            isotopes=list(isotopes),
            lines=list(lines),
            fixed_transition=bool(fixed),
            supports_optical_detuning_scan=bool(supports_detuning),
            uses_assumed_excess_noise=bool(uses_excess),
            velocity_modes=list(velocity_modes),
            propagation_mode=propagation_mode,
        )
    target = "Rb87 D1 propagated RF squeezing"
    target_info = modes.get(target, {})
    all_isotopes = set(specs["isotope"].choices)
    all_lines = set(specs["line"].choices)
    missing_isotopes = sorted(all_isotopes - set(target_info.get("isotopes", ())))
    missing_lines = sorted(all_lines - set(target_info.get("lines", ())))
    gaps = []
    if missing_isotopes:
        gaps.append(f"isotopes not covered by {target}: {', '.join(missing_isotopes)}")
    if missing_lines:
        gaps.append(f"lines not covered by {target}: {', '.join(missing_lines)}")
    if not target_info.get("supports_optical_detuning_scan"):
        gaps.append(f"optical detuning scan view not available in {target}")
    if not target_info.get("uses_assumed_excess_noise"):
        gaps.append(f"assumed excess_noise_per_od conditional comparison not available in {target}")
    return dict(
        target_replacement=target,
        modes=modes,
        replacement_gaps=gaps,
    )


def _psr():
    scheme = schemes.get("psr")
    specs = {sp.name: sp for sp in scheme.param_schema()}
    rows = {}
    for model in specs["calculation"].choices:
        identity = scheme.atom_conditions(dict(scheme.defaults(), calculation=model))["fixed"]
        rows[model] = identity or dict(isotopes=specs["isotope"].choices, lines=specs["line"].choices)
    rows["coverage_audit"] = _psr_coverage_audit(scheme, specs)
    return rows


def _transitions():
    """Registry of retirement candidates plus the FWM seeded-gain selection matrix.

    The matrix exercises model selection only (no solve): requested model,
    historical fixture flags and empirical calibration.
    """
    registry = {
        t.id: dict(scheme=t.scheme, legacy=list(t.legacy), candidate=t.candidate,
                   kind="distinct_diagnostic" if t.candidate is None else "retirement",
                   candidate_built=t.candidate_built,
                   gates={g.id: g.status for g in t.gates}, replay=t.replay, removal=t.removal)
        for t in model_transition.TRANSITIONS.values()}
    cases = []
    for requested, fixture, calibrated in product(
            fwm_common.SEEDED_GAIN_MODELS, (False, True), (False, True)):
        params = dict(seeded_gain_model=requested, legacy_coupling_fixture=fixture)
        zeeman_ran = (requested == fwm_common.SEEDED_GAIN_ZEEMAN24 and not fixture and not calibrated)
        record = fwm_readout._seeded_gain_transition(
            params, gain_active=calibrated, gain_model=MODEL_LAB_CURRENT, zeeman_ran=zeeman_ran)
        cases.append(dict(requested=requested, legacy_coupling_fixture=fixture,
                          calibration=calibrated, applied=record["applied"],
                          status=record["status"], reason=record["reason"]))
    return dict(registry=registry, fwm_seeded_gain_selection=cases)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with core.blas_single_thread():
        print(dumps_json(dict(absorption=_absorption(), neon=_neon(), rydberg=_rydberg(), psr=_psr(),
                                    transitions=_transitions())), end="")


if __name__ == "__main__":
    main()
