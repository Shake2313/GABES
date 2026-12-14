"""Inspect model coverage and readout availability before retiring controls.

Run ``python -m gabes_lab.tools.condition_coverage`` from the repository root.
Uses shipped settings and the synthetic operating points below. Prints JSON
to stdout. No saved models, fitting, experimental data or external files.
The weak-probe matrix tests backend selection, not spectral accuracy.
"""

import argparse
from collections import Counter
from itertools import product

from gabes import buffer_relaxation, collisions, core, model_transition, od_models, schemes, species
from gabes.fwm_gain_calibration import MODEL_LAB_CURRENT
from gabes.schemes import sas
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
    return dict(cylinder=cylinder, rates=rates, optical_at_same_pressure_and_temperature=optical)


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


def _psr():
    scheme = schemes.get("psr")
    specs = {sp.name: sp for sp in scheme.param_schema()}
    rows = {}
    for model in specs["calculation"].choices:
        identity = scheme.atom_conditions(dict(scheme.defaults(), calculation=model))["fixed"]
        rows[model] = identity or dict(isotopes=specs["isotope"].choices, lines=specs["line"].choices)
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
