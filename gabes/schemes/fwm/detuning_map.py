"""On-demand Zeeman24 map in the laboratory TPD convention."""
import numpy as np

from ...model_comparison import SPECTRAL_SCHEMA, numeric_series_id, sample_values
from ..base import ExtraView
from .frequency import FREQUENCY, seeded_frequency

MAP_KEY = "TPD × OPD map"
_OPD_REFINED_GHZ = np.arange(200, 2001, 25, dtype=float) / 1000.0
# Both axes are scanned independently of the current operating point. The map
# always uses Zeeman24, even when the main trace shows the legacy gain model.
_MAP_INPUTS = (
    "temp_c", "cell_mm", "pump_mw", "probe_uw", "pump_waist_um", "probe_waist_um",
    "seeded_angle_deg", "transit_rate_khz", "line_strength", "mode_overlap_penalty",
    "polarization_penalty", "zeeman_participation_penalty", "seed_classical_rin_scaled",
    "after_cell_eff_pct", "qe_pct", "jasperse_loss_pct", "loss_pct", "detection_eff_pct",
)
_QUANTITIES = (
    ("NF_dB", "Intensity-difference noise", "dB"),
    ("G_s", "Seed gain", "1"),
    ("G_c", "Conjugate gain", "1"),
)


def unavailable_reason(params):
    from .common import supports_map

    if not supports_map(params):
        return ("Available for Squeezing · Intensity difference with uncalibrated gains. "
                "Empirical and measured-reference corrections are unsupported in this map.")
    return None


def _compute(params):
    from ...fwm_zeeman_scan import map_scan

    reason = unavailable_reason(params)
    if reason:
        raise ValueError(reason)
    try:
        return map_scan(params, opd_ghz=_OPD_REFINED_GHZ)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(status="unresolved", reason=str(error))


def _inspect_point(params, lab_tpd_mhz, opd_ghz):
    from ...fwm_zeeman_scan import map_scan

    point = map_scan(params, opd_ghz=[opd_ghz],
                     delta_mhz=[FREQUENCY.delta_mhz_from_lab_tpd_mhz(lab_tpd_mhz)], exact=True)
    return {key: float(point[key][0, 0]) for key, _, _ in _QUANTITIES}


def _dataset(data, params):
    # Lab TPD = f_EOM - nu_HF = -delta. Keep x and every row in ascending order.
    tpd = FREQUENCY.lab_tpd_mhz_from_delta_mhz(np.asarray(data["delta_mhz"]))
    order = np.argsort(tpd)
    x = tpd[order].tolist()
    varied = dict(key="opd", label="OPD", unit="GHz")
    rows = [
        dict(id=numeric_series_id("opd", opd), label=f"{opd:g} GHz", x=x,
             parameter=dict(varied, value=float(opd)),
             observables={key: sample_values(data[key][i, order]) for key, _, _ in _QUANTITIES})
        for i, opd in enumerate(data["opd_ghz"])
    ]
    panels = [
        dict(key=key, title=title, y_label=title, unit=unit,
             curves=[dict(series_id=row["id"], observable=key) for row in rows])
        for key, title, unit in _QUANTITIES
    ]
    panels[0]["reference"] = 0.
    return dict(
        schema=SPECTRAL_SCHEMA, scheme="fwm-zeeman24-map",
        axis=dict(label="Lab TPD", unit="MHz", reference="Lab TPD = −δ"),
        varied=varied, series=rows, panels=panels,
        display=dict(inspection_only=True, default_mode="map", all_map_panels=True,
                     x=seeded_frequency(params)["lab_tpd_mhz"], y=float(params["opd"])),
    )


def detuning_map_view():
    return ExtraView(
        key=MAP_KEY,
        description=("Zeeman24 · Lab TPD = −δ. Map colors estimate uncalibrated gains and "
                     "effective Jasperse noise on a shared grid. Select a point for a direct solve."),
        compute=_compute, compute_keys=_MAP_INPUTS,
        render=_dataset, render_with_params=True, inspect_point=_inspect_point,
        sampling_version="opd-25mhz-v1",
    )
