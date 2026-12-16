"""Lambda view declarations over existing native solves and readouts."""
import numpy as np

from .. import __version__, observables
from ..model_comparison import (SPECTRAL_SCHEMA, condition_views, map_axis, maps_refined, numeric_series_id,
                                sample_values, supplementary_values)
from ..lineshape import MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM, level_crossing

# Ground relaxation is derived from the coupling beam (2026-12-08), so it is no
# longer a comparison control.
_COMPARE_KEYS = {"Coupling power": "coupling_power_mw",
                 "Beam angle": "beam_angle_mrad", "Detuning map": "coupling_detuning_mhz"}

# Supplementary coupling-power rows for the EIT map only (9 -> 13 rows).
MAP_EXTRA_ROWS = 4


def comparison_key(params):
    return _COMPARE_KEYS.get(params.get("lambda_compare"), "coupling_power_mw")


def _powers(current, bounds):
    """Three in-domain powers including the exact current value."""
    if not np.isfinite(current) or current < 0:
        raise ValueError("Coupling power must be finite and non-negative.")
    low, high = bounds
    if current == 0:
        return [0., float(np.clip(.25, low, high)), float(np.clip(1., low, high))]
    values = {current}
    for value in (current / 4, current * 4, current / 16, current * 16, .25, 1.):
        values.add(float(np.clip(value, low, high)))
        if len(values) == 3:
            break
    return sorted(values)


def _conditions(scheme, params, key):
    spec = next(sp for sp in scheme.param_schema() if sp.name == key)
    current = float(params[key])
    if key == "coupling_power_mw":
        values = _powers(current, (spec.vmin, spec.vmax))
        if scheme._mode(params) != "cpt" and values[0] > 0:
            values = sorted(set(np.geomspace(values[0], values[-1], 9).tolist() + [current]))
    elif key == "coupling_detuning_mhz":
        half = max(2., min(20., float(params.get("coupling_rabi_mhz", 3.))))
        values = sorted(set(np.linspace(max(spec.vmin, current-half), min(spec.vmax, current+half), 9).tolist()+[current]))
    else:
        values = sorted({0., 1., 5., 10., current})
    # Uniform/log grids can round their central anchor by an ulp. Keep one
    # exact current condition instead of an almost-identical extra band.
    values = sorted({current if np.isclose(v, current, rtol=1e-13, atol=1e-14) else float(v) for v in values})
    return spec, values


def _readouts(view, readout, mode):
    metrics = {m["label"]: m for m in view["metrics"]}
    central = metrics["Transmission at center" if mode == "at" else "Transmission at resonance"]
    joint = readout.get("joint_doppler")
    velocity_unconverged = ((joint is not None and joint["status"] == "not_converged") or
                            any(r["status"] == "unresolved" for r in readout.get("doppler_fallback", [])))
    rows = [dict(key="coupling_rabi", label="Effective Ωc/2π", value=readout["coupling_rabi_mhz"], unit="MHz"),
            dict(key="central_transmission", label="Resonance transmission", value=central["numeric_value"], unit="1")]
    if mode == "at":
        metric = metrics["AT splitting"]
        status = ("velocity-not-converged" if velocity_unconverged else
                  "resolved" if metric["numeric_value"] is not None else "unresolved")
        rows.append(dict(key="doublet_spacing", label="Absorption-peak spacing", value=metric["numeric_value"],
                         unit="MHz", status=status,
                         reason="Two absorption maxima (transmission minima); central contrast must exceed 1%."))
        return rows
    width_metric = metrics["Window FWHM"]
    width = width_metric["numeric_value"]
    scale = 1000. if width_metric["unit"] == "kHz" else 1.
    x, transmission = np.asarray(readout["x_mhz"]), np.asarray(readout["transmission"])
    center = int(np.argmin(np.abs(x-readout["center_mhz"])))
    floor = float(np.nanmin(transmission)) if not velocity_unconverged else np.nan
    contrast = float(transmission[center]-floor)
    window = readout.get("window")
    if window is not None:
        status = "velocity_not_converged" if velocity_unconverged else window["status"]
        intervals = window.get("samples_per_fwhm")
        max_spacing_mhz = window.get("max_spacing_mhz")
        edge_clearance_fwhm = window.get("edge_clearance_fwhm")
        width_reason = (window.get("reason") or
                        "Linearly interpolated half-height width with >=8 grid spacings per FWHM "
                        "and >=1 FWHM clearance from both scan edges.")
        shown_width = width if status == "resolved" else None
    else:
        # Synthetic unit-test fallback without primary window dict: apply the same
        # primary resolution rule (>=8 max-spacing intervals/FWHM, >=1 FWHM edge clearance).
        half = (transmission[center]+floor)/2
        left = right = np.nan
        if np.isfinite(half) and contrast > 0:
            left, _ = level_crossing(x, transmission, center, -1, half)
            right, _ = level_crossing(x, transmission, center, 1, half)
        bracketed = np.isfinite([left, right]).all() and contrast > 0
        interp_width_mhz = float(right - left) if bracketed else None
        if bracketed and interp_width_mhz > 0:
            steps = np.diff(x)
            spans = (x[1:] > left) & (x[:-1] < right)
            max_spacing_mhz = float(np.max(steps[spans]))
            intervals = float(interp_width_mhz / max_spacing_mhz)
            edge_clearance_fwhm = float(min(left - x[0], x[-1] - right) / interp_width_mhz)
        else:
            max_spacing_mhz = intervals = edge_clearance_fwhm = None
        if velocity_unconverged:
            status = "velocity_not_converged"
            width_reason = "Withheld: velocity integration did not converge."
        elif not bracketed or interp_width_mhz is None or interp_width_mhz <= 0:
            status = "scan_edge_limited" if width is not None and not bracketed else "unresolved"
            width_reason = ("Withheld: half-height crossings do not both lie inside the scan."
                            if status == "scan_edge_limited" else
                            "Withheld: no resolved transparency-window half-height crossings in this scan.")
        elif edge_clearance_fwhm < MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM:
            status = "scan_edge_limited"
            width_reason = (f"Withheld: {edge_clearance_fwhm:.2f} FWHM clearance to nearest scan edge "
                            f"(<{MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM:g} FWHM required).")
        elif intervals < 8.0:
            status = "under_resolved"
            width_reason = (f"Withheld: {intervals:.2f} grid spacings per FWHM across half-height "
                            "crossings (<8 required).")
        else:
            status = "resolved"
            width_reason = ("Linearly interpolated half-height width with >=8 grid spacings per FWHM "
                            "and >=1 FWHM clearance from both scan edges.")
        shown_width = width if status == "resolved" else None
    rows += [dict(key="contrast", label="Transparency contrast ΔT",
                  value=contrast if np.isfinite(contrast) and not velocity_unconverged else None,
                  unit="1", reason="T(δ = 0) − min T of this complete native scan; absolute transmission difference.",
                  **({"status": status} if velocity_unconverged else {})),
             dict(key="window_width", label="Transparency-window FWHM", value=shown_width,
                  unit=width_metric["unit"], status=status,
                  reason=width_reason,
                  max_spacing_mhz=max_spacing_mhz,
                  edge_clearance_fwhm=edge_clearance_fwhm),
             dict(key="contrast_per_width", label="Contrast / FWHM",
                  value=contrast/shown_width if shown_width is not None and shown_width > 0 else None,
                  unit=width_metric["unit"]+"⁻¹", status=status,
                  reason=("Spectral quality indicator; not clock stability or Allan deviation."
                          if status == "resolved" else width_reason)),
             dict(key="samples_per_fwhm", label="Spacings per FWHM", value=intervals, unit="1",
                  status=status, max_spacing_mhz=max_spacing_mhz)]
    return rows


def _summary(curves, mode, key, spec):
    effective = [next(r["value"] for r in c["readouts"] if r["key"] == "coupling_rabi") for c in curves]
    rabi_axis = mode == "at" and key == "coupling_power_mw"
    axis = (dict(label="Effective Ωc/2π", unit="MHz", reference="Fixed beam diameter and Rabi anchor") if rabi_axis else
            dict(label=spec.label, unit=spec.unit, reference="Actual varied control; all other conditions fixed"))
    xs = effective if rabi_axis else [c["parameter"]["value"] for c in curves]
    keys = ["doublet_spacing"] if mode == "at" else ["contrast", "window_width"] + (["contrast_per_width"] if mode == "cpt" else [])
    series, panels = [], []
    for i, key_name in enumerate(keys):
        entries = [next(r for r in c["readouts"] if r["key"] == key_name) for c in curves]
        entry = entries[0]
        sid = "extracted" if i == 0 else key_name
        series.append(dict(id=sid, label=entry["label"], x=xs, observables=dict(value=[r["value"] for r in entries]),
                           sample_status=[r.get("status", "available") if r.get("status") != "resolved" else "available" for r in entries],
                           sample_reasons=[r.get("reason") for r in entries],
                           condition_ids=[c["id"] for c in curves]))
        panels.append(dict(key=key_name, title=entry["label"], y_label=entry["label"], unit=entry["unit"],
                           note=entry.get("reason"), curves=[dict(series_id=sid, observable="value")]))
    if mode == "at":
        series.append(dict(id="input", label="Input Ωc/2π reference", x=xs, observables=dict(value=effective),
                           condition_ids=[c["id"] for c in curves]))
        panels[0]["curves"].append(dict(series_id="input", observable="value"))
    return dict(axis=axis, series=series, panels=panels)


def coupling_comparison(scheme, params, *, resolve_raw, current_raw=None, current_view=None):
    key, mode = comparison_key(params), scheme._mode(params)
    detuning_map = key == "coupling_detuning_mhz"
    unit = "kHz" if mode == "cpt" and not detuning_map else "MHz"
    axis = dict(label="Two-photon detuning Δp − Δc" if unit == "kHz" else "Probe detuning Δp",
                unit=unit, reference="Two-photon resonance" if unit == "kHz" else "Bare probe transition")
    spec, values = _conditions(scheme, params, key)

    def build(condition, raw, view, series_id):
        if "lambda_readout" not in view:
            view = scheme.headless_observables(raw, condition)
        readout = view["lambda_readout"]
        x = np.asarray(readout["x_mhz"])
        shown_x = (x-readout["center_mhz"])*1000 if unit == "kHz" else x
        value = float(condition[key])
        rabi = float(readout["coupling_rabi_mhz"])
        label = f"{value:.6g} {spec.unit}" + (f" · Ωc/2π {rabi:.5g} MHz" if key == "coupling_power_mw" else "")
        metrics = {m["label"]: m for m in view["metrics"]}
        markers = [dict(x=0. if unit == "kHz" else readout["center_mhz"], label="δ = 0")]
        if mode == "at":
            markers += [dict(x=float(position), label=f"Absorption peak {j+1}")
                        for j, position in enumerate(metrics["AT splitting"].get("sample_positions", []))]
        markers.sort(key=lambda marker: marker["x"])
        curve = dict(id=series_id, label=label,
                           parameter=dict(key=key, label=spec.label, value=value, unit=spec.unit),
                           coordinates=dict(coupling_rabi=rabi), markers=markers,
                           x=sample_values(shown_x),
                           observables=dict(transmission=sample_values(readout["transmission"]),
                                            optical_depth=sample_values(np.asarray(readout["absorption_per_m"])*float(condition["cell_mm"])*1e-3),
                                            dispersion=sample_values(readout["dispersion"])),
                           readouts=_readouts(view, readout, mode))
        if "window" in readout and readout["window"] is not None:
            curve["window"] = dict(readout["window"])
        if "joint_doppler" in readout:
            curve["joint_doppler"] = readout["joint_doppler"]
        if "doppler_fallback" in readout:
            curve["doppler_fallback"] = readout["doppler_fallback"]
        return curve

    curves = [build(condition, raw, view, f"condition-{i}") for i, (condition, raw, view) in enumerate(condition_views(
        scheme, params, key, values, resolve_raw=resolve_raw,
        current_raw=current_raw, current_view=current_view))]
    panels = [dict(key="transmission", title="Transmission", y_label="Transmission T", unit="1", cut_group="intensity"),
              dict(key="optical_depth", title="Optical depth", y_label="Optical depth OD", unit="1", cut_group="intensity"),
              dict(key="dispersion", title="Dispersion from the same solve", y_label="Re χ", unit="1", reference=0)]
    for panel in panels:
        panel["curves"] = [dict(series_id=c["id"], observable=panel["key"]) for c in curves]
    summary = _summary(curves, mode, key, spec)
    display = dict(default_mode="curves" if mode == "cpt" and not detuning_map else "map")
    if mode in {"eit", "cpt"} and not detuning_map:
        selected = next(c for c in curves if c["parameter"]["value"] == params[key])
        width = next(r["value"] for r in selected["readouts"] if r["key"] == "window_width")
        half = max((width or 0)*2, 10*float(np.median(np.diff(selected["x"]))))
        center = 0. if unit == "kHz" else float(params["coupling_detuning_mhz"])
        display["window"] = [center-half, center+half]
    if detuning_map:
        detunings = [c["parameter"]["value"] for c in curves]
        margin = max(2., (max(detunings)-min(detunings))*.2)
        if mode == "at":
            margin = max(margin, max((abs(m["x"]-c["parameter"]["value"]) for c in curves
                                     for m in c["markers"]), default=0.))
        display["window"] = [min(detunings)-margin, max(detunings)+margin]
    joint_active = any(curve.get("joint_doppler", {}).get("status") in
                       ("converged", "not_converged") for curve in curves)
    model_note = (
        "Calculated three-level Λ response using joint Maxwell averaging for nonparallel beams. "
        "The selected regime identifies the preset."
        if joint_active else
        "Calculated scalar three-level Λ response; a selected regime is a preset, not an EIT/ATS classifier."
    )
    result = dict(schema=SPECTRAL_SCHEMA, scheme=scheme.name, mode=mode, axis=axis,
                  title=mode.upper()+" · "+("Detuning map" if detuning_map else spec.label+" comparison"),
                  series=curves, panels=panels, summary=summary, display=display,
                  fixed={k: v for k, v in params.items() if k != key},
                  varied=dict(key=key, label=spec.label, unit=spec.unit, values=[c["parameter"]["value"] for c in curves]),
                  source=dict(model=type(scheme).__name__, cache_version=scheme.cache_version,
                              package_version=__version__, method="compute + headless lambda_readout",
                              provenance="Numerical model", calibration="none", native_probe_unit="MHz",
                              interpolation="none", default_parameter=float(params[key]),
                              contrast_definition="T at two-photon resonance minus the minimum T of the complete native scan",
                              width_definition="Linearly interpolated half-height width from the primary Lambda readout; requires >=8 max-spacing intervals per FWHM and >=1 FWHM clearance from both scan edges, otherwise withheld"),
                  notes=[model_note,
                         "Each condition retains its own 601-point frequency grid. Zoom does not improve native resolution.",
                         "Contrast and FWHM use the minimum transmission of that condition's complete scan as background."])
    if joint_active:
        result["notes"].append("Joint Maxwell curves that reach the quadrature limit are provisional.")
    if key == "coupling_power_mw":
        # Supplied by the scheme's existing beam conversion, not a new UI physics model.
        medium_gamma = float(current_raw.get("gamma_mhz", 1.)) if current_raw is not None else 1.
        unit_rabi = scheme._coupling_rabi_from_params({**params, key: 1.}, medium_gamma, scheme._DEF[mode]["oc_mhz"])
        result["condition_axes"] = [dict(key="parameter", label="Coupling power", unit="mW"),
                                    dict(key="coupling_rabi", label="Effective Ωc/2π", unit="MHz",
                                         transform=dict(exponent=.5, factor=unit_rabi))]
        display["condition_axis"] = "coupling_rabi" if mode == "at" else "parameter"
    if maps_refined() and mode == "eit" and key == "coupling_power_mw":
        # Map-only native rows between existing conditions; curves, panels and
        # the summary keep the original conditions.
        extra = supplementary_values(curves, MAP_EXTRA_ROWS, window=display.get("window"))
    else:
        extra = []
    if extra:
        result["map_series"] = [build(condition, raw, view, numeric_series_id("map", condition[key]))
                                for condition, raw, view in condition_views(
                                    scheme, params, key, extra, resolve_raw=resolve_raw)]
    if detuning_map:
        result["map_guides"] = [dict(label="Two-photon resonance Δp = Δc", x_per_y=1., x_offset=0.)]
        result["notes"].append("Δp × Δc: diagonal δ = 0. Rows retain shifted native optical grids; uncovered regions stay blank.")
    return result


# ---------------------------------------------------------------------------
# Direct map planes (runs/ui_audit/direct_maps_20261216/GATE.md). Each pixel
# centre is a native solve of the same finite-probe model; nothing is
# interpolated. Points outside a row's own native scan stay NaN, as in the
# original map, and Joint Maxwell rows stay on the original path.
MAP_OBSERVABLES = ("transmission", "optical_depth", "dispersion")
_MAP_KEYS = ("coupling_power_mw", "coupling_detuning_mhz", "beam_angle_mrad")


def _joint_integrated(scheme, params, key):
    if params.get("doppler", "off") != "on":
        return False
    if key == "beam_angle_mrad":
        # Some angle on the axis would need the Joint Maxwell refinement.
        return params.get("angled_doppler_model", "Automatic") in ("Automatic", "Joint Maxwell (reference)")
    return scheme._joint_selected(params) and float(params.get("beam_angle_mrad", 0.0)) != 0.0


def map_quantities(scheme, params, varied_key):
    if varied_key not in _MAP_KEYS or _joint_integrated(scheme, params, varied_key):
        return ()
    return MAP_OBSERVABLES


def map_plane(scheme, params, *, varied_key, observable, x, y, current_raw=None):
    """Observable at display x (columns) for each varied value y (rows)."""
    if observable not in map_quantities(scheme, params, varied_key):
        raise ValueError(f"No direct map for {observable!r} along {varied_key!r} in this regime.")
    x, y = map_axis(x, "x"), map_axis(y, "y")
    spec = next(sp for sp in scheme.param_schema() if sp.name == varied_key)
    if y[0] < spec.vmin or y[-1] > spec.vmax:
        raise ValueError(f"Map y lies outside the {spec.label} control range.")
    mode = scheme._mode(params)
    kilohertz = mode == "cpt" and varied_key != "coupling_detuning_mhz"
    out = np.full((y.size, x.size), np.nan)
    for row, value in enumerate(y):
        condition = {**params, varied_key: float(value)}
        native_scan = scheme._scan(condition)
        native = native_scan / (2 * np.pi) / 1e6
        shown = native
        if kilohertz:
            from .absorption import MHZ, _medium_from_params, _mkey
            gamma_mhz = _medium_from_params(condition)["gamma_mhz"]
            # Same expressions as the readout's center_mhz and shown_x.
            center = _mkey(condition, "coupling_detuning_mhz", "coupling_detuning", gamma_mhz, 0.0) * MHZ / (2 * np.pi) / 1e6
            shown = (native - center) * 1000
        inside = (x >= shown[0]) & (x <= shown[-1])
        if not inside.any():
            continue
        scan = (x / 1000 + center if kilohertz else x) * 2 * np.pi * 1e6
        # A display coordinate equal to a native sample solves that sample's own
        # detuning, so original points reproduce bit for bit (no ulp round trip).
        index = np.clip(np.searchsorted(shown, x), 0, shown.size - 1)
        exact = shown[index] == x
        scan[exact] = native_scan[index[exact]]
        raw = scheme._solve(condition, scan=scan[inside])
        alpha, chi = observables.absorption_coefficient(
            raw["chi_bar"], raw["k_vec"], raw["N"], dipole=raw["dipole"],
            line_strength=float(condition.get("line_strength", 1.0)))
        if observable == "transmission":
            plane_row = observables.transmission(alpha, float(condition["cell_mm"]) * 1e-3)
        elif observable == "optical_depth":
            plane_row = np.asarray(alpha) * float(condition["cell_mm"]) * 1e-3
        else:
            plane_row = np.real(chi)
        out[row, inside] = plane_row
    return out
