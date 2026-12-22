"""Native Rydberg maps, conditional finite-IF readouts and control analyses."""
import numpy as np

from .. import __version__, rydberg_opacity as opacity
from ..model_comparison import (SPECTRAL_SCHEMA as SCHEMA, condition_views, map_axis, maps_refined, numeric_series_id,
                                sample_values, supplementary_values)
_KEYS = {"Probe power":"probe_power_uw", "Coupling power":"coupling_power_mw",
         "RF Rabi":"lo_rabi_mhz", "RF detuning":"mw_detuning_mhz",
         "IF frequency":"if_khz", "Residual width":"residual_zeeman_mhz"}
# Supplementary native rows for each EIT map only (no cross product):
# coupling 5 -> 9, probe 7 -> 13, linked temperature 10 -> 15. Doppler-off only;
# Doppler-on keeps three costly conditions and is not refined.
MAP_EXTRA_ROWS = {"coupling_power_mw":4, "probe_power_uw":6, "temp_c":5}


def comparison_key(params):
    choice=params.get("eit_compare","Probe power") if params.get("view","EIT")=="EIT" else params.get("at_compare","RF Rabi")
    if choice=="Optical detuning":
        return _fixed_detuning_key(params)
    if choice=="Temperature":
        if params.get("temperature_model","Linked")=="Linked":
            return "temp_c"
        return "cold_spot_temp_c" if params.get("temperature_compare")=="Cold-spot temperature" else "effective_temp_c"
    return _KEYS.get(choice,"probe_power_uw")


def _number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _reading(key,label,value,unit="",*,status=None,reason=None,group=None):
    result=dict(key=key,label=label,value=_number(value),unit=unit)
    if status is not None: result["status"]=status
    if reason: result["reason"]=reason
    if group: result["group"]=group
    return result


def _if_status(status, validity=None):
    validity_status = (validity or {}).get("status")
    if status == "PREDICTED" and validity_status and validity_status != "resolved":
        return f"provisional · {validity_status}"
    return {"PREDICTED":"predicted · uncalibrated", "NOT_APPLICABLE_NO_LO":"RF off",
            "PROVISIONAL_SCAN_EDGE_LIMITED":"provisional · scan edge",
            "UNAVAILABLE_DOPPLER_UNCONVERGED":"Doppler integral unconverged",
            "UNAVAILABLE_ZERO_OPACITY":"zero effective opacity"}.get(status,"no finite optical response")


def _validity_detail(detail):
    if not detail:
        return None
    keys = ("status", "samples_per_fwhm", "scan_edge_distance_mhz",
            "numerical_convergence", "refinement_max_relative_change",
            "refinement_sample_counts", "peak_mhz", "peak_transmission", "peaks")
    out = {k: detail[k] for k in keys if k in detail}
    if "peaks" in out and isinstance(out["peaks"], list):
        out["peaks"] = [
            {pk: _number(pv) if isinstance(pv, (int, float, np.floating, np.integer)) else pv
             for pk, pv in peak.items()}
            for peak in out["peaks"]
        ]
    for k in ("samples_per_fwhm", "scan_edge_distance_mhz", "refinement_max_relative_change",
              "peak_mhz", "peak_transmission"):
        if k in out:
            out[k] = _number(out[k])
    if "refinement_sample_counts" in out and out["refinement_sample_counts"] is not None:
        out["refinement_sample_counts"] = [int(v) for v in out["refinement_sample_counts"]]
    return out


def _fallback_rows(rows):
    if not rows:
        return []
    out = []
    for item in rows:
        entry = {}
        for k, v in item.items():
            if isinstance(v, (np.floating, float)):
                entry[k] = _number(v)
            elif isinstance(v, (np.integer, int)):
                entry[k] = int(v)
            else:
                entry[k] = v
        out.append(entry)
    return out


def _summary_status(status):
    if status in (None, "resolved", "available", "predicted · uncalibrated"):
        return "available"
    return str(status)


def _values(params,key,spec):
    current=float(params[key])
    if key=="probe_power_uw": values=[.5,1.,2.,4.,6.,8.,10.]
    elif key=="coupling_power_mw": values=[current/4,current/2,current,current*2,current*4]
    elif key=="lo_rabi_mhz": values=[0.,1.,3.7,7.4]
    elif key=="mw_detuning_mhz": values=np.linspace(current-5.,current+5.,7).tolist()
    elif key==_fixed_detuning_key(params):
        # Add offsets to keep the exact selected value in the middle, including
        # for controls not exactly representable as a decimal step.
        values = current + np.linspace(-5., 5., 7)
    elif key=="if_khz": values=[1.,10.,40.,100.,200.,500.]
    elif key=="residual_zeeman_mhz": values=[0.,current]
    else: values=[20.,30.,35.,40.,42.,45.,47.,50.,53.,55.]
    values=sorted({float(np.clip(v,spec.vmin,spec.vmax)) for v in values}|{current})
    # The beam path may not be colder than the cold spot (vapor_cell); sample only
    # separated temperatures the solve accepts.
    if key=="effective_temp_c":
        values=[v for v in values if v>=float(params.get("cold_spot_temp_c",-np.inf)) or v==current]
    elif key=="cold_spot_temp_c":
        values=[v for v in values if v<=float(params.get("effective_temp_c",np.inf)) or v==current]
    if str(params.get("doppler","off"))=="on" and len(values)>3:
        values=sorted({values[0],current,values[-1]})
    return values


def _rf_readouts(scheme,raw,params,readout):
    rf=float(raw["lo_rabi_mhz"])
    split=readout["at_split_mhz"]
    coupling=scheme._rf_coupling(params)
    input_field=coupling.field_from_cyclic_rabi_hz(rf*1e6)
    # One inference record: the readout's own (scan axis, Doppler regime, peaks).
    inference=readout.get("at_field_inference") or {}
    inferred=inference.get("field_v_m") if rf>0 else None
    at_validity = readout.get("at_validity") or {}
    if rf == 0:
        status = "not applicable"
    elif split is None:
        status = "unresolved"
    else:
        status = at_validity.get("status") or "resolved"
    split_reason = (
        "RF is off." if rf == 0
        else "The native peak detector did not resolve two transmission maxima." if split is None
        else (f"AT doublet validity: {status}." if status != "resolved" else None)
    )
    unit="mV/m "+str(params["rf_field_convention"])
    return [
        _reading("split","Optical transmission-peak separation",split,"MHz",status=status,
                 reason=split_reason),
        _reading("input_field","Field from input ΩRF",input_field*1e3,unit,status="off" if rf==0 else None),
        _reading("inferred_field","Field estimated from optical peak separation",inferred*1e3 if inferred is not None else None,unit,
                 status=status if inferred is not None or split is None or rf==0 else "unavailable",
                 reason=("Ideal two-level conversion; optical line pulling is not corrected."
                         if inferred is not None or split is None or rf==0
                         else inference.get("reason"))),
        _reading("center_transmission","Bare-resonance transmission",readout["resonance_transmission"])]


def _features(scheme,raw,params,chi):
    x,t,_=scheme._transmission(chi,raw,params)
    reference = scheme._feature_scan_reference_mhz(params)
    width,contrast=scheme._eit_features(x,t,center_mhz=reference)
    return dict(width=_number(width) if np.isfinite(width) and width>0 else None,
                contrast=_number(contrast),amplitude=_number(raw["probe_power_uw"]*contrast))


def _analysis(scheme,raw,params,superhet):
    comp=_features(scheme,raw,params,raw["chi_bar"])
    residual=_features(scheme,raw,params,raw["chi_bar_uncomp"])
    if superhet is not None and superhet["validity"]["status"] == "scan-edge-limited":
        superhet = None
    return dict(comp=comp,residual=residual,
                total=(_number(superhet["sensitivity"].total_field_asd_nv_cm_per_sqrt_hz) if superhet else None),
                psn=(_number(superhet["sensitivity"].psn_field_asd_nv_cm_per_sqrt_hz) if superhet else None),
                response=(_number(superhet["current_responsivity_a_per_v_m"]) if superhet else None))


def _native_row(scheme,condition,raw,view,key,index,series_id=None):
    native=view["rydberg_spectrum"]
    x=np.asarray(native["x"]); t=np.asarray(native["transmission"]); sh=native["finite_if"]
    value=float(condition[key]); spec=next(sp for sp in scheme.param_schema() if sp.name==key)
    at=condition["view"]!="EIT"
    label=("RF off" if key=="lo_rabi_mhz" and value==0 else
           f"ΩRF/2π = {value:g} MHz" if key=="lo_rabi_mhz" else f"{value:g} {spec.unit}")
    observations=dict(transmission=sample_values(t))
    grids={}
    if sh is not None:
        response_x=sample_values(sh["response_detuning_mhz"])
        current=np.asarray(sh["current_phasors_a_per_v_m"])
        phase=np.where(np.abs(current)>0,np.angle(current,deg=True),np.nan)
        observations.update(
            if_response=sample_values(np.abs(sh["transmission_phasor_per_angular_rabi"])*2*np.pi*1e3),
            if_phase=sample_values(phase),
            total_sensitivity=sample_values(sh["total_field_asd_v_m_per_sqrt_hz"]*1e7),
            psn_sensitivity=sample_values(sh["psn_field_asd_v_m_per_sqrt_hz"]*1e7))
        grids={name:response_x for name in ("if_response","if_phase","total_sensitivity","psn_sensitivity")}
    elif at:
        for name in ("if_response","if_phase","total_sensitivity","psn_sensitivity"):
            observations[name]=[]; grids[name]=[]
    readout = view["rydberg_readout"]
    rows=_rf_readouts(scheme,raw,condition,readout) if at else []
    analysis=_analysis(scheme,raw,condition,sh)
    eit = readout.get("eit_validity") or {}
    at_validity = readout.get("at_validity")
    finite = readout.get("finite_if") or {}
    finite_validity = finite.get("validity") or {}
    if not at:
        width = readout["eit_width_mhz"]
        analysis["comp"]["width"] = width
        eit_status = eit.get("status", "unresolved")
        eit_reason = "Half-height crossings around the EIT peak on the native optical grid."
        if eit_status != "resolved":
            eit_reason += f" Status: {eit_status}."
        rows=[_reading("fwhm","EIT FWHM",width,"MHz",status=eit_status,
                       reason=eit_reason),
              _reading("contrast","Peak-to-local-floor contrast",analysis["comp"]["contrast"]),
              _reading("amplitude","Transmitted feature amplitude",analysis["comp"]["amplitude"],"µW",
                       reason="Incident probe power × transmission contrast; excludes path/detector efficiency."),
              _reading("center_transmission","Bare-resonance transmission",readout["resonance_transmission"])]
    rows += [_reading("density","Vapor density",raw["N"],"m⁻³",group="reference"),
             _reading("atoms","Effective atom number",scheme._effective_atom_number(raw,condition).atoms,group="reference"),
             _reading("effective_temperature","Effective vapor temperature",raw["effective_temp_c"],"°C",group="reference"),
             _reading("cold_spot","Cold-spot temperature",raw["cold_spot_temp_c"],"°C",group="reference"),
             _reading("heater","Heater setpoint",raw["heater_setpoint_c"],"°C",group="reference")]
    optimum=None
    if_status_label = _if_status(finite.get("status"), finite_validity) if at else None
    if at:
        if_reason = finite.get("optimization_scope") or if_status_label
        if finite_validity.get("status") and finite_validity["status"] != "resolved":
            if_reason = f"{if_reason}; validity: {finite_validity['status']}"
        rows += [_reading("if_frequency","IF frequency",condition["if_khz"],"kHz"),
                 _reading("best_total","Best sampled total sensitivity",analysis["total"],"nV/cm/√Hz",status=if_status_label,
                          reason=(if_reason if if_status_label != "predicted · uncalibrated" else None)),
                 _reading("best_psn","PSN sensitivity at that point",analysis["psn"],"nV/cm/√Hz",
                          status=if_status_label,
                          reason=(if_reason if if_status_label != "predicted · uncalibrated" else None)),
                 _reading("best_response","Current responsivity at that point",analysis["response"],"A/(V/m)",
                          status=if_status_label,
                          reason=(if_reason if if_status_label != "predicted · uncalibrated" else None)),
                 _reading("best_x","Best sampled optical coordinate",finite.get("optimum_detuning_mhz"),"MHz",
                          reason=if_reason)]
        if sh is not None and finite.get("status") != "PROVISIONAL_SCAN_EDGE_LIMITED":
            optimum=dict(x=float(sh["optimum_detuning_mhz"]),label="Inspect sampled optimum",
                         scope=sh["optimization_scope"])
    reference_plane = dict(
        balance_detuning_mhz=_number(sh["reference_balance_detuning_mhz"] if sh is not None else finite.get("reference_balance_detuning_mhz")),
        balance_weight=_number(sh["reference_balance_weight"] if sh is not None else None),
        signal_detector_power_w=_number(sh["signal_detector_power_w"] if sh is not None else None),
        reference_detector_power_w=_number(sh["reference_detector_power_w"] if sh is not None else finite.get("reference_detector_power_w")),
        transmitted_probe_power_w=_number(readout.get("transmitted_probe_power_w")),
    )
    finite_detail = _validity_detail(finite_validity) or {}
    if finite_detail or at:
        finite_detail.update(
            status_code=finite.get("status"),
            optimization_scope=finite.get("optimization_scope"),
            evaluated_samples=(int(finite["evaluated_samples"]) if finite.get("evaluated_samples") is not None else None),
            static_grid_samples=(int(finite["static_grid_samples"]) if finite.get("static_grid_samples") is not None else int(x.size)),
            optimum_interpolated=finite.get("optimum_interpolated"),
        )
    observable_validity = dict(
        eit=_validity_detail(eit),
        at=_validity_detail(at_validity),
        finite_if=finite_detail if at else None,
    )
    fallback_reasons = dict(
        prediction_status=readout.get("prediction_status", "PREDICTED"),
        experimental_visibility=readout.get("experimental_visibility", "NOT_ASSESSED"),
        static_doppler_fallback_rows=_fallback_rows(readout.get("doppler_fallback_rows")),
        finite_if_doppler_fallback_rows=_fallback_rows(finite.get("doppler_fallback_rows")),
    )
    bare = scheme._resonance_scan_mhz(condition)
    markers=[dict(x=bare,label="Bare resonance")]
    peak = eit.get("peak_mhz")
    if peak is not None and abs(peak - bare) > 0.5 * (x[1] - x[0]):
        markers.append(dict(x=peak, label="EIT peak"))
    markers += [dict(x=p,label=f"Transmission peak {i+1}") for i,p in enumerate(native["at_peak_positions_mhz"])]
    if optimum: markers.append(dict(x=optimum["x"],label="Best sampled sensitivity",profiles=["sensitivity"]))
    _,uncomp,_=scheme._transmission(raw["chi_bar_uncomp"],raw,condition)
    row=dict(id=series_id or f"condition-{index}",label=label,parameter=dict(key=key,label=spec.label,value=value,unit=spec.unit),
             x=sample_values(x),observables=observations,observable_x=grids,readouts=rows,
             unavailable_observables=({name:if_status_label
                                       for name in grids} if at and sh is None else {}),
             markers=sorted(markers,key=lambda m:m["x"]),analysis=analysis,optimum=optimum,
             finite_if_scope=(sh["optimization_scope"] if sh else finite.get("status")),
             reference_plane=reference_plane,
             observable_validity=observable_validity,
             fallback_reasons=fallback_reasons,
             temperature=dict(model=condition["temperature_model"],heater_setpoint_c=raw["heater_setpoint_c"],
                              effective_temp_c=raw["effective_temp_c"],cold_spot_temp_c=raw["cold_spot_temp_c"]),
             overlays=({"residual":dict(panel="transmission",label=f"Residual width {raw['residual_zeeman_mhz']:g} MHz",
                                        x=sample_values(x),y=sample_values(uncomp))} if raw["residual_zeeman_mhz"]>0 else {}))
    row["opacity_scenarios"]=[dict(label="nominal",value=opacity.opacity_spec(condition)["value"],analysis=analysis)]
    atomic=sh["atomic_response"] if sh is not None else None
    for scenario in opacity.opacity_samples(condition):
        if scenario["label"]=="nominal": continue
        scenario_params={**condition,"effective_opacity_participation":scenario["value"]}
        scenario_ro=scheme._readout(raw,scenario_params,atomic_response=atomic)
        row["opacity_scenarios"].append(dict(**scenario,analysis=_analysis(scheme,raw,scenario_params,scenario_ro["superhet"])))
    return row


def _summary(rows,spec,at):
    xs=[r["parameter"]["value"] for r in rows]
    ids=[r["id"] for r in rows]
    series=[];panels=[]
    def add(sid,label,values,panel,unit,*,optional=None,goal=None,scale=None,note=None,sample_status=None,sample_reasons=None):
        entry = dict(id=sid,label=label,x=xs,condition_ids=ids,observables=dict(value=values))
        if sample_status is not None:
            entry["sample_status"] = sample_status
        if sample_reasons is not None:
            entry["sample_reasons"] = sample_reasons
        series.append(entry)
        target=next((p for p in panels if p["key"]==panel),None)
        if target is None:
            target=dict(key=panel,title=label,y_label=label,unit=unit,curves=[],note=note)
            if scale: target["scale"]=scale
            panels.append(target)
        definition=dict(series_id=sid,observable="value")
        if optional: definition["optional_overlays"]=optional
        target["curves"].append(definition)
        if goal: target.update(goal=goal,optimum_series_id=sid)
    if at:
        field_unit=next(r["unit"] for r in rows[0]["readouts"] if r["key"]=="input_field")
        for reading,sid,label in [("input_field","input-field","From input ΩRF"),("inferred_field","split-field","Estimated from optical peak separation")]:
            add(sid,label,[next(r["value"] for r in row["readouts"] if r["key"]==reading) for row in rows],"field",field_unit)
        panels[-1].update(title="Input field and peak-based estimate",y_label="Electric field")
        split_entries = [next(r for r in row["readouts"] if r["key"]=="split") for row in rows]
        add("split","Optical transmission-peak separation",[r["value"] for r in split_entries],"split","MHz",
            sample_status=[_summary_status(r.get("status")) for r in split_entries],
            sample_reasons=[r.get("reason") for r in split_entries])
        add("rf-reference","Input ΩRF/2π reference",[row["rf_rabi_mhz"] for row in rows],"split","MHz")
    for scenario_name in ("nominal","lower","upper"):
        scenarios=[next((s for s in row["opacity_scenarios"] if s["label"]==scenario_name),None) for row in rows]
        opacity_option=[] if scenario_name=="nominal" else ["opacity"]
        suffix="" if scenario_name=="nominal" else " · assumed opacity "+scenario_name
        if at:
            if_entries = [next(r for r in row["readouts"] if r["key"]=="best_total") for row in rows]
            if_statuses = [_summary_status(r.get("status")) for r in if_entries]
            if_reasons = [r.get("reason") for r in if_entries]
            for metric,label,unit,goal in [("response","Current responsivity at sampled optimum","A/(V/m)",None),
                                          ("total","Best sampled total sensitivity","nV/cm/√Hz","min"),
                                          ("psn","PSN at the total-sensitivity optimum","nV/cm/√Hz",None)]:
                add(metric+"-"+scenario_name,label+suffix,[s["analysis"][metric] if s else None for s in scenarios],
                    "response" if metric=="response" else "sensitivity",unit,optional=opacity_option,
                    goal=goal if scenario_name=="nominal" else None,scale="log",
                    sample_status=if_statuses if scenario_name=="nominal" else None,
                    sample_reasons=if_reasons if scenario_name=="nominal" else None,
                    note="Computed conditions only. Lower field ASD is better. Opacity scenarios are assumptions, not confidence limits.")
        else:
            fwhm_entries = [next(r for r in row["readouts"] if r["key"]=="fwhm") for row in rows]
            fwhm_statuses = [_summary_status(r.get("status")) for r in fwhm_entries]
            fwhm_reasons = [r.get("reason") for r in fwhm_entries]
            for variant in ("comp","residual"):
                optional=opacity_option+([] if variant=="comp" else ["residual"])
                for metric,label,unit,goal in [("contrast","EIT contrast","1",None),("width","EIT FWHM","MHz","min"),
                                              ("amplitude","Transmitted feature amplitude","µW","max")]:
                    add(metric+"-"+variant+"-"+scenario_name,label+(" · residual width" if variant=="residual" else "")+suffix,
                        [s["analysis"][variant][metric] if s else None for s in scenarios],metric,unit,optional=optional,
                        goal=goal if scenario_name=="nominal" and variant=="comp" else None,
                        sample_status=fwhm_statuses if (scenario_name=="nominal" and variant=="comp" and metric=="width") else None,
                        sample_reasons=fwhm_reasons if (scenario_name=="nominal" and variant=="comp" and metric=="width") else None,
                        note="Native peak with a local floor within ±5 MHz. Opacity scenarios are assumptions.")
    return dict(axis=dict(label=spec.label,unit=spec.unit,reference="Actual varied control; other physical conditions fixed"),
                series=series,panels=panels)


def _residual_comparison(scheme,params,raw):
    curves=[]
    residual=float(raw["residual_zeeman_mhz"])
    bare = scheme._resonance_scan_mhz(params)
    reference = scheme._feature_scan_reference_mhz(params)
    for i,(value,chi) in enumerate([(0.,raw["chi_bar"])]+([(residual,raw["chi_bar_uncomp"])] if residual>0 else [])):
        x,t,_=scheme._transmission(chi,raw,params)
        detail = scheme._static_readout_validity(x, t, reference)
        width = detail.get("fwhm_mhz")
        contrast = detail.get("contrast")
        status = detail.get("status", "unresolved")
        reason = None if status == "resolved" else f"EIT validity: {status}."
        curves.append(dict(id=f"residual-{i}",label="Residual broadening removed" if value==0 else f"Residual Zeeman FWHM {value:g} MHz",
                           parameter=dict(key="residual_zeeman_mhz",label="Residual Zeeman FWHM",value=value,unit="MHz"),
                           x=sample_values(x),observables=dict(transmission=sample_values(t)),
                           observable_validity=dict(eit=_validity_detail(detail), at=None, finite_if=None),
                           readouts=[_reading("fwhm","EIT FWHM",width if width is not None and np.isfinite(width) and width>0 else None,"MHz",
                                              status=status, reason=reason),
                                     _reading("center_transmission","Bare-resonance transmission",t[np.argmin(np.abs(x-bare))]),
                                     _reading("contrast","Peak-to-local-floor contrast",contrast)]))
    return curves,dict(axis=dict(label="Residual Zeeman FWHM",unit="MHz"),
        series=[dict(id="width",label="EIT FWHM",x=[c["parameter"]["value"] for c in curves],
                     sample_status=[_summary_status(c["readouts"][0].get("status")) for c in curves],
                     sample_reasons=[c["readouts"][0].get("reason") for c in curves],
                     observables=dict(fwhm=[c["readouts"][0]["value"] for c in curves]))],
        panels=[dict(key="width",title="Residual broadening and EIT width",y_label="EIT FWHM",unit="MHz",
                     curves=[dict(series_id="width",observable="fwhm")])])


def spectral_comparison(scheme,params,*,resolve_raw,current_raw=None,current_view=None):
    params={**scheme.defaults(),**params}
    at=params["view"]!="EIT"; key=comparison_key(params)
    spec=next(sp for sp in scheme.param_schema() if sp.name==key)
    if current_raw is None: current_raw=resolve_raw(params)
    if not at and key=="residual_zeeman_mhz":
        rows,summary=_residual_comparison(scheme,params,current_raw)
    else:
        rows=[]
        for i,(p,raw,view) in enumerate(condition_views(scheme,params,key,_values(params,key,spec),resolve_raw=resolve_raw,
                                                       current_raw=current_raw,current_view=current_view)):
            if "rydberg_spectrum" not in view: view=scheme.headless_observables(raw,p)
            row=_native_row(scheme,p,raw,view,key,i)
            row["rf_rabi_mhz"]=float(raw["lo_rabi_mhz"])
            rows.append(row)
        summary=_summary(rows,spec,at)
    panels=[dict(key="transmission",title="Transmission spectra",y_label="Transmission T",unit="1",
                 curves=[dict(series_id=row["id"],observable="transmission") for row in rows])]
    convention=str(params["rf_field_convention"])
    if at:
        for observable,title,label,unit,extra in [
            ("if_response","Finite-IF response magnitude","|δT| per 1 kHz SIG","1",dict(cut_group="response")),
            ("if_phase","Finite-IF response phase (wrapped)","Current-response phase","°",dict(cyclic_period=360)),
            ("total_sensitivity","Total noise-equivalent field","Total field ASD · lower is better","nV/cm/√Hz",dict(scale="log",cut_group="sensitivity")),
            ("psn_sensitivity","PSN noise-equivalent field","PSN field ASD · lower is better","nV/cm/√Hz",dict(scale="log",cut_group="sensitivity"))]:
            panels.append(dict(key=observable,title=title,y_label=label,unit=unit,**extra,
                               sampled_only=str(params["doppler"])=="on",
                               curves=[dict(series_id=row["id"],observable=observable) for row in rows]))
    selected=next((r for r in rows if r["parameter"]["value"]==float(params[key])),rows[0])
    center=scheme._resonance_scan_mhz(params)
    feature_center = scheme._feature_scan_reference_mhz(params)
    if at and selected.get("optimum"):
        feature_center = selected["optimum"]["x"]
    half=max(2.5,2.5*(next((r["value"] for r in selected["readouts"] if r["key"]=="fwhm"),None) or 0.))
    if at: half=max(5.,float(params["lo_rabi_mhz"])*1.5+abs(float(params["mw_detuning_mhz"])))
    center_display=0.0 if center==0.0 else float(center)
    overall_prediction = next(
        (
            status for r in rows
            if (status := (r.get("fallback_reasons") or {}).get("prediction_status", "PREDICTED")) != "PREDICTED"
        ),
        "PREDICTED",
    )
    data=dict(schema=SCHEMA,scheme=scheme.name,mode=params["view"],title=params["view"]+" · "+spec.label+" comparison",
              axis=dict(label=scheme._scan_axis(params),unit="MHz",reference=f"Bare two-photon resonance at {center_display:g} MHz"),
              series=rows,panels=panels,summary=summary,
              display=dict(default_mode="map",window=[min(center,feature_center)-half,max(center,feature_center)+half]),
              fixed={k:v for k,v in params.items() if k!=key},
              varied=dict(key=key,label=spec.label,unit=spec.unit,values=[row["parameter"]["value"] for row in rows]),
              source=dict(model=type(scheme).__name__,package_version=__version__,cache_version=scheme.cache_version,
                          method="existing compute + native readout",interpolation="none",field_convention=convention,
                          prediction_status=overall_prediction,calibration_status="UNCALIBRATED",
                          experimental_visibility="NOT_ASSESSED",
                          effective_opacity=opacity.opacity_spec(params),temperature_model=params["temperature_model"]),
              notes=["Scalar ⁸⁵Rb four-level cascade. Conditional model predictions; opacity/dipole/angular factors remain explicit.",
                     "Every condition and observable retains its own solved optical coordinates. Missing or unsolved IF points are blank.",
                     "Heater setpoint, effective vapor temperature and cold spot keep their declared meanings."])
    if not at and key == _fixed_detuning_key(params):
        # Keep the comparison reference independent of the selected row. Each
        # row has its own physical fixed detuning, optical samples and markers.
        data["axis"]["reference"] = "Bare two-photon resonance at Δp + Δc = 0"
        data["map_guides"] = [dict(label="Bare resonance Δp + Δc = 0", x_per_y=-1., x_offset=0.)]
        data["notes"].append("Each row holds one laser fixed. The diagonal marks the bare two-photon resonance. "
                             "Doppler averaging can shift the transmission peak. Unscanned regions stay blank.")
        centers = []
        for row in rows:
            condition = {**params, key: row["parameter"]["value"]}
            centers.extend((scheme._resonance_scan_mhz(condition), scheme._feature_scan_reference_mhz(condition)))
        data["display"]["window"] = [max(min(r["x"][0] for r in rows), min(centers)-half),
                                     min(max(r["x"][-1] for r in rows), max(centers)+half)]
    if not at and key == "residual_zeeman_mhz":
        data["display"]["map_batch"] = "all_rows"
    extra=(supplementary_values(rows,MAP_EXTRA_ROWS[key],window=data["display"]["window"])
           if maps_refined() and not at and key in MAP_EXTRA_ROWS and str(params["doppler"])!="on" else [])
    if extra:
        # Map-only rows from the same native builder; series, panels and summary keep the original conditions.
        data["map_series"]=[]
        for p,raw,view in condition_views(scheme,params,key,extra,resolve_raw=resolve_raw):
            if "rydberg_spectrum" not in view: view=scheme.headless_observables(raw,p)
            row=_native_row(scheme,p,raw,view,key,None,series_id=numeric_series_id("map",p[key]))
            row["rf_rabi_mhz"]=float(raw["lo_rabi_mhz"])
            data["map_series"].append(row)
    if key!="residual_zeeman_mhz":
        data["optional_overlays"]=[dict(key="opacity",label="Show assumed opacity scenarios",default=False,**(dict(profiles=["sensitivity"]) if at else {}))]
        if not at and float(params["residual_zeeman_mhz"])>0: data["optional_overlays"].insert(0,dict(key="residual",label="Show residual-width comparison",default=False))
    if at:
        data["profiles"]=[
            dict(key="spectra",label="Spectra",panels=["transmission"],summaries=["field","split"],
                 readouts=["split","input_field","inferred_field","center_transmission","effective_temperature","cold_spot","heater","density"],
                 default_panel="transmission"),
            dict(key="sensitivity",label="Sensitivity",panels=[p["key"] for p in panels],summaries=["response","sensitivity"],
                 readouts=["if_frequency","best_total","best_psn","best_response","best_x","effective_temperature","cold_spot","heater","density","atoms"],
                 default_panel="total_sensitivity",inspect_optimum=True,
                 note=("Finite-IF linear response · "+("IF varies by condition" if key=="if_khz" else f"{params['if_khz']:g} kHz IF")+". Lower field ASD is better. Conditional, uncalibrated model; field ASD is invariant under the RF Peak/RMS reporting choice."),
                 readout_description="Best values refer to solved IF samples; the table reports the cursor's native sample.")]
        data["display"]["profile"]="sensitivity" if key=="if_khz" else "spectra"
        data["notes"] += ["Finite-IF Liouvillian response is separate from the static transmission gradient.",
                          "Doppler-on sensitivity searches across the scan and refines the best region. Only evaluated samples are displayed.",
                          "Peak = √2 × RMS for sinusoidal fields. Optical peak spacing can differ from input ΩRF through detuning and line pulling."]
    return data


# ---------------------------------------------------------------------------
# Direct map planes (runs/ui_audit/direct_maps_20261216/GATE.md). Pixel centres
# are native solves of the same model at the requested optical coordinate;
# nothing is interpolated. Outside a row's own native scan the plane is NaN.
from .rydberg import MHZ as _MHZ     # scan [rad/s] = display [MHz] * MHZ
_IF_OBSERVABLES=("if_response","if_phase","total_sensitivity","psn_sensitivity")
_MAP_KEYS=(*_KEYS.values(),"temp_c","effective_temp_c","cold_spot_temp_c")


def map_quantities(scheme,params,varied_key):
    params={**scheme.defaults(),**params}
    at=params["view"]!="EIT"
    if varied_key==_fixed_detuning_key(params):
        # The physical fixed laser defines the rows. Only static transmission
        # has a comparison view along both optical detunings.
        return ("transmission",)
    if varied_key not in _MAP_KEYS or (varied_key=="residual_zeeman_mhz" and at):
        return ()
    if not at:
        return ("transmission",)
    # Finite-IF planes only where every optical point is an independent solve:
    # the Doppler-on response uses a batch-shared velocity grid and local refinement.
    return ("transmission",)+(_IF_OBSERVABLES if str(params["doppler"])!="on" else ())


def _fixed_detuning_key(params):
    return ("coupling_detuning_mhz" if params.get("scan_axis","Probe detuning")=="Probe detuning"
            else "probe_detuning_mhz")


def _display_scan(scheme,condition,x):
    """Native scan of this row, the inside mask and solve coordinates for x [MHz]."""
    native_scan=scheme._scan(condition); native=native_scan/_MHZ
    inside=(x>=native[0])&(x<=native[-1])
    scan=x*_MHZ
    # A display coordinate equal to a native sample uses that sample's own detuning.
    index=np.clip(np.searchsorted(native,x),0,native.size-1)
    exact=native[index]==x
    scan[exact]=native_scan[index[exact]]
    return native_scan,inside,scan


def _temperature_valid(condition):
    return not (condition.get("temperature_model")=="Separated" and
                float(condition["effective_temp_c"])<float(condition["cold_spot_temp_c"]))


def _residual_plane(scheme,params,x,y):
    """Existing discrete residual-width model evaluated at display x.

    The native row is chi_bar convolved with a normalized Gaussian sampled at the
    native step d (±4σ, np.convolve 'same', so taps beyond the scan edges are
    omitted). At x the same taps are chi(x + j d) for in-range j; native x reuse
    the native convolution itself.
    """
    raw=scheme._solve(params)
    native_scan=raw["scan"]; native=native_scan/_MHZ; chi=raw["chi_bar"]
    step=(native_scan[1]-native_scan[0])/_MHZ
    inside=(x>=native[0])&(x<=native[-1])
    index=np.clip(np.searchsorted(native,x),0,native.size-1)
    exact=inside&(native[index]==x)
    loose=inside&~exact
    sigmas=[w/(2*np.sqrt(2*np.log(2))) for w in y]
    halves=[int(np.ceil(4*s/step)) if w>1e-6 else 0 for w,s in zip(y,sigmas)]
    top=max(halves)
    taps=np.arange(-top,top+1)
    position=(x[loose]-native[0])/step
    points=x[loose][:,None]+taps[None,:]*step
    used=((position[:,None]+taps[None,:])>=0)&((position[:,None]+taps[None,:])<=native.size-1)
    values=np.full(points.shape,complex(np.nan,np.nan))
    # Bound the number of simultaneous Liouvillians regardless of width.
    # Share all solved taps across the full set of requested widths.
    indices = np.flatnonzero(used)
    for start in range(0, indices.size, 4096):
        batch = indices[start:start+4096]
        values.flat[batch] = scheme._solve(params, scan=points.flat[batch]*_MHZ)["chi_bar"]
    out=np.full((y.size,x.size),np.nan)
    for row,(width,half) in enumerate(zip(y,halves)):
        if width<=1e-6:
            native_chi=chi
            centre=values[:,top] if loose.any() else values[:,0]
        else:
            native_chi=scheme._inhomogeneous(chi,native_scan,width)
            offs=np.arange(-half,half+1)*step
            g=np.exp(-0.5*(offs/sigmas[row])**2); g/=g.sum()
            band=slice(top-half,top+half+1)
            centre=np.where(used[:,band],values[:,band],0).dot(g) if loose.any() else values[:,0]
        chi_row=np.full(x.size,complex(np.nan,np.nan))
        chi_row[exact]=native_chi[index[exact]]
        if loose.any(): chi_row[loose]=centre
        _,t,_=scheme._transmission(chi_row,{**raw,"scan":x*_MHZ},params)
        out[row]=np.where(inside,t,np.nan)
    return out


def map_plane(scheme,params,*,varied_key,observable,x,y,current_raw=None):
    """Observable at display optical coordinate x (columns) for each y (rows)."""
    params={**scheme.defaults(),**params}
    if observable not in map_quantities(scheme,params,varied_key):
        raise ValueError(f"No direct map for {observable!r} along {varied_key!r} in this regime.")
    x,y=map_axis(x,"x"),map_axis(y,"y")
    spec=next(sp for sp in scheme.param_schema() if sp.name==varied_key)
    if y[0]<spec.vmin or y[-1]>spec.vmax:
        raise ValueError(f"Map y lies outside the {spec.label} control range.")
    if varied_key=="residual_zeeman_mhz":
        return _residual_plane(scheme,params,x,y)
    out=np.full((y.size,x.size),np.nan)
    for row,value in enumerate(y):
        condition={**params,varied_key:float(value)}
        if not _temperature_valid(condition):
            continue
        _,inside,scan=_display_scan(scheme,condition,x)
        if not inside.any():
            continue
        raw=scheme._solve(condition,scan=scan[inside])
        xs,t,_=scheme._transmission(raw["chi_bar"],raw,condition)
        if observable=="transmission":
            out[row,inside]=t
            continue
        if raw["lo_rabi_mhz"]<=0.0 or scheme._opacity_scale(raw,condition)==0.0:
            continue      # RF off or zero opacity: unavailable, as in the native row
        native=scheme._solve(condition)
        nx,nt,_=scheme._transmission(native["chi_bar"],native,condition)
        balance=float(np.interp(scheme._resonance_scan_mhz(condition),nx,nt))
        atomic=scheme._superheterodyne_atomic_phasors(raw,condition,xs,t)
        sh=scheme._scaled_superheterodyne_readout(raw,condition,xs,t,atomic,balance_transmission=balance)
        if sh is None:
            continue
        current=np.asarray(sh["current_phasors_a_per_v_m"])
        values={"if_response":np.abs(sh["transmission_phasor_per_angular_rabi"])*2*np.pi*1e3,
                "if_phase":np.where(np.abs(current)>0,np.angle(current,deg=True),np.nan),
                "total_sensitivity":sh["total_field_asd_v_m_per_sqrt_hz"]*1e7,
                "psn_sensitivity":sh["psn_field_asd_v_m_per_sqrt_hz"]*1e7}[observable]
        out[row,inside]=np.where(np.isfinite(values),values,np.nan)
    return out
