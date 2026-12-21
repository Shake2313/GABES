"""Sim Gold diagnostics shown only on the folded optical table."""

import math

import streamlit as st

from gabes.plot_style import PALETTE
from gabes_ui.format import display_number
from gabes_ui.plotcard import PLOT_LOCK, render_fig
from sabes.sim_gold_gaussian import trace_sim_gold_gaussian
from sabes.sim_gold_profiler import sim_gold_profiler


# R18a: what the incident Gaussian display is, where its numbers come from, and
# the recorded defect. Live propagation (R18b-R18c) and the default switch
# (R18d) are separate nodes; this record changes no value.
FIXED_INCIDENT_DISPLAY = {
    "id": "sabes-sim-gold-fixed-incident-display",
    "status": "known defect (B7 R18a); retained until the live path passes R18c and R18d is decided",
    "what": ("sabes.sim_gold_gaussian.trace_sim_gold_gaussian imposes the nominal Sim FWM "
             "1/e² radius as a waist at the ⁸⁵Rb cell centre and back-propagates it through "
             "the folded route to the collimator; the forward retrace then returns the same "
             "centre value."),
    "calibration_source": ("nominal Sim FWM radii gabes.schemes.fwm.common.W_PUMP (530 µm) and "
                           "W_PROBE (330 µm); weak-focus hypothesis of the 2026-12-09 SABES "
                           "decision; folded geometry sabes/geometry_sim_gold_20261209.json"),
    "invariant_under": ("lens focal length", "lens position (telescope gap)",
                        "incident beam at the collimator"),
    "consequence": ("the cell-entrance and cell-centre modes do not respond to these edits; "
                    "agreement of the retrace with the imposed waist is circular, not accuracy "
                    "evidence"),
    "used_by": ("Sim Gold Gaussian diagnostic panel", "folded-table pump and seed probe readings"),
}


def fixed_incident_caption():
    record = FIXED_INCIDENT_DISPLAY
    return (f"Fixed incident display ({record['status']}): the cell-centre waist is imposed "
            f"from {record['calibration_source'].split(';')[0]}, so lens, position and "
            "incident-beam edits do not change the cell modes.")


def _scaled(value, factor, unit):
    return f"{display_number(value * factor)} {unit}"


def _uncertainty(value, factor, unit):
    return "Unspecified" if value is None else "±" + _scaled(value, factor, unit)


# R18c: the live forward propagation is an option beside the fixed display.
INCIDENT_FIXED = "Fixed display"
INCIDENT_LIVE = "Live propagation"
INCIDENT_MODELS = (INCIDENT_FIXED, INCIDENT_LIVE)


def plane_rows(trace, clicked=None):
    """The rows shown and exported for one trace: one per named plane, same IDs."""
    def entry(sample, label):
        q = sample.mode.q
        return {"plane": label,
                "plane_id": None if sample.plane is None else sample.plane.plane_id,
                "z_m": sample.z_m, "radius_m": sample.radius_m,
                "curvature_m": sample.curvature_m, "q_real_m": q.real, "q_imag_m": q.imag}

    named = {0: "Collimator exit", len(trace.planes)-2: "⁸⁵Rb atomic entrance",
             len(trace.planes)-1: "⁸⁵Rb cell centre"}
    rows = [entry(sample, named.get(i, sample.plane.reference_plane.replace("_", " ")))
            for i, sample in enumerate(trace.planes)]
    if clicked is not None:
        rows.append(entry(clicked, "Canvas probe"))
    return rows


def export_planes(trace, model, rows):
    """Strict JSON of exactly the displayed planes and the model that made them."""
    import json

    return json.dumps({"model": model, "arm": trace.arm,
                       "launch_provenance": trace.launch_provenance,
                       "waist_provenance": trace.waist_provenance,
                       "planes": [{**row, "curvature_m": (None if math.isinf(row["curvature_m"])
                                                         else row["curvature_m"])}
                                  for row in rows]},
                      ensure_ascii=False, allow_nan=False, indent=1)


def render_gaussian(*, key, observation=None, chain=None, settings=None):
    """Plot the calibrated-waist hypothesis on the incoming physical routes."""
    import matplotlib.pyplot as plt

    arms = {"Pump": "pump", "Probe": "seed"}
    initial = "Probe" if observation and observation.branch_id == "seed" else "Pump"
    arm = st.radio("Incoming arm", tuple(arms), index=tuple(arms).index(initial),
                   horizontal=True, key=f"{key}_arm")
    model = st.radio("Incident model", INCIDENT_MODELS, horizontal=True, key=f"{key}_model",
                     help="Fixed display imposes the nominal waist at the cell centre "
                          "(default). Live propagation starts from the current collimator "
                          "beam and the set telescope lenses.")
    if model == INCIDENT_LIVE and chain is None:
        st.warning("Live propagation needs the current source chain; showing the fixed display.")
        model = INCIDENT_FIXED
    if model == INCIDENT_LIVE:
        from sabes.sim_gold_gaussian import live_sim_gold_gaussian

        trace = live_sim_gold_gaussian(arms[arm], chain, settings)
        st.caption(f"{trace.launch_provenance}. {trace.waist_provenance}.")
    else:
        trace = trace_sim_gold_gaussian(arms[arm])
        st.caption("The collimator mode is inferred from a waist at the ⁸⁵Rb cell "
                   "centre. This diagnostic uses the folded geometry.")
        st.caption(fixed_incident_caption())
    clicked = trace.at_plane(observation) if observation is not None else None
    samples = trace.samples()
    with PLOT_LOCK:
        figure, (radius, curvature) = plt.subplots(
            2, 1, figsize=(8, 4.6), sharex=True, layout="constrained")
        z = [sample.z_m * 1e3 for sample in samples]
        radius.plot(z, [sample.radius_m * 1e6 for sample in samples],
                    color=PALETTE["cyan"])
        curvature.plot(z, [sample.inverse_curvature_per_m for sample in samples],
                       color=PALETTE["teal"])
        positions = sorted({sample.z_m * 1e3 for sample in trace.planes})
        for axis in (radius, curvature):
            for position in positions[1:-1]:
                axis.axvline(position, color=PALETTE["border"], linestyle=":")
            if clicked is not None:
                axis.axvline(clicked.z_m * 1e3, color=PALETTE["violet"],
                             linestyle="--")
        radius.set_ylabel("1/e^2 radius (um)")
        curvature.set(ylabel="1/R (1/m)", xlabel="Distance from collimator exit (mm)")
        render_fig(figure)

    def row(sample, label):
        curvature = ("∞" if math.isinf(sample.curvature_m)
                     else _scaled(sample.curvature_m, 1, "m"))
        return {"Plane": label, "Distance": _scaled(sample.z_m, 1e3, "mm"),
                "1/e² radius": _scaled(sample.radius_m, 1e6, "µm"),
                "Wavefront R": curvature}

    rows = [row(trace.launch, "Collimator exit")]
    if clicked is not None:
        rows.append(row(clicked, "Canvas probe"))
    rows.append(row(trace.entrance, "⁸⁵Rb atomic entrance"))
    if model == INCIDENT_LIVE:
        rows.append(row(trace.cell_centre, "⁸⁵Rb cell centre"))
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button("Download planes", export_planes(trace, model, plane_rows(trace, clicked)),
                       file_name=f"sabes_gaussian_{trace.arm}.json", mime="application/json",
                       key=f"{key}_export")

    with st.expander("Plane and uncertainty details"):
        st.caption(trace.launch_provenance)
        q = trace.launch.mode.q
        st.markdown(f"Collimator exit **q = {q.real:.4g} {q.imag:+.4g}i m**")
        st.markdown(f"Telescope gap **{_scaled(trace.telescope_gap_m, 1e3, 'mm')}** · "
                    f"{_uncertainty(trace.telescope_gap_uncertainty_m, 1e3, 'mm')}")
        st.caption(trace.gap_provenance)
        st.markdown(f"Cell-centre waist **{_scaled(trace.waist_m, 1e6, 'µm')}** · "
                    f"{_uncertainty(trace.waist_uncertainty_m, 1e6, 'µm')}")
        st.caption(trace.waist_provenance)
        cases = trace.sensitivity_cases()
        if cases:
            st.dataframe(
                [{"Scenario": name.replace("telescope_gap_m", "Gap").replace("waist_m", "Waist"),
                  "Collimator 1/e² radius": _scaled(case.launch.radius_m, 1e6, "µm"),
                  "Collimator wavefront R": _scaled(case.launch.curvature_m, 1, "m")}
                 for name, case in cases],
                hide_index=True, width="stretch")
        st.dataframe(
            [row(sample, sample.plane.reference_plane.replace("_", " "))
             for sample in trace.planes],
            hide_index=True, width="stretch")


def render_appearance(*, key):
    """Display the empirical camera appearance at its recorded reference plane."""
    import matplotlib.pyplot as plt

    profile = sim_gold_profiler()
    st.caption(f"Empirical reconstruction of {profile.source}. "
               f"Camera plane modelled {profile.distance_m * 1e3:.1f} mm from the "
               f"{profile.reference_face}. Intensity is relative.")
    view = st.radio("Camera view", ("Image", "Cross sections"), horizontal=True,
                    key=f"{key}_view")
    with PLOT_LOCK:
        if view == "Image":
            figure, axis = plt.subplots(figsize=(7, 3.3), layout="constrained")
            image = axis.pcolormesh(profile.x_mm, profile.y_mm, profile.intensity,
                                   shading="auto", rasterized=True, cmap="viridis",
                                   vmin=0, vmax=1)
            axis.set(xlabel="Camera x (mm)", ylabel="Camera y (mm)", aspect="equal")
            for spot in profile.spots:
                axis.annotate(spot.name.title(), spot.center_mm,
                              xytext=(0, 29), textcoords="offset points",
                              ha="center", color=PALETTE["surface"], fontsize=9)
            figure.colorbar(image, ax=axis, label="Relative intensity")
        else:
            figure, (horizontal, vertical) = plt.subplots(
                2, 1, figsize=(7, 4.4), layout="constrained", sharey=True)
            horizontal.plot(profile.x_mm, profile.horizontal, color=PALETTE["cyan"])
            horizontal.set(xlabel="Horizontal cut x (mm)", ylabel="Relative intensity")
            vertical.plot(profile.y_mm, profile.vertical, color=PALETTE["teal"])
            vertical.set(xlabel="Vertical cut y (mm)", ylabel="Relative intensity")
        render_fig(figure)

    with st.expander("Fitted spot geometry"):
        st.caption(profile.distance_provenance)
        st.caption(profile.normalization)
        st.dataframe([
            {"Spot": spot.name.title(),
             "Centre x": _scaled(spot.center_mm[0], 1, "mm"),
             "Centre y": _scaled(spot.center_mm[1], 1, "mm"),
             "Core radius x": _scaled(spot.width_mm[0], 1, "mm"),
             "Core radius y": _scaled(spot.width_mm[1], 1, "mm"),
             "Ring radius": ("—" if not spot.ring_amplitude
                             else _scaled(spot.ring_radius_mm, 1, "mm"))}
            for spot in profile.spots
        ], hide_index=True, width="stretch")
