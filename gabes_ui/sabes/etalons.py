"""Etalon section of the Power budget tab: stage table and physical-route inputs.

Every number comes from `sabes.etalon_stage`. The page owns the session state and
hands over its key and copy functions, so that Reset and profile changes work here
as they do for the other controls.
"""
from dataclasses import dataclass
from typing import Callable

import streamlit as st

from sabes import etalon_stage
from sabes.etalon_stage import PhysicalEtalons, ReferencePeak, StageSetting

STAGES = (1, 2, 3)
ROUTES = {"effective": "Calibrated", "physical": "Physical"}
CASCADES = {
    "isolated": "No light returns",
    "incoherent_power": "Returns, powers add",
    "phase_averaged": "Returns, mean over gap phases",
}
MATERIALS = (*etalon_stage.MATERIALS, etalon_stage.AIR_GAP)
WAITING = "Physical etalon route waits for {names}. Shown: calibrated route."

#: name: (label, help). None means "not given".
OPTICS = {
    "et_thickness_mm": ("Thickness [mm]", "Distance between the two mirrors."),
    "et_r1_pct": ("Mirror 1 R [%]", "Power reflectivity of the entrance mirror."),
    "et_r2_pct": ("Mirror 2 R [%]", "Power reflectivity of the exit mirror."),
    "et_loss1_pct": ("Mirror 1 loss [%]", "Absorbed and scattered at mirror 1. Empty: 0."),
    "et_loss2_pct": ("Mirror 2 loss [%]", "Absorbed and scattered at mirror 2. Empty: 0."),
    "et_beam_radius_mm": ("Beam radius w [mm]",
                          "1/e² intensity radius at the etalons. Empty: plane wave."),
    "et_figure_rad": ("Figure error [rad rms]",
                      "Random surface error as single-pass phase. Empty: 0."),
    "et_rate_ghz_per_k": ("Measured rate [GHz/K]",
                          "Peak shift per kelvin. Empty: calculated from the material."),
    "et_gap_ppm_per_k": ("Spacer expansion [10⁻⁶/K]",
                         "Expansion of the spacer that holds an air gap."),
}
STAGE_FIELDS = {
    "temperature_c": ("Temperature [°C]", "Present temperature. Empty: as when the peak "
                                          "was seen."),
    "tilt_deg": ("Tilt [°]", "Present external angle of incidence, up to 30°. "
                             "Empty: 0."),
    "peak_detuning_ghz": ("Peak seen at [GHz]",
                          "Optical detuning at which the transmission was largest, from "
                          "⁸⁵Rb D1 F=2 → F′=3 like the pump detuning."),
    "peak_temperature_c": ("… at temperature [°C]", "Temperature of the stage when the "
                                                    "peak was seen."),
    "peak_tilt_deg": ("… at tilt [°]", "Tilt of the stage when the peak was seen. "
                                       "Empty: 0."),
}


def _stage_key(field, index):
    return f"et_{field}_{index}"


#: Everything the physical route adds to the session. Nothing is preset.
DEFAULTS = {
    "etalon_model": "effective", "et_cascade": "isolated", "et_material": None,
    "et_fibre_loss": False, "et_calculated": {}, **dict.fromkeys(OPTICS),
    **{_stage_key(field, index): None for field in STAGE_FIELDS for index in STAGES},
}


@dataclass(frozen=True)
class Session:
    """The page's own session-state functions."""
    key: Callable
    widget_key: Callable
    copy_widget: Callable

    def get(self, name):
        return st.session_state[self.key(name)]

    def put(self, **values):
        """Store values and show them. Only a button's callback may do this."""
        for name, value in values.items():
            st.session_state[self.key(name)] = value
            st.session_state[self.widget_key(name)] = value

    def bind(self, name):
        """Widget arguments that tie a control to its stored value.

        The browser knows a widget by its key and ignores a new ``value=``. So the value
        travels through the widget's own state, which also reaches it after Reset.
        """
        key = self.widget_key(name)
        st.session_state.setdefault(key, self.get(name))
        return dict(key=key, on_change=self.copy_widget, args=(name,))


def route(get):
    """(model, inputs, message) from the stored fields.

    An incomplete or impossible physical route is never half applied: the calibrated
    route stays and the message names what is missing.
    """
    if get("etalon_model") != "physical":
        return "effective", None, None
    missing = [label for name, label in (
        ("et_material", "material"), ("et_thickness_mm", "thickness"),
        ("et_r1_pct", "mirror 1"), ("et_r2_pct", "mirror 2")) if get(name) is None]
    if get("et_material") == etalon_stage.AIR_GAP and get("et_gap_ppm_per_k") is None:
        missing.append("spacer expansion")
    missing += [f"the peak of etalon {index}" for index in STAGES
                if get(_stage_key("peak_detuning_ghz", index)) is None
                or get(_stage_key("peak_temperature_c", index)) is None]
    if missing:
        return "effective", None, WAITING.format(names=", ".join(missing))
    try:
        return "physical", _inputs(get), None
    except ValueError as error:
        return "effective", None, f"Physical etalons: {error}. Shown: calibrated route."


def _inputs(get):
    percent = lambda name: (get(name) or 0.0) / 100.0
    expansion = get("et_gap_ppm_per_k")
    return PhysicalEtalons(
        material=get("et_material"), thickness_mm=get("et_thickness_mm"),
        reflectivity_1=percent("et_r1_pct"), reflectivity_2=percent("et_r2_pct"),
        loss_1=percent("et_loss1_pct"), loss_2=percent("et_loss2_pct"),
        gap_expansion_per_k=None if expansion is None else expansion * 1e-6,
        beam_radius_mm=get("et_beam_radius_mm"),
        figure_rms_rad=get("et_figure_rad") or 0.0,
        measured_rate_ghz_per_k=get("et_rate_ghz_per_k"),
        cascade=get("et_cascade"), fibre_mode_loss=bool(get("et_fibre_loss")),
        stages=tuple(_stage(get, index) for index in STAGES))


def _stage(get, index):
    field = lambda name: get(_stage_key(name, index))
    return StageSetting(
        temperature_c=field("temperature_c"), tilt_deg=field("tilt_deg") or 0.0,
        reference=ReferencePeak(field("peak_detuning_ghz"), field("peak_temperature_c"),
                                field("peak_tilt_deg") or 0.0))


# ---- Tables ----

def purity_rows(chain):
    """Labels that belong beside the carrier ratio, and its median where it exists."""
    physical = chain.etalon_model == "physical"
    rows = [("Etalons", "calculated · peaks measured" if physical
             else "calibrated · floor fitted"),
            ("Light between etalons", CASCADES[chain.etalon_cascade].lower())]
    median = etalon_stage.median_carrier_ratio(chain)
    if median is not None:
        rows.insert(0, ("… median over gap phases (calculated)", f"{median * 100:.3g} %"))
    if physical:
        # The solver grid rounds a well suppressed carrier to zero.
        rows.insert(0, ("… before the solver grid (calculated)",
                        f"{chain.carrier_ratio * 100:.3g} %"))
    return rows


def stage_table(chain, material=None):
    """(header, rows) of the per-stage table at the seed frequency.

    A temperature is shown only for a chosen material.
    """
    if material == etalon_stage.AIR_GAP:
        material = None
    data = etalon_stage.stage_rows(chain, material)
    physical = chain.etalon_model == "physical"
    warm = data[0]["temperature_equivalent_k"] is not None
    header = ["Etalon", "Detuning", "Slope at seed (calculated)"]
    if warm:
        basis = data[0]["rate_origin"]
        header.insert(2, f"≈ ΔT ({basis if physical else f'{material}, {basis}'})")
    if physical:
        header += ["Transmitted", "Reflected", "Absorbed", "Fibre mode"]
    rows = []
    for index, row in enumerate(data, start=1):
        cells = [str(index), _signed(row["detuning_ghz"], "GHz"),
                 _signed(row["log_slope_percent_per_mhz"], "%/MHz")]
        if warm:
            cells.insert(2, _signed(row["temperature_equivalent_k"], "K"))
        if physical:
            cells += [f"{100.0 * row[name]:.3g} %"
                      for name in ("transmission", "reflected", "absorbed", "fibre")]
        rows.append(cells)
    return header, rows


def _signed(value, unit):
    text = f"{round(value, 6):+.3g}"
    return f"{'0' if float(text) == 0.0 else text.replace('-', '−')} {unit}"


# ---- Inputs ----

def render_inputs(session, settings, chain, calibrated_stage):
    """The closed group with every control of the physical route."""
    # Averaging over gap phases needs plane waves on perfect surfaces, so the two are
    # never offered together.
    real_beam = bool(session.get("et_beam_radius_mm") or session.get("et_figure_rad"))
    averaged = session.get("et_cascade") == "phase_averaged"
    rules = tuple(rule for rule in CASCADES if averaged or not real_beam
                  or rule != "phase_averaged")
    with st.expander("Physical etalons", expanded=False):
        left, right = st.columns(2)
        _choice(left, session, "etalon_model", "Etalon route", tuple(ROUTES),
                ROUTES.get, help="Calibrated: spacing, width, peak and fitted floor, "
                                 "following the seed. Physical: from the inputs below. "
                                 "Its peaks do not follow the seed, and the detuning "
                                 "controls of the etalons have no effect.")
        _choice(right, session, "et_cascade", "Light between etalons", rules,
                CASCADES.get, help="Physical route only. What becomes of light that one "
                                   "etalon reflects back to the one before.")
        columns = st.columns(3)
        _choice(columns[0], session, "et_material", "Material", MATERIALS, str,
                placeholder="Not given")
        _number(columns[1], session, "et_thickness_mm", *OPTICS["et_thickness_mm"])
        _number(columns[2], session, "et_rate_ghz_per_k", *OPTICS["et_rate_ghz_per_k"])
        material = session.get("et_material")
        if material == etalon_stage.AIR_GAP:
            _number(st, session, "et_gap_ppm_per_k", *OPTICS["et_gap_ppm_per_k"])
        for column, name in zip(st.columns(4), ("et_r1_pct", "et_r2_pct", "et_loss1_pct",
                                                "et_loss2_pct")):
            _number(column, session, name, *OPTICS[name])
        columns = st.columns(3)
        for column, name in zip(columns, ("et_beam_radius_mm", "et_figure_rad")):
            _number(column, session, name, *OPTICS[name], disabled=averaged)
        columns[2].checkbox(
            "Fibre-mode loss", **session.bind("et_fibre_loss"),
            help="Also remove what the delivery fibre rejects after walk-off and figure "
                 "error. The calibrated seed-fibre efficiency may already contain it.")
        for column, index in zip(st.columns(3), STAGES):
            column.markdown(f"**Etalon {index}**")
            for field, (label, text) in STAGE_FIELDS.items():
                _number(column, session, _stage_key(field, index), label, text)
        left, right = st.columns(2)
        left.button(
            "Match calibrated etalon", use_container_width=True, on_click=_match,
            args=(session, calibrated_stage, chain.pump.carrier_hz),
            disabled=material not in etalon_stage.MATERIALS,
            help="Fill thickness, mirrors and loss so that spacing, width and peak equal "
                 "the calibrated values for the chosen material.")
        right.button(
            "Peaks are on the seed now", use_container_width=True, on_click=_peaks_on_seed,
            args=(session, settings),
            disabled=any(session.get(_stage_key("temperature_c", index)) is None
                         for index in STAGES),
            help="Record the present seed frequency, temperature and tilt as the place of "
                 "every peak.")


def _choice(host, session, name, label, options, text, **extra):
    # Only a choice that starts empty can be emptied again.
    host.selectbox(label, options, format_func=text,
                   index=None if DEFAULTS[name] is None else 0, **session.bind(name),
                   **extra)


def _number(host, session, name, label, text, **extra):
    calculated = session.get("et_calculated").get(name)
    if calculated is not None and calculated == session.get(name):
        label += " · calculated"
    host.number_input(label, value=None, help=text, format="%.6g",
                      placeholder="Not given", **session.bind(name), **extra)


def _match(session, stage, carrier_hz):
    made = PhysicalEtalons.matching(stage, session.get("et_material"), carrier_hz)
    values = dict(
        et_thickness_mm=made.thickness_mm,
        et_r1_pct=100.0 * made.reflectivity_1, et_r2_pct=100.0 * made.reflectivity_2,
        et_loss1_pct=100.0 * made.loss_1, et_loss2_pct=100.0 * made.loss_2)
    st.session_state[session.key("et_calculated")] = values
    session.put(**values)


def _peaks_on_seed(session, settings):
    for index in STAGES:
        temperature = session.get(_stage_key("temperature_c", index))
        tilt = session.get(_stage_key("tilt_deg", index)) or 0.0
        peak = ReferencePeak.at_seed(settings, temperature, tilt)
        session.put(**{_stage_key("peak_detuning_ghz", index): peak.detuning_ghz,
                       _stage_key("peak_temperature_c", index): peak.temperature_c,
                       _stage_key("peak_tilt_deg", index): peak.tilt_deg})
