"""Amplifier section of the Power budget tab: gain rows, broad light, physical inputs.

Every number comes from `sabes.amplifier_stage` and `sabes.ase_budget`. The page owns the
session state, as for the etalon and the modulator section.
"""
import streamlit as st

from gabes.optical_amplifier import Density, DistributedLaw, OnePoleLaw
from sabes.amplifier_stage import AseInput, PhysicalAmplifier, amplifier_view
from sabes.ase_budget import ase_budget

from .eom import choice

ROUTES = {"effective": "Nominal", "physical": "Physical"}
WAITING = "Physical TA route waits for {names}. Shown: nominal route."

#: law: (choice, class, its numbers in order). A number is (key, label, scale to SI, help).
LAWS = {
    "one_pole": ("One saturation power", OnePoleLaw, (
        ("ta_op_threshold_a", "Threshold [A]", 1.0, "No output below this current."),
        ("ta_op_slope", "Slope [W/A]", 1.0,
         "Added output per current for unlimited input power."),
        ("ta_op_saturation_mw", "Saturation input [mW]", 1e-3,
         "Input power at which half of the largest output is reached."))),
    "distributed": ("Saturation along the chip", DistributedLaw, (
        ("ta_di_transparency_a", "Transparency [A]", 1.0,
         "Current at which the chip neither amplifies nor absorbs."),
        ("ta_di_slope", "Slope [W/A]", 1.0,
         "Added output per current for unlimited input power."),
        ("ta_di_saturation_mw", "Saturation power [mW]", 1e-3,
         "Power inside the chip at which the local gain falls to half."))),
}

#: statement: (choice, key of its number, label, help)
ASE = {
    "none": ("Not given", None, None, None),
    "noise_figure": ("Noise figure", "ta_ase_nf_db", "Noise figure [dB]",
                     "At least 3 dB. Gives the density of the broad light next to the line."),
    "density": ("Density", "ta_ase_density_dbc", "Density [dBc/Hz]",
                "Broad light next to the line, per hertz, over the power of the line."),
    "share": ("Share of all light", "ta_ase_share_pct", "Broad light [%]",
              "Broad light over all light."),
}
PLANES = {"amplifier": "Amplifier output", "behind fibre": "Behind a fibre"}

#: Everything the physical route adds to the session. No number is preset.
DEFAULTS = {
    "ta_model": "effective", "ta_law": "one_pole", "ta_ase": "none",
    "ta_ase_plane": "amplifier", "ta_ase_coupling_pct": None,
    **{key: None for _, _, numbers in LAWS.values() for key, *_ in numbers},
    **{key: None for _, key, *_ in ASE.values() if key},
}


def route(get):
    """(model, inputs, message) from the stored fields.

    An incomplete or impossible physical route is never half applied.
    """
    if get("ta_model") != "physical":
        return "effective", None, None
    _, law, numbers = LAWS[get("ta_law")]
    _, ase_key, ase_label, _ = ASE[get("ta_ase")]
    wanted = [(key, label) for key, label, *_ in numbers]
    if ase_key:
        wanted.append((ase_key, ase_label))
    missing = [label.split(" [")[0].lower() for key, label in wanted if get(key) is None]
    if missing:
        return "effective", None, WAITING.format(names=", ".join(missing))
    try:
        inputs = PhysicalAmplifier(
            law=law(*(get(key) * scale for key, _, scale, _ in numbers)), ase=_ase(get))
        if inputs.law.small_signal_gain(get("ta_current_a")) <= 1.0:
            raise ValueError("no amplification at this TA current")
    except ValueError as error:
        return "effective", None, f"Physical TA: {error}. Shown: nominal route."
    return "physical", inputs, None


def _ase(get):
    kind = get("ta_ase")
    if kind == "none":
        return None
    value = get(ASE[kind][1])
    if kind == "noise_figure":
        coupling = get("ta_ase_coupling_pct")
        return AseInput(noise_figure_db=value,
                        input_coupling=None if coupling is None else coupling / 100.0)
    if kind == "density":
        return AseInput(density=Density.from_db(value, "assumed"), plane=get("ta_ase_plane"))
    return AseInput(share=value / 100.0, plane=get("ta_ase_plane"))


def gain_rows(chain):
    """Small-signal gain and the part of an input change that reaches the output."""
    view = amplifier_view(chain)
    kind = "assumed inputs" if chain.ta_model == "physical" else "nominal inputs"
    text = lambda value, digits, unit="": ("not known" if value is None
                                           else f"{value:.{digits}f}{unit}")
    return [
        (f"TA small-signal gain (calculated, {kind})",
         text(view["small_signal_gain_db"], 1, " dB")),
        (f"Relative input change that reaches the TA output (calculated, {kind})",
         text(view["input_sensitivity"], 2)),
    ]


def broad_light_table(chain):
    """(header, rows) of the broad light along both paths, None without a statement."""
    if chain.ta_model != "physical":
        return None
    rows = ase_budget(chain)
    if not rows:
        return None
    columns = [
        ("Path", [row.path for row in rows]),
        ("Plane", [row.plane for row in rows]),
        ("Broad light / line",
         [None if row.ratio is None else f"{100 * row.ratio:.3g} %" for row in rows]),
        ("Density next to the line",
         [None if row.density is None else f"{row.density.db_per_hz:.1f} dBc/Hz"
          for row in rows]),
        ("Kind", [_kind(row) for row in rows]),
    ]
    # A statement gives one of the two, the other only with a width.
    known = [(name, cells) for name, cells in columns if any(cells)]
    return tuple(name for name, _ in known), [
        tuple(cell or "unknown" for cell in line) for line in zip(*(c for _, c in known))]


def _kind(row):
    if row.density is not None and row.density.from_lower_estimate:
        return "lower estimate"
    return "upper bound" if row.is_bound else "calculated"


def render_inputs(session):
    """The closed group with every control of the physical route."""
    with st.expander("Physical TA", expanded=False):
        _, _, numbers = LAWS[session.get("ta_law")]
        widths = (1.0, 1.4, 1.0, 1.0, 1.0)  # the names of the laws are long
        columns = st.columns(widths)
        choice(columns[0], session, "ta_model", "TA route", ROUTES,
               "Nominal: output and broad light from the nominal values. Physical: both "
               "from the fields of this group, at the same TA current.")
        choice(columns[1], session, "ta_law", "Output law",
               {name: law[0] for name, law in LAWS.items()},
               "Both rise and saturate with the input power. The second one bends more "
               "slowly, as the light grows along the chip.")
        for column, (key, label, _, text) in zip(columns[2:], numbers):
            _number(column, session, key, label, text)

        kind = session.get("ta_ase")
        columns = st.columns(widths)
        choice(columns[0], session, "ta_ase", "Broad light given as",
               {name: ase[0] for name, ase in ASE.items()},
               "Amplified spontaneous emission next to the line. One statement is enough.")
        if kind == "none":
            return
        _, key, label, text = ASE[kind]
        _number(columns[1], session, key, label, text,
                low=None if kind == "density" else 0.0,
                high=100.0 if kind == "share" else None)
        if kind == "noise_figure":
            _number(columns[2], session, "ta_ase_coupling_pct", "Input coupling [%]",
                    "Part of the input light that enters the chip. Empty: all of it, and "
                    "the result is a lower estimate.", high=100.0)
        else:
            choice(columns[2], session, "ta_ase_plane", "Found at", PLANES,
                   "Light in front of a fibre also holds broad light that no fibre "
                   "takes, so the result is an upper bound.")


def _number(host, session, key, label, text, low=0.0, high=None):
    host.number_input(label, value=None, min_value=low, max_value=high, format="%.6g",
                      placeholder="Not given", help=text, **session.bind(key))
