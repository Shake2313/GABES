"""Modulator section of the Power budget tab: drive rows and physical-route inputs.

Every number comes from `sabes.eom_stage`. The page owns the session state, as for
the etalon section.
"""
import streamlit as st

from sabes.eom_stage import PhysicalModulator, drive_view

from .etalons import signed

ROUTES = {"effective": "Nominal", "physical": "Physical"}
DRIVES = {"em_index": "Index β", "em_ratio": "Carrier : seed"}
SIDES = {"below": "Below carrier null", "above": "Above carrier null"}
ORIGINS = {"nominal": "nominal V_π", "assumed": "assumed", "line ratio": "from line ratio"}
WAITING = "Physical EOM route waits for {name}. Shown: nominal route."

#: Everything the physical route adds to the session. No drive is preset.
DEFAULTS = {"eom_model": "effective", "em_drive": "em_index", "em_index": None,
            "em_ratio": None, "em_side": "below"}


def route(get):
    """(model, inputs, message) from the stored fields.

    An incomplete or impossible physical route is never half applied.
    """
    if get("eom_model") != "physical":
        return "effective", None, None
    drive = get("em_drive")
    value = get(drive)
    if value is None:
        return "effective", None, WAITING.format(name=DRIVES[drive])
    try:
        inputs = (PhysicalModulator(index=value) if drive == "em_index" else
                  PhysicalModulator.from_carrier_ratio(value, side=get("em_side")))
    except ValueError as error:
        return "effective", None, f"Physical EOM: {error}. Shown: nominal route."
    return "physical", inputs, None


def drive_rows(chain):
    """Index and the RF power still missing to two marks that a scan of it can find."""
    view = drive_view(chain)
    distance = lambda value: signed(value, "dB", digits=2)
    return [
        (f"EOM index β ({ORIGINS[view['origin']]})", f"{view['modulation_index']:.4g}"),
        ("RF to the largest seed line (calculated)",
         distance(view["to_first_order_maximum_db"])),
        ("RF to a vanishing carrier (calculated)", distance(view["to_carrier_null_db"])),
    ]


def render_inputs(session):
    """The closed group with every control of the physical route."""
    with st.expander("Physical EOM", expanded=False):
        columns = st.columns(4)
        _choice(columns[0], session, "eom_model", "EOM route", ROUTES,
                "Nominal: β from the effective RF input and the nominal V_π. Physical: β "
                "from the fields beside this one, and the effective RF input has no "
                "effect.")
        _choice(columns[1], session, "em_drive", "Drive given as", DRIVES,
                "Index β: a value you assume. Carrier : seed: power of the carrier over "
                "one first-order line at the EOM output, before any etalon.")
        ratio = session.get("em_drive") == "em_ratio"
        columns[2].number_input(
            DRIVES[session.get("em_drive")], value=None, min_value=0.0,
            max_value=None if ratio else 10.0, format="%.6g", placeholder="Not given",
            help="Largest seed line at β = 1.841, vanishing carrier at β = 2.405.",
            **session.bind(session.get("em_drive")))
        _choice(columns[3], session, "em_side", "Drive is", SIDES,
                "Every ratio belongs to one drive below and one above the drive at which "
                "the carrier vanishes.", disabled=not ratio)


def _choice(host, session, name, label, options, text, **extra):
    host.selectbox(label, tuple(options), format_func=options.get, help=text,
                   **session.bind(name), **extra)
