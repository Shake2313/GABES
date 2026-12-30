"""The calculated light at a clicked point in or behind the cell.

Shown below the beam-profiler reading, which keeps its nominal mode. A coarse
picture comes first and is marked; the checked one takes its place. Atoms, light
and error estimates come from ``sabes.beam_picture``; this file only draws. There
is no choice of a method: the light in the cell decides it, and one sentence says
what was calculated.
"""
from io import BytesIO
import json

import numpy as np
import streamlit as st

from gabes.plot_style import PALETTE
from gabes_ui.format import display_number
from gabes_ui.plotcard import PLOT_LOCK, render_fig
from sabes import beam_picture as picture
from sabes.session_export import json_value

#: The picture shows this many second-moment radii to each side.
VIEW_RADII = 2.2
#: Samples of the cut through the beam without atoms.
CUT_POINTS = 401


@st.cache_resource(show_spinner=False, max_entries=8)
def _medium(key, _params):
    """One atomic table per condition; its knots are solved when first needed."""
    return picture.medium(_params)


@st.cache_resource(show_spinner=False, max_entries=12)
def _passage(table, light, provisional, _medium, _beams, _length):
    return picture.through_cell(_beams, _medium, _length, provisional=provisional)


def operating_gain(chain, params, *, key):
    """The whole-beam gain of the page; a clicked picture then reuses the same run."""
    table = picture.table_key(params)
    medium = _medium(table, params)

    def passage(beams, medium, length):
        light = picture.beams_key(beams, length)
        checked = _passage(table, light, False, medium, beams, length)
        st.session_state[key("calculated_beam_done")] = (table, light)
        return checked
    return picture.operating_gain(chain, params, passage, medium)


def render(layout, reading, chain, params, *, detection, calibration, key):
    """Calculated picture for a resolved click; nothing for other beams."""
    if not picture.shows(reading.link):
        return
    st.markdown("###### Calculated light")
    slot, busy = st.empty(), st.empty()
    try:
        table = picture.table_key(params)
        medium = _medium(table, params)
        beams, length = picture.entrance_beams(chain, params), picture.cell_length_m(params)
        light = picture.beams_key(beams, length)
        done = key("calculated_beam_done")

        def show(checked):
            with slot.container():
                _show(layout, reading, chain, params, medium, checked, detection=detection,
                      calibration=calibration, key=key)

        if st.session_state.get(done) != (table, light):
            new_atoms = not medium.table.values
            busy.caption("Calculating the atoms for this pump radius, temperature and detuning…"
                         if new_atoms else "Checking the calculation…")
            show(_passage(table, light, True, medium, beams, length))
        checked = _passage(table, light, False, medium, beams, length)
        show(checked)
        st.session_state[done] = (table, light)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        with slot.container():
            st.info(f"No calculated picture here: {error}.")
    finally:
        busy.empty()


def _show(layout, reading, chain, params, medium, checked, *, detection, calibration, key):
    link, fraction = reading.link, reading.fraction_along
    where = dict(detection=detection, calibration=calibration)
    beam, distance = picture.at_point(checked.value, layout, link, fraction, chain, **where)
    # Without atoms there is no conjugate, so it has nothing to be compared with.
    empty = None if link.beam == "conjugate" else picture.at_point(
        picture.without_atoms(chain, params), layout, link, fraction, chain, **where)[0]
    _draw(beam, empty)
    st.caption(picture.sentence(checked.record))
    st.markdown(_table(rows(link, beam, empty, distance, picture.gain_ratios(medium, checked))))
    if checked.record.status == picture.accuracy.PROVISIONAL:
        return

    def output():
        """Built on the click only: the same plane at the tolerance of an output."""
        exact = picture.for_output(medium, checked.value.entrance, checked.value.length_m)
        light, _ = picture.at_point(exact.value, layout, link, fraction, chain, **where)
        plane_id = getattr(getattr(reading, "plane", None), "plane_id", None)
        return export(light, picture.record(exact, medium, beam=light, link=link, distance_m=distance,
                                            plane_id=plane_id, nominal=empty))

    st.download_button("Download picture and record", output, file_name=f"sabes_beam_{link.beam}.npz",
                       mime="application/octet-stream", key=key("calculated_beam_export"),
                       help="Calculated again within 1 % when clicked, which takes a few seconds.")


def _length(value_m):
    size = abs(value_m)
    factor, unit = (1e3, "mm") if size >= 1e-3 else (1e6, "µm")
    return f"{display_number(value_m*factor)} {unit}"


def rows(link, beam, empty, distance_m, ratios):
    """(quantity, calculated, without atoms) at the clicked plane."""
    here, bare = beam.moments(), None if empty is None else empty.moments()

    def both(label, name):
        return label, _length(here[name]), "" if bare is None else _length(bare[name])
    place = "Behind the cell exit" if distance_m >= 0. else "In front of the cell exit"
    out = [(place, _length(abs(distance_m)), "")]
    out += [both(f"Second-moment radius {axis}", f"radius_{axis}_m") for axis in "xy"]
    if link.beam != "pump" and link.a in picture.COMMON_AXIS:
        out.append(both("Centre from the pump axis", "x_m"))
    if link.beam in ratios and distance_m >= 0.:
        out.append(("Gain, whole beam over plane wave", display_number(ratios[link.beam]), ""))
    return out


def _table(items):
    lines = ["| Quantity | Calculated | Without atoms |", "|---|---|---|"]
    return "\n".join(lines+["| "+" | ".join(item)+" |" for item in items])


def cut(beam, offsets_m):
    """Intensity along x through the chief ray, in W/m^2, at offsets from it."""
    if beam.field is None:
        return beam.intensity(beam.ray[0]+offsets_m, np.array([beam.ray[2]]))[2][0]
    x, y, light = beam.intensity()
    return np.interp(offsets_m, x-beam.ray[0], light[int(np.argmin(abs(y-beam.ray[2])))],
                     left=0., right=0.)


def _draw(beam, empty):
    """Picture and horizontal cut about the chief ray, both beams at equal power."""
    import matplotlib.pyplot as plt

    half = VIEW_RADII*max(light.moments()[name] for light in (beam, empty) if light is not None
                          for name in ("radius_x_m", "radius_y_m"))
    offsets = np.linspace(-half, half, CUT_POINTS)
    if beam.field is None:
        x, y, light = beam.intensity(beam.ray[0]+offsets[::2], beam.ray[2]+offsets[::2])
    else:
        x, y, light = beam.intensity()
        inside_x, inside_y = abs(x-beam.ray[0]) <= half, abs(y-beam.ray[2]) <= half
        x, y, light = x[inside_x], y[inside_y], light[np.ix_(inside_y, inside_x)]
    top = float(light.max())
    line = cut(beam, offsets)/top
    plain = None if empty is None else cut(empty, offsets)*beam.power_w/empty.power_w/top
    with PLOT_LOCK:
        figure, (image, profile) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
        try:
            image.pcolormesh((x-beam.ray[0])*1e3, (y-beam.ray[2])*1e3, light/top, shading="gouraud",
                             cmap="viridis", vmin=0., vmax=1., rasterized=True)
            image.set(xlabel="x from the beam axis (mm)", ylabel="y (mm)", aspect="equal",
                      xlim=(-half*1e3, half*1e3), ylim=(-half*1e3, half*1e3))
            profile.plot(offsets*1e3, line, color=PALETTE["cyan"], label="Calculated")
            if plain is not None:
                profile.plot(offsets*1e3, plain, color=PALETTE["muted"], linestyle="--",
                             label="Without atoms, equal power")
                profile.legend(fontsize=8, loc="upper center", ncols=2, frameon=False)
            profile.set(xlabel="x from the beam axis (mm)", ylabel="Relative intensity",
                        xlim=(-half*1e3, half*1e3))
            profile.set_ylim(0., 1.25*max(1., 0. if plain is None else float(plain.max())))
            render_fig(figure)
        except BaseException:
            plt.close(figure)
            raise


def export(beam, note):
    """npz: the picture on its own samples and the record as strict JSON."""
    x, y, light = beam.intensity()
    stream = BytesIO()
    np.savez_compressed(stream, x_m=x, y_m=y, intensity_w_m2=light, record_json=np.array(
        json.dumps(json_value(note), ensure_ascii=False, allow_nan=False, indent=1)))
    return stream.getvalue()
