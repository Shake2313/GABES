"""
Draw a layout: optics as glyphs, beams as strokes carrying live power.

Presentation lives here and nowhere else. `Node` knows what a thing *is* and
which parameters it owns; how it looks is this module's business, so the physics
model never accumulates styling.

Two conventions worth stating out loud, because both are places a drawing can
quietly lie:

  Beam thickness is NOT to scale. A 530 um beam on a metre of table is 0.05 % of
  the width -- drawn honestly it would be invisible. Thickness encodes *power*,
  logarithmically. This internal drawing convention is not a physical scale.

  Colour follows the setup drawings themselves: orange for the high-power pump,
  red for the seed and the probe it becomes, blue for the conjugate. Reusing the
  lab's own key means nobody has to translate.

Detail-modelled optics are drawn saturated; incomplete component models are
muted and labelled with *. Partial transmission or geometry support can still
exist. Clicking follows `Node.clickable`, independently of this status.
"""
import math

from gabes_ui.format import display_number

from .components import canvas as canvas_module
from sabes.layout.table import (BEAM_COMMON, BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP,
                    BEAM_REFERENCE, BEAM_SEED)

# --- palette -------------------------------------------------------------
# The SVG resolves these variables in the iframe on every render. Beam keys
# are fixed to the laboratory drawing and stay independent of the UI theme.
TABLE_BG = "var(--g-surface)"
GRID_COLOR = "var(--g-line)"
INK = "var(--g-ink-3)"
MUTED_INK = "var(--g-muted)"

BEAM_STYLE = {
    BEAM_COMMON: {"stroke": "#E8873A", "dash": None},
    BEAM_PUMP: {"stroke": "#E8873A", "dash": None},
    BEAM_SEED: {"stroke": "#D9534F", "dash": "7 5"},
    BEAM_PROBE: {"stroke": "#D9534F", "dash": None},
    BEAM_CONJUGATE: {"stroke": "#3B82F6", "dash": None},
    BEAM_REFERENCE: {"stroke": "#F0A868", "dash": "3 4"},
}

FIBRE_COLOR = "var(--g-accent)"

# --- beam thickness ------------------------------------------------------
#: Power that maps to `WIDTH_AT_REF`, and pixels gained per decade above it.
#: Chosen so a microwatt seed stays visible and a watt of pump reads as heavy
#: without swamping the optics it passes through.
WIDTH_REF_W = 1e-6
WIDTH_AT_REF = 2.6
WIDTH_PER_DECADE = 1.25
WIDTH_MIN = 1.4
WIDTH_MAX = 10.0


def beam_width(power_w):
    """Stroke width for an optical power. Logarithmic, and not a beam size."""
    power = max(float(power_w), 1e-18)
    width = WIDTH_AT_REF + WIDTH_PER_DECADE * math.log10(power / WIDTH_REF_W)
    return min(max(width, WIDTH_MIN), WIDTH_MAX)


# --- glyphs --------------------------------------------------------------
def glyph_for(node):
    """Which glyph draws a node.

    Matched on the id's own vocabulary rather than a per-node styling field, so
    adding an optic to the layout does not require touching the renderer, and a
    node that matches nothing still draws as a plain box.
    """
    node_id, kind = node.id, node.kind
    if node_id.startswith("flip_"):
        return "flip"
    if node_id.startswith("prism"):
        return "prism"
    if kind == "mirror" or node_id.startswith("m_"):
        return "mirror"
    if node_id.startswith("dm_"):
        return "dmirror"
    if node_id.startswith("pbs") or node_id == "bs_sql":
        return "cube"
    if node_id.startswith(("hwp", "qwp")):
        return "waveplate"
    if node_id.startswith("etalon"):
        return "etalon"
    if node_id.startswith("iris"):
        return "iris"
    if node_id.startswith(("gt", "pol")):
        return "polarizer"
    if node_id.startswith("oi_"):
        return "isolator"
    if kind == "cell":
        return "cell"
    if kind == "fiber":
        return "collimator"
    if kind == "detector":
        return "detector"
    if kind == "source":
        return "box"
    if node.shape == "circle":
        return "lens"
    return "box"


def _parts_for(glyph, node, active):
    """Sub-primitives inside a node's clickable group."""
    ink = INK if active else MUTED_INK
    half_w, half_h = node.w / 2.0, node.h / 2.0
    if glyph == "cube":
        return [{"kind": "line", "x1": -half_w, "y1": -half_h,
                 "x2": half_w, "y2": half_h, "stroke": ink,
                 "stroke_width": 1.3}]
    if glyph == "waveplate":
        return [{"kind": "line", "x1": -half_w + 2, "y1": dy - 2,
                 "x2": half_w - 2, "y2": dy + 2,
                 "stroke": ink, "stroke_width": 0.9}
                for dy in (-half_h * 0.35, half_h * 0.35)]
    if glyph == "etalon":
        return [{"kind": "line", "x1": dx, "y1": -half_h, "x2": dx,
                 "y2": half_h, "stroke": ink, "stroke_width": 1.1}
                for dx in (-half_w * 0.45, half_w * 0.45)]
    if glyph == "iris":
        return [{"kind": "circle", "r": max(node.w * 0.22, 2.0),
                 "fill": TABLE_BG, "stroke": ink, "stroke_width": 1.1}]
    if glyph == "polarizer":
        return [{"kind": "line", "x1": -half_w * 0.5, "y1": dy,
                 "x2": half_w * 0.5, "y2": dy, "stroke": ink,
                 "stroke_width": 0.8}
                for dy in (-half_h * 0.4, 0.0, half_h * 0.4)]
    if glyph == "isolator":
        return [{"kind": "line", "x1": a, "y1": b, "x2": c, "y2": d,
                 "stroke": ink, "stroke_width": 1.3}
                for a, b, c, d in ((-5, 0, 5, 0), (1, -4, 5, 0), (1, 4, 5, 0))]
    if glyph == "cell":
        return [{"kind": "line", "x1": dx, "y1": -half_h + 3,
                 "x2": dx, "y2": half_h - 3,
                 "stroke": "var(--g-warn-ink)", "stroke_width": 1.3}
                for dx in ((-node.inner_w / 2, node.inner_w / 2) if node.inner_w
                           else (-half_w + 7, half_w - 7))]
    if glyph == "prism":            # right-angle prism behind its reflecting face
        return [{"kind": "path", "d": f"M{-half_w} 0L{half_w} 0L0 {half_w}Z",
                 "fill": "var(--g-accent-soft)", "stroke": ink, "stroke_width": 1.2}]
    if glyph == "detector":
        levels = (-node.h / 4, node.h / 4) if node.id == "bpd" else (0,)
        return [{"kind": "rect", "dx": -half_w + 3, "dy": dy,
                 "w": 6, "h": 13, "fill": "var(--g-accent-ink)", "rx": 1}
                for dy in levels]
    if glyph == "collimator":
        return [{"kind": "line", "x1": -half_w + 5, "y1": dy,
                 "x2": half_w - 5, "y2": dy, "stroke": ink,
                 "stroke_width": 1.0}
                for dy in (-half_h * 0.45, half_h * 0.45)]
    if glyph == "dmirror":
        return [{"kind": "line", "x1": -node.w / 2, "y1": 0,
                 "x2": half_w, "y2": 0, "stroke": "var(--g-accent-ink)",
                 "stroke_width": 1.7}]
    return []


_FILL = {
    "waveplate": "var(--g-accent-soft)", "lens": "var(--g-accent-soft)",
    "polarizer": "var(--g-accent-soft)", "etalon": "var(--g-rail)",
    "iris": "var(--g-line)", "mirror": "var(--g-line)", "dmirror": "var(--g-line)",
    "cell": "var(--g-warn-bg)", "isolator": TABLE_BG,
    "prism": "var(--g-accent-soft)", "flip": TABLE_BG,
}
#: Transmitting optics show the beam inside them.
_CLEAR = {"cube": 0.55, "cell": 0.55, "lens": 0.7, "waveplate": 0.8, "flip": 0.0}


def node_shape(node, *, selected=False):
    """One optic as a canvas shape, glyph and styling included."""
    glyph = glyph_for(node)
    # Two different questions: how prominent it looks, and whether it opens.
    detailed = not node.component_model_pending
    fill = _FILL.get(glyph, "var(--g-fill-soft)")
    stroke = INK if detailed else MUTED_INK
    w, h = (10.0, 34.0) if glyph == "lens" else (node.w, node.h)
    radians = math.radians(node.angle)
    extent_y = abs(w * math.sin(radians)) + abs(h * math.cos(radians))
    common = dict(
        label=node.display_label or None,
        title=(node.note or node.label or node.id) + (
            "" if detailed else "  (* detailed component model not yet implemented)"),
        fill=fill,
        stroke="var(--g-accent)" if selected else stroke,
        stroke_width=2.6 if selected else 1.4,
        clickable=node.clickable,
        label_dy=(-extent_y / 2 - 10 if node.label_dy is None else node.label_dy),
    )
    if glyph == "lens":
        shape = canvas_module.rect(node.id, node.x, node.y, w, h,
                                   angle=node.angle, **common)
        shape.update(kind="ellipse", rx=w / 2, ry=h / 2)
    elif node.shape == "circle":
        shape = canvas_module.circle(node.id, node.x, node.y,
                                     max(node.w, node.h) / 2.0, **common)
    else:
        shape = canvas_module.rect(node.id, node.x, node.y, node.w, node.h,
                                   angle=node.angle, **common)
    shape["parts"] = _parts_for(glyph, node, detailed)
    shape["angle"] = node.angle
    if glyph in _CLEAR:
        shape["fill_opacity"] = _CLEAR[glyph]
    if glyph == "flip":             # out of the beam unless SQL is measured
        shape["dash"] = "4 3"
    if node.face_shift:
        shape["x"] += node.face_shift * math.cos(radians)
        shape["y"] += node.face_shift * math.sin(radians)
    shape["label_dx"] = node.label_dx
    shape["label_anchor"] = node.label_anchor
    if not detailed:
        shape["opacity"] = 0.8
    return shape


# --- assembly ------------------------------------------------------------
def _link_power(chain, link, twin_states, resolve):
    """Power drawn on a link. Twin links show the cell-exit power times the optics
    passed (at mid-link), or nothing where only a route total is known (DAG XP)."""
    state = resolve(chain, link, twin_states)
    if state is None:
        return None
    if link.beam in ("probe", "conjugate") and twin_states and link.beam in twin_states:
        from sabes.layout.probe import link_power_record

        return link_power_record(link, 0.5, state, twin_states=twin_states).power_w
    return state.total_power_w


def focus_text(focus):
    """What a focus marker and the lens panel say about one focus."""
    return (f"{display_number(focus.distance_m*1e3)} mm behind the lens, "
            f"1/e² radius {display_number(focus.radius_m*1e6)} µm")


def focus_shape(focus):
    """A small open ring on the beam. It names itself on hover and takes no click."""
    x, y = focus.drawn_at
    return canvas_module.circle(
        f"focus_{focus.lens}", x, y, 4.0, title=f"{focus.beam} focus: {focus_text(focus)}",
        fill=TABLE_BG, stroke=INK, stroke_width=1.6, clickable=False)


def build_spec(layout, chain, *, selected=None, probe=None, twin_states=None, foci=()):
    """A canvas spec for one layout, with beam widths from the live chain.

    ``foci`` are the entries of ``sabes.beam_route.focus_markers``; those without a
    place on the drawing are skipped here and explained in the lens panel.

    Beams are drawn first so optics sit on top of them. A single clean stroke
    keeps closely spaced routes distinct without adding glow or extra width.
    """
    from sabes.layout.probe import resolve_link_beam

    shapes = []
    # Reference routes are alternatives. Keep the normal FWM colour legible on
    # collection segments shared with SQL; probing still uses Layout.links order.
    drawing_links = sorted(layout.links, key=lambda link: link.beam != BEAM_REFERENCE)
    for link in drawing_links:
        style = BEAM_STYLE.get(link.beam, BEAM_STYLE[BEAM_COMMON])
        power = _link_power(chain, link, twin_states, resolve_link_beam)
        width = beam_width(power) if power is not None else WIDTH_MIN
        points = layout.points(link)
        if link.guided:
            shapes.append(canvas_module.beam(
                points, stroke=FIBRE_COLOR, width=WIDTH_MIN))
            continue
        shapes.append(canvas_module.beam(
            points, stroke=style["stroke"], width=width, dash=style["dash"],
            opacity=(0.6 if link.beam == BEAM_REFERENCE else 1.0)
            if power is not None else 0.45))

    for node in layout.nodes:
        if node.kind != "plane":
            shapes.append(node_shape(node, selected=(node.id == selected)))
    shapes.extend(focus_shape(focus) for focus in foci if focus.drawn_at is not None)

    spec = canvas_module.make_spec(
        shapes, width=layout.width, height=layout.height,
        background=TABLE_BG, probe=probe)
    spec["grid"] = 24.0
    if layout.display_grid is not None:
        pitch, x, y = layout.display_grid
        spec.update(grid=pitch, grid_origin=[x, y])
    spec["grid_color"] = GRID_COLOR
    return spec


def legend_rows(layout=None):
    """(swatch colour, dashed, label) for the line under the drawing.

    With a layout, only what that drawing shows."""
    rows = (((BEAM_COMMON, BEAM_PUMP), False, "pump"),
            ((BEAM_SEED,), True, "seed"),
            ((BEAM_PROBE,), False, "probe"),
            ((BEAM_CONJUGATE,), False, "conjugate"),
            ((BEAM_REFERENCE,), True, "SAS / SQL reference"))
    links = () if layout is None else layout.links
    light = {link.beam for link in links if not link.guided}
    shown = [(BEAM_STYLE[beams[-1]]["stroke"], dashed, name) for beams, dashed, name in rows
             if layout is None or light.intersection(beams)]
    if layout is None or any(link.guided for link in links):
        shown.append((FIBRE_COLOR, False, "fibre"))
    return tuple(shown)
