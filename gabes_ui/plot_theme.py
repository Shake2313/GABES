"""Adapt Matplotlib figures for the active screen without styling exports."""
from contextlib import contextmanager
from copy import deepcopy
import sys

from gabes.plot_style import LINE_CYCLE, PALETTE, apply_gabes_plot_style
from . import theme


def _series_colors(t):
    """Match source colors, not artist positions: guides interrupt the cycle
    and Matplotlib creates separate artists for lines, points and legend keys.
    """
    from matplotlib.colors import to_hex

    # These are identifiers from existing figures. Only tokens reach the screen.
    sources = {
        "teal": (PALETTE["cyan"], PALETTE["teal"], "tab:blue", "tab:green", "green"),
        "burgundy": (PALETTE["rose"], PALETTE["warm"], "tab:orange", "tab:red",
                     "tab:brown", "#d64771", "#dc2626", "#d97706"),
        "cobalt": (PALETTE["blue"], PALETTE["violet"], "tab:purple", "crimson", "#9333ea"),
        "muted": (PALETTE["muted"], "gray", "black", "#47555a", "#94a3b8"),
        "line-strong": (PALETTE["border"],),
        "warn-ink": ("#8a5d21", (1., .75, .28)),
    }
    return {to_hex(source): t[role] for role, group in sources.items() for source in group}


def _series(axis, t, recolor=None):
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    colors = _series_colors(t)
    series = list(dict.fromkeys(to_hex(line.get_color()) for line in axis.lines))
    # The instrument overlay uses the complete six-entry plot cycle in two
    # groups (solid and dashed). Match markers, stems and keys within each.
    if series == [to_hex(c) for c in LINE_CYCLE[:len(series)]]:
        colors.update(zip(series, [t["teal"], t["burgundy"], t["cobalt"]] * 2))
    # A sampled gradient (e.g. a temperature sweep) needs more than three
    # distinct strokes. Keep its order and map each legend key to its curve.
    unknown = [source for source in series if source not in colors]
    if unknown:
        ramp = LinearSegmentedColormap.from_list("series", [t["cobalt"], t["teal"], t["burgundy"]])
        for i, source in enumerate(unknown):
            colors[source] = to_hex(ramp(i / (len(unknown) - 1) if len(unknown) > 1 else .5))

    colors.update({to_hex(source): shown for source, shown in (recolor or {}).items()})

    def tinted(rgba):
        return to_rgba(colors.get(to_hex(rgba), t["muted"]), alpha=rgba[3])

    artists = [*axis.lines, *axis.collections, *axis.patches]
    legend = axis.get_legend()
    if legend is not None:
        artists.extend(legend.legend_handles)
        legend.get_title().set_color(t["ink"])
    for artist in artists:
        if isinstance(artist, Line2D):
            artist.set_color(colors.get(to_hex(artist.get_color()), t["muted"]))
        elif isinstance(artist, Patch):
            artist.set_facecolor(tinted(artist.get_facecolor()))
            artist.set_edgecolor(tinted(artist.get_edgecolor()))
        elif isinstance(artist, (LineCollection, PathCollection, PolyCollection)):
            if artist.get_array() is None:
                artist.set_facecolor([tinted(c) for c in artist.get_facecolors()])
                artist.set_edgecolor([tinted(c) for c in artist.get_edgecolors()])


def _maps(axis, t):
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.colors import LinearSegmentedColormap

    # Include the colorbar's own mesh: deep copies lack live cmap callbacks.
    maps = [*axis.images, *(item for item in axis.collections if isinstance(item, QuadMesh))]
    if not maps:
        return
    axis.grid(False)
    for image in maps:
        if image.get_cmap().name == "viridis":
            image.set_cmap(LinearSegmentedColormap.from_list("sequential", theme.SEQUENTIAL))
            if image.colorbar is not None:
                image.colorbar.outline.set_edgecolor(t["line-strong"])
    for marker in axis.collections:
        if isinstance(marker, PathCollection):
            marker.set_edgecolor(t["surface"])
    for label in axis.texts:
        if label.get_bbox_patch() is None:
            label.set_bbox(dict(facecolor=t["surface"], edgecolor="none", alpha=.9, pad=1.5))


@contextmanager
def screen_figure(figure, moving=(), recolor=None):
    """Style only a temporary display copy under the caller's PLOT_LOCK.

    Clone movable artists with the figure so each points into the same copy.
    ``recolor`` maps a colour of the source figure to another screen colour than
    the palette gives, e.g. for a beam that has its colour on the SABES table.
    Never change process-wide style or leave a themed figure in a session cache.
    """
    display, overlay = deepcopy((figure, moving))
    try:
        t = theme.tokens()
        for axis in display.axes:
            _series(axis, t, recolor)
        apply_gabes_plot_style(display, palette=dict(
            surface=t["surface"], grid=t["line"], border=t["line-strong"],
            muted=t["ink-3"], ink=t["ink"]))
        for label in display.texts:
            label.set_color(t["ink"])
        for axis in display.axes:
            for label in axis.texts:
                label.set_color(t["ink-2"])
                if label.get_bbox_patch() is not None:
                    label.get_bbox_patch().set_facecolor(t["surface"])
            _maps(axis, t)
        yield display, overlay
    finally:
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            pyplot.close(display)
        else:
            display.clear()
