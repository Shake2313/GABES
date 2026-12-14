"""Shared visual polish for GABES matplotlib figures."""

# GABES figure text mixes ASCII with superscript isotope labels, Greek symbols
# and units (⁸⁵Rb, Γ, µ, °C). Pin an explicit family stack on every figure this
# helper styles, so a process that changed the global rcParams cannot silently
# drop those glyphs — importing a lab script is enough to do that (the AutoOD
# GUI in `references/` sets `font.family = 'Malgun Gothic'`, which has no
# superscript digits, process-wide at import). Matplotlib falls through the list
# per glyph, so Korean-capable faces stay available for any Hangul text.
FONT_STACK = ("DejaVu Sans", "Segoe UI", "Malgun Gothic", "Arial", "sans-serif")

PALETTE = {
    "ink": "#0F172A",
    "muted": "#64748B",
    "border": "#DCE6EF",
    "grid": "#E6EDF5",
    "surface": "#FFFFFF",
    "cyan": "#0284C7",
    "blue": "#2563EB",
    "teal": "#0F766E",
    "warm": "#F97316",
    "rose": "#F43F5E",
    "violet": "#7C3AED",
}

LINE_CYCLE = [
    PALETTE["cyan"],
    PALETTE["rose"],
    PALETTE["teal"],
    PALETTE["warm"],
    PALETTE["violet"],
    PALETTE["blue"],
]

DEFAULT_LINE_COLORS = {
    "C0", "C1", "C2", "C3", "C4", "C5",
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown",
}


def apply_gabes_plot_style(target, *, palette=PALETTE):
    """Style a Figure or Axes, optionally using a display-specific palette."""
    from matplotlib.axes import Axes          # keep the import path lazy
    from matplotlib.figure import Figure
    from matplotlib.text import Text          # keep the import path lazy

    if isinstance(target, Figure):
        fig = target
        axes = list(target.axes)
    elif isinstance(target, Axes):
        fig = target.figure
        axes = [target]
    else:
        return target

    fig.patch.set_facecolor(palette["surface"])

    # Titles, labels, legends and annotations already exist; tick labels are
    # rebuilt at draw time, so those go through tick_params below.
    font_stack = list(FONT_STACK)
    for text in fig.findobj(Text):
        text.set_fontfamily(font_stack)

    for ax in axes:
        ax.set_facecolor(palette["surface"])
        ax.grid(True, color=palette["grid"], linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(palette["border"])
            ax.spines[side].set_linewidth(0.9)

        ax.tick_params(colors=palette["muted"], labelsize=9,
                       labelfontfamily=font_stack)
        ax.xaxis.label.set_color(palette["muted"])
        ax.yaxis.label.set_color(palette["muted"])
        ax.title.set_color(palette["ink"])
        ax.title.set_fontweight("semibold")

        for idx, line in enumerate(ax.get_lines()):
            color = line.get_color()
            if color in DEFAULT_LINE_COLORS:
                line.set_color(LINE_CYCLE[idx % len(LINE_CYCLE)])
            line.set_linewidth(max(line.get_linewidth(), 1.8))

        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor(palette["surface"])
            frame.set_edgecolor(palette["border"])
            frame.set_linewidth(0.8)
            for text in legend.get_texts():
                text.set_color(palette["ink"])

    return target
