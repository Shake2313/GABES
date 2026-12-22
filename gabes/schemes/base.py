"""
Scheme plugin contract.

A Scheme owns its physics *and* its UI surface, so the front-end stays generic:
it reads `param_schema()` and renders only those controls (no fixed slider wall).

Contract
  param_schema()           -> [ParamSpec]   knobs; `recompute=False` ones never
                                             trigger a resolve (navigate-only).
  presets()                -> [Preset]       one-click coherent parameter sets.
  info()                   -> str | None     reference / about markdown.
  extra_views()            -> [ExtraView]    optional heavy on-demand panels.
  compute(params)          -> dict           heavy solve; uses ONLY recompute knobs
                                             so the UI can cache it.
  observables(raw, params,
               include_figures=True) -> dict  cheap; uses all knobs (incl. navigate)
                                             -> {"metrics":[...], "figure":fig,
                                                 "tables":[...], optionally
                                                 "comparison":{...},
                                                 "figure_views":[...],
                                                 "hero_count":1}.
                                             The optional comparison descriptor
                                             nominates a figure axis for experimental
                                             CSV overlays without adding uploaded data
                                             to the physics/cache parameters. Optional
                                             figure_views declare ordered, labelled
                                             figures for a swipe/arrow carousel; the
                                             first entry is the default view and shares
                                             the primary `figure` object. Every
                                             registered UI mode nominates its key
                                             metrics via the P4 readout contract (D5):
                                             `tier` ("hero"|"key"|"detail"),
                                             `kind` ("value"|"status"),
                                             `attach_to` (target metric label for a
                                             status chip), `evidence` (audit key), and
                                             `delta` (muted second line). The optional
                                             hero_count controls whether one or two
                                             are shown (default: two); the UI keeps
                                             an ordered fallback for legacy callers
                                             and routes `detail` metrics to overflow.
  headless_observables(raw, params) -> dict  metric/table path that skips figure
                                             generation when supported.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


class SchemeInputError(ValueError):
    """An invalid combination of inputs that can be corrected in the editor."""


@dataclass(frozen=True)
class ParamSpec:
    """One UI control. Numeric slider unless another control is requested."""
    name: str
    label: str
    group: str
    default: Any
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    step: Optional[float] = None
    unit: str = ""
    recompute: bool = True
    help: str = ""
    choices: Optional[tuple] = None
    advanced: bool = False        # render inside an "Advanced" expander
    endpoints: Optional[tuple] = None   # (left, right) caption under a slider
    hidden: bool = False          # keep in params/session state, but do not render
    control: str = "auto"         # auto / segmented / required_segmented / checkbox / derived_slider
    visible_if: Optional[dict] = None   # {param_name: allowed value(s)}
    applies_defaults: bool = False      # choosing a value applies the scheme's
                                        # recommended_defaults[value] set, and
                                        # replaces the standalone "Default" buttons
    advanced_group: str = ""            # optional heading inside Advanced
    choice_labels: Optional[dict] = None  # display labels keyed by stored choice
    format: Optional[str] = None   # optional numeric-slider display format
    # Retain saved conditional controls when the selector applies defaults.
    preserve_conditional_defaults: bool = False
    atom_menu: Optional[tuple] = None   # ((atom, isotope, stored choice,
                                        # {companion param: value}), …): render
                                        # as Atom + Isotope selectors


@dataclass(frozen=True)
class Preset:
    """A named set of parameter values applied to the sidebar in one click."""
    name: str
    values: dict
    help: str = ""
    icon: str = "⚡"


@dataclass
class ExtraView:
    """An optional heavy panel rendered behind a button (e.g. FWM full scan)."""
    key: str
    description: str
    compute: Callable[[dict], dict]      # heavy -> picklable dict (UI caches it)
    render: Callable[..., Any]          # render(data[, params]) -> Figure or inspection dataset
    param_keys: tuple[str, ...] = ()     # non-recompute inputs used by this view
    render_with_params: bool = False    # render(data, params) for cheap readout knobs
    # A scan over a fixed range can be independent of the main plot's cursor.
    compute_keys: tuple[str, ...] | None = None  # replaces the main scheme's recompute keys
    # Inspection datasets are approximate, with a separate exact point evaluator.
    inspect_point: Callable[[dict, float, float], dict] | None = None  # (params, x, y)
    sampling_version: str = ""  # Scope saved grids independently of the point solver.


def beam_conditions(title, *inputs, waist=None, diameter=None, extra=(),
                    summary_labels=None, **options):
    """One Beam descriptor. Keep each scheme's radius or diameter convention."""
    prefixes = dict(summary_labels or {})
    if waist and diameter:
        raise ValueError("A beam size must use one convention.")
    if waist or diameter:
        size = waist or diameter
        inputs += (size,)
        prefixes[size] = "w " if waist else "Ø "
    return dict(title=title, fields=inputs + extra, summary=inputs,
                summary_labels=prefixes, **options)


def detection_conditions(params, *, extra=(), readouts=()):
    """Summarize the external efficiency while preserving both measured factors."""
    efficiency_pct = params["after_cell_eff_pct"] * params["qe_pct"] / 100
    return dict(title="Detection", fields=("after_cell_eff_pct", "qe_pct", *extra, *readouts),
                summary_text=f"ηext {efficiency_pct:.4g} %")


class Scheme(ABC):
    name: str = ""
    cluster: str = ""
    title: str = ""
    caption: str = ""
    cache_version: str = "1"
    defaults_version: str = "1"
    # Cache observables() on (raw, all params) so a rerun that changes nothing
    # relevant (expander toggles, navigate-only knobs that don't move the
    # readout) reuses the built figure instead of rebuilding it. Observables are
    # pure and their return (metrics / figure / tables) is picklable.
    cache_observables: bool = True
    supports_headless_observables: bool = False
    model_comparison_parameter: str | None = None
    model_comparison_controls: tuple[str, ...] = ()
    workspace_inputs: tuple[str, ...] = ()

    def comparison_input_names(self, params: dict) -> tuple[str, ...]:
        """Physical editors beside a comparison, optionally varying with its axis."""
        return self.workspace_inputs

    def comparison_control_names(self, params: dict) -> tuple[str, ...]:
        return self.model_comparison_controls

    def atom_conditions(self, params: dict) -> dict:
        """Supported common Atom-popover fields and fixed model identity."""
        return {}

    def condition_groups(self, params: dict) -> tuple[dict, ...]:
        """Ordered presentation groups. Fields always refer to existing schema keys.

        Optional summary fields may include an inline editor. Advanced groups
        are sections of the common Advanced panel. Never change solver inputs
        or preset retention to control layout.
        """
        return ()

    def inline_condition_names(self, params: dict) -> tuple[str, ...]:
        """Direct-edit fields alongside the graph, rendered exactly once."""
        return self.comparison_input_names(params)

    def inactive_controls(self, params: dict) -> set[str]:
        """Exclude ineffective editors without losing their saved values."""
        return set()

    def condition_options(self, params: dict) -> dict:
        """Optional subset of choices for the current display context."""
        return {}

    def condition_selectors(self, params: dict) -> tuple[dict, ...]:
        """User-facing choices mapped onto existing persisted settings."""
        return ()

    def migrate_default_params(self, params: dict) -> dict:
        """Read a previously saved parameter snapshot before schema validation."""
        return params

    def default_import_disclosure(
        self, raw_params: dict, params: dict, *, version: int = 1
    ) -> dict | None:
        """Optional disclosure shown when importing a saved parameter snapshot."""
        return None

    def normalize_params(self, params: dict) -> dict:
        """Resolve declared dependent controls without changing solver inputs."""
        return params

    @abstractmethod
    def param_schema(self) -> list:
        ...

    def presets(self) -> list:
        return []

    def recommended_defaults(self, params: dict):
        """Labelled default slider presets for the current selection, as an
        ordered {button_label: {param_name: value}} dict — the UI renders one
        button per entry. None if the scheme offers no such defaults."""
        return None

    def info(self):
        return None

    def extra_views(self) -> list:
        return []

    def map_quantities(self, params, varied_key):
        """Observable keys with a direct display calculation for this scan."""
        return ()

    def map_native_x(self, params, *, varied_key, observable, current_raw=None):
        """Return supported display X samples, or None for arbitrary X."""
        return None

    def map_plane(self, params, *, varied_key, observable, x, y, current_raw=None):
        """Evaluate a display plane without changing the comparison or its rows.

        Inputs are increasing 1-D arrays in display X and physical parameter Y
        units. Return a real (len(y), len(x)) array with NaN for missing cells.
        Called in a worker with read-only inputs. No plotting or session state.
        """
        raise NotImplementedError

    def model_comparison(self, params, *, resolve_raw, current_raw=None, current_view=None):
        """Optional model-condition comparison, separate from experimental CSV alignment.

        The caller provides the normal cached solve and may supply the committed
        raw/view at `params`. Schemes define the observable, axes and diagnostics.
        """
        return None

    @abstractmethod
    def compute(self, params: dict) -> dict:
        ...

    @abstractmethod
    def observables(self, raw: dict, params: dict,
                    include_figures: bool = True) -> dict:
        ...

    def materialize_raw(self, raw, params):
        """Attach the current display-only parameters to a reusable solution."""
        return raw

    def preview_profile(self, params):
        """Optional display-only solver and supported inputs for this configuration."""
        return None

    def preview(self, params, **options):
        """Return a tagged spectrum. Precision callers keep using compute()."""
        from ..preview import compute_preview
        return compute_preview(self, params, **options)

    def headless_observables(self, raw: dict, params: dict) -> dict:
        """Metric/table readout without figures when a scheme implements it.

        Schemes opt in by accepting `include_figures=False` in observables().
        The fallback preserves the older contract for schemes that have not
        split metric/table readout from figure generation.
        """
        if self.supports_headless_observables:
            return self.observables(raw, params, include_figures=False)
        return self.observables(raw, params)

    # ---- helpers shared by the UI ----
    def recompute_keys(self):
        return tuple(s.name for s in self.param_schema()
                     if s.recompute and s.control != "derived_slider")

    def solve_param_keys(self, params):
        """Inputs consumed by the heavy solve for the selected configuration."""
        return self.recompute_keys()

    def defaults(self):
        # Derived slider rows display observables, never input parameters.
        return {s.name: s.default for s in self.param_schema()
                if s.control != "derived_slider"}
