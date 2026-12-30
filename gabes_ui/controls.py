"""Control rail — the knobs a scheme declares, rendered generically.

The front-end knows no physics: it reads `param_schema()` and renders one
control per `ParamSpec`. Numeric knobs are ScrubFields (drag, type or step;
`gabes_ui.scrub`), everything else is the matching Streamlit widget.

Session state holds one entry per knob under `skey(scheme, name)`, which is
what presets, default sets and `visible_if` read and write.
"""
from html import escape
import math

import streamlit as st

from gabes_ui.format import display_number, slider_format
from gabes_ui.parameters import integer_input
from gabes_ui.scrub import scrub_field
from gabes_ui.readout import caption_html

ADVANCED_FOLD = 6     # an advanced-only group longer than this starts folded


def skey(scheme_name, pname):
    return f"{scheme_name}__{pname}"


def current_params(scheme_name, scheme_obj):
    """Live value of every param knob from session_state, falling back to defaults."""
    return scheme_obj.normalize_params({
        sp.name: (_required_selection(scheme_name, sp)
                  if sp.control == "required_segmented" else
                  st.session_state.get(skey(scheme_name, sp.name), sp.default))
        for sp in scheme_obj.param_schema()
        if sp.control != "derived_slider"
    })


def _required_selection(scheme_name, sp):
    """Keep a mode selected, including after Streamlit's deselect event."""
    key = skey(scheme_name, sp.name)
    last_key = skey(scheme_name, f"_{sp.name}_last_valid")
    options = tuple(sp.choices or ())
    if not options:
        raise ValueError("required_segmented needs at least one choice")
    value = st.session_state.get(key)
    if value not in options:
        previous = st.session_state.get(last_key)
        value = (previous if previous in options else
                 sp.default if sp.default in options else options[0])
        st.session_state[key] = value
    st.session_state[last_key] = value
    return value


def render_group_header(container, group):
    container.markdown(
        f"<div class='gabes-group-header'>{escape(group)}</div>",
        unsafe_allow_html=True,
    )


def apply_recommended_defaults(scheme_name, scheme_obj, selector):
    """Apply the selected recommendation, retaining opted-in saved controls."""
    cur = current_params(scheme_name, scheme_obj)
    selection = cur.get(selector.name)
    sets = scheme_obj.recommended_defaults(cur) or {}
    defaults = sets.get(selection) or sets.get(cur.get("mode")) or {}
    preserved = ({sp.name for sp in scheme_obj.param_schema()
                  if sp.hidden or sp.visible_if}
                 if selector.preserve_conditional_defaults else set())
    for name, value in defaults.items():
        if name not in preserved:
            st.session_state[skey(scheme_name, name)] = value


def apply_default_set(scheme_name, scheme_obj, label):
    """Write one named recommended_defaults set into session state."""
    cur = current_params(scheme_name, scheme_obj)
    sets = scheme_obj.recommended_defaults(cur) or {}
    for k, v in (sets.get(label) or {}).items():
        st.session_state[skey(scheme_name, k)] = v


def _control_label(container, label, help_):
    """Make optional help part of the label, without adding a separate icon."""
    if help_:
        markup = (f"<details class='gabes-knob-label'><summary "
                  f"aria-label='{escape('Help for ' + label, quote=True)}'>{escape(label)}</summary>"
                  f"<div class='gabes-control-help'>{escape(help_)}</div></details>")
    else:
        markup = f"<div class='gabes-knob-label'>{escape(label)}</div>"
    container.markdown(markup, unsafe_allow_html=True)


def selected_atom_row(rows, value, parameter_value):
    """Resolve the atom/isotope row, including shared stored values for natural and custom Rb."""
    return next((row for row in rows if row[2] == value
                 and all(parameter_value(name) == v for name, v in row[3].items())),
                next((row for row in rows if row[2] == value), rows[0]))


def _render_atom_menu(container, scheme_name, sp, scheme_obj=None):
    """Atom and Isotope selectors for one stored choice (`ParamSpec.atom_menu`).

    Each menu row is (atom, isotope, stored value, companion values). The row
    whose value and companions match session state is shown; choosing an atom
    or isotope writes its row back, so solves, presets and saved settings keep
    the stored parameter contract. The Isotope selector appears only when the
    atom has more than one row; a single atom is shown, disabled.
    """
    rows = sp.atom_menu
    key = skey(scheme_name, sp.name)
    defaults = scheme_obj.defaults() if scheme_obj is not None else {}

    def state(name):
        return st.session_state.get(skey(scheme_name, name), defaults.get(name))

    value = st.session_state.get(key, sp.default)
    current = selected_atom_row(rows, value, state)

    def write(row):
        st.session_state[key] = row[2]
        for name, v in row[3].items():
            st.session_state[skey(scheme_name, name)] = v

    atoms = tuple(dict.fromkeys(row[0] for row in rows))
    atom_key = skey(scheme_name, f"_{sp.name}_atom")
    st.session_state[atom_key] = current[0]
    _control_label(container, "Atom", "Element; its isotopes, if more than one, follow.")
    container.selectbox(
        "Atom", atoms, key=atom_key, label_visibility="collapsed",
        disabled=len(atoms) == 1,
        on_change=lambda: write(next(
            row for row in rows if row[0] == st.session_state[atom_key])))

    isotopes = [row for row in rows if row[0] == current[0]]
    if len(isotopes) > 1:
        isotope_key = skey(scheme_name, f"_{sp.name}_isotope")
        st.session_state[isotope_key] = current[1]
        _control_label(container, "Isotope", sp.help or None)
        container.selectbox(
            "Isotope", [row[1] for row in isotopes], key=isotope_key,
            label_visibility="collapsed",
            on_change=lambda: write(next(
                row for row in isotopes if row[1] == st.session_state[isotope_key])))
    return st.session_state.get(key, sp.default)


def render_param(container, scheme_name, sp, scheme_obj=None):
    if getattr(sp, "atom_menu", None):
        return _render_atom_menu(container, scheme_name, sp, scheme_obj)
    control = getattr(sp, "control", "auto")
    if control == "required_segmented":
        _required_selection(scheme_name, sp)
    key = skey(scheme_name, sp.name)
    help_ = sp.help or None
    has_state = key in st.session_state
    current = st.session_state.get(key, sp.default)
    choice_labels = getattr(sp, "choice_labels", None) or {}
    choice_kwargs = (
        {"format_func": lambda value: choice_labels.get(value, str(value))}
        if choice_labels else {}
    )
    on_change = None
    if getattr(sp, "applies_defaults", False) and scheme_obj is not None:
        on_change = lambda: apply_recommended_defaults(scheme_name, scheme_obj, sp)
    # A ScrubField shows its unit beside the value; the other widgets have
    # nowhere to put it, so they keep it in the label.
    label = sp.label + (f"  [{sp.unit}]" if sp.unit else "")
    if control == "checkbox":
        if has_state:
            return container.checkbox(label, key=key, help=help_,
                                      on_change=on_change)
        return container.checkbox(label, value=bool(current), key=key,
                                  help=help_, on_change=on_change)
    if control in ("segmented", "required_segmented"):
        options = list(sp.choices or ())
        if control == "required_segmented":
            original_on_change = on_change

            def keep_selection():
                selected = st.session_state.get(key)
                _required_selection(scheme_name, sp)
                # Clearing the selected toggle restores it without reapplying
                # a regime's defaults or altering the user's other controls.
                if selected in options and original_on_change is not None:
                    original_on_change()

            on_change = keep_selection
        _control_label(container, label, help_)
        choice_kwargs["label_visibility"] = "collapsed"
        if hasattr(container, "segmented_control"):
            try:
                return container.segmented_control(label, options, key=key,
                                                   on_change=on_change,
                                                   **choice_kwargs)
            except TypeError:
                pass
        if has_state:
            return container.radio(label, options, key=key, horizontal=True,
                                   on_change=on_change, **choice_kwargs)
        idx = options.index(current) if current in options else 0
        return container.radio(label, options, key=key, horizontal=True, index=idx,
                               on_change=on_change, **choice_kwargs)
    if sp.choices is not None:
        options = list(sp.choices)
        if has_state and current not in options and scheme_obj is not None:
            # Apply the same retired-choice migration used by saved settings.
            migrated = scheme_obj.normalize_params({sp.name: current}).get(sp.name)
            if migrated in options:
                st.session_state[key] = migrated
        _control_label(container, label, help_)
        choice_kwargs["label_visibility"] = "collapsed"
        if has_state:
            return container.selectbox(label, options, key=key,
                                       on_change=on_change, **choice_kwargs)
        idx = options.index(current) if current in options else 0
        return container.selectbox(label, options, index=idx, key=key,
                                   on_change=on_change, **choice_kwargs)
    return scrub_field(
        container, key=key, label=sp.label, value=current, vmin=sp.vmin,
        vmax=sp.vmax, step=sp.step, unit=sp.unit, default=sp.default,
        fmt=slider_format(sp), help=help_,
        endpoints=getattr(sp, "endpoints", None),
        live=not getattr(sp, "recompute", True),
        preview_key=key if scheme_name == "fwm" and sp.name == "tpd" else None,
        integer=integer_input(sp), on_change=on_change,
        coordinate=getattr(scheme_obj, "control_coordinates", {}).get(sp.name),
        named_inputs=getattr(scheme_obj, "named_inputs", {}).get(sp.name),
    )


def param_visible(scheme_name, sp, overrides=None):
    if getattr(sp, "hidden", False):
        return False
    cond = getattr(sp, "visible_if", None)
    if not cond:
        return True
    for pname, allowed in cond.items():
        cur = (overrides[pname] if overrides and pname in overrides
               else st.session_state.get(skey(scheme_name, pname)))
        if isinstance(allowed, (set, tuple, list)):
            if cur not in allowed:
                return False
        elif cur != allowed:
            return False
    return True


def render_rail(container, scheme, specs, skip=(), derived_slots=None):
    """Grouped knobs. Returns the full parameter dict.

    "Show advanced" reveals advanced knobs inside the group they belong to (a
    pump waist next to the pump power); advanced-only groups follow, folded
    when long.
    """
    derived_slots = {} if derived_slots is None else derived_slots
    # Normalize before visible_if is evaluated, even if an older session left
    # a cleared selector behind. Otherwise dependent controls can disappear.
    for sp in specs:
        if sp.control == "required_segmented":
            _required_selection(scheme.name, sp)

    def render_control(box, sp):
        if sp.control == "derived_slider":
            # Reserve the schema's position before solving. Fill it from this
            # rerun's observables, without collecting a parameter or stale state.
            derived_slots[sp.name] = (sp, box.empty(), scheme.name)
        else:
            params[sp.name] = render_param(box, scheme.name, sp, scheme)

    visible = [sp for sp in specs
               if param_visible(scheme.name, sp)
               and not any(sp is other for other in skip)]
    params = {}
    group_order = []
    for sp in visible:
        if not sp.advanced and sp.group not in group_order:
            group_order.append(sp.group)
    advanced = [sp for sp in visible if sp.advanced]
    advanced_by_group = {}
    for sp in advanced:
        advanced_by_group.setdefault(
            getattr(sp, "advanced_group", "") or sp.group, []).append(sp)
    advanced_key = skey(scheme.name, "_show_advanced")
    show_advanced = bool(st.session_state.get(advanced_key, False))

    for group in group_order:
        render_group_header(container, group)
        for sp in visible:
            if sp.group == group and not sp.advanced:
                render_control(container, sp)
        if show_advanced:
            for sp in advanced_by_group.pop(group, []):
                render_control(container, sp)

    if advanced:
        def _toggle_advanced(k=advanced_key):
            st.session_state[k] = not st.session_state.get(k, False)

        container.button(
            "Hide advanced" if show_advanced else f"Show advanced · {len(advanced)}",
            key=skey(scheme.name, "_advanced_toggle"), on_click=_toggle_advanced,
            type="tertiary", icon=":material/tune:")
        if show_advanced:
            for group, group_specs in advanced_by_group.items():
                if len(group_specs) > ADVANCED_FOLD:
                    box = container.expander(f"{group} · {len(group_specs)}")
                else:
                    render_group_header(container, group)
                    box = container
                for sp in group_specs:
                    render_control(box, sp)

    for sp in specs:
        if sp.control != "derived_slider" and sp.name not in params:
            params[sp.name] = st.session_state.get(
                skey(scheme.name, sp.name), sp.default)
    return scheme.normalize_params(params)


def render_derived_params(derived_slots, readouts):
    """Fill read-only value rows from the current observable descriptor.

    Values use each ParamSpec's display unit. Missing/non-finite values stay
    unavailable. These display values are never
    copied into parameters or solve keys.
    """
    for name, (sp, slot, scheme_name) in derived_slots.items():
        item = readouts.get(name) or {}
        value = item.get("value")
        status = item.get("status") or ""
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float("nan")
        available = math.isfinite(value)
        label = caption_html(sp.label)
        note = " ".join(dict.fromkeys(text for text in (sp.help, status if available else "") if text))
        number = display_number(value) if available else "Unavailable"
        unit = f"<span class='g-derived-unit'>{escape(sp.unit)}</span>" if available and sp.unit else ""
        with slot.container():
            values = (f"<span class='g-derived-label'>{label}</span>"
                      f"<span class='g-derived-value'>{escape(number)}{unit}</span>")
            if note:
                markup = (f"<details class='g-derived-help'><summary class='g-derived'>{values}</summary>"
                          f"<div class='gabes-control-help'>{escape(note)}</div></details>")
            else:
                markup = f"<div class='g-derived' role='group' aria-label='{escape(sp.label, quote=True)}'>{values}</div>"
            st.markdown(markup, unsafe_allow_html=True)
            if not available and status:
                st.caption(status)
