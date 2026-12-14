"""Shared main-panel editors using canonical parameters and unit-aware entry."""
from contextlib import nullcontext
from dataclasses import replace
import math

import streamlit as st

from gabes_ui.controls import current_params, param_visible, render_param, selected_atom_row, skey
from gabes_ui.format import atom_label, display_number
from gabes_ui.parameters import integer_input
from gabes_ui.units import display_text, parse_entry


def _field_value(spec, draft):
    if spec.control == "checkbox":
        return bool(draft)
    if spec.choices is not None:
        if draft not in spec.choices:
            raise ValueError(f"Select a valid {spec.label}.")
        return draft
    value, error = parse_entry(str(draft), spec.unit)
    if error or not math.isfinite(value):
        raise ValueError(f"{spec.label}: {error or 'enter a finite number'}.")
    if spec.vmin is not None and value < spec.vmin:
        raise ValueError(f"{spec.label}: minimum {spec.vmin:g} {spec.unit}.".replace(" .", "."))
    if spec.vmax is not None and value > spec.vmax:
        raise ValueError(f"{spec.label}: maximum {spec.vmax:g} {spec.unit}.".replace(" .", "."))
    if integer_input(spec):
        if not value.is_integer():
            raise ValueError(f"{spec.label}: enter a whole number.")
        return int(value)
    return value


def _write(scheme_name, changes):
    for name, value in changes.items():
        st.session_state[skey(scheme_name, name)] = value


def _commit_draft(key, committed):
    saved = st.session_state.get(key + "-draft", {})
    st.session_state[key + "-draft"] = dict(saved, source=committed)


def _active_draft_key(key):
    revision = st.session_state.get(key + "-draft", {}).get("revision", 0)
    return f"{key}-refresh-{revision}" if revision else key


def _apply_fields(scheme_name, fields, error_key):
    # A late browser event from before a preset import must not overwrite it.
    if any(widget_key != _active_draft_key(key) for _, widget_key, key in fields):
        return
    try:
        changes = {sp.name: _field_value(sp, st.session_state[widget_key])
                   for sp, widget_key, key in fields}
    except ValueError as exc:
        st.session_state[error_key] = str(exc)
        return
    _write(scheme_name, changes)
    for spec, widget_key, key in fields:
        _commit_draft(key, changes[spec.name])
    st.session_state.pop(error_key, None)


def _draft(key, committed, display):
    # User edits keep their HTML control and exact draft, including invalid text.
    # External changes (presets or atom/isotope changes) start a fresh control
    # with an explicit default, rather than mixing a default and a state update.
    state_key = key + "-draft"
    saved = st.session_state.get(state_key, {
        "source": st.session_state.get(key + "-source", committed), "revision": 0})
    if saved["source"] != committed:
        saved = dict(source=committed, revision=saved["revision"] + 1)
        st.session_state.pop(key + "-error", None)
    st.session_state[state_key] = saved
    widget_key = _active_draft_key(key)
    return widget_key, st.session_state.get(widget_key, display)


def _numeric_label(sp):
    return f"{sp.label} ({sp.unit})" if sp.unit else sp.label


def _input(scheme_name, sp, current, key, *, label=None):
    rendered = (display_text(current, None)
                if sp.control != "checkbox" and sp.choices is None else current)
    widget_key, draft = _draft(key, current, rendered)
    options = dict(on_change=_apply_fields,
                   args=(scheme_name, [(sp, widget_key, key)], key+"-error"))
    if sp.control == "checkbox":
        st.checkbox(label or sp.label, value=bool(draft), key=widget_key, help=sp.help or None, **options)
    elif sp.choices is not None:
        choices = tuple(sp.choices)
        st.selectbox(label or sp.label, choices, index=choices.index(draft),
                     key=widget_key, help=sp.help or None,
                     format_func=lambda value: (sp.choice_labels or {}).get(value, value), **options)
    else:
        st.text_input(label or _numeric_label(sp), value=draft, key=widget_key,
                      help=sp.help or None, **options)
    error = st.session_state.get(key+"-error")
    if error:
        st.error(error)


def _apply_atom(scheme_name, rows, current, atom_key, field="species", draft_key=None):
    if draft_key and atom_key != _active_draft_key(draft_key):
        return
    if current and current[0] == st.session_state[atom_key]:
        return
    row = next(r for r in rows if r[0] == st.session_state[atom_key])
    _write(scheme_name, {field: row[2], **row[3]})
    if draft_key:
        _commit_draft(draft_key, row[0])


def _apply_isotope(scheme_name, rows, iso_key, field="species", draft_key=None):
    if draft_key and iso_key != _active_draft_key(draft_key):
        return
    row = next(r for r in rows if r[1] == st.session_state[iso_key])
    changes = {field: row[2], **row[3]}
    _write(scheme_name, changes)
    if draft_key:
        _commit_draft(draft_key, (row[0], row[1]))


def _atom_editors(scheme, spec, params):
    """Native Atom/Isotope menus inside the shared Atom popover."""
    rows = spec.atom_menu
    # Legacy generic sessions retain their model until an atom is selected.
    value = params[spec.name]
    current = (selected_atom_row(rows, value, params.get)
               if any(row[2] == value for row in rows) else None)
    atom = current[0] if current else value
    atoms = list(dict.fromkeys(row[0] for row in rows))
    key = f"conditions-{scheme.name}-atom"
    widget_key, draft = _draft(key+"-value", atom, atom if atom in atoms else atoms[0])
    st.selectbox("Atom", atoms, index=atoms.index(draft), key=widget_key,
                 disabled=len(atoms) == 1, on_change=_apply_atom,
                 args=(scheme.name, rows, current, widget_key, spec.name, key+"-value"))
    if not current:
        return
    options = [row for row in rows if row[0] == atom]
    if len(options) == 1:
        return
    isotope = current[1]
    key = f"conditions-{scheme.name}-isotope"
    labels = [row[1] for row in options]
    widget_key, draft = _draft(key+"-value", (atom, isotope), isotope)
    st.selectbox("Isotope", labels, index=labels.index(draft), key=widget_key,
                 help=spec.help or None, on_change=_apply_isotope,
                 args=(scheme.name, options, widget_key, spec.name, key+"-value"))


def atom_condition_descriptor(scheme, specs, params=None):
    """Resolve a scheme-declared Atom group without inventing physical controls.

    ``atom_conditions(params)`` declares ordered ``fields`` (including fields
    currently hidden by their ParamSpec), optional read-only ``fixed`` identity
    entries, the ``line`` parameter used in the summary, a compact ``cell``
    label, and optional per-field ``labels``. Visible ``inline_fields`` appear
    beside the Atom button. All widget choices, validation,
    visibility and compute state continue to come from the existing schema.
    """
    params = current_params(scheme.name, scheme) if params is None else params
    metadata = scheme.atom_conditions(params) or {}
    by_name = {sp.name: sp for sp in specs}
    names = tuple(dict.fromkeys(metadata.get("fields", ())))
    fields = [by_name[name] for name in names]
    inactive = _inactive(scheme, params)
    visible = [sp for sp in fields if sp.name not in inactive and sp.control != "derived_slider"
               and param_visible(scheme.name, sp, params)]
    atom_spec = next((sp for sp in visible if sp.atom_menu), None)
    fixed = dict(metadata.get("fixed", {}))
    atom = fixed.get("Atom", "")
    isotope = fixed.get("Isotope", "")
    if atom_spec is not None:
        value = params[atom_spec.name]
        if any(row[2] == value for row in atom_spec.atom_menu):
            row = selected_atom_row(atom_spec.atom_menu, value, params.get)
            atom, isotope = row[:2]
        else:
            atom, isotope = str(value), ""
    line_name = metadata.get("line")
    line = (params[line_name] if line_name in {sp.name for sp in visible}
            else fixed.get("Transition line", ""))
    parts = [str(value) for value in (atom_label(atom, isotope), line,
                                     metadata.get("cell", "")) if value]
    return dict(names=frozenset(names), fields=visible, fixed=fixed,
                labels=metadata.get("labels", {}),
                inline_fields={sp.name for sp in visible if sp.name in metadata.get("inline_fields", ())},
                title="Atom" + (" · " + " ".join(parts) if parts else ""))


def render_atom_conditions(scheme, specs, params=None):
    """Render each grouped field once, in the Atom popover or alongside it."""
    params = current_params(scheme.name, scheme) if params is None else params
    descriptor = atom_condition_descriptor(scheme, specs, params)
    if not descriptor["fields"] and not descriptor["fixed"]:
        return descriptor["names"]
    inline = descriptor["inline_fields"]
    popup = st.popover(descriptor["title"])
    for label, value in descriptor["fixed"].items():
        popup.caption(f"{label} · {value}")
    for sp in descriptor["fields"]:
        editor = (st.container(width=140, key=f"gabes_inline_{sp.name}")
                  if sp.name in inline else popup)
        with editor:
            if sp.atom_menu:
                _atom_editors(scheme, sp, params)
            else:
                _input(scheme.name, sp, params[sp.name],
                       f"conditions-{scheme.name}-{sp.name}",
                       label=descriptor["labels"].get(sp.name))
    return descriptor["names"]


def _value_label(sp, value):
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, (int, float)):
        gap = "" if sp.unit == "°" else " "
        return f"{display_number(value)}{gap}{sp.unit}".strip()
    return str((sp.choice_labels or {}).get(value, value))


def _inactive(scheme, params):
    method = getattr(scheme, "inactive_controls", None)
    return method(params) if method else set()


def _workspace_inputs(scheme, params):
    declared = getattr(scheme, "inline_condition_names", None)
    if declared is None:
        declared = getattr(scheme, "comparison_input_names", None)
    return declared(params) if callable(declared) else scheme.workspace_inputs


def _display_specs(scheme, specs, params):
    """Presentation copies keep presets, solver keys and saved choices intact."""
    method = getattr(scheme, "condition_options", None)
    choices = method(params) if method else {}
    by_name = {}
    for sp in specs:
        if sp.name in choices:
            options = tuple(choices[sp.name])
            # A restored diagnostic must stay visible until explicitly changed.
            if params[sp.name] not in options:
                options += (params[sp.name],)
            sp = replace(sp, choices=options)
        by_name[sp.name] = sp
    return by_name


def _group_title(group, visible, params):
    summary = group.get("summary_text")
    if not summary:
        parts = []
        for name in group.get("summary", ()):
            if name not in visible or name not in params:
                continue
            prefix = group.get("summary_labels", {}).get(name, "")
            parts.append(prefix + _value_label(visible[name], params[name]))
        summary = " · ".join(parts)
    return group["title"] + (f" | {summary}" if summary else "")


def condition_layout(scheme, specs, params, atom_names, *, rail=False):
    """Assign each editor one owner even as a comparison axis changes.

    OD measurements omit the pump specs entirely. A group may still name an
    inline field in its summary, but cannot mount a duplicate editor for it.
    """
    inactive = _inactive(scheme, params)
    claimed = set(atom_names) | set(_workspace_inputs(scheme, params)) | inactive
    claimed.update(scheme.model_comparison_controls)
    visible = {name: sp for name, sp in _display_specs(scheme, specs, params).items()
               if name not in inactive and param_visible(scheme.name, sp, params)}
    declare = getattr(scheme, "condition_groups", None)
    main, advanced = [], []
    for group in declare(params) if declare else ():
        fields = [visible[name] for name in group["fields"]
                  if name in visible and name not in claimed]
        claimed.update(group["fields"])
        if fields:
            target = advanced if group.get("advanced") else main
            target.append((group, fields, _group_title(group, visible, params)))
    if not rail:
        extra = []
        for name, sp in visible.items():
            if (name in claimed or sp.control == "derived_slider"
                    or (sp.applies_defaults and sp.control == "segmented")):
                continue
            if sp.advanced:
                extra.append(sp)
            else:
                main.append(({}, [sp], f"{sp.label} · {_value_label(sp, params[name])}"))
        if extra:
            advanced.append(({}, extra, "Other"))
    return main, advanced, claimed


def _render_fields(scheme, group, fields, params, derived_slots):
    for sp in fields:
        if sp.control == "derived_slider":
            derived_slots[sp.name] = (sp, st.empty(), scheme.name)
        elif sp.name in group.get("preview_scrub", ()):
            render_param(st, scheme.name, sp, scheme)
        else:
            _input(scheme.name, sp, params[sp.name], f"conditions-{scheme.name}-{sp.name}",
                   label=group.get("labels", {}).get(sp.name))
    if group.get("note"):
        st.caption(group["note"])
    if action := group.get("action"):
        st.button(action["title"], key=f"conditions-{scheme.name}-action-{group['title']}",
                  on_click=_write, args=(scheme.name, action["changes"]))


def _apply_selector(scheme_name, key, active, choices):
    if active == _active_draft_key(key):
        value = st.session_state[active]
        _write(scheme_name, choices[value])
        _commit_draft(key, value)


def _render_selectors(scheme, params):
    declare = getattr(scheme, "condition_selectors", None)
    for selector in declare(params) if declare else ():
        title, current, choices = selector["title"], selector["value"], selector["choices"]
        key = f"conditions-{scheme.name}-select-{title}"
        active, draft = _draft(key, current, current)
        with st.popover(f"{title} · {current}"):
            st.selectbox(title, tuple(choices), index=list(choices).index(draft),
                         key=active, on_change=_apply_selector,
                         args=(scheme.name, key, active, choices))


def render_conditions(scheme, specs, *, overrides=None, rail=None, derived_slots=None, first_guide=None):
    """Mount scheme-declared editors before compute and keep saved state canonical."""
    params = current_params(scheme.name, scheme)
    display = {**params, **(overrides or {})}
    slots = derived_slots if derived_slots is not None else {}
    with st.container(key="gabes_conditions"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small",
                          key="gabes_conditions_heading"):
            st.html('<h3 class="gabes-conditions-heading">Conditions</h3>', width="content")
            if first_guide:
                from gabes_ui.guide import guide_button
                guide_button(first_guide, key="sas_first_spectrum", label="First spectrum",
                             anchor="first-spectrum")
            if rail is not None or first_guide:
                from gabes_ui.update_status import render_update_status
                render_update_status(scheme.name)
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small",
                          key="gabes_conditions_options"):
            atom = render_atom_conditions(scheme, specs, display)
            _render_selectors(scheme, display)
            main, advanced, claimed = condition_layout(
                scheme, specs, display, atom, rail=rail is not None)
            for group, fields, title in main:
                with st.popover(title):
                    _render_fields(scheme, group, fields, display, slots)
            if advanced:
                with st.popover("Advanced"):
                    for group, fields, title in advanced:
                        if len(advanced) > 1:
                            with st.expander(title):
                                _render_fields(scheme, group, fields, display, slots)
                        else:
                            _render_fields(scheme, group, fields, display, slots)
    if rail is not None:
        from gabes_ui.controls import render_rail
        skip = [sp for sp in specs if sp.name in claimed
                or (sp.applies_defaults and sp.control == "segmented")]
        return render_rail(rail, scheme, specs, skip=skip, derived_slots=slots)
    return params


def render_comparison_controls(scheme, specs):
    """Place declared comparison controls beside the comparison workspace."""
    params = current_params(scheme.name, scheme)
    grouped = atom_condition_descriptor(scheme, specs, params)["names"]
    excluded = grouped | set(_workspace_inputs(scheme, params)) | _inactive(scheme, params)
    by_name = _display_specs(scheme, specs, params)
    live_controls = getattr(scheme, "comparison_control_names", None)
    for name in (live_controls(params) if callable(live_controls) else scheme.model_comparison_controls):
        sp = by_name[name]
        if name not in excluded and sp.control != "derived_slider" and param_visible(scheme.name, sp):
            _input(scheme.name, sp, params[name], f"comparison-input-{scheme.name}-{name}")
    return params


def render_power_inputs(scheme, specs):
    """Place a scheme's directly editable physical inputs beside its plots."""
    params = current_params(scheme.name, scheme)
    inactive = _inactive(scheme, params)
    beams = [sp for name in _workspace_inputs(scheme, params)
             for sp in specs if sp.name == name and name not in inactive and param_visible(scheme.name, sp)]
    if not beams:
        return params
    slots = [nullcontext()] if len(beams) == 1 else st.columns(len(beams))
    for column, sp in zip(slots, beams):
        with column:
            _input(scheme.name, sp, params[sp.name], f"power-input-{scheme.name}-{sp.name}")
    return params
