"""A common contract for the six Conditions screens, including saved modes."""
from collections import Counter

import pytest

from gabes import schemes
from gabes_ui.conditions import atom_condition_descriptor, condition_layout
from gabes_ui.controls import param_visible
from gabes_ui.parameters import solve_items


def _cases(scheme):
    defaults = scheme.defaults()
    yield defaults
    for preset in (scheme.recommended_defaults(defaults) or {}).values():
        yield dict(defaults, **preset)
    for sp in scheme.param_schema():
        if sp.hidden:
            continue
        for value in sp.choices or ():
            yield dict(defaults, **{sp.name: value})


@pytest.mark.parametrize("name", ["sas", "lambda", "rydberg_eit", "magneto", "fwm", "psr"])
def test_shared_layout_has_one_owner_and_preserves_values(name):
    scheme = schemes.get(name)
    specs = scheme.param_schema()
    by_name = {sp.name: sp for sp in specs}
    for params in _cases(scheme):
        before = params.copy()
        keys = solve_items(scheme, params)
        atom = atom_condition_descriptor(scheme, specs, params)
        main, advanced, claimed = condition_layout(
            scheme, specs, params, atom["names"], rail=name == "fwm")
        displayed = [sp.name for sp in atom["fields"]]
        displayed += list(scheme.inline_condition_names(params))
        groups = scheme.condition_groups(params)
        assert all(set(group["fields"]) <= by_name.keys() for group in groups)
        for group, fields, title in main + advanced:
            displayed.extend(sp.name for sp in fields)
            if "Beam" in group.get("title", ""):
                assert not group.get("advanced")
                assert " | " in title
        # The toolbar shares OD atom/power declarations but renders only the
        # remaining comparison controls. Some selectors are context-dependent.
        visible = {sp.name for sp in specs if param_visible(name, sp, params)}
        available = visible - scheme.inactive_controls(params)
        comparison = set(scheme.comparison_control_names(params)) & available
        displayed += list(comparison - atom["names"] - set(scheme.inline_condition_names(params)))
        if name == "fwm":
            displayed += list(available - claimed)
        else:
            displayed += [sp.name for sp in specs if sp.name in available
                          and sp.applies_defaults and sp.control == "segmented"]
        assert not [key for key, count in Counter(displayed).items() if count > 1]
        assert available - set(scheme.model_comparison_controls) <= set(displayed)
        assert params == before
        assert solve_items(scheme, params) == keys
