"""Scheme input contracts shared by controls, saved defaults and sweeps."""


def integer_input(spec):
    """A checkbox is never numeric. A fractional bound or step permits floats."""
    if spec.control == "checkbox":
        return False
    numbers = [v for v in (spec.default, spec.vmin, spec.vmax, spec.step) if v is not None]
    return bool(numbers) and all(isinstance(v, int) and not isinstance(v, bool) for v in numbers)


def solve_items(scheme, params):
    """Hash only the inputs used by the active configuration's heavy solve."""
    return tuple(sorted((key, params[key]) for key in scheme.solve_param_keys(params)))
