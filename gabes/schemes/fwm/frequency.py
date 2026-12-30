"""Focused ⁸⁵Rb red seed. One spacing, two signed coordinates in MHz."""
import math
from numbers import Real

from ...optical_frequency import RB85_D1_SEEDED_MAP as FREQUENCY
from .common import MODE_BIPHOTON, TPD_LIMIT_MHZ


def _mhz(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Frequency inputs must be real numbers in MHz.")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("Frequency exceeds the supported MHz range.") from exc


def lab_tpd_from_spacing(spacing):
    """Convert MHz without shifting nominal integer offsets by an angular ulp."""
    spacing = _mhz(spacing)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("f_eom_mhz must be a finite positive optical spacing.")
    # Decimal 3035.732439 and the historical angular reference differ by one
    # ulp. Respect exact MHz offsets from either origin, including zero and
    # both slider limits. Preserve the measured-gain convention elsewhere.
    offset = spacing - FREQUENCY.ground_hf_mhz
    if offset.is_integer():
        return offset
    return float(FREQUENCY.lab_tpd_mhz_from_eom_mhz(spacing))


def seeded_frequency(params):
    """Resolve a spacing, lab TPD or v1 stored delta without re-rounding offsets.

    f_EOM is the positive pump–seed spacing, independent of modulator type.
    The v1 key tpd denotes internal delta even in old, unversioned files.
    Retain a supplied small offset exactly instead of subtracting two GHz
    values. Red and blue cannot be distinguished by spacing alone.
    """
    offsets = []
    if "tpd" in params:
        offsets.append(FREQUENCY.lab_tpd_mhz_from_delta_mhz(_mhz(params["tpd"])))
    if "lab_tpd_mhz" in params:
        offsets.append(_mhz(params["lab_tpd_mhz"]))
    if "f_eom_mhz" in params:
        spacing = _mhz(params["f_eom_mhz"])
        offsets.append(lab_tpd_from_spacing(spacing))
    if not offsets or not all(map(math.isfinite, offsets)):
        raise ValueError("Supply a finite f_eom_mhz, lab_tpd_mhz or legacy tpd.")
    lab = offsets[0] or 0.0
    # Two ulps at the hyperfine frequency, including the cycles/radians conversion.
    tol = 2 * math.ulp(FREQUENCY.ground_hf_mhz)
    if any(abs(offset - lab) > tol for offset in offsets[1:]):
        raise ValueError("Conflicting f_eom_mhz, lab_tpd_mhz or legacy tpd (internal delta).")
    if "f_eom_mhz" not in params:
        spacing = float(FREQUENCY.eom_mhz_from_lab_tpd_mhz(lab))
    return dict(f_eom_mhz=spacing, lab_tpd_mhz=lab, branch=-1,
                internal_delta_mhz=FREQUENCY.delta_mhz_from_lab_tpd_mhz(lab) or 0.0)


def resolve_frequency_params(params):
    """Translate named inputs once. Saved settings and solve caches keep v1 keys."""
    if "f_eom_mhz" not in params and "lab_tpd_mhz" not in params:
        return params
    if params.get("mode") == MODE_BIPHOTON:
        raise ValueError("Lab TPD and f_EOM require the red seeded mode.")
    point = seeded_frequency(params)
    delta = point["internal_delta_mhz"]
    if abs(delta) > TPD_LIMIT_MHZ:
        raise ValueError(f"Focused lab TPD must be within ±{TPD_LIMIT_MHZ:g} MHz.")
    result = dict(params, tpd=delta)
    result.pop("f_eom_mhz", None)
    result.pop("lab_tpd_mhz", None)
    return result
