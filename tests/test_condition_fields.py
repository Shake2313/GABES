"""Field ownership and reversible visibility for the shared Conditions editors."""
from collections import Counter

import pytest

from gabes import buffer_relaxation, schemes
from gabes.schemes.magneto_unified import BUFFER
from gabes_ui.conditions import condition_layout


def _panels(scheme, params):
    before = params.copy()
    atom = scheme.atom_conditions(params)["fields"]
    main, advanced, _ = condition_layout(scheme, scheme.param_schema(), params, atom)
    assert params == before
    panels = {group["title"]: {sp.name for sp in fields}
              for group, fields, _ in (*main, *advanced)}
    panels["inline"] = set(scheme.inline_condition_names(params))
    assert max(Counter(name for fields in panels.values() for name in fields).values()) == 1
    return panels


@pytest.mark.parametrize("view,selector,choice,key", [
    ("EIT", "eit_compare", "Probe power", "probe_power_uw"),
    ("EIT", "eit_compare", "Residual width", "residual_zeeman_mhz"),
    ("AT electrometry", "at_compare", "RF Rabi", "lo_rabi_mhz"),
    ("AT electrometry", "at_compare", "IF frequency", "if_khz"),
    ("AT electrometry", "at_compare", "Coupling power", "coupling_power_mw"),
])
def test_rydberg_only_the_selected_axis_is_inline(view, selector, choice, key):
    scheme = schemes.get("rydberg_eit")
    params = dict(scheme.defaults(), view=view, **{selector: choice})
    panels = _panels(scheme, params)
    assert panels["inline"] == {key}
    assert panels["Beams"] == {"probe_power_uw", "coupling_power_mw", "beam_diameter_mm"} - {key}
    assert panels["Scan"] == {"scan_axis", "coupling_detuning_mhz"}
    if view == "EIT":
        assert "RF" not in panels and "Detector" not in panels
        assert {"mw_detuning_mhz", "if_khz"} <= panels["RF · cell-heating sweep"]
    else:
        assert {"lo_rabi_mhz", "mw_detuning_mhz", "if_khz"} - {key} <= panels["RF"]


def test_rydberg_detector_correlation_and_antenna_inputs_are_conditional():
    scheme = schemes.get("rydberg_eit")
    params = dict(scheme.defaults(), view="AT electrometry", detector_rin_correlation=-.3)
    panels = _panels(scheme, params)
    assert "detector_rin_correlation" not in panels["Detector"]
    assert "Standard antenna" not in panels
    params.update(detector_rin_per_sqrt_hz=1e-6, sam_enabled="On")
    panels = _panels(scheme, params)
    assert "detector_rin_correlation" in panels["Detector"]
    assert "sam_distance_m" in panels["Standard antenna"]
    assert "sam_distance_std_m" in panels["Antenna calibration uncertainties"]
    params.update(detector_reference_power_ratio=0.)
    assert "detector_rin_correlation" not in _panels(scheme, params)["Detector"]
    assert params["detector_rin_correlation"] == -.3


def test_magneto_transit_and_zero_field_hide_only_inactive_inputs():
    scheme = schemes.get("magneto")
    params = dict(scheme.defaults(), cell_type=BUFFER, ne_pressure_torr=0., doppler="off",
                  buffer_ground_model=buffer_relaxation.QUENCHING_CYLINDER, ground_relaxation_hz=420.)
    panels = _panels(scheme, params)
    assert panels["inline"] == {"qwp_deg"}
    assert panels["Beam"] == {"intensity_mw_cm2", "beam_diameter_mm"}
    assert "ne_pressure_torr" in panels["Relaxation"]
    assert "velocity_points" not in panels["Numerics"]
    assert "transverse_field_angle_deg" not in panels["Magnetic field"]
    cylinder = {"buffer_ground_model", "buffer_radius_mm", "buffer_beam_radius_mm",
                "buffer_wall", "ground_relaxation_hz"}
    assert cylinder.isdisjoint(panels["Relaxation"])
    params.update(ne_pressure_torr=20., doppler="on", residual_transverse_b_ut=.1)
    panels = _panels(scheme, params)
    assert cylinder <= panels["Relaxation"]  # Manual fallback for incomplete geometry.
    assert "velocity_points" in panels["Numerics"]
    assert "transverse_field_angle_deg" in panels["Magnetic field"]
    assert params["ground_relaxation_hz"] == 420.
    params.update(ne_pressure_torr=0., legacy_buffer_transit_fixture=True)
    assert "ground_relaxation_hz" in _panels(scheme, params)["Relaxation"]
