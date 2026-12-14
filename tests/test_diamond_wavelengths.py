"""Carrier-frequency closure and replay of four-wavelength Diamond records."""
import json

import pytest

from gabes.schemes import fwm
from gabes_ui.defaults_store import DefaultValidationError, create_default, dump_default, parse_default
from gabes_ui.export import build_export_payload
from gabes_ui.parameters import solve_items


def _diamond(scheme):
    preset = scheme.recommended_defaults({"topology": fwm.TOPOLOGY_DIAMOND})[fwm.MODE_BIPHOTON]
    return dict(scheme.defaults(), **preset)


@pytest.mark.parametrize("model", [fwm.BIPHOTON_PREDICTIVE, fwm.BIPHOTON_CALIBRATED])
def test_three_carriers_set_the_solved_idler_independently_of_drive_detunings(model):
    scheme = fwm.FWMScheme()
    params = dict(_diamond(scheme), biphoton_model=model)
    saved = create_default(scheme, "Three wavelengths", params)
    restored = parse_default(scheme, dump_default(saved))["params"]
    assert restored["diamond_idler_nm"] is None
    for signal, expected in [(795., 761.70196599867), (796., 760.786235820217)]:
        current = dict(restored, diamond_signal_nm=signal, pump_detuning_mhz=150.,
                       two_photon_detuning_mhz=-20.)
        inputs = dict(solve_items(scheme, current))
        assert "diamond_idler_nm" not in inputs
        raw = scheme.compute(inputs)
        fields = {f.role: f for f in raw["fields"]}
        assert fields["coupling"].detuning_mhz == -170.
        assert fields["idler"].wavelength_nm == pytest.approx(expected, abs=1e-10)
        assert abs(raw["energy_mismatch_hz"]) < 1.


@pytest.mark.parametrize("idler", [761.702, 812.345])
def test_explicit_idler_survives_file_replay_and_is_keyed_only_for_diamond(idler):
    scheme = fwm.FWMScheme()
    params = dict(_diamond(scheme), diamond_idler_nm=idler)
    saved = create_default(scheme, "Four wavelengths", params)
    restored = parse_default(scheme, dump_default(saved))["params"]
    inputs = dict(solve_items(scheme, restored))
    assert inputs["diamond_idler_nm"] == idler
    raw = scheme.compute(inputs)
    assert raw["topology"].field_map["idler"].wavelength_nm == idler
    if idler == 761.702:
        assert raw["energy_mismatch_hz"] == pytest.approx(17_568_975., abs=1.)
    for other in (dict(restored, topology=fwm.TOPOLOGY_RB87_TELECOM),
                  dict(restored, topology=fwm.TOPOLOGY_CS_BTW), dict(restored, mode=fwm.MODE_SEEDED)):
        assert "diamond_idler_nm" not in dict(solve_items(scheme, other))


@pytest.mark.parametrize("idler,source", [(None, "energy_conservation"), (761.702, "explicit")])
def test_diamond_export_separates_replay_inputs_from_solved_idler(idler, source):
    scheme = fwm.FWMScheme()
    params = dict(_diamond(scheme), diamond_signal_nm=796., diamond_idler_nm=idler)
    raw = scheme.compute(dict(solve_items(scheme, params)))
    view = scheme.headless_observables(raw, params)
    payload = build_export_payload(
        scheme=scheme, params=params, raw=raw, view=view,
        cache_version=scheme.cache_version, readout_cache_version="test",
        plot_payloads=[], comparison_payload=None)
    record = json.loads(json.dumps(payload, allow_nan=False))
    assert record["params"]["diamond_idler_nm"] == idler
    field = next(field for field in raw["fields"] if field.role == "idler")
    readout = record["view"]["biphoton_readout"]
    assert readout["idler_wavelength_source"] == source
    assert readout["idler_wavelength_nm"] == field.wavelength_nm
    assert readout["idler_angle_deg"] == field.angle_deg
    assert record["raw"]["energy_mismatch_hz"] == raw["energy_mismatch_hz"]


@pytest.mark.parametrize("idler", [299.999, 2500.001, True, "761.702"])
def test_loading_an_explicit_idler_keeps_numeric_bounds(idler):
    scheme = fwm.FWMScheme()
    saved = create_default(scheme, "Four wavelengths", _diamond(scheme))
    saved["params"]["diamond_idler_nm"] = idler
    with pytest.raises(DefaultValidationError):
        parse_default(scheme, saved)


@pytest.mark.parametrize("invalid", [
    dict(diamond_pump_nm=0.), dict(diamond_coupling_nm=-1.),
    dict(diamond_signal_nm=float("nan")), dict(diamond_pump_nm=float("inf")),
    dict(diamond_idler_nm=-1.), dict(diamond_idler_nm=float("inf")),
    dict(diamond_pump_nm=1000., diamond_coupling_nm=1000., diamond_signal_nm=500.),
    dict(diamond_pump_nm=372., diamond_coupling_nm=1860., diamond_signal_nm=310.),
    dict(diamond_pump_nm=1000., diamond_coupling_nm=1000., diamond_signal_nm=450.),
])
def test_invalid_carriers_or_nonpositive_idler_frequency_raise(invalid):
    with pytest.raises(ValueError):
        fwm.topology_from_params(dict(topology=fwm.TOPOLOGY_DIAMOND, **invalid))
