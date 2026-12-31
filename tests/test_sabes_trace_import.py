"""Measured analyser traces: Pump, Elec., SQL and FWM, settings, IDs and ratios (SA03).

Every trace here is synthetic.
"""
import types

import numpy as np
import pytest

from gabes import decibel
from sabes.instruments.trace_import import (
    ELEC, FWM, OVERLAY_ONLY, PUMP, QUANTITATIVE, SQL, AnalyserSettings, TraceImportError,
    compare_traces, comparison_refusal, guess_role, load_sa_csv, load_sa_trace_csv)

SHOT_W = 2.0e-10
RF_HZ = np.linspace(0.2e6, 4.0e6, 9)
SETTINGS = AnalyserSettings(rbw_hz=30e3, vbw_hz=300.0, attenuation_db=10.0)


def _csv(power_w, rf_hz=RF_HZ, header="frequency_hz,power_dbm"):
    rows = "".join(f"{f:.3f},{decibel.watt_to_dbm(p):.15f}\n"
                   for f, p in zip(rf_hz, np.broadcast_to(power_w, np.shape(rf_hz))))
    return (header + "\n" + rows).encode()


def _set_csv(columns, rf_hz=RF_HZ, blank=()):
    """One file with a column per trace; ``blank`` cells are left empty."""
    names = list(columns)
    lines = ["frequency_hz," + ",".join(f"{n}_dbm" for n in names)]
    for i, f in enumerate(rf_hz):
        cells = ["" if (name, i) in blank else f"{decibel.watt_to_dbm(columns[name]):.15f}"
                 for name in names]
        lines.append(f"{f:.3f}," + ",".join(cells))
    return ("\n".join(lines) + "\n").encode()


def _three(settings=SETTINGS, ratio=0.5, floor=0.1):
    fwm = load_sa_trace_csv(_csv((ratio + floor) * SHOT_W), name="fwm.csv",
                            settings=settings, role=FWM)
    sql = load_sa_trace_csv(_csv((1.0 + floor) * SHOT_W), name="sql.csv",
                            settings=settings, role=SQL)
    elec = load_sa_trace_csv(_csv(floor * SHOT_W), name="elec.csv",
                             settings=settings, role=ELEC)
    return fwm, sql, elec


def test_half_shot_with_common_floor_gives_the_raw_and_corrected_ratios():
    comparison = compare_traces(*_three())
    np.testing.assert_allclose(comparison.raw_db, -2.632414, atol=1e-5)
    np.testing.assert_allclose(comparison.corrected_db, -3.010300, atol=1e-5)
    # One common floor: the same as FWM losing Pump equal to Elec.
    assert comparison.pump_scatter_included


def test_one_file_with_all_four_traces_loads_as_a_set():
    data = _set_csv({"Pump": 0.15 * SHOT_W, "Elec.": 0.1 * SHOT_W,
                     "SQL": 1.1 * SHOT_W, "FWM": 0.6 * SHOT_W})
    traces = load_sa_csv(data, name="set.csv", settings=SETTINGS)
    assert list(traces) == [PUMP, ELEC, SQL, FWM]
    assert len({t.capture_id for t in traces.values()}) == 4
    # FWM loses Pump, which holds Elec.; SQL, taken before the cell, loses Elec.
    rule = compare_traces(traces[FWM], traces[SQL], traces[ELEC], pump=traces[PUMP])
    np.testing.assert_allclose(rule.corrected, (0.6 - 0.15) / (1.1 - 0.1), rtol=1e-12)
    assert (rule.dark_id, rule.reference_dark_id) == (traces[PUMP].capture_id,
                                                      traces[ELEC].capture_id)
    assert not rule.pump_scatter_included and rule.reasons == ()
    np.testing.assert_allclose(rule.raw, 0.6 / 1.1, rtol=1e-12)
    # Without Pump, FWM loses Elec. and the result says the pump scatter stays.
    kept = compare_traces(traces[FWM], traces[SQL], traces[ELEC])
    np.testing.assert_allclose(kept.corrected_db, -3.010300, atol=1e-5)
    assert kept.pump_scatter_included and "pump scatter is still in it" in kept.reasons[0]
    assert kept.dark_id == kept.reference_dark_id == traces[ELEC].capture_id
    assert "background of SQL is Elec." in comparison_refusal(
        traces[FWM], traces[SQL], traces[PUMP])
    assert "background of FWM is Pump" in comparison_refusal(
        traces[FWM], traces[SQL], traces[ELEC], pump=traces[ELEC])
    bare = compare_traces(traces[FWM], traces[SQL])
    assert "no background subtracted" in bare.reasons
    np.testing.assert_array_equal(bare.corrected, bare.raw)


def test_a_set_without_pump_or_with_blank_cells_still_loads():
    no_pump = load_sa_csv(_set_csv({"Elec.": 0.1 * SHOT_W, "SQL": SHOT_W,
                                    "FWM": 0.6 * SHOT_W}), name="three.csv")
    assert list(no_pump) == [ELEC, SQL, FWM]
    blank = {("FWM", i) for i in range(3)} | {("Pump", i) for i in range(len(RF_HZ))}
    trimmed = load_sa_csv(_set_csv({"Pump": SHOT_W, "SQL": SHOT_W, "FWM": SHOT_W},
                                   blank=blank), name="blank.csv")
    assert list(trimmed) == [SQL, FWM]
    assert trimmed[FWM].rf_hz.size == len(RF_HZ) - 3


def test_the_zero_frequency_bin_is_drawn_but_never_compared():
    rf = np.concatenate(([0.0], RF_HZ))
    trace = load_sa_trace_csv(_csv(SHOT_W, rf_hz=rf), settings=SETTINGS)
    assert trace.raw_frequency_hz[0] == 0.0 and trace.raw_frequency_hz.size == rf.size
    assert trace.rf_hz.size == RF_HZ.size and trace.rf_hz[0] > 0.0
    assert "0 Hz" in trace.reasons[0]


def test_native_rows_keep_their_order_and_the_record_is_sorted():
    shuffled = RF_HZ[[3, 0, 8, 1, 2, 7, 4, 6, 5]]
    trace = load_sa_trace_csv(_csv(SHOT_W, rf_hz=shuffled), settings=SETTINGS)
    np.testing.assert_array_equal(trace.raw_frequency_hz, shuffled)
    np.testing.assert_array_equal(trace.rf_hz, np.sort(shuffled))
    np.testing.assert_array_equal(trace.raw_frequency_hz[trace.order], trace.rf_hz)
    np.testing.assert_allclose(trace.power_dbm, decibel.watt_to_dbm(SHOT_W), atol=1e-12)


@pytest.mark.parametrize("data, message", [
    (b"freq,level\n1,2\n", "frequency_hz"),
    (b"frequency_hz,level\n1,2\n", "unknown column"),
    (b"frequency_hz,power_dbm,SQL_dbm\n1,2,3\n", "cannot stand beside"),
    (b"frequency_hz,power_dbm\n", "no trace rows"),
    (b"frequency_hz,power_dbm\n1e6,-80\n1e6,-81\n", "duplicate"),
    (b"frequency_hz,power_dbm\n0,-80\n", "above 0 Hz"),
    (b"frequency_hz,power_dbm\n1e6,inf\n", "non-finite"),
    (b"frequency_hz,power_dbm\n1e6,abc\n", "not a number"),
    (b"frequency_hz,SQL_dbm\n1e6,\n2e6,\n", "blank"),
    (b"frequency_hz,power_dbm\n1e6,-80,4\n", "more values"),
])
def test_ambiguous_or_broken_files_are_refused(data, message):
    with pytest.raises(TraceImportError, match=message):
        load_sa_csv(data)


def test_column_order_and_case_follow_the_header():
    data = b"Power_dBm,Frequency_Hz\n-80,2e6\n-81,1e6\n"
    trace = load_sa_trace_csv(data, settings=SETTINGS)
    np.testing.assert_array_equal(trace.rf_hz, [1e6, 2e6])
    np.testing.assert_allclose(trace.power_dbm, [-81.0, -80.0], atol=1e-12)


def test_a_single_trace_file_is_named_by_its_role_or_its_file_name():
    assert guess_role("run3_pump.csv") == PUMP and guess_role("dark.csv") == ELEC
    assert guess_role("SQL_2mW.csv") == SQL and guess_role("trace.csv") == FWM
    assert list(load_sa_csv(_csv(SHOT_W), name="run3_sql.csv")) == [SQL]
    assert list(load_sa_csv(_csv(SHOT_W), name="run3_sql.csv", role=PUMP)) == [PUMP]


def test_comparison_records_the_reference_and_background_ids():
    fwm, sql, elec = _three()
    comparison = compare_traces(fwm, sql, elec)
    assert (comparison.measurement_id, comparison.reference_id, comparison.dark_id) == (
        fwm.capture_id, sql.capture_id, elec.capture_id)
    payload = fwm.with_references(reference_id=sql.capture_id,
                                  dark_id=elec.capture_id).record.to_json_dict()
    assert payload["reference_id"] == sql.capture_id and payload["dark_id"] == elec.capture_id
    assert "FWM is compared with SQL" in comparison_refusal(sql, fwm, elec)


def test_a_trace_without_all_three_settings_stays_overlay_only():
    _, sql, elec = _three()
    bare = load_sa_trace_csv(_csv(0.6 * SHOT_W), name="bare.csv",
                             settings=AnalyserSettings(rbw_hz=30e3))
    assert bare.status == OVERLAY_ONLY and not bare.quantitative
    assert bare.settings.missing == ("VBW", "attenuation")
    assert "VBW, attenuation not stated" in comparison_refusal(bare, sql, elec)
    with pytest.raises(ValueError):
        compare_traces(bare, sql, elec)
    stated = bare.with_settings(SETTINGS)
    assert stated.status == QUANTITATIVE and stated.capture_id == bare.capture_id
    np.testing.assert_allclose(compare_traces(stated, sql, elec).corrected_db,
                               -3.010300, atol=1e-5)


def test_mixed_settings_or_bins_are_not_compared():
    fwm, sql, elec = _three()
    other = AnalyserSettings(rbw_hz=100e3, vbw_hz=300.0, attenuation_db=10.0)
    assert "different settings" in comparison_refusal(fwm.with_settings(other), sql, elec)
    shifted = load_sa_trace_csv(_csv(1.1 * SHOT_W, rf_hz=RF_HZ + 1.0),
                                settings=SETTINGS, role=SQL)
    assert "frequency bins" in comparison_refusal(fwm, shifted, elec)


def test_the_noise_marker_correction_is_applied_once():
    fwm, sql, elec = _three()
    corrected = fwm.with_marker_correction(2.5068)
    assert corrected.marker_corrected and not fwm.marker_corrected
    np.testing.assert_allclose(corrected.power_dbm - fwm.power_dbm, 2.5068, atol=1e-12)
    with pytest.raises(ValueError, match="already applied"):
        corrected.with_marker_correction(2.5068)
    assert "only some traces" in comparison_refusal(corrected, sql, elec)


def test_the_import_opens_the_ledger_at_the_display_with_filter_and_floor_inside():
    trace = load_sa_trace_csv(_csv(SHOT_W), settings=SETTINGS)
    ledger = trace.record.ledger
    assert ledger.has_kind("if_filter") and ledger.has_kind("sa_floor")
    assert trace.record.plane == "sa_displayed"
    assert trace.record.evidence.capability == "measured"
    from gabes.spectrum_analyzer import OperationRecord
    with pytest.raises(ValueError, match="once-only"):
        ledger.append(OperationRecord("again", "if_filter", "sa_displayed", "sa_displayed"))


def test_nonpositive_net_powers_withhold_the_corrected_ratio():
    _, sql, elec = _three()
    dim = load_sa_trace_csv(_csv(0.05 * SHOT_W), name="dim.csv", settings=SETTINGS)
    comparison = compare_traces(dim, sql, elec)
    assert np.all(np.isnan(comparison.corrected))
    assert np.all(np.isfinite(comparison.raw_db))
    assert any("withheld in 9 bins" in reason for reason in comparison.reasons)


def test_the_same_bytes_give_the_same_capture_id():
    data = _csv(SHOT_W)
    assert load_sa_trace_csv(data).capture_id == load_sa_trace_csv(data).capture_id
    assert load_sa_trace_csv(data).capture_id != load_sa_trace_csv(_csv(2 * SHOT_W)).capture_id


def test_settings_reject_impossible_values():
    with pytest.raises(ValueError):
        AnalyserSettings(rbw_hz=0.0)
    with pytest.raises(ValueError):
        AnalyserSettings(vbw_hz=float("nan"))
    with pytest.raises(ValueError):
        AnalyserSettings(attenuation_db=-1.0)


def test_overlay_levels_follow_the_display_unit():
    from gabes_ui.sabes import measured_traces

    rf = np.concatenate(([0.0], RF_HZ))
    stated = load_sa_csv(_csv(SHOT_W, rf_hz=rf), name="sql.csv", settings=SETTINGS)
    per_bin = measured_traces.overlays(stated, "dBm")
    assert [o[0] for o in per_bin] == [SQL]
    np.testing.assert_allclose(per_bin[0][1], rf / 1e6)
    np.testing.assert_allclose(per_bin[0][2], decibel.watt_to_dbm(SHOT_W), atol=1e-12)
    density = measured_traces.overlays(stated, "dBm/Hz")
    np.testing.assert_allclose(density[0][2], decibel.watt_to_dbm(SHOT_W / 30e3), atol=1e-12)
    assert measured_traces.overlays(load_sa_csv(_csv(SHOT_W), name="sql.csv"), "dBm/Hz") == []


def test_a_new_upload_replaces_the_set_only_when_every_file_reads(monkeypatch):
    from gabes_ui.sabes import measured_traces

    state = {}
    monkeypatch.setattr(measured_traces, "st", types.SimpleNamespace(session_state=state))
    key = lambda name: "_t_" + name
    measured_traces.replace_set(key, [("a_sql.csv", _csv(SHOT_W))])
    first = dict(state[key("sa_trace_set")])
    assert state[key("sa_trace_file0_role")] == SQL
    with pytest.raises(TraceImportError, match="bad.csv"):
        measured_traces.replace_set(key, [("b_fwm.csv", _csv(SHOT_W)),
                                          ("bad.csv", b"x,y\n1,2\n")])
    assert state[key("sa_trace_set")] == first
    traces, problems = measured_traces.loaded(key)
    assert list(traces) == [SQL] and problems == []
    measured_traces.clear(key)
    assert key("sa_trace_set") not in state and state[key("sa_trace_rbw_khz")] is None


# --- Bench view -------------------------------------------------------------

@pytest.fixture
def bench_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from gabes_ui.sabes import page

    app = AppTest.from_file("streamlit_app.py", default_timeout=300)
    app.query_params["app"] = "sabes"
    app.run()
    assert not app.exception
    key = page._widget_key
    app.selectbox(key=key("instrument")).select("Spectrum analyser").run()
    app.radio(key=key("sa_mode")).set_value("Bench").run()
    assert not app.exception
    return app


def _load_into(app, files, stated=(None, None, None)):
    """What an upload does: the set with its files, roles and settings."""
    from gabes_ui.sabes import measured_traces, page

    entries = [dict(name=name, data=data,
                    kind="single" if measured_traces._is_single(data) else "set")
               for name, data in files]
    app.session_state[page._key("sa_trace_set")] = dict(name="set", files=entries)
    for index, (name, _data) in enumerate(files):
        if entries[index]["kind"] == "single":
            app.session_state[page._key(f"sa_trace_file{index}_role")] = guess_role(name)
    for name, value in zip(measured_traces.SETTING_KEYS, stated):
        app.session_state[page._key(name)] = value
    app.run()
    assert not app.exception


def _text(app):
    return " ".join(m.value for m in app.markdown)


def test_bench_view_shows_all_four_traces_and_pairs_them(bench_app):
    data = _set_csv({"Pump": 0.15 * SHOT_W, "Elec.": 0.1 * SHOT_W,
                     "SQL": 1.1 * SHOT_W, "FWM": 0.6 * SHOT_W})
    _load_into(bench_app, [("set.csv", data)], stated=(30.0, 0.3, 10.0))
    text = _text(bench_app)
    assert "Pump, Elec., SQL, FWM" in text and "FWM − Pump paired with SQL − Elec." in text
    assert "pump scatter" not in text
    # The screen shows no ratio of FWM to SQL.
    assert "-3.01" not in text and "−3.01" not in text


def test_bench_view_takes_one_file_per_trace_and_a_missing_pump(bench_app):
    files = [("run_elec.csv", _csv(0.1 * SHOT_W)), ("run_sql.csv", _csv(1.1 * SHOT_W)),
             ("run_fwm.csv", _csv(0.6 * SHOT_W))]
    _load_into(bench_app, files)
    text = _text(bench_app)
    assert "Elec., SQL, FWM ·" in text and "Pump, Elec." not in text
    assert "Overlay only: RBW, VBW, attenuation not stated" in text
    _load_into(bench_app, files, stated=(30.0, 0.3, 10.0))
    assert "FWM − Elec. paired with SQL − Elec.; pump scatter still in FWM" in _text(bench_app)


def test_the_bench_table_uses_the_four_names(bench_app):
    rows = " ".join(m.value for m in bench_app.markdown)
    for name in ("| SQL |", "| SQL − Elec. |", "| Elec. |", "Clearance ((SQL − Elec.)/Elec.)"):
        assert name in rows, name
    for old in ("Shot noise only", "Electronic floor", "SQL (light on)", "Clearance (Q/D)"):
        assert old not in rows


def test_the_bench_reading_uses_the_same_names():
    from sabes.instruments import electrical
    text = open(electrical.__file__, encoding="utf-8").read()
    for name in ('"SQL"', '"SQL − Elec."', '"Elec."', '"Clearance ((SQL − Elec.)/Elec.)"'):
        assert f"Quantity({name}" in text, name


def test_bench_view_without_rbw_draws_nothing_in_density(bench_app):
    from gabes_ui.sabes import page

    _load_into(bench_app, [("sql.csv", _csv(SHOT_W))])
    bench_app.selectbox(key=page._widget_key("sa_bench_unit")).select("dBm/Hz").run()
    assert not bench_app.exception
    assert "Not drawn in dBm/Hz without RBW" in _text(bench_app)


def test_removing_the_set_clears_it_from_the_session(bench_app):
    from gabes_ui.sabes import page

    _load_into(bench_app, [("one_sql.csv", _csv(SHOT_W))], stated=(30.0, 0.3, 0.0))
    next(b for b in bench_app.button if b.key == page._key("sa_trace_remove")).click().run()
    assert not bench_app.exception
    assert page._key("sa_trace_set") not in bench_app.session_state
    assert "one_sql.csv" not in _text(bench_app)
