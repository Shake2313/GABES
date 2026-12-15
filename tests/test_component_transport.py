"""Unified UTF-8 JSON bytes transport contract for Streamlit v2 components."""
import base64
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.schemes.fwm import detuning_map as dmap
from gabes_ui import component_runtime as runtime, liveplot, spectral_compare


def _reject_nonfinite(token):
    raise ValueError(f"Non-standard JSON constant {token!r}")


def _decode_strict(raw):
    assert isinstance(raw, bytes)
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)


def test_spectral_compare_encodes_37x61x3_fwm_map_as_strict_utf8_bytes_losslessly(monkeypatch):
    opd = np.arange(20, 201, 5) / 100
    delta = np.arange(-150.0, 151.0, 5.0)
    ii, jj = np.meshgrid(np.arange(opd.size), np.arange(delta.size), indexing="ij")
    nf = -8.0 + 0.05 * ii + 0.01 * jj
    gs = 1.0 + 0.25 * ii + 0.03 * jj
    gc = 0.5 + 0.20 * ii + 0.02 * jj
    nf[0, 0] = np.nan
    nf[1, 2] = np.inf
    nf[2, 3] = -np.inf
    nf[3, 4] = 0.0
    gs[4, 5] = np.nan
    gc[5, 6] = np.inf

    dataset = dmap._dataset(dict(opd_ghz=opd, delta_mhz=delta, NF_dB=nf, G_s=gs, G_c=gc), dict(tpd=8.0, opd=0.9))
    dataset["notes"] = ["Unicode tokens: − × µ ° Λ"]
    dataset["series"][0]["scope"] = {"bad": float("nan"), "inf": float("inf")}

    scheme = SimpleNamespace(name=dataset["scheme"], param_schema=lambda: [])
    calls = []
    session = {"spectral-" + dataset["scheme"]: {"selection": {
        "context": "ctx-1", "series_id": dataset["series"][0]["id"],
        "x": -8.0, "window": [-150.0, 150.0], "display_mode": "map", "mapEvent": 17,
    }}}
    monkeypatch.setattr(spectral_compare.st, "session_state", session)
    monkeypatch.setattr(spectral_compare, "_COMPONENT", lambda **kw: calls.append(kw))

    selected = spectral_compare._render_plot(dataset, "ctx-1", scheme=scheme, params={}, workspace="fwm-ws")
    assert len(calls) == 1
    payload = _decode_strict(calls[0]["data"])
    assert payload["workspace"] == "fwm-ws"
    assert payload["mapAck"] == 17
    assert payload["selection"] == selected
    assert payload["context"] == "ctx-1"
    assert isinstance(payload["revision"], str) and payload["revision"]
    assert payload["mapPalette"] == {
        k: list(v) if isinstance(v, tuple) else v
        for k, v in spectral_compare._map_palette().items()
    }
    dec = payload["dataset"]
    assert dec["axis"]["reference"] == "Lab TPD = −δ"
    assert dec["notes"] == ["Unicode tokens: − × µ ° Λ"]
    assert dec["series"][0]["scope"] == {"bad": None, "inf": None}
    assert len(dec["series"]) == 37
    order = np.argsort(-delta)
    for row_idx, row in enumerate(dec["series"]):
        for key, arr in (("NF_dB", nf), ("G_s", gs), ("G_c", gc)):
            got = row["observables"][key]
            expected_arr = arr[row_idx, order]
            assert len(got) == 61
            for got_val, exp_val in zip(got, expected_arr):
                if np.isfinite(exp_val):
                    assert got_val == pytest.approx(float(exp_val), rel=1e-14, abs=1e-15)
                else:
                    assert got_val is None
    # Explicit 0.0 must stay numeric 0.0, not null.
    zero_col = int(np.where(order == 4)[0][0])
    assert dec["series"][3]["observables"]["NF_dB"][zero_col] == 0.0


def test_zero_pandas_pyarrow_and_ui_scipy_across_fwm_transport_chain():
    code = r'''
import json, sys, numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from gabes import schemes
from gabes.schemes.fwm import detuning_map as dmap
from gabes_ui import component_runtime, liveplot, spectral_compare

s = schemes.get("fwm")
p = s.defaults()

# 1. liveplot payload encoding with no pandas/pyarrow/scipy
fig = Figure(figsize=(6, 4))
FigureCanvasAgg(fig)
ax1, ax2 = fig.subplots(2, 1, sharex=True)
x = np.linspace(-20.0, 20.0, 21)
ax1.plot(x, 1.0 + 0.1 * x ** 2, label="Probe")
ax2.plot(x, -1.0 + 0.01 * x ** 2, label="Noise")
ax2.set_xlabel("Two-photon detuning [MHz]")
ax1.set_ylabel("Gain")
ax2.set_ylabel("NF [dB]")
lp_bytes = component_runtime.encode_component_payload({"x": x, "nan_val": float("nan")})
assert isinstance(lp_bytes, bytes)

# 2. spectral_compare -> real _bidi_component bytes fast-path
opd = np.arange(20, 201, 5) / 100
delta = np.arange(-150.0, 151.0, 5.0)
arr = np.ones((opd.size, delta.size))
arr[0, 0] = np.nan
ds = dmap._dataset(dict(opd_ghz=opd, delta_mhz=delta, NF_dB=-arr, G_s=2 * arr, G_c=arr), dict(tpd=8.0, opd=0.9))

from streamlit.components.v2.bidi_component import main as bidi_main
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime import Runtime
enqueued = []
ctx = SimpleNamespace(_enqueue=lambda msg: enqueued.append(msg))
rt = SimpleNamespace(bidi_component_registry={"gabes_spectral_compare": SimpleNamespace(html_content="", css_content="", js_content="", js_url="", css_url="")})
with patch.object(bidi_main, "get_script_run_ctx", return_value=ctx), \
     patch.object(Runtime, "instance", return_value=rt), \
     patch.object(bidi_main, "compute_and_register_element_id", return_value="el-1"), \
     patch.object(bidi_main, "register_widget", return_value=SimpleNamespace(value={"selection": None}, widget_value_changed=False)), \
     patch.object(DeltaGenerator, "_enqueue", lambda self, dtype, proto, **kw: enqueued.append((dtype, proto))):
    spectral_compare._render_plot(ds, "ctx-sub")

dtype, proto = enqueued[-1]
assert dtype == bidi_main.INTERNAL_COMPONENT_NAME
assert proto.WhichOneof("data") == "bytes"
assert isinstance(proto.bytes, bytes) and len(proto.bytes) > 50000
bad = {"pandas", "pyarrow", "scipy"} & set(sys.modules)
assert not bad, f"Unexpected imports on FWM UI transport chain: {bad}"

# 3. Full physics + noise solve (pandas and pyarrow must still never load)
raw = s.compute(p)
obs = s.observables(raw, p)
from gabes import fwm_zeeman_scan as zscan
g = zscan.map_scan(p)
m = dmap._inspect_point(p, -8.0, 0.9)
assert g["G_s"].shape == (37, 61) and np.isfinite(m["NF_dB"])
bad_full = {"pandas", "pyarrow"} & set(sys.modules)
assert not bad_full, f"Unexpected pandas/pyarrow in FWM solve+inspect chain: {bad_full}"
print("CHAIN_OK")
'''
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CHAIN_OK" in proc.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required")
def test_js_decodes_uint8array_sliced_view_arraybuffer_and_plain_object_in_node(tmp_path):
    bundle_spec = runtime.spectrum_component_js("spectral_compare.js")
    bundle_live = runtime.spectrum_component_js("liveplot.js")
    script = r'''
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const specUrl = 'data:text/javascript;base64,' + process.env.BUNDLE_SPEC;
const liveUrl = 'data:text/javascript;base64,' + process.env.BUNDLE_LIVE;
const { decodeComponentData } = await import(specUrl);
const { decodeComponentData: decodeLive } = await import(liveUrl);

const obj = {
  context: 'c1',
  mapAck: 12,
  revision: 'rev-1',
  mapPalette: { missing: '#ccc', hatch: '#999', sequential: ['#000', '#fff'] },
  dataset: {
    axis: { label: 'Lab TPD', unit: 'MHz', reference: 'Lab TPD = −δ × µ ° Λ' },
    series: [{ id: 's1', label: '0.9 GHz', x: [-10, 0, 10], observables: { NF_dB: [-8.2, null, 0.0] } }],
  },
  selection: { series_id: 's1', x: 0, window: [-10, 10] },
};
const bytes = new TextEncoder().encode(JSON.stringify(obj));

// 1. Plain Uint8Array
const d1 = decodeComponentData(bytes);
assert(d1.dataset.axis.reference === obj.dataset.axis.reference, 'uint8 unicode');
assert(d1.dataset.series[0].observables.NF_dB[1] === null, 'uint8 null');
assert(d1.mapAck === 12, 'uint8 mapAck');

// 2. Sliced Uint8Array inside larger sentinel buffer (catches .buffer misuse)
const padded = new Uint8Array(bytes.byteLength + 10);
padded.set([0xff, 0x7b, 0x22, 0xff, 0xff], 0);
padded.set(bytes, 5);
padded.set([0x7d, 0xff, 0x00, 0x7d, 0xff], 5 + bytes.byteLength);
const slicedView = new Uint8Array(padded.buffer, 5, bytes.byteLength);
const d2 = decodeComponentData(slicedView);
assert(d2.revision === 'rev-1' && d2.selection.x === 0, 'sliced Uint8Array');

// 3. DataView at offset
const dv = new DataView(padded.buffer, 5, bytes.byteLength);
assert(decodeLive(dv).mapPalette.hatch === '#999', 'DataView liveplot decode');

// 4. Exact ArrayBuffer
const ab = padded.buffer.slice(5, 5 + bytes.byteLength);
assert(decodeComponentData(ab).dataset.series[0].observables.NF_dB[2] === 0.0, 'ArrayBuffer');

// 5. Plain object & JSON string pass-through
assert(decodeComponentData(obj) === obj, 'plain object passthrough');
assert(decodeLive(JSON.stringify({ x: 42 })).x === 42, 'string json');
console.log('JS_DECODE_OK');
'''
    env = dict(
        **__import__("os").environ,
        BUNDLE_SPEC=base64.b64encode(bundle_spec.encode("utf-8")).decode("ascii"),
        BUNDLE_LIVE=base64.b64encode(bundle_live.encode("utf-8")).decode("ascii"),
    )
    script_path = tmp_path / "decode_check.mjs"
    script_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(script_path)],
        text=True, encoding="utf-8", capture_output=True, timeout=15, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "JS_DECODE_OK" in proc.stdout


def test_apptest_missing_component_fallback_and_real_runtime_error_visibility(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def broken(**kwargs):
        raise ValueError("Component 'gabes_spectral_compare' is not registered")

    monkeypatch.setattr(spectral_compare, "_COMPONENT", broken)
    app = AppTest.from_string("""
from gabes_ui.spectral_compare import _render_plot
ds = {
    "scheme": "fwm",
    "axis": {"label": "X", "unit": "MHz"},
    "panels": [{"key": "T", "title": "T", "y_label": "T", "curves": [{"series_id": "s1", "observable": "T"}]}],
    "series": [{"id": "s1", "label": "S1", "x": [0.0, 1.0], "observables": {"T": [1.0, 2.0]}}],
}
_render_plot(ds, "ctx-broken")
""").run(timeout=15)
    assert len(app.exception) == 1
    assert "not registered" in app.exception[0].message

    assert runtime.missing_apptest_component(RuntimeError("Component 'x' is not registered"), "x") is False
