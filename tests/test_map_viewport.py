"""The viewport is a cancellable display layer, independent of native selection."""
import base64
from copy import deepcopy
import json
from threading import Event

import numpy as np
import pytest

from gabes_ui.map_viewport import _centers, frame_payload, viewport
from test_spectrum_map import _map_node
from test_spectrum_presentation import module_url, _node


class Plane:
    def __init__(self):
        self.calls = []

    def map_quantities(self, params, varied):
        return ("T",) if varied == "power" else ()

    def map_native_x(self, params, **kwargs):
        return params.get("grid")

    def map_plane(self, params, *, x, y, **kwargs):
        self.calls.append((x, y))
        return y[:, None] + x


@pytest.fixture
def request_map():
    model = Plane()
    entry = dict(identity="fixed")
    # Reversed, nonuniform inputs. One row is specific to the native map.
    rows = [dict(id=str(n), parameter=dict(value=n), observables=dict(T=[n, 1]),
                 coordinates=dict(rabi=2 * n**.5), x=[0, 4]) for n in (4, 0, 1)]
    dataset = dict(series=rows[:2], map_series=rows[2:], axis={}, varied=dict(key="power"),
                   panels=[dict(key="panel", curves=[dict(observable="T", series_id=r["id"]) for r in rows[:2]])],
                   condition_axes=[dict(key="rabi", transform=dict(factor=2, exponent=.5))])
    selection = dict(panel_key="panel", display_mode="map", window=[0, 4], condition_axis="rabi")
    return entry, model, {}, None, dataset, selection


def _finish(args, width=4, height=2):
    size = dict(width=width, height=height)
    meta, pixels = viewport(*args, size)
    if meta and meta["state"] == "pending":
        args[0]["viewport"][1].exception(timeout=5)
        meta, pixels = viewport(*args, size)
    return meta, pixels


def test_display_centers_cache_row_and_curve_switch_and_recompute_on_zoom(request_map):
    entry, model, params, _, dataset, selection = request_map
    original = deepcopy(dataset)
    assert viewport(*request_map, None)[0]["state"] == "measure"
    assert viewport(*request_map, dict(width=1, height=40))[0]["state"] == "measure"
    assert not model.calls
    meta, pixels = _finish(request_map)
    assert meta["state"] == "ready"
    np.testing.assert_array_equal(np.frombuffer(pixels, "<f8").reshape(2, 4),
                                  [[.75, 1.75, 2.75, 3.75], [2.75, 3.75, 4.75, 5.75]])
    params["power"] = 1
    selection.update(series_id="1", x=2, display_mode="curves")
    assert _finish(request_map) == (None, None)
    selection["display_mode"] = "map"
    assert _finish(request_map) == (meta, pixels)
    assert len(model.calls) == 1
    selection["window"] = [1, 2]
    assert _finish(request_map)[0]["token"] != meta["token"]
    selection["condition_axis"] = "parameter"
    _finish(request_map)
    _finish(request_map, 8)
    entry["identity"] = "different"
    _finish(request_map, 8)
    assert len(model.calls) == 5
    assert dataset == original


def test_native_grid_log_caps_fallback_and_masks(request_map):
    entry, model, params, _, data, selection = request_map
    np.testing.assert_allclose(_centers(1, 10000, 2, True), [10, 1000])
    params["grid"] = [1, 10, 47]
    meta, values = _finish(request_map, 10**8, 10**6)
    assert meta["nativeX"] == params["grid"] and meta["nx"] == 3
    assert meta["ny"] == 440 and meta["width"] == 1440 and len(values) == 440 * 3 * 8
    model.map_plane = lambda *a, **kw: np.zeros((1, 1))
    assert _finish(request_map)[0]["state"] == "unavailable"
    assert _finish(request_map)[1] is None
    data["series"][0]["parameter"]["value"] = "D2"
    assert _finish(request_map) == (None, None)
    assert "viewport" not in entry


@pytest.mark.parametrize("case", ["manual", "inspection", "sampled", "unsupported"])
def test_manual_and_sparse_maps_never_start_or_fill(request_map, case):
    _, model, _, _, data, _ = request_map
    if case == "manual":
        data["sweep"] = {"status": "complete"}
    elif case == "inspection":
        data["display"] = {"inspection_only": True}
    elif case == "sampled":
        data["panels"][0]["sampled_only"] = True
    else:
        data["varied"]["key"] = "other"
    assert _finish(request_map) == (None, None)
    assert not model.calls


def test_slow_zoom_superseded_between_blocks(request_map):
    entry, model, _, _, _, selection = request_map
    started, release = Event(), Event()
    original = model.map_plane

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    model.map_plane = slow
    size = dict(width=4, height=120)
    try:
        a, _ = viewport(*request_map, size)
        assert a["state"] == "pending" and started.wait(3)
        old_job = entry["viewport"][1]
        selection["window"] = [1, 2]
        b, _ = viewport(*request_map, size)
        assert b["state"] == "pending" and b["token"] != a["token"]
    finally:
        release.set()
    meta, values = _finish(request_map, **size)
    assert old_job.result() is None and meta["token"] == b["token"]
    assert len([x for x, y in model.calls if x[0] < 1]) == 1
    assert np.frombuffer(values, "<f8")[0] > 1


def test_float64_frame_decoded_from_offset_and_rejects_stale_window(module_url):
    plane = dict(nx=2, ny=2, panel="T", axis="rabi", window=[0, 1], state="ready")
    payload = json.dumps(dict(plane=plane, dataset={"label": "Δ"}), ensure_ascii=False).encode()
    values = np.array([[1 + 2**-50, np.nan], [0., -3.]], "<f8")
    assert frame_payload(payload, None) is payload
    frame = frame_payload(payload, values.tobytes())
    assert len(frame_payload(b"{}", bytes(499*220*8))) < 1024**2
    data = base64.b64encode(frame).decode()
    _node(module_url, """
const {decodeSpectralData,sameViewport}=await import('MODULE');
const body=Buffer.from('FRAME','base64');
const tail=Buffer.concat([Buffer.from([42]),body]).subarray(1);
const result=decodeSpectralData(tail);
assert.equal(result.dataset.label,'Δ');
assert.deepEqual([...result.plane.values],[1+2**-50,NaN,0,-3]);
assert.equal(decodeSpectralData(tail.subarray(0,-1)).plane.state,'unavailable');
const selection={display_mode:'map',condition_axis:'rabi',panel_key:'T',window:[0,1]};
assert.ok(sameViewport(result.plane,selection));
for(const change of [{condition_axis:'parameter'},{panel_key:'OD'},{window:[.1,1]},{display_mode:'curves'}])
  assert.ok(!sameViewport(result.plane,{...selection,...change}));
""".replace("MODULE", module_url).replace("FRAME", data))


def test_direct_canvas_flips_physical_y_hatches_missing_and_keeps_native_keyboard(module_url):
    _map_node(module_url, r"""
const host=new Node('div'),chosen=[];
const rows=[1,4].map(value=>({id:String(value),label:String(value),parameter:{value},
  x:[0,2],observables:{T:[1,2]}}));
const dataset={axis:{label:'X',unit:'MHz'},varied:{label:'Power',unit:'mW'},series:rows};
const panel={key:'q',title:'Transmission',y_label:'T',unit:'1',
  curves:rows.map(row=>({series_id:row.id,observable:'T'}))};
const selection={series_id:'1',x:0,panel_key:'q',display_mode:'map',window:[0,2]};
const plane={panel:'q',window:[0,2],axis:'parameter',state:'ready',width:2,height:2,
  maxWidth:2,maxHeight:2,nx:2,ny:2,values:new Float64Array([0,NaN,1,2])};
const base=Node.prototype.getContext;
let image;
Node.prototype.getContext=function(){return {...base(),
  getImageData(x,y,width,height){return {width,height,data:new Uint8ClampedArray(width*height*4)};},
  putImageData(bitmap){image=bitmap;}};};
const svg=spectrumMap(host,{palette,dataset,panel,selection,window:selection.window,plane,
  onKeyboardSelect:(...args)=>chosen.push(args)});
const pixel=(x,y)=>[...image.data.slice(4*(image.width*y+x),4*(image.width*y+x+1))];
assert.equal(pixel(500,200)[3],0);
assert.equal(pixel(10,200)[3],255);
assert.notDeepEqual(pixel(10,10),pixel(10,200));
assert.ok(host.querySelector('.sc-map-missing'));
assert.equal(svg.querySelector('.sc-map-selection').attrs.height,'1');
assert.equal(painted.length,1);
svg.events.keydown({key:'ArrowUp',preventDefault(){}});
assert.deepEqual(chosen,[['4',0]]);
""")
