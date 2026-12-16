"""Actual bundled map sampler and drawing retain native coordinates and gaps."""
import json

import pytest

from gabes_ui.spectral_compare import _map_palette
from test_spectrum_presentation import module_url, _node


def _map_node(module_url, body, base="light"):
    _node(module_url, "const palette=" + json.dumps(_map_palette(base)) + ";" + r"""
globalThis.window={devicePixelRatio:1};
const painted=[],strokes=[];
Node.prototype.getContext=function(){return {
  scale(){},clearRect(){},save(){},restore(){},beginPath(){},rect(){},clip(){},moveTo(){},lineTo(){},
  stroke(){strokes.push(this.strokeStyle);},
  fillRect(...args){painted.push({fill:this.fillStyle,args});}
};};
""" + body)



def test_native_nonuniform_coordinates_and_blank_cells(module_url):
    _node(module_url,r"""
const block={varied:{key:'power',label:'Power',unit:'mW'},series:[
  {id:'a',label:'A',parameter:{value:1},x:[-3,0,3],observables:{T:[.2,.8,.2]}},
  {id:'b',label:'B',parameter:{value:4},x:[-2,.25,2],observables:{T:[.1,null,.1]}}
],sweep:{requested_values:[1,2,4]}};
const panel={curves:[{series_id:'a',observable:'T'},{series_id:'b',observable:'T'}]};
const before=JSON.stringify(block),data=conditionMapRows(block,panel);
assert.deepEqual(data.rows.map(row=>row.value),[1,2,4]);assert.equal(data.numeric,true);
const native=conditionMapSample(data.rows,.2,4);
assert.equal(native.point.x,.25);assert.equal(native.point.y,null);
assert.equal(conditionMapSample(data.rows,2.5,4).point.x,null);
assert.equal(conditionMapSample(data.rows,0,2).scope.status,'not calculated');
assert.equal(conditionMapSample(data.rows,.1,1).point.y,.8);
assert.deepEqual(mapNativeCells(data.rows[2].curve).map(cell=>[cell.low,cell.high]),[[-2,-.875],[-.875,1.125],[1.125,2]]);
assert.equal(JSON.stringify(block),before);
assert.deepEqual(mapColorLimits(data.rows),[.1,.8]);
const categorical=conditionMapRows({series:block.series.map((row,i)=>({...row,parameter:{value:['D1','D2'][i]}}))},panel);
assert.equal(categorical.numeric,false);assert.deepEqual(categorical.rows.map(row=>row.coordinate),[0,1]);
""")


def test_canvas_and_svg_use_native_cells_shared_scale_and_keyboard_samples(module_url):
    _map_node(module_url,r"""
const dataset={axis:{label:'Detuning',unit:'MHz'},varied:{label:'Power',unit:'mW'},series:[
  {id:'a',label:'A',parameter:{value:1},x:[-3,0,3],observables:{T:[.1,.9,.1]}},
  {id:'b',label:'B',parameter:{value:4},x:[-2,.25,2],observables:{T:[.2,null,.2]}}
]};
const panel={title:'Transmission',y_label:'T',unit:'1',curves:[{series_id:'a',observable:'T'},{series_id:'b',observable:'T'}]};
dataset.map_guides=[{x_per_y:1,x_offset:-2,label:'Guide'}];
const selection={series_id:'a',x:0},chosen=[],host=new Node('div');
const svg=spectrumMap(host,{palette,dataset,panel,window:[-3,3],selection,onKeyboardSelect:(...args)=>chosen.push(args)});
finiteSvg(svg);const n=svg._navigation;
assert.equal(painted.length,6); // background + three A cells + two finite B cells
const colored=painted.slice(1);assert.ok(colored.every(cell=>cell.args.every(Number.isFinite)));
assert.ok(colored.every(cell=>cell.args.every(Number.isInteger))); // no fractional raster seams
assert.equal(colored[0].args[0]+colored[0].args[2],colored[1].args[0]);
assert.equal(colored[1].args[0]+colored[1].args[2],colored[2].args[0]);
const bCells=colored.slice(3);
assert.ok(bCells.every(cell=>cell.args[0]>n.left)); // B cannot extend to A's -3
svg.events.keydown({key:'ArrowUp',preventDefault(){}});
assert.deepEqual(chosen.at(-1),['b',.25]);
svg.events.keydown({key:'ArrowRight',preventDefault(){}});
assert.deepEqual(chosen.at(-1),['a',3]);
n.mark({series_id:'b',x:.25});finiteSvg(svg);
const rect=svg.querySelector('.sc-map-selection');assert.equal(rect.attrs.visibility,'visible');
assert.equal(svg.querySelector('.sc-map-frame').attrs.d,`M${n.left},${n.top}V${n.bottom}H${n.right}V${n.top}Z`);
assert.ok(host.querySelector('.sc-map-missing'));
const tabs=svg.querySelectorAll('.sc-row-marker');
assert.equal(tabs.length,2);
assert.equal(tabs[0].attrs.y,tabs[1].attrs.y);
assert.equal(Number(tabs[0].attrs.y)+4.5,Number(rect.attrs.y)+Number(rect.attrs.height)/2);
const outlines=svg.querySelectorAll('.sc-map-outline');
assert.equal(outlines.length,3);
for(const [i,name] of ['guide','selection','cursor'].entries()){
  const front=svg.querySelector('.sc-map-'+name).attrs, back=outlines[i].attrs;
  assert.notEqual(front.stroke,back.stroke);
  assert.equal(Number(back['stroke-width']),Number(front['stroke-width'])+2);
  for(const attr of ['x','x1','x2','y','y1','y2','height','visibility','stroke-dasharray'])
    assert.equal(back[attr],front[attr]);
}
n.mark({series_id:'unavailable',x:100});
assert.ok(tabs.every(tab=>tab.attrs.visibility==='hidden'));
assert.equal(outlines[1].attrs.visibility,'hidden');
assert.equal(outlines[2].attrs.visibility,'hidden');
assert.deepEqual(mapColorLimits([{curve:{y:[0,-1,null,1,100]}}],true),[1,100]);
const large={curve:{y:Array.from({length:200001},(_,i)=>i)}};
assert.deepEqual(mapColorLimits([large]),[0,200000]);
""")


def test_alternate_rabi_axis_keeps_native_parameter_and_pending_identity(module_url):
    _node(module_url,r"""
const dataset={varied:{label:'Coupling power',unit:'mW'},condition_axes:[
  {key:'parameter',label:'Coupling power',unit:'mW'},
  {key:'coupling_rabi',label:'Effective Rabi',unit:'MHz',transform:{factor:3,exponent:.5}}
],series:[{id:'p1',label:'P1',parameter:{value:1},coordinates:{coupling_rabi:3},x:[-1,0,1],observables:{T:[.2,.8,.2]}},
{id:'p4',label:'P4',parameter:{value:4},coordinates:{coupling_rabi:6},x:[-2,0,2],observables:{T:[.2,.9,.2]}}],sweep:{requested_values:[1,2,4]}};
const before=JSON.stringify(dataset),panel={curves:[{series_id:'p1',observable:'T'},{series_id:'p4',observable:'T'}]};
const data=conditionMapRows(dataset,panel,'coupling_rabi');
assert.deepEqual(data.rows.map(row=>row.coordinate),[3,3*Math.sqrt(2),6]);
assert.equal(data.rows[2].value,4);assert.equal(data.rows[2].id,'p4');
assert.equal(conditionMapSample(data.rows,0,6).row.value,4);
assert.equal(data.axis.unit,'MHz');assert.equal(JSON.stringify(dataset),before);
""")


def test_selected_condition_navigation_uses_its_grid_not_the_union(module_url):
    _node(module_url,r"""
const {conditionNavigationGrid}=await import('MODULE');
const data={series:[{id:'a',x:[-3,0,3]},{id:'b',x:[-1,.1,1]}]},union=[-3,-1,0,.1,1,3];
assert.deepEqual(conditionNavigationGrid(data,'a',union),[-3,0,3]);
assert.deepEqual(conditionNavigationGrid(data,'b',union),[-1,.1,1]);
assert.strictEqual(conditionNavigationGrid(data,'missing',union),union);
""".replace('MODULE',module_url))


def test_sparse_if_map_paints_only_native_points_and_keeps_unsolved_space_blank(module_url):
    _map_node(module_url,r"""
const block={axis:{label:'Optical frequency',unit:'MHz'},varied:{label:'RF',unit:'MHz'},series:[
 {id:'off',label:'RF off',parameter:{value:0},x:[-4,0,4],observable_x:{asd:[]},observables:{asd:[]}},
 {id:'on',label:'RF on',parameter:{value:4},x:[-4,0,4],observable_x:{asd:[-1,1]},observables:{asd:[12,14]}}
]};
const panel={key:'asd',title:'ASD',y_label:'Field ASD',unit:'nV/cm/√Hz',scale:'log',sampled_only:true,
 curves:[{series_id:'off',observable:'asd'},{series_id:'on',observable:'asd'}]};
const before=JSON.stringify(block),rows=conditionMapRows(block,panel).rows;
assert.deepEqual(rows[1].curve.x,[-1,1]);
assert.equal(conditionMapSample(rows,0,4,.01).scope.status,'not evaluated');
assert.deepEqual(conditionMapSample(rows,1.001,4,.01).point,{x:1,y:14});
const svg=spectrumMap(new Node('div'),{palette,dataset:block,panel,window:[-4,4],selection:{series_id:'on',x:1},onKeyboardSelect(){}});
assert.equal(painted.length,1);
assert.ok(!svg.parentElement.parentElement.querySelector('.sc-map-missing'));
assert.equal(svg.querySelectorAll('.sc-map-native-point').length,2);finiteSvg(svg);
assert.equal(JSON.stringify(block),before);
""")


def test_optional_curves_and_each_observable_grid_remain_native(module_url):
    _node(module_url,r"""
const {panelCurves}=await import('MODULE');
const block={series:[{id:'nominal',label:'Nominal',x:[-4,0,4],observable_x:{response:[-.2,.7]},
observables:{T:[.2,.8,.2],response:[2,3]},overlays:{residual:{panel:'T',label:'Residual',x:[-4,0,4],y:[.3,.7,.3]}}},
{id:'scenario',label:'Assumed scenario',x:[-4,0,4],observables:{T:[.1,.9,.1]}}]};
const before=JSON.stringify(block);
const panel={key:'T',curves:[{series_id:'nominal',observable:'T'},
{series_id:'scenario',observable:'T',optional_overlays:['opacity']}]};
assert.equal(panelCurves(block,panel).length,1);
const curves=panelCurves(block,panel,['opacity','residual'],'nominal');assert.equal(curves.length,3);
assert.strictEqual(curves[0].y,block.series[0].observables.T);assert.equal(curves[2].label,'Residual');
const response=panelCurves(block,{curves:[{series_id:'nominal',observable:'response'}]});
assert.deepEqual(response[0].x,[-.2,.7]);assert.equal(response[0].color,curves[0].color);
assert.equal(JSON.stringify(block),before);
""".replace('MODULE',module_url))


def test_wrapped_phase_and_sparse_paths_never_draw_false_connecting_lines(module_url):
    _node(module_url,r"""
const x=[0,1,2],phase=[179,-179,-170],before=[...phase];
const {svg}=drawing({grid:x,index:1,xlim:[0,2],ylim:[-180,180],cursor:false,
 series:[{x,y:phase,color:'phase',label:'Wrapped phase',cyclic_period:360}]});
const path=descendants(svg).find(n=>n.tag==='path' && n.attrs.stroke==='phase');
assert.equal((path.attrs.d.match(/M/g)||[]).length,2); // break at the ±180° wrap
assert.equal((path.attrs.d.match(/L/g)||[]).length,1);assert.deepEqual(phase,before);
const sparse=drawing({grid:x,index:1,xlim:[0,2],ylim:[0,4],cursor:false,
 series:[{x,y:[1,2,3],color:'sparse',label:'Sparse IF samples',points_only:true}]});
const points=descendants(sparse.svg).find(n=>n.tag==='path' && n.attrs.stroke==='sparse');
assert.ok(!points.attrs.d.includes('L'));finiteSvg(sparse.svg);
""")


def test_selected_and_optimum_markers_are_distinct_without_changing_samples(module_url):
    _node(module_url,r"""
const x=[1],y=[2],before=JSON.stringify([x,y]);
const selected=drawing({grid:x,index:0,xlim:[0,2],ylim:[0,3],cursor:false,
series:[{x,y,color:'native',label:'Selected',markers:true,point_kind:'selected'}]});
assert.ok(descendants(selected.svg).some(n=>n.tag==='circle' && n.attrs.r==='5' && n.attrs.fill==='var(--g-ground)'));
const optimum=drawing({grid:x,index:0,xlim:[0,2],ylim:[0,3],cursor:false,
series:[{x,y,color:'native',label:'Sampled optimum',markers:true,point_kind:'optimum'}]});
assert.ok(descendants(optimum.svg).some(n=>n.tag==='path' && n.attrs.fill==='var(--g-ground)' && n.attrs.d.endsWith('Z')));
finiteSvg(optimum.svg);assert.equal(JSON.stringify([x,y]),before);
""")


def test_empty_map_has_no_invented_numeric_color_range(module_url):
    _map_node(module_url,r"""
const data={axis:{label:'Optical frequency',unit:'MHz'},varied:{label:'IF',unit:'kHz'},series:[
{id:'empty',label:'RF off',parameter:{value:40},x:[-1,0,1],observable_x:{asd:[]},observables:{asd:[]},unavailable_observables:{asd:'RF off'}}]};
const panel={title:'ASD',y_label:'Field ASD',unit:'nV/cm/√Hz',scale:'log',curves:[{series_id:'empty',observable:'asd'}]},host=new Node('div');
spectrumMap(host,{palette,dataset:data,panel,window:[-1,1],selection:{series_id:'empty',x:0},onKeyboardSelect(){}});
const legend=host.querySelector('.sc-map-key');
assert.ok(legend.children.some(node=>node.textContent==='No finite samples for this quantity.'));
assert.ok(!legend.children.some(node=>node.tag==='i'));
assert.equal(conditionMapSample(conditionMapRows(data,panel).rows,0,40).scope.status,'RF off');
""")

@pytest.mark.parametrize("base", ["light", "dark"])
def test_map_pixels_match_legend_for_native_limits_zero_gaps_and_phase_wrap(module_url, base):
    _map_node(module_url, r"""
const rgb=hex=>'rgb('+[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)).join(',')+')';
function draw(values, options, stops, expected){
  const row={id:'a',label:'A',parameter:{value:1},x:values.map((v,i)=>i),observables:{T:values}};
  const dataset={axis:{label:'Frequency',unit:'MHz'},varied:{label:'Power',unit:'mW'},series:[row]};
  const panel={title:'Signal',y_label:'T',unit:'1',curves:[{series_id:'a',observable:'T'}],...options};
  const selection={series_id:'a',x:0},host=new Node('div'),before=JSON.stringify(dataset);
  painted.length=0;strokes.length=0;
  const svg=spectrumMap(host,{palette,dataset,panel,window:[0,values.length-1],selection,onKeyboardSelect(){}});
  const ramp=host.querySelector('.sc-map-key').children.find(n=>n.tag==='i');
  assert.equal(ramp.style.background,'linear-gradient(to right,'+stops.join(',')+')');
  assert.equal(painted[0].fill,palette.missing);
  assert.deepEqual(strokes,[palette.hatch]);
  assert.deepEqual(painted.slice(1).map(cell=>cell.fill),expected.map(i=>rgb(stops[i])));
  assert.equal(JSON.stringify(dataset),before);finiteSvg(svg);
}
draw([0,1,2,3],{},palette.sequential,[0,1,2,3]);
draw([1,10,100,1000,0],{scale:'log'},palette.sequential,[0,1,2,3]);
draw([-1,0,null,1],{reference:0},palette.diverging,[0,1,2]);
draw([-2,-1,0,1,2],{cyclic_period:4},palette.cyclic,[0,1,2,3,0]);
""", base)


def test_compound_dashes_reach_inspector_and_legend_swatch(module_url):
    _node(module_url,r"""
const block={series:Array.from({length:8},(_,i)=>({id:String(i),label:'C'+i,x:[0,1],observables:{T:[0,1]}}))};
const curves=plottedCurves(block,{curves:block.series.map(row=>({series_id:row.id,observable:'T'}))});
assert.equal(new Set(curves.map(c=>c.dash)).size,8);
assert.deepEqual(curves.slice(0,3).map(c=>c.color),['var(--g-teal)','var(--g-burgundy)','var(--g-cobalt)']);
const {host,svg}=drawing({grid:[0,1],index:0,xlim:[0,1],ylim:[0,1],series:curves});
const swatches=host.querySelectorAll('.mc-swatch');
assert.equal(swatches.length,curves.length);
curves.forEach((curve,i)=>{
  const path=descendants(svg).find(n=>n.tag==='path' && n.attrs.stroke===curve.color);
  const line=swatches[i].children[0];
  assert.equal(line.attrs.stroke,path.attrs.stroke);
  assert.equal(line.attrs['stroke-dasharray'],path.attrs['stroke-dasharray']);
});
""")

def test_warning_strip_and_zoom_handles_do_not_cover_the_curves(module_url):
    _node(module_url, r"""
const grid=[0,1,2,3,4],curve={x:grid,y:[0,1,0,1,0],label:'Stokes',color:'native',
  sample_status:['available','available outside approximation screens','available','unavailable','available']};
const {svg}=drawing({grid,index:1,xlim:[0,4],ylim:[0,1],band:[0,4],series:[curve]});
const n=svg._navigation,band=svg.querySelector('.mc-nav-window');
assert.equal(band.attrs.fill,'none');
const {zoomHandle}=await import('MODULE');
const mid=(n.top+n.bottom)/2;
assert.equal(zoomHandle(n,n.left-2,mid,[0,4]),'left');
assert.equal(zoomHandle(n,n.right+2,mid,[0,4]),'right');
assert.equal(zoomHandle(n,n.left,mid+9,[0,4]),null);
const handles=svg.querySelectorAll('.mc-nav-edge');
assert.equal(handles.length,2);
for(const h of handles)h.dataset.side=h.attrs['data-side'];
const strips=svg.querySelectorAll('.mc-sample-warning');
assert.equal(strips.length,2);
for(const [i,strip] of strips.entries()){
  assert.ok(Number(strip.attrs.y)>n.bottom);
  assert.ok(Number(strip.attrs.height)<=4);
  near(Number(strip.attrs.x),n.sx(.5+i*2));
  near(Number(strip.attrs.width),n.sx(1)-n.sx(0));
}
previewMarkers(svg,[1,3],2);
near(Number(band.attrs.x),n.sx(1));
near(Number(band.attrs.width),n.sx(3)-n.sx(1));
assert.equal(zoomHandle(n,n.sx(1),mid,[1,3]),'left');
assert.equal(handles[0].attrs.transform,'translate('+n.sx(1)+' 0)');
assert.equal(handles[1].attrs.transform,'translate('+n.sx(3)+' 0)');
finiteSvg(svg);
""".replace('MODULE',module_url))


def test_quantity_visibility_tracks_native_observables_without_losing_conditions(module_url):
    _node(module_url, r"""
const {hasPlottableSamples,comparisonHeading}=await import('MODULE');
const block={title:'EIT · Power comparison',varied:{label:'Power'},
  series:Array.from({length:6},(_,i)=>({id:String(i),label:'QWP '+i,x:[0,1],
    observables:{rotation:i?[null,null]:[0,null],transmission:[i,1]}}))};
const before=JSON.stringify(block);
const inspect=(key,panel={})=>plottedCurves(block,{curves:block.series.map(c=>({series_id:c.id,observable:key}))})
  .filter(c=>hasPlottableSamples(c,panel));
assert.deepEqual(inspect('rotation').map(c=>c.condition_id),['0']);
assert.equal(inspect('transmission').length,6);
assert.equal(hasPlottableSamples({y:[0,null]},{scale:'log'}),false);
assert.equal(comparisonHeading(block,{y_label:'Transmission'}),'EIT · Transmission');
assert.equal(comparisonHeading({title:'EIT · Detuning map'},{y_label:'T'}),'EIT · Detuning map');
assert.equal(JSON.stringify(block),before);
""".replace('MODULE',module_url))


def test_map_edits_coalesce_until_same_grid_confirms_applied_condition(module_url):
    _node(module_url, r"""
const {mapDelivery,nextMapSelection}=await import('MODULE');
const data={workspace:'probe sweep',revision:'grid 1',context:'p1',selection:{series_id:'A'}};
const state=mapDelivery(null,data);
const first=nextMapSelection(state,{series_id:'B',x:1});
assert.deepEqual(first,{series_id:'B',x:1,context:'p1',mapEvent:1});
for(let i=2;i<24;i++)assert.equal(nextMapSelection(state,{series_id:'C',x:i}),null);
// A fragment render alone has not applied the new physical input yet.
assert.equal(nextMapSelection(mapDelivery(state,{...data,mapAck:null})),null);
const applied={...data,context:'p2',selection:{series_id:'B'},mapAck:1};
const next=nextMapSelection(mapDelivery(state,applied));
assert.deepEqual(next,{series_id:'C',x:23,context:'p2',mapEvent:2});
assert.equal(nextMapSelection(state,{series_id:'C',x:24}),null);
// No queued click can override new scan settings or a manual condition change.
for(const change of [{workspace:'other axis'},{revision:'grid 2'},{context:'p3'},{mapAck:2}]){
  const replacement=mapDelivery(state,{...applied,...change});
  assert.equal(nextMapSelection(replacement),null);
  assert.equal(replacement.inflight,null);
}
// A duplicate acknowledgment cannot finish a newer request.
assert.equal(nextMapSelection(mapDelivery(state,applied)),null);
const confirmed={...data,context:'p3',selection:{series_id:'C'},mapAck:2};
const last=nextMapSelection(mapDelivery(state,confirmed));
assert.deepEqual(last,{series_id:'C',x:24,context:'p3',mapEvent:3});
mapDelivery(state,{...confirmed,mapAck:3});
assert.equal(state.inflight,null);
assert.equal(nextMapSelection(state),null);
""".replace('MODULE',module_url))


def test_map_row_change_keeps_plot_mounted_until_app_acknowledges(monkeypatch):
    from types import SimpleNamespace

    from gabes_ui import spectral_compare as workspace

    scheme = SimpleNamespace(name='demo', param_schema=lambda: [
        SimpleNamespace(name='power', choices=None, vmin=0, vmax=100)])
    rows = [dict(id=str(p), x=[0., 1.], parameter=dict(key='power', value=p)) for p in (2, 4)]
    data = dict(scheme='demo', axis={}, varied=dict(key='power'), series=rows, panels=[dict(key='T')])
    incoming = dict(context='power-2', series_id='4', x=1., mapEvent=17, display_mode='map')
    session = {'spectral-demo': {'selection': incoming}}
    calls = []
    monkeypatch.setattr(workspace.st, 'session_state', session)
    monkeypatch.setattr(workspace, '_COMPONENT', lambda **kwargs: calls.append(kwargs['data']))
    monkeypatch.setattr(workspace.st, 'rerun', lambda scope: calls.append(scope))
    workspace._render_plot(data, 'power-2', scheme=scheme, params={'power': 2}, workspace='sweep')
    first_payload = json.loads(calls[0].decode('utf-8')) if isinstance(calls[0], bytes) else calls[0]
    assert first_payload['mapAck'] is None and calls[1] == 'app'
    assert session['demo__power'] == 4
    selected = workspace._render_plot(data, 'power-4', scheme=scheme, params={'power': 4}, workspace='sweep')
    last_payload = json.loads(calls[-1].decode('utf-8')) if isinstance(calls[-1], bytes) else calls[-1]
    assert len(calls) == 3 and last_payload['mapAck'] == 17
    assert last_payload['workspace'] == first_payload['workspace'] == 'sweep'
    assert last_payload['selection'] == selected
    assert selected['series_id'] == '4' and selected['x'] == 1 and selected['display_mode'] == 'map'
    assert 'mapEvent' not in selected


def test_extra_native_map_rows_do_not_enter_the_comparison_curves(module_url):
    _node(module_url, r"""
const {withMapSamples,panelCurves,conditionNavigationGrid}=await import('MODULE');
const row=(id,p,x)=>({id,label:id,parameter:{value:p},x,observables:{T:[.4,.8]},readouts:[]});
const base={series:[row('a',1,[0,1]),row('b',2,[0,1])],
 panels:[{key:'transmission',curves:['a','b'].map(series_id=>({series_id,observable:'T'}))}]};
assert.equal(withMapSamples(base),base);
const raw={...base,map_series:[row('mid',1.25,[.137,.88]),row('extra',1.5,[.7,1])]};
const before=JSON.stringify(raw),block=withMapSamples(raw),panel=block.panels[0];
const rows=conditionMapRows(block,panel).rows;
assert.deepEqual(rows.map(r=>r.id),['a','mid','extra','b']);
assert.equal(conditionMapSample(rows,.14,1.25).point.x,.137);
assert.deepEqual(conditionNavigationGrid(block,'mid',[]),[.137,.88]);
const ids=mode=>panelCurves(block,panel,[],'mid',mode).map(c=>c.condition_id);
assert.deepEqual(ids('all'),['a','b','mid','extra']);
assert.deepEqual(ids('selected'),['a','b','mid']);
assert.deepEqual(ids(undefined),['a','b']);
assert.equal(JSON.stringify(raw),before);
""".replace('MODULE',module_url))


def test_map_only_selection_returns_to_base_legend_without_an_orphan_overlay(module_url):
    _node(module_url, r"""
const {withMapSamples,panelCurves,comparisonLegend}=await import('MODULE');
const row=value=>({id:String(value),label:String(value),parameter:{value},x:[0,1],
  observables:{T:[.1,.5]},overlays:{residual:{panel:'T',label:'Residual',x:[0,1],y:[.2,.6]}}});
const series=Array.from({length:9},(_,i)=>row(i+1)),extra=row(1.25);
const dataset=withMapSamples({series,map_series:[extra],
  panels:[{key:'T',curves:series.map(r=>({series_id:r.id,observable:'T'}))}]});
const panel=dataset.panels[0],selected={series_id:extra.id,display_mode:'map',overlays:['residual']};
const before=JSON.stringify(dataset);
const inMap=comparisonLegend(dataset,panel,selected);
assert.equal(inMap.caption,'10 of 10 conditions available');
assert.deepEqual(inMap.items.map(c=>c.label),['1.25','Residual']);
selected.display_mode='curves';
const inCurves=comparisonLegend(dataset,panel,selected);
assert.equal(inCurves.caption,'9 of 9 conditions available · Selected condition on map only');
const baseIds=series.map(r=>r.id);
assert.deepEqual(inCurves.items.map(c=>c.condition_id),baseIds);
assert.deepEqual(panelCurves(dataset,panel,selected.overlays,selected.series_id).map(c=>c.condition_id),baseIds);
assert.deepEqual(comparisonLegend(dataset,panel,{...selected,series_id:'1'}).items.map(c=>c.label),['1','Residual']);
selected.display_mode='map';
assert.deepEqual(comparisonLegend(dataset,panel,selected),inMap);
assert.equal(selected.series_id,extra.id);
assert.equal(JSON.stringify(dataset),before);
""".replace('MODULE',module_url))
