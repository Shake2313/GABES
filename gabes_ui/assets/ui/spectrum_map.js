// Scientific map cells own their native x coordinates. No interpolation, shared
// array index, display offset or normalization enters the sampled values.
export function conditionMapRows(dataset, panel, conditionAxis='parameter') {
  const axis=dataset.condition_axes?.find(axis=>axis.key===conditionAxis);
  const coordinate=value=>axis?.transform ? axis.transform.factor*Math.pow(value,axis.transform.exponent) : value;
  const definitions=new Map(panel.curves.map(c=>[c.series_id,c]));
  const rows=dataset.series.filter(c=>definitions.has(c.id)).map(condition=>{
    const definition=definitions.get(condition.id),parameter=condition.parameter || {};
    return {id:condition.id,label:condition.label,value:parameter.value,displayValue:condition.coordinates?.[conditionAxis] ?? coordinate(parameter.value),condition,
      curve:{x:condition.observable_x?.[definition.observable] || condition.x,y:condition.observables[definition.observable],points_only:panel.sampled_only,
        unavailable_reason:condition.unavailable_observables?.[definition.observable],
        sample_status:condition.sample_status,sample_reasons:condition.sample_reasons,
        observable_status:condition.observable_status?.[definition.observable]}};
  });
  for(const value of dataset.sweep?.requested_values || [])if(!rows.some(row=>row.value===value))
    rows.push({id:null,value,displayValue:coordinate(value),label:String(value)+(dataset.varied?.unit?' '+dataset.varied.unit:''),condition:null,curve:{x:[],y:[]}});
  const numeric=rows.length>1 && rows.every(row=>typeof row.displayValue==='number' && Number.isFinite(row.displayValue)) && new Set(rows.map(row=>row.displayValue)).size===rows.length;
  if(numeric)rows.sort((a,b)=>a.displayValue-b.displayValue);
  rows.forEach((row,i)=>{row.coordinate=numeric?row.displayValue:i;});
  return {rows,numeric,axis:axis || dataset.varied};
}

export function mapNativeCells(curve) {
  return curve.x.map((x,i)=>({x,y:curve.y[i],
    low:i?(curve.x[i-1]+x)/2:x,
    high:i+1<curve.x.length?(x+curve.x[i+1])/2:x}));
}

export function conditionMapSample(rows, x, coordinate, tolerance=0) {
  if(!rows.length)return null;
  let row=rows[0];
  for(const candidate of rows)if(Math.abs(candidate.coordinate-coordinate)<Math.abs(row.coordinate-coordinate))row=candidate;
  if(!row.condition)return {row,point:{x:null,y:null},scope:{status:'not calculated',reasons:[]}};
  if(row.curve.unavailable_reason)return {row,point:{x:null,y:null},scope:{status:row.curve.unavailable_reason,reasons:[]}};
  if(row.curve.points_only && row.curve.x.length){
    const native=row.curve.x[nearestSample(row.curve.x,x)];
    if(Math.abs(native-x)>tolerance)return {row,point:{x:null,y:null},scope:{status:'not evaluated',reasons:[]}};
    x=native;
  }
  const point=curveSample(row.curve,[],x);
  return {row,point,scope:sampleScope(row.curve,[],point.x)};
}

export function mapColorLimits(rows, logarithmic=false) {
  const values=rows.flatMap(row=>row.curve.y).filter(v=>Number.isFinite(v) && (!logarithmic || v>0));
  return mapLimits(values,logarithmic);
}

function mapLimits(values, logarithmic) {
  if(!values.length)return logarithmic?[1,10]:[0,1];
  let low=Infinity,high=-Infinity;for(const value of values){low=Math.min(low,value);high=Math.max(high,value);}
  if(low===high){const pad=Math.abs(low)*.05 || 1;low=logarithmic?low/2:low-pad;high=logarithmic?high*2:high+pad;}
  return [low,high];
}

// The legend and pixels use the same ordered sRGB stops. Retain the native
// limits, symmetric zero and phase seam independently of the colour choice.
function mapRamp(stops, [low,high], logarithmic, diverging, period) {
  const colors=stops.map(hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)));
  const extent=Math.max(Math.abs(low),Math.abs(high));
  const start=logarithmic?Math.log(low):low, span=(logarithmic?Math.log(high):high)-start;
  return (value,pixels,offset)=>{
    let fraction;
    if(period)fraction=((value+period/2)%period+period)%period/period;
    else if(diverging)fraction=.5+.5*value/extent;
    else fraction=((logarithmic?Math.log(value):value)-start)/span;
    const pos=Math.max(0,Math.min(1,fraction))*(colors.length-1);
    const i=Math.min(colors.length-2,Math.floor(pos)), t=pos-i;
    if(pixels){
      for(let k=0;k<3;k++)pixels[offset+k]=Math.round(colors[i][k]+(colors[i+1][k]-colors[i][k])*t);
      pixels[offset+3]=255;
      return;
    }
    return 'rgb('+colors[i].map((v,k)=>Math.round(v+(colors[i+1][k]-v)*t)).join(',')+')';
  };
}

function mapBackground(ctx, palette, left, top, right, bottom, pointsOnly) {
  ctx.fillStyle=palette.missing;
  ctx.fillRect(left,top,right-left,bottom-top);
  if(pointsOnly)return;
  // Paint the hatch first. Every evaluated cell, including zero, covers it.
  ctx.save();
  ctx.beginPath();
  ctx.rect(left,top,right-left,bottom-top);
  ctx.clip();
  ctx.beginPath();
  for(let x=left-(bottom-top);x<right;x+=9){
    ctx.moveTo(x,bottom);
    ctx.lineTo(x+(bottom-top),top);
  }
  ctx.strokeStyle=palette.hatch;
  ctx.stroke();
  ctx.restore();
}

// Only ready planes have a binary tail. Retain the native dataset verbatim.
export function decodeSpectralData(raw) {
  const bytes=ArrayBuffer.isView(raw)?new Uint8Array(raw.buffer,raw.byteOffset,raw.byteLength):
    Object.prototype.toString.call(raw)==='[object ArrayBuffer]'?new Uint8Array(raw):null;
  if(!bytes || bytes.length<8 || bytes[0]!==71 || bytes[1]!==68 || bytes[2]!==77 || bytes[3]!==49)
    return decodeComponentData(raw);
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const offset=8+view.getUint32(4,true);
  const data=decodeComponentData(bytes.subarray(8,offset)), plane=data.plane;
  const count=plane.nx*plane.ny;
  if(bytes.length!==offset+8*count){plane.state='unavailable';return data;}
  plane.values=new Float64Array(count);
  for(let i=0;i<count;i++)plane.values[i]=view.getFloat64(offset+8*i,true);
  return data;
}

export function sameViewport(plane, selection) {
  return plane && selection.display_mode==='map' && plane.panel===selection.panel_key &&
    plane.axis===(selection.condition_axis || 'parameter') &&
    plane.window.every((x,i)=>x===selection.window[i]);
}

function planeColumn(plane, fraction, frequency) {
  const grid=plane.nativeX;
  if(grid)return frequency<grid[0] || frequency>grid.at(-1)?-1:nearestSample(grid,frequency);
  return Math.min(plane.nx-1,Math.floor(fraction*plane.nx));
}

// Native-X planes use the same nearest-frequency rule as the selectable cut.
// The array starts at low Y. Canvas rows start at the top.
function paintPlane(ctx,plane,color,logarithmic,sx,left,top,right,bottom,dpr) {
  const x0=Math.round(left*dpr), y0=Math.round(top*dpr);
  const w=Math.round(right*dpr)-x0,h=Math.round(bottom*dpr)-y0;
  if(plane.image?.width===w && plane.image.height===h){
    ctx.putImageData(plane.image,x0,y0);
    return plane.gaps;
  }
  const image=ctx.getImageData(x0,y0,w,h);
  const columns=Array.from({length:w},(_,i)=>{
    const f=(i+.5)/w;
    return planeColumn(plane,f,sx.inverse(left+(right-left)*f));
  });
  let gaps=false;
  for(let j=0;j<h;j++){
    const row=Math.floor((h-j-.5)*plane.ny/h)*plane.nx;
    for(let i=0;i<w;i++){
      const k=columns[i],value=plane.values[row+k];
      if(k<0 || !Number.isFinite(value) || (logarithmic && value<=0)){gaps=true;continue;}
      color(value,image.data,4*(j*w+i));
    }
  }
  ctx.putImageData(image,x0,y0);
  plane.image=image;
  plane.gaps=gaps;
  return gaps;
}

function planeSample(plane,axis,sx,sy,p,left,top,right,bottom,rows) {
  const i=planeColumn(plane,(p.x-left)/(right-left),sx.inverse(p.x));
  const j=Math.min(plane.ny-1,Math.floor((bottom-p.y)*plane.ny/(bottom-top)));
  const x=plane.nativeX?plane.nativeX[i]:sx.inverse(left+(i+.5)*(right-left)/plane.nx);
  const coordinate=sy.inverse(bottom-(j+.5)*(bottom-top)/plane.ny);
  const value=i<0?NaN:plane.values[j*plane.nx+i];
  const label=axis.label+' '+format(coordinate,6)+unitSuffix(axis.unit==='1'?'':axis.unit);
  const scope={status:'Unavailable',reasons:[]};
  if(Number.isFinite(value)){
    scope.status='Click to select the nearest scan sample';
    // Preserve model warnings only when they apply across the condition
    // axis. Never borrow a validity claim from the nearest scan row.
    if(rows.every(row=>row.curve.sample_status)){
      const [first,...others]=rows.map(row=>sampleScope(row.curve,[],x));
      if(first.status && first.status!=='available' && others.every(s=>s.status===first.status)){
        scope.status=first.status;
        scope.reasons=first.reasons.filter(reason=>others.every(s=>s.reasons.includes(reason)));
      }
    }
  }
  return {row:{label},point:{x:Number.isFinite(value)?x:null,y:value},scope};
}

function spectrumMap(host, {dataset,panel,palette,window:range,selection,onKeyboardSelect,plane}) {
  const fig=element('figure',undefined,'mc-figure sc-map-figure');
  const grouped=dataset.display?.all_map_panels;
  const quantity=panel.y_label+(panel.unit && panel.unit!=='1'?' ['+panel.unit+']':'')+(panel.scale==='log'?' · log':'');
  const title=element('figcaption',grouped?quantity:panel.title+' · condition map');
  const surface=element('div',undefined,'sc-map-surface'),canvas=element('canvas');
  canvas.setAttribute('aria-hidden','true');
  const svg=svgNode('svg',{role:'application',tabindex:0,
    'aria-label':panel.title+' condition map. Arrow keys select native samples and calculated conditions.'});
  surface.append(canvas,svg);fig.append(title,surface);host.append(fig);
  const {rows,numeric,axis}=conditionMapRows(dataset,panel,selection.condition_axis);
  const w=Math.max(170,Math.round(host.clientWidth || 360)),h=285;
  const left=w<300?49:65,right=w-15,top=26,bottom=h-39;
  const sx=spectrumScale(range[0],range[1],left,right,dataset.axis.scale==='log' && range[0]>0);
  const ylo=numeric?rows[0].coordinate:-.5,yhi=numeric?rows.at(-1).coordinate:rows.length-.5;
  const sy=spectrumScale(ylo,yhi,bottom,top);
  const dpr=Math.min(2,window.devicePixelRatio || 1);
  const pageWidth=Math.round((right-left)*dpr),pageHeight=Math.round((bottom-top)*dpr);
  const direct=numeric && !panel.sampled_only && !dataset.sweep && !grouped &&
    sameViewport(plane,selection) && plane.state==='ready' && plane.width===Math.min(pageWidth,plane.maxWidth) && plane.height===Math.min(pageHeight,plane.maxHeight);
  canvas.dataset.sampling=direct?'direct':'native';
  if(!direct && sameViewport(plane,selection) && plane.state!=='unavailable'){
    title.textContent=panel.title+' · refining map…';
  }
  if(direct){
    canvas.dataset.nx=plane.nx;canvas.dataset.ny=plane.ny;
    title.textContent=panel.title+(plane.nativeX?' · native frequencies':' · direct map');
  }
  const logarithmic=panel.scale==='log',period=panel.cyclic_period;
  const valid=y=>Number.isFinite(y) && (!logarithmic || y>0);
  const values=direct?(plane.visible ??= plane.values.filter(valid)):null;
  const limits=period?[-period/2,period/2]:direct?mapLimits(values,logarithmic):mapColorLimits(rows,logarithmic);
  const diverging=panel.reference===0 && !logarithmic && !period;
  const hasValues=direct?values.length:rows.some(row=>row.curve.y.some(valid));
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
  const stops=period?palette.cyclic:diverging?palette.diverging:palette.sequential;
  const color=mapRamp(stops,limits,logarithmic,diverging,period);
  mapBackground(ctx,palette,left,top,right,bottom,panel.sampled_only);
  const sampledPoints=[];
  let hasGaps=direct?paintPlane(ctx,plane,color,logarithmic,sx,left,top,right,bottom,dpr):false;
  for(let i=0;i<rows.length;i++){
    const row=rows[i],a=numeric?(i?(rows[i-1].coordinate+row.coordinate)/2:ylo):i-.5;
    const b=numeric?(i+1<rows.length?(row.coordinate+rows[i+1].coordinate)/2:yhi):i+.5;
    row.bounds=[a,b];
    if(direct)continue;
    if(!row.curve.x.length || row.curve.x[0]>range[0] || row.curve.x.at(-1)<range[1])hasGaps=true;
    if(panel.sampled_only || row.curve.x.length===1){
      row.curve.x.forEach((x,j)=>{const y=row.curve.y[j];if(x>=range[0] && x<=range[1] && Number.isFinite(y) && (!logarithmic || y>0))sampledPoints.push({x:sx.forward(x),y:sy.forward(row.coordinate),fill:color(y)});});
      continue;
    }
    for(const cell of mapNativeCells(row.curve)){
      if(cell.high<range[0] || cell.low>range[1])continue;
      if(!Number.isFinite(cell.y) || (logarithmic && cell.y<=0)){hasGaps=true;continue;}
      // Shared boundaries must land on the same device pixel. Fractional canvas
      // rectangles otherwise leave pale seams that resemble spectral structure.
      const pixel=value=>Math.round(value*dpr)/dpr;
      const x1=pixel(sx.forward(Math.max(cell.low,range[0]))),x2=pixel(sx.forward(Math.min(cell.high,range[1])));
      if(!Number.isFinite(x1)||!Number.isFinite(x2))continue;
      const y1=pixel(sy.forward(b)),y2=pixel(sy.forward(a));
      if(x2<=x1 || y2<=y1)continue;
      ctx.fillStyle=color(cell.y);
      ctx.fillRect(x1,y1,x2-x1,y2-y1);
    }
  }
  svg.setAttribute('viewBox',[0,0,w,h].join(' '));
  const add=(tag,attrs,text)=>{const node=svgNode(tag,attrs,text);svg.append(node);return node;};
  // Each indicator crosses both ends of the scale. A sharp opposite-tone
  // stroke behind it keeps the same geometry visible over every cell.
  function indicator(tag, cls, geometry, width=1) {
    const outline=add(tag,{...geometry,class:'sc-map-outline',stroke:'var(--g-ground)',
      'stroke-width':width+2,'pointer-events':'none','aria-hidden':'true'});
    const line=add(tag,{...geometry,class:cls,stroke:ink.cursor,'stroke-width':width,'pointer-events':'none'});
    return [outline,line];
  }
  for(const point of sampledPoints)add('circle',{class:'sc-map-native-point',cx:point.x,cy:point.y,r:3.5,fill:point.fill,stroke:ink.cursor,'stroke-width':.7});
  add('path',{class:'sc-map-frame',d:`M${left},${top}V${bottom}H${right}V${top}Z`,fill:'none',stroke:'var(--g-line-strong)'});
  for(const tick of spectrumXTicks(range[0],range[1],Math.max(2,Math.floor((right-left)/75)),dataset.axis.scale==='log')){
    const px=sx.forward(tick);add('line',{x1:px,x2:px,y1:bottom,y2:bottom+3,stroke:'var(--g-ink-3)'});
    add('text',{x:px,y:bottom+16,'text-anchor':'middle'},format(tick,5));
  }
  const stride=Math.max(1,Math.ceil(rows.length/9));
  const labelRows=rows.filter((row,i)=>!(i%stride) || row.id===selection.series_id || i===rows.length-1);
  const priority=row=>row.id===selection.series_id?0:(row===rows[0] || row===rows.at(-1)?1:2);
  const labelPositions=[];
  labelRows.sort((a,b)=>priority(a)-priority(b)).forEach(row=>{
    const py=sy.forward(row.coordinate);
    if(labelPositions.some(y=>Math.abs(y-py)<14))return;
    labelPositions.push(py);
    const label=numeric?format(row.displayValue,5):String(row.value ?? row.label);
    add('text',{x:left-5,y:sy.forward(row.coordinate)+3,'text-anchor':'end'},label);
  });
  add('text',{x:4,y:12,'font-weight':600},(axis?.label || 'Condition')+(axis?.unit && axis.unit!=='1'?' ['+axis.unit+']':''));
  add('text',{x:right,y:h-2,'text-anchor':'end'},dataset.axis.label+' ['+dataset.axis.unit+']');
  for(const guide of dataset.map_guides || []){
    // Declared physical-coordinate guide, clipped without changing native samples.
    const points=[ylo,yhi].map(y=>({x:guide.x_per_y*y+guide.x_offset,y}));
    if(guide.x_per_y)for(const x of range){const y=(x-guide.x_offset)/guide.x_per_y;if(y>=ylo && y<=yhi)points.push({x,y});}
    const inside=points.filter(p=>p.x>=range[0] && p.x<=range[1]).sort((a,b)=>a.y-b.y);
    if(inside.length>=2){
      const a=inside[0],b=inside.at(-1);
      const [,line]=indicator('line','sc-map-guide',{x1:sx.forward(a.x),x2:sx.forward(b.x),
        y1:sy.forward(a.y),y2:sy.forward(b.y),'stroke-dasharray':'5 4'});
      line.append(svgNode('title',{},guide.label));
    }
  }
  const bands=indicator('rect','sc-map-selection',{x:left,width:right-left,fill:'none'},1.5);
  const rulers=indicator('line','sc-map-cursor',{y1:top,y2:bottom,'stroke-dasharray':'2 3'});
  const tabs=[left-4,right+1].map(x=>add('rect',{class:'sc-row-marker',x,width:3,height:9,
    fill:'var(--g-cobalt)','pointer-events':'none'}));
  function mark(current){
    const row=rows.find(r=>r.id===current.series_id);
    for(const band of bands){
      band.setAttribute('visibility',row?'visible':'hidden');
      if(row){
        band.setAttribute('y',direct?sy.forward(row.coordinate)-.5:sy.forward(row.bounds[1]));
        band.setAttribute('height',direct?1:sy.forward(row.bounds[0])-sy.forward(row.bounds[1]));
      }
    }
    for(const tab of tabs){
      tab.setAttribute('visibility',row?'visible':'hidden');
      if(row)tab.setAttribute('y',(direct?sy.forward(row.coordinate):(sy.forward(row.bounds[0])+sy.forward(row.bounds[1]))/2)-4.5);
    }
    const px=sx.forward(current.x);
    for(const ruler of rulers){
      ruler.setAttribute('x1',px);ruler.setAttribute('x2',px);
      ruler.setAttribute('visibility',px>=left && px<=right?'visible':'hidden');
    }
  }
  mark(selection);
  const legend=element('div',undefined,'sc-map-key');
  const formatLimit=grouped?formatSig4:value=>format(value,5);
  const low=element('span',formatLimit(diverging?-Math.max(...limits.map(Math.abs)):limits[0]));
  const high=element('span',formatLimit(diverging?Math.max(...limits.map(Math.abs)):limits[1]));
  const ramp=element('i');
  ramp.style.background='linear-gradient(to right,'+stops.join(',')+')';
  if(!grouped)legend.append(element('span',quantity));
  if(hasValues)legend.append(low,ramp,high);else legend.append(element('span','No finite samples for this quantity.'));
  if(hasGaps && !panel.sampled_only){
    const gaps=element('span','Unavailable','sc-map-missing');
    gaps.title='Missing, outside the native scan, or not calculated.';
    legend.append(gaps);
  }
  fig.append(legend);
  for(const guide of dataset.map_guides || [])fig.append(element('p','Dashed guide: '+guide.label,'sc-panel-note mc-muted'));
  if(panel.sampled_only)fig.append(element('p','Only calculated sample points are shown. Blank regions have not been evaluated.','sc-panel-note mc-muted'));
  const tip=element('div',undefined,'mc-tooltip');tip.hidden=true;fig.append(tip);
  svg.addEventListener('pointermove',event=>{
    if(event.buttons){tip.hidden=true;return;}
    const p=spectrumPointer(svg,event,w,h);
    if(p.x<left||p.x>right||p.y<top||p.y>bottom){tip.hidden=true;return;}
    const sample=direct?planeSample(plane,axis,sx,sy,p,left,top,right,bottom,rows):
      conditionMapSample(rows,sx.inverse(p.x),sy.inverse(p.y),Math.abs(sx.inverse(p.x+5)-sx.inverse(p.x-5))/2);
    tip.replaceChildren(element('strong',sample.row.label),element('div',sample.point.x==null?sample.scope.status:
      format(sample.point.x,7)+' '+dataset.axis.unit+' · '+panel.y_label+' '+readable(sample.point.y,panel.unit==='1'?'':panel.unit)));
    if(sample.point.x!=null && sample.scope.status && sample.scope.status!=='available')tip.append(element('small',sample.scope.status));
    sample.scope.reasons.forEach(reason=>tip.append(element('small',reason)));
    tip.hidden=false;
    const box=surface.getBoundingClientRect(),tipWidth=tip.offsetWidth;
    tip.style.left=Math.max(0,Math.min(w-tipWidth,p.x+12))+'px';
    tip.style.top=(Math.max(35,Math.min(h-70,(event.clientY-box.top)+20)))+'px';
  });
  svg.addEventListener('pointerleave',()=>{tip.hidden=true;});
  svg.addEventListener('keydown',event=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End'].includes(event.key))return;
    event.preventDefault();
    const available=rows.filter(row=>row.condition);
    let row=available.find(row=>row.id===selection.series_id) || available[0];
    if(!row)return;
    if(event.key==='ArrowUp'||event.key==='ArrowDown')row=available[Math.max(0,Math.min(available.length-1,available.indexOf(row)+(event.key==='ArrowUp'?1:-1)))];
    const visible=row.curve.x.filter(x=>x>=range[0] && x<=range[1]);
    if(!visible.length)return;
    let index=nearestSample(visible,selection.x);
    if(event.key==='ArrowLeft')index=Math.max(0,index-1);
    if(event.key==='ArrowRight')index=Math.min(visible.length-1,index+1);
    if(event.key==='Home')index=0;if(event.key==='End')index=visible.length-1;
    onKeyboardSelect(row.id,visible[index]);
  });
  svg._navigation={kind:'condition-map',rows,w,h,left,right,top,bottom,pageWidth,pageHeight,toFrequency:sx.inverse,toCondition:sy.inverse,mark};
  // A stack can fill the entire phone. A vertical swipe scrolls it while
  // taps and horizontal drags still select a point.
  svg.style.touchAction=grouped?'pan-y':'none';
  return svg;
}
