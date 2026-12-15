// Keep the preview's interpolation/affine rules independently testable.
export function interpolateCurve(c,x,linear=false) {
  if (x<c.x[0]-1e-9 || x>c.x.at(-1)+1e-9) return NaN;
  let lo=0, hi=c.x.length-1;
  while (hi-lo>1) {const mid=(lo+hi)>>1; if(c.x[mid]<=x) lo=mid; else hi=mid;}
  if(Math.abs(x-c.x[lo])<1e-9) return c.y[lo] ?? NaN;
  if(Math.abs(x-c.x[hi])<1e-9) return c.y[hi] ?? NaN;
  if(c.y[lo]==null || c.y[hi]==null) return NaN;
  const t=(x-c.x[lo])/(c.x[hi]-c.x[lo]);
  return linear ? 10*Math.log10((1-t)*10**(c.y[lo]/10)+t*10**(c.y[hi]/10))
                : (1-t)*c.y[lo]+t*c.y[hi];
}

export function alignPoint(x,y,pivot,original,values) {
  return [pivot+(x-pivot-original.shift)*values.multiplier/original.multiplier+values.shift,
          y==null ? NaN : (y-original.signal_offset)/original.signal_scale*values.signal_scale+values.signal_offset];
}

// One request is in flight at a time; newer completed gestures replace the
// queued request. The displayed preview may be newer still (an active drag).
export function sameValues(a,b) {
  return Object.keys(a).length===Object.keys(b).length &&
    Object.keys(a).every(k=>a[k]===b[k]);
}

export function receiveRender(state,data) {
  if(!state || state.context!==data.context) {
    return {context:data.context,seq:data.ack||0,values:{...data.original},
      data,inflight:null,queued:null,previewing:false,drag:null,frame:0};
  }
  state.data=data;
  state.seq=Math.max(state.seq,data.ack||0);
  if(state.inflight && data.ack>=state.inflight.n) state.inflight=null;
  if(!state.inflight && state.queued && sameValues(state.queued,data.original)) state.queued=null;
  if(!state.inflight && !state.queued && !state.previewing) state.values={...data.original};
  return state;
}

export function releaseGesture(state,intent=0) {
  state.previewing=false;
  state.queued={...state.values};
  state.queuedIntent=intent;
  return nextGesture(state);
}

export function nextGesture(state) {
  if(state.inflight || !state.queued) return null;
  if(sameValues(state.queued,state.data.original)) {state.queued=null;return null;}
  state.inflight={n:++state.seq,context:state.context,values:{...state.queued},intent:state.queuedIntent||0};
  state.queued=null;
  return state.inflight;
}

// Streamlit may replace the HTML wrapper while retaining its component key.
// Its JS module is cached by content hash; keep interactions outside that DOM.
const mountedInteractions=new Map();

export function interactionForComponent(key,data) {
  const state=receiveRender(mountedInteractions.get(key),data);
  mountedInteractions.set(key,state);
  return state;
}

// Positions use the same view box as the cursor. CSS sizes stay independent
// of the image scale, including after rotating a phone or opening the rail.
function mountScales(root, d, px, py) {
  const legend=root.querySelector('.lp-key'), layer=root.querySelector('.lp-scales');
  legend.replaceChildren();layer.replaceChildren();
  const span=(parent,name,text,style={})=>{
    const el=document.createElement('span');
    el.className=name;el.textContent=text;Object.assign(el.style,style);
    parent.append(el);return el;
  };
  const pct=(value,size)=>100*value/size+'%';
  const ticks=(values,limits)=>values.filter(x=>x!==null&&x>=limits[0]&&x<=limits[1]);
  const tickText=value=>String(+value.toPrecision(5)).replace('-','\u2212');
  let longest=0;
  d.axes.forEach((axis,i)=>{
    const scale=d.scales[i];
    if(!i)span(legend,'',scale.y);
    else {
      const prev=d.axes[i-1];
      span(layer,'lp-title',scale.y,{top:pct((prev.top+prev.height+axis.top)/2,d.height)});
    }
    for(const key of scale.legend){
      const entry=span(legend,'',key.text);
      const sample=document.createElement('i');
      sample.style.borderColor=key.color;
      if(key.sample==='band'){
        sample.style.border='1px dashed '+key.color;
        sample.style.height='8px';sample.style.background='color-mix(in srgb,'+key.color+' 12%,transparent)';
      }else sample.style.borderTopStyle=key.sample;
      entry.prepend(sample);
    }
    for(const value of ticks(scale.yticks,axis.ylim)){
      const text=tickText(value);
      longest=Math.max(longest,text.length);
      span(layer,'lp-tick lp-y',text,{top:pct(py(axis,value),d.height)});
    }
    for(const ref of scale.references){
      const y=py(axis,ref.value);
      if(y>=axis.top&&y<=axis.top+axis.height)
        span(layer,'lp-reference'+(y-axis.top<.18*axis.height?' below':''),ref.text,{top:pct(y,d.height)});
    }
    if(i===d.axes.length-1){
      for(const value of ticks(scale.xticks,axis.xlim))
        span(layer,'lp-tick',tickText(value),{top:'calc(100% + 5px)',left:pct(px(axis,value),d.width)});
      span(layer,'',scale.x,{top:'calc(100% + 24px)',left:'50%'});
    }
  });
  root.style.setProperty('--lp-gutter',Math.max(30,8*longest+8)+'px');
}

export default function(component) {
  const {parentElement, data:rawData, setStateValue}=component;
  const d=(rawData instanceof Uint8Array || rawData instanceof ArrayBuffer)
    ? JSON.parse(new TextDecoder().decode(rawData))
    : rawData;
  const root=parentElement.querySelector('.lp');
  if(!root)return;
  const mountKey=component.key;
  const previous=mountedInteractions.get(mountKey);
  previous?.cleanup?.();
  const state=root._live=interactionForComponent(mountKey,d);
  state.root=root;
  const stage=root.querySelector('.lp-stage'), svg=root.querySelector('svg');
  const status=root.querySelector('output'), controls=root.querySelector('.lp-controls');
  const img=root.querySelector('img');
  img.alt=d.description||'Spectrum';
  if(img.getAttribute('src')!==d.image)img.src=d.image;
  if(d.scales){
    root.classList.add('lp-responsive');
    svg.setAttribute('preserveAspectRatio','none');
  }else{
    stage.style.width=`min(100%, calc(var(--g-plot-height, calc(100dvh - 22rem)) * ${d.width/d.height}))`;
    stage.style.aspectRatio=`${d.width} / ${d.height}`;
  }
  svg.setAttribute('viewBox',`0 0 ${d.width} ${d.height}`);
  // The SVG element remains in place, retaining pointer capture across reruns.
  // Only its drawing children change. Active state lives in the module store.
  svg.replaceChildren();
  const ns='http://www.w3.org/2000/svg';
  const make=(name,attrs,parent=svg)=> {
    const el=document.createElementNS(ns,name);
    Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));
    parent.append(el);return el;
  };
  const px=(a,x)=>a.left+(x-a.xlim[0])/(a.xlim[1]-a.xlim[0])*a.width;
  const py=(a,y)=> {
    const f=a.log?Math.log10:(v)=>v;
    if(y==null||!Number.isFinite(y)||(a.log&&y<=0))return NaN;
    return a.top+(f(a.ylim[1])-f(y))/(f(a.ylim[1])-f(a.ylim[0]))*a.height;
  };
  if(d.scales)mountScales(root,d,px,py);
  const defs=make('defs',{}), groups=d.axes.map((a,i)=> {
    const id=`lp-${d.scheme||d.kind}-${i}`,clip=make('clipPath',{id},defs);
    make('rect',{x:a.left,y:a.top,width:a.width,height:a.height},clip);
    return make('g',{'clip-path':`url(#${id})`});
  });
  const inputs={};
  const fmt=(v,digits=6)=>Number.isFinite(v)?Number(v.toPrecision(digits)).toString():'unavailable';
  const cursors=d.kind==='cursor'?groups.map(g=>({
    line:make('line',{stroke:'var(--g-cobalt)','vector-effect':'non-scaling-stroke','stroke-width':1.5,'stroke-dasharray':'6 4'},g),
    point:make('circle',{r:4,fill:'var(--g-cobalt)',stroke:'var(--g-surface)','stroke-width':1.5},g)
  })):[];
  const paths=d.kind==='alignment'?d.traces.map(t=>make('path',{
    fill:'none',stroke:t.color,'stroke-width':t.dashed?1.3:1.8,
    'stroke-opacity':t.alpha,'stroke-dasharray':t.dashed?'2 3':'none',
    'vector-effect':'non-scaling-stroke'
  },groups[0])):[];

  let markerScale='';
  const resize=d.scales?new ResizeObserver(([entry])=>{
    const {width,height}=entry.contentRect;
    if(width&&height){
      markerScale=' scale('+d.width/width+' '+d.height/height+')';
      paint();
    }
  }):null;
  resize?.observe(stage);

  function paint() {
    const values=state.values;
    const phase=state.previewing?'preview':state.inflight||state.queued?'syncing':'ready';
    let text;
    if(d.kind==='alignment') {
      d.traces.forEach((t,j)=> {
        let path='',start=true;
        t.x.forEach((x,i)=> {
          const [xx,yy]=alignPoint(x,t.y[i],d.pivot,d.original,values);
          const u=px(d.axes[0],xx),v=t.y[i]==null?NaN:py(d.axes[0],yy);
          if(!Number.isFinite(u)||!Number.isFinite(v)){start=true;return;}
          path+=(start?'M':'L')+u.toFixed(3)+' '+v.toFixed(3);start=false;
        });
        paths[j].setAttribute('d',path);
      });
      text=`X shift ${fmt(values.shift)} · X scale ×${fmt(values.multiplier)}`;
    } else {
      const ys=d.curves.map((c,i)=>interpolateCurve(c,values.tpd,i===1&&d.linear_noise));
      cursors.forEach((c,i)=> {
        const a=d.axes[i],x=px(a,values.tpd),y=py(a,ys[i]);
        Object.entries({x1:x,x2:x,y1:a.top,y2:a.top+a.height}).forEach(([k,v])=>c.line.setAttribute(k,v));
        c.point.setAttribute('transform','translate('+x+' '+(Number.isFinite(y)?y:0)+')'+markerScale);
        c.point.style.display=Number.isFinite(y)?'':'none';
      });
      const noise=Number.isFinite(ys[1])?`${ys[1]>0?'+':''}${fmt(ys[1])} dB`:'unavailable';
      text=`δ ${fmt(values.tpd)} MHz · Probe gain ${d.gain_digits===3?'≈ ':''}${fmt(ys[0],d.gain_digits||6)} · ${d.noise_label} ${noise}`;
    }
    const prefix=phase==='preview'?'Preview · ':phase==='syncing'?'Updating · ':'';
    status.textContent=d.kind==='cursor'&&phase==='ready'?'':
      prefix+text+(phase!=='ready'?' · Result cards show the last confirmed values.':'');
    root.setAttribute('aria-busy',String(phase==='syncing'));
    root.dataset.phase=phase;
    window.dispatchEvent(new CustomEvent('gabes-plot-status',{
      detail:{scheme:d.scheme,phase,text:status.textContent,owner:root,
        eventKey:d.event_key,values:{...state.values}}
    }));
  }
  function schedule() {
    if(!state.frame)state.frame=requestAnimationFrame(()=>{state.frame=0;paint();});
  }
  function send(payload) {
    if(payload)setStateValue('gesture',JSON.stringify(payload));
    paint();
  }
  function commit(intent) {
    if(state.frame){cancelAnimationFrame(state.frame);state.frame=0;}
    if(!Number.isSafeInteger(intent)) {
      intent=Math.max(Date.now(),(window.__gabesInputIntent||0)+1);
      window.__gabesInputIntent=intent;
    }
    send(releaseGesture(state,intent));
  }
  function cancel() {
    state.previewing=false;
    state.values={...(state.queued||state.inflight?.values||d.original)};
    for(const [key,pair] of Object.entries(inputs))pair.forEach(el=>el.value=state.values[key]);
    if(state.frame){cancelAnimationFrame(state.frame);state.frame=0;}
    paint();
  }
  // Preserve focused numeric inputs and native range drags across replies.
  const schema=JSON.stringify(d.controls.map(c=>[c.name,c.label]));
  if(controls.dataset.schema!==schema) {
    controls.replaceChildren();controls.dataset.schema=schema;
    for(const spec of d.controls) {
      const label=document.createElement('label'),text=document.createElement('span');
      label.dataset.control=spec.name;text.textContent=spec.label;label.append(text);
      const number=document.createElement('input'),range=document.createElement('input');
      number.type='number';range.type='range';label.append(number,range);controls.append(label);
    }
  }
  for(const spec of d.controls) {
    const label=Array.from(controls.children).find(el=>el.dataset.control===spec.name);
    const [number,range]=label.querySelectorAll('input');
    for(const el of [number,range]) {
      el.min=spec.min;el.max=spec.max;el.step=spec.step;
      if(parentElement.activeElement!==el)el.value=state.values[spec.name];
      el.disabled=false;el.setAttribute('aria-label',spec.label);
      el.oninput=()=> {
        const v=el.valueAsNumber;
        if(!Number.isFinite(v)||v<spec.min||v>spec.max)return;
        state.previewing=true;state.values[spec.name]=v;
        (el===number?range:number).value=v;schedule();
      };
      el.onchange=commit;
      el.onkeydown=e=>{if(e.key==='Escape'){e.preventDefault();cancel();el.blur();}};
      el.onpointercancel=cancel;
    }
    inputs[spec.name]=[number,range];
  }
  const inAxis=e=> {
    const {x,y}=spectrumPointer(svg,e,d.width,d.height);
    return d.axes.findIndex(a=>x>=a.left&&x<=a.left+a.width&&y>=a.top&&y<=a.top+a.height);
  };
  function move(drag,e) {
    const {x}=spectrumPointer(svg,e,d.width,d.height),a=drag.axis;
    const dx=(x-drag.x)/a.width*(a.xlim[1]-a.xlim[0]);
    if(d.kind==='alignment') {
      const spec=d.controls.find(s=>s.name==='shift');
      state.values.shift=Math.min(spec.max,Math.max(spec.min,drag.value+dx));
      inputs.shift.forEach(el=>el.value=state.values.shift);
    } else {
      state.values.tpd=Math.min(a.xlim[1],Math.max(a.xlim[0],a.xlim[0]+(x-a.left)/a.width*(a.xlim[1]-a.xlim[0])));
    }
    state.previewing=true;paint();
  }
  const stopPointer = bindSpectrumGesture(svg,state,{
    begin(e) {
      const index=inAxis(e);
      if(index<0)return null;
      return {x:spectrumPointer(svg,e,d.width,d.height).x, value:state.values.shift, axis:d.axes[index]};
    },
    preview:move, commit:()=>commit(), cancel
  });
  const onPreview=e=> {
    if(e.detail?.key!==d.event_key)return;
    if(e.detail.discard) {
      // A direct text/reset edit uses the knob's Python unit parser. Drop any
      // unsent graph request so it cannot overwrite that newer explicit edit.
      state.queued=null;state.inflight=null;state.drag=null;cancel();return;
    }
    if(e.detail.cancel){cancel();return;}
    if(!Number.isFinite(e.detail.value))return;
    state.values.tpd=e.detail.value;
    if(e.detail.commit){e.detail.handled=true;commit(e.detail.intent);}
    else {state.previewing=true;schedule();}
  };
  window.addEventListener('gabes-preview',onPreview);
  const cleanup=()=> {
    window.removeEventListener('gabes-preview',onPreview);
    resize?.disconnect();
    stopPointer();
    if(state.frame){cancelAnimationFrame(state.frame);state.frame=0;}
  };
  state.cleanup=cleanup;
  send(nextGesture(state));
  return ()=> {
    cleanup();
    queueMicrotask(()=> {
      const host=parentElement.host||parentElement;
      if(state.root===root && !host.isConnected && mountedInteractions.get(mountKey)===state)
        mountedInteractions.delete(mountKey);
    });
  };
}
