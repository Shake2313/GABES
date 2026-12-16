// Rendering status only: no numerical values or Streamlit state are changed.
export function updateMessage(running, localPhase, failed=false) {
  if (failed) return {phase:'error', text:'Update failed · previous results may still be shown.'};
  if (localPhase==='preview') return {phase:'preview', text:'Preview · result cards show the last committed values.'};
  if (running || localPhase==='syncing') return {phase:'syncing', text:'Updating results… previous values may still be shown.'};
  // Keep the reserved status slot, but a synchronized result needs no notice.
  return {phase:'ready', text:''};
}

export default function({parentElement, data}) {
  const root=parentElement.querySelector('.update-status');
  if(!root) return;
  const app=document.querySelector('[data-testid="stApp"]');
  const state=root._updateState || (root._updateState={});
  state.cleanup?.();
  if(state.scheme!==data.scheme) {state.localPhase='ready';state.plotPending=false;state.plotOwner=null;state.runPending=false;}
  state.scheme=data.scheme;
  const paint=()=> {
    const running=app?.getAttribute('data-test-script-state')==='running';
    const failed=!!document.querySelector('[data-testid="stException"]');
    const local=state.localMsg && (running || state.localPhase==='syncing') && !failed;
    const message=local ? {phase:'syncing',text:state.localMsg} : updateMessage(running,state.localPhase,failed);
    const compact=window.matchMedia?.('(max-width: 640px)').matches;
    const shortText={syncing:'Updating results…',preview:'Preview · last values shown'};
    const text=compact && !local ? shortText[message.phase] || message.text : message.text;
    if(root.textContent!==text) root.textContent=text;
    root.title=root.ariaLabel=message.text;
    root.dataset.phase=message.phase;
  };
  const onPlot=e=> {
    if(e.detail?.scheme!==data.scheme) return;
    state.localMsg=null;
    state.plotOwner=e.detail.owner;
    state.plotPending=e.detail.phase!=='ready';
    state.localPhase=e.detail.phase;
    paint();
  };
  const onInput=()=> {state.localMsg=null;state.localPhase='syncing';paint();};
  const clearPending=()=>{
    state.runPending=false;
    for(const el of document.querySelectorAll('.st-key-gabes_more button[data-g-pill-pending]')) delete el.dataset.gPillPending;
    const more=document.querySelector('.st-key-gabes_more');
    more?.removeAttribute('aria-busy');
    const slot=document.querySelector('.g-more-pending-slot');
    if(slot) slot.hidden=true;
    const panel=document.querySelector('.st-key-gabes_morepanel');
    if(panel) {
      delete panel.dataset.gRunPending;
      panel.removeAttribute('aria-busy');
      for(const el of panel.querySelectorAll('button[data-g-pressed]')) delete el.dataset.gPressed;
    }
    const pointCard=document.querySelector('.st-key-gabes_point_readout');
    if(pointCard) {
      delete pointCard.dataset.gPointPending;
      pointCard.removeAttribute('aria-busy');
    }
    state.localMsg=null;
  };
  const handleAction=target=>{
    const pill=target?.closest?.('.st-key-gabes_more button');
    if(pill && !pill.disabled) {
      const opening=!pill.matches('[data-testid="stBaseButton-pillsActive"]');
      pill.dataset.gPillPending=opening ? 'open' : 'close';
      document.querySelector('.st-key-gabes_more')?.setAttribute('aria-busy','true');
      const slot=document.querySelector('.g-more-pending-slot');
      if(slot && opening && !document.querySelector('.st-key-gabes_morepanel')) {
        const text=slot.querySelector('.g-more-pending-text');
        if(text) text.textContent=`Opening ${pill.textContent.trim()}…`;
        slot.hidden=false;
      }
      state.localPhase='syncing';
      state.localMsg=`Opening ${pill.textContent.trim()}…`;
      paint();
      return true;
    }
    const runBtn=target?.closest?.('.st-key-gabes_morepanel button');
    if(runBtn && !runBtn.disabled && /Run$/.test(runBtn.textContent.trim())) {
      // Map data can arrive before the point card. Keep the guard through
      // the entire run, even if Streamlit replaces the panel in between.
      if(state.runPending) return 'block';
      state.runPending=true;
      const panel=runBtn.closest('.st-key-gabes_morepanel');
      panel.dataset.gRunPending='true';
      panel.setAttribute('aria-busy','true');
      runBtn.dataset.gPressed='true';
      const head=runBtn.closest('.st-key-gabes_morepanel_head');
      const reserve=panel.querySelector('.g-map-reserve');
      // Reveal the first stacked map at activation, never on a later
      // render that could interrupt scrolling or a point selection.
      if(head && window.matchMedia('(max-width: 820px)').matches) {
        const first=panel.querySelector('.g-map-skeleton-panel, .st-key-gabes_map_results');
        if(first && first.getBoundingClientRect().top>=window.innerHeight)
          head.scrollIntoView({block:'start',behavior:'instant'});
      }
      if(reserve) {
        reserve.dataset.gBusy='true';
        reserve.setAttribute('aria-busy','true');
        const msg=reserve.querySelector('.g-map-reserve-msg');
        if(msg) msg.textContent='Calculating maps…';
      }
      state.localPhase='syncing';
      state.localMsg=head ? 'Calculating maps…' : 'Running…';
      paint();
      return true;
    }
    return false;
  };
  const onCaptureClick=e=>{
    if(handleAction(e.target)==='block') {
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  };
  const onMapPointPending=e=>{
    const detail=e.detail || {};
    const card=document.querySelector('.st-key-gabes_point_readout');
    if(card && detail.pending) {
      card.dataset.gPointPending='true';
      card.setAttribute('aria-busy','true');
      const loc=card.querySelector('[data-g-pending-loc]');
      if(loc) {
        const xStr=typeof detail.x==='number' && Number.isFinite(detail.x) ? Number(detail.x.toPrecision(6)) : '';
        const yStr=typeof detail.y==='number' && Number.isFinite(detail.y) ? Number(detail.y.toPrecision(6)) : '';
        const xPart=[detail.axisLabel,xStr,detail.axisUnit && detail.axisUnit!=='1' ? detail.axisUnit : ''].filter(Boolean).join(' ');
        const yPart=[detail.variedLabel,yStr,detail.variedUnit && detail.variedUnit!=='1' ? detail.variedUnit : ''].filter(Boolean).join(' ');
        loc.textContent=[xPart,yPart].filter(Boolean).join(' · ');
      }
      state.localPhase='syncing';
      state.localMsg='Solving selected point…';
      paint();
    } else if(card && detail.pending===false) {
      delete card.dataset.gPointPending;
      card.removeAttribute('aria-busy');
      state.localMsg=null;
      if(app?.getAttribute('data-test-script-state')!=='running') state.localPhase='ready';
      paint();
    }
  };
  let wasRunning=app?.getAttribute('data-test-script-state')==='running';
  // Keep the native Streamlit image and its full-screen control. The plot and
  // its description can arrive on separate deltas during a fragment rerun.
  const labelNativePlot=()=> {
    const card=app?.querySelector?.('.st-key-gabes_plotcard');
    if(!card) return;
    const description=card.querySelector('[data-spectrum-alt]')?.dataset.spectrumAlt;
    const image=card.querySelector('.st-key-gabes_plotstage [data-testid="stImage"] img');
    if(image && description && image.alt!==description) image.alt=description;
  };
  const reconcilePanel=()=> {
    if(document.querySelector('.st-key-gabes_morepanel')) {
      for(const el of document.querySelectorAll('.st-key-gabes_more button[data-g-pill-pending="open"]')) delete el.dataset.gPillPending;
      const more=document.querySelector('.st-key-gabes_more');
      more?.removeAttribute('aria-busy');
      const slot=document.querySelector('.g-more-pending-slot');
      if(slot) slot.hidden=true;
    }
  };
  const observer=new MutationObserver((records)=> {
    reconcilePanel();
    if(document.querySelector('[data-testid="stException"]')) clearPending();
    if(records?.length && records.every(record=>record.type==='childList')) {
      if(records.some(record=>record.target.closest?.('.st-key-gabes_plotcard'))) labelNativePlot();
      return;
    }
    labelNativePlot();
    const running=app?.getAttribute('data-test-script-state')==='running';
    // A graph owns its preview/queue until its own ready event. Ordinary
    // controls are acknowledged when Streamlit completes the script.
    if(wasRunning && !running) {
      // A mode switch may remove the live plot without producing a ready
      // event. A detached owner must not keep this page in Updating forever.
      if(state.plotOwner && !state.plotOwner.isConnected) state.plotPending=false;
      if(!state.plotPending) state.localPhase='ready';
      clearPending();
    }
    wasRunning=running;
    paint();
  });
  // Native buttons dispatch click for Enter and Space too. Marking a Run
  // pending at keydown would block its own activation as a duplicate.
  document.addEventListener('click',onCaptureClick,true);
  window.addEventListener('gabes-plot-status',onPlot);
  window.addEventListener('gabes-input-commit',onInput);
  window.addEventListener('gabes-map-point-pending',onMapPointPending);
  if(app) observer.observe(app,{attributes:true,attributeFilter:['data-test-script-state','data-spectrum-alt'],childList:true,subtree:true});
  labelNativePlot();
  paint();
  const cleanup=()=> {
    observer.disconnect();
    document.removeEventListener('click',onCaptureClick,true);
    window.removeEventListener('gabes-plot-status',onPlot);
    window.removeEventListener('gabes-input-commit',onInput);
    window.removeEventListener('gabes-map-point-pending',onMapPointPending);
  };
  state.cleanup=cleanup;
  return cleanup;
}
