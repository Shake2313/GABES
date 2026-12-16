"""Status never claims synchronization while a browser gesture is pending."""
import base64
import json
import shutil
import subprocess

import pytest

from gabes_ui.paths import UI_ASSETS


def test_browser_update_states_cover_pending_preview_and_failure():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js required for browser status logic')
    source = UI_ASSETS / 'update_status.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = f'''import {{updateMessage}} from {json.dumps(url)};
console.log(JSON.stringify([
updateMessage(false,'syncing'),updateMessage(true,'ready'),
updateMessage(false,'preview'),updateMessage(false,'ready'),
updateMessage(false,'ready',true)]));'''
    result = subprocess.run([node, '--input-type=module'], input=script, text=True, encoding='utf-8',
                            capture_output=True, check=True, timeout=15)
    messages = json.loads(result.stdout)
    assert [m['phase'] for m in messages] == ['syncing', 'syncing', 'preview', 'ready', 'error']
    assert 'committed' in messages[2]['text']
    assert messages[3]['text'] == ''
    assert 'failed' in messages[-1]['text']


def test_removed_plot_does_not_leave_update_status_stuck():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js required for browser status lifecycle')
    source = UI_ASSETS / 'update_status.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = f'''import mount from {json.dumps(url)};
const listeners=new Map();let running=false,observe;
globalThis.window={{addEventListener:(n,f)=>listeners.set(n,f),removeEventListener:n=>listeners.delete(n)}};
globalThis.MutationObserver=class {{constructor(f){{observe=f;}}observe(){{}}disconnect(){{}}}};
const root={{dataset:{{}},textContent:''}},app={{getAttribute:()=>running?'running':'notRunning'}};
globalThis.document={{...window,querySelector:s=>s.includes('stApp')?app:null,querySelectorAll:()=>[]}};
const cleanup=mount({{parentElement:{{querySelector:()=>root}},data:{{scheme:'fwm'}}}});
const owner={{isConnected:true}},phases=[];
listeners.get('gabes-plot-status')({{detail:{{scheme:'fwm',phase:'syncing',owner}}}});
running=true;observe();running=false;observe();phases.push(root.dataset.phase);
running=true;observe();owner.isConnected=false;running=false;observe();phases.push(root.dataset.phase);
cleanup();console.log(JSON.stringify({{phases,text:root.textContent,listeners:listeners.size}}));'''
    result = subprocess.run([node, '--input-type=module'], input=script, text=True,
                            encoding='utf-8', capture_output=True, check=True, timeout=15)
    assert json.loads(result.stdout) == {'phases': ['syncing', 'ready'], 'text': '', 'listeners': 0}


def test_native_run_click_reveals_offscreen_phone_map_once():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js required for browser status lifecycle')
    source = UI_ASSETS / 'update_status.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = f"import mount from {json.dumps(url)};\n" + """
import assert from 'node:assert/strict';
for(const [phone,top,inspection,reveals] of [
  [true,900,true,1], [true,350,true,0], [false,900,true,0], [true,900,false,0]
]){
  let scrolls=0,blocked=0,observe,running=false;
  const listeners=new Map();
  globalThis.window={innerHeight:844,matchMedia:()=>({matches:phone}),
    addEventListener:(n,f)=>listeners.set(n,f),removeEventListener:n=>listeners.delete(n)};
  globalThis.MutationObserver=class {constructor(f){observe=f}observe(){}disconnect(){}};
  const app={getAttribute:()=>running?'running':'notRunning'};
  const head=inspection?{scrollIntoView:()=>scrolls++}:null;
  const first={getBoundingClientRect:()=>({top})};
  const panel={dataset:{},setAttribute(){},removeAttribute(){},querySelectorAll:()=>[],
    querySelector:s=>s.includes('skeleton-panel')?first:null};
  const run={textContent:'Run',dataset:{},closest:s=>s.includes('morepanel_head')?head:
    s.includes('morepanel button')?run:s==='.st-key-gabes_morepanel'?panel:null};
  globalThis.document={...window,querySelectorAll:()=>[],
    querySelector:s=>s.includes('stApp')?app:s==='.st-key-gabes_morepanel'?panel:
      running && s==='.st-key-gabes_map_results'?first:null};
  const root={dataset:{}};
  const cleanup=mount({parentElement:{querySelector:()=>root},data:{scheme:'fwm'}});
  const evt={target:run,key:'Enter',preventDefault:()=>blocked++,stopImmediatePropagation(){}};
  listeners.get('keydown')?.(evt);
  await Promise.resolve();
  listeners.get('click')(evt);
  assert.equal(blocked,0);
  assert.equal(root.textContent,inspection?'Calculating maps…':'Running…');
  await Promise.resolve();
  listeners.get('click')(evt);
  assert.equal(blocked,1);
  running=true;observe();
  listeners.get('click')(evt); // Maps arrived, but the point is pending.
  assert.equal(blocked,2);
  running=false;observe();
  assert.equal(panel.dataset.gRunPending,undefined);
  assert.equal(scrolls,reveals);
  listeners.get('gabes-input-commit')();
  assert.equal(root.textContent,phone?'Updating results…':root.ariaLabel);
  assert.ok(root.ariaLabel.includes('previous values'));
  cleanup();
  assert.equal(listeners.size,0);
}
"""
    result = subprocess.run([node, '--input-type=module'], input=script, text=True,
                            encoding='utf-8', capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr[-1500:]
