"""Dropdown keyboard policy blocks editing while preserving navigation and number entry."""
import base64
import json
import shutil
import subprocess

import pytest

from gabes_ui.paths import UI_ASSETS


def test_native_dropdown_policy_keeps_navigation_and_numeric_text_edits():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for browser keyboard policy")
    source = UI_ASSETS / "dropdown_policy.js"
    url = "data:text/javascript;base64," + base64.b64encode(source.read_bytes()).decode()
    script = f"""
import mount from {json.dumps(url)};
const listeners=new Map(), attrs={{}};
let scans=0, observeChanges;
const dropdown={{readOnly:false,setAttribute:(k,v)=>attrs[k]=v,matches:()=>true}};
const numeric={{matches:()=>false}};
const marker={{}};
globalThis.document={{body:{{}},querySelectorAll:()=>{{scans++; return [dropdown];}},
  addEventListener:(name,fn)=>listeners.set(name,fn),
  removeEventListener:name=>listeners.delete(name)}};
globalThis.MutationObserver=class {{
  constructor(callback){{observeChanges=callback;}} observe(){{}} disconnect(){{}}
}};
const cleanup=mount({{parentElement:{{querySelector:()=>marker}}}});
const inserted={{...dropdown,nodeType:1,readOnly:false}};
const inPortal={{...dropdown,readOnly:false}};
const portal={{nodeType:1,matches:()=>false,firstElementChild:inPortal,querySelectorAll:()=>[inPortal]}};
const text={{nodeType:3}};
observeChanges([{{addedNodes:[inserted,text]}},{{addedNodes:[portal]}}]);
const label={{nodeType:1,textContent:'Pump Beam | 2 mW',dataset:{{}},
  matches:sel=>sel.includes('stPopoverButton')}};
observeChanges([{{addedNodes:[label]}}]);
if(label.dataset.glyph!=='beam'||label.dataset.summary!=='2 mW')throw Error("beam presentation");
label.textContent='Atom · Natural Rb D2';
observeChanges([{{type:"characterData",target:{{parentElement:label}},addedNodes:[]}}]);
if(label.dataset.glyph!=='atom'||label.dataset.heading!=='Atom'||label.dataset.summary!=='Natural Rb D2')
  throw Error("atom presentation");
label.textContent='Advanced';
observeChanges([{{target:label,addedNodes:[]}}]);
if(Object.keys(label.dataset).length)throw Error("stale condition summary");
const press=(key,target=dropdown,ctrlKey=false)=>{{
  const event={{key,target,ctrlKey,preventDefault(){{this.blocked=true}},stopPropagation(){{}}}};
  listeners.get('keydown')(event);return !!event.blocked;
}};
const edited=['a','4','Backspace','Delete'].map(key=>press(key));
const navigation=['ArrowDown','ArrowUp','Home','End','Enter','Escape','Tab',' '].map(key=>press(key));
const numericEdit=press('4',numeric);
const paste=press('v',dropdown,true);
cleanup();
console.log(JSON.stringify({{readonly:dropdown.readOnly,inserted:inserted.readOnly,portal:inPortal.readOnly,scans,attrs,edited,navigation,numericEdit,paste,remaining:listeners.size}}));
"""
    result = subprocess.run([node, "--input-type=module"], input=script, text=True,
                            encoding="utf-8", capture_output=True, check=True, timeout=15)
    state = json.loads(result.stdout)
    assert state["inserted"] and state["portal"] and state["scans"] == 1
    assert state["readonly"] and state["attrs"]["inputmode"] == "none"
    assert state["attrs"]["aria-autocomplete"] == "none"
    assert all(state["edited"]) and not any(state["navigation"])
    assert not state["numericEdit"] and state["paste"]
    assert state["remaining"] == 0
