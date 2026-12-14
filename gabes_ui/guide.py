"""User's Guide launcher — an inline `st.components.v2` button (no iframe).

Streamlit's static handler serves the guide HTML as text/plain, so a plain
link would show source. The button fetches the file and opens it as a
text/html Blob in a new tab (the 851 KB guide is fetched only on click).
"""
import streamlit as st

_HTML = """<button type="button" class="gbtn" aria-label="User's Guide" title="Open the User's Guide in a new tab">
<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" aria-hidden="true"><path d="M8 4.5C6.8 3.6 5 3.2 2.5 3.3v8.4c2.5-.1 4.3.3 5.5 1.2 1.2-.9 3-1.3 5.5-1.2V3.3C11 3.2 9.2 3.6 8 4.5z"/><path d="M8 4.5v8.4"/></svg>
<span class="lbl">Guide</span></button>"""

_CSS = """
.gbtn{display:inline-flex;align-items:center;gap:.4rem;height:2rem;padding:0 .65rem;
  border:1px solid transparent;border-radius:6px;background:transparent;cursor:pointer;
  color:var(--g-ink-2);font:500 .84rem/1 var(--g-font-sans,sans-serif);}
.gbtn[aria-label="First spectrum"]{color:var(--g-muted);padding:0 .35rem;font-size:.8rem;}
@media (max-width:640px){.gbtn[aria-label="User's Guide"]{width:44px;height:44px;justify-content:center;}}
.gbtn:hover{background:var(--g-fill-soft);}
.gbtn:focus-visible{outline:2px solid var(--g-accent);outline-offset:2px;}
.gbtn svg{width:16px;height:16px;flex-shrink:0;}
.gbtn[aria-busy="true"]{opacity:.6;cursor:progress;}
@media (max-width:1000px){.gbtn .lbl{position:absolute;width:1px;height:1px;
  overflow:hidden;clip-path:inset(50%);white-space:nowrap;}}
"""

_JS = """
export default function(component) {
  const { parentElement, data } = component;
  const btn = parentElement.querySelector("button");
  if (!btn) return;
  const label = data.label || "Guide";
  btn.querySelector(".lbl").textContent = label;
  if (data.anchor) {
    btn.setAttribute("aria-label", label);
    btn.title = `Open ${label} in a new tab`;
    btn.querySelector(".lbl").style.cssText = "position:static;width:auto;height:auto;clip-path:none;";
  }
  const url = (data && data.url) || "app/static/GABES_User_Guide.html";
  const anchor = data.anchor ? "#" + encodeURIComponent(data.anchor) : "";
  btn.onclick = async () => {
    btn.setAttribute("aria-busy", "true");
    try {
      const response = await fetch(url, { cache: "no-cache" });
      if (!response.ok) throw new Error("Guide could not be loaded");
      const text = await response.text();
      const blobUrl = URL.createObjectURL(new Blob([text], { type: "text/html" }));
      if (!window.open(blobUrl + anchor, "_blank")) window.open(url + anchor, "_blank");
    } catch (_e) {
      window.open(url + anchor, "_blank");
    } finally {
      btn.removeAttribute("aria-busy");
    }
  };
}
"""

_GUIDE_BUTTON = st.components.v2.component("gabes_guide_button", html=_HTML, css=_CSS, js=_JS)


def guide_button(url, key="gabes_guide", *, label="Guide", anchor=None):
    """Mount the launcher in the current container."""
    return _GUIDE_BUTTON(key=key, data={"url": url, "label": label, "anchor": anchor}, width="content")
