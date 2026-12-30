# gabes_ui package map

| Location | Contents |
|---|---|
| `theme.py` | Colour tokens `LIGHT`/`DARK`, IBM Plex Sans/Mono, CSS variables `--g-<name>`. Single source for colour and type (D2, D32). `current_base()` reads the session URL. `plot_theme.py` styles screen copies of figures. `.streamlit/config.toml` repeats only the few values Streamlit widgets need. |
| `paths.py` | Asset locations `ASSETS`, `UI_ASSETS` and `asset_text`. Asset paths are computed only here; never `Path(__file__).parents[...]`. |
| `assets/` | Logo and mark SVGs. `assets/ui/` holds the shared stylesheets `gabes.css`, `widgets.css` and component JS/CSS. |
| `format.py`, `units.py` | Number display (D7, D22 R4); unit-aware input parsing (D9). |
| `scrub.py` | ScrubField precise input (D3, D9). |
| `controls.py`, `conditions.py` | Shared Conditions and scheme controls (D17, D28, D35). |
| `shell.py`, `plotcard.py`, `readout.py`, `export.py`, `guide.py` | Top bar, plot card with overlay and More, readout strip, export, Guide button. |
| `liveplot.py`, `model_compare_plot.py`, `model_compare_section.py`, `spectral_compare.py`, `spectral_sweep.py`, `plot_focus.py` | Spectrum and map exploration components. |
| `component_runtime.py`, `dropdowns.py`, `update_status.py`, `diagnostics.py` | Shared Streamlit v2 component runtime, dropdown policy, update status, diagnostics. |
| `defaults.py`, `defaults_browser.py`, `defaults_store.py` | Named DEFAULTS (D14). |
| `sabes/` | SABES screen. `page.py` is the `?app=sabes` entry `render(host=...)`, `render.py` the optical-table drawing spec, `etalons.py`, `eom.py` and `amplifier.py` the etalon, modulator and amplifier sections of the Power budget tab, `calculated_beam.py` the calculated light below the beam-profiler reading, `balanced_detector.py` the detector group of the Detection tab, `components/` the SVG canvas component. The SABES model (beam paths, instruments, layout geometry) is the root `sabes/` package. |

`streamlit_app.py` is the router, top-bar assembly and flow only. The router
(`SABES_QUERY_VALUE`) runs before anything is drawn; `tests/test_sabes_page.py`
checks that order.
