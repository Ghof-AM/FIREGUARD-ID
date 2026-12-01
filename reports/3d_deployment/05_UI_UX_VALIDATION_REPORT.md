# FIREGUARD ID v3 — UI & UX Validation Report (`05_UI_UX_VALIDATION_REPORT.md`)

**Target Page:** [`src/application/pages/p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py) (`"12. 3D Strategic Deployment Simulator"`)  
**3D Component:** [`src/application/components/tactical_map_3d/__init__.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/__init__.py) & [`frontend/index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html)  
**Test Execution Source:** `qa_v3_tester` via `python -m pytest tests/unit/test_v3_deployment_ui_and_perf.py -v`

---

## 1. Command-Center 5-Zone Layout Verification

| Zone | UI Surface & Controls Verified | Implementation Source |
|---|---|---|
| **Disclaimer Banner** | Displays `SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED`, `haversine_km * 1.35 detour / 45.0 km/h`, `ESTIMATED RESPONSE TIME`, and `TERRAIN_ELEVATION_UNAVAILABLE` | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L203-L214) |
| **Zone A: Command Bar** | Active model, evaluation mode, `dataset_fingerprint`, `manifest_ts`, feasibility badge (`STATUS: ...`), `Save Scenario to Comparison`, `Export Scenario Bundle (JSON)`, proxy caption | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L394-L437) |
| **Zone C: Left Intelligence** | Clustering Model (`K-Means`, `HDBSCAN`, `DEC`), Evaluation Mode (`Mode A` / `Mode B`), conditional HDBSCAN Noise Policy (`L224-L231`), Extrusion Indicator, Fill Coloring, Extrusion Scale (`0.2..2.5`), Tactical Layers expander (`L242-L253`), Spatial Block Focus, Cluster Distribution table, Mode B table, Provenance table | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L218-L256) |
| **Zone B: 3D Viewport** | `Inspect Grid / Base` vs `Click-to-Place Base` radio, `Focus Block` / `Reset Camera`, `render_tactical_map_3d(height=600)`, `_handle_map_event()` (`v3_last_map_event_id` deduplication), Selected Grid Cell Telemetry Inspector | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L536-L625) |
| **Zone D: Right Deployment** | `Scenario Controls` vs `Selected Base Detail` (`Focus Map`, `Duplicate`, `Remove`, metrics & fleet/crew/comms), target `p`, radius, response min, budget, capacity tier, OPEX checkbox, Fleet/Crew/Comms expander, `Run MILP Opt`, `Clear Bases`, `Reset Default`, `Manual Add Base by Coordinates` | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L257-L369) |
| **Zone E: Bottom Analytics** | 6 KPI cards (`Regional Cell Coverage`, `Priority Demand Covered`, `Tier-1 Critical Covered`, `Valid / Input Bases`, `Total CAPEX (Synthetic)`, `Budget Utilization`), constraint notices, 5 analytical tabs + CSV comparison export | [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L630-L732) |

---

## 2. Executed Headless Streamlit `AppTest` Results

`qa_v3_tester` executed [`tests/unit/test_v3_deployment_ui_and_perf.py`](file:///c:/Users/ghofu/FIREGUARD-ID/tests/unit/test_v3_deployment_ui_and_perf.py) with `AppTest.from_file("src/application/app.py")` (`PASSED`):

1. **`test_p12_ui_full_interactive_workflow` — `PASSED`:**
   - Verified navigation from `app.py` to `"12. 3D Strategic Deployment Simulator"` with zero exceptions (`10 / 10` initial MCLP bases).
   - Verified `Export Scenario Bundle (JSON)` download button presence.
   - Verified Mode B switching across `K-Means` (`3` profile rows) -> `HDBSCAN` (`9` profile rows incl. `-1` noise + `v3_noise_policy` selectbox visible) -> `DEC` (`3` profile rows) with distinct demand coverage percentages.
   - Verified `Clear Bases` -> `0 / 0` bases and `0.00%` regional cell coverage.
   - Verified `Add Hypothetical Base` -> `1 / 1` base, and `Run MILP Opt` -> `10 / 10` bases restored.
   - Verified `Save Scenario to Comparison` populates the comparison table with `scenario_id` rows.
   - Verified layer checkbox toggles (`v3_l_cands`, `v3_l_roads`, `v3_l_hotspots`) update state cleanly without exceptions.
2. **`test_p12_ui_missing_artifact_shows_informative_error` — `PASSED`:**
   - Monkeypatching `get_repo_root` to a temp directory lacking processed/model parquets renders an explicit `st.error` containing `"Missing required deployment artifacts"` and recovery command `"python -m src.application.pipeline --stages all"` without crashing.

---

## 3. Bidirectional 3D Frontend Audit & Browser Verification Boundary

Static inspection of [`frontend/index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html) (`501` lines) verified:
- MapLibre GL JS `4.7.1` + deck.gl `8.9.35` UMD script loading, CARTO dark raster basemap with `#fallback-banner` if CDN/WebGL is unavailable.
- Camera presets (`Top 2D`, `Tilt 48°`, `Steep 62°`, `Yaw -25°`, `Yaw +25°`, `Reset Riau`) plus `NavigationControl`.
- Deck.gl layers (`GeoJsonLayer` boundary, `PolygonLayer` extruded 853 grid / roads / unserved demand / coverage rings, `ScatterplotLayer` VIIRS hotspots / candidate sites / OSM stations, `ColumnLayer` base beacons).
- Draggable `maplibregl.Marker` pins emitting `move_base`, popup `Inspect`/`Delete` emitting `select_base`/`delete_base`, map click in `Click-to-Place Base` mode emitting `add_base`, and grid click emitting `select_grid`.

**Honest Verification Boundary (`NOT_VERIFIED` in Live Browser):**
- Streamlit `AppTest` tests Python UI logic, state transitions, and component payload construction, **not** a live Chromium/WebGL browser engine.
- No headless browser (Playwright/Selenium) was executed against a running `streamlit run` server in this environment; therefore, live browser JS console zero-error verification, WebGL frame rendering, and physical mouse drag-and-drop inside the iframe are recorded as **`NOT_VERIFIED` (live browser)**.

---

## 4. Minor UI/UX Findings (Non-Blocking)

1. **Layer Expander Count Label:** [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L242-L253) labels the expander `"3D Tactical Layers (15)"` while rendering `10` checkboxes + `1` hotspot render-cap slider (`vulnerability`, `priority_tiers`, `coverage_status`, and `elevation_zonal` are switched via `Polygon Fill Coloring` and `3D Extrusion Indicator`).
2. **Mode B Table Orientation:** `pd.DataFrame(result.demand_weight_meta.get("per_cluster_weights", []))` (`L452`) renders a `(11, 3)` transposed table (`cluster_id` as columns, metrics as rows) because `per_cluster_weights` is `dict[int, dict[str, Any]]`.
