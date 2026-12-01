# FIREGUARD ID v3 — 3D Strategic Deployment Simulator User Guide

**Page:** `12. 3D Strategic Deployment Simulator` (`src/application/pages/p12_3d_deployment_simulator.py`)  
**Study Region:** Riau Province, Indonesia (`853` analytical `0.1°` grid cells, GADM 4.1 `IDN.24_1`, `89,874.50 km²`)  
**Backend Engine:** `src/deployment/` + `src/optimization/` (`scipy.optimize.milp` HiGHS)  
**3D Canvas:** `src/application/components/tactical_map_3d/` (MapLibre GL JS + deck.gl)

> **SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED**  
> All base locations, capacity tiers, fleet inventories, staffing rosters, radio relays, and CAPEX/OPEX costs in this simulator are synthetic planning scenarios (`SRC-10` unavailable locally). Travel distances and durations are labeled **ESTIMATED RESPONSE TIME** and use the `haversine_km × 1.35 detour ÷ 45.0 km/h` proxy, not real road-network routing. Continuous 3D web terrain relief is **`TERRAIN_ELEVATION_UNAVAILABLE`**; 3D column heights represent analytical metrics or Copernicus GLO-90 `0.1°` cell zonal means only.

---

## 1. Launching the Application

From the repository root:

```bash
streamlit run src/application/app.py
```

In the left navigation sidebar, select **`12. 3D Strategic Deployment Simulator`**.

### Required Repository Artifacts
On load, Page P12 calls `load_deployment_data_bundle()` (`src/deployment/data_service.py`) to align the 853-cell grid, clustering assignments, priority demand, boundary polygon, and operational defaults. If required processed or model artifacts are missing, the page displays an explicit error and recovery command instead of falling back to mock data:

```bash
python -m src.application.pipeline --stages all
```

---

## 2. Google Colab Compatibility (T4 GPU vs. CPU)

FIREGUARD ID v3 supports both local workstations and Google Colab (`requirements-colab.txt` preserves Colab's pre-installed PyTorch stack without ABI restarts; see [COLAB_SETUP.md](COLAB_SETUP.md)):

| Component / Stage | T4 GPU Runtime | CPU-Only Runtime | Honest Scope & Runtime Notes |
|---|---|---|---|
| **Page P12 Backend (`src/deployment/` & HiGHS MILP)** | Runs on **CPU** | Runs on **CPU** | Page P12 reads pre-computed clustering parquet assignments (`outputs/models/*/*.parquet`) and solves coverage matrices and MILP modules (`M1–M6`) via NumPy, Pandas, Shapely, and `scipy.optimize.milp` (HiGHS). **A T4 GPU is not used or required by Page P12 itself.** |
| **Upstream DEC Training (`--stages clustering` / `all`)** | Accelerated via `torch.cuda.is_available()` (~20–40 s) | Automatic CPU fallback (~2–4 min) | Only `src/models/dec_model.py` uses CUDA if regenerating clustering checkpoints from scratch. If Colab GPU allocation is unavailable or pending, CPU fallback executes cleanly. |
| **3D Map Rendering (`MapLibre GL JS + deck.gl`)** | Browser WebGL (Client GPU) | Browser WebGL (Client GPU) | 3D rendering runs in **your local web browser** over the HTTPS tunnel (`cloudflared`), not on Colab's T4 GPU. Requires browser WebGL and CDN access (`unpkg.com`, CARTO Dark tiles). If blocked offline, the map displays a diagnostic fallback banner while all backend tables, charts, MILP solvers, and exports remain operational. |

To expose the Streamlit dashboard from Google Colab over HTTPS:

```bash
pip install -q -r requirements-colab.txt
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
chmod +x cloudflared
nohup streamlit run src/application/app.py --server.port 8501 --server.headless true > streamlit.log 2>&1 &
./cloudflared tunnel --url http://localhost:8501
```

---

## 3. Workspace Layout Overview

Page P12 is organized into five synchronized zones:

1. **Zone A — Top Command Bar:** Displays active region (`Riau Province (853 Grid Cells)`), selected clustering model, demand evaluation mode, SHA-256 dataset fingerprint, latest pipeline timestamp, and real-time scenario feasibility badge (`FEASIBLE`, `PARTIALLY_FEASIBLE`, `INFEASIBLE`, `INVALID_INPUT`, or `NOT_EVALUATED`), alongside **Save Scenario to Comparison** and **Export Scenario Bundle (JSON)**.
2. **Zone C — Left Intelligence Panel (`C. Intelligence & Model Layer`):** Model selector, demand mode, HDBSCAN noise policy, 3D extrusion & coloring selectors, layer visibility controls, spatial block focus, post-hoc cluster profile table, Mode B weight breakdown, and provenance summary.
3. **Zone B — Center Interactive 3D Viewport (`B. 3D Tactical Geospatial Viewport (Riau)`):** Interactive WebGL 3D map with camera controls, Click-to-Place Base, draggable base markers, hover tooltips, and the **Selected Grid Cell Telemetry Inspector**.
4. **Zone D — Right Deployment Panel (`D. Deployment & Scenario Panel`):** Switches between **Scenario Controls** (Manual vs. MILP Optimization Recommendation, base count, radius/time thresholds, capacity tiers, budget limit, fleet/crew/comms limits, manual coordinate entry) and **Selected Base Detail** (inspection, map focus, duplicate, remove).
5. **Zone E — Bottom Operational Analytics & Comparisons:** Six top-level KPI cards, constraint/validation notice banner, and five analytical tabs.

---

## 4. Command Bar Actions (Zone A)

- **Feasibility Status Badge:**
  - `FEASIBLE`: All valid bases pass budget, capacity tier, fleet, personnel safety, and communications relay coverage checks.
  - `PARTIALLY_FEASIBLE`: Hard constraints pass, but partial gaps remain (e.g., some bases uncovered by comms relays, partial unmet fleet/staffing demand, or unconfirmed bases excluded).
  - `INFEASIBLE`: Hard constraint violated (budget exceeded, base capacity tier overloaded, fleet/personnel MILP failure, or safety ratio violation).
  - `INVALID_INPUT`: Candidate sites exist, but all were rejected during site validation (e.g., out-of-boundary without confirmation or invalid coordinates).
  - `NOT_EVALUATED`: Zero active bases in the current scenario.
- **Save Scenario to Comparison:** Appends the current evaluated scenario snapshot (`DeploymentEvaluationResult`) to the session comparison list for benchmarking in Bottom Tab 4.
- **Export Scenario Bundle (JSON):** Downloads `fireguard_v3_<scenario_name>_<scenario_id>.json` containing configuration, provenance, feasibility status, violations, regional/budget summaries, demand metadata, base validations, per-base resource summary, cluster coverage, and grid coverage summary.

---

## 5. Left Intelligence Panel (Zone C)

### 5.1 Model & Demand Controls
- **Clustering Model:** Switch between `K-Means` (`k=3`), `HDBSCAN` (`8` core clusters + `191` noise `-1` cells), and `DEC` (`k=3` neural autoencoder).
- **Demand Evaluation Mode:**
  - `Mode A — Shared Priority Baseline`: Evaluates all models against the identical `priority_score` baseline for fair cross-model comparison.
  - `Mode B — Model-Aware Demand`: Applies a post-hoc `50/50` blend of `priority_score` and a cluster-level activity factor (`log1p` + min-max across 4 physical indicators), rescaled so total positive demand matches the baseline sum (`362.633546` when no cells are excluded).
- **HDBSCAN Noise (-1) Policy** *(visible when `HDBSCAN` is selected)*:
  - `include_as_demand`: Retains all `191` noise cells (`79.06%` of hotspots) in the demand objective.
  - `exclude_noise`: Zeros noise-cell demand weights (`0.0`) so siting focuses exclusively on core HDBSCAN clusters.
  - `evaluate_separately`: Retains noise cells in demand while reporting dedicated noise vs. non-noise coverage metrics.

### 5.2 3D Visual Encoding & Spatial Focus
- **3D Extrusion Indicator:** Selects what 3D polygon column heights represent:
  - `Active Demand Weight` (`ANALYTICAL_EXTRUSION`)
  - `Baseline Priority Score` (`ANALYTICAL_EXTRUSION`)
  - `Hotspot Density (per km²)` (`ANALYTICAL_EXTRUSION`, `log1p`-scaled)
  - `Total FRP Density (MW/km²)` (`ANALYTICAL_EXTRUSION`, `log1p`-scaled)
  - `Zonal Mean Elevation (m ASL — NOT 3D Terrain Mesh)` (`ZONAL_CELL_MEAN_ELEVATION_M` from Copernicus GLO-90 `0.1°` cell averages; scales positive mean meters ASL by `180 × Extrusion Height Scale`)
- **Polygon Fill Coloring:** Colors grid cells by `Active Model Clusters`, `Vulnerability Tiers`, `Priority Tiers`, `Coverage Status` (cyan covered vs. red uncovered), or `Zonal DEM Elevation`.
- **Extrusion Height Scale:** Multiplier from `0.2` to `2.5` (default `1.0`).
- **Spatial Block Focus:** Filter focus to `All Riau`, `NE`, `NW`, `SE`, or `SW`. Selecting a quadrant displays a **Focus Block** button above the map to smoothly pan and zoom the camera to that quadrant.

### 5.3 Tactical Layer Controls (`3D Tactical Layers (15)`)
Expanding **3D Tactical Layers (15)** exposes the 10 individual layer visibility toggles and the hotspot render cap (combined with the 5 polygon extrusion/color theme views above):

| Toggle / Control | Default | Description |
|---|---:|---|
| **Riau GADM 4.1 Boundary** | On | Province MultiPolygon outline (`IDN.24_1`, excluding interior hole). |
| **0.1° Spatial Grid & Extrusion** | On | 853 extruded analytical grid polygons. |
| **Active Model Cluster Fill** | On | Cluster color encoding on the 3D grid layer. |
| **Historical VIIRS Hotspots (OBSERVED)** | On | Observed NASA FIRMS VIIRS N20 thermal anomalies (`2021–2025`), sorted by FRP descending. |
| **Active Deployment Bases** | On | 3D base beacons and interactive draggable HTML markers. |
| **Coverage Radius Zones** | On | Pre-computed geodesic effective coverage rings (`coverage_radius_km / detour_factor`, bounded by `speed * response_threshold`). |
| **Unserved Demand Outlines** | On | Red outlines highlighting uncovered cells with positive active demand. |
| **Existing OSM Stations (PARTIAL)** | On | Crowd-sourced OpenStreetMap fire station points (`13` stations; incomplete rural coverage). |
| **MCLP Candidate Grid Sites** | Off | Top-40 well-spaced (`>= 25 km`) candidate sites used by Module 1 MCLP. |
| **OSM Road Density Proxy (PARTIAL)** | Off | Flat polygon overlay showing OSM road density (`500/853` nonzero cells). |
| **VIIRS Hotspot Render Cap** | `2,500` | Slider from `500` to `15,510` controlling maximum rendered VIIRS points for WebGL responsiveness. |

### 5.4 Intelligence Sub-Tables
Below the controls, Zone C renders:
- **Cluster Distribution & Post-Hoc Profile:** Cell counts, cell share (`%`), total hotspots, mean hotspot density, and post-hoc tier labels.
- **Mode B — Model-Aware Demand Weights** *(when Mode B is active)*: Exact formula summary and per-cluster activity factors, mean demand weights, and demand share (`%`).
- **Data Provenance & Coverage:** Summary table of category, validation status, and source artifact path.

---

## 6. Interactive 3D Map & Grid Inspector (Zone B)

### 6.1 Map Click Mode & Camera Controls
Above the map canvas:
- **Map Click Action:**
  - `Inspect Grid / Base`: Clicking a grid polygon highlights it in white and loads its telemetry into the **Selected Grid Cell Telemetry Inspector** below the map. Clicking a base marker selects it and opens a popup with **Inspect** and **Delete** buttons.
  - `Click-to-Place Base`: Clicking anywhere on the Riau grid or basemap immediately deploys a new `USER_XX` hypothetical base at those exact WGS84 coordinates and triggers live Python re-evaluation.
- **Focus Block `<NE|NW|SE|SW>`:** Shown when a spatial quadrant is chosen in the Left Panel.
- **Reset Camera:** Flies the viewport back to the default Riau overview (`lat=0.65`, `lon=101.68`, `zoom=6.95`, `pitch=48°`).

Inside the top-right HUD of the 3D canvas:
- **Top 2D:** Sets `pitch=0°`, `bearing=0°` (top-down orthographic-style view).
- **Tilt 48°:** Sets standard `pitch=48°`.
- **Steep 62°:** Sets steep oblique `pitch=62°` for inspecting tall extrusion columns.
- **Yaw -25° / Yaw +25°:** Rotates camera bearing by `-25°` or `+25°`.
- **Reset Riau:** Restores default center, zoom, `pitch=48°`, and `bearing=-14°`.
- Standard mouse/touch drag pans, right-drag (or Ctrl+drag) rotates/tilts, scroll zooms, and the bottom-right MapLibre `NavigationControl` provides zoom/compass/pitch buttons.

### 6.2 Draggable Base Markers & Tooltips
- **Drag-and-Drop Repositioning:** Drag any numbered base marker (`1`, `2`, ...) to a new coordinate. On release (`dragend`), Python validates boundary containment, nearest grid cell, peatland/OSM context, coverage, and all MILP resource modules, updating `site_category` to `USER_HYPOTHETICAL_SITE`.
- **Marker Colors:** Cyan = valid active base; Amber/Gold = currently selected base; Red = invalid or excluded out-of-boundary base.
- **Hover Tooltips:** Hovering over grid cells displays `grid_id`, coverage status, cluster label, priority class/score, demand weight, hotspots, fire days, nearest base, `ESTIMATED RESPONSE TIME` proxy, and zonal DEM mean. Hovering over hotspots, OSM stations, or MCLP candidates shows their observed/candidate metadata.

### 6.3 Selected Grid Cell Telemetry Inspector
Expand **Selected Grid Cell Telemetry Inspector** below the map (auto-expands when a grid cell is clicked) or choose any `grid_id` from the priority-ranked dropdown to inspect exact cell metrics (`cluster_label`, `is_hdbscan_noise`, `priority_class`, `priority_score`, `active_demand_weight`, `vulnerability_class`, `hotspot_count_observed`, `coverage_status`, `nearest_base_id`, `estimated_response_time_min_proxy`, `nearest_effective_road_km_proxy`, `dem_glo90_mean_m_zonal`, and `qa_interpretation_caveat`).

---

## 7. Right Deployment & Scenario Panel (Zone D)

Toggle **Right Panel View** between **Scenario Controls** and **Selected Base Detail** (available whenever at least one base is present).

### 7.1 Scenario Controls
- **Scenario Name:** Custom label used in comparison tables and JSON exports (default `Scenario_01`).
- **Site Selection Mode:** `Manual Placement` vs. `Optimization Recommendation`.
- **Target Bases (`p`):** Slider `1`–`20` (YAML default `10`) used when clicking **Run MILP Opt**.
- **Coverage Radius (km):** Slider `10.0`–`80.0` km (YAML default `35.0` km effective road distance).
- **Response Threshold (min):** Slider `20.0`–`120.0` min (YAML default `60.0` min). A cell is covered only if both `effective_road_km <= coverage_radius_km` and `estimated_response_time_min <= response_time_threshold_min`.
- **Budget Limit (M IDR):** Numeric input `0`–`200,000` M IDR (initialized from max `module6_budget.budget_scenarios_million_idr` = `65,000` M IDR; `module2_capacity` default is `32,000` M IDR).
- **Capacity Tier Mode:**
  - `auto`: Runs Module 2 MILP (`solve_base_capacity`) to choose optimal `small` (`40.0` max demand / `1,500M` IDR / `20` storage units), `medium` (`90.0` / `2,800M` / `45`), or `large` (`160.0` / `4,500M` / `80`) per base.
  - `small` / `medium` / `large`: Forces a uniform fixed tier across all valid bases and flags any demand overload.
- **Include Annual OPEX in Budget:** When unchecked (default), budget compliance checks `Total CAPEX (Base + Fleet + Comms)`. When checked, budget compliance checks `CAPEX + Annual Crew OPEX` (`72M IDR` per assigned personnel/year).
- **Fleet, Crew & Proxy Assumptions (YAML Defaults):** Adjust synthetic inventory caps:
  - `Available Fire Trucks` (`24`), `Available Water Tankers` (`18`), `Available Portable Pumps` (`60`)
  - `Total Personnel Pool` (`320`), `Max Comms Relays` (`8`)
  - `Allow Unconfirmed Out-of-Boundary Sites` (default `False` — bases outside Riau GADM `IDN.24_1` are excluded from evaluation unless explicitly enabled)

### 7.2 Action Buttons & Manual Coordinate Entry
- **Run MILP Opt:** Solves Module 1 MCLP (`solve_mclp`) on the active model's demand weights for `Target Bases (p)`, replacing the current base list with `OPT_01..OPT_p`.
- **Clear Bases:** Empties all active bases (`NOT_EVALUATED` state) so you can build a deployment plan from scratch via Click-to-Place or coordinate entry.
- **Reset Default:** Restores the default YAML parameters and re-runs MCLP (`p=10`).
- **Manual Add Base by Coordinates:** Enter a custom `Base Label`, `Latitude`, and `Longitude`, then click **Add Hypothetical Base**.

### 7.3 Selected Base Detail View
When inspecting a base:
- **Focus Map:** Flies the 3D camera directly to that base (`zoom=8.8`, `pitch=56°`).
- **Duplicate:** Clones the base as `DUP_XX` offset by `+0.03°` lat/lon (`USER_HYPOTHETICAL_SITE`).
- **Remove:** Deletes the base and triggers immediate scenario recalculation.
- **Base Telemetry:** Displays `site_category`, `site_feasibility_flag` (`SITE_FEASIBILITY_UNKNOWN`, `LOW_LAND_FRACTION_CHECK`, `OUT_OF_BOUNDARY`, or `INVALID_COORDS`), nearest grid cell, covered cells, Tier-1 covered cells, mean estimated response time, overlapping cells, capacity tier & utilization `%`, base CAPEX/OPEX, dominant cluster in coverage, and allocated trucks/tankers/pumps/crew/comms status.

---

## 8. Bottom Operational Analytics & Comparisons (Zone E)

Six summary KPIs appear above the tabs: **Regional Cell Coverage**, **Priority Demand Covered**, **Tier-1 Critical Covered**, **Valid / Input Bases**, **Total CAPEX (Synthetic)**, and **Budget Utilization**. Any constraint violations or site rejections appear in a warning banner directly below the KPIs.

### Tab 1: Cluster Coverage Breakdown
Displays per-cluster cell counts, covered/uncovered cells, demand coverage `%`, Tier-1 coverage, and a Plotly stacked bar chart (isolating HDBSCAN `-1` noise as its own row/bar).

### Tab 2: Cross-Model Comparison (KM / HDBSCAN / DEC)
Evaluates the **exact same active base coordinates and operational parameters** across `K-Means`, `HDBSCAN`, and `DEC`, displaying a unified comparison table and Plotly bar chart of demand coverage `%` colored by `feasibility_status`.

### Tab 3: Budget & Base Count Tradeoff
Click **Run Base-Count & Budget Tradeoff Sweep** to run MCLP recommendations across `p = [5, 8, 10]` and representative low/medium/high budget ceilings (`15,000M`, `35,000M`, `65,000M` IDR from `config/optimization.yaml`), rendering a tradeoff table and CAPEX-vs-coverage scatter plot.

### Tab 4: Saved Scenario Comparison
Displays all scenarios saved via **Save Scenario to Comparison** side by side and provides **Download Scenario Comparison (CSV)** (`fireguard_v3_scenario_comparison.csv`).

### Tab 5: Guardrails & Data Provenance
Lists core academic/operational guardrails and the full artifact provenance table (`key`, `artifact`, `category`, `status`, `note`).
