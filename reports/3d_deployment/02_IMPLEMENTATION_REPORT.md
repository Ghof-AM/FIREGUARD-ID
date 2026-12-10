# FIREGUARD ID v3 — Implementation Report (`02_IMPLEMENTATION_REPORT.md`)

**Branch:** `prototype-v3`  
**Scope:** 3D Strategic Deployment Simulator (`src/deployment/`, `src/application/components/tactical_map_3d/`, and `src/application/pages/p12_3d_deployment_simulator.py`)  
**Dataset Fingerprint:** `4dabea9fa26a7cc7` (`853` Riau grid cells × `78` joined columns, `15,510` VIIRS hotspots, `13` OSM fire stations)

---

## 1. Architecture & Delivered Module Inventory

FIREGUARD ID v3 adds an interactive 3D deployment decision-support layer (`Page 12`) strictly separated from the existing 11 analytical pages (`P01`–`P11`) and FastAPI service (`src/application/app.py::create_api()`). All analytical math, geospatial joins, and HiGHS MILP optimizations run in pure Python (`src/deployment/` + `src/optimization/`), while the browser component (`MapLibre GL JS 4.7.1 + deck.gl 8.9.35`) handles only WebGL rendering, camera orientation, tooltips, and structured coordinate/selection callbacks.

| Component / Module | File Path | Lines | Classes / Functions | Responsibility |
|---|---|---:|---|---|
| Package Exports | [`src/deployment/__init__.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/__init__.py) | 32 | `0` / `0` | Public exports of contracts & parameter builders |
| Contracts & Defaults | [`src/deployment/schemas.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/schemas.py) | 208 | `4` / `4` | `BaseSite`, `DeploymentParameters`, `DeploymentDataBundle`, `DeploymentEvaluationResult`, `build_default_parameters` |
| Data Service | [`src/deployment/data_service.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/data_service.py) | 271 | `0` / `2` | Verified 1:1 `grid_id` join across priorities, K-Means/HDBSCAN/DEC, DEM zonal, OSM, peatland, VIIRS, boundary, YAML |
| Model Adapter | [`src/deployment/model_adapter.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/model_adapter.py) | 325 | `0` / `5` | Dynamic post-hoc activity ranking (`log1p` + min-max), tactical RGB mapping, HDBSCAN `-1` isolation |
| Demand Weighting | [`src/deployment/demand_weighting.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/demand_weighting.py) | 196 | `0` / `2` | Mode A (`Shared Priority Baseline`) vs Mode B (`Model-Aware Demand`) & 3 HDBSCAN noise policies |
| Site Evaluator | [`src/deployment/site_evaluator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/site_evaluator.py) | 216 | `0` / `2` | WGS84 validation, GADM Riau `covers()`, nearest cell, BIG peatland, OSM distance, `< 2.0 km` overlap check |
| Coverage Engine | [`src/deployment/coverage_engine.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/coverage_engine.py) | 439 | `0` / `4` | `compute_travel_matrix` coverage/overlap, nearest-base demand assignment, cluster & regional summaries |
| Budget & MILP Engine | [`src/deployment/budget_engine.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/budget_engine.py) | 756 | `0` / `5` | Integrates Phase 8 Modules 2, 3, 4, 5, and Module 6 unit costs; SHA-256 cached M5 comms MILP (`max=64`) |
| Comparison Engine | [`src/deployment/comparison_engine.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/comparison_engine.py) | 184 | `0` / `5` | `compare_scenarios`, `compare_across_models`, `run_budget_and_count_tradeoff` |
| Scenario Manager | [`src/deployment/scenario_manager.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/scenario_manager.py) | 378 | `0` / `5` | `recommend_optimal_sites` (M1 MCLP), SHA-256 `evaluate_scenario` cache, `export_scenario_bundle` |
| 3D Payload Builder | [`src/deployment/map_data_builder.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/map_data_builder.py) | 364 | `0` / `3` | Pre-computes 853 cell polygons, heights (`ANALYTICAL_EXTRUSION` vs `ZONAL_CELL_MEAN_ELEVATION_M`), rings, markers |
| Streamlit Bridge | [`src/application/components/tactical_map_3d/__init__.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/__init__.py) | 29 | `0` / `1` | `components.declare_component("fireguard_tactical_map_3d")` |
| 3D WebGL Frontend | [`src/application/components/tactical_map_3d/frontend/index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html) | 501 | JS UI | MapLibre GL JS + deck.gl layers, draggable base pins, click-to-place, camera pitch/yaw, offline fallback |
| Page P12 UI | [`src/application/pages/p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py) | 732 | `0` / `7` | 5-zone command layout, event deduplication (`v3_last_map_event_id`), Plotly analytics, JSON/CSV export |
| App & Session State | [`src/application/app.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/app.py), [`src/application/state/session_state.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/state/session_state.py) | 179 / 40 | `1` / `1` | 12-page `PAGE_NAMES` dispatch & persistent `v3_*` session keys |

Total implementation footprint: **3,369** lines across `src/deployment/` (`11` files) and **1,262** lines across the bidirectional 3D component and Page P12 UI (`3` files).

---

## 2. Phase 8 Optimization & Existing Component Reuse

Rather than re-implementing solvers, `src/deployment/` imports and orchestrates the verified Phase 8 solvers directly:
- `src/optimization/common.py`: `select_candidate_sites`, `compute_travel_matrix`
- `src/optimization/base_location.py`: `solve_mclp` (called in `scenario_manager.py::recommend_optimal_sites`)
- `src/optimization/base_capacity.py`: `TIER_ORDER`, `solve_base_capacity` (called in `budget_engine.py::_allocate_capacity` with unconstrained fallback diagnostics when `capacity_tier == "auto"`)
- `src/optimization/fleet_equipment.py`: `solve_fleet_milp`
- `src/optimization/personnel.py`: `solve_personnel_milp`
- `src/optimization/comms_coordination.py`: `run_comms_optimization` (wrapped with strict + soft-fallback evaluation and an in-memory 64-entry SHA-256 `_COMMS_CACHE` keyed by base coordinates, demand hash, and relay configuration)
- `src/geospatial/geometry.py`: `load_boundary_geometry`, `haversine_km`

All default operational parameters (`n_bases=10`, `coverage_radius_km=35.0`, `response_time_threshold_min=60.0`, `detour_factor=1.35`, `avg_response_speed_kmh=45.0`, `budget_limit_million_idr=65000.0`, `available_fire_trucks=24`, `available_water_tankers=18`, `available_portable_pumps=60`, `total_personnel_available=320`, `max_relays=8`) are read dynamically from [`config/optimization.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/optimization.yaml) via [`build_default_parameters()`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/schemas.py#L138-L161).

---

## 3. Anti-Hardcode AST & Zero-Math-in-JS Audit

An automated Python AST + static token inspection across all `13` v3 Python source files and [`index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html) verified:
- **Zero** `mock`, `dummy`, `placeholder`, `todo`, `fixme`, or `fake_` tokens in any of the `13` Python files (`0` hits).
- **Zero** distance, routing, MILP, CAPEX/OPEX, or demand-weighting math in [`index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html) (`haversine`: `0`, `detour_factor`: `0`, `highs`: `0`, `capex`: `0`, `opex`: `0`, `solve_`: `0`, `compute_demand`: `0`; the single case-insensitive `milp` match on line 159 is UI notice text: `"Analytical tables & MILP backend remain active."`).
- **One minor UI label observation (non-blocking):** In [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L242-L253), the expander is titled `"3D Tactical Layers (15)"` while rendering `10` explicit layer checkboxes plus `1` VIIRS hotspot render-cap slider; the remaining analytical views (`Vulnerability Tiers`, `Priority Tiers`, `Coverage Status`, `Zonal DEM Elevation`) are controlled via the `Polygon Fill Coloring` and `3D Extrusion Indicator` selectboxes (`L233-L239`).
- **One minor table orientation observation (non-blocking):** In [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py#L452), `demand_weight_meta["per_cluster_weights"]` is a `dict[int, dict[str, Any]]`, so `pd.DataFrame(...)` produces an `(11, 3)` table for K-Means (`columns=[1, 0, 2]`, metrics as rows) rather than clusters as rows.
