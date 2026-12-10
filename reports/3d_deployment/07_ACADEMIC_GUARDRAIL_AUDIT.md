# FIREGUARD ID v3 — Academic & Operational Guardrail Audit (`07_ACADEMIC_GUARDRAIL_AUDIT.md`)

**Audit Basis:** Direct inspection of [`src/deployment/*.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/data_service.py), [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py), [`index.html`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/components/tactical_map_3d/frontend/index.html), and [`00_ARTIFACT_MAPPING.csv`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/3d_deployment/00_ARTIFACT_MAPPING.csv).

---

## 1. Phase 10 Eight-Category Data Provenance Audit

[`PROVENANCE_CATEGORIES`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/schemas.py#L52-L61) defines all `8` required categories. Verification of runtime provenance mapping:

| # | Provenance Category | Source Artifact / Mechanism | Exact Status / Scope in Simulator |
|---:|---|---|---|
| 1 | `OBSERVED` | `data/processed/firms_viirs_riau_polygon_clipped.parquet` (`15,510` rows), `riau_boundary.geojson` (`IDN.24_1`), `riau_osm_fire_stations.parquet` (`13` rows) | VIIRS thermal anomalies (`viirs_obs_idx` surrogate key); GADM boundary; OSM stations flagged `PARTIAL` |
| 2 | `DERIVED` | `riau_spatial_priorities.parquet` (`853` cells), `riau_copernicus_dem_glo90_zonal.parquet`, `riau_osm_roads_grid.parquet`, `riau_peatland_khg_grid.parquet` | 0.1° priority demand, Copernicus zonal mean elevation (`VERIFIED_ZONAL_ONLY`), OSM road & BIG peatland (`PARTIAL`) |
| 3 | `MODEL_OUTPUT` | `kmeans_assignments.parquet`, `hdbscan_assignments.parquet`, `dec_assignments.parquet` | 1:1 `grid_id` cluster assignments (`853` cells); HDBSCAN isolates `191` noise `-1` cells |
| 4 | `POST_HOC_INTERPRETATION` | `reports/vulnerability/cluster_profiles.csv`, `riau_vulnerability_profile.parquet`, `model_adapter.py`, `demand_weighting.py` | Dynamic `activity_index` & post-hoc tier labels (`Low`/`Moderate`/`High` + `Density Noise`) |
| 5 | `PROXY` | `src/optimization/common.py`, `src/deployment/coverage_engine.py` | `ESTIMATED RESPONSE TIME = (haversine_km * 1.35) / 45.0 km/h`; isotropic `55.0 km` radio LOS proxy |
| 6 | `SYNTHETIC` | `config/optimization.yaml`, `budget_engine.py`, `schemas.py` (`is_synthetic_scenario=True`) | Base capacity tiers, fleet counts, personnel rosters, relays, CAPEX/OPEX (`SRC-10` absent) |
| 7 | `USER_INPUT` | `p12_3d_deployment_simulator.py`, `tactical_map_3d/frontend/index.html` | Interactive click-to-place, marker drag, coordinate entry (`USER_HYPOTHETICAL_SITE`), sliders & toggles |
| 8 | `OPTIMIZATION_OUTPUT` | `scenario_manager.py::recommend_optimal_sites`, `budget_engine.py` | HiGHS MILP outputs (`OPT_01..OPT_p`, `selected_tier`, fleet/crew/relay allocations) |

---

## 2. Verification of All 10 Phase 10 Guardrails

| ID | Guardrail Requirement | Implementation Verification | Status |
|---:|---|---|---|
| G01 | **VIIRS hotspots are thermal anomalies, not unique fire incidents** | Enforced in `data_service.py` (`L216`), `index.html` tooltip (`L234: "(VIIRS Observed Anomaly)"`), and P12 Tab 5 Guardrail #1 (`L722`) | **PASSED** |
| G02 | **Zero-detection cells (`249/853`) do not prove zero fire risk** | Preserved as `"No Detections Observed (QA Caveat)"` (`map_data_builder.py`), `qa_interpretation_caveat` exposed in Grid Inspector (`L623`), P12 Tab 5 #2 (`L723`) | **PASSED** |
| G03 | **Raw cluster IDs (`0, 1, 2`) are never treated as ordered risk** | `model_adapter.py::compute_cluster_activity_index()` & `_assign_posthoc_tiers()` rank clusters dynamically from 4 physical indicators; P12 Tab 5 #3 (`L724`) | **PASSED** |
| G04 | **HDBSCAN `-1` noise (`191` cells, `79.06%` hotspots) never labeled low risk** | Isolated as `"Noise (-1) — Isolated Low-Density / Extreme Anomaly"` (`HDBSCAN_NOISE_RGB=[192,38,211]`), selectable 3-policy handling (`include_as_demand`, `exclude_noise`, `evaluate_separately`), P12 Tab 5 #4 (`L725`) | **PASSED** |
| G05 | **Mode A vs Mode B separation & demand conservation** | `demand_weighting.py` keeps Mode A identical (`priority_score`, sum `362.633546`) and Mode B transparent (`50/50` blend, positive weights rescaled to `362.633546`) | **PASSED** |
| G06 | **Distance/travel time explicitly labeled `ESTIMATED RESPONSE TIME` proxy** | `coverage_engine.py::DISTANCE_PROXY_LABEL` (`L18`), P12 banner (`L206-L208`), Command Bar (`L435`), Grid Inspector (`L620-L621`), map tooltip (`L220: "(Proxy)"`) | **PASSED** |
| G07 | **Synthetic operational scenario banner (`SRC-10` absent)** | `SYNTHETIC_BANNER = "SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED"` rendered in P12 disclaimer (`L205`), `budget_summary`, and `export_scenario_bundle()` (`L364`) | **PASSED** |
| G08 | **Continuous terrain mesh `TERRAIN_ELEVATION_UNAVAILABLE` vs zonal DEM** | `data_service.py` sets `terrain_status="TERRAIN_ELEVATION_UNAVAILABLE"`; `map_data_builder.py` tags `ZONAL_CELL_MEAN_ELEVATION_M` vs `ANALYTICAL_EXTRUSION`; displayed in `index.html` HUD badge (`L473`) | **PASSED** |
| G09 | **Site feasibility `SITE_FEASIBILITY_UNKNOWN` inside Riau** | `site_evaluator.py` (`L164-L169`) sets `SITE_FEASIBILITY_UNKNOWN` for interior sites (`riau_area_fraction >= 0.25`) without fabricating soil/zoning data; P12 Tab 5 #8 (`L729`) | **PASSED** |
| G10 | **Partial infrastructure datasets (`OSM`, `BIG KHG`) & Zero-Math-in-JS** | `data_service.py` marks `osm_infrastructure` & `peatland_khg` as `PARTIAL`; AST + JS audit confirms zero spatial/OR math in `index.html` (`0` forbidden math implementations) | **PASSED** |
