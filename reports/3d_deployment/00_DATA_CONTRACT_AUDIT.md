# FIREGUARD ID v3 — Phase 0 Repository Discovery & Data Contract Audit

**Branch:** `prototype-v3` (branched from `prototype-v2` @ `9cf98d9`; `prototype` preserved untouched @ `45b1627`)  
**Scope:** Exploratory Geospatial Decision Support & Infrastructure Simulation (`3D Strategic Deployment Simulator`, Page P12)

---

## 1. Repository & Dependency Audit Summary

### 1.1 Environment & Packages Verified
- `streamlit 1.44.1` (custom bidirectional `components.v1.declare_component` supported natively without extra pip packages)
- `pydeck 0.9.1` (installed, but evaluated as **insufficient** alone because standard `st.pydeck_chart` lacks native arbitrary click-to-place AND drag-and-drop marker relocation events back to Python)
- `shapely 2.1.2`, `scipy 1.15.1` (`scipy.optimize.milp` HiGHS), `numpy 2.2.5`, `pandas 2.2.3`, `fastapi 0.115.12`, `tifffile 2025.1.10`

### 1.2 Dashboard & State Routing Architecture
- `src/application/app.py` dispatches `PAGE_NAMES` from `src/application/state/session_state.py` across Pages 1–11 (`p01_overview.py` .. `p11_report_evidence.py`) and preserves `create_api()` FastAPI endpoints cleanly.
- Page P09 (`src/application/pages/p09_map_explorer.py`) provides 2D Leaflet historical/analytic reference maps and Grid Cell Inspector and must remain intact.
- Page P12 (`src/application/pages/p12_3d_deployment_simulator.py`) integrates as a dedicated additive page (`"12. 3D Strategic Deployment Simulator"`) consuming `src/deployment/` backend services and `src/application/components/tactical_map_3d/`.

---

## 2. Verified Data Contract & Primary Key Joins

See [`00_ARTIFACT_MAPPING.csv`](00_ARTIFACT_MAPPING.csv) for the machine-readable schema contract.

1. **Spatial Grid (`853` rows, `grid_id` unique `853/853`):**
   - `data/processed/riau_grid_analytical.parquet` (`36` cols): cell bounds (`lon_min/max`, `lat_min/max`), `center_lon/lat`, `land_rep_lon/lat`, geodesic `cell_area_km2`, `riau_intersection_area_km2`, VIIRS summary metrics, and `spatial_block`.
   - `data/processed/riau_grid_clustered.parquet` (`42` cols), `riau_vulnerability_profile.parquet` (`48` cols), `riau_spatial_priorities.parquet` (`56` cols), `riau_grid_extended.parquet` (`125` cols): all share an identical 1:1 `grid_id` key across `853` cells.
2. **Model Cluster Assignments (`853` rows each, verified exact `1:1` match with `riau_grid_clustered.parquet`):**
   - **K-Means (`k=3`):** `outputs/models/kmeans/kmeans_assignments.parquet` (`cluster_kmeans`: `{0: 329, 1: 446, 2: 78}`) + `reports/clustering/kmeans_experiments.json`.
   - **HDBSCAN (`min_cluster_size=15, min_samples=10, eom`):** `outputs/models/hdbscan/hdbscan_assignments.parquet` (`cluster_hdbscan`: `{-1: 191, 0: 249, 1: 46, 2: 77, 3: 92, 4: 91, 5: 30, 6: 39, 7: 38}`, `hdbscan_membership_prob`, `is_hdbscan_noise`) + `reports/clustering/hdbscan_experiments.json`.
   - **DEC (`k=3`, `latent_dim=4`):** `outputs/models/dec/dec_assignments.parquet` (`cluster_dec`: `{0: 444, 1: 240, 2: 169}`, `dec_assignment_conf`, `dec_prob_0..2`, `dec_latent_0..3`) + `outputs/models/dec/dec_model.pt` + `reports/clustering/dec_experiments.json`.
   - Cluster summary metrics across all 3 models are verified in `reports/clustering/model_comparison_v2.json` and `reports/vulnerability/cluster_profiles.csv`.
3. **Prioritization & Vulnerability Demand:**
   - `data/processed/riau_spatial_priorities.parquet`: `priority_score` sum `= 362.633546` (`min=0.037631`, `max=0.910082`), `priority_rank` (`1..853`), `priority_class` (`Tier 1..4`, `85` Tier-1 cells), `factor_vulnerability`, `factor_persistence`, `factor_spatial_corridor`, `factor_remoteness_proxy`.
4. **Historical VIIRS Hotspots (`15,510` rows):**
   - `data/processed/firms_viirs_riau_polygon_clipped.parquet` (`2021-01-05` to `2025-12-29`, `lat in [-1.06879, 2.46384]`, `lon in [100.09541, 103.76559]`). Does not contain a native `observation_id` column in the parquet schema; `data_service.py` constructs a deterministic surrogate key `VIIRS_<00000..15509>` from row position and joins coordinates visually as an `OBSERVED` layer.
5. **Province Boundary (`1` feature, `GID_1=IDN.24_1`):**
   - `data/processed/riau_boundary.geojson`: `MultiPolygon` (`73` parts, `1` interior hole, geodesic area `89,874.50 km²`), validated via Shapely `covers` / `intersects`.
6. **Elevation Data Audit (`TERRAIN_ELEVATION_UNAVAILABLE` for continuous 3D terrain mesh):**
   - `data/external/riau_copernicus_dem_glo90_zonal.parquet` (`853` cells, tracked in git) provides cell-level **zonal elevation statistics** (`dem_glo90_mean_m`, `min_m`, `max_m`, `median_m`, `p10_m`, `p90_m`, `pixel_count`).
   - While local raw GeoTIFF tiles exist under `data/external/copernicus_dem_glo90/` (gitignored), continuous quantized 3D terrain-RGB / web terrain tiles are **not** bundled or guaranteed across Colab/offline clones (`TERRAIN_ELEVATION_UNAVAILABLE`). Therefore, the 3D simulator explicitly distinguishes **Zonal DEM Mean Elevation (`m ASL` per 0.1° cell)** from **Analytical Grid Extrusion** (`priority_score`, `hotspot_density_km2`, `frp_total_density_mw_km2`, or model demand weights) and never fabricates continuous terrain relief.
7. **Existing Infrastructure & Accessibility Proxies (`PARTIAL` / `SYNTHETIC`):**
   - `data/external/riau_osm_fire_stations.parquet` (`13` crowd-sourced OSM fire station points with `osm_id`, `latitude`, `longitude`, `grid_id`; `PARTIAL` due to rural under-mapping).
   - `data/external/riau_osm_roads_grid.parquet` (`853` rows, `osm_road_length_km`, `osm_road_density_km_km2`, `osm_dist_nearest_fire_station_km`; `PARTIAL`).
   - `data/external/riau_peatland_khg_grid.parquet` (`853` rows, `peat_area_ratio`, `khg_area_ratio`; `PARTIAL`, BIG 2024-08-08 public snapshot).
   - `src/optimization/` (`M1..M6`) + `config/optimization.yaml`: distances use WGS84 `haversine_km * 1.35` (`road_detour_factor`) / `45.0 km/h` (`avg_response_speed_kmh`) proxy (`35.0 km` coverage threshold, `60.0 min` response threshold). All capacity tiers (`small/medium/large`), fleet counts, crew limits, relay assumptions, and CAPEX/OPEX costs carry `is_synthetic_scenario=True` (`SRC-10` unavailable).

---

## 3. Documented Blockers & Constraints

1. **Continuous 3D Terrain Mesh (`BLOCKED / UNAVAILABLE`):** Web `terrain-rgb` / quantized mesh tiles are unavailable offline and in tracked git artifacts (`TERRAIN_ELEVATION_UNAVAILABLE`). Mitigated via tracked Copernicus GLO-90 zonal elevation (`dem_glo90_mean_m`) + analytical 3D column extrusion with explicit legend disambiguation.
2. **Real BPBD / Manggala Agni Operational Inventory (`SYNTHETIC` — `SRC-10`):** No verified public inventory exists in repository; user-placed and MILP-optimized bases, capacities, fleet, crew, relays, and budgets operate transparently under `SYNTHETIC_OPERATIONAL_SCENARIO — NOT FIELD-VERIFIED`.
3. **Soil Bearing / Land-Use Construction Suitability (`SITE_FEASIBILITY_UNKNOWN`):** While land-cell intersection and OSM/KHG context can be inspected, engineering geotechnical construction feasibility is unavailable locally and flagged `SITE_FEASIBILITY_UNKNOWN` when a coordinate lacks field-verified suitability.
