# FIREGUARD ID v3 — 3D Deployment Data Provenance Specification

**Authoritative Contracts:**
- Typed provenance enumeration: `PROVENANCE_CATEGORIES` in [schemas.py](../src/deployment/schemas.py)
- Artifact contract matrix: [00_ARTIFACT_MAPPING.csv](../reports/3d_deployment/00_ARTIFACT_MAPPING.csv)
- Runtime loader & provenance registry: `load_deployment_data_bundle()` in [data_service.py](../src/deployment/data_service.py)
- Upstream source audit: [DATA_SOURCE_REGISTER.md](DATA_SOURCE_REGISTER.md)

---

## 1. Eight Canonical Provenance Categories

Every layer, table, coordinate, metric, and UI banner in FIREGUARD ID v3 belongs to one of the **8 provenance categories** defined in `PROVENANCE_CATEGORIES`:

| # | Category | Meaning in FIREGUARD ID v3 | Primary Artifacts / Modules |
|---|---|---|---|
| 1 | `OBSERVED` | Empirical satellite thermal detections, administrative polygon boundaries, or crowd-sourced point locations without model transformation. | `data/processed/firms_viirs_riau_polygon_clipped.parquet`, `data/processed/riau_boundary.geojson`, `data/external/riau_osm_fire_stations.parquet` (`PARTIAL`) |
| 2 | `DERIVED` | Deterministic geospatial aggregations, grid cells, priority index calculations, zonal DEM statistics, and contextual land/road ratios computed from observed inputs. | `data/processed/riau_grid_analytical.parquet`, `data/processed/riau_spatial_priorities.parquet`, `data/external/riau_copernicus_dem_glo90_zonal.parquet`, `data/external/riau_osm_roads_grid.parquet` (`PARTIAL`), `data/external/riau_peatland_khg_grid.parquet` (`PARTIAL`) |
| 3 | `MODEL_OUTPUT` | Unsupervised cluster assignments, membership probabilities, distances to centroids, and latent embeddings emitted directly by K-Means, HDBSCAN, or DEC. | `outputs/models/kmeans/kmeans_assignments.parquet`, `outputs/models/hdbscan/hdbscan_assignments.parquet`, `outputs/models/dec/dec_assignments.parquet` |
| 4 | `POST_HOC_INTERPRETATION` | Human-interpretable cluster statistics, vulnerability classes, post-hoc activity ranks/tiers, and Mode B cluster activity factors derived *after* clustering without altering assignments. | `reports/vulnerability/cluster_profiles.csv`, `data/processed/riau_vulnerability_profile.parquet`, `src/deployment/model_adapter.py`, `src/deployment/demand_weighting.py` |
| 5 | `PROXY` | Simplified mathematical approximations substituting for missing physical routing or RF propagation physics. | `src/optimization/common.py` (`compute_travel_matrix`), `src/deployment/coverage_engine.py` (`ESTIMATED RESPONSE TIME`), `src/optimization/comms_coordination.py` (55 km isotropic LOS radio proxy) |
| 6 | `SYNTHETIC` | Scenario assumptions, facility capacity tiers, vehicle inventories, crew ratios, unit costs, and budget limits authored in configuration due to missing public agency records (`SRC-10`). | `config/optimization.yaml` (`is_synthetic_scenario: true`), `outputs/optimization/*`, `src/deployment/budget_engine.py` |
| 7 | `USER_INPUT` | Interactive coordinates, base additions, marker drag relocations, deletions, parameter sliders, and out-of-boundary confirmations entered in Page P12. | `BaseSite` (`USER_HYPOTHETICAL_SITE`), `DeploymentParameters`, map bridge events (`add_base`, `move_base`, `delete_base`) |
| 8 | `OPTIMIZATION_OUTPUT` | Mathematical decisions returned by `scipy.optimize.milp` (HiGHS) conditional on the active demand weights, candidate pool, and synthetic constraints. | `recommend_optimal_sites()` (`OPTIMIZED_HYPOTHETICAL_SITE` via Module 1 MCLP), Module 2–5 MILP plans in `budget_engine.py` |

> **Mapping Note on `00_ARTIFACT_MAPPING.csv`:** The machine-readable contract in [00_ARTIFACT_MAPPING.csv](../reports/3d_deployment/00_ARTIFACT_MAPPING.csv) appends completeness qualifiers such as `OBSERVED_PARTIAL`, `DERIVED_PARTIAL`, and `UNAVAILABLE` in its `provenance_category` column; at runtime `data_service.py` maps these to the canonical `PROVENANCE_CATEGORIES` (`OBSERVED` with `status="PARTIAL"`, `DERIVED` with `status="PARTIAL"`, and `terrain_status="TERRAIN_ELEVATION_UNAVAILABLE"`).

---

## 2. Exact Artifact Mapping & Primary Keys (`00_ARTIFACT_MAPPING.csv`)

All spatial grid joins are verified strictly 1:1 on `grid_id` across all `853` Riau `0.1°` cells.

| Data Entity | Exact Source Path | Primary Key | Geometry / Coordinates | Row Count | Usage in 3D Simulator | Canonical Category & Status |
|---|---|---|---|---:|---|---|
| **Grid** | `data/processed/riau_grid_analytical.parquet` | `grid_id` | `center_lon/lat`, `land_rep_lon/lat`, `lon_min..lat_max` | `853` | Spatial demand unit & 3D polygon extrusion base | `DERIVED` (`VERIFIED`) |
| **Priority Demand** | `data/processed/riau_spatial_priorities.parquet` | `grid_id` | `land_rep_lon/lat` | `853` | Mode A shared baseline (`priority_score` sum `= 362.633546`) & 4 priority factors | `DERIVED` (`VERIFIED`) |
| **Cluster Assignments (K-Means)** | `outputs/models/kmeans/kmeans_assignments.parquet` | `grid_id` | Join to grid (`spatial_block`, `kmeans_dist_to_centroid`, `kmeans_margin`) | `853` | K-Means (`k=3`) segmentation (`{0: 329, 1: 446, 2: 78}`) | `MODEL_OUTPUT` (`VERIFIED`) |
| **Cluster Assignments (HDBSCAN)** | `outputs/models/hdbscan/hdbscan_assignments.parquet` | `grid_id` | Join to grid (`hdbscan_membership_prob`, `is_hdbscan_noise`) | `853` | HDBSCAN (`8` core clusters + `191` noise `-1` cells) | `MODEL_OUTPUT` (`VERIFIED`) |
| **Cluster Assignments (DEC)** | `outputs/models/dec/dec_assignments.parquet` | `grid_id` | Join to grid (`dec_assignment_conf`, `dec_prob_0..2`) | `853` | PyTorch DEC (`k=3`, `{0: 444, 1: 240, 2: 169}`) segmentation | `MODEL_OUTPUT` (`VERIFIED`) |
| **Cluster Profiles** | `reports/vulnerability/cluster_profiles.csv` | `(model, cluster_id)` | N/A (join via model + `cluster_id`) | `15` | Post-hoc cluster statistics for Mode B weighting & UI tables | `POST_HOC_INTERPRETATION` (`VERIFIED`) |
| **Vulnerability Profile** | `data/processed/riau_vulnerability_profile.parquet` | `grid_id` | Join to grid | `853` | Vulnerability score/class & QA caveat (`249` zero-detection cells) | `POST_HOC_INTERPRETATION` (`VERIFIED`) |
| **Hotspots (VIIRS N20)** | `data/processed/firms_viirs_riau_polygon_clipped.parquet` | Surrogate `viirs_obs_idx` (`VIIRS_00000..VIIRS_15509`) | `latitude`, `longitude` | `15,510` | Historical thermal anomaly points (`2021-01-05` to `2025-12-29`) | `OBSERVED` (`VERIFIED_WITH_SURROGATE_KEY`) |
| **Administrative Boundary** | `data/processed/riau_boundary.geojson` | `properties.GID_1` (`IDN.24_1`) | `MultiPolygon` (`73` parts, `1` interior hole, `89,874.50 km²`) | `1` | Shapely containment validation & boundary overlay | `OBSERVED` (`VERIFIED`) |
| **Zonal Elevation (DEM)** | `data/external/riau_copernicus_dem_glo90_zonal.parquet` | `grid_id` | Join to grid (`dem_glo90_mean_m`, `min_m`, `max_m`, `median_m`, `pixel_count`) | `853` | Optional `ZONAL_CELL_MEAN_ELEVATION_M` extrusion | `DERIVED` (`VERIFIED_ZONAL_ONLY`) |
| **Continuous Terrain Mesh** | `data/external/copernicus_dem_glo90/` (gitignored TIFs; no `terrain-rgb`) | N/A | Raster COG tiles only | `0` web mesh | Continuous 3D terrain relief layer | `UNAVAILABLE` (`TERRAIN_ELEVATION_UNAVAILABLE`) |
| **Existing Stations (OSM)** | `data/external/riau_osm_fire_stations.parquet` | `osm_id` | `latitude`, `longitude`, `grid_id` | `13` | Existing OSM station reference layer (`EXISTING_FACILITY`) | `OBSERVED` (`VERIFIED_PARTIAL`) |
| **Road Access Grid (OSM)** | `data/external/riau_osm_roads_grid.parquet` | `grid_id` | Join to grid (`osm_road_length_km`, `osm_road_density_km_km2`, `osm_dist_nearest_fire_station_km`) | `853` | Road density overlay & accessibility context (`500/853` nonzero cells) | `DERIVED` (`VERIFIED_PARTIAL`) |
| **Peatland Grid (BIG KHG/FEG)** | `data/external/riau_peatland_khg_grid.parquet` | `grid_id` | Join to grid (`peat_area_ratio`, `khg_area_ratio`, `peat_lindung_ratio`, `peat_budidaya_ratio`) | `853` | Peatland & KHG hydrology context during site validation | `DERIVED` (`VERIFIED_PARTIAL`) |
| **Optimization Config & M1–M6** | `config/optimization.yaml` & `outputs/optimization/*` | `base_id` / `candidate_id` | `land_rep_lat`, `land_rep_lon` | `40` cands / `10` default bases | Reference MILP/MCLP siting, capacities, fleet, crew & costs | `SYNTHETIC` (`VERIFIED_SYNTHETIC`) |

---

## 3. Mandatory Domain & Semantics Disambiguations

### 3.1 `TERRAIN_ELEVATION_UNAVAILABLE` vs. `ZONAL_CELL_MEAN_ELEVATION_M`
- **`TERRAIN_ELEVATION_UNAVAILABLE`:** Quantized 3D web terrain tiles (`terrain-rgb` / Cesium quantized mesh) are **not** bundled in tracked repository artifacts and are unavailable in offline or cloud-cloned environments. The simulator never fabricates continuous terrain relief.
- **`ZONAL_CELL_MEAN_ELEVATION_M`:** When the user selects `Zonal Mean Elevation (m ASL — NOT 3D Terrain Mesh)` in Page P12, `map_data_builder.py` extrudes each `0.1°` cell using `dem_glo90_mean_m` from `data/external/riau_copernicus_dem_glo90_zonal.parquet` (scaled by `180.0 × extrusion_scale`). Both the UI legend and the 3D map HUD badge explicitly clarify that these are coarse `0.1°` cell mean statistics, not continuous terrain topography.
- **`ANALYTICAL_EXTRUSION`:** All other extrusion modes (`Active Demand Weight`, `Baseline Priority Score`, `Hotspot Density (per km²)`, `Total FRP Density (MW/km²)`) encode analytical risk/demand indicators rather than physical altitude.

### 3.2 Site Validation & `SITE_FEASIBILITY_UNKNOWN`
`src/deployment/site_evaluator.py` validates every `BaseSite` against WGS84 bounds, the GADM 4.1 Riau `MultiPolygon` (`bundle.boundary_geom.covers(Point(lon, lat))`), nearest-cell `riau_area_fraction`, BIG peatland ratio, OSM proximity, and pairwise inter-base spacing (`duplicate_threshold_km = 2.0 km`). It assigns one of four explicit feasibility flags:
- `SITE_FEASIBILITY_UNKNOWN` (`is_valid_for_eval = True`): Site lies inside the Riau boundary and the nearest grid cell has `riau_area_fraction >= 0.25`. Because local geotechnical bearing capacity, land-tenure/zoning records, and flood/peat drainage surveys are absent, engineering construction feasibility cannot be asserted.
- `LOW_LAND_FRACTION_CHECK` (`is_valid_for_eval = True`): Site lies inside the Riau polygon, but its nearest cell has `riau_area_fraction < 0.25` (coastal/border sliver requiring manual siting verification).
- `OUT_OF_BOUNDARY` (`is_valid_for_eval = False` unless `confirm_out_of_boundary_sites=True`): Site falls outside GADM `IDN.24_1` (or inside its interior hole) and is excluded from coverage and MILP evaluation by default.
- `INVALID_COORDS` (`is_valid_for_eval = False`): Non-finite or out-of-range WGS84 coordinates (`lat` outside `[-90, 90]` or `lon` outside `[-180, 180]`).

### 3.3 `ESTIMATED RESPONSE TIME` Proxy
All coverage distances and travel times carry the explicit label:
`ESTIMATED RESPONSE TIME (Haversine * detour / speed proxy)` (`DISTANCE_PROXY_LABEL` in [coverage_engine.py](../src/deployment/coverage_engine.py)). It is a geometric `PROXY`, not turn-by-turn road routing, and does not account for peatland track impassability, seasonal flooding, bridge load limits, or traffic congestion.

### 3.4 `SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED`
Because `SRC-10` (real BPBD, BNPB, and Manggala Agni base inventories, trucks, tankers, portable pumps, certified personnel rosters, and municipal budget allocations) is unavailable locally (`data/external/infrastructure/riau_infrastructure_audit.json`), every optimization and budget output sets `is_synthetic_scenario = True` and displays **`SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED`** across the Page P12 header, map exports, and bottom analytics tables.
