# FIREGUARD ID v3 — Architecture Decision Record (`01_ARCHITECTURE_DECISION.md`)

**Status:** Accepted (`prototype-v3`)  
**Decision Area:** 3D Geospatial Rendering, Bidirectional Streamlit Bridge, Elevation Semantics & Deployment Engine Separation

## 1. Decision Summary
1. **3D Visualization Technology:** Implement a dedicated bidirectional Streamlit component (`src/application/components/tactical_map_3d/`) built on **MapLibre GL JS + deck.gl** (`streamlit.components.v1.declare_component`) rather than standard unidirectional `st.pydeck_chart` or CesiumJS.
2. **Backend/Frontend Isolation:** Strictly forbid all spatial distance, demand weighting, MILP, and budget arithmetic in browser JavaScript. Python (`src/deployment/` + `src/optimization/`) serves as the sole analytical calculation engine; JS handles camera controls, 3D WebGL layers, tooltips, click-to-place, and draggable marker emission.
3. **Terrain vs. Analytical Extrusion Policy:** Report `TERRAIN_ELEVATION_UNAVAILABLE` for continuous 3D terrain mesh tiles because only 0.1° zonal statistics (`data/external/riau_copernicus_dem_glo90_zonal.parquet`) are tracked across clones. Provide explicit toggle labels distinguishing `ZONAL_CELL_MEAN_ELEVATION_M` (Copernicus GLO-90 cell mean) from `ANALYTICAL_EXTRUSION` (`priority_score`, `hotspot_density_km2`, `frp_total_density_mw_km2`, or active demand weight).
4. **Optimization Continuity:** Reuse `scipy.optimize.milp` (HiGHS), `src/optimization/common.py` (`haversine_km`, `road_detour_factor=1.35`, `avg_response_speed_kmh=45.0`), `select_candidate_sites`, `solve_mclp`, `solve_base_capacity`, `solve_fleet_milp`, `solve_personnel_milp`, `solve_comms_milp`, and `solve_budget_scenario` from `src/optimization/` with explicit `is_synthetic_scenario=True` banners (`SYNTHETIC_OPERATIONAL_SCENARIO — NOT FIELD-VERIFIED`).
