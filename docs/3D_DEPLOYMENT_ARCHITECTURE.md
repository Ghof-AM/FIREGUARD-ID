# FIREGUARD ID v3 — 3D Strategic Deployment Architecture (`docs/3D_DEPLOYMENT_ARCHITECTURE.md`)

## 1. System Evolution (`prototype-v2` -> `prototype-v3`)
FIREGUARD ID v3 extends the 11-page Streamlit application (`src/application/app.py`) with **Page 12 — 3D Strategic Deployment Simulator** (`src/application/pages/p12_3d_deployment_simulator.py`) while preserving all 11 existing pages (`P01`–`P11`), FastAPI endpoints, and the `4`-feature baseline clustering artifacts intact.

```text
  src/deployment/ (Pure Python Analytical & OR Backend)
    ├── schemas.py             # Typed scenario, base, evaluation, feasibility & provenance contracts
    ├── data_service.py        # Cached loader joining 853-cell grid, clusters, DEM, OSM, peatland, VIIRS
    ├── model_adapter.py       # K-Means, HDBSCAN (noise -1 isolated), and DEC profile/label normalization
    ├── demand_weighting.py    # Mode A (Shared priority_score) vs Mode B (Model-Aware Profile Demand)
    ├── site_evaluator.py      # Boundary containment, peatland/OSM context, feasibility & duplicate checks
    ├── coverage_engine.py     # Haversine * detour / speed distance matrix, radius coverage & overlap
    ├── budget_engine.py       # Integrated MILP / capacity / fleet / personnel / comms / CAPEX+OPEX checks
    ├── comparison_engine.py   # Cross-model (K-Means/HDBSCAN/DEC) & multi-scenario trade-off evaluation
    └── scenario_manager.py    # Deterministic fingerprint cache keys, optimization launcher & JSON export
          │
          ▼  (Pre-computed GeoJSON + evaluation results only — Zero Math in JS)
  src/application/components/tactical_map_3d/
    ├── __init__.py            # streamlit.components.v1.declare_component bridge
    └── frontend/index.html    # MapLibre GL JS + deck.gl 3D canvas + interactive base markers
          │  (Structured JSON events: add_base, move_base, delete_base, select_base, select_grid)
          ▼
  src/application/pages/p12_3d_deployment_simulator.py (Command-Center UI)
```

---

## 2. 3D Rendering Technology Audit & Selection (Phase 5.2)

| Candidate Technology | 3D Extruded Grid Polygons | Interactive Click-to-Place & Drag Markers | Camera Pitch/Yaw | API Key Required | Streamlit & Colab Compatibility | Verdict |
|---|---|---|---|---|---|---|
| **Standard `st.pydeck_chart`** | Native (`PolygonLayer`) | **No** (no native arbitrary map-click coordinate + marker drag callbacks back to Python) | Yes | None | Native, unidirectional only | **Rejected** (fails Phase 2.1 & 14.2) |
| **CesiumJS** | Yes | Custom bridge | Yes | Ion token for terrain/imagery | Heavy multi-MB bundle; high startup weight for 853 cells | **Rejected** |
| **Custom MapLibre GL JS + deck.gl Bidirectional Component** | **Native WebGL (`PolygonLayer` / fill-extrusion)** | **Full bidirectional events (`click-to-place`, `draggable` HTML/Canvas Markers, grid selection)** | **Full 0–75° pitch, bearing, flyTo/reset** | **None (CARTO/OSM raster fallback + offline vector canvas)** | **Zero Node build step (vanilla UMD bundle via `declare_component`); works locally & via Colab `cloudflared`** | **Selected** |

### Anti-Fallback & Zero-Math-in-JS Policy
- JavaScript (`tactical_map_3d/frontend/index.html`) receives pre-computed GeoJSON polygons, point arrays, coverage ring polygons, and marker coordinates exclusively from Python (`src/deployment/`).
- JavaScript computes **zero** distances, coverage percentages, response times, CAPEX/OPEX totals, or MILP solutions; every spatial/operational calculation executes deterministically in Python (`src/deployment/` + `src/optimization/`).

---

## 3. Elevation & Extrusion Semantics (Phase 5.3)
- **Continuous 3D Terrain Mesh (`TERRAIN_ELEVATION_UNAVAILABLE`):** Web terrain-RGB / quantized elevation tiles are not bundled in tracked repository artifacts. No synthetic terrain relief is fabricated.
- **Zonal Cell Mean Elevation (`ZONAL_CELL_MEAN_ELEVATION_M`):** Derived strictly from tracked `data/external/riau_copernicus_dem_glo90_zonal.parquet` (`dem_glo90_mean_m`, 0.1° cell mean meters ASL). Explicitly labeled as cell summary statistics, not continuous DEM terrain.
- **Analytical Grid Extrusion (`ANALYTICAL_EXTRUSION`):** Default 3D polygon heights represent user-selected analytical demand indicators (`Active Demand Weight`, `Baseline Priority Score`, `Hotspot Density`, or `Total FRP Density`), never physical terrain height.
