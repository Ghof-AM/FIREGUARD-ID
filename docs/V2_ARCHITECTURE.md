# FIREGUARD ID v2 — System Architecture

## 1. End-to-End Modular Architecture
```text
config/ (project, data_sources, features_baseline, features_extended, models, optimization)
  │
  ├── src/data/
  │     ├── ingestion.py       # Raw VIIRS N20 (SRC-01) & GADM 4.1 (SRC-02) verification + SHA-256 provenance
  │     ├── quality.py         # Schema, bounds, duplicates, temporal coverage, leakage guard
  │     ├── acquisition.py     # Retry-safe HTTP client, caching, 10-source orchestrator (SRC-01..SRC-10)
  │     ├── providers/         # Base client + 8 provider modules (firms_snpp, era5_audit, chirps, modis, copernicus_dem, peatland, osm, infrastructure)
  │     ├── registry.py        # Standardized AVAILABLE/PARTIAL/UNAVAILABLE/SYNTHETIC tracking
  │     ├── environmental.py   # Multi-source integration (SRC-03..09) -> riau_grid_extended (853 x 125)
  │     └── pipeline.py        # Phase 2 data ingestion runner
  │
  ├── src/geospatial/          # Shapely MultiPolygon+hole clipping, WGS84 authalic area, 0.1° grid
  ├── src/features/            # Baseline (4-feat) & extended (11-feat v2.1.0-extended) preprocessing, spatial-block folds (NE/NW/SE/SW)
  ├── src/models/              # K-Means, HDBSCAN (sklearn), PyTorch DEC (full per-epoch history + plots)
  ├── src/evaluation/          # Guarded clustering metrics, compare_models, validation_v2 reports
  ├── src/vulnerability/       # Post-hoc multi-indicator cluster profiling & QA caveats
  ├── src/prioritization/      # 4-factor spatial priority ranking + weight sensitivity
  ├── src/optimization/        # 6 HiGHS MILP/MCLP modules (SRC-10 is_synthetic_scenario=True)
  ├── src/visualization/       # 8 traceable self-contained EPSG:4326 Leaflet HTML maps
  └── src/application/
        ├── app.py             # Unified 11-page Streamlit app + FastAPI `create_api()`
        ├── pipeline.py        # End-to-end 8-stage orchestrator (--mode cached/full_acquisition/offline) -> outputs/system_run_manifest.json
        ├── pages/             # p01_overview.py ... p11_report_evidence.py
        ├── components/        # Guardrail banners, missing-artifact states, Leaflet map embedder
        ├── services/          # ArtifactResult safe loader, hardware diagnostics, CSV/JSON/PNG/MD exports
        └── state/             # Streamlit session state defaults
```

## 2. Historical v1 Modules (Preserved as Superseded)
Seven unimported v1 scripts remain in root `src/` strictly for historical commit traceability (`src/data_loader.py`, `src/data_preparation_pipeline.py`, `src/generate_map.py`, `src/modeling.py`, `src/preprocessing.py`, `src/process_riau_hotspots.py`, and `src/spatial_grid_clustering.py`). They have zero callers in the v2 pipeline or test suite and are **superseded** by the modular `src/data/`, `src/features/`, `src/models/`, and `src/application/` packages above.
