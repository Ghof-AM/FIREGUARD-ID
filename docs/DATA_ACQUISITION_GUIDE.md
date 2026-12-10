# FIREGUARD ID v2 — Data Acquisition & Registry Guide

## 1. Standardized Status Vocabulary
Every data source (`SRC-01..SRC-10`) in `reports/data_acquisition/v2_source_status.csv` and `reports/data_quality/data_source_status.csv` carries one of five statuses:
- `AVAILABLE`: Verified local raw/cached dataset passing schema and integrity checks (`SRC-01`, `SRC-02`, `SRC-03`, `SRC-04`, `SRC-05`, `SRC-07`).
- `PARTIAL`: Acquired open snapshot with documented geographic or completeness limitations (`SRC-06` MODIS `MOD13Q1` 6 water-sliver NaNs, `SRC-08` BIG `2024-08-08` missing northern/central KHGs `14.07/14.08/14.72`, `SRC-09` OSM rural under-mapping).
- `UNAVAILABLE`: External endpoint unreachable, TLS-rejected, or requires user credentials. Never fabricated.
- `PENDING_VALIDATION`: Local/API resource awaiting schema or coverage validation.
- `SYNTHETIC`: Configured operational planning scenario (`SRC-10`, `is_synthetic_scenario=True`) substituting for restricted agency inventories.

## 2. Running Modular Acquisition & Environmental Integration
```bash
# Acquire & audit SRC-01..SRC-10 via src/data/providers/ (writes v2_source_status.csv & v2_acquisition_log.csv)
python -m src.data.acquisition

# Integrate recovered environmental/OSM/S-NPP layers onto 853-cell 0.1 deg grid (riau_grid_extended.parquet: 853 x 125)
python -m src.data.environmental
```

## 3. Caching, Checksums & Optional Credentials
- Verified external caches live under `data/external/` (`riau_viirs_snpp_riau_clipped.parquet`, `riau_viirs_snpp_grid_features.parquet`, `riau_era5_openmeteo_2021_2025.parquet`, `riau_chirps_grid.parquet`, `riau_modis_vegetation_landcover_grid.parquet`, `riau_copernicus_dem_90m.parquet`, `riau_copernicus_dem_glo90_zonal.parquet`, `riau_peatland_khg_grid.parquet`, `riau_osm_fire_stations.parquet`, `riau_osm_roads_grid.parquet`, `infrastructure/riau_infrastructure_audit.json`) and are reused automatically unless `force_refresh=True`.
- `SRC-09` OSM notes: `v2_source_status.csv` records `download_size_bytes=51854` as the combined sum of `riau_osm_fire_stations.parquet` (`5,420 B`) + `riau_osm_roads_grid.parquet` (`46,434 B`).
- Set `FIRMS_MAP_KEY` (`SRC-03` S-NPP), `CDS_API_KEY` (`SRC-04` Copernicus CDS v2), or `EARTHDATA_TOKEN` (`SRC-06` AppEEARS fallback) via local `.env` (gitignored, see `.env.example`) or Colab Secrets — never commit secrets to Git.
