# FIREGUARD ID — QA & Testing Report

## 1. Current Verified Suite (`prototype-v2` Finalization v2.1 — `2026-12-01`)

**Date:** `2026-12-01`  
**Command Executed:** `python -m pytest -v --tb=short`  
**Environment:** Python 3.10.11, pytest 8.3.5 (Windows / CUDA + CPU fallback, `MPLBACKEND=Agg`)  
**Result:** **74 passed, 0 failed, 0 skipped** (`26 warnings`: 1 `joblib/loky` physical-core lookup on Windows + 25 `plotly.express` `FutureWarning`s; exit code `0`) in **47.41s**.

| Suite | File | Tests | Status | Scope Covered |
|---|---|---:|:---:|---|
| Shared Fixtures | `tests/conftest.py` | — | — | MultiPolygon+hole geometry, 24-cell priority grid, isolated `mini_repo_env` synthetic repository |
| Unit — Ingestion & QA | `tests/unit/test_ingestion_and_quality.py` | 9 | PASSED | GADM Riau extraction, missing file/feature errors, VIIRS JPSS-1 schema validation, QA audit bounds, zero-detection month `NaN` preservation |
| Unit — Geospatial | `tests/unit/test_geospatial.py` | 6 | PASSED | WGS84 authalic `geodesic_area_km2`, `haversine_km`, bowtie repair, Shapely clipping, 0.1° fishnet grid |
| Unit — Features & Leakage | `tests/unit/test_features_and_leakage.py` | 4 | PASSED | `validate_no_leakage_columns`, NaN rejection, train-only scaler fitting, edge-point grid assignment, zero-detection `NaN` preservation |
| Unit — Guarded Metrics | `tests/unit/test_clustering_metrics.py` | 6 | PASSED | `compute_clustering_metrics` edge guards, HDBSCAN `exclude_noise_label=-1`, pairwise ARI/NMI stability, spatial coherence |
| Unit — Clustering Models | `tests/unit/test_models.py` | 4 | PASSED | K-Means, HDBSCAN fit/persistence/projection, DEC autoencoder, Student-t `Q`, target `P`, CPU training & prediction |
| Unit — Vulnerability & Prioritization | `tests/unit/test_vulnerability_and_prioritization.py` | 3 | PASSED | Permutation invariance, zero-detection `NaN` & QA caveat preservation, queen-neighbor corridor factor, 4-factor prioritization & sensitivity |
| Unit — Optimization (M1–M6) | `tests/unit/test_optimization_modules.py` | 7 | PASSED | Travel matrix (`haversine_km * 1.35`), M1–M6 constraints, `is_synthetic_scenario=True`, explicit infeasible scenario detection |
| Unit — FastAPI Endpoints | `tests/unit/test_api.py` | 3 | PASSED | `TestClient` checks for `/health`, `/summary`, `/priorities/top`, `/grid/{grid_id}`, `/optimization/summary` |
| Unit — v2 Acquisition & Env | `tests/unit/test_v2_acquisition_and_env.py` | 4 | PASSED | Standardized `DataSourceRecord` status validation, graceful network fallback, IDW missing-value preservation, CSV/JSON registry serialization |
| Unit — v2 Colab & DEC | `tests/unit/test_v2_colab_and_dec.py` | 4 | PASSED | `get_hardware_diagnostics()`, `FIREGUARD_*_DIR` overrides, `00_colab_quickstart.ipynb` nbformat/portability, DEC epoch telemetry & plots, timing/error analysis/final report checks |
| Unit — v2 Peat, OSM & Infra Providers | `tests/unit/test_v2_peat_osm_infra_providers.py` | 5 | PASSED | BIG peatland bowtie repair & 853-grid alignment, honest unavailable fallback, OSM zero-vs-failure distinction & clipping, `SRC-10` synthetic separation |
| Unit — v2 Streamlit 11-Page App | `tests/unit/test_v2_streamlit_app.py` | 12 | PASSED | Missing-artifact loaders never fabricate data (`1` test) + `AppTest` rendering across all `11` integrated Streamlit pages (`11` tests, 0 exceptions) |
| Integration — Pipeline Contracts | `tests/integration/test_pipeline_contracts.py` | 2 | PASSED | Synthetic end-to-end stage chain (`data -> ... -> M1–M6 -> FastAPI`) + real repo `grid_id`/`base_id`/API contract alignment |
| Regression — Riau Invariants | `tests/regression/test_riau_invariants.py` | 5 | PASSED | `15,510` hotspots, `853` grid cells, `249` zero-detection cells, `~89,874.5 km²` area, `(853, 5)` locked matrix, 85 Tier-1 cells, 191 HDBSCAN noise, 87.34% concordance, `is_synthetic_scenario=True` |
| **Total** | **14 test files** | **74** | **PASSED** | **74 passed, 0 failed, 0 skipped** |

### Continuous Integration
[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) triggers on `push` and `pull_request` for `main`, `master`, and `prototype-v2` with Python 3.10, `pip install -r requirements.txt`, `MPLBACKEND: Agg`, and `pytest -v --tb=short`.

---

## 2. Historical Snapshot — Phase 11 Baseline (`2026-11-26`) *(Superseded by 74-test Finalization v2.1 above)*

**Date:** 2026-11-26  
**Command Executed:** `python -m pytest -v --tb=short`  
**Environment:** Python 3.10.11, pytest 8.3.5 (Windows / CUDA + CPU fallback, `MPLBACKEND=Agg`)  
**Result:** **49 passed, 0 failed, 0 skipped** (`1 warning` from `joblib/loky` physical core count lookup on Windows; exit code `0`) in **17.08s**.

### 2.1 Historical Suite Breakdown (Preserved Verbatim)

| Suite | File | Tests | Status | Scope Covered |
|---|---|---:|:---:|---|
| Shared Fixtures | `tests/conftest.py` | — | — | MultiPolygon+hole geometry, 24-cell priority grid, isolated `mini_repo_env` synthetic repository |
| Unit — Ingestion & QA | `tests/unit/test_ingestion_and_quality.py` | 9 | PASSED | GADM Riau extraction, missing file/feature errors, VIIRS JPSS-1 schema validation, QA audit bounds, zero-detection month `NaN` preservation |
| Unit — Geospatial | `tests/unit/test_geospatial.py` | 6 | PASSED | WGS84 authalic `geodesic_area_km2` (km² vs deg²), `haversine_km`, bowtie repair, Shapely clipping (interior hole exclusion + MultiPolygon + boundary exclusivity), 0.1° fishnet grid |
| Unit — Features & Leakage | `tests/unit/test_features_and_leakage.py` | 4 | PASSED | `validate_no_leakage_columns` rejecting all forbidden QA/cluster/ID/optimization columns, NaN rejection, train-only scaler fitting, edge-point grid assignment, zero-detection `NaN` preservation |
| Unit — Guarded Metrics | `tests/unit/test_clustering_metrics.py` | 6 | PASSED | `compute_clustering_metrics` (empty, length mismatch, single-cluster, all-noise `-1`, singleton clusters, HDBSCAN `exclude_noise_label=-1`), pairwise ARI/NMI stability, spatial coherence |
| Unit — Clustering Models | `tests/unit/test_models.py` | 4 | PASSED | K-Means inverse centroids & balance-constrained selection; HDBSCAN fit, condensed-tree persistence (incl. point-mass handling), conservative test projection, config gates; DEC autoencoder, Student-t `Q`, target `P`, CPU training & prediction |
| Unit — Vulnerability & Prioritization | `tests/unit/test_vulnerability_and_prioritization.py` | 3 | PASSED | Cluster ID != risk tier (permutation invariance), zero-detection `NaN` & QA caveat preservation, queen-neighbor corridor factor, 4-factor prioritization & weight sensitivity |
| Unit — Optimization (M1–M6) | `tests/unit/test_optimization_modules.py` | 7 | PASSED | Travel matrix (`haversine_km * 1.35` detour), M1 MCLP, M2 base capacity, M3 fleet & pump-vehicle pairing, M4 personnel safety ratios & violation detection, M5 relay connectivity, M6 integrated CAPEX+OPEX budget, `is_synthetic_scenario=True`, explicit infeasible scenario detection across all 6 modules |
| Unit — FastAPI Endpoints | `tests/unit/test_api.py` | 3 | PASSED | `TestClient` checks for `/health`, `/summary`, `/priorities/top`, `/grid/{grid_id}` (JSON `null` for NaNs, 404 on unknown), `/optimization/summary` |
| Integration — Pipeline Contracts | `tests/integration/test_pipeline_contracts.py` | 2 | PASSED | Full synthetic end-to-end stage chain (`data -> features -> clustering -> vulnerability -> prioritization -> M1–M6 -> FastAPI`) + cross-artifact `grid_id`/`base_id` & API contract checks on processed Riau outputs |
| Regression — Riau Invariants | `tests/regression/test_riau_invariants.py` | 5 | PASSED | `15,510` clipped VIIRS N20 hotspots, `853` grid cells, `249` zero-detection cells with preserved conditional `NaN`s, `~89,874.5 km²` WGS84 geodesic area (73 MultiPolygon parts, >=1 hole), `0` nulls in `(853, 5)` locked clustering matrix, 85 Tier-1 cells, 191 HDBSCAN noise cells, 87.34% K-Means/DEC concordance, `is_synthetic_scenario=True` |
| **Total** | **10 test files** | **49** | **PASSED** | **49 passed, 0 failed, 0 skipped** |
