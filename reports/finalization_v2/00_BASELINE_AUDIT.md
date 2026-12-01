# FIREGUARD ID v2 — Phase 0 Baseline Discovery & Audit Report

**Audit Timestamp (Start / End):** `2026-12-01T08:26:58+07:00` → `2026-12-01T08:29:58+07:00`  
**Phase 0 Elapsed Time:** `180.76 seconds` (~`3 min 1 s`)  
**Auditor:** `phase0_auditor` (read-only baseline inspection; zero modifications to source, notebooks, data, or tests)

---

## 1. Repository, Commit Identity & Branch Verification

| Check | Expected | Verified on Disk | Status |
|---|---|---|---|
| **Active Branch** | `prototype-v2` | `prototype-v2` (`[origin/prototype-v2]`) | **PASSED** |
| **`prototype-v2` HEAD** | `b8d251a` | `b8d251a8d9d3b682a6be0970252111975cb791ee` — *"minggu-6: finalisasi readme L-M-O-P, laporan akhir, dashboard streamlit, colab, dan tes pytest"* | **PASSED** |
| **`prototype` Branch** | `45b1627` | `45b1627b029c4d68bc452a7f911e4b3c6fdff3ca` — *"test(qa): add 49 unit, integration, and regression tests with GitHub Actions CI"* (`[origin/prototype: behind 1]`) | **PASSED** |
| **`main` Branch** | Reference | `4a9fa3a` (`[origin/main] Progress minggu 12`) | **VERIFIED** |
| **`git status --short`** | Clean working tree | Empty output (0 modified/untracked files) | **PASSED** |
| **Secrets & `.gitignore`** | `.env` untracked | `.env` exists locally, covered by `.gitignore` (lines 67–74), `git ls-files .env` returns empty; `.env.example` lists 5 keys (`FIRMS_MAP_KEY`, `CDS_API_KEY`, `EARTHDATA_TOKEN`, `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`) | **PASSED** |
| **CI Trigger Scope** | `.github/workflows/ci.yml` | Triggers ONLY on `push`/`pull_request` to `["main", "master"]` — **does NOT trigger on `prototype-v2` or `prototype`** | **PARTIAL / GAP** |

---

## 2. Existing Project Structure, Legacy Modules & Pipeline Entrypoints

### 2.1 Configuration Files (`config/*.yaml`)
- `config/project.yaml`: `FIREGUARD-ID v2.0.0`, `gadm_gid_1: IDN.24_1`, `random_seed: 42`, `crs: EPSG:4326`, `grid.resolution_deg: 0.1`, `observation_start: 2021-01-01`, `observation_end: 2025-12-31`, `dry_season_months: [2, 3, 7, 8, 9]`.
- `config/data_sources.yaml`: Registers `SRC-01`..`SRC-10` with current recovered statuses (`SRC-01/02/03/04/05/07 AVAILABLE`, `SRC-06/08/09 PARTIAL`, `SRC-10 SYNTHETIC`).
- `config/features.yaml` (`v2.0.0`) & `config/features_baseline.yaml` (`v2.0.0-baseline`): Locked 4 features (`hotspot_density_km2`, `fire_days`, `active_years_count`, `frp_total_density_mw_km2`), `log1p` on 3 skewed features + `StandardScaler`, explicit `forbidden_features` leakage list.
- `config/features_extended.yaml` (`v2.1.0-extended`): Defines **11** zero-missingness `clustering_features` (`4` baseline fire features + `dem_glo90_mean_m`, `dem_glo90_std_m`, `era5_dry_t2m_mean_c`, `era5_dry_soil_moisture_mean`, `era5_annual_precip_mm`, `mcd12q1_forest_share`, `mcd12q1_shrub_savanna_share`).
- `config/models.yaml`: `seeds_stability: [42, 101, 202, 303, 404]`; K-Means `k_candidates: [2..8]` (note `default_k: 4` is configured, though selection chooses `k=3`); HDBSCAN grid (`5 × 4 × 2 × 3 = 120` configs); DEC `latent_dim: 4`, `hidden_dims: [32, 16]`, `n_clusters_candidates: [3, 4, 5]`, `pretrain_epochs: 120`, `finetune_max_iter: 300`, `gamma_recon: 0.1`.
- `config/optimization.yaml`: `is_synthetic_scenario: true` with explicit parameters for Modules 1–6 (`default_p_bases: 10`, `total_capex_limit_million_idr: 32000.0`, `24` trucks, `18` tankers, `60` pumps, `320` personnel, `max_relays: 8`, `budget_scenarios_million_idr: [15000..65000]`).

### 2.2 Pipeline Entrypoints & Stage Linkage
- **Primary Orchestrator (`src/application/pipeline.py`):** CLI `python -m src.application.pipeline --stages all` runs 8 stages in order: `data → features → eda → clustering → vulnerability → prioritization → optimization → visualization`, writing `outputs/system_run_manifest.json`.
  - **Gap 1 (Stale Manifest):** `outputs/system_run_manifest.json` was generated at `2026-11-26T17:52:21Z`, **before** the v2 external data recovery (`2026-11-27T04:15:40Z`), **before** `compare_models.py` / `validation_v2.py` (`2026-11-27T03:35–03:36Z`), and **before** `riau_grid_extended.parquet` was rebuilt (`2026-11-27T04:17:37Z`).
  - **Gap 2 (Acquisition Excluded from `pipeline.py`):** `run_pipeline()` does not invoke `run_phaseB_acquisition()` (`src/data/acquisition.py`); `features` stage only triggers `integrate_environmental_features()` if `riau_copernicus_dem_90m.parquet` or `riau_era5_openmeteo_2021_2025.parquet` already exists (checking legacy point-sample DEM rather than `riau_copernicus_dem_glo90_zonal.parquet`).
  - **Gap 3 (Prioritization Remoteness Proxy):** `src/prioritization/prioritizer.py` still computes `factor_remoteness_proxy` as haversine distance to Pekanbaru (`PEKANBARU_LAT=0.5071, PEKANBARU_LON=101.4478`) with docstring `"explicitly marked as proxy pending OSM roads"`, even though `SRC-09` OSM road density and station distance are now acquired in `data/external/riau_osm_roads_grid.parquet`.
- **Data Acquisition & Providers (`src/data/`):**
  - `acquisition.py`, `environmental.py`, `ingestion.py`, `pipeline.py`, `quality.py`, `registry.py`.
  - `providers/`: `base.py`, `chirps.py`, `copernicus_dem.py`, `era5_audit.py`, `firms_snpp.py`, `infrastructure.py`, `modis.py`, `osm.py`, `peatland.py`.
- **Legacy / Duplicate / Facade Modules in `src/`:**
  - **Dead / Unimported v1 scripts (7 files, 0 importers across `src/` and `tests/`):** `src/data_loader.py` (40 lines), `src/data_preparation_pipeline.py` (81 lines), `src/generate_map.py` (21 lines), `src/modeling.py` (9-line facade), `src/preprocessing.py` (12-line facade), `src/process_riau_hotspots.py` (70 lines), `src/spatial_grid_clustering.py` (264 lines).
  - **Active legacy-named modules:** `src/eda_pipeline.py` (206 lines, imported by `pipeline.py` & `p03`), `src/evaluation.py` (17-line shim re-exporting `src/evaluation/metrics.py`).

---

## 3. Existing Dataset Inventory Audit (Inventory CSV vs. Actual Files on Disk)

Both `reports/data_quality/dataset_inventory.csv` and `reports/data_quality/v2_dataset_inventory.csv` are byte-for-byte identical (last built `2026-11-27T04:17:37Z` by `src/data/environmental.py`), and `reports/data_quality/data_source_status.csv` is byte-for-byte identical to `reports/data_acquisition/v2_source_status.csv` (`2026-11-27T04:15:40Z`). All **19** inventory entries were verified against actual files on disk:

| Dataset Key | Source | Disk Path | CSV vs. Disk Match (Size / SHA-256 / Shape) | Total NaNs | Notes / Caveats |
|---|---|---|---|---:|---|
| `raw_viirs_jpss1_2021_2025` | `SRC-01` | `data/raw/viirs-jpss1_*_Indonesia.csv` | `595,676` rows, `48,907,577` B (5 CSVs) | 0 | Untouched read-only raw archive |
| `riau_boundary_gadm` | `SRC-02` | `data/processed/riau_boundary.geojson` | Size `53,042` B, SHA match | — | 73-part MultiPolygon + 1 interior hole (`89,874.50 km²`) |
| `riau_clipped_hotspots_noaa20` | `SRC-01` | `data/processed/firms_viirs_riau_polygon_clipped.parquet` | `(15510, 16)`, `428,680` B, SHA match | 0 | Clipped to GADM Riau |
| `riau_grid_baseline` | `SRC-01/02` | `data/processed/riau_grid_analytical.parquet` | `(853, 36)`, `81,355` B, SHA match | 1,494 | Exact `249 × 6` conditional NaNs on 0-detection cells |
| `riau_grid_extended` | `SRC-01..09` | `data/processed/riau_grid_extended.parquet` | `(853, 125)`, `434,599` B, SHA match | 4,008 | Preserves conditional, coastal-sliver (CHIRPS `4`, MOD13Q1 `6`), & KHG categorical (`642`) NaNs |
| `clustering_matrix_baseline` | `SRC-01` | `data/processed/clustering_matrix_scaled.parquet` | `(853, 5)`, `21,194` B, SHA match | 0 | `grid_id` + 4 scaled baseline features |
| `riau_vulnerability_profile` | Phase-6 | `data/processed/riau_vulnerability_profile.parquet` | `(853, 48)`, `103,786` B, SHA match | 1,494 | Built `2026-11-26T17:51:12Z` |
| `riau_spatial_priorities` | Phase-7 | `data/processed/riau_spatial_priorities.parquet` | `(853, 56)`, `147,994` B, SHA match | 1,494 | Built `2026-11-26T17:51:13Z` |
| `viirs_snpp_riau_clipped` | `SRC-03` | `data/external/riau_viirs_snpp_riau_clipped.parquet` | `(14531, 16)`, `411,570` B, SHA match | 0 | 366 chunk parquets (`2021–2025`) cached locally |
| `viirs_snpp_grid_features` | `SRC-03` | `data/external/riau_viirs_snpp_grid_features.parquet` | `(853, 15)`, `38,482` B, SHA match | 524 | Exact `262 × 2` conditional NaNs on 0-detection cells |
| `era5_openmeteo_ifs_anchors` | `SRC-04` | `data/external/riau_era5_openmeteo_2021_2025.parquet` | `(47476, 10)`, `264,595` B, SHA match | 0 | `ecmwf_ifs` `best_match` 26×0.75° anchors; 4 sea-masked `soil_moisture=0` |
| `chirps_v3_grid` | `SRC-05` | `data/external/riau_chirps_grid.parquet` | `(853, 8)`, `24,386` B, SHA match | 16 | `4 × 4` coastal sliver NaNs (`0.4689%`) |
| `modis_vegetation_landcover_grid` | `SRC-06` | `data/external/riau_modis_vegetation_landcover_grid.parquet` | `(853, 22)`, `107,891` B, SHA match | 48 | `MCD12Q1` `0%` NaN; `MOD13Q1` `6 × 8 = 48` NaNs (`0.7034%`) |
| `copernicus_dem_90m_point_sample` | `SRC-07` | `data/external/riau_copernicus_dem_90m.parquet` | `(853, 4)`, `14,918` B, SHA match | 0 | Legacy Open-Meteo point sample preserved separately |
| `copernicus_dem_glo90_zonal` | `SRC-07` | `data/external/riau_copernicus_dem_glo90_zonal.parquet` | `(853, 15)`, `89,902` B, SHA match | 0 | 15-tile GLO-90 raster zonal stats |
| `peatland_khg_feg_grid` | `SRC-08` | `data/external/riau_peatland_khg_grid.parquet` | `(853, 18)`, `41,318` B, SHA match | 1,926 | `PARTIAL`: omits northern/central KHGs (`14.07/14.08/14.72`) |
| `osm_fire_stations` | `SRC-09` | `data/external/riau_osm_fire_stations.parquet` | `(13, 8)`, `5,420` B, SHA match | 0 | `PARTIAL`: rural crowd-sourced under-mapping caveat |
| `osm_roads_grid` | `SRC-09` | `data/external/riau_osm_roads_grid.parquet` | `(853, 13)`, `46,434` B, SHA match | 0 | **Minor metadata mismatch:** `v2_source_status.csv` records `download_size_bytes=51854` (`5,420 + 46,434` combined OSM parquets) while pointing to `riau_osm_roads_grid.parquet` |
| `infrastructure_audit_json` | `SRC-10` | `data/external/infrastructure/riau_infrastructure_audit.json` | `15,202` B, SHA match | — | `SYNTHETIC`: 12 BPBD regency contacts, 0 operational assets |

**Spatial Split Folds (`data/split/`):** Verified all 8 parquets (`0` NaNs each): `NE` (`150` test / `703` train), `NW` (`281` test / `572` train), `SE` (`293` test / `560` train), `SW` (`129` test / `724` train), plus legacy v1 CSVs (`train/val/test_{raw,scaled}.csv`) and `scaler.joblib`.

---

## 4. Existing Model Artifacts, Training & Evaluation Consistency

### 4.1 Baseline 4-Feature Models (`853 × 4` Scaled Matrix)
Verified directly against `outputs/models/*/*.parquet`, `kmeans_experiments.json`, `hdbscan_experiments.json`, `dec_experiments.json`, `model_comparison.csv`, `model_comparison_v2.json`, and `error_analysis_report.md`:
- **K-Means (`outputs/models/kmeans/kmeans_model.joblib`, `kmeans_assignments.parquet (853, 10)`):** `k=3, n_init=30`, cluster sizes `{1: 446, 0: 329, 2: 78}`, Feature Silhouette = `0.544178`, DBI = `0.714354`, CHI = `1261.715`, Multi-Seed ARI = `1.0000`, Spatial-Fold ARI = `0.972507`, Train = `0.3147 s`, Infer = `0.00254 s`, Mean Spatial Gap = `-0.0062`.
- **HDBSCAN (`outputs/models/hdbscan/hdbscan_model.joblib`, `hdbscan_assignments.parquet (853, 9)`):** `min_cluster_size=15, min_samples=10, method=eom`, `8` clusters + `191` noise (`-1`, `22.3916%`, containing `12,262/15,510` = `79.06%` of hotspots), Non-Noise Silhouette = `0.643293` (over `662` cells), DBI = `0.882913`, CHI = `1656.8601`, Subsample ARI = `0.971355`, Spatial-Fold ARI = `0.949771`, Train = `0.0121 s`, Infer = `0.00102 s`.
- **DEC (`outputs/models/dec/dec_model.pt`, `dec_assignments.parquet (853, 10)`, `dec_latent_embeddings.parquet (853, 6)`):** `4->32->16->4` (`1,524` trainable params), `120` pretrain + `200` finetune epochs (`gamma_recon=0.1`), cluster sizes `{0: 444, 1: 240, 2: 169}`, Feature Silhouette = `0.48023`, Latent Silhouette = `0.877686`, DBI = `0.847784`, CHI = `969.6476`, **Multi-Seed ARI = `0.685752` (`0.6858`)**, Spatial-Fold ARI = `0.880687`, Final KL = `0.047777`, Recon MSE = `0.019528`, Train = `11.0475 s`, Infer = `0.004217 s`, Mean Spatial Gap = `-0.0135`.
- **Cross-Model Concordance:** K-Means vs. DEC agreement = `745/853` (`87.34%`), `108` divergent boundary cells (`12.66%`).

### 4.2 Critical Model/Evaluation Inconsistencies Found
1. **Stale Extended-Feature Ablation (`8` vs. `11` features):** `src/evaluation/validation_v2.py` was last executed at `2026-11-27T03:36:03Z` — **41 minutes before** `riau_grid_extended.parquet` was rebuilt with 125 columns at `2026-11-27T04:17:37Z` and `config/features_extended.yaml` was updated to **11** features (`v2.1.0-extended`). Consequently, `model_comparison_v2.json` still records the old 8-feature list (`elevation_m`, `era5_*`) and `validation_v2.py` hardcodes `"extended_8feat"` and `"8-feature"` strings in `model_comparison_v2.md` and `error_analysis_report.md`!
2. **Hardcoded DEC ARI Typo (`0.6877` vs. `0.6858`):** `src/evaluation/compare_models.py` (line 337) hardcodes `ARI=0.6877` in `recommendation.rationale`, contradicting the actual table value `0.685752` (`0.6858`) in `model_comparison.csv`, `model_comparison.md`, and `model_comparison_v2.md`.
3. **Stale Source Status Hardcoded in `validation_v2.py`:** Line 404 of `validation_v2.py` writes `SRC-03/05/06/08/09 UNAVAILABLE` into `model_comparison_v2.md` even though `SRC-03` and `SRC-05` are `AVAILABLE` and `SRC-06/08/09` are `PARTIAL`.

---

## 5. Dashboard (11 Pages) & FastAPI Linkage Audit

- **FastAPI (`src/application/app.py`):** Loads `riau_spatial_priorities.parquet`, `reports/clustering/experiment_registry.json`, and `outputs/optimization/*/*_summary.json`. Endpoints (`/health`, `/summary`, `/priorities/top`, `/grid/{grid_id}`, `/optimization/summary`) align with current 4-feature baseline artifacts, though `/summary` reads `experiment_registry.json` rather than `model_comparison_v2.json`.
- **Streamlit 11 Pages (`src/application/pages/p01..p11_*.py`):** All 11 pages render cleanly in `AppTest`, **but have the following linkage/staleness defects:**
  1. **`p01_overview.py`:** Reads live `data_source_status.csv` (which IS synchronized with `v2_source_status.csv`), **but lines 97 & 101–103 hardcode stale text** (`[Insert Video URL before final submission]` placeholder, and `"MODIS NDVI/land cover, CHIRPS, peatland vectors, S-NPP (2012–2025), and OSM fire stations are marked UNAVAILABLE"`), directly contradicting the table rendered right above it!
  2. **`p02_dataset_explorer.py`:** Loads `data_source_status.csv` and `dataset_inventory.csv` (byte-identical to `v2_source_status.csv` and `v2_dataset_inventory.csv`, so data is current!), **but omits** `reports/data_quality/v2_feature_eligibility.csv`, `v2_validation_report.md`, and `v2_spatial_alignment_report.md`.
  3. **`p06_model_evaluation.py`:** Line 67 hardcodes `"Baseline (4-Feature) vs. Extended Environmental (8-Feature) Experiment"`, surfacing the stale 8-feature JSON block from `model_comparison_v2.json` rather than the current 11-feature `config/features_extended.yaml`. Also surfaces `model_comparison_v2.md` / `error_analysis_report.md` containing stale `UNAVAILABLE` / `8-fitur` text.
  4. **`p11_report_evidence.py`:** Exports `FINAL_REPORT_LMOP.md` and `model_comparison_v2.md` (both containing stale `SRC-03/05/06/08/09 UNAVAILABLE` claims and `[Isi NIM]` placeholders), and caption line 27 cites `EAS_Laporan_Proyek_ML_LMOP.md` (the blank template) rather than `FINAL_REPORT_LMOP.md`.
  5. **Post-Clustering Pages (`p07`, `p08`, `p09`):** Verified consistent with `riau_spatial_priorities.parquet` (`85` Tier-1 cells), `vulnerability_summary.json` (`329/249/197/78`), `outputs/optimization/*`, and all 8 primary Leaflet maps (`outputs/maps/01..08_*.html`, plus 2 legacy aliases `peta_kerawanan_grid_riau.html` and `peta_titik_api_riau.html`). However, `reports/prioritization/prioritization_report.md` (line 8) and `reports/optimization/module5_6_report.md` (line 3) contain stale source notes (`"real OSM road network unacquired"` and `"SRC-08"` instead of `"SRC-10"`).

---

## 6. Test Suite, Notebooks & Google Colab Audit

### 6.1 Pytest Suite
- **Actual Collection & Execution:** `python -m pytest -v --tb=short` collected and executed **74 tests across 14 files** (`tests/conftest.py` + 12 unit files + 1 integration file + 1 regression file): **74 passed, 0 failed, 0 skipped** (26 warnings: 1 `loky` Windows physical-core lookup + 25 `plotly` `FutureWarning`s) in **48.49s**.
- **Stale Test Reports:**
  - `reports/testing/test_report.md` still reports `49 passed` (`2026-11-26`).
  - `reports/agent_progress/TEST_RESULTS_V2.md`, `reports/agent_progress/PROGRESS_V2.md`, and `reports/project_audit/v2_final_acceptance_report.md` still report `68 passed` (`2026-11-27`).
  - `README.md` correctly states `74 passed`.

### 6.2 Notebooks Audit (`notebooks/*.ipynb`)
There are **11** notebooks on disk (not 8 as implied by `"00 + 01–07"`):
- `00_colab_quickstart.ipynb`: **0/5 code cells executed** (`outputs=[]`, `execution_count=null`). Valid `nbformat` 4.4, portable paths.
- `01_learning_problem_eda.ipynb`: 3/3 code cells executed; **contains stale `UNAVAILABLE` dataframe output** from pre-recovery `data_source_status.csv`.
- `04_deep_learning_design.ipynb`: 2/2 code cells executed; **contains Windows path leak** (`C:\Users\ghofu\AppData\Local\Programs\Python\Python310\lib\site-packages\joblib\...` in cell 2 `stderr`).
- `06_evaluation_and_vulnerability.ipynb`: 5/5 code cells executed; **contains stale `SRC-01/02/04/07 AVAILABLE` / `UNAVAILABLE` markdown text** in cell 10.
- Remaining executed notebooks (`02`, `03_model_design_{advanced,baseline}_ml`, `04_tuning_{advanced,baseline}_ml`, `05_deep_learning_optimization`, `07_prioritization_and_optimization`): all code cells executed without Windows path leaks or `UNAVAILABLE` flags (metrics should still be cross-checked during notebook refresh).

### 6.3 Google Colab Instructions & Runtime Audit
- `requirements-colab.txt` uses safe lower bounds (`pandas>=2.0.0`, `scipy>=1.11.0`, `scikit-learn>=1.3.0`, `streamlit>=1.38.0`) and omits `torch` so Colab's pre-installed CUDA PyTorch is preserved.
- `src/utils.py` uses `tempfile.gettempdir()` for `MPLCONFIGDIR` and supports `FIREGUARD_DATA_DIR` / `FIREGUARD_OUTPUT_DIR`.
- **Colab Gaps:**
  1. `docs/COLAB_SETUP.md` (line 32) and `00_colab_quickstart.ipynb` (cell 5) run `pipeline.py`, which does not invoke `src/data/acquisition.py`, and `00_colab_quickstart.ipynb` default cell 5 omits `clustering` and `optimization` stages (`stages=['data', 'features', 'eda', 'vulnerability', 'prioritization', 'visualization']`).
  2. `00_colab_quickstart.ipynb` has never been executed (`0/5` cells executed), and **live cloud execution on Google Colab VM has NOT been performed**.
  3. **Phase 3 Colab Execution Prerequisite / Blocker:** Running a real Google Colab runtime via browser or Colab CLI/MCP requires user Google account authentication and interactive browser authorization / runtime assignment (and `cloudflared` tunnel verification requires an active Colab session).

---

## 7. Known Blockers

1. **Google Colab Live Browser/Auth Prerequisite (Phase 3 Blocker):** Live execution of `notebooks/00_colab_quickstart.ipynb` on a real Google Colab VM (and testing the `cloudflared` Streamlit tunnel) cannot proceed autonomously without an authenticated Google Colab browser session / user authorization.
2. **External Data Coverage Limits (Cannot Be Resolved Locally Without Agency/Proprietary Access):**
   - `SRC-06` (`PARTIAL`, `feature_eligible=False` at source level): `MOD13Q1` has `6/853` (`0.7034%`) water-sliver NaNs (`MCD12Q1` is `0%` missing).
   - `SRC-08` (`PARTIAL`): BIG Satu Peta `2024-08-08` public snapshot omits northern/central Riau KHGs (`14.07` Rokan Hilir, `14.08` Siak, `14.72` Dumai).
   - `SRC-09` (`PARTIAL`): Crowd-sourced OSM under-maps rural peatland tracks and Manggala Agni/company fire posts.
   - `SRC-10` (`SYNTHETIC`): Real BPBD/Manggala Agni facility, fleet, personnel, and budget inventories are absent across 14 probed public portals; Phase 8 remains `is_synthetic_scenario=True`.
3. **Academic Submission Placeholders (Requires User Input):**
   - `README.md` (lines 13, 15, 17): `[Isi NIM]`, `[Isi Mata Kuliah]`, `[Isi Dosen Pengampu]`, `[Isi Tahun Akademik]`, `[Tambahkan URL Video Pembahasan (YouTube/Drive) sebelum pengumpulan]`.
   - `reports/academic/FINAL_REPORT_LMOP.md` (lines 10, 12, 14): identical 5 placeholders.
   - `src/application/pages/p01_overview.py` (line 97): `[Insert Video URL before final submission]`.

---

## 8. Formal Contradiction Register

| ID | Claim / Source | Conflicting Evidence | Actual Verified Status | Required Correction | Priority |
|---|---|---|---|---|---|
| **C-01** | `reports/academic/FINAL_REPORT_LMOP.md` (L170, L173) claims `SRC-03/05/06/08/09` are unavailable and lists acquiring `FIRMS_MAP_KEY` S-NPP, CHIRPS, and peatland as Future Work. | Same file L99–105 & `reports/data_acquisition/v2_source_status.csv` show `SRC-03/05 AVAILABLE` and `SRC-06/08/09 PARTIAL`. | `SRC-03` (`14,531` rows) & `SRC-05` (`60` mos) are `AVAILABLE`; `SRC-06/08/09` are `PARTIAL` and integrated into `riau_grid_extended.parquet` (`853 × 125`). | Rewrite `FINAL_REPORT_LMOP.md` Section 8.1–8.2 to reflect recovered `SRC-03..09` status and accurate remaining caveats (`2012–2020` S-NPP, `SRC-06/08/09 PARTIAL`, `SRC-10 SYNTHETIC`). | **P0** |
| **C-02** | `src/evaluation/validation_v2.py` (L404) & `reports/clustering/model_comparison_v2.md` (L26) state `SRC-03/05/06/08/09 UNAVAILABLE`. | `v2_source_status.csv` & `config/data_sources.yaml`. | `SRC-03/05` are `AVAILABLE`; `SRC-06/08/09` are `PARTIAL`. | Update `src/evaluation/validation_v2.py` L404 and regenerate `model_comparison_v2.md`. | **P0** |
| **C-03** | `src/application/pages/p01_overview.py` (L101–103) states MODIS, CHIRPS, peatland, S-NPP, and OSM are `UNAVAILABLE`. | `p01_overview.py` L85 displays `data_source_status.csv` showing them `AVAILABLE`/`PARTIAL`. | `SRC-03/05` `AVAILABLE`; `SRC-06/08/09` `PARTIAL`. | Update `p01_overview.py` limitations markdown dynamically or accurately from `src_res`. | **P0** |
| **C-04** | `src/evaluation/validation_v2.py` (L194, L220, L252, L393), `model_comparison_v2.json`, `model_comparison_v2.md`, `error_analysis_report.md`, `FINAL_REPORT_LMOP.md` (L161), `p06_model_evaluation.py` (L67), and `docs/DASHBOARD_USER_GUIDE.md` (L15) refer to `"8-feature"` extended experiment (`elevation_m`, `era5_*`). | `config/features_extended.yaml` (`v2.1.0-extended`) defines **11** `clustering_features`; `riau_grid_extended.parquet` was rebuilt (`853 × 125`) AFTER `validation_v2.py` ran. | `model_comparison_v2.json` is **stale** (ran at `03:36Z` on old 8-feature schema before `04:17Z` grid rebuild) and `validation_v2.py` hardcodes `"extended_8feat"`. | Parameterize `validation_v2.py` by `len(ext_cols)` (`11`-feature `v2.1.0-extended`), re-run `validation_v2.py`, and update `error_analysis_report.md`, `FINAL_REPORT_LMOP.md`, `p06`, and `DASHBOARD_USER_GUIDE.md`. | **P0** |
| **C-05** | `reports/project_audit/v2_final_acceptance_report.md` (L9, L14) claims `SRC-03/05/06/08/09 UNAVAILABLE`, `riau_grid_extended` has 2 sources only, and `68 passed`. | `v2_source_status.csv`, `riau_grid_extended.parquet` (`853 × 125`), and `pytest` (`74 passed`). | Stale Phase-J snapshot prior to data recovery and 6 additional tests (`74` total). | Refresh `v2_final_acceptance_report.md` (and `PROGRESS_V2.md`, `TEST_RESULTS_V2.md`, `test_report.md`, `v2_requirement_evidence_matrix.md`) after finalization runs. | **P1** |
| **C-06** | `outputs/system_run_manifest.json` (`2026-11-26T17:52:21Z`) predates `riau_grid_extended.parquet` (`2026-11-27T04:17:37Z`) and `model_comparison_v2.json` (`03:36Z`). | File mtimes and `pipeline.py` L104 checking `riau_copernicus_dem_90m.parquet` instead of `glo90_zonal`. | End-to-end manifest does not reflect the `2026-11-27` artifacts; `p10_reproducibility.py` displays the stale timestamp. | Update `pipeline.py` environmental check and re-run full pipeline so `system_run_manifest.json` matches current artifacts. | **P1** |
| **C-07** | `src/evaluation/compare_models.py` (L337), `model_comparison.md` (L23), and `model_comparison_v2.md` (L21) state DEC `ARI=0.6877` in prose. | `model_comparison.csv` & `dec_experiments.json` record `multi_seed_mean_ari = 0.685752` (`0.6858`). | Verified value in JSON/CSV is `0.685752` (`0.6858`). | Fix hardcoded `0.6877` → `0.6858` (or compute dynamically from `dec_sel`) in `compare_models.py` and regenerate reports. | **P1** |
| **C-08** | `notebooks/04_deep_learning_design.ipynb` cell 2 stderr leaks `C:\Users\ghofu\AppData\...`; `notebooks/01` & `06` contain stale `UNAVAILABLE` outputs/text; `00_colab_quickstart.ipynb` has `0/5` executed cells. | Cross-platform & reproducibility requirements (`COLAB_SETUP.md`, `README.md`). | Verified by notebook JSON scan. | Clean Windows path leak in `04`, refresh `01` & `06` against recovered data, and execute `00_colab_quickstart.ipynb`. | **P1** |
| **C-09** | `docs/DATA_SOURCE_REGISTER.md` (L9–14) & `docs/V2_ARCHITECTURE.md` & `docs/DATA_ACQUISITION_GUIDE.md` describe pre-recovery `NOT IN REPOSITORY` / `UNAVAILABLE` states and legacy `SRC-08` numbering for operational infrastructure. | `config/data_sources.yaml` & `v2_source_status.csv` (`SRC-08` = Peatland, `SRC-10` = Infrastructure). | `docs/DATA_SOURCE_REGISTER.md` still maps `SRC-07` to Peatland & `SRC-08` to Infrastructure; `module5_6_report.md` L3 & `comms_coordination.py` cite `SRC-08` instead of `SRC-10`. | Synchronize `DATA_SOURCE_REGISTER.md`, `V2_ARCHITECTURE.md`, `DATA_ACQUISITION_GUIDE.md`, `OPTIMIZATION_SPECIFICATION.md`, `comms_coordination.py`, and `module5_6_report.md` to `SRC-01..SRC-10`. | **P1** |
| **C-10** | `reports/prioritization/prioritization_report.md` (L8) states `"real OSM road network unacquired"` & `reports/vulnerability/cluster_interpretation_report.md` (L45) states `"Without local ERA5-Land/MODIS/peatland rasters"`. | `SRC-04/05/06/07/08/09` are acquired in `data/external/` & `riau_grid_extended.parquet`. | Prioritization intentionally uses Pekanbaru hub distance as a simple baseline proxy, and vulnerability intentionally uses the 4 fire-activity indicators, while environmental/OSM layers are acquired separately. | Reword both caveats accurately (`"Pekanbaru geodesic distance used as baseline remoteness proxy; OSM roads acquired separately in SRC-09"` and `"vulnerability scoring intentionally isolates 4 thermal-activity indicators"`). | **P1** |
| **C-11** | `README.md` (L13/15/17), `FINAL_REPORT_LMOP.md` (L10/12/14), `p01_overview.py` (L97) contain `[Isi NIM]` / `[Insert Video URL]` placeholders. | Submission readiness requirement. | Placeholders remain unfilled. | Flag for user completion (NIM, Course/Lecturer/Term, Video URL) prior to final academic submission. | **P2 (User Input)** |
| **C-12** | `v2_source_status.csv` records `SRC-09` `download_size_bytes = 51854` for `local_path = riau_osm_roads_grid.parquet`, whereas the file on disk is `46,434` B. | `src/data/providers/osm.py` L741 sums `stations_parquet (5,420) + roads_parquet (46,434) = 51,854`. | Both parquets are intact; size field is a combined sum. | Clarify in notes or align `size_bytes` to primary `local_path` if strict 1:1 file-size matching is expected. | **P2** |
| **C-13** | Legacy unimported v1 scripts (`src/data_loader.py`, `src/data_preparation_pipeline.py`, `src/generate_map.py`, `src/modeling.py`, `src/preprocessing.py`, `src/process_riau_hotspots.py`, `src/spatial_grid_clustering.py`) remain in `src/`, and `.github/workflows/ci.yml` only triggers on `main`/`master`. | Modular v2 architecture (`src/data/`, `src/models/`, `src/application/`). | 0 importers for those 7 legacy files; CI workflow ignores `prototype-v2`. | Archive/remove or clearly mark dead v1 scripts if desired, and add `prototype-v2` to `.github/workflows/ci.yml` branch triggers. | **P2** |

---

## 9. Baseline Execution Status Matrix

| Subsystem / Component | Status | Verified Evidence |
|---|---|---|
| **Git Repository & Raw Data (`SRC-01`, `SRC-02`)** | `PASSED` | Clean `prototype-v2` @ `b8d251a`, `595,676` raw VIIRS N20 rows untouched, `15,510` clipped rows, `89,874.50 km²` GADM Riau |
| **External Data Recovery (`SRC-03`, `SRC-04`, `SRC-05`, `SRC-07`)** | `EXECUTED` / `PASSED` | Verified parquets & SHA-256 checksums on disk (`14,531` S-NPP, `47,476` IFS anchors, `853` CHIRPS v3.0, `853` DEM GLO-90 zonal + point sample) |
| **External Partial Sources (`SRC-06`, `SRC-08`, `SRC-09`)** | `PARTIAL` | Verified parquets on disk with honest caveats (`MOD13Q1` 6 water-sliver NaNs, BIG `2024-08-08` missing northern/central KHGs, OSM rural under-mapping) |
| **Operational Agency Inventory (`SRC-10`)** | `SYNTHETIC` | 0 operational assets across 14 public portals (`12` BPBD regency contacts); `is_synthetic_scenario=True` |
| **Feature Engineering & Splits (`riau_grid_analytical`, `riau_grid_extended`)** | `EXECUTED` | `(853, 36)` baseline & `(853, 125)` extended parquets + 8 spatial-fold parquets verified with exact expected shapes & NaN policies |
| **3 Clustering Models (`K-Means`, `HDBSCAN`, `DEC`)** | `EXECUTED` / `PASSED` | Model checkpoints (`.joblib`/`.pt`), assignments, and experiment JSONs verified on disk |
| **Unified Evaluation & `validation_v2.py`** | `PARTIAL` | Baseline 4-feature comparison (`model_comparison.csv`) matches artifacts; **`model_comparison_v2.{md,json}` is STALE** (ran on old 8-feature schema before `11`-feature extended rebuild; contains `UNAVAILABLE` & `0.6877` text defects) |
| **Post-Clustering DSS (`vulnerability`, `prioritization`, `M1–M6`, `8` Maps)** | `EXECUTED` (`SYNTHETIC` for OR) | All parquets, JSONs, and 8 Leaflet HTML maps verified on disk (`85` Tier-1 cells; `is_synthetic_scenario=True`) |
| **End-to-End Orchestrator (`outputs/system_run_manifest.json`)** | `PARTIAL` | Executed `2026-11-26T17:52:21Z`, stale relative to `2026-11-27` v2 data recovery & evaluation outputs |
| **Unified Dashboard (`src/application/`) & FastAPI** | `IMPLEMENTED` / `PASSED` (with stale copy) | All 11 pages & API endpoints pass `pytest` (`AppTest`/`TestClient`), but `p01`, `p06`, `p11` contain stale hardcoded text/references |
| **Automated Test Suite (`pytest`)** | `PASSED` | `python -m pytest -v --tb=short` → **74 passed, 0 failed, 0 skipped** in `48.49s` |
| **Notebooks (`notebooks/*.ipynb`)** | `PARTIAL` | `01..07` executed (`04_deep_learning_design.ipynb` has `C:\Users` stderr leak; `01` & `06` have stale `UNAVAILABLE` references); `00_colab_quickstart.ipynb` is **0/5 unexecuted** (`NOT_VERIFIED` live) |
| **Google Colab Live Cloud Execution** | `BLOCKED` / `NOT_VERIFIED` | Offline compatibility checks pass (`requirements-colab.txt`, `tempfile.gettempdir()`, `FIREGUARD_*_DIR`), but **live Google Colab VM execution is blocked pending user Google auth/browser session** |
