# FIREGUARD ID v2 — Phase 5 Streamlit Dashboard, FastAPI & Map Validation Report

**Validation Timestamp:** `2026-12-01T08:43:06+07:00` → `2026-12-01T08:51:00+07:00` (includes post-`#60` fix re-verification)  
**Validator:** `validator_dss` (read-only audit of `src/application/`, `outputs/maps/`, `docs/COLAB_SETUP.md`, and live `AppTest` / `TestClient` / `pytest` execution)  
**Verdict:** **PASSED** (initial audit identified 3 minor UI/API defects `U-01`, `U-02`, `U-03a/b`, all resolved in `#60` and independently re-verified: `15/15` `test_v2_streamlit_app.py` + `test_api.py` pass, Page 8 Module 6 Pareto chart renders `charts=1`, FastAPI missing-data endpoints return `503`, and all 8 Leaflet maps pass EPSG:4326 bounds & HTML checks)

---

## 9.1 Application Architecture, 11-Page Inspection & Stale/Hardcoded Metric Audit

Inspected `src/application/app.py`, `state/session_state.py`, `services/artifact_loader.py`, `services/export_service.py`, `components/ui_helpers.py`, and all 11 page modules (`p01_overview.py` .. `p11_report_evidence.py`) after `#60`:

| Component / Page | Live Artifact Linkage & Synchronization | Hardcoded / Stale Metric or UI Defect Check | Status |
|---|---|---|---|
| `app.py` (FastAPI + Router) | Routes all 11 `PAGE_NAMES`; FastAPI loads `riau_spatial_priorities.parquet`, prefers `model_comparison_v2.json` (fallback `experiment_registry.json`), and loads `outputs/optimization/*/*_summary.json`. | **`U-03b` RESOLVED (`#60`):** `_load_decision_data()` now raises `HTTPException(status_code=503)` when `config/project.yaml` or `riau_spatial_priorities.parquet` is missing, and `/summary` reads `model_comparison_v2.json`. | **PASS** |
| `services/artifact_loader.py` | Safe loaders (`load_parquet_safe`, `load_csv_safe`, `load_json_safe`, `load_text_safe`, `load_yaml_safe`, `get_file_path_safe`) return `ArtifactResult(available=False, data=None, ...)` on missing files; never fabricate data. | Clean. | **PASS** |
| `components/ui_helpers.py` | Renders guardrail banner, synthetic warning, missing-artifact error + CLI hint, Leaflet HTML, and safe PNGs. | **`U-02` RESOLVED (`#60`):** `render_synthetic_warning()` now states `` `SRC-09` OSM roads and fire stations are `PARTIAL` crowd-sourced accessibility proxies (with rural under-mapping), while `SRC-10` BPBD / Manggala Agni facility, fleet, and personnel inventories remain `SYNTHETIC`. `` | **PASS** |
| `p01_overview.py` | Reads `riau_spatial_priorities.parquet`, `model_comparison_v2.json`, `data_source_status.csv` (SHA-256 identical to `v2_source_status.csv`), and `system_run_manifest.json` (`execution_mode`). | Dynamically summarizes `src_res` (`AVAILABLE` / `PARTIAL` / `SYNTHETIC`). Keeps `[Insert Video URL before final submission] *(pending user input)*` cleanly flagged for user submission. | **PASS** |
| `p02_dataset_explorer.py` | 5 tabs including `v2 Eligibility & Spatial Alignment` (`v2_feature_eligibility.csv`, `v2_spatial_alignment_report.md`, `v2_validation_report.md`). | `data_source_status.csv` & `dataset_inventory.csv` verified SHA-256 identical to `v2_source_status.csv` and `v2_dataset_inventory.csv`. | **PASS** |
| `p03_eda_spatial.py` | Reads `eda_summary.md`, `riau_grid_extended.parquet` (fallback `riau_grid_analytical.parquet`), `feature_correlation_matrix.csv`, and 5 PNGs. | Interactive filters (`spatial_block`, `active_years_count`, `has_zero_detections`) work cleanly. | **PASS** |
| `p04_model_design.py` | Displays `config/models.yaml`, `dec_experiments.json` architecture, and `cluster_profiles.csv`. | L39 cites `191 cells = 22.39%` (matches baseline 4-feature HDBSCAN). | **PASS** |
| `p05_model_optimization.py` | Displays DEC pretrain MSE & finetune KL/MSE/Total curves, 3 optimization configs, K-Means `k=2..8` sweep, and 120-run HDBSCAN sweep. | Dynamic from JSONs; 0 hardcoded stale metrics. | **PASS** |
| `p06_model_evaluation.py` | Reads `model_comparison.csv`, `model_comparison_v2.json`, `stability_report.md`, `spatial_validation_report.md`, `sensitivity_report.md`, `error_analysis_report.md`. | Dynamically renders `Baseline (4-Feature) vs. Extended Environmental (11-Feature, v2.1.0-extended) Experiment` from `model_comparison_v2.json`. | **PASS** |
| `p07_vulnerability_prioritization.py` | Reads `riau_spatial_priorities.parquet`, `cluster_profiles.csv`, `vulnerability_summary.json`, `sensitivity_analysis.csv`, and Maps 04 & 05. | Matches `85` Tier-1 cells & `{1: Low, 0: Moderate, 2: High}` (`87.34%` concordance). | **PASS** |
| `p08_optimization.py` | Selectbox for Modules 1–6, `config/optimization.yaml`, sweeps, allocations, and Maps 07 & 08. | **`U-01` RESOLVED (`#60`):** L120–141 now resolves `budget_million_idr` (with `budget_limit_million_idr` fallback) and `regional_demand_served_pct`, sorting by budget and rendering the Plotly line chart (`charts=1`, `exceptions=0`). | **PASS** |
| `p09_map_explorer.py` | Embeds all 8 primary Leaflet maps (`01..08_*.html`), grid-cell JSON inspector, and `visualization_manifest.json`. | Clean; all 8 map labels match manifest & artifacts. | **PASS** |
| `p10_reproducibility.py` | Displays `collect_environment_snapshot()`, package versions, `system_run_manifest.json` (`execution_mode`), `--mode` CLI commands, and `docs/COLAB_SETUP.md`. | Clean; matches updated `pipeline.py` `--mode` flags. | **PASS** |
| `p11_report_evidence.py` | Displays `lmop_evidence_matrix.md`, `lmop_completeness_report.md`, and 15 download buttons (`FINAL_REPORT_LMOP.md`, `error_analysis_report.md`, `v2_validation_report.md`, `v2_spatial_alignment_report.md`, `model_comparison_v2.md`, etc.). | Caption cites `FINAL_REPORT_LMOP.md`; clean. | **PASS** |

---

## 9.2 Targeted Verification Execution Results (Post-`#60` Re-Verified)

### 9.2.1 Streamlit `AppTest` & Pytest Suite
- **`python -m pytest tests/unit/test_v2_streamlit_app.py tests/unit/test_api.py -v --tb=short`:** **`15 passed, 0 failed, 0 skipped`** in **`17.33s`** (12 Streamlit app/loader tests + 3 FastAPI tests; 25 Plotly `FutureWarning`s).
- **Direct 11-Page `AppTest` Audit:** All 11 pages rendered with **`exceptions=0`**, **`errors=0`**, and `headers=1`.
- **Module 6 Interaction Re-Verification (`p08_optimization.py`):** Selecting `"Module 6 — Integrated Budget Pareto"` yielded **`exceptions=0`**, **`dataframes=1`**, **`charts=1`** (`Budget vs. Regional Priority Coverage (%)` Plotly line chart verified rendering cleanly).

### 9.2.2 FastAPI Endpoint Checks (`TestClient(create_api())`)
- `GET /health` → `200`: `{"status": "ok", "project": "FIREGUARD-ID", "pilot": "Riau Province"}`
- `GET /summary` → `200`: `n_grid_cells=853`, `total_hotspots=15510`, `zero_detection_cells=249`, `primary_clustering_recommendation="K-Means (k=3)"`, `vulnerability_classes={'Moderate / Recurrent': 329, 'No Detections Observed (QA Caveat)': 249, 'Low / Sporadic Observed': 197, 'High / Chronic-Intense': 78}`, `priority_classes={'Tier 4 ...': 427, 'Tier 3 ...': 213, 'Tier 2 ...': 128, 'Tier 1 ...': 85}`
- `GET /priorities/top?limit=5` → `200`: `5` rows, rank #1 = `GRID_0033`
- `GET /grid/GRID_0033` → `200`: `56` columns returned; `GET /grid/DOES_NOT_EXIST` → `404` (`Grid cell DOES_NOT_EXIST not found`)
- `GET /optimization/summary` → `200`: `is_synthetic_scenario=True`, all 6 keys (`module1_base_location` .. `module6_budget`) present

### 9.2.3 Missing-File & Empty-Data Fallback Checks
- **Loader Layer (`tempfile.TemporaryDirectory`):** `load_parquet_safe`, `load_csv_safe`, `load_json_safe`, `load_text_safe`, `load_yaml_safe` all returned `available=False, data=None` on missing files; empty `0`-row Parquet and `0`-row CSV files returned `available=True` with `len(data)==0` without raising exceptions.
- **Streamlit App Under Empty `FIREGUARD_DATA_DIR` / `FIREGUARD_OUTPUT_DIR`:** Tested Pages 1, 7, and 8 in `AppTest` with both env vars pointed to an empty temp directory: `exceptions=0` across all 3 pages (Page 1 rendered `1` graceful error banner, Page 7 rendered `1`, Page 8 rendered `2` missing-artifact banners + `1` synthetic warning).
- **FastAPI Missing Data (Post-`#60` Re-Verification):** `TestClient(create_api(repo_root=tmp_dir), raise_server_exceptions=False)` returned **`503`** cleanly across all 4 data-backed endpoints (`/summary`, `/priorities/top`, `/grid/GRID_0033`, `/optimization/summary`).

### 9.2.4 Leaflet Map HTML Integrity & EPSG:4326 Bounds Check (`outputs/maps/01..08_*.html`)
Verified all 8 primary Leaflet maps (plus 2 legacy aliases `peta_titik_api_riau.html` and `peta_kerawanan_grid_riau.html` recorded in `reports/visualization_manifest.json`):

| Map File | Size (Bytes) | Leaflet HTML Valid | Sampled Coord Pairs | Longitude Range (`°E`) | Latitude Range (`°N`) | Within Riau EPSG:4326 |
|---|---:|:---:|---:|---|---|:---:|
| `01_historical_hotspots.html` | 773,902 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `02_spatial_grid.html` | 409,971 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `03_clustering_comparison.html` | 390,979 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `04_vulnerability_assessment.html` | 576,652 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `05_spatial_prioritization.html` | 444,346 | Yes | 2,605 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `06_infrastructure_gaps.html` | 432,658 | Yes | 2,605 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `07_optimized_infrastructure.html` | 362,018 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |
| `08_coverage_comparison.html` | 324,343 | Yes | 2,604 | `[100.0249, 103.8146]` | `[-1.1223, 2.9191]` | **PASS** |

### 9.2.5 Colab `cloudflared` Tunnel Check (`docs/COLAB_SETUP.md` & `notebooks/00_colab_quickstart.ipynb`)
- **Command & Flag Audit:** Both `docs/COLAB_SETUP.md` (L38–42) and `notebooks/00_colab_quickstart.ipynb` (Cell 6 markdown) specify identical commands:
  - `wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared`
  - `nohup streamlit run src/application/app.py --server.port 8501 --server.headless true > streamlit.log 2>&1 &`
  - `./cloudflared tunnel --url http://localhost:8501`
- **Security & Runtime Status:** Uses an ephemeral unauthenticated Quick Tunnel over HTTPS without exposing Drive credentials or secrets (`USE_DRIVE = False` by default in `00_colab_quickstart.ipynb`). Live tunnel execution on a real Google Colab VM remains **blocked/not verified** locally pending Phase 3 authenticated Colab runtime.

---

## 9.3 Defect Resolution Summary

| Defect ID | Target File | Issue Identified (Initial Audit `#56`) | Fix Applied (`#60`) & Re-Verification Result |
|---|---|---|---|
| **`U-01`** | `src/application/pages/p08_optimization.py` | L120–122 checked `budget_limit_million_idr` / `optimized_regional_coverage_pct` instead of `budget_million_idr` / `regional_demand_served_pct`, skipping the Module 6 Pareto chart (`charts=0`). | **RESOLVED & VERIFIED:** Resolves `budget_million_idr` and `regional_demand_served_pct`; `AppTest` confirms `charts=1, exceptions=0`. |
| **`U-02`** | `src/application/components/ui_helpers.py` | L27 claimed `"OSM road inventories are unavailable locally"` despite `SRC-09` being `PARTIAL`. | **RESOLVED & VERIFIED:** Updated banner accurately distinguishes `SRC-09` (`PARTIAL` crowd-sourced proxy) from `SRC-10` (`SYNTHETIC`); verified via `AppTest`. |
| **`U-03a`** | `src/vulnerability/assessment.py` | L252 still emitted `"Without local ERA5-Land/MODIS/peatland rasters..."` when writing `cluster_interpretation_report.md`. | **RESOLVED:** Updated L252 to document baseline thermal-anomaly isolation (`riau_grid_extended.parquet` separate). *(Cosmetic note: L252 parenthetical mentions `GRWL, WorldPop` alongside `ERA5-Land, MODIS, BIG Peatland, OSM`.)* |
| **`U-03b`** | `src/application/app.py` | `_load_decision_data()` raised unhandled `FileNotFoundError` (`HTTP 500`) on missing artifacts, and `/summary` read `experiment_registry.json` instead of `model_comparison_v2.json`. | **RESOLVED & VERIFIED:** `_load_decision_data()` raises `HTTPException(status_code=503)` across all 4 data endpoints; `/summary` prefers `model_comparison_v2.json`. |
