# FIREGUARD ID v2 — Clean Execution & Reproducibility Report (Phase 2)

**Execution Window (UTC):** `2026-12-01T01:49:36Z` → `2026-12-01T02:10:18Z` (`2026-12-01T08:49:36+07:00` → `09:10:18+07:00`)  
**Runner:** `clean_runner_v2`  
**Branch / Baseline:** `prototype-v2` (with `prototype` preserved untouched)  
**Companion Manifest:** [`reports/finalization_v2/pipeline_execution_manifest.csv`](pipeline_execution_manifest.csv)  
**Overall Verdict:** **PASSED** — Full end-to-end pipeline executed cleanly from empty derived directories (`data/processed/`, `data/split/`, `outputs/`, `reports/`) with exit code `0`, byte-identical Mode C (`offline`) determinism, verified Mode B (`full_acquisition`) cached-probe contracts, and refreshed main-repository `outputs/system_run_manifest.json`.

---

## 1. Environment & Dependency Verification (Section 6.1)

| Property | Observed Value |
|---|---|
| **OS / Architecture** | `Windows-10-10.0.26300-SP0` (`AMD64`) |
| **CPU / RAM** | `16` logical cores, `15.71 GB` RAM |
| **Python Version** | `3.10.11` |
| **PyTorch & CUDA** | `torch==2.5.1+cu121`, `cuda_available=True`, `NVIDIA GeForce RTX 4050 Laptop GPU` |
| **Isolated Venv Verified** | `%TEMP%\fg_clean_venv` (`python -m venv ... --system-site-packages`, deleted after verification) |

### 1.1 `requirements.txt` & `requirements-colab.txt` Verification

All 24 packages declared in `requirements.txt` and `requirements-colab.txt` resolved and imported cleanly inside `%TEMP%\fg_clean_venv`:

| Package | Required (`requirements.txt`) | Installed Version | Status |
|---|---|---|---|
| `pandas` | `>=2.2.0` | `2.2.3` | **PASS** |
| `numpy` | `>=1.26.0` | `2.2.5` | **PASS** |
| `scipy` | `>=1.15.0` | `1.15.1` | **PASS** |
| `pyarrow` | `>=19.0.0` | `19.0.1` | **PASS** |
| `pyyaml` | `>=6.0.0` | `6.0.3` | **PASS** |
| `joblib` | `>=1.3.0` | `1.3.2` | **PASS** |
| `tabulate` | `>=0.9.0` | `0.10.0` | **PASS** |
| `python-dotenv` | `>=1.0.0` | `1.0.0` | **PASS** |
| `shapely` | `>=2.0.0` | `2.1.2` | **PASS** |
| `tifffile` | `>=2024.0.0` | `2025.1.10` | **PASS** |
| `scikit-learn` | `>=1.7.0` | `1.7.2` | **PASS** |
| `torch` | `>=2.5.0` | `2.5.1+cu121` | **PASS** |
| `matplotlib` | `>=3.8.0` | `3.10.9` | **PASS** |
| `seaborn` | `>=0.13.0` | `0.13.0` | **PASS** |
| `plotly` | `>=5.18.0` | `5.18.0` | **PASS** |
| `fastapi` | `>=0.115.0` | `0.115.12` | **PASS** |
| `uvicorn` | `>=0.34.0` | `0.34.2` | **PASS** |
| `streamlit` | `>=1.44.0` | `1.44.1` | **PASS** |
| `jupyter` | `>=1.0.0` | `1.1.1` | **PASS** |
| `nbformat` | `>=5.10.0` | `5.10.4` | **PASS** |
| `nbclient` | `>=0.10.0` | `0.10.2` | **PASS** |
| `pytest` | `>=8.0.0` | `8.3.5` | **PASS** |
| `httpx` | `>=0.28.0` | `0.28.1` | **PASS** |
| `requests` | `>=2.32.0` | `2.34.2` | **PASS** |

- **`pip check` Output:** Exited with code `1` strictly due to 17 unrelated packages in the host global Python environment (`xformers 0.0.27`, `apache-airflow-core 3.2.2`, `apache-airflow-task-sdk 1.2.2`, `llama-index-*`, `onnx 1.22.0`, `opentelemetry-proto 1.42.1`, `googleapis-common-protos 1.75.0`, `cadwyn 6.2.2`, `blendmodes 2022`, `unstructured-client 0.42.3`). **Zero** dependency conflicts exist among FIREGUARD-ID's 24 required packages.

---

## 2. Isolated Clean Pipeline Execution #1 (`Mode A: cached`)

To guarantee zero stale-artifact masking (`src/utils.py` `FIREGUARD_DATA_DIR` / `FIREGUARD_OUTPUT_DIR` do not redirect `reports/`), an isolated copy of `src/`, `config/`, `data/raw/` (`6` files, `49.47 MB`), and `data/external/` (`643` files, `269.38 MB`) was created at `%TEMP%\fireguard_clean_exec` with **empty** (`0` files) `data/processed/`, `data/split/`, `data/interim/`, `outputs/`, and `reports/` directories.

- **Command 1:** `python -m src.application.pipeline --mode cached --stages all` (`PYTHONWARNINGS=default`)
  - **Subprocess Window (UTC):** `2026-12-01T01:49:36.252840Z` → `2026-12-01T01:59:26.392198Z` (**`590.139 s`** wall / **`578.842 s`** internal pipeline timer), **Exit Code: `0`**, **`121`** output files generated.
- **Command 2:** `python -m src.evaluation.validation_v2`
  - **Subprocess Window (UTC):** `2026-12-01T01:59:26.396971Z` → `2026-12-01T01:59:40.891064Z` (**`14.494 s`**), **Exit Code: `0`**.

### 2.1 Per-Stage Duration, Counts & Checksum Summary (Isolated Run 1)

| Stage | Start (UTC) | End (UTC) | Duration (s) | Key Outputs & Counts | Exit |
|---|---|---|---:|---|---|
| `data` | `01:49:46.347` | `01:49:49.269` | `2.922` | `riau_boundary.geojson` (`53,042 B`, `89,874.50 km²`), `firms_viirs_riau_polygon_clipped.parquet` (`15,510 × 16`, `0` NaNs) | `0` |
| `features` | `01:49:49.313` | `01:49:51.153` | `1.839` | `riau_grid_analytical.parquet` (`853 × 36`, `1,494` zero-det NaNs), `clustering_matrix_scaled.parquet` (`853 × 5`, `0` NaNs), `riau_grid_extended.parquet` (`853 × 125`, `4,008` NaNs), `8` spatial fold parquets | `0` |
| `eda` | `01:49:51.158` | `01:49:55.271` | `4.114` | `eda_summary.md` (`15,510` hotspots, `249` zero-det grids, `peak_month=7`, Moran's `I=0.2020`) + `5` PNG plots | `0` |
| `clustering` | `01:49:55.276` | `01:58:02.515` | `487.240` | K-Means (`k=3`, `Sil=0.544178`, `DBI=0.714354`, `Seed ARI=1.0`, `Spatial ARI=0.972507`); HDBSCAN (`8+191` noise, `Sil=0.643293`, `DBI=0.882913`); DEC (`Feat Sil=0.480230`, `Latent Sil=0.8777`, `Seed ARI=0.685752`) | `0` |
| `vulnerability` | `01:58:02.546` | `01:58:03.370` | `0.824` | `riau_vulnerability_profile.parquet` (`853 × 48`); `{Moderate: 329, NoDet: 249, Low: 197, High: 78}`; KM-DEC concordance `87.34%` | `0` |
| `prioritization` | `01:58:03.390` | `01:58:03.519` | `0.129` | `riau_spatial_priorities.parquet` (`853 × 56`); `{Tier 1: 85, Tier 2: 128, Tier 3: 213, Tier 4: 427}`; Spearman `0.973754` | `0` |
| `optimization` | `01:58:03.529` | `01:59:23.113` | `79.584` | `10` bases; M1–M6 HiGHS Optimal (`is_synthetic_scenario=True`) | `0` |
| `visualization` | `01:59:23.124` | `01:59:25.175` | `2.052` | `8` primary HTML maps + `2` legacy aliases (`10` HTMLs) + `visualization_manifest.json` | `0` |
| **Total Pipeline** | `01:49:46.347` | `01:59:25.190` | **`578.842`** | **`121` files generated from empty derived dirs** | **`0`** |

### 2.2 Warnings & Contract Observations (Isolated Run 1)

With `PYTHONWARNINGS=default`, `0` errors occurred and `201` non-fatal warnings were captured in logs:
- `10` `ResourceWarning: unclosed file` on raw VIIRS CSV reads inside `src/data/environmental.py:106`
- `190` `DeprecationWarning` from `sklearn/cluster/_hdbscan/hdbscan.py:846` (scalar array extraction inside scikit-learn 1.7.2)
- `1` `MatplotlibDeprecationWarning` (`get_cmap` in `src/evaluation/compare_models.py:301`)
- `1` `joblib`/`loky` Windows physical-core lookup `UserWarning` (also `1` in standalone `validation_v2`)

**Observed `STAGE_IO_ARTIFACTS` Path Mismatch (`src/application/pipeline.py`):**
`system_run_manifest.json` recorded `null` SHA-256 for 3 entries in `STAGE_IO_ARTIFACTS` because actual stage outputs use slightly different filenames:
1. `reports/eda/eda_metrics.json` → `eda_pipeline.py` writes `reports/eda/eda_summary.md` and 5 PNG plots (no `eda_metrics.json`).
2. `outputs/optimization/m3_m4/m3_summary.json` → `fleet_equipment.py` writes `outputs/optimization/m3_m4/module3_summary.json`.
3. `outputs/optimization/m3_m4/m4_summary.json` → `personnel.py` writes `outputs/optimization/m3_m4/module4_summary.json`.

*(Also note: in `%TEMP%\fireguard_clean_exec` where `reports/` started empty, `source_availability_summary` reported `0` across counts because `reports/data_acquisition/v2_source_status.csv` is produced by `acquisition.py`, whereas in the main repo with `v2_source_status.csv` present it reports `AVAILABLE: 6, PARTIAL: 3, SYNTHETIC: 1, UNAVAILABLE: 0`.)*

---

## 3. Isolated Execution #2 (`Mode C: offline`) & `Mode B` Contract Verification

### 3.1 `Mode C` (`offline`) Determinism Verification

- **Command:** `python -m src.application.pipeline --mode offline --stages data,features,eda,vulnerability,prioritization,visualization`
- **Window (UTC):** `2026-12-01T01:59:49.232350Z` → `2026-12-01T02:00:09.553842Z` (**`20.321 s`** wall / **`10.745 s`** internal pipeline timer), **Exit Code: `0`**.
- **Mode Flags Verified:** `execution_mode="offline"`, `live_download_attempted=False`, `offline_local_only=True`.

| Artifact Compared (Run 1 `cached` vs. Run 2 `offline`) | Run 1 SHA-256 (`prefix`) | Run 2 SHA-256 (`prefix`) | Byte-Identical? |
|---|---|---|---|
| `data/processed/firms_viirs_riau_polygon_clipped.parquet` | `827ad1f2...` | `827ad1f2...` | **YES** |
| `data/processed/riau_grid_analytical.parquet` | `a3f58bc2...` | `a3f58bc2...` | **YES** |
| `data/processed/clustering_matrix_scaled.parquet` | `ddaee5c4...` | `ddaee5c4...` | **YES** |
| `data/processed/riau_grid_extended.parquet` | `9ed177d3...` | `9ed177d3...` | **YES** |
| `data/processed/riau_vulnerability_profile.parquet` | `9077f6a1...` | `9077f6a1...` | **YES** |
| `data/processed/riau_spatial_priorities.parquet` | `26dff05a...` | `26dff05a...` | **YES** |
| `reports/eda/eda_summary.md` | `c6169cb2...` | `c6169cb2...` | **YES** |
| `reports/vulnerability/vulnerability_summary.json` | `cf44e5f1...` | `cf44e5f1...` | **YES** |
| `reports/prioritization/prioritization_summary.json` | `6cbfa647...` | `6cbfa647...` | **YES** |
| `outputs/maps/01_historical_hotspots.html` | `4fd1026b...` | `4fd1026b...` | **YES** |
| `outputs/maps/08_coverage_comparison.html` | `49196f54...` | `49196f54...` | **YES** |
| `reports/visualization_manifest.json` | `c36c2ea1...` | `eda3fb58...` | Expected timestamp diff only |

### 3.2 `Mode B` (`full_acquisition`) Contract & Cached Verification

- **Check Duration:** `8.771 s`, **Exit Code: `0`** (without re-downloading 250+ MB).
- Verified `VALID_EXECUTION_MODES == ('cached', 'full_acquisition', 'offline')` and `execution_mode` parameter in `run_pipeline()`.
- Verified `acquire_copernicus_dem_elevation` (`AVAILABLE`, `cached=True`, `14,918 B`), `acquire_era5_openmeteo_archive` (`AVAILABLE`, `cached=True`, `26` anchors, `264,595 B`), and `acquire_osm_fire_stations` (`PARTIAL`, `cached=True`, `13` POIs, `5,420 B`) resolve cached parquets cleanly with matching SHA-256 digests.

---

## 4. Main Repository Clean Pipeline Refresh & Consistency Check

- **Command 1:** `python -m src.application.pipeline --mode cached --stages all`
  - **Window (UTC):** `2026-12-01T02:00:40.978897Z` → `2026-12-01T02:10:00.162937Z` (**`559.184 s`** wall / **`549.748 s`** internal pipeline timer), **Exit Code: `0`**.
- **Command 2:** `python -m src.evaluation.validation_v2`
  - **Window (UTC):** `2026-12-01T02:10:00.165939Z` → `2026-12-01T02:10:18.096415Z` (**`17.931 s`**), **Exit Code: `0`**.

### 4.1 Refreshed `outputs/system_run_manifest.json` Summary

- `executed_at_utc`: `2026-12-01T02:09:58.610918+00:00`
- `execution_mode`: `cached`
- `total_duration_seconds`: `549.748` (`data=2.293s`, `features=1.819s`, `eda=3.887s`, `clustering=456.746s`, `vulnerability=0.766s`, `prioritization=0.110s`, `optimization=81.804s`, `visualization=2.205s`)
- `source_availability_summary`: `AVAILABLE=6` (`SRC-01/02/03/04/05/07`), `PARTIAL=3` (`SRC-06/08/09`), `SYNTHETIC=1` (`SRC-10`), `UNAVAILABLE=0`, `missing_local_artifacts=[]`.

### 4.2 Metric Reproducibility Comparison (Isolated Run 1 vs. Main Repo Clean Run)

| Model / Metric | Isolated Run 1 | Main Repo Run | Delta / Status |
|---|---:|---:|---|
| K-Means (`k=3`) Feature Silhouette | `0.544178` | `0.544178` | `0.000000` (**EXACT**) |
| K-Means (`k=3`) DBI | `0.714354` | `0.714354` | `0.000000` (**EXACT**) |
| K-Means (`k=3`) CHI | `1261.715` | `1261.715` | `0.000` (**EXACT**) |
| K-Means Multi-Seed ARI / Spatial ARI | `1.0` / `0.972507` | `1.0` / `0.972507` | `0.000000` (**EXACT**) |
| HDBSCAN (`15,10,eom`) Non-Noise Sil / DBI / Noise | `0.643293` / `0.882913` / `0.223916` | `0.643293` / `0.882913` / `0.223916` | `0.000000` (**EXACT**) |
| DEC (`3,4,0.1`) Feature Sil / Latent Sil / DBI | `0.48023` / `0.8777` / `0.847784` | `0.48023` / `0.8777` / `0.847784` | `0.000000` (**EXACT**) |
| DEC Spatial-Fold ARI | `0.880687` | `0.880687` | `0.000000` (**EXACT**) |
| **DEC Multi-Seed Mean ARI** | **`0.685752`** (`0.6858`) | **`0.687657`** (`0.6877`) | **`+0.001905` (CUDA float variance)** |
| 11-Feature Extended K-Means Sil / HDBSCAN Sil | `0.221947` / `0.418439` | `0.221947` / `0.418439` | `0.000000` (**EXACT**) |
| KM-DEC Concordance / Vulnerability Counts | `87.34%` / `329,249,197,78` | `87.34%` / `329,249,197,78` | **EXACT** |
| Prioritization Tier 1 / Spearman / Opt Bases | `85` / `0.973754` / `10` | `85` / `0.973754` / `10` | **EXACT** |

> [!NOTE]
> **DEC Multi-Seed ARI CUDA Tolerance:** `set_global_seed()` enables `cudnn.deterministic=True` but does not enforce `torch.use_deterministic_algorithms(True)` for CUDA `nn.Linear`/Adam kernels on the RTX 4050 GPU. Consequently, while seed `42` (`dec_model.pt`, `Feature Sil=0.480230`, `Latent Sil=0.8777`, `87.34%` concordance) reproduced identically across both runs, stability seeds `[101, 202, 303, 404]` showed a `0.001905` ARI difference (`0.685752` in Isolated Run 1 vs. `0.687657` in Main Repo Run). `compare_models.py` and `validation_v2.py` dynamically synchronized `0.6877` across `model_comparison.csv`, `model_comparison.md`, `model_comparison_v2.{md,json}`, and `error_analysis_report.md` in the main repository.

---

## 5. Temporary Workspace Cleanup

Both temporary directories created for isolated verification were deleted and verified absent (`exists=False`):
- `%TEMP%\fireguard_clean_exec` → deleted (`False`)
- `%TEMP%\fg_clean_venv` → deleted (`False`)
