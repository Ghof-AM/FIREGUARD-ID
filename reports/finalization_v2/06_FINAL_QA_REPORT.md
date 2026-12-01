# FIREGUARD ID v2 — Phase 6 Final QA Report (Section 10)

**QA Execution Timestamp (UTC):** `2026-12-01T02:19:50Z` → `2026-12-01T02:20:38Z` (`2026-12-01T09:19:50+07:00` → `09:20:38+07:00`)  
**QA Owner:** `qa_finalizer` (Priority 5)  
**Command Executed (Post-All-Edits):** `python -m pytest -v --tb=short --durations=0`  
**Environment:** `Python 3.10.11`, `pytest 8.3.5`, `Windows-10-10.0.26300-SP0` (`AMD64`, `16` logical cores, `15.71 GB` RAM, `torch 2.5.1+cu121`, `NVIDIA GeForce RTX 4050 Laptop GPU`)  
**Overall Test Verdict:** **PASSED — `74 passed, 0 failed, 0 skipped` in `40.03s` (`26 warnings`, `0` hidden skips)**

---

## 1. Suite Summary by Category (`74` Tests Across `14` Files)

| Category | Test Files | Tests | Passed | Failed | Skipped | Linked Requirements |
|---|---:|---:|---:|---:|---:|---|
| **Unit (Core Geospatial, Features, Metrics, Models, Vuln/Prio, OR)** | `6` | `30` | `30` | `0` | `0` | `A, C, D, E, F` |
| **Data (Ingestion, QA, Acquisition, Providers, Infra Separation)** | `3` | `18` | `18` | `0` | `0` | `B, C` |
| **Dashboard/API (Unified 11-Page Streamlit `AppTest` + FastAPI)** | `2` | `15` | `15` | `0` | `0` | `H` |
| **Regression (Riau Province & Schema Invariants)** | `1` | `5` | `5` | `0` | `0` | `A, B, C, D, F` |
| **Colab (& DEC Epoch Telemetry / Report Presence)** | `1` | `4` | `4` | `0` | `0` | `D, I, J` |
| **Integration / Pipeline (End-to-End Synthetic & Real Artifact Contracts)** | `1` | `2` | `2` | `0` | `0` | `G, H, K` |
| **Total** | **`14`** | **`74`** | **`74`** | **`0`** | **`0`** | **`A`–`K`** |

*(Shared fixtures in `tests/conftest.py` provide synthetic MultiPolygon+hole geometry, 24-cell priority grid, and `mini_repo_env`.)*

---

## 2. Explicit Warning Audit (`26` Warnings, `0` Suppressed)

Every warning emitted during `python -m pytest -v --tb=short --durations=0` is accounted for below:

| Count | Source & Warning Type | Triggering Test(s) | Assessment |
|---:|---|---|---|
| **1** | `joblib/externals/loky/backend/context.py:136` — `UserWarning: Could not find the number of physical cores ... [WinError 2]` | `tests/integration/test_pipeline_contracts.py::test_end_to_end_synthetic_pipeline_stage_contracts` | Benign Windows WMI lookup fallback to logical core count (`16`); non-fatal. |
| **25** | `plotly/express/_core.py:2065` — `FutureWarning: When grouping with a length-1 list-like, you will need to pass a length-1 tuple to get_group...` | `tests/unit/test_v2_streamlit_app.py` (Plotly chart rendering in `AppTest`) | Upstream `plotly 5.18.0` / `pandas 2.2.3` deprecation notice; charts render cleanly (`0` exceptions). |

*(No `ResourceWarning` or `DeprecationWarning` caused test failures or skipped assertions.)*

---

## 3. Complete Per-Test Execution Breakdown (`74` / `74` Passed)

*(Durations shown reflect `pytest --durations=0` call timings; items marked `<0.005s` were grouped in pytest's `(150 durations < 0.005s hidden)` summary.)*

| # | Test Node (`file::test`) | Category | Call Duration | Result | Warning Notes | Req Link |
|---:|---|---|---:|:---:|---|---|
| 1 | `tests/integration/test_pipeline_contracts.py::test_end_to_end_synthetic_pipeline_stage_contracts` | Integration / Pipeline | `18.01s` | PASSED | 1 `loky` physical-core `UserWarning` | `G, K` |
| 2 | `tests/integration/test_pipeline_contracts.py::test_real_repo_stage_artifacts_contract_alignment` | Integration / Pipeline | `0.11s` | PASSED | None | `G, H, K` |
| 3 | `tests/regression/test_riau_invariants.py::test_riau_clipped_hotspots_invariants` | Regression | `0.02s` | PASSED | None | `B, K` |
| 4 | `tests/regression/test_riau_invariants.py::test_riau_boundary_geodesic_area_invariant` | Regression | `0.03s` | PASSED | None | `B, K` |
| 5 | `tests/regression/test_riau_invariants.py::test_riau_analytical_grid_invariants` | Regression | `0.01s` | PASSED | None | `B, C, K` |
| 6 | `tests/regression/test_riau_invariants.py::test_clustering_matrix_zero_nulls_and_locked_schema` | Regression | `0.01s` | PASSED | None | `A, C, K` |
| 7 | `tests/regression/test_riau_invariants.py::test_clustering_vulnerability_and_prioritization_invariants` | Regression | `0.01s` | PASSED | None | `A, D, F, K` |
| 8 | `tests/unit/test_api.py::test_api_health_and_summary` | Dashboard/API | `0.02s` | PASSED | None | `H` |
| 9 | `tests/unit/test_api.py::test_api_priorities_top_and_grid_detail` | Dashboard/API | `0.06s` | PASSED | None | `H` |
| 10 | `tests/unit/test_api.py::test_api_optimization_summary` | Dashboard/API | `0.02s` | PASSED | None | `H` |
| 11 | `tests/unit/test_clustering_metrics.py::test_compute_clustering_metrics_empty_and_length_mismatch` | Unit | `<0.005s` | PASSED | None | `A, E` |
| 12 | `tests/unit/test_clustering_metrics.py::test_compute_clustering_metrics_single_cluster_guarded` | Unit | `<0.005s` | PASSED | None | `A, E` |
| 13 | `tests/unit/test_clustering_metrics.py::test_compute_clustering_metrics_all_noise_minus_one_guarded` | Unit | `<0.005s` | PASSED | None | `A, E` |
| 14 | `tests/unit/test_clustering_metrics.py::test_compute_clustering_metrics_singleton_clusters_guarded` | Unit | `<0.005s` | PASSED | None | `A, E` |
| 15 | `tests/unit/test_clustering_metrics.py::test_compute_clustering_metrics_non_noise_hdbscan_subset` | Unit | `<0.005s` | PASSED | None | `A, E` |
| 16 | `tests/unit/test_clustering_metrics.py::test_compute_pairwise_stability_and_spatial_coherence` | Unit | `<0.005s` | PASSED | None | `E` |
| 17 | `tests/unit/test_features_and_leakage.py::test_leakage_guard_rejects_all_forbidden_columns` | Unit | `0.01s` | PASSED | None | `A, C` |
| 18 | `tests/unit/test_features_and_leakage.py::test_preprocess_clustering_matrix_rejects_leakage_and_nans` | Unit | `0.03s` | PASSED | None | `C` |
| 19 | `tests/unit/test_features_and_leakage.py::test_assign_hotspots_to_grid_handles_edges_and_rejects_outside` | Unit | `0.05s` | PASSED | None | `C` |
| 20 | `tests/unit/test_features_and_leakage.py::test_build_analytical_grid_preserves_zero_detection_nans` | Unit | `0.27s` | PASSED | None | `B, C` |
| 21 | `tests/unit/test_geospatial.py::test_geodesic_area_km2_uses_wgs84_not_square_degrees` | Unit | `<0.005s` | PASSED | None | `B, C` |
| 22 | `tests/unit/test_geospatial.py::test_haversine_km_accuracy_and_symmetry` | Unit | `<0.005s` | PASSED | None | `C, F` |
| 23 | `tests/unit/test_geospatial.py::test_clip_points_excludes_interior_hole_and_respects_multipolygon` | Unit | `<0.005s` | PASSED | None | `B, C` |
| 24 | `tests/unit/test_geospatial.py::test_clip_points_empty_and_missing_cols_handling` | Unit | `<0.005s` | PASSED | None | `B, C` |
| 25 | `tests/unit/test_geospatial.py::test_load_boundary_geometry_repairs_self_intersection` | Unit | `0.01s` | PASSED | None | `B` |
| 26 | `tests/unit/test_geospatial.py::test_build_fishnet_grid_01deg_excludes_hole_cells_and_computes_geodesic_area` | Unit | `0.06s` | PASSED | None | `B, C` |
| 27 | `tests/unit/test_ingestion_and_quality.py::test_ensure_riau_boundary_extracts_from_raw` | Data | `0.02s` | PASSED | None | `B` |
| 28 | `tests/unit/test_ingestion_and_quality.py::test_ensure_riau_boundary_missing_raw_raises` | Data | `0.02s` | PASSED | None | `B` |
| 29 | `tests/unit/test_ingestion_and_quality.py::test_ensure_riau_boundary_missing_riau_feature_raises` | Data | `0.02s` | PASSED | None | `B` |
| 30 | `tests/unit/test_ingestion_and_quality.py::test_load_raw_viirs_jpss1_loads_and_validates_schema` | Data | `0.04s` | PASSED | None | `B` |
| 31 | `tests/unit/test_ingestion_and_quality.py::test_load_raw_viirs_jpss1_missing_column_raises` | Data | `0.03s` | PASSED | None | `B` |
| 32 | `tests/unit/test_ingestion_and_quality.py::test_load_raw_viirs_jpss1_no_files_raises` | Data | `0.02s` | PASSED | None | `B` |
| 33 | `tests/unit/test_ingestion_and_quality.py::test_run_viirs_quality_audit_checks_physical_and_temporal_invariants` | Data | `0.01s` | PASSED | None | `B` |
| 34 | `tests/unit/test_ingestion_and_quality.py::test_run_viirs_quality_audit_empty_raw_raises` | Data | `<0.005s` | PASSED | None | `B` |
| 35 | `tests/unit/test_ingestion_and_quality.py::test_compute_temporal_coverage_preserves_nan_on_zero_detection_months` | Data | `0.02s` | PASSED | None | `B` |
| 36 | `tests/unit/test_models.py::test_kmeans_inverse_centroids_and_selection` | Unit | `0.08s` | PASSED | None | `D` |
| 37 | `tests/unit/test_models.py::test_hdbscan_fit_persistence_projection_and_selection` | Unit | `<0.005s` | PASSED | None | `D` |
| 38 | `tests/unit/test_models.py::test_hdbscan_summarize_cluster_profiles` | Unit | `<0.005s` | PASSED | None | `D, F` |
| 39 | `tests/unit/test_models.py::test_dec_architecture_soft_assignments_and_training` | Unit | `0.39s` | PASSED | None | `D` |
| 40 | `tests/unit/test_optimization_modules.py::test_travel_matrix_uses_detour_and_speed` | Unit | `<0.005s` | PASSED | None | `F` |
| 41 | `tests/unit/test_optimization_modules.py::test_module1_mclp_constraints_synthetic_flag_and_infeasible` | Unit | `0.02s` | PASSED | None | `F` |
| 42 | `tests/unit/test_optimization_modules.py::test_module2_base_capacity_constraints_and_infeasible` | Unit | `0.02s` | PASSED | None | `F` |
| 43 | `tests/unit/test_optimization_modules.py::test_module3_fleet_equipment_constraints_and_infeasible` | Unit | `<0.005s` | PASSED | None | `F` |
| 44 | `tests/unit/test_optimization_modules.py::test_module4_personnel_safety_ratios_and_infeasible` | Unit | `0.10s` | PASSED | None | `F` |
| 45 | `tests/unit/test_optimization_modules.py::test_module5_comms_connectivity_and_infeasible` | Unit | `0.04s` | PASSED | None | `F` |
| 46 | `tests/unit/test_optimization_modules.py::test_module6_budget_operational_constraints_and_infeasible` | Unit | `0.03s` | PASSED | None | `F` |
| 47 | `tests/unit/test_v2_acquisition_and_env.py::test_data_source_record_status_validation` | Data | `<0.005s` | PASSED | None | `B` |
| 48 | `tests/unit/test_v2_acquisition_and_env.py::test_acquisition_graceful_fallback_when_network_fails` | Data | `<0.005s` | PASSED | None | `B` |
| 49 | `tests/unit/test_v2_acquisition_and_env.py::test_idw_interpolation_preserves_missing_nan` | Data | `<0.005s` | PASSED | None | `B, C` |
| 50 | `tests/unit/test_v2_acquisition_and_env.py::test_save_data_source_registry_writes_csv_and_json` | Data | `0.02s` | PASSED | None | `B` |
| 51 | `tests/unit/test_v2_colab_and_dec.py::test_hardware_diagnostics_and_colab_env_overrides` | Colab | `0.22s` | PASSED | None | `I` |
| 52 | `tests/unit/test_v2_colab_and_dec.py::test_colab_quickstart_notebook_valid_and_portable` | Colab | `0.03s` | PASSED | None | `I` |
| 53 | `tests/unit/test_v2_colab_and_dec.py::test_dec_logs_full_epoch_history_params_and_plots` | Colab / ML | `1.14s` | PASSED | None | `D` |
| 54 | `tests/unit/test_v2_colab_and_dec.py::test_minggu6_timing_error_analysis_and_final_report_present` | Colab / Academic | `<0.005s` | PASSED | None | `E, J` |
| 55 | `tests/unit/test_v2_peat_osm_infra_providers.py::test_peatland_geometry_helpers_repair_bowtie` | Data | `<0.005s` | PASSED | None | `B` |
| 56 | `tests/unit/test_v2_peat_osm_infra_providers.py::test_peatland_outputs_aligned_to_853_grid` | Data | `0.01s` | PASSED | None | `B, C` |
| 57 | `tests/unit/test_v2_peat_osm_infra_providers.py::test_peatland_honest_unavailable_on_network_failure` | Data | `0.02s` | PASSED | None | `B` |
| 58 | `tests/unit/test_v2_peat_osm_infra_providers.py::test_osm_distinguishes_zero_results_and_clips_to_riau` | Data | `0.29s` | PASSED | None | `B` |
| 59 | `tests/unit/test_v2_peat_osm_infra_providers.py::test_infrastructure_audit_keeps_synthetic_separated` | Data | `<0.005s` | PASSED | None | `B, F` |
| 60 | `tests/unit/test_v2_streamlit_app.py::test_missing_artifact_loaders_never_fabricate_data` | Dashboard/API | `<0.005s` | PASSED | None | `H` |
| 61 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[1. Executive Overview]` | Dashboard/API | `0.67s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 62 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[2. Dataset Explorer]` | Dashboard/API | `0.23s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 63 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[3. EDA & Spatial Analysis]` | Dashboard/API | `1.02s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 64 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[4. Model Design]` | Dashboard/API | `0.19s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 65 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[5. Model Optimization]` | Dashboard/API | `0.47s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 66 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[6. Model Evaluation]` | Dashboard/API | `0.56s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 67 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[7. Vulnerability & Prioritization]` | Dashboard/API | `0.36s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 68 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[8. Infrastructure Optimization]` | Dashboard/API | `0.20s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 69 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[9. Geospatial Map Explorer]` | Dashboard/API | `0.19s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 70 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[10. Reproducibility & Environment]` | Dashboard/API | `0.19s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 71 | `tests/unit/test_v2_streamlit_app.py::test_unified_streamlit_all_11_pages_render_without_exception[11. Report Evidence Center]` | Dashboard/API | `0.23s` | PASSED | (group of 25 plotly FutureWarnings) | `H` |
| 72 | `tests/unit/test_vulnerability_and_prioritization.py::test_profile_clusters_preserves_zero_detection_nan_and_sorts_by_activity` | Unit | `0.01s` | PASSED | None | `A, F` |
| 73 | `tests/unit/test_vulnerability_and_prioritization.py::test_vulnerability_assessment_invariant_to_cluster_id_permutation` | Unit | `1.23s` | PASSED | None | `A, F` |
| 74 | `tests/unit/test_vulnerability_and_prioritization.py::test_compute_neighbor_mean_and_prioritization_sensitivity` | Unit | `0.59s` | PASSED | None | `F` |

---

## 4. Additional Post-Fix QA Verification Checks

1. **`src/application/pipeline.py` `STAGE_IO_ARTIFACTS` Checksum Verification:**
   - Replaced `reports/eda/eda_metrics.json` → `reports/eda/eda_summary.md` and `m3_summary.json` / `m4_summary.json` → `module3_summary.json` / `module4_summary.json`.
   - Verified `_compute_checksums()` across all `8` stages (`25` inputs + `27` outputs): **`NULL CHECKSUMS: []`** (`0` missing/null entries).
   - Verified `run_pipeline(stages=['vulnerability', 'prioritization', 'visualization'], execution_mode='offline')` in an isolated temporary workspace exited `0` (`1.163s`, `0.119s`, `2.477s`) with zero `null` checksums while preserving the main repo's 8-stage `outputs/system_run_manifest.json` (`2026-12-01T02:09:58.610918+00:00`, `549.748s`).
2. **`src/vulnerability/assessment.py` L252 Caveat & Notebook Refresh:**
   - Removed `(GRWL, WorldPop)` parenthetical in L252; re-ran `python -m src.vulnerability.assessment` (exit `0`) so `reports/vulnerability/cluster_interpretation_report.md` names only real FIREGUARD layers (`ERA5-Land/ECMWF IFS`, `CHIRPS`, `MODIS`, `BIG Peatland`, `OSM`).
   - Re-executed `notebooks/05_deep_learning_optimization.ipynb` (after fixing `REPO_ROOT.name`) and `notebooks/06_evaluation_and_vulnerability.ipynb` via `nbclient`: both display synced `DEC Multi-Seed ARI = 0.687657` (`0.6877`), `25.8602s` DEC runtime, and `0` `C:\Users` leaks.
3. **Security, Git & Honest Reporting Checks:**
   - `prototype` branch untouched at `45b1627b029c4d68bc452a7f911e4b3c6fdff3ca`; active branch `prototype-v2` at `b8d251a8d9d3b682a6be0970252111975cb791ee`.
   - `.env` ignored by `.gitignore:67:.env`; `0` secret leaks across `src/`, `config/`, `docs/`, `notebooks/`, and `reports/`.
   - Live Google Colab VM quickstart (Cells 1–5 of `notebooks/00_colab_quickstart.ipynb`) was subsequently verified live in an authenticated browser session (`2026-12-01T14:59Z`, `prototype-v2` commit `7cbdf04`) on `Google Compute Engine Python 3` CPU fallback (`2` cores, `12.67 GB` RAM, `107.72 GB` Disk, `Python 3.13.18`, `torch 2.14.1+cpu`; 6-stage `cached` pipeline `12.91s` stage sum / `~30s` total Cells 1–5, `0` warnings/errors), while T4 GPU `CreateAssignment` (`>3m` pending) is documented as `TIMED_OUT / NOT_VERIFIED`, optional Cell 6 (`stages=['all']` & `cloudflared` tunnel) is `NOT_RUN`, `notebooks/00_colab_quickstart.ipynb` remains an unmodified clean template in git, and live external network acquisition claims are **never** fabricated (see [`03_COLAB_EXECUTION_REPORT.md`](03_COLAB_EXECUTION_REPORT.md)).
