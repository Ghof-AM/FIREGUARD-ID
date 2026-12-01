# FIREGUARD ID v3 — Performance & Memory Report (`06_PERFORMANCE_REPORT.md`)

**Telemetry Artifact:** [`outputs/deployment/v3_benchmark_telemetry.json`](file:///c:/Users/ghofu/FIREGUARD-ID/outputs/deployment/v3_benchmark_telemetry.json)  
**Benchmark Test:** [`tests/unit/test_v3_deployment_ui_and_perf.py::test_performance_benchmarks_and_write_telemetry`](file:///c:/Users/ghofu/FIREGUARD-ID/tests/unit/test_v3_deployment_ui_and_perf.py#L151-L236)  
**Dataset Scope:** `dataset_fingerprint = "4dabea9fa26a7cc7"`, `853` grid cells, `15,510` VIIRS hotspots, `10` default MCLP bases (`is_synthetic_scenario = true`)

---

## 1. Observed Runtime & Memory Telemetry (`v3_benchmark_telemetry.json`)

| Operation / Metric | Observed Value | Unit | Notes / Caching Behavior |
|---|---:|---|---|
| `load_deployment_data_bundle()` | `179.76` | `ms` | Loads & joins 853 cells (78 cols), 15,510 VIIRS rows, 13 OSM stations, GeoJSON, YAML (`@st.cache_resource` in UI) |
| `evaluate_scenario()` (Cold) | `11,472.83` | `ms` | Full pipeline (`model_adapter` -> `demand_weighting` -> `site_evaluator` -> `coverage_engine` -> M2–M6 MILP, cold M5 comms MILP) |
| `evaluate_scenario()` (Warm SHA-256 Cache) | `0.3217` | `ms` | **~35,663× speedup** via `compute_scenario_cache_key()` deterministic lookup |
| `add_base` + `evaluate_scenario()` | `5,592.15` | `ms` | Adding 1 base (`11` bases total); invalidates scenario key & solves M2–M5 MILP for new base geometry |
| `move_base` + `evaluate_scenario()` | `5,401.96` | `ms` | Relocating base `0` (`+0.2°` lat); invalidates scenario key & solves M2–M5 MILP for updated base geometry |
| `build_tactical_3d_payload()` | `539.65` | `ms` | Serializes 853 extruded polygons, VIIRS hotspot cap, 40 candidates, 13 OSM stations, 10 geodesic rings |
| `compare_across_models()` | `584.91` | `ms` | Evaluates `K-Means`, `HDBSCAN`, and `DEC` on identical 10 bases (`_COMMS_CACHE` eliminates M5 MILP re-solve) |
| `tracemalloc` Current Memory | `10.55` | `MB` | Active Python heap allocations after benchmark sequence |
| `tracemalloc` Peak Memory | `41.71` | `MB` | Peak Python heap overhead across bundle load, MILP solves, payload build, and 3-model comparison |

**Full v3 Automated Suite Runtime (`qa_v3_tester`):**  
`python -m pytest tests/unit/test_v3_deployment_data_and_models.py tests/unit/test_v3_deployment_engine.py tests/unit/test_v3_deployment_ui_and_perf.py -v` -> **`23 passed, 0 failed` in `279.53s` (`0:04:39`)** (includes multi-step `AppTest` UI interactions and multiple cold MILP solves).

---

## 2. Bottleneck Analysis & Caching Effectiveness

1. **Cold Evaluation Bottleneck (`11.47 s` cold; `5.40–5.59 s` on geometry edit):** Profiling of [`budget_engine.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/budget_engine.py#L469-L590) confirms that **Module 5 (`run_comms_optimization`)** — a single-commodity flow connectivity MILP over 40+ relay candidates — dominates cold evaluation latency. When `evaluate_scenario_cold_ms` runs with an empty `_COMMS_CACHE`, strict + soft comms MILP or initial HiGHS branch-and-bound accounts for the majority of the `11,472.83 ms`.
2. **Dual-Layer Caching (`0.32 ms` warm / `584.91 ms` cross-model):**
   - `v3_eval_cache` (SHA-256 `compute_scenario_cache_key`) makes UI layer toggles, camera changes, and inspection reruns instantaneous (`0.3217 ms`).
   - `_COMMS_CACHE` (`64`-entry SHA-256 cache keyed by base coordinates + demand hash + relay config) makes `compare_across_models()` run across all 3 clustering models in **`584.91 ms`** total when base coordinates are unchanged.
3. **3D Payload Serialization (`539.65 ms`):** Building all `853` cell polygons, geodesic coverage rings, and hotspot JSON records in Python completes in ~0.54s, well within interactive desktop and Colab tolerances (`41.71 MB` peak Python memory).

---

## 3. Colab T4 GPU vs. CPU Runtime Compatibility

- All v3 deployment computations (`src/deployment/` and `scipy.optimize.milp` HiGHS) execute on **CPU**; PyTorch DEC training/inference is already persisted in `outputs/models/dec/dec_assignments.parquet` (`853` rows).
- Consequently, **CPU-only Colab** and **T4 GPU Colab** deliver equivalent backend performance for Page P12 (`~0.18 s` bundle load, `~5.4–11.5 s` cold geometry MILP, `~0.32 ms` cached rerun). On Colab, `tactical_map_3d` requires browser WebGL support and outbound HTTPS access to `unpkg.com` / CARTO tiles (falling back to `#fallback-banner` if blocked).
