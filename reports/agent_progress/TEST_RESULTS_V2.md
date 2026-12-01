# FIREGUARD ID v2 — Test Results Log

| Run Timestamp (UTC) | Phase | Command | Passed | Failed | Skipped | Runtime | Notes |
|---|---|---|---:|---:|---:|---:|---|
| 2026-11-26 | Pre-v2 (`prototype`) *(Historical — Superseded)* | `python -m pytest -v --tb=short` | 49 | 0 | 0 | 43.58s | Inherited baseline on `prototype` branch. |
| 2026-11-27 | Phase I (`prototype-v2`) *(Historical — Superseded)* | `python -m pytest -v --tb=short` | 67 | 1 | 0 | 36.47s | Fixed `mini_repo_env` fixture type typo in `test_v2_acquisition_and_env.py`. |
| 2026-11-27 | Phase I Final (`prototype-v2`) *(Historical — Superseded)* | `python -m pytest -v --tb=short` | 68 | 0 | 0 | 32.44s | All 49 baseline + 19 v2 tests passed (before `test_v2_peat_osm_infra_providers.py` + `test_v2_colab_and_dec` expansion). Warnings: 1 `loky` + 24 `plotly`. |
| **2026-12-01** | **Finalization v2.1 (`prototype-v2`)** | **`python -m pytest -v --tb=short`** | **74** | **0** | **0** | **47.41s** | **Full 14-file suite (all 49 baseline + 25 v2 tests across acquisition, peat/OSM/infra providers, DEC telemetry, 11-page Streamlit `AppTest`, and Colab compatibility) passed after `code_reconciler` updates.** Warnings: 1 `loky` physical-core lookup + 25 `plotly` `FutureWarning`s. |
