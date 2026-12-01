# FIREGUARD ID v3 — Model Consistency Report (`03_MODEL_CONSISTENCY_REPORT.md`)

**Verified Data Fingerprint:** `4dabea9fa26a7cc7`  
**Models Audited:** `K-Means (k=3)`, `HDBSCAN (min_cluster_size=15, min_samples=10, eom)`, `DEC (k=3, latent_dim=4)`  
**Primary Key Alignment:** `853 / 853` unique `grid_id` rows verified 1:1 across `riau_spatial_priorities.parquet`, `kmeans_assignments.parquet`, `hdbscan_assignments.parquet`, and `dec_assignments.parquet`.

---

## 1. Post-Hoc Cluster Normalization & Activity Index Verification

[`src/deployment/model_adapter.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/model_adapter.py) never equates raw numeric `cluster_id` (`0, 1, 2, ...`) with risk. Instead, `compute_cluster_activity_index()` computes an equal-weighted mean of `log1p` + min-max normalized physical indicators (`mean_hotspot_density_km2`, `mean_fire_days`, `mean_active_years`, `mean_frp_total_density_mw_km2`), ranks core clusters dynamically, and isolates HDBSCAN `-1` as `"Density Noise / Anomaly (Unassigned)"`.

### 1.1 K-Means (`EXP-KM-BASE-K3`)
- **Logged Benchmark Metrics (`model_comparison_v2.json`):** `Silhouette = 0.544178`, `DBI = 0.714354`, `CHI = 1261.715`, `Multi-seed ARI = 1.0`, `Spatial-fold ARI = 0.972507`, `0` noise cells.

| `cluster_id` | Assigned Post-Hoc Tier | `activity_index` | Cells | Cell Share | Hotspots | Hotspot Share | Tier-1 Cells |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | Low Observed Activity | `0.000000` | `446` | `52.29%` | `470` | `3.03%` | `0` |
| `0` | Moderate / Recurrent | `0.461801` | `329` | `38.57%` | `5,331` | `34.37%` | `41` |
| `2` | High / Chronic-Intense | `1.000000` | `78` | `9.14%` | `9,709` | `62.60%` | `44` |

### 1.2 HDBSCAN (`EXP-HDB-BASE-15-10`)
- **Logged Benchmark Metrics (`model_comparison_v2.json`):** `8` core clusters (`662` cells) + `191` noise cells (`-1`, `22.39%`); Core-only `Silhouette = 0.643293`, `DBI = 0.882913`, `CHI = 1656.8601`, `80% Subsample ARI = 0.971355`, `Spatial-fold ARI = 0.949771`.

| `cluster_id` | Assigned Post-Hoc Tier | `activity_index` | Cells | Cell Share | Hotspots | Hotspot Share | Tier-1 Cells |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Zero-Detection Baseline | `0.000000` | `249` | `29.19%` | `0` | `0.00%` | `0` |
| `4` | Low Observed Activity | `0.164862` | `91` | `10.67%` | `109` | `0.70%` | `0` |
| `5` | Low Observed Activity | `0.221759` | `30` | `3.52%` | `101` | `0.65%` | `0` |
| `6` | Low Observed Activity | `0.261949` | `39` | `4.57%` | `94` | `0.61%` | `0` |
| `7` | Moderate / Recurrent | `0.309440` | `38` | `4.45%` | `179` | `1.15%` | `0` |
| `3` | Moderate / Recurrent | `0.406766` | `92` | `10.79%` | `646` | `4.17%` | `0` |
| `2` | High / Chronic-Intense | `0.546335` | `77` | `9.03%` | `1,203` | `7.76%` | `2` |
| `1` | High / Chronic-Intense | `0.621109` | `46` | `5.39%` | `916` | `5.91%` | `21` |
| `-1` | Density Noise / Anomaly (Unassigned) | `0.953517` | `191` | `22.39%` | `12,262` | `79.06%` | `62` |

Notice that HDBSCAN `-1` noise achieves the highest `activity_index` (`0.953517`) and contains `79.06%` of all observed hotspots (`12,262 / 15,510`) and `62 / 85` Tier-1 critical cells — confirming the guardrail that `-1` noise must never be labeled low risk.

### 1.3 DEC (`EXP-DEC-BASE-K3`)
- **Logged Benchmark Metrics (`model_comparison_v2.json`):** Feature `Silhouette = 0.480230`, Latent `Silhouette = 0.877686`, Feature `DBI = 0.847784`, Latent `DBI = 0.206765`, `CHI = 969.6476`, `Multi-seed ARI = 0.687657`, `Spatial-fold ARI = 0.880687`.

| `cluster_id` | Assigned Post-Hoc Tier | `activity_index` | Cells | Cell Share | Hotspots | Hotspot Share | Tier-1 Cells |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Low Observed Activity | `0.000000` | `444` | `52.05%` | `460` | `2.97%` | `0` |
| `1` | Moderate / Recurrent | `0.429177` | `240` | `28.14%` | `2,433` | `15.69%` | `8` |
| `2` | High / Chronic-Intense | `1.000000` | `169` | `19.81%` | `12,617` | `81.35%` | `77` |

---

## 2. Mode A vs. Mode B Demand Weighting & HDBSCAN Noise Policies

Baseline regional priority sum across all `853` cells is `362.633546` (`riau_spatial_priorities.parquet`). Executing [`compute_demand_weights()`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/demand_weighting.py#L68-L196) produced the exact totals below:

| Model | Evaluation Mode | `noise_policy` | Excluded Cells | Baseline Sum | Total Demand Sum | Rescale Factor |
|---|---|---|---:|---:|---:|---:|
| K-Means | Mode A — Shared Priority Baseline | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.000000` |
| K-Means | Mode B — Model-Aware Demand | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.575352` |
| HDBSCAN | Mode A — Shared Priority Baseline | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.000000` |
| HDBSCAN | Mode A — Shared Priority Baseline | `exclude_noise` | `191` | `362.633546` | `234.167381` | `1.000000` |
| HDBSCAN | Mode A — Shared Priority Baseline | `evaluate_separately` | `0` | `362.633546` | `362.633546` | `1.000000` |
| HDBSCAN | Mode B — Model-Aware Demand | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.437463` |
| HDBSCAN | Mode B — Model-Aware Demand | `exclude_noise` | `191` | `362.633546` | `362.633546` | `2.428441` |
| HDBSCAN | Mode B — Model-Aware Demand | `evaluate_separately` | `0` | `362.633546` | `362.633546` | `1.437463` |
| DEC | Mode A — Shared Priority Baseline | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.000000` |
| DEC | Mode B — Model-Aware Demand | `include_as_demand` | `0` | `362.633546` | `362.633546` | `1.516441` |

Under HDBSCAN Mode B with `include_as_demand`, noise (`-1`) receives `40.81%` of total regional demand (vs. `35.43%` in Mode A), reflecting its `0.953517` activity factor. Under `exclude_noise`, `191` noise cells are explicitly zeroed (`0.0%` share).

---

## 3. Cross-Model Deployment Consistency Verification

### 3.1 Identical Base Coordinates (`compare_across_models()` on K-Means Mode-A 10-Base MCLP Sites)

| Evaluation Mode | Model | Status | Covered Cells | Demand Covered | Tier-1 Covered | Total CAPEX (M IDR) | Annual OPEX (M IDR) | Noise Cells Covered |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Mode A | K-Means | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `121.825714` (`33.59%`) | `38 / 85` | `57,800.0` | `20,592.0` | `0` (`0.00%`) |
| Mode A | HDBSCAN | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `121.825714` (`33.59%`) | `38 / 85` | `57,800.0` | `20,592.0` | `72 / 191` (`37.70%`) |
| Mode A | DEC | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `121.825714` (`33.59%`) | `38 / 85` | `57,800.0` | `20,592.0` | `0` (`0.00%`) |
| Mode B | K-Means | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `126.055945` (`34.76%`) | `38 / 85` | `57,800.0` | `20,880.0` | `0` (`0.00%`) |
| Mode B | HDBSCAN | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `123.577871` (`34.08%`) | `38 / 85` | `57,800.0` | `21,024.0` | `72 / 191` (`37.70%`) |
| Mode B | DEC | `PARTIALLY_FEASIBLE` | `202 / 853` (`23.68%`) | `126.141563` (`34.78%`) | `38 / 85` | `57,800.0` | `21,024.0` | `0` (`0.00%`) |

### 3.2 Model-Specific MCLP Optimization (`n_bases=10`, `coverage_radius_km=35.0`, `budget=65,000M IDR`)

| Model | Mode | Status | Covered Cells | Demand Covered | Tier-1 Covered | Mean / P95 Est. Time | Total CAPEX (M IDR) | Annual OPEX (M IDR) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| K-Means | Mode A | `PARTIALLY_FEASIBLE` | `202` (`23.68%`) | `33.59%` | `38 / 85` (`44.71%`) | `92.78 / 197.20 min` | `57,800.0` | `20,592.0` |
| K-Means | Mode B | `FEASIBLE` | `202` (`23.68%`) | `34.86%` | `38 / 85` (`44.71%`) | `93.49 / 196.73 min` | `57,800.0` | `20,592.0` |
| HDBSCAN | Mode A | `PARTIALLY_FEASIBLE` | `202` (`23.68%`) | `33.59%` | `38 / 85` (`44.71%`) | `92.78 / 197.20 min` | `57,800.0` | `20,592.0` |
| HDBSCAN | Mode B | `PARTIALLY_FEASIBLE` | `201` (`23.56%`) | `34.22%` | `39 / 85` (`45.88%`) | `93.47 / 195.13 min` | `59,100.0` | `22,176.0` |
| DEC | Mode A | `PARTIALLY_FEASIBLE` | `202` (`23.68%`) | `33.59%` | `38 / 85` (`44.71%`) | `92.78 / 197.20 min` | `57,800.0` | `20,592.0` |
| DEC | Mode B | `PARTIALLY_FEASIBLE` | `198` (`23.21%`) | `34.86%` | `46 / 85` (`54.12%`) | `91.96 / 186.26 min` | `56,500.0` | `21,600.0` |

**Conclusion:** Mode A guarantees identical spatial recommendations and demand metrics across all three models (apples-to-apples baseline), whereas Mode B shifts MCLP siting toward each model's post-hoc high-activity structure — notably increasing DEC Tier-1 coverage from `38/85` (`44.71%`) to `46/85` (`54.12%`).
