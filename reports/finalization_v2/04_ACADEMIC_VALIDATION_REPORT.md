# FIREGUARD ID v2 — Phase 4 Academic Validity & Model/OR Evaluation Report

**Validation Timestamp:** `2026-12-01T08:41:28+07:00` → `2026-12-01T08:45:30+07:00`  
**Validator:** `validator_dss` (read-only verification against source modules, saved checkpoints/parquets, and independent live in-memory recomputation)  
**Authoritative Matrix:** `data/processed/clustering_matrix_scaled.parquet` (`853 × 4` locked baseline features, `0` NaNs, `config/features_baseline.yaml` `v2.0.0-baseline`)  
**Verdict:** **PASSED** (all clustering, spatial-validation, vulnerability, prioritization, and 6 MILP/MCLP formulations mathematically verified; `U-03a` caveat in `src/vulnerability/assessment.py` L252 updated in `#60`)

---

## 8.1 Unsupervised Clustering Guardrails & Methodological Validity

1. **Zero Supervised Classification Leakage:** Inspected `src/evaluation/metrics.py` (`compute_clustering_metrics`, `compute_pairwise_stability`, `compute_spatial_coherence`) and `config/features_baseline.yaml` / `config/features_extended.yaml`. All evaluation uses unsupervised internal validity indices (Silhouette, Davies-Bouldin Index, Calinski-Harabasz Index), stability (ARI, NMI), and spatial queen-neighbor concordance. No Accuracy/Precision/Recall/F1/PR-AUC metrics exist.
2. **QA & Identifier Leakage Guard:** `validate_no_leakage_columns()` blocks `grid_id`, `center_lon`, `center_lat`, `high_conf_count`, `nominal_conf_count`, `low_conf_count`, `high_conf_share`, `has_zero_detections`, `raw_cluster`, `risk_level`, `cluster_*`, `vulnerability_score`, `priority_score`, and operational IDs.
3. **Metric Comparability Caveat:**
   - **K-Means** and **DEC** partition all **853** grid cells (`0%` noise).
   - **HDBSCAN** marks **191 cells (`22.3916%`)** as noise (`-1`) and computes internal metrics solely over the **662 clustered core cells** (`exclude_noise_label=-1`). Direct raw numeric comparison of HDBSCAN's `Silhouette=0.643293` against full-853 K-Means (`0.544178`) or DEC (`0.480230`) without disclosing non-noise subset scope is explicitly prohibited and properly documented in `model_comparison.md` and `model_comparison_v2.md`.

---

## 8.2 Independent Verification of Clustering Models

### 8.2.1 Model 1 — K-Means (`src/models/kmeans_model.py`)
- **Sweep Verified (`k = 2..8`, `n_init = 30`, `max_iter = 500`, 5 seeds `[42, 101, 202, 303, 404]`):**

| `k` | Silhouette | DBI | CHI | 5-Seed Mean ARI | Spatial-Fold Mean ARI | Min Cluster Share |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.543706 | 0.807048 | 968.7602 | 1.000000 | 0.972086 | 0.315358 |
| **3 (Selected)** | **0.544178** | **0.714354** | **1261.7150** | **1.000000** | **0.972507** | **0.091442** |
| 4 | 0.524246 | 0.805993 | 1287.9740 | 0.982952 | 0.929674 | 0.057444 |
| 5 | 0.516500 | 0.819181 | 1316.8184 | 0.995779 | 0.948137 | 0.037515 |
| 6 | 0.534711 | 0.825204 | 1270.2806 | 0.999050 | 0.871176 | 0.038687 |
| 7 | 0.550538 | 0.779690 | 1234.8868 | 0.986055 | 0.970872 | 0.036342 |
| 8 | 0.551179 | 0.770737 | 1192.9841 | 0.986463 | 0.887381 | 0.003517 |

- **Independent Recomputation on `kmeans_assignments.parquet` (`853` rows):**
  - Cluster sizes: `{1: 446, 0: 329, 2: 78}` (`min_share = 78/853 = 0.091442 >= 0.05` balance eligibility threshold).
  - Recomputed Silhouette = `0.544178`, DBI = `0.714354`, CHI = `1261.715` (exact match to `kmeans_experiments.json` and `model_comparison.csv`).
  - Selection criterion (`_select_defensible_k`): balance-constrained composite (`0.20*Sil + 0.20*DBI_inv + 0.10*CHI + 0.20*SeedARI + 0.15*SpatialARI + 0.10*TestDBI_inv + 0.05*CoherenceLift + parsimony`) selects `k=3` (`k>=5` fails `min_cluster_share >= 0.05`).

### 8.2.2 Model 2 — HDBSCAN (`src/models/hdbscan_model.py`)
- **Hyperparameter Grid Verified:** `5 × 4 × 2 × 3 = 120` configurations (`min_cluster_size in [10,15,20,30,40]`, `min_samples in [3,5,10,15]`, `method in [eom,leaf]`, `eps in [0.0,0.25,0.5]`), `120/120` valid runs recorded in `reports/clustering/hdbscan_experiments.json`.
- **Selected Configuration (`min_cluster_size=15, min_samples=10, cluster_selection_method=eom, eps=0.0`):**
  - **8 clusters + 191 noise (`-1`) = `22.3916%`** (`662` clustered core cells; noise subset captures `12,262/15,510 = 79.06%` of Riau hotspots — demonstrating high-intensity chronic cells lie in sparse 4D tails and `-1` must not be interpreted as low risk).
  - **Independent Recomputation on `hdbscan_assignments.parquet` (non-noise `662` cells):** Silhouette = `0.643293`, DBI = `0.882913`, CHI = `1656.8601` (exact match).
  - **Stability:** 80% subsample mean ARI vs full = `0.971355` (min `0.965665`); 4-fold spatial ARI = `0.949771`; Queen coherence lift = `1.4778x`.

### 8.2.3 Model 3 — Deep Embedded Clustering / IDEC (`src/models/dec_model.py`)
- **Architecture & Parameter Count Verified Against `outputs/models/dec/dec_model.pt`:**
  - Symmetric MLP Autoencoder `4 -> 32 -> 16 -> 4` (encoder) and `4 -> 16 -> 32 -> 4` (decoder), ReLU hidden activations, linear latent/output, plus `3 × 4` trainable cluster centroids.
  - Exact parameter count verified via PyTorch `state_dict` load: **`1,524` total / `1,524` trainable parameters** (`encoder_params=756`, `decoder_params=756`, `cluster_centers_params=12`).
- **Training & Convergence Verified (`dec_experiments.json`):**
  - Stage 1 Pretraining: `120` epochs MSE (`initial_mse = 1.057939` → `final_mse = 0.000843`).
  - Stage 3 Finetuning (`gamma_recon = 0.1`, `lr = 0.0005`, `batch_size = 64`, `finetune_max_iter = 300`, `tol = 0.001`): converged at **epoch `200`** (`delta_label = 0.000000 < 0.001`), with `final_kl_loss = 0.047777`, `final_recon_mse = 0.019528`, `final_total_loss = 0.049730`.
- **Dual-Space Disclosure & Independent Recomputation:**
  - Feature-space (`853 × 4` scaled inputs): Silhouette = **`0.480230`**, DBI = `0.847784`, CHI = `969.6472` (matches `969.6476` JSON within float32/float64 rounding `4e-4`).
  - Latent-space (`853 × 4` learned embedding): Silhouette = **`0.877686` (`0.8777`)**, DBI = `0.206765` (explicitly separated from feature-space evaluation).
  - Multi-seed stability (5 seeds `[42, 101, 202, 303, 404]`): **Mean ARI = `0.687657` (`0.6877`)** on the latest Main Repo Run (`dec_experiments.json` / `model_comparison.csv` / `model_comparison_v2.json` at `2026-12-01T02:10:17Z`, CUDA float variance range **`0.6858–0.6877`** vs. `0.685752` in Isolated Run 1), `min ARI = 0.445143`, `feature Silhouette std = 0.010707`, `training_time_seconds = 25.8602`, `inference_time_seconds = 0.001566` (`compare_models.py` computes the rationale ARI dynamically from `dec_sel` so prose and table match 100%).
  - Spatial-fold mean ARI = `0.880687`.
- **3 Optimization Configurations Verified (`optimization_experiments`, `dec_experiments.json`):**
  1. `opt_baseline_lr5e4_bs64_g01` (`lr=5e-4, bs=64, gamma=0.1`): `200` epochs (`25.8602 s`), KL=`0.047777`, MSE=`0.019528`, Total=`0.049730`, Sil_X=`0.480230`, Sil_Z=`0.877686`.
  2. `opt_high_lr1e3_bs64_g01` (`lr=1e-3, bs=64, gamma=0.1`): `170` epochs (`17.8632 s`), KL=`0.034141`, MSE=`0.016257`, Total=`0.035767`, Sil_X=`0.502399`, Sil_Z=`0.917227`.
  3. `opt_pure_kl_lr5e4_bs32_g00` (`lr=5e-4, bs=32, gamma=0.0`): `160` epochs (`27.2932 s`), KL=`0.037203`, MSE=`1.425551` (severe reconstruction distortion when `gamma_recon=0.0`), Total=`0.037203`, Sil_X=`0.504875`, Sil_Z=`0.910094`.

---

## 8.3 Spatial Validation, Scaler Leakage Isolation & `11`-Feature Ablation (`#52`)

### 8.3.1 Leave-One-Quadrant-Out Spatial Holdout & Zero Scaler Leakage
Independently audited `data/split/spatial_fold_{NE,NW,SE,SW}_{train,test}.parquet` against `data/processed/clustering_matrix_scaled.parquet`:

| Fold | `n_train` | `n_test` | Train Mean Error (`|mean|`) | Train Std Error (`|std-1|`) | Max `|fold_scaled - full_scaled|` | K-Means Test Sil | K-Means Transfer ARI | DEC Test Sil (Feat) | DEC Transfer ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NE` | 703 | 150 | `7.58e-17` | `2.22e-16` | `0.1384` | 0.558979 | 0.967125 | 0.500045 | 0.919199 |
| `NW` | 572 | 281 | `1.18e-16` | `0.00e+00` | `0.3630` | 0.504832 | 0.929049 | 0.442728 | 0.885445 |
| `SE` | 560 | 293 | `1.02e-16` | `1.11e-16` | `0.0839` | 0.566743 | 0.993853 | 0.511153 | 0.945771 |
| `SW` | 724 | 129 | `1.28e-16` | `1.11e-16` | `0.0357` | 0.518303 | 1.000000 | 0.532989 | 0.772335 |

- **Scaler Isolation Confirmed:** Each training fold has exact zero mean and unit population std (`~1e-16`), and its scaled values differ non-trivially from the full-853 scaler (`0.0357` to `0.3630`), proving fold scalers were fitted strictly on the 3 training quadrants with zero test-quadrant leakage.
- **Generalization Gaps:** Mean `test - train` Silhouette gap = `-0.0062` (K-Means) and `-0.0135` (DEC).

### 8.3.2 Baseline (`4`-Feature) vs. Extended Environmental (`11`-Feature, `v2.1.0-extended`) Ablation
Independently loaded `config/features_extended.yaml` (`schema_version: 2.1.0-extended`, `11` zero-missingness features: 4 fire baseline + `dem_glo90_mean_m`, `dem_glo90_std_m`, `era5_dry_t2m_mean_c`, `era5_dry_soil_moisture_mean`, `era5_annual_precip_mm`, `mcd12q1_forest_share`, `mcd12q1_shrub_savanna_share`) on `data/processed/riau_grid_extended.parquet` (`853 × 125`) and recomputed K-Means (`k=3`) and HDBSCAN (`15, 10, eom`), verifying exact agreement with the `#52`-updated `reports/clustering/model_comparison_v2.json`:

| Schema | Model | Silhouette | DBI | CHI | Noise Ratio | 5-Seed ARI |
|---|---|---:|---:|---:|---:|---:|
| `baseline_4feat` (`v2.0.0-baseline`) | K-Means (`k=3`) | **0.544178** | **0.714354** | **1261.7150** | 0.00% (`0/853`) | **1.000000** |
| `extended_11feat` (`v2.1.0-extended`) | K-Means (`k=3`) | 0.221947 | 1.442759 | 242.7836 | 0.00% (`0/853`) | 0.981763 |
| `baseline_4feat` (`v2.0.0-baseline`) | HDBSCAN (`15, 10, eom`)* | **0.643293** | **0.882913** | **1656.8601** | 22.39% (`191/853`, 8 clusters) | — |
| `extended_11feat` (`v2.1.0-extended`) | HDBSCAN (`15, 10, eom`)* | 0.418439 | 0.996288 | 181.8177 | 75.15% (`641/853`, 2 clusters) | — |

- **Scientific Conclusion Verified:** Retaining the 4-feature baseline for operational fire-activity clustering is scientifically justified; adding 7 environmental covariates (`v2.1.0-extended`) degrades K-Means Silhouette (`0.5442 → 0.2219`), worsens DBI (`0.7144 → 1.4428`), and causes HDBSCAN density fragmentation (`75.15%` noise).

---

## 8.4 Post-Hoc Vulnerability Mapping & Spatial Prioritization

### 8.4.1 Vulnerability Assessment (`src/vulnerability/assessment.py`, `riau_vulnerability_profile.parquet`)
- **Post-Hoc Mapping Verified:** Cluster IDs are never treated as ordinal labels; K-Means clusters are ranked by composite multi-indicator rank across the 4 physical indicators → `{1: 'Low Observed Activity', 0: 'Moderate / Recurrent', 2: 'High / Chronic-Intense'}`.
- **Class Counts & QA Caveat (`853` cells):**
  - `Moderate / Recurrent`: **329** cells
  - `No Detections Observed (QA Caveat)`: **249** cells (100% of `has_zero_detections == True` cells isolated explicitly with caveat `"Zero VIIRS N20 detections (2021-2025); does NOT prove zero fire risk (cloud/canopy/overpass limits)."`).
  - `Low / Sporadic Observed`: **197** cells (`446 - 249 = 197`)
  - `High / Chronic-Intense`: **78** cells
- **Cross-Model Concordance:** K-Means vs. DEC post-hoc ordinal tier agreement = **`745/853` (`87.34%`)** (`108` boundary divergent cells).
- **Weight Sensitivity:** Verified in `vulnerability_summary.json` (`spearman_rho >= 0.985` across alternative weighting schemes).
- **Code Caveat Update (`#60` & Priority 5 Sync):** `src/vulnerability/assessment.py` L252 was updated in `#60` to document baseline thermal-anomaly isolation with extended environmental layers residing separately in `riau_grid_extended.parquet`, and Priority 5 (`qa_finalizer`) removed the `(GRWL, WorldPop)` parenthetical so only FIREGUARD's real sources (`ERA5-Land/ECMWF IFS`, `CHIRPS`, `MODIS`, `BIG Peatland`, `OSM`) are named.

### 8.4.2 4-Factor Spatial Prioritization (`src/prioritization/prioritizer.py`, `riau_spatial_priorities.parquet`)
- **Conceptual Separation Verified:** Combines 4 normalized `[0, 1]` factors (`balanced_operational` weights):
  1. `factor_vulnerability` (`w=0.45`): Phase 6 empirical percentile score
  2. `factor_persistence` (`w=0.25`): `active_years_count / 5.0`
  3. `factor_spatial_corridor` (`w=0.20`): Queen-neighbor mean vulnerability
  4. `factor_remoteness_proxy` (`w=0.10`): Normalized haversine distance to Pekanbaru (`0.5071°N, 101.4478°E`), accurately documented as a baseline proxy while `SRC-09` OSM roads live separately in `riau_osm_roads_grid.parquet`.
- **Priority Tiers (`853` cells):**
  - `Tier 1 (Critical Priority - Top 10%)`: **`85`** cells (`round(0.10 * 853) = 85`)
  - `Tier 2 (High Priority - Top 10-25%)`: **`128`** cells
  - `Tier 3 (Elevated Priority - Top 25-50%)`: **`213`** cells
  - `Tier 4 (Baseline Monitoring - Bottom 50%)`: **`427`** cells
- **Distinctness Check:** Spearman correlation between `vulnerability_score` and `priority_score` = `0.973754` (monotonically coupled yet distinct due to multi-year persistence, corridor spillover, and remoteness).

---

## 8.5 Mathematical & Solver Verification of All 6 MILP/MCLP Modules (`src/optimization/*.py`)

All 6 modules were verified by inspecting exact constraint matrices (`LinearConstraint`), bounds (`Bounds`), variable integrality, saved JSON/Parquet outputs, and running **live in-memory feasible + explicit infeasible HiGHS solves** (`scipy.optimize.milp`). Every module enforces `is_synthetic_scenario = True` per `config/optimization.yaml`.

| Module | File | Mathematical Formulation (Variables / Objective / Constraints) | Default Feasible Solve (HiGHS `status=0`) | Baseline Comparison / Key Output | Explicit Infeasible Test (HiGHS `status=2`, `success=False`) | `is_synthetic_scenario` |
|---|---|---|---|---|---|---|
| **M1: Base Location (MCLP)** | `base_location.py` | Binary $y_i \in \{0,1\}$ (853 cells), $x_j \in \{0,1\}$ (40 spaced candidates $\ge 25$ km). Max $\sum_i w_i y_i$ s.t. $\sum_j x_j \le p$, $y_i \le \sum_{j \in N_i} x_j$ ($d_{\text{eff}} = 1.35 \cdot d_{\text{hav}} \le 35$ km). | `p=10`: `status=0`, obj = `121.825714` (`33.59%` priority, `202/853` cells, `38/85` Tier-1). | Outperforms `top_p_greedy` (`19.95%`) & `spatial_block_uniform` (`25.36%`). | `p=5, min_coverage_fraction=0.99`: `status=2`, `success=False` (live verified). | `True` |
| **M2: Base Capacity** | `base_capacity.py` | Binary $z_{b,t} \in \{0,1\}$ ($10 \times 3$ tiers S/M/L). Max storage (`-storage + 1e-4*capex`) or min CAPEX s.t. $\sum_t z_{b,t}=1$, capacity $\ge D_b$, total CAPEX $\le 32,000$M IDR. | `CAPEX<=32,000M`: `status=0`, CAPEX = `31,800.0M` IDR, storage = `530`, capacity = `1,060.0`, mix = `1S/6M/3L`. | Floor `20,200M` IDR; uniform Small infeasible (`4` bases overloaded, `36.85` deficit). | `CAPEX=18,000M` (`<20,200M` floor) & `demand_multiplier=3.0` (`>160` max tier): both `status=2`, `success=False` (live verified). | `True` |
| **M3: Fleet & Equipment** | `fleet_equipment.py` | Integer $t_b, w_b, p_b \in \mathbb{Z}_+$, cont. $z_b, u_b, r_b \ge 0$. Min weighted unmet penalty + buffer incentive s.t. $T_{\max}=24, W_{\max}=18, P_{\max}=60$, $z_b+u_b=D_b$, capacity link, pump pairing $p_b \le 4(t_b+w_b)$, readiness floors. | `nominal_100pct`: `status=0`, obj = `-707.4659`, `24/24` trucks, `18/18` tankers, `60/60` pumps, **`100.0%` coverage** (`0.0` unmet). | Beats uniform equal-split (`90.18%`, `35.63` unmet, `+9.82 pp` gain). | `infeasible_strict_demand_50pct` (`50%` fleet, `strict_demand=True`): `status=2`, `success=False` (live verified). | `True` |
| **M4: Personnel & Shift Safety** | `personnel.py` | Integer $n_{T,b,s}, n_{W,b,s}, n_{P,b,s}, a_{T,b,s}, a_{W,b,s}, a_{P,b,s}$, cont. $z_b, u_b$ over 2 shifts/day. Enforces `4` crew/truck/shift, `2` crew/tanker/shift, $a_P \le 3 n_P$, $\ge 2$ pump specialists/base, base cap `40`, total `320`. | `nominal_320_crew`: `status=0`, obj = `-1569.3151`, `298/320` crew, **`100.0%` 24h staffed coverage**, **`safety_violations=0`**. | Beats equal-crew baseline (`82.44%`, `+17.56 pp` gain). | `total_personnel_available=15` & `full_fleet_200_crew`: both `status=2`, `success=False` (live verified). | `True` |
| **M5: Comms & Coordination** | `comms_coordination.py` | Binary $r_j, h_j, c_b$, relaxed-exact $y_i$, continuous single-commodity flow $f_{uv} \ge 0$ (`55` km coverage proxy, `110` km backbone link proxy, `max_relays=8`). Enforces 1 hub, flow activation, flow conservation, and component-hub cuts. | `default_k8`: `status=0`, obj = `-284.8569`, `8` relays, **`10/10` (`100.0%`) bases**, `484/853` zones (`64.77%` priority, `60/85` Tier-1), `is_backbone_connected=True`. | Beats naive top-8 base co-location (`80.0%` bases, `62.83%` priority, `5` disconnected components). | `max_relays=2` (all bases required) & `strict_55km_single_component`: both `status=2`, `success=False` (live verified). | `True` |
| **M6: Integrated Budget Pareto** | `budget_operational.py` | Binary $t_{b,k}, r_j$, integer $tr_b, tk_b, pu_b, pe_b$, cont. $d_{served,b}$, exact $y_{rapid,i}$. Joint CAPEX + OPEX across `[15B, 25B, 35B, 50B, 65B]` IDR s.t. budget, global fleet/crew/relay caps, tier/fleet capacity, safety crew ratios, comms coverage. | All 5 budgets `status=0`: `15B`→`43.98%`, `25B`→`63.42%`, `35B`→`78.87%` (obj `-310.676`), `50B`→`92.66%`, `65B`→`100.00%` (`61,862M` used). | Beats greedy sequential baseline (`16.55%`..`60.09%` across `15B..65B`). | `budget=2,000M` (`min_active_bases=1`) & `budget=15,000M` (`require_all_bases=True`): both `status=2`, `success=False` (live verified). | `True` |

---

## 8.6 Sanity Checks & Academic Findings Summary

1. **Mathematical & Artifact Consistency:** All recomputed clustering metrics (`K-Means`, `HDBSCAN`, `DEC`), `1,524`-parameter PyTorch architecture, spatial fold isolation checks (`NE/NW/SE/SW`), `11`-feature `v2.1.0-extended` ablation (`Sil=0.221947`, `DBI=1.442759`, HDBSCAN noise `75.15%`), post-hoc vulnerability counts (`329/249/197/78`), prioritization counts (`85` Tier-1), and all 6 MILP/MCLP HiGHS optimal/infeasible solves match saved reports and parquets cleanly.
2. **Re-Verification Note (`#60`):** `src/vulnerability/assessment.py` L252 was updated from `"Without local ERA5-Land/MODIS/peatland rasters..."` to `"Baseline Thermal-Activity Isolation..."` (`#60`), leaving zero blocking academic defects.
