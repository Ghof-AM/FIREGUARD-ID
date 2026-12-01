# FIREGUARD ID v3 — 3D Strategic Deployment Methodology

**Backend Modules:** `src/deployment/` (`model_adapter.py`, `demand_weighting.py`, `site_evaluator.py`, `coverage_engine.py`, `budget_engine.py`, `comparison_engine.py`, `scenario_manager.py`) & `src/optimization/` (`common.py`, `base_location.py`, `base_capacity.py`, `fleet_equipment.py`, `personnel.py`, `comms_coordination.py`)

---

## 1. Dual Demand-Weighting Paradigms (Mode A vs. Mode B)

Because FIREGUARD ID compares three structurally distinct unsupervised clustering algorithms—**K-Means (`k=3`)**, **HDBSCAN (`8` core clusters + `191` noise `-1` cells)**, and **DEC (`k=3`)**—the simulator enforces a strict methodological separation between **Mode A** and **Mode B** in [demand_weighting.py](../src/deployment/demand_weighting.py).

### 1.1 Mode A — Shared Priority Baseline (`EVALUATION_MODES[0]`)
Mode A holds cell-level demand constant across all models using the Phase 7 composite `priority_score` from `data/processed/riau_spatial_priorities.parquet` (`sum = 362.633546` across `853` cells):

$$w_i^{(A)} = \begin{cases} 0.0, & \text{if } \text{model} = \text{HDBSCAN} \land c_i = -1 \land \text{noise\_policy} = \text{exclude\_noise} \\ \text{priority\_score}_i, & \text{otherwise} \end{cases}$$

**Purpose:** Enables an apples-to-apples strategic benchmark where differences across K-Means, HDBSCAN, and DEC reflect *how each segmentation partitions covered vs. uncovered risk* rather than changing the optimization target.

### 1.2 Mode B — Model-Aware Demand (`EVALUATION_MODES[1]`)
Mode B incorporates each model's post-hoc cluster activity profile **without ever using raw `cluster_id` integers as ordinal weights** ([model_adapter.py](../src/deployment/model_adapter.py)):

1. **Post-Hoc Cluster Activity Index ($A_c \in [0, 1]$):**  
   Computed from `reports/vulnerability/cluster_profiles.csv` over four equal-weighted physical indicators ($J = 4$, weight $0.25$ each):
   - `mean_hotspot_density_km2`
   - `mean_fire_days`
   - `mean_active_years`
   - `mean_frp_total_density_mw_km2`

   For each indicator $j$ and cluster $c$ in the selected model:

   $$u_{c,j} = \ln(1 + \max(x_{c,j}, 0)), \qquad \tilde{u}_{c,j} = \frac{u_{c,j} - \min_{c'} u_{c',j}}{\max(\max_{c'} u_{c',j} - \min_{c'} u_{c',j},\, 10^{-12})}$$

   *(If $\max - \min \le 10^{-12}$, $\tilde{u}_{c,j} = 0$.)*

   $$A_c = \frac{1}{4} \sum_{j=1}^{4} \tilde{u}_{c,j}$$

2. **50/50 Blend with Baseline Priority:**  
   Let $\bar{p} = \frac{1}{N} \sum_{i=1}^{N} \text{priority\_score}_i$ be the regional mean baseline priority (`0.425127` across 853 cells). Each cell $i$ assigned to cluster $c(i)$ receives a raw blended weight:

   $$w_i^{\text{raw}} = \begin{cases} 0.0, & \text{if excluded by HDBSCAN noise policy} \\ 0.50 \cdot \text{priority\_score}_i + 0.50 \cdot A_{c(i)} \cdot \bar{p}, & \text{otherwise} \end{cases}$$

3. **Total-Demand Conservation Rescaling:**  
   Let $P_{\text{base}} = \sum_{i=1}^{N} \text{priority\_score}_i$ and $S_{+} = \sum_{i: \neg \text{excluded}_i \land w_i^{\text{raw}} > 0} w_i^{\text{raw}}$. Positive weights are rescaled by $k = P_{\text{base}} / S_{+}$ (when $S_{+} > 0$ and $P_{\text{base}} > 0$):

   $$w_i^{(B)} = \begin{cases} 0.0, & \text{if excluded} \\ k \cdot w_i^{\text{raw}}, & \text{otherwise} \end{cases}$$

   Consequently, $\sum_i w_i^{(B)} = P_{\text{base}}$ (`362.633546`), preserving strict comparability of base capacity tiers, fleet demand capacities, and CAPEX budgets between Mode A and Mode B.

---

## 2. HDBSCAN Noise (`-1`) Treatment

In FIREGUARD ID, HDBSCAN (`min_cluster_size=15`, `min_samples=10`, `eom`) assigns `191/853` grid cells (`22.39%` of cells, accounting for **`12,262` of `15,510` hotspots = `79.06%`**) to label `-1` (`Noise (-1) — Isolated Low-Density / Extreme Anomaly`). Because `-1` captures extreme high-FRP/sparse outliers rather than low fire risk, Page P12 exposes three explicit `NOISE_POLICIES`:

1. **`include_as_demand` (Default):** Noise `-1` cells retain their full Mode A or Mode B demand weights inside the MCLP objective and resource allocation.
2. **`exclude_noise`:** Noise `-1` cells are forced to `demand_weight = 0.0` (excluded prior to Mode B rescaling) and flagged `excluded_from_objective = True`, isolating core dense-cluster coverage.
3. **`evaluate_separately`:** Noise `-1` cells remain active in demand while `regional_summary` and `cluster_coverage_df` report separate metrics for noise vs. non-noise cells (`noise_cells`, `noise_covered_cells`, `noise_coverage_pct`, `noise_total_demand`, `noise_covered_demand`, `non_noise_coverage_pct`).

---

## 3. Spatial Distance, Coverage & Travel-Time Proxy

All spatial travel calculations execute exclusively in Python via `src.optimization.common.compute_travel_matrix()` (`Zero-Math-in-JS` policy):

1. **WGS84 Geodesic Distance ($d_{ij}^{\text{geo}}$):** Spherical Haversine distance (`R = 6,371.0088 km`, `src/geospatial/geometry.py`) between each grid cell's land-representative point `(land_rep_lat, land_rep_lon)` and each valid base `(latitude, longitude)`.
2. **Effective Road-Distance Proxy ($d_{ij}^{\text{eff}}$):**

   $$d_{ij}^{\text{eff}} = d_{ij}^{\text{geo}} \times \delta, \qquad \delta = \text{detour\_factor} \ge 1.0 \quad (\text{YAML default: } 1.35)$$

3. **Estimated Response Time ($t_{ij}$):**

   $$t_{ij} = \frac{d_{ij}^{\text{eff}}}{v} \times 60.0 \text{ min}, \qquad v = \text{avg\_response\_speed\_kmh} > 0 \quad (\text{YAML default: } 45.0 \text{ km/h})$$

4. **Dual Coverage & Overlap Criteria:** Cell $i$ is covered by base $j$ iff **both**:
   - $d_{ij}^{\text{eff}} \le R_{\text{cov}}$ (`coverage_radius_km`, default `35.0 km`), and
   - $t_{ij} \le T_{\max}$ (`response_time_threshold_min`, default `60.0 min`).

   Cells covered by $\ge 2$ valid bases are marked `is_overlapping_coverage = True`. Every cell is assigned to its minimum-effective-distance valid base (`argmin_j d_{ij}^{\text{eff}}`) for nearest-base demand aggregation ($D_b$).

---

## 4. MCLP & Modules 2–6 MILP Integration (`scipy.optimize.milp` HiGHS)

Page P12 integrates all six Phase 8 Operations Research modules using exact Mixed-Integer Linear Programming via HiGHS (`scipy.optimize.milp`):

1. **Module 1 — Maximal Covering Location Problem (MCLP, [base_location.py](../src/optimization/base_location.py)):**  
   When **Run MILP Opt** is invoked (`recommend_optimal_sites()`), `select_candidate_sites()` selects the top `n_candidates = 40` well-spaced (`>= 25.0 km`) grid cells ranked by the active `demand_weights`. HiGHS solves:
   - Maximize $\sum_i w_i y_i$ subject to $\sum_j x_j \le p$ (`n_bases`) and $y_i \le \sum_{j: d_{ij}^{\text{eff}} \le R_{\text{cov}}} x_j$ for binary $x_j, y_i \in \{0, 1\}$.
   - Emits `OPT_01..OPT_p` (`OPTIMIZED_HYPOTHETICAL_SITE`).

2. **Module 2 — Base Capacity & Infrastructure ([base_capacity.py](../src/optimization/base_capacity.py), [budget_engine.py](../src/deployment/budget_engine.py)):**  
   Assigns each valid base to `small` (`max_demand=40.0`, `CAPEX=1,500M IDR`, `20` storage units), `medium` (`90.0`, `2,800M`, `45`), or `large` (`160.0`, `4,500M`, `80`). Under `capacity_tier="auto"`, HiGHS solves `min_capex` (`solve_base_capacity`); if the budget limit is tight, `budget_engine.py` runs an unconstrained retry to separate budget insufficiency from physical tier-demand overload (`capacity_shortfall`).

3. **Module 3 — Fleet & Equipment Allocation ([fleet_equipment.py](../src/optimization/fleet_equipment.py)):**  
   Allocates integer fire trucks ($c_T = 6.0$), water tankers ($c_W = 8.0$), and portable pumps ($c_P = 2.5$) within global inventory bounds (`24` trucks, `18` tankers, `60` pumps by default), minimizing priority-weighted unmet demand ($1000(1+w_b)u_b$), rewarding up to $40\%$ buffer capacity, and enforcing pump-to-vehicle pairing ($p_b \le 4(t_b + w_b)$) plus readiness minimums (including extra portable pumps on high-FRP bases when inventory allows).

4. **Module 4 — Personnel & Shift Safety ([personnel.py](../src/optimization/personnel.py)):**  
   Schedules certified crews across `shifts_per_day = 2` within `total_personnel_available = 320` and `max_crew_per_base = 40`, enforcing hard safety ratios (`4` crew/truck/shift, `2` crew/tanker/shift, `>= 2` pump specialists/base, `<= 3` pumps/specialist/shift) and running `verify_safety_compliance()` so unsafe configurations are rejected (`safety_violations == 0`).

5. **Module 5 — Communications & Coordination Relays ([comms_coordination.py](../src/optimization/comms_coordination.py)):**  
   Positions up to `max_relays` (`8` default) repeater nodes and 1 coordination hub (tie-broken toward Pekanbaru) using single-commodity flow constraints (`relay_coverage_radius_km = 55.0 km`, directional backhaul link radius `110.0 km`). If strict 100% base comms coverage is infeasible, `budget_engine.py` performs a soft-coverage solve to quantify partial reach and sets `PARTIALLY_FEASIBLE`.

6. **Module 6 — Cost Accounting & Feasibility Gate ([budget_engine.py](../src/deployment/budget_engine.py)):**  
   Computes exact synthetic costs:
   - `Total CAPEX` = `Base CAPEX + Fleet CAPEX (850M/truck, 650M/tanker, 45M/pump) + Comms CAPEX (350M/relay)`
   - `Annual OPEX` = `Total Assigned Crew × 72M IDR/yr`
   - Compares `Total CAPEX` (or `CAPEX + Annual OPEX` when `include_opex_in_budget=True`) against `budget_limit_million_idr` to classify scenarios deterministically as `FEASIBLE`, `PARTIALLY_FEASIBLE`, `INFEASIBLE`, `INVALID_INPUT`, or `NOT_EVALUATED`.

---

## 5. Ten Academic & Operational Guardrails (Phase 10)

FIREGUARD ID v3 enforces ten explicit methodological guardrails across backend validation and UI disclosures:

1. **Hotspots $\ne$ Unique Fire Incidents:** The `15,510` VIIRS NOAA-20 detections (`SRC-01`) are satellite thermal anomalies across swaths and days, not verified ground incident counts.
2. **Zero Detections $\ne$ Zero Fire Risk:** The `249/853` zero-detection cells carry explicit `qa_interpretation_caveat` metadata reflecting cloud cover, canopy masking, and overpass timing gaps.
3. **Unsupervised Clustering $\ne$ Supervised Classification:** K-Means, HDBSCAN, and DEC are evaluated via internal validity, multi-seed ARI, and spatial-block generalization—never supervised Accuracy, Precision, Recall, or F1.
4. **Cluster ID $\ne$ Risk Rank:** Raw cluster indices (`0, 1, 2...`) carry no intrinsic severity order; `model_adapter.py` derives post-hoc ranks dynamically from multi-indicator profiles.
5. **HDBSCAN Noise (`-1`) $\ne$ Low Risk:** The `191` noise cells account for `79.06%` of Riau's observed hotspots and are explicitly isolated and configurable rather than silently dropped as benign.
6. **Mode A vs. Mode B Separation:** Mode A preserves an unaltered `priority_score` baseline for fair model comparison; Mode B applies a transparent, total-demand-conserving post-hoc `log1p`+min-max 50/50 blend without modifying underlying cluster labels.
7. **Distance/Time & Radio Are Geometric Proxies:** Every travel estimate carries the **`ESTIMATED RESPONSE TIME`** proxy label (`haversine_km * 1.35 / 45.0 km/h`), and Module 5 radio links represent an isotropic `55 km` LOS proxy rather than RF propagation physics.
8. **Synthetic Operational Inventory (`SRC-10`):** All capacities, vehicle counts, crew limits, relay counts, and IDR costs carry `is_synthetic_scenario=True` and the **`SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED`** banner.
9. **No Fabricated 3D Terrain:** Continuous 3D web terrain tiles are explicitly reported as **`TERRAIN_ELEVATION_UNAVAILABLE`**; 3D heights distinguish **`ANALYTICAL_EXTRUSION`** from **`ZONAL_CELL_MEAN_ELEVATION_M`**.
10. **No Assumed Ground Construction Feasibility:** Coordinates inside Riau default to **`SITE_FEASIBILITY_UNKNOWN`** (or `LOW_LAND_FRACTION_CHECK` / `OUT_OF_BOUNDARY`) because local geotechnical, zoning, and land-tenure surveys are unavailable; all computation executes deterministically in Python (`Zero-Math-in-JS`).
