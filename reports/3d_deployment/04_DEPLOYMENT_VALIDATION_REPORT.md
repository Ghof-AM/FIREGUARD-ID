# FIREGUARD ID v3 — Deployment Validation Report (`04_DEPLOYMENT_VALIDATION_REPORT.md`)

**Validation Scope:** Site feasibility, geodesic/detour response-time coverage, Phase 8 MILP resource/budget integration (`Modules 1–6`), trade-off sweep, edge cases, and JSON export strictness (`src/deployment/`).  
**Scenario Nature:** `SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED` (`is_synthetic_scenario=True`).

---

## 1. Default YAML Parameter & Baseline Scenario Verification

[`build_default_parameters(bundle.opt_cfg)`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/schemas.py#L138-L161) loads all simulation defaults directly from [`config/optimization.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/optimization.yaml):
- `n_bases=10`, `coverage_radius_km=35.0`, `response_time_threshold_min=60.0`, `detour_factor=1.35`, `avg_response_speed_kmh=45.0`
- `budget_limit_million_idr=65000.0`, `include_opex_in_budget=False`, `capacity_tier="auto"`
- `available_fire_trucks=24`, `available_water_tankers=18`, `available_portable_pumps=60`, `total_personnel_available=320`, `max_relays=8`

Evaluating the default 10-base K-Means Mode-A MCLP recommendation yields:
- **Feasibility Status:** `PARTIALLY_FEASIBLE` (exact notice: `"Certified shift staffing leaves 9.66 priority demand unstaffed."`). Under `K-Means | Mode B`, the redistributed demand yields `FEASIBLE` (`0` violations).
- **Coverage & Proxy Response:** `202 / 853` cells (`23.68%`), `33.59%` demand covered, `38 / 85` Tier-1 critical cells (`44.71%`), regional nearest-base `mean_response_time_min = 92.78 min`, `p95 = 197.20 min`, `max = 250.73 min`.
- **Resource & Cost Allocation (Synthetic):** `24` trucks, `18` tankers, `60` portable pumps, `286` crew assigned, `8` comms relays covering `10 / 10` bases; Base CAPEX `20,200.0M IDR` + Fleet CAPEX `34,800.0M IDR` + Comms CAPEX `2,800.0M IDR` = **`57,800.0M IDR`** total CAPEX (`88.92%` of `65,000.0M` limit), plus Annual OPEX **`20,592.0M IDR/yr`**.

---

## 2. Edge-Case & Constraint Validation Matrix (Executed)

Every boundary, coordinate, capacity, fleet, personnel, communications, and budget edge case was executed directly against [`evaluate_scenario()`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/scenario_manager.py#L184-L279):

| Test Case | Input Condition | Observed Status | Exact Observed Output / Violation |
|---|---|---|---|
| Zero Bases | `base_sites=[]` | `NOT_EVALUATED` | `0/0` bases, `0` covered cells, `0.0M` CAPEX; `"No active base sites provided..."` |
| Invalid Coordinates | `lat=NaN, lon=101.4` | `INVALID_INPUT` | Rejected (`BAD_1 (INVALID_COORDS)`) |
| Out-of-Boundary (Unconfirmed) | `(5.0, 95.0)`, `confirm_out_of_boundary_sites=False` | `INVALID_INPUT` | Rejected (`OOB_1 (OUT_OF_BOUNDARY)`) |
| Out-of-Boundary (Confirmed) | `(5.0, 95.0)`, `confirm_out_of_boundary_sites=True` | `INFEASIBLE` | `in_riau_boundary=False`, `is_valid_for_eval=True`, `site_feasibility_flag='OUT_OF_BOUNDARY'` |
| Overlapping Bases (`< 2.0 km`) | `(0.5071, 101.4478)` & `(0.5100, 101.4500)` | Validated with warning | `min_inter_base_km = 0.4048 km`, `overlap_warning = True`, `SITE_FEASIBILITY_UNKNOWN` |
| Fixed Tier Overload | 10 MCLP bases with `capacity_tier="small"` | `INFEASIBLE` | `4` bases overloaded (`OPT_02, OPT_04, OPT_06, OPT_09`), shortfall `36.85` + `9.66` unstaffed |
| Zero Budget | 10 MCLP bases with `budget_limit_million_idr=0.0` | `INFEASIBLE` | Min base CAPEX `20,200.00M > 0.00M`; Total CAPEX `57,800.00M > 0.00M` |
| Zero Comms Relays | 10 MCLP bases with `max_relays=0` | `PARTIALLY_FEASIBLE` | `0/10` comms bases covered (`Comms relay budget max_relays=0`) + `9.66` unstaffed |
| Include OPEX in Budget | 10 MCLP bases, `include_opex_in_budget=True`, limit `65,000M` | `INFEASIBLE` | Evaluated cost `78,392.00M IDR` exceeds `65,000.00M IDR` by `13,392.00M IDR` |
| Strict JSON Export | `export_scenario_bundle()` + `json.dumps(..., allow_nan=False)` | Valid (`73,660` B) | Zero `NaN`/`Infinity` values across all 18 top-level JSON keys |

---

## 3. Base-Count & Budget Trade-Off Sweep Verification

Executed [`run_budget_and_count_tradeoff(bundle, params, p_values=[5, 8, 10])`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/comparison_engine.py#L132-L184) across low (`15,000M`), medium (`35,000M`), and high (`65,000M`) IDR budgets:

| Target Bases (`p`) | Budget Limit (M IDR) | MCLP Solved | Feasibility Status | Cell Coverage | Demand Coverage | Total CAPEX (M IDR) | Annual OPEX (M IDR) |
|---:|---:|:---:|---|---:|---:|---:|---:|
| `5` | `15,000.0` | `True` | `INFEASIBLE` | `11.96%` | `17.75%` | `55,000.0` | `14,400.0` |
| `5` | `35,000.0` | `True` | `INFEASIBLE` | `11.96%` | `17.75%` | `55,000.0` | `14,400.0` |
| `5` | `65,000.0` | `True` | `PARTIALLY_FEASIBLE` | `11.96%` | `17.75%` | `55,000.0` | `14,400.0` |
| `8` | `15,000.0` | `True` | `INFEASIBLE` | `18.76%` | `27.43%` | `54,800.0` | `19,152.0` |
| `8` | `35,000.0` | `True` | `INFEASIBLE` | `18.76%` | `27.43%` | `54,800.0` | `19,152.0` |
| `8` | `65,000.0` | `True` | `PARTIALLY_FEASIBLE` | `18.76%` | `27.43%` | `54,800.0` | `19,152.0` |
| `10` | `15,000.0` | `True` | `INFEASIBLE` | `23.68%` | `33.59%` | `57,800.0` | `20,592.0` |
| `10` | `35,000.0` | `True` | `INFEASIBLE` | `23.68%` | `33.59%` | `57,800.0` | `20,592.0` |
| `10` | `65,000.0` | `True` | `PARTIALLY_FEASIBLE` | `23.68%` | `33.59%` | `57,800.0` | `20,592.0` |

Note that `p=5` has slightly higher total CAPEX (`55,000.0M`) than `p=8` (`54,800.0M`) because all `24` trucks / `18` tankers / `60` pumps (`34,800M` fleet CAPEX) are still deployed while `5` larger-capacity bases (`17,400M` base CAPEX) absorb concentrated nearest-base demand.
