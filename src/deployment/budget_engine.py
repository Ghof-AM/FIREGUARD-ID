"""
Budget & Resource Feasibility Engine (`src/deployment/budget_engine.py`).

Integrates directly with FIREGUARD ID Phase 8 MILP optimization modules:
- Module 2 (`src.optimization.base_capacity.solve_base_capacity`)
- Module 3 (`src.optimization.fleet_equipment.solve_fleet_milp`)
- Module 4 (`src.optimization.personnel.solve_personnel_milp`)
- Module 5 (`src.optimization.comms_coordination.run_comms_optimization`)
- Module 6 unit cost schema (`bundle.opt_cfg["module6_budget"]`)

All operational inventories, capacities, and IDR costs carry
`is_synthetic_scenario=True` (`SRC-10` unavailable locally).
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from src.deployment.schemas import DeploymentDataBundle, DeploymentParameters
from src.optimization.base_capacity import TIER_ORDER, solve_base_capacity
from src.optimization.comms_coordination import run_comms_optimization
from src.optimization.fleet_equipment import solve_fleet_milp
from src.optimization.personnel import solve_personnel_milp

SYNTHETIC_BANNER = "SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED"
_COMMS_CACHE: dict[str, dict[str, Any]] = {}
_COMMS_CACHE_MAX_ENTRIES = 64

BASE_SUMMARY_COLUMNS: list[str] = [
    "base_id",
    "name",
    "site_category",
    "latitude",
    "longitude",
    "nearest_grid_id",
    "in_riau_boundary",
    "site_feasibility_flag",
    "assigned_demand_nearest",
    "assigned_cells_nearest",
    "covered_cells",
    "covered_demand",
    "tier1_cells_covered",
    "overlapping_cells",
    "mean_response_time_min",
    "max_response_time_min",
    "dominant_cluster_in_coverage",
    "selected_tier",
    "tier_max_demand",
    "capacity_headroom",
    "capacity_shortfall",
    "utilization_pct",
    "storage_units",
    "base_capex_million_idr",
    "trucks",
    "tankers",
    "pumps",
    "fleet_deployed_capacity",
    "fleet_unmet_demand",
    "fleet_capex_million_idr",
    "total_crew_assigned",
    "truck_crew_total",
    "tanker_crew_total",
    "pump_specialists_total",
    "staffed_covered_demand",
    "unstaffed_demand",
    "annual_opex_million_idr",
    "is_comms_covered",
    "nearest_relay_haversine_km",
    "total_base_capex_million_idr",
    "total_base_cost_incl_opex_million_idr",
    "is_synthetic_scenario",
]


def _make_patched_opt_cfg(bundle: DeploymentDataBundle, params: DeploymentParameters) -> dict[str, Any]:
    """Creates a deep copy of `bundle.opt_cfg` patched with scenario parameters."""
    cfg = copy.deepcopy(bundle.opt_cfg)
    cfg["distance_model"]["road_detour_factor"] = float(params.detour_factor)
    cfg["distance_model"]["avg_response_speed_kmh"] = float(params.avg_response_speed_kmh)
    cfg["distance_model"]["coverage_radius_km"] = float(params.coverage_radius_km)
    cfg["distance_model"]["max_response_time_min"] = float(params.response_time_threshold_min)

    cfg["module2_capacity"]["total_capex_limit_million_idr"] = float(params.budget_limit_million_idr)

    cfg["module3_fleet"]["available_fire_trucks"] = int(params.available_fire_trucks)
    cfg["module3_fleet"]["available_water_tankers"] = int(params.available_water_tankers)
    cfg["module3_fleet"]["available_portable_pumps"] = int(params.available_portable_pumps)

    cfg["module4_personnel"]["total_personnel_available"] = int(params.total_personnel_available)
    cfg["module5_comms"]["max_relays"] = int(params.max_relays)
    return cfg


def _build_zero_budget_summary(
    params: DeploymentParameters,
    n_input_bases: int,
    n_valid_bases: int,
    n_invalid_bases: int,
    feasibility_status: str,
) -> dict[str, Any]:
    return {
        "feasibility_status": feasibility_status,
        "n_input_bases": int(n_input_bases),
        "n_valid_bases": int(n_valid_bases),
        "n_invalid_bases": int(n_invalid_bases),
        "capacity_tier_mode": params.capacity_tier,
        "capacity_milp_success": False,
        "capacity_shortfall_bases": 0,
        "total_capacity_shortfall": 0.0,
        "total_storage_units": 0,
        "fleet_milp_success": False,
        "trucks_assigned": 0,
        "tankers_assigned": 0,
        "pumps_assigned": 0,
        "fleet_unmet_demand": 0.0,
        "personnel_milp_success": False,
        "total_personnel_assigned": 0,
        "personnel_safety_violations": 0,
        "personnel_unstaffed_demand": 0.0,
        "comms_milp_success": False,
        "n_relays_deployed": 0,
        "comms_bases_covered": 0,
        "comms_is_backbone_connected": False,
        "comms_hub_relay_id": None,
        "base_capex_million_idr": 0.0,
        "fleet_capex_million_idr": 0.0,
        "comms_capex_million_idr": 0.0,
        "total_capex_million_idr": 0.0,
        "annual_opex_million_idr": 0.0,
        "total_cost_incl_opex_million_idr": 0.0,
        "evaluated_cost_million_idr": 0.0,
        "total_scenario_cost_million_idr": 0.0,
        "budget_limit_million_idr": round(float(params.budget_limit_million_idr), 2),
        "include_opex_in_budget": bool(params.include_opex_in_budget),
        "budget_remaining_million_idr": round(float(params.budget_limit_million_idr), 2),
        "budget_utilization_pct": 0.0,
        "within_budget_limit": True,
        "is_synthetic_scenario": True,
        "synthetic_banner": SYNTHETIC_BANNER,
    }


def _prepare_opt_bases_df(
    bundle: DeploymentDataBundle,
    base_cov_df: pd.DataFrame,
    demand_weights: pd.Series | None = None,
) -> pd.DataFrame:
    """Enriches `base_coverage_df` with grid attributes required by M2-M5 solvers."""
    df = base_cov_df.copy().reset_index(drop=True)
    if "nearest_grid_id" in df.columns and "grid_id" not in df.columns:
        df["grid_id"] = df["nearest_grid_id"].astype(str)
    elif "grid_id" not in df.columns:
        df["grid_id"] = df["base_id"].astype(str)

    if "assigned_priority_demand" not in df.columns:
        if "assigned_demand_nearest" in df.columns:
            df["assigned_priority_demand"] = df["assigned_demand_nearest"].astype(float)
        else:
            df["assigned_priority_demand"] = 0.0

    if "land_rep_lat" not in df.columns:
        df["land_rep_lat"] = df["latitude"].astype(float)
    if "land_rep_lon" not in df.columns:
        df["land_rep_lon"] = df["longitude"].astype(float)

    grid_lookup = bundle.grid_df[["grid_id", "priority_score", "priority_class", "frp_total_density_mw_km2"]].copy()
    if demand_weights is not None and len(demand_weights) == len(bundle.grid_df):
        grid_lookup["active_demand_weight"] = pd.Series(demand_weights).to_numpy(dtype=float)
    else:
        grid_lookup["active_demand_weight"] = grid_lookup["priority_score"].astype(float)

    grid_lookup = grid_lookup.rename(
        columns={
            "grid_id": "_lookup_gid",
            "priority_score": "_grid_priority_score",
            "priority_class": "_grid_priority_class",
            "frp_total_density_mw_km2": "_grid_frp",
        }
    )
    df = df.merge(
        grid_lookup,
        left_on="grid_id",
        right_on="_lookup_gid",
        how="left",
    ).drop(columns=["_lookup_gid"], errors="ignore")

    fallback_prio = df["priority_score"] if "priority_score" in df.columns else pd.Series(0.5, index=df.index)
    fallback_frp = df["frp_total_density_mw_km2"] if "frp_total_density_mw_km2" in df.columns else pd.Series(0.0, index=df.index)
    df["priority_score"] = df["active_demand_weight"].fillna(df["_grid_priority_score"]).fillna(fallback_prio).fillna(0.5).astype(float)
    df["frp_total_density_mw_km2"] = df["_grid_frp"].fillna(fallback_frp).fillna(0.0).astype(float)
    df["priority_class"] = df["_grid_priority_class"].fillna("Custom Base Site").astype(str)
    df = df.drop(columns=["_grid_priority_score", "_grid_priority_class", "_grid_frp", "active_demand_weight"], errors="ignore")
    df["is_synthetic_scenario"] = True
    return df


def _allocate_capacity(
    bases_for_opt: pd.DataFrame,
    tiers_cfg: dict[str, dict[str, float]],
    params: DeploymentParameters,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """
    Allocates capacity tiers using Module 2 MILP when `capacity_tier == "auto"`,
    or deterministic tier lookup when fixed (`small`/`medium`/`large`).
    """
    violations: list[str] = []
    demands = bases_for_opt["assigned_priority_demand"].to_numpy(dtype=float)
    n_b = len(bases_for_opt)

    if params.capacity_tier == "auto":
        cap_res = solve_base_capacity(
            bases_df=bases_for_opt,
            tiers_cfg=tiers_cfg,
            capex_limit_million_idr=float(params.budget_limit_million_idr),
            objective_mode="min_capex",
        )
        milp_success_within_budget = bool(cap_res["success"])
        if cap_res["success"] and cap_res["plan_df"] is not None:
            plan_df = cap_res["plan_df"].copy()
            plan_df["capacity_shortfall"] = np.round(np.maximum(0.0, demands - plan_df["tier_max_demand"].to_numpy(dtype=float)), 4)
            return plan_df, {"capacity_milp_success": True, "unconstrained_milp_used": False}, violations

        # Retry unconstrained CAPEX to separate budget shortfall from physical tier-demand overload
        unconstrained_res = solve_base_capacity(
            bases_df=bases_for_opt,
            tiers_cfg=tiers_cfg,
            capex_limit_million_idr=1e12,
            objective_mode="min_capex",
        )
        if unconstrained_res["success"] and unconstrained_res["plan_df"] is not None:
            plan_df = unconstrained_res["plan_df"].copy()
            plan_df["capacity_shortfall"] = np.round(np.maximum(0.0, demands - plan_df["tier_max_demand"].to_numpy(dtype=float)), 4)
            min_capex = float(unconstrained_res["metrics"]["total_capex_million_idr"])
            violations.append(
                f"Module 2 base capacity minimum CAPEX ({min_capex:,.2f}M IDR) exceeds budget limit "
                f"({params.budget_limit_million_idr:,.2f}M IDR)."
            )
            return plan_df, {"capacity_milp_success": milp_success_within_budget, "unconstrained_milp_used": True}, violations

        # Even unconstrained MILP failed because some base exceeds largest tier max_demand
        sorted_tiers = sorted(
            [(t, float(tiers_cfg[t]["max_demand"]), float(tiers_cfg[t]["capex_million_idr"]), int(tiers_cfg[t]["storage_units"])) for t in TIER_ORDER],
            key=lambda x: x[1],
        )
        chosen_tiers: list[str] = []
        chosen_max: list[float] = []
        chosen_capex: list[float] = []
        chosen_storage: list[int] = []
        for d in demands:
            picked = sorted_tiers[-1]
            for cand in sorted_tiers:
                if cand[1] >= d - 1e-9:
                    picked = cand
                    break
            chosen_tiers.append(picked[0])
            chosen_max.append(picked[1])
            chosen_capex.append(picked[2])
            chosen_storage.append(picked[3])

        max_arr = np.array(chosen_max, dtype=float)
        shortfalls = np.maximum(0.0, demands - max_arr)
        plan_df = bases_for_opt.copy().reset_index(drop=True)
        plan_df["effective_demand"] = np.round(demands, 4)
        plan_df["selected_tier"] = chosen_tiers
        plan_df["tier_max_demand"] = max_arr
        plan_df["capacity_headroom"] = np.round(max_arr - demands, 4)
        plan_df["capacity_shortfall"] = np.round(shortfalls, 4)
        plan_df["utilization_pct"] = np.round(100.0 * demands / np.maximum(max_arr, 1e-9), 2)
        plan_df["capex_million_idr"] = np.array(chosen_capex, dtype=float)
        plan_df["storage_units"] = np.array(chosen_storage, dtype=int)
        plan_df["is_synthetic_scenario"] = True

        overloaded_ids = plan_df.loc[plan_df["capacity_shortfall"] > 1e-6, "base_id"].tolist()
        violations.append(
            f"Base capacity overload: {len(overloaded_ids)} base(s) ({', '.join(overloaded_ids)}) "
            f"exceed maximum tier capacity ({sorted_tiers[-1][1]:.1f}); total shortfall = {float(np.sum(shortfalls)):.2f}."
        )
        return plan_df, {"capacity_milp_success": False, "unconstrained_milp_used": False}, violations

    # Fixed tier ("small", "medium", "large")
    tier_name = params.capacity_tier
    if tier_name not in tiers_cfg:
        raise ValueError(f"Configured capacity_tier `{tier_name}` missing from module2_capacity.tiers")
    t_cfg = tiers_cfg[tier_name]
    max_d = float(t_cfg["max_demand"])
    capex_unit = float(t_cfg["capex_million_idr"])
    storage_unit = int(t_cfg["storage_units"])

    shortfalls = np.maximum(0.0, demands - max_d)
    plan_df = bases_for_opt.copy().reset_index(drop=True)
    plan_df["effective_demand"] = np.round(demands, 4)
    plan_df["selected_tier"] = [tier_name] * n_b
    plan_df["tier_max_demand"] = np.full(n_b, max_d, dtype=float)
    plan_df["capacity_headroom"] = np.round(max_d - demands, 4)
    plan_df["capacity_shortfall"] = np.round(shortfalls, 4)
    plan_df["utilization_pct"] = np.round(100.0 * demands / max(max_d, 1e-9), 2)
    plan_df["capex_million_idr"] = np.full(n_b, capex_unit, dtype=float)
    plan_df["storage_units"] = np.full(n_b, storage_unit, dtype=int)
    plan_df["is_synthetic_scenario"] = True

    overloaded = plan_df.loc[plan_df["capacity_shortfall"] > 1e-6]
    if not overloaded.empty:
        ids = overloaded["base_id"].tolist()
        violations.append(
            f"Fixed `{tier_name}` tier (max_demand={max_d:.1f}) overloaded at {len(ids)} base(s) "
            f"({', '.join(ids)}); total demand shortfall = {float(shortfalls.sum()):.2f}."
        )
    return plan_df, {"capacity_milp_success": bool(overloaded.empty), "unconstrained_milp_used": False}, violations


def evaluate_budget_and_resources(
    bundle: DeploymentDataBundle,
    coverage_out: dict[str, Any],
    params: DeploymentParameters,
) -> dict[str, Any]:
    """
    Evaluates capacity tiers, fleet allocation, personnel safety staffing,
    communications relay coverage, and CAPEX/OPEX budget feasibility using
    the verified Phase 8 MILP optimization modules.
    """
    opt_cfg = _make_patched_opt_cfg(bundle, params)
    tiers_cfg = opt_cfg["module2_capacity"]["tiers"]
    fleet_cfg = opt_cfg["module3_fleet"]
    personnel_cfg = opt_cfg["module4_personnel"]
    budget_cfg = opt_cfg["module6_budget"]

    base_cov_df = coverage_out.get("base_coverage_df", pd.DataFrame()).copy()
    base_val_df = coverage_out.get("base_validations_df", pd.DataFrame()).copy()
    grid_cov_df = coverage_out.get("grid_coverage_df", pd.DataFrame()).copy()

    n_valid = len(base_cov_df)
    if not base_val_df.empty and "is_valid_for_eval" in base_val_df.columns:
        n_input = len(base_val_df)
        invalid_df = base_val_df.loc[~base_val_df["is_valid_for_eval"].astype(bool)]
        n_invalid = len(invalid_df)
    else:
        n_input = int(coverage_out.get("n_input_bases", n_valid))
        n_invalid = int(coverage_out.get("n_rejected_bases", max(0, n_input - n_valid)))
        invalid_df = pd.DataFrame()

    if n_valid == 0:
        if n_invalid > 0:
            status = "INVALID_INPUT"
            rejected_labels = [
                f"{r.get('base_id', 'BASE')} ({r.get('site_feasibility_flag', 'INVALID')})"
                for _, r in invalid_df.iterrows()
            ]
            detail = (": " + ", ".join(rejected_labels)) if rejected_labels else ""
            reasons = [
                f"All {n_invalid} candidate base(s) were rejected during site validation{detail}."
            ]
        else:
            status = "NOT_EVALUATED"
            reasons = ["No active base sites provided; budget and resource optimization not evaluated."]

        return {
            "feasibility_status": status,
            "violation_reasons": reasons,
            "base_summary_df": pd.DataFrame(columns=BASE_SUMMARY_COLUMNS),
            "budget_summary": _build_zero_budget_summary(params, n_input, 0, n_invalid, status),
            "capacity_plan_df": pd.DataFrame(),
            "fleet_allocation_df": pd.DataFrame(),
            "personnel_base_df": pd.DataFrame(),
            "personnel_shift_df": pd.DataFrame(),
            "relays_df": pd.DataFrame(),
            "comms_metrics": {},
        }

    violation_reasons: list[str] = []
    partial_flags: list[str] = []

    if n_invalid > 0:
        rejected_labels = [
            f"{r.get('base_id', 'BASE')} ({r.get('site_feasibility_flag', 'INVALID')})"
            for _, r in invalid_df.iterrows()
        ]
        detail = f": {', '.join(rejected_labels)}" if rejected_labels else ""
        msg = f"{n_invalid} unconfirmed/invalid base site(s) excluded from evaluation{detail}."
        violation_reasons.append(msg)
        partial_flags.append(msg)

    demand_series = grid_cov_df["demand_weight"] if "demand_weight" in grid_cov_df.columns else None
    bases_for_opt = _prepare_opt_bases_df(bundle, base_cov_df, demand_weights=demand_series)

    # 1. Capacity Allocation (Module 2)
    cap_plan_df, cap_meta, cap_violations = _allocate_capacity(bases_for_opt, tiers_cfg, params)
    has_capacity_shortfall = bool((cap_plan_df["capacity_shortfall"] > 1e-6).any())
    violation_reasons.extend(cap_violations)

    # 2. Fleet Allocation (Module 3)
    fleet_res = solve_fleet_milp(bases_for_opt, fleet_cfg, scenario_name=params.scenario_name)
    fleet_success = bool(fleet_res["success"] and fleet_res["allocation_df"] is not None)
    if fleet_success:
        fleet_df = fleet_res["allocation_df"].copy()
        fleet_unmet = float(fleet_res["summary"]["total_unmet_demand"])
        if fleet_unmet > 1e-4:
            msg = (
                f"Fleet inventory leaves {fleet_unmet:.2f} priority demand unmet across "
                f"{int(fleet_res['summary']['bases_with_unmet_demand'])} base(s)."
            )
            violation_reasons.append(msg)
            partial_flags.append(msg)
    else:
        violation_reasons.append(f"Module 3 fleet MILP failed: {fleet_res.get('message', 'infeasible')}.")
        fleet_df = pd.DataFrame(
            {
                "base_id": bases_for_opt["base_id"],
                "trucks": np.zeros(n_valid, dtype=int),
                "tankers": np.zeros(n_valid, dtype=int),
                "pumps": np.zeros(n_valid, dtype=int),
                "deployed_capacity": np.zeros(n_valid, dtype=float),
                "covered_demand": np.zeros(n_valid, dtype=float),
                "unmet_demand": bases_for_opt["assigned_priority_demand"].to_numpy(dtype=float),
            }
        )
        fleet_unmet = float(bases_for_opt["assigned_priority_demand"].sum())

    # 3. Personnel & Shift Safety Allocation (Module 4)
    if fleet_success:
        pers_res = solve_personnel_milp(
            bases_for_opt,
            fleet_df,
            personnel_cfg,
            fleet_cfg,
            scenario_name=params.scenario_name,
        )
    else:
        pers_res = {"success": False, "message": "Skipped due to fleet MILP failure.", "base_df": None, "shift_df": None}

    pers_success = bool(pers_res["success"] and pers_res["base_df"] is not None)
    if pers_success:
        pers_base_df = pers_res["base_df"].copy()
        pers_shift_df = pers_res["shift_df"].copy()
        pers_safety_violations = int(pers_res["summary"]["safety_violations"])
        pers_unstaffed = float(pers_res["summary"]["total_unstaffed_demand"])
        if pers_safety_violations > 0:
            violation_reasons.append(
                f"Module 4 personnel safety audit detected {pers_safety_violations} violation(s)."
            )
        if pers_unstaffed > 1e-4:
            msg = f"Certified shift staffing leaves {pers_unstaffed:.2f} priority demand unstaffed."
            violation_reasons.append(msg)
            partial_flags.append(msg)
    else:
        violation_reasons.append(
            f"Module 4 personnel & safety MILP infeasible: {pers_res.get('message', 'insufficient certified personnel')}."
        )
        pers_base_df = pd.DataFrame(
            {
                "base_id": bases_for_opt["base_id"],
                "total_crew_assigned": np.zeros(n_valid, dtype=int),
                "truck_crew_total": np.zeros(n_valid, dtype=int),
                "tanker_crew_total": np.zeros(n_valid, dtype=int),
                "pump_specialists_total": np.zeros(n_valid, dtype=int),
                "staffed_covered_demand": np.zeros(n_valid, dtype=float),
                "unstaffed_demand": bases_for_opt["assigned_priority_demand"].to_numpy(dtype=float),
            }
        )
        pers_shift_df = pd.DataFrame()
        pers_safety_violations = 1
        pers_unstaffed = float(bases_for_opt["assigned_priority_demand"].sum())

    # 4. Communications & Relay Coordination (Module 5)
    df_prio_for_comms = bundle.grid_df.copy()
    if demand_series is not None and len(demand_series) == len(df_prio_for_comms):
        df_prio_for_comms["priority_score"] = pd.Series(demand_series).to_numpy(dtype=float)

    m5_cfg = opt_cfg["module5_comms"]
    comms_cache_payload = {
        "fp": bundle.dataset_fingerprint,
        "bases": [
            (
                str(r["base_id"]),
                round(float(r["land_rep_lat"]), 6),
                round(float(r["land_rep_lon"]), 6),
            )
            for _, r in bases_for_opt.iterrows()
        ],
        "demand_hash": hashlib.sha256(
            np.round(df_prio_for_comms["priority_score"].to_numpy(dtype=float), 6).tobytes()
        ).hexdigest(),
        "max_relays": int(params.max_relays),
        "relay_radius_km": float(m5_cfg["relay_coverage_radius_km"]),
        "hub_req": bool(m5_cfg["hub_connectivity_required"]),
        "n_candidates": int(opt_cfg["module1_base_location"]["n_candidates"]),
    }
    comms_cache_key = hashlib.sha256(
        json.dumps(comms_cache_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    comms_strict_success = False
    if int(params.max_relays) <= 0:
        msg = "Comms relay budget `max_relays=0`: no active bases covered by coordination relays."
        violation_reasons.append(msg)
        partial_flags.append(msg)
        relays_df = pd.DataFrame()
        comms_metrics: dict[str, Any] = {
            "n_relays": 0,
            "bases_covered": 0,
            "total_bases": n_valid,
            "is_backbone_connected": False,
            "hub_relay_id": None,
        }
        base_comms_df = pd.DataFrame(
            {
                "base_id": bases_for_opt["base_id"],
                "is_comms_covered": np.zeros(n_valid, dtype=bool),
                "nearest_relay_haversine_km": np.full(n_valid, np.nan, dtype=float),
            }
        )
    elif comms_cache_key in _COMMS_CACHE:
        cached_m5 = _COMMS_CACHE[comms_cache_key]
        comms_strict_success = bool(cached_m5["comms_strict_success"])
        comms_metrics = dict(cached_m5["comms_metrics"])
        relays_df = cached_m5["relays_df"].copy()
        base_comms_df = cached_m5["base_comms_df"].copy()
        if cached_m5["comms_msg"] is not None:
            violation_reasons.append(cached_m5["comms_msg"])
            partial_flags.append(cached_m5["comms_msg"])
    else:
        comms_msg: str | None = None
        comms_res = run_comms_optimization(
            df_prio=df_prio_for_comms,
            bases_df=bases_for_opt,
            opt_cfg=opt_cfg,
            max_relays=int(params.max_relays),
            require_all_bases_covered=True,
            scenario_name=params.scenario_name,
        )
        if comms_res["solver_success"] and comms_res.get("metrics") is not None:
            comms_strict_success = True
            comms_metrics = dict(comms_res["metrics"])
            relays_df = comms_res["selected_relays_df"].copy()
            base_comms_df = comms_res["base_status_df"][
                ["base_id", "is_comms_covered", "nearest_relay_haversine_km"]
            ].copy()
        else:
            # Fallback with soft base coverage to quantify partial comms reach
            comms_soft = run_comms_optimization(
                df_prio=df_prio_for_comms,
                bases_df=bases_for_opt,
                opt_cfg=opt_cfg,
                max_relays=int(params.max_relays),
                require_all_bases_covered=False,
                scenario_name=f"{params.scenario_name}_soft_comms",
            )
            if comms_soft["solver_success"] and comms_soft.get("metrics") is not None:
                comms_metrics = dict(comms_soft["metrics"])
                relays_df = comms_soft["selected_relays_df"].copy()
                base_comms_df = comms_soft["base_status_df"][
                    ["base_id", "is_comms_covered", "nearest_relay_haversine_km"]
                ].copy()
                comms_msg = (
                    f"Communications constraint partially unmet: {comms_metrics['bases_covered']}/{n_valid} "
                    f"bases covered within relay radius using max_relays={params.max_relays}."
                )
            else:
                comms_metrics = {
                    "n_relays": 0,
                    "bases_covered": 0,
                    "total_bases": n_valid,
                    "is_backbone_connected": False,
                    "hub_relay_id": None,
                }
                relays_df = pd.DataFrame()
                base_comms_df = pd.DataFrame(
                    {
                        "base_id": bases_for_opt["base_id"],
                        "is_comms_covered": np.zeros(n_valid, dtype=bool),
                        "nearest_relay_haversine_km": np.full(n_valid, np.nan, dtype=float),
                    }
                )
                comms_msg = f"Communications MILP infeasible with max_relays={params.max_relays}: {comms_res.get('solver_message', 'infeasible')}."
            violation_reasons.append(comms_msg)
            partial_flags.append(comms_msg)

        if len(_COMMS_CACHE) >= _COMMS_CACHE_MAX_ENTRIES:
            _COMMS_CACHE.pop(next(iter(_COMMS_CACHE)))
        _COMMS_CACHE[comms_cache_key] = {
            "comms_strict_success": comms_strict_success,
            "comms_metrics": dict(comms_metrics),
            "relays_df": relays_df.copy(),
            "base_comms_df": base_comms_df.copy(),
            "comms_msg": comms_msg,
        }

    # 5. Exact CAPEX & Annual OPEX via Module 6 Unit Costs
    c_truck = float(budget_cfg["cost_per_truck_million_idr"])
    c_tanker = float(budget_cfg["cost_per_tanker_million_idr"])
    c_pump = float(budget_cfg["cost_per_pump_million_idr"])
    c_crew = float(budget_cfg["annual_cost_per_personnel_million_idr"])
    c_relay = float(budget_cfg["cost_per_relay_million_idr"])

    merged = base_cov_df.copy().reset_index(drop=True)
    merged = merged.merge(
        cap_plan_df[
            [
                "base_id",
                "selected_tier",
                "tier_max_demand",
                "capacity_headroom",
                "capacity_shortfall",
                "utilization_pct",
                "storage_units",
                "capex_million_idr",
            ]
        ].rename(columns={"capex_million_idr": "base_capex_million_idr"}),
        on="base_id",
        how="left",
    )
    merged = merged.merge(
        fleet_df[
            [
                "base_id",
                "trucks",
                "tankers",
                "pumps",
                "deployed_capacity",
                "unmet_demand",
            ]
        ].rename(
            columns={
                "deployed_capacity": "fleet_deployed_capacity",
                "unmet_demand": "fleet_unmet_demand",
            }
        ),
        on="base_id",
        how="left",
    )
    merged = merged.merge(
        pers_base_df[
            [
                "base_id",
                "total_crew_assigned",
                "truck_crew_total",
                "tanker_crew_total",
                "pump_specialists_total",
                "staffed_covered_demand",
                "unstaffed_demand",
            ]
        ],
        on="base_id",
        how="left",
    )
    merged = merged.merge(base_comms_df, on="base_id", how="left")

    merged["fleet_capex_million_idr"] = np.round(
        merged["trucks"].astype(float) * c_truck
        + merged["tankers"].astype(float) * c_tanker
        + merged["pumps"].astype(float) * c_pump,
        2,
    )
    merged["annual_opex_million_idr"] = np.round(merged["total_crew_assigned"].astype(float) * c_crew, 2)
    merged["total_base_capex_million_idr"] = np.round(
        merged["base_capex_million_idr"].astype(float) + merged["fleet_capex_million_idr"].astype(float), 2
    )
    merged["total_base_cost_incl_opex_million_idr"] = np.round(
        merged["total_base_capex_million_idr"].astype(float) + merged["annual_opex_million_idr"].astype(float), 2
    )
    merged["is_synthetic_scenario"] = True

    n_relays_deployed = int(comms_metrics.get("n_relays", 0))
    base_capex = float(merged["base_capex_million_idr"].sum())
    fleet_capex = float(merged["fleet_capex_million_idr"].sum())
    comms_capex = float(n_relays_deployed * c_relay)
    total_capex = base_capex + fleet_capex + comms_capex
    annual_opex = float(merged["annual_opex_million_idr"].sum())
    total_incl_opex = total_capex + annual_opex

    evaluated_cost = total_incl_opex if params.include_opex_in_budget else total_capex
    budget_limit = float(params.budget_limit_million_idr)
    within_budget = evaluated_cost <= budget_limit + 1e-6

    if not within_budget:
        scope_label = "CAPEX + Annual OPEX" if params.include_opex_in_budget else "Total CAPEX (Base + Fleet + Comms)"
        violation_reasons.append(
            f"{scope_label} ({evaluated_cost:,.2f}M IDR) exceeds budget limit ({budget_limit:,.2f}M IDR) "
            f"by {evaluated_cost - budget_limit:,.2f}M IDR."
        )

    # Deduplicate violation messages preserving order
    violation_reasons = list(dict.fromkeys(violation_reasons))

    # 6. Strict Feasibility Classification
    hard_infeasible = (
        (not within_budget)
        or has_capacity_shortfall
        or (not fleet_success)
        or (not pers_success)
        or (pers_safety_violations > 0)
    )
    if hard_infeasible:
        feasibility_status = "INFEASIBLE"
    elif partial_flags or (not comms_strict_success):
        feasibility_status = "PARTIALLY_FEASIBLE"
    else:
        feasibility_status = "FEASIBLE"

    budget_summary = {
        "feasibility_status": feasibility_status,
        "n_input_bases": int(n_input),
        "n_valid_bases": int(n_valid),
        "n_invalid_bases": int(n_invalid),
        "capacity_tier_mode": params.capacity_tier,
        "capacity_milp_success": bool(cap_meta["capacity_milp_success"] and not has_capacity_shortfall),
        "capacity_shortfall_bases": int((merged["capacity_shortfall"] > 1e-6).sum()),
        "total_capacity_shortfall": round(float(merged["capacity_shortfall"].sum()), 4),
        "total_storage_units": int(merged["storage_units"].sum()),
        "fleet_milp_success": fleet_success,
        "trucks_assigned": int(merged["trucks"].sum()),
        "tankers_assigned": int(merged["tankers"].sum()),
        "pumps_assigned": int(merged["pumps"].sum()),
        "fleet_unmet_demand": round(fleet_unmet, 4),
        "personnel_milp_success": pers_success,
        "total_personnel_assigned": int(merged["total_crew_assigned"].sum()),
        "personnel_safety_violations": int(pers_safety_violations),
        "personnel_unstaffed_demand": round(pers_unstaffed, 4),
        "comms_milp_success": comms_strict_success,
        "n_relays_deployed": n_relays_deployed,
        "comms_bases_covered": int(comms_metrics.get("bases_covered", 0)),
        "comms_is_backbone_connected": bool(comms_metrics.get("is_backbone_connected", False)),
        "comms_hub_relay_id": comms_metrics.get("hub_relay_id"),
        "base_capex_million_idr": round(base_capex, 2),
        "fleet_capex_million_idr": round(fleet_capex, 2),
        "comms_capex_million_idr": round(comms_capex, 2),
        "total_capex_million_idr": round(total_capex, 2),
        "annual_opex_million_idr": round(annual_opex, 2),
        "total_cost_incl_opex_million_idr": round(total_incl_opex, 2),
        "evaluated_cost_million_idr": round(evaluated_cost, 2),
        "total_scenario_cost_million_idr": round(evaluated_cost, 2),
        "budget_limit_million_idr": round(budget_limit, 2),
        "include_opex_in_budget": bool(params.include_opex_in_budget),
        "budget_remaining_million_idr": round(budget_limit - evaluated_cost, 2),
        "budget_utilization_pct": round(100.0 * evaluated_cost / max(budget_limit, 1e-9), 2),
        "within_budget_limit": bool(within_budget),
        "is_synthetic_scenario": True,
        "synthetic_banner": SYNTHETIC_BANNER,
    }

    return {
        "feasibility_status": feasibility_status,
        "violation_reasons": violation_reasons,
        "base_summary_df": merged,
        "budget_summary": budget_summary,
        "capacity_plan_df": cap_plan_df,
        "fleet_allocation_df": fleet_df,
        "personnel_base_df": pers_base_df,
        "personnel_shift_df": pers_shift_df,
        "relays_df": relays_df,
        "comms_metrics": comms_metrics,
    }
