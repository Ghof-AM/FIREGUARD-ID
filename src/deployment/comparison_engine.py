"""
Comparison & Tradeoff Engine (`src/deployment/comparison_engine.py`).

Provides side-by-side comparison across clustering models (K-Means, HDBSCAN, DEC),
across saved `DeploymentEvaluationResult` scenarios, and across base-count / budget
tradeoff sweeps using consistent MILP site recommendations.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.model_adapter import get_model_view
from src.deployment.scenario_manager import evaluate_scenario, recommend_optimal_sites
from src.deployment.schemas import (
    MODEL_NAMES,
    BaseSite,
    DeploymentDataBundle,
    DeploymentEvaluationResult,
    DeploymentParameters,
)


def _extract_scenario_row(res: DeploymentEvaluationResult) -> dict[str, Any]:
    """Extracts a standardized flat metrics row from a DeploymentEvaluationResult."""
    rs = res.regional_summary or {}
    bs = rs.get("budget_summary", {})
    p = res.parameters

    def _pick(key: str, default: Any = None) -> Any:
        if key in rs:
            return rs[key]
        return bs.get(key, default)

    return {
        "scenario_id": res.scenario_id,
        "scenario_name": res.scenario_name,
        "model_name": p.model_name,
        "evaluation_mode": p.evaluation_mode,
        "noise_policy": p.noise_policy,
        "candidate_mode": p.candidate_mode,
        "feasibility_status": res.feasibility_status,
        "n_input_bases": int(len(res.base_sites)),
        "n_valid_bases": int(_pick("n_valid_bases", len(res.base_summary_df))),
        "covered_cells": int(_pick("covered_cells", 0)),
        "total_cells": int(_pick("total_cells", len(res.grid_coverage_df))),
        "covered_cells_pct": float(_pick("coverage_pct", _pick("covered_cells_pct", 0.0))),
        "covered_demand": float(_pick("covered_demand", 0.0)),
        "total_demand": float(_pick("total_demand", 0.0)),
        "covered_demand_pct": float(_pick("demand_coverage_pct", _pick("covered_demand_pct", 0.0))),
        "unserved_demand": float(_pick("unserved_demand", 0.0)),
        "tier1_cells_covered": int(_pick("tier1_covered_cells", _pick("tier1_cells_covered", 0))),
        "tier1_cells_total": int(_pick("tier1_total_cells", _pick("tier1_cells_total", 0))),
        "tier1_covered_pct": float(_pick("tier1_coverage_pct", _pick("tier1_covered_pct", 0.0))),
        "overlapping_cells": int(_pick("overlap_cells", _pick("overlapping_cells", 0))),
        "mean_response_time_min": _pick("mean_response_time_min"),
        "p95_response_time_min": _pick("p95_response_time_min"),
        "max_response_time_min": _pick("max_response_time_min"),
        "noise_cells_total": int(_pick("noise_cells", _pick("noise_cells_total", 0))),
        "noise_cells_covered": int(_pick("noise_covered_cells", _pick("noise_cells_covered", 0))),
        "noise_coverage_pct": float(_pick("noise_coverage_pct", 0.0)),
        "base_capex_million_idr": float(_pick("base_capex_million_idr", 0.0)),
        "fleet_capex_million_idr": float(_pick("fleet_capex_million_idr", 0.0)),
        "comms_capex_million_idr": float(_pick("comms_capex_million_idr", 0.0)),
        "total_capex_million_idr": float(_pick("total_capex_million_idr", 0.0)),
        "annual_opex_million_idr": float(_pick("annual_opex_million_idr", 0.0)),
        "evaluated_cost_million_idr": float(_pick("evaluated_cost_million_idr", 0.0)),
        "budget_limit_million_idr": float(_pick("budget_limit_million_idr", p.budget_limit_million_idr)),
        "budget_utilization_pct": float(_pick("budget_utilization_pct", 0.0)),
        "trucks_assigned": int(_pick("trucks_assigned", 0)),
        "tankers_assigned": int(_pick("tankers_assigned", 0)),
        "pumps_assigned": int(_pick("pumps_assigned", 0)),
        "total_personnel_assigned": int(_pick("total_personnel_assigned", 0)),
        "n_relays_deployed": int(_pick("n_relays_deployed", 0)),
        "violation_count": int(len(res.violation_reasons)),
        "violation_reasons": "; ".join(res.violation_reasons),
        "is_synthetic_scenario": True,
    }


def compare_scenarios(results: list[DeploymentEvaluationResult]) -> pd.DataFrame:
    """Builds a side-by-side comparison DataFrame across evaluated scenarios."""
    if not results:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "scenario_name",
                "model_name",
                "evaluation_mode",
                "feasibility_status",
                "n_valid_bases",
                "covered_cells_pct",
                "covered_demand_pct",
                "tier1_covered_pct",
                "mean_response_time_min",
                "total_capex_million_idr",
                "annual_opex_million_idr",
                "evaluated_cost_million_idr",
                "budget_limit_million_idr",
                "violation_count",
            ]
        )
    rows = [_extract_scenario_row(r) for r in results]
    return pd.DataFrame(rows)


def compare_across_models(
    bundle: DeploymentDataBundle,
    base_sites: list[BaseSite],
    params: DeploymentParameters,
    cache: dict[str, DeploymentEvaluationResult] | None = None,
) -> pd.DataFrame:
    """
    Evaluates identical `base_sites` and `params` across K-Means, HDBSCAN, and DEC
    for fair cross-model strategic comparison.
    """
    results: list[DeploymentEvaluationResult] = []
    for model_name in MODEL_NAMES:
        m_params = replace(
            params,
            model_name=model_name,
            scenario_name=f"{params.scenario_name}_{model_name}",
        )
        res = evaluate_scenario(bundle=bundle, base_sites=base_sites, params=m_params, cache=cache)
        results.append(res)
    return compare_scenarios(results)


def run_budget_and_count_tradeoff(
    bundle: DeploymentDataBundle,
    params: DeploymentParameters,
    p_values: list[int] | None = None,
    budget_levels: list[float] | None = None,
    cache: dict[str, DeploymentEvaluationResult] | None = None,
) -> pd.DataFrame:
    """
    Sweeps base count `p_values` (default [5, 8, 10]) and low/medium/high budgets
    using MCLP Optimization Recommendation under a consistent evaluation mode.
    """
    p_list = [int(p) for p in (p_values if p_values is not None else [5, 8, 10])]
    if budget_levels is not None:
        b_list = [float(b) for b in budget_levels]
    else:
        cfg_budgets = [float(b) for b in bundle.opt_cfg["module6_budget"]["budget_scenarios_million_idr"]]
        # Select representative low / medium / high budgets
        b_list = [cfg_budgets[0], cfg_budgets[len(cfg_budgets) // 2], cfg_budgets[-1]] if len(cfg_budgets) >= 3 else cfg_budgets

    model_view = get_model_view(bundle, params.model_name)
    demand_weights, _ = compute_demand_weights(
        bundle=bundle,
        model_view=model_view,
        evaluation_mode=params.evaluation_mode,
        noise_policy=params.noise_policy,
    )

    rows: list[dict[str, Any]] = []
    for p_val in p_list:
        rec_params = replace(
            params,
            n_bases=p_val,
            candidate_mode="Optimization Recommendation",
        )
        rec_sites, solver_meta = recommend_optimal_sites(
            bundle=bundle,
            model_view=model_view,
            demand_weights=demand_weights,
            params=rec_params,
        )
        for b_lim in b_list:
            run_params = replace(
                rec_params,
                budget_limit_million_idr=b_lim,
                scenario_name=f"tradeoff_p{p_val}_b{int(round(b_lim))}",
            )
            res = evaluate_scenario(bundle=bundle, base_sites=rec_sites, params=run_params, cache=cache)
            row = _extract_scenario_row(res)
            row["p_bases_requested"] = p_val
            row["mclp_success"] = bool(solver_meta.get("success", False))
            rows.append(row)

    return pd.DataFrame(rows)
