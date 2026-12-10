"""
Scenario Manager (`src/deployment/scenario_manager.py`).

Orchestrates end-to-end deployment scenario recommendation (MCLP MILP),
deterministic scenario evaluation with SHA-256 caching, and JSON-safe
scenario bundle export.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from src.deployment.budget_engine import SYNTHETIC_BANNER, evaluate_budget_and_resources
from src.deployment.coverage_engine import evaluate_coverage
from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.model_adapter import get_model_view
from src.deployment.schemas import (
    BaseSite,
    DeploymentDataBundle,
    DeploymentEvaluationResult,
    DeploymentParameters,
)
from src.deployment.site_evaluator import validate_base_sites
from src.optimization.base_location import solve_mclp
from src.optimization.common import select_candidate_sites


def _to_json_safe(obj: Any) -> Any:
    """Recursively converts numpy/pandas scalars and NaNs into clean JSON-safe primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def compute_scenario_cache_key(
    bundle: DeploymentDataBundle,
    base_sites: list[BaseSite],
    params: DeploymentParameters,
) -> str:
    """Computes a deterministic SHA-256 cache key for a bundle + base_sites + params."""
    payload = {
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "params": params.to_dict(),
        "base_sites": [
            {
                "base_id": b.base_id,
                "name": b.name,
                "latitude": round(float(b.latitude), 6),
                "longitude": round(float(b.longitude), 6),
                "site_category": b.site_category,
                "capacity_tier": b.capacity_tier,
            }
            for b in base_sites
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def recommend_optimal_sites(
    bundle: DeploymentDataBundle,
    model_view: dict[str, Any],
    demand_weights: pd.Series,
    params: DeploymentParameters,
) -> tuple[list[BaseSite], dict[str, Any]]:
    """
    Solves Module 1 MCLP MILP using `demand_weights` as `priority_score` and
    `params.n_bases` to recommend optimal hypothetical emergency base locations.
    """
    if params.n_bases < 0:
        raise ValueError("params.n_bases must be >= 0.")

    if params.n_bases == 0:
        return [], {
            "success": True,
            "status": 0,
            "message": "Zero bases requested (n_bases=0).",
            "p_bases": 0,
            "n_selected_bases": 0,
            "n_candidates": 0,
            "model_name": model_view.get("model_name", params.model_name),
            "evaluation_mode": params.evaluation_mode,
            "is_synthetic_scenario": True,
        }

    tmp_df = bundle.grid_df.copy().reset_index(drop=True)
    weights_arr = pd.Series(demand_weights).to_numpy(dtype=float)
    if len(weights_arr) != len(tmp_df):
        raise ValueError(
            f"demand_weights length ({len(weights_arr)}) does not match grid length ({len(tmp_df)})."
        )

    orig_prio = tmp_df["priority_score"].to_numpy(dtype=float)
    tmp_df["priority_score"] = weights_arr
    if not np.allclose(weights_arr, orig_prio, atol=1e-9):
        tmp_df["priority_rank"] = (
            pd.Series(weights_arr).rank(method="first", ascending=False).astype(int).to_numpy()
        )

    m1_cfg = bundle.opt_cfg["module1_base_location"]
    n_candidates = max(int(m1_cfg["n_candidates"]), int(params.n_bases))
    candidates_df = select_candidate_sites(tmp_df, n_candidates=n_candidates, min_spacing_km=25.0)

    mclp_res = solve_mclp(
        df_prio=tmp_df,
        candidates_df=candidates_df,
        p_bases=int(params.n_bases),
        coverage_radius_km=float(params.coverage_radius_km),
        detour_factor=float(params.detour_factor),
        speed_kmh=float(params.avg_response_speed_kmh),
        max_response_time_min=float(params.response_time_threshold_min),
    )

    if not mclp_res["success"] or mclp_res["selected_bases_df"] is None:
        return [], {
            "success": False,
            "status": mclp_res.get("status"),
            "message": mclp_res.get("message"),
            "p_bases": int(params.n_bases),
            "n_selected_bases": 0,
            "n_candidates": int(len(candidates_df)),
            "model_name": model_view.get("model_name", params.model_name),
            "evaluation_mode": params.evaluation_mode,
            "is_synthetic_scenario": True,
        }

    selected_df = mclp_res["selected_bases_df"].reset_index(drop=True)
    recommended_sites: list[BaseSite] = []
    for idx, row in selected_df.iterrows():
        gid = str(row["grid_id"])
        recommended_sites.append(
            BaseSite(
                base_id=f"OPT_{idx + 1:02d}",
                name=f"MCLP Base {idx + 1:02d} ({gid})",
                latitude=float(row["land_rep_lat"]),
                longitude=float(row["land_rep_lon"]),
                site_category="OPTIMIZED_HYPOTHETICAL_SITE",
                capacity_tier=params.capacity_tier,
                is_synthetic_scenario=True,
                source_note=(
                    f"MCLP MILP site recommendation (p={params.n_bases}, "
                    f"model={params.model_name}, mode={params.evaluation_mode})"
                ),
            )
        )

    solver_details = {
        "success": True,
        "status": mclp_res["status"],
        "message": mclp_res["message"],
        "p_bases": int(params.n_bases),
        "n_selected_bases": int(mclp_res["n_selected_bases"]),
        "n_candidates": int(len(candidates_df)),
        "objective_covered_priority": mclp_res["objective_covered_priority"],
        "metrics": mclp_res["metrics"],
        "model_name": model_view.get("model_name", params.model_name),
        "evaluation_mode": params.evaluation_mode,
        "is_synthetic_scenario": True,
    }
    return recommended_sites, solver_details


def evaluate_scenario(
    bundle: DeploymentDataBundle,
    base_sites: list[BaseSite],
    params: DeploymentParameters,
    cache: dict[str, DeploymentEvaluationResult] | None = None,
) -> DeploymentEvaluationResult:
    """
    Validates parameters, checks deterministic SHA-256 cache, and executes the full
    deployment pipeline: model_adapter -> demand_weighting -> site_evaluator ->
    coverage_engine -> budget_engine.
    """
    errors = params.validate()
    if errors:
        raise ValueError("Invalid DeploymentParameters: " + "; ".join(errors))

    cache_key = compute_scenario_cache_key(bundle, base_sites, params)
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    model_view = get_model_view(bundle, params.model_name)
    demand_weights, demand_meta = compute_demand_weights(
        bundle=bundle,
        model_view=model_view,
        evaluation_mode=params.evaluation_mode,
        noise_policy=params.noise_policy,
    )
    base_validations_df = validate_base_sites(
        bundle=bundle,
        base_sites=base_sites,
        confirm_out_of_boundary=bool(params.confirm_out_of_boundary_sites),
    )
    coverage_out = evaluate_coverage(
        bundle=bundle,
        base_sites=base_sites,
        base_validations_df=base_validations_df,
        model_view=model_view,
        demand_weights=demand_weights,
        demand_meta=demand_meta,
        params=params,
    )
    # Ensure budget_engine can inspect base_validations_df even if coverage_out omitted it
    if "base_validations_df" not in coverage_out:
        coverage_out = {**coverage_out, "base_validations_df": base_validations_df}

    budget_out = evaluate_budget_and_resources(
        bundle=bundle,
        coverage_out=coverage_out,
        params=params,
    )

    regional_summary = {
        **coverage_out.get("regional_summary", {}),
        **budget_out["budget_summary"],
        "budget_summary": budget_out["budget_summary"],
        "comms_metrics": budget_out.get("comms_metrics", {}),
        "n_relays_deployed": budget_out["budget_summary"]["n_relays_deployed"],
    }
    if isinstance(budget_out.get("relays_df"), pd.DataFrame) and not budget_out["relays_df"].empty:
        regional_summary["selected_relays"] = _to_json_safe(
            budget_out["relays_df"].to_dict(orient="records")
        )
    else:
        regional_summary["selected_relays"] = []

    provenance_summary = [
        {"key": k, **v} for k, v in bundle.provenance.items()
    ]

    scenario_id = f"{params.scenario_name}_{cache_key[:10]}"
    result = DeploymentEvaluationResult(
        scenario_id=scenario_id,
        scenario_name=params.scenario_name,
        cache_key=cache_key,
        dataset_fingerprint=bundle.dataset_fingerprint,
        parameters=params,
        feasibility_status=budget_out["feasibility_status"],
        violation_reasons=budget_out["violation_reasons"],
        base_sites=list(base_sites),
        base_validations_df=base_validations_df,
        grid_coverage_df=coverage_out["grid_coverage_df"],
        base_summary_df=budget_out["base_summary_df"],
        cluster_coverage_df=coverage_out["cluster_coverage_df"],
        distance_matrix_km=coverage_out["distance_matrix_km"],
        effective_road_km=coverage_out["effective_road_km"],
        travel_time_min=coverage_out["travel_time_min"],
        regional_summary=regional_summary,
        demand_weight_meta=demand_meta,
        model_metrics_snapshot=dict(model_view.get("metrics_snapshot", {})),
        provenance_summary=provenance_summary,
        is_synthetic_scenario=True,
        error_message=None,
    )

    if cache is not None:
        cache[cache_key] = result
    return result


def export_scenario_bundle(result: DeploymentEvaluationResult) -> dict[str, Any]:
    """Exports a `DeploymentEvaluationResult` as a clean JSON-safe dictionary."""
    grid_df = result.grid_coverage_df
    if grid_df is not None and not grid_df.empty:
        covered_mask = grid_df["is_covered"].astype(bool) if "is_covered" in grid_df.columns else pd.Series(False, index=grid_df.index)
        overlap_mask = (
            grid_df["is_overlapping_coverage"].astype(bool)
            if "is_overlapping_coverage" in grid_df.columns
            else pd.Series(False, index=grid_df.index)
        )
        excl_mask = (
            grid_df["excluded_from_objective"].astype(bool)
            if "excluded_from_objective" in grid_df.columns
            else pd.Series(False, index=grid_df.index)
        )
        tier1_mask = (
            grid_df["priority_class"].astype(str).str.startswith("Tier 1")
            if "priority_class" in grid_df.columns
            else pd.Series(False, index=grid_df.index)
        )
        times = (
            pd.to_numeric(grid_df["estimated_response_time_min"], errors="coerce").dropna()
            if "estimated_response_time_min" in grid_df.columns
            else pd.Series([], dtype=float)
        )
        eff_km = (
            pd.to_numeric(grid_df["nearest_effective_road_km"], errors="coerce").dropna()
            if "nearest_effective_road_km" in grid_df.columns
            else pd.Series([], dtype=float)
        )
        grid_coverage_summary = {
            "total_cells": int(len(grid_df)),
            "covered_cells": int(covered_mask.sum()),
            "uncovered_cells": int((~covered_mask).sum()),
            "overlapping_cells": int(overlap_mask.sum()),
            "excluded_cells": int(excl_mask.sum()),
            "tier1_cells_total": int(tier1_mask.sum()),
            "tier1_cells_covered": int((covered_mask & tier1_mask).sum()),
            "mean_response_time_min": round(float(times.mean()), 2) if not times.empty else None,
            "p95_response_time_min": round(float(np.percentile(times, 95)), 2) if not times.empty else None,
            "max_response_time_min": round(float(times.max()), 2) if not times.empty else None,
            "mean_effective_road_km": round(float(eff_km.mean()), 2) if not eff_km.empty else None,
            "columns": list(grid_df.columns),
        }
    else:
        grid_coverage_summary = {
            "total_cells": 0,
            "covered_cells": 0,
            "uncovered_cells": 0,
            "overlapping_cells": 0,
            "excluded_cells": 0,
            "tier1_cells_total": 0,
            "tier1_cells_covered": 0,
            "mean_response_time_min": None,
            "p95_response_time_min": None,
            "max_response_time_min": None,
            "mean_effective_road_km": None,
            "columns": [],
        }

    base_records = (
        result.base_summary_df.to_dict(orient="records")
        if result.base_summary_df is not None and not result.base_summary_df.empty
        else []
    )
    cluster_records = (
        result.cluster_coverage_df.to_dict(orient="records")
        if result.cluster_coverage_df is not None and not result.cluster_coverage_df.empty
        else []
    )
    validation_records = (
        result.base_validations_df.to_dict(orient="records")
        if result.base_validations_df is not None and not result.base_validations_df.empty
        else []
    )

    payload = {
        "scenario_id": result.scenario_id,
        "scenario_name": result.scenario_name,
        "cache_key": result.cache_key,
        "dataset_fingerprint": result.dataset_fingerprint,
        "is_synthetic_scenario": bool(result.is_synthetic_scenario),
        "synthetic_banner": SYNTHETIC_BANNER,
        "config": result.parameters.to_dict(),
        "provenance": result.provenance_summary,
        "feasibility": result.feasibility_status,
        "violations": list(result.violation_reasons),
        "regional_summary": result.regional_summary,
        "demand_weight_meta": result.demand_weight_meta,
        "model_metrics_snapshot": result.model_metrics_snapshot,
        "base_sites": [b.to_dict() for b in result.base_sites],
        "base_validations": validation_records,
        "base_summary": base_records,
        "cluster_coverage": cluster_records,
        "grid_coverage_summary": grid_coverage_summary,
    }
    return _to_json_safe(payload)
