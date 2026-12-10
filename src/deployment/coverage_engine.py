"""
Spatial Coverage & Response-Time Proxy Engine (`src/deployment/coverage_engine.py`).

Evaluates cell-by-cell coverage, overlap counts, nearest-base demand assignment,
and cluster-stratified coverage summaries across Riau's 853 analytical grid cells
using `src.optimization.common.compute_travel_matrix` (WGS84 haversine * detour / speed).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.deployment.schemas import BaseSite, DeploymentDataBundle, DeploymentParameters
from src.optimization.common import compute_travel_matrix

DISTANCE_PROXY_LABEL = "ESTIMATED RESPONSE TIME (Haversine * detour / speed proxy)"

BASE_COVERAGE_COLUMNS: tuple[str, ...] = (
    "base_id",
    "name",
    "site_category",
    "capacity_tier",
    "latitude",
    "longitude",
    "land_rep_lat",
    "land_rep_lon",
    "grid_id",
    "nearest_grid_id",
    "covered_cells",
    "covered_demand",
    "tier1_cells_covered",
    "overlapping_cells",
    "mean_response_time_min",
    "max_response_time_min",
    "assigned_demand_nearest",
    "assigned_priority_demand",
    "assigned_cells_nearest",
    "dominant_cluster_in_coverage",
    "priority_score",
    "frp_total_density_mw_km2",
    "is_synthetic_scenario",
    "source_note",
    "coords_valid",
    "in_riau_boundary",
    "nearest_grid_dist_km",
    "grid_riau_area_fraction",
    "peat_area_ratio",
    "osm_dist_nearest_fire_station_km",
    "nearest_osm_station_km",
    "min_inter_base_km",
    "overlap_warning",
    "site_feasibility_flag",
    "is_valid_for_eval",
    "validation_note",
)


def _resolve_excluded_mask(
    n_cells: int,
    cluster_ids: np.ndarray,
    model_name: str,
    demand_meta: dict[str, Any],
    params: DeploymentParameters,
) -> np.ndarray:
    """Resolves boolean mask of grid cells excluded from the demand objective."""
    raw_mask = demand_meta.get("excluded_mask")
    if raw_mask is not None:
        arr = np.asarray(raw_mask, dtype=bool)
        if arr.shape == (n_cells,):
            return arr
    if model_name == "HDBSCAN" and params.noise_policy == "exclude_noise":
        return cluster_ids == -1
    return np.zeros(n_cells, dtype=bool)


def _build_cluster_coverage_df(
    cluster_ids: np.ndarray,
    labels_display: np.ndarray,
    demand_arr: np.ndarray,
    is_covered: np.ndarray,
    is_tier1: np.ndarray,
) -> pd.DataFrame:
    """Aggregates cell and demand coverage statistics per model cluster (incl. -1 noise)."""
    rows: list[dict[str, Any]] = []
    for cid in sorted(np.unique(cluster_ids).tolist()):
        cid_int = int(cid)
        mask = cluster_ids == cid_int
        n_cells = int(np.sum(mask))
        cov_cells = int(np.sum(mask & is_covered))
        uncov_cells = n_cells - cov_cells
        tot_demand = float(np.sum(demand_arr[mask]))
        cov_demand = float(np.sum(demand_arr[mask & is_covered]))
        t1_cells = int(np.sum(mask & is_tier1))
        t1_cov = int(np.sum(mask & is_tier1 & is_covered))
        lbl = str(labels_display[mask][0]) if n_cells > 0 else f"Cluster {cid_int}"
        rows.append(
            {
                "cluster_id": cid_int,
                "label_display": lbl,
                "is_noise": bool(cid_int == -1),
                "n_cells": n_cells,
                "covered_cells": cov_cells,
                "uncovered_cells": uncov_cells,
                "total_demand": round(tot_demand, 6),
                "covered_demand": round(cov_demand, 6),
                "coverage_pct": round(100.0 * cov_cells / n_cells, 2) if n_cells > 0 else 0.0,
                "demand_coverage_pct": (
                    round(100.0 * cov_demand / tot_demand, 2) if tot_demand > 0.0 else 0.0
                ),
                "tier1_cells": t1_cells,
                "tier1_covered": t1_cov,
            }
        )
    return pd.DataFrame(rows)


def _dominant_cluster_label(
    cov_mask: np.ndarray,
    cluster_ids: np.ndarray,
    labels_display: np.ndarray,
) -> str:
    """Returns the display label of the most frequent cluster inside `cov_mask`."""
    if not np.any(cov_mask):
        return "None (0 covered cells)"
    sub_cids = cluster_ids[cov_mask]
    unique_cids, counts = np.unique(sub_cids, return_counts=True)
    # Sort deterministically by count descending, then cluster_id ascending
    best_idx = int(sorted(range(len(unique_cids)), key=lambda k: (-counts[k], unique_cids[k]))[0])
    best_cid = int(unique_cids[best_idx])
    match = labels_display[cov_mask & (cluster_ids == best_cid)]
    return str(match[0]) if len(match) > 0 else f"Cluster {best_cid}"


def evaluate_coverage(
    bundle: DeploymentDataBundle,
    base_sites: list[BaseSite],
    base_validations_df: pd.DataFrame,
    model_view: dict[str, Any],
    demand_weights: pd.Series,
    demand_meta: dict[str, Any],
    params: DeploymentParameters,
) -> dict[str, Any]:
    """
    Evaluates coverage, response times, overlap counts, nearest-base demand assignment,
    and cluster/regional summaries across all 853 Riau grid cells for valid bases.
    """
    grid_df = bundle.grid_df
    n_cells = len(grid_df)

    clusters_series = model_view["clusters_series"]
    labels_series = model_view["labels_display"]
    model_name = str(model_view.get("model_name", params.model_name))

    cluster_ids = clusters_series.to_numpy(dtype=int)
    labels_arr = labels_series.astype(str).to_numpy()
    demand_arr = pd.Series(demand_weights).to_numpy(dtype=float)
    baseline_prio = grid_df["priority_score"].to_numpy(dtype=float)
    is_tier1 = grid_df["priority_class"].astype(str).str.startswith("Tier 1").to_numpy()
    is_hdbscan_noise = (
        (cluster_ids == -1)
        if model_name.upper().startswith("HDBSCAN")
        else np.zeros(n_cells, dtype=bool)
    )
    excluded_mask = _resolve_excluded_mask(n_cells, cluster_ids, model_name, demand_meta, params)

    if base_validations_df is not None and not base_validations_df.empty:
        valid_mask = base_validations_df["is_valid_for_eval"].astype(bool)
        valid_val_df = base_validations_df.loc[valid_mask].copy().reset_index(drop=True)
        n_rejected = int((~valid_mask).sum())
    else:
        valid_val_df = pd.DataFrame(columns=list(base_validations_df.columns) if base_validations_df is not None else [])
        n_rejected = 0

    n_valid = len(valid_val_df)

    if n_valid == 0:
        geo_km = np.empty((n_cells, 0), dtype=float)
        eff_km = np.empty((n_cells, 0), dtype=float)
        travel_min = np.empty((n_cells, 0), dtype=float)

        assigned_base_id = np.full(n_cells, None, dtype=object)
        nearest_geo = np.full(n_cells, np.nan, dtype=float)
        nearest_eff = np.full(n_cells, np.nan, dtype=float)
        est_time = np.full(n_cells, np.nan, dtype=float)
        within_radius = np.zeros(n_cells, dtype=bool)
        within_time = np.zeros(n_cells, dtype=bool)
        cover_count = np.zeros(n_cells, dtype=int)
        is_covered = np.zeros(n_cells, dtype=bool)
        is_overlap = np.zeros(n_cells, dtype=bool)
        base_coverage_df = pd.DataFrame(columns=list(BASE_COVERAGE_COLUMNS))
    else:
        valid_for_matrix = valid_val_df.copy()
        valid_for_matrix["land_rep_lat"] = valid_for_matrix["latitude"].astype(float)
        valid_for_matrix["land_rep_lon"] = valid_for_matrix["longitude"].astype(float)

        geo_km, eff_km, travel_min = compute_travel_matrix(
            grid_df,
            valid_for_matrix,
            detour_factor=float(params.detour_factor),
            speed_kmh=float(params.avg_response_speed_kmh),
        )

        within_rad_mat = eff_km <= float(params.coverage_radius_km)
        within_time_mat = travel_min <= float(params.response_time_threshold_min)
        covered_mat = within_rad_mat & within_time_mat

        cover_count = np.sum(covered_mat, axis=1).astype(int)
        is_covered = cover_count >= 1
        is_overlap = cover_count >= 2
        within_radius = np.any(within_rad_mat, axis=1)
        within_time = np.any(within_time_mat, axis=1)

        nearest_idx = np.argmin(eff_km, axis=1)
        row_arange = np.arange(n_cells)
        nearest_geo = geo_km[row_arange, nearest_idx]
        nearest_eff = eff_km[row_arange, nearest_idx]
        est_time = travel_min[row_arange, nearest_idx]
        valid_base_ids = valid_val_df["base_id"].astype(str).to_numpy()
        assigned_base_id = valid_base_ids[nearest_idx]

        # Lookup grid attributes at each base's nearest grid cell for optimization continuity
        grid_lookup = grid_df.set_index("grid_id")
        base_rows: list[dict[str, Any]] = []
        for j in range(n_valid):
            vrow = valid_val_df.iloc[j]
            cov_j = covered_mat[:, j]
            near_j = nearest_idx == j
            cov_cells_j = int(np.sum(cov_j))
            cov_demand_j = float(np.sum(demand_arr[cov_j]))
            t1_cov_j = int(np.sum(cov_j & is_tier1))
            ov_cells_j = int(np.sum(cov_j & is_overlap))
            if cov_cells_j > 0:
                times_j = travel_min[cov_j, j]
                mean_t_j = round(float(np.mean(times_j)), 2)
                max_t_j = round(float(np.max(times_j)), 2)
            else:
                mean_t_j = float("nan")
                max_t_j = float("nan")

            near_cells_j = int(np.sum(near_j))
            near_demand_j = float(np.sum(demand_arr[near_j]))
            ngid = vrow["nearest_grid_id"]
            if ngid is not None and ngid in grid_lookup.index:
                g_prio = float(grid_lookup.loc[ngid, "priority_score"])
                g_frp = (
                    float(grid_lookup.loc[ngid, "frp_total_density_mw_km2"])
                    if "frp_total_density_mw_km2" in grid_lookup.columns
                    else g_prio
                )
            else:
                g_prio = 0.0
                g_frp = 0.0

            rec = vrow.to_dict()
            rec.update(
                {
                    "land_rep_lat": float(vrow["latitude"]),
                    "land_rep_lon": float(vrow["longitude"]),
                    "grid_id": ngid,
                    "covered_cells": cov_cells_j,
                    "covered_demand": round(cov_demand_j, 6),
                    "tier1_cells_covered": t1_cov_j,
                    "overlapping_cells": ov_cells_j,
                    "mean_response_time_min": mean_t_j,
                    "max_response_time_min": max_t_j,
                    "assigned_demand_nearest": round(near_demand_j, 6),
                    "assigned_priority_demand": round(near_demand_j, 6),
                    "assigned_cells_nearest": near_cells_j,
                    "dominant_cluster_in_coverage": _dominant_cluster_label(cov_j, cluster_ids, labels_arr),
                    "priority_score": round(g_prio, 6),
                    "frp_total_density_mw_km2": round(g_frp, 6),
                }
            )
            base_rows.append(rec)

        base_coverage_df = pd.DataFrame(base_rows)
        ordered_cols = [c for c in BASE_COVERAGE_COLUMNS if c in base_coverage_df.columns]
        extra_cols = [c for c in base_coverage_df.columns if c not in ordered_cols]
        base_coverage_df = base_coverage_df[ordered_cols + extra_cols]

    grid_coverage_df = pd.DataFrame(
        {
            "grid_id": grid_df["grid_id"].to_numpy(),
            "lon_min": grid_df["lon_min"].to_numpy(dtype=float),
            "lon_max": grid_df["lon_max"].to_numpy(dtype=float),
            "lat_min": grid_df["lat_min"].to_numpy(dtype=float),
            "lat_max": grid_df["lat_max"].to_numpy(dtype=float),
            "center_lon": grid_df["center_lon"].to_numpy(dtype=float),
            "center_lat": grid_df["center_lat"].to_numpy(dtype=float),
            "land_rep_lon": grid_df["land_rep_lon"].to_numpy(dtype=float),
            "land_rep_lat": grid_df["land_rep_lat"].to_numpy(dtype=float),
            "riau_area_fraction": grid_df["riau_area_fraction"].to_numpy(dtype=float),
            "cluster_id": cluster_ids,
            "labels_display": labels_arr,
            "is_hdbscan_noise": is_hdbscan_noise,
            "demand_weight": np.round(demand_arr, 6),
            "priority_score": np.round(baseline_prio, 6),
            "priority_class": grid_df["priority_class"].astype(str).to_numpy(),
            "priority_rank": grid_df["priority_rank"].to_numpy(dtype=int),
            "hotspot_count": grid_df["hotspot_count"].to_numpy(dtype=int),
            "fire_days": grid_df["fire_days"].to_numpy(dtype=int),
            "hotspot_density_km2": (
                grid_df["hotspot_density_km2"].to_numpy(dtype=float)
                if "hotspot_density_km2" in grid_df.columns
                else np.full(n_cells, np.nan)
            ),
            "frp_total_density_mw_km2": (
                grid_df["frp_total_density_mw_km2"].to_numpy(dtype=float)
                if "frp_total_density_mw_km2" in grid_df.columns
                else np.full(n_cells, np.nan)
            ),
            "vulnerability_score": grid_df["vulnerability_score"].to_numpy(dtype=float),
            "vulnerability_class": grid_df["vulnerability_class"].astype(str).to_numpy(),
            "dem_glo90_mean_m": (
                grid_df["dem_glo90_mean_m"].to_numpy(dtype=float)
                if "dem_glo90_mean_m" in grid_df.columns
                else np.full(n_cells, np.nan)
            ),
            "peat_area_ratio": (
                grid_df["peat_area_ratio"].to_numpy(dtype=float)
                if "peat_area_ratio" in grid_df.columns
                else np.full(n_cells, np.nan)
            ),
            "assigned_base_id": assigned_base_id,
            "nearest_geodesic_km": np.round(nearest_geo, 4),
            "nearest_effective_road_km": np.round(nearest_eff, 4),
            "estimated_response_time_min": np.round(est_time, 2),
            "within_radius": within_radius.astype(bool),
            "within_time": within_time.astype(bool),
            "cover_count": cover_count,
            "is_covered": is_covered.astype(bool),
            "is_overlapping_coverage": is_overlap.astype(bool),
            "excluded_from_objective": excluded_mask.astype(bool),
            "qa_interpretation_caveat": (
                grid_df["qa_interpretation_caveat"].astype(str).to_numpy()
                if "qa_interpretation_caveat" in grid_df.columns
                else np.full(n_cells, "", dtype=object)
            ),
        }
    )

    cluster_coverage_df = _build_cluster_coverage_df(
        cluster_ids=cluster_ids,
        labels_display=labels_arr,
        demand_arr=demand_arr,
        is_covered=is_covered,
        is_tier1=is_tier1,
    )

    total_demand = float(np.sum(demand_arr))
    covered_demand = float(np.sum(demand_arr[is_covered]))
    unserved_demand = max(0.0, total_demand - covered_demand)
    covered_cells = int(np.sum(is_covered))
    uncovered_cells = n_cells - covered_cells
    overlap_cells = int(np.sum(is_overlap))
    tier1_total = int(np.sum(is_tier1))
    tier1_covered = int(np.sum(is_tier1 & is_covered))
    noise_cells = int(np.sum(is_hdbscan_noise))
    noise_covered = int(np.sum(is_hdbscan_noise & is_covered))
    non_noise_cells = n_cells - noise_cells
    non_noise_covered = int(np.sum((~is_hdbscan_noise) & is_covered))

    regional_summary: dict[str, Any] = {
        "model_name": model_name,
        "evaluation_mode": str(params.evaluation_mode),
        "noise_policy": str(params.noise_policy),
        "separate_noise_evaluation": bool(demand_meta.get("separate_noise_evaluation", False)),
        "n_input_bases": int(len(base_sites)),
        "n_valid_bases": int(n_valid),
        "n_rejected_bases": int(n_rejected),
        "total_cells": int(n_cells),
        "active_cells": int(n_cells - np.sum(excluded_mask)),
        "excluded_cells": int(np.sum(excluded_mask)),
        "covered_cells": covered_cells,
        "uncovered_cells": uncovered_cells,
        "coverage_pct": round(100.0 * covered_cells / n_cells, 2) if n_cells > 0 else 0.0,
        "total_demand": round(total_demand, 6),
        "covered_demand": round(covered_demand, 6),
        "unserved_demand": round(unserved_demand, 6),
        "demand_coverage_pct": (
            round(100.0 * covered_demand / total_demand, 2) if total_demand > 0.0 else 0.0
        ),
        "baseline_total_priority": round(float(np.sum(baseline_prio)), 6),
        "baseline_covered_priority": round(float(np.sum(baseline_prio[is_covered])), 6),
        "baseline_priority_coverage_pct": (
            round(100.0 * float(np.sum(baseline_prio[is_covered])) / float(np.sum(baseline_prio)), 2)
            if float(np.sum(baseline_prio)) > 0.0
            else 0.0
        ),
        "tier1_total_cells": tier1_total,
        "tier1_covered_cells": tier1_covered,
        "tier1_coverage_pct": round(100.0 * tier1_covered / max(tier1_total, 1), 2),
        "overlap_cells": overlap_cells,
        "overlap_pct": round(100.0 * overlap_cells / n_cells, 2) if n_cells > 0 else 0.0,
        "mean_geodesic_km": round(float(np.mean(nearest_geo)), 2) if n_valid > 0 else None,
        "mean_effective_road_km": round(float(np.mean(nearest_eff)), 2) if n_valid > 0 else None,
        "p95_effective_road_km": round(float(np.percentile(nearest_eff, 95)), 2) if n_valid > 0 else None,
        "max_effective_road_km": round(float(np.max(nearest_eff)), 2) if n_valid > 0 else None,
        "mean_response_time_min": round(float(np.mean(est_time)), 2) if n_valid > 0 else None,
        "p95_response_time_min": round(float(np.percentile(est_time, 95)), 2) if n_valid > 0 else None,
        "max_response_time_min": round(float(np.max(est_time)), 2) if n_valid > 0 else None,
        "noise_cells": noise_cells,
        "noise_covered_cells": noise_covered,
        "noise_coverage_pct": (
            round(100.0 * noise_covered / noise_cells, 2) if noise_cells > 0 else 0.0
        ),
        "noise_total_demand": round(float(np.sum(demand_arr[is_hdbscan_noise])), 6),
        "noise_covered_demand": round(float(np.sum(demand_arr[is_hdbscan_noise & is_covered])), 6),
        "noise_baseline_priority": round(float(np.sum(baseline_prio[is_hdbscan_noise])), 6),
        "noise_covered_baseline_priority": round(
            float(np.sum(baseline_prio[is_hdbscan_noise & is_covered])), 6
        ),
        "non_noise_cells": non_noise_cells,
        "non_noise_covered_cells": non_noise_covered,
        "non_noise_coverage_pct": (
            round(100.0 * non_noise_covered / max(non_noise_cells, 1), 2)
        ),
        "coverage_radius_km": float(params.coverage_radius_km),
        "response_time_threshold_min": float(params.response_time_threshold_min),
        "detour_factor": float(params.detour_factor),
        "avg_response_speed_kmh": float(params.avg_response_speed_kmh),
        "distance_proxy_label": DISTANCE_PROXY_LABEL,
        "is_synthetic_scenario": True,
    }

    return {
        "distance_matrix_km": geo_km,
        "effective_road_km": eff_km,
        "travel_time_min": travel_min,
        "grid_coverage_df": grid_coverage_df,
        "base_coverage_df": base_coverage_df,
        "cluster_coverage_df": cluster_coverage_df,
        "regional_summary": regional_summary,
        "n_input_bases": int(len(base_sites)),
        "n_valid_bases": int(n_valid),
        "n_rejected_bases": int(n_rejected),
    }
