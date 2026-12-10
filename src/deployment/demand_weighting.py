"""
Demand Weighting Service for FIREGUARD ID v3 (`src/deployment/demand_weighting.py`).

Implements two strictly separated evaluation paradigms:
- Mode A — Shared Priority Baseline: uses `priority_score` unchanged across all
  clustering models for apples-to-apples base comparison (subject to HDBSCAN noise_policy).
- Mode B — Model-Aware Demand: derives a transparent post-hoc cluster activity factor
  in [0, 1] from the selected model's cluster profiles (never raw cluster_id), blends
  50/50 with baseline priority, and rescales positive weights so total demand equals
  baseline total priority (preserving budget/capacity comparability).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.deployment.model_adapter import (
    PROFILE_ACTIVITY_INDICATORS,
    compute_cluster_activity_index,
)
from src.deployment.schemas import (
    EVALUATION_MODES,
    NOISE_POLICIES,
    DeploymentDataBundle,
)

MODE_A: str = EVALUATION_MODES[0]
MODE_B: str = EVALUATION_MODES[1]


def _build_per_cluster_summary(
    grid_df: pd.DataFrame,
    clusters_series: pd.Series,
    profiles_df: pd.DataFrame,
    baseline: pd.Series,
    weights: pd.Series,
    activity_map: dict[int, float],
    exclude_mask: pd.Series,
) -> dict[int, dict[str, Any]]:
    total_w = float(weights.sum())
    per_cluster: dict[int, dict[str, Any]] = {}

    for _, row in profiles_df.iterrows():
        cid = int(row["cluster_id"])
        cmask = clusters_series == cid
        n_cells = int(cmask.sum())
        cid_excluded = bool(exclude_mask.loc[cmask].all()) if n_cells > 0 else False
        w_sum = float(weights.loc[cmask].sum())
        per_cluster[cid] = {
            "cluster_id": cid,
            "label_display": str(row.get("label_display", f"Cluster {cid}")),
            "is_noise": bool(row.get("is_noise", cid == -1)),
            "excluded": cid_excluded,
            "n_cells": n_cells,
            "activity_factor": round(float(activity_map.get(cid, 0.0)), 6),
            "baseline_mean_priority": round(float(baseline.loc[cmask].mean()), 6) if n_cells > 0 else 0.0,
            "baseline_total_priority": round(float(baseline.loc[cmask].sum()), 6),
            "mean_demand_weight": round(float(weights.loc[cmask].mean()), 6) if n_cells > 0 else 0.0,
            "total_demand_weight": round(w_sum, 6),
            "demand_share_pct": round(100.0 * w_sum / total_w, 2) if total_w > 0.0 else 0.0,
        }

    return per_cluster


def compute_demand_weights(
    bundle: DeploymentDataBundle,
    model_view: dict[str, Any],
    evaluation_mode: str,
    noise_policy: str = "include_as_demand",
) -> tuple[pd.Series, dict[str, Any]]:
    """
    Computes cell-level deployment demand weights aligned to `bundle.grid_df`
    alongside full provenance metadata.

    Raises:
        ValueError: If `evaluation_mode` or `noise_policy` is invalid.
    """
    if evaluation_mode not in EVALUATION_MODES:
        raise ValueError(f"Unsupported evaluation_mode `{evaluation_mode}`; expected one of {EVALUATION_MODES}.")
    if noise_policy not in NOISE_POLICIES:
        raise ValueError(f"Unsupported noise_policy `{noise_policy}`; expected one of {NOISE_POLICIES}.")
    if "priority_score" not in bundle.grid_df.columns:
        raise ValueError("bundle.grid_df must contain `priority_score`.")

    model_name = str(model_view["model_name"])
    clusters_series: pd.Series = model_view["clusters_series"].astype(int)
    profiles_df: pd.DataFrame = model_view["profiles_df"]

    baseline = bundle.grid_df["priority_score"].astype(float).copy()
    baseline_total = float(baseline.sum())
    baseline_mean = float(baseline.mean()) if len(baseline) > 0 else 0.0

    # HDBSCAN noise mask (-1); non-HDBSCAN models have 0 noise cells
    if model_name == "HDBSCAN":
        if "is_hdbscan_noise" in bundle.grid_df.columns:
            is_noise_mask = bundle.grid_df["is_hdbscan_noise"].astype(bool) | (clusters_series == -1)
        else:
            is_noise_mask = clusters_series == -1
    else:
        is_noise_mask = pd.Series(False, index=bundle.grid_df.index, dtype=bool)

    exclude_mask = (
        is_noise_mask.copy()
        if (model_name == "HDBSCAN" and noise_policy == "exclude_noise")
        else pd.Series(False, index=bundle.grid_df.index, dtype=bool)
    )
    separate_noise_evaluation = bool(model_name == "HDBSCAN" and noise_policy == "evaluate_separately")

    # Compute transparent post-hoc cluster activity factor in [0, 1] from profiles_df
    activity_series = compute_cluster_activity_index(profiles_df)
    activity_map = {
        int(cid): float(act)
        for cid, act in zip(profiles_df["cluster_id"].astype(int), activity_series)
    }

    if evaluation_mode == MODE_A:
        weights = baseline.copy()
        if exclude_mask.any():
            weights.loc[exclude_mask] = 0.0
        rescale_factor = 1.0
        factor_weights: dict[str, float] = {"priority_score": 1.0}
        formula_description = (
            "Mode A (Shared Priority Baseline): w_i = priority_score_i unchanged across models"
            + ("; HDBSCAN noise (-1) set to 0.0 (excluded)" if exclude_mask.any() else "")
            + ("; HDBSCAN noise (-1) kept in demand and tracked separately" if separate_noise_evaluation else "")
            + "."
        )
    else:
        # Mode B: 0.50 * baseline + 0.50 * cluster_profile_factor * mean(priority_score),
        # then rescale positive weights to preserve baseline total demand.
        cell_activity = clusters_series.map(activity_map).astype(float)
        if cell_activity.isna().any():
            raise ValueError("Missing cluster activity factor for one or more grid cells.")

        raw_weights = 0.50 * baseline + 0.50 * cell_activity * baseline_mean
        if exclude_mask.any():
            raw_weights.loc[exclude_mask] = 0.0

        pos_mask = (~exclude_mask) & (raw_weights > 0.0)
        pos_sum = float(raw_weights.loc[pos_mask].sum())
        if pos_sum > 0.0 and baseline_total > 0.0:
            rescale_factor = baseline_total / pos_sum
            weights = raw_weights * rescale_factor
            weights.loc[exclude_mask] = 0.0
        else:
            rescale_factor = 1.0
            weights = raw_weights.copy()

        factor_weights = {col: 0.25 for col in PROFILE_ACTIVITY_INDICATORS}
        formula_description = (
            "Mode B (Model-Aware Demand): cluster_factor_c = mean_j(minmax(log1p(indicator_{c,j}))) "
            "over [mean_hotspot_density_km2, mean_fire_days, mean_active_years, mean_frp_total_density_mw_km2]; "
            "raw_i = 0.50 * priority_score_i + 0.50 * cluster_factor_{c(i)} * mean(priority_score); "
            "rescaled positive weights so sum(w_i) == sum(priority_score)"
            + (" with HDBSCAN noise (-1) zeroed before rescaling" if exclude_mask.any() else "")
            + (" with HDBSCAN noise (-1) evaluated separately" if separate_noise_evaluation else "")
            + "."
        )

    weights = weights.astype(float)
    weights.name = "demand_weight"

    per_cluster_weights = _build_per_cluster_summary(
        grid_df=bundle.grid_df,
        clusters_series=clusters_series,
        profiles_df=profiles_df,
        baseline=baseline,
        weights=weights,
        activity_map=activity_map,
        exclude_mask=exclude_mask,
    )

    meta: dict[str, Any] = {
        "mode": evaluation_mode,
        "model_name": model_name,
        "noise_policy": noise_policy,
        "separate_noise_evaluation": separate_noise_evaluation,
        "excluded_mask": [bool(x) for x in exclude_mask.tolist()],
        "excluded_cells": int(exclude_mask.sum()),
        "baseline_total_demand": round(baseline_total, 6),
        "total_demand": round(float(weights.sum()), 6),
        "rescale_factor": round(float(rescale_factor), 6),
        "blend_weights": (
            {"baseline_priority": 1.0, "cluster_activity": 0.0}
            if evaluation_mode == MODE_A
            else {"baseline_priority": 0.50, "cluster_activity": 0.50}
        ),
        "factor_weights": factor_weights,
        "per_cluster_weights": per_cluster_weights,
        "formula_description": formula_description,
    }

    return weights, meta
