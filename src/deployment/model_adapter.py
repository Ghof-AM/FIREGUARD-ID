"""
Model Adapter for FIREGUARD ID v3 (`src/deployment/model_adapter.py`).

Unifies K-Means (k=3), HDBSCAN (density-based with noise=-1), and DEC (k=3)
under a single post-hoc interpretation contract:
- Never equates raw cluster_id numbers (0, 1, 2, ...) to risk or priority.
- Ranks non-noise clusters dynamically by multi-indicator fire activity means.
- Explicitly isolates HDBSCAN noise (-1) as density anomaly rather than low risk.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.deployment.schemas import MODEL_NAMES, DeploymentDataBundle

PROFILE_ACTIVITY_INDICATORS: tuple[str, ...] = (
    "mean_hotspot_density_km2",
    "mean_fire_days",
    "mean_active_years",
    "mean_frp_total_density_mw_km2",
)

HDBSCAN_NOISE_LABEL: str = "Noise (-1) — Isolated Low-Density / Extreme Anomaly"
HDBSCAN_NOISE_TIER: str = "Density Noise / Anomaly (Unassigned)"
HDBSCAN_NOISE_RGB: list[int] = [192, 38, 211]  # Distinct vivid magenta-violet

_MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "K-Means": {
        "cluster_col": "cluster_kmeans",
        "profile_model": "K-Means (k=3)",
        "comparison_model": "K-Means",
    },
    "HDBSCAN": {
        "cluster_col": "cluster_hdbscan",
        "profile_model": "HDBSCAN",
        "comparison_model": "HDBSCAN",
    },
    "DEC": {
        "cluster_col": "cluster_dec",
        "profile_model": "DEC (k=3)",
        "comparison_model": "Deep Embedded Clustering (DEC)",
    },
}

_THREE_TIER_PALETTE: list[list[int]] = [
    [34, 211, 238],  # Low Observed Activity: Tactical Cyan
    [245, 158, 11],  # Moderate / Recurrent: Tactical Amber
    [239, 68, 68],   # High / Chronic-Intense: Tactical Crimson
]

_MULTI_TIER_PALETTE: list[list[int]] = [
    [56, 189, 248],  # Sky Cyan (quietest / baseline)
    [34, 211, 238],  # Bright Cyan
    [20, 184, 166],  # Tactical Teal
    [16, 185, 129],  # Emerald Teal
    [234, 179, 8],   # Warm Yellow-Amber
    [245, 158, 11],  # Tactical Amber
    [249, 115, 22],  # Tactical Orange
    [239, 68, 68],   # Tactical Crimson (highest core activity)
]


def compute_cluster_activity_index(profiles_df: pd.DataFrame) -> pd.Series:
    """
    Computes a transparent composite activity index in [0.0, 1.0] per cluster row
    using equal-weighted log1p + min-max normalization over the 4 physical activity
    indicators (never raw cluster_id).
    """
    if profiles_df.empty:
        return pd.Series(dtype=float, index=profiles_df.index)

    missing = [col for col in PROFILE_ACTIVITY_INDICATORS if col not in profiles_df.columns]
    if missing:
        raise ValueError(f"profiles_df missing required activity indicator columns: {missing}")

    accum = np.zeros(len(profiles_df), dtype=float)
    weight = 1.0 / len(PROFILE_ACTIVITY_INDICATORS)
    for col in PROFILE_ACTIVITY_INDICATORS:
        vals = np.log1p(np.clip(profiles_df[col].to_numpy(dtype=float), a_min=0.0, a_max=None))
        vmin = float(vals.min())
        vmax = float(vals.max())
        if vmax - vmin > 1e-12:
            norm = (vals - vmin) / (vmax - vmin)
        else:
            norm = np.zeros_like(vals)
        accum += weight * norm

    return pd.Series(np.round(accum, 6), index=profiles_df.index, dtype=float)


def _assign_posthoc_tiers(profiles_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Ranks non-noise clusters dynamically from multi-indicator means and assigns
    interpretable post-hoc activity tiers plus composite rank order.
    """
    tiers = pd.Series(index=profiles_df.index, dtype=object)
    rank_order = pd.Series(-1, index=profiles_df.index, dtype=int)

    is_noise_mask = profiles_df["is_noise"].astype(bool)
    if is_noise_mask.any():
        tiers.loc[is_noise_mask] = HDBSCAN_NOISE_TIER

    core_idx = profiles_df.index[~is_noise_mask]
    n_core = len(core_idx)
    if n_core == 0:
        return tiers, rank_order

    core = profiles_df.loc[core_idx].copy()
    composite_rank = sum(
        core[col].astype(float).rank(method="min") for col in PROFILE_ACTIVITY_INDICATORS
    )
    core["_composite_rank"] = composite_rank
    sorted_idx = (
        core.sort_values(
            ["_composite_rank", "activity_index", "mean_hotspot_density_km2", "cluster_id"],
            ascending=[True, True, True, True],
        )
        .index.tolist()
    )

    if n_core == 3:
        three_names = [
            "Low Observed Activity",
            "Moderate / Recurrent",
            "High / Chronic-Intense",
        ]
        for pos, idx in enumerate(sorted_idx):
            tiers.loc[idx] = three_names[pos]
            rank_order.loc[idx] = pos
        return tiers, rank_order

    for pos, idx in enumerate(sorted_idx):
        rank_order.loc[idx] = pos
        row = profiles_df.loc[idx]
        if float(row["mean_hotspot_density_km2"]) == 0.0 and float(row["mean_fire_days"]) == 0.0:
            tiers.loc[idx] = "Zero-Detection Baseline"
            continue
        frac = pos / max(n_core - 1, 1)
        if frac < 0.45:
            tiers.loc[idx] = "Low Observed Activity"
        elif frac < 0.80:
            tiers.loc[idx] = "Moderate / Recurrent"
        else:
            tiers.loc[idx] = "High / Chronic-Intense"

    return tiers, rank_order


def _build_color_map(profiles_df: pd.DataFrame, rank_order: pd.Series) -> dict[int, list[int]]:
    """Builds deterministic tactical RGB colors ordered by post-hoc activity rank."""
    color_map: dict[int, list[int]] = {}
    core_rows = profiles_df[~profiles_df["is_noise"].astype(bool)]
    n_core = len(core_rows)

    palette = _THREE_TIER_PALETTE if n_core == 3 else _MULTI_TIER_PALETTE

    for idx, row in profiles_df.iterrows():
        cid = int(row["cluster_id"])
        if bool(row["is_noise"]) or cid == -1:
            color_map[cid] = list(HDBSCAN_NOISE_RGB)
            continue

        pos = int(rank_order.loc[idx])
        if n_core <= len(palette):
            if n_core == 3:
                color_map[cid] = list(palette[pos])
            else:
                scaled_idx = round(pos * (len(palette) - 1) / max(n_core - 1, 1)) if n_core > 1 else 0
                color_map[cid] = list(palette[int(scaled_idx)])
        else:
            # Deterministic linear interpolation across the tactical palette for N > 8
            t = pos / max(n_core - 1, 1)
            f_idx = t * (len(palette) - 1)
            lo = int(np.floor(f_idx))
            hi = min(lo + 1, len(palette) - 1)
            alpha = f_idx - lo
            rgb = [
                int(round((1.0 - alpha) * palette[lo][c] + alpha * palette[hi][c]))
                for c in range(3)
            ]
            color_map[cid] = rgb

    return color_map


def _extract_metrics_snapshot(bundle: DeploymentDataBundle, comparison_model: str) -> dict[str, Any]:
    """Extracts the matching experiment record and metrics from bundle.model_comparison."""
    comp = bundle.model_comparison or {}
    experiments = comp.get("experiments", [])
    matched: dict[str, Any] = {}
    for exp in experiments:
        if exp.get("model_name") == comparison_model:
            matched = exp
            break

    metrics = dict(matched.get("metrics", {}))
    snapshot: dict[str, Any] = {
        "experiment_id": matched.get("experiment_id"),
        "model_name": matched.get("model_name", comparison_model),
        "evaluation_scope": matched.get("evaluation_scope"),
        "hyperparameters": dict(matched.get("hyperparameters", {})),
        "runtime_seconds": matched.get("runtime_seconds"),
        "execution_status": matched.get("execution_status"),
        "metrics": metrics,
    }
    for key, val in metrics.items():
        if key not in snapshot:
            snapshot[key] = val
    return snapshot


def get_model_view(bundle: DeploymentDataBundle, model_name: str) -> dict[str, Any]:
    """
    Returns an interpretable, 1:1 grid-aligned view for one of ("K-Means", "HDBSCAN", "DEC").

    Raises:
        ValueError: If `model_name` is unsupported or required cluster artifacts are missing.
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model_name `{model_name}`; expected one of {MODEL_NAMES}.")

    spec = _MODEL_REGISTRY[model_name]
    cluster_col = spec["cluster_col"]
    if cluster_col not in bundle.grid_df.columns:
        raise ValueError(f"Cluster column `{cluster_col}` not found in bundle.grid_df.")

    clusters_series = bundle.grid_df[cluster_col].astype(int).copy()
    clusters_series.name = cluster_col

    raw_profiles = bundle.cluster_profiles_df
    profiles_df = raw_profiles[raw_profiles["model"] == spec["profile_model"]].copy()
    if profiles_df.empty:
        raise ValueError(
            f"No cluster profile rows found for model `{spec['profile_model']}` in cluster_profiles_df."
        )

    profiles_df["cluster_id"] = profiles_df["cluster_id"].astype(int)
    if "is_noise" in profiles_df.columns:
        profiles_df["is_noise"] = profiles_df["is_noise"].astype(bool) | (profiles_df["cluster_id"] == -1)
    else:
        profiles_df["is_noise"] = profiles_df["cluster_id"] == -1

    profiles_df["activity_index"] = compute_cluster_activity_index(profiles_df)
    posthoc_tier, rank_order = _assign_posthoc_tiers(profiles_df)
    profiles_df["posthoc_tier"] = posthoc_tier
    profiles_df["label_display"] = [
        HDBSCAN_NOISE_LABEL
        if (bool(row["is_noise"]) or int(row["cluster_id"]) == -1)
        else f"Cluster {int(row['cluster_id'])} — {row['posthoc_tier']}"
        for _, row in profiles_df.iterrows()
    ]
    profiles_df["_rank_order"] = rank_order
    profiles_df = (
        profiles_df.sort_values(["is_noise", "_rank_order", "cluster_id"], ascending=[True, True, True])
        .drop(columns=["_rank_order"])
        .reset_index(drop=True)
    )

    # Recompute rank_order indexed on the sorted profiles_df for color assignment
    _, sorted_rank_order = _assign_posthoc_tiers(profiles_df)
    color_map = _build_color_map(profiles_df, sorted_rank_order)

    cid_to_label = {int(r["cluster_id"]): str(r["label_display"]) for _, r in profiles_df.iterrows()}
    unmapped = set(clusters_series.unique().tolist()) - set(cid_to_label.keys())
    if unmapped:
        raise ValueError(f"Unmapped cluster IDs {sorted(unmapped)} for model `{model_name}`.")

    labels_display = clusters_series.map(cid_to_label).astype(str)
    labels_display.name = f"{cluster_col}_label_display"

    n_total = len(clusters_series)
    n_noise = int((clusters_series == -1).sum())
    noise_pct = round(100.0 * n_noise / max(n_total, 1), 2)
    n_clusters = int(sum(~profiles_df["is_noise"].astype(bool)))

    # Build hotspot_cluster_summary directly from bundle.grid_df joined with post-hoc labels
    grid = bundle.grid_df
    total_hotspots_all = max(int(grid["hotspot_count"].sum()), 1) if "hotspot_count" in grid.columns else 1
    tier1_mask = (
        grid["priority_class"].astype(str).str.startswith("Tier 1")
        if "priority_class" in grid.columns
        else pd.Series(False, index=grid.index)
    )

    summary_rows: list[dict[str, Any]] = []
    for _, prof_row in profiles_df.iterrows():
        cid = int(prof_row["cluster_id"])
        cmask = clusters_series == cid
        n_cells = int(cmask.sum())
        tot_hs = int(grid.loc[cmask, "hotspot_count"].sum()) if "hotspot_count" in grid.columns else 0
        t1_cells = int(tier1_mask.loc[cmask].sum())
        summary_rows.append(
            {
                "cluster_id": cid,
                "label_display": str(prof_row["label_display"]),
                "is_noise": bool(prof_row["is_noise"]),
                "posthoc_tier": str(prof_row["posthoc_tier"]),
                "activity_index": float(prof_row["activity_index"]),
                "n_cells": n_cells,
                "cell_share_pct": round(100.0 * n_cells / max(n_total, 1), 2),
                "total_hotspots": tot_hs,
                "hotspot_share_pct": round(100.0 * tot_hs / total_hotspots_all, 2),
                "tier1_cells": t1_cells,
            }
        )
    hotspot_cluster_summary = pd.DataFrame(summary_rows)

    metrics_snapshot = _extract_metrics_snapshot(bundle, spec["comparison_model"])

    return {
        "model_name": model_name,
        "cluster_col": cluster_col,
        "clusters_series": clusters_series,
        "labels_display": labels_display,
        "profiles_df": profiles_df,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_pct": noise_pct,
        "color_map": color_map,
        "metrics_snapshot": metrics_snapshot,
        "hotspot_cluster_summary": hotspot_cluster_summary,
    }
