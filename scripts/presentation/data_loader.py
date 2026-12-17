"""Load verified metrics, distributions, and OR results directly from repository artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


BASELINE_FEATURES = [
    "hotspot_density_km2",
    "fire_days",
    "active_years_count",
    "frp_total_density_mw_km2",
]

FEATURE_META = {
    "hotspot_density_km2": {
        "label": "Kepadatan Hotspot",
        "unit": "titik / km2",
        "transform": "log1p + StandardScaler",
        "role": "Intensitas spasial titik api",
    },
    "fire_days": {
        "label": "Hari Aktif Api",
        "unit": "hari (2021-2025)",
        "transform": "log1p + StandardScaler",
        "role": "Persistensi temporal kebakaran",
    },
    "active_years_count": {
        "label": "Tahun Aktif",
        "unit": "tahun (0..5)",
        "transform": "Linear + StandardScaler (Tanpa log1p)",
        "role": "Kekronisan multi-tahun",
    },
    "frp_total_density_mw_km2": {
        "label": "Kepadatan Energi FRP",
        "unit": "MW / km2",
        "transform": "log1p + StandardScaler",
        "role": "Intensitas energi radiatif api",
    },
}


@dataclass(frozen=True)
class PresentationContext:
    """All verified metrics and tables computed strictly from repo artifacts."""

    repo_root: Path
    data_quality: dict[str, Any]
    sources_cfg: dict[str, Any]
    features_base_cfg: dict[str, Any]
    features_ext_cfg: dict[str, Any]
    models_cfg: dict[str, Any]
    opt_cfg: dict[str, Any]
    model_comparison_df: pd.DataFrame
    model_comparison_v2: dict[str, Any]
    kmeans_exp: dict[str, Any]
    hdbscan_exp: dict[str, Any]
    dec_exp: dict[str, Any]
    cluster_profiles_df: pd.DataFrame
    prioritization_summary: dict[str, Any]
    m1_summary: dict[str, Any]
    m2_summary: dict[str, Any]
    m3_summary: dict[str, Any]
    m4_summary: dict[str, Any]
    m5_summary: dict[str, Any]
    m6_summary: dict[str, Any]
    m1_sweep_df: pd.DataFrame
    m6_pareto_df: pd.DataFrame
    analytical_df: pd.DataFrame
    scaled_df: pd.DataFrame
    priorities_df: pd.DataFrame
    kmeans_assign_df: pd.DataFrame
    hotspots_clipped_df: pd.DataFrame
    benchmark_v3: dict[str, Any]
    feature_stats_df: pd.DataFrame
    imbalance_summary: dict[str, Any]
    error_summary: dict[str, Any]
    annual_counts: list[tuple[int, int]]
    monthly_counts: list[tuple[int, int]]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _compute_feature_stats(
    analytical_df: pd.DataFrame, scaled_df: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in BASELINE_FEATURES:
        raw = analytical_df[col].astype(float)
        trans = raw if col == "active_years_count" else np.log1p(raw)
        sc = scaled_df[f"{col}_scaled"].astype(float)
        meta = FEATURE_META[col]
        rows.append(
            {
                "feature": col,
                "label": meta["label"],
                "unit": meta["unit"],
                "transform": meta["transform"],
                "role": meta["role"],
                "min": float(raw.min()),
                "median": float(raw.median()),
                "mean": float(raw.mean()),
                "p90": float(raw.quantile(0.90)),
                "max": float(raw.max()),
                "raw_skew": float(raw.skew()),
                "trans_skew": float(trans.skew()),
                "scaler_mean": float(trans.mean()),
                "scaler_std": float(trans.std(ddof=0)),
                "scaled_min": float(sc.min()),
                "scaled_max": float(sc.max()),
            }
        )
    return pd.DataFrame(rows)


def _compute_imbalance_summary(
    analytical_df: pd.DataFrame,
    priorities_df: pd.DataFrame,
    cluster_profiles_df: pd.DataFrame,
) -> dict[str, Any]:
    n_cells = len(analytical_df)
    n_zero = int((analytical_df["hotspot_count"] == 0).sum())
    n_active = n_cells - n_zero
    block_counts = priorities_df["spatial_block"].value_counts().to_dict()
    tier_counts = priorities_df["priority_class"].value_counts().to_dict()

    hdb_noise_rows = cluster_profiles_df[
        (cluster_profiles_df["model"] == "HDBSCAN")
        & (cluster_profiles_df["is_noise"] == True)  # noqa: E712
    ]
    noise_cells = int(hdb_noise_rows["n_cells"].iloc[0])
    noise_hotspots = int(hdb_noise_rows["total_hotspots"].iloc[0])
    noise_hotspot_pct = float(hdb_noise_rows["hotspot_share_pct"].iloc[0])

    return {
        "n_cells": n_cells,
        "n_zero": n_zero,
        "n_active": n_active,
        "zero_pct": round(100.0 * n_zero / n_cells, 2),
        "active_pct": round(100.0 * n_active / n_cells, 2),
        "block_counts": {k: int(v) for k, v in block_counts.items()},
        "tier_counts": {k: int(v) for k, v in tier_counts.items()},
        "hdbscan_noise_cells": noise_cells,
        "hdbscan_noise_hotspots": noise_hotspots,
        "hdbscan_noise_hotspot_pct": noise_hotspot_pct,
        "total_hotspots": int(analytical_df["hotspot_count"].sum()),
    }


def _compute_error_summary(
    priorities_df: pd.DataFrame,
    kmeans_assign_df: pd.DataFrame,
    model_comparison_v2: dict[str, Any],
    kmeans_exp: dict[str, Any],
    dec_exp: dict[str, Any],
) -> dict[str, Any]:
    merged = priorities_df.merge(
        kmeans_assign_df[["grid_id", "kmeans_margin"]],
        on="grid_id",
        how="left",
    )
    agree_mask = merged["kmeans_dec_tier_agree"].astype(bool)
    div_df = merged[~agree_mask]
    thin_df = merged[merged["kmeans_margin"] < 0.2]

    km_folds = kmeans_exp["selected_model_summary"]["spatial_generalization"]
    dec_folds = dec_exp["spatial_block_generalization"]["folds"]

    fold_rows = []
    for block in ["NE", "NW", "SE", "SW"]:
        km_f = None
        for sr in kmeans_exp["sweep_results"]:
            if sr["k"] == 3:
                km_f = sr["spatial_generalization"]["per_fold"][block]
                break
        dec_f = dec_folds[block]
        fold_rows.append(
            {
                "block": block,
                "n_test": int(km_f["n_test"]),
                "km_test_sil": float(km_f["test_silhouette"]),
                "km_transfer_ari": float(km_f["transfer_ari_vs_full"]),
                "dec_test_sil": float(dec_f["test_metrics_feature_space"]["silhouette_score"]),
                "dec_transfer_ari": float(dec_f["test_ari_vs_full_province_model"]),
                "divergent_cells": int((div_df["spatial_block"] == block).sum()),
                "total_cells": int((merged["spatial_block"] == block).sum()),
            }
        )

    crosstab = pd.crosstab(
        merged["cluster_profile_tier"], merged["dec_profile_tier"]
    )
    top5_div = (
        div_df.sort_values("hotspot_count", ascending=False)
        .head(5)[
            [
                "grid_id",
                "spatial_block",
                "hotspot_count",
                "fire_days",
                "cluster_profile_tier",
                "dec_profile_tier",
                "kmeans_margin",
                "dec_assignment_conf",
            ]
        ]
        .to_dict("records")
    )

    return {
        "n_total": len(merged),
        "n_agree": int(agree_mask.sum()),
        "agree_pct": round(100.0 * agree_mask.mean(), 2),
        "n_divergent": len(div_df),
        "divergent_pct": round(100.0 * (~agree_mask).mean(), 2),
        "div_by_block": {k: int(v) for k, v in div_df["spatial_block"].value_counts().to_dict().items()},
        "div_mean_km_margin": round(float(div_df["kmeans_margin"].mean()), 4),
        "agree_mean_km_margin": round(float(merged.loc[agree_mask, "kmeans_margin"].mean()), 4),
        "div_mean_dec_conf": round(float(div_df["dec_assignment_conf"].mean()), 4),
        "agree_mean_dec_conf": round(float(merged.loc[agree_mask, "dec_assignment_conf"].mean()), 4),
        "thin_margin_lt02_cells": len(thin_df),
        "thin_margin_lt02_hotspots": int(thin_df["hotspot_count"].sum()),
        "km_vs_dec_ari": float(model_comparison_v2["cross_model_agreement"]["kmeans_vs_dec_ari"]),
        "km_vs_dec_nmi": float(model_comparison_v2["cross_model_agreement"]["kmeans_vs_dec_nmi"]),
        "fold_rows": fold_rows,
        "crosstab": crosstab.to_dict(),
        "top5_divergent": top5_div,
        "km_mean_transfer_ari": float(km_folds["mean_transfer_ari"]),
        "dec_mean_transfer_ari": float(dec_exp["spatial_block_generalization"]["summary"]["mean_test_ari_vs_full"]),
    }


def load_presentation_context(repo_root: Path | None = None) -> PresentationContext:
    """Load and derive all verified statistics for presentation rendering."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()

    analytical_df = pd.read_parquet(root / "data/processed/riau_grid_analytical.parquet")
    scaled_df = pd.read_parquet(root / "data/processed/clustering_matrix_scaled.parquet")
    priorities_df = pd.read_parquet(root / "data/processed/riau_spatial_priorities.parquet")
    kmeans_assign_df = pd.read_parquet(root / "outputs/models/kmeans/kmeans_assignments.parquet")
    hotspots_clipped_df = pd.read_parquet(root / "data/processed/firms_viirs_riau_polygon_clipped.parquet")

    data_quality = _load_json(root / "reports/data_quality/data_quality_summary.json")
    sources_cfg = _load_yaml(root / "config/data_sources.yaml")
    features_base_cfg = _load_yaml(root / "config/features_baseline.yaml")
    features_ext_cfg = _load_yaml(root / "config/features_extended.yaml")
    models_cfg = _load_yaml(root / "config/models.yaml")
    opt_cfg = _load_yaml(root / "config/optimization.yaml")

    model_comparison_df = pd.read_csv(root / "reports/clustering/model_comparison.csv")
    model_comparison_v2 = _load_json(root / "reports/clustering/model_comparison_v2.json")
    kmeans_exp = _load_json(root / "reports/clustering/kmeans_experiments.json")
    hdbscan_exp = _load_json(root / "reports/clustering/hdbscan_experiments.json")
    dec_exp = _load_json(root / "reports/clustering/dec_experiments.json")
    cluster_profiles_df = pd.read_csv(root / "reports/vulnerability/cluster_profiles.csv")
    prioritization_summary = _load_json(root / "reports/prioritization/prioritization_summary.json")

    m1_summary = _load_json(root / "outputs/optimization/m1_m2/m1_summary.json")
    m2_summary = _load_json(root / "outputs/optimization/m1_m2/m2_summary.json")
    m3_summary = _load_json(root / "outputs/optimization/m3_m4/module3_summary.json")
    m4_summary = _load_json(root / "outputs/optimization/m3_m4/module4_summary.json")
    m5_summary = _load_json(root / "outputs/optimization/m5_m6/m5_summary.json")
    m6_summary = _load_json(root / "outputs/optimization/m5_m6/m6_summary.json")
    m1_sweep_df = pd.read_csv(root / "outputs/optimization/m1_m2/m1_scenario_sweep.csv")
    m6_pareto_df = pd.read_parquet(root / "outputs/optimization/m5_m6/m6_pareto_tradeoff.parquet")
    benchmark_v3 = _load_json(root / "outputs/deployment/v3_benchmark_telemetry.json")

    acq_dates = pd.to_datetime(hotspots_clipped_df["acq_date"])
    annual_series = acq_dates.dt.year.value_counts().sort_index()
    monthly_series = acq_dates.dt.month.value_counts().sort_index()

    return PresentationContext(
        repo_root=root,
        data_quality=data_quality,
        sources_cfg=sources_cfg,
        features_base_cfg=features_base_cfg,
        features_ext_cfg=features_ext_cfg,
        models_cfg=models_cfg,
        opt_cfg=opt_cfg,
        model_comparison_df=model_comparison_df,
        model_comparison_v2=model_comparison_v2,
        kmeans_exp=kmeans_exp,
        hdbscan_exp=hdbscan_exp,
        dec_exp=dec_exp,
        cluster_profiles_df=cluster_profiles_df,
        prioritization_summary=prioritization_summary,
        m1_summary=m1_summary,
        m2_summary=m2_summary,
        m3_summary=m3_summary,
        m4_summary=m4_summary,
        m5_summary=m5_summary,
        m6_summary=m6_summary,
        m1_sweep_df=m1_sweep_df,
        m6_pareto_df=m6_pareto_df,
        analytical_df=analytical_df,
        scaled_df=scaled_df,
        priorities_df=priorities_df,
        kmeans_assign_df=kmeans_assign_df,
        hotspots_clipped_df=hotspots_clipped_df,
        benchmark_v3=benchmark_v3,
        feature_stats_df=_compute_feature_stats(analytical_df, scaled_df),
        imbalance_summary=_compute_imbalance_summary(
            analytical_df, priorities_df, cluster_profiles_df
        ),
        error_summary=_compute_error_summary(
            priorities_df, kmeans_assign_df, model_comparison_v2, kmeans_exp, dec_exp
        ),
        annual_counts=[(int(k), int(v)) for k, v in annual_series.items()],
        monthly_counts=[(int(k), int(v)) for k, v in monthly_series.items()],
    )
