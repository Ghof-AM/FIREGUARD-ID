"""Generate reports/documentation/README_VISUALIZATION_MANIFEST.csv from verified repo metadata.

Combines:
1. Existing valid PNG visualizations in `reports/{eda,clustering,vulnerability}/`
2. Newly generated publication PNGs in `docs/assets/readme/_generated_figures_metadata.json`
3. Live headless browser captures in `docs/assets/readme/_screenshot_metadata.json`
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_JSON = REPO_ROOT / "outputs" / "system_run_manifest.json"
GEN_META = REPO_ROOT / "docs" / "assets" / "readme" / "_generated_figures_metadata.json"
CAP_META = REPO_ROOT / "docs" / "assets" / "readme" / "_screenshot_metadata.json"
OUT_CSV = REPO_ROOT / "reports" / "documentation" / "README_VISUALIZATION_MANIFEST.csv"


def _file_mtime_iso(rel_path: str) -> str:
    p = REPO_ROOT / rel_path
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    run_id = "2026-12-01T02:09:58.610918+00:00"
    if MANIFEST_JSON.exists():
        m = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        run_id = m.get("generated_at_utc") or m.get("run_timestamp_utc") or run_id

    existing_reports = [
        (
            "EDA-01",
            "Annual VIIRS Hotspot Detections & QA Confidence Composition (2021–2025)",
            "6.4 Data Preparation & EDA",
            "reports/eda/eda_1_annual_trend_qa.png",
            "data/processed/firms_viirs_riau_polygon_clipped.parquet",
            "src/eda_pipeline.py",
            _file_mtime_iso("reports/eda/eda_1_annual_trend_qa.png"),
            "VERIFIED",
        ),
        (
            "EDA-02",
            "Bimodal Seasonal Monsoon Hotspot Cycle Across Riau",
            "6.4 Data Preparation & EDA",
            "reports/eda/eda_2_seasonal_cycle.png",
            "data/processed/firms_viirs_riau_polygon_clipped.parquet",
            "src/eda_pipeline.py",
            _file_mtime_iso("reports/eda/eda_2_seasonal_cycle.png"),
            "VERIFIED",
        ),
        (
            "EDA-03",
            "Grid Feature Distributions & Right-Skew Zero-Inflation (249 Zero Cells)",
            "6.4 Data Preparation & EDA",
            "reports/eda/eda_3_grid_distributions.png",
            "data/processed/riau_grid_extended.parquet",
            "src/eda_pipeline.py",
            _file_mtime_iso("reports/eda/eda_3_grid_distributions.png"),
            "VERIFIED",
        ),
        (
            "EDA-04",
            "FRP Intensity Distribution & Feature Correlation Structure (log1p)",
            "6.4 Data Preparation & EDA",
            "reports/eda/eda_4_frp_and_correlations.png",
            "reports/data_quality/feature_correlation_matrix.csv",
            "src/eda_pipeline.py",
            _file_mtime_iso("reports/eda/eda_4_frp_and_correlations.png"),
            "VERIFIED",
        ),
        (
            "EDA-05",
            "Spatial Density Surface & Global Moran's I Autocorrelation (I=0.2020)",
            "6.4 Data Preparation & EDA",
            "reports/eda/eda_5_spatial_density_moran.png",
            "data/processed/riau_grid_analytical.parquet; reports/eda/eda_summary.md",
            "src/eda_pipeline.py",
            _file_mtime_iso("reports/eda/eda_5_spatial_density_moran.png"),
            "VERIFIED",
        ),
        (
            "MOD-DEC-01",
            "DEC Per-Epoch Pretraining MSE & Joint KL/Reconstruction Refinement Curves",
            "8.3 DEC Hyperparameter Tuning & Convergence",
            "reports/clustering/dec_training_history.png",
            "reports/clustering/dec_experiments.json",
            "src/models/dec_model.py",
            _file_mtime_iso("reports/clustering/dec_training_history.png"),
            "VERIFIED",
        ),
        (
            "MOD-DEC-02",
            "DEC Optimization Configuration Comparison (Baseline vs Regularized vs Pure KL)",
            "8.3 DEC Hyperparameter Tuning & Convergence",
            "reports/clustering/dec_optimization_comparison.png",
            "reports/clustering/dec_experiments.json",
            "src/models/dec_model.py",
            _file_mtime_iso("reports/clustering/dec_optimization_comparison.png"),
            "VERIFIED",
        ),
        (
            "EVAL-01",
            "Unified Comparison Across K-Means, HDBSCAN & DEC (Quality, Stability, Transfer)",
            "9.1 Unified Quantitative Comparison",
            "reports/clustering/model_comparison_plots.png",
            "reports/clustering/model_comparison_v2.json; reports/clustering/model_comparison.csv",
            "src/evaluation/model_comparator.py",
            _file_mtime_iso("reports/clustering/model_comparison_plots.png"),
            "VERIFIED_WITH_CAVEAT",
        ),
        (
            "EVAL-02",
            "Spatial Cluster Assignment Maps Comparison (K-Means vs HDBSCAN vs DEC)",
            "9.1–9.3 Model Evaluation & Spatial Generalization",
            "reports/clustering/spatial_clusters_comparison.png",
            "data/processed/riau_grid_clustered.parquet",
            "src/evaluation/model_comparator.py",
            _file_mtime_iso("reports/clustering/spatial_clusters_comparison.png"),
            "VERIFIED",
        ),
        (
            "VULN-01",
            "Post-Hoc Cluster Feature Boxplots & Vulnerability Class Separation",
            "10.1 Cluster-to-Vulnerability Interpretation",
            "reports/vulnerability/vulnerability_class_profiles.png",
            "data/processed/riau_vulnerability_profile.parquet; reports/vulnerability/cluster_profiles.csv",
            "src/vulnerability/cluster_profiler.py",
            _file_mtime_iso("reports/vulnerability/vulnerability_class_profiles.png"),
            "VERIFIED",
        ),
    ]

    rows: list[list[str]] = []
    for item in existing_reports:
        assert (REPO_ROOT / item[3]).exists(), f"Missing existing figure: {item[3]}"
        rows.append(list(item))

    gen_items = json.loads(GEN_META.read_text(encoding="utf-8"))
    for g in gen_items:
        assert (REPO_ROOT / g["file_path"]).exists(), f"Missing generated figure: {g['file_path']}"
        rows.append(
            [
                g["figure_id"],
                g["title"],
                g["readme_section"],
                g["file_path"],
                g["source_artifact"],
                g["generation_script"],
                g.get("data_timestamp_or_run_id") or run_id,
                g["status"],
            ]
        )

    cap_items = json.loads(CAP_META.read_text(encoding="utf-8"))
    for c in cap_items:
        assert (REPO_ROOT / c["file_path"]).exists(), f"Missing screenshot: {c['file_path']}"
        rows.append(
            [
                c["figure_id"],
                c["title"],
                c["readme_section"],
                c["file_path"],
                c["source_artifact"],
                c["generation_script"],
                c["data_timestamp_or_run_id"],
                c["status"],
            ]
        )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "Figure ID",
                "Figure title",
                "README section",
                "File path",
                "Source artifact",
                "Generation script",
                "Data timestamp/run ID",
                "Status",
            ]
        )
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
