"""
FIREGUARD ID — Config-Driven End-to-End Pipeline Orchestrator (Phase 9).

Executes the complete decision-support lifecycle without manual notebook editing:
  data -> features -> eda -> clustering -> vulnerability -> prioritization -> optimization -> visualization
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.acquisition import run_phaseB_acquisition
from src.data.environmental import integrate_environmental_features
from src.data.pipeline import run_phase2_data_pipeline
from src.eda_pipeline import run_phase4_eda_pipeline
from src.evaluation.compare_models import run_phase5_comparison
from src.evaluation.validation_v2 import run_phaseD_validation
from src.features.pipeline import run_phase3_feature_pipeline
from src.models.dec_model import run_dec_pipeline
from src.models.hdbscan_model import run_hdbscan_pipeline
from src.models.kmeans_model import run_kmeans_pipeline
from src.optimization.base_capacity import run_module2
from src.optimization.base_location import run_module1
from src.optimization.budget_operational import run_budget_pareto_sweep
from src.optimization.comms_coordination import run_module5_suite
from src.optimization.fleet_equipment import run_fleet_optimization
from src.optimization.personnel import run_personnel_optimization
from src.prioritization.prioritizer import run_phase7_prioritization
from src.utils import ensure_dir, get_logger, load_yaml, resolve_path, set_global_seed, sha256_file
from src.vulnerability.assessment import run_phase6_vulnerability_assessment

logger = get_logger("fireguard.application.pipeline")

VALID_EXECUTION_MODES = ("cached", "full_acquisition", "offline")

ALL_STAGES = [
    "data",
    "features",
    "eda",
    "clustering",
    "vulnerability",
    "prioritization",
    "optimization",
    "visualization",
]

STAGE_IO_ARTIFACTS: dict[str, tuple[list[str], list[str]]] = {
    "data": (
        ["config/project.yaml", "config/data_sources.yaml"],
        [
            "data/processed/riau_boundary.geojson",
            "data/processed/firms_viirs_riau_polygon_clipped.parquet",
            "reports/data_quality/data_quality_summary.json",
        ],
    ),
    "features": (
        [
            "data/processed/riau_boundary.geojson",
            "data/processed/firms_viirs_riau_polygon_clipped.parquet",
            "config/features_baseline.yaml",
            "config/features_extended.yaml",
            "data/external/riau_copernicus_dem_glo90_zonal.parquet",
            "data/external/riau_copernicus_dem_90m.parquet",
            "data/external/riau_era5_openmeteo_2021_2025.parquet",
            "data/external/riau_chirps_grid.parquet",
            "data/external/riau_modis_vegetation_landcover_grid.parquet",
            "data/external/riau_peatland_khg_grid.parquet",
            "data/external/riau_osm_roads_grid.parquet",
            "data/external/riau_viirs_snpp_grid_features.parquet",
        ],
        [
            "data/processed/riau_grid_analytical.parquet",
            "data/processed/clustering_matrix_scaled.parquet",
            "data/processed/riau_grid_extended.parquet",
        ],
    ),
    "eda": (
        ["data/processed/firms_viirs_riau_polygon_clipped.parquet", "data/processed/riau_grid_analytical.parquet"],
        ["reports/eda/eda_summary.md"],
    ),
    "clustering": (
        ["data/processed/clustering_matrix_scaled.parquet", "data/processed/riau_grid_extended.parquet", "config/models.yaml"],
        [
            "outputs/models/kmeans/kmeans_model.joblib",
            "outputs/models/hdbscan/hdbscan_model.joblib",
            "outputs/models/dec/dec_model.pt",
            "data/processed/riau_grid_clustered.parquet",
            "reports/clustering/model_comparison.csv",
            "reports/clustering/model_comparison_v2.json",
        ],
    ),
    "vulnerability": (
        ["data/processed/riau_grid_clustered.parquet"],
        ["data/processed/riau_vulnerability_profile.parquet", "reports/vulnerability/vulnerability_summary.json"],
    ),
    "prioritization": (
        ["data/processed/riau_vulnerability_profile.parquet"],
        ["data/processed/riau_spatial_priorities.parquet", "reports/prioritization/prioritization_summary.json"],
    ),
    "optimization": (
        ["data/processed/riau_spatial_priorities.parquet", "config/optimization.yaml"],
        [
            "outputs/optimization/m1_m2/selected_bases_m1.parquet",
            "outputs/optimization/m1_m2/m1_summary.json",
            "outputs/optimization/m1_m2/m2_summary.json",
            "outputs/optimization/m3_m4/module3_summary.json",
            "outputs/optimization/m3_m4/module4_summary.json",
            "outputs/optimization/m5_m6/m5_summary.json",
            "outputs/optimization/m5_m6/m6_summary.json",
        ],
    ),
    "visualization": (
        ["data/processed/riau_spatial_priorities.parquet", "outputs/optimization/m1_m2/selected_bases_m1.parquet"],
        [
            "outputs/maps/01_historical_hotspots.html",
            "outputs/maps/08_coverage_comparison.html",
            "reports/visualization_manifest.json",
        ],
    ),
}


def _compute_checksums(rel_paths: list[str], repo_root: Path | None = None) -> dict[str, str | None]:
    """Computes SHA-256 hex digests for relative artifact paths without leaking host prefixes."""
    checksums: dict[str, str | None] = {}
    for rel in rel_paths:
        p = resolve_path(rel, repo_root=repo_root)
        checksums[rel] = sha256_file(p) if p.is_file() else None
    return checksums


def _audit_local_sources(
    proj_cfg: dict[str, Any],
    repo_root: Path | None,
    execution_mode: str,
) -> dict[str, Any]:
    """Summarizes local source statuses and missing/partial artifacts without claiming live download."""
    reports_dir = resolve_path(proj_cfg["paths"]["reports_dir"], repo_root=repo_root)
    status_candidates = [
        reports_dir / "data_acquisition" / "v2_source_status.csv",
        reports_dir / "data_quality" / "data_source_status.csv",
    ]
    status_path = next((p for p in status_candidates if p.exists()), None)
    by_status: dict[str, list[str]] = {"AVAILABLE": [], "PARTIAL": [], "SYNTHETIC": [], "UNAVAILABLE": []}
    missing_local_paths: list[str] = []

    if status_path is not None:
        df_s = pd.read_csv(status_path)
        for row in df_s.itertuples(index=False):
            sid = str(getattr(row, "source_id", ""))
            st_val = str(getattr(row, "status", "UNAVAILABLE")).upper()
            by_status.setdefault(st_val, []).append(sid)
            lp = str(getattr(row, "local_path", "") or "").strip()
            if lp and st_val != "SYNTHETIC":
                resolved_lp = resolve_path(lp, repo_root=repo_root)
                if not resolved_lp.exists():
                    missing_local_paths.append(lp)

    return {
        "execution_mode": execution_mode,
        "live_download_attempted": execution_mode == "full_acquisition",
        "offline_local_only": execution_mode == "offline",
        "status_counts": {k: len(v) for k, v in by_status.items()},
        "sources_by_status": by_status,
        "missing_local_artifacts": missing_local_paths,
    }


def run_optimization_stage(repo_root: Path | None = None) -> dict[str, Any]:
    """Runs all 6 optimization modules coherently, passing Module 1 bases downstream."""
    m1_res = run_module1(repo_root=repo_root)
    proj_cfg = load_yaml("config/project.yaml", repo_root=repo_root)
    bases_path = resolve_path(proj_cfg["paths"]["outputs_dir"], repo_root=repo_root) / "optimization" / "m1_m2" / "selected_bases_m1.parquet"
    bases_df = pd.read_parquet(bases_path)
    if "base_id" not in bases_df.columns:
        bases_df = bases_df.copy()
        bases_df["base_id"] = [f"BASE_{i:02d}" for i in range(len(bases_df))]

    m2_res = run_module2(repo_root=repo_root, bases_df=bases_df)
    m3_res = run_fleet_optimization(bases_df=bases_df, repo_root=repo_root)
    m4_res = run_personnel_optimization(bases_df=bases_df, repo_root=repo_root)
    m5_res = run_module5_suite(bases_df=bases_df, repo_root=repo_root)
    m6_res = run_budget_pareto_sweep(bases_df=bases_df, repo_root=repo_root)
    return {
        "is_synthetic_scenario": True,
        "n_selected_bases": int(len(bases_df)),
        "module1_status": m1_res.get("default_status", m1_res.get("status", "ok")),
        "module2_status": m2_res.get("default_status", m2_res.get("status", "ok")),
        "module3_status": m3_res.get("status", "ok"),
        "module4_status": m4_res.get("status", "ok"),
        "module5_status": m5_res.get("status", "ok"),
        "module6_status": m6_res.get("status", "ok"),
    }


def run_pipeline(
    stages: list[str] | None = None,
    repo_root: Path | None = None,
    execution_mode: str = "cached",
) -> dict[str, Any]:
    """Runs requested stages in deterministic order and saves system_run_manifest.json."""
    if execution_mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Invalid execution_mode '{execution_mode}'. Valid: {VALID_EXECUTION_MODES}")

    proj_cfg = load_yaml("config/project.yaml", repo_root=repo_root)
    set_global_seed(int(proj_cfg["project"]["random_seed"]))
    if not stages or (len(stages) == 1 and stages[0].strip().lower() == "all"):
        selected = list(ALL_STAGES)
    else:
        selected = stages
    invalid = [s for s in selected if s not in ALL_STAGES]
    if invalid:
        raise ValueError(f"Invalid pipeline stages: {invalid}. Valid: {ALL_STAGES}")

    pipeline_start_utc = datetime.now(timezone.utc).isoformat()
    pipeline_t0 = time.perf_counter()
    timings: dict[str, float] = {}
    stage_outputs: dict[str, Any] = {}
    stage_details: dict[str, Any] = {}

    for stage in ALL_STAGES:
        if stage not in selected:
            continue
        stage_start_utc = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        in_paths, out_paths = STAGE_IO_ARTIFACTS.get(stage, ([], []))
        input_checksums = _compute_checksums(in_paths, repo_root=repo_root)
        logger.info("=== Running Stage: %s (mode=%s) ===", stage.upper(), execution_mode)
        if stage == "data":
            res = run_phase2_data_pipeline(repo_root=repo_root)
            data_summary: dict[str, Any] = {
                "clipped_records": res["quality_audit"]["clipped_record_count"],
                "execution_mode": execution_mode,
            }
            if execution_mode == "full_acquisition":
                records = run_phaseB_acquisition(repo_root=repo_root)
                data_summary["acquisition_sources_checked"] = len(records)
                data_summary["live_acquisition_invoked"] = True
            else:
                local_audit = _audit_local_sources(proj_cfg, repo_root=repo_root, execution_mode=execution_mode)
                data_summary["live_acquisition_invoked"] = False
                data_summary["local_source_status_counts"] = local_audit["status_counts"]
                data_summary["missing_local_artifacts"] = local_audit["missing_local_artifacts"]
            stage_outputs["data"] = data_summary
        elif stage == "features":
            res = run_phase3_feature_pipeline(repo_root=repo_root)
            ext_dir = resolve_path(proj_cfg["paths"]["external_dir"], repo_root=repo_root)
            has_ext_inputs = any(
                (ext_dir / fname).exists()
                for fname in (
                    "riau_copernicus_dem_glo90_zonal.parquet",
                    "riau_copernicus_dem_90m.parquet",
                    "riau_era5_openmeteo_2021_2025.parquet",
                )
            )
            if has_ext_inputs:
                integrate_environmental_features(repo_root=repo_root)
            stage_outputs["features"] = {
                "n_grid_cells": res["n_grid_cells"],
                "features": res["clustering_features"],
                "environmental_integrated": has_ext_inputs,
            }
        elif stage == "eda":
            stage_outputs["eda"] = run_phase4_eda_pipeline(repo_root=repo_root)
        elif stage == "clustering":
            run_kmeans_pipeline(repo_root=repo_root)
            run_hdbscan_pipeline(repo_root=repo_root)
            run_dec_pipeline(repo_root=repo_root)
            comp = run_phase5_comparison(repo_root=repo_root)
            run_phaseD_validation(repo_root=repo_root)
            stage_outputs["clustering"] = {"recommendation": comp["recommendation"]["primary_operational_baseline"]}
        elif stage == "vulnerability":
            stage_outputs["vulnerability"] = run_phase6_vulnerability_assessment(repo_root=repo_root)
        elif stage == "prioritization":
            stage_outputs["prioritization"] = run_phase7_prioritization(repo_root=repo_root)
        elif stage == "optimization":
            stage_outputs["optimization"] = run_optimization_stage(repo_root=repo_root)
        elif stage == "visualization":
            from src.visualization.maps import generate_all_maps

            stage_outputs["visualization"] = generate_all_maps(repo_root=repo_root)

        duration = round(time.perf_counter() - t0, 3)
        stage_end_utc = datetime.now(timezone.utc).isoformat()
        output_checksums = _compute_checksums(out_paths, repo_root=repo_root)
        timings[stage] = duration
        stage_details[stage] = {
            "start_utc": stage_start_utc,
            "end_utc": stage_end_utc,
            "duration_seconds": duration,
            "input_checksums_sha256": input_checksums,
            "output_checksums_sha256": output_checksums,
        }
        logger.info("=== Completed Stage: %s (%.2fs) ===", stage.upper(), duration)

    pipeline_end_utc = datetime.now(timezone.utc).isoformat()
    total_duration = round(time.perf_counter() - pipeline_t0, 3)
    outputs_dir = ensure_dir(resolve_path(proj_cfg["paths"]["outputs_dir"], repo_root=repo_root))
    source_audit = _audit_local_sources(proj_cfg, repo_root=repo_root, execution_mode=execution_mode)
    manifest = {
        "project": proj_cfg["project"]["name"],
        "version": proj_cfg["project"]["version"],
        "execution_mode": execution_mode,
        "pipeline_start_utc": pipeline_start_utc,
        "pipeline_end_utc": pipeline_end_utc,
        "executed_at_utc": pipeline_end_utc,
        "total_duration_seconds": total_duration,
        "stages_executed": [s for s in ALL_STAGES if s in selected],
        "timings_seconds": timings,
        "stage_details": stage_details,
        "source_availability_summary": source_audit,
        "stage_summaries": stage_outputs,
    }
    manifest_path = outputs_dir / "system_run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    logger.info("System manifest written to %s", manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="FIREGUARD ID End-to-End Decision Support Pipeline")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages (data,features,eda,clustering,vulnerability,prioritization,optimization,visualization) or 'all'",
    )
    parser.add_argument(
        "--mode",
        dest="execution_mode",
        choices=list(VALID_EXECUTION_MODES),
        default="cached",
        help=(
            "Execution mode: 'cached' (Mode A default; uses cached local artifacts), "
            "'full_acquisition' (Mode B; invokes run_phaseB_acquisition), or "
            "'offline' (Mode C; validates local artifacts only without claiming live download)."
        ),
    )
    args = parser.parse_args()
    stages = None if args.stages.strip().lower() == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    run_pipeline(stages=stages, execution_mode=args.execution_mode)


if __name__ == "__main__":
    main()
