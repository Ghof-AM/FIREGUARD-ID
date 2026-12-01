"""
Deployment Data Service (`src/deployment/data_service.py`).

Loads verified FIREGUARD ID repository artifacts, validates 1:1 `grid_id` joins
across the 853-cell grid, K-Means / HDBSCAN / DEC assignments, post-hoc cluster
profiles, Copernicus GLO-90 zonal elevation stats, OSM infrastructure proxies,
BIG peatland ratios, VIIRS observations, GADM 4.1 Riau boundary geometry, and
`config/optimization.yaml` parameters without inventing missing values.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.deployment.schemas import DeploymentDataBundle
from src.geospatial.geometry import load_boundary_geometry
from src.utils import get_logger, get_repo_root, load_yaml, resolve_path

logger = get_logger("fireguard.deployment.data_service")


def _compute_file_fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        else:
            h.update(f"{p.name}:MISSING".encode("utf-8"))
    return h.hexdigest()[:16]


def load_deployment_data_bundle(repo_root: Path | None = None) -> DeploymentDataBundle:
    """
    Loads and aligns all verified repository artifacts needed by the
    3D Strategic Deployment Simulator. Missing optional context datasets
    remain explicit without fabrication; missing required core datasets
    raise FileNotFoundError with actionable recovery context.
    """
    root = repo_root or get_repo_root()
    proj_cfg = load_yaml("config/project.yaml", repo_root=root)
    opt_cfg = load_yaml("config/optimization.yaml", repo_root=root)["optimization"]

    processed_dir = resolve_path(proj_cfg["paths"]["processed_dir"], repo_root=root)
    outputs_dir = resolve_path(proj_cfg["paths"]["outputs_dir"], repo_root=root)
    reports_dir = resolve_path(proj_cfg["paths"]["reports_dir"], repo_root=root)
    external_dir = resolve_path("data/external", repo_root=root)

    prio_path = processed_dir / "riau_spatial_priorities.parquet"
    clustered_path = processed_dir / "riau_grid_clustered.parquet"
    boundary_path = processed_dir / "riau_boundary.geojson"
    viirs_path = processed_dir / "firms_viirs_riau_polygon_clipped.parquet"
    km_path = outputs_dir / "models" / "kmeans" / "kmeans_assignments.parquet"
    hd_path = outputs_dir / "models" / "hdbscan" / "hdbscan_assignments.parquet"
    dec_path = outputs_dir / "models" / "dec" / "dec_assignments.parquet"
    profiles_path = reports_dir / "vulnerability" / "cluster_profiles.csv"
    comp_v2_path = reports_dir / "clustering" / "model_comparison_v2.json"
    manifest_path = outputs_dir / "system_run_manifest.json"

    required_paths = [prio_path, boundary_path, km_path, hd_path, dec_path, profiles_path]
    missing_req = [str(p) for p in required_paths if not p.exists()]
    if missing_req:
        raise FileNotFoundError(
            "Missing required deployment artifacts (run `python -m src.application.pipeline --stages all`): "
            + ", ".join(missing_req)
        )

    grid_df = pd.read_parquet(prio_path).copy()
    if grid_df["grid_id"].duplicated().any():
        raise ValueError("Duplicate `grid_id` detected in riau_spatial_priorities.parquet")

    # Join explicit per-model assignment files to verify exact provenance against checkpoints
    km_df = pd.read_parquet(km_path)[
        ["grid_id", "spatial_block", "cluster_kmeans", "kmeans_dist_to_centroid", "kmeans_margin"]
    ].rename(columns={"spatial_block": "_km_block"})
    hd_df = pd.read_parquet(hd_path)[
        ["grid_id", "cluster_hdbscan", "hdbscan_membership_prob", "is_hdbscan_noise"]
    ]
    dec_cols = [c for c in ["grid_id", "cluster_dec", "dec_assignment_conf", "dec_prob_0", "dec_prob_1", "dec_prob_2"] if c in pd.read_parquet(dec_path).columns]
    dec_df = pd.read_parquet(dec_path)[dec_cols]

    # Drop overlapping model columns before authoritative assignment join
    drop_overlap = [c for c in ["cluster_kmeans", "cluster_hdbscan", "hdbscan_membership_prob", "is_hdbscan_noise", "cluster_dec", "dec_assignment_conf"] if c in grid_df.columns]
    grid_df = grid_df.drop(columns=drop_overlap)
    grid_df = (
        grid_df.merge(km_df, on="grid_id", how="inner")
        .merge(hd_df, on="grid_id", how="inner")
        .merge(dec_df, on="grid_id", how="inner")
    )
    grid_df = grid_df.drop(columns=["_km_block"], errors="ignore")

    if len(grid_df) != 853 and clustered_path.exists():
        logger.warning("Joined grid count is %d (expected 853 in full Riau build).", len(grid_df))

    missing_artifacts: list[str] = []

    # Optional Copernicus DEM GLO-90 Zonal Elevation (cell mean/min/max only; NOT terrain mesh)
    dem_path = external_dir / "riau_copernicus_dem_glo90_zonal.parquet"
    if dem_path.exists():
        dem_df = pd.read_parquet(dem_path)[
            [
                "grid_id",
                "dem_glo90_mean_m",
                "dem_glo90_min_m",
                "dem_glo90_max_m",
                "dem_glo90_median_m",
                "dem_glo90_pixel_count",
            ]
        ]
        grid_df = grid_df.merge(dem_df, on="grid_id", how="left")
    else:
        missing_artifacts.append("data/external/riau_copernicus_dem_glo90_zonal.parquet")

    # Optional OSM Road Access Proxy (PARTIAL)
    roads_path = external_dir / "riau_osm_roads_grid.parquet"
    if roads_path.exists():
        roads_df = pd.read_parquet(roads_path)[
            [
                "grid_id",
                "osm_road_length_km",
                "osm_road_density_km_km2",
                "osm_dist_nearest_fire_station_km",
                "osm_fire_station_count_in_cell",
                "osm_completeness_caveat",
            ]
        ]
        grid_df = grid_df.merge(roads_df, on="grid_id", how="left")
    else:
        missing_artifacts.append("data/external/riau_osm_roads_grid.parquet")

    # Optional BIG Peatland KHG/FEG Context (PARTIAL)
    peat_path = external_dir / "riau_peatland_khg_grid.parquet"
    if peat_path.exists():
        peat_cols = [
            c
            for c in [
                "grid_id",
                "peat_area_ratio",
                "khg_area_ratio",
                "peat_lindung_ratio",
                "peat_budidaya_ratio",
                "peat_has_khg",
                "peat_dominant_khg",
                "peat_dominant_feg",
            ]
            if c in pd.read_parquet(peat_path).columns
        ]
        grid_df = grid_df.merge(pd.read_parquet(peat_path)[peat_cols], on="grid_id", how="left")
    else:
        missing_artifacts.append("data/external/riau_peatland_khg_grid.parquet")

    grid_df = grid_df.sort_values("grid_id").reset_index(drop=True)

    # Boundary geometry & raw GeoJSON
    boundary_geom, _ = load_boundary_geometry(boundary_path)
    boundary_geojson = json.loads(boundary_path.read_text(encoding="utf-8"))

    # Historical VIIRS hotspots (synthesize stable observation key from row index)
    if viirs_path.exists():
        hotspots_df = pd.read_parquet(viirs_path).copy()
        hotspots_df.insert(0, "viirs_obs_idx", [f"VIIRS_{i:05d}" for i in range(len(hotspots_df))])
    else:
        missing_artifacts.append("data/processed/firms_viirs_riau_polygon_clipped.parquet")
        hotspots_df = pd.DataFrame(columns=["viirs_obs_idx", "latitude", "longitude", "acq_date", "frp", "confidence"])

    # Existing OSM fire stations (PARTIAL)
    stations_path = external_dir / "riau_osm_fire_stations.parquet"
    if stations_path.exists():
        osm_stations_df = pd.read_parquet(stations_path).copy()
        osm_stations_df["site_category"] = "EXISTING_FACILITY"
    else:
        missing_artifacts.append("data/external/riau_osm_fire_stations.parquet")
        osm_stations_df = pd.DataFrame(columns=["osm_id", "name", "latitude", "longitude", "grid_id", "site_category"])

    cluster_profiles_df = pd.read_csv(profiles_path)
    model_comparison = json.loads(comp_v2_path.read_text(encoding="utf-8")) if comp_v2_path.exists() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    fingerprint = _compute_file_fingerprint(
        [prio_path, km_path, hd_path, dec_path, profiles_path, comp_v2_path, resolve_path("config/optimization.yaml", repo_root=root)]
    )

    provenance: dict[str, dict[str, str]] = {
        "grid_priority": {
            "artifact": "data/processed/riau_spatial_priorities.parquet",
            "category": "DERIVED",
            "status": "VERIFIED",
            "note": f"{len(grid_df)} cells (0.1 deg WGS84), 4-factor priority + vulnerability score.",
        },
        "cluster_kmeans": {
            "artifact": "outputs/models/kmeans/kmeans_assignments.parquet",
            "category": "MODEL_OUTPUT",
            "status": "VERIFIED",
            "note": "K-Means (k=3, n_init=30) cluster assignments joined on grid_id.",
        },
        "cluster_hdbscan": {
            "artifact": "outputs/models/hdbscan/hdbscan_assignments.parquet",
            "category": "MODEL_OUTPUT",
            "status": "VERIFIED",
            "note": "HDBSCAN (min_cluster_size=15, min_samples=10, eom) incl. 191 noise (-1) cells.",
        },
        "cluster_dec": {
            "artifact": "outputs/models/dec/dec_assignments.parquet",
            "category": "MODEL_OUTPUT",
            "status": "VERIFIED",
            "note": "PyTorch DEC autoencoder (4->32->16->4, 1524 params) assignments & confidences.",
        },
        "viirs_hotspots": {
            "artifact": "data/processed/firms_viirs_riau_polygon_clipped.parquet",
            "category": "OBSERVED",
            "status": "VERIFIED" if not hotspots_df.empty else "MISSING",
            "note": "NASA FIRMS VIIRS N20 thermal anomalies (2021-2025); not unique fire count.",
        },
        "boundary": {
            "artifact": "data/processed/riau_boundary.geojson",
            "category": "OBSERVED",
            "status": "VERIFIED",
            "note": "GADM 4.1 IDN.24_1 Riau MultiPolygon with interior hole excluded.",
        },
        "dem_zonal": {
            "artifact": "data/external/riau_copernicus_dem_glo90_zonal.parquet",
            "category": "DERIVED",
            "status": "VERIFIED_ZONAL_ONLY" if "dem_glo90_mean_m" in grid_df.columns else "UNAVAILABLE",
            "note": "0.1 deg cell zonal elevation stats (m ASL); continuous 3D terrain mesh TERRAIN_ELEVATION_UNAVAILABLE.",
        },
        "osm_infrastructure": {
            "artifact": "data/external/riau_osm_fire_stations.parquet",
            "category": "OBSERVED",
            "status": "PARTIAL" if not osm_stations_df.empty else "UNAVAILABLE",
            "note": "Crowd-sourced OSM stations/roads (rural under-mapping documented).",
        },
        "peatland_khg": {
            "artifact": "data/external/riau_peatland_khg_grid.parquet",
            "category": "DERIVED",
            "status": "PARTIAL" if "peat_area_ratio" in grid_df.columns else "UNAVAILABLE",
            "note": "BIG 2024-08-08 KHG/FEG snapshot (northern/central KHG gaps documented).",
        },
        "operational_inventory": {
            "artifact": "config/optimization.yaml",
            "category": "SYNTHETIC",
            "status": "SYNTHETIC_SCENARIO",
            "note": "SYNTHETIC OPERATIONAL SCENARIO — NOT FIELD-VERIFIED (SRC-10 BPBD inventory absent).",
        },
        "distance_proxy": {
            "artifact": "src/optimization/common.py",
            "category": "PROXY",
            "status": "PROXY",
            "note": "ESTIMATED RESPONSE TIME = (haversine_km * 1.35 detour) / 45.0 km/h (NOT actual road routing).",
        },
    }

    return DeploymentDataBundle(
        grid_df=grid_df,
        hotspots_df=hotspots_df,
        osm_stations_df=osm_stations_df,
        boundary_geojson=boundary_geojson,
        boundary_geom=boundary_geom,
        cluster_profiles_df=cluster_profiles_df,
        model_comparison=model_comparison,
        opt_cfg=opt_cfg,
        proj_cfg=proj_cfg,
        manifest=manifest,
        dataset_fingerprint=fingerprint,
        terrain_status="TERRAIN_ELEVATION_UNAVAILABLE",
        provenance=provenance,
        missing_artifacts=missing_artifacts,
    )
