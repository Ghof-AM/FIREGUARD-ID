"""
3D Map Payload Builder (`src/deployment/map_data_builder.py`).

Pre-computes ALL 3D polygon geometries, extruded column heights, geodesic coverage
rings, hotspot coordinates, OSM infrastructure layers, cluster overlays, and
unserved-demand markers strictly in Python (`Zero-Math-in-JS` policy).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.deployment.schemas import DeploymentDataBundle, DeploymentEvaluationResult
from src.optimization.common import select_candidate_sites

EXTRUSION_METRICS: tuple[str, ...] = (
    "Active Demand Weight",
    "Baseline Priority Score",
    "Hotspot Density (per km²)",
    "Total FRP Density (MW/km²)",
    "Zonal Mean Elevation (m ASL — NOT 3D Terrain Mesh)",
)

VULNERABILITY_COLORS: dict[str, list[int]] = {
    "High / Chronic-Intense": [239, 68, 68, 210],
    "Moderate / Recurrent": [245, 158, 11, 195],
    "Low Observed Activity": [34, 211, 238, 175],
    "No Detections Observed (QA Caveat)": [71, 85, 105, 120],
}

PRIORITY_COLORS: dict[str, list[int]] = {
    "Tier 1 — Immediate Critical Action": [239, 68, 68, 220],
    "Tier 2 — High Operational Priority": [245, 158, 11, 200],
    "Tier 3 — Moderate Preparedness": [34, 211, 238, 170],
    "Tier 4 — Baseline Monitoring (Incl. Zero-Detection QA)": [71, 85, 105, 115],
}


def _geodesic_ring_coords(lat_deg: float, lon_deg: float, radius_km: float, n_points: int = 48) -> list[list[float]]:
    """Computes approximate WGS84 spherical destination ring coordinates strictly in Python."""
    r_earth = 6371.0088
    lat1 = math.radians(float(lat_deg))
    lon1 = math.radians(float(lon_deg))
    ang_dist = float(radius_km) / r_earth
    coords: list[list[float]] = []
    for k in range(n_points + 1):
        bearing = 2.0 * math.pi * (k % n_points) / n_points
        lat2 = math.asin(
            math.sin(lat1) * math.cos(ang_dist)
            + math.cos(lat1) * math.sin(ang_dist) * math.cos(bearing)
        )
        lon2 = lon1 + math.atan2(
            math.sin(bearing) * math.sin(ang_dist) * math.cos(lat1),
            math.cos(ang_dist) - math.sin(lat1) * math.sin(lat2),
        )
        coords.append([round(math.degrees(lon2), 5), round(math.degrees(lat2), 5)])
    return coords


def _compute_elevation_m(
    grid_cov_df: pd.DataFrame,
    raw_grid_df: pd.DataFrame,
    extrusion_metric: str,
    extrusion_scale: float = 1.0,
) -> tuple[np.ndarray, str, str]:
    """Computes column heights in meters cleanly, distinguishing analytical vs zonal DEM."""
    n = len(grid_cov_df)
    if extrusion_metric.startswith("Zonal Mean Elevation"):
        vals = (
            raw_grid_df["dem_glo90_mean_m"].fillna(0.0).to_numpy(dtype=float)
            if "dem_glo90_mean_m" in raw_grid_df.columns
            else np.zeros(n, dtype=float)
        )
        elev_m = np.clip(vals, 0.0, None) * 180.0 * float(extrusion_scale)
        return (
            np.round(elev_m, 1),
            "ZONAL_CELL_MEAN_ELEVATION_M",
            "Copernicus GLO-90 0.1° cell mean meters ASL (NOT a continuous 3D terrain mesh; TERRAIN_ELEVATION_UNAVAILABLE)",
        )

    if extrusion_metric == "Baseline Priority Score":
        vals = grid_cov_df["priority_score"].to_numpy(dtype=float)
        max_v = max(float(np.max(vals)), 1e-6)
        elev_m = (vals / max_v) * 28000.0 * float(extrusion_scale)
    elif extrusion_metric.startswith("Hotspot Density"):
        vals = np.log1p(np.clip(grid_cov_df["hotspot_density_km2"].fillna(0.0).to_numpy(dtype=float), 0.0, None))
        max_v = max(float(np.max(vals)), 1e-6)
        elev_m = (vals / max_v) * 28000.0 * float(extrusion_scale)
    elif extrusion_metric.startswith("Total FRP Density"):
        vals = np.log1p(np.clip(grid_cov_df["frp_total_density_mw_km2"].fillna(0.0).to_numpy(dtype=float), 0.0, None))
        max_v = max(float(np.max(vals)), 1e-6)
        elev_m = (vals / max_v) * 28000.0 * float(extrusion_scale)
    else:
        # Active Demand Weight
        vals = np.clip(grid_cov_df["demand_weight"].fillna(0.0).to_numpy(dtype=float), 0.0, None)
        max_v = max(float(np.max(vals)), 1e-6)
        elev_m = (vals / max_v) * 28000.0 * float(extrusion_scale)

    return (
        np.round(elev_m, 1),
        "ANALYTICAL_EXTRUSION",
        f"3D column height encodes {extrusion_metric} (ANALYTICAL VISUALIZATION — NOT geographic elevation).",
    )


def build_tactical_3d_payload(
    bundle: DeploymentDataBundle,
    result: DeploymentEvaluationResult,
    model_view: dict[str, Any],
    extrusion_metric: str = "Active Demand Weight",
    extrusion_scale: float = 1.0,
    color_by: str = "Active Model Clusters",
    visible_layers: dict[str, bool] | None = None,
    selected_grid_id: str | None = None,
    selected_base_id: str | None = None,
    interaction_mode: str = "Inspect Grid / Base",
    max_hotspots: int = 3500,
    focus_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Constructs the complete JSON-safe 3D visualization state consumed by `tactical_map_3d`.
    Zero analytics are delegated to JavaScript.
    """
    layers = visible_layers or {
        "boundary": True,
        "grid": True,
        "active_clusters": True,
        "hotspots": True,
        "vulnerability": False,
        "priority_tiers": False,
        "existing_infra": True,
        "candidate_sites": False,
        "user_bases": True,
        "coverage_zones": True,
        "unserved_demand": True,
        "elevation_zonal": extrusion_metric.startswith("Zonal Mean Elevation"),
        "roads": False,
    }

    grid_cov = result.grid_coverage_df
    raw_grid = bundle.grid_df
    color_map: dict[int, list[int]] = model_view.get("color_map", {})

    elev_m, height_semantic_type, height_note = _compute_elevation_m(
        grid_cov, raw_grid, extrusion_metric=extrusion_metric, extrusion_scale=extrusion_scale
    )

    grid_records: list[dict[str, Any]] = []
    roads_records: list[dict[str, Any]] = []
    unserved_records: list[dict[str, Any]] = []

    has_roads = "osm_road_density_km_km2" in raw_grid.columns

    for idx in range(len(grid_cov)):
        row = grid_cov.iloc[idx]
        raw_row = raw_grid.iloc[idx]
        lon0, lon1 = float(row["lon_min"]), float(row["lon_max"])
        lat0, lat1 = float(row["lat_min"]), float(row["lat_max"])
        poly = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]

        cid = int(row["cluster_id"])
        vuln_cls = str(row["vulnerability_class"])
        prio_cls = str(row["priority_class"])

        if color_by == "Vulnerability Tiers":
            fill = list(VULNERABILITY_COLORS.get(vuln_cls, [100, 116, 139, 170]))
        elif color_by == "Priority Tiers":
            fill = list(PRIORITY_COLORS.get(prio_cls, [100, 116, 139, 170]))
        elif color_by == "Coverage Status":
            fill = [34, 211, 238, 210] if bool(row["is_covered"]) else [239, 68, 68, 175]
        elif color_by == "Zonal DEM Elevation":
            dem_v = float(raw_row["dem_glo90_mean_m"]) if pd.notna(raw_row.get("dem_glo90_mean_m")) else 0.0
            t = min(max(dem_v / 300.0, 0.0), 1.0)
            fill = [int(30 + 210 * t), int(180 - 90 * abs(t - 0.5)), int(220 * (1 - t)), 200]
        else:
            fill = list(color_map.get(cid, [56, 189, 248, 190]))

        if selected_grid_id and str(row["grid_id"]) == str(selected_grid_id):
            fill = [255, 255, 255, 240]

        est_t = float(row["estimated_response_time_min"]) if pd.notna(row["estimated_response_time_min"]) else None
        near_km = float(row["nearest_effective_road_km"]) if pd.notna(row["nearest_effective_road_km"]) else None
        dem_m = float(row["dem_glo90_mean_m"]) if pd.notna(row.get("dem_glo90_mean_m")) else None

        rec = {
            "grid_id": str(row["grid_id"]),
            "polygon": poly,
            "center_lon": round(float(row["center_lon"]), 5),
            "center_lat": round(float(row["center_lat"]), 5),
            "elevation_m": float(elev_m[idx]),
            "fill_color": fill,
            "cluster_id": cid,
            "cluster_label": str(row["labels_display"]),
            "cluster_kmeans": int(raw_row["cluster_kmeans"]),
            "cluster_hdbscan": int(raw_row["cluster_hdbscan"]),
            "cluster_dec": int(raw_row["cluster_dec"]),
            "is_hdbscan_noise": bool(row["is_hdbscan_noise"]),
            "priority_class": prio_cls,
            "priority_rank": int(row["priority_rank"]),
            "priority_score": round(float(row["priority_score"]), 4),
            "demand_weight": round(float(row["demand_weight"]), 4),
            "vulnerability_class": vuln_cls,
            "vulnerability_score": round(float(row["vulnerability_score"]), 4),
            "hotspot_count": int(row["hotspot_count"]),
            "fire_days": int(row["fire_days"]),
            "is_covered": bool(row["is_covered"]),
            "is_overlap": bool(row["is_overlapping_coverage"]),
            "assigned_base_id": str(row["assigned_base_id"]) if pd.notna(row["assigned_base_id"]) else None,
            "nearest_effective_road_km": round(near_km, 2) if near_km is not None else None,
            "estimated_response_time_min": round(est_t, 1) if est_t is not None else None,
            "dem_glo90_mean_m": round(dem_m, 1) if dem_m is not None else None,
        }
        grid_records.append(rec)

        if not bool(row["is_covered"]) and not bool(row["excluded_from_objective"]) and float(row["demand_weight"]) > 0.0:
            unserved_records.append(
                {
                    "grid_id": rec["grid_id"],
                    "polygon": poly,
                    "center_lon": rec["center_lon"],
                    "center_lat": rec["center_lat"],
                    "elevation_m": max(float(elev_m[idx]) * 0.35, 1200.0),
                    "demand_weight": rec["demand_weight"],
                    "priority_class": prio_cls,
                }
            )

        if has_roads and pd.notna(raw_row.get("osm_road_density_km_km2")) and float(raw_row["osm_road_density_km_km2"]) > 0:
            rd = float(raw_row["osm_road_density_km_km2"])
            roads_records.append(
                {
                    "grid_id": rec["grid_id"],
                    "polygon": poly,
                    "road_density_km_km2": round(rd, 3),
                    "road_length_km": round(float(raw_row.get("osm_road_length_km", 0.0)), 2),
                    "fill_color": [56, 189, 248, int(min(220, 40 + rd * 180))],
                }
            )

    # Sample / sort hotspots by FRP descending so peak detections always remain visible
    hotspots_df = bundle.hotspots_df
    if not hotspots_df.empty:
        hs_sorted = hotspots_df.sort_values("frp", ascending=False).head(max(100, int(max_hotspots)))
        hotspot_points = [
            {
                "id": str(r.viirs_obs_idx),
                "lon": round(float(r.longitude), 5),
                "lat": round(float(r.latitude), 5),
                "frp": round(float(r.frp), 2) if pd.notna(r.frp) else 0.0,
                "date": str(r.acq_date),
            }
            for r in hs_sorted.itertuples()
        ]
    else:
        hotspot_points = []

    # Existing OSM fire stations (PARTIAL)
    osm_stations = [
        {
            "osm_id": str(r.osm_id),
            "name": str(r.name) if pd.notna(r.name) and str(r.name).strip() else f"OSM Station {r.osm_id}",
            "lon": round(float(r.longitude), 5),
            "lat": round(float(r.latitude), 5),
            "grid_id": str(r.grid_id) if pd.notna(r.grid_id) else None,
            "site_category": "EXISTING_FACILITY",
        }
        for r in bundle.osm_stations_df.itertuples()
    ]

    # Verified MCLP candidate sites (pre-computed in Python via select_candidate_sites)
    cands_df = select_candidate_sites(
        bundle.grid_df,
        n_candidates=int(bundle.opt_cfg["module1_base_location"]["n_candidates"]),
    )
    candidate_points = [
        {
            "candidate_id": str(r.candidate_id),
            "grid_id": str(r.grid_id),
            "lon": round(float(r.land_rep_lon), 5),
            "lat": round(float(r.land_rep_lat), 5),
            "priority_rank": int(r.priority_rank),
            "priority_score": round(float(r.priority_score), 4),
            "site_category": "VERIFIED_CANDIDATE",
        }
        for r in cands_df.itertuples()
    ]

    # Active user/optimized bases + geodesic coverage polygons (Python computed)
    detour = max(float(result.parameters.detour_factor), 1.0)
    # Geo effective circle: effective_road_km <= R_eff <=> haversine_km <= R_eff / detour
    geodesic_radius_km = min(
        float(result.parameters.coverage_radius_km) / detour,
        (float(result.parameters.avg_response_speed_kmh) * (float(result.parameters.response_time_threshold_min) / 60.0)) / detour,
    )

    val_lookup = (
        result.base_validations_df.set_index("base_id").to_dict(orient="index")
        if not result.base_validations_df.empty
        else {}
    )
    sum_lookup = (
        result.base_summary_df.set_index("base_id").to_dict(orient="index")
        if not result.base_summary_df.empty
        else {}
    )

    base_markers: list[dict[str, Any]] = []
    coverage_rings: list[dict[str, Any]] = []
    for b in result.base_sites:
        val_info = val_lookup.get(b.base_id, {})
        sum_info = sum_lookup.get(b.base_id, {})
        is_valid = bool(val_info.get("is_valid_for_eval", True))
        is_sel = selected_base_id is not None and b.base_id == selected_base_id
        marker_rec = {
            "base_id": b.base_id,
            "name": b.name,
            "lon": round(float(b.longitude), 5),
            "lat": round(float(b.latitude), 5),
            "site_category": b.site_category,
            "capacity_tier": str(sum_info.get("selected_tier", b.capacity_tier)),
            "is_valid_for_eval": is_valid,
            "in_riau_boundary": bool(val_info.get("in_riau_boundary", True)),
            "site_feasibility_flag": str(val_info.get("site_feasibility_flag", "SITE_FEASIBILITY_UNKNOWN")),
            "covered_cells": int(sum_info.get("covered_cells", 0)),
            "covered_demand": round(float(sum_info.get("covered_demand", 0.0)), 2),
            "selected": is_sel,
        }
        base_markers.append(marker_rec)
        if is_valid and layers.get("coverage_zones", True):
            coverage_rings.append(
                {
                    "base_id": b.base_id,
                    "name": b.name,
                    "polygon": _geodesic_ring_coords(b.latitude, b.longitude, geodesic_radius_km, n_points=48),
                    "geodesic_radius_km": round(geodesic_radius_km, 2),
                    "effective_radius_km": round(float(result.parameters.coverage_radius_km), 2),
                    "selected": is_sel,
                }
            )

    return {
        "model_name": result.parameters.model_name,
        "evaluation_mode": result.parameters.evaluation_mode,
        "interaction_mode": interaction_mode,
        "height_semantic_type": height_semantic_type,
        "height_note": height_note,
        "terrain_status": bundle.terrain_status,
        "visible_layers": layers,
        "boundary_geojson": bundle.boundary_geojson,
        "grid_cells": grid_records,
        "unserved_cells": unserved_records,
        "roads_cells": roads_records,
        "hotspots": hotspot_points,
        "osm_stations": osm_stations,
        "candidate_sites": candidate_points,
        "base_markers": base_markers,
        "coverage_rings": coverage_rings,
        "focus_target": focus_target,
        "selected_grid_id": selected_grid_id,
        "selected_base_id": selected_base_id,
    }
