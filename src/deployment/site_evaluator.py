"""
Site Validation & Geospatial Context Evaluator (`src/deployment/site_evaluator.py`).

Validates candidate/user-placed fire-response base coordinates against WGS84 bounds,
the GADM 4.1 Riau province MultiPolygon (respecting interior holes), nearest 0.1 deg
analytical grid cell attributes (land fraction, BIG peatland ratio, OSM fire station
proximity), and pairwise inter-base spacing thresholds.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point

from src.deployment.schemas import BaseSite, DeploymentDataBundle
from src.geospatial.geometry import haversine_km

VALIDATION_COLUMNS: tuple[str, ...] = (
    "base_id",
    "name",
    "latitude",
    "longitude",
    "site_category",
    "capacity_tier",
    "is_synthetic_scenario",
    "source_note",
    "coords_valid",
    "in_riau_boundary",
    "nearest_grid_id",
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


def _are_valid_coords(lat: Any, lon: Any) -> tuple[bool, float, float]:
    """Returns (is_valid, float_lat, float_lon) for finite WGS84 coordinates."""
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False, float("nan"), float("nan")
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return False, lat_f, lon_f
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return False, lat_f, lon_f
    return True, lat_f, lon_f


def validate_base_sites(
    bundle: DeploymentDataBundle,
    base_sites: list[BaseSite],
    confirm_out_of_boundary: bool = False,
    duplicate_threshold_km: float = 2.0,
) -> pd.DataFrame:
    """
    Validates a list of BaseSite objects against the Riau boundary, analytical grid,
    existing OSM fire stations, and inter-base spacing thresholds.

    Returns a DataFrame with one row per BaseSite (or an empty DataFrame with the
    full validation schema when `base_sites` is empty).
    """
    if not base_sites:
        return pd.DataFrame(columns=list(VALIDATION_COLUMNS))

    grid_df = bundle.grid_df
    grid_lats = grid_df["land_rep_lat"].to_numpy(dtype=float)
    grid_lons = grid_df["land_rep_lon"].to_numpy(dtype=float)
    has_peat = "peat_area_ratio" in grid_df.columns
    has_grid_osm_dist = "osm_dist_nearest_fire_station_km" in grid_df.columns

    osm_df = bundle.osm_stations_df
    has_osm_stations = (
        osm_df is not None
        and not osm_df.empty
        and "latitude" in osm_df.columns
        and "longitude" in osm_df.columns
    )
    if has_osm_stations:
        osm_lats = osm_df["latitude"].to_numpy(dtype=float)
        osm_lons = osm_df["longitude"].to_numpy(dtype=float)

    records: list[dict[str, Any]] = []
    valid_coord_indices: list[int] = []

    for idx, site in enumerate(base_sites):
        coords_ok, lat_f, lon_f = _are_valid_coords(site.latitude, site.longitude)
        if not coords_ok:
            records.append(
                {
                    "base_id": str(site.base_id),
                    "name": str(site.name),
                    "latitude": lat_f,
                    "longitude": lon_f,
                    "site_category": str(site.site_category),
                    "capacity_tier": str(site.capacity_tier),
                    "is_synthetic_scenario": bool(site.is_synthetic_scenario),
                    "source_note": str(site.source_note),
                    "coords_valid": False,
                    "in_riau_boundary": False,
                    "nearest_grid_id": None,
                    "nearest_grid_dist_km": float("nan"),
                    "grid_riau_area_fraction": float("nan"),
                    "peat_area_ratio": float("nan"),
                    "osm_dist_nearest_fire_station_km": float("nan"),
                    "nearest_osm_station_km": float("nan"),
                    "min_inter_base_km": float("nan"),
                    "overlap_warning": False,
                    "site_feasibility_flag": "INVALID_COORDS",
                    "is_valid_for_eval": False,
                    "validation_note": "Coordinates must be finite with lat in [-90, 90] and lon in [-180, 180].",
                }
            )
            continue

        valid_coord_indices.append(idx)
        in_boundary = bool(bundle.boundary_geom.covers(Point(lon_f, lat_f)))

        grid_dists = haversine_km(lat_f, lon_f, grid_lats, grid_lons)
        nearest_pos = int(np.argmin(grid_dists))
        nearest_row = grid_df.iloc[nearest_pos]
        nearest_grid_id = str(nearest_row["grid_id"])
        nearest_grid_dist_km = float(grid_dists[nearest_pos])
        riau_area_frac = float(nearest_row["riau_area_fraction"])
        peat_ratio = float(nearest_row["peat_area_ratio"]) if has_peat else float("nan")
        grid_osm_dist = (
            float(nearest_row["osm_dist_nearest_fire_station_km"])
            if has_grid_osm_dist
            else float("nan")
        )

        if has_osm_stations:
            osm_dists = haversine_km(lat_f, lon_f, osm_lats, osm_lons)
            nearest_osm_station_km = float(np.min(osm_dists))
        else:
            nearest_osm_station_km = float("nan")

        if not in_boundary:
            flag = "OUT_OF_BOUNDARY"
            is_valid_eval = bool(confirm_out_of_boundary)
            note = (
                "Outside Riau GADM boundary; included by explicit user confirmation."
                if is_valid_eval
                else "Outside Riau GADM boundary; excluded unless confirm_out_of_boundary=True."
            )
        elif riau_area_frac < 0.25:
            flag = "LOW_LAND_FRACTION_CHECK"
            is_valid_eval = True
            note = (
                f"Inside Riau boundary, but nearest cell {nearest_grid_id} has low Riau "
                f"land fraction ({riau_area_frac:.2f} < 0.25); verify coastal/border siting."
            )
        else:
            flag = "SITE_FEASIBILITY_UNKNOWN"
            is_valid_eval = True
            note = (
                "Inside Riau boundary; local geotechnical/land construction suitability "
                "data is unavailable (SITE_FEASIBILITY_UNKNOWN)."
            )

        records.append(
            {
                "base_id": str(site.base_id),
                "name": str(site.name),
                "latitude": lat_f,
                "longitude": lon_f,
                "site_category": str(site.site_category),
                "capacity_tier": str(site.capacity_tier),
                "is_synthetic_scenario": bool(site.is_synthetic_scenario),
                "source_note": str(site.source_note),
                "coords_valid": True,
                "in_riau_boundary": in_boundary,
                "nearest_grid_id": nearest_grid_id,
                "nearest_grid_dist_km": round(nearest_grid_dist_km, 4),
                "grid_riau_area_fraction": round(riau_area_frac, 6),
                "peat_area_ratio": round(peat_ratio, 6) if math.isfinite(peat_ratio) else float("nan"),
                "osm_dist_nearest_fire_station_km": (
                    round(grid_osm_dist, 4) if math.isfinite(grid_osm_dist) else float("nan")
                ),
                "nearest_osm_station_km": (
                    round(nearest_osm_station_km, 4)
                    if math.isfinite(nearest_osm_station_km)
                    else float("nan")
                ),
                "min_inter_base_km": float("nan"),
                "overlap_warning": False,
                "site_feasibility_flag": flag,
                "is_valid_for_eval": is_valid_eval,
                "validation_note": note,
            }
        )

    # Pairwise inter-base distances across sites with valid coordinates
    if len(valid_coord_indices) >= 2:
        v_lats = np.array([records[i]["latitude"] for i in valid_coord_indices], dtype=float)
        v_lons = np.array([records[i]["longitude"] for i in valid_coord_indices], dtype=float)
        pair_dists = haversine_km(v_lats[:, None], v_lons[:, None], v_lats[None, :], v_lons[None, :])
        np.fill_diagonal(pair_dists, np.inf)
        min_dists = np.min(pair_dists, axis=1)
        threshold = float(duplicate_threshold_km)
        for pos, rec_idx in enumerate(valid_coord_indices):
            min_d = float(min_dists[pos])
            records[rec_idx]["min_inter_base_km"] = round(min_d, 4)
            records[rec_idx]["overlap_warning"] = bool(min_d < threshold)

    return pd.DataFrame(records, columns=list(VALIDATION_COLUMNS))
