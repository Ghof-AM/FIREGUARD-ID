"""Phase 9.1 & 9.3 tests: FIREGUARD ID v3 data integrity and model/coverage consistency."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.deployment.coverage_engine import evaluate_coverage
from src.deployment.data_service import load_deployment_data_bundle
from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.map_data_builder import _compute_elevation_m
from src.deployment.model_adapter import (
    HDBSCAN_NOISE_LABEL,
    HDBSCAN_NOISE_RGB,
    HDBSCAN_NOISE_TIER,
    compute_cluster_activity_index,
    get_model_view,
)
from src.deployment.scenario_manager import recommend_optimal_sites
from src.deployment.schemas import (
    EVALUATION_MODES,
    MODEL_NAMES,
    PROVENANCE_CATEGORIES,
    build_default_parameters,
)
from src.deployment.site_evaluator import validate_base_sites
from src.optimization.base_location import evaluate_base_selection
from src.utils import get_repo_root


@pytest.fixture(scope="module")
def bundle():
    return load_deployment_data_bundle()


def test_data_integrity_853_unique_grid_ids_and_crs_bounds(bundle) -> None:
    grid_df = bundle.grid_df
    assert len(grid_df) == 853
    assert grid_df["grid_id"].nunique() == 853
    assert not grid_df["grid_id"].isna().any()

    # Valid WGS84 bounds for Riau Province
    assert (grid_df["lon_min"] < grid_df["lon_max"]).all()
    assert (grid_df["lat_min"] < grid_df["lat_max"]).all()
    assert grid_df["center_lat"].between(-2.0, 3.0).all()
    assert grid_df["center_lon"].between(99.5, 104.5).all()
    assert grid_df["land_rep_lat"].between(-2.0, 3.0).all()
    assert grid_df["land_rep_lon"].between(99.5, 104.5).all()
    assert (grid_df["riau_area_fraction"] > 0.0).all()
    assert (grid_df["riau_area_fraction"] <= 1.0001).all()


def test_riau_boundary_geometry_valid(bundle) -> None:
    geom = bundle.boundary_geom
    assert geom is not None
    assert geom.is_valid
    assert not geom.is_empty
    assert geom.geom_type in {"MultiPolygon", "Polygon"}

    features = bundle.boundary_geojson.get("features", [])
    assert len(features) >= 1
    assert features[0]["properties"].get("GID_1") == "IDN.24_1"

    # Representative land points for Riau cells should fall inside or touch the boundary
    from shapely.geometry import Point

    covered = sum(
        bool(geom.covers(Point(float(r.land_rep_lon), float(r.land_rep_lat))))
        for r in bundle.grid_df[["land_rep_lon", "land_rep_lat"]].itertuples()
    )
    assert covered >= 850


def test_zero_missing_join_keys_across_models_and_profiles(bundle) -> None:
    root = get_repo_root()
    km_raw = pd.read_parquet(root / "outputs/models/kmeans/kmeans_assignments.parquet")
    hd_raw = pd.read_parquet(root / "outputs/models/hdbscan/hdbscan_assignments.parquet")
    dec_raw = pd.read_parquet(root / "outputs/models/dec/dec_assignments.parquet")

    grid_ids = set(bundle.grid_df["grid_id"])
    assert len(grid_ids) == 853
    assert set(km_raw["grid_id"]) == grid_ids
    assert set(hd_raw["grid_id"]) == grid_ids
    assert set(dec_raw["grid_id"]) == grid_ids

    for col in ("cluster_kmeans", "cluster_hdbscan", "cluster_dec"):
        assert not bundle.grid_df[col].isna().any()

    # Exact 1:1 alignment check against raw checkpoint parquets
    merged = (
        bundle.grid_df[["grid_id", "cluster_kmeans", "cluster_hdbscan", "cluster_dec"]]
        .merge(km_raw[["grid_id", "cluster_kmeans"]].rename(columns={"cluster_kmeans": "km_ref"}), on="grid_id")
        .merge(hd_raw[["grid_id", "cluster_hdbscan"]].rename(columns={"cluster_hdbscan": "hd_ref"}), on="grid_id")
        .merge(dec_raw[["grid_id", "cluster_dec"]].rename(columns={"cluster_dec": "dec_ref"}), on="grid_id")
    )
    assert len(merged) == 853
    assert (merged["cluster_kmeans"] == merged["km_ref"]).all()
    assert (merged["cluster_hdbscan"] == merged["hd_ref"]).all()
    assert (merged["cluster_dec"] == merged["dec_ref"]).all()

    for model_name in MODEL_NAMES:
        mv = get_model_view(bundle, model_name)
        assert len(mv["clusters_series"]) == 853
        assert len(mv["labels_display"]) == 853
        assert not mv["labels_display"].isna().any()


def test_hdbscan_noise_isolated_and_never_mislabeled_low_risk(bundle) -> None:
    noise_mask = bundle.grid_df["cluster_hdbscan"] == -1
    assert int(noise_mask.sum()) == 191
    assert int(bundle.grid_df["is_hdbscan_noise"].astype(bool).sum()) == 191
    assert (bundle.grid_df["is_hdbscan_noise"].astype(bool) == noise_mask).all()

    mv = get_model_view(bundle, "HDBSCAN")
    assert mv["n_noise"] == 191
    assert mv["n_clusters"] == 8

    noise_prof = mv["profiles_df"][mv["profiles_df"]["cluster_id"] == -1]
    assert len(noise_prof) == 1
    row = noise_prof.iloc[0]
    assert bool(row["is_noise"]) is True
    assert row["posthoc_tier"] == HDBSCAN_NOISE_TIER
    assert row["label_display"] == HDBSCAN_NOISE_LABEL
    assert "low risk" not in str(row["label_display"]).lower()
    assert row["posthoc_tier"] != "Low Observed Activity"
    assert row["posthoc_tier"] != "Zero-Detection Baseline"
    assert mv["color_map"][-1] == HDBSCAN_NOISE_RGB

    noise_cell_labels = mv["labels_display"].loc[mv["clusters_series"] == -1]
    assert (noise_cell_labels == HDBSCAN_NOISE_LABEL).all()


def test_viirs_surrogate_keys_provenance_and_terrain_unavailable(bundle) -> None:
    hotspots = bundle.hotspots_df
    assert len(hotspots) == 15510
    assert hotspots["viirs_obs_idx"].is_unique
    assert hotspots["viirs_obs_idx"].iloc[0] == "VIIRS_00000"
    assert hotspots["viirs_obs_idx"].iloc[-1] == "VIIRS_15509"
    assert hotspots["latitude"].between(-2.0, 3.0).all()
    assert hotspots["longitude"].between(99.5, 104.5).all()

    assert len(bundle.provenance) >= 8
    for key, info in bundle.provenance.items():
        assert info["category"] in PROVENANCE_CATEGORIES, f"Invalid provenance category for {key}: {info}"
        assert info["artifact"]
        assert info["status"]
        assert info["note"]

    assert bundle.terrain_status == "TERRAIN_ELEVATION_UNAVAILABLE"
    assert bundle.provenance["dem_zonal"]["status"] == "VERIFIED_ZONAL_ONLY"
    assert "TERRAIN_ELEVATION_UNAVAILABLE" in bundle.provenance["dem_zonal"]["note"]

    # Check map_data_builder enforces semantic separation between analytical extrusion & zonal DEM
    dummy_cov = pd.DataFrame(
        {
            "priority_score": bundle.grid_df["priority_score"],
            "demand_weight": bundle.grid_df["priority_score"],
            "hotspot_density_km2": bundle.grid_df["hotspot_density_km2"],
            "frp_total_density_mw_km2": bundle.grid_df["frp_total_density_mw_km2"],
        }
    )
    _, h_type_ana, h_note_ana = _compute_elevation_m(dummy_cov, bundle.grid_df, "Active Demand Weight")
    assert h_type_ana == "ANALYTICAL_EXTRUSION"
    assert "NOT geographic elevation" in h_note_ana

    _, h_type_dem, h_note_dem = _compute_elevation_m(
        dummy_cov, bundle.grid_df, "Zonal Mean Elevation (m ASL — NOT 3D Terrain Mesh)"
    )
    assert h_type_dem == "ZONAL_CELL_MEAN_ELEVATION_M"
    assert "TERRAIN_ELEVATION_UNAVAILABLE" in h_note_dem


def test_cluster_counts_match_ground_truth(bundle) -> None:
    km_counts = bundle.grid_df["cluster_kmeans"].value_counts().to_dict()
    hd_counts = bundle.grid_df["cluster_hdbscan"].value_counts().to_dict()
    dec_counts = bundle.grid_df["cluster_dec"].value_counts().to_dict()

    assert km_counts == {0: 329, 1: 446, 2: 78}
    assert hd_counts == {-1: 191, 0: 249, 1: 46, 2: 77, 3: 92, 4: 91, 5: 30, 6: 39, 7: 38}
    assert dec_counts == {0: 444, 1: 240, 2: 169}

    mv_hd = get_model_view(bundle, "HDBSCAN")
    assert mv_hd["n_clusters"] == 8
    assert mv_hd["n_noise"] == 191


def test_mode_a_fixed_total_priority_across_models(bundle) -> None:
    expected_total = 362.633546
    baseline = bundle.grid_df["priority_score"].to_numpy(dtype=float)
    assert float(baseline.sum()) == pytest.approx(expected_total, abs=1e-5)

    weight_vectors: dict[str, np.ndarray] = {}
    for model_name in MODEL_NAMES:
        mv = get_model_view(bundle, model_name)
        weights, meta = compute_demand_weights(
            bundle=bundle,
            model_view=mv,
            evaluation_mode=EVALUATION_MODES[0],
            noise_policy="include_as_demand",
        )
        arr = weights.to_numpy(dtype=float)
        assert np.allclose(arr, baseline, atol=1e-12)
        assert meta["baseline_total_demand"] == pytest.approx(expected_total, abs=1e-5)
        assert meta["total_demand"] == pytest.approx(expected_total, abs=1e-5)
        assert meta["blend_weights"] == {"baseline_priority": 1.0, "cluster_activity": 0.0}
        weight_vectors[model_name] = arr

    assert np.allclose(weight_vectors["K-Means"], weight_vectors["HDBSCAN"], atol=1e-12)
    assert np.allclose(weight_vectors["K-Means"], weight_vectors["DEC"], atol=1e-12)


def test_mode_b_varies_cleanly_by_model_and_blends_deterministically(bundle) -> None:
    expected_total = 362.633546
    model_weights: dict[str, np.ndarray] = {}

    for model_name in MODEL_NAMES:
        mv = get_model_view(bundle, model_name)
        act = compute_cluster_activity_index(mv["profiles_df"])
        assert (act >= 0.0).all() and (act <= 1.0).all()

        w1, meta1 = compute_demand_weights(
            bundle=bundle,
            model_view=mv,
            evaluation_mode=EVALUATION_MODES[1],
            noise_policy="include_as_demand",
        )
        w2, meta2 = compute_demand_weights(
            bundle=bundle,
            model_view=mv,
            evaluation_mode=EVALUATION_MODES[1],
            noise_policy="include_as_demand",
        )
        assert np.allclose(w1.to_numpy(dtype=float), w2.to_numpy(dtype=float), atol=1e-12)
        assert meta1["total_demand"] == meta2["total_demand"] == pytest.approx(expected_total, abs=1e-4)
        assert meta1["blend_weights"] == {"baseline_priority": 0.50, "cluster_activity": 0.50}
        assert len(meta1["per_cluster_weights"]) == len(mv["profiles_df"])
        model_weights[model_name] = w1.to_numpy(dtype=float)

    # Mode B must vary meaningfully across the three distinct clusterings
    assert not np.allclose(model_weights["K-Means"], model_weights["HDBSCAN"], atol=1e-4)
    assert not np.allclose(model_weights["K-Means"], model_weights["DEC"], atol=1e-4)
    assert not np.allclose(model_weights["HDBSCAN"], model_weights["DEC"], atol=1e-4)


def test_evaluate_coverage_matches_base_location_on_shared_priority_baseline(bundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    mv = get_model_view(bundle, "K-Means")
    dw, dm = compute_demand_weights(bundle, mv, EVALUATION_MODES[0], "include_as_demand")
    bases, _ = recommend_optimal_sites(bundle, mv, dw, params)
    assert len(bases) == params.n_bases

    val_df = validate_base_sites(bundle, bases, confirm_out_of_boundary=False)
    assert bool(val_df["is_valid_for_eval"].all())

    cov_out = evaluate_coverage(
        bundle=bundle,
        base_sites=bases,
        base_validations_df=val_df,
        model_view=mv,
        demand_weights=dw,
        demand_meta=dm,
        params=params,
    )

    selected_sites_df = pd.DataFrame(
        [{"land_rep_lat": b.latitude, "land_rep_lon": b.longitude} for b in bases]
    )
    ref_metrics, ref_bases_df, ref_cells_df = evaluate_base_selection(
        df_prio=bundle.grid_df,
        selected_sites_df=selected_sites_df,
        coverage_radius_km=params.coverage_radius_km,
        max_response_time_min=params.response_time_threshold_min,
        detour_factor=params.detour_factor,
        speed_kmh=params.avg_response_speed_kmh,
    )

    rs = cov_out["regional_summary"]
    assert rs["covered_cells"] == ref_metrics["covered_cells_radius"]
    assert rs["covered_demand"] == pytest.approx(ref_metrics["covered_priority_score"], abs=1e-3)
    assert rs["tier1_covered_cells"] == ref_metrics["tier1_cells_covered_radius"]
    assert rs["mean_geodesic_km"] == pytest.approx(ref_metrics["mean_geodesic_km"], abs=1e-2)
    assert rs["mean_effective_road_km"] == pytest.approx(ref_metrics["mean_effective_road_km"], abs=1e-2)
    assert rs["p95_effective_road_km"] == pytest.approx(ref_metrics["p95_effective_road_km"], abs=1e-2)
    assert rs["mean_response_time_min"] == pytest.approx(ref_metrics["mean_travel_time_min"], abs=1e-2)

    assert np.array_equal(
        cov_out["grid_coverage_df"]["is_covered"].to_numpy(dtype=bool),
        ref_cells_df["is_covered_radius"].to_numpy(dtype=bool),
    )
    assert np.allclose(
        cov_out["base_coverage_df"]["assigned_demand_nearest"].to_numpy(dtype=float),
        ref_bases_df["assigned_priority_demand"].to_numpy(dtype=float),
        atol=1e-3,
    )
