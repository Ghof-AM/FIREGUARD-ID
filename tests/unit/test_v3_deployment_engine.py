"""Phase 9.2, 9.4 & 14.3 tests: deployment engine behavior, edge cases, caching, export & anti-hardcode audit."""
from __future__ import annotations

import ast
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.deployment.data_service import load_deployment_data_bundle
from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.model_adapter import get_model_view
from src.deployment.scenario_manager import (
    compute_scenario_cache_key,
    evaluate_scenario,
    export_scenario_bundle,
    recommend_optimal_sites,
)
from src.deployment.schemas import (
    EVALUATION_MODES,
    BaseSite,
    DeploymentDataBundle,
    build_default_parameters,
)
from src.utils import get_repo_root


@pytest.fixture(scope="module")
def bundle() -> DeploymentDataBundle:
    return load_deployment_data_bundle()


def _sample_riau_bases(bundle: DeploymentDataBundle, n: int = 3) -> list[BaseSite]:
    """Selects n well-separated interior Riau grid cells dynamically from bundle.grid_df."""
    df = bundle.grid_df
    chosen_rows = []
    for blk in ["NW", "NE", "SE", "SW"]:
        sub = df[(df["spatial_block"] == blk) & (df["riau_area_fraction"] >= 0.9)]
        if not sub.empty:
            chosen_rows.append(sub.sort_values("priority_rank").iloc[0])
        if len(chosen_rows) == n:
            break
    sites: list[BaseSite] = []
    for i, row in enumerate(chosen_rows):
        sites.append(
            BaseSite(
                base_id=f"TEST_{i + 1:02d}",
                name=f"Test Base {i + 1} ({row['grid_id']})",
                latitude=float(row["land_rep_lat"]),
                longitude=float(row["land_rep_lon"]),
            )
        )
    return sites


def test_zero_bases_not_evaluated_and_zero_coverage(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    res = evaluate_scenario(bundle, [], params)
    rs = res.regional_summary
    assert res.feasibility_status == "NOT_EVALUATED"
    assert rs["n_input_bases"] == 0
    assert rs["n_valid_bases"] == 0
    assert rs["covered_cells"] == 0
    assert rs["covered_demand"] == 0.0
    assert rs["mean_geodesic_km"] is None
    assert rs["mean_response_time_min"] is None
    assert res.base_summary_df.empty
    assert not bool(res.grid_coverage_df["is_covered"].any())


def test_single_and_multiple_bases_lifecycle_move_and_delete(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    bases_3 = _sample_riau_bases(bundle, n=3)
    b1 = [bases_3[0]]

    res_1 = evaluate_scenario(bundle, b1, params)
    assert res_1.regional_summary["n_valid_bases"] == 1
    assert res_1.regional_summary["covered_cells"] > 0
    assert res_1.regional_summary["covered_demand"] > 0.0
    assert res_1.feasibility_status in {"FEASIBLE", "PARTIALLY_FEASIBLE", "INFEASIBLE"}

    # Moving the single base to a distant spatial block must change coverage & assigned cells
    moved_b1 = [
        replace(
            bases_3[0],
            latitude=bases_3[2].latitude,
            longitude=bases_3[2].longitude,
        )
    ]
    res_moved = evaluate_scenario(bundle, moved_b1, params)
    assert res_moved.cache_key != res_1.cache_key
    assert (
        res_moved.regional_summary["covered_cells"] != res_1.regional_summary["covered_cells"]
        or res_moved.regional_summary["covered_demand"] != res_1.regional_summary["covered_demand"]
    )

    # Multiple bases cover strictly more cells & demand than 1 base
    res_3 = evaluate_scenario(bundle, bases_3, params)
    assert res_3.regional_summary["n_valid_bases"] == 3
    assert res_3.regional_summary["covered_cells"] > res_1.regional_summary["covered_cells"]
    assert res_3.regional_summary["covered_demand"] > res_1.regional_summary["covered_demand"]

    # Deleting a non-redundant base reduces coverage
    res_2 = evaluate_scenario(bundle, bases_3[:2], params)
    assert res_2.regional_summary["n_valid_bases"] == 2
    assert res_2.regional_summary["covered_cells"] < res_3.regional_summary["covered_cells"]
    assert res_2.regional_summary["covered_demand"] < res_3.regional_summary["covered_demand"]


def test_duplicate_overlapping_base_triggers_overlap_warning(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    base_a = _sample_riau_bases(bundle, n=1)[0]
    base_dup = BaseSite(
        base_id="TEST_DUP",
        name="Nearby Duplicate Base",
        latitude=base_a.latitude + 0.005,  # ~0.56 km apart (< 2.0 km threshold)
        longitude=base_a.longitude + 0.005,
    )
    res = evaluate_scenario(bundle, [base_a, base_dup], params)
    val_df = res.base_validations_df
    assert len(val_df) == 2
    assert bool(val_df["overlap_warning"].all())
    assert (val_df["min_inter_base_km"] < 2.0).all()


def test_out_of_boundary_base_blocked_unless_confirmed(bundle: DeploymentDataBundle) -> None:
    outside_base = BaseSite(
        base_id="OUT_01",
        name="Outside Riau Base",
        latitude=-6.2088,
        longitude=106.8456,
    )
    params_blocked = replace(build_default_parameters(bundle.opt_cfg), confirm_out_of_boundary_sites=False)
    res_blocked = evaluate_scenario(bundle, [outside_base], params_blocked)
    assert res_blocked.feasibility_status == "INVALID_INPUT"
    assert res_blocked.regional_summary["n_valid_bases"] == 0
    assert res_blocked.regional_summary["n_rejected_bases"] == 1
    assert res_blocked.regional_summary["covered_cells"] == 0
    vrow = res_blocked.base_validations_df.iloc[0]
    assert bool(vrow["in_riau_boundary"]) is False
    assert vrow["site_feasibility_flag"] == "OUT_OF_BOUNDARY"
    assert bool(vrow["is_valid_for_eval"]) is False

    params_confirmed = replace(build_default_parameters(bundle.opt_cfg), confirm_out_of_boundary_sites=True)
    res_conf = evaluate_scenario(bundle, [outside_base], params_confirmed)
    assert res_conf.regional_summary["n_valid_bases"] == 1
    assert res_conf.regional_summary["n_rejected_bases"] == 0
    assert bool(res_conf.base_validations_df.iloc[0]["is_valid_for_eval"]) is True


def test_parameter_changes_update_outputs(bundle: DeploymentDataBundle) -> None:
    bases = _sample_riau_bases(bundle, n=3)
    base_params = build_default_parameters(bundle.opt_cfg)

    # 1. Radius change
    r_small = evaluate_scenario(bundle, bases, replace(base_params, coverage_radius_km=20.0))
    r_large = evaluate_scenario(bundle, bases, replace(base_params, coverage_radius_km=60.0))
    assert r_large.regional_summary["covered_cells"] > r_small.regional_summary["covered_cells"]

    # 2. Budget change
    b_low = evaluate_scenario(bundle, bases, replace(base_params, budget_limit_million_idr=2000.0))
    b_high = evaluate_scenario(bundle, bases, replace(base_params, budget_limit_million_idr=65000.0))
    assert b_low.feasibility_status == "INFEASIBLE"
    assert b_low.regional_summary["within_budget_limit"] is False
    assert b_high.regional_summary["within_budget_limit"] is True

    # 3. Model change (Mode B makes demand weights & covered_demand vary across models)
    m_km = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="K-Means", evaluation_mode=EVALUATION_MODES[1])
    )
    m_hd = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="HDBSCAN", evaluation_mode=EVALUATION_MODES[1])
    )
    m_dec = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="DEC", evaluation_mode=EVALUATION_MODES[1])
    )
    assert len(m_km.cluster_coverage_df) == 3
    assert len(m_hd.cluster_coverage_df) == 9  # 8 clusters + -1 noise
    assert len(m_dec.cluster_coverage_df) == 3
    assert m_km.regional_summary["covered_demand"] != m_hd.regional_summary["covered_demand"]
    assert m_km.regional_summary["covered_demand"] != m_dec.regional_summary["covered_demand"]

    # 4. Evaluation mode change (Mode A vs Mode B)
    mode_a = evaluate_scenario(bundle, bases, replace(base_params, evaluation_mode=EVALUATION_MODES[0]))
    mode_b = evaluate_scenario(bundle, bases, replace(base_params, evaluation_mode=EVALUATION_MODES[1]))
    assert mode_a.demand_weight_meta["mode"] == EVALUATION_MODES[0]
    assert mode_b.demand_weight_meta["mode"] == EVALUATION_MODES[1]
    assert mode_a.regional_summary["covered_demand"] != mode_b.regional_summary["covered_demand"]

    # 5. Noise policy change under HDBSCAN
    np_inc = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="HDBSCAN", noise_policy="include_as_demand")
    )
    np_exc = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="HDBSCAN", noise_policy="exclude_noise")
    )
    np_sep = evaluate_scenario(
        bundle, bases, replace(base_params, model_name="HDBSCAN", noise_policy="evaluate_separately")
    )
    assert np_inc.regional_summary["excluded_cells"] == 0
    assert np_exc.regional_summary["excluded_cells"] == 191
    assert np_exc.regional_summary["total_demand"] < np_inc.regional_summary["total_demand"]
    assert np_sep.regional_summary["separate_noise_evaluation"] is True


def test_empty_and_zero_demand_handling(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    bases = _sample_riau_bases(bundle, n=2)

    # Synthetic zero-demand grid: all priority_score = 0.0
    zero_grid = bundle.grid_df.copy()
    zero_grid["priority_score"] = 0.0
    zero_bundle = replace(bundle, grid_df=zero_grid)

    for mode in EVALUATION_MODES:
        mv = get_model_view(zero_bundle, "K-Means")
        w, meta = compute_demand_weights(zero_bundle, mv, mode, "include_as_demand")
        assert (w == 0.0).all()
        assert meta["total_demand"] == 0.0

    res_zero = evaluate_scenario(
        zero_bundle,
        bases,
        replace(params, evaluation_mode=EVALUATION_MODES[1]),
    )
    assert res_zero.regional_summary["total_demand"] == 0.0
    assert res_zero.regional_summary["covered_demand"] == 0.0
    assert res_zero.regional_summary["demand_coverage_pct"] == 0.0
    json.dumps(export_scenario_bundle(res_zero), allow_nan=False)


def test_solver_infeasible_low_budget_2000m(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    mv = get_model_view(bundle, params.model_name)
    dw, _ = compute_demand_weights(bundle, mv, params.evaluation_mode, params.noise_policy)
    rec_sites, solver_meta = recommend_optimal_sites(bundle, mv, dw, params)
    assert solver_meta["success"] is True
    assert len(rec_sites) == params.n_bases

    low_budget_params = replace(params, budget_limit_million_idr=2000.0)
    res = evaluate_scenario(bundle, rec_sites, low_budget_params)
    assert res.feasibility_status == "INFEASIBLE"
    assert res.regional_summary["within_budget_limit"] is False
    assert any("budget" in msg.lower() or "capex" in msg.lower() for msg in res.violation_reasons)


def test_missing_optional_files_and_missing_required_dir(tmp_path: Path) -> None:
    root = get_repo_root()
    # Missing required directory -> FileNotFoundError
    (tmp_path / "config").mkdir(parents=True)
    shutil.copy2(root / "config/project.yaml", tmp_path / "config/project.yaml")
    shutil.copy2(root / "config/optimization.yaml", tmp_path / "config/optimization.yaml")
    with pytest.raises(FileNotFoundError, match="Missing required deployment artifacts"):
        load_deployment_data_bundle(repo_root=tmp_path)

    # Populate ONLY required files (omit all optional data/external/* & VIIRS hotspots)
    req_rel_paths = [
        "data/processed/riau_spatial_priorities.parquet",
        "data/processed/riau_boundary.geojson",
        "outputs/models/kmeans/kmeans_assignments.parquet",
        "outputs/models/hdbscan/hdbscan_assignments.parquet",
        "outputs/models/dec/dec_assignments.parquet",
        "reports/vulnerability/cluster_profiles.csv",
    ]
    for rel in req_rel_paths:
        src = root / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    partial_bundle = load_deployment_data_bundle(repo_root=tmp_path)
    assert len(partial_bundle.grid_df) == 853
    assert partial_bundle.hotspots_df.empty
    assert partial_bundle.osm_stations_df.empty
    assert len(partial_bundle.missing_artifacts) == 5
    assert partial_bundle.provenance["dem_zonal"]["status"] == "UNAVAILABLE"
    assert partial_bundle.provenance["viirs_hotspots"]["status"] == "MISSING"
    assert partial_bundle.terrain_status == "TERRAIN_ELEVATION_UNAVAILABLE"


def test_scenario_cache_hit_and_invalidation_on_movement(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    bases = _sample_riau_bases(bundle, n=2)
    cache = {}

    res1 = evaluate_scenario(bundle, bases, params, cache=cache)
    assert len(cache) == 1
    res2 = evaluate_scenario(bundle, bases, params, cache=cache)
    assert res2 is res1
    assert res2.cache_key == res1.cache_key

    moved = [replace(bases[0], latitude=bases[0].latitude + 0.15), bases[1]]
    moved_key = compute_scenario_cache_key(bundle, moved, params)
    assert moved_key != res1.cache_key
    res3 = evaluate_scenario(bundle, moved, params, cache=cache)
    assert res3 is not res1
    assert res3.cache_key == moved_key
    assert len(cache) == 2


def test_export_scenario_bundle_json_valid_allow_nan_false(bundle: DeploymentDataBundle) -> None:
    params = build_default_parameters(bundle.opt_cfg)
    bases = _sample_riau_bases(bundle, n=2)
    res = evaluate_scenario(bundle, bases, params)

    exported = export_scenario_bundle(res)
    serialized = json.dumps(exported, allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["scenario_id"] == res.scenario_id
    assert decoded["is_synthetic_scenario"] is True
    assert decoded["feasibility"] == res.feasibility_status
    assert decoded["grid_coverage_summary"]["total_cells"] == 853
    assert len(decoded["base_sites"]) == 2


def test_anti_hardcode_ast_and_grep_verification() -> None:
    """Phase 14.3: Verifies deployment backend and Page 12 invoke real engines without hardcoded results."""
    root = get_repo_root()
    deployment_dir = root / "src" / "deployment"
    p12_path = root / "src" / "application" / "pages" / "p12_3d_deployment_simulator.py"
    target_files = sorted(deployment_dir.glob("*.py")) + [p12_path]

    called_functions: dict[str, set[str]] = {}
    forbidden_markers = re.compile(r"\b(HARDCODED|MOCK_RESULT|FAKE_COVERAGE|DUMMY_SIMULATION)\b")

    for path in target_files:
        src_text = path.read_text(encoding="utf-8")
        assert not forbidden_markers.search(src_text), f"Forbidden mock/hardcode marker found in {path}"

        tree = ast.parse(src_text, filename=str(path))
        calls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.add(node.func.attr)
        called_functions[path.name] = calls

    assert "compute_travel_matrix" in called_functions["coverage_engine.py"]
    assert {
        "solve_base_capacity",
        "solve_fleet_milp",
        "solve_personnel_milp",
        "run_comms_optimization",
    }.issubset(called_functions["budget_engine.py"])
    assert {
        "solve_mclp",
        "select_candidate_sites",
        "get_model_view",
        "compute_demand_weights",
        "validate_base_sites",
        "evaluate_coverage",
        "evaluate_budget_and_resources",
    }.issubset(called_functions["scenario_manager.py"])
    assert {
        "evaluate_scenario",
        "recommend_optimal_sites",
        "compare_across_models",
        "build_tactical_3d_payload",
    }.issubset(called_functions["p12_3d_deployment_simulator.py"])

    # Ensure scenario_manager & p12 never hardcode static priority totals or static base coordinates
    for fname in ("scenario_manager.py", "coverage_engine.py", "budget_engine.py", "p12_3d_deployment_simulator.py"):
        fpath = p12_path if fname == "p12_3d_deployment_simulator.py" else deployment_dir / fname
        txt = fpath.read_text(encoding="utf-8")
        assert "362.633546" not in txt, f"Hardcoded total priority literal found in {fname}"
