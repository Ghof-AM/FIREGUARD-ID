"""Phase 9.5 & 9.6 tests: Streamlit Page P12 UI integration & performance benchmark telemetry."""
from __future__ import annotations

import json
import shutil
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.application.state.session_state import PAGE_NAMES
from src.deployment import budget_engine
from src.deployment.comparison_engine import compare_across_models
from src.deployment.data_service import load_deployment_data_bundle
from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.map_data_builder import build_tactical_3d_payload
from src.deployment.model_adapter import get_model_view
from src.deployment.scenario_manager import evaluate_scenario, recommend_optimal_sites
from src.deployment.schemas import EVALUATION_MODES, BaseSite, build_default_parameters
from src.utils import ensure_dir, get_repo_root

P12_PAGE_NAME = next(name for name in PAGE_NAMES if "3D Strategic Deployment Simulator" in name)


def _open_p12_apptest(timeout: int = 60) -> AppTest:
    at = AppTest.from_file("src/application/app.py", default_timeout=timeout)
    at.run(timeout=timeout)
    assert not at.exception, f"App initial load failed: {at.exception}"
    at.sidebar.radio[0].set_value(P12_PAGE_NAME).run(timeout=timeout)
    assert not at.exception, f"Page 12 load failed: {at.exception}"
    return at


def _metric_map(at: AppTest) -> dict[str, tuple[str, str]]:
    return {m.label: (str(m.value), str(m.delta)) for m in at.metric}


def test_p12_ui_full_interactive_workflow() -> None:
    step_timeout = 180
    at = _open_p12_apptest(timeout=step_timeout)

    # Initial render assertions
    assert any("3D Strategic Deployment Simulator" in h.value for h in at.header)
    initial_bases = list(at.session_state["v3_scenario_bases"])
    assert len(initial_bases) == 10
    metrics_km = _metric_map(at)
    assert metrics_km["Valid / Input Bases"][0] == "10 / 10"

    # Export JSON download button exists
    dl_buttons = at.get("download_button")
    assert any("Export Scenario Bundle (JSON)" in b.proto.label for b in dl_buttons)

    # Switch K-Means -> HDBSCAN -> DEC (and test Mode B so demand coverage also changes across models)
    at.selectbox(key="v3_eval_mode").set_value(EVALUATION_MODES[1]).run(timeout=step_timeout)
    assert not at.exception
    cov_km_mode_b = _metric_map(at)["Priority Demand Covered"][0]
    prof_km_rows = len(at.dataframe[0].value)
    assert prof_km_rows == 3

    at.selectbox(key="v3_model_name").set_value("HDBSCAN").run(timeout=step_timeout)
    assert not at.exception
    assert at.selectbox(key="v3_noise_policy") is not None
    cov_hd_mode_b = _metric_map(at)["Priority Demand Covered"][0]
    prof_hd_rows = len(at.dataframe[0].value)
    assert prof_hd_rows == 9  # 8 clusters + -1 noise
    assert cov_hd_mode_b != cov_km_mode_b

    at.selectbox(key="v3_model_name").set_value("DEC").run(timeout=step_timeout)
    assert not at.exception
    cov_dec_mode_b = _metric_map(at)["Priority Demand Covered"][0]
    prof_dec_rows = len(at.dataframe[0].value)
    assert prof_dec_rows == 3
    assert cov_dec_mode_b != cov_hd_mode_b

    # Clear Bases -> 0 valid bases
    clear_btn = [b for b in at.button if b.label == "Clear Bases"][0]
    clear_btn.click().run(timeout=step_timeout)
    assert not at.exception
    assert len(at.session_state["v3_scenario_bases"]) == 0
    metrics_cleared = _metric_map(at)
    assert metrics_cleared["Valid / Input Bases"][0] == "0 / 0"
    assert metrics_cleared["Regional Cell Coverage"][0] == "0.00%"

    # Add Hypothetical Base updates base count
    add_btn = [b for b in at.button if b.label == "Add Hypothetical Base"][0]
    add_btn.click().run(timeout=step_timeout)
    assert not at.exception
    assert len(at.session_state["v3_scenario_bases"]) == 1
    assert _metric_map(at)["Valid / Input Bases"][0] == "1 / 1"

    # Run MILP Opt restores recommended bases
    opt_btn = [b for b in at.button if b.label == "Run MILP Opt"][0]
    opt_btn.click().run(timeout=step_timeout)
    assert not at.exception
    assert len(at.session_state["v3_scenario_bases"]) == 10
    assert _metric_map(at)["Valid / Input Bases"][0] == "10 / 10"

    # Save Scenario populates comparison table
    save_btn = [b for b in at.button if b.label == "Save Scenario to Comparison"][0]
    save_btn.click().run(timeout=step_timeout)
    assert not at.exception
    saved = at.session_state["v3_saved_scenarios"]
    assert len(saved) >= 1
    assert any(
        "scenario_id" in df.value.columns and len(df.value) >= 1
        for df in at.dataframe
    )

    # Toggle layer checkboxes cleanly
    at.checkbox(key="v3_l_cands").set_value(True).run(timeout=step_timeout)
    assert not at.exception
    assert at.checkbox(key="v3_l_cands").value is True

    at.checkbox(key="v3_l_roads").set_value(True).run(timeout=step_timeout)
    assert not at.exception
    assert at.checkbox(key="v3_l_roads").value is True

    at.checkbox(key="v3_l_hotspots").set_value(False).run(timeout=step_timeout)
    assert not at.exception
    assert at.checkbox(key="v3_l_hotspots").value is False


def test_p12_ui_missing_artifact_shows_informative_error(monkeypatch, tmp_path: Path) -> None:
    from src.application.pages import p12_3d_deployment_simulator
    from src.deployment import data_service

    root = get_repo_root()
    (tmp_path / "config").mkdir(parents=True)
    shutil.copy2(root / "config/project.yaml", tmp_path / "config/project.yaml")
    shutil.copy2(root / "config/optimization.yaml", tmp_path / "config/optimization.yaml")

    p12_3d_deployment_simulator._get_bundle.clear()
    monkeypatch.setattr(data_service, "get_repo_root", lambda: tmp_path)

    try:
        at = AppTest.from_file("src/application/app.py", default_timeout=30)
        at.run(timeout=30)
        assert not at.exception
        at.sidebar.radio[0].set_value(P12_PAGE_NAME).run(timeout=30)
        assert not at.exception
        assert len(at.error) >= 1
        assert "Missing required deployment artifacts" in at.error[0].value
        assert len(at.code) >= 1
        assert "python -m src.application.pipeline --stages all" in at.code[0].value
    finally:
        monkeypatch.undo()
        p12_3d_deployment_simulator._get_bundle.clear()


def test_performance_benchmarks_and_write_telemetry() -> None:
    """Phase 9.6: Measures actual execution timings & tracemalloc peak memory and writes telemetry JSON."""
    budget_engine._COMMS_CACHE.clear()
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        bundle = load_deployment_data_bundle()
        load_ms = (time.perf_counter() - t0) * 1000.0

        params = build_default_parameters(bundle.opt_cfg)
        mv_km = get_model_view(bundle, params.model_name)
        dw_km, _ = compute_demand_weights(bundle, mv_km, params.evaluation_mode, params.noise_policy)
        bases, _ = recommend_optimal_sites(bundle, mv_km, dw_km, params)

        eval_cache = {}
        t1 = time.perf_counter()
        res_cold = evaluate_scenario(bundle, bases, params, cache=eval_cache)
        cold_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        res_warm = evaluate_scenario(bundle, bases, params, cache=eval_cache)
        warm_ms = (time.perf_counter() - t2) * 1000.0
        assert res_warm is res_cold

        extra_site = BaseSite(
            base_id="BENCH_ADD",
            name="Benchmark Added Base",
            latitude=float(bundle.grid_df.iloc[0]["land_rep_lat"]),
            longitude=float(bundle.grid_df.iloc[0]["land_rep_lon"]),
        )
        bases_added = list(bases) + [extra_site]
        t3 = time.perf_counter()
        res_added = evaluate_scenario(bundle, bases_added, params, cache=eval_cache)
        add_base_ms = (time.perf_counter() - t3) * 1000.0
        assert res_added.regional_summary["n_valid_bases"] == len(bases) + 1

        bases_moved = list(bases)
        bases_moved[0] = replace(bases_moved[0], latitude=bases_moved[0].latitude + 0.2)
        t4 = time.perf_counter()
        res_moved = evaluate_scenario(bundle, bases_moved, params, cache=eval_cache)
        move_base_ms = (time.perf_counter() - t4) * 1000.0
        assert res_moved.cache_key != res_cold.cache_key

        t5 = time.perf_counter()
        payload = build_tactical_3d_payload(bundle=bundle, result=res_cold, model_view=mv_km)
        payload_ms = (time.perf_counter() - t5) * 1000.0
        assert len(payload["grid_cells"]) == 853

        t6 = time.perf_counter()
        cmp_df = compare_across_models(bundle, bases, params, cache=eval_cache)
        compare_ms = (time.perf_counter() - t6) * 1000.0
        assert len(cmp_df) == 3

        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    telemetry = {
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "n_grid_cells": int(len(bundle.grid_df)),
        "n_hotspots": int(len(bundle.hotspots_df)),
        "n_default_bases": int(len(bases)),
        "timings_ms": {
            "load_deployment_data_bundle_ms": round(load_ms, 2),
            "evaluate_scenario_cold_ms": round(cold_ms, 2),
            "evaluate_scenario_warm_cache_ms": round(warm_ms, 4),
            "add_base_evaluate_ms": round(add_base_ms, 2),
            "move_base_evaluate_ms": round(move_base_ms, 2),
            "build_tactical_3d_payload_ms": round(payload_ms, 2),
            "compare_across_models_ms": round(compare_ms, 2),
        },
        "memory_mb": {
            "tracemalloc_current_mb": round(current_bytes / (1024.0 * 1024.0), 2),
            "tracemalloc_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        },
        "is_synthetic_scenario": True,
    }

    out_dir = ensure_dir(get_repo_root() / "outputs" / "deployment")
    out_path = out_dir / "v3_benchmark_telemetry.json"
    out_path.write_text(json.dumps(telemetry, indent=2, allow_nan=False), encoding="utf-8")

    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["timings_ms"]["evaluate_scenario_warm_cache_ms"] < loaded["timings_ms"]["evaluate_scenario_cold_ms"]
    assert loaded["memory_mb"]["tracemalloc_peak_mb"] > 0.0
