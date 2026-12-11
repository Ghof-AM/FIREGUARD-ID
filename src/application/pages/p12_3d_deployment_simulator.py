"""Page 12 — FIREGUARD ID v3: 3D Strategic Deployment Simulator."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.application.components.tactical_map_3d import render_tactical_map_3d
from src.application.services.export_service import df_to_csv_bytes, dict_to_json_bytes
from src.deployment.budget_engine import SYNTHETIC_BANNER
from src.deployment.comparison_engine import (
    compare_across_models,
    compare_scenarios,
    run_budget_and_count_tradeoff,
)
from src.deployment.demand_weighting import compute_demand_weights
from src.deployment.map_data_builder import EXTRUSION_METRICS, build_tactical_3d_payload
from src.deployment.model_adapter import get_model_view
from src.deployment.scenario_manager import (
    evaluate_scenario,
    export_scenario_bundle,
    recommend_optimal_sites,
)
from src.deployment.schemas import (
    CANDIDATE_MODES,
    CAPACITY_TIERS,
    EVALUATION_MODES,
    MODEL_NAMES,
    NOISE_POLICIES,
    BaseSite,
    DeploymentDataBundle,
    DeploymentEvaluationResult,
    DeploymentParameters,
    build_default_parameters,
)
from src.deployment.data_service import load_deployment_data_bundle


@st.cache_resource(show_spinner="Loading verified 853-cell Riau geospatial bundle...")
def _get_bundle() -> DeploymentDataBundle:
    return load_deployment_data_bundle()


def _clone_bases(bases: list[BaseSite]) -> list[BaseSite]:
    return [replace(b) for b in bases]


def _next_base_id(bases: list[BaseSite], prefix: str = "USER") -> str:
    existing = {b.base_id for b in bases}
    idx = 1
    while f"{prefix}_{idx:02d}" in existing:
        idx += 1
    return f"{prefix}_{idx:02d}"


def _status_badge_style(status: str) -> tuple[str, str]:
    palette = {
        "FEASIBLE": ("#10b981", "rgba(16, 185, 129, 0.16)"),
        "PARTIALLY_FEASIBLE": ("#f59e0b", "rgba(245, 158, 11, 0.16)"),
        "INFEASIBLE": ("#ef4444", "rgba(239, 68, 68, 0.18)"),
        "INVALID_INPUT": ("#f43f5e", "rgba(244, 63, 94, 0.18)"),
        "NOT_EVALUATED": ("#94a3b8", "rgba(148, 163, 184, 0.16)"),
    }
    return palette.get(status, ("#94a3b8", "rgba(148, 163, 184, 0.16)"))


def _inject_command_styles() -> None:
    st.markdown(
        """
        <style>
          .fg-cmd-bar {
            background: linear-gradient(90deg, #090e17 0%, #0f172a 60%, #111c2d 100%);
            border: 1px solid rgba(34, 211, 238, 0.35);
            border-radius: 6px;
            padding: 12px 16px;
            margin-bottom: 10px;
            color: #e2e8f0;
          }
          .fg-cmd-title {
            font-size: 16px; font-weight: 700; letter-spacing: 0.08em; color: #22d3ee; text-transform: uppercase;
          }
          .fg-cmd-sub {
            font-size: 12px; color: #94a3b8; margin-top: 2px;
          }
          .fg-panel-hdr {
            font-size: 12px; font-weight: 700; letter-spacing: 0.09em; color: #38bdf8;
            text-transform: uppercase; border-bottom: 1px solid rgba(56, 189, 248, 0.3);
            padding-bottom: 4px; margin-bottom: 8px;
          }
          .fg-disclaimer {
            background: rgba(245, 158, 11, 0.10);
            border-left: 3px solid #f59e0b;
            padding: 8px 12px;
            border-radius: 3px;
            font-size: 12px;
            margin-bottom: 10px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _handle_map_event(event: dict[str, Any] | None, bases: list[BaseSite]) -> bool:
    """Processes bidirectional 3D map events deduplicated by event_id. Returns True if rerun needed."""
    if not event or not isinstance(event, dict):
        return False
    event_id = event.get("event_id")
    if event_id and event_id == st.session_state.get("v3_last_map_event_id"):
        return False
    st.session_state["v3_last_map_event_id"] = event_id
    etype = event.get("event_type")

    if etype == "add_base" and event.get("lat") is not None and event.get("lon") is not None:
        new_id = _next_base_id(bases, prefix="USER")
        updated = _clone_bases(bases)
        updated.append(
            BaseSite(
                base_id=new_id,
                name=f"Manual Site {new_id}",
                latitude=float(event["lat"]),
                longitude=float(event["lon"]),
                site_category="USER_HYPOTHETICAL_SITE",
                capacity_tier="auto",
                is_synthetic_scenario=True,
                source_note="Placed interactively via 3D tactical map (synthetic scenario)",
            )
        )
        st.session_state["v3_scenario_bases"] = updated
        st.session_state["v3_selected_base_id"] = new_id
        st.session_state["v3_focus_target"] = None
        return True

    if etype == "move_base" and event.get("base_id"):
        bid = str(event["base_id"])
        updated = _clone_bases(bases)
        for b in updated:
            if b.base_id == bid:
                b.latitude = float(event["lat"])
                b.longitude = float(event["lon"])
                b.site_category = "USER_HYPOTHETICAL_SITE"
                b.source_note = "Relocated interactively on 3D map (synthetic scenario)"
                break
        st.session_state["v3_scenario_bases"] = updated
        st.session_state["v3_selected_base_id"] = bid
        st.session_state["v3_focus_target"] = None
        return True

    if etype == "delete_base" and event.get("base_id"):
        bid = str(event["base_id"])
        st.session_state["v3_scenario_bases"] = [b for b in _clone_bases(bases) if b.base_id != bid]
        if st.session_state.get("v3_selected_base_id") == bid:
            st.session_state["v3_selected_base_id"] = None
        st.session_state["v3_focus_target"] = None
        return True

    if etype == "select_base" and event.get("base_id"):
        st.session_state["v3_selected_base_id"] = str(event["base_id"])
        st.session_state["v3_focus_target"] = None
        return True

    if etype == "select_grid" and event.get("grid_id"):
        st.session_state["v3_selected_grid_id"] = str(event["grid_id"])
        st.session_state["v3_focus_target"] = None
        return True

    return False


def render() -> None:
    st.header("12. 3D Strategic Deployment Simulator")
    _inject_command_styles()

    try:
        bundle = _get_bundle()
    except FileNotFoundError as exc:
        st.error(f"Required geospatial/model artifacts missing: {exc}")
        st.code("python -m src.application.pipeline --stages all", language="bash")
        return
    except Exception as exc:
        st.error(f"Failed to initialize Deployment Data Bundle: {exc}")
        return

    default_params = build_default_parameters(bundle.opt_cfg)

    # Initialize default recommended base set once per session cleanly from actual MCLP solver
    if st.session_state.get("v3_scenario_bases") is None:
        mv_init = get_model_view(bundle, default_params.model_name)
        dw_init, _ = compute_demand_weights(bundle, mv_init, default_params.evaluation_mode, default_params.noise_policy)
        init_sites, _ = recommend_optimal_sites(bundle, mv_init, dw_init, default_params)
        st.session_state["v3_scenario_bases"] = init_sites

    bases: list[BaseSite] = _clone_bases(st.session_state["v3_scenario_bases"] or [])
    manifest_ts = (bundle.manifest or {}).get("executed_at_utc", "local-artifacts")

    # =========================================================================
    # LEFT INTELLIGENCE CONTROLS & RIGHT DEPLOYMENT CONTROLS READ BEFORE EVAL
    # =========================================================================
    st.markdown(
        f"""
        <div class="fg-disclaimer">
          <strong>{SYNTHETIC_BANNER}</strong> — Distances & travel times use the existing
          <code>haversine_km * {default_params.detour_factor} detour / {default_params.avg_response_speed_kmh} km/h</code>
          proxy (labeled <strong>ESTIMATED RESPONSE TIME</strong>). Continuous 3D web terrain relief is
          <code>{bundle.terrain_status}</code>; 3D heights depict analytical metrics or Copernicus GLO-90
          0.1° cell zonal means only.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_center, col_right = st.columns([1.15, 2.55, 1.3], gap="medium")

    with col_left:
        st.markdown('<div class="fg-panel-hdr">C. Intelligence & Model Layer</div>', unsafe_allow_html=True)
        model_name = st.selectbox("Clustering Model", list(MODEL_NAMES), index=0, key="v3_model_name")
        eval_mode = st.selectbox("Demand Evaluation Mode", list(EVALUATION_MODES), index=0, key="v3_eval_mode")

        noise_policy = "include_as_demand"
        if model_name == "HDBSCAN":
            noise_policy = st.selectbox(
                "HDBSCAN Noise (-1) Policy",
                list(NOISE_POLICIES),
                index=0,
                key="v3_noise_policy",
                help="191 sparse/extreme cells flagged -1: choose whether included as demand, excluded from objective, or evaluated separately.",
            )

        extrusion_metric = st.selectbox("3D Extrusion Indicator", list(EXTRUSION_METRICS), index=0, key="v3_extrusion_metric")
        color_by = st.selectbox(
            "Polygon Fill Coloring",
            ["Active Model Clusters", "Vulnerability Tiers", "Priority Tiers", "Coverage Status", "Zonal DEM Elevation"],
            index=0,
            key="v3_color_by",
        )
        extrusion_scale = st.slider("Extrusion Height Scale", min_value=0.2, max_value=2.5, value=1.0, step=0.1, key="v3_ext_scale")

        with st.expander("3D Tactical Layers (15)", expanded=False):
            l_boundary = st.checkbox("Riau GADM 4.1 Boundary", value=True, key="v3_l_boundary")
            l_grid = st.checkbox("0.1° Spatial Grid & Extrusion", value=True, key="v3_l_grid")
            l_clusters = st.checkbox("Active Model Cluster Fill", value=True, key="v3_l_clusters")
            l_hotspots = st.checkbox("Historical VIIRS Hotspots (OBSERVED)", value=True, key="v3_l_hotspots")
            l_bases = st.checkbox("Active Deployment Bases", value=True, key="v3_l_bases")
            l_cov = st.checkbox("Coverage Radius Zones", value=True, key="v3_l_cov")
            l_unserved = st.checkbox("Unserved Demand Outlines", value=True, key="v3_l_unserved")
            l_osm = st.checkbox("Existing OSM Stations (PARTIAL)", value=True, key="v3_l_osm")
            l_cands = st.checkbox("MCLP Candidate Grid Sites", value=False, key="v3_l_cands")
            l_roads = st.checkbox("OSM Road Density Proxy (PARTIAL)", value=False, key="v3_l_roads")
            max_hotspots = st.slider("VIIRS Hotspot Render Cap", 500, 15510, 2500, step=500, key="v3_max_hotspots")

        block_filter = st.selectbox("Spatial Block Focus", ["All Riau", "NE", "NW", "SE", "SW"], index=0, key="v3_block_filter")

    with col_right:
        st.markdown('<div class="fg-panel-hdr">D. Deployment & Scenario Panel</div>', unsafe_allow_html=True)
        base_ids = [b.base_id for b in bases]
        cur_sel_id = st.session_state.get("v3_selected_base_id")
        if cur_sel_id not in base_ids:
            cur_sel_id = None
            st.session_state["v3_selected_base_id"] = None

        panel_tab_options = ["Scenario Controls"] + (["Selected Base Detail"] if base_ids else [])
        active_right_tab = st.radio(
            "Right Panel View",
            panel_tab_options,
            index=1 if (cur_sel_id and len(panel_tab_options) > 1) else 0,
            horizontal=True,
            key="v3_right_panel_mode",
        )

        # Persistent parameter controls (defaults sourced strictly from config/optimization.yaml)
        scenario_name = st.text_input("Scenario Name", value="Scenario_01", key="v3_scenario_name")
        candidate_mode = st.selectbox("Site Selection Mode", list(CANDIDATE_MODES), index=0, key="v3_candidate_mode")

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            n_bases_req = st.slider("Target Bases (p)", 1, 20, int(default_params.n_bases), key="v3_n_bases")
            radius_km = st.slider("Coverage Radius (km)", 10.0, 80.0, float(default_params.coverage_radius_km), step=2.5, key="v3_radius_km")
            budget_limit = st.number_input(
                "Budget Limit (M IDR)",
                min_value=0.0,
                max_value=200000.0,
                value=float(default_params.budget_limit_million_idr),
                step=1000.0,
                key="v3_budget_limit",
            )
        with c_p2:
            resp_thresh_min = st.slider("Response Threshold (min)", 20.0, 120.0, float(default_params.response_time_threshold_min), step=5.0, key="v3_resp_min")
            cap_tier = st.selectbox("Capacity Tier Mode", list(CAPACITY_TIERS), index=0, key="v3_cap_tier")
            include_opex = st.checkbox("Include Annual OPEX in Budget", value=False, key="v3_incl_opex")

        with st.expander("Fleet, Crew & Proxy Assumptions (YAML Defaults)", expanded=False):
            n_trucks = st.number_input("Available Fire Trucks", 0, 100, int(default_params.available_fire_trucks), key="v3_trucks")
            n_tankers = st.number_input("Available Water Tankers", 0, 100, int(default_params.available_water_tankers), key="v3_tankers")
            n_pumps = st.number_input("Available Portable Pumps", 0, 200, int(default_params.available_portable_pumps), key="v3_pumps")
            n_crew = st.number_input("Total Personnel Pool", 0, 1000, int(default_params.total_personnel_available), key="v3_crew")
            n_relays = st.number_input("Max Comms Relays", 0, 25, int(default_params.max_relays), key="v3_relays")
            confirm_oab = st.checkbox("Allow Unconfirmed Out-of-Boundary Sites", value=False, key="v3_confirm_oob")

        params = DeploymentParameters(
            model_name=model_name,
            evaluation_mode=eval_mode,
            noise_policy=noise_policy,
            candidate_mode=candidate_mode,
            n_bases=int(n_bases_req),
            coverage_radius_km=float(radius_km),
            response_time_threshold_min=float(resp_thresh_min),
            detour_factor=float(default_params.detour_factor),
            avg_response_speed_kmh=float(default_params.avg_response_speed_kmh),
            budget_limit_million_idr=float(budget_limit),
            capacity_tier=cap_tier,
            available_fire_trucks=int(n_trucks),
            available_water_tankers=int(n_tankers),
            available_portable_pumps=int(n_pumps),
            total_personnel_available=int(n_crew),
            max_relays=int(n_relays),
            include_opex_in_budget=bool(include_opex),
            scenario_name=scenario_name.strip() or "Scenario_01",
            confirm_out_of_boundary_sites=bool(confirm_oab),
        )

        # Action buttons for base editing & optimization recommendation
        b_col1, b_col2, b_col3 = st.columns(3)
        with b_col1:
            if st.button("Run MILP Opt", use_container_width=True, type="primary"):
                mv_opt = get_model_view(bundle, model_name)
                dw_opt, _ = compute_demand_weights(bundle, mv_opt, eval_mode, noise_policy)
                rec_sites, _ = recommend_optimal_sites(bundle, mv_opt, dw_opt, params)
                st.session_state["v3_scenario_bases"] = rec_sites
                st.session_state["v3_selected_base_id"] = rec_sites[0].base_id if rec_sites else None
                st.rerun()
        with b_col2:
            if st.button("Clear Bases", use_container_width=True):
                st.session_state["v3_scenario_bases"] = []
                st.session_state["v3_selected_base_id"] = None
                st.rerun()
        with b_col3:
            if st.button("Reset Default", use_container_width=True):
                mv_rst = get_model_view(bundle, model_name)
                dw_rst, _ = compute_demand_weights(bundle, mv_rst, eval_mode, noise_policy)
                rst_sites, _ = recommend_optimal_sites(bundle, mv_rst, dw_rst, build_default_parameters(bundle.opt_cfg))
                st.session_state["v3_scenario_bases"] = rst_sites
                st.session_state["v3_selected_base_id"] = rst_sites[0].base_id if rst_sites else None
                st.rerun()

        with st.expander("Manual Add Base by Coordinates", expanded=False):
            m_name = st.text_input("Base Label", value=_next_base_id(bases), key="v3_manual_name")
            m_lat = st.number_input("Latitude", min_value=-5.0, max_value=6.0, value=0.5071, format="%.4f", key="v3_manual_lat")
            m_lon = st.number_input("Longitude", min_value=98.0, max_value=106.0, value=101.4478, format="%.4f", key="v3_manual_lon")
            if st.button("Add Hypothetical Base", use_container_width=True):
                new_id = _next_base_id(bases, prefix="USER")
                bases.append(
                    BaseSite(
                        base_id=new_id,
                        name=m_name.strip() or new_id,
                        latitude=float(m_lat),
                        longitude=float(m_lon),
                        site_category="USER_HYPOTHETICAL_SITE",
                        capacity_tier="auto",
                        is_synthetic_scenario=True,
                    )
                )
                st.session_state["v3_scenario_bases"] = bases
                st.session_state["v3_selected_base_id"] = new_id
                st.rerun()

    # =========================================================================
    # BACKEND EVALUATION (ALWAYS LIVE FROM LATEST PARAMETERS & BASE SITES)
    # =========================================================================
    model_view = get_model_view(bundle, params.model_name)
    eval_cache: dict[str, DeploymentEvaluationResult] = st.session_state.get("v3_eval_cache") or {}
    eval_error: str | None = None
    with st.spinner("RECALCULATING deployment coverage, clusters, and MILP resource constraints..."):
        try:
            result = evaluate_scenario(bundle, bases, params, cache=eval_cache)
            st.session_state["v3_eval_cache"] = eval_cache
        except Exception as exc:
            eval_error = str(exc)
            result = None

    if eval_error or result is None:
        st.error(f"Scenario evaluation failed (no stale metrics displayed): {eval_error}")
        return

    # =========================================================================
    # ZONE A — TOP COMMAND BAR
    # =========================================================================
    rs = result.regional_summary
    bs = rs.get("budget_summary", {})
    st_color, st_bg = _status_badge_style(result.feasibility_status)
    st.markdown(
        f"""
        <div class="fg-cmd-bar">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <div>
              <div class="fg-cmd-title">FIREGUARD ID // 3D STRATEGIC COMMAND CENTER</div>
              <div class="fg-cmd-sub">
                Region: <strong>Riau Province (853 Grid Cells)</strong> |
                Model: <strong>{params.model_name}</strong> |
                Mode: <strong>{params.evaluation_mode}</strong> |
                Fingerprint: <code>{result.dataset_fingerprint}</code> |
                Pipeline Run: <code>{manifest_ts}</code>
              </div>
            </div>
            <div style="padding:5px 12px;border-radius:4px;border:1px solid {st_color};background:{st_bg};color:{st_color};font-weight:700;font-size:12px;">
              STATUS: {result.feasibility_status}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cmd_c1, cmd_c2, cmd_c3 = st.columns([1, 1, 2])
    with cmd_c1:
        if st.button("Save Scenario to Comparison", use_container_width=True):
            saved: list[DeploymentEvaluationResult] = list(st.session_state.get("v3_saved_scenarios") or [])
            saved.append(result)
            st.session_state["v3_saved_scenarios"] = saved
            st.toast(f"Saved `{result.scenario_name}` ({params.model_name}, {result.feasibility_status}).")
    with cmd_c2:
        export_payload = export_scenario_bundle(result)
        st.download_button(
            "Export Scenario Bundle (JSON)",
            data=dict_to_json_bytes(export_payload),
            file_name=f"fireguard_v3_{result.scenario_name}_{result.scenario_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with cmd_c3:
        st.caption(
            f"Scenario ID `{result.scenario_id}` | Distance Proxy: `{rs.get('distance_proxy_label')}` | "
            f"Coverage: `{rs.get('covered_cells', 0)}/{rs.get('total_cells', 853)}` cells"
        )

    # Fill Left Panel intelligence summaries strictly from active evaluation
    with col_left:
        st.markdown("**Cluster Distribution & Post-Hoc Profile**")
        prof_cols = [
            c
            for c in ["cluster_id", "posthoc_tier", "n_cells", "cell_share_pct", "total_hotspots", "mean_hotspot_density_km2"]
            if c in model_view["profiles_df"].columns
        ]
        st.dataframe(model_view["profiles_df"][prof_cols], use_container_width=True, hide_index=True)

        if params.evaluation_mode == EVALUATION_MODES[1]:
            with st.expander("Mode B — Model-Aware Demand Weights", expanded=True):
                st.caption(result.demand_weight_meta.get("formula_description", ""))
                pcw_raw = result.demand_weight_meta.get("per_cluster_weights", {})
                pcw_rows = list(pcw_raw.values()) if isinstance(pcw_raw, dict) else list(pcw_raw)
                pcw = pd.DataFrame(pcw_rows)
                if not pcw.empty:
                    st.dataframe(pcw, use_container_width=True, hide_index=True)

        with st.expander("Data Provenance & Coverage", expanded=False):
            prov_df = pd.DataFrame(result.provenance_summary)
            if not prov_df.empty:
                st.dataframe(prov_df[["category", "status", "artifact"]], use_container_width=True, hide_index=True)

    # Fill Right Panel Selected Base Detail cleanly when bases exist
    with col_right:
        if base_ids and active_right_tab == "Selected Base Detail":
            pick_id = st.selectbox(
                "Inspect Base",
                base_ids,
                index=base_ids.index(cur_sel_id) if cur_sel_id in base_ids else 0,
                key="v3_pick_base_id",
            )
            st.session_state["v3_selected_base_id"] = pick_id
            bs_row_df = result.base_summary_df[result.base_summary_df["base_id"] == pick_id]
            val_row_df = result.base_validations_df[result.base_validations_df["base_id"] == pick_id]

            act1, act2, act3 = st.columns(3)
            with act1:
                if st.button("Focus Map", use_container_width=True):
                    b_obj = next((x for x in bases if x.base_id == pick_id), None)
                    if b_obj:
                        st.session_state["v3_focus_target"] = {"lat": b_obj.latitude, "lon": b_obj.longitude, "zoom": 8.8, "pitch": 56}
                        st.rerun()
            with act2:
                if st.button("Duplicate", use_container_width=True):
                    b_obj = next((x for x in bases if x.base_id == pick_id), None)
                    if b_obj:
                        dup_id = _next_base_id(bases, prefix="DUP")
                        bases.append(
                            BaseSite(
                                base_id=dup_id,
                                name=f"{b_obj.name} (Copy)",
                                latitude=round(b_obj.latitude + 0.03, 5),
                                longitude=round(b_obj.longitude + 0.03, 5),
                                site_category="USER_HYPOTHETICAL_SITE",
                                capacity_tier=b_obj.capacity_tier,
                                is_synthetic_scenario=True,
                            )
                        )
                        st.session_state["v3_scenario_bases"] = bases
                        st.session_state["v3_selected_base_id"] = dup_id
                        st.rerun()
            with act3:
                if st.button("Remove", use_container_width=True):
                    st.session_state["v3_scenario_bases"] = [x for x in bases if x.base_id != pick_id]
                    st.session_state["v3_selected_base_id"] = None
                    st.rerun()

            if not bs_row_df.empty:
                br = bs_row_df.iloc[0]
                vr = val_row_df.iloc[0] if not val_row_df.empty else {}
                st.markdown(f"**{br['base_id']} — {br['name']}**")
                st.caption(
                    f"Status: `{br['site_category']}` | Feasibility: `{br['site_feasibility_flag']}` | "
                    f"Nearest Grid: `{br['nearest_grid_id']}` | Coordinates: `({br['latitude']:.4f}, {br['longitude']:.4f})`"
                )
                m1, m2 = st.columns(2)
                m1.metric("Covered Cells", f"{int(br['covered_cells'])}", f"Tier-1: {int(br['tier1_cells_covered'])}")
                m2.metric("Mean Est. Response", f"{br['mean_response_time_min'] or 0:.1f} min", f"Overlap: {int(br['overlapping_cells'])}")
                m3, m4 = st.columns(2)
                m3.metric("Capacity Tier", str(br["selected_tier"]).upper(), f"Util: {br['utilization_pct']:.1f}%")
                m4.metric("Total Base CAPEX", f"{br['total_base_capex_million_idr']:,.1f}M", f"OPEX: {br['annual_opex_million_idr']:,.1f}M/yr")
                st.write(
                    f"**Dominant Cluster in Coverage:** {br['dominant_cluster_in_coverage']}  \n"
                    f"**Allocated Fleet (Synthetic):** `{int(br['trucks'])}` Trucks, `{int(br['tankers'])}` Tankers, "
                    f"`{int(br['pumps'])}` Pumps, `{int(br['total_crew_assigned'])}` Crew, "
                    f"Comms: `{'Covered' if br['is_comms_covered'] else 'Uncovered'}`"
                )
            elif not val_row_df.empty:
                vr = val_row_df.iloc[0]
                st.warning(
                    f"Base `{pick_id}` excluded from evaluation (`{vr['site_feasibility_flag']}`, "
                    f"In Riau: `{vr['in_riau_boundary']}`)."
                )

    # =========================================================================
    # ZONE B — MAIN 3D TACTICAL MAP & GRID CELL INSPECTOR
    # =========================================================================
    with col_center:
        st.markdown('<div class="fg-panel-hdr">B. 3D Tactical Geospatial Viewport (Riau)</div>', unsafe_allow_html=True)
        mc1, mc2, mc3 = st.columns([1.4, 1.0, 1.0])
        with mc1:
            inter_mode = st.radio(
                "Map Click Action",
                ["Inspect Grid / Base", "Click-to-Place Base"],
                horizontal=True,
                key="v3_inter_mode_radio",
            )
        with mc2:
            if block_filter != "All Riau":
                sub_blk = bundle.grid_df[bundle.grid_df["spatial_block"] == block_filter]
                if st.button(f"Focus Block {block_filter}", use_container_width=True) and not sub_blk.empty:
                    st.session_state["v3_focus_target"] = {
                        "lat": float(sub_blk["center_lat"].mean()),
                        "lon": float(sub_blk["center_lon"].mean()),
                        "zoom": 7.8,
                        "pitch": 52,
                    }
                    st.rerun()
        with mc3:
            if st.button("Reset Camera", use_container_width=True):
                st.session_state["v3_focus_target"] = {"lat": 0.65, "lon": 101.68, "zoom": 6.95, "pitch": 48}
                st.rerun()

        visible_layers = {
            "boundary": l_boundary,
            "grid": l_grid,
            "active_clusters": l_clusters,
            "hotspots": l_hotspots,
            "user_bases": l_bases,
            "coverage_zones": l_cov,
            "unserved_demand": l_unserved,
            "existing_infra": l_osm,
            "candidate_sites": l_cands,
            "roads": l_roads,
            "elevation_zonal": extrusion_metric.startswith("Zonal Mean Elevation"),
        }

        payload = build_tactical_3d_payload(
            bundle=bundle,
            result=result,
            model_view=model_view,
            extrusion_metric=extrusion_metric,
            extrusion_scale=float(extrusion_scale),
            color_by=color_by,
            visible_layers=visible_layers,
            selected_grid_id=st.session_state.get("v3_selected_grid_id"),
            selected_base_id=st.session_state.get("v3_selected_base_id"),
            interaction_mode=inter_mode,
            max_hotspots=int(max_hotspots),
            focus_target=st.session_state.get("v3_focus_target"),
        )
        map_event = render_tactical_map_3d(payload, height=600, key="fireguard_tactical_map_3d")
        if _handle_map_event(map_event, bases):
            st.rerun()

        # Grid Cell Inspector
        sel_gid = st.session_state.get("v3_selected_grid_id")
        with st.expander("Selected Grid Cell Telemetry Inspector", expanded=bool(sel_gid)):
            g_ids = result.grid_coverage_df.sort_values("priority_rank")["grid_id"].tolist()
            pick_gid = st.selectbox(
                "Inspect Grid Cell",
                g_ids,
                index=g_ids.index(sel_gid) if sel_gid in g_ids else 0,
                key="v3_grid_pick_box",
            )
            grow = result.grid_coverage_df[result.grid_coverage_df["grid_id"] == pick_gid].iloc[0]
            st.json(
                {
                    "grid_id": str(grow["grid_id"]),
                    "model": params.model_name,
                    "cluster_label": str(grow["labels_display"]),
                    "is_hdbscan_noise": bool(grow["is_hdbscan_noise"]),
                    "priority_class": str(grow["priority_class"]),
                    "priority_score": float(grow["priority_score"]),
                    "active_demand_weight": float(grow["demand_weight"]),
                    "vulnerability_class": str(grow["vulnerability_class"]),
                    "vulnerability_score": float(grow["vulnerability_score"]),
                    "hotspot_count_observed": int(grow["hotspot_count"]),
                    "fire_days": int(grow["fire_days"]),
                    "coverage_status": "COVERED" if bool(grow["is_covered"]) else "UNCOVERED",
                    "nearest_base_id": None if pd.isna(grow["assigned_base_id"]) else str(grow["assigned_base_id"]),
                    "estimated_response_time_min_proxy": None if pd.isna(grow["estimated_response_time_min"]) else float(grow["estimated_response_time_min"]),
                    "nearest_effective_road_km_proxy": None if pd.isna(grow["nearest_effective_road_km"]) else float(grow["nearest_effective_road_km"]),
                    "dem_glo90_mean_m_zonal": None if pd.isna(grow["dem_glo90_mean_m"]) else float(grow["dem_glo90_mean_m"]),
                    "qa_interpretation_caveat": str(grow["qa_interpretation_caveat"]),
                }
            )

    # =========================================================================
    # ZONE E — BOTTOM OPERATIONAL ANALYTICS & COMPARISONS
    # =========================================================================
    st.markdown("---")
    st.markdown('<div class="fg-panel-hdr">E. Operational Analytics, Constraint Verification & Scenario Comparisons</div>', unsafe_allow_html=True)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Regional Cell Coverage", f"{rs.get('coverage_pct', 0.0):.2f}%", f"{rs.get('covered_cells', 0)}/{rs.get('total_cells', 853)} cells")
    k2.metric("Priority Demand Covered", f"{rs.get('demand_coverage_pct', 0.0):.2f}%", f"Unserved: {rs.get('unserved_demand', 0.0):.1f}")
    k3.metric("Tier-1 Critical Covered", f"{rs.get('tier1_covered_cells', 0)} / {rs.get('tier1_total_cells', 85)}", f"{rs.get('tier1_coverage_pct', 0.0):.2f}%")
    k4.metric("Valid / Input Bases", f"{rs.get('n_valid_bases', 0)} / {rs.get('n_input_bases', 0)}", f"Overlap cells: {rs.get('overlap_cells', 0)}")
    k5.metric("Total CAPEX (Synthetic)", f"{bs.get('total_capex_million_idr', 0.0):,.0f}M", f"OPEX: {bs.get('annual_opex_million_idr', 0.0):,.0f}M/yr")
    k6.metric("Budget Utilization", f"{bs.get('budget_utilization_pct', 0.0):.1f}%", f"Limit: {bs.get('budget_limit_million_idr', 0.0):,.0f}M")

    if result.violation_reasons:
        st.warning("**Constraint / Validation Notices:** " + " | ".join(result.violation_reasons))

    t1, t2, t3, t4, t5 = st.tabs([
        "Cluster Coverage Breakdown",
        "Cross-Model Comparison (KM / HDBSCAN / DEC)",
        "Budget & Base Count Tradeoff",
        "Saved Scenario Comparison",
        "Guardrails & Data Provenance",
    ])

    with t1:
        cc_df = result.cluster_coverage_df
        st.dataframe(cc_df, use_container_width=True, hide_index=True)
        if not cc_df.empty:
            fig_cc = px.bar(
                cc_df,
                x="label_display",
                y=["covered_cells", "uncovered_cells"],
                barmode="stack",
                title=f"Covered vs Uncovered Grid Cells per {params.model_name} Cluster",
            )
            fig_cc.update_layout(height=320, xaxis_tickangle=-15)
            st.plotly_chart(fig_cc, use_container_width=True)

    with t2:
        st.caption("Evaluates the exact same base coordinates, radius, budget, and operational settings across all 3 models.")
        if bases:
            cmp_models_df = compare_across_models(bundle, bases, params, cache=eval_cache)
            st.dataframe(cmp_models_df, use_container_width=True, hide_index=True)
            fig_cm = px.bar(
                cmp_models_df,
                x="model_name",
                y="covered_demand_pct",
                color="feasibility_status",
                text="covered_demand_pct",
                title=f"Cross-Model Demand Coverage ({params.evaluation_mode})",
            )
            fig_cm.update_layout(height=300)
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Add at least 1 base or click Run MILP Opt to compare coverage across K-Means, HDBSCAN, and DEC.")

    with t3:
        st.caption("Computes consistent MCLP optimal recommendations across base counts `p = [5, 8, 10]` under current model & demand mode.")
        if st.button("Run Base-Count & Budget Tradeoff Sweep", key="v3_run_tradeoff"):
            trade_df = run_budget_and_count_tradeoff(bundle, params, p_values=[5, 8, 10], cache=eval_cache)
            st.session_state["v3_tradeoff_df"] = trade_df
        if st.session_state.get("v3_tradeoff_df") is not None:
            t_df = st.session_state["v3_tradeoff_df"]
            st.dataframe(t_df, use_container_width=True, hide_index=True)
            fig_tr = px.scatter(
                t_df,
                x="total_capex_million_idr",
                y="covered_demand_pct",
                color="feasibility_status",
                text="scenario_name",
                size="n_valid_bases",
                title="Demand Coverage vs Total CAPEX (Synthetic Tradeoff)",
            )
            fig_tr.update_layout(height=320)
            st.plotly_chart(fig_tr, use_container_width=True)

    with t4:
        saved_list: list[DeploymentEvaluationResult] = list(st.session_state.get("v3_saved_scenarios") or [])
        saved_df = compare_scenarios(saved_list)
        if saved_df.empty:
            st.info("Click **Save Scenario to Comparison** in the Top Command Bar to benchmark multiple runs side by side.")
        else:
            st.dataframe(saved_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Scenario Comparison (CSV)",
                data=df_to_csv_bytes(saved_df),
                file_name="fireguard_v3_scenario_comparison.csv",
                mime="text/csv",
            )

    with t5:
        st.markdown(
            """
            **Academic & Operational Guardrails (FIREGUARD ID v3 Prototype):**
            1. Historical VIIRS detections (`15,510` rows) are thermal anomalies, **not** unique fire incidents.
            2. Zero-detection grid cells (`249/853`) do **not** prove zero fire risk.
            3. Cluster ID numbers (`0, 1, 2...`) are **not** ordered risk labels; post-hoc multi-indicator profiles govern interpretation.
            4. HDBSCAN `-1` noise (`191` cells, `79.06%` of hotspots) represents sparse/extreme activity, **not** low risk.
            5. `ESTIMATED RESPONSE TIME` uses WGS84 Haversine geodesic distance × `1.35` detour ÷ `45 km/h` speed, **not** real road routing.
            6. Capacity tiers, fleet counts, personnel rosters, relay links, and CAPEX/OPEX costs (`SRC-10`) are **SYNTHETIC OPERATIONAL SCENARIOS — NOT FIELD-VERIFIED**.
            7. Terrain relief tiles are unavailable (`TERRAIN_ELEVATION_UNAVAILABLE`); 3D heights depict analytical metrics or Copernicus GLO-90 zonal means.
            8. Site feasibility inside Riau defaults to `SITE_FEASIBILITY_UNKNOWN` absent geotechnical & zoning surveys.
            """
        )
        st.dataframe(pd.DataFrame(result.provenance_summary), use_container_width=True, hide_index=True)
