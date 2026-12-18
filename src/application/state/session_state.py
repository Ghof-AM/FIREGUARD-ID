"""Session state initialization and typed getters for the unified FIREGUARD ID app."""
from __future__ import annotations

import streamlit as st

PAGE_NAMES = [
    "1. EDA & Spatial Analysis",
    "2. Infrastructure Optimization",
    "3. Geospatial Map Explorer",
    "4. Report Evidence Center",
    "5. 3D Strategic Deployment Simulator",
]


def init_session_state() -> None:
    """Ensures persistent UI state defaults across page switches."""
    defaults = {
        "active_page": PAGE_NAMES[0],
        "selected_grid_id": None,
        "selected_map_key": "05_spatial_prioritization.html",
        "selected_opt_module": "Module 1 — Base Location (MCLP)",
        "v3_scenario_bases": None,
        "v3_selected_base_id": None,
        "v3_selected_grid_id": None,
        "v3_saved_scenarios": [],
        "v3_eval_cache": {},
        "v3_last_map_event_id": None,
        "v3_interaction_mode": "Inspect Grid / Base",
        "v3_focus_target": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if st.session_state.get("active_page") not in PAGE_NAMES:
        st.session_state["active_page"] = PAGE_NAMES[0]
