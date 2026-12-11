"""
FIREGUARD ID v3 Unified Streamlit Entry Point.

Runs the 12-page Streamlit Decision Support & 3D Strategic Deployment Simulator
without exposing any top-level/nested FastAPI/ASGI constructor in this file's AST
(prevents Streamlit >= 1.53 `app_discovery.py` from misrouting `streamlit run` into
`uvicorn app:api`). FastAPI endpoints live in `src/application/api.py` and remain
lazily re-exported via `create_api()` for backward compatibility.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def create_api(repo_root: Path | None = None) -> Any:
    """Backward-compatible lazy factory forwarding to `src.application.api.create_api`."""
    from src.application.api import create_api as _build_api

    return _build_api(repo_root=repo_root)


def run_streamlit_dashboard() -> None:
    """Renders the unified 12-page FIREGUARD ID v3 Streamlit application."""
    import warnings
    import streamlit as st

    # Guard against third-party plotly.express/pandas 2.2 FutureWarning escalating to an exception
    warnings.filterwarnings("default", category=FutureWarning)
    warnings.filterwarnings(
        "ignore",
        message=".*length-1 tuple to get_group.*",
        category=FutureWarning,
    )

    from src.application.pages import (
        p01_overview,
        p02_dataset_explorer,
        p03_eda_spatial,
        p04_model_design,
        p05_model_optimization,
        p06_model_evaluation,
        p07_vulnerability_prioritization,
        p08_optimization,
        p09_map_explorer,
        p10_reproducibility,
        p11_report_evidence,
        p12_3d_deployment_simulator,
    )
    from src.application.state.session_state import PAGE_NAMES, init_session_state

    st.set_page_config(
        page_title="FIREGUARD ID v3 — Riau Decision Support & 3D Deployment Simulator",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    st.sidebar.title("FIREGUARD ID v3")
    st.sidebar.caption("Riau Province | Unsupervised Clustering, MILP & 3D Simulator")
    selected_page = st.sidebar.radio("Navigation", PAGE_NAMES, key="active_page")

    dispatch = {
        PAGE_NAMES[0]: p01_overview.render,
        PAGE_NAMES[1]: p02_dataset_explorer.render,
        PAGE_NAMES[2]: p03_eda_spatial.render,
        PAGE_NAMES[3]: p04_model_design.render,
        PAGE_NAMES[4]: p05_model_optimization.render,
        PAGE_NAMES[5]: p06_model_evaluation.render,
        PAGE_NAMES[6]: p07_vulnerability_prioritization.render,
        PAGE_NAMES[7]: p08_optimization.render,
        PAGE_NAMES[8]: p09_map_explorer.render,
        PAGE_NAMES[9]: p10_reproducibility.render,
        PAGE_NAMES[10]: p11_report_evidence.render,
        PAGE_NAMES[11]: p12_3d_deployment_simulator.render,
    }
    dispatch[selected_page]()


if __name__ == "__main__":
    _in_streamlit = False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        _in_streamlit = get_script_run_ctx() is not None
    except ImportError:
        _in_streamlit = False
    if _in_streamlit:
        run_streamlit_dashboard()
