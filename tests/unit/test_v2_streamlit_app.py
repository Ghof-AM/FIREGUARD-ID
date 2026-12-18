"""Integration & UI tests for the streamlined interactive Streamlit app and safe loaders."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from src.application.services.artifact_loader import (
    load_csv_safe,
    load_json_safe,
    load_parquet_safe,
    load_text_safe,
)
from src.application.state.session_state import PAGE_NAMES
from src.utils import get_repo_root


def test_missing_artifact_loaders_never_fabricate_data(tmp_path) -> None:
    p_res = load_parquet_safe("does_not_exist.parquet", repo_root=tmp_path)
    c_res = load_csv_safe("does_not_exist.csv", repo_root=tmp_path)
    j_res = load_json_safe("does_not_exist.json", repo_root=tmp_path)
    t_res = load_text_safe("does_not_exist.md", repo_root=tmp_path)
    for res in (p_res, c_res, j_res, t_res):
        assert res.available is False
        assert res.data is None
        assert "Missing" in res.message


def test_sidebar_config_hides_empty_multipage_links() -> None:
    cfg = get_repo_root() / ".streamlit" / "config.toml"
    assert cfg.exists(), ".streamlit/config.toml must exist to hide auto multipage sidebar links"
    assert "showSidebarNavigation = false" in cfg.read_text(encoding="utf-8")


def test_tactical_3d_map_uses_watermark_free_basemap_and_responsive_hud() -> None:
    html = (
        get_repo_root()
        / "src"
        / "application"
        / "components"
        / "tactical_map_3d"
        / "frontend"
        / "index.html"
    ).read_text(encoding="utf-8")
    assert "World_Dark_Gray_Base" in html
    assert "cartocdn.com" not in html
    assert "stadiamaps.com" not in html
    assert 'class="hud-top-bar"' in html
    assert "flex-wrap: wrap" in html


@pytest.mark.parametrize("page_name", PAGE_NAMES)
def test_unified_streamlit_functional_pages_render_without_exception(page_name: str) -> None:
    at = AppTest.from_file("src/application/app.py", default_timeout=90)
    at.run(timeout=90)
    assert not at.exception, f"Initial load failed: {at.exception}"
    if page_name != PAGE_NAMES[0]:
        at.sidebar.radio[0].set_value(page_name).run(timeout=90)
    assert not at.exception, f"Page {page_name} raised exception: {at.exception}"
    assert len(at.header) >= 1
