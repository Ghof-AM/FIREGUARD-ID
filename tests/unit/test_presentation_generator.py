"""Unit tests verifying evidence-driven presentation generator outputs."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from scripts.presentation.charts import generate_all_assets
from scripts.presentation.data_loader import load_presentation_context
from scripts.presentation.html_builder import build_cheatsheet_md, build_html_deck
from scripts.presentation.pptx_builder import build_pptx


def test_load_presentation_context_matches_ground_truth() -> None:
    ctx = load_presentation_context()
    assert ctx.data_quality["quality_audit"]["clipped_record_count"] == 15510
    assert ctx.imbalance_summary["n_cells"] == 853
    assert ctx.imbalance_summary["n_zero"] == 249
    assert len(ctx.feature_stats_df) == 4
    assert ctx.error_summary["n_divergent"] == 108


def test_presentation_generation_end_to_end(tmp_path: Path) -> None:
    ctx = load_presentation_context()
    assets = generate_all_assets(ctx, tmp_path / "assets")
    assert len(assets) >= 7
    for p in assets.values():
        assert p.exists() and p.stat().st_size > 1024

    pptx_out = build_pptx(ctx, assets, tmp_path / "deck.pptx", pytest_summary="test")
    html_out = build_html_deck(ctx, assets, tmp_path / "deck.html", pytest_summary="test")
    md_out = build_cheatsheet_md(ctx, tmp_path / "notes.md", pytest_summary="test")

    assert pptx_out.exists() and html_out.exists() and md_out.exists()

    prs = Presentation(str(pptx_out))
    assert len(prs.slides) == 15
    for slide in prs.slides:
        assert slide.has_notes_slide
        assert slide.notes_slide.notes_text_frame.text.strip() != ""
        for shp in slide.shapes:
            assert shp.left >= 0 and shp.top >= 0
            assert shp.left + shp.width <= prs.slide_width + 5000
            assert shp.top + shp.height <= prs.slide_height + 5000
