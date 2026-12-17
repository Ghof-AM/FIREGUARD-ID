"""CLI entry point to generate FIREGUARD ID v3 presentation materials from live repo outputs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.presentation.charts import generate_all_assets
from scripts.presentation.data_loader import load_presentation_context
from scripts.presentation.html_builder import build_cheatsheet_md, build_html_deck
from scripts.presentation.pptx_builder import build_pptx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PowerPoint (.pptx), interactive HTML deck, and presenter cheatsheet for FIREGUARD ID v3."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "reports" / "presentation",
        help="Target output directory for generated presentation files and chart assets.",
    )
    parser.add_argument(
        "--pytest-summary",
        type=str,
        default="Verified repo pytest suite",
        help="Verified pytest summary string to display cleanly in readiness slide/cheatsheet.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    assets_dir = out_dir / "assets"

    print(f"[1/4] Loading verified data & artifacts from {_REPO_ROOT}...")
    ctx = load_presentation_context(_REPO_ROOT)

    print(f"[2/4] Rendering high-DPI evidence charts to {assets_dir}...")
    assets = generate_all_assets(ctx, assets_dir)

    pptx_path = out_dir / "FIREGUARD_ID_v3_Presentasi.pptx"
    print(f"[3/4] Building 15-slide 16:9 PowerPoint deck at {pptx_path}...")
    build_pptx(ctx, assets, pptx_path, pytest_summary=args.pytest_summary)

    html_path = out_dir / "FIREGUARD_ID_v3_Presentasi.html"
    md_path = out_dir / "PRESENTER_CHEATSHEET.md"
    print(f"[4/4] Building interactive HTML deck & presenter cheatsheet at {out_dir}...")
    build_html_deck(ctx, assets, html_path, pytest_summary=args.pytest_summary)
    build_cheatsheet_md(ctx, md_path, pytest_summary=args.pytest_summary)

    print("\nGeneration complete:")
    print(f"  - PPTX : {pptx_path}")
    print(f"  - HTML : {html_path}")
    print(f"  - Notes: {md_path}")
    print(f"  - Assets ({len(assets)}): {assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
