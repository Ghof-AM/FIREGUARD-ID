"""
Bidirectional 3D Tactical Map Component (`MapLibre GL JS + deck.gl`).

Receives Python-computed geospatial layers and emits structured interactive
events (`add_base`, `move_base`, `delete_base`, `select_base`, `select_grid`)
back to Streamlit Python without performing analytical math in JavaScript.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

_tactical_map_component = components.declare_component(
    "fireguard_tactical_map_3d",
    path=str(_FRONTEND_DIR),
)


def render_tactical_map_3d(
    payload: dict[str, Any],
    height: int = 640,
    key: str = "fireguard_tactical_map_3d",
) -> dict[str, Any] | None:
    """Renders the 3D MapLibre + deck.gl tactical command map and returns latest UI event dict."""
    return _tactical_map_component(payload=payload, frame_height=int(height), key=key, default=None)
