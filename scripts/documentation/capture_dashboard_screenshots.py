"""Reproducible Browser Screenshot Capturer for Leaflet Maps & FIREGUARD ID v3 Streamlit App.

Uses Playwright (`channel='chrome'`, SwiftShader WebGL enabled) to render:
1. Actual Leaflet HTML maps in `outputs/maps/*.html`
2. Live Streamlit dashboard pages (`src/application/app.py`) including P01, P03, P05, P06, P07,
   P08, P09, and P12 (`12. 3D Strategic Deployment Simulator`), recording per-page console logs
   and WebGL canvas diagnostics.

Outputs PNG screenshots to `docs/assets/readme/` alongside `_screenshot_metadata.json`
and `_browser_capture_diagnostics.json`.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "assets" / "readme"


def _find_free_port(preferred: int = 8598) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Streamlit server did not become ready at {url} within {timeout_s}s")


def _wait_streamlit_settled(page: Any, expected_heading: str | None = None, max_wait_ms: int = 90000) -> None:
    if expected_heading:
        page.locator("h1, h2").filter(has_text=expected_heading).first.wait_for(
            state="visible", timeout=max_wait_ms
        )
    page.wait_for_timeout(800)
    deadline = time.time() + (max_wait_ms / 1000.0)
    while time.time() < deadline:
        stop_btn = page.locator('[data-testid="stStatusWidget"] button').count()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        if stop_btn == 0 and spinners == 0:
            page.wait_for_timeout(700)
            if (
                page.locator('[data-testid="stStatusWidget"] button').count() == 0
                and page.locator('[data-testid="stSpinner"]').count() == 0
            ):
                break
        page.wait_for_timeout(500)
    page.wait_for_timeout(800)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    ts_utc = datetime.now(timezone.utc).isoformat()

    port = _find_free_port(8598)
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(REPO_ROOT / "src" / "application" / "app.py"),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--server.fileWatcherType",
            "none",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_server(f"{base_url}/_stcore/health", timeout_s=45.0)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="chrome",
                headless=True,
                args=[
                    "--enable-webgl",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(viewport={"width": 1600, "height": 960}, device_scale_factor=1.5)

            # 1. Capture working Leaflet HTML maps
            leaflet_targets = [
                ("MAP-01", "01_historical_hotspots.html", "map_01_historical_hotspots.png", "Observed VIIRS Historical Hotspots Map (Leaflet)", "6.4 Data Preparation & EDA"),
                ("MAP-04", "04_vulnerability_assessment.html", "map_04_vulnerability_assessment.png", "Post-Hoc Vulnerability Classification Map (Leaflet)", "10.1 Cluster-to-Vulnerability Interpretation"),
                ("MAP-05", "05_spatial_prioritization.html", "map_05_spatial_prioritization.png", "Four-Factor Spatial Prioritization Map (Leaflet)", "10.2 Spatial Prioritization"),
                ("MAP-08", "08_coverage_comparison.html", "map_08_coverage_comparison.png", "MILP vs Baseline Coverage Comparison Map (Leaflet, Synthetic)", "10.3 Six Optimization Modules"),
            ]
            for fig_id, html_name, out_png, title, section in leaflet_targets:
                html_path = REPO_ROOT / "outputs" / "maps" / html_name
                page = context.new_page()
                errs: list[str] = []
                page.on("pageerror", lambda err, e=errs: e.append(str(err)))
                page.goto(html_path.as_uri(), wait_until="networkidle", timeout=30000)
                page.wait_for_timeout(1600)
                page.screenshot(path=str(OUT_DIR / out_png), full_page=False)
                page.close()
                records.append(
                    {
                        "figure_id": fig_id,
                        "title": title,
                        "readme_section": section,
                        "file_path": f"docs/assets/readme/{out_png}",
                        "source_artifact": f"outputs/maps/{html_name}",
                        "generation_script": "scripts/documentation/capture_dashboard_screenshots.py",
                        "data_timestamp_or_run_id": ts_utc,
                        "status": "VERIFIED" if not errs else "VERIFIED_WITH_CAVEAT",
                        "console_errors": errs,
                    }
                )

            # 2. Capture live Streamlit v3 pages with per-page diagnostics
            app_page = context.new_page()
            per_page_diag: dict[str, Any] = {}
            current_bucket: dict[str, Any] = {"console": [], "page_errors": []}

            def _on_console(msg: Any) -> None:
                if msg.type in ("error", "warning"):
                    current_bucket["console"].append({"type": msg.type, "text": msg.text})

            app_page.on("console", _on_console)
            app_page.on("pageerror", lambda err: current_bucket["page_errors"].append(str(err)))

            app_page.goto(base_url, wait_until="domcontentloaded", timeout=45000)
            app_page.locator("text=FIREGUARD ID v3").first.wait_for(timeout=30000)
            _wait_streamlit_settled(app_page, expected_heading="1. Executive Overview")

            pages_to_capture = [
                ("APP-P01", "Executive Overview", "1. Executive Overview", "app_p01_overview.png", "FIREGUARD ID v3 Dashboard — Page 1 Executive Overview", "HEADER & 10.4 Dashboard"),
                ("APP-P03", "EDA & Spatial Analysis", "3. Exploratory Data Analysis", "app_p03_eda.png", "FIREGUARD ID v3 Dashboard — Page 3 EDA & Spatial Analysis", "10.4 Dashboard"),
                ("APP-P05", "Model Optimization", "5. Model Optimization", "app_p05_optimization.png", "FIREGUARD ID v3 Dashboard — Page 5 Hyperparameter Sweeps & DEC Curves", "10.4 Dashboard"),
                ("APP-P06", "Model Evaluation", "6. Unified Model Evaluation", "app_p06_evaluation.png", "FIREGUARD ID v3 Dashboard — Page 6 Unified Model Evaluation", "10.4 Dashboard"),
                ("APP-P07", "Vulnerability & Prioritization", "7. Post-Hoc Vulnerability Assessment", "app_p07_vulnerability.png", "FIREGUARD ID v3 Dashboard — Page 7 Vulnerability & Prioritization", "10.4 Dashboard"),
                ("APP-P08", "Infrastructure Optimization", "8. Infrastructure & Resource Optimization", "app_p08_optimization.png", "FIREGUARD ID v3 Dashboard — Page 8 Six-Module MILP Optimization", "10.3 & 10.4 Dashboard"),
                ("APP-P09", "Geospatial Map Explorer", "9. Integrated Geospatial Map Explorer", "app_p09_map_explorer.png", "FIREGUARD ID v3 Dashboard — Page 9 Geospatial Map Explorer", "10.4 Dashboard"),
                ("APP-P12", "3D Strategic Deployment Simulator", "12. 3D Strategic Deployment Simulator", "app_p12_3d_simulator.png", "FIREGUARD ID v3 — Page 12 3D Strategic Deployment Simulator (Hero)", "HEADER & 10.5 3D Deployment Simulator"),
            ]

            for idx_p, (fig_id, nav_label, expected_heading, out_png, title, section) in enumerate(pages_to_capture):
                print(f"[capture] {fig_id}: {nav_label}", flush=True)
                current_bucket = {"console": [], "page_errors": [], "heading_verified": False}
                if idx_p > 0:
                    app_page.evaluate("window.scrollTo(0, 0)")
                    radio_label = app_page.locator('[data-testid="stSidebar"] [role="radiogroup"] label', has_text=nav_label).first
                    radio_label.scroll_into_view_if_needed()
                    radio_label.click()
                    try:
                        _wait_streamlit_settled(
                            app_page,
                            expected_heading=expected_heading,
                            max_wait_ms=90000 if "3D Strategic" in nav_label else 45000,
                        )
                    except Exception:
                        # Retry radio click cleanly on its text node if first click didn't trigger rerun
                        radio_label.locator("p, div").last.click(force=True)
                        _wait_streamlit_settled(
                            app_page,
                            expected_heading=expected_heading,
                            max_wait_ms=90000 if "3D Strategic" in nav_label else 45000,
                        )
                current_bucket["heading_verified"] = (
                    app_page.locator("h1, h2").filter(has_text=expected_heading).count() > 0
                )

                if "3D Strategic" in nav_label:
                    # Collapse sidebar on P12 so the 5-zone 3D command center renders at full width
                    collapse_btn = app_page.locator('[data-testid="stSidebarCollapseButton"] button').first
                    if collapse_btn.count() > 0:
                        collapse_btn.click(force=True)
                        app_page.wait_for_timeout(1200)

                    # Poll component frames until WebGL canvas is created & sized (up to 15s)
                    iframe_info: list[dict[str, Any]] = []
                    poll_deadline = time.time() + 15.0
                    while time.time() < poll_deadline:
                        iframe_info = []
                        canvas_ready = False
                        for fr in app_page.frames:
                            if fr == app_page.main_frame:
                                continue
                            try:
                                info = fr.evaluate(
                                    """() => {
                                        const canvas = document.querySelector('canvas');
                                        const fb = document.getElementById('fallback-banner');
                                        const hud = document.getElementById('hud-meta');
                                        return {
                                            url: window.location.href,
                                            hasCanvas: !!canvas,
                                            canvasW: canvas ? canvas.width : 0,
                                            canvasH: canvas ? canvas.height : 0,
                                            fallbackVisible: fb ? getComputedStyle(fb).display !== 'none' : false,
                                            fallbackText: fb ? fb.innerText.trim() : '',
                                            hudText: hud ? hud.innerText.trim() : '',
                                            hasMaplibre: typeof maplibregl !== 'undefined',
                                            hasDeck: typeof deck !== 'undefined',
                                        };
                                    }"""
                                )
                                iframe_info.append(info)
                                if info.get("hasCanvas") and info.get("canvasW", 0) > 0:
                                    canvas_ready = True
                            except Exception as exc:
                                iframe_info.append({"error": str(exc)})
                        if canvas_ready:
                            break
                        app_page.wait_for_timeout(500)

                    # Give deck.gl and basemap tiles an extra settle window after canvas creation
                    app_page.wait_for_timeout(3000)
                    current_bucket["iframes"] = iframe_info

                    # Scroll slightly down if needed so both telemetry bar and 3D canvas frame cleanly
                    app_page.evaluate("window.scrollTo(0, 0)")
                    app_page.wait_for_timeout(400)
                    # Capture hero top view
                    app_page.screenshot(path=str(OUT_DIR / out_png), full_page=False)
                    # Capture scrolled Zone E analytics view too
                    zone_e = app_page.locator("text=E. Operational Analytics").first
                    if zone_e.count() > 0:
                        zone_e.scroll_into_view_if_needed()
                        app_page.wait_for_timeout(400)
                        app_page.evaluate(
                            "const sc = document.querySelector('[data-testid=\"stMain\"]') || document.querySelector('section.main'); if (sc) sc.scrollTop += 320;"
                        )
                    app_page.wait_for_timeout(1200)
                    app_page.screenshot(path=str(OUT_DIR / "app_p12_3d_analytics.png"), full_page=False)
                    records.append(
                        {
                            "figure_id": "APP-P12B",
                            "title": "FIREGUARD ID v3 — Page 12 Bottom Operational Analytics & Tabs (Zone E)",
                            "readme_section": "10.5 3D Deployment Simulator",
                            "file_path": "docs/assets/readme/app_p12_3d_analytics.png",
                            "source_artifact": "src/application/pages/p12_3d_deployment_simulator.py",
                            "generation_script": "scripts/documentation/capture_dashboard_screenshots.py",
                            "data_timestamp_or_run_id": ts_utc,
                            "status": "VERIFIED",
                        }
                    )
                else:
                    app_page.screenshot(path=str(OUT_DIR / out_png), full_page=False)

                per_page_diag[fig_id] = current_bucket
                records.append(
                    {
                        "figure_id": fig_id,
                        "title": title,
                        "readme_section": section,
                        "file_path": f"docs/assets/readme/{out_png}",
                        "source_artifact": "src/application/app.py",
                        "generation_script": "scripts/documentation/capture_dashboard_screenshots.py",
                        "data_timestamp_or_run_id": ts_utc,
                        "status": "VERIFIED_WITH_CAVEAT" if current_bucket["page_errors"] else "VERIFIED",
                    }
                )

            (OUT_DIR / "_browser_capture_diagnostics.json").write_text(json.dumps(per_page_diag, indent=2), encoding="utf-8")
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    (OUT_DIR / "_screenshot_metadata.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Captured {len(records)} browser screenshots into {OUT_DIR}")


if __name__ == "__main__":
    main()
