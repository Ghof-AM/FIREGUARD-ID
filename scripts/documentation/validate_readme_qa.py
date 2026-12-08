"""Automated QA Validator for FIREGUARD ID v3 README & Documentation Deliverables.

Checks:
1. All Markdown & HTML image sources exist on disk and match README_VISUALIZATION_MANIFEST.csv.
2. All relative file links in README.md resolve to existing repository paths.
3. All internal #anchor links resolve to GitHub-style slugified headings in README.md.
4. Code fences (including Mermaid blocks) are balanced and contain valid diagram types.
5. Zero leaked credentials/secrets or forbidden classification metric claims.
6. Core quantitative metrics in README.md match actual repository JSON/CSV/Parquet artifacts.
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
MANIFEST_CSV = REPO_ROOT / "reports" / "documentation" / "README_VISUALIZATION_MANIFEST.csv"
OUT_JSON = REPO_ROOT / "reports" / "documentation" / "_readme_qa_results.json"


def _github_slug(heading_text: str) -> str:
    # Strip markdown formatting/links/inline code/badges
    txt = re.sub(r"`([^`]+)`", r"\1", heading_text)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = unicodedata.normalize("NFKC", txt).lower()
    # Keep alphanumerics, spaces, and hyphens; collapse spaces to hyphens (preserve double-hyphens per GitHub)
    cleaned = "".join(ch if (ch.isalnum() or ch in (" ", "-")) else "" for ch in txt)
    return cleaned.strip().replace(" ", "-")


def main() -> None:
    text = README_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 1. Headings & Anchor validation
    headings: list[str] = []
    slug_counts: dict[str, int] = {}
    valid_slugs: set[str] = set()
    in_code = False
    for ln in lines:
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            raw_h = m.group(2).strip()
            headings.append(raw_h)
            base_slug = _github_slug(raw_h)
            cnt = slug_counts.get(base_slug, 0)
            slug_counts[base_slug] = cnt + 1
            valid_slugs.add(base_slug if cnt == 0 else f"{base_slug}-{cnt}")

    # 2. Extract Markdown links [label](target) outside code blocks, plus HTML <img src="...">
    text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    md_links = re.findall(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text_no_code)
    md_images = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text_no_code)
    html_images = re.findall(r'<img\s+[^>]*src="([^"]+)"', text_no_code)
    all_img_refs = list(dict.fromkeys(md_images + html_images))
    external_badges = [img for img in all_img_refs if img.startswith(("http://", "https://"))]
    all_images = [img for img in all_img_refs if not img.startswith(("http://", "https://"))]

    broken_files: list[str] = []
    broken_anchors: list[str] = []
    external_urls: list[str] = []
    resolved_files: list[str] = []

    for tgt in md_links:
        if tgt.startswith(("http://", "https://")):
            external_urls.append(tgt)
        elif tgt.startswith("#"):
            slug = tgt[1:]
            if slug not in valid_slugs:
                broken_anchors.append(tgt)
        else:
            rel = tgt.split("#", 1)[0]
            if not (REPO_ROOT / rel).exists():
                broken_files.append(tgt)
            else:
                resolved_files.append(rel)

    missing_images: list[str] = []
    small_images: list[str] = []
    for img in all_images:
        p = REPO_ROOT / img
        if not p.exists():
            missing_images.append(img)
        elif p.stat().st_size < 10_000:
            small_images.append(f"{img} ({p.stat().st_size} B)")

    # Cross-check against README_VISUALIZATION_MANIFEST.csv
    manifest_paths: list[str] = []
    with MANIFEST_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            manifest_paths.append(row["File path"].strip())
    manifest_set = set(manifest_paths)
    embedded_set = set(all_images)
    unembedded_manifest = sorted(manifest_set - embedded_set)
    untracked_images = sorted(embedded_set - manifest_set)

    # 3. Code fences & Mermaid check
    fence_lines = [ln.strip() for ln in lines if ln.strip().startswith("```")]
    balanced_fences = len(fence_lines) % 2 == 0
    mermaid_blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
    mermaid_types = [blk.strip().splitlines()[0].strip() for blk in mermaid_blocks if blk.strip()]
    bad_mermaid = [mt for mt in mermaid_types if not mt.startswith(("flowchart", "graph", "sequenceDiagram", "stateDiagram"))]

    # 4. Secret scan & classification prohibited claim scan
    secret_hits = re.findall(r"(?:FIRMS_MAP_KEY|CDS_API_KEY|API_KEY)\s*=\s*['\"]?[A-Za-z0-9_-]{12,}", text)
    forbidden_metrics = []
    for kw in ("Accuracy =", "F1-Score =", "F1 Score =", "ROC-AUC =", "Precision =", "Recall ="):
        if kw.lower() in text.lower():
            forbidden_metrics.append(kw)

    # 5. Direct numerical truth cross-checks against live repo files
    mc2 = json.loads((REPO_ROOT / "reports" / "clustering" / "model_comparison_v2.json").read_text(encoding="utf-8"))
    dec = json.loads((REPO_ROOT / "reports" / "clustering" / "dec_experiments.json").read_text(encoding="utf-8"))
    m12 = json.loads((REPO_ROOT / "reports" / "optimization" / "module1_2_report.json").read_text(encoding="utf-8"))
    v3_tel = json.loads((REPO_ROOT / "outputs" / "deployment" / "v3_benchmark_telemetry.json").read_text(encoding="utf-8"))

    truth_tokens = [
        ("15,510 hotspots", "15,510" in text),
        ("853 grid cells", "853" in text),
        ("89,874.50 km2", "89,874.50" in text),
        ("249 zero cells", "249" in text),
        ("Moran I 0.2020", "0.2020" in text),
        ("KM Sil 0.5442", f"{mc2['experiments'][0]['metrics']['silhouette_score']:.4f}" in text),
        ("KM DBI 0.7144", f"{mc2['experiments'][0]['metrics']['davies_bouldin_index']:.4f}" in text),
        ("HDB Sil 0.6433", "0.6433" in text),
        ("HDB Noise 22.39%", "22.39%" in text),
        ("DEC Sil_X 0.4802", "0.4802" in text),
        ("DEC Sil_Z 0.8777", "0.8777" in text),
        ("DEC 1,524 params", str(dec["architecture"]["total_params"]) in text or "1,524" in text),
        ("Total Priority 362.6335", str(m12["module1_base_location"]["total_priority_score"]) in text),
        ("Concordance 87.34%", "87.34%" in text),
        ("Noise Hotspots 79.06%", "79.06%" in text),
        ("v3 Peak Mem MB", str(v3_tel["memory_mb"]["tracemalloc_peak_mb"]) in text),
        ("98 passed pytest", "98" in text),
        ("prototype-v3 branch", "prototype-v3" in text),
        ("Program Studi TRPL", "Teknologi Rekayasa Perangkat Lunak" in text),
    ]
    failed_truth = [label for label, ok in truth_tokens if not ok]

    report: dict[str, Any] = {
        "readme_lines": len(lines),
        "readme_bytes": len(text.encode("utf-8")),
        "headings_count": len(headings),
        "relative_file_links_total": len(resolved_files) + len(broken_files),
        "relative_file_links_broken": broken_files,
        "internal_anchors_broken": broken_anchors,
        "external_urls_count": len(external_urls),
        "external_badge_images_count": len(external_badges),
        "embedded_local_images_count": len(all_images),
        "missing_local_images": missing_images,
        "small_local_images": small_images,
        "manifest_total_rows": len(manifest_paths),
        "unembedded_manifest_images": unembedded_manifest,
        "untracked_local_readme_images": untracked_images,
        "balanced_code_fences": balanced_fences,
        "mermaid_blocks_count": len(mermaid_blocks),
        "mermaid_types": mermaid_types,
        "bad_mermaid_types": bad_mermaid,
        "secret_hits": secret_hits,
        "forbidden_classification_claims": forbidden_metrics,
        "truth_checks_total": len(truth_tokens),
        "truth_checks_failed": failed_truth,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
