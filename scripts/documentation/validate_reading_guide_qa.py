"""Automated QA Validator for Visualization Reading Guide Deliverables.

Checks:
1. README_VISUALIZATION_READING_MANIFEST.csv covers all 36 local README PNGs + 3 Mermaid
   diagrams + 16 Markdown tables + 4 interactive app/HTML map families (= 59 items).
2. All 59 Visual IDs are discussed in README_VISUALIZATION_READING_GUIDE.md.
3. All relative file links and internal #anchors across all new docs resolve cleanly.
4. Balanced Markdown code fences & Mermaid syntax in Guide.
5. Presence of all 18 Potential Examiner Questions and >= 35 Glossary entries.
6. Zero unguarded/fabricated classification metric claims (`Accuracy =`, `F1-Score =`).
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_CSV = REPO_ROOT / "reports" / "documentation" / "README_VISUALIZATION_READING_MANIFEST.csv"
README_MANIFEST_CSV = REPO_ROOT / "reports" / "documentation" / "README_VISUALIZATION_MANIFEST.csv"
DOCS_TO_CHECK = [
    REPO_ROOT / "docs" / "documentation" / "README_VISUALIZATION_READING_GUIDE.md",
    REPO_ROOT / "docs" / "documentation" / "FIREGUARD_VISUALIZATION_CHEATSHEET.md",
    REPO_ROOT / "docs" / "documentation" / "FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md",
]
QA_REPORT_MD = REPO_ROOT / "reports" / "documentation" / "VISUALIZATION_GUIDE_QA_REPORT.md"
OUT_JSON = REPO_ROOT / "reports" / "documentation" / "_reading_guide_qa_results.json"


def _github_slug(heading_text: str) -> str:
    txt = re.sub(r"`([^`]+)`", r"\1", heading_text)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = unicodedata.normalize("NFKC", txt).lower()
    cleaned = "".join(ch if (ch.isalnum() or ch in (" ", "-")) else "" for ch in txt)
    return cleaned.strip().replace(" ", "-")


def _extract_heading_slugs(text: str) -> set[str]:
    slug_counts: dict[str, int] = {}
    valid_slugs: set[str] = set()
    in_code = False
    for ln in text.splitlines():
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            base = _github_slug(m.group(2).strip())
            cnt = slug_counts.get(base, 0)
            slug_counts[base] = cnt + 1
            valid_slugs.add(base if cnt == 0 else f"{base}-{cnt}")
    return valid_slugs


def _check_doc(doc_path: Path) -> dict[str, Any]:
    text = doc_path.read_text(encoding="utf-8")
    valid_slugs = _extract_heading_slugs(text)
    text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    md_links = re.findall(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text_no_code)

    broken_files: list[str] = []
    broken_anchors: list[str] = []
    resolved_count = 0

    for tgt in md_links:
        if tgt.startswith(("http://", "https://")):
            continue
        if tgt.startswith("#"):
            if tgt[1:] not in valid_slugs:
                broken_anchors.append(tgt)
            else:
                resolved_count += 1
            continue
        rel = tgt.split("#", 1)[0]
        target_p = (doc_path.parent / rel).resolve()
        if not target_p.exists():
            broken_files.append(f"{tgt} -> {target_p}")
        else:
            resolved_count += 1

    fences = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("```")]
    mermaid_blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
    mermaid_types = [b.strip().splitlines()[0].strip() for b in mermaid_blocks if b.strip()]
    bad_mermaid = [m for m in mermaid_types if not m.startswith(("flowchart", "graph", "sequenceDiagram"))]

    forbidden = [
        kw for kw in ("Accuracy =", "F1-Score =", "Precision =", "Recall =")
        if kw.lower() in text.lower()
    ]

    return {
        "file": str(doc_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "lines": len(text.splitlines()),
        "bytes": len(text.encode("utf-8")),
        "relative_links_resolved": resolved_count,
        "broken_files": broken_files,
        "broken_anchors": broken_anchors,
        "balanced_code_fences": len(fences) % 2 == 0,
        "mermaid_blocks": len(mermaid_blocks),
        "bad_mermaid": bad_mermaid,
        "forbidden_classification_claims": forbidden,
    }


def main() -> None:
    # 1. Inspect manifests
    with MANIFEST_CSV.open(encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    with README_MANIFEST_CSV.open(encoding="utf-8") as fh:
        readme_png_rows = list(csv.DictReader(fh))

    readme_png_ids = {r["Figure ID"].strip() for r in readme_png_rows}
    reading_ids = {r["Visualization ID"].strip() for r in manifest_rows}
    missing_png_ids = sorted(readme_png_ids - reading_ids)

    status_counts: dict[str, int] = {}
    missing_disk_pngs: list[str] = []
    for r in manifest_rows:
        st = r["Verification Status"].strip()
        status_counts[st] = status_counts.get(st, 0) + 1
        fp = r["File Path"].strip()
        if fp.endswith(".png") and not (REPO_ROOT / fp).exists():
            missing_disk_pngs.append(fp)

    # 2. Check all Visual IDs discussed in Main Guide & Cheatsheet
    guide_text = (REPO_ROOT / "docs" / "documentation" / "README_VISUALIZATION_READING_GUIDE.md").read_text(encoding="utf-8")
    cheat_text = (REPO_ROOT / "docs" / "documentation" / "FIREGUARD_VISUALIZATION_CHEATSHEET.md").read_text(encoding="utf-8")

    # Individual IDs (expand grouped shorthand or direct token checks)
    uncovered_in_guide: list[str] = []
    for vid in sorted(reading_ids):
        if vid not in guide_text:
            # Handle TBL-01..03 / DIAG-01..03 / APP-INT shorthand if any
            uncovered_in_guide.append(vid)

    # Check 18 numbered Q&A items in Guide Section E.C
    qa_nums_present = [i for i in range(1, 19) if re.search(rf"^{i}\.\s+\*\*", guide_text, flags=re.MULTILINE)]
    missing_qa_nums = [i for i in range(1, 19) if i not in qa_nums_present]

    # Check Glossary table rows (after "## Glosarium")
    glos_part = guide_text.split("## Glosarium", 1)[1] if "## Glosarium" in guide_text else ""
    glos_rows = [ln for ln in glos_part.splitlines() if ln.startswith("| **")]

    docs_to_audit = list(DOCS_TO_CHECK)
    if QA_REPORT_MD.exists():
        docs_to_audit.append(QA_REPORT_MD)

    doc_reports = [_check_doc(p) for p in docs_to_audit]

    result = {
        "total_manifest_items": len(manifest_rows),
        "readme_png_items_count": len(readme_png_rows),
        "missing_readme_png_ids_from_manifest": missing_png_ids,
        "missing_disk_pngs": missing_disk_pngs,
        "manifest_status_counts": status_counts,
        "uncovered_manifest_ids_in_guide": uncovered_in_guide,
        "examiner_questions_found_count": len(qa_nums_present),
        "missing_examiner_question_numbers": missing_qa_nums,
        "glossary_terms_count": len(glos_rows),
        "doc_checks": doc_reports,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
