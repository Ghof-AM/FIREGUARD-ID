"""Build crisp 16:9 PowerPoint deck (.pptx) from live FIREGUARD ID v3 artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from scripts.presentation.data_loader import PresentationContext

C_NAVY = RGBColor(15, 23, 42)
C_SLATE = RGBColor(51, 65, 85)
C_MUTED = RGBColor(100, 116, 139)
C_BG = RGBColor(248, 250, 252)
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(203, 213, 225)
C_FIRE = RGBColor(234, 88, 12)
C_FIRE_DARK = RGBColor(154, 52, 18)
C_FIRE_BG = RGBColor(255, 247, 237)
C_BLUE = RGBColor(3, 105, 161)
C_BLUE_BG = RGBColor(240, 249, 255)
C_GREEN = RGBColor(21, 128, 61)
C_GREEN_BG = RGBColor(240, 253, 244)
C_RED = RGBColor(185, 28, 28)
C_RED_BG = RGBColor(254, 242, 242)
C_AMBER = RGBColor(180, 83, 9)
C_AMBER_BG = RGBColor(255, 251, 235)
C_PURPLE = RGBColor(109, 40, 217)
C_ALTROW = RGBColor(241, 245, 249)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


@dataclass
class SlideSpec:
    tag: str
    title: str
    subtitle: str
    source_note: str
    speaker_notes: str


def _new_slide(prs: Presentation, spec: SlideSpec, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_BG

    # Top header banner
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.90))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.fill.background()

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.90), SLIDE_W, Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_FIRE
    bar.line.fill.background()

    # Checklist tag pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(0.16), Inches(2.55), Inches(0.56))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_FIRE
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.word_wrap = True
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_p = tf_p.paragraphs[0]
    p_p.alignment = PP_ALIGN.CENTER
    r_p = p_p.add_run()
    r_p.text = spec.tag
    r_p.font.size = Pt(10)
    r_p.font.bold = True
    r_p.font.color.rgb = C_WHITE

    # Title + Subtitle
    tb = slide.shapes.add_textbox(Inches(3.18), Inches(0.08), Inches(9.75), Inches(0.76))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = spec.title
    r1.font.size = Pt(19)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = spec.subtitle
    r2.font.size = Pt(10.5)
    r2.font.color.rgb = RGBColor(203, 213, 225)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.13), Inches(12.43), Inches(0.28))
    tf_f = ft.text_frame
    tf_f.margin_left = tf_f.margin_right = tf_f.margin_top = tf_f.margin_bottom = 0
    pf = tf_f.paragraphs[0]
    rf = pf.add_run()
    rf.text = f"FIREGUARD ID v3 (prototype-v3)  |  Sumber: {spec.source_note}  |  Slide {idx}/{total}"
    rf.font.size = Pt(8.5)
    rf.font.color.rgb = C_MUTED

    if spec.speaker_notes:
        notes_tf = slide.notes_slide.notes_text_frame
        notes_tf.text = spec.speaker_notes

    return slide


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: Sequence[str] | None = None,
    fill_rgb: RGBColor = C_WHITE,
    border_rgb: RGBColor = C_BORDER,
    title_rgb: RGBColor = C_NAVY,
    body_size: float = 10.5,
    title_size: float = 12.0,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.03
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.14), Inches(top + 0.10), Inches(width - 0.28), Inches(height - 0.18)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = title
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = title_rgb

    if bullets:
        for b in bullets:
            p = tf.add_paragraph()
            p.space_after = Pt(3)
            r = p.add_run()
            r.text = f"• {b}" if not b.startswith(("•", "->")) else b
            r.font.size = Pt(body_size)
            r.font.color.rgb = C_SLATE


def _add_kpi_tile(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    caption: str,
    accent: RGBColor = C_FIRE,
    bg: RGBColor = C_WHITE,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.06
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.10), Inches(0.07), Inches(height - 0.20)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.08), Inches(width - 0.24), Inches(height - 0.14)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(18)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(9.5)
    r2.font.bold = True
    r2.font.color.rgb = C_NAVY

    p3 = tf.add_paragraph()
    r3 = p3.add_run()
    r3.text = caption
    r3.font.size = Pt(8.2)
    r3.font.color.rgb = C_MUTED


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    font_size: float = 8.8,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = str(h)
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg_c = C_ALTROW if r_idx % 2 == 0 else C_WHITE
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_SLATE
            if c_idx == 0:
                r.font.bold = True
                r.font.color.rgb = C_NAVY


def _add_picture_fit(
    slide, img_path: Path, left: float, top: float, max_w: float, max_h: float
) -> None:
    if not img_path or not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / max(ih, 1)
    box_ratio = max_w / max(max_h, 1e-6)
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _row_by_model(df, prefix: str):
    return df[df["model"].str.startswith(prefix)].iloc[0]


def build_pptx(ctx: PresentationContext, assets: dict[str, Path], out_path: Path, pytest_summary: str) -> Path:
    """Assemble complete 15-slide 16:9 presentation covering all 12 ML checklist topics."""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    total = 15
    km_row = _row_by_model(ctx.model_comparison_df, "K-Means")
    hdb_row = _row_by_model(ctx.model_comparison_df, "HDBSCAN")
    dec_row = _row_by_model(ctx.model_comparison_df, "DEC")
    raw_n = ctx.data_quality["quality_audit"]["raw_record_count"]
    clip_n = ctx.data_quality["quality_audit"]["clipped_record_count"]
    n_cells = ctx.imbalance_summary["n_cells"]
    n_zero = ctx.imbalance_summary["n_zero"]
    n_active = ctx.imbalance_summary["n_active"]
    m1_def = ctx.m1_summary["default_solution"]
    m2_def = ctx.m2_summary["default_solution"]
    m3_def = ctx.m3_summary["nominal_summary"]
    m4_def = ctx.m4_summary["nominal_summary"]
    m5_def = ctx.m5_summary["default_solution"]["metrics"]

    # ------------------------------------------------------------------
    # SLIDE 1 — Cover & 12-Point ML Checklist Map
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg1 = s1.background.fill
    bg1.solid()
    bg1.fore_color.rgb = C_NAVY
    s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), SLIDE_H).fill.solid()
    s1.shapes[-1].fill.fore_color.rgb = C_FIRE
    s1.shapes[-1].line.fill.background()

    tb_t = s1.shapes.add_textbox(Inches(0.65), Inches(0.55), Inches(12.0), Inches(2.25))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p = tf_t.paragraphs[0]
    r = p.add_run()
    r.text = "FIREGUARD ID v3 — Presentasi Teknis & Pertanggungjawaban ML"
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = C_WHITE
    p2 = tf_t.add_paragraph()
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = "Inteligensi Spasial Risiko Karhutla, Unsupervised Clustering (K-Means · HDBSCAN · DEC), & 3D Deployment Simulator Provinsi Riau"
    r2.font.size = Pt(14.5)
    r2.font.color.rgb = RGBColor(253, 186, 116)
    p3 = tf_t.add_paragraph()
    p3.space_before = Pt(8)
    r3 = p3.add_run()
    r3.text = f"Branch: prototype-v3  |  Data: {clip_n:,} VIIRS N20 Hotspots (2021-2025) / {n_cells} Grid 0.1 deg  |  OR: MILP HiGHS M1-M6  |  SDG 13.1"
    r3.font.size = Pt(11)
    r3.font.color.rgb = RGBColor(148, 163, 184)

    _add_card(
        s1, 0.65, 2.95, 5.9, 3.85,
        "Peta Topik Presentasi (Poin 1-6)",
        [
            "Poin 1 (Hasil Analisis): Ringkasan Temuan & Model (Slide 2 & 9)",
            "Poin 2 (Tradeoff): ML vs HDBSCAN vs DEC vs Budget M6 (Slide 10)",
            "Poin 3 (Demo): Live Streamlit 12 Halaman + 3D Sim (Slide 14)",
            "Poin 4 (Did Preprocessing?): Audit 6 Tahap & Anti-Leakage (Slide 4)",
            "Poin 5 (Jumlah Data): Funnel 595k->15.5k->853 + 10 SRC (Slide 3)",
            "Poin 6 (Table Features): 4D Matrix + Contextual & Forbidden (Slide 5)",
        ],
        fill_rgb=RGBColor(30, 41, 59), border_rgb=C_FIRE, title_rgb=RGBColor(253, 186, 116), body_size=10.5
    )
    for par in s1.shapes[-1].text_frame.paragraphs[1:]:
        par.runs[0].font.color.rgb = C_WHITE

    _add_card(
        s1, 6.80, 2.95, 5.9, 3.85,
        "Peta Topik Presentasi (Poin 7-12)",
        [
            "Poin 7 (Data Transformasi): log1p Skew Drop + StandardScaler (Slide 6)",
            "Poin 8 (Exploratory Data): Tren, Musiman, QA & Moran's I (Slide 7)",
            "Poin 9 (Data Imbalance): Zero-Inflation, Pareto & Noise -1 (Slide 8)",
            "Poin 10 (Kelemahan Model): K-Means vs HDBSCAN vs DEC + OR (Slide 11)",
            "Poin 11 (Siap? Bisa Dipercaya?): Scorecard TRL & Guardrail (Slide 13)",
            "Poin 12 (Sering Salah Dimana?): Error Margin & LOQO Gaps (Slide 12)",
        ],
        fill_rgb=RGBColor(30, 41, 59), border_rgb=C_BLUE, title_rgb=RGBColor(125, 211, 252), body_size=10.5
    )
    for par in s1.shapes[-1].text_frame.paragraphs[1:]:
        par.runs[0].font.color.rgb = C_WHITE

    s1.notes_slide.notes_text_frame.text = (
        "Pembukaan: FIREGUARD ID v3 bukan sekadar peta hotspot, tetapi pipeline end-to-end "
        "dari 15.510 hotspot Riau -> 853 grid 0.1 derajat -> 3 model clustering (K-Means, HDBSCAN, DEC) -> "
        "optimasi MILP M1-M6 -> Simulator 3D. Seluruh 12 poin checklist ML dipetakan eksplisit pada Slide 2-15."
    )

    # ------------------------------------------------------------------
    # SLIDE 2 — Hasil Analisis Utama (Poin 1)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 1 · HASIL ANALISIS",
            "Ringkasan Hasil Analisis End-to-End (ML + Spasial + OR)",
            "Dari 15,510 hotspot historis ke karakterisasi risiko & optimalitas penempatan 10 markas",
            "kmeans_experiments.json, eda_summary.md, m1_summary.json",
            "Tekankan 4 temuan inti: (1) Api sangat terklaster spasial (Moran I = 0.2020), "
            "(2) 9.1% sel K-Means C2 menampung 62.6% total hotspot, (3) HDBSCAN -1 menangkap 79.06% anomali, "
            "(4) 10 markas MILP M1 menjangkau 44.71% sel Tier-1 dalam radius 35 km.",
        ),
        2, total,
    )
    s2 = prs.slides[-1]
    kpis2 = [
        ("62.60%", "Konsentrasi C2 (K-Means)", "78 sel (9.14%) menahan 9,709 / 15,510 hotspot", C_FIRE),
        ("0.2020", "Global Moran's I", "Autokorelasi spasial positif signifikan (Riau)", C_BLUE),
        ("1.000 / 0.973", "Stabilitas K-Means k=3", "5-Seed ARI = 1.000 | LOQO Spatial ARI = 0.9725", C_GREEN),
        ("33.59% / 44.7%", "Cakupan 10 Markas M1", "121.83/362.63 skor | 38/85 sel Tier-1 <=35 km", C_PURPLE),
    ]
    for i, (val, lbl, cap, acc) in enumerate(kpis2):
        _add_kpi_tile(s2, 0.45 + i * 3.13, 1.08, 3.00, 1.25, val, lbl, cap, accent=acc)

    _add_card(
        s2, 0.45, 2.48, 6.20, 4.48,
        "Temuan Utama per Fase L-M-O-P",
        [
            "L (Data & EDA): Tren meningkat 2021-2025 (puncak 2025 = 4,004 hotspot) dengan pola musiman bimodal (Feb-Mar & Jul-Sep; puncak Jul). 29.19% grid (249/853) nol deteksi.",
            "M & O (Clustering): K-Means k=3 dipilih sebagai primary baseline (Silhouette 0.5442, DBI 0.7144). HDBSCAN (8 cluster + 191 noise) mengisolasi anomali intensitas tinggi. DEC k=3 memverifikasi pola non-linear namun lebih tidak stabil.",
            "Prioritization: Skor komposit (Vuln 0.45, Persist 0.25, Corridor 0.20, Remote 0.10) membagi 853 grid ke Tier 1 (85 sel kritis) s/d Tier 4 (427 sel).",
            "OR (M1-M6, SYNTHETIC_SCENARIO): MILP HiGHS Optimal menggandakan efektivitas dibanding uniform baseline (M6 +40.73 pts di 35M IDR; M4 +17.56 pts kru aman).",
        ],
        body_size=10.0,
    )
    _add_card(s2, 6.82, 2.48, 6.06, 4.48, "Peta Sebaran Klaster Spasial Riau (3 Model)", None, body_size=9.0)
    _add_picture_fit(s2, assets.get("map_clusters"), 6.95, 2.95, 5.80, 3.88)

    # ------------------------------------------------------------------
    # SLIDE 3 — Jumlah Data & Sumber (Poin 5)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 5 · JUMLAH DATA",
            "Volume Dataset & Audit Kesiapan 10 Sumber Data (SRC-01..10)",
            "Ketertelusuran dari 595,676 deteksi mentah Indonesia hingga matrix 853 sel x 4 fitur terstandarisasi",
            "data_quality_summary.json, config/data_sources.yaml",
            "Jelaskan bahwa jumlah data bukan cuma '853 baris'. Secara historis kita memproses 595,676 baris VIIRS Indonesia, "
            "kliping Riau menyisakan 15,510 titik api aktif pada 1,257 dari 1,826 hari, diagregasi ke 853 sel grid 0.1 deg (89,874.5 km2). "
            "Tandai jujur SRC-06/08/09 PARTIAL dan SRC-10 SYNTHETIC.",
        ),
        3, total,
    )
    s3 = prs.slides[-1]
    _add_picture_fit(s3, assets["funnel"], 0.45, 1.05, 12.43, 2.85)

    src_rows = [
        ["SRC-01", "NASA FIRMS VIIRS N20 (2021-25)", f"{raw_n:,} -> {clip_n:,} (1,257 hari aktif)", "AVAILABLE", "Input utama fitur clustering"],
        ["SRC-02", "GADM 4.1 Riau (IDN.24_1)", "73 poligon, 89,874.50 km2 -> 853 sel", "AVAILABLE", "Batas wilayah & fishnet 0.1 deg"],
        ["SRC-03", "VIIRS S-NPP Overlap (2021-25)", "14,531 deteksi clipped Riau", "AVAILABLE", "Validasi eksternal terpisah"],
        ["SRC-04 / 07", "ERA5 Open-Meteo & Copernicus DEM", "47,476 baris iklim | 853 sel DEM 90m", "AVAILABLE", "Konteks elevasi & uji extended"],
        ["SRC-05", "CHIRPS v3.0 Rainfall (60 bln)", "849/853 valid (4 pesisir NaN)", "AVAILABLE", "Konteks curah hujan"],
        ["SRC-06 / 08 / 09", "MODIS, BIG Peatland KHG, OSM", "6 NaN MODIS | 23 KHG | 13 pos, 11.6k jalan", "PARTIAL", "Kontekstual (Non-Matrix Inti)"],
        ["SRC-10", "Inventaris BPBD / Manggala Agni", "0 data publik terbuka -> YAML proxy", "SYNTHETIC", "Skenario OR M1-M6 & Sim 3D"],
    ]
    _add_table(
        s3, 0.45, 4.02, 12.43, 2.96,
        ["ID", "Sumber Data", "Volume Aktual", "Status", "Peran dalam Pipeline"],
        src_rows,
        col_widths=[1.45, 3.25, 3.30, 1.35, 3.08],
        font_size=8.6,
    )

    # ------------------------------------------------------------------
    # SLIDE 4 — Did Preprocessing? (Poin 4)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 4 · PREPROCESSING",
            "Did Preprocessing? Ya — 6 Tahap Ketat, Domain-Aware & Anti-Leakage",
            "Menjawab bagaimana data satelit mentah dibersihkan, dinormalisasi per area, dan dilindungi dari kebocoran fitur",
            "config/features_baseline.yaml, config/features_extended.yaml, error_analysis_report.md",
            "Tegaskan jawaban YA: (1) Geoclipping poligon presisi (0 duplikat, 0 null koordinat), (2) Normalisasi per luas daratan Riau "
            "per sel agar sel pesisir tidak bias, (3) Menjaga NaN struktural pada 249 sel nol api (tidak diisi nol sembarangan), "
            "(4) Blokir 18 kolom leakage, (5) Scaler hanya di-fit di train fold saat LOQO CV.",
        ),
        4, total,
    )
    s4 = prs.slides[-1]
    prep_steps = [
        ("1. Spatial Clipping & Deduplikasi", f"{raw_n:,} -> {clip_n:,} titik inside GADM Riau. Cek integritas: 0 full-row duplicate, 0 missing lat/lon/date/FRP.", C_BLUE),
        ("2. Area-Normalized Grid (0.1 deg)", f"Agregasi ke {n_cells} sel. Hotspot & FRP dibagi riau_intersection_area_km2 (densitas/km2) agar sel tepi pulau/batas tidak mengecil palsu.", C_BLUE),
        ("3. Structural NaN Preservation", f"Pada {n_zero} sel tanpa deteksi ({100*n_zero/n_cells:.1f}%), metrik kondisional (mean_frp_mw, night_share) dipertahankan sebagai NaN — bukan 0 palsu.", C_FIRE),
        ("4. Strict Anti-Leakage (18 Kolom)", "Kolom confidence (QA), active_months_count (r=0.974 dg fire_days), skor prioritas, koordinat, dan label model DILARANG masuk matriks fitur.", C_RED),
        ("5. Transformasi & Scaler Hygiene", "log1p pada 3 fitur miring + StandardScaler z-score. Pada Spatial LOQO CV, scaler fit HANYA pada 3 kuadran latih (no test leakage).", C_GREEN),
        ("6. Eksperimen 4 vs 11 Fitur", "Menambah 7 fitur lingkungan (Extended) menjatuhkan Silhouette K-Means 0.5442 -> 0.2219 & memicu noise HDBSCAN 75.15%. Baseline 4D terbukti optimal.", C_AMBER),
    ]
    for idx_c, (ctitle, cdesc, ccol) in enumerate(prep_steps):
        col_i = idx_c % 2
        row_i = idx_c // 2
        _add_card(
            s4,
            0.45 + col_i * 6.32,
            1.08 + row_i * 1.98,
            6.10,
            1.82,
            ctitle,
            [cdesc],
            border_rgb=ccol,
            title_rgb=ccol,
            body_size=10.2,
            title_size=12.0,
        )

    # ------------------------------------------------------------------
    # SLIDE 5 — Table Features (Poin 6)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 6 · TABLE FEATURES",
            "Tabel Lengkap Fitur Model (Schema v2.0.0-baseline: 853 x 4) & Konteks",
            "Statistik deskriptif aktual langsung dari riau_grid_analytical.parquet & pemisahan kelompok variabel",
            "data/processed/riau_grid_analytical.parquet, config/features_baseline.yaml",
            "Tunjukkan bahwa model hanya dilatih pada 4 fitur inti bertipe continuous yang bersih 0% NaN: hotspot_density_km2, "
            "fire_days, active_years_count, dan frp_total_density_mw_km2. Jelaskan 8 variabel analitik pasca-klaster dan 18 kolom terlarang.",
        ),
        5, total,
    )
    s5 = prs.slides[-1]
    feat_rows = []
    for _, r in ctx.feature_stats_df.iterrows():
        feat_rows.append([
            r["feature"],
            r["label"],
            r["unit"],
            f"{r['min']:.2f}",
            f"{r['median']:.3f}",
            f"{r['mean']:.3f}",
            f"{r['p90']:.3f}",
            f"{r['max']:.2f}",
            r["transform"],
        ])
    _add_table(
        s5, 0.45, 1.08, 12.43, 2.75,
        ["Nama Fitur (Input)", "Arti Ringkas", "Satuan", "Min", "Median", "Mean", "P90", "Max", "Transformasi"],
        feat_rows,
        col_widths=[2.25, 1.55, 1.25, 0.65, 0.85, 0.85, 0.85, 0.88, 3.30],
        font_size=8.6,
    )

    _add_card(
        s5, 0.45, 4.02, 4.00, 2.95,
        "Variabel Pendukung Post-Hoc (8 + 7 QA)",
        [
            "Analitik (8): hotspot_count, active_months_count, total_frp_mw, mean_frp_mw, max_frp_mw, frp_p90_mw, dry_season_share, night_detection_share.",
            "QA Metadata (7): high/nominal/low conf_count, high_conf_share, has_zero_detections, observation_period_days.",
            "Dipakai untuk profilisasi risiko sesudah klastering, BUKAN input training.",
        ],
        fill_rgb=C_BLUE_BG, border_rgb=C_BLUE, title_rgb=C_BLUE, body_size=9.4,
    )
    _add_card(
        s5, 4.66, 4.02, 4.00, 2.95,
        "Kolom Terlarang / Anti-Leakage (18)",
        [
            "Identitas & Koordinat: grid_id, center_lon, center_lat (mencegah klastering menghafal geografi murni).",
            "Label/Target & Downstream: raw_cluster, risk_level, cluster_*, vulnerability_score, priority_score.",
            "QA & Biaya: high_conf_*, capital_cost, fleet_count.",
        ],
        fill_rgb=C_RED_BG, border_rgb=C_RED, title_rgb=C_RED, body_size=9.4,
    )
    _add_card(
        s5, 8.87, 4.02, 4.01, 2.95,
        "Uji Pembanding: Extended 11-Fitur (v2.1.0)",
        [
            "Baseline 4D + 7 fitur lingkungan 0%-missing (DEM mean/std, ERA5 dry T2m/soil/precip, MODIS forest/shrub).",
            "Hasil: Sil K-Means anjlok 0.544 -> 0.222 (dimensi iklim seragam menutupi sinyal hotspot ekstrem).",
            "Dipakai sebagai benchmark ilmiah, bukan model operasional.",
        ],
        fill_rgb=C_AMBER_BG, border_rgb=C_AMBER, title_rgb=C_AMBER, body_size=9.4,
    )

    # ------------------------------------------------------------------
    # SLIDE 6 — Data Transformasi (Poin 7)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 7 · DATA TRANSFORMASI",
            "Transformasi Data: log1p + StandardScaler & Dampaknya pada Skewness",
            "Menjinakkan heavy-tail ekstrim hingga 12.19 skewness tanpa mendistorsi fitur terikat active_years_count",
            "clustering_matrix_scaled.parquet, riau_grid_analytical.parquet",
            "Jelaskan mengapa tidak semua fitur di-log1p: fire_days punya skewness 12.19 (maks 472 vs median 3) sehingga log1p "
            "menurunkannya ke 0.53! Sebaliknya active_years_count hanya 0..5 (skew 0.35), tetap linear lalu seluruh 4 fitur distandarisasi z-score.",
        ),
        6, total,
    )
    s6 = prs.slides[-1]
    _add_picture_fit(s6, assets["transform"], 0.45, 1.05, 12.43, 3.65)

    trans_rows = []
    for _, r in ctx.feature_stats_df.iterrows():
        drop_pct = ((r["raw_skew"] - r["trans_skew"]) / r["raw_skew"] * 100.0) if r["feature"] != "active_years_count" else 0.0
        trans_rows.append([
            r["feature"],
            f"{r['raw_skew']:.2f}",
            f"{r['trans_skew']:.2f}",
            f"-{drop_pct:.1f}%" if drop_pct > 0 else "0% (Linear)",
            f"{r['scaler_mean']:.4f}",
            f"{r['scaler_std']:.4f}",
            f"[{r['scaled_min']:.2f}, {r['scaled_max']:.2f}]",
        ])
    _add_table(
        s6, 0.45, 4.84, 12.43, 2.15,
        ["Fitur", "Raw Skew", "Post-Transform Skew", "Reduksi Skew", "Scaler Mean", "Scaler Std", "Rentang Z-Score"],
        trans_rows,
        col_widths=[2.65, 1.15, 1.70, 1.55, 1.55, 1.50, 2.33],
        font_size=8.8,
    )

    # ------------------------------------------------------------------
    # SLIDE 7 — Exploratory Data Analysis (Poin 8)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 8 · EXPLORATORY DATA",
            "Exploratory Data Analysis (EDA): Temporal, Musiman, QA & Spasial",
            "Bukti tren tahunan, pola kebakaran bimodal ekuatorial, validasi QA satelit, dan Global Moran's I = 0.2020",
            "reports/eda/eda_summary.md, firms_viirs_riau_polygon_clipped.parquet",
            "Soroti 4 fakta EDA: (1) Puncak aktivitas 2025 (4,004 hotspot) & 2023 (3,308) terkait El Nino/kering, "
            "(2) Riau bertipe monsun bimodal (Feb-Mar & Jul-Sep; puncak Jul), (3) Moran's I = 0.2020 membuktikan hotspot mengumpul berdekatan "
            "(bukan acak!), (4) 95.0% deteksi bertipe nominal confidence, 2.3% high.",
        ),
        7, total,
    )
    s7 = prs.slides[-1]
    _add_picture_fit(s7, assets["eda"], 0.45, 1.05, 12.43, 3.45)

    _add_card(
        s7, 0.45, 4.62, 6.20, 2.36,
        "4 Insight Kunci dari EDA Riau (2021-2025)",
        [
            "Variabilitas Antar-Tahun: Rendah 2022 (1,715), melonjak 2023 (3,308) & tertinggi 2025 (4,004).",
            "Pola Bimodal Kering: Gelombang I (Feb-Mar) di pesisir utara; Gelombang II (Jul-Sep, puncak Bln 7) lebih masif secara provinsi.",
            "Distribusi Berat ke Kanan: Median 3.0 fire_days, P90 20.0, namun maks mencapai 472 hari aktif (chronic hotspot).",
            "Moran's I = 0.2020 (Queen adjacency): Menolak hipotesis acak spasial -> menjustifikasi optimasi markas regional.",
        ],
        body_size=9.2,
    )
    _add_card(s7, 6.82, 4.62, 6.06, 2.36, "Peta Kerapatan Spasial & LISA Moran's I", None, body_size=9.0)
    _add_picture_fit(s7, assets.get("map_eda"), 6.95, 5.02, 5.80, 1.88)

    # ------------------------------------------------------------------
    # SLIDE 8 — Data Imbalance (Poin 9)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 9 · DATA IMBALANCE",
            "Anatomi Data Imbalance: Zero-Inflation, Ekor Berat & Noise -1",
            "Mengapa ketimpangan ekstrim tidak boleh dihapus dengan SMOTE dalam deteksi anomali spasial",
            "reports/vulnerability/cluster_profiles.csv, riau_spatial_priorities.parquet",
            "Poin kritis saat ditanya soal Data Imbalance: Pada masalah kebakaran, fakta bahwa 9.14% sel mengandung 62.60% hotspot "
            "dan 29.19% sel bernilai nol BUKAN cacat sampling yang di-SMOTE — itulah sinyal bahaya nyata! Penanganannya via log1p, "
            "density/km2, dan constraint min_cluster_share >= 5% (K-Means) / >= 3% (HDBSCAN).",
        ),
        8, total,
    )
    s8 = prs.slides[-1]
    _add_picture_fit(s8, assets["imbalance"], 0.45, 1.05, 12.43, 3.65)

    imb = ctx.imbalance_summary
    _add_card(
        s8, 0.45, 4.82, 6.10, 2.16,
        "4 Lapisan Ketidakseimbangan Terukur",
        [
            f"Zero-Inflation: {imb['n_zero']}/{imb['n_cells']} sel ({imb['zero_pct']}%) 0 deteksi vs {imb['n_active']} sel aktif ({imb['active_pct']}%).",
            "Pareto Hotspot K-Means: C2 hanya 78 sel (9.14%) tetapi menampung 9,709 / 15,510 hotspot (62.60%)!",
            f"Konsentrasi Noise HDBSCAN: {imb['hdbscan_noise_cells']} sel noise -1 ({100*imb['hdbscan_noise_cells']/853:.2f}%) memuat {imb['hdbscan_noise_hotspots']:,} hotspot ({imb['hdbscan_noise_hotspot_pct']}%).",
            f"Imbalance Kuadran Spasial: SE={imb['block_counts']['SE']}, NW={imb['block_counts']['NW']}, NE={imb['block_counts']['NE']}, SW={imb['block_counts']['SW']}.",
        ],
        fill_rgb=C_FIRE_BG, border_rgb=C_FIRE, title_rgb=C_FIRE_DARK, body_size=9.1,
    )
    _add_card(
        s8, 6.72, 4.82, 6.16, 2.16,
        "Strategi Penanganan (Tanpa Distorsi Sintetis)",
        [
            "Tanpa SMOTE/Oversampling: Data geospasial bersifat tetap per grid (853 sel Riau); menyalin sel akan merusak autokorelasi & topologi tetangga.",
            "Transformasi Varians: log1p + density/km2 menekan dominasi sel ekstrem dari rasio jarak 100x menjadi skala log.",
            "Hard Balance Gate saat Tuning: Menolak K-Means k>=5 (cluster <5%) & membatasi HDBSCAN noise <= 25%, min_share >= 3%.",
        ],
        fill_rgb=C_GREEN_BG, border_rgb=C_GREEN, title_rgb=C_GREEN, body_size=9.1,
    )

    # ------------------------------------------------------------------
    # SLIDE 9 — Perbandingan 3 Model (Poin 1 Lanjutan)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 1 & 2 · KOMPARASI MODEL",
            "Perbandingan Kuantitatif 3 Model: K-Means, HDBSCAN & DEC/IDEC",
            "Evaluasi adil dengan pemisahan ketat cakupan metrik (All 853 vs Non-Noise 662 vs Feature/Latent Space)",
            "reports/clustering/model_comparison.csv, dec_experiments.json",
            "Jelaskan peran masing-masing model: K-Means k=3 menang di stabilitas (ARI 1.0) & generalisasi spasial (0.9725) -> Primary Baseline. "
            "HDBSCAN menangkap klaster kerapatan inti + 191 anomali ekstrem (-1). DEC k=3 (gamma=0.1) menguji representasi non-linear. "
            "Jangan pernah membandingkan Silhouette HDBSCAN (0.643 di 662 sel) atau Latent DEC (0.878) secara mentah terhadap Silhouette seluruh grid!",
        ),
        9, total,
    )
    s9 = prs.slides[-1]
    comp_rows = [
        [
            "K-Means (Baseline)",
            str(km_row["selected_config"]),
            f"{int(km_row['n_clusters'])} | 0%",
            "All 853 sel",
            f"{km_row['silhouette_feature']:.4f}",
            f"{km_row['davies_bouldin_feature']:.4f}",
            f"{km_row['multi_seed_mean_ari']:.4f}",
            f"{km_row['spatial_fold_mean_ari']:.4f}",
            f"{km_row['training_time_seconds']:.3f}s",
            "Primary Operational Baseline",
        ],
        [
            "HDBSCAN (Density)",
            "mcs=15, ms=10, eom",
            "8 | 22.39% (-1)",
            "662 non-noise",
            f"{hdb_row['silhouette_feature']:.4f}*",
            f"{hdb_row['davies_bouldin_feature']:.4f}*",
            f"{hdb_row['multi_seed_mean_ari']:.4f}**",
            f"{hdb_row['spatial_fold_mean_ari']:.4f}",
            f"{hdb_row['training_time_seconds']:.3f}s",
            "Anomaly & Density Detector",
        ],
        [
            "DEC / IDEC (Baseline)",
            "k=3, lat=4, g=0.1",
            "3 | 0%",
            "All 853 (Feat)",
            f"{dec_row['silhouette_feature']:.4f}",
            f"{dec_row['davies_bouldin_feature']:.4f}",
            f"{dec_row['multi_seed_mean_ari']:.4f}",
            f"{dec_row['spatial_fold_mean_ari']:.4f}",
            f"{dec_row['training_time_seconds']:.2f}s",
            "Deep Latent Benchmark",
        ],
        [
            "DEC Opt (High-LR Ref)",
            "lr=1e-3, bs=64, g=0.1",
            "3 | 0%",
            "All 853 (Feat)",
            "0.5024",
            "0.8270",
            "ARI 0.9357 vs base",
            "N/A (Opt study)",
            "17.86s",
            "Latent Sil=0.9172, MSE=0.0163",
        ],
    ]
    _add_table(
        s9, 0.45, 1.08, 12.43, 2.38,
        ["Model", "Konfigurasi", "k | Noise", "Scope Metrik", "Silhouette", "DBI (v)", "Stability ARI", "Spatial ARI", "Train", "Peran Utama"],
        comp_rows,
        col_widths=[1.55, 1.50, 1.10, 1.25, 0.95, 0.88, 1.15, 0.95, 0.72, 2.38],
        font_size=8.2,
    )
    _add_picture_fit(s9, assets["model_comp"], 0.45, 3.60, 12.43, 3.38)

    # ------------------------------------------------------------------
    # SLIDE 10 — Trade-Off ML, Hyperparameter & Budget OR (Poin 2)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 2 · TRADEOFF",
            "Analisis Trade-Off: Klastering, Regularisasi DEC & Anggaran OR M1-M6",
            "Setiap keputusan hyperparameter dan alokasi anggaran melibatkan kompromi terukur antara kualitas, cakupan & biaya",
            "dec_experiments.json, hdbscan_experiments.json, m6_pareto_tradeoff.parquet, m1_scenario_sweep.csv",
            "Bahas 3 dimensi tradeoff: (1) ML K-Means k=3 vs k=7 (fragmentasi <4% sel), (2) DEC gamma_recon=0.0 vs 0.1 "
            "(Latent Sil naik 0.910 tapi MSE rekonstruksi meledak 1.426 vs 0.0195 — feature drift!), (3) Budget M6: 35 Miliar IDR adalah "
            "titik lutut optimal (+40.73 pts vs baseline); naik ke 65 Miliar mencapai 100% demand regional namun rapid <=35km mentok di 33.59%.",
        ),
        10, total,
    )
    s10 = prs.slides[-1]
    _add_picture_fit(s10, assets["pareto"], 0.45, 1.05, 12.43, 3.45)

    trade_cards = [
        ("Tradeoff 1: Parsimony vs Resolusi (ML)", [
            "K-Means k=3 (0.928) mengalahkan k=5..8 karena k>=5 memecah cluster minor (<4% sel) tanpa kenaikan DBI berarti.",
            "HDBSCAN (120 config -> 76 lolos): menaikkan min_cluster_size menurunkan noise namun mengorbankan koherensi spasial.",
        ], C_BLUE),
        ("Tradeoff 2: Latent Separation vs Fidelitas (DEC)", [
            "gamma_recon=0.0 (Pure KL): Latent Sil tinggi (0.901-0.910) tetapi Recon MSE rusak 65x lipat (1.281-1.426).",
            "gamma_recon=0.1 (IDEC terpilih): Menjaga fitur asli (MSE 0.0195), tetap memisahkan klaster rapi.",
        ], C_PURPLE),
        ("Tradeoff 3: Anggaran vs Cakupan Cepat (OR M6)", [
            "Sweet spot 35 Miliar IDR: 8 markas, 78.87% demand regional, gain tertinggi +40.73 pts vs naive uniform.",
            "Saturasi Fisik: Pada 50-65 Miliar IDR (10 markas), cakupan cepat <=35 km jenuh di 33.59% (202/853 sel) — butuh p>10 atau radius lebih lebar.",
        ], C_FIRE),
    ]
    for idx_t, (tt, tb, tc) in enumerate(trade_cards):
        _add_card(s10, 0.45 + idx_t * 4.21, 4.66, 4.01, 2.32, tt, tb, border_rgb=tc, title_rgb=tc, body_size=9.2, title_size=10.8)

    # ------------------------------------------------------------------
    # SLIDE 11 — Kelemahan Tiap Model (Poin 10)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 10 · KELEMAHAN MODEL",
            "Kelemahan Spesifik Tiap Model Clustering & Keterbatasan Proxy OR",
            "Transparansi akademis: tidak ada model bebas cacat — memahami bias induktif adalah kunci mitigasi",
            "error_analysis_report.md, stability_report.md, m5_summary.json",
            "Jelaskan secara jujur kelemahan 3 model ML plus OR: K-Means kaku mengasumsikan bola euklides sehingga zona ekstrem terkompresi di C2; "
            "HDBSCAN membuang 79.06% hotspot ke label noise -1 (berbahaya jika operator salah baca '-1 = aman'); "
            "DEC paling tidak stabil antar-seed (min ARI 0.445) & lambat 86x tanpa mengalahkan K-Means di ruang fitur.",
        ),
        11, total,
    )
    s11 = prs.slides[-1]
    weak_cols = [
        (
            "Kelemahan K-Means (k=3)",
            [
                "Asumsi Sferis & Isotopik: Membentuk batas Voronoi linier di ruang Z-score; kurang peka pada koridor api non-konveks memanjang.",
                "Kompresi Ekor Ekstrim: Sel sangat kronis & moderat-tinggi ikut tertarik ke centroid C2 (78 sel), sementara batas C0/C1 sensitif terhadap gradien.",
                "Sensitif Multikolinearitas: Saat diuji dengan active_months_count (r=0.974 dengan fire_days), centroid bergeser ke sumbu temporal ganda.",
            ],
            C_BLUE, C_BLUE_BG,
        ),
        (
            "Kelemahan HDBSCAN",
            [
                "Blind Spot Noise -1 (KRITIS): 191 sel noise (22.39% grid) menampung 79.06% seluruh hotspot (12,262 titik) karena daerah berapi ekstrim renggang secara kerapatan fitur!",
                "Fragmentasi Klaster Kecil: Sel berapi 1-2 hari terpecah menjadi cluster kecil C4..C7 (30-92 sel).",
                "Bias Metrik Evaluasi: Silhouette 0.6433 hanya dihitung pada 662 sel non-noise — menyembunyikan 191 sel paling berbahaya.",
            ],
            C_RED, C_RED_BG,
        ),
        (
            "Kelemahan DEC / IDEC (k=3)",
            [
                "Instabilitas Seed Rendah: 5-seed ARI hanya 0.6877 (terburuk 0.4451!) dibanding K-Means 1.0000 akibat optimasi non-konveks neural net.",
                "Kalah di Feature Space: Feature Silhouette 0.4802 lebih rendah dari K-Means (0.5442); performa tinggi 0.8777 ada di ruang laten terkompresi.",
                "Generalisasi SW Turun: Transfer ARI fold SW anjlok ke 0.7723 + waktu latih 25.86s (~88x lebih lambat dari K-Means).",
            ],
            C_AMBER, C_AMBER_BG,
        ),
    ]
    for idx_w, (wt, wb, wc, wbg) in enumerate(weak_cols):
        _add_card(s11, 0.45 + idx_w * 4.21, 1.08, 4.01, 4.55, wt, wb, fill_rgb=wbg, border_rgb=wc, title_rgb=wc, body_size=9.7, title_size=11.8)

    _add_card(
        s11, 0.45, 5.76, 12.43, 1.22,
        "Keterbatasan Proxy Model OR (M1-M6) & 3D Terrain",
        [
            "Jarak/Waktu Respons = Haversine x 1.35 detour / 45 km/jam (ESTIMATED RESPONSE TIME, bukan routing jalan aktual). Komunikasi M5 memakai radius garis lurus 55/110 km tanpa RF DEM/kanopi.",
        ],
        fill_rgb=C_WHITE, border_rgb=C_SLATE, title_rgb=C_NAVY, body_size=9.5, title_size=10.8,
    )

    # ------------------------------------------------------------------
    # SLIDE 12 — Lebih Sering Salah Dimana? (Poin 12)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 12 · ANALISIS ERROR",
            "Model Lebih Sering Salah / Ragu Dimana? Audit Divergensi & Margin Batas",
            "Menentukan lokasi tepat di mana K-Means & DEC tidak sepakat serta di mana generalisasi spasial menurun",
            "error_analysis_report.md, riau_spatial_priorities.parquet, kmeans_assignments.parquet",
            "Ini pertanyaan favorit penguji! Jawab berbasis angka pasti: Ketidaksepakatan KM vs DEC terjadi pada 108/853 sel (12.66%). "
            "Hampir semuanya (90/108 = 83.3%) ada pada transisi Moderate <-> High! Kenapa? Karena rata-rata K-Means margin di sel divergen jatuh "
            "ke 1.128 (vs 1.724 saat sepakat) dan DEC conf 0.876 (vs 0.937). Secara geografis paling sering ragu di kuadran NW (37 sel) & SE (33 sel), "
            "serta transfer spasial terlemah DEC di SW (ARI 0.7723).",
        ),
        12, total,
    )
    s12 = prs.slides[-1]
    _add_picture_fit(s12, assets["errors"], 0.45, 1.05, 12.43, 3.55)

    err = ctx.error_summary
    _add_card(
        s12, 0.45, 4.72, 6.10, 2.26,
        f"Di Fitur Apa Model Paling Sering Ragu? ({err['n_divergent']} Sel = {err['divergent_pct']}%)",
        [
            "Zona Transisi Moderate <-> High: 90 dari 108 ketidaksepakatan (83.3%) terjadi saat KM melabeli Moderate tetapi DEC menariknya ke High.",
            f"Sel Berbatas Tipis: {err['thin_margin_lt02_cells']} sel memiliki K-Means assignment margin < 0.2 ({err['thin_margin_lt02_hotspots']} hotspot) — sangat sensitif terhadap pergeseran ambang.",
            "Contoh Divergen Kritis: GRID_0249 (185 hotspot, NW), GRID_0586 (167, SE), GRID_0526 (109, SE) — tinggi hotspot tetapi multi-tahun moderat.",
        ],
        fill_rgb=C_RED_BG, border_rgb=C_RED, title_rgb=C_RED, body_size=9.1,
    )
    _add_card(
        s12, 6.72, 4.72, 6.16, 2.26,
        "Di Wilayah Mana Generalisasi Spasial Paling Turun?",
        [
            f"Kuadran NW ({err['div_by_block'].get('NW',0)} sel) & SE ({err['div_by_block'].get('SE',0)} sel) menyumbang {err['div_by_block'].get('NW',0)+err['div_by_block'].get('SE',0)}/108 divergensi.",
            "Silhouette Out-of-Fold Terendah di NW: K-Means 0.5048, DEC 0.4427 (wilayah gambut & intensitas transisi tertinggi).",
            "Kegagalan Transfer Spasial DEC Terbesar di SW: Transfer ARI jatuh ke 0.7723 (vs K-Means tetap sempurna 1.0000 di SW!).",
        ],
        fill_rgb=C_AMBER_BG, border_rgb=C_AMBER, title_rgb=C_AMBER, body_size=9.1,
    )

    # ------------------------------------------------------------------
    # SLIDE 13 — Siap Implementasi? Bisa Dipercaya? (Poin 11)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 11 · KESIAPAN & TRUST",
            "Sudah Siap Implementasi? Bisa Dipercaya? Readiness & Trustworthiness Audit",
            "Pemisahan jujur antara kesiapan Decision Support Eksploratori vs pengadaan/dispatch lapangan aktual",
            "FINAL_ACCEPTANCE_REPORT.md, pytest verification, v3_benchmark_telemetry.json",
            "Jawaban paling matang dan dipercaya dosen: SIAP untuk Sistem Pendukung Keputusan Eksploratori & Edukatif (18/20 acceptance v3 PASSED, "
            f"pytest penuh {pytest_summary}, zero NaN JSON, guardrails anti-leakage). Namun BELUM SIAP untuk pengadaan anggaran real atau dispatch lapangan otonom "
            "sebelum data BPBD/Manggala Agni nyata (SRC-10) dan routing jaringan jalan menggantikan parameter SYNTHETIC_SCENARIO & proxy Haversine.",
        ),
        13, total,
    )
    s13 = prs.slides[-1]
    _add_card(
        s13, 0.45, 1.08, 6.08, 3.60,
        "SIAP & TERPERCAYA Untuk:",
        [
            "Karakterisasi Spasial & Prioritas Wilayah Riau (853 sel) — bertumpu penuh pada data aktual NASA FIRMS N20 & GADM 4.1 (Moran I 0.2020).",
            "Eksplorasi Skenario & Stress-Testing Alokasi Sumber Daya di 12 halaman Streamlit + 3D Simulator (Mode A/B konservasi demand 362.63).",
            f"Reprodusibilitas Engineering: Seed=42 terkunci, {pytest_summary}, HiGHS Status 7 Optimal, warm-cache eval {ctx.benchmark_v3['timings_ms']['evaluate_scenario_warm_cache_ms']:.2f} ms.",
        ],
        fill_rgb=C_GREEN_BG, border_rgb=C_GREEN, title_rgb=C_GREEN, body_size=10.0,
    )
    _add_card(
        s13, 6.80, 1.08, 6.08, 3.60,
        "BELUM SIAP / Syarat Lapangan (Honest Blockers):",
        [
            "Inventaris Fasilitas Nyata: SRC-10 (BPBD/Manggala Agni) bertanda SYNTHETIC_SCENARIO; biaya CAPEX/OPEX adalah asumsi perencanaan.",
            "Routing & RF Nyata: Waktu respons menggunakan Haversine x 1.35 / 45 km/jam (bukan graph OSM berkecepatan jalan/halangan gambut).",
            "Data Parsial & Konteks: SRC-06/08/09 PARTIAL; hotspot satelit != konfirmasi titik api di darat (awan/kanopi mempengaruhi deteksi).",
            "Terrain 3D & WebGL Audit: Mesh 3D kontinyu tidak tersedia offline; Acceptance A17 berstatus PARTIAL di suite offline.",
        ],
        fill_rgb=C_RED_BG, border_rgb=C_RED, title_rgb=C_RED, body_size=10.0,
    )

    trust_rows = [
        ["Reprodusibilitas & Integritas Kode", "VERIFIED", f"{pytest_summary}; deterministic SHA-256 cache; Zero-Math-in-JS AST check passed"],
        ["Validitas Klastering K-Means k=3", "TRUSTED (Baseline)", "5-Seed ARI = 1.0000; 4-Quadrant LOQO Transfer ARI = 0.9725; 100% stabil"],
        ["Validitas Anomali HDBSCAN (-1)", "VERIFIED WITH CAVEAT", "Baik untuk deteksi ekstrem (79.06% hotspot), JANGAN diartikan aman saat -1"],
        ["Optimasi MILP M1-M6 (HiGHS)", "SYNTHETIC_SCENARIO", f"Solver eksak (M2 {m2_def['total_capex_million_idr']/1000:.1f}B, M3 {m3_def['demand_coverage_pct']}%, M4 {m4_def['safety_violations']} viol, M5 {m5_def['base_coverage_pct']}% base); butuh data BPBD asli"],
        ["Kinerja Aplikasi P12 (3D Simulator)", "DEPLOYED & OPERATIONAL", f"Load {ctx.benchmark_v3['timings_ms']['load_deployment_data_bundle_ms']:.0f} ms | Cold MILP {ctx.benchmark_v3['timings_ms']['evaluate_scenario_cold_ms']/1000:.1f} s | Warm {ctx.benchmark_v3['timings_ms']['evaluate_scenario_warm_cache_ms']:.2f} ms"],
    ]
    _add_table(
        s13, 0.45, 4.86, 12.43, 2.12,
        ["Aspek Kepercayaan", "Status Audit", "Bukti & Catatan Transparan"],
        trust_rows,
        col_widths=[3.10, 2.35, 6.98],
        font_size=8.6,
    )

    # ------------------------------------------------------------------
    # SLIDE 14 — Live Demo App Streamlit v3 (Poin 3)
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "POIN 3 · LIVE DEMO",
            "Demo Aplikasi Streamlit v3 (12 Halaman) & 3D Deployment Simulator",
            "Aplikasi web telah ter-deploy di Streamlit Cloud (prototype-v3 & main) tanpa error",
            "src/application/app.py, p12_3d_deployment_simulator.py",
            "Panduan demo 60 detik saat presentasi: buka link v3 langsung di browser, tunjukkan Halaman 12 (3D Simulator), "
            "ganti Model Selector (K-Means <-> HDBSCAN <-> DEC), aktifkan Policy Evaluate Separately pada HDBSCAN, "
            "lalu klik peta untuk menaruh markas manual & melihat perubahan radius 35 km + estimasi CAPEX langsung.",
        ),
        14, total,
    )
    s14 = prs.slides[-1]
    _add_card(
        s14, 0.45, 1.08, 5.20, 5.90,
        "Alur Demo Terpandu (90 Detik)",
        [
            "URL v3 (12 Halaman): https://fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app/",
            "URL main (11 Halaman): https://fireguard-id.streamlit.app/",
            "1. P01-P06 (ML Lifecycle): Tunjukkan kurva tuning K-Means/HDBSCAN/DEC & peta klaster.",
            "2. P08 (OR M1-M6): Ubah parameter p-bases & lihat kurva Budget Pareto M6.",
            "3. P12 Model Selector: Tukar K-Means <-> HDBSCAN <-> DEC; amati HDBSCAN Noise -1 dipisah.",
            "4. Mode A vs Mode B: Bandingkan Shared Priority vs Model-Aware Demand (total konstan 362.63).",
            "5. Penempatan Markas: Klik poligon Riau untuk menaruh markas manual vs rekomendasi HiGHS; periksa alert OOB / <2 km overlap / estimasi waktu proxy.",
        ],
        fill_rgb=C_WHITE, border_rgb=C_BLUE, title_rgb=C_BLUE, body_size=9.3,
    )
    _add_card(s14, 5.82, 1.08, 7.06, 5.90, "Tampilan Aktual P12 — 3D Strategic Deployment Simulator", None, body_size=9.0)
    _add_picture_fit(s14, assets.get("app_p12") or assets.get("fig_or_map"), 5.94, 1.50, 6.82, 5.36)

    # ------------------------------------------------------------------
    # SLIDE 15 — Ringkasan Eksekutif & Tanya Jawab Sidang
    # ------------------------------------------------------------------
    _new_slide(
        prs,
        SlideSpec(
            "RINGKASAN EKSEKUTIF",
            "Cheat-Sheet Pertanggungjawaban 12 Poin Checklist & Artefak Utama",
            "Jawaban ringkas 1 kalimat per poin pertanyaan untuk diskusi & evaluasi dosen",
            "reports/presentation/PRESENTER_CHEATSHEET.md, prototype-v3",
            "Slide penutup merangkum seluruh 12 poin checklist dalam 1 layar agar mudah dijadikan pegangan selama sesi tanya jawab.",
        ),
        15, total,
    )
    s15 = prs.slides[-1]
    qa_rows = [
        ["1. Hasil Analisis", f"62.6% hotspot di 78 sel C2 K-Means; Moran I=0.202; 10 markas M1 jangkau {m1_def['tier1_covered_radius_pct']}% Tier-1 <=35km", "Slide 2, 9"],
        ["2. Tradeoff", "k=3 vs fragmentasi k>=5; DEC gamma=0.1 cegah MSE 1.43; Budget 35B IDR sweet spot (+40.7 pts)", "Slide 10"],
        ["3. Demo", "Live 12-Page Streamlit v3 + 3D Deployment Simulator aktif & ter-deploy tanpa error", "Slide 14"],
        ["4. Did Preprocessing?", "Ya (6 tahap): clipping, area-density, NaN struktural nol-api, anti-leakage 18 kolom, CV fold-scaler", "Slide 4"],
        ["5. Jumlah Data", f"{raw_n:,} raw -> {clip_n:,} Riau -> {n_cells} grid (0.1 deg) -> 604 aktif / 249 nol; 10 SRC", "Slide 3"],
        ["6. Table Features", "Matriks inti 853x4 (density, fire_days, active_years, frp_density) + 8 analitik + 7 QA", "Slide 5"],
        ["7. Data Transformasi", "log1p pada 3 fitur berat (fire_days skew 12.19->0.53); active_years linear -> StandardScaler", "Slide 6"],
        ["8. Exploratory Data", "Puncak 2025 (4,004), musim bimodal kering (Jul puncak), 95% nominal conf, Moran I 0.202", "Slide 7"],
        ["9. Data Imbalance", "29.2% nol + 62.6% di C2 + 79.1% di noise -1; dijaga tanpa SMOTE via log1p & balance gate", "Slide 8"],
        ["10. Kelemahan Model", "KM kaku bola; HDBSCAN buang 79.1% api ke -1; DEC tidak stabil seed (0.688) & lambat 88x", "Slide 11"],
        ["11. Siap & Dipercaya?", "Siap eksploratori (18/20 PASS, HiGHS optimal); butuh data BPBD & routing jalan utk lapangan", "Slide 13"],
        ["12. Sering Salah Dimana?", "108 sel divergen (12.66%), 83% di batas Mod<->High (margin 1.13 vs 1.72), NW/SE & DEC SW (0.77)", "Slide 12"],
    ]
    _add_table(
        s15, 0.45, 1.06, 12.43, 5.92,
        ["Checklist Pertanyaan", "Jawaban Padat & Angka Terverifikasi", "Slide"],
        qa_rows,
        col_widths=[2.35, 9.13, 0.95],
        font_size=8.6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path
