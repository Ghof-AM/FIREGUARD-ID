"""Build interactive HTML slide deck & Markdown Q&A cheatsheet from live data."""
from __future__ import annotations

import html
from pathlib import Path

from scripts.presentation.data_loader import PresentationContext


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def build_html_deck(
    ctx: PresentationContext,
    assets: dict[str, Path],
    out_path: Path,
    pytest_summary: str,
) -> Path:
    """Render standalone keyboard-navigable HTML slide deck pointing to assets/."""
    km_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("K-Means")].iloc[0]
    hdb_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("HDBSCAN")].iloc[0]
    dec_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("DEC")].iloc[0]

    raw_n = ctx.data_quality["quality_audit"]["raw_record_count"]
    clip_n = ctx.data_quality["quality_audit"]["clipped_record_count"]
    imb = ctx.imbalance_summary
    err = ctx.error_summary
    m1 = ctx.m1_summary["default_solution"]
    m3 = ctx.m3_summary["nominal_summary"]
    m4 = ctx.m4_summary["nominal_summary"]
    m5 = ctx.m5_summary["default_solution"]["metrics"]

    def rel(key: str) -> str:
        p = assets.get(key)
        return f"assets/{p.name}" if p else ""

    feat_trs = "\n".join(
        f"<tr><td><code>{_esc(r['feature'])}</code></td><td>{_esc(r['label'])}</td><td>{_esc(r['unit'])}</td>"
        f"<td>{r['min']:.2f}</td><td>{r['median']:.3f}</td><td>{r['mean']:.3f}</td><td>{r['p90']:.3f}</td><td>{r['max']:.2f}</td>"
        f"<td>{_esc(r['transform'])}</td></tr>"
        for _, r in ctx.feature_stats_df.iterrows()
    )

    trans_trs = "\n".join(
        f"<tr><td><code>{_esc(r['feature'])}</code></td><td>{r['raw_skew']:.2f}</td><td>{r['trans_skew']:.2f}</td>"
        f"<td>{r['scaler_mean']:.4f}</td><td>{r['scaler_std']:.4f}</td><td>[{r['scaled_min']:.2f}, {r['scaled_max']:.2f}]</td></tr>"
        for _, r in ctx.feature_stats_df.iterrows()
    )

    src_trs = ""
    for s in ctx.sources_cfg["sources"].values():
        badge_cls = "ok" if s["status"] == "AVAILABLE" else ("warn" if s["status"] == "PARTIAL" else "bad")
        src_trs += (
            f"<tr><td><code>{_esc(s['source_id'])}</code></td><td>{_esc(s['provider'])}</td>"
            f"<td><span class='badge {badge_cls}'>{_esc(s['status'])}</span></td>"
            f"<td>{_esc(s.get('notes', 'Primary authoritative dataset'))}</td></tr>\n"
        )

    slides_html = f"""
    <section class="slide active" data-title="1. Cover & 12 Checklist">
      <div class="pill">FIREGUARD ID v3 · PROTOTYPE-V3 · SDG 13.1</div>
      <h1>Presentasi Teknis & Pertanggungjawaban ML</h1>
      <p class="lead">Inteligensi Spasial Risiko Karhutla, Unsupervised Clustering (K-Means · HDBSCAN · DEC/IDEC), Optimasi MILP M1-M6 & 3D Deployment Simulator Provinsi Riau.</p>
      <div class="grid2">
        <div class="card"><h3>Checklist 1–6</h3><ul>
          <li><b>1. Hasil Analisis:</b> Slide 2 & Slide 9</li>
          <li><b>2. Tradeoff:</b> Slide 10 (ML + DEC + M6 Pareto)</li>
          <li><b>3. Demo Live:</b> Slide 14 (Streamlit Cloud v3 & main)</li>
          <li><b>4. Did Preprocessing?:</b> Slide 4 (6 Tahap + Anti-Leakage)</li>
          <li><b>5. Jumlah Data:</b> Slide 3 ({raw_n:,} -> {clip_n:,} -> {imb['n_cells']} sel)</li>
          <li><b>6. Table Features:</b> Slide 5 (853x4 + 8 Analitik + 18 Forbidden)</li>
        </ul></div>
        <div class="card"><h3>Checklist 7–12</h3><ul>
          <li><b>7. Data Transformasi:</b> Slide 6 (log1p + StandardScaler)</li>
          <li><b>8. Exploratory Data:</b> Slide 7 (Tren, Bimodal, Moran's I=0.2020)</li>
          <li><b>9. Data Imbalance:</b> Slide 8 (Zero-inflation, C2 Pareto, Noise -1)</li>
          <li><b>10. Kelemahan Model:</b> Slide 11 (K-Means, HDBSCAN, DEC + OR Proxy)</li>
          <li><b>11. Siap & Dipercaya?:</b> Slide 13 (Readiness & Guardrail Scorecard)</li>
          <li><b>12. Sering Salah Dimana?:</b> Slide 12 (108 Sel Divergen & Margin)</li>
        </ul></div>
      </div>
    </section>

    <section class="slide" data-title="2. Hasil Analisis (Poin 1)">
      <div class="pill">POIN 1 · HASIL ANALISIS</div>
      <h2>Ringkasan Hasil Analisis End-to-End</h2>
      <div class="kpis">
        <div class="kpi"><b>62.60%</b><span>Hotspot di C2 K-Means (78/853 sel = 9.14%)</span></div>
        <div class="kpi"><b>0.2020</b><span>Global Moran's I (klaster spasial signifikan)</span></div>
        <div class="kpi"><b>1.000</b><span>Stabilitas Seed K-Means k=3 (LOQO ARI 0.9725)</span></div>
        <div class="kpi"><b>{m1['tier1_covered_radius_pct']}%</b><span>Tier-1 Kritis Terjangkau 10 Markas M1 (&lt;=35 km)</span></div>
      </div>
      <div class="imgbox"><img src="{_esc(rel('map_clusters'))}" alt="Spatial Clusters Comparison"></div>
    </section>

    <section class="slide" data-title="3. Jumlah Data (Poin 5)">
      <div class="pill">POIN 5 · JUMLAH DATA</div>
      <h2>Jumlah Data & Kesiapan 10 Sumber (SRC-01..10)</h2>
      <div class="imgbox"><img src="{_esc(rel('funnel'))}" alt="Data Funnel"></div>
      <table><thead><tr><th>ID</th><th>Provider</th><th>Status</th><th>Catatan Volume & Keterbatasan</th></tr></thead><tbody>{src_trs}</tbody></table>
    </section>

    <section class="slide" data-title="4. Preprocessing (Poin 4)">
      <div class="pill">POIN 4 · DID PREPROCESSING?</div>
      <h2>Ya — 6 Tahap Preprocessing Ketat & Anti-Leakage</h2>
      <div class="grid2">
        <div class="card"><h3>Integritas & Normalisasi Spasial</h3><ul>
          <li><b>Polygon Clipping:</b> {raw_n:,} Indonesia -> {clip_n:,} Riau; 0 duplikat penuh, 0 null koordinat/FRP.</li>
          <li><b>Area Normalization:</b> Hotspot & FRP dibagi <code>riau_intersection_area_km2</code> agar sel pesisir tidak bias ukuran.</li>
          <li><b>Structural NaN Policy:</b> {imb['n_zero']} sel nol-api menjaga metrik kondisional (<code>mean_frp_mw</code>) tetap <code>NaN</code>.</li>
        </ul></div>
        <div class="card"><h3>Anti-Leakage & Validasi Fitur</h3><ul>
          <li><b>18 Kolom Dilarang:</b> <code>confidence</code>, <code>active_months_count</code> (r=0.974 dg <code>fire_days</code>), koordinat, & target dilarang.</li>
          <li><b>Fold-Safe Scaler:</b> Pada LOQO CV, <code>StandardScaler</code> di-fit HANYA pada 3 kuadran latih.</li>
          <li><b>Bukti 4D vs 11D:</b> Menambah 7 fitur lingkungan menjatuhkan Silhouette K-Means 0.5442 -> 0.2219.</li>
        </ul></div>
      </div>
    </section>

    <section class="slide" data-title="5. Table Features (Poin 6)">
      <div class="pill">POIN 6 · TABLE FEATURES</div>
      <h2>Tabel Fitur Model (Schema v2.0.0-baseline: 853 x 4)</h2>
      <table><thead><tr><th>Fitur Input</th><th>Arti</th><th>Unit</th><th>Min</th><th>Median</th><th>Mean</th><th>P90</th><th>Max</th><th>Transformasi</th></tr></thead><tbody>{feat_trs}</tbody></table>
      <p class="note">Selain 4 fitur inti: tersedia <b>8 variabel analitik pendukung</b> &amp; <b>7 QA metadata</b> (hanya post-hoc), serta <b>18 kolom forbidden</b> agar bebas kebocoran.</p>
    </section>

    <section class="slide" data-title="6. Transformasi (Poin 7)">
      <div class="pill">POIN 7 · DATA TRANSFORMASI</div>
      <h2>Transformasi Data: log1p + StandardScaler</h2>
      <div class="imgbox"><img src="{_esc(rel('transform'))}" alt="Skewness Reduction"></div>
      <table><thead><tr><th>Fitur</th><th>Raw Skew</th><th>Post-Transform Skew</th><th>Scaler Mean</th><th>Scaler Std</th><th>Rentang Z-Score</th></tr></thead><tbody>{trans_trs}</tbody></table>
    </section>

    <section class="slide" data-title="7. EDA (Poin 8)">
      <div class="pill">POIN 8 · EXPLORATORY DATA</div>
      <h2>Exploratory Data Analysis (EDA): Temporal, QA &amp; Moran's I</h2>
      <div class="imgbox"><img src="{_esc(rel('eda'))}" alt="EDA Overview"></div>
      <div class="imgbox small"><img src="{_esc(rel('map_eda'))}" alt="Moran Density Map"></div>
    </section>

    <section class="slide" data-title="8. Imbalance (Poin 9)">
      <div class="pill">POIN 9 · DATA IMBALANCE</div>
      <h2>Data Imbalance: Zero-Inflation, Pareto C2 &amp; Noise -1</h2>
      <div class="imgbox"><img src="{_esc(rel('imbalance'))}" alt="Imbalance Pareto"></div>
      <p class="note">Pada deteksi anomali spasial, ketimpangan ({imb['zero_pct']}% sel nol &amp; {imb['hdbscan_noise_hotspot_pct']}% hotspot di noise -1 HDBSCAN) adalah sinyal fisik nyata — ditangani via <code>log1p</code>, densitas/km2, dan gate keseimbangan klaster (&gt;=5%), <b>tanpa SMOTE sintetis</b>.</p>
    </section>

    <section class="slide" data-title="9. Hasil 3 Model (Poin 1)">
      <div class="pill">POIN 1 &amp; 2 · PERBANDINGAN MODEL</div>
      <h2>Kinerja K-Means, HDBSCAN &amp; DEC/IDEC (Evaluasi Adil)</h2>
      <table><thead><tr><th>Model</th><th>Konfigurasi</th><th>Scope</th><th>Silhouette</th><th>DBI</th><th>Seed ARI</th><th>Spatial ARI</th><th>Runtime</th></tr></thead><tbody>
        <tr><td>K-Means</td><td>{_esc(km_row['selected_config'])}</td><td>All 853</td><td>{km_row['silhouette_feature']:.4f}</td><td>{km_row['davies_bouldin_feature']:.4f}</td><td>{km_row['multi_seed_mean_ari']:.4f}</td><td>{km_row['spatial_fold_mean_ari']:.4f}</td><td>{km_row['training_time_seconds']:.3f}s</td></tr>
        <tr><td>HDBSCAN</td><td>mcs=15, ms=10, eom</td><td>662 non-noise (191 -1)</td><td>{hdb_row['silhouette_feature']:.4f}*</td><td>{hdb_row['davies_bouldin_feature']:.4f}*</td><td>{hdb_row['multi_seed_mean_ari']:.4f}**</td><td>{hdb_row['spatial_fold_mean_ari']:.4f}</td><td>{hdb_row['training_time_seconds']:.3f}s</td></tr>
        <tr><td>DEC/IDEC</td><td>k=3, lat=4, g=0.1</td><td>All 853 (Feat | Lat=0.8777)</td><td>{dec_row['silhouette_feature']:.4f}</td><td>{dec_row['davies_bouldin_feature']:.4f}</td><td>{dec_row['multi_seed_mean_ari']:.4f}</td><td>{dec_row['spatial_fold_mean_ari']:.4f}</td><td>{dec_row['training_time_seconds']:.2f}s</td></tr>
      </tbody></table>
      <div class="imgbox"><img src="{_esc(rel('model_comp'))}" alt="Model Comparison"></div>
    </section>

    <section class="slide" data-title="10. Tradeoff (Poin 2)">
      <div class="pill">POIN 2 · TRADEOFF</div>
      <h2>Tradeoff ML, DEC Regularization &amp; Anggaran OR M1–M6</h2>
      <div class="imgbox"><img src="{_esc(rel('pareto'))}" alt="M6 Pareto"></div>
      <div class="grid3">
        <div class="card"><b>K-Means k=3 vs k>=5:</b> Menolak fragmentasi cluster minor (&lt;4% sel).</div>
        <div class="card"><b>DEC gamma=0.1 vs 0.0:</b> Mencegah collapse (Recon MSE 1.4256 -> 0.0195).</div>
        <div class="card"><b>M6 Budget 35B Sweet Spot:</b> +40.73 pts vs baseline; 65B saturasi di 33.59% radius &lt;=35 km.</div>
      </div>
    </section>

    <section class="slide" data-title="11. Kelemahan Model (Poin 10)">
      <div class="pill">POIN 10 · KELEMAHAN MODEL</div>
      <h2>Kelemahan Tiap Model Clustering &amp; Proxy OR</h2>
      <div class="grid3">
        <div class="card warn"><h3>K-Means (k=3)</h3><ul>
          <li>Batas Voronoi sferis kaku di ruang Z-score.</li>
          <li>Mengompresi ekor sangat ekstrem bersama kelas tinggi di C2 (78 sel).</li>
          <li>Peka terhadap fitur kolinear (teruji dengan r=0.974).</li>
        </ul></div>
        <div class="card bad"><h3>HDBSCAN</h3><ul>
          <li><b>79.06% hotspot (12,262)</b> jatuh sebagai noise <code>-1</code> (191 sel)! Berbahaya jika disalahpahami aman.</li>
          <li>Cluster kecil 1-2 hari terfragmentasi (C4–C7).</li>
          <li>Silhouette 0.643 mengabaikan 191 sel noise.</li>
        </ul></div>
        <div class="card warn"><h3>DEC / IDEC</h3><ul>
          <li>Seed stability rendah (mean ARI 0.6877, min 0.4451).</li>
          <li>Feature Sil 0.4802 masih di bawah K-Means (0.5442).</li>
          <li>Lambat 88x (25.86s) &amp; transfer SW jatuh (0.7723).</li>
        </ul></div>
      </div>
      <p class="note"><b>Caveat OR:</b> Jarak respons M1–M6 &amp; P12 menggunakan <code>Haversine * 1.35 / 45 km/jam</code> (proxy) &amp; komunikasi 55/110 km tanpa topografi RF.</p>
    </section>

    <section class="slide" data-title="12. Error Analysis (Poin 12)">
      <div class="pill">POIN 12 · SERING SALAH DIMANA?</div>
      <h2>Analisis Error: Di Mana Model Paling Sering Divergen/Ragu?</h2>
      <div class="imgbox"><img src="{_esc(rel('errors'))}" alt="Error Concentration"></div>
      <p class="note"><b>{err['n_divergent']} / {err['n_total']} sel ({err['divergent_pct']}%)</b> berlawanan antara K-Means &amp; DEC: 90/108 (83.3%) ada di batas <b>Moderate &lt;-&gt; High</b> dengan KM margin rata-rata <b>{err['div_mean_km_margin']}</b> (vs <b>{err['agree_mean_km_margin']}</b>), terkonsentrasi di kuadran <b>NW ({err['div_by_block'].get('NW',0)}) &amp; SE ({err['div_by_block'].get('SE',0)})</b>.</p>
    </section>

    <section class="slide" data-title="13. Readiness & Trust (Poin 11)">
      <div class="pill">POIN 11 · KESIAPAN &amp; KEPERCAYAAN</div>
      <h2>Sudah Siap Implementasi? Bisa Dipercaya?</h2>
      <div class="grid2">
        <div class="card ok"><h3>SIAP (Exploratory Decision Support)</h3><ul>
          <li>Ter-deploy live 12 halaman Streamlit + 3D Simulator + FastAPI.</li>
          <li>Verifikasi otomatis: <b>{_esc(pytest_summary)}</b> &amp; 18/20 kriteria v3 PASSED.</li>
          <li>K-Means k=3 stabil 100% antar-seed &amp; HiGHS M1–M6 terbukti optimal (M3 {m3['demand_coverage_pct']}%, M4 {m4['safety_violations']} viol, M5 {m5['base_coverage_pct']}%).</li>
        </ul></div>
        <div class="card bad"><h3>BELUM SIAP (Dispatch / Anggaran Nyata)</h3><ul>
          <li><b>SRC-10 BPBD = SYNTHETIC_SCENARIO:</b> biaya CAPEX &amp; stok unit adalah simulasi YAML.</li>
          <li><b>Routing Proxy:</b> perlu graf jalan nyata Riau &amp; kendala lahan gambut.</li>
          <li><b>Partial Datasets:</b> MODIS/BIG/OSM bersifat parsial; P12 offline WebGL (A17 PARTIAL).</li>
        </ul></div>
      </div>
    </section>

    <section class="slide" data-title="14. Live Demo (Poin 3)">
      <div class="pill">POIN 3 · LIVE DEMO</div>
      <h2>Demo Aplikasi FIREGUARD ID v3 (Streamlit Cloud)</h2>
      <p><b>v3 (12 Halaman + 3D Simulator):</b> <a href="https://fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app/" target="_blank">fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app</a><br>
      <b>main (11 Halaman v2):</b> <a href="https://fireguard-id.streamlit.app/" target="_blank">fireguard-id.streamlit.app</a></p>
      <div class="imgbox"><img src="{_esc(rel('app_p12'))}" alt="3D Deployment Simulator Screenshot"></div>
    </section>

    <section class="slide" data-title="15. Cheat-Sheet Penutup">
      <div class="pill">RINGKASAN EKSEKUTIF · TANYA JAWAB</div>
      <h2>Pegang Jawaban 1-Kalimat untuk 12 Pertanyaan Sidang</h2>
      <p>Lihat panduan lengkap beserta skrip 30 detik &amp; sumber artefak pada file <code>reports/presentation/PRESENTER_CHEATSHEET.md</code> dan speaker notes pada tiap slide PowerPoint <code>FIREGUARD_ID_v3_Presentasi.pptx</code>.</p>
      <div class="card"><ul>
        <li><b>Utama:</b> K-Means k=3 = operasional baseline stabil (ARI 1.000); HDBSCAN = penangkap anomali ekstrem (-1 = 79.1% api); DEC = benchmark representasi laten non-linear.</li>
        <li><b>Kejujuran Ilmiah:</b> Seluruh nilai sintetik berlabel <code>SYNTHETIC_SCENARIO</code>; estimasi waktu berlabel <code>ESTIMATED RESPONSE TIME</code>; tidak ada angka fiktif.</li>
      </ul></div>
    </section>
    """

    full_html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FIREGUARD ID v3 — Presentasi ML</title>
<style>
  :root {{ --navy:#0F172A; --slate:#334155; --fire:#EA580C; --blue:#0369A1; --bg:#F8FAFC; }}
  * {{ box-sizing:border-box; font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  body {{ margin:0; background:#0B1120; color:var(--navy); display:flex; height:100vh; overflow:hidden; }}
  nav {{ width:250px; background:var(--navy); color:#E2E8F0; padding:16px 12px; overflow-y:auto; border-right:2px solid var(--fire); flex-shrink:0; }}
  nav h4 {{ margin:0 0 12px; font-size:13px; letter-spacing:.04em; color:#FDBA74; text-transform:uppercase; }}
  nav button {{ width:100%; text-align:left; background:transparent; color:#CBD5E1; border:0; padding:7px 10px; border-radius:6px; cursor:pointer; font-size:12px; margin-bottom:3px; }}
  nav button:hover {{ background:#1E293B; color:#FFF; }}
  nav button.active {{ background:var(--fire); color:#FFF; font-weight:700; }}
  main {{ flex:1; background:var(--bg); padding:28px 36px; overflow-y:auto; display:flex; flex-direction:column; justify-content:space-between; }}
  .slide {{ display:none; max-width:1180px; margin:0 auto; width:100%; }}
  .slide.active {{ display:block; animation:fade .18s ease-out; }}
  @keyframes fade {{ from {{opacity:.4;transform:translateY(4px)}} to {{opacity:1;transform:none}} }}
  .pill {{ display:inline-block; background:var(--fire); color:#FFF; font-size:11px; font-weight:700; padding:4px 10px; border-radius:999px; letter-spacing:.05em; margin-bottom:8px; }}
  h1 {{ font-size:30px; margin:4px 0 8px; color:var(--navy); }}
  h2 {{ font-size:24px; margin:2px 0 12px; color:var(--navy); border-bottom:2px solid #E2E8F0; padding-bottom:6px; }}
  h3 {{ margin:0 0 8px; font-size:15px; color:var(--navy); }}
  p.lead {{ font-size:15px; color:var(--slate); margin-bottom:18px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:10px; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:10px; }}
  .card {{ background:#FFF; border:1px solid #CBD5E1; border-radius:10px; padding:14px 16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .card.ok {{ border-left:5px solid #16A34A; background:#F0FDF4; }}
  .card.warn {{ border-left:5px solid #D97706; background:#FFFBEB; }}
  .card.bad {{ border-left:5px solid #DC2626; background:#FEF2F2; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:10px 0 14px; }}
  .kpi {{ background:#FFF; border:1px solid #CBD5E1; border-top:4px solid var(--fire); border-radius:10px; padding:12px; }}
  .kpi b {{ display:block; font-size:22px; color:var(--fire); }}
  .kpi span {{ font-size:12px; color:var(--slate); }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:12px; background:#FFF; }}
  th {{ background:var(--navy); color:#FFF; text-align:left; padding:7px 9px; }}
  td {{ padding:6px 9px; border-bottom:1px solid #E2E8F0; color:var(--slate); }}
  tr:nth-child(even) td {{ background:#F8FAFC; }}
  .badge {{ padding:2px 7px; border-radius:4px; font-size:10.5px; font-weight:700; color:#FFF; }}
  .badge.ok {{ background:#16A34A; }} .badge.warn {{ background:#D97706; }} .badge.bad {{ background:#DC2626; }}
  .imgbox {{ background:#FFF; border:1px solid #CBD5E1; border-radius:10px; padding:8px; margin-top:10px; text-align:center; }}
  .imgbox img {{ max-width:100%; max-height:360px; object-fit:contain; }}
  .imgbox.small img {{ max-height:220px; }}
  p.note {{ background:#EFF6FF; border-left:4px solid var(--blue); padding:10px 12px; border-radius:6px; font-size:13px; color:var(--slate); margin-top:10px; }}
  ul {{ margin:0; padding-left:18px; }} li {{ margin-bottom:5px; font-size:13px; line-height:1.4; }}
  .controls {{ max-width:1180px; margin:16px auto 0; width:100%; display:flex; justify-content:space-between; align-items:center; color:#64748B; font-size:12px; border-top:1px solid #E2E8F0; padding-top:10px; }}
  .controls button {{ background:var(--navy); color:#FFF; border:0; padding:6px 14px; border-radius:6px; cursor:pointer; font-weight:600; }}
</style>
</head>
<body>
<nav>
  <h4>FIREGUARD ID v3</h4>
  <div id="navlist"></div>
</nav>
<main>
  <div>{slides_html}</div>
  <div class="controls">
    <span id="counter">Slide 1 / 15</span>
    <div>
      <button onclick="go(cur-1)">&larr; Sebelumnya</button>
      <button onclick="go(cur+1)">Berikutnya &rarr;</button>
    </div>
  </div>
</main>
<script>
const slides=[...document.querySelectorAll('.slide')];
const nav=document.getElementById('navlist');
let cur=0;
slides.forEach((s,i)=>{{
  const b=document.createElement('button');
  b.textContent=s.dataset.title;
  b.onclick=()=>go(i);
  nav.appendChild(b);
}});
function go(i){{
  cur=(i+slides.length)%slides.length;
  slides.forEach((s,idx)=>s.classList.toggle('active',idx===cur));
  [...nav.children].forEach((b,idx)=>b.classList.toggle('active',idx===cur));
  document.getElementById('counter').textContent=`Slide ${{cur+1}} / ${{slides.length}} (Gunakan panah kiri/kanan)`;
}}
document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight')go(cur+1);if(e.key==='ArrowLeft')go(cur-1);}});
go(0);
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_html, encoding="utf-8")
    return out_path


def build_cheatsheet_md(
    ctx: PresentationContext, out_path: Path, pytest_summary: str
) -> Path:
    """Create concise Markdown presenter guide mapping all 12 ML questions to exact repo facts."""
    km_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("K-Means")].iloc[0]
    hdb_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("HDBSCAN")].iloc[0]
    dec_row = ctx.model_comparison_df[ctx.model_comparison_df["model"].str.startswith("DEC")].iloc[0]
    raw_n = ctx.data_quality["quality_audit"]["raw_record_count"]
    clip_n = ctx.data_quality["quality_audit"]["clipped_record_count"]
    imb = ctx.imbalance_summary
    err = ctx.error_summary
    m1 = ctx.m1_summary["default_solution"]

    lines = [
        "# FIREGUARD ID v3 — Panduan Singkat Presenter (12 Poin Checklist ML)\n",
        f"- **Branch:** `prototype-v3`  |  **Verifikasi Pytest Terbaru:** `{pytest_summary}`",
        "- **Live App (v3 - 12 Pages):** https://fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app/",
        "- **Live App (main - 11 Pages):** https://fireguard-id.streamlit.app/\n",
        "---",
        "## Jawaban Padat 12 Poin Pertanyaan\n",
        f"1. **Hasil Analisis (Slide 2 & 9):** {clip_n:,} hotspot Riau membentuk autokorelasi spasial positif signifikan (Moran's `I = 0.2020`). K-Means `k=3` terpilih sebagai baseline utama (`Silhouette = {km_row['silhouette_feature']:.4f}`, `DBI = {km_row['davies_bouldin_feature']:.4f}`, `5-seed ARI = {km_row['multi_seed_mean_ari']:.4f}`, `LOQO ARI = {km_row['spatial_fold_mean_ari']:.4f}`). Cluster kronis C2 (`78` sel = `9.14%`) menampung `62.60%` hotspot (`9,709`). Optimasi MILP 10 markas (M1) menjangkau `{m1['tier1_covered_radius_pct']}%` sel Tier-1 (`38/85`) dalam radius proxy `35 km`.",
        f"2. **Tradeoff (Slide 10):** (a) K-Means `k=3` vs `k>=5` menghindari klaster pecahan `<4%`; (b) HDBSCAN menyeimbangkan noise `22.39%` vs kelonggaran kerapatan di 120 config; (c) DEC `gamma_recon=0.1` mencegah collapse fitur (`gamma=0.0` menaikkan Latent Sil ke `0.9012–0.9101` namun merusak Recon MSE ke `1.281–1.426`); (d) OR Budget Pareto M6 menemukan lutut efisiensi di `35,000M IDR` (`+40.73 pts` vs baseline; `65,000M` mentok di `33.59%` cakupan cepat akibat batas 10 markas).",
        "3. **Demo (Slide 14):** Buka link Streamlit Cloud v3 -> tampilkan Halaman `P04/P06` untuk grafik model -> buka Halaman `P12` untuk mengganti model (`K-Means <-> HDBSCAN <-> DEC`), mengaktifkan Mode A vs Mode B (total demand tetap `362.63`), dan klik peta untuk simulasi penempatan markas interaktif.",
        f"4. **Did Preprocessing? (Slide 4):** **Ya**, 6 tahap terverifikasi: (1) polygon clipping {raw_n:,}->{clip_n:,} (`0` duplikat, `0` null koordinat), (2) agregasi fishnet `0.1°` + normalisasi luas daratan `/km²`, (3) mempertahankan `NaN` struktural pada {imb['n_zero']} sel nol-api, (4) blokir `18` kolom anti-leakage (`confidence`, `active_months_count r=0.974`, target, koordinat), (5) fit scaler hanya pada training fold saat LOQO CV, dan (6) uji ablasi 4D vs 11D (`Sil 0.5442 -> 0.2219`).",
        f"5. **Jumlah Data (Slide 3):** `{raw_n:,}` deteksi VIIRS Indonesia -> `{clip_n:,}` clipped Riau (`1,257` hari aktif dari `1,826` hari, 2021–2025) -> `{imb['n_cells']}` sel grid `0.1°` (`{imb['n_active']}` aktif, `{imb['n_zero']}` nol deteksi) di wilayah `89,874.50 km²`, didukung 10 sumber data (`SRC-01..05, 07` `AVAILABLE`, `SRC-06/08/09` `PARTIAL`, `SRC-10` `SYNTHETIC`).",
        "6. **Table Features (Slide 5):** Matriks latih model (`853 x 4`): `hotspot_density_km2` (`titik/km²`), `fire_days` (`hari`), `active_years_count` (`tahun`), dan `frp_total_density_mw_km2` (`MW/km²`), ditambah 8 fitur analitik pasca-klaster & 7 metadata QA (tidak masuk training).",
        "7. **Data Transformasi (Slide 6):** `log1p` diterapkan hanya pada 3 fitur right-skewed (`fire_days` skew turun `12.19 -> 0.53`, `hotspot_density` `6.66 -> 3.33`, `frp_density` `6.17 -> 2.30`), sedangkan `active_years_count` (`0..5`, skew `0.35`) tetap linear agar tidak mendistorsi skala diskrit sebelum seluruh 4 fitur distandarisasi dengan `StandardScaler`.",
        "8. **Exploratory Data (Slide 7):** Tren tahunan meningkat (`2021=3,081`, `2022=1,715`, `2023=3,308`, `2024=3,402`, puncak `2025=4,004`); musim kering bimodal (`Feb–Mar` & `Jul–Sep`, puncak bulan `7`); QA confidence `95.0%` nominal, `2.6%` low, `2.3%` high; Global Moran's `I = 0.2020` membuktikan ketidacak-spasialan hotspot.",
        f"9. **Data Imbalance (Slide 8):** Terjadi ketimpangan alami pada 4 lapis: zero-inflation (`{imb['zero_pct']}%` sel tanpa api), Pareto K-Means C2 (`9.14%` sel = `62.60%` api), noise HDBSCAN `-1` (`{imb['hdbscan_noise_cells']}` sel = `{imb['hdbscan_noise_hotspot_pct']}%` api!), dan sebaran blok/tier (`SE=293..SW=129`, `Tier1=85..Tier4=427`). Tidak di-SMOTE karena klastering anomali menjaga distribusi fisik via `log1p` & gate proporsi klaster.",
        f"10. **Kelemahan Tiap Model (Slide 11):** K-Means berasumsi bola euklides sehingga zona ekstrem terkompresi; HDBSCAN memasukkan `{imb['hdbscan_noise_hotspot_pct']}%` hotspot ke label `-1` (sangat berbahaya jika operator keliru menyebut `-1 = aman`) dan Silhouette `0.6433` hanya dihitung pada `662` sel non-noise; DEC tidak stabil antar-seed (`mean ARI {dec_row['multi_seed_mean_ari']:.4f}`), lambat (`{dec_row['training_time_seconds']:.2f}s`), dan `feature Silhouette ({dec_row['silhouette_feature']:.4f})` kalah dari K-Means (`{km_row['silhouette_feature']:.4f}`).",
        f"11. **Siap Implementasi? Bisa Dipercaya? (Slide 13):** **Siap & terpercaya untuk Exploratory Decision Support** (`{pytest_summary}`, `18/20` acceptance v3 PASSED, deterministic `seed=42`, solver eksak HiGHS Optimal). **Belum siap untuk pengadaan anggaran / dispatch lapangan nyata** sebelum inventaris `SRC-10` BPBD asli dan routing jaringan jalan menggantikan asumsi `SYNTHETIC_SCENARIO` & proxy `Haversine x 1.35 / 45 km/jam`.",
        f"12. **Lebih Sering Salah Dimana? (Slide 12):** Ketidaksepakatan K-Means vs DEC terjadi pada **`{err['n_divergent']}/{err['n_total']}` sel (`{err['divergent_pct']}%`)** — dominan `90/108` (`83.3%`) di perbatasan **Moderate <-> High**, di mana K-Means margin turun ke `{err['div_mean_km_margin']}` (vs `{err['agree_mean_km_margin']}`) dan DEC confidence turun ke `{err['div_mean_dec_conf']}`. Secara wilayah paling sering ragu di kuadran **`NW` ({err['div_by_block'].get('NW',0)})** dan **`SE` ({err['div_by_block'].get('SE',0)})**, serta transfer spasial DEC paling turun di **`SW` (`ARI 0.7723`)**.\n",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
