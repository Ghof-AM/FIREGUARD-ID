# FIREGUARD ID v3 — Independent Model Evaluation Report

**Generated:** 2026-12-10T04:16:42.622427+00:00  
**Verification:** Executed independently on saved `artifacts/` (`24` SHA-256 verified files; `853` Riau cells).

## 1. Fair Cross-Model Metric Comparison
| Model | Space | Scope | Coverage % | Clusters | Silhouette | DBI | CHI | Multi-Seed/Subsample ARI | Spatial Fold Mean ARI |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **K-Means** | Feature 4D | Full 853/853 | 100.0% | 3 | 0.544178 | 0.714354 | 1261.7152 | 1.0 | 0.9725 |
| **HDBSCAN** | Feature 4D | Non-Noise 662/853 | 77.61% | 8 | 0.643293* | 0.882913* | 1656.8603* | 0.971355 | 0.9498 |
| **IDEC** | Feature 4D | Full 853/853 | 100.0% | 3 | 0.48023 | 0.847784 | 969.6474 | 0.721743 | 0.6569 |
| **IDEC** | Latent 4D (`z`) | Compressed 853/853 | 100.0% | 3 | 0.879206** | 0.203569** | 14934.6338** | - | - |

> `*` Dihitung khusus pada 662 sel non-noise (`191` sel noise `-1` dikecualikan — **tidak setara** dibandingkan langsung terhadap model cakupan penuh).  
> `**` Dihitung pada ruang laten terkompresi oleh KL divergence, bukan ruang fitur asli (`recon_mse = 0.019065`).

## 2. Domain Plausibility & Structural Insights
- **Keselarasan Post-Hoc K-Means vs IDEC:** Kesesuaian tier densitas antar-model mencapai **87.34%** (`K-Means vs IDEC ARI = 0.770002`).
- **Makna Ilmiah Noise `-1` pada HDBSCAN:** `191` sel bertanda noise `-1` (22.39% sel Riau) menampung **79.06%** total deteksi hotspot historis! Noise mencerminkan koridor kebakaran episodik-ekstrem yang heterogen kepadatannya, **bukan risiko rendah**.
- **Regularisasi IDEC (`gamma_recon = 0.1`):** Membuktikan menjaga kesalahan rekonstruksi tetap rendah (`0.019065`) dibandingkan pure DEC (`gamma_recon = 0.0` yang melonjak akibat *feature drift*).

## 3. Why These Models Are Used in FIREGUARD ID Streamlit
Ketiga model dipertahankan bukan secara redundan, melainkan masing-masing melayani fungsi ilmiah dan antarmuka spesifik pada aplikasi FIREGUARD ID (`p01`–`p12`) sesuai kontrak `src/deployment/model_adapter.py`:

1. **K-Means (`k=3`) — Primary Operational Baseline (`Score = 0.9139`)**
   - **Research Role:** Baseline partisi cepat berjangkauan penuh (100% seluruh `853` sel Riau).
   - **Evidence & Metrics:** Feature Silhouette `0.544178`, DBI terendah `0.714354`, Multi-seed ARI `1.0`, Spatial Fold ARI `0.9725`.
   - **Strengths & Weaknesses:** Reproduktif sempurna, inferensi `0.365 ms`, centroid dapat di-inverse ke unit domain asli; kelemahan utamanya mengasumsikan klaster sferis Voronoi.
   - **Operational Function & Streamlit Integration:** Menyediakan label klaster default yang stabil di P04–P08 serta mode utama simulator 3D P12 agar seluruh 853 sel menerima bobot demand/coverage tanpa lubang spasial.

2. **HDBSCAN (`min_cluster_size=15, min_samples=10, eom`) — Secondary Diagnostic Density Model (`Score = 0.736`)**
   - **Research Role:** Pendeteksi rezim densitas tak-beraturan dan anomali transisi.
   - **Evidence & Metrics:** Mengidentifikasi `8` klaster inti padat (`Silhouette non-noise = 0.643293`) dan mengisolasi `191` sel transisi berintensitas tinggi (`79.06%` hotspot).
   - **Strengths & Weaknesses:** Mengisolasi sel nol-deteksi seragam (`249` sel identik) dan koridor outlier; kelemahan utamanya meninggalkan 22,4% wilayah sebagai `-1` dan butuh proyeksi aproksimasi untuk sampel baru.
   - **Operational Function & Streamlit Integration:** Pada P12 `model_adapter.py`, memaksa pengguna memilih secara eksplisit kebijakan noise (`include_as_demand`, `exclude_noise`, atau `evaluate_separately`) sehingga hotspot pada sel `-1` tidak pernah tersembunyi diam-diam.

3. **IDEC / DEC (`k=3, latent_dim=4, gamma_recon=0.1`) — Deep Representation Benchmark (`Score = 0.7429`)**
   - **Research Role:** Pembanding non-linear berbasis *Symmetric Autoencoder* (`1.524` parameter) dengan penugasan probabilistik *Student-t*.
   - **Evidence & Metrics:** Latent Silhouette `0.879206`, Feature Silhouette `0.48023`, konvergensi stabil dengan `recon_mse = 0.019065`, kesesuaian spasial kuadran `0.6569`.
   - **Strengths & Weaknesses:** Menyediakan probabilitas lunak terkalibrasi dan representasi laten kontinu; kelemahan utamanya stabilitas antar-seed lebih rendah (`ARI = 0.721743`) dan sensitivitas terhadap rotasi inisialisasi.
   - **Operational Function & Streamlit Integration:** Menggerakkan visualisasi confidence lunak di P04–P06 serta menyediakan skenario alternatif berbasis manifold non-linear pada P12 dengan pemeringkatan aktivitas *post-hoc*.

## 4. Batasan Evaluasi
- Bobot pada `model_selection_matrix.csv` adalah rancangan kerangka evaluasi yang dapat disesuaikan jika kebijakan prioritas BPBD berubah.
- Evaluasi kesiapan P12/M1–M6 mengacu pada kontrak parameter operasional sintetis (`SRC-10: SYNTHETIC_SCENARIO`) dan waktu tempuh proxy geodesik-detour.
