# FIREGUARD ID v3 — Google Colab Pipeline Reconnaissance Report

**Status:** VERIFIED (Local Repository Audit on Branch `prototype-v3`)  
**Repository:** `https://github.com/Ghof-AM/FIREGUARD-ID` (`prototype-v3`, commit `ab4c2ac`)  
**Tanggal Audit:** 2026-12-10  
**Tujuan:** Audit menyeluruh arsitektur penelitian, dataset aktual, spesifikasi fitur, implementasi model (K-Means, HDBSCAN, DEC/IDEC), hyperparameter, hasil eksperimen, dependensi Colab, kontrak Streamlit, serta risiko metodologis sebelum menyusun notebook fungsional di `notebooks/colab/`.

---

## 1. Struktur Penelitian & Arsitektur L–M–O–P + Decision Support

FIREGUARD ID v3 memisahkan secara tegas tiga lapisan utama agar integritas ilmiah tetap terjaga tanpa kebocoran target keputusan ke dalam pelatihan model unsupervised:

1. **Lapisan ML Unsupervised Clustering (`L -> M -> O -> P`):**
   - **L (Learning Problem & Data):** Deteksi pola spasio-temporal hotspot NOAA-20 VIIRS (2021–2025, `1.826` hari) di wilayah administratif Provinsi Riau (GADM 4.1 `IDN.24_1`) pada grid fishnet `0.1° × 0.1°` (`853` sel berpotongan, proyeksi luas geodesik authalik WGS84).
   - **M (Model Design):** Tiga paradigma clustering berbeda pada matriks baseline terstandarisasi `853 × 4` (`v2.0.0-baseline`):
     - **K-Means (`k=3`)** — *Primary Operational Baseline* (partisi 100% seluruh 853 sel).
     - **HDBSCAN (`min_cluster_size=15, min_samples=10, eom`)** — *Secondary Density & Anomaly Diagnostic Model* (mengidentifikasi 8 klaster padat + 191 sel *noise* `-1`).
     - **DEC / IDEC (`k=3, latent_dim=4, gamma_recon=0.1`)** — *Deep Representation Benchmark* berbasis *Symmetric Autoencoder* (`4 -> 32 -> 16 -> 4 -> 16 -> 32 -> 4`).
   - **O (Hyperparameter Optimization):** Pencarian terstruktur untuk `k=2..8` (K-Means, 7 kandidat), grid 120 konfigurasi (HDBSCAN, 76 lolos *hard gate*), serta studi ablasi `gamma_recon` + variasi *learning rate* / *batch size* + `k=3,4,5` (DEC/IDEC).
   - **P (Predict / Evaluate):** Evaluasi adil lintas populasi (`Full 853` vs `Non-noise 662` vs `Feature Space` vs `Latent Space`), stabilitas multi-seed, koherensi spasial Queen-adjacency, dan generalisasi spasial *Leave-One-Quadrant-Out* (`NE`, `NW`, `SE`, `SW`).
2. **Lapisan Interpretasi & Dukungan Keputusan (`src/vulnerability/`, `src/prioritization/`, `src/optimization/`):**
   - **Vulnerability & Prioritization:** Interpretasi *post-hoc* profil klaster (tanpa pernah mengasumsikan `cluster_id` sebagai urutan risiko), menghasilkan `vulnerability_score` dan `priority_score` (Tier 1–4) di `data/processed/riau_spatial_priorities.parquet`.
   - **Operations Research (M1–M6):** Optimasi lokasi markas, kapasitas, armada, personel, komunikasi, dan anggaran menggunakan skenario operasional sintetis (`SRC-10`: `SYNTHETIC`).
3. **Lapisan Aplikasi Streamlit 12 Halaman (`src/application/pages/p01..p12`):**
   - P01–P11 memvisualisasikan seluruh artefak riset; **P12 (`p12_3d_deployment_simulator.py`)** menyambungkan ketiganya ke simulator penempatan markas 3D interaktif via `src/deployment/`.

---

## 2. Inventarisasi Dataset Aktual & Status Akuisisi (`SRC-01` s.d. `SRC-10`)

Audit berdasarkan `config/data_sources.yaml`, `reports/data_acquisition/v2_source_status.csv`, serta inspeksi disk langsung:

| Source ID | Dataset | Provider & Endpoint | Auth | Periode / Resolusi | Status Aktual | Lokasi Artefak Lokal | Keterbatasan Kritis |
|---|---|---|---|---|---|---|---|
| **SRC-01** | NASA FIRMS VIIRS NOAA-20 (JPSS-1) | `firms.modaps.eosdis.nasa.gov/country/` | Tidak perlu untuk arsip CSV tahunan (hanya live REST API butuh `FIRMS_MAP_KEY`) | 2021–2025 (375 m nadir) | **AVAILABLE** | `data/raw/viirs-jpss1_2021..2025_Indonesia.csv`, `data/processed/firms_viirs_riau_polygon_clipped.parquet` (`15.510` baris Riau dari `595.676` Indonesia) | Anomali termal $\neq$ jumlah kejadian api unik; oklusi awan/kanopi; dipisah ketat dari S-NPP (`SRC-03`). |
| **SRC-02** | GADM 4.1 Indonesia Level-1 (Riau) | `gadm.org/download_country.html` (`IDN.24_1`) | None | Statis v4.1 (73 bagian, 1 interior hole) | **AVAILABLE** | `data/raw/gadm41_IDN_1.json/gadm41_IDN_1.json`, `data/processed/riau_boundary.geojson` (`89.874,50 km²`) | Batas akademik, bukan demarkasi hukum resmi BIG/Kemendagri. |
| **SRC-03** | NASA FIRMS VIIRS S-NPP (2021–2025 Overlap) | `firms.modaps.eosdis.nasa.gov/api/area/csv/` | `FIRMS_MAP_KEY` | 2021–2025 (375 m -> 0.1°) | **AVAILABLE** | `data/external/riau_viirs_snpp_riau_clipped.parquet`, `data/external/riau_viirs_snpp_grid_features.parquet` (`14.531` deteksi) | Validasi lintas-sensor sekunder; `262` sel nol mempertahankan `NaN` FRP; dipisah dari fitur pelatihan utama. |
| **SRC-04** | Open-Meteo ECMWF IFS + ERA5-Land CDS Audit | `archive-api.open-meteo.com/v1/archive` | Open-Meteo: None; CDS: `CDS_API_KEY` | 2021–2025 (~9 km / 26 anchor points) | **AVAILABLE** | `data/external/riau_era5_openmeteo_2021_2025.parquet` (`47.476` baris) | Resolusi point anchor `0.75°` pada ECMWF IFS open-archive; hanya digunakan di skema konteks/extended. |
| **SRC-05** | UCSB CHIRPS v3.0 Monthly Precipitation | `data.chc.ucsb.edu/products/CHIRPS/v3.0/...` | None | `0.05°` -> `0.1°` grid (`853` baris) | **AVAILABLE** | `data/external/riau_chirps_grid.parquet`, GeoTIFF di `data/external/chirps/` | Missingness pesisir (`0,47%`, 4 sel sliver pantai = `NaN`). |
| **SRC-06** | MODIS MOD13Q1 (NDVI) & MCD12Q1 (IGBP) | ORNL TESViS (`modis.ornl.gov/rst/api/v1/`) | None (TLS verify=True) | 250 m / 500 m -> `0.1°` (`853` baris) | **PARTIAL** | `data/external/riau_modis_vegetation_landcover_grid.parquet` | Missingness `0,70%` (6 sel NDVI nol/masked); tidak masuk fitur baseline utama. |
| **SRC-07** | Copernicus DEM GLO-90 | AWS Open Data (`copernicus-dem-90m.s3.amazonaws.com`) | None | 3 arc-sec (~90 m) -> `0.1°` (`853` baris) | **AVAILABLE** | `data/external/riau_copernicus_dem_glo90_zonal.parquet`, `riau_copernicus_dem_90m.parquet` | Dipakai untuk konteks topografi / P12, **bukan** sumber kelayakan konstruksi lapangan. |
| **SRC-08** | Gambut KHG & FEG Indonesia (BIG Satu Peta) | ArcGIS REST `kspservices.big.go.id/satupeta/...` | None | 1:50.000 vektor -> `0.1°` | **PARTIAL** | `data/external/riau_peatland_khg_grid.parquet` (`853` baris) | Agregasi poligon vektor 1:50.000 bersifat parsial terhadap batas mikrogambut. |
| **SRC-09** | OpenStreetMap Jalan & Pos Pemadam | Overpass API (`maps.mail.ru/...`) | None | Vektor POI & Way -> `0.1°` | **PARTIAL** | `data/external/riau_osm_roads_grid.parquet`, `data/external/riau_osm_fire_stations.parquet` | Bias kelengkapan crowd-sourced antar-kabupaten; bukan inventaris fasilitas resmi BPBD. |
| **SRC-10** | Inventaris Markas & Armada BPBD/Manggala Agni | `config/optimization.yaml` / Portal publik | MOU Agensi | 12 titik kantor kab/kota (bukan aset lapangan) | **SYNTHETIC** | `data/external/infrastructure/riau_infrastructure_audit.json` (`100%` missing aset) | **WAJIB diberi label eksplisit `SYNTHETIC_SCENARIO`**. Nol data armada/kru/CAPEX resmi dari 14 portal yang diaudit. |

### Strategi Akuisisi Notebook Colab (`notebooks/colab/01_FIREGUARD_RESEARCH_PIPELINE.ipynb`)
- **Mode `full`:** Melakukan unduhan terautentikasi/publik (dengan retry/backoff, verifikasi HTTP status, SHA-256, tanpa mengulang download file yang sudah valid). Khusus NASA FIRMS NOAA-20 (`SRC-01`), notebook **tidak meminta API key** untuk arsip CSV tahunan dan membedakannya secara eksplisit dari S-NPP REST API (`SRC-03`) yang membutuhkan secret `FIRMS_MAP_KEY` melalui `google.colab.userdata` atau environment variable `.env`.
- **Mode `resume`:** Memuat checkpoint tahapan yang sudah selesai dan memvalidasi hash serta skemanya.
- **Mode `offline_cached`:** Menggunakan dataset terverifikasi yang sudah ada di repository / Google Drive cache tanpa panggilan jaringan eksternal, namun tetap menjalankan seluruh komputasi pemrosesan, rekayasa fitur, validasi spasial, tuning, pelatihan, dan ekspor ke `artifacts/`.

---

## 3. Spesifikasi Data, Geospasial, & Rekayasa Fitur

- **Grid Spasial (`src/geospatial/geometry.py`):**
  - Fishnet beresolusi `0.1° × 0.1°` dengan aturan interseksi polygon Riau GADM `IDN.24_1` menghasilkan tepat **`853` sel grid** (`GRID_0000` s.d. `GRID_0852`).
  - Perhitungan luas menggunakan proyeksi authalik equal-area berbasis ellipsoid WGS84 (`_WGS84_A = 6378137.0`, `_WGS84_F = 1 / 298.257223563`) murni di Shapely + NumPy (tanpa ketergantungan C-extension `pyproj`).
  - Jarak antar titik menggunakan Haversine (`R = 6371.0088 km`).
- **Dataset Analitik Terproses (`data/processed/riau_grid_analytical.parquet`, `853 × 36`):**
  - Total deteksi terklip 2021–2025: **`15.510`** (`2021: 3.081`, `2022: 1.715`, `2023: 3.308`, `2024: 3.402`, `2025: 4.004`).
  - Sel tanpa deteksi (*zero-detection*): **`249 / 853` (`29,19%`)**. Kolom rasio kondisional (`dry_season_share`, `night_detection_share`, `high_conf_share`, `mean_frp_mw`, `max_frp_mw`, `frp_p90_mw`) **wajib tetap bernilai `NaN` secara struktural** untuk ke-249 sel tersebut dan **tidak boleh** diisi `0`.
  - Global Moran's I pada `log1p(hotspot_density_km2)` (Queen adjacency): **`0,2020`**.
  - Partisi kuadran spasial (`spatial_block` berbasis median `center_lat` & `center_lon`): `NE`, `NW`, `SE`, `SW` menghasilkan 4 fold *Leave-One-Quadrant-Out*:
    - `NE`: train `703`, test `150`
    - `NW`: train `572`, test `281`
    - `SE`: train `560`, test `293`
    - `SW`: train `724`, test `129`
- **Kontrak Transformasi Fitur Baseline (`config/features_baseline.yaml`, `schema_version: 2.0.0-baseline`):**
  1. `hotspot_density_km2` -> **`np.log1p`** -> `StandardScaler` -> `hotspot_density_km2_scaled` (`mean_ = 0.126296`, `scale_ = 0.238535`)
  2. `fire_days` -> **`np.log1p`** -> `StandardScaler` -> `fire_days_scaled` (`mean_ = 1.389917`, `scale_ = 1.208117`)
  3. `active_years_count` -> **TIDAK di-`log1p` (linear `[0..5]`)** -> `StandardScaler` -> `active_years_count_scaled` (`mean_ = 2.016413`, `scale_ = 1.769141`)
  4. `frp_total_density_mw_km2` -> **`np.log1p`** -> `StandardScaler` -> `frp_total_density_mw_km2_scaled` (`mean_ = 0.394339`, `scale_ = 0.638653`)
  - **Kontrol Anti-Leakage:** `scaler_fit_df` wajib di-fit *hanya* pada training fold saat *spatial cross-validation*, kemudian diterapkan pada test fold. Sebanyak 18 fitur terlarang (`confidence`, `vulnerability_score`, `priority_score`, koordinat mentah, dll.) dikecualikan dari matriks klastering.
  - **Eksperimen Pembanding (`v2.1.0-extended`, `11` fitur):** Menambah 7 fitur lingkungan (`dem_glo90_mean_m`, `dem_glo90_std_m`, `era5_dry_t2m_mean_c`, `era5_dry_soil_moisture_mean`, `era5_annual_precip_mm`, `mcd12q1_forest_share`, `mcd12q1_shrub_savanna_share`). Terbukti menurunkan Silhouette K-Means dari `0,5442` ke `0,2219` dan menaikkan *noise* HDBSCAN menjadi `75,15%`, sehingga skema baseline 4 fitur dipertahankan sebagai standar otoritatif.

---

## 4. Spesifikasi Model, Hyperparameter & Hasil Eksperimen Terverifikasi

### A. K-Means (`src/models/kmeans_model.py`, `reports/clustering/kmeans_experiments.json`)
- **Konfigurasi Eksperimen (`random_seed=42`, `n_init=30`, `max_iter=500`, `k_candidates=[2..8]`):**
  - Seleksi multi-kriteria dengan syarat batas keseimbangan `min_cluster_share >= 0.05` (k=5..8 gugur keseimbangan).
  - **Kandidat Terpilih (`k=3`, `EXP-KM-BASE-K3`):**
    - `inertia_wcss = 859.7184` | `Silhouette = 0.544178` | `DBI = 0.714354` | `CHI = 1261.715`
    - Ukuran klaster: `{0: 329, 1: 446, 2: 78}` (`min_share = 0.091442`)
    - `multi_seed_stability (5 seeds: [42, 101, 202, 303, 404])`: `mean_ari = 1.0000`, `min_ari = 1.0000`
    - `spatial_coherence`: `coherence_lift = 1.288` (`6.388` pasangan Queen)
    - `spatial_generalization (4 folds)`: `mean_transfer_ari = 0.972507`, `min_transfer_ari = 0.929049`, `mean_test_silhouette = 0.537214` (gap `mean_kmeans_gap = -0.0062`)
    - Distribusi hotspot (`cluster_profiles.csv`): Klaster `1` (`446` sel, `52,29%`) = `470` hotspot (`3,03%`); Klaster `0` (`329` sel, `38,57%`) = `5.331` hotspot (`34,37%`); Klaster `2` (`78` sel, `9,14%`) = `9.709` hotspot (`62,60%`, mean density `1,2520`).

### B. HDBSCAN (`src/models/hdbscan_model.py`, `reports/clustering/hdbscan_experiments.json`)
- **Implementasi:** Menggunakan `sklearn.cluster.HDBSCAN` bawaan `scikit-learn >= 1.3.0` (tidak membutuhkan paket eksternal Cython `hdbscan`) + rekonstruksi *condensed tree* & proyeksi konservatif berbatas radius kuantum ke-95 untuk validasi test fold.
- **Ruang Pencarian:** `120` konfigurasi (`min_cluster_size=[10,15,20,30,40]`, `min_samples=[3,5,10,15]`, `method=[eom,leaf]`, `epsilon=[0.0,0.25,0.5]`, `metric=euclidean`), `76` kandidat lolos *hard gate* (`3 <= k <= 10`, `min_share >= 0.03`, `0 < noise_ratio <= 0.25`).
- **Kandidat Terpilih (`min_cluster_size=15, min_samples=10, eom, eps=0.0`, `EXP-HDB-BASE-15-10`):**
  - Cakupan evaluasi metrik internal: **`662 / 853`** sel non-noise (`191` sel *noise* `-1` = `22,39%`). **Dilarang membandingkan Silhouette non-noise langsung secara setara dengan model cakupan penuh.**
  - `n_clusters = 8` | `Silhouette (non-noise) = 0.643293` | `DBI = 0.882913` | `CHI = 1656.8601`
  - `subsample_stability (80%, 5 seeds)`: `mean_ari_vs_full = 0.971355`
  - `spatial_fold_stability (4 folds train ARI vs full)`: `mean_ari_vs_full = 0.949771` (`min = 0.912508`)
  - **Signifikansi Domain Noise (`-1`):** Ke-191 sel noise menghimpun **`12.262 / 15.510` hotspot (`79,06%`)** dengan rerata densitas `0,6496 deteksi/km²`! Artinya noise merepresentasikan zona transisi/episodik-ekstrem yang terlalu heterogen kepadatannya untuk disatukan ke satu inti densitas homogen, **bukan risiko rendah**.

### C. DEC / IDEC (`src/models/dec_model.py`, `reports/clustering/dec_experiments.json`)
- **Arsitektur Aktual (`SymmetricAutoencoder` + `DECModel`, PyTorch):**
  - Encoder: `Linear(4, 32) -> ReLU -> Linear(32, 16) -> ReLU -> Linear(16, 4)` (aktivasi laten: Linear, inisialisasi `xavier_uniform_`, bias nol, tanpa Dropout/LayerNorm).
  - Decoder: `Linear(4, 16) -> ReLU -> Linear(16, 32) -> ReLU -> Linear(32, 4)`.
  - Total parameter (`k=3`): **`1.524`** (`encoder=756`, `decoder=756`, `cluster_centers=12`).
  - *Joint Objective (IDEC)*: `L = KL(P || Q) + gamma_recon * MSE(X, X_recon)`, Student-t `alpha=1.0`, `pretrain_epochs=120` (`lr=1e-3`), `finetune_max_iter=300` (`lr=5e-4`, `batch_size=64`, `update_interval=10`, `tol=1e-3`, `gamma_recon=0.1`).
- **Kandidat Terpilih (`k=3`, `EXP-DEC-BASE-K3`):**
  - Feature-space (`853` sel): `Silhouette = 0.480230`, `DBI = 0.847784`, `CHI = 969.6476`.
  - Latent-space (`z`, `853` sel): `Silhouette = 0.877686`, `DBI = 0.206765`, `CHI = 14646.8369`. *(Wajib dilaporkan terpisah; naiknya Silhouette laten akibat kompresi KL bukan jaminan pemisahan ruang fitur asli lebih baik!)*
  - Konvergensi: `200` epoch, `final_kl_loss = 0.047777`, `final_recon_mse = 0.019528`.
  - `multi_seed_stability`: `mean_ari = 0.687657` (`min_ari = 0.445143`).
  - `spatial_block_generalization`: `mean_test_ari_vs_full = 0.880687`, `mean_test_silhouette = 0.496729` (gap `-0.0135`).
  - **Studi Ablasi `gamma_recon` (`0.00` vs `0.10`):** Dengan `gamma_recon=0.0` (DEC murni tanpa regularisasi rekonstruksi), Silhouette laten naik ke `0.901181` namun `recon_mse` melonjak `~65×` dari `0.019528` menjadi `1.281202` (*representation drift*). IDEC (`gamma_recon=0.1`) menjaga kesetiaan rekonstruksi ruang fitur.
  - **Perbandingan Antar-Model (`model_comparison_v2.json`):** `K-Means vs DEC ARI = 0.770002`, `concordance post-hoc tier K-Means vs DEC = 87,34%` (`108` sel divergen).

---

## 5. Perbedaan Implementasi OOP vs Kebutuhan Google Colab Notebook

| Aspek | Implementasi OOP Produksi (`src/*`) | Kebutuhan Notebook Colab Fungsional (`notebooks/colab/*`) |
|---|---|---|
| **Struktur Kode** | Modul & fungsi ber-state dalam package `src.*`, bergantung `load_yaml("config/...")`, `resolve_path`, logger internal. | Fungsi Python datar per tahap (`load_config()`, `acquire_viirs_data()`, `train_kmeans()`, dll.), tanpa ketergantungan impor `src.*`, mudah dibaca linear dari cell 00 hingga 16. |
| **Jalur File** | Relatif dari repo root lokal (`data/`, `outputs/models/`, `reports/`). | Portabel lintas Linux Colab & Windows (`pathlib.Path`), mendukung Google Drive mount opsional (`/content/drive/...`), seluruh hasil ditulis ke direktori terisolasi `artifacts/` & `reports/colab/evaluation/`. |
| **Re-eksekusi & Crash Recovery** | Menjalankan ulang keseluruhan skrip CLI per fase. | Mekanisme **checkpoint manifest** per tahap (`artifacts/checkpoints/`) + mode eksekusi eksplisit (`full`, `resume`, `offline_cached`). |
| **Pemisahan Training vs Evaluasi** | Beberapa metrik stabilitas/fold dihitung langsung selama skrip training model. | **Pemisahan ketat:** Notebook 01 mengekspor model, prediksi, metrik awal & manifest ke `artifacts/`; Notebook 02 memulai dari kernel bersih tanpa berbagi variabel runtime dan **hanya membaca `artifacts/`** untuk audit independen. |
| **Proteksi Produksi** | Menulis langsung ke `outputs/models/` & `reports/clustering/`. | **Zero mutation** terhadap file produksi (`data/processed/`, `outputs/models/`, `reports/clustering/`); kompatibilitas ke Streamlit dibuktikan lewat *adapter exporter & parity check*. |

---

## 6. Kebutuhan Dependensi & Lingkungan Eksekusi Colab

- Daftar referensi di `requirements-colab.txt`:
  - `pandas>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.11.0`, `scikit-learn>=1.3.0` (**wajib `>=1.3.0`** agar `sklearn.cluster.HDBSCAN` tersedia tanpa kompilasi C++ paket terpisah), `shapely>=2.0.0`, `pyarrow>=14.0.0`, `pyyaml>=6.0.0`, `joblib>=1.3.0`, `matplotlib>=3.7.0`, `seaborn>=0.13.0`, `requests>=2.31.0`, `python-dotenv>=1.0.0`, `nbformat>=5.9.0`, `nbclient>=0.10.0`.
- Lingkungan lokal teraudit (2026-12-10): Python `3.10.x`, `torch 2.5.1+cu121` (`CUDA NVIDIA GeForce RTX 4050 Laptop GPU` tersedia, CPU fallback didukung penuh), `scikit-learn 1.7.2`, `98` pytest tests terdeteksi di repo.
- **Catatan Colab Cloud Runtime:** Eksekusi pada runtime cloud Google Colab jarak jauh belum dapat dijalankan langsung dari mesin lokal dan akan dilaporkan berstatus **`NOT_VERIFIED`** dalam laporan validasi bersama panduan pengujian Colab langkah demi langkah.

---

## 7. Risiko Metodologis & Rencana Mitigasi

1. **Ketidakseimbangan Cakupan pada Perbandingan Metrik (HDBSCAN `-1` vs K-Means/DEC):**
   - *Mitigasi:* Setiap tabel perbandingan dan grafik wajib menyertakan kolom `Evaluation Scope`, `n_valid_clustered`, `n_noise`, serta `Coverage (%)` secara eksplisit.
2. **Ilusi Metrik Ruang Laten pada DEC/IDEC:**
   - *Mitigasi:* Memisahkan kolom `Silhouette (Feature Space)` vs `Silhouette (Latent Space)` dan melampirkan skor MSE rekonstruksi untuk mendeteksi distorsi manifold.
3. **Salah Transformasi pada `active_years_count`:**
   - *Mitigasi:* Menguji eksak kecocokan `mean_` dan `scale_` scaler hasil Notebook 01 terhadap kontrak `config/features_baseline.yaml` (`log1p` hanya 3 dari 4 fitur).
4. **Kebocoran Spasial saat Fold Validation:**
   - *Mitigasi:* Di dalam loop 4 fold Leave-One-Quadrant-Out, `StandardScaler` hanya boleh di-`fit()` pada sel training kuadran lalu di-`transform()` ke sel kuadran uji.
5. **Klaim Operasional atas Data Sintetis (`SRC-10`) & Keterbatasan Jarak Proxy:**
   - *Mitigasi:* Membatasi klaim kelayakan operasional sesuai kontrak Streamlit P12 (`SYNTHETIC_SCENARIO` pada anggaran/kapasitas dan jarak proxy Haversine/detour), bukan data aset lapangan terverifikasi.

---

## 8. Rencana Implementasi Terurut

1. Dokumentasikan kontrak lengkap Streamlit di `reports/colab/STREAMLIT_MODEL_INTEGRATION_CONTRACT.md` (Part E).
2. Bangun `notebooks/colab/01_FIREGUARD_RESEARCH_PIPELINE.ipynb` (Bagian `00` s.d. `16`, murni fungsional, 3 mode eksekusi, ekspor penuh `artifacts/` + `artifacts/model_artifact_manifest.json`).
3. Jalankan Notebook 01 secara *end-to-end* di kernel bersih dan verifikasi konsistensi artefak serta kecocokan adapter Streamlit.
4. Bangun `notebooks/colab/02_FIREGUARD_MODEL_EVALUATION.ipynb` (evaluator independen membaca `artifacts/`, merumuskan matriks seleksi berdasar bobot eksplisit, menjawab justification Streamlit, dan mengekspor seluruh berkas ke `reports/colab/evaluation/`).
5. Jalankan Notebook 02, inspeksi seluruh grafik hasil, uji seluruh skenario uji (CPU fallback, resume checkpoint, API tidak tersedia, data hilang, dan suite `pytest` eksisting), lalu susun `reports/colab/COLAB_EXECUTION_AND_VALIDATION_REPORT.md`.
