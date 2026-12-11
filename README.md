# FIREGUARD ID v3 — Forest & Land Fire Intelligence, Response, and 3D Strategic Deployment Simulator

> **Sistem Pendukung Keputusan Spasial Berbasis *Unsupervised Machine Learning* (`K-Means`, `HDBSCAN`, `DEC`), Optimasi Riset Operasi (`MCLP / MILP HiGHS`), dan Simulator Penempatan Markas 3D Interaktif (*MapLibre GL + deck.gl*) untuk Karakterisasi serta Mitigasi Kerentanan Kebakaran Hutan dan Lahan (*Karhutla*) di Provinsi Riau, Indonesia.**


[![Pytest](https://img.shields.io/badge/pytest-98%20passed%20%7C%200%20failed-16a34a.svg)](reports/documentation/README_QA_REPORT.md)
[![Models](https://img.shields.io/badge/clustering-K--Means%20%7C%20HDBSCAN%20%7C%20DEC-2563eb.svg)](reports/clustering/model_comparison_v2.md)
[![Dashboard](https://img.shields.io/badge/Streamlit-12%20Pages%20%2B%203D%20WebGL-dc2626.svg)](src/application/app.py)
[![SDG 13](https://img.shields.io/badge/UN%20SDG-13.1%20Climate%20Action-ca8a04.svg)](docs/PROJECT_CHARTER.md)

<p align="center">
  <img src="docs/assets/readme/app_p12_3d_simulator.png" alt="FIREGUARD ID v3 — Page 12 3D Strategic Deployment Simulator Hero" width="96%"/>
  <br/>
  <em><strong>Gambar Pembuka (<code>APP-P12</code>):</strong> Halaman 12 Dashboard Streamlit FIREGUARD ID v3 — Simulator Penempatan Markas 3D (<code>MapLibre GL v4.7.1 + deck.gl v8.9.35</code>) yang menampilkan ekstrusi kolom analitik 853 sel grid Riau, overlay klaster <code>K-Means (k=3)</code>, panel kendali skenario MILP/MCLP, dan banner pengaman metodologis (<code>SYNTHETIC OPERATIONAL SCENARIO</code>, <code>TERRAIN_ELEVATION_UNAVAILABLE</code>). Diambil langsung pada browser Chromium headless dengan WebGL aktif (<code>1069×900 canvas</code>, <code>0</code> JS page error).</em>
</p>

---

## INFORMASI PROYEK & IDENTITAS AKADEMIK

| Komponen | Keterangan |
|---|---|
| **Judul Proyek** | **FIREGUARD ID v3:** Karakterisasi Kerentanan Spasial *Karhutla* via *Unsupervised Clustering* (`K-Means`, `HDBSCAN`, `DEC`), Optimasi Infrastruktur Multi-Modul (`M1–M6`), & Simulator Deployment Strategis 3D di Provinsi Riau |
| **Nama Mahasiswa** | Ghofur Akbar M. / Moch. Arrizal Syach Putra |
| **NIM** | `244311042` / `244311047` |
| **Program Studi** | Teknologi Rekayasa Perangkat Lunak |
| **Mata Kuliah / Dosen / Semester** | Data Science / Bpk. Gus Nanang / `2026-2027` |
| **Link GitHub Repository** | https://github.com/Ghof-AM/FIREGUARD-ID/tree/prototype-v3 |
| **Baseline Commit Audit** | `a263251bda9eeb17f8c5325798b5c19f5eebf4ee` (tag checkpoint [`checkpoint-v3-a263251`](https://github.com/Ghof-AM/FIREGUARD-ID/tree/prototype-v3)) |
| **Link Video Pembahasan** | `[Tambahkan URL Video Pembahasan (YouTube/Drive) sebelum pengumpulan final]` *(slot juga tersedia di Halaman 1 Dashboard Streamlit)* |
| **SDG & Target Relevan** | **UN SDG 13 — Climate Action**, **Target 13.1** (*memperkuat ketahanan dan kapasitas adaptif terhadap bahaya terkait iklim dan bencana alam*) |

---

## DAFTAR ISI

- [Ringkasan Eksekutif & Temuan Terverifikasi](#ringkasan-eksekutif--temuan-terverifikasi)
- [0. Kerangka ML Lifecycle (L–M–O–P) & Integrasi Decision Support](#0-kerangka-ml-lifecycle-lmop--integrasi-decision-support)
- [1. Learning Outcomes & Penyelarasan Kurikulum](#1-learning-outcomes--penyelarasan-kurikulum)
- [2. [L] Learning Problem, Sumber Data (`SRC-01..SRC-10`), Data Preparation & EDA](#2-l-learning-problem-sumber-data-src-01src-10-data-preparation--eda)
- [3. [M + O] → Lihat Bab 6 & 7: Model Design, Optimization & Evaluation](#6-modeling--m--o)
- [6. MODELING **[M + O]**](#6-modeling--m--o)
  - [6.1 Model 1 — Baseline Model (`K-Means`)](#61-model-1--baseline-model)
  - [6.2 Model 2 — ML / Advanced Model (`HDBSCAN`)](#62-model-2--ml--advanced-model)
  - [6.3 Model 3 — Deep Learning Model (`DEC / IDEC`)](#63-model-3--deep-learning-model-wajib)
- [7. EVALUATION **[P]**](#7-evaluation--p)
- [8. [OR + v3] Decision Support, Optimasi 6 Modul MILP & 3D Deployment Simulator](#8-or--v3-decision-support-optimasi-6-modul-milp--3d-deployment-simulator)
- [9. Navigasi Repository, Reproduksibilitas & Verifikasi Pengujian](#9-navigasi-repository-reproduksibilitas--verifikasi-pengujian)
- [10. Batasan Ilmiah, Etika Data, Inkonsistensi Diketahui & Pengembangan Lanjut](#10-batasan-ilmiah-etika-data-inkonsistensi-diketahui--pengembangan-lanjut)
- [11. Daftar Pustaka & Referensi Teknis](#11-daftar-pustaka--referensi-teknis)

---

## RINGKASAN EKSEKUTIF & TEMUAN TERVERIFIKASI

**FIREGUARD ID v3** memodelkan pola aktivitas titik panas (*hotspot* termal satelit) di Provinsi Riau selama 5 tahun (`2021-01-01` s.d. `2025-12-31`) tanpa klaim label klasifikasi kebakaran terverifikasi, lalu menghubungkan klasterisasi spasial ke perhitungan prioritas risiko dan simulasi optimasi alokasi infrastruktur tanggap darurat.

| Dimensi Proyek | Metrik / Status Terverifikasi | Artefak Bukti |
|---|---|---|
| **Wilayah & Unit Analisis** | **853** sel grid analitik `0.1° × 0.1°` berpotongan dengan poligon Riau GADM 4.1 (`IDN.24_1`, luas geodesik **89,874.50 km²**, `73` sub-bagian, `1` lubang interior), dibagi menjadi 4 blok kuadran (`NE=150`, `NW=281`, `SE=293`, `SW=129`) | [`riau_boundary.geojson`](data/processed/riau_boundary.geojson), [`riau_grid_analytical.parquet`](data/processed/riau_grid_analytical.parquet) |
| **Observasi Termal Utama** | **15,510** deteksi NASA FIRMS VIIRS NOAA-20 (`SRC-01`, dari 595,676 baris raw Indonesia), **0** nilai hilang, **0** duplikat; **249 / 853 sel (29.2%)** berskor deteksi nol; autokorelasi spasial positif (**Global Moran's I = 0.2020**) | [`eda_summary.md`](reports/eda/eda_summary.md), [`v2_source_status.csv`](reports/data_acquisition/v2_source_status.csv) |
| **Audit Sumber Data** | **10 sumber (`SRC-01..SRC-10`)**: **`6` `AVAILABLE`** (VIIRS N20, GADM, VIIRS S-NPP, Open-Meteo IFS/CDS audit, CHIRPS v3.0, Copernicus GLO-90), **`3` `PARTIAL`** (MODIS `6/853` coastal `NaN`, BIG KHG sebagian, OSM proxy), **`1` `SYNTHETIC`** (`SRC-10` setelah 14 portal pemerintah mengembalikan `0` aset mesin) | [`v2_source_status.csv`](reports/data_acquisition/v2_source_status.csv), [`riau_infrastructure_audit.json`](data/external/infrastructure/riau_infrastructure_audit.json) |
| **Baseline Klasterisasi (`K-Means`)** | **K-Means (`k=3, n_init=30`)** pada matriks terkunci `853 × 4` (`2.0.0-baseline`): Silhouette = **0.5442**, DBI = **0.7144**, CHI = **1,261.72**, Seed ARI = **1.0000**, Spatial Fold Mean ARI = **0.9725**, cakupan `100%` sel | [`kmeans_experiments.json`](reports/clustering/kmeans_experiments.json), [`model_comparison.csv`](reports/clustering/model_comparison.csv) |
| **Deteksi Anomali Kepadatan (`HDBSCAN`)** | **HDBSCAN (`mcs=15, ms=10, eom`)** dari grid 120 konfigurasi: `8` klaster padat (`Sil=0.6433` khusus `662` sel non-noise), Subsample ARI = **0.9714**, Spatial Fold ARI = **0.9498**; **191 sel noise (`-1`, 22.39%)** menampung **12,262 hotspot (79.06%)** dan **20/20 zona prioritas teratas** | [`hdbscan_experiments.json`](reports/clustering/hdbscan_experiments.json), [`top20_priority_zones.csv`](reports/prioritization/top20_priority_zones.csv) |
| **Deep Learning (`DEC / IDEC`)** | **Symmetric Autoencoder (`4→32→16→4→16→32→4`, `1,524` params, GPU RTX 4050 `25.86 s`, `200` epoch konvergen)**: `Sil_Feature` = **0.4802** vs `Sil_Latent` = **0.8777**, DBI Latent = **0.2068**, Spatial Fold ARI = **0.8807**, 5-seed ARI = **0.6877**; konkordansi tier dengan K-Means **87.34% (`745/853`)** | [`dec_experiments.json`](reports/clustering/dec_experiments.json), [`error_analysis_report.md`](reports/clustering/error_analysis_report.md) |
| **Prioritisasi & Optimasi MILP** | **85 sel Tier-1 Kritis (`10%`)** dari total skor prioritas **362.6335**. Skenario sintetis M1–M6 HiGHS MILP (`is_synthetic_scenario=True`): `10` markas mencakup `33.59%` demand (`202` sel, `38/85` Tier-1), kurva Pareto M6 (`15B–65B IDR`) menaikkan demand regional `43.98% → 100.0%` | [`prioritization_report.md`](reports/prioritization/prioritization_report.md), [`module1_2_report.json`](reports/optimization/module1_2_report.json), [`module5_6_report.json`](reports/optimization/module5_6_report.json) |
| **Aplikasi v3 & Kualitas Kode** | Dashboard Streamlit **12 Halaman** (`P01`–`P12`, termasuk **3D Strategic Deployment Simulator** & 5 endpoint FastAPI) + **98 / 98 `pytest` lulus (`0` gagal, `0` dilewati)** pada HEAD `a263251` | [`app.py`](src/application/app.py), [`p12_3d_deployment_simulator.py`](src/application/pages/p12_3d_deployment_simulator.py), [`README_QA_REPORT.md`](reports/documentation/README_QA_REPORT.md) |

---

## 0. KERANGKA ML LIFECYCLE (L–M–O–P) & INTEGRASI DECISION SUPPORT

Proyek ini disusun secara modular mengikuti siklus hidup Machine Learning terstandar **L–M–O–P** dengan batas tegas antara tahap *Unsupervised Pattern Discovery* dan tahap *Operations Research Decision Support*. Diagram berikut merepresentasikan aliran data, pelatihan, validasi, hingga eksekusi simulator 3D secara aktual di codebase `prototype-v3`.

```mermaid
flowchart TD
    subgraph L ["[L] Learning Problem & Data Engineering"]
        A1["10 Sumber Data (SRC-01..10)<br/>VIIRS N20/S-NPP, GADM 4.1, IFS/ERA5,<br/>CHIRPS v3.0, MODIS, GLO-90, BIG KHG, OSM"] --> A2["Clipped Riau Geometry & Grid 0.1°<br/>853 sel analitik (89,874.50 km²) +<br/>Spatial Blocks (NE/NW/SE/SW)"]
        A2 --> A3["Anti-Leakage Feature Matrix<br/>Baseline 2.0.0: 853 × 4 (0 NaN)<br/>Extended 2.1.0: 853 × 11 (Eksperimental)"]
    end

    subgraph M ["[M] Unsupervised Model Design"]
        A3 --> M1["K-Means<br/>Centroid-Based"]
        A3 --> M2["HDBSCAN<br/>Density + Noise (-1)"]
        A3 --> M3["DEC / IDEC<br/>AE 4-32-16-4 (1,524 params)"]
    end

    subgraph O ["[O] Hyperparameter Optimization"]
        M1 --> O1["k=2..8 Sweep (n_init=30)<br/>Balance >=5% -> Terpilih k=3"]
        M2 --> O2["120 Config Grid Search<br/>mcs/ms/method/eps -> mcs=15, ms=10, eom"]
        M3 --> O3["Pretrain 120 ep + Joint Fine-Tune<br/>(3 Opt Configs, gamma_recon ablation)"]
    end

    subgraph P ["[P] Predict, Evaluate & Error Analysis"]
        O1 & O2 & O3 --> P1["Dual-Space Metrics + Runtime Audit<br/>(Feature Space vs Latent Z; All vs Non-Noise)"]
        P1 --> P2["Leave-One-Quadrant-Out CV & Ablation<br/>Generalization Gap + Disagreement 108 sel"]
        P2 -. "Iterasi Anti-Leakage:<br/>Hapus active_months & tolak 11-feat dilution" .-> A3
    end

    subgraph OR ["[OR + v3] Decision Support & 3D Simulator"]
        P1 --> OR1["Post-Hoc Vulnerability (15 Cluster Profiles)<br/>+ 4-Factor Spatial Prioritization (362.63 total)"]
        OR1 --> OR2["6 Modul HiGHS MILP (SYNTHETIC M1..M6)<br/>Lokasi, Kapasitas, Armada, Kru, Relay, Budget"]
        OR2 --> OR3["Unified 12-Page Streamlit + FastAPI<br/>Page 12: 3D Strategic Deployment Simulator (WebGL)"]
    end
```

| Tahap | Fokus Teknis FIREGUARD ID v3 | Artefak Utama di Repository |
|---|---|---|
| **[L] Learning Problem & Data** | Perumusan SDG 13.1 tanpa label risiko biner; *recovery* multi-sumber `SRC-01..10`; penyelarasan poligon Riau & grid `0.1°`; pencegahan *feature leakage*; kuadran spasial `NE/NW/SE/SW`; 5 figure EDA | [`src/data/`](src/data/pipeline.py), [`src/features/`](src/features/pipeline.py), [`src/eda_pipeline.py`](src/eda_pipeline.py), [`Notebook 01–02`](notebooks/01_learning_problem_eda.ipynb) |
| **[M] Model Design** | Implementasi modular 3 algoritma komplementer pada matriks identik `853 × 4` terstandarisasi setelah `log1p`: K-Means, HDBSCAN (pure NumPy/SciPy MST), dan IDEC PyTorch dengan *Symmetric Autoencoder* (`1,524` param) | [`src/models/kmeans_model.py`](src/models/kmeans_model.py), [`src/models/hdbscan_model.py`](src/models/hdbscan_model.py), [`src/models/dec_model.py`](src/models/dec_model.py), [`Notebook 03–04`](notebooks/03_model_design_baseline_ml.ipynb) |
| **[O] Optimization** | *Sweep* multi-kriteria berpenalti keseimbangan pada K-Means (`k=2..8`), penyaringan 76 kandidat valid dari 120 konfigurasi HDBSCAN, dan optimasi DEC (`lr`, `batch_size`, `gamma_recon`, early stopping `delta_label < 0.001`) | [`kmeans_experiments.json`](reports/clustering/kmeans_experiments.json), [`hdbscan_experiments.json`](reports/clustering/hdbscan_experiments.json), [`dec_experiments.json`](reports/clustering/dec_experiments.json), [`Notebook 04–05`](notebooks/05_deep_learning_optimization.ipynb) |
| **[P] Predict & Evaluate** | Validasi silang blok geografis (`NE/NW/SE/SW`), analisis *generalization gap*, konkordansi & divergensi batas (`108` sel), audit noise `-1` (`79.06%` hotspot), serta ablasi baseline 4-fitur vs 11-fitur | [`src/evaluation/compare_models.py`](src/evaluation/compare_models.py), [`src/evaluation/validation_v2.py`](src/evaluation/validation_v2.py), [`model_comparison_v2.md`](reports/clustering/model_comparison_v2.md), [`Notebook 06`](notebooks/06_evaluation_and_vulnerability.ipynb) |
| **[OR] Operations Research** | Pemetaan kerentanan *post-hoc*, prioritisasi 4 faktor (85 sel Tier-1), 6 modul optimasi MILP/MCLP `scipy.optimize.milp` (HiGHS), audit infisibilitas matematis, 8 peta HTML Leaflet, dan API REST | [`src/vulnerability/`](src/vulnerability/assessment.py), [`src/prioritization/`](src/prioritization/prioritizer.py), [`src/optimization/`](src/optimization/base_location.py), [`Notebook 07`](notebooks/07_prioritization_and_optimization.ipynb) |
| **[v3] 3D Deployment Simulator** | Evolusi arsitektur `prototype-v3`: mesin evaluasi spasial-finansial interaktif (`src/deployment/`), perbandingan Mode A vs Mode B lintas 3 model ML secara real-time, serta viewport WebGL `MapLibre + deck.gl` pada Halaman 12 | [`src/deployment/`](src/deployment/__init__.py), [`p12_3d_deployment_simulator.py`](src/application/pages/p12_3d_deployment_simulator.py), [`tactical_map_3d`](src/application/components/tactical_map_3d/frontend/index.html) |

---

## 1. LEARNING OUTCOMES & PENYELARASAN KURIKULUM

Proyek ini dirancang untuk memenuhi capaian pembelajaran analitik data spasial dan rekayasa sistem ML berbasis bukti:

1. **Integritas Masalah *Unsupervised*:** Memetakan fenomena *Karhutla* berbasis observasi satelit secara jujur tanpa memalsukan metrik klasifikasi (*Accuracy/Precision/Recall/F1*) atau probabilitas kejadian kebakaran.
2. **Rekayasa Data Geospasial & Audit Provenans:** Mengelola batas wilayah nyata (`EPSG:4326`), melakukan uji integritas `0 NaN` selektif tanpa imputasi palsu pada wilayah pesisir/non-gambut, serta memisahkan fitur aktivitas vs variabel QA/kontekstual.
3. **Pemahaman Algoritmik Mendalam & Hyperparameter Tuning:** Membandingkan geometri sferikal (*K-Means*), struktur kepadatan non-parametrik (*HDBSCAN*), dan transformasi manifold non-linear (*DEC/IDEC*) pada input yang identik beserta dampak *hyperparameter* dan *feature dilution*.
4. **Evaluasi Spasial Anti-Leakage:** Menerapkan validasi *Leave-One-Quadrant-Out* alih-alih pengacakan acak standar agar transferabilitas geografis antar-subregion Riau dapat diukur secara objektif.
5. **Jembatan *ML-to-Decision-Support*:** Mengubah keluaran klaster menjadi masukan prioritisasi dan kendala optimasi matematis MILP HiGHS hingga antarmuka simulator 3D interaktif yang tetap patuh pada pelabelan skenario sintetis.

---

## 2. [L] LEARNING PROBLEM, SUMBER DATA (`SRC-01..SRC-10`), DATA PREPARATION & EDA

### 2.1 Perumusan Masalah & Pagar Metodologis (*Methodological Guardrails*)

Permasalahan inti yang diselesaikan adalah **bagaimana mengelompokkan dan memprioritaskan seluruh 853 sel grid 0.1° di Provinsi Riau berdasarkan karakteristik intensitas, persistensi temporal, dan energi termal hotspot periode 2021–2025, sekaligus menghubungkan hasilnya ke simulasi strategi penempatan sumber daya tanggap darurat.**

Lima aturan metodologis ketat diberlakukan di seluruh pipeline, dashboard, dan laporan:

- **Bebas Klaim Klasifikasi:** Dataset FIRMS VIIRS hanya merekam anomali termal aktif, bukan *ground-truth* kejadian terbakar (*burned area*), sebab api, atau label kerentanan berstempel ahli; karenanya hanya metrik internal klasterisasi (`Silhouette`, `DBI`, `CHI`) dan stabilitas (`ARI`, `NMI`, *spatial concordance*) yang sah digunakan.
- **Definisi Titik Panas:** `15,510` baris adalah deteksi piksel `375 m` saat satelit NOAA-20 melintas (*overpass*), **bukan** `15,510` kejadian kebakaran terpisah.
- **Pemisahan Metadata QA:** Kolom `confidence` FIRMS (`l/n/h`: `2.6%` low, `95.0%` nominal, `2.3%` high) **dilarang** masuk sebagai fitur pelatihan model dan hanya digunakan untuk interpretasi kualitas (*QA caveat*).
- **Interpretasi Sel Nol Deteksi:** **249 / 853 sel (29.2%)** tidak memiliki deteksi sepanjang 2021–2025; status `No Detections Observed (QA Caveat)` **tidak** menyatakan "bebas risiko api" (keterbatasan tutupan awan, kanopi hutan rapat, atau api kecil durasi singkat).
- **Isolasi Skenario Sintetis (`is_synthetic_scenario=True`):** Karena pencacahan 14 endpoint publik instansi menghasilkan **0** inventaris operasional markas/armada/anggaran berstruktur mesin, seluruh angka biaya (`M IDR`), truk (`24`), tangki (`18`), pompa (`60`), kru (`320`), dan rute jalan (`1.35× haversine / 45 km/h`) berlaku sebagai asumsi perencanaan sintetis semata.

### 2.2 Area Studi & Strategi Pembagian Spasial (*Spatial Splitting*)

Wilayah studi dibatasi poligon **GADM v4.1 (`IDN.24_1` Provinsi Riau)** seluas **89,874.50 km²** (`73` poligon terpisah termasuk kepulauan pesisir serta `1` *interior hole*). Grid persegi `0.1° × 0.1°` (~11.1 km di ekuator) yang berpotongan menghasilkan tepat **853 sel analitik** (`GRID_0001`–`GRID_0853`), terbagi atas 4 kuadran berdasar median centroid untuk validasi silang *Leave-One-Quadrant-Out*:

- **`NE` (Timur Laut):** `150` sel (fokus pesisir & ekosistem gambut timur-utara).
- **`NW` (Barat Laut):** `281` sel (klaster kronis intensif utara & barat laut).
- **`SE` (Tenggara):** `293` sel (Indragiri/Pelalawan beraktivitas gambut luas).
- **`SW` (Barat Daya):** `129` sel (dataran tinggi Bukit Barisan & zona tangkapan hujan barat).

<p align="center">
  <img src="docs/assets/readme/fig_01_study_area_and_quadrants.png" alt="Study Area Riau Quadrants and Clipped Hotspots" width="95%"/>
  <br/>
  <em><strong><code>FIG-01</code> ([scripts/documentation/generate_readme_figures.py](scripts/documentation/generate_readme_figures.py)):</strong> Pemetaan 853 sel grid analitik <code>0.1°</code> di Provinsi Riau, partisi 4 kuadran validasi spasial (<code>NE/NW/SE/SW</code>), serta distribusi spasial 15,510 hotspot NOAA-20 VIIRS terklip poligon GADM 4.1.</em>
</p>

### 2.3 Register & Audit Kualitas 10 Sumber Data (`SRC-01..SRC-10`)

Berbeda dari dokumentasi draf awal yang hanya mencantumkan 8 sumber ([`MODEL_DESIGN.md`](docs/MODEL_DESIGN.md)), sistem aktual pada `prototype-v3` mengaudit dan mengintegrasikan **10 sumber data resmi** dalam [`config/data_sources.yaml`](config/data_sources.yaml) dan [`v2_source_status.csv`](reports/data_acquisition/v2_source_status.csv):

| ID | Dataset Resmi | Penyedia / Sumber | Periode & Resolusi | Jumlah Baris | Missing (%) | Status | Temuan Audit & Integritas Kritis |
|---|---|---|---|---:|---:|---|---|
| **SRC-01** | **VIIRS NOAA-20 (JPSS-1)** | NASA FIRMS / LANCE | 2021–2025 · 375 m → 0.1° | **15,510** | 0.00% | `AVAILABLE` | Primer klasterisasi; diklip dari 595,676 baris Indonesia; 0 null/duplikat |
| **SRC-02** | **GADM 4.1 Riau (`IDN.24_1`)** | GADM Database v4.1 | Statis v4.1 · Vektor Poligon | **1** (`73` part) | 0.00% | `AVAILABLE` | Batas spasial tunggal (`89,874.50 km²`); validasi topologi Shapely bersih |
| **SRC-03** | **VIIRS S-NPP Archive** | NASA FIRMS REST API | 2021–2025 · 375 m → 0.1° | **14,531** | 0.00% | `AVAILABLE` | Disimpan terpisah untuk validasi sekunder (*tanpa* digabung ke `SRC-01` agar sensor tidak tercampur) |
| **SRC-04** | **Cuaca & Kelembapan Tanah** | Open-Meteo IFS (`cached`) + CDS ERA5-Land (`verified`) | 2021–2025 · ~9 km IFS | **47,476** | 0.00% | `AVAILABLE` | Audit membuktikan arsip Open-Meteo berparameter `best_match=ecmwf_ifs` (4 anchor pesisir *sea-mask* `SM=0.0` di 1,826 hari); autentikasi CDS API v2 terverifikasi `OK` |
| **SRC-05** | **Presipitasi CHIRPS v3.0** | UC Santa Barbara CHC | 2021–2025 · 0.05° bulanan | **853** | 0.47% | `AVAILABLE` | Eksklusif v3.0; `4 / 853` serpihan pulau pesisir di luar mask darat dipertahankan sebagai `NaN` jujur |
| **SRC-06** | **MODIS `MOD13Q1` & `MCD12Q1`** | NASA LP DAAC / ORNL | 2021–2025 · 250 m / 500 m | **853** | 0.70% | `PARTIAL` | Tutupan lahan `MCD12Q1` `0% NaN` (layak fitur); NDVI `MOD13Q1` memiliki `6 / 853` `NaN` pulau air pesisir sehingga level sumber bertanda `PARTIAL` |
| **SRC-07** | **Copernicus DEM GLO-90** | ESA AWS COG + Point Cache | Statis · 90 m zonal 0.1° | **853** | 0.00% | `AVAILABLE` | Statistik zonal 853 sel (`2` sel pesisir pakai `cell_bbox_fallback`); titik sampel cache `r=0.9535, MAE=12.71 m` |
| **SRC-08** | **Gambut KHG & FEG Riau** | BIG Satu Peta / KLHK MapServer | Snapshot 2024-08-08 | **853** | 0.00% | `PARTIAL` | Mencakup 23 unit KHG selatan/timur/kepulauan, namun absen untuk KHG utara/tengah (`14.07 Rokan Hilir`, `14.08 Siak`, `14.72 Dumai`) |
| **SRC-09** | **Jalan & Pos Damkar OSM** | OpenStreetMap (Overpass API) | Snapshot 2026-11 | **853** | 0.00% | `PARTIAL` | Cakupan padat di perkotaan, namun *under-mapped* di pedalaman gambut → hanya sebagai proksi aksesibilitas |
| **SRC-10** | **Inventaris BPBD / Manggala Agni** | Audit 14 Endpoint Resmi RI | Audit 2026-11 | **12** kontak | 100.00% | `SYNTHETIC` | BNPB GIS hanya memuat 12 titik kantor kabupaten/kota (0 data armada/kru/budget mesin) → diisolasikan sebagai skenario sintetis |

> [!IMPORTANT]
> Catatan jumlah status sumber pada `v2_source_status.csv`: **6 `AVAILABLE`** (`SRC-01`, `SRC-02`, `SRC-03`, `SRC-04`, `SRC-05`, `SRC-07`), **3 `PARTIAL`** (`SRC-06`, `SRC-08`, `SRC-09`), dan **1 `SYNTHETIC`** (`SRC-10`). Seluruh nilai hilang struktural di sel pesisir dan non-gambut **dipertahankan jujur sebagai `NaN`** dalam dataset konteks (`riau_grid_extended.parquet`) dan tidak diimputasi dengan nol palsu.

<p align="center">
  <img src="docs/assets/readme/fig_02_data_quality_missingness.png" alt="Data Sources Acquisition and Missingness Audit" width="95%"/>
  <br/>
  <em><strong><code>FIG-02</code> ([fig_02_data_quality_missingness.png](docs/assets/readme/fig_02_data_quality_missingness.png)):</strong> Status akuisisi 10 sumber resmi, tingkat <em>structural missingness</em> yang jujur pada wilayah pesisir/non-KHG (kiri), serta konfirmasi bebas <code>NaN</code> setelah transformasi <code>log1p</code> dan <code>StandardScaler</code> pada matriks inti <code>853 × 4</code> (kanan).</em>
</p>

### 2.4 Data Preparation, Feature Engineering & Pencegahan Kebocoran Fitur (*Anti-Leakage*)

Pipeline rekayasa fitur ([`src/features/pipeline.py`](src/features/pipeline.py)) membangun dua skema YAML terkunci:

1. **Skema Inti Terkunci (`2.0.0-baseline` — [`config/features_baseline.yaml`](config/features_baseline.yaml)) → Input Seluruh Model Klasterisasi (`853 × 4`, `0 NaN`):**
   - `hotspot_density_km2` — kepadatan deteksi per km² luas irisan sel di dalam Riau (`log1p(x)` → `StandardScaler`).
   - `fire_days` — jumlah hari kalender unik dengan ≥1 hotspot (`log1p(x)` → `StandardScaler`).
   - `active_years_count` — jumlah tahun aktif (`0..5`, periode 2021–2025) (`log1p(x)` → `StandardScaler`).
   - `frp_total_density_mw_km2` — kepadatan total *Fire Radiative Power* (MW/km²) (`log1p(x)` → `StandardScaler`).
   - **Pencegahan Leakage & Redundansi:** Kolom agregasi mentah (`hotspot_count`, `total_frp_mw`), geometri (`riau_intersection_area_km2`), variabel ber-missing struktural (`mean_frp_mw` yang `NaN` di `249` sel nol deteksi), serta `active_months_count` (dikeluarkan dari skema lewat *allow-list* karena kolinearitas sangat tinggi) dilarang masuk sebagai input pelatihan model. Kolom QA (`high_conf_share`, `has_zero_detections`, `confidence`) diblokir eksplisit oleh daftar `forbidden_features`.

2. **Skema Kontekstual Eksperimental (`2.1.0-extended` — [`config/features_extended.yaml`](config/features_extended.yaml)) → Eksperimen Ablasi Lingkungan (`853 × 11`):**
   - Menambahkan `dem_glo90_mean_m`, `dem_glo90_std_m`, `era5_dry_t2m_mean_c`, `era5_dry_soil_moisture_mean`, `era5_annual_precip_mm`, `mcd12q1_forest_share`, dan `mcd12q1_shrub_savanna_share` untuk menguji apakah pencampuran gradien biofisik meningkatkan atau mengaburkan koherensi klaster api (hasil uji kuantitatif dibahas pada Bagian 7.5).

3. **Klarifikasi Skala Korelasi (`Raw` vs `log1p`):**
   Pada [`feature_quality_report.md`](reports/data_quality/feature_quality_report.md), korelasi Pearson pada **skala mentah (*untransformed raw*)** mencatat `r(hotspot_density_km2, fire_days) = 0.771` dan `r(fire_days, active_years_count) = 0.407`. Setelah transformasi **`log1p`** untuk meredam *right-skewness* ekstrem ([`feature_correlation_matrix.csv`](reports/data_quality/feature_correlation_matrix.csv)), korelasi `r(log1p(fire_days), log1p(active_years_count))` meningkat ke **`0.9244`**, menandakan konsistensi sinyal persistensi kronis pada skala logaritmik tanpa kehilangan diferensiasi frekuensi.

### 2.5 Exploratory Data Analysis (EDA) & Bukti Visual Primer

Seluruh 5 grafik EDA resmi di [`reports/eda/`](reports/eda/eda_summary.md) serta peta historis Leaflet (`outputs/maps/01_historical_hotspots.html`) mengungkapkan dinamika temporal dan autokorelasi spasial Riau:

- **Variabilitas Antar-Tahun:** Deteksi memuncak di **2023 (`3,308` deteksi)** dan **2025 (`4,004` deteksi)**, kontras dengan tahun basah relatif (2021–2022, 2024). Kualitas QA didominasi kelas `nominal` (`95.0%`), `low` (`2.6%`), dan `high` (`2.3%`, hanya `361 / 15,510`).
- **Siklus Bimodal Muson Khatulistiwa:** Aktivitas melonjak pada **Feb–Mar** (pesisir utara/timur) dan mencapai puncak rata-rata tertinggi di **Jul–Sep** (bulan ke-**7**), sejalan dengan variasi curah hujan Riau.
- **Ketimpangan Spasial & Pengelompokan Nyata:** Selain `249` sel tanpa deteksi (`29.2%`), distribusi densitas hotspot maupun FRP amat condong ke kanan (*heavy tail*) dan menghasilkan **Global Moran's I = `0.2020`** (*queen-contiguity*, signifikan secara spasial) yang menjadi landasan pemodelan berbasis klaster spasial.

<p align="center">
  <img src="reports/eda/eda_1_annual_trend_qa.png" alt="Annual Trend and QA Confidence" width="48%"/>
  <img src="reports/eda/eda_2_seasonal_cycle.png" alt="Seasonal Bimodal Cycle" width="48%"/>
  <br/>
  <img src="reports/eda/eda_3_grid_distributions.png" alt="Grid Distributions and Zero Inflation" width="48%"/>
  <img src="reports/eda/eda_4_frp_and_correlations.png" alt="FRP and Correlation Matrix log1p" width="48%"/>
  <br/>
  <img src="reports/eda/eda_5_spatial_density_moran.png" alt="Spatial Density and Moran I" width="48%"/>
  <img src="docs/assets/readme/map_01_historical_hotspots.png" alt="Leaflet Historical VIIRS Hotspots Map" width="48%"/>
  <br/>
  <em><strong>Visualisasi EDA Lengkap (<code>EDA-01..EDA-05</code> + <code>MAP-01</code>):</strong> Tren tahunan & komposisi QA (<code>EDA-01</code>), pola musiman bimodal (<code>EDA-02</code>), ketimpangan distribusi & inflasi nol 249 sel (<code>EDA-03</code>), struktur FRP & korelasi skala <code>log1p</code> (<code>EDA-04</code>), permukaan kepadatan spasial & autokorelasi Moran's I = 0.2020 (<code>EDA-05</code>), dan tangkapan layar peta interaktif Leaflet VIIRS NOAA-20 (<code>MAP-01</code>).</em>
</p>

---

## 6. MODELING  **[M + O]**

> Setiap model (`6.1`, `6.2`, `6.3`) dijelaskan dalam dua fase: **Model Design `[M]`** (sub-bagian `.1`–`.3`) dan **Optimization `[O]`** (sub-bagian `.4`–`.6`/`7`). Ketiga keluarga model dilatih pada **matriks fitur identik berukuran `853 × 4` terstandarisasi** (`log1p` + `StandardScaler`) agar perbedaan partisi murni berasal dari *inductive bias* masing-masing algoritma.

---

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** **K-Means Clustering** ([`src/models/kmeans_model.py`](src/models/kmeans_model.py))  
**Teori Singkat:**  
K-Means mempartisi himpunan vektor fitur $\mathbf{x}_i \in \mathbb{R}^4$ ke dalam $k$ kelompok saling lepas (*disjoint*) $\{C_1, \dots, C_k\}$ dengan mencari $k$ titik pusat (*centroid*) $\boldsymbol{\mu}_j$ sehingga jumlah jarak kuadrat (*Within-Cluster Sum of Squares / WCSS*) antara setiap sel grid dan centroid terdekatnya bernilai minimum.  
**Alasan Pemilihan:**  
Sistem tanggap darurat Provinsi Riau membutuhkan **zonasi penuh 100% wilayah (`853 / 853` sel)** tanpa meninggalkan sel tak berlabel. K-Means dipilih sebagai *baseline* operasional karena sederhana, cepat, deterministik dengan multi-inisialisasi (`n_init=30`), serta mudah diinterpretasikan centroid fisiknya oleh pengambil kebijakan.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Centroid-based Partitional Unsupervised Clustering* (Lloyd's K-Means).
- **Hypothesis space:** Partisi ruang fitur 4D menjadi $k$ sel Voronoi poligonal cembung (*convex regions*) yang dibatasi bidang hiper-linear tegak lurus antar-centroid.
- **Inductive bias / asumsi:** Mengasumsikan setiap klaster berbentuk **sferis/bulat** di ruang Euclidean terstandarisasi, dengan varians dan ukuran klaster yang relatif seimbang.
- **Implikasi terhadap dataset Anda:** Setelah fitur *heavy-tail* (`hotspot_density_km2`, `fire_days`, `frp_total_density_mw_km2`) ditransformasi dengan `log1p` dan `StandardScaler`, distribusi aktivitas api Riau membentuk gradasi intensitas-persistensi yang cukup teratur secara global, sehingga asumsi Voronoi K-Means bekerja sangat stabil untuk zonasi tingkat provinsi.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.cluster import KMeans

# Contoh inti pelatihan K-Means pada matriks 853 x 4 (src/models/kmeans_model.py)
model = KMeans(n_clusters=k, n_init=30, max_iter=500, random_state=42)
labels = model.fit_predict(X_scaled)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** Meminimalkan inersia / *Within-Cluster Sum of Squares (WCSS)*:
$$\min_{\{C_j, \boldsymbol{\mu}_j\}} \sum_{j=1}^{k} \sum_{\mathbf{x}_i \in C_j} \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$$
**Parameter yang digunakan (`config/models.yaml`):**
```text
- k_candidates: [2, 3, 4, 5, 6, 7, 8] (default_k awal: 4; terpilih: 3)
- n_init: 30
- max_iter: 500
- random_seed: 42 (uji stabilitas pada seeds_stability: [42, 101, 202, 303, 404])
- Kendala regularisasi keseimbangan: min_cluster_share >= 0.05 (5%)
```

| $k$ | WCSS (Inersia) | Silhouette (`Sil`) | Davies-Bouldin (`DBI`) | Calinski-Harabasz (`CHI`) | Min Share | Max Share | Layak ($\ge 5\%$) | Multi-Seed ARI | Spatial Transfer ARI | Skor Komposit (+Parsimony) |
|---:|---:|---:|---:|---:|---:|---:| :---: |---:|---:|---:|
| 2 | 1,595.60 | 0.5437 | 0.8070 | 968.76 | 31.54% | 68.46% | Ya | 1.0000 | 0.9721 | 0.5975 |
| **3** | **859.72** | **0.5442** | **0.7144** | **1,261.71** | **9.14%** | **52.29%** | **Ya** | **1.0000** | **0.9725** | **0.9278 *(Terpilih)*** |
| 4 | 614.65 | 0.5242 | 0.8060 | 1,287.97 | 5.74% | 42.79% | Ya | 0.9830 | 0.9297 | 0.3478 |
| 5 | 473.14 | 0.5165 | 0.8192 | 1,316.82 | 3.75% | 40.09% | Tidak | 0.9958 | 0.9481 | 0.4513 |
| 6 | 401.47 | 0.5347 | 0.8252 | 1,270.28 | 3.87% | 29.19% | Tidak | 0.9990 | 0.8712 | 0.4293 |
| 7 | 349.66 | 0.5505 | 0.7797 | 1,234.89 | 3.63% | 29.19% | Tidak | 0.9861 | 0.9709 | 0.6515 |
| 8 | 313.53 | 0.5512 | 0.7707 | 1,192.98 | 0.35% | 29.19% | Tidak | 0.9865 | 0.8874 | 0.4808 |

<p align="center">
  <img src="docs/assets/readme/fig_03_kmeans_tuning_curve.png" alt="K-Means Hyperparameter Sweep Curves" width="95%"/>
  <br/>
  <em><strong><code>FIG-03</code> ([fig_03_kmeans_tuning_curve.png](docs/assets/readme/fig_03_kmeans_tuning_curve.png)):</strong> Kurva elbow inersia, Silhouette, DBI, skor komposit berpenalti parsimony, dan syarat kelayakan <code>min_cluster_share >= 5%</code> di rentang <code>k=2..8</code>.</em>
</p>

#### 6.1.5 Hasil Awal  **[O → P]**

Walau `config/models.yaml` mencantumkan `default_k: 4` (`Sil=0.5242`, `DBI=0.8060`, `Spatial ARI=0.9297`), seleksi `_select_defensible_k()` memilih **`k = 3`** karena menurunkan inersia **46.1%** dari `k=2`, menghasilkan DBI terendah (`0.7144`), stabilitas 5-seed sempurna (`1.0000`), serta `Spatial Transfer ARI = 0.9725`. Sebaliknya, `k=5..8` ditolak karena menghasilkan klaster pecahan terlalu kecil (`0.35%–3.87%`). Hasil partisi `k=3` membagi Riau menjadi `C1` (Low/Zero-Dominated `446` sel), `C0` (Moderate/Recurrent `329` sel), dan `C2` (High/Chronic-Intense `78` sel).

<p align="center">
  <img src="docs/assets/readme/fig_04_kmeans_cluster_profiles.png" alt="K-Means k=3 Cluster Profiles and Centroids" width="95%"/>
  <br/>
  <em><strong><code>FIG-04</code> ([fig_04_kmeans_cluster_profiles.png](docs/assets/readme/fig_04_kmeans_cluster_profiles.png)):</strong> Distribusi proporsi 853 sel vs kontribusi 15,510 hotspot serta profil sentroid fisik <code>K-Means (k=3)</code> — klaster minoritas <code>C2</code> (hanya <code>9.14%</code> sel = 78 sel) menyumbang <strong>62.60% total hotspot</strong> (9,709 deteksi, rata-rata <code>43.92</code> hari api & <code>8.44 MW/km²</code> FRP).</em>
</p>

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** **HDBSCAN** (*Hierarchical Density-Based Spatial Clustering of Applications with Noise* — [`src/models/hdbscan_model.py`](src/models/hdbscan_model.py))  
**Teori Singkat:**  
HDBSCAN menghitung *core distance* $d_{\text{core}}(\mathbf{x}_i)$ ke tetangga terdekat ke-$k$ (`min_samples`), membentuk metrik jarak keterjangkauan bersama $d_{\text{mreach}}(\mathbf{a}, \mathbf{b}) = \max\{d_{\text{core}}(\mathbf{a}), d_{\text{core}}(\mathbf{b}), \|\mathbf{a}-\mathbf{b}\|_2\}$, membangun *Minimum Spanning Tree* (MST), mengondensasi hierarki pohon menurut `min_cluster_size`, lalu mengekstrak klaster paling stabil via metode *Excess of Mass (`eom`)* atau *Leaf*. Titik di luar daerah padat stabil diberi label **`-1` (*noise*)**.

**Alasan Pemilihan:**  
Untuk mendeteksi kantong kepadatan lokal dan anomali ekstrem secara non-parametrik tanpa memaksa seluruh sel masuk ke batas sferis kaku.

**Keunggulan:**
- Mampu menangkap klaster berbentuk tidak beraturan (*non-spherical*) serta otomatis memisahkan massa `249` sel nol deteksi menjadi *point-mass* murni (`C0`).
- Menandai sel transisi atau ekstrem yang terisolasi sebagai *noise* (`-1`) untuk diaudit terpisah.

**Kelemahan:**
- Tidak memberikan cakupan 100% seluruh sel provinsi karena `22.39%` sel (`191/853`) diklasifikasikan sebagai *noise* (`-1`).
- Sensitif terhadap kombinasi `min_cluster_size` dan `min_samples`; bila tidak dibatasi, persentase *noise* dapat melampaui 30%.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Hierarchical Density-Based Clustering* (Campello et al., 2013/2015; berbasis `sklearn.cluster.HDBSCAN`).
- **Hypothesis space:** Himpunan komponen terhubung (*connected components*) pada berbagai tingkat kerapatan (*density level sets*) dalam pohon hierarki MST terkondensasi.
- **Inductive bias / asumsi:** Klaster sejati adalah daerah dengan kepadatan tinggi yang bertahan stabil melintasi rentang ambang kepadatan; titik berkerapatan rendah/menyendiri dianggap *noise* (`-1`).
- **Perbandingan dengan baseline:** Berbeda dari K-Means yang selalu memotong ruang menjadi $k$ zona cembung tanpa *noise*, HDBSCAN mampu menemukan sub-rezim kepadatan (`8` klaster padat) sekaligus mengisolasi wilayah ekstrem di ujung ekor distribusi yang tidak padat secara lokal.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.cluster import HDBSCAN

# Implementasi HDBSCAN tanpa memaksa noise (-1) masuk klaster (src/models/hdbscan_model.py)
clusterer = HDBSCAN(
    min_cluster_size=15,
    min_samples=10,
    cluster_selection_method="eom",
    cluster_selection_epsilon=0.0,
    metric="euclidean",
)
labels = clusterer.fit_predict(X_scaled)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```text
- min_cluster_size: 15
- min_samples: 10
- cluster_selection_method: 'eom'
- cluster_selection_epsilon: 0.0
- metric: 'euclidean'
```

**Hyperparameter Tuning:**
- **Metode:** *Exhaustive Grid Search* (`120` kombinasi = `5 × 4 × 2 × 3`).
- **Search space:** `min_cluster_size ∈ [10, 15, 20, 30, 40]`, `min_samples ∈ [3, 5, 10, 15]`, `cluster_selection_method ∈ ['eom', 'leaf']`, `cluster_selection_epsilon ∈ [0.0, 0.25, 0.5]`.
- **Skema validasi:** *4 Hard Gates* (`3 <= k <= 10`, `min_cluster_share >= 0.03`, `0 < noise_ratio <= 0.25`) + *Leave-One-Quadrant-Out Spatial Fold CV* (`NE/NW/SE/SW`) + skor komposit seimbang (`Silhouette`, `DBI`, `CHI`, `coherence_lift`, `spatial_fold_mean_ari`). Sebanyak **`76 / 120`** kandidat lolos gerbang kelayakan.
- **Best parameters:** `min_cluster_size=15, min_samples=10, cluster_selection_method='eom', cluster_selection_epsilon=0.0`.
- **Skor validasi sebelum/ditolak vs sesudah tuning:** Konfigurasi dengan Silhouette tertinggi (`0.7336` pada `leaf`) ditolak karena membuang **`32.36%`** wilayah sebagai *noise* (gagal gate `<= 25%`); kandidat terpilih #1 meraih skor komposit **`0.8041`** (`Sil=0.6433`, `DBI=0.8829`, `Noise=22.39%`, `Fold ARI=0.9498`).

| Peringkat / Jenis | Parameter (`mcs, ms, method, eps`) | # Klaster | Rasio Noise | Silhouette *(Non-Noise)* | DBI *(Non-Noise)* | Catatan Evaluasi |
|---|---|---:|---:|---:|---:|---|
| **#1 Terpilih** | **`15, 10, eom, 0.0`** | **8** | **22.39%** | **0.6433** | **0.8829** | Skor komposit tertinggi **0.8041** (`Coherence Lift = 1.4778`, `Fold ARI = 0.9498`) |
| #2 Kandidat Gate | `20, 10, eom, 0.0` | 8 | 22.39% | 0.6433 | 0.8829 | Partisi identik; `Fold ARI` sedikit lebih rendah (`0.9454`, skor `0.7968`) |
| #3 Kandidat Gate | `10, 15, eom, 0.25` | 7 | 22.86% | 0.6505 | 0.8834 | `CHI = 1,983.96`; `Fold ARI` turun ke `0.9107` |
| *Silhouette Tertinggi (Ditolak)* | `10/15, 15, leaf, 0.0` | 9 | **32.36%** | **0.7336** | 0.7042 | **Gagal gate `noise <= 25%`** (membuang hampir sepertiga grid Riau ke `-1`) |

<p align="center">
  <img src="docs/assets/readme/fig_05_hdbscan_tuning_heatmaps.png" alt="HDBSCAN 120 Config Heatmaps" width="95%"/>
  <br/>
  <em><strong><code>FIG-05</code> ([fig_05_hdbscan_tuning_heatmaps.png](docs/assets/readme/fig_05_hdbscan_tuning_heatmaps.png)):</strong> Heatmap ruang pencarian 120 konfigurasi HDBSCAN (<code>eom</code> vs <code>leaf</code>) serta trade-off antara Silhouette non-noise dan persentase kehilangan cakupan noise.</em>
</p>

#### 6.2.5 Kontrol Overfitting  **[O]**
Kompleksitas kepadatan dibatasi secara eksplisit melalui **4 *hard gates*** (`min_cluster_share >= 3%`, jumlah klaster `3..10`, dan batas atas *noise* `<= 25%`) agar model tidak memecah klaster menjadi fragmen lokal yang rapuh. Kestabilan diuji memakai *80% subsampling* (`ARI = 0.9714`) dan *Leave-One-Quadrant-Out CV* (`Fold ARI = 0.9498`).

#### 6.2.6 Hasil Model  **[O → P]**

Konfigurasi terpilih menghasilkan `8` klaster padat (`662` sel: `C0` berisi tepat `249` sel nol identik dengan persistensi tak hingga, plus `7` klaster aktif `413` sel) dan **`191` sel *noise* `-1` (`22.39%`)**. Secara geospasial, sel `-1` justru berkorespondensi dengan **79.06% total hotspot (`12,262 / 15,510`)** dan sel-sel kronis berenergi tinggi yang terisolasi di ujung ekor distribusi 4D.

<p align="center">
  <img src="docs/assets/readme/fig_06_hdbscan_persistence_and_noise.png" alt="HDBSCAN Persistence and Spatial Noise Map" width="95%"/>
  <br/>
  <em><strong><code>FIG-06</code> ([fig_06_hdbscan_persistence_and_noise.png](docs/assets/readme/fig_06_hdbscan_persistence_and_noise.png)):</strong> Kiri: Kekuatan persistensi klaster <code>HDBSCAN</code> dari pohon terkondensasi (<code>C4</code> mendominasi stabilitas fisik pada <code>164.59</code>, sedangkan <code>C0</code> adalah <em>point-mass</em> 249 sel nol identik). Kanan: Sebaran geografis 8 klaster padat dan 191 sel noise <code>-1</code> (berwarna merah tua) yang menampung 79.06% hotspot Riau.</em>
</p>

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** **Improved Deep Embedded Clustering (`DEC / IDEC`)** berbasis `SymmetricAutoencoder` ([`src/models/dec_model.py`](src/models/dec_model.py))

**Jenis Deep Learning:**
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [x] **Autoencoder - untuk unsupervised** *(dipadukan dengan Student-$t$ Clustering Layer — DEC/IDEC)*
- [ ] Neural Collaborative Filtering - untuk recommender
- [ ] jenis deep learning lain yang digunakan dalam project

**Alasan Pemilihan:**  
Interaksi antara kepadatan hotspot, jumlah hari api, tahun aktif, dan energi radiasi FRP dapat membentuk batas non-linear di zona transisi (*Moderate* vs *High*). Arsitektur *Symmetric Autoencoder + Joint KL Refinement* (IDEC; Guo et al., 2017) memungkinkan pemetaan ke ruang laten non-linear 4D sekaligus mempertahankan kesetiaan struktur fitur input.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** Representasi manifold non-linear kontinyu melalui aktivasi `ReLU` dan bobot simetris yang diinisialisasi *Xavier Uniform* (bias nol) **tanpa `BatchNorm` dan tanpa `Dropout`**, sehingga struktur topologis jarak antar-sel pada data berukuran `n = 853` tetap utuh dan tidak terdistorsi oleh *noise* stokastik mini-batch.  
**Hypothesis space:** Pemetaan non-linear $f_\theta: \mathbb{R}^4 \to \mathbb{R}^4$ (Encoder) + rekonstruksi $g_\phi: \mathbb{R}^4 \to \mathbb{R}^4$ (Decoder) + pusat distribusi Student-$t$ $\boldsymbol{\mu} \in \mathbb{R}^{3 \times 4}$, dengan total kapasitas **`1,524` parameter dapat dilatih**.

**Deskripsi Layer (`SymmetricAutoencoder` + `ClusterLayer`):**

```mermaid
flowchart LR
    X["Input x (B, 4)<br/>log1p + StandardScaler"] --> E1["Linear(4→32) + ReLU<br/>(160 params)"]
    E1 --> E2["Linear(32→16) + ReLU<br/>(528 params)"]
    E2 --> Z["Latent Linear(16→4)<br/>z ∈ R^4 (68 params)<br/>[Encoder = 756 params]"]
    Z --> D1["Linear(4→16) + ReLU<br/>(80 params)"]
    D1 --> D2["Linear(16→32) + ReLU<br/>(544 params)"]
    D2 --> XH["Output Linear(32→4)<br/>x_hat (132 params)<br/>[Decoder = 756 params]"]
    Z --> ST["Student-t Cluster Layer<br/>k=3 centers μ ∈ R^(3×4) (12 params)<br/>q_ij & Target p_ij -> Loss KL + 0.1*MSE"]
```

| Komponen / Layer | Dimensi Input → Output | Aktivasi | Jumlah Parameter |
|---|---|---|---:|
| Encoder Layer 1 (`Linear`) | `4 → 32` | `ReLU` | 160 |
| Encoder Layer 2 (`Linear`) | `32 → 16` | `ReLU` | 528 |
| Encoder Latent (`Linear`) | `16 → 4` | `Linear` | 68 |
| Decoder Layer 1 (`Linear`) | `4 → 16` | `ReLU` | 80 |
| Decoder Layer 2 (`Linear`) | `16 → 32` | `ReLU` | 544 |
| Decoder Output (`Linear`) | `32 → 4` | `Linear` | 132 |
| Student-$t$ Cluster Centers ($\boldsymbol{\mu}$) | `k = 3, dim = 4` | Soft Student-$t$ ($\alpha=1.0$) | 12 |
| **Total Parameters** | — | — | **1,524** *(Trainable: **1,524**)* |

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** `(batch_size, 4)` dalam tipe tensor `torch.float32` (`853` sampel total).  
**Preprocessing khusus untuk DL:**
- Transformasi `log1p` pada 3 fitur miring kanan (`hotspot_density_km2`, `fire_days`, `frp_total_density_mw_km2`), diikuti `StandardScaler` di seluruh matriks fitur (atau di-*fit* hanya pada kuadran latih saat validasi *Leave-One-Quadrant-Out*).
- Tanpa augmentasi citra (*flip/rotation*) karena masukan berupa data tabular-spasial teragregasi.

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration (`config/models.yaml`):**
```text
- Optimizer: Adam (pretrain_lr = 0.001, finetune_lr = 0.0005)
- Loss function:
    Tahap 1 (Pretrain): MSE Reconstruction Loss ||x - x_hat||^2
    Tahap 2 (Joint IDEC): KL(P || Q) + gamma_recon * ||x - x_hat||^2 (alpha = 1.0, gamma_recon = 0.1)
- Metrics (Unsupervised): KL Loss, Reconstruction MSE, delta_label, Sil_Feature, Sil_Latent
- Batch size: 64
- Epochs: Pretrain = 120 epochs; Joint Fine-Tuning max_iter = 300 (early stop di epoch 200)
- Validation scheme: Sweep k = [3, 4, 5], 5-seed stability [42..404], 4-quadrant Spatial CV
- Callbacks / Early Stopping: Evaluasi delta_label tiap update_interval = 10 epoch; berhenti jika delta_label < tol (0.001)
- Regularisasi: Joint Autoencoder Reconstruction Penalty (gamma_recon = 0.1) mencegah latent feature drift
```

**Eksperimen optimasi (`k = 3`, termasuk ablasi terkontrol $\gamma_{\text{recon}}$):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi ($\gamma_{\text{recon}}$) | Epoch Konvergen | Final KL Loss | Final Recon MSE | `Sil_Feature` | `Sil_Latent` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`opt_baseline_lr5e4_bs64_g01` *(Terpilih)*** | `5e-4` | `64` | `0.1` (IDEC) | **200** | `0.0478` | **`0.0195`** | `0.4802` | `0.8777` |
| `opt_high_lr1e3_bs64_g01` | `1e-3` | `64` | `0.1` (IDEC) | 170 | `0.0341` | `0.0163` | `0.5024` | `0.9172` |
| `opt_pure_kl_lr5e4_bs32_g00` | `5e-4` | `32` | `0.0` (Pure KL) | 160 | `0.0372` | **`1.4256` *(drift!)*** | `0.5049` | `0.9101` |
| *Ablasi Terkontrol `gamma_0.00`* | `5e-4` | `64` | `0.0` (Pure KL) | 220 | `0.0436` | **`1.2812` *(drift!)*** | `0.4779` | `0.9012` |

> **Temuan Kunci Ablasi:** Menurunkan $\gamma_{\text{recon}} = 0.0$ membuat *Silhouette* laten naik semu menjadi `0.9012–0.9101`, tetapi memicu ***feature drift*** (MSE rekonstruksi melonjak **65–73× lipat** ke `1.2812`–`1.4256`). Menjaga $\gamma_{\text{recon}} = 0.1$ mempertahankan kesetiaan rekonstruksi (`0.0195`). Pada *sweep* $k \in \{3,4,5\}$, **`k = 3` (`composite = 0.6168`)** mengungguli `k = 4` (`0.5741`) dan `k = 5` (`0.5400`).

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** PyTorch
```python
import torch
import torch.nn as nn

# Ringkasan arsitektur & joint IDEC loss (src/models/dec_model.py)
class SymmetricAutoencoder(nn.Module):
    def __init__(self, input_dim=4, hidden_dims=[32, 16], latent_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(4, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 4),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

# Tahap 2 (Joint IDEC): L = KL(P || Q) + 0.1 * MSE(x_hat, x)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
`25.8602 detik` untuk konfigurasi terpilih (`120` epoch *pretraining* + `200` epoch *joint fine-tuning*).

**Computational Resource:**  
`NVIDIA GeForce RTX 4050 Laptop GPU` (CUDA) dengan dukungan *CPU fallback* otomatis (`torch` CPU pada Google Colab teruji `12.91 s` untuk 6-stage cached pipeline).

**Training History Visualization:**

<p align="center">
  <img src="reports/clustering/dec_training_history.png" alt="DEC Training History Pretraining and Joint Loss" width="49%"/>
  <img src="reports/clustering/dec_optimization_comparison.png" alt="DEC Optimization Comparison" width="49%"/>
  <br/>
  <img src="docs/assets/readme/fig_07_dec_latent_and_ablation.png" alt="DEC Latent Embeddings PCA and gamma ablation" width="95%"/>
  <br/>
  <em><strong>Bukti Optimasi DEC (<code>MOD-DEC-01</code>, <code>MOD-DEC-02</code> & <code>FIG-07</code>):</strong> Kiri-atas: kurva penurunan MSE pretraining (120 epoch) dan dinamika KL vs Reconstruction MSE (200 epoch). Kanan-atas: dampak konfigurasi optimasi & kolaps MSE saat <code>γ_recon = 0.0</code>. Bawah (<code>FIG-07</code>): proyeksi PCA embedding laten z 4D, sweep <code>k=3..5</code>, dan bukti drift ablasi <code>γ_recon</code>.</em>
</p>

**Analisis Training:**
- **Apakah model mengalami overfitting?** Tidak parah secara spasial (*generalization gap* Silhouette pada 4 kuadran `Leave-One-Quadrant-Out` hanya **`-0.0135`**). Namun, kapasitas neural memperlihatkan sensitivitas terhadap *random seed* GPU (`5-seed ARI = 0.6877`).
- **Apakah model sudah converge?** Ya. Pada *pretraining*, MSE rekonstruksi turun mulus dari **`1.057939` → `0.000843`** (`120` epoch). Pada *joint fine-tuning*, model konvergen tepat pada **epoch `200`** saat `delta_label = 0.000000 < tol (0.001)` (`KL = 0.047777`, `Recon MSE = 0.019528`).
- **Apakah perlu lebih banyak epoch?** Tidak; batas `finetune_max_iter = 300` tidak perlu dihabiskan karena kriteria penghentian dini sudah terpenuhi di epoch `200`.
- **Apakah learning rate sesuai?** Ya. `pretrain_lr = 1e-3` dan `finetune_lr = 5e-4` menghasilkan penurunan kurva *loss* yang halus dan stabil tanpa osilasi maupun ledakan gradien.

#### 6.3.7 Model Summary
```text
SymmetricAutoencoder + IDEC ClusterLayer (k=3, alpha=1.0, gamma_recon=0.1)
===========================================================================
Layer (type)                        Output Shape              Param #
===========================================================================
encoder.0 (Linear 4 -> 32 + ReLU)   [B, 32]                       160
encoder.2 (Linear 32 -> 16 + ReLU)  [B, 16]                       528
encoder.4 (Linear 16 -> 4)          [B, 4]                         68
decoder.0 (Linear 4 -> 16 + ReLU)   [B, 16]                        80
decoder.2 (Linear 16 -> 32 + ReLU)  [B, 32]                       544
decoder.4 (Linear 32 -> 4)          [B, 4]                        132
cluster_centers (Parameter 3 x 4)   [3, 4]                         12
===========================================================================
Total params: 1,524  |  Trainable params: 1,524  |  Non-trainable: 0
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

Karena permasalahan FIREGUARD ID bersifat **Unsupervised Spatial Clustering** tanpa label kebenaran dasar (*ground-truth* kejadian kebakaran terverifikasi), metrik klasifikasi terawasi (*Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix*) **tidak berlaku dan tidak difabrikasi**. Evaluasi menggunakan metrik resmi *Clustering* dan stabilitas spasial:

- **Silhouette Score (`Sil`, rentang `[-1, 1]`, makin tinggi makin baik):** Mengukur seberapa rapat sel di dalam klasternya dibanding jaraknya ke klaster terdekat.
- **Davies-Bouldin Index (`DBI`, makin rendah makin baik):** Rasio sebaran internal klaster terhadap jarak antar-centroid klaster.
- **Calinski-Harabasz Index (`CHI`, makin tinggi makin baik):** Rasio dispersi antar-klaster terhadap dispersi intra-klaster.
- **Multi-Seed / Subsample ARI & NMI (`[0, 1]`):** Konsistensi pengelompokan lintas *seed* (`[42, 101, 202, 303, 404]`) dan *80% subsampling*.
- **Spatial-Block Transfer ARI (`Leave-One-Quadrant-Out`) & Neighbor Concordance (Lift):** Mengukur seberapa baik model menggeneralisasi partisi ke kuadran geografis baru (`NE, NW, SE, SW`) serta keselarasan klaster dengan sel tetangga (*queen-contiguity*).

**Justifikasi pemilihan metrik:** Seluruh metrik di atas selaras dengan *Objective* proyek (memetakan pola kerentanan spasial secara konsisten dan dapat direproduksi antar wilayah Riau). Evaluasi juga menerapkan **disiplin *Dual-Space*** (memisahkan metrik di *Feature Space* asli vs *Latent Space* DEC serta cakupan penuh `853` sel vs subset non-noise HDBSCAN).

### 7.2 Hasil Evaluasi Model (pada Hold-Out Spatial Quadrants & Evaluasi Menyeluruh)

> Transferabilitas dan *generalization gap* dievaluasi pada **4 blok kuadran geografis *hold-out*** (`NE=150`, `NW=281`, `SE=293`, `SW=129`) di mana `StandardScaler` hanya di-*fit* pada 3 kuadran latih.

#### 7.2.1 Model 1 (Baseline — `K-Means, k=3`)

```text
- Silhouette (Feature, 853 sel): 0.5442
- Davies-Bouldin Index (DBI):    0.7144
- Calinski-Harabasz Index (CHI): 1,261.72
- Multi-Seed Stability ARI:      1.0000 (5 seeds)
- Spatial Hold-Out Mean ARI:     0.9725 (Gap Silhouette: -0.0062)
- Neighbor Concordance (Lift):   0.5545 (1.288x)
```
Seluruh `853` sel mendapat penugasan jelas: klaster kronis `C2` (`78` sel / `9.14%`) menampung `62.60%` hotspot (`9,709` deteksi).

#### 7.2.2 Model 2 (Advanced/ML — `HDBSCAN, mcs=15, ms=10, eom`)

```text
- Silhouette (Non-Noise 662 sel): 0.6433*  (22.39% / 191 sel noise = -1 dikeluarkan)
- Davies-Bouldin Index (DBI):     0.8829*
- Calinski-Harabasz Index (CHI):  1,656.86*
- Subsample Stability ARI (80%):  0.9714
- Spatial Hold-Out Mean ARI:      0.9498
- Neighbor Concordance (Lift):    0.3057 (1.478x)
```
**Temuan Kritis Noise (`-1`):** `191` sel berlabel `-1` mengandung **`12,262` dari `15,510` deteksi (`79.06%`)** dan mencakup **`20 / 20` (100%)** sel prioritas teratas di [`top20_priority_zones.csv`](reports/prioritization/top20_priority_zones.csv).

#### 7.2.3 Model 3 (Deep Learning — `DEC / IDEC, dim=4, k=3, gamma_recon=0.1`)

```text
- Silhouette (Feature Space, 853 sel): 0.4802  |  Silhouette (Latent Space Z): 0.8777
- Davies-Bouldin Index (Feature):      0.8478  |  DBI (Latent Space Z):         0.2068
- Calinski-Harabasz Index (Feature):   969.65
- Multi-Seed Stability ARI (5 CUDA):   0.6877 (rentang varians CUDA ~0.6858-0.6877)
- Spatial Hold-Out Mean ARI:           0.8807 (Gap Silhouette: -0.0135)
- Neighbor Concordance (Lift):         0.5144 (1.321x)
```
**Matriks Kontingensi & Contoh Sel Divergen (`K-Means vs DEC`, pengganti Confusion Matrix untuk klastering tanpa label):**  
Kedua model sepakat di **`745 / 853` sel (`87.34%`, `ARI = 0.7700`)** dan berselisih pada `108` sel batas di zona transisi `Moderate -> High` (contoh top divergen: `GRID_0249` [`NW`, `73` hotspot, `69` fire days, `5` yr], `GRID_0586` [`SE`, `68` hotspot], `GRID_0526` [`SE`, `67` hotspot], `GRID_0056` [`NW`, `59` hotspot], `GRID_0087` [`NW`, `58` hotspot] — semuanya berlabel `Moderate` pada K-Means, `High` pada DEC, dan `-1` pada HDBSCAN).

### 7.3 Perbandingan Ketiga Model

| Model & Konfigurasi Terpilih | # Klaster | Noise | Cakupan Sampel (`Metric Scope`) | Sil (Feature) | DBI (Feature) | CHI (Feature) | Sil / DBI (Latent) | Multi-Seed / Subsample ARI | Spatial Fold ARI | Neighbor Concordance (Lift) | Train / Infer (s) |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|---:|
| **Baseline (`K-Means k=3`)** | **3** | **0.0%** | **Seluruh `853` sel** (`Euclidean`) | 0.5442 | **0.7144** | 1,261.72 | — | **1.0000** *(5 seed)* | **0.9725** | **0.5545** (`1.288×`) | 0.2929 / 0.0039 |
| **Advanced (`HDBSCAN 15,10,eom`)** | 8 | 22.39% | **Hanya `662/853` non-noise** *(191 noise=`-1`)* | **0.6433\*** | 0.8829\* | **1,656.86\*** | — | 0.9714 *(80% sub)* | 0.9498 | 0.3057 (`1.478×`) | **0.0150** / **0.0012** |
| **Deep Learning (`DEC / IDEC`)** | 3 | **0.0%** | **Seluruh `853` sel** (`Feature` vs `Latent Z`) | 0.4802 | 0.8478 | 969.65 | **0.8777 / 0.2068** | 0.6877 *(5 seed CUDA)* | 0.8807 | 0.5144 (`1.321×`) | 25.8602 / 0.0016 |

> [!WARNING]
> **Peringatan Perbandingan Lintas-Model:**
> 1. **Klaim Silhouette HDBSCAN (`0.6433\*`)** dihitung setelah mengeluarkan **191 sel noise (`22.39%`)** yang membuang titik-titik transisi tersulit; membandingkannya secara mentah dengan K-Means (`0.5442`) pada keseluruhan `853` sel tidak setara secara matematis.
> 2. **Klaim Silhouette Laten DEC (`0.8777`)** berasal dari ruang embedding non-linear $Z \in \mathbb{R}^4$ yang dioptimasi oleh Student-$t$ KL, bukan ruang fitur asli (`0.4802`).

<p align="center">
  <img src="reports/clustering/model_comparison_plots.png" alt="Unified Quantitative Model Comparison Plots" width="49%"/>
  <img src="reports/clustering/spatial_clusters_comparison.png" alt="Spatial Clusters Comparison K-Means vs HDBSCAN vs DEC" width="49%"/>
  <br/>
  <em><strong><code>EVAL-01</code> & <code>EVAL-02</code> ([model_comparison_plots.png](reports/clustering/model_comparison_plots.png), [spatial_clusters_comparison.png](reports/clustering/spatial_clusters_comparison.png)):</strong> Kiri: Perbandingan metrik dual-space, stabilitas replikasi, dan transfer spasial. Kanan: Peta sebaran klaster berdampingan antara K-Means (3 zona penuh), HDBSCAN (8 kantong padat + sel abu-abu/noise), dan DEC (perluasan batas klaster menengah/tinggi).</em>
</p>

### 7.4 Analisis Hasil

1. **Model Terbaik:**  
   **`K-Means (k=3)`** ditetapkan sebagai **Primary Operational Baseline** karena menjadi satu-satunya model dengan **cakupan penuh 100% (`853` sel)**, **DBI terbaik (`0.7144`)**, **reproduksibilitas sempurna (`Seed ARI = 1.0000`)**, dan **transferabilitas geografis tertinggi (`Spatial ARI = 0.9725`)**. **`HDBSCAN (15, 10, eom)`** ditetapkan sebagai **Secondary Diagnostic Anomaly Model** untuk mendeteksi zona ekstrem (`-1`), sedangkan **`DEC/IDEC`** berperan sebagai **Deep Representation Benchmark**.

2. **Perbandingan dengan Baseline:**  
   Dibandingkan baseline `K-Means (k=3)`, HDBSCAN menemukan granularitas lebih halus (`8` kantong kepadatan + pemisahan `249` sel nol murni), sedangkan DEC memperketat separasi di ruang laten (`Sil_Z = 0.8777`) dan memperluas kelompok *High* dari `78` sel (K-Means) menjadi `169` sel (`81.35%` hotspot).

3. **Trade-off:**  
   - `K-Means` (`0.2929 s`) mengorbankan fleksibilitas bentuk batas non-linear demi stabilitas sempurna (`1.0000`) dan cakupan 100%.
   - `HDBSCAN` (`0.0150 s`, tercepat) meraih kepadatan inti sangat murni (`0.6433*`) namun mengorbankan `22.39%` cakupan wilayah ke label `-1`.
   - `DEC/IDEC` (`25.8602 s`, ~88× lebih lama dari K-Means) menghasilkan pemisahan laten tajam (`0.8777`) tetapi mengorbankan stabilitas seed GPU (`0.6877`) dan separasi ruang fitur asli (`0.4802`).

4. **Error Analysis (`error_analysis_report.md`):**  
   Ketidaksepakatan `K-Means vs DEC` terjadi di **`108` sel batas (`12.66%`)** yang terpusat di zona transisi `Moderate -> High` (`90` sel Moderate K-Means dipindahkan DEC ke High, dengan rata-rata `18–31` hari api; hampir tidak ada loncatan ekstrem `Low <-> High`). Sementara itu, analisis *noise* membuktikan **191 sel `-1` HDBSCAN bukan zona aman**, melainkan menampung **79.06% total hotspot** — temuan langsung yang menggerakkan desain **3 opsi kebijakan `-1`** pada Simulator 3D v3.

<p align="center">
  <img src="docs/assets/readme/fig_09_error_disagreement_analysis.png" alt="K-Means vs DEC Disagreement Analysis" width="95%"/>
  <br/>
  <em><strong><code>FIG-09</code> ([fig_09_error_disagreement_analysis.png](docs/assets/readme/fig_09_error_disagreement_analysis.png)):</strong> Sebaran spasial 108 sel divergen batas <code>K-Means vs DEC</code>, matriks kontingensi penugasan (<code>87.34%</code> sepakat), serta profil fitur fisik zona perselisihan di daerah transisi antara kelas Moderate dan High.</em>
</p>

5. **Overfitting/Underfitting & Generalization Gap (*Leave-One-Quadrant-Out*):**

| Kuadran Diuji (`Hold-Out`) | `N Test` | `K-Means` Transfer ARI (`Test Sil`) | `HDBSCAN` Fold ARI vs Full | `DEC` Transfer ARI (`Test Sil_X / Sil_Z`) |
|---|---:|---:|---:|---:|
| **NE** *(Timur Laut)* | 150 | 0.9671 (`0.5590`) | 0.9850 | 0.9192 (`0.5000 / 0.8101`) |
| **NW** *(Barat Laut)* | 281 | 0.9290 (`0.5048`) | 0.9150 | 0.8854 (`0.4427 / 0.6577`) |
| **SE** *(Tenggara)* | 293 | 0.9939 (`0.5667`) | 0.9125 | **0.9458** (`0.5112 / 0.7724`) |
| **SW** *(Barat Daya)* | 129 | **1.0000** (`0.5183`) | **0.9866** | 0.7723 (`0.5330 / 0.7803`) |
| **Rata-Rata 4 Fold** | **853** | **0.9725** (`gap = -0.0062`) | **0.9498** | **0.8807** (`gap = -0.0135`) |

Rata-rata *generalization gap* Silhouette (`Test - Train`) sangat kecil: **`-0.0062` (K-Means)** dan **`-0.0135` (DEC)**, membuktikan model tidak mengalami *overfitting* maupun *underfitting* saat diterapkan ke wilayah Riau yang ditahan. Penurunan ringan di `NW` disebabkan tingginya konsentrasi lahan gambut pesisir kronis di kuadran tersebut, sementara penurunan DEC di `SW` (`0.7723`) dipicu minimnya sel kronis di Bukit Barisan (`5` sel `C2`).

<p align="center">
  <img src="docs/assets/readme/fig_08_spatial_validation_and_gap.png" alt="Spatial Validation Generalization Gap Runtime and Ablation" width="95%"/>
  <br/>
  <em><strong><code>FIG-08</code> ([fig_08_spatial_validation_and_gap.png](docs/assets/readme/fig_08_spatial_validation_and_gap.png)):</strong> Stabilitas transferabilitas spasial antar-kuadran (<code>NE/NW/SE/SW</code>), <em>generalization gap</em> internal yang sempit, trade-off waktu training CUDA vs CPU, serta bukti kuantitatif kejatuhan separabilitas jika mencampur 11 fitur lingkungan mentah.</em>
</p>

6. **Kesesuaian Inductive Bias:**  
   - **K-Means (`Euclidean spherical Voronoi`):** Terbukti paling sesuai sebagai model operasional utama karena transformasi `log1p + StandardScaler` menciptakan gradien intensitas-persistensi yang cukup teratur secara global.
   - **HDBSCAN (`Dense-core mutual reachability`):** Bias kepadatan lokal tepat untuk mengisolasi klaster nol-deteksi (`249` sel) dan sub-rezim homogen, tetapi menyebabkan sel-sel ekstrem di ekor jarang terklasifikasi sebagai *noise* (`-1`).
   - **DEC (`Nonlinear AE + Student-t KL`):** Efektif memadatkan manifold laten 4D (`Sil_Z = 0.8777`), namun pada jumlah sampel sedang (`n = 853`) dengan 4 fitur terkurasi, kapasitas neural `1,524` parameter sedikit mengorbankan stabilitas seed (`0.6877`).

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi `[P]` | Tahap yang Diperbaiki | Tindakan | Dampak Terukur pada Metrik / Validitas |
|---|---|---|---|
| Fitur `high_conf_count` berpotensi membocorkan metadata QA ke klaster; `active_months_count` berkorelasi `r = 0.974` dengan `fire_days` | **`[L]` Data Preparation (`v2.0.0`)** | Hapus `high_conf_count` & `active_months_count` dari matriks klasterisasi dan terapkan `validate_no_leakage_columns()` | Zero QA leakage; seluruh `853` sel & `15,510` hotspot terwakili tanpa kolinearitas berlebih |
| Penambahan 7 fitur lingkungan (`v2.1.0-extended`, `853 × 11`: DEM, T2M, Soil Moisture, Precip, MODIS Forest/Shrub) diuji terhadap baseline 4-fitur | **`[L → M → O]` Feature Ablation** | Bandingkan skema `4-fitur` vs `11-fitur` pada K-Means & HDBSCAN; pertahankan skema `4-fitur` terkunci | Pada `11-fitur`, K-Means `Sil` anjlok **`0.5442 → 0.2219`**, `DBI` memburuk **`0.7144 → 1.4428`**, `CHI` jatuh **`1,261.7 → 242.8`**, & noise HDBSCAN meledak **`22.39% → 75.15%`** (`641/853` sel) |
| Optimasi KL murni pada DEC (`gamma_recon = 0.0`) memicu *feature drift* ekstrem (`Recon MSE = 1.4256` [`bs=32`] & `1.2812` [`bs=64`]) | **`[O]` Regularisasi DEC** | Terapkan *joint IDEC loss* (`gamma_recon = 0.1`) & *sweep* `lr` (`5e-4` vs `1e-3`) | `Recon MSE` turun **65–73×** menjadi **`0.0195`** pada konvergensi `200` epoch dengan `Latent Sil = 0.8777` |

---

## 8. [OR + v3] DECISION SUPPORT, OPTIMASI 6 MODUL MILP & 3D DEPLOYMENT SIMULATOR

### 8.1 Penilaian Kerentanan Relatif Pasca-Klasterisasi (*Post-Hoc Vulnerability Profiling*)

Di tahap **Decision Support**, seluruh 15 profil klaster (`3` K-Means + `8 & 1` HDBSCAN + `3` DEC dalam [`cluster_profiles.csv`](reports/vulnerability/cluster_profiles.csv)) diprofilkan dan diberikan label kategori relatif deskriptif (bukan probabilitas):

| Model | Cluster ID | Label Deskriptif *Post-Hoc* | Jumlah Sel (`%`) | Total Hotspot (`%`) | Mean Density (`/km²`) | Mean Fire Days | Mean Active Years | Mean FRP Density (`MW/km²`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **K-Means** | `C1` | **Low Observed Activity** *(249 sel nol)* | 446 (52.29%) | 470 (3.03%) | 0.0127 | 0.79 | 0.58 | 0.0607 |
| **K-Means** | `C0` | **Moderate / Recurrent** | 329 (38.57%) | 5,331 (34.37%) | 0.1497 | 10.63 | 3.47 | 0.7278 |
| **K-Means** | `C2` | **High / Chronic-Intense** | 78 (9.14%) | **9,709 (62.60%)** | **1.2520** | **43.92** | **4.12** | **8.4375** |
| **DEC** | `C0` | Low Observed Activity *(249 sel nol)* | 444 (52.05%) | 460 (2.97%) | 0.0099 | 0.82 | 0.59 | 0.0406 |
| **DEC** | `C1` | Moderate / Recurrent | 240 (28.14%) | 2,433 (15.69%) | 0.0910 | 7.60 | 3.25 | 0.3985 |
| **DEC** | `C2` | High / Chronic-Intense | 169 (19.81%) | **12,617 (81.35%)** | 0.7476 | 30.10 | 4.01 | 4.7987 |
| **HDBSCAN** | `0` | *Zero-Detection Core* (`point-mass`) | 249 (29.19%) | 0 (0.00%) | 0.0000 | 0.00 | 0.00 | 0.0000 |
| **HDBSCAN** | `1..7` | *7 Klaster Kepadatan Aktif (1–5 yr)* | 413 (48.42%) | 3,248 (20.94%) | 0.0123–0.1705 | 1.00–15.07 | 1.0–5.0 | 0.0621–0.7003 |
| **HDBSCAN** | **`-1`** | **High-Intensity / Transitional Outliers** | **191 (22.39%)** | **12,262 (79.06%)** | **0.6496** | **25.46** | **3.30** | **4.1950** |

<p align="center">
  <img src="reports/vulnerability/vulnerability_class_profiles.png" alt="Vulnerability Class Boxplots" width="49%"/>
  <img src="docs/assets/readme/map_04_vulnerability_assessment.png" alt="Leaflet Vulnerability Map" width="49%"/>
  <br/>
  <img src="docs/assets/readme/fig_12_cluster_profile_heatmap.png" alt="Cluster Profile Heatmap and Vulnerability Overlay" width="95%"/>
  <br/>
  <em><strong><code>VULN-01</code>, <code>MAP-04</code> & <code>FIG-12</code> ([vulnerability_class_profiles.png](reports/vulnerability/vulnerability_class_profiles.png), [fig_12_cluster_profile_heatmap.png](docs/assets/readme/fig_12_cluster_profile_heatmap.png)):</strong> Distribusi logaritmik keempat fitur antar-klaster (<code>VULN-01</code>), peta kelas kerentanan relatif dengan overlay QA untuk 249 sel nol deteksi (<code>MAP-04</code>), dan matriks heatmap 15 klaster K-Means/HDBSCAN/DEC (<code>FIG-12</code>).</em>
</p>

### 8.2 Prioritisasi Spasial 4-Faktor & Analisis Sensitivitas Bobot

Fungsi [`prioritizer.py`](src/prioritization/prioritizer.py) menyusun peringkat seluruh 853 sel melalui indeks komposit (`total priority_score = 362.6335`):
$$\text{Priority Score}_i = 0.45 \cdot F_{\text{vuln}}(i) + 0.25 \cdot F_{\text{persist}}(i) + 0.20 \cdot F_{\text{corridor}}(i) + 0.10 \cdot F_{\text{remoteness}}(i)$$

| Tier Prioritas | Jumlah Sel | Porsi (%) | Zona Contoh Top-5 & Uji Sensitivitas 4 Skenario Bobot |
|---|---:|---:|---|
| **Tier 1 (Critical — Top 10%)** | **85** | 9.96% | **#1 `GRID_0033`** (`NW`, `0.9101`, `182` hot), **#2 `GRID_0575`** (`SE`, `0.9061`), **#3 `GRID_0034`** (`NW`, `0.9060`), **#4 `GRID_0091`** (`NW`, `0.9015`), **#5 `GRID_0548`** (`SE`, `0.8930`). *(Catatan: 20 dari 20 peringkat puncak berstatus `is_hdbscan_noise = True`!)* |
| **Tier 2 (High — Top 10–25%)** | **128** | 15.01% | **Sensitivitas Ranking ([`sensitivity_analysis.csv`](reports/prioritization/sensitivity_analysis.csv)):** |
| **Tier 3 (Elevated — Top 25–50%)** | **213** | 24.97% | • `vulnerability_dominant (0.70/0.15/0.10/0.05)`: $\rho = 0.9965$, Top-85 Jaccard $= 0.7526$ |
| **Tier 4 (Baseline — Bottom 50%)** | **427** | 50.06% | • `corridor_containment (0.35/0.20/0.35/0.10)`: $\rho = 0.9935$, Top-85 Jaccard $= 0.8085$<br/>• `remote_access_focus (0.40/0.20/0.15/0.25)`: $\rho = 0.9874$, Top-85 Jaccard $= 0.7172$ |

<p align="center">
  <img src="docs/assets/readme/fig_10_prioritization_and_sensitivity.png" alt="Spatial Prioritization Tiers and Weight Sensitivity" width="49%"/>
  <img src="docs/assets/readme/map_05_spatial_prioritization.png" alt="Leaflet Prioritization Map" width="49%"/>
  <br/>
  <em><strong><code>FIG-10</code> & <code>MAP-05</code> ([fig_10_prioritization_and_sensitivity.png](docs/assets/readme/fig_10_prioritization_and_sensitivity.png), [map_05_spatial_prioritization.png](docs/assets/readme/map_05_spatial_prioritization.png)):</strong> Distribusi skor 4 faktor dan kekokohan peringkat antar-4 skenario pembobotan ($\rho \ge 0.9874$) beserta peta interaktif Leaflet pembagian Tier 1–4.</em>
</p>

### 8.3 Enam Modul Optimasi Operasional MILP/MCLP HiGHS (`SYNTHETIC_SCENARIO`)

Seluruh 6 modul optimasi di [`src/optimization/`](src/optimization/base_location.py) diselesaikan eksak (`gap = 0`, `HiGHS Status 7: Optimal`) oleh `scipy.optimize.milp` berdasar skenario perencanaan sintetis di [`config/optimization.yaml`](config/optimization.yaml) (`is_synthetic_scenario=True`):

| Modul | Formulasi & Solver | Hasil Optimal Terverifikasi vs Baseline | Batasan & Uji *Infeasibility* |
|---|---|---|---|
| **M1 — Base Location (`MCLP`)** | Pilih $p=10$ markas dari 40 kandidat memaksimalkan cakupan prioritas dalam jarak jalan efektif `haversine × 1.35 <= 35 km` (`60 min @ 45 km/h`) | Mencakup **202 / 853 sel (`23.68%`)**, **121.83 / 362.63 skor (`33.59%`)**, dan **38 / 85 Tier-1 (`44.71%`)** (`mean travel 92.78 min`). Mengungguli *top-p greedy* (`19.95%` / `115` sel) & *uniform blocks* (`25.36%` / `163` sel) | Sweep `p=5..15` naikkan cakupan skor `17.75% → 47.37%`. Uji tak layak `p=5, min_coverage=99%` terkonfirmasi *HiGHS Status 8 Infeasible* |
| **M2 — Base Capacity & Storage** | Pilih tier `{Small, Medium, Large}` per markas aktif (`min_capex >= 20,200M`) | Default `32,000M CAPEX` mencapai optimal **31,800M** (`1 Small, 6 Medium, 3 Large`), kapasitas **1,060** (utilisasi rata-rata `39.04%`, `530` unit storage) | Uji tak layak **`CAPEX 18,000M`** (< lantai `20,200M`) & **demand shock `3×`** (> max `160` tier Large) terdeteksi *Infeasible*. *(Catatan v3 default anggaran `65B` memilih floor minimal biaya `20,200M`)* |
| **M3 — Fleet & Equipment** | Alokasikan **`24` fire truck**, **`18` tanker**, **`60` pump** ke markas aktif | Cakupan demand penuh **`100.0%` (`362.6335`, `0.0` tak terpenuhi)** vs strategi bagi-rata baseline **`90.18%` (`35.63` defisit di `3` markas)** | Mengasumsikan matriks armada terpusat tersedia untuk redistribusi bebas antar markas |
| **M4 — Crew Shift & Safety** | Jadwalkan hingga **`320` kru** (`max 40/base`, `2 shift`, `min 2 spesialis pompa/base`) | Menugaskan **`298 / 320` kru** untuk **`100.0%` demand** dengan **`0` pelanggaran keselamatan** vs uniform baseline **`82.44%` (`63.69` defisit di `6` markas)** | **Rekonsiliasi v3:** Pada eksekusi M3+M4 *decoupled* di v3 default Mode A, alokasi armada M3 yang tak dibatasi cap kru M4 (`40`) menyebabkan status `PARTIALLY_FEASIBLE` (**286 kru**, **`9.66` unstaffed** di `GRID_0820`) |
| **M5 — Comms Relay Network** | Tempatkan maks **`8` menara relay** (`55 km` zona/base; **`110 km` backbone** ke hub `RELAY_CAND_26` Pekanbaru) | Mencakup **10 / 10 markas (`100%`)**, **484 / 853 zona**, **64.77% skor prioritas** (`60/85` Tier-1), terhubung dalam **1 komponen backbone** (vs `5` komponen terputus pada baseline `naïve`) | **Bukti Infeasibilitas RF:** Rantai ketat **`55 km` relay-ke-relay** mengalami celah **`55.60 km`** memisahkan komponen utara-selatan (`HiGHS Status 8`); model RF masih isotropik bebas halangan DEM/kanopi |
| **M6 — Integrated Budget Pareto** | Optimasi serentak lokasi, tier, armada, kru & relay pada **5 anggaran (`15B, 25B, 35B, 50B, 65B IDR`)** | **15B:** `4` base, `43.98%` demand, `14.08%` rapid 35 km (`+27.43 pp` vs baseline) → **25B:** `63.42%` → **35B:** `78.87%` → **50B:** `92.66%` → **65B:** `10` base, **`100.0%`** regional & **`33.59%`** rapid 35 km (`61,862M` terpakai) | Semua anggaran termasuk OPEX tahunan bersifat sintetis ilustratif (`+27.43 s.d. +40.73 pp` keunggulan atas alokasi proporsional naif) |

<p align="center">
  <img src="docs/assets/readme/fig_11_optimization_m1_to_m6.png" alt="Optimization Modules 1 to 6 Sweeps and Pareto Curve" width="95%"/>
  <br/>
  <img src="docs/assets/readme/fig_11b_optimized_infrastructure_map.png" alt="Spatial Map of M1 M2 Tiers and M5 Relay Network" width="49%"/>
  <img src="docs/assets/readme/map_08_coverage_comparison.png" alt="Leaflet Coverage Comparison and Pareto Map" width="49%"/>
  <br/>
  <em><strong><code>FIG-11</code>, <code>FIG-11B</code> & <code>MAP-08</code>:</strong> Kurva sweep kapasitas, armada/kru, dan Pareto M6 (<code>FIG-11</code>); pemetaan bersih posisi 10 markas M1/tier M2 & 8 relay M5 langsung dari keluaran Parquet (<code>FIG-11B</code>); serta peta perbandingan cakupan MCLP vs baseline pada Leaflet (<code>MAP-08</code>).</em>
</p>

> [!CAUTION]
> **Transparansi Bug Visual pada `outputs/maps/07_optimized_infrastructure.html`:** Audit langsung di Chromium headless mendeteksi bahwa berkas HTML [`07_optimized_infrastructure.html`](outputs/maps/07_optimized_infrastructure.html) mengalami galat JavaScript `Invalid LatLng object: (0.9367, undefined)` akibat kesalahan penamaan atribut `g.lon_rep_lon` (seharusnya `g.land_rep_lon`) di `src/visualization/maps.py`. Bug tersebut direproduksi juga ketika Halaman 8 (`APP-P08`) menyematkan peta `07`. Untuk mempertahankan integritas checksum `outputs/` lama tanpa mutasi tidak berizin, dokumentasi ini menggunakan [`fig_11b_optimized_infrastructure_map.png`](docs/assets/readme/fig_11b_optimized_infrastructure_map.png) (dirender langsung dari berkas Parquet M1/M2/M5) dan [`map_08_coverage_comparison.png`](docs/assets/readme/map_08_coverage_comparison.png) (`0` error JS).

### 8.4 Dashboard Terintegrasi 12 Halaman & REST API

Aplikasi Streamlit (`streamlit run src/application/app.py`) menyatukan seluruh hasil riset v2 dan Simulator 3D v3 ke dalam **12 halaman interaktif** ([`PAGE_NAMES`](src/application/state/session_state.py)) plus layanan FastAPI 5-endpoint di [`src/application/app.py`](src/application/app.py):

| Halaman | Modul Sumber | Konten & Artefak yang Ditampilkan |
|---|---|---|
| **P01 — Executive Overview** | [`p01_overview.py`](src/application/pages/p01_overview.py) | Ringkasan KPI (`853` grid, `15,510` deteksi, `249` zero-cells, `85` Tier-1), banner guardrails, distribusi tier, status 10 sumber, & slot video *(catatan: sub-caption masih berlabel `v2`)* |
| **P02 — Dataset Explorer** | [`p02_dataset_explorer.py`](src/application/pages/p02_dataset_explorer.py) | Eksplorasi matriks fitur, missingness jujur pesisir, & korelasi logaritmik/mentah |
| **P03 — EDA & Spatial Analysis** | [`p03_eda_spatial.py`](src/application/pages/p03_eda_spatial.py) | Ringkasan Phase 4 (`Moran's I=0.2020`), filter blok kuadran/tahun/zero-cell interaktif, 5 grafik EDA |
| **P04 — Model Design** | [`p04_model_design.py`](src/application/pages/p04_model_design.py) | Penjelasan arsitektur K-Means, HDBSCAN, dan Symmetric Autoencoder DEC (`1,524` parameter) |
| **P05 — Model Optimization** | [`p05_model_optimization.py`](src/application/pages/p05_model_optimization.py) | 3 Tab interaktif: kurva pretrain/fine-tune DEC (`200` epoch CUDA), sweep K-Means `k=2..8`, tabel 120-run HDBSCAN |
| **P06 — Model Evaluation** | [`p06_model_evaluation.py`](src/application/pages/p06_model_evaluation.py) | Matriks perbandingan dual-space `model_comparison.csv`, chart stabilitas/transferabilitas, & 4 laporan analisis validasi |
| **P07 — Vulnerability & Prioritization** | [`p07_vulnerability_prioritization.py`](src/application/pages/p07_vulnerability_prioritization.py) | Tabel 15 profil klaster, konkordansi K-Means vs DEC (`87.34%`), skor 4 faktor, dan sensitivitas bobot |
| **P08 — Infrastructure Optimization** | [`p08_optimization.py`](src/application/pages/p08_optimization.py) | Eksplorasi interaktif seluruh 6 modul HiGHS MILP dengan peringatan sintetis (`is_synthetic_scenario=True`) |
| **P09 — Geospatial Map Explorer** | [`p09_map_explorer.py`](src/application/pages/p09_map_explorer.py) | Pemilih 8 peta Leaflet interaktif (`01_historical_hotspots.html` s.d. `08_coverage_comparison.html`) |
| **P10 — Reproducibility & Environment** | [`p10_reproducibility.py`](src/application/pages/p10_reproducibility.py) | Informasi versi library, status GPU CUDA, manifest run, dan hash SHA-256 artefak |
| **P11 — Report Evidence Center** | [`p11_report_evidence.py`](src/application/pages/p11_report_evidence.py) | Pembaca terpadu dokumen metodologi, laporan akademik L–M–O–P, dan audit v3 |
| **P12 — 3D Strategic Deployment Simulator** | [`p12_3d_deployment_simulator.py`](src/application/pages/p12_3d_deployment_simulator.py) | **Pusat Komando Geospasial 3D v3**: penempatan markas interaktif, switching 3 model ML, evaluasi anggaran/kru/komunikasi & komparasi skenario |

*Endpoint FastAPI pendamping (`uvicorn src.application.app:api`):* `GET /health`, `GET /metrics/models`, `GET /clusters/{grid_id}`, `GET /priorities`, dan `GET /optimization/summary`.

<p align="center">
  <img src="docs/assets/readme/app_p01_overview.png" alt="Page 1 Executive Overview" width="48%"/>
  <img src="docs/assets/readme/app_p03_eda.png" alt="Page 3 EDA" width="48%"/>
  <br/>
  <img src="docs/assets/readme/app_p05_optimization.png" alt="Page 5 Model Optimization" width="48%"/>
  <img src="docs/assets/readme/app_p06_evaluation.png" alt="Page 6 Model Evaluation" width="48%"/>
  <br/>
  <img src="docs/assets/readme/app_p07_vulnerability.png" alt="Page 7 Vulnerability" width="48%"/>
  <img src="docs/assets/readme/app_p08_optimization.png" alt="Page 8 Infrastructure Optimization" width="48%"/>
  <br/>
  <img src="docs/assets/readme/app_p09_map_explorer.png" alt="Page 9 Geospatial Map Explorer" width="72%"/>
  <br/>
  <em><strong>Tangkapan Layar Halaman Dashboard (<code>APP-P01, P03, P05, P06, P07, P08, P09</code>):</strong> Direkam langsung oleh [capture_dashboard_screenshots.py](scripts/documentation/capture_dashboard_screenshots.py) pada Chromium headless dengan verifikasi heading per-halaman. Catatan: <code>P08</code> juga mengonfirmasi galat JS terwarisi dari peta sematan <code>07_optimized_infrastructure.html</code>.</em>
</p>

### 8.5 FIREGUARD ID v3 — 3D Strategic Deployment Simulator ([`Page 12`](src/application/pages/p12_3d_deployment_simulator.py))

Halaman 12 menandai transisi FIREGUARD ID dari laporan statis menjadi simulator pengambilan keputusan interaktif berlapis (`src/deployment/` — 10 modul domain + `__init__.py`) yang diikat ke komponen kustom WebGL [`tactical_map_3d`](src/application/components/tactical_map_3d/frontend/index.html) (`MapLibre GL v4.7.1 + deck.gl v8.9.35`):

```mermaid
flowchart LR
    UI["Zone A-D Controls<br/>Model, Mode A/B, Noise Policy,<br/>Budget, Fleet, Crew, Manual/MILP Sites"] --> DS["data_service.py<br/>Load Verified 853 Grids + GADM + OSM + DEM"]
    UI --> MA["model_adapter.py<br/>K-Means / HDBSCAN (-1 policy) / DEC"]
    DS & MA --> DW["demand_weighting.py<br/>Mode A (Shared Priority) vs<br/>Mode B (Normalized Cluster Density, Sum=362.63)"]
    DW --> SM["scenario_manager.py & engines<br/>site_evaluator (Riau bounds) -> coverage_engine (haversine*1.35/45kmh) -> budget_engine (M2/M3/M4/M5 MILP)"]
    SM --> MB["map_data_builder.py<br/>Extruded Grid Polygons + Coverage Cones + Hotspots -> WebGL Bridge"]
    MB --> GL["MapLibre 4.7.1 + deck.gl 8.9.35<br/>HUD Tilt/Yaw + Zone E Cross-Model & Tradeoff Tabs"]
```

- **Mode Evaluasi Permintaan (`Mode A vs Mode B`):**
  - **Mode A (*Shared Priority Baseline*):** Menggunakan vektor bobot prioritas terkunci 4 faktor yang identik (`sum = 362.6335`) di ketiga model sehingga markas MILP menghasilkan cakupan identik (`33.59%`), berfungsi sebagai kontrol murni untuk membandingkan perbedaan profil klaster & cakupan noise per model.
  - **Mode B (*Model-Aware Demand*):** Menghitung bobot permintaan berbasis intensitas klaster masing-masing model yang dinormalisasi ulang tepat ke total **`362.6335`**, sehingga perubahan model (misal `DEC C2` yg lebih luas atau penolakan `-1` pada HDBSCAN) mengubah rekomendasi dan cakupan markas!

- **Bukti Kuantitatif Perbandingan Lintas-Model di Simulator 3D (Skenario Default `p=10` Markas, `35 km / 60 min`, Anggaran `65,000M IDR`):**

| Model & Mode Evaluasi | Sel Tercakup | Tier-1 Tercakup | Demand Tercakup (`%`) | Noise `-1` Tercakup | Kru Ditugaskan | Unstaffed Demand | OPEX Tahunan (M IDR) | Status Kelayakan |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **K-Means** (`Mode A`) | 202 / 853 (23.68%) | 38 / 85 (44.71%) | 121.83 (`33.59%`) | — | 286 | `9.66` | 20,592 | `PARTIALLY_FEASIBLE` |
| **HDBSCAN** (`Mode A, include=-1`) | 202 / 853 (23.68%) | 38 / 85 (44.71%) | 121.83 (`33.59%`) | **72 / 191 (`37.70%`)** | 286 | `9.66` | 20,592 | `PARTIALLY_FEASIBLE` |
| **DEC** (`Mode A`) | 202 / 853 (23.68%) | 38 / 85 (44.71%) | 121.83 (`33.59%`) | — | 286 | `9.66` | 20,592 | `PARTIALLY_FEASIBLE` |
| **K-Means** (`Mode B`) | 202 / 853 | 38 / 85 | 126.06 (**`34.76%`**) | — | 290 | `5.70` | 20,880 | `PARTIALLY_FEASIBLE` |
| **HDBSCAN** (`Mode B`) | 202 / 853 | 38 / 85 | 123.58 (**`34.08%`**) | 72 / 191 (`37.70%`) | 292 | `5.87` | 21,024 | `PARTIALLY_FEASIBLE` |
| **DEC** (`Mode B`) | 202 / 853 | 38 / 85 | 126.14 (**`34.78%`**) | — | 292 | `17.99` | 21,024 | `PARTIALLY_FEASIBLE` |

*(Seluruh konfigurasi Mode A/B memakai `CAPEX Base = 20,200M + Fleet = 34,800M + Comms = 2,800M = 57,800M IDR` [`88.92%` dari limit `65,000M`], rata-rata waktu tempuh `92.78 min`, `p95 = 197.20 min`, dan `0` overlap sel).*

- **Pelabelan Eksplisit Keterbatasan Teknis v3:**
  - `TERRAIN_ELEVATION_UNAVAILABLE` — tinggi kolom 3D menggambarkan indikator analitik / elevasi zonal `0.1°` GLO-90, bukan relief topografi web sinambung.
  - `ESTIMATED RESPONSE TIME` — mengandalkan proksi haversine dengan detour `1.35×` di `45 km/h` (bukan routing jalan OSM turn-by-turn).
  - `SITE_FEASIBILITY_UNKNOWN` — setiap penempatan manual diperiksa terhadap poligon GADM Riau dan kepulauan, namun daya dukung lahan fisik tetap tidak terverifikasi.
  - **Telemetri Performa Terbaru ([`v3_benchmark_telemetry.json`](outputs/deployment/v3_benchmark_telemetry.json)):** `load_deployment_data_bundle = 205.59 ms`, `evaluate_scenario_cold = 12,864.11 ms` *(termasuk 4 solver MILP HiGHS)*, `warm_cache = 0.3357 ms`, `add_base = 6,397.39 ms`, `move_base = 6,170.86 ms`, `build_tactical_3d_payload = 700.46 ms`, `compare_across_models = 672.23 ms`, dan puncak memori `tracemalloc = 41.76 MB` *(tercatat pada eksekusi `pytest` terkini `a263251`, sebanding dengan tolok ukur awal [`FINAL_ACCEPTANCE_REPORT.md`](reports/3d_deployment/FINAL_ACCEPTANCE_REPORT.md) `179.76 ms / 11,472.83 ms / 41.71 MB`)*.

<p align="center">
  <img src="docs/assets/readme/app_p12_3d_analytics.png" alt="Page 12 Zone E Operational Analytics and Cluster Coverage" width="95%"/>
  <br/>
  <em><strong><code>APP-P12B</code> ([app_p12_3d_analytics.png](docs/assets/readme/app_p12_3d_analytics.png)):</strong> Zona E di bagian bawah Halaman 12 yang memperlihatkan seluruh kartu KPI operasional, peringatan jujur kendala staffing (<code>Certified shift staffing leaves 9.66 priority demand unstaffed</code>), rincian cakupan klaster <code>K-Means (C0/C1/C2)</code>, dan grafik interaktif Plotly.</em>
</p>

---

## 9. NAVIGASI REPOSITORY, REPRODUKSIBILITAS & VERIFIKASI PENGUJIAN

### 9.1 Peta Direktori & Tautan Langsung

| Direktori / Berkas | Deskripsi & Cakupan | Tautan Utama |
|---|---|---|
| **Pipeline Akuisisi & Fitur** | Ingestion VIIRS, provider lingkungan (`SRC-03..10`), audit kualitas, rekayasa matriks `853 × 4` & `853 × 11` | [`src/data/`](src/data/pipeline.py), [`src/features/`](src/features/pipeline.py), [`src/geospatial/`](src/geospatial/geometry.py), [`src/eda_pipeline.py`](src/eda_pipeline.py) |
| **Model & Evaluasi** | K-Means, HDBSCAN murni NumPy/SciPy, DEC/IDEC PyTorch, validasi kuadran, & laporan evaluasi | [`src/models/`](src/models/dec_model.py), [`src/evaluation/`](src/evaluation/compare_models.py), [`reports/clustering/`](reports/clustering/model_comparison_v2.md) |
| **Prioritisasi & Optimasi OR** | Profil kerentanan post-hoc, prioritizer 4-faktor, 6 modul HiGHS MILP/MCLP, & generator peta | [`src/vulnerability/`](src/vulnerability/assessment.py), [`src/prioritization/`](src/prioritization/prioritizer.py), [`src/optimization/`](src/optimization/base_location.py), [`src/visualization/maps.py`](src/visualization/maps.py) |
| **Mesin Simulator 3D & UI** | Paket domain `src/deployment/` (10 modul), aplikasi Streamlit 12 halaman + FastAPI, & komponen WebGL | [`src/deployment/`](src/deployment/__init__.py), [`src/application/`](src/application/app.py), [`p12_3d_deployment_simulator.py`](src/application/pages/p12_3d_deployment_simulator.py) |
| **Skrip & Manifest Dokumentasi** | Generator 13 grafik analitik, capturer browser Chromium headless, manifest 36 visual, & QA audit | [`scripts/documentation/`](scripts/documentation/generate_readme_figures.py), [`README_VISUALIZATION_MANIFEST.csv`](reports/documentation/README_VISUALIZATION_MANIFEST.csv), [`README_QA_REPORT.md`](reports/documentation/README_QA_REPORT.md) |
| **Konfigurasi YAML** | Kunci skema fitur, hyperparameter model, daftar sumber resmi, & asumsi sintetis OR | [`config/features_baseline.yaml`](config/features_baseline.yaml), [`config/models.yaml`](config/models.yaml), [`config/optimization.yaml`](config/optimization.yaml) |
| **Notebooks Eksperimen** | **10 notebook analitik (`01`–`07`)** telah dijalankan **100% sel kodenya**; `00_colab_quickstart.ipynb` (`0/5` eksekusi) masih menarget `v2` | [`notebooks/`](notebooks/01_learning_problem_eda.ipynb), [`07_prioritization_and_optimization.ipynb`](notebooks/07_prioritization_and_optimization.ipynb), [`COLAB_SETUP.md`](docs/COLAB_SETUP.md) |
| **Laporan & Dokumentasi Teknis** | Laporan akademik `L-M-O-P`, laporan penerimaan v3, & rekonsiliasi bukti README | [`FINAL_REPORT_LMOP.md`](reports/academic/FINAL_REPORT_LMOP.md), [`FINAL_ACCEPTANCE_REPORT.md`](reports/3d_deployment/FINAL_ACCEPTANCE_REPORT.md), [`README_EVIDENCE_RECONCILIATION.md`](reports/documentation/README_EVIDENCE_RECONCILIATION.md) |

### 9.2 Setup Lokal, Eksekusi Pipeline & Verifikasi Test Suite

```bash
# 1. Kloning tepat ke branch prototype-v3
git clone -b prototype-v3 https://github.com/Ghof-AM/FIREGUARD-ID.git
cd FIREGUARD-ID

# 2. Instalasi dependensi teruji (Python 3.10+)
pip install -r requirements.txt

# 3. Jalankan pengujian penuh (termasuk uji data, model, optimasi MILP, 12 halaman AppTest & v3 engine)
#    Catatan Windows/PowerShell: $env:MPLBACKEND='Agg'; python -m pytest -v --tb=short
MPLBACKEND=Agg python -m pytest -v --tb=short

# 4. Luncurkan Dashboard FIREGUARD ID v3 (12 Halaman + 3D Simulator)
streamlit run src/application/app.py

# 5. (Opsional) Luncurkan FastAPI Backend
uvicorn src.application.app:api --host 127.0.0.1 --port 8000

# 6. (Opsional) Regenerasi seluruh visual & screenshot dokumentasi
python scripts/documentation/generate_readme_figures.py
python scripts/documentation/capture_dashboard_screenshots.py
python scripts/documentation/build_visual_manifest.py
```

**Bukti Verifikasi Pengujian Terbaru (Pada HEAD `a263251` — [`README_QA_REPORT.md`](reports/documentation/README_QA_REPORT.md)):**
- Eksekusi `python -m pytest -v --tb=short` (`MPLBACKEND=Agg`): **`98 passed, 0 failed, 0 skipped`** (`44 warnings`, waktu eksekusi **`396.28 s` / `0:06:36`**) di **17 berkas pengujian** (`75` uji v2 + *AppTest* 12 halaman berparameter + `23` uji v3 *Deployment Simulator* di `test_v3_deployment_*`).
- **Catatan Kompatibilitas Google Colab & CI:** [`docs/COLAB_SETUP.md`](docs/COLAB_SETUP.md) dan [`requirements-colab.txt`](requirements-colab.txt) sebelumnya memvalidasi 6 tahap *pipeline* default `v2` (`commit 7cbdf04`) dengan eksekusi CPU fallback (`torch 2.14.1+cpu`, `12.91 s`), sementara eksekusi GPU T4 di Colab dan tunnel publik `cloudflared` untuk Simulator 3D `prototype-v3` berstatus **`NOT_VERIFIED`**. Demikian pula, [`.github/workflows/ci.yml`](.github/workflows/ci.yml) saat ini masih hanya terpicu di branch `["main", "master", "prototype-v2"]`.

---

## 10. BATASAN ILMIAH, ETIKA DATA, INKONSISTENSI DIKETAHUI & PENGEMBANGAN LANJUT

1. **Keterbatasan Data Lapangan (`SRC-08..10`):** Ketiadaan data aset fisik BPBD/Manggala Agni menyebabkan seluruh metrik finansial/armada M1–M6 & Page 12 bersifat **skenario perencanaan sintetis**. Data gambut BIG KHG (`SRC-08`) absen untuk 3 kabupaten utara/tengah dan jaringan jalan OSM (`SRC-09`) kurang rapat di kawasan pedalaman gambut.
2. **Aproksimasi Transportasi & RF:** Perhitungan waktu respons hanya memakai `haversine_km × 1.35 / 45 km/h` tanpa mempertimbangkan kondisi jalan gambut berlumpur musiman atau rintangan sungai/selat kepulauan Riau; cakupan menara M5 juga belum memodelkan rugi jalur kanopi (*foliage loss*) atau Fresnel DEM.
3. **Keterbatasan Interaksi WebGL Headless & Peta Leaflet 07:** Pada tangkapan browser Chromium headless Halaman 12 (`APP-P12`), layer analitik WebGL `deck.gl` terkonfirmasi aktif merender (`1069×900 canvas`, `0` error JS), namun ubin latar belakang CARTO menampakkan watermark `API KEY REQUIRED` dan pengujian pointer fisik *drag-and-drop* / klik langsung oleh pengguna berstatus `PARTIAL / NOT_VERIFIED` di lingkungan desktop interaktif. Selain itu, berkas statis [`07_optimized_infrastructure.html`](outputs/maps/07_optimized_infrastructure.html) menyimpan bug typo `g.lon_rep_lon` yang menyebabkannya gagal merender penanda di browser hingga diperbaiki di skrip maps (`src/visualization/maps.py`).
4. **Inkonsistensi Dokumentasi Sekunder:** Beberapa dokumen warisan v2 (`config/project.yaml`, `app.py` docstring, `DASHBOARD_USER_GUIDE.md`, `MODEL_DESIGN.md`) masih menyimpan angka `v2`, `11 halaman`, atau `8 sumber` sebagaimana didokumentasikan rinci di [`README_EVIDENCE_RECONCILIATION.md`](reports/documentation/README_EVIDENCE_RECONCILIATION.md) dan [`README_CONTENT_EVIDENCE_MATRIX.csv`](reports/documentation/README_CONTENT_EVIDENCE_MATRIX.csv).
5. **Arah Pengembangan v4:** (i) Pemetaan jalur logistik jalan sebenarnya (OSRM / pgRouting) menggantikan proksi detour `1.35×`, (ii) integrasi inventaris BPBD & KLHK terautentikasi bila tersedia antar-lembaga, (iii) optimasi terkopel *single-stage* untuk M3+M4 sehingga armada tak melampaui batas kru shift, serta (iv) perbaikan `g.lon_rep_lon -> g.land_rep_lon` dan migrasi *CI GitHub Actions* ke branch `prototype-v3`.

---

## 11. DAFTAR PUSTAKA & REFERENSI TEKNIS

1. MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proc. 5th Berkeley Symp. on Math. Statist. and Prob., 1, 281–297.
2. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based clustering based on hierarchical density estimates* (HDBSCAN). PAKDD 2013, Springer, 160–172.
3. Xie, J., Girshick, R., & Farhadi, A. (2016). *Unsupervised deep embedding for clustering analysis* (DEC). ICML 2016, 478–487.
4. Guo, X., Gao, L., Liu, X., & Yin, J. (2017). *Improved deep embedded clustering with local structure preservation* (IDEC). IJCAI 2017, 1753–1759.
5. Church, R., & ReVelle, C. (1974). *The maximal covering location problem* (MCLP). Papers of the Regional Science Association, 32(1), 101–118.
6. NASA FIRMS / LANCE. *VIIRS I-Band 375 m Active Fire Data (NOAA-20 / VNP14IMGTDL & S-NPP)*. [https://firms.modaps.eosdis.nasa.gov/](https://firms.modaps.eosdis.nasa.gov/)
7. GADM Database of Global Administrative Areas v4.1 (`IDN.24_1` Riau Province). [https://gadm.org/](https://gadm.org/)
8. Copernicus DEM GLO-90 (ESA AWS Open Data) & UC Santa Barbara CHIRPS v3.0 Rainfall Dataset.
9. Badan Informasi Geospasial (BIG) Satu Peta / KLHK Direktorat PKG (`KHG/FEG MapServer`) & OpenStreetMap Contributors.
10. Paszke, A., et al. (PyTorch), Pedregosa, F., et al. (scikit-learn), Virtanen, P., et al. (SciPy `highs` MILP), & Vis.gl (`MapLibre GL JS 4.7.1`, `deck.gl 8.9.35`).
