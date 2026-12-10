# PANDUAN UTUH ARSITEKTUR PROGRAM, PEMBANGUNAN & OPTIMASI MODEL, HINGGA LAPORAN — FIREGUARD ID

Dokumen ini menyatukan **peta arsitektur main program**, **penjelasan rinci tiap path file dari hulu ke hilir**, **alur pembangunan–tuning–optimasi ketiga model (`K-Means`, `HDBSCAN`, `DEC/IDEC`)**, **pengelolaan evaluasi & report**, serta **pertanggungjawaban lengkap Minggu 3, Minggu 4, dan Minggu 5**.

> [!NOTE]
> **Adaptasi Metodologis (*Unsupervised Spatial Clustering* vs *Supervised Classification*):**  
> FIREGUARD ID menggunakan **Unsupervised Spatial Clustering** di atas `853` sel grid `0.1° × 0.1°` Provinsi Riau (`89,874.50 km²`, `2021–2025`), bukan klasifikasi berlabel atau peramalan hotspot harian. Oleh sebab itu, seluruh evaluasi dan validasi memakai metrik validitas internal (*Silhouette*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*), stabilitas *multi-seed* & *subsampling* (ARI/NMI), kurva objektif *KL + Reconstruction MSE* (untuk DEC/IDEC), serta generalisasi blok spasial *Leave-One-Quadrant-Out* (`NE/NW/SE/SW`).

---

## BAGIAN 1 — DIAGRAM ALUR EKSEKUSI UTUH (DARI CONFIG & MAIN PROGRAM HINGGA REPORT)

```text
[1] KONFIGURASI YAML (`config/`)
     ├── project.yaml (seed=42, paths, periode 2021-01-01 s.d. 2025-12-31)
     ├── features.yaml (v2.0.0 locked: 4 fitur klasterisasi + forbidden_features anti-leakage)
     ├── models.yaml (k=2..8 K-Means; 120 config HDBSCAN; DEC/IDEC hyperparameters)
     └── optimization.yaml (parameter sintetis 6 modul MILP/MCLP & jarak proxy)
           │
           ▼
[2] ORCHESTRATOR MAIN PROGRAM (`src/application/pipeline.py` -> `run_pipeline()` / `main()`)
     │
     ├── Stage 1 (`data`): `src/data/pipeline.py` -> clipping GADM (`595,676 -> 15,510` VIIRS)
     ├── Stage 2 (`features`): `src/features/pipeline.py` + `engineering.py`
     │     └── Output Input Model: `clustering_matrix_scaled.parquet` (`853 x 4`)
     │                           + `data/split/spatial_fold_{NE,NW,SE,SW}_{train,test}.parquet`
     ├── Stage 3 (`eda`): `src/eda_pipeline.py` -> `reports/eda/*` (Moran's I = 0.2020)
     │
     ├── Stage 4 (`clustering`) — INTI PEMBANGUNAN & OPTIMASI MODEL:
     │     ├── Model 1 (Baseline): `src/models/kmeans_model.py::run_kmeans_pipeline()`
     │     ├── Model 2 (Advanced): `src/models/hdbscan_model.py::run_hdbscan_pipeline()`
     │     ├── Model 3 (Deep Learning): `src/models/dec_model.py::run_dec_pipeline()`
     │     ├── Komparasi & Timing: `src/evaluation/compare_models.py::run_phase5_comparison()`
     │     └── Validasi & Error Analysis: `src/evaluation/validation_v2.py::run_phaseD_validation()`
     │
     ├── Stage 5–8 (Decision Support Hilir):
     │     ├── `vulnerability`: `src/vulnerability/assessment.py` (`cluster_profiles.csv`)
     │     ├── `prioritization`: `src/prioritization/prioritizer.py` (`85` zona kritis Tier-1)
     │     ├── `optimization`: `src/optimization/*.py` (6 modul HiGHS MILP/MCLP, sintetis `SRC-10`)
     │     └── `visualization`: `src/visualization/maps.py` (8 peta Leaflet EPSG:4326)
           │
           ▼
[3] PENGELOLAAN OUTPUT, REPORT, DASHBOARD & NOTEBOOK
     ├── `outputs/models/{kmeans,hdbscan,dec}/` & `outputs/system_run_manifest.json`
     ├── `reports/clustering/*` (JSON eksperimen, PNG loss/perbandingan, MD analisis)
     ├── `src/deployment/*` (Simulator Deployment 3D v3: P12 memanggil assignment & MILP aktual)
     ├── `src/application/app.py` (Dashboard Streamlit 12 Halaman P01–P12 + FastAPI)
     └── `notebooks/01`..`07` & `reports/academic/FINAL_REPORT_LMOP.md`
```

---

## BAGIAN 2 — RINCIAN PENJELASAN TIAP PATH DALAM PROYEK

### 2.1 Konfigurasi Utama (*Single Source of Truth*)

| Path | Peran & Penjelasan Rinci | Isi Kunci yang Mengontrol Program |
|---|---|---|
| [`config/project.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/project.yaml) | Konfigurasi induk proyek (`name`, `version`, `pilot_region`, `gadm_gid_1: IDN.24_1`, `random_seed: 42`, `crs: EPSG:4326`), pemetaan seluruh direktori (`paths.*`), parameter grid `0.1°`, dan rentang observasi `2021-01-01` s.d. `2025-12-31`. | Dibaca oleh `pipeline.py`, seluruh modul `src/models/`, `src/features/`, `src/evaluation/`, dan `src/deployment/`. |
| [`config/features.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/features.yaml) | Kontrak fitur terkunci versi `2.0.0` (`locked: true`). Menetapkan tepat **4** `clustering_features` (`hotspot_density_km2`, `fire_days`, `active_years_count`, `frp_total_density_mw_km2`), transformasi `log1p` + `standard` scaler, serta daftar `forbidden_features` (`grid_id`, `center_lon`, `center_lat`, `high_conf_count`, `nominal_conf_count`, dll.) untuk mencegah *data leakage*. | Dipaksa lolos fungsi `validate_no_leakage_columns()` sebelum pelatihan model apa pun berjalan. |
| [`config/models.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/models.yaml) | Mendefinisikan seluruh hyperparameter pencarian untuk ketiga keluarga model: `random_seed: 42`, `seeds_stability: [42, 101, 202, 303, 404]`, rentang K-Means (`k_candidates: [2..8]`, `n_init: 30`, `max_iter: 500`), ruang grid HDBSCAN (120 kombinasi), dan parameter DEC (`latent_dim: 4`, `hidden_dims: [32, 16]`, `n_clusters_candidates: [3, 4, 5]`, `pretrain_epochs: 120`, `finetune_max_iter: 300`, `gamma_recon: 0.1`). | Dibaca langsung oleh `kmeans_model.py`, `hdbscan_model.py`, dan `dec_model.py`. |
| [`config/optimization.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/optimization.yaml) | Parameter riset operasi untuk 6 modul MILP/MCLP & jarak proxy (`haversine_km_with_detour`, `road_detour_factor: 1.35`, `avg_response_speed_kmh: 45.0`, `coverage_radius_km: 35.0`) dengan flag `is_synthetic_scenario: true`. | Menginisialisasi nilai default `src/optimization/` dan `src/deployment/schemas.py`. |

---

### 2.2 Main Program Pusat & Persiapan Data/Fitur

| Path | Simbol / Line Terverifikasi | Penjelasan Rinci Cara Kerja, Input, dan Output |
|---|---|---|
| [`src/application/pipeline.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pipeline.py#L40-L352) | `run_pipeline()` (`L202`), `main()` (`L327`), `STAGE_IO_ARTIFACTS` (`L53`) | **Main Program CLI End-to-End.** Menerima `--stages` (`data,features,eda,clustering,vulnerability,prioritization,optimization,visualization` atau `all`) dan `--mode` (`cached`, `full_acquisition`, `offline`). Menghitung checksum SHA-256 input/output tiap tahap, mencatat durasi eksekusi setiap tahap, mengaudit status 10 sumber data, dan menulis manifes reproduktibilitas ke `outputs/system_run_manifest.json`. |
| [`src/data/pipeline.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/data/pipeline.py#L18-L68) | `run_phase2_data_pipeline()` (`L18`) | Mengekstrak poligon Riau GADM 4.1 (`89,874.50 km²`, `73` bagian, `1` lubang interior dikecualikan via Shapely), memuat `595,676` baris mentah VIIRS JPSS-1/NOAA-20 Indonesia (`2021–2025`), melakukan *clipping* presisi menjadi `15,510` deteksi Riau, lalu menyimpan `data/processed/firms_viirs_riau_polygon_clipped.parquet`, `reports/data_quality/data_quality_summary.json`, dan `viirs_quality_report.md`. |
| [`src/features/engineering.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/features/engineering.py#L71-L182) | `build_analytical_grid_dataset()` (`L71`), `preprocess_clustering_matrix()` (`L182`) | Membangun grid ikan (*fishnet*) `0.1°` berpotongan dengan Riau menjadi tepat **`853` sel**, menghitung luas geodesik WGS84, mengagregasi deteksi per sel sambil mempertahankan `NaN` kondisional di `249` sel nol-deteksi, melakukan transformasi `log1p` + `StandardScaler` (*fit* hanya pada data latih saat dipanggil untuk fold), serta memverifikasi `validate_no_leakage_columns()`. |
| [`src/features/pipeline.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/features/pipeline.py#L21-L80) | `run_phase3_feature_pipeline()` (`L21`) | Menjalankan rekayasa fitur penuh untuk menyimpan matriks `853 × 4` terstandarisasi ke `data/processed/clustering_matrix_scaled.parquet`, membagi `853` sel menjadi 4 kuadran blok spasial **Leave-One-Quadrant-Out** (`NE=150`, `NW=281`, `SE=293`, `SW=129`) dengan *scaler* terisolasi di `data/split/spatial_fold_{NE,NW,SE,SW}_{train,test}.parquet`, dan mencatat `feature_dataset_metadata.json` + `feature_correlation_matrix.csv`. |
| [`src/eda_pipeline.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/eda_pipeline.py#L24-L60) | `run_phase4_eda_pipeline()` (`L24`) | Menghasilkan 5 grafik EDA dan laporan `reports/eda/eda_summary.md` (tren tahunan, siklus musiman, distribusi grid, korelasi FRP, dan autokorelasi spasial **Moran's $I = 0.2020$**). |

---

### 2.3 Main Program Pembangunan, Tuning, dan Optimasi Ketiga Model (`src/models/`)

| Path | Simbol / Line Terverifikasi | Penjelasan Rinci Cara Kerja, Input, dan Output |
|---|---|---|
| [`src/models/kmeans_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/kmeans_model.py#L41-L290) | `run_kmeans_pipeline()` (`L290`), `_select_defensible_k()` (`L163`), `_evaluate_spatial_generalization()` (`L78`), `_inverse_transform_centroids()` (`L41`) | **Main Program Model 1 (Baseline K-Means).** Membaca `clustering_matrix_scaled.parquet`, menguji `k = 2..8` (`n_init=30`, `max_iter=500`), mengukur stabilitas pada `5` seed (`42, 101, 202, 303, 404`), menjalankan validasi 4 fold blok spasial, memilih `k=3` via indeks komposit berbobot keseimbangan (`min_cluster_share >= 0.05`), lalu menginversi sentroid kembali ke satuan fisik asli. Menghasilkan `outputs/models/kmeans/{kmeans_model.joblib, kmeans_assignments.parquet, kmeans_centroids.csv, kmeans_centroids.parquet}` dan `reports/clustering/kmeans_experiments.json`. |
| [`src/models/hdbscan_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/hdbscan_model.py#L58-L579) | `run_hdbscan_pipeline()` (`L579`), `compute_cluster_persistence()` (`L113`), `evaluate_spatial_folds()` (`L254`), `evaluate_subsample_stability()` (`L374`), `select_best_configuration()` (`L455`) | **Main Program Model 2 (Advanced HDBSCAN).** Menggunakan `sklearn.cluster.HDBSCAN`. Melakukan *grid search* **`120` konfigurasi**, mengevaluasi metrik internal hanya pada titik *core non-noise* (`exclude_noise_label=-1`), menghitung persistensi pohon terkondensasi ($\lambda_{\max} - \lambda_{\text{birth}}$ dengan flag aman untuk titik-massa nol deteksi `249` sel), menyeleksi via gerbang kelayakan keras (`3 <= n_clusters <= 10`, `min_cluster_share >= 0.03`, `0 < noise_ratio <= 0.25`), dan memvalidasi stabilitas subsampling `80%` + proyeksi konservatif radius kuantil `95%` di 4 kuadran. Menghasilkan `outputs/models/hdbscan/{hdbscan_model.joblib, hdbscan_assignments.parquet}` dan `reports/clustering/hdbscan_experiments.json`. |
| [`src/models/dec_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/dec_model.py#L44-L917) | `SymmetricAutoencoder` (`L44`), `DECModel` (`L100`), `_pretrain_autoencoder()` (`L216`), `train_dec_single_run()` (`L290`), `evaluate_spatial_block_generalization()` (`L509`), `run_dec_pipeline()` (`L587`), `_save_dec_training_plots()` (`L917`) | **Main Program Model 3 (Deep Learning DEC/IDEC PyTorch).** Membangun arsitektur autoencoder simetris `4 -> 32 -> 16 -> 4 -> 16 -> 32 -> 4` + layer `cluster_centers` (`1,524` parameter latih, inisialisasi Xavier, otomatis GPU CUDA / fallback CPU). Menjalankan: (1) Pretraining MSE `120` epoch (`Adam`, `lr=0.001`); (2) Inisialisasi sentroid K-Means di ruang laten; (3) Joint IDEC fine-tuning (KL divergence + $\gamma_{recon} \cdot MSE$ hingga `delta_label < tol=0.001`); (4) Sweep $k \in \{3, 4, 5\}$ & `5` seed stabilitas; (5) Ablasi $\gamma_{recon} \in \{0.0, 0.1\}$; (6) 3 eksperimen variasi `lr`, `batch_size`, dan `gamma_recon`; (7) Validasi 4 fold blok spasial. Menyimpan checkpoint [`dec_model.pt`](file:///c:/Users/ghofu/FIREGUARD-ID/outputs/models/dec/dec_model.pt), `dec_assignments.parquet`, `dec_latent_embeddings.parquet`, [`dec_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_experiments.json), [`dec_training_history.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_training_history.png), dan [`dec_optimization_comparison.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_optimization_comparison.png). |

---

### 2.4 Modul Evaluasi, Pengelolaan Report, Hilir DSS & Antarmuka UI

| Path | Simbol / Line Terverifikasi | Penjelasan Rinci Cara Kerja, Input, dan Output |
|---|---|---|
| [`src/evaluation/metrics.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/evaluation/metrics.py#L21) | `compute_clustering_metrics()` (`L21`), `compute_pairwise_stability()`, `compute_spatial_coherence()` | Penjaga matematis evaluasi *unsupervised*: melarang metrik klasifikasi (`Accuracy/F1`), mengecualikan noise `-1` secara eksplisit saat menghitung *Silhouette/DBI/CHI* HDBSCAN, menangani klaster tunggal/kosong tanpa crash, dan menghitung *Queen-adjacency spatial coherence lift*. |
| [`src/evaluation/compare_models.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/evaluation/compare_models.py#L35-L373) | `_benchmark_model_timings()` (`L35`), `run_phase5_comparison()` (`L137`) | Menggabungkan label K-Means, HDBSCAN, dan DEC ke `data/processed/riau_grid_clustered.parquet`; mengukur waktu *training* & *inference* di matriks `853 × 4` identik; menghitung kesepakatan lintas-model (ARI/NMI); dan menyusun [`model_comparison.csv`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/model_comparison.csv), [`model_comparison.md`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/model_comparison.md), `experiment_registry.json`, `model_comparison_plots.png`, serta `spatial_clusters_comparison.png`. |
| [`src/evaluation/validation_v2.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/evaluation/validation_v2.py#L313) | `run_phaseD_validation()` (`L313`) | Mengkompilasi registry v2 lengkap + benchmark ablasi 11-fitur (`v2.1.0-extended`), lalu menghasilkan [`model_comparison_v2.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/model_comparison_v2.json), `model_comparison_v2.md`, [`error_analysis_report.md`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/error_analysis_report.md), [`spatial_validation_report.md`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/spatial_validation_report.md), `stability_report.md`, `sensitivity_report.md`, dan `experiment_registry_v2.json`. |
| [`src/vulnerability/assessment.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/vulnerability/assessment.py#L38-L100) | `profile_clusters()` (`L38`), `run_phase6_vulnerability_assessment()` (`L72`) | Melakukan interpretasi **post-hoc** (tidak pernah mengasumsikan `cluster_id` = tingkat risiko) terhadap K-Means, HDBSCAN, dan DEC, menghasilkan [`cluster_profiles.csv`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/vulnerability/cluster_profiles.csv), `riau_vulnerability_profile.parquet`, `vulnerability_summary.json`, dan `cluster_interpretation_report.md`. |
| [`src/prioritization/prioritizer.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/prioritization/prioritizer.py#L57) | `run_phase7_prioritization()` (`L57`) | Menghitung skor prioritas spasial 4 faktor (`vulnerability`, `persistence`, `corridor`, `remoteness`) dan mengidentifikasi **`85` zona kritis Tier-1** -> `data/processed/riau_spatial_priorities.parquet` + `reports/prioritization/*`. |
| [`src/optimization/`](file:///c:/Users/ghofu/FIREGUARD-ID/src/optimization/common.py) | `base_location.py` (M1 MCLP), `base_capacity.py` (M2), `fleet_equipment.py` (M3), `personnel.py` (M4), `comms_coordination.py` (M5), `budget_operational.py` (M6) | Enam modul MILP berbasis `scipy.optimize.milp` (HiGHS) untuk optimasi lokasi pos, kapasitas, armada, personel shift, komunikasi relay, dan kurva Pareto anggaran (`is_synthetic_scenario=True`). Output di `outputs/optimization/` & `reports/optimization/`. |
| [`src/visualization/maps.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/visualization/maps.py#L1697) | `generate_all_maps()` (`L1697`) | Membangun 8 peta Leaflet interaktif berstandar `EPSG:4326` di `outputs/maps/01..08_*.html` dan `reports/visualization_manifest.json`. |
| [`src/deployment/`](file:///c:/Users/ghofu/FIREGUARD-ID/src/deployment/scenario_manager.py) | `data_service.py`, `model_adapter.py`, `demand_weighting.py`, `site_evaluator.py`, `coverage_engine.py`, `budget_engine.py`, `scenario_manager.py`, `comparison_engine.py`, `map_data_builder.py` | Backend v3 untuk **3D Strategic Deployment Simulator**: menghubungkan assignment aktual K-Means, HDBSCAN (`-1` noise terisolasi), dan DEC ke simulasi cakupan `haversine * detour / speed` + solver MILP M1–M6 serta serialisasi 3D untuk komponen WebGL. |
| [`src/application/app.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/app.py#L36-L177) | `create_api()` (`L36`), `run_streamlit_dashboard()` (`L122`) | Menyajikan FastAPI dan Dashboard Streamlit 12 halaman: [`p04_model_design.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p04_model_design.py) (Desain & Hypothesis Space), [`p05_model_optimization.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p05_model_optimization.py) (Kurva Training DEC & Sweep), [`p06_model_evaluation.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p06_model_evaluation.py) (Evaluasi & Error Analysis), `p07`–`p10`, [`p11_report_evidence.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p11_report_evidence.py) (Ekspor Bukti L-M-O-P), dan [`p12_3d_deployment_simulator.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/application/pages/p12_3d_deployment_simulator.py) (Simulator 3D Interaktif). |

---

## BAGIAN 3 — PERTANGGUNGJAWABAN DETAIL MINGGU 3, MINGGU 4, & MINGGU 5

### 3.1 Ringkasan Keterpenuhan Aturan & Deliverable
| Minggu | Bab L-M-O-P | Status Teknis | Notebook Tereksekusi | Artefak Bukti |
|---|---|---|---|---|
| **Minggu 3 — `[M]` Model Design** | Bab 6.1, Bab 6.2.1–6.2.3 | **TERPENUHI 100%** | [`03_model_design_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_baseline_ml.ipynb) (`3/3`), [`03_model_design_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_advanced_ml.ipynb) (`2/2`) | `kmeans_model.py`, `hdbscan_model.py`, `kmeans_centroids.csv` |
| **Minggu 4 — `[M → O]` Tuning & DL Design** | Bab 6.2.4–6.2.5, Bab 6.3.1–6.3.3, 6.3.5 | **TERPENUHI 100%** | [`04_tuning_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_baseline_ml.ipynb) (`2/2`), [`04_tuning_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_advanced_ml.ipynb) (`2/2`), [`04_deep_learning_design.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_deep_learning_design.ipynb) (`2/2`) | `kmeans_experiments.json`, `hdbscan_experiments.json`, `dec_model.py` (`1,524` params) |
| **Minggu 5 — `[O]` Optimization DL** | Bab 6.3.4, Bab 6.3.6–6.3.7 | **TERPENUHI 100%** | [`05_deep_learning_optimization.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/05_deep_learning_optimization.ipynb) (`3/3`) | `dec_experiments.json`, `dec_training_history.png`, `dec_optimization_comparison.png`, `dec_model.pt` |
| **Asistensi Checkpoint 2 & 3** | Administratif | **KEWENANGAN DOSEN / MAHASISWA** | Verifikasi tatap muka bersama dosen pengampu (`Bpk. Gus Nanang`) | — |

---

### 3.2 Minggu 3 (`[M]`): Baseline K-Means & Advanced HDBSCAN

#### A. Model 1 (Baseline) — K-Means (`Bab 6.1`)
- **Alasan Pemilihan:** Sebaran deteksi hotspot pada `853` sel sangat miring (`249` sel nol deteksi vs sel kronis >100 deteksi). Setelah transformasi `log1p + StandardScaler`, `KMeans` (`n_init=30`) memberi partisi dasar yang cepat (`0.2929 s` latih, `0.003883 s` inferensi), reprodusibel (`1.0000`), mudah diinversi ke satuan fisik asli (`_inverse_transform_centroids`), dan memberi cakupan `100%` (`0%` noise).
- **Hypothesis Space & Inductive Bias:** Partisi diagram Voronoi linier/hiperbidang dari $k$ sentroid di $\mathbb{R}^4$, dengan asumsi klaster berbentuk **konveks/sferis**, varians seragam, dan dipisahkan oleh jarak Euclidean ke sentroid terdekat (meminimalkan *WCSS/Inertia*).
- **Hasil Terukur (`k=3` terpilih):**
  - `Inertia`: `859.7184` | `Silhouette`: **`0.544178`** | `DBI`: **`0.714354`** | `CHI`: **`1261.715`**
  - `5-Seed ARI`: **`1.0000`** | `Coherence Lift`: **`1.288x`** (`6,388` pasang *queen-neighbor*)
  - `Spatial-Block 4-Fold`: `mean_test_silhouette = 0.537214`, `mean_test_dbi = 0.708193`, **`mean_transfer_ari = 0.972507`** (`min = 0.929049`).
  - **Profil Cluster (`kmeans_centroids.csv`):** `C1` (`446` sel / `52.29%`, `470` hotspot, mencakup semua `249` sel nol deteksi), `C0` (`329` sel / `38.57%`, `5,331` hotspot), `C2` (`78` sel / `9.14%`, **`9,709` hotspot = `62.60%`**, `mean_fire_days=43.92`, `mean_frp_total_density=8.4375 MW/km²`).

#### B. Model 2 (Advanced ML) — HDBSCAN (`Bab 6.2.1–6.2.3`)
- **Teori, Keunggulan & Kelemahan:** Ekstraksi klaster dari *mutual reachability minimum spanning tree* lewat metode *Excess of Mass (`eom`)* (`sklearn.cluster.HDBSCAN`). Unggul menangani kepadatan heterogen, mengisolasi ekor ekstrem sebagai noise `-1`, serta mengenali tepat `249` sel titik-massa nol deteksi sebagai klaster berprobabilitas `1.0`. Kelemahannya: menyisakan `191` sel (`22.39%`) tanpa klaster (`-1`) dan tidak bisa dibandingkan naif tanpa melaporkan cakupan noise.
- **Hypothesis Space & Inductive Bias:** *Level sets* berkerapatan tinggi yang terhubung secara topologis pada graf *mutual reachability*, mengasumsikan titik di wilayah renggang adalah *noise* (`-1`).
- **Hasil Konfigurasi Terpilih (`min_cluster_size=15, min_samples=10, eom, epsilon=0.0`):**
  - Membentuk **`8` klaster core** (`662/853` sel) + **`191` noise `-1` (`22.39%`)**.
  - **Kebijakan Noise:** Noise `-1` menampung **`12,262 / 15,510` hotspot (`79.06%`)**, sehingga tidak boleh disebut risiko rendah atau dihapus diam-diam.
  - **Perbandingan Awal vs Baseline (`exclude_noise_label=-1`):** `Non-Noise Silhouette = 0.643293`, `DBI = 0.882913`, `CHI = 1656.8601`, `Coherence Lift = 1.4778x`, `Subsample 80% ARI = 0.971355` (`min = 0.965665`), `Spatial-Fold ARI = 0.949771` (`min = 0.912508`), `Train Time = 0.0150 s`, `Infer Time = 0.001233 s`.

---

### 3.3 Minggu 4 (`[M → O]`): Tuning Baseline/Advanced & Desain Deep Learning

#### A. Tuning Model 1 (`k = 2..8` K-Means Sweep — `kmeans_experiments.json`)
`config/models.yaml` awalnya mencantumkan `default_k: 4`. Lewat seleksi multi-kriteria (`min_cluster_share >= 0.05` + validasi 4 kuadran), `k=3` mengalahkan `k=4` dan mencegah fragmentasi klaster mikro `<4%` pada `k=5..8`:

| `k` | `Inertia` | `Silhouette` | `DBI` | `CHI` | `Min Share` | `5-Seed ARI` | `Spatial-Fold ARI` | `Score (+Parsimony)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1595.60 | 0.5437 | 0.8070 | 968.76 | 0.3154 (Ya) | 1.0000 | 0.9721 | 0.5975 |
| **3 (Terpilih)** | **859.72** | **0.5442** | **0.7144** | **1261.71** | **0.0914 (Ya)** | **1.0000** | **0.9725** | **0.9278** |
| 4 *(Awal)* | 614.65 | 0.5242 | 0.8060 | 1287.97 | 0.0574 (Ya) | 0.9830 | 0.9297 | 0.3478 |
| 5..8 | 473.1–313.5 | 0.5165–0.5512 | 0.7707–0.8252 | 1193–1317 | `<0.04` (**Gagal**) | 0.986–0.999 | 0.871–0.971 | 0.429–0.651 |

#### B. Tuning Model 2 (`120` Konfigurasi HDBSCAN — `hdbscan_experiments.json`)
- **Search Space:** `min_cluster_size [10,15,20,30,40]` $\times$ `min_samples [3,5,10,15]` $\times$ `method [eom, leaf]` $\times$ `epsilon [0.0, 0.25, 0.5]` = **`120` run** (`120/120` valid, **`76/120`** lolos *hard gates* `3<=k<=10`, `min_share>=0.03`, `0<noise<=0.25`).
- **Sebelum vs Sesudah Tuning:** Rentang grid `Silhouette = 0.48969–0.73364` (median `0.608491`). Dibanding setting umum `(15, 5, eom, 0.0)` (`10` klaster, `Sil=0.597998`, `DBI=0.883639`), tuning `(15, 10, eom, 0.0)` meningkatkan `Silhouette` ke **`0.643293`** (+`0.0453`), `Spatial-Fold ARI = 0.949771`, dan mendapat `composite_selection_score = 0.804135` (Rank #1).
- **Kontrol Overfitting / Over-Fragmentation (`Bab 6.2.5`):** (1) *Hard eligibility gates*; (2) Validasi 4 fold blok spasial via `_conservative_test_projection` (kuantil radius `95%` dari sentroid latih: `NE Sil=0.8078`, `NW=0.6478`, `SE=0.6909`, `SW=0.6427`); (3) Penanganan titik massa nol-varians (`cluster 0`, `is_identical_point_mass=True`).

#### C. Desain Model 3 Deep Learning — `DEC / IDEC` (`Bab 6.3.1–6.3.3, 6.3.5`)
- **Jenis DL & Arsitektur (`dec_model.py`):** **Symmetric MLP Autoencoder + Clustering Layer Student's t** (memenuhi syarat $\ge 2$ *hidden layers*):
  - `Encoder`: `Linear(4->32) -> ReLU -> Linear(32->16) -> ReLU -> Linear(16->4)` (**`756`** params)
  - `Decoder`: `Linear(4->16) -> ReLU -> Linear(16->32) -> ReLU -> Linear(32->4)` (**`756`** params)
  - `Cluster Centers`: Parameter `(3, 4)` (`alpha = 1.0`, **`12`** params)
  - **Total Trainable Parameters (`model.summary()`):** **`1,524` parameter** (`128+32 + 512+16 + 64+4 + 64+16 + 512+32 + 128+4 + 12`).
- **Preprocessing DL:** Input shape `(853, 4)` `torch.float32`, transformasi `log1p + StandardScaler`, inisialisasi bobot *Xavier uniform*, tanpa augmentasi sintetis agar tidak menciptakan lokasi kebakaran fiktif.
- **Sanity Check Pretraining (`120` epoch, `Adam lr=1e-3`, `MSELoss`, `bs=64`):** Loss turun monoton dari **`1.057939`** (Epoch 1 `0.965804` -> Epoch 10 `0.053068` -> Epoch 30 `0.010754` -> Epoch 60 `0.004910`) ke **`0.000843`** (`0.000904` di Epoch 120).

---

### 3.4 Minggu 5 (`[O]`): Optimization Deep Learning (`DEC`)

- **Konfigurasi Training Final:** `Adam`, Joint IDEC Loss $L = L_{\text{KL}}(P \parallel Q) + 0.1 \cdot L_{\text{MSE}}(X, \hat{X})$, `batch_size=64`, `pretrain_epochs=120` (`lr=1e-3`), `finetune_lr=5e-4`, `tol=0.001`, berjalan di **`CUDA` (`NVIDIA GeForce RTX 4050 Laptop GPU`)** selama **`25.8602 detik`** (berhenti konvergen di Epoch **`200`** saat `delta_label = 0.000000 < 0.001`).

#### A. Perbandingan 3 Konfigurasi Optimasi & Ablasi $\gamma_{recon}$ (`dec_experiments.json`)
| Eksperimen / Ablasi | `lr` | `bs` | `gamma_recon` | `Epochs` | `Runtime (s)` | `Final KL` | `Final MSE` | `Sil (Feat)` | `Sil (Latent)` | `ARI vs Sel` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`opt_baseline_lr5e4_bs64_g01` *(Terpilih)*** | `5e-4` | 64 | `0.1` | **200** | **25.8602** | 0.047777 | **0.019528** | 0.480230 | 0.877686 | 1.000000 |
| `opt_high_lr1e3_bs64_g01` | `1e-3` | 64 | `0.1` | 170 | 17.8632 | 0.034141 | 0.016257 | 0.502399 | 0.917227 | 0.935683 |
| `opt_pure_kl_lr5e4_bs32_g00` | `5e-4` | 32 | `0.0` | 160 | 27.2932 | 0.037203 | **1.425551** | 0.504875 | 0.910094 | 0.900680 |
| *Ablasi* `gamma_0.00` (DEC Murni) | `5e-4` | 64 | `0.0` | 220 | — | 0.043634 | **1.281202** | 0.477886 | 0.901181 | — |

- **Sweep Jumlah Klaster (`k={3, 4, 5}`):** `k=3` dipilih (`Composite Score = 0.616801`, `Sil Feat=0.480230`, `DBI Feat=0.847784`, `Sil Latent=0.877686`, `DBI Latent=0.206765`) mengungguli `k=4` (`score=0.574129`, `DBI Feat=0.961312`) dan `k=5` (`score=0.540018`, `DBI Feat=1.136602`).
- **Diagnosis & Kurva Loss (`dec_training_history.png` & `dec_optimization_comparison.png`):**
  - *Total loss* turun halus dari Epoch 1 (`0.079060`, KL `0.078944`, MSE `0.001154`) -> Epoch 100 (`0.071683`, KL `0.069665`, MSE `0.020185`) -> Epoch 200 (**`0.049730`**, KL `0.047777`, MSE `0.019528`, `delta_label=0.0`).
  - **Generalization Gap Spasial 4 Kuadran (`NE/NW/SE/SW`):** `NE` (`Transfer ARI=0.9192`), `NW` (`0.8854`), `SE` (`0.9458`), `SW` (`0.7723`) -> rata-rata **`Mean Transfer ARI = 0.880687`** dan selisih *test minus train feature Silhouette* hanya **`-0.0135`** (`0.496729 - 0.510265`), membuktikan ketiadaan overfitting spasial. Namun kestabilan `5` seed DEC (`ARI = 0.687657`, varians CUDA `0.6858–0.6877`) lebih rendah daripada K-Means (`1.0000`), sehingga DEC diposisikan sebagai model pembanding representasi non-linear.
- **Model Final Tersimpan:** `outputs/models/dec/dec_model.pt` (`cluster_dec = {0: 444 sel / 2.97% hotspot, 1: 240 sel / 15.69% hotspot, 2: 169 sel / 81.35% hotspot}`).

---

## BAGIAN 4 — PERINTAH EKSEKUSI & VERIFIKASI CEPAT

```bash
# 1. Jalankan seluruh pipeline 8 tahap (data s.d. visualization + semua report JSON/MD/PNG)
python -m src.application.pipeline --stages all --mode cached

# 2. Jalankan ulang khusus pembangunan, optimasi & evaluasi 3 model (K-Means, HDBSCAN, DEC)
python -m src.application.pipeline --stages clustering --mode cached

# 3. Jalankan dashboard interaktif 12 halaman (P01–P12 termasuk Page 4, 5, 6, 11, & Simulator 3D P12)
python -m streamlit run src/application/app.py

# 4. Jalankan pengujian otomatis (unit, integrasi, regresi, & UI)
python -m pytest -v --tb=short
```
