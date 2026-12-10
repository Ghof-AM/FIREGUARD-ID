# FIREGUARD ID v3 — Streamlit Model Integration Contract

**Document Version:** `3.0.0-colab-contract`  
**Target Branch:** `prototype-v3`  
**Baseline Feature Schema:** `2.0.0-baseline`  
**Audit Scope:** `src/application/services/artifact_loader.py`, `src/application/pages/p04..p12`, `src/deployment/data_service.py`, `src/deployment/model_adapter.py`, `src/deployment/demand_weighting.py`, `outputs/models/`, `data/processed/`.

---

## 1. Tujuan & Prinsip Integrasi

Notebook Google Colab (`01_FIREGUARD_RESEARCH_PIPELINE.ipynb` dan `02_FIREGUARD_MODEL_EVALUATION.ipynb`) **bukanlah aplikasi Streamlit baru**, melainkan pipeline riset dan evaluasi independen yang harus menghasilkan artefak **kompatibel secara skema dan numerik** dengan aplikasi dashboard FIREGUARD ID v3 (12 halaman: `p01_overview.py` s.d. `p12_3d_deployment_simulator.py`).

### Aturan Keselamatan Integrasi
1. **Zero Silent Mutation:** Eksekusi notebook hanya menulis keluaran ke `artifacts/` dan `reports/colab/evaluation/`. Berkas produksi (`data/processed/`, `outputs/models/`, `reports/clustering/`) **tidak boleh ditimpa otomatis**.
2. **Explicit Adapter Pattern:** Karena Notebook 01 beroperasi secara terisolasi dan fungsional, Notebook 01 turut membangun berkas adaptor terverifikasi di `artifacts/streamlit_adapter/` serta melakukan pemeriksaan keselarasan skema, tipe data, nama kolom, urutan `grid_id`, dan konsistensi statistik terhadap skema produksi.
3. **Promosi Terkendali:** Apabila pengguna ingin mempromosikan artefak latih ulang dari `artifacts/` ke jalur produksi aplikasi, promosi hanya boleh dilakukan secara sadar sesudah seluruh pemeriksaan kompatibilitas di Bagian 6 **LULUS** dan diikuti uji regresi penuh (`python -m pytest`).

---

## 2. Daftar Artefak yang Dibutuhkan Aplikasi Streamlit

Aplikasi v3 mengakses data dan model melalui dua jalur resmi:

### A. Jalur P04–P11 (`src/application/services/artifact_loader.py`)
Halaman P04 (`p04_model_design.py`), P05 (`p05_model_optimization.py`), P06 (`p06_model_evaluation.py`), P07 (`p07_vulnerability_prioritization.py`), dan P09 (`p09_map_explorer.py`) membaca berkas berikut:

| Kebutuhan Halaman | Jalur Relatif Produksi | Jalur Ekuivalen dari Pipeline Colab (`artifacts/`) | Format |
|---|---|---|---|
| K-Means Experiment Registry | `reports/clustering/kmeans_experiments.json` | `artifacts/metrics/kmeans_experiments.json` | JSON |
| HDBSCAN Experiment Registry | `reports/clustering/hdbscan_experiments.json` | `artifacts/metrics/hdbscan_experiments.json` | JSON |
| DEC/IDEC Experiment Registry | `reports/clustering/dec_experiments.json` | `artifacts/metrics/dec_experiments.json` | JSON |
| Ringkasan Perbandingan v2/v3 | `reports/clustering/model_comparison_v2.json` | `artifacts/streamlit_adapter/model_comparison_v2.json` & `reports/colab/evaluation/evaluation_summary.json` | JSON |
| Tabel Perbandingan CSV | `reports/clustering/model_comparison.csv` | `reports/colab/evaluation/model_comparison.csv` | CSV |
| Profil Fitur Per Klaster | `reports/vulnerability/cluster_profiles.csv` | `artifacts/streamlit_adapter/cluster_profiles.csv` & `reports/colab/evaluation/cluster_profiles.csv` | CSV |
| Plot Pelatihan & Optimasi DEC | `reports/clustering/dec_training_history.png`, `dec_optimization_comparison.png` | `artifacts/figures/dec_training_history.png`, `dec_optimization_comparison.png` | PNG |
| Plot Evaluasi & Peta Klaster | `reports/clustering/model_comparison_plots.png`, `spatial_clusters_comparison.png` | `reports/colab/evaluation/evaluation_figures/*.png` | PNG |

### B. Jalur P12 — 3D Strategic Deployment Simulator (`src/deployment/data_service.py` & `model_adapter.py`)
Halaman P12 memuat `DeploymentDataBundle` lalu menyajikan antarmuka selektor model melalui `get_model_view()`:

| Komponen Bundle | Jalur Produksi Wajib | Jalur Output Notebook 01 (`artifacts/`) | Kunci Gabung (*Primary Key*) |
|---|---|---|---|
| Grid Prioritas & Kerentanan | `data/processed/riau_spatial_priorities.parquet` | Joined pada `grid_id` menggunakan `artifacts/data/processed/riau_grid_analytical.parquet` | `grid_id` (`GRID_0000`..`GRID_0852`) |
| Batas Administratif | `data/processed/riau_boundary.geojson` | `artifacts/data/processed/riau_boundary.geojson` | GeoJSON MultiPolygon |
| Model & Assignment K-Means | `outputs/models/kmeans/kmeans_model.joblib`, `kmeans_assignments.parquet` | `artifacts/models/kmeans/kmeans_model.joblib`, `artifacts/predictions/kmeans_assignments.parquet` | `grid_id` |
| Model & Assignment HDBSCAN | `outputs/models/hdbscan/hdbscan_model.joblib`, `hdbscan_assignments.parquet` | `artifacts/models/hdbscan/hdbscan_model.joblib`, `artifacts/predictions/hdbscan_assignments.parquet` | `grid_id` |
| Model & Assignment DEC | `outputs/models/dec/dec_model.pt`, `dec_assignments.parquet`, `dec_latent_embeddings.parquet` | `artifacts/models/idec/dec_model.pt`, `artifacts/predictions/dec_assignments.parquet`, `artifacts/predictions/dec_latent_embeddings.parquet` | `grid_id` |
| Profil Aktivitas Post-Hoc | `reports/vulnerability/cluster_profiles.csv` | `artifacts/streamlit_adapter/cluster_profiles.csv` | `(model, cluster_id)` |
| Metrik Perbandingan Model | `reports/clustering/model_comparison_v2.json` *(opsional)* | `artifacts/streamlit_adapter/model_comparison_v2.json` | `model_name` |

---

## 3. Kontrak Skema Input Fitur (`v2.0.0-baseline`)

Setiap model wajib menerima matriks `853 × 4` dengan urutan fitur, transformasi, dan parameter `StandardScaler` sebagai berikut:

| Urutan | Nama Kolom Mentah | Transformasi Pra-Scaling | Nama Kolom Terskala | `mean_` Produksi | `scale_` Produksi |
|---|---|---|---|---|---|
| 0 | `hotspot_density_km2` | `np.log1p(x)` | `hotspot_density_km2_scaled` | `0.126296` | `0.238535` |
| 1 | `fire_days` | `np.log1p(x)` | `fire_days_scaled` | `1.389917` | `1.208117` |
| 2 | `active_years_count` | **Identitas (linear, TANPA `log1p`)** | `active_years_count_scaled` | `2.016413` | `1.769141` |
| 3 | `frp_total_density_mw_km2` | `np.log1p(x)` | `frp_total_density_mw_km2_scaled` | `0.394339` | `0.638653` |

**Larangan Keras Skema:**
- Tidak boleh ada `NaN` atau `Inf` pada 4 kolom matriks klastering.
- Sel tanpa deteksi (`249` sel) bernilai `0` pada 4 fitur di atas, **sementara** fitur rasio/kondisional lain (`mean_frp_mw`, `dry_season_share`, dll.) pada `riau_grid_analytical.parquet` **harus tetap `NaN`**.
- Sebanyak 18 fitur terlarang (termasuk `confidence`, `vulnerability_score`, `priority_score`, `center_lon`, `center_lat`, `spatial_block`) tidak boleh dimasukkan ke matriks pelatihan/prediksi model.

---

## 4. Kontrak Skema Output Model, Serialisasi & Label

### 4.1 Serialisasi Model
1. **K-Means (`kmeans_model.joblib`):** Objek langsung `sklearn.cluster.KMeans` (`n_clusters=3, n_init=30, max_iter=500, random_state=42`). Harus mendukung `.predict(X_scaled)` dan `.transform(X_scaled)`.
2. **HDBSCAN (`hdbscan_model.joblib`):** **`dict`** Python (bukan estimator mentah!) dengan kunci wajib:
   - `model`: instance `sklearn.cluster.HDBSCAN` ter-fit
   - `params`: `dict` hyperparameter (`min_cluster_size`, `min_samples`, `cluster_selection_method`, `cluster_selection_epsilon`, `metric`)
   - `feature_columns`: daftar 4 nama fitur mentah
   - `scaled_feature_columns`: daftar 4 nama fitur terskala
   - `schema_version`: `"2.0.0-baseline"`
   - `n_samples`: `853`
3. **DEC / IDEC (`dec_model.pt`):** Checkpoint PyTorch `dict` (`torch.save`) yang kompatibel dengan `torch.load(..., map_location='cpu', weights_only=False)`, berisi kunci:
   - `model_state_dict`: bobot `DECModel` (mencakup `autoencoder.encoder.{0,2,4}`, `autoencoder.decoder.{0,2,4}`, serta `cluster_centers`)
   - `architecture`: `{'input_dim': 4, 'hidden_dims': [32, 16], 'latent_dim': 4, 'encoder_layers': [4, 32, 16, 4], 'decoder_layers': [4, 16, 32, 4], 'hidden_activation': 'ReLU', 'latent_activation': 'Linear', 'output_activation': 'Linear'}`
   - `parameter_counts`, `n_clusters` (`3`), `seed` (`42`), `feature_columns`, `config`, `cluster_centers`, `pretrain_history_full`, `finetune_epoch_history_full`, `metrics_feature_space`, `metrics_latent_space`.

### 4.2 Skema Tabel Assignment & Embeddings (`853` baris, terurut `GRID_0000..GRID_0852`)
- **`kmeans_assignments.parquet` (10 kolom):**
  `grid_id (str)`, `row_idx (int)`, `col_idx (int)`, `center_lon (float)`, `center_lat (float)`, `spatial_block (str)`, `cluster_kmeans (int)`, `kmeans_dist_to_centroid (float)`, `kmeans_min_other_dist (float)`, `kmeans_margin (float)`.
- **`hdbscan_assignments.parquet` (9 kolom):**
  `grid_id (str)`, `row_idx (int)`, `col_idx (int)`, `center_lon (float)`, `center_lat (float)`, `spatial_block (str)`, `cluster_hdbscan (int; -1 untuk noise)`, `hdbscan_membership_prob (float)`, `is_hdbscan_noise (bool)`.
- **`dec_assignments.parquet` (10 kolom):**
  `grid_id (str)`, `cluster_dec (int)`, `dec_assignment_conf (float)`, `dec_prob_0 (float)`, `dec_prob_1 (float)`, `dec_prob_2 (float)`, `dec_latent_0 (float)`, `dec_latent_1 (float)`, `dec_latent_2 (float)`, `dec_latent_3 (float)`.
- **`dec_latent_embeddings.parquet` (6 kolom):**
  `grid_id (str)`, `dec_latent_0..3 (float)`, `cluster_dec (int)`.

### 4.3 Kontrak Pemuatan `src/deployment/model_adapter.py` & `cluster_profiles.csv`
- `model_adapter.py` memetakan tiga string model resmi dalam UI:
  - UI `"K-Means"` -> kolom assignment `"cluster_kmeans"` -> nilai kolom `model` di `cluster_profiles.csv` **harus persis** `"K-Means (k=3)"` -> entri `model_comparison_v2.json["experiments"]` bernama `"K-Means"`.
  - UI `"HDBSCAN"` -> kolom assignment `"cluster_hdbscan"` -> nilai `model` di `cluster_profiles.csv` **harus persis** `"HDBSCAN"` -> entri `"HDBSCAN"`. Noise ditandai `cluster_id == -1` dan `is_noise == True`.
  - UI `"DEC"` -> kolom assignment `"cluster_dec"` -> nilai `model` di `cluster_profiles.csv` **harus persis** `"DEC (k=3)"` -> entri `"Deep Embedded Clustering (DEC)"`.
- Kolom wajib `cluster_profiles.csv` (20 kolom):
  `model, cluster_id, is_noise, n_cells, cell_share_pct, total_hotspots, hotspot_share_pct, zero_detection_cells, mean_hotspot_density_km2, median_hotspot_density_km2, mean_fire_days, median_fire_days, mean_active_years, mean_active_months, mean_frp_total_density_mw_km2, cond_median_frp_p90_mw, cond_mean_dry_season_share, cond_mean_night_share, qa_mean_high_conf_share, dominant_spatial_block`.
- **Aturan Interpretasi Label:** Streamlit P12 memeringkat klaster *secara dinamis pasca-pelatihan* melalui `compute_cluster_activity_index()` berdasarkan profil aktivitas aktual (`mean_hotspot_density_km2`, `mean_fire_days`, `mean_active_years`, `mean_frp_total_density_mw_km2`), sehingga permutasi nomor klaster ID antar-run **tidak pernah membalik tingkat kerentanan atau demand weight**.

---

## 5. Prosedur Pemuatan & Adaptor Eksplisit Colab -> Streamlit

Notebook 01 mengekspor struktur adapter di `artifacts/streamlit_adapter/` serta fungsi verifikasi kontrak:
1. Membaca `artifacts/model_artifact_manifest.json` untuk memastikan SHA-256 dan status `READY`.
2. Mengonversi keluaran fungsional Notebook 01 (yang menyimpan metadata tambahan pada penamaan file `idec/`) ke dalam tata letak dan skema eksak Streamlit (`kmeans_model.joblib`, `hdbscan_model.joblib` berbentuk `dict`, `dec_model.pt` dengan `state_dict` identik, ketiga file `*_assignments.parquet`, `dec_latent_embeddings.parquet`, `cluster_profiles.csv`, dan `model_comparison_v2.json`).
3. Menjalankan pemeriksaan kesetaraan otomatis terhadap berkas referensi di `data/processed/` dan `outputs/models/`:
   - Verifikasi panjang baris `== 853` dan urutan eksak `grid_id`.
   - Verifikasi keselarasan parameter `StandardScaler` (`max |diff| < 1e-6`).
   - Verifikasi `dec_model.pt` dapat dimuat ke arsitektur `[4, 32, 16, 4]` lalu menghasilkan matriks `Q` dengan jumlah baris probabilitas `= 1.0 ± 1e-5`.
   - Verifikasi struktur `cluster_profiles.csv` terbaca langsung tanpa error oleh fungsi yang setara dengan `load_deployment_data_bundle()` & `get_model_view()`.

---

## 6. Batasan Teridentifikasi (`Known Limitations`)

1. **Prediksi Out-of-Sample HDBSCAN:** `sklearn.cluster.HDBSCAN` tidak memiliki metode `.predict()` bawaan yang eksak seperti K-Means/DEC. Evaluasi out-of-sample pada fold spasial memakai *radius-bounded conservative centroid projection* (radius kuantil ke-95 per klaster) dan **tidak** diklaim setara dengan penghitungan ulang pohon densitas global.
2. **Ketergantungan P12 terhadap Prioritas Sintetis / Eksisting:** Jika ingin menghitung anggaran CAPEX/OPEX di P12, nilai tersebut tetap mewarisi asumsi skenario `SRC-10 (SYNTHETIC)` dari `config/optimization.yaml` dan estimasi waktu respons berbasis proxy Haversine/detour (`ESTIMATED RESPONSE TIME`), bukan model jaringan jalan aktual atau inventaris armada resmi BPBD.
3. **Pelatihan Batch vs Online:** Kedua notebook merangkum pelatihan batch statis untuk periode pengamatan 2021–2025 (`1.826` hari). Perubahan horizon tanggal atau resolusi grid mengharuskan eksekusi ulang Notebook 01 & Notebook 02 beserta penyesuaian parameter di `config/project.yaml`.
4. **Ketidakstabilan Multi-Seed DEC (`ARI = 0.6877`):** Nomor label klaster DEC dapat berotasi antar-seed, meskipun struktur semantik ruang laten tetap dapat direkonsiliasi oleh fungsi pemeringkatan *post-hoc* Streamlit.
