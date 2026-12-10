# DOKUMEN PERTANGGUNGJAWABAN TEKNIS & AKADEMIK — MINGGU 3, MINGGU 4, DAN MINGGU 5

**Proyek:** FIREGUARD ID (*Forest & Land Fire Intelligence, Response, and Resource Optimization System*)  
**Wilayah Studi:** Provinsi Riau, Indonesia (`853` sel grid geografis `0.1° × 0.1°`, `89,874.50 km²`)  
**Matriks Fitur Terkunci (`config/features.yaml` v2.0.0):** `data/processed/clustering_matrix_scaled.parquet` (`853 × 4`: `hotspot_density_km2_scaled`, `fire_days_scaled`, `active_years_count_scaled`, `frp_total_density_mw_km2_scaled`)  
**Hardware Eksekusi Tercatat (`reports/clustering/model_comparison_v2.json`):** `Windows-10-10.0.26300-SP0`, Python `3.10.11`, `16` logical CPU cores, RAM `15.71 GB`, PyTorch `2.5.1+cu121`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU`, `scikit-learn 1.7.2`

> [!NOTE]
> **Adaptasi Metodologis (*Unsupervised Spatial Clustering* vs *Supervised Classification*):**  
> FIREGUARD ID menggunakan **Unsupervised Spatial Clustering** (bukan klasifikasi berlabel atau peramalan hotspot harian). Oleh karena itu, metrik klasifikasi (`Accuracy`, `F1`, *supervised validation loss*) tidak relevan dan digantikan secara sah oleh **validitas internal (*Silhouette*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*)**, **stabilitas *multi-seed* & *subsampling* (ARI/NMI)**, **konvergensi *KL + Reconstruction MSE* (khusus DEC/IDEC)**, serta **generalisasi *Leave-One-Quadrant-Out* (`NE/NW/SE/SW`)** (`data/split/spatial_fold_*_{train,test}.parquet`).

---

## RINGKASAN STATUS KETERPENUHAN MINGGU 3, 4, & 5

| Dokumen Aturan | Bab Terkait | Status Teknis | Bukti Notebook Tereksekusi | Bukti Kode & Artefak Utama |
|---|---|---|---|---|
| **Minggu 3 — `[M]` Model Design** | Bab 6.1, Bab 6.2.1–6.2.3 | **TERPENUHI 100%** | `notebooks/03_model_design_baseline_ml.ipynb` (`3/3` code executed)<br>`notebooks/03_model_design_advanced_ml.ipynb` (`2/2` code executed) | `src/models/kmeans_model.py`, `src/models/hdbscan_model.py`, `outputs/models/kmeans/*`, `outputs/models/hdbscan/*` |
| **Minggu 4 — `[M → O]` Tuning & DL Design** | Bab 6.2.4–6.2.5, Bab 6.3.1–6.3.3, 6.3.5 | **TERPENUHI 100%** | `notebooks/04_tuning_baseline_ml.ipynb` (`2/2` code executed)<br>`notebooks/04_tuning_advanced_ml.ipynb` (`2/2` code executed)<br>`notebooks/04_deep_learning_design.ipynb` (`2/2` code executed) | `reports/clustering/kmeans_experiments.json` (`k=2..8`), `reports/clustering/hdbscan_experiments.json` (`120` configs), `src/models/dec_model.py` (`1,524` params) |
| **Minggu 5 — `[O]` Optimization DL** | Bab 6.3.4, Bab 6.3.6–6.3.7 | **TERPENUHI 100%** | `notebooks/05_deep_learning_optimization.ipynb` (`3/3` code executed) | `reports/clustering/dec_experiments.json`, `reports/clustering/dec_training_history.png`, `reports/clustering/dec_optimization_comparison.png`, `outputs/models/dec/dec_model.pt` |
| **Asistensi Checkpoint 2 & 3** | Administratif Perkuliahan | **KEWENANGAN DOSEN / MAHASISWA** | Verifikasi tatap muka / persetujuan dosen (`Bpk. Gus Nanang`) | — |

---

# BAGIAN I — MINGGU 3: `[M]` MODEL DESIGN (BASELINE & ADVANCED)

## 1. Pemenuhan Tugas & Deliverable Minggu 3

### 1.1 Model 1 (Baseline): K-Means Clustering (`Bab 6.1.1–6.1.5`)
**Implementasi:** [`src/models/kmeans_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/kmeans_model.py), [`config/models.yaml`](file:///c:/Users/ghofu/FIREGUARD-ID/config/models.yaml), [`notebooks/03_model_design_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_baseline_ml.ipynb)

1. **Teori & Alasan Pemilihan Berdasarkan Karakteristik Data:**
   - Data aktivitas api pada `853` sel grid (`2021–2025`) menunjukkan kemiringan distribusi ekstrem (`249` sel dengan `0` deteksi, vs ekor kanan kronis seperti sel dengan `>100` deteksi). Setelah transformasi `log1p` pada `hotspot_density_km2`, `fire_days`, dan `frp_total_density_mw_km2` serta standarisasi `StandardScaler`, varians keempat fitur menjadi seimbang.
   - `sklearn.cluster.KMeans` dipilih sebagai **baseline partisional** karena kompleksitasnya ringan ($O(n \cdot k \cdot d \cdot i)$), deterministik terhadap inisialisasi `n_init=30`, mudah diinterpretasikan melalui sentroid balik ke satuan fisik asli (`_inverse_transform_centroids`), dan memberi partisi penuh 100% seluruh `853` sel (dibutuhkan oleh modul prioritisasi & riset operasi hilir).
2. **Hypothesis Space & Inductive Bias (`Bab 6.1.2`):**
   - **Hypothesis Space:** Himpunan seluruh partisi ruang fitur $\mathbb{R}^4$ yang dibentuk oleh $k$ vektor prototipe/sentroid $\{\mu_0, \dots, \mu_{k-1}\} \subset \mathbb{R}^4$, dengan batas keputusan berbentuk **diagram Voronoi linier (potongan hiperbidang)**.
   - **Inductive Bias:** Mengasumsikan klaster berbentuk **konveks/sferis**, bervarians seragam (*isotropic Gaussian*), dan dapat dipisahkan oleh jarak Euclidean ke sentroid terdekat dengan fungsi objektif meminimalkan *Within-Cluster Sum of Squares* (*Inertia*): $\min \sum_{c=0}^{k-1} \sum_{x_i \in C_c} \|x_i - \mu_c\|_2^2$.
3. **Konfigurasi Hyperparameter & Hasil Validasi Baseline (`k=3` terpilih):**
   - **Hyperparameter:** `n_clusters=3`, `n_init=30`, `max_iter=500`, `random_seed=42`, diuji kestabilan pada `seeds_stability = [42, 101, 202, 303, 404]`.
   - **Hasil Validasi Internal (`853` sel, `0` noise):**
     - `Inertia (WCSS)`: **`859.7184`**
     - `Silhouette Score`: **`0.544178`**
     - `Davies-Bouldin Index (DBI)`: **`0.714354`**
     - `Calinski-Harabasz Index (CHI)`: **`1261.715`**
     - `Multi-Seed Stability (5 seed, 10 pasangan)`: `mean_ari = 1.0000`, `min_ari = 1.0000`, `mean_nmi = 1.0000`
     - `Spatial Coherence Lift (Queen Adjacency, 6.388 pasang)`: **`1.288x`** (`neighbor_concordance = 0.554477` vs `random_baseline = 0.430507`)
     - `Leave-One-Quadrant-Out Spatial Validation (4 kuadran)`: `mean_test_silhouette = 0.537214`, `mean_test_dbi = 0.708193`, **`mean_transfer_ari = 0.972507`** (`min_transfer_ari = 0.929049`), `mean_transfer_nmi = 0.949837`
   - **Distribusi & Profil Sentroid K-Means (`outputs/models/kmeans/kmeans_centroids.csv`, tanpa melabeli ID sebagai risiko):**
     - `cluster_kmeans = 1` (`446` sel / `52.29%`): `470` hotspot (`3.03%`), mencakup seluruh `249` sel nol-deteksi (`mean_hotspot_density_km2 = 0.0127`, `mean_fire_days = 0.79`).
     - `cluster_kmeans = 0` (`329` sel / `38.57%`): `5,331` hotspot (`34.37%`), `0` sel nol-deteksi (`mean_hotspot_density_km2 = 0.1497`, `mean_fire_days = 10.63`, `mean_active_years = 3.47`).
     - `cluster_kmeans = 2` (`78` sel / `9.14%`): **`9,709` hotspot (`62.60%`)**, `0` sel nol-deteksi (`mean_hotspot_density_km2 = 1.2520`, `mean_fire_days = 43.92`, `mean_active_years = 4.12`, `mean_frp_total_density_mw_km2 = 8.4375`).

---

### 1.2 Model 2 (Advanced ML): HDBSCAN (`Bab 6.2.1–6.2.3`)
**Implementasi:** [`src/models/hdbscan_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/hdbscan_model.py), [`notebooks/03_model_design_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_advanced_ml.ipynb)

1. **Teori, Keunggulan, dan Kelemahan (`Bab 6.2.1`):**
   - **Teori:** *Hierarchical Density-Based Spatial Clustering of Applications with Noise* (`sklearn.cluster.HDBSCAN`, `scikit-learn 1.7.2`) menghitung *core distance* setiap titik berdasarkan `min_samples` tetangga terdekat, membentuk jarak *mutual reachability* $d_{\text{mreach-k}}(a,b) = \max\{\text{core}_k(a), \text{core}_k(b), d(a,b)\}$, membangun *minimum spanning tree* & pohon dendogram terkondensasi, lalu mengekstrak klaster dengan persistensi ($\lambda_{\max} - \lambda_{\text{birth}}$) paling stabil (*Excess of Mass / `eom`* atau `leaf`).
   - **Keunggulan pada Data Karhutla Riau:** (a) Tidak memaksa *outlier* ekstrem (sel kronis sangat tinggi di ekor distribusi 4D) masuk ke klaster berkerapatan sedang; (b) Menangkap struktur berkerapatan heterogen tanpa asumsi klaster sferis; (c) Mengidentifikasi tepat titik-massa nol deteksi (`249` sel identik) sebagai klaster tersendiri berprobabilitas `1.0`.
   - **Kelemahan:** (a) Tidak memberi penugasan klaster ke seluruh sel (`191` sel = `22.39%` dilabeli noise `-1`); (b) Evaluasi validitas internal hanya sah dihitung atas sel *core non-noise* (`exclude_noise_label=-1`); (c) Sensitif terhadap `min_samples` dan skala jarak 4D.
2. **Hypothesis Space & Inductive Bias (`Bab 6.2.2`):**
   - **Hypothesis Space:** Himpunan seluruh komponen terhubung kepadatan lokal (*connected level sets*) pada graf *mutual reachability* yang memenuhi ambang ukuran minimum `min_cluster_size` pada rentang ambang kepadatan $\lambda$.
   - **Inductive Bias:** Mengasumsikan **klaster sejati adalah wilayah kepadatan probabilitas tinggi yang kontinu secara topologis** dan dipisahkan oleh lembah berkerapatan rendah, sementara titik di wilayah jarang bukan bagian dari klaster (*noise `-1`*).
3. **Hasil Awal vs Evaluasi Non-Noise & Kebijakan Noise (`Bab 6.2.3`):**
   - **Kebijakan Ketat (`noise_policy`):** Noise `-1` **tidak pernah dihapus diam-diam** atau diasumsikan risiko rendah. Pada kenyataannya, `191` sel noise HDBSCAN (`22.39%` wilayah) menampung **`12,262` dari `15,510` total hotspot (`79.06%`)**, `mean_fire_days = 25.46`, `mean_frp_total_density_mw_km2 = 4.1950`!
   - **Perbandingan Awal Baseline (K-Means `k=3`) vs Advanced (HDBSCAN Konfigurasi Terpilih `(15, 10, eom)`):**
     - **K-Means (`k=3`, cakupan `853/853`):** `Silhouette = 0.544178`, `DBI = 0.714354`, `CHI = 1261.72`, `Spatial-Fold ARI = 0.972507`, `Train Time = 0.2929 s`.
     - **HDBSCAN (`8` klaster core = `662` sel, `191` noise `-1` = `22.39%`):** `Non-Noise Silhouette = 0.643293`, `DBI = 0.882913`, `CHI = 1656.8601`, `Coherence Lift = 1.4778x`, `80% Subsample ARI (5 seed) = 0.971355` (`min = 0.965665`), `Spatial-Fold ARI = 0.949771` (`min = 0.912508`), `Train Time = 0.0150 s`.
     - *Catatan Perbandingan Adil:* `Silhouette = 0.643293` HDBSCAN hanya diukur di atas `662` sel *core* setelah mengeluarkan `191` sel ekstrem sebagai `-1`, sehingga tidak dapat dibandingkan naif melawan `0.544178` K-Means tanpa melaporkan cakupan `22.39%` noise.

---

# BAGIAN II — MINGGU 4: `[M → O]` TUNING BASELINE/ADVANCED & DESAIN DEEP LEARNING

## 2. Pemenuhan Tugas & Deliverable Minggu 4

### 2.1 Tuning Sistematis Model Baseline & Advanced (`Bab 6.2.4–6.2.5`)
**Notebook:** [`notebooks/04_tuning_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_baseline_ml.ipynb) & [`notebooks/04_tuning_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_advanced_ml.ipynb)  
**Artefak Registry:** [`reports/clustering/kmeans_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/kmeans_experiments.json), [`reports/clustering/hdbscan_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/hdbscan_experiments.json)

#### A. Tuning Baseline Model 1 — Sweep `k = 2..8` K-Means (`n_init=30, max_iter=500`)
Di `config/models.yaml`, nilai awal `default_k` tercatat `4`. Melalui optimasi multi-kriteria (`_select_defensible_k` dengan gerbang keseimbangan `min_cluster_share >= 0.05`), seluruh `k=2..8` dievaluasi bukan hanya memakai in-sample Silhouette, tetapi menggabungkan stabilitas `5` seed dan validasi blok spasial `NE/NW/SE/SW`:

| `k` | `Inertia (WCSS)` | `Silhouette` $\uparrow$ | `DBI` $\downarrow$ | `CHI` $\uparrow$ | `Min Share` ($\ge 0.05$?) | `5-Seed ARI` $\uparrow$ | `Spatial-Fold ARI` $\uparrow$ | `Coherence Lift` | `Composite Score (+Parsimony)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1595.6014 | 0.543706 | 0.807048 | 968.76 | 0.315358 (Ya) | 1.0000 | 0.972086 | 1.1748x | 0.597470 |
| **3 (Terpilih)** | **859.7184** | **0.544178** | **0.714354** | **1261.71** | **0.091442 (Ya)** | **1.0000** | **0.972507** | **1.2880x** | **0.927763** |
| 4 *(Config awal)* | 614.6480 | 0.524246 | 0.805993 | 1287.97 | 0.057444 (Ya) | 0.9830 | 0.929674 | 1.3670x | 0.347819 |
| 5 | 473.1392 | 0.516500 | 0.819181 | 1316.82 | 0.037515 (**Tidak**) | 0.9958 | 0.948137 | 1.4122x | 0.451328 |
| 6 | 401.4729 | 0.534711 | 0.825204 | 1270.28 | 0.038687 (**Tidak**) | 0.9990 | 0.871176 | 1.4506x | 0.429335 |
| 7 | 349.6596 | 0.550538 | 0.779690 | 1234.89 | 0.036342 (**Tidak**) | 0.9861 | 0.970872 | 1.5006x | 0.651477 |
| 8 | 313.5294 | 0.551179 | 0.770737 | 1192.98 | 0.003517 (**Tidak**) | 0.9865 | 0.887381 | 1.5019x | 0.480795 |

- **Perbandingan Sebelum vs Sesudah Tuning (`k=4` awal vs `k=3` terpilih):** `Silhouette` naik (`0.524246 -> 0.544178`), `DBI` membaik tajam (`0.805993 -> 0.714354`), `5-Seed ARI` menjadi sempurna (`0.9830 -> 1.0000`), dan `Spatial-Fold ARI` naik (`0.929674 -> 0.972507`), serta menghindari fragmentasi mikro `<4%` seperti pada `k=5..8`.

#### B. Tuning Advanced Model 2 — Grid Search 120 Konfigurasi HDBSCAN
- **Search Space (`config/models.yaml`):**
  - `min_cluster_size`: `[10, 15, 20, 30, 40]` (`5` nilai)
  - `min_samples`: `[3, 5, 10, 15]` (`4` nilai)
  - `cluster_selection_method`: `["eom", "leaf"]` (`2` nilai)
  - `cluster_selection_epsilon`: `[0.0, 0.25, 0.5]` (`3` nilai)
  - Total ruang pencarian: $5 \times 4 \times 2 \times 3 = \mathbf{120}$ konfigurasi (`120/120` valid dieksekusi, `76/120` lolos gerbang seleksi keras).
- **Rentang Skor Sebelum vs Sesudah Tuning (`120` runs):**
  - Seluruh ruang grid: `Silhouette` berkisar **`0.48969`** (terendah) hingga `0.73364` (median **`0.608491`**), `noise_ratio` antara `0.063306`–`0.323564` (median `0.186401`).
  - Konfigurasi standar tanpa tuning (misal `(15, 5, eom, 0.0)`): `n_clusters=10`, `noise=19.23%`, `Silhouette=0.597998`, `DBI=0.883639`.
  - **Best Parameters Terpilih (Rank #1, `composite_selection_score = 0.804135`):** `min_cluster_size=15`, `min_samples=10`, `cluster_selection_method="eom"`, `cluster_selection_epsilon=0.0`, `metric="euclidean"` -> `n_clusters=8`, `noise_ratio=22.39%` (`191` sel), `Silhouette=0.643293` (+`0.0453` di atas `(15,5)`), `DBI=0.882913`, `CHI=1656.8601`, `Coherence Lift=1.4778x`, `Spatial-Fold ARI=0.949771`.
- **Kontrol Overfitting / Over-Fragmentation (`Bab 6.2.5`):**
  1. **Hard Eligibility Gates:** Menolak konfigurasi dengan klaster mikro (`min_cluster_share < 0.03`), fragmentasi berlebihan (`n_clusters > 10` atau `< 3`), atau penghapusan data berlebihan (`noise_ratio > 0.25`).
  2. **Validasi 4 Fold Spasial (`_conservative_test_projection`):** Tidak pernah mem-fit ulang secara optimistik tanpa kontrol—kuadran uji (`NE=150, NW=281, SE=293, SW=129`) diproyeksikan hanya jika berada di dalam kuantil radius `95%` dari sentroid latih (`NE` proj `Sil=0.8078`, `NW` proj `Sil=0.6478`, `SE` proj `Sil=0.6909`, `SW` proj `Sil=0.6427`; `mean ARI vs full = 0.949771`).
  3. **Audit Persistensi Pohon Kondensasi:** Menangani titik massa nol varians (`cluster 0`, `249` sel nol deteksi, `lambda_max = inf`) dengan flag `is_identical_point_mass = True`, sementara klaster lain memiliki persistensi berhingga (`lambda_max - lambda_birth`: `1.2011` pada klaster 1 hingga `164.5923` pada klaster 4).

---

### 2.2 Desain Model 3 (Deep Learning): DEC / IDEC (`Bab 6.3.1–6.3.3, 6.3.5`)
**Implementasi:** [`src/models/dec_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/dec_model.py), [`notebooks/04_deep_learning_design.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_deep_learning_design.ipynb)

1. **Pemilihan Jenis DL & Justifikasi (`Bab 6.3.1`):**
   - Jenis DL yang dipilih: **[x] MLP / Autoencoder Berbasis Tabular (`Deep Embedded Clustering / IDEC`)** (bukan CNN/LSTM karena unit analisis adalah `853 × 4` vektor fitur tabular geospasial tanpa citra mentah maupun klasifikasi deret waktu berlabel).
   - Alasan: *Symmetric MLP Autoencoder* memetakan ruang fitur non-linear `4D` ke ruang laten `4D` di mana klaster dapat dipadatkan (*clustering-oriented embedding*) lewat *Student's t-distribution soft assignment* $Q$ dan target distribusi dipertajam $P$ (Xie et al., 2016), sekaligus menjaga struktur lokal via rekonstruksi *decoder* (IDEC; Guo et al., 2017).
2. **Arsitektur, Inductive Bias & Rincian Parameter (`Bab 6.3.2` — Syarat $\ge 2$ Hidden Layers Terpenuhi):**
   - **Encoder:** `Linear(4 -> 32) -> ReLU -> Linear(32 -> 16) -> ReLU -> Linear(16 -> 4)` (`2` *hidden layers* + *latent linear bottleneck*).
   - **Decoder:** `Linear(4 -> 16) -> ReLU -> Linear(16 -> 32) -> ReLU -> Linear(32 -> 4)` (*symmetric linear output*).
   - **Clustering Layer:** Parameter latih `cluster_centers` berbentuk `(3, 4)` (`alpha = 1.0` derajat kebebasan Student's t).
   - **Inductive Bias Arsitektural:** Komposisi fungsi kontinu *piecewise-linear* (ReLU) menyisipkan bias keteraturan manifold berdimensi rendah, sementara layer sentroid mengasumsikan bahwa di ruang laten $Z$, anggota klaster terdorong mendekati sentroid lewat penalti KL divergence terhadap $P$.
   - **Rincian `model.summary()` PyTorch Aktual (Total = `1,524` Trainable Parameters):**

| Modul / Layer | Nama Tensor PyTorch | Bentuk (`shape`) | Jumlah Parameter |
|---|---|---|---:|
| Encoder Layer 0 | `autoencoder.encoder.0.{weight, bias}` | `(32, 4)` + `(32,)` | `128 + 32 = 160` |
| Encoder Layer 2 | `autoencoder.encoder.2.{weight, bias}` | `(16, 32)` + `(16,)` | `512 + 16 = 528` |
| Encoder Layer 4 (Latent) | `autoencoder.encoder.4.{weight, bias}` | `(4, 16)` + `(4,)` | `64 + 4 = 68` |
| *Subtotal Encoder* | — | `4 -> 32 -> 16 -> 4` | **`756`** |
| Decoder Layer 0 | `autoencoder.decoder.0.{weight, bias}` | `(16, 4)` + `(16,)` | `64 + 16 = 80` |
| Decoder Layer 2 | `autoencoder.decoder.2.{weight, bias}` | `(32, 16)` + `(32,)` | `512 + 32 = 544` |
| Decoder Layer 4 (Output) | `autoencoder.decoder.4.{weight, bias}` | `(4, 32)` + `(4,)` | `128 + 4 = 132` |
| *Subtotal Decoder* | — | `4 -> 16 -> 32 -> 4` | **`756`** |
| Student's t Centroids | `cluster_centers` | `(3, 4)` | **`12`** |
| **Total Parameter Latih** | `DECModel` (`k=3`) | — | **`1,524`** |

3. **Preprocessing Khusus DL (`Bab 6.3.3`):**
   - **Input Shape:** `(853, 4)` tipe `torch.float32`, divalidasi bebas `NaN` dan lolos `validate_no_leakage_columns()`.
   - **Normalisasi:** Transformasi `log1p` pada fitur miring diikuti `StandardScaler`, inisialisasi bobot *Xavier uniform* (`bias = 0`), dan **tanpa augmentasi sintetis** (menghindari penciptaan sel geografis fiktif di wilayah Riau).
4. **Sanity Check Training Awal Pretraining (`Bab 6.3.5`):**
   - Sebelum optimasi klaster, autoencoder dilatih `120` epoch (`Adam`, `lr = 0.001`, `MSELoss`, `batch_size = 64`):
   - **Bukti Loss Turun Monoton tanpa Error:** `initial_mse = 1.057939` -> Epoch 1: `0.965804` -> Epoch 2: `0.709614` -> Epoch 5: `0.227569` -> Epoch 10: `0.053068` -> Epoch 30: `0.010754` -> Epoch 60: `0.004910` -> Epoch 90: `0.003329` -> Epoch 120: **`0.000904`** (`final_mse = 0.000843` evaluasi penuh).

---

# BAGIAN III — MINGGU 5: `[O]` OPTIMIZATION DEEP LEARNING

## 3. Pemenuhan Tugas & Deliverable Minggu 5

**Implementasi:** [`src/models/dec_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/dec_model.py), [`notebooks/05_deep_learning_optimization.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/05_deep_learning_optimization.ipynb)  
**Artefak:** [`reports/clustering/dec_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_experiments.json), [`dec_training_history.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_training_history.png), [`dec_optimization_comparison.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_optimization_comparison.png), Checkpoint [`outputs/models/dec/dec_model.pt`](file:///c:/Users/ghofu/FIREGUARD-ID/outputs/models/dec/dec_model.pt)

### 3.1 Konfigurasi Training & Formulasi Objective (`Bab 6.3.4`)
- **Optimizer:** `Adam` (`torch.optim.Adam`)
- **Fungsi Loss Gabungan (IDEC):** $L_{\text{total}} = L_{\text{KL}}(P \parallel Q) + \gamma_{\text{recon}} \cdot L_{\text{MSE}}(X, \hat{X})$
- **Hyperparameter Terkonfigurasi (`config/models.yaml`):** `pretrain_epochs=120` (`lr=0.001`), `finetune_max_iter=300`, `finetune_lr=0.0005`, `batch_size=64`, `update_interval=10`, `tol=0.001` (berhenti lebih awal bila proporsi sel berpindah klaster $\delta_{\text{label}} < 0.001$), `alpha=1.0`, `gamma_recon=0.1`.
- **Resource & Waktu Training:** `CUDA` GPU (`NVIDIA GeForce RTX 4050 Laptop GPU`), waktu eksekusi model final terpilih **`25.8602 detik`**. *(Catatan portabilitas: otomatis beralih bersih ke CPU bila GPU tidak tersedia, terverifikasi oleh `test_dec_logs_full_epoch_history_params_and_plots`).*

### 3.2 Tabel Eksperimen Optimasi ($\ge 2$ Konfigurasi Berbeda, Ablasi Regularisasi $\gamma_{recon}$, & Sweep $k$)

#### A. Perbandingan 3 Konfigurasi Optimasi (`optimization_experiments`)
| Nama Eksperimen | `finetune_lr` | `batch_size` | `gamma_recon` | `Epochs Run` | `Runtime (s)` | `Final KL Loss` | `Final Recon MSE` | `Final Total Loss` | `Sil (Feature)` | `DBI (Feature)` | `Sil (Latent)` | `ARI vs Selected` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`opt_baseline_lr5e4_bs64_g01` *(Terpilih)*** | **0.0005** | **64** | **0.1** | **200** | **25.8602** | **0.047777** | **0.019528** | **0.049730** | **0.480230** | **0.847784** | **0.877686** | **1.000000** |
| `opt_high_lr1e3_bs64_g01` | 0.0010 | 64 | 0.1 | 170 | 17.8632 | 0.034141 | 0.016257 | 0.035767 | 0.502399 | 0.826982 | 0.917227 | 0.935683 |
| `opt_pure_kl_lr5e4_bs32_g00` | 0.0005 | 32 | 0.0 | 160 | 27.2932 | 0.037203 | **1.425551** | 0.037203 | 0.504875 | 0.825589 | 0.910094 | 0.900680 |

#### B. Ablasi Regularisasi Rekonstruksi (`gamma_recon_ablation`, `lr=5e-4, bs=64`)
| Konfigurasi | `Epochs Run` | `Converged` | `Final KL Loss` | `Final Recon MSE` | `Sil (Feature)` | `Sil (Latent)` | Diagnosis |
|---|---:|---|---:|---:|---:|---:|---|
| `gamma_0.00` (DEC Murni) | 220 | True | 0.043634 | **1.281202** | 0.477886 | 0.901181 | **Distorsi Manifold:** Tanpa penalti rekonstruksi ($\gamma=0$), *encoder* meruntuhkan titik laten ekstrem demi menurunkan KL sehingga *decoder* gagal merekonstruksi fitur (`MSE = 1.2812`). |
| **`gamma_0.10` (IDEC Terpilih)** | **200** | **True** | **0.047777** | **0.019528** | **0.480230** | **0.877686** | **Optimal Trade-off:** Menjaga rekonstruksi input (`MSE` turun **98.5%** dari `1.2812 -> 0.0195`) sambil mempertahankan separasi laten kuat (`Sil = 0.8777`). |

#### C. Sweep Jumlah Klaster DL (`n_clusters_sweep` pada $k \in \{3, 4, 5\}$)
| `n_clusters` | `Composite Score` | `Sil (Feature)` $\uparrow$ | `DBI (Feature)` $\downarrow$ | `CHI (Feature)` | `Sil (Latent)` $\uparrow$ | `DBI (Latent)` $\downarrow$ | `5-Seed ARI` (`Min ARI`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **3 *(Terpilih)*** | **0.616801** | **0.480230** | **0.847784** | 969.65 | **0.877686** | **0.206765** | `0.687657` (`0.445143`) |
| 4 | 0.574129 | 0.474487 | 0.961312 | 976.14 | 0.805496 | 0.393000 | `0.703986` (`0.545039`) |
| 5 | 0.540018 | 0.459503 | 1.136602 | 953.61 | 0.800480 | 0.389096 | `0.664582` (`0.509001`) |

- **Alasan Pemilihan Konfigurasi Final (`k=3, lr=5e-4, bs=64, gamma_recon=0.1`):**
  1. Memperoleh skor komposit tertinggi (`0.616801`) dengan DBI terbaik di ruang fitur (`0.847784`) dan separasi terbaik di ruang laten (`Sil = 0.877686`, `DBI = 0.206765`).
  2. Tetap dipilih meski `opt_high_lr1e3` mendapat `Sil Latent = 0.9172`, karena `lr=5e-4` menjaga kehalusan pembaruan sentroid selaras protokol `config/models.yaml` (`gamma_recon=0.1`) dan mencegah *feature-space collapse* yang terjadi pada `gamma_0.00` (`MSE = 1.4256` di `bs=32`).

### 3.3 Kurva Loss per Epoch, Plot & Diagnosis (`Bab 6.3.6–6.3.7`)
- **Log Epoch Lengkap ($\ge 10$ Epoch):** Tercatat **`120` epoch pretraining + `200` epoch fine-tuning** (`320` total epoch) secara per-epoch di `dec_experiments.json` serta diplot pada:
  1. [`reports/clustering/dec_training_history.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_training_history.png) (Kurva Pretraining MSE `Epoch 1..120` + Fine-tuning `KL Divergence`, `Reconstruction MSE`, `Total Joint Loss`, dan `delta_label` `Epoch 1..200`)
  2. [`reports/clustering/dec_optimization_comparison.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_optimization_comparison.png) (Perbandingan 3 eksperimen optimasi & ablasi `gamma_recon`)

| Epoch Fine-Tuning | `kl_loss` | `recon_mse` | `total_loss` ($KL + 0.1 \cdot MSE$) | `delta_label` | `active_clusters` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.078944 | 0.001154 | 0.079060 | 0.025791 | 3 |
| 10 | 0.061200 | 0.003665 | 0.061567 | 0.032825 | 3 |
| 20 | 0.070998 | 0.008622 | 0.071860 | 0.026964 | 3 |
| 50 | 0.077576 | 0.025919 | 0.080168 | 0.003517 | 3 |
| 100 | 0.069665 | 0.020185 | 0.071683 | 0.001172 | 3 |
| 150 | 0.056097 | 0.020823 | 0.058180 | 0.004689 | 3 |
| **200 *(Stop)*** | **0.047777** | **0.019528** | **0.049730** | **0.000000** (`< tol 0.001`) | **3** |

- **Diagnosis Konvergensi, Overfitting, & Stabilitas:**
  1. **Apakah *converge*?** **Ya** (`converged = True`; berhenti tepat di Epoch `200` karena `delta_label = 0.000000 < tol 0.001`, semua `3` klaster tetap aktif tanpa *cluster collapse*).
  2. **Apakah perlu epoch lebih banyak atau tuning `lr`?** Tidak perlu; perubahan label sudah `0.0%` pada Epoch `200` dan `loss` total melandai mulus dari `0.079060` ke `0.049730`.
  3. **Apakah mengalami *overfitting* spasial?** Dinilai jujur melalui **Validasi Blok Spasial *Leave-One-Quadrant-Out*** (bukan *val_loss* supervised, karena DEC bersifat *unsupervised*):

| Kuadran Uji (*Held-out*) | `n_train` | `n_test` | `Train Sil (Feat)` | `Test Sil (Feat)` | `Test Sil (Latent)` | `Transfer ARI vs Full` | `Epochs Run` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NE` | 703 | 150 | 0.507814 | 0.500045 | 0.810140 | 0.919199 | 140 |
| `NW` *(Gambut Kronis)* | 572 | 281 | 0.519244 | 0.442728 | 0.657685 | 0.885445 | 100 |
| `SE` | 560 | 293 | 0.485971 | 0.511153 | 0.772396 | 0.945771 | 140 |
| `SW` | 724 | 129 | 0.528032 | 0.532989 | 0.780320 | 0.772335 | 80 |
| **Rata-rata (`Mean`)** | — | **853** | **0.510265** | **0.496729** | — | **0.880687** | — |

  - **Generalization Gap (`Test - Train Feature Silhouette`):** hanya **`-0.0135`** rata-rata di seluruh 4 kuadran (tidak terjadi *overfitting* parah).
  - **Trade-off Jujur yang Harus Disampaikan:** Meski DEC mencapai pemisahan ruang laten tertinggi (`Latent Sil = 0.8777`, `mean assignment confidence = 0.9292`), kestabilan multi-seed DEC lebih rendah daripada K-Means (`Multi-Seed ARI = 0.687657`, `min = 0.445143`, varians float CUDA `0.6858–0.6877`, dengan `feature_sil_std = 0.0107`). Temuan inilah yang menjadi dasar pemilihan **K-Means (`k=3`) sebagai baseline operasional utama** dan DEC sebagai pembanding representasi non-linear pada Bab 7 & 8.

- **Distribusi & Checkpoint Model Final Tersimpan (`outputs/models/dec/dec_model.pt`):**
  - `cluster_dec = 0`: `444` sel (`52.05%`), `460` hotspot (`2.97%`), mencakup semua `249` sel nol-deteksi (`mean_hotspot_density_km2 = 0.0099`).
  - `cluster_dec = 1`: `240` sel (`28.14%`), `2,433` hotspot (`15.69%`), `0` sel nol-deteksi (`mean_hotspot_density_km2 = 0.0910`, `mean_fire_days = 7.60`).
  - `cluster_dec = 2`: `169` sel (`19.81%`), **`12,617` hotspot (`81.35%`)**, `0` sel nol-deteksi (`mean_hotspot_density_km2 = 0.7476`, `mean_fire_days = 30.10`, `mean_frp_total_density_mw_km2 = 4.7987`).

---

## DAFTAR ARTEFAK VERIFIKASI

1. **Minggu 3:** [`03_model_design_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_baseline_ml.ipynb), [`03_model_design_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/03_model_design_advanced_ml.ipynb), [`kmeans_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/kmeans_model.py), [`hdbscan_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/hdbscan_model.py), [`kmeans_centroids.csv`](file:///c:/Users/ghofu/FIREGUARD-ID/outputs/models/kmeans/kmeans_centroids.csv)
2. **Minggu 4:** [`04_tuning_baseline_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_baseline_ml.ipynb), [`04_tuning_advanced_ml.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_tuning_advanced_ml.ipynb), [`04_deep_learning_design.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/04_deep_learning_design.ipynb), [`kmeans_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/kmeans_experiments.json), [`hdbscan_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/hdbscan_experiments.json)
3. **Minggu 5:** [`05_deep_learning_optimization.ipynb`](file:///c:/Users/ghofu/FIREGUARD-ID/notebooks/05_deep_learning_optimization.ipynb), [`dec_model.py`](file:///c:/Users/ghofu/FIREGUARD-ID/src/models/dec_model.py), [`dec_experiments.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_experiments.json), [`dec_training_history.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_training_history.png), [`dec_optimization_comparison.png`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/dec_optimization_comparison.png), [`dec_model.pt`](file:///c:/Users/ghofu/FIREGUARD-ID/outputs/models/dec/dec_model.pt)
4. **Validasi Spasial & Gabungan:** [`spatial_validation_report.md`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/spatial_validation_report.md), [`model_comparison_v2.json`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/clustering/model_comparison_v2.json), [`cluster_profiles.csv`](file:///c:/Users/ghofu/FIREGUARD-ID/reports/vulnerability/cluster_profiles.csv)
