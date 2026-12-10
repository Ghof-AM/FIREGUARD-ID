# Panduan Ringkas & Mudah Dipahami: Proyek FIREGUARD-ID (`prototype-v3`)

Dokumen ini menjelaskan inti pengerjaan proyek **FIREGUARD-ID** dengan bahasa yang lebih sederhana, mulai dari tujuan, data yang dipakai, cara kerja model, hingga cara menjalankannya di komputer.

---

## 1. Apa Inti dari Proyek Ini?

**FIREGUARD-ID** adalah sistem untuk memetakan wilayah rawan kebakaran hutan dan lahan (karhutla) di **Provinsi Riau** dan membantu merencanakan penempatan sumber daya pemadam kebakaran (seperti posko, armada, dan petugas).

Secara garis besar, pengerjaan proyek ini dibagi menjadi 3 langkah utama:

1. **Mengumpulkan & Menyiapkan Data Wilayah Riau:** Wilayah Riau dibagi menjadi **853 kotak kecil (grid)** berukuran 0,1° × 0,1°. Setiap kotak diisi dengan data sejarah titik panas (kebakaran) dan kondisi alamnya dari tahun 2021–2025.
2. **Mengelompokkan Tingkat Kerawanan (Clustering):** Menggunakan _Machine Learning_ dan _Deep Learning_ tanpa label (_Unsupervised Learning_) untuk mengelompokkan 853 kotak tersebut ke dalam kelompok risiko (misalnya: aman/jarang terbakar, sedang, hingga sangat rawan).
3. **Optimasi Penempatan Sumber Daya:** Menggunakan perhitungan matematika (MILP) untuk menentukan di mana posko pemadam harus dibangun, berapa armada yang dibutuhkan, dan bagaimana pembagian shift petugas agar daerah rawan terlindungi secara maksimal dengan anggaran yang ada.

---

## 2. Dataset yang Digunakan

Data yang dipakai pada branch `prototype-v3` tercatat di `config/data_sources.yaml` dan berasal dari 8 sumber resmi:

1. **Titik Panas Utama — NASA FIRMS VIIRS NOAA-20 (`SRC-01`)**
   - Berisi catatan titik api/panas di Riau selama 2021–2025. Ini adalah bahan utama untuk melihat seberapa sering dan seberapa besar kebakaran terjadi di tiap kotak wilayah.
2. **Peta Batas Wilayah Riau — GADM 4.1 (`SRC-02`)**
   - Peta batas administratif Provinsi Riau yang dipakai untuk memotong data satelit agar hanya fokus di wilayah Riau dan membentuk 853 kotak grid.
3. **Titik Panas Pembanding — NASA FIRMS VIIRS S-NPP (`SRC-03`)**
   - Data titik panas dari satelit lain (S-NPP, 2021–2025, sebanyak 14.531 titik di Riau) yang disimpan terpisah sebagai data pembanding/tambahan.
4. **Data Cuaca & Kelembapan Tanah — ERA5-Land (`SRC-04`)**
   - Data kondisi iklim dan kelembapan tanah (2021–2025) di 26 titik pantau wilayah Riau.
5. **Data Curah Hujan — CHIRPS v3.0 (`SRC-05`)**
   - Data curah hujan bulanan selama 5 tahun (60 bulan), mencakup 849 dari 853 kotak wilayah Riau.
6. **Data Vegetasi & Tutupan Lahan — MODIS (`SRC-06`)**
   - Data kondisi tumbuhan dan jenis lahan. Statusnya masih _partial_ (belum dipakai penuh sebagai fitur utama) karena ada 6 kotak di tepi perairan yang datanya kosong (`NaN`).
7. **Data Ketinggian Tanah — Copernicus DEM 90m (`SRC-07`)**
   - Data topografi/elevasi permukaan tanah untuk seluruh 853 kotak wilayah secara lengkap.
8. **Peta Lahan Gambut — BIG Satu Peta / KLHK (`SRC-08`)**
   - Data sebaran ekosistem gambut di Provinsi Riau (lahan gambut sangat penting karena mudah terbakar dan sulit dipadamkan).

---

## 3. Cara Kerja Pemodelan (Model Design & Tuning)

Karena kita tidak memiliki label "aman" atau "bahaya" dari awal, proyek ini menggunakan metode **Unsupervised Learning** (mesin belajar mengelompokkan sendiri berdasarkan kemiripan data). Pengaturan parameternya tersimpan di `config/models.yaml`.

### A. Model Dasar (Baseline ML): **K-Means**

- **Lokasi:** `src/models/kmeans_model.py` | Notebook `03_model_design_baseline_ml.ipynb` & `04_tuning_baseline_ml.ipynb`
- **Cara Kerja:** K-Means membagi seluruh **853 kotak** ke dalam beberapa kelompok (_cluster_) berdasarkan kemiripan intensitas kebakarannya. Tidak ada satu kotak pun yang dibiarkan di luar kelompok.
- **Proses Tuning (Penyetelan):**
  - Dicoba pembagian menjadi 2 sampai 8 kelompok (`k_candidates: [2, 3, 4, 5, 6, 7, 8]`, default 4).
  - Diuji berulang kali dengan 5 angka acak berbeda (`[42, 101, 202, 303, 404]`) dan per wilayah untuk memastikan hasil pengelompokannya stabil dan tidak berubah-ubah.

### B. Model Lanjutan (Advanced ML & Tuning): **HDBSCAN**

- **Lokasi:** `src/models/hdbscan_model.py` | Notebook `03_model_design_advanced_ml.ipynb` & `04_tuning_advanced_ml.ipynb`
- **Cara Kerja:** Berbeda dengan K-Means yang memaksa semua kotak masuk kelompok, **HDBSCAN** mengelompokkan wilayah berdasarkan **kepadatan datanya**. Wilayah yang sifatnya nanggung atau aneh akan ditandai sebagai _noise_ (`-1`), sehingga kelompok inti yang terbentuk benar-benar murni.
- **Proses Tuning (Penyetelan):**
  - Menguji berbagai kombinasi ukuran kelompok minimal (`min_cluster_size: [10, 15, 20, 30, 40]`), kepadatan minimal (`min_samples: [3, 5, 10, 15]`), metode pemilihan klaster (`eom` dan `leaf`), serta jarak toleransi (`epsilon: [0.0, 0.25, 0.5]`).

### C. Desain Deep Learning: **DEC (Deep Embedded Clustering)**

- **Lokasi:** `src/models/dec_model.py` | Notebook `04_deep_learning_design.ipynb` & `05_deep_learning_optimization.ipynb`
- **Cara Kerja:** Data kebakaran sering kali punya pola yang rumit dan tidak lurus (_non-linear_). Oleh karena itu, digunakan jaringan saraf tiruan (**Autoencoder** berbasis PyTorch) untuk menyederhanakan data ke dalam ruang fitur inti (_latent space_) berdimensi 4 (`latent_dim: 4`, lapisan tersembunyi `[32, 16]`) sebelum dikelompokkan.
- **Proses Pengerjaan (2 Tahap):**
  1. **Tahap Pre-training (Belajar Memahami Data):** Autoencoder dilatih selama `120` putaran (_epochs_) untuk mempelajari pola penting dari data input agar bisa merekonstruksinya kembali.
  2. **Tahap Fine-tuning (Mempertajam Kelompok):** Model dilatih lagi hingga maksimal `300` iterasi untuk merapikan batas antar-kelompok di ruang fitur inti tersebut (menggabungkan _KL-divergence loss_ dan _reconstruction loss_), lalu diuji untuk 3, 4, dan 5 kelompok (`n_clusters_candidates: [3, 4, 5]`).

---
