# FIREGUARD ID v3 — Panduan Membaca, Menginterpretasikan, dan Mempresentasikan Seluruh Visualisasi README

> **Dokumen Pendamping Resmi untuk [`README.md`](../../README.md) (`prototype-v3`).**
> Panduan ini disusun untuk mengajarkan cara berpikir analitis saat membaca **semua 59 elemen visual** dalam README FIREGUARD ID v3 (`36` gambar/peta/screenshot PNG, `3` diagram arsitektur Mermaid, `16` tabel terstruktur, dan `4` kelompok komponen interaktif Dashboard Streamlit / Leaflet HTML / WebGL 3D), lengkap dengan bukti numerik terverifikasi, catatan batasan (*caveats*), narasi presentasi akademis, 18 jawaban pertanyaan penguji, serta kamus rumus & istilah.

---

## DAFTAR ISI PANDUAN

- [Cara Memakai Panduan & 12 Aturan Emas Integritas Ilmiah](#cara-memakai-panduan--12-aturan-emas-integritas-ilmiah)
- [Bagian 0 — Kerangka Utama (`DIAG-01`, `TBL-01` s.d. `TBL-03`)](#bagian-0--kerangka-utama-diag-01-tbl-01-sd-tbl-03)
- [MODUL 1 — Data Understanding, Spatial Splitting & Exploratory Data Analysis (`L`)](#modul-1--data-understanding-spatial-splitting--exploratory-data-analysis-l)
- [MODUL 2 — Model Design: K-Means, HDBSCAN & DEC/IDEC (`M`)](#modul-2--model-design-k-means-hdbscan--decidec-m)
- [MODUL 3 — Hyperparameter Optimization & Experimental Sweeps (`O`)](#modul-3--hyperparameter-optimization--experimental-sweeps-o)
- [MODUL 4 — Model Evaluation, Validasi Spasial & Error Analysis (`P`)](#modul-4--model-evaluation-validasi-spasial--error-analysis-p)
- [MODUL 5 — Vulnerability Profiling & Spatial Prioritization (`OR Awal`)](#modul-5--vulnerability-profiling--spatial-prioritization-or-awal)
- [MODUL 6 — Operations Research M1–M6 MILP/MCLP (`OR Lanjutan`)](#modul-6--operations-research-m1m6-milpmclp-or-lanjutan)
- [MODUL 7 — Aplikasi Dashboard Terintegrasi 12 Halaman (`P01`–`P12`)](#modul-7--aplikasi-dashboard-terintegrasi-12-halaman-p01p12)
- [MODUL 8 — 3D Strategic Deployment Simulator (`Page 12` / `v3`)](#modul-8--3d-strategic-deployment-simulator-page-12--v3)
- [Bagian Penutup Lintas-Visualisasi — The FIREGUARD ID Analytical Story](#bagian-penutup-lintas-visualisasi--the-fireguard-id-analytical-story-from-satellite-observation-to-strategic-deployment)
- [Persiapan Presentasi Akademis (`Roadmap`, `Speaking Notes`, & `18 Q&A Penguji`)](#persiapan-presentasi-akademis-roadmap-speaking-notes--18-qa-penguji)
- [Glosarium & Referensi Formula Matematis](#glosarium--referensi-formula-matematis)

---

## Cara Memakai Panduan & 12 Aturan Emas Integritas Ilmiah

Sebelum membaca satu pun grafik atau peta, pahami aturan batas kebenaran yang mengikat seluruh sistem FIREGUARD ID v3 (lihat [manifest lengkap `59` elemen visual](../../reports/documentation/README_VISUALIZATION_READING_MANIFEST.csv)):

1. **Sumber Kebenaran Tunggal:** Seluruh angka di panduan ini diambil langsung dari artefak repositori branch `prototype-v3` (baseline audit `a263251`). Tidak ada angka yang dibulatkan secara sembarangan untuk mempermudah narasi.
2. **Jangan Ubah Hasil Eksperimen:** Ketidaksempurnaan (misal *5-seed ARI* DEC `0.6877` atau status `PARTIALLY_FEASIBLE` pada Mode A v3) dipertahankan apa adanya untuk dibaca secara kritis.
3. **Klaster ID Bukan Peringkat Risiko:** Angka `Cluster 0, 1, 2` dari `K-Means` dan `DEC` adalah penomoran algoritmik acak (*arbitrary*), bukan peringkat rendah-menengah-tinggi. Di K-Means, `C1` adalah *Low*, `C0` *Moderate*, `C2` *High*. Di DEC, `C0` *Low*, `C1` *Moderate*, `C2` *High*.
4. **Hotspot $\neq$ Kejadian Kebakaran Unik:** Angka `15,510` pada `SRC-01` adalah jumlah *deteksi piksel anomali termal satelit* (`375 m` VIIRS NOAA-20), bukan jumlah kebakaran terpisah atau luas area terbakar (*burned area*).
5. **Sel Nol Deteksi $\neq$ Bebas Risiko:** Terdapat `249 / 853` sel (`29.2%`) tanpa deteksi selama 2021–2025; label resminya selalu `No Detections Observed (QA Caveat)` karena tutupan awan/kanopi rapat dapat menutupi api kecil.
6. **Noise HDBSCAN `-1` $\neq$ Wilayah Aman:** Justru sebaliknya — `191` sel berlabel `-1` menampung **`79.06%` (`12,262`)** seluruh hotspot dan **seluruh 20 besar sel prioritas puncak Riau**!
7. **Pisahkan Ruang Evaluasi DEC (`Feature` vs `Latent`):** `Silhouette = 0.8777` dihitung di ruang laten terdistorsi KL ($Z \in \mathbb{R}^4$), tidak boleh disejajarkan mentah dengan `Silhouette = 0.5442` milik K-Means di ruang fitur terstandarisasi ($X \in \mathbb{R}^4$; DEC di $X$ adalah `0.4802`).
8. **Pisahkan Cakupan Sampel HDBSCAN (`662` vs `853`):** `Silhouette = 0.6433*` HDBSCAN hanya menghitung `662` sel inti dan membuang `191` sel noise transisi yang sulit.
9. **Skenario Operasional M1–M6 & P12 Adalah Sintetis:** Ditandai `is_synthetic_scenario=True` karena audit 14 endpoint instansi pemerintah (`SRC-10`) mengembalikan `0` aset mesin BPBD/Manggala Agni.
10. **Waktu Tempuh Adalah Proksi Matematis:** Rumus `haversine_km * 1.35 / 45 km/h` berlabel `ESTIMATED RESPONSE TIME`, bukan navigasi jalan raya nyata.
11. **Tinggi 3D Bukan Elevasi Medan:** Ekstrusi kolom 3D (`[0, 28,000]` m) adalah *analytical extrusion* dari skor prioritas/densitas/FRP; status relief web berkesinambungan adalah `TERRAIN_ELEVATION_UNAVAILABLE`.
12. **Transparansi Bug Diketahui:** Peta HTML statis [`07_optimized_infrastructure.html`](../../outputs/maps/07_optimized_infrastructure.html) mengalami galat JS `g.lon_rep_lon` (sehingga README menggunakan `FIG-11B` & `MAP-08`), dan basemap CARTO headless menampilkan watermark `API KEY REQUIRED`.

---

## Bagian 0 — Kerangka Utama (`DIAG-01`, `TBL-01` s.d. `TBL-03`)

Sebelum masuk ke data dan model, README membuka narasi dengan metadata identitas, tabel ringkasan temuan, serta diagram besar arsitektur siklus hidup.

### `DIAG-01` — Flowchart Siklus Hidup End-to-End `L–M–O–P + OR + v3`

- **A. Identitas Visualisasi:** ID `DIAG-01` | Bagian [`0. Kerangka ML Lifecycle (L–M–O–P)`](../../README.md#0-kerangka-ml-lifecycle-lmop--integrasi-decision-support) | File: [`README.md` (L75–105)](../../README.md) | Jenis: Mermaid `flowchart TD` | Tahap: Seluruh Siklus | Tujuan: Memetakan alur kerja data-ke-keputusan beserta loop umpan balik iteratif.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana seluruh komponen kode dan eksperimen FIREGUARD ID saling terhubung dari data mentah hingga simulator 3D?"* Diagram *top-down* dipilih agar pembaca melihat struktur bertingkat yang memisahkan ML (*discovery*) dari Riset Operasi (*decision*).
- **C. Anatomi Visualisasi:**
  - **5 Subgraph Utama:** `[L] Learning Problem & Data Engineering`, `[M] Unsupervised Model Design`, `[O] Hyperparameter Optimization`, `[P] Predict, Evaluate & Error Analysis`, dan `[OR + v3] Decision Support & 3D Simulator`.
  - **Kotak (Node):** Unit proses (`A1`..`OR3`) disertai ukuran matriks nyata (`853 × 4`, `1,524 params`, `15 Cluster Profiles`).
  - **Panah Padat (`-->`):** Aliran data/model maju satu arah.
  - **Panah Putus-Putus (`-.->`):** Loop umpan balik kritis dari `[P]` kembali ke `A3` (*Anti-Leakage Feature Matrix*): penghapusan `active_months` dan penolakan *11-feature dilution*.
- **D. Langkah Membaca:**
  1. Mulai dari kotak `A1` di atas (`10 Sumber Data SRC-01..10`) menuju `A2` (`853 sel 0.1°`) hingga terbentuk dua matriks di `A3`.
  2. Ikuti pemecahan paralel ke tiga keluarga model di `[M]` (`K-Means`, `HDBSCAN`, `DEC`).
  3. Telusuri setiap jalur penyetelan ke `[O]` (`O1`..`O3`) dan penggabungannya di `P1` untuk evaluasi *dual-space*.
  4. Perhatikan panah putus-putus dari `P2` ke `A3`: ini bukti bahwa fitur final bukan asumsi awal, melainkan hasil iterasi evaluasi.
  5. Turun ke `[OR + v3]` (`OR1` -> `OR2` -> `OR3`) untuk melihat bagaimana hasil ML berubah menjadi optimasi MILP dan Simulator 3D.
- **E. Interpretasi Hasil Aktual:** Menunjukkan satu arsitektur tunggal yang menyatukan data observasi nyata (`15,510` VIIRS) di blok atas/tengah dengan modul skenario sintetis (`OR2–OR3`) di hilir tanpa mencampurkan label risiko ke dalam input fitur.
- **F. Makna Ilmiah:** Pemisahan blok menegaskan batas epistemologis proyek: ML hanya menemukan pola aktivitas termal; penentuan kerentanan (`OR1`), skor prioritas, dan lokasi markas (`OR2`) adalah layer interpretasi dan optimasi operasional terpisah.
- **G. Hubungan Tahap Berikutnya:** Menjadi peta jalan konseptual yang dijabarkan satu per satu di Modul 1–8.
- **H. Kesimpulan:** Diagram ini membuktikan bahwa FIREGUARD ID v3 bukan sekadar kumpulan skrip terpisah, melainkan *pipeline* terstruktur berumpan balik yang memisahkan penemuan pola (*ML*) dari pengambilan keputusan (*OR*).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana (20–30 dtk):* "Diagram ini menunjukkan perjalanan proyek dari awal sampai akhir: kami mengambil 10 sumber data satelit di Riau, membentuk matriks 853 sel grid bebas kebocoran, melatih dan menyetel tiga model clustering berbeda, memvalidasi kesalahannya secara geografis dengan loop umpan balik fitur, lalu menyalurkan hasilnya ke prioritisasi, optimasi markas MILP, dan simulator 3D."
  - *Akademis (45–90 dtk):* "Kerangka L–M–O–P pada `DIAG-01` memodelkan separasi tegas antara *unsupervised discovery* dan *prescriptive operations research*. Pada tahap L–M–O, matriks `853 × 4` diproses paralel oleh K-Means, HDBSCAN, dan IDEC, lalu tahap P menghasilkan *feedback loop* empiris berupa eliminasi fitur *leakage* dan penolakan *11-feature extended schema* yang menurunkan Silhouette. Hanya keluaran klaster tervalidasi yang diteruskan ke *post-hoc profiling* (`OR1`), enam modul `HiGHS MILP` (`OR2`), serta antarmuka WebGL 12-halaman (`OR3`)."
  - *Antisipasi Tanya Penguji:* *"Mengapa panah kembali dari P2 ke A3 penting?"* → Jawab: Karena tanpa evaluasi `P2` dan uji ablasi, tim bisa saja tergoda memasukkan `11` fitur atau `active_months_count`, padahal uji kuantitatif membuktikan fitur tambahan justru menurunkan kualitas klasterisasi secara drastis (`FIG-08`).

### `TBL-01`, `TBL-02`, `TBL-03` — Tabel Identitas, Ringkasan Eksekutif & Traceability L–M–O–P

- **Identitas & Cara Membaca:**
  - `TBL-01` ([`README.md` L21–31](../../README.md)): Metadata proyek (judul v3, nama mahasiswa, NIM `244311042` / `244311047`, Prodi `Teknologi Rekayasa Perangkat Lunak`, Dosen `Bpk. Gus Nanang`, link branch `prototype-v3`, baseline SHA `a263251`, serta slot video dan target UN SDG `13.1`). **Catatan inkonsistensi jujur:** Laporan lama [`FINAL_REPORT_LMOP.md`](../../reports/academic/FINAL_REPORT_LMOP.md) L10 masih menulis `Teknologi Informasi`, sedangkan commit `44f9287` memperbaruinya menjadi `Teknologi Rekayasa Perangkat Lunak`.
  - `TBL-02` ([`README.md` L58–67](../../README.md)): Matriks KPI *executive summary* 7 baris. Cara membaca yang benar adalah membandingkan kolom tengah (**Metrik Terverifikasi**) berpasangan langsung dengan kolom kanan (**Artefak Bukti**) — misalnya `853 sel` berasal dari `riau_grid_analytical.parquet`, bukan estimasi kasar.
  - `TBL-03` ([`README.md` L107–114](../../README.md)): Jembatan antara konsep teori 6 tahap (`L, M, O, P, OR, v3`) dengan direktori kode (`src/`), *notebook* (`01`–`07`), dan berkas laporan JSON/MD.
- **Kesimpulan & Caveat:** Ketiga tabel pengantar memastikan proyek dapat diaudit langsung hingga ke berkas sumbernya dan memisahkan dengan jelas capaian tes v2 (`75`) vs v3 (`23`, total **`98 passed`**).

---

## MODUL 1 — Data Understanding, Spatial Splitting & Exploratory Data Analysis (`L`)

Sebelum masuk ke 8 visualisasi utama Modul 1, kuasai terlebih dahulu **10 konsep dasar geospasial-analitik** yang digunakan di semua grafik berikutnya:

1. **Grid Analisis `0.1° × 0.1°` & Alasan `853` Sel:** Satu derajat lintang/bujur di khatulistiwa (Riau berada di sekitar `-1.1°` s.d. `2.9°` LU) kira-kira `111.3 km`, sehingga petak `0.1° × 0.1°` berukuran ~`11.1 × 11.1 km` (luas geodesik ~`123 km²` jika utuh di darat, namun lebih kecil jika terpotong garis pantai atau pulau). Ketika jaring petak berpotongan (*intersect*) dengan poligon resmi GADM 4.1 Riau (`89,874.50 km²`), tepat **`853` sel** berada di dalam/menyentuh wilayah daratan Riau (dengan `1` lubang interior dikeluarkan secara geometris oleh [`geometry.py`](../../src/geospatial/geometry.py)).
2. **Pembagian Blok Spasial `NE, NW, SE, SW`:** Riau dibagi berdasarkan garis median koordinat pusat sel menjadi 4 kuadran: Timur Laut (`NE=150`), Barat Laut (`NW=281`), Tenggara (`SE=293`), Barat Daya (`SW=129`). Ini dipakai untuk *Leave-One-Quadrant-Out Spatial Cross-Validation* agar model tidak diuji pada sel yang bertetangga langsung secara acak (*spatial autocorrelation leakage*).
3. **Deteksi Hotspot Satelit vs Kejadian Kebakaran Aktual:** Satelit NASA NOAA-20 VIIRS merekam piksel anomali termal `375 m` setiap kali melintas siang/malam. Satu kebakaran gambut yang menyala selama 5 hari seluas beberapa ratus hektare bisa menghasilkan puluhan titik hotspot. Jadi **`15,510` deteksi bukan `15,510` kejadian api unik**, melainkan kepadatan kejadian/durasi sinyal panas.
4. **`hotspot_count` / `hotspot_density_km2` vs `fire_days`:** Jika suatu hari terjadi 20 piksel hotspot bersamaan di 1 sel, `hotspot_count` bertambah `+20`, sedangkan `fire_days` hanya bertambah **`+1`** hari kalender! Karena itu, **`fire_days` mengukur ketahanan/persistensi api antar-hari**, sedangkan `hotspot_density_km2` mengukur sebaran/intensitas ruang per km².
5. **Fire Radiative Power (`FRP`, MW):** Ukuran laju pelepasan energi panas radiatif api saat satelit melintas dalam satuan Megawatt (`MW`). Kebakaran tajuk intens atau gambut dalam berenergi tinggi menghasilkan FRP lebih besar (`max = 291.9 MW`, median = `3.20 MW`), sehingga `frp_total_density_mw_km2` membedakan api ringan singkat dari pembakaran intensif bermassa besar.
6. **Distribusi *Right-Skewed* / *Heavy-Tailed*:** Sebagian besar sel memiliki aktivitas sangat kecil/nol, sementara hanya segelintir sel ekstrem yang melonjak hingga puluhan kali lipat rata-rata (buntut panjang ke kanan pada histogram). Inilah alasan matematis kita menggunakan transformasi `log1p(x) = ln(1 + x)` sebelum `StandardScaler`.
7. **Zero Inflation (`249` Sel Nol):** Hampir sepertiga grid (`249 / 853 = 29.2%`) memiliki nilai tepat `0` untuk deteksi, hari api, dan tahun aktif. Tanpa pemahaman domain, pengamat bisa menyangka `249` sel itu "aman". Padahal sel nol tersebut mencakup zona berawan persisten, kanopi rapat, maupun pesisir/hutan basah yang tetap perlu diberi catatan `QA Caveat`.
8. **Cara Membaca Korelasi (`r` Raw vs `log1p`):** Koefisien korelasi Pearson `r ∈ [-1, +1]` mengukur keeratan hubungan linear antar dua variabel. Nilai mendekati `+1` artinya saat variabel X naik, Y hampir selalu ikut naik secara proporsional. Karena data amat miring (*skewed*), `r(fire_days, active_years_count)` di skala mentah hanya **`0.407`**, tetapi setelah dikompresi `log1p`, hubungan log-linearnya menguat menjadi **`0.9244`**.
9. **Global Moran's I (`0.2020`) & Autokorelasi Spasial Positif:** Indeks statistik spasial dalam rentang `[-1, +1]` yang menguji apakah nilai suatu sel berkorelasi dengan nilai sel tetangganya (*queen contiguity*, termasuk sudut diagonal). Nilai `I = 0` artinya acak sempurna; **`I = +0.2020`** membuktikan bahwa sel berdensitas hotspot tinggi **cenderung mengelompok berdekatan secara geografis** (bukan kebetulan acak), memvalidasi pendekatan zonasi spasial dan penempatan markas terpadu.

---

### `FIG-01` — Peta Area Studi Riau, Blok Kuadran & Klip Hotspot VIIRS

- **A. Identitas:** `FIG-01` | [`README.md` §2.2](../../README.md#22-area-studi--strategi-pembagian-spasial-spatial-splitting) | [`fig_01_study_area_and_quadrants.png`](../../docs/assets/readme/fig_01_study_area_and_quadrants.png) | Jenis: Peta 2-Panel | Tahap: `L` (*Spatial Domain & Splitting*) | Generator: [`generate_readme_figures.py`](../../scripts/documentation/generate_readme_figures.py).
- **B. Tujuan & Konteks:** Menjawab *"Di mana lokasi geografis ke-853 sel unit analisis kita dan bagaimana pembagian wilayah uji spasialnya?"* Dipilih peta 2-panel berdampingan agar batas administratif, partisi evaluasi (`Panel A`), dan densitas observasi mentah (`Panel B`) dapat langsung dibandingkan pada koordinat `Longitude/Latitude` yang identik.
- **C. Anatomi Visualisasi:**
  - **Sumbu:** Sumbu X = `Longitude (°E)` (`100.0°–103.5° BT`), Sumbu Y = `Latitude (°N)` (`-1.0°–3.0° LU`).
  - **Panel A (`0.1° Grid & 4 Quadrants`):** 853 petak persegi berwarna sesuai kuadran: Biru = `NW (281)`, Hijau Teal = `NE (150)`, Oranye = `SW (129)`, Ungu = `SE (293)`. Garis hitam tipis = poligon GADM 4.1 (`73` bagian). Bintang merah = `Pekanbaru Hub` (`0.5071° LU, 101.4478° BT`).
  - **Panel B (`VIIRS N20 Hotspots & Zero-Detection Cells`):** Latar petak abu kebiruan = `249` sel nol deteksi; kuning krem = `604` sel pernah ada deteksi; titik-titik merah = `15,510` observasi VIIRS N20 terklip.
- **D. Langkah Membaca:**
  1. Cek luas & batas poligon Riau pada judul (`89,874.50 km²`, `73 Parts`, `1 Interior Hole`).
  2. Bandingkan batas garis warna kuadran di Panel A terhadap garis hitam batas provinsi dan posisi bintang Pekanbaru.
  3. Pindai Panel B: identifikasi area berkepadatan titik merah tinggi (utara-tengah pesisir/Rokan Hilir-Dumai dan tenggara Pelalawan/Indragiri) serta wilayah abu-abu (`zero-detection`) di sel selatan-barat dan pesisir pulau.
- **E. Interpretasi Hasil Aktual:** `NW` (`281`) dan `SE` (`293`) menampung mayoritas sel daratan serta gugusan titik merah paling padat, sedangkan `SW` (`129`) dan pulau-pulau kecil utara di `NE` (`150`) relatif lebih sedikit titik panasnya. Tidak ada satu pun dari `15,510` titik merah berada di luar garis hitam poligon Riau (`100%` *polygon-clipped* dari `595,676` baris raw Indonesia).
- **F. Makna Ilmiah:** Unit spasial `0.1°` telah bersih secara topologis (`Shapely`) dan partisi geografis `NE/NW/SE/SW` memastikan variasi lanskap Riau teruji merata saat validasi silang. *(Catatan caveat: batas GADM 4.1 adalah batas akademik, bukan batas resmi kadastral BIG/Kemendagri)*.
- **G. Hubungan Tahap Berikutnya:** Menjadi kerangka grid utama untuk ekstraksi fitur (`FIG-02`) dan pembagian fold uji `FIG-08`.
- **H. Kesimpulan:** Seluruh analisis berdiri di atas `853` sel `0.1°` terverifikasi di dalam batas Riau (`89,874.50 km²`) dengan blok kuadran `NE/NW/SE/SW` siap uji spasial.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Peta ini menunjukkan area studi Provinsi Riau yang kami bagi menjadi 853 petak grid berukuran 0.1 derajat. Di kiri adalah pembagian 4 kuadran untuk pengujian model antar-wilayah, dan di kanan adalah lokasi tepat 15,510 deteksi hotspot satelit VIIRS tahun 2021–2025."
  - *Akademis:* "`FIG-01` mendokumentasikan diskritisasi spasial poligon GADM 4.1 Riau seluas `89,874.50 km²` menjadi `853` sel `0.1°` setelah mengeluarkan 1 lubang interior. Partisi empat kuadran berbasis median centroid (`NE=150, NW=281, SE=293, SW=129`) berfungsi sebagai *spatial blocking scheme* guna mencegah kebocoran autokorelasi pada validasi lintas-wilayah, sedangkan klip poligon menyaring `15,510` deteksi valid tanpa menyertakan sel lautan."
  - *Tanya Penguji:* *"Mengapa pakai grid persegi `0.1°` daripada batas kecamatan?"* → Agar luas unit analisis seragam untuk membandingkan densitas spasial (`/km²`), selaras dengan resolusi iklim ERA5/CHIRPS (`~9–11 km`), dan bebas distorsi ukuran kecamatan yang sangat tidak seimbang.

---

### `TBL-04` & `FIG-02` — Audit 10 Sumber Data (`SRC-01..SRC-10`) & Kebijakan `NaN` Jujur

- **A. Identitas:** `TBL-04` (`README.md` L163–174) & `FIG-02` | [`README.md` §2.3](../../README.md#23-register--audit-kualitas-10-sumber-data-src-01src-10) | [`fig_02_data_quality_missingness.png`](../../docs/assets/readme/fig_02_data_quality_missingness.png) | Sumber Data: [`v2_source_status.csv`](../../reports/data_acquisition/v2_source_status.csv), [`riau_grid_extended.parquet`](../../data/processed/riau_grid_extended.parquet), [`clustering_matrix_scaled.parquet`](../../data/processed/clustering_matrix_scaled.parquet) | Tahap: `L` (*Data Audit*).
- **B. Tujuan & Konteks:** Menjawab *"Seberapa lengkap dan jujur seluruh sumber data? Apakah ada celah data yang ditutupi oleh angka 0 palsu?"* Grafik batang horizontal chosen untuk membandingkan tingkat kelengkapan antar 10 sumber (`Panel A`) dan persentase `NaN` yang dipertahankan (`Panel B`).
- **C. Anatomi Visualisasi:**
  - **Panel A (`Multi-Source Recovery Status Registry`):** Sumbu X = `% cakupan grid terobservasi` (`0–100%`), Sumbu Y = `SRC-01..SRC-10`. Warna Hijau = `AVAILABLE (6)`, Oranye = `PARTIAL (3)`, Merah/0 = `SYNTHETIC (1: SRC-10)`.
  - **Panel B (`Honesty Audit: Preserved NaNs`):** Sumbu X = `% sel dengan NaN` dari `853` sel. Batang teratas = `Baseline 4-Feature Matrix` (`0 cells / 0.00%`), batang di bawah = data kondisional/kontekstual (`249` sel nol deteksi, `262` sel S-NPP nol, `4` serpihan CHIRPS, `6` serpihan NDVI MODIS, `642` label non-KHG BIG).
- **D. Langkah Membaca:**
  1. Periksa warna status di Panel A dan baca label angkanya — perhatian khusus pada `SRC-10` yang `0%` terisi mesin sehingga bertuliskan **`SYNTHETIC (SRC-10)`**.
  2. Cocokkan baris pada `TBL-04` untuk melihat alasan mengapa `SRC-06` (`6/853` pulau air `NaN`), `SRC-08` (absen KHG utara `Rokan Hilir/Siak/Dumai`), dan `SRC-09` (*crowd-sourced* OSM) berstatus `PARTIAL`.
  3. Perhatikan Panel B baris pertama: konfirmasi **tepat `0 cells (0.00%)`** `NaN` pada `clustering_matrix_scaled.parquet`, sementara dataset konteks tetap menyimpan `NaN` jujur.
- **E. Interpretasi Hasil Aktual:** Audit menemukan bahwa: (1) Matriks klasterisasi utama benar-benar bebas `NaN` (`0/853`), tetapi nilai hilang alamiah (seperti rata-rata FRP pada `249` sel nol api atau label gambut pada `642` sel non-KHG) **tidak pernah ditimpa nol**; (2) Audit `SRC-04` mengoreksi klaim naif bahwa arsip Open-Meteo adalah murni ERA5-Land — faktanya adalah `best_match=ecmwf_ifs` dengan `4` anchor pesisir *sea-mask* `SM=0.0`; (3) Pencarian pada 14 portal pemerintah untuk `SRC-10` hanya mengembalikan 12 titik kantor kabupaten, tidak ada armada/kru/budget resmi.
- **F. Makna Ilmiah:** Kredibilitas ilmiah bergantung pada integritas *missingness*: memaksa `mean_frp_mw = 0` pada `249` sel tanpa api akan mendistorsi statistik energi termal, sehingga fitur klasterisasi hanya memakai variabel densitas/frekuensi terdefinisi penuh sementara `NaN` kondisional diisolasi ke dataset kontekstual.
- **G. Hubungan Tahap Berikutnya:** Memberi jaminan bahwa input `clustering_matrix_scaled.parquet` aman masuk K-Means, HDBSCAN, dan DEC tanpa error imputasi maupun *feature leakage*.
- **H. Kesimpulan:** Dari 10 sumber data resmi, `6 AVAILABLE`, `3 PARTIAL`, `1 SYNTHETIC`, dan `0` imputasi palsu pada `clustering_matrix_scaled` (`853 × 4`).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Grafik ini membuktikan kejujuran data kami. Kami mengaudit 10 sumber data; enam tersedia penuh, tiga parsial (termasuk gambut dan jalan OSM), dan satu sintetis karena inventaris armada BPBD/Manggala Agni tidak tersedia di portal publik. Di sebelah kanan terlihat bahwa nilai kosong alami tidak kami palsukan jadi nol, sementara 4 fitur utama model tetap 100% bebas NaN."
  - *Akademis:* "`FIG-02` dan `TBL-04` mendokumentasikan audit provenans multi-sumber serta kebijakan *strict zero silent imputation*. Meskipun `riau_grid_extended.parquet` mempertahankan *structural NaNs* secara eksplisit—seperti `29.19%` sel tanpa FRP rata-rata dan `0.70%` serpihan air pesisir MODIS—matriks desain terkunci `853 × 4` (`2.0.0-baseline`) terverifikasi bersih (`0.00% NaN`) tanpa pencampuran sensor NOAA-20 vs S-NPP."
  - *Tanya Penguji:* *"Kenapa SRC-03 (VIIRS S-NPP, 14,531 baris) tidak digabung saja dengan SRC-01 (NOAA-20, 15,510 baris)?"* → Karena perbedaan waktu lintasan satelit dan karakteristik sensor menyebabkan *double-counting* jika dijumlahkan mentah; S-NPP dipertahankan sebagai arsip validasi silang independen.

---

### `EDA-01` — Tren Tahunan Deteksi VIIRS & Komposisi QA Confidence (2021–2025)

- **A. Identitas:** `EDA-01` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`eda_1_annual_trend_qa.png`](../../reports/eda/eda_1_annual_trend_qa.png) | Jenis: *Stacked Bar Chart* | Tahap: `L` (*EDA*) | Generator: [`src/eda_pipeline.py`](../../src/eda_pipeline.py).
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana dinamika aktivitas termal dari tahun ke tahun di Riau dan seberapa besar proporsi level kepercayaan sensor FIRMS?"*
- **C. Anatomi Visualisasi:** Sumbu X = `Year` (`2021`..`2025`); Sumbu Y = `Hotspot Detections (count)` (`0`–`4,000+`); Tumpukan warna = `FIRMS QA Confidence`: Abu-kebiruan (`Low l`), Oranye (`Nominal n`), Merah bata (`High h`); Label di atas batang = total tahunan. Footer menegaskan `Detections != Unique Fires`.
- **D. Langkah Membaca:**
  1. Baca angka total di puncak tiap batang untuk melihat tren antar-tahun.
  2. Bandingkan tinggi bagian oranye (`Nominal`) terhadap garis tipis merah di puncak (`High`) dan abu-abu di dasar (`Low`).
- **E. Interpretasi Hasil Aktual:** Total `15,510` deteksi berfluktuasi tajam: **`2021 = 3,081`**, turun di tahun basah **`2022 = 1,715`**, lalu menanjak di **`2023 = 3,308`**, **`2024 = 3,402`**, hingga puncak 5-tahun **`2025 = 4,004`**. Proporsi kualitas QA sangat stabil dan didominasi **`nominal (n)` (`95.0%` = `14,740`)**, sementara **`high (h)` (`2.3%` = `361`)** dan **`low (l)` (`2.6%` = `409`)** amat kecil sepanjang 5 tahun.
- **F. Makna Ilmiah:** Variasi tahunan membuktikan fenomena ini non-stasioner antar-tahun (pengaruh tahun kering seperti El Niño 2023 vs tahun basah La Niña 2022), sehingga penggunaan fitur `active_years_count` (`0..5` tahun aktif) sangat penting untuk membedakan lokasi terbakar satu tahun saja dengan titik api kronis berulang. Selain itu, karena `nominal` mendominasi `95%`, menyaring model hanya pada kelas `high` akan membuang `97.7%` bukti — itulah sebabnya `confidence` harus dibatasi sebagai QA metadata!
- **G. Hubungan Tahap Berikutnya:** Memotivasi penggunaan `active_years_count` pada tahap fitur serta aturan blokir `forbidden_features: [high_conf_share]` di [`config/features_baseline.yaml`](../../config/features_baseline.yaml).
- **H. Kesimpulan:** Deteksi VIIRS di Riau memuncak di 2025 (`4,004`) dan 2023 (`3,308`) dengan `95.0%` berstatus QA `nominal`.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Grafik batang ini memperlihatkan jumlah titik panas tiap tahun dari 2021 sampai 2025. Tahun 2022 paling rendah karena relatif basah, lalu naik drastis di 2023 dan mencapai puncak di 2025. Sebagian besar deteksi (95%) bertanda confidence nominal, yang hanya kami pakai sebagai informasi kualitas data, bukan fitur latih."
  - *Akademis:* "`EDA-01` memvisualisasikan distribusi temporal `15,510` observasi VIIRS N20 (`2021–2025`) yang terklip di Riau beserta stratifikasi `confidence (l/n/h)`. Kontras antar-tahun (`1,715` pada 2022 vs `4,004` pada 2025) memvalidasi perlunya metrik persistensi multi-tahun, sementara dominasi kelas `nominal` (`95.0%`) melatarbelakangi pemisahan ketat *QA metadata* dari fitur klasterisasi."
  - *Tanya Penguji:* *"Jika tahun 2025 tertinggi, kenapa tidak analisis tahun 2025 saja?"* → Karena satu tahun tunggal rawan bias cuaca musiman sesaat; agregasi 5 tahun menangkap kekronisan lokasi berulang (`active_years_count`).

---

### `EDA-02` — Siklus Musiman Bimodal Deteksi VIIRS di Riau

- **A. Identitas:** `EDA-02` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`eda_2_seasonal_cycle.png`](../../reports/eda/eda_2_seasonal_cycle.png) | Jenis: *Line Chart with Shaded Range* | Tahap: `L`.
- **B. Tujuan & Konteks:** Menjawab *"Apakah deteksi hotspot Riau mengikuti pola iklim musiman tertentu?"* Kurva garis + pita rentang menunjukkan rata-rata bulanan sekaligus variasi antar-tahun ekstrem di bulan yang sama.
- **C. Anatomi Visualisasi:** Sumbu X = `Calendar Month` (`Jan`..`Dec`); Sumbu Y = `Monthly Detections (count)` (`0`–`>2,100`). Garis merah tebal bertitik = `5-Year Monthly Mean`. Pita merah muda = `Min–Max Annual Range`. Pita vertikal krem kiri = `Dry Peak 1 (Feb–Mar)`; pita peach kanan = `Dry Peak 2 (Jul–Sep)`.
- **D. Langkah Membaca:**
  1. Ikuti garis merah tebal (`mean`) dari Januari hingga Desember untuk mengenali jumlah puncak (*peaks*).
  2. Amati lebar pita merah muda (`min–max range`) untuk melihat bulan dengan volatilitas antar-tahun terbesar.
- **E. Interpretasi Hasil Aktual:** Terlihat jelas pola **musim kemarau bimodal khas zona ekuatorial Riau**: lonjakan pertama terjadi pada **Februari–Maret** (rata-rata mencapai >400 di Maret, ekstrem >950 di Feb), menurun selama musim hujan Apr–Jun, lalu meledak tajam pada **Juli** (`5-year mean` tertinggi di bulan **7** mendekati `~850`, dengan rentang maksimum menembus **`>2,100` deteksi dalam sebulan**) dan bertahan di gelombang kedua **Juli–September** (disertai puncak sekunder di Oktober tertentu sebelum melandai ke Desember).
- **F. Makna Ilmiah:** Pola bimodal mengonfirmasi bahwa aktivitas termal Riau terikat kuat dengan siklus muson ekuatorial — membuktikan sinyal fisik nyata, bukan derau sensor satelit acak.
- **G. Hubungan Tahap Berikutnya:** Menjelaskan mengapa fitur kontekstual `dry_season_share` dihitung untuk profil *post-hoc* kerentanan dan menuntut kesiapan armada M3–M4 sepanjang tahun (`2 shift/hari`).
- **H. Kesimpulan:** Riau mengalami dua puncak musiman kemarau (Feb–Mar dan puncak utama Jul–Sep dengan rata-rata tertinggi di bulan Juli).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Grafik musiman ini memperlihatkan dua puncak kekeringan di Riau dalam setahun: periode Feb–Mar dan puncak utama Jul–Sep. Garis tebal adalah rata-rata 5 tahun, dan bayangan merah muda menunjukkan seberapa ekstrem lonjakan pada tahun kering seperti puncak Juli yang menembus 2.000 deteksi."
  - *Akademis:* "`EDA-02` menangkap karakteristik iklim ekuatorial *bimodal* Riau (`Feb–Mar` dan `Jul–Sep`, dengan rata-rata puncak pada bulan ke-7 dan variabilitas ekstrem `min–max` melebihi `2,100` deteksi/bulan). Konsistensi musiman ini mengonfirmasi validitas fisik sinyal VIIRS sebelum masuk agregasi level sel."
  - *Tanya Penguji:* *"Kenapa ada puncak sedikit di Oktober pada pita atas?"* → Karena perpanjangan kemarau El Niño tertentu menggeser akhir musim kering ke awal Oktober sebelum hujan akhir tahun masuk pada November–Desember.

---

### `EDA-03` — Distribusi Kepadatan Grid & *Zero Inflation* (`249` Sel Nol)

- **A. Identitas:** `EDA-03` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`eda_3_grid_distributions.png`](../../reports/eda/eda_3_grid_distributions.png) | Jenis: Histogram Skala Log Y + Bar Recurrence | Tahap: `L`.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana sebaran beban hotspot di 853 sel Riau — merata atau menumpuk ekstrem di sedikit tempat?"*
- **C. Anatomi Visualisasi:**
  - **Panel Kiri:** Histogram `Hotspot Density (detections/km²)` (`0`..`7`) dengan **Sumbu Y Logaritmik (`10⁰, 10¹, 10²`)** (`Number of 0.1° Cells`).
  - **Panel Kanan:** Bar chart `Multi-Year Recurrence (Active Years out of 5)`: Sumbu X = `0..5` tahun aktif, Sumbu Y = jumlah sel (`0..250`), tiap batang diberi angka eksplisit (`249, 148, 120, 121, 106, 109`).
- **D. Langkah Membaca:**
  1. Perhatikan sumbu Y panel kiri: karena berskala pangkat 10, batang kiri setinggi `10²` (~ratusan sel) sebenarnya ratusan kali lebih besar dari batang kanan setinggi `10⁰` (`1` sel di densitas `~4` dan `~7/km²`).
  2. Cek batang `0` vs `4 + 5` di panel kanan untuk melihat polarisasi *nol deteksi* vs *kronis*.
- **E. Interpretasi Hasil Aktual:**
  - **Ekstrem *Right-Skewed / Heavy-Tailed*:** Mayoritas besar sel berkumpul di densitas `< 0.5 deteksi/km²`, namun buntut kanan memanjang jauh hingga `~7 deteksi/km²`.
  - **Polarisasi `249` vs `215`:** Sebanyak **`249` sel (`29.2%`)** tidak aktif sama sekali (`0` tahun, batang abu-abu), sedangkan **`106 + 109 = 215` sel (`25.2%`)** aktif berulang di **4 sampai 5 tahun penuh** (batang oranye-merah)!
- **F. Makna Ilmiah:** Ketimpangan ekstrem ini membuktikan secara matematis: (1) jika fitur mentah langsung dimasukkan ke K-Means atau DEC tanpa `log1p`, 2 sel berdensitas `4–7/km²` akan menarik sentroid seluruh provinsi dan melumpuhkan pemisahan klaster lain; (2) dominasi `249` sel nol mengonfirmasi *zero inflation* sebagai massa titik tersendiri di algoritma berbasis densitas (HDBSCAN `C0`).
- **G. Hubungan Tahap Berikutnya:** Alasan mutlak di balik penerapan transformasi `log1p -> StandardScaler` pada [`src/features/pipeline.py`](../../src/features/pipeline.py) dan lahirnya kategori *post-hoc* `No Detections Observed (QA Caveat)`.
- **H. Kesimpulan:** Sebaran api di Riau sangat pincang (*249 sel nol*, beberapa outlier sangat padat, dan `215` sel berulang 4–5 tahun), sehingga transformasi `log1p` wajib dilakukan sebelum pemodelan.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Dua grafik ini menunjukkan dua sifat penting data Riau. Di kiri (skala logaritmik), hampir semua petak punya kepadatan rendah sementara hanya beberapa petak yang luar biasa padat — disebut right-skewed. Di kanan, ada 249 petak yang tak pernah terdeteksi selama 5 tahun, namun ada 215 petak yang terbakar berulang selama 4 sampai 5 tahun."
  - *Akademis:* "`EDA-03` memperlihatkan karakteristik *heavy-tailed right-skewness* (`0` s.d. `~7 detections/km²` pada sumbu Y logaritmik) dan *zero-inflation* (`249/853 = 29.2%`). Temuan distribusi bimodal antar-persisten (`4–5` tahun = `215` sel) dan `zero-point mass` ini menjadi dasar empiris keharusan transformasi `log1p` sebelum *StandardScaler* agar algoritme berbasis jarak Euclidean tetap terkalibrasi baik."
  - *Tanya Penguji:* *"Kenapa sumbu Y histogram kiri dibuat log scale?"* → Karena jika linear, batang `0`–`0.2` akan menjulang mendekati 600–700 sehingga batang ekor kanan bernilai 1–3 sel tidak akan terlihat sama sekali.

---

### `EDA-04` — Distribusi FRP (`log10 MW`) & Matriks Korelasi 4 Fitur (`log1p`)

- **A. Identitas:** `EDA-04` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`eda_4_frp_and_correlations.png`](../../reports/eda/eda_4_frp_and_correlations.png) | Jenis: Histogram + Heatmap Korelasi | Tahap: `L`.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana sebaran intensitas energi radiatif api (FRP) dan apakah 4 fitur klasterisasi kita terlalu redundan (kolinear sempurna)?"*
- **C. Anatomi Visualisasi:**
  - **Panel Kiri:** Histogram `log10(FRP [MW])` (`-1.0`..`2.5`, berarti `0.1 MW`..`316 MW`) dari `n=15,510` deteksi vs `Detection Count`.
  - **Panel Kanan:** Heatmap 4×4 `Clustering Feature Correlation (log1p-transformed)` memakai skala merah kekuningan (`0.0..1.0`).
- **D. Langkah Membaca:**
  1. Konversi sumbu X panel kiri dengan $10^x$ (`0.0 = 1 MW`, `0.5 ≈ 3.16 MW`, `1.0 = 10 MW`, `2.0 = 100 MW`).
  2. Baca angka di sel luar-diagonal panel kanan dan pastikan tidak ada pasangan dua fitur berbeda yang bernilai `>= 0.99` (kolinear identik).
- **E. Interpretasi Hasil Aktual:**
  - Puncak distribusi energi berada di sekitar `log10(FRP) ≈ 0.5–0.7` (`~3.2–5.0 MW`, sejalan dengan median `3.20 MW`), dengan ekor kanan memanjang sampai hampir `~300 MW` (`max = 291.9 MW`).
  - Korelasi antar fitur pasca-`log1p`: `r(hotspot_density_km2, frp_total_density_mw_km2) = 0.90`, `r(fire_days, active_years_count) = 0.92` *(spesifik `0.9244` di CSV)*, `r(hotspot_density, fire_days) = 0.70`, `r(hotspot_density, active_years) = 0.49`, `r(fire_days, frp) = 0.69`, `r(active_years, frp) = 0.54`.
- **F. Makna Ilmiah:** Korelasi `0.90` (intensitas ruang vs energi radiatif) dan `0.92` (persistensi harian vs multi-tahun) menunjukkan **dua sumbu fenomena yang saling berkaitan namun berbeda**: sumbu *besaran beban termal* dan sumbu *ketahanan kronis berulang*. Perhatikan bahwa korelasi tidak berarti `active_years` *menyebabkan* `fire_days`, serta pada skala *raw* korelasinya jauh lebih kecil (`0.407`) karena pengaruh skewness. *(Catatan: variabel lebih kolinear lagi yaitu `active_months_count` sudah disisihkan dari daftar fitur `2.0.0-baseline`)*.
- **G. Hubungan Tahap Berikutnya:** Mengonfirmasi tidak ada kolinearitas ekstrem (`r < 0.95`) antar 4 dimensi input ke model klasterisasi.
- **H. Kesimpulan:** Keempat fitur terkunci memiliki korelasi positif moderat-hingga-kuat (`0.49–0.92` di `log1p`) yang merepresentasikan dua dimensi pelengkap: intensitas ruang-energi dan kekronisan waktu.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Di kiri terlihat distribusi energi panas (FRP) dalam skala log10 yang berpusat sekitar 3–5 MW. Di kanan terlihat korelasi keempat fitur kami setelah log1p; ada hubungan kuat antara kepadatan hotspot dengan FRP (0.90) dan antara hari api dengan tahun aktif (0.92), tetapi korelasi antara tahun aktif dan kepadatan hotspot hanya 0.49, sehingga keduanya membawa informasi berbeda."
  - *Akademis:* "`EDA-04` memvalidasi dua dimensi orthogonal parsial dalam matriks `2.0.0-baseline`: pasangan intensitas energi/spasial (`r = 0.90`) dan pasangan persistensi temporal (`r = 0.92`), dengan korelasi silang antar-dimensi berkisar `0.49–0.69`. Skala `log1p` menjelaskan mengapa `r(fire_days, active_years)` terbaca `0.9244` dibanding `0.407` pada skala mentah."
  - *Tanya Penguji:* *"Kenapa korelasi `0.92` tidak memicu pembuangan salah satu antara `fire_days` dan `active_years_count`?"* → Karena keduanya mengukur resolusi waktu berbeda: satu sel bisa punya `30 fire_days` dalam **1 tahun saja** (kasus akut satu musim, mis. El Niño), sementara sel lain punya `15 fire_days` tersebar di **5 tahun** (kasus berulang kronis `3 hari/tahun`).

---

### `EDA-05` — Peta Sebaran Kepadatan Spasial & Global Moran's I (`0.2020`)

- **A. Identitas:** `EDA-05` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`eda_5_spatial_density_moran.png`](../../reports/eda/eda_5_spatial_density_moran.png) | Jenis: Peta Scatter Grid 2D | Tahap: `L`.
- **B. Tujuan & Konteks:** Menjawab *"Apakah sel-sel yang panas itu tersebar acak di seluruh Riau atau membentuk klaster geografis yang saling berdekatan?"*
- **C. Anatomi Visualisasi:** 853 petak persegi sesuai koordinat `Latitude/Longitude`, diwarnai gradien `inferno_r` dari kuning pucat (`0.00`) hingga ungu tua–hitam (`>2.00`) untuk nilai `log1p(Hotspot Density [detections / km²])`. Judul memuat `Moran's I = 0.202` (`0.2020` di ringkasan teks).
- **D. Langkah Membaca:**
  1. Cari petak berwarna jingga kemerahan, ungu, dan hitam paling pekat.
  2. Amati apakah petak gelap tersebut muncul sendirian dikelilingi kuning pucat, atau cenderung bertetangga dengan petak oranye/merah lainnya.
- **E. Interpretasi Hasil Aktual:** Terlihat klasterisasi geografis jelas pada sabuk utara-tengah sekitar `(1.5°–2.5° LU, 100.3°–101.7° BT)` (Rokan Hilir–Dumai–Bengkalis, titik hitam pekat puncak sekitar `1.65° LU, 101.45° BT`) serta koridor tenggara-timur sekitar `(-0.8° s.d. 0.6° LU, 102.0°–103.3° BT)` (Indragiri Hulu/Hilir & Pelalawan). Nilai **Global Moran's I = `0.2020`** mengonfirmasi autokorelasi spasial positif (*queen-contiguity*) jauh di atas nol acak.
- **F. Makna Ilmiah:** Karena aktivitas hotspot mengelompok di ruang geografis (`I = 0.2020`), validasi acak biasa (*random train-test split*) pasti akan bocor secara spasial karena sel tetangga saling mirip — sekaligus membenarkan mengapa strategi mitigasi bisa dibangun dalam bentuk koridor regional & markas pemadam radius `35 km`.
- **G. Hubungan Tahap Berikutnya:** Mendorong desain validasi blok kuadran (*Leave-One-Quadrant-Out*) di Tahap `P` dan komponen *spatial corridor spillover* (`factor_spatial_corridor`) di Prioritisasi Fase 7.
- **H. Kesimpulan:** Sebaran hotspot Riau bukan kebetulan acak (`Moran's I = 0.2020`), melainkan membentuk kantong konsentrasi persisten yang terstruktur secara spasial.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Peta ini memetakan tingkat kepadatan hotspot di tiap sel. Terlihat titik-titik paling gelap (ungu-hitam) tidak muncul acak, melainkan menggerombol di sabuk utara-pesisir dan tenggara. Secara statistik diukur dengan Global Moran's I sebesar 0.2020 yang berarti ada pengelompokan spasial positif."
  - *Akademis:* "`EDA-05` menguji autokorelasi spasial global terhadap `log1p(hotspot_density_km2)` di atas bobot ketetanggaan *queen-contiguity* `853` sel, menghasilkan `Global Moran's I = 0.2020`. Konsentrasi tinggi pada koridor pesisir utara dan lahan gambut tenggara secara empiris mewajibkan *spatial blocking* pada evaluasi model serta mendasari fitur koridor bertetangga pada prioritisasi."
  - *Tanya Penguji:* *"Bukankah `0.202` masih tergolong rendah karena jauh dari `1.0`?"* → Pada grid `853` sel geografis luas yang juga berisi `29.2%` sel nol dan variasi lokal antar-petak kebun/hutan, nilai Moran's I `0.202` antar *queen-neighbors* sudah merepresentasikan pengelompokan struktur regional yang nyata dan signifikan dibandingkan nilai ekspektasi acak sekitar `-0.0012`.

---

### `MAP-01` — Peta Interaktif Leaflet Observasi VIIRS NOAA-20 (`01_historical_hotspots.html`)

- **A. Identitas:** `MAP-01` | [`README.md` §2.5](../../README.md#25-exploratory-data-analysis-eda--bukti-visual-primer) | [`map_01_historical_hotspots.png`](../../docs/assets/readme/map_01_historical_hotspots.png) | Sumber HTML: [`outputs/maps/01_historical_hotspots.html`](../../outputs/maps/01_historical_hotspots.html) | Generator: [`src/visualization/maps.py`](../../src/visualization/maps.py) & [`capture_dashboard_screenshots.py`](../../scripts/documentation/capture_dashboard_screenshots.py) | Tahap: `L` (*Observed Raw Exploration*).
- **B. Tujuan & Konteks:** Menjawab *"Di mana lokasi koordinat lintang/bujur eksak masing-masing 15,510 deteksi satelit secara interaktif?"* Berbeda dengan `EDA-05` yang sudah diagregasi ke grid, `MAP-01` memplot titik mentah di atas peta basemap gelap Esri dengan panel kendali KPI & filter.
- **C. Anatomi Visualisasi:**
  - **Peta Utama:** Batas biru muda Riau GADM 4.1 (`89,874.50 km²`) + `15,510` lingkaran titik oranye (`Nominal`), merah (`High`), kuning (`Low`). **Radius lingkaran** sebanding dengan besar **FRP (MW)**.
  - **Banner Atas:** Peringatan gelap *"RAW OBSERVATIONS — NASA FIRMS VIIRS N20 Detections (2021–2025). Hotspots are thermal anomalies, NOT unique fire incidents or burned area."*
  - **Sidebar Kanan:** Tag `RAW OBSERVATIONS`, kartu metrik (`15,510 Displayed / Total Clipped from 595,676 raw IDN`, `3.20 MW Median / Max 291.9 MW`, `361 h / 14,740 n / 409 l`), dropdown interaktif *Acquisition Year* & *QA Confidence Level*, serta legenda & kotak guardrail.
- **D. Langkah Membaca:**
  1. Baca kartu ringkasan kanan untuk melihat angka total terklip dan median/maks FRP.
  2. Amati sebaran warna (hampir semua oranye `n`, hanya sedikit merah `h` dan kuning `l`).
  3. Perhatikan lingkaran berukuran ekstra besar yang menandai peristiwa kebakaran dengan energi pelepasan radiatif (`FRP`) sangat tinggi (`hingga 291.9 MW`).
- **E. Interpretasi Hasil Aktual:** Memperjelas struktur mikro: hotspot membentuk klaster padat sepanjang garis pantai timur-utara, koridor jalan perkebunan tengah, dan semenanjung pesisir/Indragiri, sementara batas pegunungan barat daya relatif jarang titiknya.
- **F. Makna Ilmiah:** Visualisasi tingkat pengamatan primer (`Raw Observations`) sebelum seluruh agregasi grid dan model diterapkan — memisahkan fakta observasi fisik satelit dari model inferensial.
- **G. Hubungan Tahap Berikutnya:** Menjadi titik awal (`01`) dari rangkaian 8 peta Leaflet Explorer pada Halaman `P09` dashboard.
- **H. Kesimpulan:** `MAP-01` memplot seluruh `15,510` deteksi terverifikasi beserta FRP dan QA confidence langsung di atas basemap geografis `EPSG:4326`.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Ini adalah tangkapan peta interaktif pertama kami yang memplot ke-15.510 titik panas mentah di dalam batas Provinsi Riau. Ukuran lingkaran menunjukkan kekuatan panas api (FRP), sedangkan warna hanya menunjukkan tingkat kepercayaan sensor satelit."
  - *Akademis:* "`MAP-01` (`01_historical_hotspots.html`) menyajikan inspeksi spasial tingkat titik terhadap seluruh `15,510` deteksi FIRMS VIIRS N20 dalam koordinat `EPSG:4326` dengan `0` JS error. Panel sisi mencatat statistik ringkas (`median FRP 3.20 MW`, `max 291.9 MW`, `361/14,740/409 QA confidence`) serta filter tahun dan QA secara terpisah tanpa mencampurkan deteksi ke klaim kejadian terbakar."

---

## MODUL 2 — Model Design: K-Means, HDBSCAN & DEC/IDEC (`M`)

### Mengapa Diperlukan Tiga Keluarga Model Berbeda?

Ketiga model melatih **input matriks yang 100% sama (`clustering_matrix_scaled.parquet`, `853 × 4`, `0 NaN`)**, tetapi melihat geometri data dari tiga sudut pandang berbeda (`TBL-05`):
- **K-Means (`Centroid-Based`):** Mengukur jarak Euclidean ke pusat klaster sferikal -> membagi seluruh 853 sel tanpa terkecuali.
- **HDBSCAN (`Density-Based`):** Mencari daerah padat yang saling terhubung pada pohon kepadatan MST -> memisahkan `191` sel berkerapatan rendah/ekstrem terisolasi sebagai **`-1` (*noise*)**.
- **DEC / IDEC (`Deep Embedded Clustering`):** Mempelajari proyeksi ruang laten non-linear 4D via Autoencoder sebelum membentuk klaster *soft probability* Student-$t$ yang tetap mempertahankan rekonstruksi input (`γ_recon = 0.1`).

---

### A. `K-Means` — Penjelasan Konsep, `TBL-05`, & `FIG-04`

#### Konsep Kunci yang Harus Dipahami
- **Centroid & Jarak Euclidean:** Setiap klaster $C_j$ diwakili oleh vektor pusat rata-rata $\boldsymbol{\mu}_j \in \mathbb{R}^4$ pada ruang `log1p + StandardScaler`. Setiap sel $\mathbf{x}_i$ masuk ke sentroid dengan jarak kuadrat $\|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$ terkecil.
- **Within-Cluster Sum of Squares (`WCSS / Inertia`):** Jumlah total kuadrat jarak seluruh titik ke pusat klasternya masing-masing. Makin banyak klaster $k$, WCSS selalu turun — karenanya kita butuh metrik keseimbangan (`Silhouette`, `DBI`, dan batas ukuran minimum `5%`).
- **Mengapa Nomor Klaster Tidak Menunjukkan Tingkatan Risiko:** Inisialisasi K-Means memberi nomor `0, 1, 2` secara arbitrer. Pada proses `kmeans_model.py`, hasil akhir menunjuk **`C1` = Low (`446` sel)**, **`C0` = Moderate (`329` sel)**, dan **`C2` = High (`78` sel)** — angka `1 < 0 < 2` tidak berurutan menurut keparahan! Baru pada **tahap post-hoc** (`assessment.py`) ketiganya diurutkan ulang menurut indikator fisik rata-rata.

#### Pembahasan Visualisasi `FIG-04` — K-Means (`k=3`) Cluster Profiles & Physical Centroids
- **A. Identitas:** `FIG-04` | [`README.md` §3.1](../../README.md#31-k-means-srcmodelskmeans_modelpy) | [`fig_04_kmeans_cluster_profiles.png`](../../docs/assets/readme/fig_04_kmeans_cluster_profiles.png) | Data: [`cluster_profiles.csv`](../../reports/vulnerability/cluster_profiles.csv), [`kmeans_centroids.csv`](../../outputs/models/kmeans/kmeans_centroids.csv) | Generator: [`generate_readme_figures.py`](../../scripts/documentation/generate_readme_figures.py) | Tahap: `M`.
- **B. Tujuan & Konteks:** Menjawab *"Apa karakter fisik masing-masing dari 3 klaster K-Means dan mengapa 78 sel saja begitu dominan?"*
- **C. Anatomi Visualisasi:**
  - **Panel A (`Grid Cell Share vs Hotspot Concentration`):** Bar ganda biru = `Cell Share (%)` dari 853 sel; merah = `Observed VIIRS Hotspot Share (%)` dari 15,510 deteksi. Sumbu X diurutkan berdasarkan intensitas fisik (`Cluster 1: 446 sel`, `Cluster 0: 329 sel`, `Cluster 2: 78 sel`).
  - **Panel B (`Unscaled Physical Centroid Means`):** Batang tiga warna (`Teal=C1`, `Oranye=C0`, `Merah=C2`). Sumbu Y = `Relative Scale (Normalized by Max Cluster Mean)` (`0.0–1.0`) agar ke-4 indikator dengan satuan beda bisa tampil berdampingan, sementara **angka fisik murni sesungguhnya** tercantum di puncak setiap batang!
- **D. Langkah Membaca:**
  1. Bandingkan tinggi batang biru vs batang merah di tiap grup pada Panel A. Perhatikan kontras berbalik antara `Cluster 1` (`biru >> merah`) dengan `Cluster 2` (`merah >> biru`).
  2. Pindah ke Panel B: baca **angka anotasi di puncak tiap batang**, bukan hanya melihat tinggi garis `1.0`! Bandingkan `C2` vs `C0` vs `C1` pada keempat fitur fisik.
- **E. Interpretasi Hasil Aktual:**
  - **Konsentrasi Ekstrem:** `Cluster 1` mengisi **52.29% (`446` sel)** luas wilayah Riau tetapi hanya menghasilkan **3.03% (`470`)** deteksi hotspot (termasuk seluruh `249` sel nol). Sebaliknya, **`Cluster 2`** hanya **9.14% (`78` sel)** daratan Riau namun menampung **`62.60%` (`9,709` dari `15,510`) total hotspot!** `Cluster 0` menempati posisi menengah (**`38.57%` sel**, **`34.37%` hotspot = `5,331`**).
  - **Profil Fisik Sentroid (`C2` vs `C0` vs `C1`):** `C2` mencatat rata-rata **`1.25 /km²`** (`1.2520`) kepadatan hotspot (**98×** lipat `C1` `0.0127`), **`43.92` hari api** (vs `10.63` pada `C0`, `0.79` pada `C1`), **`4.12 / 5` tahun aktif**, dan **`8.44 MW/km²`** kepadatan energi FRP (**139×** lipat `C1` `0.0607`).
- **F. Makna Ilmiah:** K-Means (`k=3`) berhasil mengisolasi rezim kebakaran kronis-intensif yang sangat terfokus hanya pada `9.14%` petak grid, membuktikan bahwa intervensi merata ke seluruh provinsi tidak efisien secara sumber daya dibanding pemfokusan pada zona `C2` dan penyangga `C0`.
- **G. Hubungan Tahap Berikutnya:** Ketimpangan pangsa `C2` ini mendorong interpretasi kerentanan *post-hoc* (Modul 5) dan strategi penempatan markas terfokus `MCLP` di sekitar sabuk kronis (Modul 6).
- **H. Kesimpulan:** Hanya `9.14%` sel (`78` sel di K-Means `C2`) bertanggung jawab atas `62.60%` seluruh anomali termal Riau, dengan intensitas energi rata-rata hampir 140 kali lipat zona aktivitas rendah.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Grafik ini membuktikan prinsip ketimpangan spasial kebakaran di Riau. Di kiri, Cluster 1 mencakup lebih dari separuh wilayah Riau tapi hanya punya 3% hotspot. Sebaliknya, Cluster 2 hanya berisi 78 petak atau 9% wilayah Riau, tetapi menyumbang 62.6% dari seluruh titik panas, dengan rata-rata hampir 44 hari kebakaran dan FRP 8.44 MW/km²."
  - *Akademis:* "`FIG-04` memetakan profil fisik *post-hoc* hasil partisi `K-Means (k=3)` setelah transformasi balik dari ruang `StandardScaler + log1p`. Teramati asimetri tajam antara ukuran sel dan kontribusi termal: `C2 (n=78, 9.14%)` menghimpun `62.60%` total deteksi (`9,709` hotspot) serta mengungguli `C0` dan `C1` secara monotonis pada seluruh empat indikator aktivitas."
  - *Tanya Penguji:* *"Kenapa Panel B sumbu Y-nya tertulis 0 sampai 1.0, padahal nilainya ada yang 43.92 dan 8.44?"* → Karena empat variabel memiliki skala satuan amat jauh (`0.01–43.92`), tinggi batang dinormalisasi relatif terhadap nilai rata-rata klaster tertinggi per metrik untuk kemudahan visualisasi perbandingan, sementara nilai fisik rata-rata aslinya dicetak di puncak setiap batang.

---

### B. `HDBSCAN` — Penjelasan Konsep & `FIG-06`

#### Konsep Kunci yang Harus Dipahami
- **Core Distance & Mutual Reachability Distance:** Untuk kepadatan lokal dengan ambang `min_samples = 10`, jarak inti $d_{\text{core}}(x)$ adalah jarak ke tetangga terdekat ke-10. Jarak keterjangkauan bersama antara titik $a$ dan $b$ adalah $d_{\text{mreach}}(a,b) = \max\{d_{\text{core}}(a), d_{\text{core}}(b), d(a,b)\}$, yang otomatis mendorong titik-titik di area jarang agar terpisah makin jauh.
- **Minimum Spanning Tree (`MST`) & Condensed Cluster Tree:** Hubungkan seluruh 853 titik lewat jembatan jarak keterjangkauan terpendek, lalu potong cabang secara bertahap. Cabang berukuran $\ge$ `min_cluster_size = 15` bertahan sebagai klaster kandidat; cabang kecil gugur menjadi titik lepas (*falling out*).
- **Excess of Mass (`eom`) & Persistence:** Persistensi klaster mengukur seberapa lama ($\lambda_{\max} - \lambda_{\text{birth}}$ pada sumbu kepadatan $\lambda = 1/d$) suatu klaster bertahan hidup di pohon sebelum terpecah; stabilitas adalah total jumlah $(\lambda_p - \lambda_{\text{birth}})$ atas seluruh anggotanya. `eom` memilih potongan pohon dengan total stabilitas terbesar.
- **Point-Mass Klaster `C0`:** Karena `249` sel memiliki keempat fitur bernilai persis `0.0`, seluruh `249` titik menempati titik koordinat matematis tunggal yang sama ($\mathbf{x} = \mathbf{0}_{\text{scaled}}$) — jarak antar mereka tepat nol sehingga $\lambda_{\max} \to \infty$ (`None` di JSON) dan probabilitas keanggotaan `1.0`.
- **Makna Sebenarnya dari Label Noise `-1`:** Dalam data berdistribusi sangat panjang (*heavy-tailed*), titik berdensitas sangat tinggi di ujung ekor tidak saling berkumpul cukup rapat dalam radius `10–15` titik seragam, dan sel di perbatasan antar-klaster juga memiliki $d_{\text{core}}$ besar — keduanya ditandai HDBSCAN sebagai `-1` (*outlier/noise density*)! Di Riau, `191` sel `-1` ini menampung **`79.06%` (`12,262`)** hotspot dan **seluruh `20` zona prioritas puncak**!

#### Pembahasan Visualisasi `FIG-06` — Persistensi Pohon & Anatomi Spasial Noise `-1`
- **A. Identitas:** `FIG-06` | [`README.md` §3.2](../../README.md#32-hdbscan-srcmodelshdbscan_modelpy) | [`fig_06_hdbscan_persistence_and_noise.png`](../../docs/assets/readme/fig_06_hdbscan_persistence_and_noise.png) | Data: [`hdbscan_experiments.json`](../../reports/clustering/hdbscan_experiments.json), [`cluster_profiles.csv`](../../reports/vulnerability/cluster_profiles.csv) | Generator: [`generate_readme_figures.py`](../../scripts/documentation/generate_readme_figures.py) | Tahap: `M`.
- **B. Tujuan & Konteks:** Menjawab *"Klaster kepadatan mana yang paling kokoh di pohon hierarkis HDBSCAN, dan di mana letak geografis 191 sel noise `-1` yang kontroversial itu?"*
- **C. Anatomi Visualisasi:**
  - **Panel A (`Core Cluster Persistence C1..C7`):** Sumbu X = `Condensed Tree Persistence (λ_max - λ_birth, log scale)` (`10⁰`–`10³`); Sumbu Y = `C1 (46)`..`C7 (38)`. Label anotasi memuat nilai persistensi & `stab`. Kotak catatan menjelaskan `C0 (249 zero-det)` adalah *point mass* (`λ_max = ∞`).
  - **Panel B (`Spatial Map of Noise -1 vs Core Clusters`):** Peta 853 grid. Ungu magenta mencolok = **`191` sel `Noise (-1)` (`79.06%` hotspot)**; Biru cerah = **`413` sel `Core Active C1..C7` (`20.94%` hotspot)**; Abu pucat = **`249` sel `Core Point-Mass C0` (`0%` hotspot)**.
- **D. Langkah Membaca:**
  1. Cek Panel A pada skala logaritmik: identifikasi batang hijau paling panjang (`C4`) dan yang paling rapuh (`C1`), serta baca kotak catatan mengenai `C0`.
  2. Pindah ke Panel B: lacak sebaran sel **ungu magenta (`-1`)**. Cocokkan lokasinya dengan zona merah terpadat pada `FIG-01` dan `EDA-05`.
- **E. Interpretasi Hasil Aktual:** Klaster **`C4`** (`91` sel, rata-rata `1` tahun aktif / aktivitas ringan tunggal) mendominasi ketahanan pohon (`persistence = 164.59`, `stability = 7,313.2`), diikuti `C6` (`23.93`) dan `C3` (`8.84`), sedangkan `C1` (`46` sel kronis `5` tahun aktif yang masih cukup padat) sangat pendek persistensinya (`1.20`). Sebagian besar sel teraktif dan paling mematikan justru terlempar sebagai **`Noise (-1)` (`191` sel = `22.39%` wilayah, namun menyumbang `12,262 / 15,510 = 79.06%` hotspot!)**.
- **F. Makna Ilmiah:** Menjadi bukti visual telak bahwa HDBSCAN **sangat andal sebagai detektor kepadatan & anomali ekstrem**, namun **berbahaya jika dipakai sendirian sebagai satu-satunya peta zonasi operasional** apabila pengambil keputusan keliru menafsirkan `-1` sebagai area yang diabaikan. Selain itu, fakta bahwa Silhouette HDBSCAN (`0.6433*`) hanya mengevaluasi `413 + 249 = 662` sel inti (dengan `249` di antaranya titik nol bertumpuk identik!) menjelaskan secara gamblang mengapa metrik internalnya tampak lebih tinggi secara semu daripada K-Means (`0.5442` atas `853` sel).
- **G. Hubungan Tahap Berikutnya:** Langsung memengaruhi pilihan *primary operational baseline* (`K-Means`) di Tahap `P` serta perancangan 3 kebijakan noise (`include_as_demand`, `exclude_noise`, `evaluate_separately`) pada Simulator 3D `Page 12`.
- **H. Kesimpulan:** HDBSCAN memadatkan `249` sel nol dan `413` sel stabil ke `8` klaster inti, namun melempar `191` sel transisi/ekstrem paling aktif (`79.06%` hotspot) ke label noise `-1`.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Di kiri terlihat kekuatan masing-masing klaster kepadatan HDBSCAN; C4 paling kokoh stabilitasnya, sementara C0 tidak punya lebar batas karena 249 sel bernilai nol persis. Di kanan, petak ungu adalah 191 sel yang oleh HDBSCAN dilabeli noise (-1). Justru di petak ungu itulah terkumpul 79.06% hotspot Riau — artinya noise di HDBSCAN berarti menyimpang dari kepadatan utama, bukan wilayah aman!"
  - *Akademis:* "`FIG-06` mengurai struktur *condensed cluster tree* HDBSCAN (`mcs=15, ms=10, eom`): *point-mass* `C0 (n=249)` dan rezim `C4 (persistence=164.59)` mendominasi kerapatan inti, sedangkan titik-titik ekor panjang dengan kepadatan lokal renggang di ruang fitur 4D terkumpul sebagai `-1` (`191` sel, `79.06%` deteksi). Fakta ini menjelaskan mengapa skor Silhouette HDBSCAN (`0.6433*`) tidak dapat disamakan secara langsung dengan K-Means karena `22.39%` sampel tersulit dieksklusi dari kalkulasi jarak internal."
  - *Tanya Penguji:* *"Kalau 79% hotspot masuk ke `-1`, apakah HDBSCAN gagal?"* → Tidak gagal secara algoritmik; itu sifat intrinsik detektor densitas pada distribusi *heavy-tailed*. HDBSCAN berhasil memisahkan mayoritas pola latar seragam dan mengisolasi seluruh sel anomali ekstrem ke `-1`, yang sangat berharga untuk *diagnostic audit* bersama K-Means.

---

### C. `DEC / IDEC` — Penjelasan Konsep & Diagram Arsitektur (`DIAG-02`)

#### Konsep Kunci yang Harus Dipahami
- **Encoder & Decoder (`SymmetricAutoencoder`):** Jaringan saraf simetris tanpa BatchNorm maupun Dropout agar proyeksi jarak tidak terdistorsi oleh statistik batch. **Encoder** menekan informasi `4 → 32 → 16 → 4` menjadi vektor laten $\mathbf{z}_i \in \mathbb{R}^4$ (`756` param); **Decoder** merekonstruksi kembali `4 → 16 → 32 → 4` menghasilkan $\hat{\mathbf{x}}_i$ (`756` param).
- **Mengapa Dimensi Input 4 Tetap Dipetakan ke Laten 4?** Di sini autoencoder tidak bertugas menurunkan jumlah dimensi menjadi 2D, melainkan berfungsi sebagai **pemeta manifold non-linear (*non-linear feature transformation*)** di ruang berkapasitas `4D` agar klaster menjadi lebih kompak (*cluster-friendly representation*) di ruang laten $\mathbf{z}$ ketimbang di ruang linear asal $\mathbf{x}$.
- **Pretraining vs Joint Fine-Tuning:** Tanpa *pretraining* (120 epoch `MSE` murni), pusat awal $\boldsymbol{\mu}_j$ dan bobot autoencoder masih acak sehingga iterasi pengelompokan bisa runtuh ke satu klaster kosong. Setelah $\hat{\mathbf{x}}_i \approx \mathbf{x}_i$ tercapai (`MSE 1.0579 → 0.000843`), barulah **Tahap 3 (*Joint Refinement*)** mengaktifkan optimasi serentak antara dua fungsi objektif:
  - **KL Divergence Loss ($\mathrm{KL}(P \| Q)$):** Memaksa *soft assignment* Student-$t$ ($q_{ij}$) makin mirip dengan target yang sudah diperkuat ($p_{ij}$), mendorong titik makin merapat ke sentroidnya.
  - **Reconstruction Loss ($\gamma_{\text{recon}} \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2$):** "Jangkar gravitasi" khas **IDEC** (*Improved DEC*, Guo et al. 2017) agar titik laten $\mathbf{z}$ tidak lari seenaknya melupakan bentuk distribusi data aslinya (**Feature Drift**).

#### Pembahasan Visualisasi `DIAG-02` — Arsitektur Neural Network DEC / IDEC
- **A. Identitas:** `DIAG-02` | [`README.md` §3.3](../../README.md#33-deep-embedded-clustering--idec-srcmodelsdec_modelpy) | [`README.md` (L265–274)](../../README.md) | Sumber Kode: [`src/models/dec_model.py`](../../src/models/dec_model.py) | Eksperimen: [`dec_experiments.json`](../../reports/clustering/dec_experiments.json) | Jenis: Mermaid `flowchart LR` | Tahap: `M`.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana persisnya arsitektur PyTorch DEC memproses 4 fitur hingga menghasilkan probabilitas klaster dan mengontrol parameter agar tidak over-parameterized?"*
- **C. Anatomi Diagram:** Aliran dari kiri ke kanan (`LR`): Input $\mathbf{x} \in \mathbb{R}^{B \times 4}$ → `Linear(4→32)+ReLU (160)` → `Linear(32→16)+ReLU (528)` → `Latent Linear(16→4) (68)` [Subtotal Encoder = `756`] → bercabang ke kanan menuju Decoder (`Linear 4→16→32→4`, `756`) dan ke cabang bawah menuju `Student-t Cluster Layer (k=3, 3×4 = 12 params)` → menghasilkan `q_ij`, `p_ij`, dan total loss `KL + 0.1*MSE`.
- **D. Langkah Membaca:**
  1. Cek perhitungan parameter per lapisan (`4×32 + 32?` Ingat: di `dec_model.py`, `bias=True` default Linear PyTorch atau zero-bias? Di summary `4*32 + 32 = 160` artinya vektor bias tetap ada sebagai parameter yang diinisialisasi nol (`nn.init.zeros_(module.bias)`!), sehingga total `160 + 528 + 68 = 756` Encoder + `80 + 544 + 132 = 756` Decoder + `3×4 = 12` cluster centers = **`1,524` trainable parameters**!).
  2. Ikuti cabang pada node `Z` (`Latent`): mengapa ada dua panah keluar? Panah lurus menuju `D1` mempertahankan informasi fisik data asli (`0.1 * MSE`); panah bawah menuju `ST` mempertajam separabilitas klaster (`KL`).
- **E. Interpretasi Hasil Aktual:** Arsitektur sengaja dirancang sangat ringkas (**`1,524` parameter**) untuk `853` sampel agar rasio parameter-terhadap-sampel tetap sehat (`~1.79:1`), alih-alih memakai jaringan raksasa puluhan ribu parameter yang langsung *overfit*.
- **F. Makna Ilmiah:** Kehadiran percabangan di `Z` membedakan **IDEC** ($\gamma = 0.1$) dari DEC standar ($\gamma = 0.0$): dua kepala objektif bekerja berlawanan secara konstruktif demi mencegah representasi kolaps.
- **G. Hubungan Tahap Berikutnya:** Pembuktian langsung dampak percabangan ini divisualisasikan pada kurva *epoch-by-epoch* `MOD-DEC-01` dan eksperimen ablasi `FIG-07` / `MOD-DEC-02` di Modul 3.
- **H. Kesimpulan:** DEC memakai autoencoder simetris `1,524` parameter untuk mempelajari embedding non-linear 4D yang dijaga keasliannya oleh regularisasi rekonstruksi $\gamma_{\text{recon}} = 0.1$.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Diagram ini menunjukkan arsitektur neural network DEC kami. Empat fitur masuk melalui encoder menjadi 4 dimensi laten z, lalu dari z bercabang dua: ke decoder untuk merekonstruksi ulang data asli supaya informasi tidak hilang, dan ke lapisan klaster Student-t untuk mengelompokkan 3 kelas. Total parameternya hanya 1.524 supaya pas dengan ukuran data 853 sel."
  - *Akademis:* "`DIAG-02` merepresentasikan arsitektur `SymmetricAutoencoder` (`4→32→16→4→16→32→4`, inisialisasi *Xavier uniform*, bias diinisialisasi nol, tanpa *BatchNorm/Dropout*) milik IDEC (`1,524` parameter). Percabangan pada ruang laten `z ∈ R⁴` menyeimbangkan objektif pengelompokan $\mathrm{KL}(P\|Q)$ via kernel Student-$t$ ($\alpha=1$) melawan jangkar rekonstruksi $\gamma_{\text{recon}}\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2$ ($\gamma=0.1$) guna menghindari *feature space collapse*."
  - *Tanya Penguji:* *"Kenapa tidak pakai BatchNorm atau Dropout di DEC?"* → Karena lapisan *BatchNorm* menormalisasi ulang distribusi batch di setiap step dan *Dropout* mengacak vektor laten; pada data berjumlah hanya 853 baris dengan *full-dataset target update* `P`, kedua teknik itu mengganggu stabilitas jarak ke sentroid Student-$t$.

---

## MODUL 3 — Hyperparameter Optimization & Experimental Sweeps (`O`)

Tahap Optimasi (`O`) menjawab satu pertanyaan akademis krusial: **"Apakah pilihan parameter setiap model bersifat tebakan asal, atau hasil seleksi kuantitatif yang dapat dipertanggungjawabkan?"**

### A. `K-Means` — `FIG-03` & `TBL-06` (Sweep `k = 2..8`, Mengapa `k = 3` Mengalahkan `default_k = 4`)

- **A. Identitas:** `FIG-03` & `TBL-06` | [`README.md` §4.1](../../README.md#41-sweep-hyperparameter-k-means-k--28-n_init--30) | [`fig_03_kmeans_tuning_curve.png`](../../docs/assets/readme/fig_03_kmeans_tuning_curve.png) | Data: [`kmeans_experiments.json`](../../reports/clustering/kmeans_experiments.json), [`config/models.yaml`](../../config/models.yaml) | Generator: [`generate_readme_figures.py`](../../scripts/documentation/generate_readme_figures.py) | Tahap: `O`.
- **B. Tujuan & Konteks:** Menjelaskan mengapa tim menolak `default_k: 4` pada `config/models.yaml` dan membuang `k=5..8`, lalu memilih **`k=3`** melalui evaluasi multi-kriteria atas rentang `k=2..8` (`n_init=30`).
- **C. Anatomi Visualisasi (`4` Sub-panel Terkoordinasi):**
  - **Panel A (`Elbow Inertia WCSS & CHI`):** Sumbu X = $k$ (`2..8`); Sumbu Y kiri (biru garis padat) = `Inertia / WCSS (↓ lebih baik)`; Sumbu Y kanan (oranye garis putus-putus) = `Calinski-Harabasz Index (↑ lebih baik)`. Garis vertikal merah putus-putus menandai `k=3` (`-46.1% inertia vs k=2`).
  - **Panel B (`Silhouette vs Davies-Bouldin`):** Sumbu Y kiri (hijau) = `Silhouette (↑)`; Sumbu Y kanan (ungu putus-putus) = `DBI (↓)`. Anotasi menunjuk lembah terbaik `Lowest DBI = 0.7144` tepat di `k=3`.
  - **Panel C (`Stability & Spatial Transfer ARI`):** Garis biru = `5-Seed Stability ARI`; garis merah = `4-Quadrant Spatial Transfer ARI`.
  - **Panel D (`Composite Selection Score & Balance Gate >= 5%`):** Batang hijau = `k=3 (score=0.928, min=9.1%)`; batang biru = lolos gate (`k=2`, `k=4`); batang abu-abu = **`FAIL < 5%`** (`k=5..8`).
  - **`TBL-06`:** Menyajikan seluruh angka mentah (`WCSS`, `Sil`, `DBI`, `CHI`, `Min/Max Share`, `Layak >=5%`, `Seed ARI`, `Spatial ARI`, `Skor Komposit`).
- **D. Langkah Membaca:**
  1. Mulai di Panel D: coret langsung kandidat yang bertuliskan **`FAIL < 5%`** (`k=5` `3.75%`, `k=6` `3.87%`, `k=7` `3.63%`, `k=8` `0.35%`) karena menciptakan klaster serpihan artifisial (`3–31` sel saja).
  2. Tersisa 3 kandidat sah (`k=2, 3, 4`). Bandingkan ketiganya di Panel A, B, dan C:
     - Cari penurunan siku tajam pada garis biru Panel A (`k=2 -> k=3` jatuh **`-46.1%`** dari `1,595.60` ke `859.72`).
     - Cari lembah terdalam garis ungu DBI di Panel B (`k=3` mencapai **`0.7144`**, sedangkan `k=4` memburuk ke `0.8060`).
     - Cek reliabilitas di Panel C: pada `k=3`, `Seed ARI = 1.0000` dan `Spatial Transfer ARI = 0.9725` (puncak tertinggi; di `k=4`, `Spatial ARI` turun ke `0.9297`).
  3. Konfirmasi pada Panel D bahwa skor komposit akhir `k=3` (`0.9278`) unggul telak dibanding `k=2` (`0.5975`) dan `k=4` (`0.3478`).
- **E. Interpretasi Hasil Aktual:** Walau `k=7, 8` mencatat sedikit kenaikan Silhouette (`0.5505–0.5512`), hal itu dibeli dengan memecah data menjadi serpihan `<4%` (melanggar *balance gate*). Pada kandidat yang seimbang (`k=2,3,4`), **`k=3` menang serempak di Silhouette (`0.5442`), DBI (`0.7144`), Seed ARI (`1.0000`), dan Spatial Transfer ARI (`0.9725`)**.
- **F. Makna Ilmiah:** Pemilihan `k` optimal tidak boleh memakai *single-metric maximization* (misal cuma mengejar `Silhouette` tertinggi atau `CHI` puncak di `k=5`), melainkan kompromi berpenalti keseimbangan + transferabilitas spasial.
- **G. Hubungan Tahap Berikutnya:** Model `K-Means (k=3)` terkunci disimpan ke `outputs/models/kmeans/` untuk dievaluasi vs HDBSCAN & DEC pada Modul 4.
- **H. Kesimpulan:** Meskipun YAML mencantumkan `default_k=4`, penyaringan objektif multi-kriteria ber-syarat proporsi $\ge 5\%$ membuktikan **`k=3`** jauh lebih kompak, stabil, dan generalisabel.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Kami menguji k=2 sampai k=8 dengan 30 inisialisasi acak. Untuk k=5 sampai 8, walaupun beberapa angkanya tinggi, muncul klaster mikro yang isinya di bawah 4% petak sehingga gagal syarat kelayakan. Dari kandidat yang layak (k=2, 3, 4), k=3 menang di hampir semua metrik: inersia turun 46.1%, DBI paling rendah (0.7144), kestabilan antar-seed sempurna 1.0, dan generalisasi antar-kuadran tertinggi (0.9725)."
  - *Akademis:* "`FIG-03` dan `TBL-06` menyajikan seleksi model multi-kriteria dengan kendala keseimbangan `min_cluster_share >= 0.05`. Fungsi `_select_defensible_k()` menolak `k>=5` akibat fragmentasi *sliver clusters* (`0.35%–3.87%`) dan membuktikan keunggulan `k=3` (`Composite = 0.9278`) atas `default_k=4` (`0.3478`), dengan penurunan DBI `0.8060 -> 0.7144` dan kenaikan *Spatial ARI* `0.9297 -> 0.9725`."
  - *Tanya Penguji:* *"Mengapa di `config/models.yaml` masih tertulis `default_k: 4` kalau akhirnya `k=3`?"* → Karena `default_k=4` adalah nilai cadangan *config*, sedangkan pada saat eksekusi, algoritma `kmeans_model.py` menjalankan optimasi seleksi k di rentang `k_candidates: [2..8]` secara terprogram lalu menyimpan alasan penolakan `k=4` secara eksplisit pada `kmeans_experiments.json`.

---

### B. `HDBSCAN` — `FIG-05` & `TBL-07` (`120` Konfigurasi & Gerbang `Noise <= 25%`)

- **A. Identitas:** `FIG-05` & `TBL-07` | [`README.md` §4.2](../../README.md#42-grid-search-120-konfigurasi-hdbscan) | [`fig_05_hdbscan_tuning_heatmaps.png`](../../docs/assets/readme/fig_05_hdbscan_tuning_heatmaps.png) | Data: [`hdbscan_experiments.json`](../../reports/clustering/hdbscan_experiments.json) | Generator: [`generate_readme_figures.py`](../../scripts/documentation/generate_readme_figures.py) | Tahap: `O`.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana memilih kombinasi 4 parameter HDBSCAN (`min_cluster_size`, `min_samples`, `method`, `epsilon`) dari 120 uji coba tanpa terjebak pada konfigurasi yang membuang sepertiga Riau menjadi noise?"*
- **C. Anatomi Visualisasi (`3 Heatmap + 1 Scatter Trade-off`):**
  - **Panel A (`Non-Noise Silhouette eom, eps=0`):** Baris = `min_cluster_size (10, 15, 20, 30, 40)`; Kolom = `min_samples (3, 5, 10, 15)`. Makin biru tua = Silhouette non-noise lebih tinggi. Kotak merah menandai sel pemenang `(15, 10)` = **`0.6433`**.
  - **Panel B (`Noise -1 Ratio %`):** Gradasi kuning ke merah pekat (`Hard Gate <= 25%`). Perhatikan kolom paling kanan (`min_samples = 15`) semuanya **merah gelap > 25%** (`25.44%–26.49%`), artinya otomatis gugur!
  - **Panel C (`Core Cluster Count k`):** Jumlah klaster valid (`Hard Gate 3 <= k <= 10`). Pemenang punya **`k = 8`**.
  - **Panel D (`All 120 Runs Trade-off`):** Sumbu X = `Noise Ratio (%)`; Sumbu Y = `Non-Noise Silhouette`. Garis merah vertikal di `x = 25%` memisahkan sisi kiri yang lolos (`76` titik biru) dengan sisi kanan yang gagal (`×` abu-abu karena noise > 25%, plus beberapa di kiri yang gagal syarat `3<=k<=10` / `min_share>=0.03`). **Bintang Merah** = peringkat #1 terpilih (`Sil=0.6433, Noise=22.39%`).
- **D. Langkah Membaca:**
  1. Pelajari pola diagonal berlawanan di Panel A vs B: menaikkan `min_samples` ke `15` memperbesar Silhouette ke `0.6880` (`Panel A`), tetapi langsung meledakkan noise di atas batas `25%` (`Panel B`).
  2. Cek Panel D: lihat titik abu-abu `×` paling kanan-atas (`Sil = 0.7336`, `Noise = 32.36%` dari baris terbawah `TBL-07`: `mcs=10/15, ms=15, leaf, eps=0.0`). Itulah perangkap optimasi tunggal yang sengaja ditolak gerbang sistem!
  3. Lacak kandidat terbaik sebelah kiri garis putus-putus merah (`Noise <= 25%`): Bintang merah (`15, 10, eom, 0.0`) memperoleh skor komposit #1 = **`0.8041`**.
- **E. Interpretasi Hasil Aktual:** Dari `120` run, `76` lolos semua *hard gates*. Pemenang `(15, 10, eom, 0.0)` mempertahankan kompromi terbaik: **`8` klaster**, **`22.39%` noise (`191` sel)**, **`Sil = 0.6433`**, **`CHI = 1,656.86`**, **`Coherence Lift = 1.4778`**, dan **`Spatial Fold ARI = 0.9498`**. Runner-up `(20, 10, eom, 0.0)` menghasilkan partisi *full-data* identik, namun sedikit lebih rendah stabilitas lipat spasialnya (`0.9454`).
- **F. Makna Ilmiah:** Membuktikan adanya *fundamental trade-off* dalam *density clustering*: semakin ketat syarat inti (`min_samples` besar), makin "bersih" klaster tersisa, tapi makin besar proporsi data berharga yang dibuang ke `-1`.
- **G. Hubungan Tahap Berikutnya:** Partisi optimal HDBSCAN disimpan di `riau_grid_clustered.parquet` (`cluster_hdbscan` + `hdbscan_membership_prob`) untuk profil kerentanan dan opsi kebijakan noise di Simulator 3D.
- **H. Kesimpulan:** Hard-gate `noise <= 25%` melindungi model dari *cherry-picking* Silhouette `0.7336` yang membuang sepertiga provinsi, menghasilkan konfigurasi seimbang `mcs=15, ms=10, eom`.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Kami menguji 120 kombinasi parameter HDBSCAN. Terlihat di scatter plot kanan bawah adanya trade-off: kalau kita hanya mengejar Silhouette tertinggi (0.7336), sepertiga data Riau terbuang menjadi noise (32.36%). Maka kami memasang aturan batas noise maksimal 25% dan minimal cluster share 3%, sehingga terpilih (15, 10, eom) yang paling seimbang."
  - *Akademis:* "`FIG-05` dan `TBL-07` mengilustrasikan *constrained grid search* atas 120 konfigurasi (`5×4×2×3`). Sebanyak 76 kandidat memenuhi gerbang keras (`3<=k<=10`, `min_share>=0.03`, `0<noise<=0.25`), mengeliminasi puncak semu *leaf clustering* `Sil=0.7336` (`noise=32.36%`). Peringkat #1 komposit (`0.8041`) memilih `(mcs=15, ms=10, eom, eps=0.0)` berkat keunggulan *spatial fold ARI* (`0.9498`) dan koherensi tetangga (`lift=1.4778`)."

---

### C. `DEC / IDEC` — `MOD-DEC-01`, `MOD-DEC-02`, `FIG-07` & `TBL-08` (Kurva Pelatihan & Bahaya *Feature Drift* `gamma_recon=0`)

- **A. Identitas:** `MOD-DEC-01` ([`dec_training_history.png`](../../reports/clustering/dec_training_history.png)), `MOD-DEC-02` ([`dec_optimization_comparison.png`](../../reports/clustering/dec_optimization_comparison.png)), `FIG-07` ([`fig_07_dec_latent_and_ablation.png`](../../docs/assets/readme/fig_07_dec_latent_and_ablation.png)), & `TBL-08` (`README.md` L327–332) | [`README.md` §4.3](../../README.md#43-tuning-konfigurasi-dec-ablasi-gamma_recon--sweep-k35) | Data: [`dec_experiments.json`](../../reports/clustering/dec_experiments.json) & [`dec_latent_embeddings.parquet`](../../outputs/models/dec/dec_latent_embeddings.parquet) | Tahap: `O`.
- **B. Tujuan & Konteks:** Menjawab *"Bagaimana autoencoder DEC konvergen per epoch, apakah hyperparameter `lr`, `batch_size`, dan `k` memengaruhi hasil, dan mengapa penalti rekonstruksi $\gamma_{\text{recon}}=0.1$ wajib dipertahankan?"*
- **C. Anatomi Visualisasi:**
  - **`MOD-DEC-01` (3 Panel Kurva Epoch):**
    - Panel 1 (`Stage 1 Pretraining`): Sumbu X = `Epoch 0..120`; Sumbu Y = `MSE Reconstruction Loss` (`1.0` -> mendekati `0`).
    - Panel 2 (`Stage 3 Joint Refinement Losses`): Garis ungu = `KL Divergence Loss`, merah putus = `Total Loss (KL + 0.1*MSE)`, oranye = `Reconstruction MSE` (naik sedikit ke ~`0.02` saat klaster menarik laten dari manifold pretrain murni, lalu stabil). **Perhatikan pola mata gergaji (*sawtooth*) setiap `10` epoch**: tiap `update_interval = 10`, distribusi target $P$ dihitung ulang dari $Q$ sehingga `KL Loss` melonjak kecil lalu turun mulus di 9 epoch berikutnya!
    - Panel 3 (`Label Assignment Change`): Persentase sel yang pindah klaster setiap iterasi pembaruan target (`0.0%–3.3%`), memotong garis putus merah `Convergence tol (0.1%)` dan mencapai **`0.0000%` di epoch 200** (berhenti lebih awal sebelum `max_iter = 300`).
  - **`MOD-DEC-02` (2 Panel Konfigurasi):** Kiri = `Feature vs Latent Silhouette` pada 3 konfigurasi; Kanan = `Final KL Loss` vs batang oranye raksasa `Final Recon MSE` di `pure_kl_lr5e4_bs32_g00`.
  - **`FIG-07` (4 Panel Lengkap):**
    - Panel A & B: Proyeksi PCA 2D titik pada **Input Feature Space** (`PC1 79.1% + PC2 17.2% = 96.3% var`, `Sil_Feat = 0.4802`, batas menyentuh rapat) vs **Learned IDEC Latent Space** (`Latent PC1 82.4% + PC2 17.5% = 99.9% var`, `Sil_Latent = 0.8777`, tiga pulau terpisah tajam membentuk huruf V terbalik!).
    - Panel C (`k=3, 4, 5` Sweep): Membandingkan `Sil_Feat`, `Sil_Latent`, `5-Seed Mean ARI`, & `Composite Score` (`k=3 = 0.617`, `k=4 = 0.574`, `k=5 = 0.540`).
    - Panel D (`gamma_recon Ablation`): Batang merah (`Final Recon MSE`) melonjak **`1.2812`** (`bs=64, gamma=0.0`) dan **`1.4256`** (`bs=32, gamma=0.0`) dibandingkan **`0.0195`** (`gamma=0.1`) dan **`0.0163`** (`High LR gamma=0.1`).
- **D. Langkah Membaca:**
  1. Baca `MOD-DEC-01` dari kiri ke kanan: pastikan pretraining berhasil (`1.0579 → 0.00084`), pahami bahwa gerigi tiap 10 epoch di Panel 2 adalah hal normal & sehat akibat pembaruan $P$, dan verifikasi *early stopping* di Panel 3 (epoch `200`).
  2. Bandingkan Panel A dan Panel B di `FIG-07` — lihat mengapa `Sil_Latent = 0.8777` tampak begitu terpisah di Panel B meskipun titik yang sama di ruang fitur asli (`Panel A`) hanya `0.4802`!
  3. Periksa batang merah Panel D di `FIG-07` (`MOD-DEC-02` kanan): lihat harga mahal jika menonaktifkan decoder (`γ = 0.0`) -> *feature drift* (`MSE` naik **65–73×** lipat).
- **E. Interpretasi Hasil Aktual:**
  - `opt_baseline (lr=5e-4, bs=64, γ=0.1)` terpilih sebagai model seimbang (`25.86s` di CUDA RTX 4050, `MSE = 0.0195`, `Sil_X = 0.4802`, `Sil_Z = 0.8777`).
  - Walau `opt_high_lr1e3` (`170` ep, `17.86s`) punya KL lebih kecil (`0.0341`), perubahan `lr` & hilangnya $\gamma$ di `opt_pure_kl` merusak ketepatan rekonstruksi (`MSE = 1.4256`) — bahkan uji terkontrol pada `bs=64` tetap memicu MSE `1.2812` meski klaster akhirnya hampir identik (`ARI = 0.9953`).
  - Pada sweep jumlah klaster (`Panel C`), `k=3` menduduki komposit tertinggi (**`0.6168`** vs `0.5741` di `k=4` dan `0.5400` di `k=5`).
- **F. Makna Ilmiah (Pelajaran Emas Evaluasi Deep Clustering):**
  1. **Mengapa Silhouette Latent Tinggi Belum Tentu Membuktikan Model Lebih Baik?** Karena fungsi loss $\mathrm{KL}(P\|Q)$ secara eksplisit **memanipulasi koordinat $Z$ agar merapat ke sentroidnya**. Jadi mengukur `Silhouette` pada ruang $Z$ yang memang dilatih untuk memperbesar pemisahan berpotensi bersifat sirkular (*tautological*). Validasi objektif tetap wajib mengecek `Silhouette` di ruang fitur asli $X$ (`0.4802`) **dan** `Recon MSE` (`0.0195`) **dan** `Spatial Fold ARI`!
  2. **Apa itu *Feature Drift*?** Saat $\gamma_{\text{recon}}=0$, autoencoder "lupa" cara mengembalikan vektor $\mathbf{z}$ menjadi data fisik $\mathbf{x}$ (`MSE 1.28–1.43`), artinya ruang laten bebas memelintir jarak sesuka hati tanpa mempertahankan struktur asli fitur kebakaran Riau.
- **G. Hubungan Tahap Berikutnya:** Memastikan di Modul 4 (`TBL-09`) angka `Sil_Feature (0.4802)` dan `Sil_Latent (0.8777)` tidak dicampuradukkan dalam satu kolom tanpa label eksplisit.
- **H. Kesimpulan:** Penyelarasan IDEC (`lr=5e-4, bs=64, γ=0.1, k=3`) konvergen sempurna pada epoch `200/300` sekaligus mencegah *feature drift* (`MSE 0.0195` vs `1.28–1.43` saat `γ=0.0`).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Grafik pelatihan DEC menunjukkan tiga hal: pertama, autoencoder berhasil belajar merekonstruksi data hingga error hampir nol dalam 120 epoch; kedua, saat joint tuning berlangsung, pola gerigi tiap 10 epoch adalah saat target distribusi diperbarui dan akhirnya berhenti konvergen pada epoch ke-200; ketiga, kalau regularisasi rekonstruksi dimatikan (gamma=0), Silhouette laten memang melonjak, tapi error rekonstruksi meledak 70 kali lipat akibat feature drift — ini alasan kami memakai arsitektur IDEC dengan gamma=0.1."
  - *Akademis:* "Hasil `MOD-DEC-01`, `MOD-DEC-02`, dan `FIG-07` mendokumentasikan mekanisme stabilisasi IDEC pada `k=3`. Eksperimen ablasi membuktikan bahwa $\gamma_{\text{recon}}=0.0$ memicu *manifold feature drift* (`MSE 0.0195 -> 1.2812 [bs=64] / 1.4256 [bs=32]`) demi memaksimalkan separasi laten (`Sil_Z=0.9012–0.9101`). Oleh karena itu, perbandingan antar-model pada tahap Evaluasi wajib memisahkan `Sil_Feature (0.4802)` dari `Sil_Latent (0.8777)` agar tidak terjadi bias sirkularitas metrik."

---

## MODUL 4 — Model Evaluation, Validasi Spasial & Error Analysis (`P`)

### Panduan Kritis Membaca Metrik & Mengapa Satu Metrik Tak Pernah Cukup

- **Silhouette (`[-1, +1]`, ↑):** Seberapa dekat titik ke klaster sendiri dibanding klaster terdekat tetangga. Mudah naik semu jika outlier dibuang (`HDBSCAN*`) atau ruang dipelintir (`DEC Latent`).
- **Davies-Bouldin Index (`DBI >= 0`, ↓ lebih baik):** Rasio rata-rata lebar klaster terhadap jarak antar-pusat klaster. **K-Means (`0.7144`) terbaik** untuk seluruh 853 sel.
- **Calinski-Harabasz Index (`CHI`, ↑ lebih baik):** Rasio varians antar-klaster terhadap dalam-klaster.
- **Adjusted Rand Index (`ARI ∈ [-1, 1]`, ↑) & NMI (`[0, 1]`, ↑):** Mengukur kesepakatan dua partisi bebas dari penomoran acak `0/1/2` (sehingga walaupun K-Means `C0` berbeda nomor dengan DEC `C0`, `ARI = 0.7700` tahu keduanya sebenarnya banyak bersepakat!). Dipakai untuk **Seed Stability**, **Subsample Stability**, dan **Spatial Fold Transfer ARI**.

---

### `EVAL-01` & `TBL-09` — Perbandingan Kuantitatif Terpadu Dual-Space

- **A. Identitas:** `EVAL-01` (`reports/clustering/model_comparison_plots.png`) & `TBL-09` (`README.md` L353–357) | [`README.md` §5.1](../../README.md#51-perbandingan-kuantitatif-terpadu--disiplin-dual-space) | Data: [`model_comparison.csv`](../../reports/clustering/model_comparison.csv), [`model_comparison_v2.json`](../../reports/clustering/model_comparison_v2.json) | Tahap: `P`.
- **B. Tujuan & Konteks:** Menjawab *"Di antara K-Means, HDBSCAN, dan DEC, manakah yang paling layak menjadi baseline operasional provinsi dan apa posisi masing-masing?"*
- **C. Anatomi Visualisasi (`EVAL-01` 4-Panel & `TBL-09` 12 Kolom):**
  - `EVAL-01`: (Atas-kiri) `Silhouette Score*`, (Atas-kanan) `Davies-Bouldin Index*`, (Bawah-kiri) `Spatial-Block Generalization ARI`, (Bawah-kanan) `Compute Cost: Train vs Inference Time (ms, log scale)`. Tanda bintang `*HDBSCAN excl. noise` dicetak eksplisit di judul panel HDBSCAN!
  - `TBL-09`: Kolom kunci terpenting adalah kolom ke-4 **`Cakupan Sampel (Metric Scope)`** yang memisahkan `All 853 cells`, `662/853 non-noise`, dan pemisahan kolom `Sil (Feature)` vs `Sil / DBI (Latent)` vs `Multi-Seed ARI`.
- **D. Langkah Membaca:**
  1. Baca terlebih dahulu catatan kaki dan kolom `Metric Scope` — jangan bandingkan baris HDBSCAN (`0.6433*`) atau kolom `Latent` DEC (`0.8777`) mentah-mentah dengan K-Means (`0.5442`).
  2. Bandingkan metrik *apples-to-apples* pada ruang fitur penuh (`K-Means` vs `DEC` di `853` sel): K-Means unggul di Silhouette (`0.5442` vs `0.4802`), DBI (`0.7144` vs `0.8478`), CHI (`1,261.72` vs `969.65`), Multi-Seed Stability (`1.0000` vs `0.6877`), Spatial ARI (`0.9725` vs `0.8807`), Neighbor Concordance (`0.5545` vs `0.5144`), dan jauh lebih cepat latihannya (`292.9 ms` vs `25,860.2 ms` GPU).
  3. Baca panel logaritmik biaya komputasi: meskipun pelatihan DEC **~88×** lebih lama dari K-Means (`25.86 s` vs `0.29 s`), **waktu inferensinya** sangat cepat semua (`1.2–3.9 ms` untuk `853` sel), memungkinkan pergantian skenario interaktif di Web App!
- **E. Interpretasi Hasil Aktual:** **K-Means (`k=3`) terpilih sebagai *Primary Operational Baseline*** karena konsisten menang di ketepatan partisi penuh (`100%` sel tanpa `-1`), replikasi deterministik (`ARI=1.0000`), ketahanan DBI (`0.7144`), dan generalisasi geografis (`0.9725`), sementara HDBSCAN berperan sebagai *Secondary Density Anomaly Detector* dan DEC sebagai *Deep Nonlinear Benchmark*.
- **F–H. Makna Ilmiah & Kesimpulan:** Model kompleks (Deep Learning) **tidak otomatis mengalahkan model sederhana** pada data tabular rendah-dimensi (`853 × 4`) yang terkompresi rapi (`log1p`); ketidakstabilan inisialisasi bobot GPU DEC (`5-seed ARI = 0.6877`, varians antar-run `~0.6858–0.6877`) justru membuktikan K-Means lebih dapat dipercaya untuk perencanaan kebijakan publik.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Sekilas di grafik pertama batang hijau HDBSCAN tampak tertinggi di Silhouette (0.643). Tapi ada tanda bintang karena 191 petak sulit (noise -1) sudah dibuang dari perhitungan. Begitu pula DEC hanya terlihat 0.878 di ruang latennya sendiri, sedangkan di ruang fitur asli nilainya 0.480 dan kestabilan antar-seednya hanya 0.688. Jadi K-Means k=3 terpilih sebagai baseline operasional paling adil, stabil (ARI 1.0), dan mencakup 100% wilayah Riau."
  - *Akademis:* "`EVAL-01` dan `TBL-09` menerapkan evaluasi berdisiplin ruang dan cakupan sampel (*sample-scope & dual-space separation*). Dibandingkan pada populasi lengkap `853` sel di ruang fitur terstandarisasi, `K-Means (k=3)` mendominasi `DEC` pada seluruh indikator internal (`Sil 0.5442 vs 0.4802`, `DBI 0.7144 vs 0.8478`), stabilitas replikasi (`ARI 1.0000 vs 0.6877`), dan transfer blok spasial (`0.9725 vs 0.8807`), sementara keunggulan inferensi milidetik (`1.2–3.9 ms`) memungkinkan ketiganya dijalankan bersisian pada simulator v3."

---

### `EVAL-02` — Peta Perbandingan Spasial Penugasan Klaster (`K-Means vs HDBSCAN vs DEC`)

- **A. Identitas:** `EVAL-02` | [`README.md` §5.1](../../README.md#51-perbandingan-kuantitatif-terpadu--disiplin-dual-space) | [`spatial_clusters_comparison.png`](../../reports/clustering/spatial_clusters_comparison.png) | Data: [`riau_grid_clustered.parquet`](../../data/processed/riau_grid_clustered.parquet) | Tahap: `P`.
- **B. Tujuan & Konteks:** Menjawab *"Di peta Riau, seperti apa perbedaan nyata pembagian wilayah ketiga model — dan mengapa warnanya tidak sama?"*
- **C. Anatomi Visualisasi (3 Peta Grid Berdampingan & PERINGATAN LEGENDA KRITIS!):**
  - **Kiri (`K-Means k=3`):** Biru = `C0 (n=329, Moderate)`, Cokelat = `C1 (n=446, Low)`, Cyan = `C2 (n=78, High)`.
  - **Tengah (`HDBSCAN 8+noise`):** Warna beragam (`Oranye C0=249 sel nol`, hijau/merah/cokelat/pink/olive/cyan untuk `C1..C7`), dan Abu-abu = `Noise (-1, n=191)`.
  - **Kanan (`DEC k=3`):** Perhatikan jebakan visual! Di sini Biru = `C0 (n=444, Low)` sedangkan Cokelat = `C1 (n=240, Moderate)` dan Cyan = `C2 (n=169, High)`! Jadi warna **Biru dan Cokelat tertukar peran antara panel kiri dan panel kanan** karena palet warna mengikuti ID numerik mentah `C0/C1/C2`!
- **D. Langkah Membaca:**
  1. **JANGAN langsung membandingkan warna biru kiri dengan biru kanan!** Selalu baca angka `n=...` di kotak legenda pojok kiri-bawah tiap panel dulu.
  2. Bandingkan kelas yang bersesuaian: Cyan K-Means (`C2, n=78`) vs Cyan DEC (`C2, n=169`): terlihat Cyan di DEC jauh lebih meluas menutupi Rokan Hilir dan pesisir Indragiri karena DEC menarik sebagian sel `Moderate` masuk ke kelas `High`.
  3. Bandingkan Cokelat K-Means (`n=446`, `Low`) dengan Biru DEC (`n=444`, `Low`): luas dan posisinya hampir identik!
  4. Amati petak abu-abu di panel tengah (`HDBSCAN Noise -1`): tersebar persis di daerah yang di panel kiri & kanan berwarna Cyan (`High`) dan batas tepi `Moderate`!
- **E–H. Interpretasi, Makna & Kesimpulan:** Memvisualisasikan langsung konsekuensi penomoran arbitrer (`cluster_id` bukan label semantik!) sekaligus keselarasan geografis pada zona aktivitas rendah (`446` vs `444` sel) serta perluasan sensitivitas DEC di zona menengah-tinggi (`169` vs `78` sel).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Peta ini membandingkan zonasi ketiga model. Satu hal kritis saat membacanya: warna biru dan cokelat antara K-Means dan DEC tertukar di legenda karena mengikuti nomor klaster mentah 0 dan 1, bukan tingkat risiko. Bila kita cocokkan ukuran kelompoknya, daerah Low K-Means (446 sel cokelat) hampir sama persis dengan Low DEC (444 sel biru), sementara daerah High DEC (169 sel cyan) lebih lebar daripada High K-Means (78 sel cyan)."
  - *Akademis:* "`EVAL-02` memperlihatkan secara langsung implikasi konseptual bahwa ID klaster mentah berskala nominal (*arbitrary permutation invariance*). Penyelarasan *post-hoc* berdasar ukuran dan densitas mengungkap kesepakatan tinggi pada rezim aktivitas rendah (`446 vs 444` sel), divergensi moderat di batas menengah-tinggi (`169 vs 78` sel), dan kesesuaian geografis antara sel noise HDBSCAN (`-1`, abu-abu) dengan kantong termal utama."

---

### `FIG-08` & `TBL-10` — Validasi Silang Spasial `NE/NW/SE/SW`, *Generalization Gap*, Biaya Runtime & Ablasi 11-Fitur

- **A. Identitas:** `FIG-08` (`docs/assets/readme/fig_08_spatial_validation_and_gap.png`) & `TBL-10` (`README.md` L373–379) | [`README.md` §5.2](../../README.md#52-validasi-silang-kuadran-spasial-leave-one-quadrant-out-generalization-gap--ablasi-fitur) | Data: `{kmeans,hdbscan,dec}_experiments.json` & `model_comparison_v2.json` | Tahap: `P`.
- **B. Tujuan & Konteks:** Membuktikan dua hal terpenting dalam riset ilmiah ML: (1) model mampu menggeneralisasi ke kuadran provinsi yang belum pernah dilihat saat training (*Leave-One-Quadrant-Out CV*) tanpa *overfitting*, dan (2) skema `4-fitur` mengungguli skema `11-fitur` lingkungan secara telak.
- **C. Anatomi Visualisasi (`4 Panel` & `TBL-10`):**
  - **Panel A (`Leave-One-Quadrant-Out Spatial ARI`):** 4 blok (`NE 150`, `NW 281`, `SE 293`, `SW 129`); sumbu Y (`0.65–1.05`) = ARI terhadap model full provinsi. Batang biru (`K-Means test transfer ARI`), teal (`HDBSCAN fold train ARI`), oranye (`DEC test transfer ARI`).
  - **Panel B (`Silhouette Generalization Gap: Test - Train`):** Garis nol horizontal memisahkan kasus uji lebih rendah dari latih (negatif) atau lebih tinggi (positif) di kuadran `NE, NW, SE, SW`. Legenda: `K-Means mean = -0.0062`, `DEC mean = -0.0135`.
  - **Panel C (`Stability vs Training Time Log Scale`):** Sumbu X logaritmik (`10⁻²..10²` detik); Sumbu Y = `ARI Replikasi`. Kiri-atas = ideal (cepat & stabil).
  - **Panel D (`Feature Schema Ablation: 4-Feat vs 11-Feat`):** Batang hijau = `2.0.0-baseline (4 fitur)` vs Oranye = `2.1.0-extended (11 fitur)` pada K-Means `Sil`, K-Means `DBI (↓)`, HDBSCAN `Sil*`, dan HDBSCAN `Noise Ratio`.
- **D. Langkah Membaca:**
  1. Periksa Panel A + `TBL-10`: lihat kuadran mana yang paling sulit ditebak antar-model (DEC turun ke `0.7723` di **`SW`**, sedangkan K-Means tetap `1.0000` di `SW` dan paling rendah `0.9290` di `NW`).
  2. Amati sumbu Y Panel B: angkanya hanya berkisar **`-0.077` s.d. `+0.035`** (gap rata-rata **`-0.0062`** K-Means & **`-0.0135`** DEC — amat sempit).
  3. Di Panel C, lihat jarak ekstrem kuadran kiri-atas (`K-Means 0.293s, ARI=1.000`, `HDBSCAN 0.015s, ARI=0.9714`) dengan kanan-bawah (`DEC 25.860s, ARI=0.6877`).
  4. Pindah ke Panel D — fokus perbandingan hijau vs oranye: hijau menang mutlak di **keempat** kelompok batang!
- **E. Interpretasi Hasil Aktual:**
  - K-Means menggeneralisasi nyaris sempurna ke wilayah asing (`mean ARI = 0.9725`, bahkan `1.0000` di `SW`). Penurunan DEC ke `0.7723` di `SW` disebabkan sempitnya populasi sel kronis di lereng Bukit Barisan (`SW` hanya memiliki 5 sel `C2`).
  - **Bukti Ablasi 11-Fitur:** Menambahkan 7 fitur geofisika/iklim (`DEM, T2M, Soil Moisture, CHIRPS, MODIS Forest/Shrub`) justru **mengencerkan sinyal aktivitas api (*feature dilution*)**: K-Means Silhouette jatuh **`0.5442 → 0.2219`**, DBI melonjak dua kali lipat buruk **`0.7144 → 1.4428`**, HDBSCAN Silhouette jatuh **`0.6433 → 0.4184`**, dan noise HDBSCAN meledak menjadi **`75.15%`** (`641 / 853` sel dibuang ke `-1`!).
- **F–H. Makna Ilmiah & Kesimpulan:** Mempertahankan 4 fitur termal-temporal (`2.0.0-baseline`) bukan kelalaian mengabaikan data iklim, melainkan keputusan berbasis eksperimen ablasi agar gradien geografis pegunungan/curah hujan tidak mengacaukan identifikasi pola kebakaran; data lingkungan tetap dimanfaatkan pada analisis deskriptif terpisah.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Empat grafik ini menjawab dua pertanyaan kritis. Pertama, validasi silang antar-empat kuadran geografis membuktikan model kami tidak menghafal lokasi (K-Means punya transfer ARI 0.973 dengan generalization gap mendekati nol yaitu -0.0062). Kedua, di kanan bawah kami membuktikan lewat eksperimen bahwa mencampur 11 fitur iklim/elevasi ke dalam clustering justru merusak separabilitas (Silhouette K-Means jatuh dari 0.544 menjadi 0.222 dan noise HDBSCAN melonjak ke 75.1%). Karena itu model utama mengunci 4 fitur inti."
  - *Akademis:* "`FIG-08` menyajikan bukti validasi spasial non-acak dan studi ablasi dimensi. Pada *Leave-One-Quadrant-Out CV*, `K-Means` memperoleh `mean transfer ARI = 0.9725` dan `generalization gap = -0.0062`, jauh lebih tangguh terhadap perubahan komposisi geografis kuadran `SW` ketimbang `DEC (0.7723)`. Sementara ablasi skema `v2.1.0-extended (11 fitur)` mendemonstrasikan gejala *curse of heterogeneous dimensionality*: penggabungan fitur biofisik mendilusi kepadatan lokal HDBSCAN hingga membuang `75.15%` sel sebagai noise."

---

### `FIG-09` — Analisis Kesalahan, Ketidaksepakatan Batas (`108` Sel) & Profil Divergen (`K-Means vs DEC`)

- **A. Identitas:** `FIG-09` | [`README.md` §5.3](../../README.md#53-error-boundary-disagreement--noise-isolation-analysis) | [`fig_09_error_disagreement_analysis.png`](../../docs/assets/readme/fig_09_error_disagreement_analysis.png) | Data: [`riau_spatial_priorities.parquet`](../../data/processed/riau_spatial_priorities.parquet), [`error_analysis_report.md`](../../reports/clustering/error_analysis_report.md) | Tahap: `P`.
- **B. Tujuan & Konteks:** Menjawab *"Karena tidak ada ground-truth klasifikasi, bagaimana melakukan error analysis yang bermakna?"* Dalam klasterisasi tanpa label, "kesalahan" dianalisis lewat **wilayah ketidaksepakatan batas antar-algoritma** (`K-Means` linear vs `DEC` non-linear) dan **deteksi anomali noise**.
- **C. Anatomi Visualisasi (`3 Panel`):**
  - **Panel A (`Spatial Map Disagreement`):** Petak merah terang = **`108` sel divergen (`12.66%`)**; petak abu muda = **`745` sel sepakat (`87.34%`)**. Berlabel 3 contoh sel terparah: `GRID_0249 (73 hs)`, `GRID_0586 (68 hs)`, `GRID_0526 (67 hs)`.
  - **Panel B (`Tier Concordance Matrix 3×3`):** Baris = `K-Means Post-Hoc Tier`; Kolom = `DEC Post-Hoc Tier`. Diagonal utama = `436 + 231 + 78 = 745`. Angka off-diagonal mencolok = **`90`** sel (`K-Means Moderate -> DEC High`)! Di pojok kanan-atas hanya **`1`** sel (`Low -> High`), nol besar untuk `High -> Low`!
  - **Panel C (`Why 108 Boundary Cells Diverge`):** Membandingkan **median** `Fire Days` (biru) dan `FRP Density` (oranye) dari keempat kelompok: `Agreed Low (436)`, `Agreed Mod (231)`, `Divergent (108)`, `Agreed High (78)`.
- **D. Langkah Membaca:**
  1. Cek matriks 3×3 Panel B: hitung diagonal (`436 + 231 + 78 = 745` / `853 = 87.34%`) lalu identifikasi ke mana sebagian besar ketidaksepakatan pergi (**`90` dari `108` sel = `83.3%`** dari perbedaan berada di sel `(Moderate, High)`).
  2. Pindah ke Panel C: amati tangga naik nilai median (`Agreed Mod` `6.00` fire days / `0.30` FRP -> `Divergent` **`13.00`** fire days / **`1.37`** FRP -> `Agreed High` `24.50` / `6.26`).
  3. Hubungkan temuan Panel A/B/C: ke-108 sel perselisihan benar-benar **berada persis di pita transisi fisik antara Moderate dan High** (`GRID_0249`, `0586`, `0526`), bukan kebingungan acak antara nol dan kronis!
- **E–H. Interpretasi, Makna Ilmiah & Kesimpulan:** K-Means bersikap lebih ketat/presisi mendefinisikan `High` (`78` sel inti dengan median `24.5` hari api), sementara DEC menerapkan batas kurva lunak lebih luas (`169` sel, mengikutsertakan `90` sel transisi ber-median `13` hari api). Oleh sebab itu, sel-sel di `108` batas ini wajib mendapat **pemantauan siaga tinggi** karena sering mengalami eskalasi cepat di tahun El Niño!
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Karena tidak punya label ground-truth, error analysis kami lakukan dengan membedah 108 petak di mana K-Means dan DEC berbeda pendapat. Di matriks tengah terlihat mereka sepakat di 87.34% wilayah, dan 90 sel perselisihan terjadi di batas antara kelas Moderate (K-Means) yang oleh DEC sudah dinaikkan ke High. Panel kanan membuktikan 108 sel itu punya median 13 hari api — persis di tengah-tengah antara Moderate (6 hari) dan High (24.5 hari)."
  - *Akademis:* "`FIG-09` menguantifikasi struktur batas keputusan antara partisi Voronoi K-Means dan manifold non-linear DEC (`konkordansi = 87.34%, ARI = 0.7700`). Ketidaksepakatan tidak bersifat acak (`0` loncatan dari *High* ke *Low*), melainkan terlokalisasi pada `108` sel transisi—didominasi `90` sel *Moderate-to-High* berkarakteristik median `13.0` hari api dan `1.37 MW/km²` FRP—yang melandasi layer QA overlay pada pemetaan kerentanan."

---

## MODUL 5 — Vulnerability Profiling & Spatial Prioritization (`OR Awal`)

### Tiga Konsep yang Wajib Dibedakan Tegas di Hadapan Penguji!
1. **Cluster Membership (Hasil ML Murni):** Nomor kelompok matematis (`K-Means C0/C1/C2`, `DEC C0/C1/C2`, `HDBSCAN -1..7`) berdasarkan kemiripan fitur termal. Belum punya arti kebijakan.
2. **Post-Hoc Vulnerability Category (Interpretasi Fase 6):** Peringkat karakteristik empiris *setelah* profil tiap klaster diaudit (`Low`, `Moderate`, `High`, + pemisahan `249` sel `No Detections Observed (QA Caveat)`) ditambah skor persentil 4 indikator aktivitas `vulnerability_score ∈ [0, 1]`. **Bukan probabilitas terjadinya kebakaran!**
3. **Operational Spatial Priority Tier 1–4 (Keputusan Awal Fase 7):** Indeks komposit terarah kebijakan untuk tindakan darurat: menggabungkan kerentanan (`0.45`), persistensi tahunan (`0.25`), bahaya koridor tetangga (`0.20`), dan jarak keterpencilan geografis ke Pekanbaru (`0.10`), diurutkan peringkat `1..853` lalu dipotong menjadi **Tier 1 (`Top 10% = 85` sel)** hingga **Tier 4 (`Bottom 50% = 427` sel)**. Dua sel dengan kerentanan sama dapat memiliki **Priority Score berbeda** bila yang satu dikelilingi tetangga amat aktif (*corridor*) dan terpencil!

---

### `VULN-01`, `MAP-04`, `FIG-12` & `TBL-11` — Penilaian Kerentanan *Post-Hoc* (`15` Profil Klaster)

- **A. Identitas:** `VULN-01` ([`vulnerability_class_profiles.png`](../../reports/vulnerability/vulnerability_class_profiles.png)), `MAP-04` ([`map_04_vulnerability_assessment.png`](../../docs/assets/readme/map_04_vulnerability_assessment.png)), `FIG-12` ([`fig_12_cluster_profile_heatmap.png`](../../docs/assets/readme/fig_12_cluster_profile_heatmap.png)), & `TBL-11` (`README.md` L411–421) | [`README.md` §6.1](../../README.md#61-penilaian-kerentanan-relatif-pasca-klasterisasi-post-hoc-vulnerability-profiling) | Data: [`cluster_profiles.csv`](../../reports/vulnerability/cluster_profiles.csv), [`riau_vulnerability_profile.parquet`](../../data/processed/riau_vulnerability_profile.parquet) | Tahap: `OR Awal`.
- **B. Tujuan & Konteks:** Membuktikan bahwa pelabelan `Low / Moderate / High` benar-benar mencerminkan pemisahan indikator fisik yang naik konsisten (*monotonic ordering*), bukan tebakan subyektif.
- **C. Anatomi Keempat Elemen Visual:**
  - **`VULN-01` (`3 Boxplot Skala log1p`):** Sumbu X membagi 4 kelas (`Zero Obs QA Caveat [249]`, `Low/Sporadic [197]`, `Moderate/Recurrent [329]`, `High/Chronic [78]`). Garis tengah oranye = median; kotak = rentang kuartil `IQR` (`25%–75%`); titik bulat hitam = outlier.
  - **`FIG-12` (`Heatmap 15 Baris × 4 Kolom + Peta`):** Panel A membariskan seluruh `15` profil (`3` K-Means, `9` HDBSCAN, `3` DEC). Warna merah-marun sel memakai skala `[0..1]` dari `log1p` ternormalisasi agar gradien intensitas langsung terlihat, sementara **angka di dalam kotak adalah rata-rata fisik asli (`mean density`, `mean fire days`, `mean active years`, `mean FRP`)**! Garis hitam tebal memisahkan antar-model.
  - **`MAP-04` (`Leaflet Vulnerability Map`):** Menampilkan ke-4 kelas beserta **checkbox interaktif `QA CAVEAT OVERLAYS`**: garis kotak biru keunguan di sekeliling **191 sel `HDBSCAN Noise/Borderline`** dan opsi **108 sel `K-Means / DEC Disagreement`**, plus kartu KPI `87.34%`, `78 High`, `249 Zero-Det`, `191 Noise`.
- **D. Langkah Membaca:**
  1. Verifikasi di `VULN-01`: pastikan dari kiri ke kanan pada ketiga panel (`Density`, `Days`, `FRP`), kotak naik bertahap secara monotonis tanpa tumpang tindih median!
  2. Gunakan `FIG-12` (`Panel A`) & `TBL-11` untuk membandingkan klaster mana yang sepadan antar-model: lihat baris warna marun tergelap pada **`K-Means C2 (78)`** (`43.92` hari, `8.438 MW/km²`), baris merah pekat pada **`HDBSCAN C-1 Noise (191)`** (`25.46` hari, `4.195 MW/km²`) dan **`DEC C2 (169)`** (`30.10` hari, `4.799 MW/km²`)! Lihat kontrasnya terhadap `HDBSCAN C0 [249]` yang putih total (`0.000`).
  3. Di `MAP-04`, periksa petak biru abu bergaris tepi putus-putus (`No Detections Observed 249`) dan garis ungu aktif di sekitar sel merah/oranye (`191` HDBSCAN borderline).
- **E–H. Interpretasi, Makna & Kesimpulan:** Terbukti bahwa: (1) seluruh kategori kerentanan memiliki pemisahan empiris bersih (`VULN-01`); (2) kategori `High / Chronic-Intense` (`78` sel) tidak setara jumlahnya dengan `DEC High` (`169` sel) sehingga peta interaktif `MAP-04` wajib menyematkan QA overlay `191` noise & `108` sel perselisihan sebagai pengingat kehati-hatian batas.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Tiga visualisasi ini memastikan label kerentanan tidak dipasang sembarangan. Boxplot membuktikan dari Zero Obs hingga High terjadi kenaikan konsisten pada kepadatan, hari api, dan FRP. Di heatmap ke-15 profil, terlihat sangat jelas bahwa kategori Noise -1 milik HDBSCAN (rata-rata 25.46 hari api) menyala merah hampir setara DEC C2 (30.1 hari), jauh lebih aktif daripada semua 7 klaster inti HDBSCAN C1..C7."
  - *Akademis:* "`VULN-01`, `FIG-12`, dan `MAP-04` mengaudit transisi *post-hoc* dari penugasan klaster menjadi kelas kerentanan relatif (`assessment.py`). Pemecahan K-Means `C1 (446)` ke *Low/Sporadic (197)* dan *No Detections Observed (249)* menjaga transparansi ketidakpastian observasi satelit, sementara *heatmap* `15 × 4` di `FIG-12` membuktikan secara numerik bahwa populasi `HDBSCAN -1` merupakan anomali intensitas tinggi (`mean 4.195 MW/km²`) yang melampaui ketujuh klaster inti aktif `C1–C7`."

---

### `FIG-10`, `MAP-05` & `TBL-12` — Prioritisasi Spasial 4-Faktor (`Tier 1–4`) & Sensitivitas Bobot

- **A. Identitas:** `FIG-10` ([`fig_10_prioritization_and_sensitivity.png`](../../docs/assets/readme/fig_10_prioritization_and_sensitivity.png)), `MAP-05` ([`map_05_spatial_prioritization.png`](../../docs/assets/readme/map_05_spatial_prioritization.png)), & `TBL-12` (`README.md` L437–442) | [`README.md` §6.2](../../README.md#62-prioritisasi-spasial-4-faktor--analisis-sensitivitas-bobot) | Data: [`riau_spatial_priorities.parquet`](../../data/processed/riau_spatial_priorities.parquet), [`sensitivity_analysis.csv`](../../reports/prioritization/sensitivity_analysis.csv), [`top20_priority_zones.csv`](../../reports/prioritization/top20_priority_zones.csv) | Tahap: `OR Awal`.
- **B. Tujuan & Konteks:** Mengubah label deskriptif menjadi peringkat operasional (`1..853`, total skor **`362.6335`**) bagi pengalokasian markas pemadam terbatas, sekaligus menguji apakah peringkat Tier-1 goyah jika bobot preferensi pemangku kepentingan berubah.
- **C. Anatomi Visualisasi:**
  - **`FIG-10` (`3 Panel`):**
    - Panel A (`Spatial Map`): Merah = `Tier 1 (85 sel, Top 10%)`, Oranye = `Tier 2 (128)`, Biru = `Tier 3 (213)`, Abu kebiruan = `Tier 4 (427)`.
    - Panel B (`Stacked Histogram Composite Priority Score` `0.0–1.0`): Menumpuk warna kelas kerentanan vs skor prioritas. Garis merah putus-putus vertikal pada `0.776` = **`Tier-1 Cutoff`**!
    - Panel C (`Priority Weight Sensitivity`): Batang ganda hijau (`Spearman ρ`) & biru (`Top-85 Jaccard overlap`) terhadap 4 skenario bobot (`balanced`, `vuln_dominant`, `corridor_containment`, `remote_access_focus`).
  - **`MAP-05` (`Leaflet Prioritization Map`):** Kartu KPI menegaskan `85 Tier-1`, `362.63 Total Priority Demand`, `0.9738 Vuln vs Priority Spearman`, `0.717–0.809 Top-85 Jaccard`, kotak filter Tier 1–4, dan titik biru Hub Pekanbaru sebagai jangkar jarak `remoteness_proxy`.
- **D. Langkah Membaca:**
  1. Perhatikan Panel B `FIG-10` di sisi kanan garis batas `0.776`: tidak hanya sel merah `High/Chronic (78)` yang masuk `Tier-1`, terdapat juga beberapa sel oranye **`Moderate/Recurrent`** (`78` + `~26` sel transisi atas vs sebagian merah tetap atau melampaui batas—tepatnya total `85` sel paling kanan melewati cutoff `0.776` karena tambahan faktor *persistence*, *corridor*, & *remoteness*! Bahkan peringkat #14 Top-20 `GRID_0035` berasal dari kelas `Moderate / Recurrent`!).
  2. Cek sensitivitas Panel C: walau bobot berubah ekstrem hingga `70%` kerentanan atau `35%` koridor atau `25%` keterpencilan, korelasi peringkat seluruh Riau tetap **`Spearman ρ >= 0.9874`** (`0.987–0.997`), dan irisan sel Top-85 bertahan `71.7%–80.8%`!
  3. Baca catatan penting di `TBL-12`: **`20` dari `20` peringkat teratas (`Top 20`) bertanda `is_hdbscan_noise = True`**!
- **E–H. Interpretasi, Makna & Kesimpulan:** Indeks prioritas 4 faktor membedakan sel prioritas dari sekadar label kerentanan (`#14 GRID_0035` naik ke Tier-1 karena aktif 5 tahun penuh dan dekat koridor/jarak) sekaligus kokoh terhadap bias pembobotan subjektif ($\rho \ge 0.987$).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Tahap ini memeringkat seluruh 853 sel memakai empat bobot gabungan: kerentanan (45%), kekronisan tahunan (25%), tetangga rawan/koridor (20%), dan jarak keterpencilan dari Pekanbaru (10%). 10% teratas atau 85 petak menjadi Tier 1 Kritis di atas skor 0.776. Saat bobotnya kami acak dalam 4 skenario uji sensitivitas, peringkat seluruh Riau tetap amat stabil (Spearman rho 0.987 sampai 0.997)."
  - *Akademis:* "`FIG-10` dan `MAP-05` memisahkan *vulnerability* dari *operational priority* lewat fungsi komposit 4-faktor ([`prioritizer.py`](../../src/prioritization/prioritizer.py)). Analisis histogram terstratifikasi membuktikan adanya efek faktor koridor dan persistensi yang menaikkan sel transisi (seperti `GRID_0035`) menembus *Tier-1 cutoff (0.776)*, sementara stabilitas peringkat lintas-skenario ($\rho \in [0.9874, 0.9965]$; `Top-85 Jaccard = 0.717–0.809`) membuktikan ketahanan prioritas terhadap perturbasi preferensi pembuat kebijakan."

---

## MODUL 6 — Operations Research `M1–M6` MILP/MCLP (`OR Lanjutan`)

> [!WARNING]
> **Peringatan Metodologis Utama Modul 6:** Seluruh nilai anggaran (`M IDR`), kapasitas bangunan (`Small/Medium/Large`), jumlah armada (`24` truk, `18` tangki, `60` pompa), tenaga kerja (`320` kru), jarak jalan (`1.35× haversine / 45 km/h`), dan jangkauan menara komunikasi (`55 km / 110 km`) adalah **`SYNTHETIC_SCENARIO` (`is_synthetic_scenario=True`)** karena data inventaris riil tidak tersedia pada `SRC-10`. Visualisasi di sini menunjukkan **potensi efisiensi matematis MILP (`scipy.optimize.milp / HiGHS`)** dibandingkan strategi heuristik naif, **bukan cetak biru anggaran siap lelang lapangan**.

### Konsep Kunci Riset Operasi yang Wajib Dikuasai
- **Objective Function & Decision Variables:** Fungsi matematika yang dimaksimalkan (mis. $\max \sum_i w_i y_i$ cakupan demand) atau diminimalkan ($\min$ biaya total) dengan memilih variabel biner (`0/1` buka markas/relay) dan integer/kontinu (jumlah truk, kru).
- **Constraint & Feasible vs Infeasible (`HiGHS Status 7` vs `Status 8`):** Batasan fisik/anggaran (maks $p=10$ markas, maks `40 kru/base`). Bila ada solusi yang memenuhi semua syarat, solver menemukan titik optimum eksak (`Status 7: Optimal`). Bila syarat mustahil (misal `CAPEX 18,000M` di bawah lantai biaya minimum `20,200M`), solver membuktikan secara matematis tidak ada solusi (`Status 8: Infeasible`).
- **Pareto Frontier Non-Linear:** Kurva batas efisiensi maksimum di mana penambahan anggaran di awal menghasilkan lonjakan cakupan curam (*diminishing returns* di ujung kanan karena lokasi paling padat sudah terlayani duluan).

---

### `FIG-11` & `TBL-13` — Ringkasan Kinerja & Sweep Seluruh 6 Modul (`M1–M6`)

- **A. Identitas:** `FIG-11` ([`fig_11_optimization_m1_to_m6.png`](../../docs/assets/readme/fig_11_optimization_m1_to_m6.png)) & `TBL-13` (`README.md` L455–462) | [`README.md` §6.3](../../README.md#63-enam-modul-optimasi-operasional-milpmclp-highs-synthetic_scenario) | Data: `module{1_2,3_4,5_6}_report.json` & `outputs/optimization/*` | Tahap: `OR`.
- **B. Tujuan & Konteks:** Merangkum dalam satu kanvas 6-panel perilaku optimal dan skenario gagal (*infeasibility*) dari keenam modul Riset Operasi bertaut (`M1` s.d. `M6`).
- **C. Anatomi Masing-Masing Panel `FIG-11`:**
  - **M1 (`Base Location MCLP`):** Sumbu X = jumlah markas `p (5..15)`. Garis biru = `% Priority Covered` (`17.75% -> 47.37%`); merah putus-putus = `Mean Road Proxy (km)` (`~98.9 km -> ~54.5 km`).
  - **M2 (`Base Capacity Tier Mix vs CAPEX Limit`):** Bar bertumpuk jumlah dari `10` markas menurut kelas `{Small 40/1.5B, Medium 90/2.8B, Large 160/4.5B}` pada batas `18B..45B IDR`. Perhatikan tulisan vertikal merah di `18B`: **`INFEASIBLE (<20.2B floor)`**!
  - **M3 (`Fleet Allocation B00..B09`):** Bar bertumpuk unit `Fire Trucks (24)`, `Water Tankers (18)`, `Portable Pumps (60)` per markas, mencatat **`100% demand covered`** vs `90.18%` *uniform split* (`+9.82 pp`).
  - **M4 (`24h Shift Staffing`):** Kebutuhan staf per markas (`2 shift/hari`) di bawah garis putus horizontal hitam **`Max Crew Cap (40/base)`**, total **`298 / 320` kru** (`+17.56 pp` di atas uniform `82.44%`, `0` pelanggaran keselamatan).
  - **M5 (`Comms Relay Coverage`):** Sumbu X = `Max Relays Deployed (4..12)`. Garis ungu (`MILP Relay Network`, `8` relay mencapai **`10/10` markas** & ~`68%` sebelum cap `k=10..12` naik lebih lanjut; catatan khusus di nilai grafik vs `default_k8` pada [`module5_6_report.json`](../../reports/optimization/module5_6_report.json): tabel `k=8` terverifikasi `64.77%` skor prioritas & `484/853` zona `56.7%` vs `baseline` abu-abu yang tertahan di `8/10` markas akibat terpecah 5 komponen).
  - **M6 (`Integrated CAPEX + OPEX Pareto Curve`):** Sumbu X = `Budget Ceiling (15B..65B IDR)`. Garis hijau padat = **`MILP Regional Demand (%)`** (`44.0% -> 63.4% -> 78.9% -> 92.7% -> 100.0%`), garis abu-abu = `Greedy Baseline Regional`, garis titik oranye = **`MILP Rapid 35 km Coverage (%)`** (`14.08% -> 33.59%`).
- **D. Langkah Membaca:**
  1. Baca berurutan `M1 -> M6`: M1 menentukan *di mana* 10 titik berdiri (`p=10`: `33.59%` demand rapid `35 km`); M2 menentukan *ukuran kapasitas* bangunan tiap titik (`>= 20.2B` lantai minimal); M3 membagi kendaraan sesuai beban markas (`B05` & `B03` dapat pompa terbanyak); M4 membagi kru dengan patuh garis cap `40`; M5 menjamin ke-10 markas terkoneksi hub Pekanbaru; M6 menyatukan kelima komponen secara serentak di berbagai plafon anggaran (`15B..65B`).
  2. Amati perbedaan dua garis pada **M6 Pareto**: mengapa garis hijau (`Regional Demand %`) terus menanjak hingga `100.0%` pada anggaran `65B`, sedangkan garis oranye (`Rapid 35 km %`) **melandai di `33.59%`** mulai anggaran `50B`?! Karena armada kendaraan regional masih dapat melayani permintaan jarak jauh (`>35 km`), tetapi **jumlah maksimal markas aktif masih dibatasi 10 titik**, sehingga radius fisik `35 km` dari `10` lingkaran tetap mentok mencakup `33.59%` demand (`202` sel)!
- **E. Interpretasi Hasil Aktual & Rekonsiliasi `v3` (`TBL-13`):** Di `M4`, eksekusi *coupled* Phase 8 memberi `100%` staffed (`298/320`), sedangkan pada Simulator 3D `v3` (menjalankan modul M3 dan M4 terpisah secara dinamis terhadap input bebas pengguna), alokasi armada M3 pada satu markas (`OPT_06 / GRID_0820`) dapat menyentuh plafon `40` kru M4 sehingga Simulator jujur melaporkan `PARTIALLY_FEASIBLE` (`286` kru, **`9.66` unstaffed**).
- **F–H. Makna Ilmiah & Kesimpulan:** Rangkaian MILP menunjukkan peningkatan efisiensi cakupan signifikan atas pembagian merata (`+9.82 pp` hingga `+40.73 pp`), sekaligus mendeteksi secara objektif batas kelayakan matematis (`CAPEX < 20.2B`, `p=5` tutup `99%`, dan putusnya rantai radio `55 km`).
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Keenam panel ini menampilkan uji skenario optimasi riset operasi sintetis menggunakan solver HiGHS. Terlihat bagaimana optimasi matematis mengungguli pembagian merata — misalnya pada M3 cakupan armada naik dari 90.2% menjadi 100%, di M4 staf naik dari 82.4% menjadi 100% di bawah batas 40 kru/markas, dan di M6 kenaikan anggaran 15B sampai 65B menaikkan layanan regional ke 100%. Namun di M6 juga terlihat cakupan cepat 35 km mentok di 33.59% karena jumlah lokasi markas tetap maksimal 10 titik."
  - *Akademis:* "`FIG-11` dan `TBL-13` merangkum formulasi bertaut M1–M6 pada [`scipy.optimize.milp`](../../src/optimization/base_location.py) (`is_synthetic_scenario=True`). Audit *infeasibility* (`HiGHS Status 8`) memvalidasi batas struktural formulasi—seperti lantai biaya `20,200M IDR` pada M2 dan celah keterhubungan `55.60 km` pada jaringan radio M5 tanpa *directional backhaul* `110 km`—sementara perbedaan status *staffing* M3+M4 terpisah di `v3` (`9.66 unstaffed`) dibanding *coupled* Phase 8 dicatat secara terbuka dalam [`README_EVIDENCE_RECONCILIATION.md`](../../reports/documentation/README_EVIDENCE_RECONCILIATION.md)."

---

### `FIG-11B`, `MAP-08` & `APP-INT-03 (Bug Peta 07)` — Peta Infrastruktur & Perbandingan Cakupan

- **A. Identitas:** `FIG-11B` ([`fig_11b_optimized_infrastructure_map.png`](../../docs/assets/readme/fig_11b_optimized_infrastructure_map.png)), `MAP-08` ([`map_08_coverage_comparison.png`](../../docs/assets/readme/map_08_coverage_comparison.png)), & `APP-INT-03` ([`07_optimized_infrastructure.html`](../../outputs/maps/07_optimized_infrastructure.html)) | [`README.md` §6.3](../../README.md#63-enam-modul-optimasi-milpmclp-highs-synthetic_scenario) | Tahap: `OR`.
- **B. Tujuan & Konteks:** Menunjukkan lokasi geografis eksak ke-10 markas optimal M1/tier M2, 8 menara relay M5, dan perbandingan area cakupan radius `35 km / 60 min` terhadap metode naif, **sekaligus mencatat jujur bug JS pada peta HTML 07**.
- **C. Anatomi Visualisasi:**
  - **`FIG-11B` (`2 Panel` dari Parquet):**
    - Panel A: Lingkaran putus-putus & titik pusat `B00..B09` berwarna tier (`Merah Large=3`, `Oranye Medium=6`, `Biru Small=1`), petak hijau toska = `202 / 853 sel` (`23.7%`) dalam jalan efektif `35 km`, petak merah muda = **`Uncovered Tier-1 Critical Cells`** (sisanya `47/85` sel kritis yang berada di luar radius 10 markas!).
    - Panel B: Segitiga ungu = `7` repeater relay + Bintang merah = `Primary Hub RELAY_CAND_26` terhubung garis tulang punggung `110 km` mencakup seluruh `10/10` titik markas oranye dan `484/853` petak biru muda.
  - **`MAP-08` (`Leaflet Coverage Comparison`):** 10 lingkaran hijau radius `35 km` (*Covered <= 46.7 min*), biru muda (`35 km–60 min proxy`), abu gelap (`> 60 min`), dan **tabel interaktif M6 Pareto di kaki peta** (`15B..65B IDR`, keuntungan `+27.43 pp` s.d. `+40.73 pp`).
- **D–E. Langkah Membaca & Interpretasi Aktual:**
  1. Di `FIG-11B` Panel A, perhatikan petak-petak merah muda di timur-selatan Indragiri dan pesisir tengah yang belum tertangkap 10 lingkaran markas (`38/85` Tier-1 tercakup @35km, `44/85` @60min). Ini menunjukkan keterbatasan nyata: `10` titik tidak cukup menutupi Riau seluas hampir 90 ribu km² dalam 35 km jalan!
  2. Cek Panel B `FIG-11B`: garis biru tulang punggung menjangkau pulau pesisir tenggara (`B05 / GRID_0820`) ke Pekanbaru tanpa terputus berkat `110 km backbone link` (yang sebelumnya gagal kalau dipaksa jarak `55 km`).
- **G–H. Peringatan Penting (`Interpretation Warning — Bug HTML Peta 07`):** Audit di Chromium menemukan [`07_optimized_infrastructure.html`](../../outputs/maps/07_optimized_infrastructure.html) memiliki kesalahan kode `g.lon_rep_lon` (seharusnya `g.land_rep_lon`) di `src/visualization/maps.py`, memicu error JS `Invalid LatLng object: (0.9367, undefined)` sehingga penanda markas di HTML Map 07 gagal tergambar! Oleh sebab itu `FIG-11B` dirender ulang langsung dari data Parquet sumber terverifikasi (`0` error) tanpa memodifikasi checksum `outputs/` lama.
- **I. Cara Menjelaskan kepada Dosen:**
  - *Sederhana:* "Peta kiri menunjukkan letak tepat 10 markas dan kelas ukurannya (Small/Medium/Large) beserta sel kritis merah muda yang masih belum terjawab dalam jarak 35 km. Peta kanan menunjukkan 8 relay komunikasi yang menyambungkan seluruh 10 markas dalam satu jaringan tulang punggung ke Pekanbaru. Di bawahnya (`MAP-08`) terlihat tabel interaktif perbandingan biaya vs cakupan M6. Kami juga jujur melaporkan temuan bug kode JS pada file HTML Peta 07 lama dan menggunakan `FIG-11B` yang dirender dari data Parquet langsung sebagai bukti valid."
  - *Akademis:* "`FIG-11B` dan `MAP-08` mengilustrasikan distribusi geografis solusi MILP M1–M5 serta perbandingannya terhadap baseline heuristik (`+13.64 pp @35km`, `+17.27 pp @60min`). Temuan `47/85` sel Tier-1 di luar jangkauan radius cepat menegaskan batasan skala geografis Riau bila jumlah markas dibatasi `p=10`. Secara rekayasa sistem, audit QA mengungkap bug *undefined field* (`g.lon_rep_lon`) pada `07_optimized_infrastructure.html` yang didokumentasikan transparan guna menjaga integritas bukti."

---

## MODUL 7 — Aplikasi Dashboard Terintegrasi 12 Halaman (`P01`–`P12`)

Aplikasi FIREGUARD ID v3 (`streamlit run src/application/app.py`) mempersatukan keseluruhan siklus L–M–O–P, Operasi Riset, dan Simulator 3D dalam **12 halaman** (`TBL-14`, [`PAGE_NAMES`](../../src/application/state/session_state.py)). Semua 12 halaman telah lolos uji eksekusi `AppTest` (`tests/unit/test_v2_streamlit_app.py`), dan seluruh halaman kunci telah diverifikasi langsung melalui Chromium headless ([`_browser_capture_diagnostics.json`](../../docs/assets/readme/_browser_capture_diagnostics.json)).

### Panduan Membaca Seluruh Tangkapan Layar & Halaman Aplikasi (`APP-P01` s.d. `APP-P09`, `APP-INT-01..03`)

#### 1. `APP-P01` — Page 1: Executive Overview ([`p01_overview.py`](../../src/application/pages/p01_overview.py))
- **Visualisasi:** [`app_p01_overview.png`](../../docs/assets/readme/app_p01_overview.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Menyajikan ringkasan eksekutif dalam 5 kartu KPI (`853` sel, `15,510` deteksi, `249` zero-cells QA, `85` Tier-1, dan model baseline `K-Means (k=3)`), dua grafik batang Plotly berdampingan (`Priority Tier Distribution`: `427 / 213 / 128 / 85`; `Vulnerability Class Distribution`: `329 / 249 / 197 / 78`), stempel waktu run pipeline (`2026-12-01T02:09:58`), tabel `data_source_status.csv`, serta *Methodological Guardrails* banner biru.
- **Cara Membaca & Skenario Pengguna:** Dipakai dosen/pimpinan di 1 menit pertama untuk memverifikasi keseluruhan integritas sistem dan melihat konsistensi angka total (`427+213+128+85 = 853` dan `329+249+197+78 = 853`).
- **Caveat Terverifikasi:** Sub-caption tepat di bawah `1. Executive Overview` pada kode baris L24 `p01_overview.py` masih tertulis string warisan `"FIREGUARD ID v2..."` sementara sidebar kiri sudah bertuliskan **`FIREGUARD ID v3`** — bukti rekonsiliasi transisi versi.

#### 2. `APP-P03` — Page 3: EDA & Spatial Analysis ([`p03_eda_spatial.py`](../../src/application/pages/p03_eda_spatial.py))
- **Visualisasi:** [`app_p03_eda.png`](../../docs/assets/readme/app_p03_eda.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Merender langsung isi [`eda_summary.md`](../../reports/eda/eda_summary.md) (`15,510`, `2023=3,308`, `2025=4,004`, puncak bulan `7`, `Moran's I = 0.2020`, `2.3% high conf`), menyediakan **`Interactive Spatial Grid Filter`** (`Spatial Blocks` multiselect, slider `Minimum Active Years 0–5`, checkbox `Include Zero-Detection Cells`), serta menampilkan ke-5 PNG `eda_1..5` di bawahnya.

#### 3. `APP-P05` & `APP-INT-02` — Page 5: Model Optimization ([`p05_model_optimization.py`](../../src/application/pages/p05_model_optimization.py))
- **Visualisasi:** [`app_p05_optimization.png`](../../docs/assets/readme/app_p05_optimization.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Memuat **3 Tab interaktif**:
  - Tab 1 (`DEC Deep Learning Training`, terlihat di screenshot): Menampilkan KPI perangkat keras **`CUDA` (`NVIDIA GeForce RTX 4050 Laptop GPU`)**, `200` epoch (`delta_label = 0.000000 < 0.001`), Final KL / Recon MSE **`0.0478 / 0.0195`**, waktu **`25.8602 s`**, **`1,524` params**, dua kurva interaktif Plotly (`Pretraining MSE` & `Joint Refinement Losses`), dua PNG ekspor, serta tabel sweep `n_clusters` + `optimization_experiments`.
  - Tab 2 (`K-Means k-Sweep`) & Tab 3 (`HDBSCAN 120-Config Sweep`): Tabel lengkap interaktif seluruh 7 run K-Means dan 120 konfigurasi HDBSCAN (`APP-INT-02`).

#### 4. `APP-P06` — Page 6: Unified Model Evaluation ([`p06_model_evaluation.py`](../../src/application/pages/p06_model_evaluation.py))
- **Visualisasi:** [`app_p06_evaluation.png`](../../docs/assets/readme/app_p06_evaluation.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Menampilkan banner guardrail metodologis, tabel [`model_comparison.csv`](../../reports/clustering/model_comparison.csv) (*Unified Comparison Table — Locked 4-Feature Baseline*) lengkap dengan kolom `metric_scope`, grafik batang berkelompok Plotly (`silhouette_feature`, `multi_seed_mean_ari`, `spatial_fold_mean_ari`), serta panel laporan validasi (`stability`, `spatial_validation`, `sensitivity`, dan `error_analysis`).
- **Cara Membaca:** Arahkan perhatian ke kolom `metric_scope` pada tabel sebelum melihat bar biru `silhouette_feature` milik HDBSCAN lebih tinggi di grafik bawah.

#### 5. `APP-P07` & `APP-INT-02` — Page 7: Vulnerability & Prioritization ([`p07_vulnerability_prioritization.py`](../../src/application/pages/p07_vulnerability_prioritization.py))
- **Visualisasi:** [`app_p07_vulnerability.png`](../../docs/assets/readme/app_p07_vulnerability.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Memamerkan pesan info pemetaan post-hoc `{'1': 'Low Observed Activity', '0': 'Moderate / Recurrent', '2': 'High / Chronic-Intense'}` + konkordansi **87.34%**, tabel penuh **15 baris `cluster_profiles.csv`** di Tab 1 (`Cluster Profiles & Vulnerability`), serta tiga tab interaktif tambahan (`Priority Tiers & Factors`, `Weight Sensitivity`, `Interactive Map`).

#### 6. `APP-P08` — Page 8: Infrastructure & Resource Optimization ([`p08_optimization.py`](../../src/application/pages/p08_optimization.py))
- **Visualisasi:** [`app_p08_optimization.png`](../../docs/assets/readme/app_p08_optimization.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Membuka peringatan kuning terang **`Synthetic Operational Scenario (is_synthetic_scenario=True)`**, selectbox pemilih **6 Modul MILP (`Module 1` s.d. `Module 6`)**, expander JSON parameter sintetis `config/optimization.yaml` (`haversine_km_with_detour`, `1.35`, `45 km/h`, `35 km`, `60 min`, `362.6335`, `p=10`), tabel solusi optimal, dan penampil peta Leaflet.
- **Caveat Terverifikasi (`_browser_capture_diagnostics.json`):** Pada dropdown default `Module 1`, Halaman 8 menyematkan HTML [`07_optimized_infrastructure.html`](../../outputs/maps/07_optimized_infrastructure.html), sehingga Chromium merekam `page_errors: ["Invalid LatLng object: (0.9367, undefined)"]`. Halaman dan tabel optimasinya sendiri tetap berjalan normal, namun peta sematan 07 gagal merender marker hingga bug `g.lon_rep_lon` diperbaiki.

#### 7. `APP-P09` & `APP-INT-03` — Page 9: Integrated Geospatial Map Explorer ([`p09_map_explorer.py`](../../src/application/pages/p09_map_explorer.py))
- **Visualisasi:** [`app_p09_map_explorer.png`](../../docs/assets/readme/app_p09_map_explorer.png) (`README.md` §6.4).
- **Tujuan & Isi Nyata Kode:** Menyediakan antarmuka tunggal untuk membuka seluruh **8 peta Leaflet HTML (`outputs/maps/01..08`)** secara langsung dengan selectbox *Select Map Layer* dan kotak info ringkas (`0` error JS untuk Peta `01` s.d. `06` dan `08`).

#### 8. `APP-INT-01` — Halaman Pendukung Tanpa Screenshot README (`P02`, `P04`, `P10`, `P11`)
Berdasar audit kode aktual:
- **`P02` ([`p02_dataset_explorer.py`](../../src/application/pages/p02_dataset_explorer.py)):** 5 Tab inspeksi provenans (`data_source_status.csv`, audit QA `595,676 -> 15,510` baris & FRP IQR, YAML dictionary baseline vs extended, kelayakan sumber v2, dan inspector dataframe).
- **`P04` ([`p04_model_design.py`](../../src/application/pages/p04_model_design.py)):** 3 Tab konseptual (K-Means Voronoi, HDBSCAN dengan peringatan aturan `-1`, DEC arsitektur `4→32→16→4`) plus `cluster_profiles.csv`.
- **`P10` ([`p10_reproducibility.py`](../../src/application/pages/p10_reproducibility.py)):** Menampilkan versi Python/OS/RAM/PyTorch/GPU CUDA aktual, `system_run_manifest.json` beserta hash SHA-256, dan `docs/COLAB_SETUP.md` (catatan: blok bash contoh L59 masih bertuliskan komentar `"Unified 11-Page Streamlit Dashboard"`).
- **`P11` ([`p11_report_evidence.py`](../../src/application/pages/p11_report_evidence.py)):** Pembaca markdown `lmop_evidence_matrix.md` & `lmop_completeness_report.md` disertai tombol satu-klik unduh CSV/JSON/MD/PNG.

---

## MODUL 8 — 3D Strategic Deployment Simulator (`Page 12` / `v3`)

Inilah fitur unggulan `prototype-v3` yang mengubah hasil model klasterisasi statis menjadi ruang simulasi strategi operasional interaktif di atas kanvas WebGL 3D.

### Anatomi 5 Zona Halaman 12 (`DIAG-03`, `APP-P12`, `APP-P12B`, `TBL-15`, `APP-INT-04`)

- **Identitas & Bukti Visual:**
  - `DIAG-03`: Diagram arsitektur aliran data ([`README.md` L516–524](../../README.md)).
  - `APP-P12`: Hero screenshot bagian atas ([`app_p12_3d_simulator.png`](../../docs/assets/readme/app_p12_3d_simulator.png)) memperlihatkan Zona B, C, dan D beserta HUD WebGL (`Model: K-Means | Mode: Mode A | Bases: 10`).
  - `APP-P12B`: Screenshot bagian bawah ([`app_p12_3d_analytics.png`](../../docs/assets/readme/app_p12_3d_analytics.png)) memperlihatkan Zona E (*KPI bar*, peringatan kendala, tabel & grafik klaster).
  - `TBL-15`: Tabel perbandingan skenario default Mode A vs Mode B lintas 3 model ([`README.md` L532–539](../../README.md)).
  - Modul Kode: [`p12_3d_deployment_simulator.py`](../../src/application/pages/p12_3d_deployment_simulator.py), paket [`src/deployment/`](../../src/deployment/__init__.py) (`10` modul + `__init__.py`), & frontend [`tactical_map_3d`](../../src/application/components/tactical_map_3d/frontend/index.html) (`MapLibre GL JS v4.7.1 + deck.gl v8.9.35`).

#### 1. Cara Kerja & Cara Membaca Peta 3D (`Zona B & C` pada `APP-P12`)
1. **Zona C (*Intelligence & Model Layer* — Kiri):**
   - `Clustering Model`: Pilih antara **`K-Means`**, **`HDBSCAN`**, atau **`DEC`** (terhubung ke [`model_adapter.py`](../../src/deployment/model_adapter.py)).
   - `Demand Evaluation Mode`:
     - **Mode A (*Shared Priority Baseline*):** $w_i = \text{priority\_score}_i$ tetap sama (`sum = 362.6335`) agar perbandingan antar-model mengisolasi efek profil klaster & cakupan noise semata (`TBL-15` menunjukkan cakupan `33.59%` identik saat markas tak berubah).
     - **Mode B (*Model-Aware Demand*):** [`demand_weighting.py`](../../src/deployment/demand_weighting.py) menghitung faktor aktivitas klaster `cluster_factor_c` dari rata-rata min-max `log1p` 4 indikator fisik pada profil klaster model aktif, memadukannya `50/50`:
       $$w^{\text{raw}}_i = 0.50 \cdot \text{priority\_score}_i + 0.50 \cdot \text{cluster\_factor}_{c(i)} \cdot \overline{\text{priority\_score}}$$
       lalu melakukan rescaling agar total permintaan tetap **`362.6335`** (`TBL-15` membuktikan hal ini menggeser cakupan Mode B menjadi `K-Means 34.76%`, `HDBSCAN 34.08%`, `DEC 34.78%`!).
   - `HDBSCAN Noise (-1) Policy` (muncul jika `HDBSCAN` dipilih): Tiga pilihan eksplisit — **`include_as_demand`** (default, aman karena 20/20 prioritas puncak ada di `-1`), **`exclude_noise`** (mengenollan demand `-1` sebelum *rescale*), atau **`evaluate_separately`** (mempertahankan demand & melaporkannya di kolom terpisah `72/191 = 37.70%`).
   - `3D Extrusion Indicator` & `Polygon Fill Coloring`: Pilih tinggi kolom (`Active Demand Weight`, `Baseline Priority Score`, `Hotspot Density`, `FRP Density`, atau `Zonal Mean Elevation`) dan warna pengisi sel (`Active Model Clusters` — di `APP-P12` terlihat kuning/oranye `Moderate`, biru cyan `Low/Zero`, dan merah `High Chronic`; atau pilih `Vulnerability`, `Priority`, `Coverage Status`, `Zonal DEM`).
   - Expander `3D Tactical Layers (15)` (berisi checkbox toggle `8`+ layer: batas GADM, grid ekstrusi, klaster fill, hotspot VIIRS, markas aktif, zona cakupan, unserved demand, stasiun OSM `PARTIAL`).

2. **Zona B (*3D Tactical Geospatial Viewport* — Tengah):**
   - **Bentuk & Tinggi Ekstrusi (`Analytical Extrusion` vs `Terrain Elevation`):**
     > [!CAUTION]
     > **Pembedaan Mutlak:**
     > - **Terrain Elevation:** Elevasi topografi permukaan bumi sesungguhnya (gunung, lembah, lereng kontinyu). Status di viewport adalah **`TERRAIN_ELEVATION_UNAVAILABLE`** karena tidak tersedia layanan web *continuous 3D terrain mesh DEM*.
     > - **Analytical Extrusion (`map_data_builder.py`):** Tinggi kolom vertikal 3D dihitung murni di Python (`Zero-Math-in-JS`) dalam rentang **`[0, 28,000]` meter** dikalikan `Extrusion Height Scale` (atau `dem_glo90_mean_m * 180.0` m jika memilih indikator *Zonal Mean Elevation* `0.1°`). Kolom yang menjulang paling tinggi pada `APP-P12` artinya **sel tersebut memiliki beban `Active Demand Weight` paling kritis** (bukan puncak bukit)!
   - **Marker, Warna & HUD WebGL:** Lingkaran/konus markas (`M1_OPT` atau penempatan manual klik peta dalam mode `Click-to-Place Base`), overlay kotak peringatan oranye di pojok kiri-atas viewport (`TERRAIN_ELEVATION_UNAVAILABLE | 3D column height encodes Active Demand Weight (ANALYTICAL VISUALIZATION — NOT geographic elevation)`), serta tombol preset kamera HUD **`TOP 2D`**, **`TILT 48°`** *(aktif di screenshot)*, **`STEEP 62°`**, **`YAW -25°`**, **`YAW +25°`**, **`RESET RIAU`**.

3. **Zona D (*Deployment & Scenario Panel* — Kanan):**
   - Kontrol interaktif jumlah markas `p` (`1–20`), radius cakupan (`10–80 km`, default `35.0`), batas waktu respons (`20–120 min`, default `60.0`), batas anggaran `65,000M IDR`, opsi `Include Annual OPEX`, tombol aksi merah **`Run MILP Opt`**, `Clear Bases`, `Reset Default`, dan inspeksi detail markas per-unit (`trucks, tankers, pumps, crew, comms`).

4. **Zona E (*Operational Analytics & Cross-Model Tabs* — `APP-P12B`):**
   - **6 Kartu KPI (`APP-P12B`):** Skenario default `p=10` menghasilkan:
     - `Regional Cell Coverage = 23.68%` (`202/853 sel`)
     - `Priority Demand Covered = 33.59%` (`Unserved: 240.8`)
     - `Tier-1 Critical Covered = 38 / 85` (`44.71%`)
     - `Valid / Input Bases = 10 / 10` (`Overlap cells: 0`)
     - `Total CAPEX (Synthetic) = 57,800M` (`OPEX: 20,592M/yr`)
     - `Budget Utilization = 88.9%` (`Limit: 65,000M`)
   - **Kotak Peringatan Kendala Jujur:** *"Constraint / Validation Notices: Certified shift staffing leaves 9.66 priority demand unstaffed."* (Membuktikan Simulator langsung mengekspos konflik M3+M4 jika plafon kru `40/base` tersentuh!).
   - **5 Tab Analitik Zona E:** `Cluster Coverage Breakdown` (terlihat tabel `0/1/2` & grafik batang Plotly biru-muda/biru-tua pada `APP-P12B`), `Cross-Model Comparison (KM/HDBSCAN/DEC)`, `Budget & Base Count Tradeoff`, `Saved Scenario Comparison`, & `Guardrails & Data Provenance`.

#### 2. Batasan & Kejujuran Verifikasi Browser P12 (`APP-INT-04`)
Saat mempresentasikan Halaman 12, wajib sampaikan **4 batasan terverifikasi**:
1. **`TERRAIN_ELEVATION_UNAVAILABLE`:** Ketinggian 3D adalah nilai analitik berskala `0–28 km` (atau rata-rata GLO-90 sel `0.1° × 180`), bukan relief topografi sinambung.
2. **Proksi Jarak & Skenario Sintetis:** `ESTIMATED RESPONSE TIME` memakai `haversine * 1.35 / 45 km/h` + aset `SRC-10` sintetis (`is_synthetic_scenario=True`); validasi lahan fisik markas manual berstatus `SITE_FEASIBILITY_UNKNOWN`.
3. **Watermark Basemap Headless (`API KEY REQUIRED`):** Di `APP-P12` tampak teks miring samar *"API KEY REQUIRED carto.com"* pada ubin latar peta hitam CARTO dalam sesi Chromium headless — ini hanyalah watermark server tile publik CARTO di lingkungan tanpa header desktop biasa dan **tidak mengganggu render WebGL `deck.gl`** (`canvas 1069×900`, `hasMaplibre: true`, `hasDeck: true`, `fallbackVisible: false`, `0` error JS).
4. **Status Interaksi Pointer Manual (`NOT_VERIFIED / PARTIAL`):** `FINAL_ACCEPTANCE_REPORT.md` & audit QA mencatat uji logis Python & DOM *rendering* lulus (`98/98` pytest + `APP-P12` headless render sukses), namun pengujian interaksi pointer fisik oleh manusia secara langsung (klik koordinat *Click-to-Place Base* dan *drag* marker pada desktop browser) berstatus `PARTIAL / NOT_VERIFIED` pada sesi tanpa UI interaktif langsung.

### `TBL-16` — Peta Direktori & Navigasi Repository ([`README.md` §7.1](../../README.md#71-peta-direktori--tautan-langsung))
- **Identitas & Cara Membaca:** `TBL-16` (`README.md` L561–570) mengelompokkan seluruh isi repositori `prototype-v3` ke 8 baris fungsional (`Pipeline Akuisisi & Fitur`, `Model & Evaluasi`, `Prioritisasi & Optimasi OR`, `Mesin Simulator 3D & UI`, `Skrip & Manifest Dokumentasi`, `Konfigurasi YAML`, `Notebooks Eksperimen`, dan `Laporan & Dokumentasi Teknis`). Saat membaca atau memverifikasi suatu klaim, mulailah dari kolom **Tautan Utama** untuk menelusuri: (1) definisi skema di `config/*.yaml`, (2) implementasi rumus di `src/`, (3) bukti angka mentah di `reports/`, dan (4) skrip reproduksi visual di `scripts/documentation/`. Perlu dicatat secara jujur bahwa seluruh 10 notebook analitik utama (`01`–`07`) telah dieksekusi `100%`, sedangkan [`00_colab_quickstart.ipynb`](../../notebooks/00_colab_quickstart.ipynb) berstatus `0/5` sel terjalankan dan masih menarget `prototype-v2`.

---

## Bagian Penutup Lintas-Visualisasi — The FIREGUARD ID Analytical Story: From Satellite Observation to Strategic Deployment

Agar tidak memandang 59 visualisasi secara terpisah-pisah, ikuti alur narasi riset berantai dari observasi satelit hingga keputusan strategis 3D:

1. **Mengapa penelitian dilakukan?** Kebakaran hutan dan lahan (*Karhutla*) di Riau bersifat berulang di ekosistem gambut dan berdampak langsung pada target **UN SDG 13.1**, namun tidak tersedia label historis resmi kebakaran atau inventaris aset BPBD terbuka untuk pelatihan *supervised learning* (`TBL-01`, `TBL-02`).
2. **Bagaimana data diperoleh?** Tim menambang dan mengaudit 10 sumber (`SRC-01..SRC-10`, `TBL-04`, `FIG-02`), mengekstrak **`15,510` deteksi NOAA-20 VIIRS** dalam poligon GADM 4.1 Riau seluas **`89,874.50 km²`** (`FIG-01`, `MAP-01`), dan memisahkan sensor S-NPP serta melestarikan *structural NaNs* secara jujur tanpa imputasi nol palsu.
3. **Apa yang ditemukan melalui EDA?** Deteksi memuncak di **2023 (`3,308`)** dan **2025 (`4,004`)** (`EDA-01`), berpola musim kemarau **bimodal Feb–Mar & Jul–Sep** (`EDA-02`), amat condong ke kanan (*heavy-tailed*) dengan **`249` sel nol deteksi (`29.2%`)** (`EDA-03`), energi `FRP` berpusat di ~`3.2 MW` (`EDA-04`), dan **mengelompok kuat secara spasial (`Moran's I = 0.2020`, `EDA-05`)**.
4. **Mengapa diperlukan clustering?** Karena tanpa label risiko terverifikasi (*ground-truth*), tipologi pola ruang-waktu harus ditemukan secara objektif (*unsupervised*) di atas matriks bersih **`853 × 4` ter-log1p dan terstandarisasi** (`2.0.0-baseline`) tanpa kebocoran fitur QA.
5. **Bagaimana ketiga model bekerja?** Pada input yang sama persis (`TBL-05`), **K-Means** mempartisi utuh via sentroid Euclidean (`FIG-04`), **HDBSCAN** mengekstrak `8` klaster densitas MST sekaligus menyaring `191` outlier ekstrem ke `-1` (`FIG-06`), dan **DEC/IDEC** menyaring manifold laten non-linear lewat *Symmetric Autoencoder* `1,524` parameter dengan penahan rekonstruksi (`DIAG-02`).
6. **Bagaimana hyperparameter dipilih?** K-Means melewati seleksi multi-kriteria berpenalti keseimbangan $\ge 5\%$ sehingga **`k=3` (`0.9278`)** mengalahkan `default_k=4` dan `k=5..8` (`FIG-03`, `TBL-06`); HDBSCAN disaring dari `120` run berbatas `noise <= 25%` (`FIG-05`, `TBL-07`); DEC dikonvergensi dini pada epoch `200/300` serta diuji ablasi membuktikan `γ=0.0` menyebabkan *feature drift* (`MOD-DEC-01`, `MOD-DEC-02`, `FIG-07`, `TBL-08`).
7. **Bagaimana kualitas model dievaluasi?** Evaluasi *dual-space* & *sample-scope* membuktikan `K-Means (k=3)` unggul sebagai *primary baseline* (`DBI=0.7144`, `Seed ARI=1.000`, `Spatial Transfer ARI=0.9725`, `gap=-0.0062`), uji ablasi menolak `11-fitur` karena meledakkan noise ke `75.15%` (`EVAL-01`, `EVAL-02`, `FIG-08`), dan *disagreement analysis* menjelaskan `108` sel perselisihan batas + peran vital noise `-1` HDBSCAN (`79.06%` hotspot, `FIG-09`).
8. **Bagaimana cluster diinterpretasikan menjadi vulnerability?** Melalui pengurutan fisik *post-hoc* (bukan ID klaster mentah), `C2/C0/C1` K-Means diterjemahkan ke `High/Chronic (78 sel = 62.60% hotspot)`, `Moderate (329 sel)`, dan pecahan `Low/Sporadic (197)` + `No Detections Observed QA Caveat (249)` yang terbukti monotonis naik (`VULN-01`, `FIG-12`, `MAP-04`, `TBL-11`).
9. **Bagaimana prioritas ditentukan?** Kerentanan (`0.45`) digabung persistensi (`0.25`), koridor tetangga (`0.20`), dan jarak keterpencilan Pekanbaru (`0.10`) menjadi **`362.6335`** total skor (`85` Tier-1 Kritis, semua Top-20 merupakan noise `-1` HDBSCAN!), teruji kokoh pada 4 skenario bobot ($\rho \ge 0.9874$, `FIG-10`, `MAP-05`, `TBL-12`).
10. **Bagaimana optimasi M1–M6 memanfaatkan hasil analisis?** Skor prioritas menjadi demand `M1` (`10` markas mencakup `33.59%` demand / `38/85` Tier-1 dalam `35 km`), memicu penentuan kapasitas `M2`, armada `M3` (`100%`), kru `M4` (`298/320`), relay `M5` (`10/10` markas terhubung `110 km` backbone), hingga kurva Pareto `M6` (`43.98% → 100%` demand regional pada `15B–65B IDR`) dengan status eksplisit **`SYNTHETIC_SCENARIO`** (`FIG-11`, `FIG-11B`, `MAP-08`, `TBL-13`).
11. **Bagaimana semua hasil diintegrasikan ke aplikasi?** Seluruh artefak disatukan ke Aplikasi Streamlit 12 Halaman + 5 endpoint FastAPI (`P01–P11` untuk inspeksi, evaluasi, dan ekspor laporan; `TBL-14`, `APP-P01..P09`).
12. **Bagaimana `P12` memungkinkan eksplorasi skenario?** Simulator 3D `Page 12` (`DIAG-03`, `APP-P12`, `APP-P12B`, `TBL-15`) merender grid 3D WebGL (`MapLibre + deck.gl`) di mana pemangku kepentingan dapat mengganti model (`K-Means/HDBSCAN/DEC`), membandingkan `Mode A vs Mode B`, mengubah kebijakan noise `-1`, menguji penempatan markas & anggaran secara dinamis, sambil selalu dipandu oleh label pembatas ilmiah (*analytical extrusion*, `ESTIMATED RESPONSE TIME`, `SYNTHETIC`).

```mermaid
flowchart TD
    S1["1-3. Masalah & EDA<br/>FIG-01, FIG-02, EDA-01..05, MAP-01<br/>(853 sel, 15,510 deteksi, Moran I=0.2020)"] --> S2["4-5. Klasterisasi Tanpa Label<br/>TBL-05, DIAG-02, FIG-04, FIG-06<br/>(K-Means k=3 | HDBSCAN 8+-1 | DEC 1,524p)"]
    S2 --> S3["6. Optimasi Parameter<br/>FIG-03, FIG-05, MOD-DEC-01/02, FIG-07<br/>(Balance>=5%, Noise<=25%, IDEC g=0.1)"]
    S3 --> S4["7. Evaluasi, Ablasi & Error<br/>EVAL-01/02, FIG-08, FIG-09<br/>(Spatial ARI=0.9725, Tolak 11-feat, 108 sel batas)"]
    S4 --> S5["8-9. Kerentanan & Prioritas<br/>VULN-01, FIG-12, MAP-04, FIG-10, MAP-05<br/>(85 Tier-1, 20/20 Top di HDBSCAN -1, rho>=0.987)"]
    S5 --> S6["10. Optimasi 6 Modul MILP (Synt.)<br/>FIG-11, FIG-11B, MAP-08<br/>(M1..M6 Pareto 15B-65B, Map 07 bug note)"]
    S6 --> S7["11-12. 12-Page App & 3D Simulator<br/>DIAG-03, APP-P01..P12B, TBL-15<br/>(WebGL 1069x900, Mode A vs B, Guardrails)"]
```

| Tahapan | Visualisasi Utama | Pertanyaan yang Dijawab | Temuan Inti Terverifikasi | Dampak ke Tahapan Berikutnya |
|---|---|---|---|---|
| **Domain & Audit** | `FIG-01`, `FIG-02`, `TBL-04` | Bagaimana geografi dan keaslian data? | `853` sel (`89,874.5 km²`); `6 AVAILABLE, 3 PARTIAL, 1 SYNTHETIC`; `0 NaN` di matriks `853×4` | Menjamin validitas input bebas imputasi palsu |
| **EDA & Autokorelasi** | `EDA-01..05`, `MAP-01` | Kapan dan di mana hotspot berkumpul? | Bimodal Jul-Sep, puncak 2025 (`4,004`), `249` sel nol, `Moran's I = 0.2020`, `95%` QA nominal | Mewajibkan `log1p`, pemisahan QA, & *spatial CV* |
| **Model Design & Tuning** | `FIG-03..07`, `DIAG-02`, `MOD-DEC-01/02` | Bagaimana 3 model mempartisi & disetel? | `KM k=3` (`DBI 0.7144`), `HDBSCAN (15,10,eom)`, `IDEC ep=200 (γ=0.1)` mencegah MSE drift | Menghasilkan 3 set label & *embeddings* terkunci |
| **Evaluation & Error** | `EVAL-01/02`, `FIG-08`, `FIG-09` | Model mana paling stabil & mengapa? | `KM Spatial ARI=0.9725`; `11-feat` ditolak (`noise 75.15%`); `108` sel perselisihan; `-1` berisi `79.06%` hotspot | K-Means menjadi baseline; noise `-1` dipertahankan sbg demand |
| **Vulnerability & Priority** | `VULN-01`, `FIG-10/12`, `MAP-04/05` | Di mana fokus mitigasi strategis? | `C2` (`78` sel = `62.6%` hotspot), `85` Tier-1 (`score >= 0.776`), stabilitas $\rho \ge 0.987$ | Menyediakan vektor bobot demand `362.6335` bagi MILP |
| **Operations Research** | `FIG-11`, `FIG-11B`, `MAP-08`, `TBL-13` | Berapa cakupan optimal per anggaran? | `p=10` capai `33.59%` demand rapid; Pareto M6 `43.98% → 100%` regional (semua *Synthetic*) | Menghasilkan lokasi default markas & batas kapasitas/kru |
| **App & 3D Simulator** | `DIAG-03`, `APP-P01..P12B`, `TBL-14/15` | Bagaimana pengguna menguji skenario? | 12 halaman terverifikasi; WebGL 3D P12 uji `Mode A vs B` (`34.08–34.78%`) & exposes `9.66 unstaffed` | Memungkinkan eksplorasi interaktif berpagar guardrail |

---

## Persiapan Presentasi Akademis (`Roadmap`, `Speaking Notes`, & `18 Q&A Penguji`)

*(Catatan: naskah lengkap mandiri siap cetak juga tersedia terpisah di [`FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md`](FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md) dan ringkasan hafalan cepat di [`FIREGUARD_VISUALIZATION_CHEATSHEET.md`](FIREGUARD_VISUALIZATION_CHEATSHEET.md).)*

### A. Presentation Roadmap (Urutan Argumentasi Ilmiah Optimal)

Jangan presentasi menurut urutan folder gambar (`fig_01, fig_02...`) secara kaku; ikuti **8 blok argumen ilmiah** ini (`~10–12 menit`):
1. **Hook & Domain (`1 menit`):** Buka dengan `APP-P12` (gambaran akhir sistem) lalu mundur ke `FIG-01` & `EDA-05` (*Mengapa Riau? 853 sel, 15,510 deteksi, Moran's I = 0.2020*).
2. **Integritas Data & EDA (`1.5 menit`):** `FIG-02` + `EDA-03` (*SRC-01..10, pelestarian NaN jujur, 249 sel nol, heavy-tail -> mengapa butuh `log1p`, pemisahan QA*).
3. **Arsitektur Tiga Model (`1.5 menit`):** `TBL-05` + `DIAG-02` (*K-Means, HDBSCAN murni MST, IDEC 1,524 parameter*).
4. **Kejujuran Tuning & Ablasi (`2 menit`):** `FIG-03` (`k=3` vs `k=4`), `FIG-05` (gate `noise <= 25%`), dan `MOD-DEC-01` + `FIG-07` (`γ=0.1` vs `feature drift` pada `γ=0.0`).
5. **Evaluasi Kritis & Error Analysis (`2 menit`):** `EVAL-01`, `FIG-08` (*Spatial CV & penolakan 11-fitur*), `FIG-09` (*108 sel perselisihan batas*), dan `FIG-06` (*HDBSCAN -1 memuat 79.06% hotspot!*).
6. **Jembatan ke Keputusan (`1 menit`):** `FIG-12` (`15` profil klaster -> kerentanan) + `FIG-10` (`4` faktor prioritisasi -> `85` Tier-1, $\rho \ge 0.987$).
7. **Riset Operasi M1–M6 (`1.5 menit`):** `FIG-11` + `FIG-11B` (*Efisiensi MILP atas baseline + batasan `SYNTHETIC_SCENARIO` & transparansi bug Map 07*).
8. **Live Demo / Showcase P12 v3 (`1.5 menit`):** `APP-P01..P09` ringkas -> fokus `APP-P12` & `APP-P12B` (*Mode A vs Mode B, analytical extrusion vs terrain, KPI & guardrail*).

### B. Ringkasan *Speaking Notes* per Kelompok Visual
- **Kelompok Data & EDA (`FIG-01, 02, EDA-01..05`):**
  - *Opening:* *"FIREGUARD ID dimulai bukan dari asumsi model, melainkan dari audit terhadap 10 sumber data resmi di 853 petak grid Riau."*
  - *Inti & Transisi:* Tunjukkan ketimpangan distribusi (`249` sel nol & ekor berat `EDA-03`) serta pengelompokan spasial nyata (`Moran I=0.2020`, `EDA-05`), lalu tutup dengan *"Ketidakmerataan spasial dan ketiadaan label kebakaran inilah yang mengharuskan pendekatan unsupervised clustering di atas 4 fitur ter-log1p."*
- **Kelompok Model & Tuning (`DIAG-02, FIG-03..07, MOD-DEC`):**
  - *Opening:* *"Kami sengaja memasang tiga model berbias berbeda pada matriks input identik agar hasilnya saling mengoreksi."*
  - *Inti & Transisi:* Tekankan bagaimana syarat keseimbangan $\ge 5\%$ memilih `K-Means k=3` (`FIG-03`), gate noise $\le 25\%$ menyelamatkan HDBSCAN (`FIG-05`), dan regularisasi IDEC $\gamma=0.1$ menjaga keutuhan rekonstruksi (`FIG-07`). Tutup menuju evaluasi: *"Pertanyaan berikutnya: ketika diadu pada wilayah baru yang belum terlihat, mana yang paling tahan banting?"*
- **Kelompok Evaluasi, Kerentanan & Prioritas (`EVAL-01/02, FIG-08..12`):**
  - *Opening:* *"Kami memisahkan metrik berdasar ruang dan populasinya agar tidak membandingkan apel dengan jeruk."*
  - *Inti & Transisi:* Soroti kegagalan skema 11-fitur (`FIG-08D`), temuan 79% hotspot di noise HDBSCAN (`FIG-06B`), serta 108 sel perselisihan batas (`FIG-09`), baru terjemahkan ke `85` sel Tier-1 (`FIG-10`).
- **Kelompok MILP & 3D Simulator (`FIG-11, 11B, MAP-08, APP-P12/P12B`):**
  - *Opening:* *"Analisis klaster tidak berhenti di peta risiko — ia menggerakkan enam modul MILP HiGHS dan simulator 3D interaktif dengan label skenario sintetis."*
  - *Closing:* Tegaskan batas kejujuran (`is_synthetic_scenario=True`, `TERRAIN_ELEVATION_UNAVAILABLE`, proksi waktu tempuh).

### C. 18 Pertanyaan Kritis Dosen/Penguji & Jawaban Berbasis Bukti Repository

1. **Mengapa menggunakan *unsupervised learning* daripada *supervised classification* (XGBoost/RF)?**
   - *Jawab:* Karena `SRC-01` (NASA FIRMS VIIRS) hanya menyediakan koordinat deteksi anomali termal satelit, bukan data terlabel kejadian api (*burned area* atau label risiko resmi terverifikasi). Menciptakan target biner dari ambang buatan lalu melatih klasifikasi hanya menghasilkan kebocoran melingkar (*circular labeling*); oleh sebab itu proyek ketat memakai *unsupervised clustering* dan menolak klaim *Accuracy/F1*. (`README.md` §2.1, `ui_helpers.py`).
2. **Mengapa memilih ketiga model tersebut (`K-Means`, `HDBSCAN`, `DEC`)?**
   - *Jawab:* Mereka mewakili tiga asumsi geometri pelengkap: `K-Means` mewakili partisi sentroid sferis global (`100%` cakupan), `HDBSCAN` mewakili deteksi mode kepadatan lokal & isolasi anomali tanpa asumsi bola, dan `DEC/IDEC` menguji representasi non-linear neural network dengan tetap mengacu ke matriks `853 × 4` yang sama (`TBL-05`).
3. **Apa perbedaan nyata keluaran ketiga model pada Riau?**
   - *Jawab:* `K-Means (k=3)` paling seimbang dan deterministik (`78` High, `329` Moderate, `446` Low); `DEC (k=3)` sepakat di `87.34%` sel namun lebih luas memasukkan `90` sel batas Moderate menjadi kelas High (`169` High); sedangkan `HDBSCAN` memisahkan `249` sel nol (`C0`) serta `7` kantong stabil, sambil melempar `191` sel transisi/ekstrem teraktif ke noise `-1` (`EVAL-02`, `FIG-09`, `FIG-12`).
4. **Mengapa `K-Means (k=3)` dipilih sebagai *primary operational baseline* dibanding DEC yang model deep learning?**
   - *Jawab:* Pada tabel `TBL-09` (`model_comparison.csv`), pada ruang fitur penuh `853` sel, K-Means menang telak atas DEC di `Sil_Feature` (`0.5442 vs 0.4802`), `DBI` (`0.7144 vs 0.8478`), kestabilan multi-seed (`1.0000 vs 0.6877`), transferabilitas spasial 4 kuadran (`0.9725 vs 0.8807`), kecepatan training (`0.29 s vs 25.86 s`), serta tidak punya sel tak terpetakan seperti `-1` HDBSCAN.
5. **Mengapa HDBSCAN menghasilkan hingga `191` sel noise (`22.39%`)?**
   - *Jawab:* Karena data kepadatan hotspot berdistribusi sangat miring ke kanan (*heavy-tailed*, `EDA-03`). Titik-titik pada ekor ekstrem terlampau renggang satu sama lain pada metrik *mutual reachability* (`min_samples=10, min_cluster_size=15`), atau terletak pada batas antar-klaster padat, sehingga gagal bergabung dalam cabang stabil MST (`FIG-06`).
6. **Apakah label noise `-1` HDBSCAN berarti wilayah tersebut aman dari kebakaran?**
   - *Jawab:* **Sama sekali tidak — justru kebalikannya!** Audit `FIG-06`, `TBL-11`, dan `top20_priority_zones.csv` membuktikan `191` sel `-1` menampung **`79.06%` (`12,262 / 15,510`) total hotspot**, memiliki `mean 25.46` hari api & `4.195 MW/km²` FRP, serta mencakup **20 dari 20 peringkat prioritas tertinggi (`100%` Top-20)**! Di v3 simulator, default kebijakannya adalah `include_as_demand`.
7. **Mengapa DEC membutuhkan tahap *autoencoder pretraining* dan tetap menjaga *reconstruction loss* (`γ=0.1`)?**
   - *Jawab:* *Pretraining* 120 epoch menginisialisasi ruang laten yang bermakna (`MSE 1.0579 → 0.000843`) agar sentroid awal K-Means di Stage 2 stabil. Pada Stage 3 (*IDEC*), `γ=0.1` mencegah *feature drift*: ablasi di `FIG-07D` membuktikan saat `γ=0.0`, MSE rekonstruksi melonjak **65–73×** (`0.0195 → 1.2812/1.4256`) walau `Sil_Latent` naik artifisial ke `0.9012–0.9101`.
8. **Mengapa Silhouette Score tidak cukup untuk memilih jumlah klaster atau menentukan pemenang model?**
   - *Jawab:* Pertama, pada K-Means `k=7..8` mendapat Silhouette lebih tinggi (`~0.551`) hanya dengan memecah klaster mikro `<4%` (`FIG-03D`). Kedua, HDBSCAN mendapat `0.6433*` hanya setelah membuang `22.39%` sel sulit ke `-1` (`FIG-05D`). Ketiga, Silhouette laten DEC (`0.8777`) diukur pada ruang yang sengaja dipersempit oleh loss KL (`FIG-07B`). Oleh sebab itu dipakai komposit multi-kriteria (`Silhouette, DBI, CHI, Seed/Spatial ARI, Balance Gate`).
9. **Bagaimana persisnya hyperparameter masing-masing model ditentukan?**
   - *Jawab:* Lewat pencarian sistematis: K-Means menguji `k=2..8` (`n_init=30`) dengan *balance gate* `>=5%`; HDBSCAN menguji `120` grid konfigurasi disaring gerbang keras (`3<=k<=10`, `min_share>=3%`, `0<noise<=25%`, `76` lolos); DEC menguji `k=3,4,5`, `lr`, `batch_size`, dan `γ_recon` sampai berhenti otomatis di epoch 200 (`delta_label < 0.001`).
10. **Bagaimana sistem menghindari *feature leakage*?**
    - *Jawab:* Pertama, memisahkan kolom QA `confidence`, `high_conf_share`, dan `has_zero_detections` lewat daftar blokir `forbidden_features` (`config/features_baseline.yaml`). Kedua, mengecualikan `active_months_count` melalui *allow-list* dan menolak agregat mentah/geometri agar hanya 4 fitur kepadatan & ketahanan terstandarisasi yang melatih model. Ketiga, memakai *spatial blocking* di evaluasi.
11. **Mengapa validasi menggunakan *Leave-One-Quadrant-Out* (`NE/NW/SE/SW`) bukan *K-Fold* acak biasa?**
    - *Jawab:* Karena data geospasial memiliki autokorelasi positif terukur (**`Global Moran's I = 0.2020`**, `EDA-05`). Jika split diacak, sel latih dan sel uji bertetangga sebelah-menyebelah sehingga model tampak unggul palsu. Membuang satu kuadran geografis utuh mengukur kemampuan generalisasi model pada wilayah baru (`FIG-08A`).
12. **Apa makna sebenarnya dari istilah *Vulnerability* dalam penelitian ini?**
    - *Jawab:* Kerentanan *relatif deskriptif pasca-klasterisasi* (`vulnerability_score ∈ [0, 1]` dan 4 kelas), dibangun dari peringkat persentil empiris `log1p` 4 indikator aktivitas historis (`assessment.py`). Ia mengukur *keterpaparan aktivitas termal yang teramati 2021–2025*, **bukan probabilitas atau prediksi kerawanan api masa depan**.
13. **Bagaimana *Priority Tier 1–4* ditentukan?**
    - *Jawab:* Menghitung indeks komposit 4 faktor per sel (`0.45*vuln + 0.25*persistence + 0.20*corridor_spillover + 0.10*remoteness_pekanbaru`), memberi peringkat `1..853`, lalu membagi persentil ke **Tier 1 (`Top 10% = 85` sel, `score >= 0.776`)**, **Tier 2 (`128`)**, **Tier 3 (`213`)**, dan **Tier 4 (`427`)**, teruji kokoh di 4 skenario bobot ($\rho \ge 0.9874$, `FIG-10`).
14. **Bagaimana hasil *clustering* digunakan dalam optimasi M1–M6 & Simulator 3D?**
    - *Jawab:* Di v2 M1–M6, K-Means membentuk basis kelas kerentanan yang menjadi bobot terbesar (`0.45`) skor prioritas (`sum = 362.6335`), lalu `priority_score` dipakai sebagai vektor *demand* optimasi MILP. Di Simulator 3D v3 (`Page 12`), pengguna bisa memakai *Shared Priority* (`Mode A`) maupun **`Mode B`** di mana intensitas fisik profil klaster `K-Means / HDBSCAN / DEC` langsung membentuk bobot *demand* baru!
15. **Mengapa seluruh modul optimasi M1–M6 berstatus *synthethic scenario* (`is_synthetic_scenario=True`)?**
    - *Jawab:* Karena audit `SRC-10` terhadap 14 portal pemerintah (`BNPB/BPBD/KLHK/SatuData`) hanya menemukan 12 lokasi kantor kabupaten administratif, tanpa satu pun catatan terbuka berstruktur mesin mengenai kapasitas unit bangunan, armada truk/pompa, jumlah kru aktif, maupun pagu biaya riil.
16. **Apakah koordinat `10` markas hasil optimasi bisa langsung dibangun di lapangan?**
    - *Jawab:* **Tidak boleh langsung diterapkan tanpa survei lapangan.** Solusi hanya optimal di atas grid `0.1°` (~11 km), proksi jarak `haversine * 1.35 / 45 km/h` (`ESTIMATED RESPONSE TIME`), inventaris biaya sintetis, serta tanpa pemeriksaan hak kepemilikan lahan, akses jembatan/sungai, atau kelayakan tanah gambut (`SITE_FEASIBILITY_UNKNOWN`).
17. **Apa perbedaan *Analytical Extrusion* di Page 12 dengan elevasi topografi (*true terrain*)?**
    - *Jawab:* *True terrain* memetakan tinggi kontinyu muka tanah nyata (meter DPL); karena layanan *mesh terrain 3D* web tak tersedia (`TERRAIN_ELEVATION_UNAVAILABLE`), tinggi balok WebGL `deck.gl` merupakan *analytical extrusion* ter-skala `[0, 28,000]` m yang menyandikan besarnya bobot permintaan/kepadatan/FRP di tiap petak (`map_data_builder.py`).
18. **Apa kontribusi ilmiah dan rekayasa utama FIREGUARD ID v3 secara utuh?**
    - *Jawab:* (1) Kerangka evaluasi *unsupervised* anti-*leakage* berdisiplin *dual-space* & *spatial quadrant CV* disertai audit jujur atas *feature dilution* dan HDBSCAN `-1`; (2) Jembatan operasional *end-to-end* terverifikasi (`98 passed pytest`) yang menghubungkan klasterisasi spasial hingga 6 formulasi `HiGHS MILP` dan Simulator Taktis 3D `MapLibre + deck.gl` lengkap dengan pagar pengaman akademis yang transparan.

---

## Glosarium & Referensi Formula Matematis

### A. Kamus 35 Istilah Kunci

| Istilah | Definisi Sederhana | Definisi Teknis | Penerapan di FIREGUARD ID & Visual Terkait |
|---|---|---|---|
| **Hotspot** | Titik panas deteksi satelit (bukan hitungan kejadian api terpisah) | Anomali piksel inframerah termal satelit (VIIRS I-band `375 m`) melampaui ambang latar | `15,510` baris `SRC-01` (`NOAA-20`, `EDA-01`, `MAP-01`) |
| **FRP** | Seberapa kuat energi panas api yang terpancar ke satelit | *Fire Radiative Power* dalam satuan Megawatt (`MW`) | `median 3.20 MW`, `max 291.9 MW` (`EDA-04`, `FIG-04`) |
| **Grid Cell** | Petak bujur sangkar `0.1° × 0.1°` sebagai wadah hitung | Unit spasial diskret WGS84 `EPSG:4326` beririsan dgn poligon wilayah | `853` sel grid (`GRID_0001..0853`, `FIG-01`) |
| **Feature Engineering** | Mengubah data mentah menjadi variabel siap model | Transformasi domain-spesifik menjaga skala dan mencegah *leakage* | `hotspot_density_km2`, `fire_days`, `active_years`, `frp_total_density` (`FIG-02`) |
| **`log1p`** | Logaritma alami `ln(1 + x)` penjinak data miring ekstrem | Transformasi cekung pemampat ekor panjang sambil memetakan `0 -> 0` | Dipakai sebelum scaling ke-4 fitur (`EDA-03`, `EDA-04`) |
| **StandardScaler** | Menyamakan rata-rata `0` dan simpangan baku `1` tiap fitur | $z = (x - \mu) / \sigma$ per kolom | Mencegah `fire_days` mendominasi jarak Euclidean (`clustering_matrix_scaled.parquet`) |
| **Clustering** | Mengelompokkan data yang mirip tanpa kunci jawaban label | Pembelajaran tak terawasi mempartisi sampel berdasarkan struktur fitur | 3 keluarga model di Modul 2 (`K-Means, HDBSCAN, DEC`) |
| **Centroid** | Titik rata-rata pusat sebuah kelompok | Vektor rerata $\boldsymbol{\mu}_j$ dari seluruh anggota klaster dalam ruang fitur | `C0, C1, C2` pada `K-Means` (`FIG-04`, `kmeans_centroids.csv`) |
| **Density-based Clustering** | Mencari pulau-pulau padat terpisah celah jarang | Ekstraksi komponen padat berdasar estimasi kepadatan lokal non-parametrik | `HDBSCAN` membentuk `8` klaster inti (`FIG-06`) |
| **Noise (`-1`)** | Data penyendiri atau terlalu ekstrem untuk masuk grup inti | Titik berkerapatan lokal di bawah ambang atau berjarak jauh antar-mode | `191` sel (`22.39%`) menyimpan `79.06%` hotspot (`FIG-06`) |
| **MST** | Jaringan penghubung terpendek semua titik tanpa putaran | *Minimum Spanning Tree* graf berbobot jarak keterjangkauan bersama | Dibangun `hdbscan_model.py` sebelum kondensasi pohon |
| **Autoencoder** | Jaringan saraf pemadat & perakit ulang data asli | Arsitektur simetris Encoder–Decoder berobjektif minimal *MSE* | `4→32→16→4→16→32→4`, `1,524` param (`DIAG-02`) |
| **Latent Space** | Ruang kode tersembunyi hasil kompresi/proyeksi encoder | Manifold representasi dalam $\mathbf{z} \in \mathbb{R}^4$ pada lapisan leher botol | Dievaluasi PCA vs Feature Space pada `FIG-07A/B` |
| **Reconstruction Loss** | Hukuman bila data rakitan ulang berbeda dari input asli | *Mean Squared Error* $\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2$ | `1.0579 → 0.00084` pretrain; `0.0195` saat `γ=0.1` (`MOD-DEC-01`) |
| **KL Divergence** | Pengukur seberapa beda dua distribusi probabilitas | $\mathrm{KL}(P\|Q) = \sum p_{ij}\log(p_{ij}/q_{ij})$ memandu klaster | Menarik embedding laten ke pusat klaster (`MOD-DEC-01`) |
| **Silhouette Score** | Skor seberapa pas titik di grupnya vs grup tetangga (`-1..+1`) | $(b - a)/\max(a,b)$; makin dekat `+1` makin terpisah rapi | K-Means `0.5442`; HDBSCAN `0.6433*`; DEC `0.4802` / `0.8777` |
| **DBI** | Rata-rata kemiripan tiap klaster dengan tetangga terdekat (`↓`) | *Davies-Bouldin Index* rasio sebaran internal thd jarak sentroid | Terendah terbaik diraih K-Means `0.7144` (`FIG-03B`, `EVAL-01`) |
| **CHI** | Rasio pemisahan antar-grup vs kekompakan dalam-grup (`↑`) | *Calinski-Harabasz Index* ($\mathrm{BGSS}/\mathrm{WGSS}$) ternormalisasi `N, k` | K-Means `1,261.72`; HDBSCAN `1,656.86*` (`TBL-09`) |
| **ARI** | Skor kesepakatan dua partisi klaster tahan acak nomor (`-1..+1`) | *Adjusted Rand Index* dikoreksi untuk kesepakatan kebetulan | K-Means `Seed ARI = 1.0000`, `Spatial ARI = 0.9725` (`FIG-08`) |
| **NMI** | Skor kesamaan informasi timbal balik dua partisi (`0..1`) | *Normalized Mutual Information* antar pembagian label | K-Means `mean transfer NMI = 0.9498`; vs DEC `0.7105` |
| **Spatial Validation** | Menguji model di wilayah geografis terpisah yg ditahan | *Leave-One-Quadrant-Out CV* mencegah kebocoran tetangga berdekatan | Blok `NE/NW/SE/SW` (`FIG-08A`, `TBL-10`) |
| **Moran's I** | Pengukur apakah petak bertetangga cenderung bernilai mirip | Autokorelasi spasial global berbobot matriks ketetanggaan *queen* | `+0.2020` pada `log1p(hotspot_density)` (`EDA-05`) |
| **Vulnerability** | Deskripsi tingkat keparahan aktivitas historis suatu sel/klaster | Skor persentil `0..1` + kategori post-hoc (bukan peluang terbakar) | `High (78)`, `Moderate (329)`, `Low (197)`, `Zero-Obs (249)` (`VULN-01`) |
| **Prioritization** | Peringkat kelayakan aksi lapangan berdasar 4 faktor kebijakan | Skor indeks berbobot `0.45/0.25/0.20/0.10` untuk peringkat `1..853` | `85` Tier-1 (`score >= 0.776`, total `362.6335`, `FIG-10`) |
| **MILP** | Optimasi matematika campuran angka bulat & desimal | *Mixed-Integer Linear Programming* dengan pembuktian global optimal | Solver `HiGHS` pada `M1–M6` (`FIG-11`, `TBL-13`) |
| **MCLP** | Memilih `p` titik markas agar cakupan permintaan maksimal | *Maximal Covering Location Problem* (Church & ReVelle 1974) | Modul 1 memilih `10` markas mencakup `202` sel (`33.59%`, `FIG-11`) |
| **Objective Function** | Target matematika yg ingin dimaksimalkan/diminimalkan | Ekspresi skalar linear fungsi variabel keputusan | Mis. $\max \sum w_i y_i$ (`M1`) atau $\min$ unmet + biaya (`M3/M6`) |
| **Constraint** | Aturan batas wajib yang tak boleh dilanggar solusi | Pertidaksamaan/persamaan linear batas anggaran, armada, kru, radio | Mis. maks `40 kru/base`, `p <= 10`, jarak `<= 35 km` |
| **Feasibility** | Apakah suatu skenario masuk akal dipecahkan atau mustahil | *Optimal (`Status 7`)* vs *Infeasible (`Status 8`)* | `18B CAPEX` & `55 km` relay terdeteksi *Infeasible* (`FIG-11`) |
| **Coverage** | Berapa persen sel atau skor kebutuhan yang berhasil dilayani | Rasio permintaan tercakup dlm ambang radius/waktu atas total demand | `33.59%` demand rapid `35 km` (`202/853` sel, `TBL-15`) |
| **Demand** | Beban kebutuhan layanan mitigasi di tiap petak | Vektor bobot $w_i$ (`priority_score` Mode A atau skor model Mode B) | Total provinsi = `362.6335` (`TBL-15`, `demand_weighting.py`) |
| **CAPEX** | Biaya investasi awal modal pembangunan/beli alat | *Capital Expenditure* (`M IDR` sintetis) markas, armada & relay | `M2 = 31,800M`; `P12 default = 57,800M` (`APP-P12B`) |
| **Pareto Frontier** | Kurva batas hasil terbaik di setiap tingkat anggaran | Himpunan solusi tak terdominasi menukar biaya vs tingkat cakupan | Kurva hijau `M6` (`43.98% → 100%` pada `15B..65B IDR`, `FIG-11`) |
| **Analytical Extrusion** | Tinggi balok 3D menggambarkan angka analisis, BUKAN bukit | Properti `getElevation` `deck.gl` dihitung di Python `[0, 28000]` m | Tampilan balok warna-warni di `APP-P12` (`TERRAIN_ELEVATION_UNAVAILABLE`) |
| **WebGL** | Teknologi grafis akselerasi GPU langsung di browser | *Web Graphics Library* mendukung kanvas `MapLibre GL + deck.gl` | Diverifikasi aktif `1069×900 canvas` di `APP-P12` |

### B. Referensi Formula Matematis Terkunci

1. **Pre-Processing & Transformasi Skala (`src/features/engineering.py`):**
   $$x'_{i,f} = \frac{\ln(1 + x_{i,f}) - \mu_f}{\sigma_f}, \qquad f \in \{\text{hotspot\_density\_km2},\; \text{fire\_days},\; \text{active\_years\_count},\; \text{frp\_total\_density\_mw\_km2}\}$$
2. **Klasterisasi K-Means & DEC/IDEC (`src/models/dec_model.py`):**
   $$q_{ij} = \frac{\left(1 + \|\mathbf{z}_i - \boldsymbol{\mu}_j\|_2^2 / \alpha\right)^{-\frac{\alpha+1}{2}}}{\sum_{j'}\left(1 + \|\mathbf{z}_i - \boldsymbol{\mu}_{j'}\|_2^2 / \alpha\right)^{-\frac{\alpha+1}{2}}}, \quad p_{ij} = \frac{q_{ij}^2 / \sum_i q_{ij}}{\sum_{j'}\left(q_{ij'}^2 / \sum_i q_{ij'}\right)}, \quad \mathcal{L}_{\text{IDEC}} = \mathrm{KL}(P \| Q) + \gamma_{\text{recon}}\|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2$$
   *(Param terpilih: $\alpha = 1.0$, $\gamma_{\text{recon}} = 0.1$, $k = 3$, toleransi stop `delta_label < 0.001`)*.
3. **Skor Kerentanan & Prioritisasi Spasial 4-Faktor (`assessment.py` & `prioritizer.py`):**
   $$V_i = \frac{1}{4}\sum_{f=1}^{4} \mathrm{rank\_minmax}\big(\ln(1 + x_{i,f})\big) \in [0, 1]$$
   $$\text{Priority\_Score}_i = 0.45\,V_i + 0.25\,\left(\frac{\text{active\_years}_i}{5}\right) + 0.20\,\left(\frac{1}{|N_{\text{queen}}(i)|}\sum_{u \in N_{\text{queen}}(i)} V_u\right) + 0.10\,\left(\frac{d_{\text{Pekanbaru}}(i)}{\max_m d_{\text{Pekanbaru}}(m)}\right)$$
4. **Pembobotan Permintaan Simulator 3D `Mode B` (`demand_weighting.py`):**
   $$w^{\text{raw}}_i = 0.50\cdot\text{Priority\_Score}_i + 0.50\cdot\text{Cluster\_Factor}_{c(i)}\cdot\overline{\text{Priority\_Score}}, \qquad w^{\text{Mode B}}_i = w^{\text{raw}}_i \cdot \frac{\sum_m \text{Priority\_Score}_m}{\sum_{m \notin \text{Excl}} w^{\text{raw}}_m}$$
5. **Proksi Waktu Respons & Formulasi Dasar `MCLP M1` (`common.py`, `base_location.py`):**
   $$d^{\text{eff}}_{ij} = 1.35 \cdot d^{\text{haversine}}_{ij}, \quad t^{\text{est}}_{ij} = \frac{d^{\text{eff}}_{ij}}{45\text{ km/h}} \times 60\text{ min}, \quad \max_{x, y} \sum_{i=1}^{853} w_i y_i \quad \text{s.t.}\; y_i \le \sum_{j \in \mathcal{N}_i(35\text{ km})} x_j,\; \sum_{j=1}^{40} x_j \le p$$
