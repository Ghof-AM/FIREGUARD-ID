# FIREGUARD ID v3 — Naskah & Panduan Presentasi Akademis (`EAS L–M–O–P + OR + 3D Simulator`)

> **Panduan Praktis Menyampaikan Proyek di Depan Dosen / Penguji (`prototype-v3`).**
> Disusun untuk presentasi berdurasi **10–12 menit** + sesi tanya jawab, berbasis bukti terverifikasi dalam [`README.md`](../../README.md) dan [`README_VISUALIZATION_READING_GUIDE.md`](README_VISUALIZATION_READING_GUIDE.md).

---

## 1. Presentation Roadmap (Urutan Argumentasi Ilmiah Terbaik)

Alih-alih membuka grafik sesuai urutan abjad folder, presentasikan dalam **8 Babak Berantai** agar penguji melihat alur logika *"Masalah → Kejujuran Data → Perbandingan Model → Evaluasi Anti-Bias → Dampak Keputusan"*:

1. **Babak 1 (`~60 detik`) — Hook & Konteks Riau (`APP-P12`, `FIG-01`, `TBL-01`):** Tunjukkan tujuan UN SDG 13.1 di Provinsi Riau (`89,874.50 km²`, `853` grid `0.1°`) serta gambaran akhir Simulator 3D sebagai target rekayasa sistem.
2. **Babak 2 (`~90 detik`) — Kejujuran Data & Temuan EDA (`FIG-02`, `TBL-04`, `EDA-03`, `EDA-04`, `EDA-05`, `MAP-01`):** Buktikan `10` sumber diaudit ketat, `NaN` alami dipertahankan (`249` sel nol, `SRC-10 SYNTHETIC`), pola bimodal + *heavy tail* mengharuskan `log1p`, dan `Global Moran's I = 0.2020` mengharuskan *spatial validation*.
3. **Babak 3 (`~90 detik`) — Desain Tiga Keluarga Model (`TBL-05`, `FIG-04`, `FIG-06`, `DIAG-02`):** Jelaskan mengapa matriks identik `853 × 4` dikelompokkan oleh tiga paradigma berbeda (*Centroid K-Means*, *Density MST HDBSCAN*, *Deep Autoencoder DEC `1,524` params*).
4. **Babak 4 (`~120 detik`) — Disiplin Tuning & Ablasi (`FIG-03`, `FIG-05`, `MOD-DEC-01`, `FIG-07`):** Buktikan seleksi parameter bebas tebakan (`k=3` mengalahkan `default_k=4` karena *DBI* dan *balance gate* `>=5%`; `HDBSCAN` saring `120` run lewat *noise gate* `<=25%`; `IDEC` pakai `γ=0.1` mencegah MSE meledak `70×`).
5. **Babak 5 (`~120 detik`) — Evaluasi Kritis, Validasi Spasial & Error Analysis (`EVAL-01`, `EVAL-02`, `FIG-08`, `FIG-09`):** Jelaskan mengapa `K-Means` menang di ruang penuh (`Spatial ARI 0.9725`, `gap -0.0062`), mengapa skema `11-fitur` ditolak (`noise 75.15%`), bagaimana `108` sel perselisihan batas terbentuk, dan fakta krusial `191` sel noise HDBSCAN memuat `79.06%` hotspot.
6. **Babak 6 (`~60 detik`) — Jembatan Post-Hoc Kerentanan & Prioritas (`VULN-01`, `FIG-12`, `FIG-10`, `MAP-05`):** Bedakan tegas ID klaster vs Kerentanan vs Prioritas 4-faktor (`362.6335` total, `85` Tier-1, stabilitas $\rho \ge 0.9874$, `20/20` Top-20 ada di HDBSCAN `-1`).
7. **Babak 7 (`~90 detik`) — Six-Module HiGHS MILP (`FIG-11`, `FIG-11B`, `MAP-08`, `TBL-13`):** Tunjukkan lompatan efisiensi MILP (`p=10` cakupan `33.59%`, Pareto `M6` `43.98% → 100%`, bukti `infeasible 18B & 55km`) disertai pernyataan jujur **`SYNTHETIC_SCENARIO`** dan pengungkapan bug Map `07`.
8. **Babak 8 (`~90 detik`) — Demo Aplikasi 12 Halaman & Page 12 3D Simulator (`APP-P01..P09`, `DIAG-03`, `APP-P12/P12B`, `TBL-15`):** Tunjukkan integrasi penuh Streamlit + hasil pengujian `98 passed pytest`, jelaskan perbedaan `Mode A vs Mode B`, dan tegaskan *analytical extrusion* vs *true terrain*.

---

## 2. *Speaking Notes* Terstruktur per Kelompok Visual

### Kelompok A — Pembukaan, Area Studi & Integritas Data (`APP-P12`, `FIG-01`, `FIG-02`, `EDA-01..05`)

- **Opening Statement:**
  > *"Selamat pagi/siang Bapak/Ibu Dosen. Kami mempresentasikan **FIREGUARD ID v3**, sistem pendukung keputusan geospasial untuk karakterisasi kerentanan Karhutla di Provinsi Riau (SDG 13.1). Seluruh alur proyek dirancang berlandaskan siklus **L–M–O–P** yang dipisahkan tegas dari tahap **Operations Research** dan **3D Strategic Deployment Simulator**."*
- **Penjelasan Utama:**
  - Tunjukkan **`FIG-01`**: poligon GADM 4.1 seluas `89,874.50 km²` dibagi menjadi **`853` petak grid `0.1°`** yang menyaring bersih **`15,510` deteksi hotspot NOAA-20 VIIRS** (`2021–2025`), dibagi ke dalam **4 blok kuadran (`NE, NW, SE, SW`)** untuk pengujian spasial.
  - Tunjukkan **`FIG-02`** & **`TBL-04`**: kami mengaudit **10 sumber resmi** (`6 AVAILABLE`, `3 PARTIAL`, `1 SYNTHETIC`). Catatan kunci: tidak ada angka nol palsu pada `NaN` alami pesisir (`4` sel CHIRPS, `6` sel MODIS NDVI) ataupun pada `249` sel tanpa deteksi — justru matriks inti `853 × 4` terbukti `0.00% NaN`.
  - Tunjukkan **`EDA-03` & `EDA-05`**: distribusi densitas amat *heavy-tailed* (ekor mencapai `~7 deteksi/km²`) dengan **`249` sel nol (`29.2%`)** serta terukur **autokorelasi spasial positif (`Moran's I = 0.2020`)**.
- **Interpretasi Hasil:** Data mentah tidak boleh dimodelkan memakai pembagian acak maupun skala linear biasa.
- **Transisi:** *"Karena data titik panas satelit bukan label kebakaran resmi dan amat condong ke kanan, kami mengompresinya dengan `log1p + StandardScaler` lalu mengadu tiga model unsupervised di tahap Model Design."*

### Kelompok B — Desain Model & Tuning Hyperparameter (`TBL-05`, `DIAG-02`, `FIG-03..07`, `MOD-DEC-01/02`)

- **Opening Statement:**
  > *"Pada tahap Model Design dan Optimization, kami melatih K-Means, HDBSCAN murni MST, dan DEC/IDEC di atas matriks identik `853 × 4` agar perbandingannya sepenuhnya adil."*
- **Penjelasan Utama:**
  - **`FIG-03` (K-Means `k=2..8`):** Meskipun YAML punya `default_k=4`, *sweep* membuktikan **`k=3`** mencatat skor komposit terbaik (`0.9278`), menurunkan inersia `46.1%`, mencapai DBI terendah (`0.7144`), dan stabilitas seed sempurna (`1.000`). Kandidat `k=5..8` gagal karena memecah klaster minoritas di bawah `5%`.
  - **`FIG-05` & `FIG-06` (HDBSCAN `120` Konfigurasi):** Menguji `120` kombinasi; bila sekadar mengejar Silhouette tertinggi (`0.7336`), kita membuang `32.36%` wilayah Riau ke noise! Gerbang `noise <= 25%` memilih **`mcs=15, ms=10, eom`** (`8` klaster inti, `22.39%` noise). Terlihat pada `FIG-06` dan `FIG-04`, K-Means `C2` (`78` sel) memuat `62.60%` hotspot, sedangkan **`191` sel noise `-1` HDBSCAN memuat `79.06%` hotspot (`12,262` deteksi)**!
  - **`DIAG-02`, `MOD-DEC-01`, `FIG-07` (DEC/IDEC):** Autoencoder simetris `4→32→16→4→16→32→4` (`1,524` param) selesai pretrain `120` epoch (`MSE 1.0579 → 0.00084`) dan fine-tune konvergen dini di epoch `200/300` pada GPU RTX 4050 (`25.86 s`). Grafik sawtooth KL tiap 10 epoch mencerminkan pembaruan target $P$, sementara studi ablasi membuktikan mematikan rekonstruksi ($\gamma=0.0$) membuat MSE melonjak **65–73×** (`1.2812 / 1.4256`) akibat *feature drift*.
- **Transisi:** *"Setelah penyetelan terbaik tiap model dikunci, pertanyaan krusial pada tahap Evaluation adalah: bagaimana kinerja mereka pada kuadran wilayah yang tidak pernah terlihat?"*

### Kelompok C — Evaluasi Dual-Space, Ablasi Fitur & Error Analysis (`EVAL-01/02`, `FIG-08`, `FIG-09`)

- **Opening Statement:**
  > *"Di tahap P, kami menolak perbandingan dangkal berbasis satu metrik dan memisahkan tegas ruang evaluasi serta cakupan sampelnya."*
- **Penjelasan Utama:**
  - **`EVAL-01` & `TBL-09`:** Tanda bintang pada HDBSCAN (`0.6433*`) berarti metrik hanya dihitung pada `662` sel inti (`249` di antaranya titik nol identik) setelah mengeluarkan `191` sel noise tersulit. Di DEC, `0.8777` adalah Silhouette di *latent space* yang dioptimasi KL, bukan di *feature space* (`0.4802`). Pada seluruh `853` sel ruang fitur, **`K-Means (k=3)` unggul mutlak** (`DBI 0.7144`, `Seed ARI 1.0000`, `Spatial ARI 0.9725`).
  - **`FIG-08` (Spatial CV & Ablasi 11-Fitur):** *Leave-One-Quadrant-Out* membuktikan generalisasi kuat tanpa *overfitting* (*gap* rata-rata `-0.0062` K-Means, `-0.0135` DEC). Dan Panel D membuktikan mengapa skema `11-fitur` lingkungan ditolak: mencampur fitur iklim & elevasi menjatuhkan Silhouette K-Means ke `0.2219` dan meledakkan noise HDBSCAN ke `75.15%`.
  - **`FIG-09` (`Error Analysis`):** K-Means dan DEC bersepakat di `87.34%` wilayah (`745/853` sel). Perselisihan `108` sel hampir seluruhnya (`90` sel) berada di batas `Moderate → High` dengan median fisik tepat di pertengahan (`13` hari api vs `6` hari di Moderate dan `24.5` hari di High).
- **Transisi:** *"Dengan K-Means (k=3) tervalidasi sebagai baseline utama dan HDBSCAN `-1` sebagai penanda anomali kritis, kini kita melangkah ke keputusan operasional."*

### Kelompok D — Kerentanan, Prioritisasi, Optimasi M1–M6 & Demo Page 12 (`VULN-01`, `FIG-10..12`, `APP-P12/P12B`)

- **Opening Statement:**
  > *"Dari pola terklaster, kami membangun jembatan bertingkat menuju kerentanan deskriptif, peringkat prioritas 4 faktor, optimasi MILP 6 modul sintetis, hingga Simulator 3D v3."*
- **Penjelasan Utama:**
  - **`VULN-01` & `FIG-12`:** ID klaster diprofilkan ulang pasca-klasterisasi ke kelas kerentanan yang monotonis terpisah, memisahkan `249` sel nol sebagai `No Detections Observed (QA Caveat)`.
  - **`FIG-10` & `MAP-05`:** Bobot prioritas `0.45/0.25/0.20/0.10` (`total = 362.6335`) menentukan `85` sel Tier-1 di atas skor `0.776` (termasuk pengungkapan bahwa `20/20` Top-20 prioritas berasal dari label `-1` HDBSCAN!), tetap kokoh di 4 skenario bobot (`Spearman ρ >= 0.9874`).
  - **`FIG-11`, `FIG-11B` & `MAP-08` (M1–M6 MILP `SYNTHETIC`):** `HiGHS MILP` menempatkan `p=10` markas mencakup `33.59%` demand (`202` sel, `38/85` Tier-1 dalam `35 km`), memodelkan batas bawah anggaran `20.2B IDR`, optimalitas armada/kru (`M3/M4`), rantai tulang punggung 8 relay `110 km` (`M5`), serta kurva Pareto `15B–65B` (`43.98% → 100%` regional). Kami secara terbuka mencatat bug JS `g.lon_rep_lon` pada HTML Peta `07` lama sehingga kami mengaudit spasial lewat `FIG-11B` dari Parquet langsung.
  - **`APP-P01..P12B` (`Page 12 Simulator 3D`):** Aplikasi Streamlit `12` halaman (`98 passed pytest`) memuncak di Halaman 12 WebGL (`MapLibre + deck.gl`). Penonton dapat membandingkan **`Mode A`** (prioritas sama `33.59%`) vs **`Mode B`** (demand terpengaruh klaster model: `KM 34.76% / HDB 34.08% / DEC 34.78%`), memilih kebijakan noise `-1`, serta memantau langsung KPI Zona E (`57,800M CAPEX`, `88.9%` budget, & peringatan `9.66` demand *unstaffed* saat plafon 40 kru/markas tersentuh).
- **Closing Statement:**
  > *"Sebagai penutup, FIREGUARD ID v3 selalu patuh pada keterbatasan ilmiah: seluruh tinggi kolom 3D adalah *analytical extrusion* (bukan *terrain* DEM kontinyu), waktu tempuh bersifat proksi haversine, dan biaya/armada bersifat sintetis siap diganti apabila data riil instansi tersedia. Dengan integritas tersebut, sistem ini siap diaudit dan digunakan sebagai kerangka keputusan. Terima kasih, kami siap menerima pertanyaan."*

---

## 3. Daftar Cek & Tips Demo Live Streamlit (Jika Diminta Dosen)

1. Jalankan sebelum masuk ruang: `$env:MPLBACKEND='Agg'; python -m pytest -q --tb=short` dan pastikan aplikasi siap jalan di `streamlit run src/application/app.py`.
2. **Alur Klik Tercepat Selama Demo (`~2 menit`):**
   - `Page 1` (KPI & guardrails) -> `Page 5` (tab DEC `200` epoch & tab K-Means/HDBSCAN sweeps) -> `Page 6` (kolom `metric_scope`) -> `Page 8` (banner kuning `SYNTHETIC`) -> **`Page 12`** (`TILT 48°`, ubah `Clustering Model` K-Means -> HDBSCAN untuk melihat menu `Noise (-1) Policy` muncul, atau buka Zona E tab **`Cross-Model Comparison`** & **`Guardrails & Data Provenance`**).
3. **Rencana Cadangan Jika Jaringan/Browser Proyektor Bermasalah:** Gunakan direktori [`docs/assets/readme/`](../../docs/assets/readme/) (`app_p12_3d_simulator.png`, `app_p12_3d_analytics.png`, `fig_11b_optimized_infrastructure_map.png`, dan seri `fig_01..12`) yang sudah terekam tajam resolusi tinggi tanpa memerlukan koneksi tile internet!
